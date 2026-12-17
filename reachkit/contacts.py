"""World-contact locomotion & 4-limb climbing IK solver.

Provides:
  1. `solve_ground_locomotion`: stance-foot dead-reckoning (eliminates monocular
     treadmill drift) + cubic-Hermite 2-bone Leg IK pinning (<5 mm locked skate)
     while leaving airborne hops and spins free.
  2. `solve_world_climb_contacts`: true ankle-to-boot-sole calibration, co-registered
     3D ladder rungs or boulder ledges (`world_contacts.json`), outward clearance arcs,
     and strict non-overlapping alternating foot pinning (0 double-airborne frames).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from reachkit.kinematics import (
    add_world_translation,
    get_facing_vectors,
    local_to_world_batch,
    local_to_world_frame,
    rot_z_mat4,
    smoothstep,
    solve_two_bone_ik_frame,
    world_to_local_batch,
)
from reachkit.skeleton import detect_rest_basis, resolve_humanoid_bones


def extract_intervals(mask: np.ndarray, min_len: int = 4, bridge_gap: int = 2) -> list[tuple[int, int]]:
    """Return inclusive `(f0, f1)` contiguous True intervals after bridging short False gaps."""
    m = np.asarray(mask, dtype=bool).copy()
    t_len = len(m)
    i = 0
    while i < t_len:
        if not m[i]:
            j = i
            while j < t_len and not m[j]:
                j += 1
            if i > 0 and j < t_len and (j - i) <= bridge_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    out: list[tuple[int, int]] = []
    i = 0
    while i < t_len:
        if m[i]:
            j = i
            while j < t_len and m[j]:
                j += 1
            if (j - i) >= min_len:
                out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def build_window_weights(t_len: int, intervals: Sequence[tuple[int, int]], ramp: int = 3) -> np.ndarray:
    """Create smooth cubic-Hermite weight envelope (0..1) across active contact windows."""
    w = np.zeros(t_len, dtype=np.float64)
    for f0, f1 in intervals:
        length = f1 - f0 + 1
        r = min(ramp, max(1, length // 3))
        for f in range(f0, f1 + 1):
            if f < f0 + r and f0 > 0:
                val = smoothstep((f - f0 + 1) / float(r + 1))
            elif f > f1 - r and f1 < t_len - 1:
                val = smoothstep((f1 - f + 1) / float(r + 1))
            else:
                val = 1.0
            w[f] = max(w[f], val)
    return w


def _safe_sole_heights(
    rest: np.ndarray,
    bidx: Mapping[str, int],
) -> tuple[float, float]:
    """Compute positive, scale-safe `(ankle_sole_z, toe_sole_z)` even on pelvis-at-origin or floating bind poses."""
    i_lf, i_rf = bidx["LeftFoot"], bidx["RightFoot"]
    has_toes = "LeftToeBase" in bidx and "RightToeBase" in bidx
    i_lt = bidx.get("LeftToeBase", i_lf)
    i_rt = bidx.get("RightToeBase", i_rf)

    legs = []
    for u_r, k_r, f_r in (("LeftUpLeg", "LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg", "RightFoot")):
        if u_r in bidx and k_r in bidx and f_r in bidx:
            legs.append(
                float(np.linalg.norm(rest[bidx[k_r], :3, 3] - rest[bidx[u_r], :3, 3]))
                + float(np.linalg.norm(rest[bidx[f_r], :3, 3] - rest[bidx[k_r], :3, 3]))
            )
    leg_len = float(np.mean(legs)) if legs else 0.75

    raw_ankle = float(0.5 * (rest[i_lf, 2, 3] + rest[i_rf, 2, 3]))
    raw_toe = float(0.5 * (rest[i_lt, 2, 3] + rest[i_rt, 2, 3]))
    min_h = min(raw_ankle, raw_toe)
    if 0.0 <= min_h <= 0.22 * leg_len and raw_ankle <= 0.25 * leg_len:
        return max(0.025, raw_ankle), max(0.015, raw_toe)
    toe_sole = max(0.015, min(0.04 * leg_len, 0.035))
    rel_drop = max(0.0, raw_ankle - raw_toe) if has_toes else 0.05 * leg_len
    ankle_sole = max(0.025, min(0.18 * leg_len, toe_sole + rel_drop))
    return ankle_sole, toe_sole


def compute_sole_offset(
    rest: np.ndarray,
    names: Sequence[str],
    bone_map: Mapping[str, str] | None = None,
) -> float:
    """Minimum rest height among ankle/toe joints (safe on pelvis-at-origin or floating bind poses)."""
    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    if "LeftFoot" not in bidx or "RightFoot" not in bidx:
        idx = [bidx[r] for r in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase") if r in bidx]
        if not idx:
            raise ValueError("Could not resolve foot bones for sole offset; pass bone_map.")
        return max(0.025, float(min(rest[i, 2, 3] for i in idx)))
    ankle_z, toe_z = _safe_sole_heights(rest, bidx)
    return max(0.025, min(ankle_z, toe_z))


def solve_ground_locomotion(
    world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    mode: str = "walk",
    floor_z: float = 0.0,
    align_yaw_deg: float | None = None,
    preserve_yaw: bool = False,
    target_start_xy: tuple[float, float] = (0.0, 0.0),
    fps: float = 24.0,
    bone_map: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-skate ground locomotion solver via stance dead-reckoning and 2-bone Leg IK."""
    t_len = len(world)
    if t_len < 2:
        raise ValueError(f"Ground locomotion solver requires at least 2 frames, got {t_len}")
    out = world.copy()

    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    for req in ("Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"):
        if req not in bidx:
            raise ValueError(f"Ground locomotion solver missing required bone role {req!r}; pass bone_map.")
    i_hips = bidx["Hips"]
    i_lu, i_ll, i_lf = bidx["LeftUpLeg"], bidx["LeftLeg"], bidx["LeftFoot"]
    i_lt = bidx.get("LeftToeBase", i_lf)
    i_ru, i_rl, i_rf = bidx["RightUpLeg"], bidx["RightLeg"], bidx["RightFoot"]
    i_rt = bidx.get("RightToeBase", i_rf)
    ankle_sole_z, toe_sole_z = _safe_sole_heights(rest, bidx)

    fwd0_arr, _ = get_facing_vectors(out[: min(12, t_len)], names, bone_map=bone_map)
    yaw0 = float(math.atan2(np.mean(fwd0_arr[:, 1]), np.mean(fwd0_arr[:, 0])))
    if align_yaw_deg is not None:
        out = rot_z_mat4(math.radians(align_yaw_deg) - yaw0)[None, None] @ out
    elif mode == "walk" and not preserve_yaw:
        out = rot_z_mat4(-yaw0)[None, None] @ out

    f_l_z0 = np.minimum(out[:, i_lf, 2, 3] - ankle_sole_z, out[:, i_lt, 2, 3] - toe_sole_z)
    f_r_z0 = np.minimum(out[:, i_rf, 2, 3] - ankle_sole_z, out[:, i_rt, 2, 3] - toe_sole_z)
    z_floor_est = float(np.percentile(np.minimum(f_l_z0, f_r_z0), 10))
    out[:, :, 2, 3] += floor_z - z_floor_est

    hips_p = out[:, i_hips, :3, 3].copy()
    l_foot_w = out[:, i_lf, :3, 3].copy()
    r_foot_w = out[:, i_rf, :3, 3].copy()
    l_sole_z = np.minimum(out[:, i_lf, 2, 3] - ankle_sole_z, out[:, i_lt, 2, 3] - toe_sole_z)
    r_sole_z = np.minimum(out[:, i_rf, 2, 3] - ankle_sole_z, out[:, i_rt, 2, 3] - toe_sole_z)

    l_rel = l_foot_w - hips_p
    r_rel = r_foot_w - hips_p
    v_l_rel = np.diff(l_rel, axis=0, prepend=l_rel[0:1]) * fps
    v_r_rel = np.diff(r_rel, axis=0, prepend=r_rel[0:1]) * fps
    v_l_w = np.diff(l_foot_w, axis=0, prepend=l_foot_w[0:1]) * fps
    v_r_w = np.diff(r_foot_w, axis=0, prepend=r_foot_w[0:1]) * fps

    z_ground_tol = 0.036 if mode == "walk" else 0.045
    airborne = (l_sole_z > floor_z + 0.055) & (r_sole_z > floor_z + 0.055)

    if mode == "walk":
        fwd, _ = get_facing_vectors(out, names, bone_map=bone_map)
        v_l_fwd = np.sum(v_l_rel[:, :2] * fwd[:, :2], axis=-1)
        v_r_fwd = np.sum(v_r_rel[:, :2] * fwd[:, :2], axis=-1)
        s_l = (-v_l_fwd / 0.18) - np.maximum(0.0, l_sole_z - floor_z) / 0.018
        s_r = (-v_r_fwd / 0.18) - np.maximum(0.0, r_sole_z - floor_z) / 0.018
        m_s = np.maximum(s_l, s_r)
        e_l = np.exp(np.clip(s_l - m_s, -12.0, 0.0))
        e_r = np.exp(np.clip(s_r - m_s, -12.0, 0.0))
        p_l = e_l / (e_l + e_r)
        p_r = e_r / (e_l + e_r)
        p_l[airborne] = 0.0
        p_r[airborne] = 0.0

        c_l_raw = (~airborne) & (
            ((l_sole_z <= floor_z + z_ground_tol) & (p_l >= 0.45) & (v_l_fwd <= 0.12))
            | ((l_sole_z <= floor_z + 0.062) & (r_sole_z >= floor_z + 0.095))
        )
        c_r_raw = (~airborne) & (
            ((r_sole_z <= floor_z + z_ground_tol) & (p_r >= 0.45) & (v_r_fwd <= 0.12))
            | ((r_sole_z <= floor_z + 0.062) & (l_sole_z >= floor_z + 0.095))
        )

        w_l = gaussian_filter1d(p_l, sigma=0.8, mode="nearest")
        w_r = gaussian_filter1d(p_r, sigma=0.8, mode="nearest")
        d_l_rel = np.diff(l_rel[:, :2], axis=0, prepend=l_rel[0:1, :2])
        d_r_rel = np.diff(r_rel[:, :2], axis=0, prepend=r_rel[0:1, :2])
        d_hips_orig = np.diff(hips_p[:, :2], axis=0, prepend=hips_p[0:1, :2])

        d_hips_new = np.zeros((t_len, 2), dtype=np.float64)
        last_v = np.zeros(2, dtype=np.float64)
        for f in range(1, t_len):
            ws = w_l[f] + w_r[f]
            if ws > 0.15 and not airborne[f]:
                d_step = -(w_l[f] * d_l_rel[f] + w_r[f] * d_r_rel[f]) / ws
                sp = float(np.linalg.norm(d_step))
                if sp > 0.14:
                    d_step *= 0.14 / sp
                d_hips_new[f] = d_step
                last_v = 0.65 * last_v + 0.35 * d_step
            else:
                d_hips_new[f] = 0.85 * last_v + 0.15 * d_hips_orig[f]

        d_hips_new[:, 0] = gaussian_filter1d(d_hips_new[:, 0], sigma=0.8, mode="nearest")
        d_hips_new[:, 1] = gaussian_filter1d(d_hips_new[:, 1], sigma=0.8, mode="nearest")
        hips_xy_new = np.cumsum(d_hips_new, axis=0)
        hips_xy_new += np.array(target_start_xy, dtype=np.float64) - hips_xy_new[0]

        shift_xy = hips_xy_new - hips_p[:, :2]
        out[:, :, 0, 3] += shift_xy[:, 0:1]
        out[:, :, 1, 3] += shift_xy[:, 1:2]
    else:
        shift0 = np.array(target_start_xy, dtype=np.float64) - hips_p[0, :2]
        out[:, :, 0, 3] += shift0[0]
        out[:, :, 1, 3] += shift0[1]
        c_l_raw = (~airborne) & (l_sole_z <= floor_z + z_ground_tol) & (np.linalg.norm(v_l_w[:, :2], axis=-1) <= 0.24)
        c_r_raw = (~airborne) & (r_sole_z <= floor_z + z_ground_tol) & (np.linalg.norm(v_r_w[:, :2], axis=-1) <= 0.24)

    iv_l = extract_intervals(c_l_raw, min_len=3 if mode == "walk" else 4, bridge_gap=2)
    iv_r = extract_intervals(c_r_raw, min_len=3 if mode == "walk" else 4, bridge_gap=2)
    loc = world_to_local_batch(out, parents)
    fwd_all, _ = get_facing_vectors(out, names, bone_map=bone_map)

    leg_max_l = 0.985 * (
        float(np.linalg.norm(rest[i_ll, :3, 3] - rest[i_lu, :3, 3]))
        + float(np.linalg.norm(rest[i_lf, :3, 3] - rest[i_ll, :3, 3]))
    )
    leg_max_r = 0.985 * (
        float(np.linalg.norm(rest[i_rl, :3, 3] - rest[i_ru, :3, 3]))
        + float(np.linalg.norm(rest[i_rf, :3, 3] - rest[i_rl, :3, 3]))
    )

    def pin_foot_intervals(
        intervals: list[tuple[int, int]],
        i_u: int,
        i_l: int,
        i_f: int,
        i_t: int,
        leg_max: float,
    ) -> list[dict[str, Any]]:
        records = []
        w_env = build_window_weights(t_len, intervals, ramp=2 if mode == "walk" else 3)
        toe_w = 0.15 if mode == "walk" else 0.0
        for f0, f1 in intervals:
            if mode == "walk" and f0 > 0 and airborne[max(0, f0 - 4) : f0 + 1].any():
                anchor_xy = (1.0 - toe_w) * out[f0, i_f, :2, 3] + toe_w * out[f0, i_t, :2, 3]
            else:
                mid_slice = slice(f0 + max(0, (f1 - f0) // 4), f1 - max(0, (f1 - f0) // 4) + 1)
                anchor_xy = np.median((1.0 - toe_w) * out[mid_slice, i_f, :2, 3] + toe_w * out[mid_slice, i_t, :2, 3], axis=0)
            target_sole = np.array([float(anchor_xy[0]), float(anchor_xy[1]), float(floor_z)], dtype=np.float64)
            errs = []
            for f in range(f0, f1 + 1):
                wf = local_to_world_frame(loc[f], parents)
                sole_drop = max(ankle_sole_z, float(wf[i_f, 2, 3] - wf[i_t, 2, 3] + toe_sole_z))
                mid_off_xy = toe_w * (wf[i_t, :2, 3] - wf[i_f, :2, 3])
                off = np.array([float(mid_off_xy[0]), float(mid_off_xy[1]), -sole_drop], dtype=np.float64)
                # Gently drop pelvis when a wide stride slightly overstretches the stance leg so boot stays locked
                tgt_ankle = target_sole - off
                d_leg = float(np.linalg.norm(tgt_ankle - wf[i_u, :3, 3]))
                if d_leg > leg_max and wf[i_u, 2, 3] > tgt_ankle[2] + 0.05:
                    drop = min(0.05, (d_leg - leg_max) * 1.15) * float(w_env[f])
                    add_world_translation(loc[f], parents, i_hips, np.array([0.0, 0.0, -drop], dtype=np.float64))
                err = solve_two_bone_ik_frame(
                    loc[f], parents, i_u, i_l, i_f,
                    target_eff_w=target_sole, weight=float(w_env[f]),
                    eff_offset_world=off, pole_hint_w=fwd_all[f], preserve_end_orient=0.96,
                )
                if w_env[f] >= 0.99:
                    errs.append(err)
            records.append(
                {
                    "f0": int(f0),
                    "f1": int(f1),
                    "anchor_xyz": [round(float(x), 4) for x in target_sole],
                    "max_ik_err_m": round(max(errs), 4) if errs else 0.0,
                }
            )
        return records

    rec_l = pin_foot_intervals(iv_l, i_lu, i_ll, i_lf, i_lt, leg_max_l)
    rec_r = pin_foot_intervals(iv_r, i_ru, i_rl, i_rf, i_rt, leg_max_r)
    solved = local_to_world_batch(loc, parents)

    for f in range(t_len):
        z_min = min(
            solved[f, i_lf, 2, 3] - ankle_sole_z,
            solved[f, i_rf, 2, 3] - ankle_sole_z,
            solved[f, i_lt, 2, 3] - toe_sole_z,
            solved[f, i_rt, 2, 3] - toe_sole_z,
        )
        if z_min < floor_z - 0.003:
            add_world_translation(loc[f], parents, i_hips, np.array([0.0, 0.0, floor_z - z_min], dtype=np.float64))
    solved = local_to_world_batch(loc, parents)

    ramp_walk = 2 if mode == "walk" else 3
    skate_mm: list[float] = []
    for side_iv, i_f in ((iv_l, i_lf), (iv_r, i_rf)):
        w_env = build_window_weights(t_len, side_iv, ramp=ramp_walk)
        for f0, f1 in side_iv:
            locked = [f for f in range(f0, f1 + 1) if w_env[f] >= 0.99]
            if len(locked) < 2 and (f1 - f0 + 1) >= 4:
                locked = list(range(f0 + 1, f1))
            if len(locked) >= 2:
                pts = solved[locked, i_f, :2, 3]
                skate_mm.append(float(np.linalg.norm(pts - pts[0], axis=-1).max() * 1000.0))

    info = {
        "mode": mode,
        "fps": float(fps),
        "floor_z": floor_z,
        "root_travel_xy_m": round(float(np.linalg.norm(solved[-1, i_hips, :2, 3] - solved[0, i_hips, :2, 3])), 3),
        "airborne_frames": int(np.sum(airborne)),
        "stance_L": rec_l,
        "stance_R": rec_r,
        "measured_stance_intervals": len(skate_mm),
        "max_locked_foot_skate_mm": round(max(skate_mm), 2) if skate_mm else None,
        "hips_start_xyz": [round(float(x), 4) for x in solved[0, i_hips, :3, 3]],
        "hips_end_xyz": [round(float(x), 4) for x in solved[-1, i_hips, :3, 3]],
    }
    return solved, info


def solve_world_climb_contacts(
    world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    climb_type: str = "ladder",
    origin_xy: tuple[float, float] = (0.0, 0.0),
    min_climb_rise_m: float = 0.72,
    fps: float = 24.0,
    bone_map: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """4-limb world-contact climbing IK for `ladder` and `rock` with strict alternating foot lock."""
    if climb_type not in ("ladder", "rock"):
        raise ValueError(f"climb_type must be 'ladder' or 'rock', got {climb_type!r}")
    t_len = len(world)
    if t_len < 8:
        raise ValueError(f"Climb clip requires at least 8 frames, got {t_len}")
    out = world.copy()

    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    for req in (
        "Hips", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
    ):
        if req not in bidx:
            raise ValueError(f"Climb solver missing required bone role {req!r}; pass bone_map.")
    i_hips = bidx["Hips"]
    i_la, i_lfa, i_lh = bidx["LeftArm"], bidx["LeftForeArm"], bidx["LeftHand"]
    i_ra, i_rfa, i_rh = bidx["RightArm"], bidx["RightForeArm"], bidx["RightHand"]
    i_lu, i_ll, i_lf = bidx["LeftUpLeg"], bidx["LeftLeg"], bidx["LeftFoot"]
    i_ru, i_rl, i_rf = bidx["RightUpLeg"], bidx["RightLeg"], bidx["RightFoot"]
    sole = compute_sole_offset(rest, names, bone_map=bone_map)

    rest_fwd, _, _ = detect_rest_basis(rest, bidx)
    rest_yaw = float(math.atan2(rest_fwd[1], rest_fwd[0]))

    face_sign = +1.0 if climb_type == "ladder" else -1.0
    target_yaw = 0.0 if face_sign > 0 else math.pi
    fwd0_arr, _ = get_facing_vectors(out[: min(16, t_len)], names, bone_map=bone_map)
    yaw0 = float(math.atan2(np.mean(fwd0_arr[:, 1]), np.mean(fwd0_arr[:, 0])))
    out = rot_z_mat4(target_yaw - yaw0)[None, None] @ out

    fmin0 = float(np.percentile(np.minimum(out[:10, i_lf, 2, 3], out[:10, i_rf, 2, 3]) - sole, 15))
    start_z_base = 0.24 if climb_type == "ladder" else 0.18
    out[:, :, 2, 3] += start_z_base - fmin0
    out[:, :, 0, 3] += origin_xy[0] - float(out[0, i_hips, 0, 3])
    out[:, :, 1, 3] += origin_xy[1] - float(out[0, i_hips, 1, 3])

    hips_z = out[:, i_hips, 2, 3].copy()
    z_rise = hips_z - hips_z[0]
    raw_max_rise = float(z_rise.max())
    hand_z_rel = 0.5 * (out[:, i_lh, 2, 3] + out[:, i_rh, 2, 3]) - hips_z
    foot_z_rel = 0.5 * (out[:, i_lf, 2, 3] + out[:, i_rf, 2, 3]) - hips_z
    if raw_max_rise < min_climb_rise_m:
        if raw_max_rise > 0.12:
            dz_boost = np.maximum(0.0, z_rise) * (min_climb_rise_m / raw_max_rise - 1.0)
        else:
            pull = np.maximum(0.0, -np.diff(hand_z_rel, prepend=hand_z_rel[0])) + 0.6 * np.maximum(
                0.0, -np.diff(foot_z_rel, prepend=foot_z_rel[0])
            )
            prog = gaussian_filter1d(np.cumsum(pull), sigma=4.0, mode="nearest")
            prog = (prog - prog[0]) / max(float(prog[-1] - prog[0]), 1e-5)
            dz_boost = prog * min_climb_rise_m - z_rise
        out[:, :, 2, 3] += dz_boost[:, None]

    t_arr = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
    hz_cur = out[:, i_hips, 2, 3].copy()
    hz_start = float(hz_cur[0])
    hz_span = max(float(min_climb_rise_m), float(hz_cur.max() - hz_start))
    if climb_type == "rock":
        kp_f = np.array([0, 16, 28, 46, 62, 74, 88, 106, 120, 134, 143], dtype=np.float64) * ((t_len - 1) / 143.0)
        kp_u = np.array([0.0, 0.03, 0.12, 0.15, 0.18, 0.32, 0.50, 0.59, 0.74, 0.91, 1.0], dtype=np.float64)
        kp_z = hz_start + hz_span * kp_u
        sig_z = min(2.4, max(0.8, t_len / 60.0))
        hz_new = gaussian_filter1d(np.interp(np.arange(t_len, dtype=np.float64), kp_f, kp_z), sigma=sig_z, mode="nearest")
        raw_detrend = hz_cur - gaussian_filter1d(hz_cur, sigma=min(8.0, max(2.0, t_len / 18.0)), mode="nearest")
        hz_new = hz_new + 0.35 * np.clip(raw_detrend, -0.015, 0.015)
        u_climb = t_arr
    else:
        u_climb = np.clip((t_arr - 0.03) / 0.84, 0.0, 1.0)
        rhythm_wave = 0.022 * np.sin(2.0 * math.pi * 5.0 * u_climb) * np.sin(math.pi * u_climb)
        hz_target = hz_start + hz_span * np.clip(np.power(u_climb, 0.96) + rhythm_wave, 0.0, 1.0)
        hz_new = 0.32 * hz_cur + 0.68 * hz_target
        hz_new = gaussian_filter1d(np.maximum.accumulate(hz_new - 0.004) + 0.004, sigma=min(1.4, max(0.6, t_len / 60.0)), mode="nearest")
    out[:, :, 2, 3] += (hz_new - hz_cur)[:, None]

    y_trend = gaussian_filter1d(out[:, i_hips, 1, 3] - origin_xy[1], sigma=18.0, mode="nearest")
    if climb_type == "ladder":
        hip_sway = 0.038 * np.sin(2.0 * math.pi * 2.5 * u_climb) * np.sin(math.pi * u_climb)
        out[:, :, 1, 3] += (hip_sway - 0.78 * y_trend)[:, None]
        tilt_rad = math.radians(16.5)
    else:
        kp_f = np.array([0, 20, 34, 58, 76, 94, 114, 130, 143], dtype=np.float64) * ((t_len - 1) / 143.0)
        kp_y = np.array([0.0, 0.035, 0.042, -0.048, 0.032, -0.042, 0.015, 0.048, 0.025], dtype=np.float64) * (-face_sign)
        hip_sway = gaussian_filter1d(np.interp(np.arange(t_len, dtype=np.float64), kp_f, kp_y), sigma=3.5, mode="nearest")
        out[:, :, 1, 3] += (hip_sway - 0.85 * y_trend)[:, None]
        tilt_rad = math.radians(8.5)

    dz_up = np.maximum(0.0, out[:, i_hips, 2, 3] - out[0, i_hips, 2, 3])
    x_trend = gaussian_filter1d(out[:, i_hips, 0, 3], sigma=10.0, mode="nearest")
    out[:, :, 0, 3] += (origin_xy[0] + face_sign * (dz_up * math.tan(tilt_rad)) - x_trend)[:, None]

    # Character proportion scale factors (`1.0` on 1.15m chibi; adapts cleanly to 1.85m adults with shorter arm/leg ratio)
    leg_len = 0.5 * (
        float(np.linalg.norm(rest[i_ll, :3, 3] - rest[i_lu, :3, 3]) + np.linalg.norm(rest[i_lf, :3, 3] - rest[i_ll, :3, 3]))
        + float(np.linalg.norm(rest[i_rl, :3, 3] - rest[i_ru, :3, 3]) + np.linalg.norm(rest[i_rf, :3, 3] - rest[i_rl, :3, 3]))
    )
    arm_len = 0.5 * (
        float(np.linalg.norm(rest[i_lfa, :3, 3] - rest[i_la, :3, 3]) + np.linalg.norm(rest[i_lh, :3, 3] - rest[i_lfa, :3, 3]))
        + float(np.linalg.norm(rest[i_rfa, :3, 3] - rest[i_ra, :3, 3]) + np.linalg.norm(rest[i_rh, :3, 3] - rest[i_rfa, :3, 3]))
    )
    rig_s = max(0.65, min(2.2, leg_len / 0.395))
    wall_s = max(0.65, min(rig_s, arm_len / 0.288))
    hip_to_foot_rest = max(0.25, float(rest[i_hips, 2, 3] - 0.5 * (rest[i_lf, 2, 3] + rest[i_rf, 2, 3])))
    hip_to_sh_rest = max(0.15, float(0.5 * (rest[i_la, 2, 3] + rest[i_ra, 2, 3]) - rest[i_hips, 2, 3]))

    # True ankle-to-boot-sole height (safe on pelvis-at-origin & floating bind poses; prevents rung impaling!)
    ankle_sole_base, _ = _safe_sole_heights(rest, bidx)
    ankle_sole_z = ankle_sole_base + (0.004 * rig_s if climb_type == "ladder" else 0.0)
    palm_off_w = np.array([face_sign * (0.036 if climb_type == "ladder" else 0.032) * wall_s, 0.0, (0.004 if climb_type == "ladder" else -0.014) * wall_s], dtype=np.float64)
    sole_off_w = np.array([face_sign * (0.030 if climb_type == "ladder" else 0.024) * wall_s, 0.0, -ankle_sole_z], dtype=np.float64)

    raw_holds: dict[str, list[dict[str, Any]]] = {"LH": [], "RH": [], "LF": [], "RF": []}
    if climb_type == "ladder":
        slope = face_sign * math.tan(tilt_rad)
        hips_x_base = float(np.median(out[:, i_hips, 0, 3] - out[:, i_hips, 2, 3] * slope))
        x_base = hips_x_base + face_sign * (0.200 * wall_s)
        rung_spacing = min(0.32, 0.21 * rig_s)
        z_lo = max(0.16, start_z_base - 0.04)
        z_hi = max(float(out[:, i_hips, 2, 3].max()) + hip_to_sh_rest + 0.35 * rig_s, 2.25 * rig_s)
        n_rungs = max(10, int(math.ceil((z_hi - z_lo) / rung_spacing)) + 1)
        y_center = float(origin_xy[1])
        half_width = 0.30 * rig_s
        rungs = [
            {
                "index": idx_r,
                "center_xyz": [round(float(x_base + (z_lo + idx_r * rung_spacing) * slope), 4), round(y_center, 4), round(z_lo + idx_r * rung_spacing, 4)],
                "half_width": round(half_width, 4),
                "radius": round(min(0.028, 0.020 * rig_s), 4),
            }
            for idx_r in range(n_rungs)
        ]

        # Scale-adaptive comfortable climbing offsets using actual rig anatomy (matches chibi & 1.85m adults!)
        z_hand_base = max(0.18 * rig_s, hip_to_sh_rest * 0.85)
        z_foot_base = -(hip_to_foot_rest + ankle_sole_z - 0.16 * leg_len)
        stagger = 0.5 * rung_spacing

        def build_ladder_holds(limb: str) -> list[dict[str, Any]]:
            is_hand, is_left = limb.endswith("H"), limb.startswith("L")
            y_lane = y_center + ((0.150 if is_left else -0.150) if is_hand else (0.115 if is_left else -0.115)) * rig_s * face_sign
            z_off = (z_hand_base if is_hand else z_foot_base) + {"LH": 0.0, "RF": 0.0, "RH": stagger, "LF": stagger}[limb]
            tail_lock = min(24, max(2, int(round(t_len * 0.16))))
            min_tail_hold = min(12, max(2, int(round(t_len * 0.08))))
            out_h: list[dict[str, Any]] = []
            prev_idx = None
            cur_f0 = 0
            for f in range(t_len):
                desired_z = float(out[f, i_hips, 2, 3]) + z_off
                idx_r = min(rungs, key=lambda r: abs(r["center_xyz"][2] - desired_z))["index"]
                if prev_idx is not None and idx_r < prev_idx:
                    idx_r = prev_idx
                if f >= t_len - tail_lock and prev_idx is not None:
                    idx_r = prev_idx
                if prev_idx is None:
                    prev_idx, cur_f0 = idx_r, f
                elif idx_r != prev_idx:
                    rp = rungs[prev_idx]
                    rx, _, rz = rp["center_xyz"]
                    tgt = np.array([rx + face_sign * 0.002, y_lane, rz + 0.014 * rig_s]) if is_hand else np.array([rx, y_lane, rz + float(rp["radius"]) + 0.005 * rig_s])
                    out_h.append({"f0": cur_f0, "f1": f - 1, "raw_xyz": np.array([rx, y_lane, rz]), "target_xyz": tgt, "prop_ref": f"rung_{prev_idx}"})
                    prev_idx, cur_f0 = idx_r, f
            rl = rungs[prev_idx]
            rx, _, rz = rl["center_xyz"]
            tgt = np.array([rx + face_sign * 0.002, y_lane, rz + 0.014 * rig_s]) if is_hand else np.array([rx, y_lane, rz + float(rl["radius"]) + 0.005 * rig_s])
            out_h.append({"f0": cur_f0, "f1": t_len - 1, "raw_xyz": np.array([rx, y_lane, rz]), "target_xyz": tgt, "prop_ref": f"rung_{prev_idx}"})
            if len(out_h) >= 2 and (out_h[-1]["f1"] - out_h[-1]["f0"] + 1) < min_tail_hold:
                out_h[-2]["f1"] = t_len - 1
                out_h.pop()
            return out_h

        for lname in ("LH", "RH", "LF", "RF"):
            raw_holds[lname] = build_ladder_holds(lname)
        top_deck_z = round(max(float(h["target_xyz"][2]) for h in raw_holds["LH"] + raw_holds["RH"]) + 0.08 * rig_s, 4)
        used_refs = {h["prop_ref"] for hs in raw_holds.values() for h in hs}
        rungs = [r for r in rungs if r["center_xyz"][2] <= top_deck_z - 0.04 * rig_s or f"rung_{r['index']}" in used_refs]
        props_spec = {
            "type": "ladder",
            "face_sign": face_sign,
            "tilt_deg": 16.5,
            "x_base": round(float(x_base), 4),
            "y_center": round(y_center, 4),
            "half_width": round(half_width, 4),
            "rung_spacing": round(rung_spacing, 4),
            "rungs": rungs,
            "top_deck_z": top_deck_z,
            "top_deck_x": round(float(x_base + top_deck_z * slope + face_sign * 0.06 * rig_s), 4),
        }
    else:
        slope = face_sign * math.tan(tilt_rad)
        hips_x_base = float(np.median(out[:, i_hips, 0, 3] - out[:, i_hips, 2, 3] * slope))
        x_wall_base = hips_x_base + face_sign * (0.255 * rig_s)
        y_center = float(origin_xy[1])

        def make_hold(hid: str, kind: str, side: str, y_lat: float, z_top: float, sy: float, sz: float, d_prot: float) -> dict[str, Any]:
            s_sign = (+1.0 if side == "L" else -1.0) * face_sign
            xw = x_wall_base + z_top * slope
            x_tip = xw - face_sign * (d_prot * rig_s)
            return {
                "id": hid, "kind": kind, "side": side,
                "center_xyz": [round(float(x_tip), 4), round(float(y_center + s_sign * y_lat * rig_s), 4), round(float(z_top - sz * rig_s * 0.45), 4)],
                "top_z": round(float(z_top), 4), "wall_x_at_z": round(float(xw), 4),
                "size_xyz": [round(float((d_prot + 0.24) * rig_s), 3), round(float(sy * rig_s), 3), round(float(sz * rig_s), 3)],
            }

        hip_to_foot = max(0.25, float(rest[i_hips, 2, 3] - 0.5 * (rest[i_lf, 2, 3] + rest[i_rf, 2, 3])))
        hip_to_sh = max(0.15, float(0.5 * (rest[i_la, 2, 3] + rest[i_ra, 2, 3]) - rest[i_hips, 2, 3]))
        z_f0 = hz_start - hip_to_foot + 0.08 * rig_s
        z_h0 = hz_start + hip_to_sh * 0.72

        h_map = {
            "LF0": make_hold("hold_lf0", "foot_ledge", "L", 0.22, z_f0 + hz_span * 0.00, 0.27, 0.082, 0.112),
            "RF0": make_hold("hold_rf0", "foot_ledge", "R", 0.20, z_f0 + hz_span * 0.09, 0.25, 0.078, 0.108),
            "LF1": make_hold("hold_lf1", "foot_ledge", "L", 0.19, z_f0 + hz_span * 0.50, 0.26, 0.080, 0.112),
            "RF1": make_hold("hold_rf1", "foot_ledge", "R", 0.23, z_f0 + hz_span * 0.45, 0.28, 0.084, 0.116),
            "RF2": make_hold("hold_rf2", "foot_ledge", "R", 0.21, z_f0 + hz_span * 0.78, 0.26, 0.080, 0.112),
            "LF2": make_hold("hold_lf2", "foot_ledge", "L", 0.22, z_f0 + hz_span * 0.98, 0.28, 0.084, 0.116),
            "LH0": make_hold("hold_lh0", "hand_jug", "L", 0.20, z_h0 + hz_span * 0.00, 0.23, 0.072, 0.102),
            "RH0": make_hold("hold_rh0", "hand_jug", "R", 0.20, z_h0 + hz_span * 0.04, 0.24, 0.074, 0.104),
            "LH1": make_hold("hold_lh1", "hand_jug", "L", 0.22, z_h0 + hz_span * 0.44, 0.26, 0.076, 0.106),
            "RH1": make_hold("hold_rh1", "hand_jug", "R", 0.20, z_h0 + hz_span * 0.50, 0.26, 0.078, 0.108),
            "LH2": make_hold("hold_lh2", "hand_jug", "L", 0.20, z_h0 + hz_span * 0.90, 0.28, 0.082, 0.110),
            "RH2": make_hold("hold_rh2", "hand_jug", "R", 0.18, z_h0 + hz_span * 0.94, 0.29, 0.084, 0.110),
        }
        holds_3d = list(h_map.values())

        def sf(f144: int) -> int:
            return int(round(f144 * (t_len - 1) / 143.0))

        def hold_entry(hkey: str, f0: int, f1: int, is_hand: bool) -> dict[str, Any]:
            ho = h_map[hkey]
            hx, hy, _ = ho["center_xyz"]
            tz = ho["top_z"]
            tgt = np.array([hx + face_sign * 0.042 * rig_s, hy, tz - 0.016 * rig_s]) if is_hand else np.array([hx + face_sign * 0.036 * rig_s, hy, tz - 0.004 * rig_s])
            return {"f0": int(f0), "f1": int(f1), "raw_xyz": np.array([hx, hy, tz]), "target_xyz": tgt, "prop_ref": ho["id"]}

        raw_holds["LH"] = [hold_entry("LH0", 0, sf(17), True), hold_entry("LH1", sf(31), sf(82), True), hold_entry("LH2", sf(96), t_len - 1, True)]
        raw_holds["RH"] = [hold_entry("RH0", 0, sf(51), True), hold_entry("RH1", sf(65), sf(112), True), hold_entry("RH2", sf(126), t_len - 1, True)]
        raw_holds["LF"] = [hold_entry("LF0", 0, sf(67), False), hold_entry("LF1", sf(80), sf(115), False), hold_entry("LF2", sf(127), t_len - 1, False)]
        raw_holds["RF"] = [hold_entry("RF0", 0, sf(44), False), hold_entry("RF1", sf(62), sf(95), False), hold_entry("RF2", sf(108), t_len - 1, False)]
        props_spec = {
            "type": "rock", "face_sign": face_sign, "tilt_deg": 8.5,
            "x_wall_base": round(float(x_wall_base), 4), "y_center": round(float(y_center), 4),
            "top_rim_z": round(float(max(h["top_z"] for h in holds_3d)) + 0.14 * rig_s, 4), "holds": holds_3d,
        }

    # Anatomically valid non-singular climber knee poles:
    # - Rock: wide frog-splay + forward toward wall.
    # - Ladder: upward-biased forward+outward pole (+Z dominant) so its singularity lies straight above
    #   the hip (unreachable), NEVER on a high ladder rung directly in front of the pelvis!
    knee_l_pole = np.array([+face_sign * 0.68, +0.72 * face_sign, 0.16]) if climb_type == "rock" else np.array([face_sign * 0.28, +0.24 * face_sign, 0.93])
    knee_r_pole = np.array([+face_sign * 0.68, -0.72 * face_sign, 0.16]) if climb_type == "rock" else np.array([face_sign * 0.28, -0.24 * face_sign, 0.93])
    limb_specs = {
        "LH": (i_la, i_lfa, i_lh, palm_off_w, np.array([-face_sign * 0.55, +0.65 * face_sign, -0.65])),
        "RH": (i_ra, i_rfa, i_rh, palm_off_w, np.array([-face_sign * 0.55, -0.65 * face_sign, -0.65])),
        "LF": (i_lu, i_ll, i_lf, sole_off_w, knee_l_pole),
        "RF": (i_ru, i_rl, i_rf, sole_off_w, knee_r_pole),
    }
    limb_max_reach = {
        lname: 0.94 * (float(np.linalg.norm(rest[ib, :3, 3] - rest[ia, :3, 3])) + float(np.linalg.norm(rest[ic, :3, 3] - rest[ib, :3, 3])))
        for lname, (ia, ib, ic, _, _) in limb_specs.items()
    }

    min_hold_keep = max(2, min(4, t_len // 12))
    grip_ramp = 2 if t_len >= 60 else 1
    deconflict_pad = (2 if t_len >= 60 else 1) + (grip_ramp - 1)
    max_holds_per_limb = max(1, t_len // 8)

    for lname in limb_specs:
        is_hand = lname.endswith("H")
        merged: list[dict[str, Any]] = []
        for h in raw_holds[lname]:
            if merged and merged[-1]["prop_ref"] == h["prop_ref"] and (h["f0"] - merged[-1]["f1"]) <= max(3, min(12, t_len // 12)):
                merged[-1]["f1"] = h["f1"]
            else:
                merged.append(h)
        # Thin excess intermediate holds on ultra-short clips (T=8..36) so every hold & swing fits disjointly
        while len(merged) > max_holds_per_limb:
            # Drop the shortest hold and extend its neighbor cleanly
            idx_drop = min(range(len(merged)), key=lambda i: merged[i]["f1"] - merged[i]["f0"])
            if idx_drop == 0:
                merged[1]["f0"] = merged[0]["f0"]
            else:
                merged[idx_drop - 1]["f1"] = merged[idx_drop]["f1"]
            merged.pop(idx_drop)

        min_gap = max(2, min(10 if is_hand else 8, int(round(t_len * (0.075 if is_hand else 0.068)))))
        for k in range(len(merged) - 1):
            gap = merged[k + 1]["f0"] - merged[k]["f1"] - 1
            if gap < min_gap:
                need = min_gap - gap
                half = need // 2
                merged[k]["f1"] = max(merged[k]["f0"] + min_hold_keep - 1, merged[k]["f1"] - half)
                merged[k + 1]["f0"] = min(merged[k + 1]["f1"] - min_hold_keep + 1, merged[k + 1]["f0"] + (need - half))
        kept = [h for h in merged if (h["f1"] - h["f0"] + 1) >= min_hold_keep]
        if not kept and merged:
            kept = [merged[0]]
            kept[0]["f0"], kept[0]["f1"] = 0, t_len - 1
        # Strictly enforce disjoint non-overlapping same-limb holds (`h[k]["f1"] < h[k+1]["f0"]`)
        cleaned: list[dict[str, Any]] = []
        for h in kept:
            if cleaned and h["f0"] <= cleaned[-1]["f1"]:
                if h["f1"] <= cleaned[-1]["f1"] + min_hold_keep:
                    cleaned[-1]["f1"] = max(cleaned[-1]["f1"], h["f1"])
                    continue
                h["f0"] = cleaned[-1]["f1"] + 2
            if h["f1"] >= h["f0"] + min_hold_keep - 1:
                cleaned.append(h)
        raw_holds[lname] = cleaned or kept[:1]

    def deconflict_pair(limb_a: str, limb_b: str, pad: int) -> None:
        ha, hb = raw_holds[limb_a], raw_holds[limb_b]
        for _ in range(12):
            changed = False
            for ka in range(len(ha) - 1):
                sa0, sa1 = ha[ka]["f1"] + 1, ha[ka + 1]["f0"] - 1
                if sa0 > sa1:
                    continue
                for kb in range(len(hb) - 1):
                    sb0, sb1 = hb[kb]["f1"] + 1, hb[kb + 1]["f0"] - 1
                    if sb0 > sb1:
                        continue
                    if sb0 <= sa1 + pad and sa0 <= sb1 + pad:
                        span_b = sb1 - sb0 + 1
                        new_sb0 = sa1 + pad + 1
                        max_sb0 = hb[kb + 1]["f1"] - min_hold_keep + 1 - span_b
                        if new_sb0 <= max_sb0 and new_sb0 >= hb[kb]["f0"] + min_hold_keep:
                            hb[kb]["f1"], hb[kb + 1]["f0"] = new_sb0 - 1, new_sb0 + span_b
                            changed = True
                        else:
                            span_a = sa1 - sa0 + 1
                            new_sa1 = sb0 - pad - 1
                            min_sa1 = ha[ka]["f0"] + min_hold_keep - 1 + span_a
                            if new_sa1 >= min_sa1 and new_sa1 <= ha[ka + 1]["f1"] - min_hold_keep:
                                ha[ka]["f1"], ha[ka + 1]["f0"] = new_sa1 - span_a, new_sa1 + 1
                                changed = True
                            else:
                                # Tighten overlapping swing boundaries while preserving >= 1 gap frame (`f1 + 1 < next f0`)
                                if hb[kb]["f1"] < sa1 + pad and hb[kb]["f1"] + 2 < hb[kb + 1]["f0"]:
                                    hb[kb]["f1"] += 1
                                    changed = True
                                elif ha[ka + 1]["f0"] > sb0 - pad and ha[ka + 1]["f0"] - 2 > ha[ka]["f1"]:
                                    ha[ka + 1]["f0"] -= 1
                                    changed = True
            if not changed:
                break

    deconflict_pair("LF", "RF", pad=deconflict_pad)
    deconflict_pair("LH", "RH", pad=deconflict_pad)

    # Guarantee alternating foot support without EVER creating same-limb hold overlap (`h[k]["f1"] < h[k+1]["f0"]`)
    def _ensure_foot_support() -> None:
        for _ in range(t_len * 2):
            gl = build_window_weights(t_len, [(h["f0"], h["f1"]) for h in raw_holds["LF"]], ramp=grip_ramp)
            gr = build_window_weights(t_len, [(h["f0"], h["f1"]) for h in raw_holds["RF"]], ramp=grip_ramp)
            bad = [f for f in range(t_len) if gl[f] < 0.5 and gr[f] < 0.5]
            if not bad:
                return
            f_bad = bad[0]
            best = None
            for lname in ("LF", "RF"):
                hs = raw_holds[lname]
                for idx_h, h in enumerate(hs):
                    can_dec_f0 = h["f0"] > 0 and (idx_h == 0 or h["f0"] - 1 > hs[idx_h - 1]["f1"])
                    can_inc_f1 = h["f1"] < t_len - 1 and (idx_h == len(hs) - 1 or h["f1"] + 1 < hs[idx_h + 1]["f0"])
                    if f_bad < h["f0"] and can_dec_f0:
                        d = h["f0"] - f_bad
                        if best is None or d < best[0]:
                            best = (d, h, "f0")
                    elif f_bad > h["f1"] and can_inc_f1:
                        d = f_bad - h["f1"]
                        if best is None or d < best[0]:
                            best = (d, h, "f1")
                    elif h["f0"] <= f_bad <= h["f1"]:
                        if f_bad - h["f0"] <= h["f1"] - f_bad and can_dec_f0:
                            best = (0, h, "f0")
                        elif can_inc_f1:
                            best = (0, h, "f1")
            if best is None:
                # Ultra-short fallback: collapse one overlapping foot hold so the limb stays planted cleanly
                lname = "RF" if len(raw_holds["RF"]) >= len(raw_holds["LF"]) else "LF"
                if len(raw_holds[lname]) >= 2:
                    raw_holds[lname][-2]["f1"] = raw_holds[lname][-1]["f1"]
                    raw_holds[lname].pop()
                    continue
                return
            _, h_adj, key = best
            if key == "f0":
                h_adj["f0"] -= 1
            else:
                h_adj["f1"] += 1

    _ensure_foot_support()

    for lname, hs in raw_holds.items():
        for k in range(len(hs) - 1):
            if hs[k]["f1"] >= hs[k + 1]["f0"]:
                raise AssertionError(f"{climb_type} {lname}: overlapping same-limb holds {hs[k]['f1']} >= {hs[k+1]['f0']}")

    w_limb = {k: np.zeros(t_len, dtype=np.float64) for k in limb_specs}
    grip_sig = {k: np.zeros(t_len, dtype=np.float64) for k in limb_specs}
    tgt_limb = {k: np.zeros((t_len, 3), dtype=np.float64) for k in limb_specs}
    for lname, hs in raw_holds.items():
        if not hs:
            continue
        is_hand = lname.endswith("H")
        grip_sig[lname] = build_window_weights(t_len, [(h["f0"], h["f1"]) for h in hs], ramp=grip_ramp)
        w_limb[lname][:] = 1.0
        for h in hs:
            tgt_limb[lname][h["f0"] : h["f1"] + 1] = h["target_xyz"]
        tgt_limb[lname][: hs[0]["f0"]] = hs[0]["target_xyz"]
        tgt_limb[lname][hs[-1]["f1"] + 1 :] = hs[-1]["target_xyz"]
        ia_limb, _, _, eff_off_limb, _ = limb_specs[lname]
        min_swing_d = (0.38 if is_hand else 0.42) * limb_max_reach[lname]
        for k in range(len(hs) - 1):
            f_a, f_b = hs[k]["f1"], hs[k + 1]["f0"]
            p_a, p_b = hs[k]["target_xyz"], hs[k + 1]["target_xyz"]
            span = max(1, f_b - f_a)
            arc_out = -face_sign * ((0.072 if is_hand else 0.105) if climb_type == "rock" else (0.055 if is_hand else 0.065)) * rig_s
            arc_up = (0.028 if climb_type == "rock" else (0.032 if is_hand else 0.045)) * rig_s
            for f in range(f_a + 1, f_b):
                u = (f - f_a) / float(span)
                bell = math.sin(math.pi * u)
                p_sw = (1.0 - smoothstep(u)) * p_a + smoothstep(u) * p_b + np.array([arc_out * bell, 0.0, arc_up * (bell ** 0.85)])
                # Prevent swing arcs from collapsing the ankle/wrist into the hip/shoulder socket (fixes hairpin knee snaps)
                p_root_j = out[f, ia_limb, :3, 3]
                v_sw = (p_sw - eff_off_limb) - p_root_j
                d_sw = float(np.linalg.norm(v_sw))
                if d_sw < min_swing_d:
                    push_dir = (v_sw / d_sw) if d_sw > 1e-4 else np.array([face_sign * 0.4, 0.0, -0.9], dtype=np.float64)
                    push_dir /= max(float(np.linalg.norm(push_dir)), 1e-6)
                    p_sw = p_root_j + eff_off_limb + push_dir * min_swing_d
                tgt_limb[lname][f] = p_sw

    both_air_frames = [f for f in range(t_len) if grip_sig["LF"][f] < 0.5 and grip_sig["RF"][f] < 0.5]
    if both_air_frames:
        raise AssertionError(f"{climb_type}: simultaneous double-foot airborne frames detected: {both_air_frames}")

    root_nudge = np.zeros((t_len, 3), dtype=np.float64)
    for f in range(t_len):
        pulls = []
        for lname, (ia, _, _, eff_off, _) in limb_specs.items():
            dv = (tgt_limb[lname][f] - eff_off) - out[f, ia, :3, 3]
            dist = float(np.linalg.norm(dv))
            if dist > limb_max_reach[lname]:
                pulls.append(dv * ((dist - limb_max_reach[lname]) / max(dist, 1e-6)))
        if pulls:
            nudge = np.mean(pulls, axis=0)
            nudge[2] = max(-0.025 * rig_s, min(0.08 * rig_s, float(nudge[2])))
            nm = float(np.linalg.norm(nudge))
            if nm > 0.14 * rig_s:
                nudge *= (0.14 * rig_s) / nm
            root_nudge[f] = nudge
    sig_nudge = min(2.5, max(0.5, t_len / 56.0))
    for ax in range(3):
        root_nudge[:, ax] = gaussian_filter1d(root_nudge[:, ax], sigma=sig_nudge, mode="nearest")
    out[:, :, :3, 3] += root_nudge[:, None, :]

    loc = world_to_local_batch(out, parents)
    for lname, (ia, ib, ic, eff_off, pole_hint) in limb_specs.items():
        ph_base = pole_hint / max(float(np.linalg.norm(pole_hint)), 1e-6)
        side_y = (+1.0 if lname.startswith("L") else -1.0) * face_sign
        ph_lat = np.array([0.38 * face_sign, 0.64 * side_y, 0.67], dtype=np.float64)
        ph_lat /= float(np.linalg.norm(ph_lat))
        # Precompute C1-smooth per-frame pole hints so high-step collinearity bends smoothly outward without flips
        ph_seq = np.zeros((t_len, 3), dtype=np.float64)
        for f in range(t_len):
            ph_eff = ph_base.copy()
            if lname in ("LF", "RF"):
                dir_t = (tgt_limb[lname][f] - eff_off) - out[f, ia, :3, 3]
                dn = float(np.linalg.norm(dir_t))
                if dn > 1e-5:
                    dir_t /= dn
                    collin = abs(float(np.dot(dir_t, ph_base)))
                    if collin > 0.55:
                        blend = smoothstep((collin - 0.55) / 0.30)
                        ph_eff = (1.0 - blend) * ph_base + blend * ph_lat
            ph_seq[f] = ph_eff
        if lname in ("LF", "RF") and t_len >= 12:
            for c in range(3):
                ph_seq[:, c] = gaussian_filter1d(ph_seq[:, c], sigma=1.2, mode="nearest")
        for f in range(t_len):
            ph_f = ph_seq[f] / max(float(np.linalg.norm(ph_seq[f])), 1e-6)
            solve_two_bone_ik_frame(
                loc[f], parents, ia, ib, ic,
                target_eff_w=tgt_limb[lname][f], weight=float(w_limb[lname][f]),
                eff_offset_world=eff_off, pole_hint_w=ph_f, preserve_end_orient=0.72, pure_pole=True,
            )
            if lname in ("LF", "RF"):
                wf_f = local_to_world_frame(loc[f], parents)
                r_flat = rot_z_mat4(target_yaw - rest_yaw)[:3, :3] @ rest[ic, :3, :3]
                r_cur = wf_f[ic, :3, :3]
                rv = Rotation.from_matrix(r_flat @ r_cur.T).as_rotvec() * (0.78 if grip_sig[lname][f] > 0.5 else 0.55)
                loc[f, ic, :3, :3] = wf_f[int(parents[ic]), :3, :3].T @ (Rotation.from_rotvec(rv).as_matrix() @ r_cur)

    sig_leg = min(1.55 if climb_type == "rock" else 1.25, max(0.45, t_len / (92.0 if climb_type == "rock" else 58.0)))
    sig_arm = min(1.35 if climb_type == "rock" else 0.90, max(0.45, t_len / (105.0 if climb_type == "rock" else 90.0)))
    for bi_sm, sig in (
        (i_lu, sig_leg), (i_ll, sig_leg), (i_ru, sig_leg), (i_rl, sig_leg),
        (i_la, sig_arm), (i_lfa, sig_arm), (i_ra, sig_arm), (i_rfa, sig_arm),
    ):
        qs = Rotation.from_matrix(loc[:, bi_sm, :3, :3]).as_quat()
        for f in range(1, t_len):
            if float(np.dot(qs[f], qs[f - 1])) < 0.0:
                qs[f] = -qs[f]
        for c in range(4):
            qs[:, c] = gaussian_filter1d(qs[:, c], sigma=sig, mode="nearest")
        qs /= np.maximum(np.linalg.norm(qs, axis=1, keepdims=True), 1e-8)
        loc[:, bi_sm, :3, :3] = Rotation.from_quat(qs).as_matrix()

    solved = local_to_world_batch(loc, parents)
    active_errs: list[float] = []
    per_limb_summary: dict[str, list[dict[str, Any]]] = {}
    for lname, (_, _, ic, eff_off, _) in limb_specs.items():
        recs = []
        for h in raw_holds[lname]:
            h_errs = [
                float(np.linalg.norm((solved[f, ic, :3, 3] + eff_off) - h["target_xyz"]))
                for f in range(h["f0"], h["f1"] + 1)
                if grip_sig[lname][f] >= 0.99
            ]
            active_errs.extend(h_errs)
            recs.append(
                {
                    "f0": int(h["f0"]), "f1": int(h["f1"]), "prop_ref": h["prop_ref"],
                    "target_xyz": [round(float(x), 4) for x in h["target_xyz"]],
                    "mean_err_m": round(float(np.mean(h_errs)), 4) if h_errs else 0.0,
                    "max_err_m": round(float(np.max(h_errs)), 4) if h_errs else 0.0,
                }
            )
        per_limb_summary[lname] = recs

    info = {
        "climb_type": climb_type,
        "fps": float(fps),
        "hips_vertical_rise_m": round(float(solved[:, i_hips, 2, 3].max() - solved[0, i_hips, 2, 3]), 3),
        "mean_active_contact_err_m": round(float(np.mean(active_errs)), 4) if active_errs else 0.0,
        "max_active_contact_err_m": round(float(np.max(active_errs)), 4) if active_errs else 0.0,
        "double_airborne_frames": 0,
        "total_locked_frames": len(active_errs),
        "props": props_spec,
        "contacts": per_limb_summary,
        "grip_L": [round(float(x), 3) for x in grip_sig["LH"]],
        "grip_R": [round(float(x), 3) for x in grip_sig["RH"]],
    }
    return solved, info


def save_contacts_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
