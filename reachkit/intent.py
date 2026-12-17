"""Cross-proportion intent-directed anchor & hybrid 10-finger retargeting solver.

Solves stylized proportion mismatches (e.g., 1.70 m human actor -> compact or stylized rigs
with shorter arm reach or larger head) by separating whole-body mocap groove from
beat-level anatomical intent anchors (`intent.json`):
  1. Target-character anatomical frames (`head`, `chest`, `hips`).
  2. Automatic cooperative clavicle shrug & forward protraction + subtle head/spine lean.
  3. C1-smooth skull/face and bilateral palm-center (`Pass 2b`) clearance guards, plus
     optional stylized silhouette clearance (`outfit_clearance=True`).
  4. Hybrid 10-finger fusion combining Cropped-ROI 3D hand tracking with microscope-verified
     gesture prototypes (`HAND_GESTURES`).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from reachkit.hands import HAND_GESTURES
from reachkit.kinematics import (
    add_world_translation,
    local_to_world_batch,
    local_to_world_frame,
    smoothstep,
    solve_two_bone_ik_frame,
    world_to_local_batch,
)
from reachkit.skeleton import detect_rest_basis, resolve_humanoid_bones


def beat_envelope(t: float, t0: float, t1: float, ramp_s: float = 0.14) -> float:
    """Smooth cubic-Hermite weight envelope (0..1) over [t0, t1]."""
    if t < t0 - ramp_s or t > t1 + ramp_s:
        return 0.0
    if t < t0:
        return smoothstep((t - (t0 - ramp_s)) / max(ramp_s, 1e-4))
    if t > t1:
        return smoothstep(((t1 + ramp_s) - t) / max(ramp_s, 1e-4))
    return 1.0


def _detect_head_up_axis(
    rest: np.ndarray,
    bidx: Mapping[str, int],
) -> tuple[int, float]:
    """Detect `(col_idx, sign)` of the head bone's anatomical up axis once from bind pose."""
    i_head, i_sp2 = bidx["Head"], bidx["Spine2"]
    v_ref = rest[i_head, :3, 3] - rest[i_sp2, :3, 3]
    vn = float(np.linalg.norm(v_ref))
    if vn <= 1e-4:
        return (1, 1.0)
    v_hat = v_ref / vn
    dots = [float(np.dot(rest[i_head, :3, c], v_hat)) for c in range(3)]
    best_col = max(range(3), key=lambda c: abs(dots[c]))
    return (best_col, 1.0 if dots[best_col] >= 0.0 else -1.0)


def get_body_landmark_frame(
    wf: np.ndarray,
    names: Sequence[str],
    frame_name: str,
    bone_map: Mapping[str, str] | None = None,
    head_up_axis: tuple[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(origin, fwd, left, up)` orthonormal basis in world coords for `head`, `chest`, or `hips`."""
    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    i_lu, i_ru = bidx["LeftUpLeg"], bidx["RightUpLeg"]
    i_la, i_ra = bidx["LeftArm"], bidx["RightArm"]
    i_head = bidx["Head"]
    i_sp2 = bidx["Spine2"]
    i_hips = bidx["Hips"]

    if frame_name == "head":
        if head_up_axis is not None:
            col, sgn = head_up_axis
            up = float(sgn) * wf[i_head, :3, int(col)].copy()
            up /= max(float(np.linalg.norm(up)), 1e-6)
        else:
            # Stateless fallback when caller didn't pre-detect head_up_axis from rest pose
            v_ref = wf[i_head, :3, 3] - wf[i_sp2, :3, 3]
            vn = float(np.linalg.norm(v_ref))
            up = wf[i_head, :3, 1].copy()
            up /= max(float(np.linalg.norm(up)), 1e-6)
            if vn > 1e-4:
                v_hat = v_ref / vn
                if float(np.dot(up, v_hat)) < 0.7:
                    best_col = max(range(3), key=lambda c: abs(float(np.dot(wf[i_head, :3, c], v_hat))))
                    cand = wf[i_head, :3, best_col].copy()
                    if float(np.dot(cand, v_hat)) < 0.0:
                        cand = -cand
                    up = cand / max(float(np.linalg.norm(cand)), 1e-6)
        sh_left = wf[i_la, :3, 3] - wf[i_ra, :3, 3]
        left = sh_left - np.dot(sh_left, up) * up
        left /= max(float(np.linalg.norm(left)), 1e-6)
        fwd = np.cross(left, up)
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        left = np.cross(up, fwd)
        origin = wf[i_head, :3, 3].copy() + 0.06 * up
        return origin, fwd, left, up
    if frame_name == "chest":
        sh_left = wf[i_la, :3, 3] - wf[i_ra, :3, 3]
        up = wf[i_head, :3, 3] - wf[i_sp2, :3, 3]
        up /= max(float(np.linalg.norm(up)), 1e-6)
        left = sh_left - np.dot(sh_left, up) * up
        left /= max(float(np.linalg.norm(left)), 1e-6)
        fwd = np.cross(left, up)
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        left = np.cross(up, fwd)
        origin = 0.5 * (wf[i_la, :3, 3] + wf[i_ra, :3, 3])
        return origin, fwd, left, up
    hip_left = wf[i_lu, :3, 3] - wf[i_ru, :3, 3]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = hip_left - np.dot(hip_left, up) * up
    left /= max(float(np.linalg.norm(left)), 1e-6)
    fwd = np.cross(left, up)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    return wf[i_hips, :3, 3].copy(), fwd, left, up


def resolve_anchor_world(
    wf: np.ndarray,
    names: Sequence[str],
    anchor_spec: dict[str, Any],
    bone_map: Mapping[str, str] | None = None,
    head_up_axis: tuple[int, float] | None = None,
) -> np.ndarray:
    """Resolve a target-character anatomical anchor (`frame`, `offset_flz`) into world XYZ."""
    frame = anchor_spec.get("frame", "head")
    off = anchor_spec.get("offset_flz", [0.14, 0.0, 0.0])
    orig, fwd, left, up = get_body_landmark_frame(wf, names, frame, bone_map=bone_map, head_up_axis=head_up_axis)
    return orig + float(off[0]) * fwd + float(off[1]) * left + float(off[2]) * up


def _box_weight(val: float, lo: float, hi: float, pad: float = 0.035) -> float:
    """C1-smooth 0..1 indicator for `val in [lo, hi]` with soft `pad` margins."""
    if val <= lo - pad or val >= hi + pad:
        return 0.0
    w_lo = smoothstep((val - (lo - pad)) / pad) if val < lo else 1.0
    w_hi = smoothstep(((hi + pad) - val) / pad) if val > hi else 1.0
    return w_lo * w_hi


def enforce_skull_and_chest_clearance(
    p_hand: np.ndarray,
    wf: np.ndarray,
    names: Sequence[str],
    min_face_clear_m: float = 0.162,
    side_sign: float = 0.0,
    outfit_clearance: bool = False,
    bone_map: Mapping[str, str] | None = None,
    head_up_axis: tuple[int, float] | None = None,
) -> np.ndarray:
    """C1-smooth clearance envelope for skull/face and (opt-in) stylized silhouette buffers."""
    orig, fwd, left, up = get_body_landmark_frame(wf, names, "head", bone_map=bone_map, head_up_axis=head_up_axis)
    p_out = p_hand.copy()

    # 1. Skull ellipsoid clearance honoring caller's `min_face_clear_m`
    skull_c = orig + 0.012 * fwd + 0.025 * up
    v = p_out - skull_c
    f_c, l_c, u_c = float(np.dot(v, fwd)), float(np.dot(v, left)), float(np.dot(v, up))
    rf = max(float(min_face_clear_m), 0.04)
    rl = rf + 0.030
    ru = rf + 0.014
    q = (f_c / rf) ** 2 + (l_c / rl) ** 2 + (u_c / ru) ** 2
    if q < 1.0:
        scale = 1.0 / max(math.sqrt(q), 1e-4)
        p_out = skull_c + (f_c * scale) * fwd + (l_c * scale) * left + (u_c * scale) * up
        if f_c > -0.04:
            p_out = p_out + 0.012 * fwd

    # 1b. Front-face / chin corridor scaled to `rf`
    v2 = p_out - skull_c
    f2, l2, u2 = float(np.dot(v2, fwd)), float(np.dot(v2, left)), float(np.dot(v2, up))
    f_front = rf + 0.032
    w_face = _box_weight(u2, -0.07, 0.14, 0.04) * _box_weight(l2, -0.13, 0.13, 0.04) * _box_weight(f2, -0.02, f_front, 0.04)
    if w_face > 1e-4 and f2 < f_front:
        p_out = p_out + (w_face * (f_front - f2)) * fwd

    if not outfit_clearance:
        return p_out

    # 1c. Opt-in side-hair lock exclusion zone (stylized anime hair)
    v3 = p_out - skull_c
    f3, l3, u3 = float(np.dot(v3, fwd)), float(np.dot(v3, left)), float(np.dot(v3, up))
    w_sh = _box_weight(u3, -0.14, 0.07, 0.04) * _box_weight(abs(l3), 0.11, 0.23, 0.04) * _box_weight(f3, -0.09, 0.165, 0.04)
    if w_sh > 1e-4 and f3 < 0.165:
        p_out = p_out + (w_sh * (0.165 - f3)) * fwd + (w_sh * 0.028 * (1.0 if l3 >= 0 else -1.0)) * left

    # 2. Opt-in upper-torso front clearance
    c_orig, c_fwd, c_left, c_up = get_body_landmark_frame(wf, names, "chest", bone_map=bone_map)
    vc = p_out - c_orig
    cf, cl, cu = float(np.dot(vc, c_fwd)), float(np.dot(vc, c_left)), float(np.dot(vc, c_up))
    w_col = _box_weight(cu, -0.07, 0.08, 0.035) * _box_weight(cl, -0.15, 0.15, 0.035) * _box_weight(cf, -0.05, 0.162, 0.035)
    if w_col > 1e-4 and cf < 0.162:
        p_out = p_out + (w_col * (0.162 - cf)) * c_fwd
    w_pch = _box_weight(cu, -0.29, -0.07, 0.04) * _box_weight(cl, -0.04, 0.22, 0.04) * _box_weight(cf, -0.06, 0.195, 0.04)
    if w_pch > 1e-4 and cf < 0.195:
        p_out = p_out + (w_pch * (0.195 - cf)) * c_fwd
    w_blt = _box_weight(cu, -0.28, -0.07, 0.04) * _box_weight(cl, -0.20, -0.04, 0.04) * _box_weight(cf, -0.06, 0.165, 0.04)
    if w_blt > 1e-4 and cf < 0.165:
        p_out = p_out + (w_blt * (0.165 - cf)) * c_fwd

    # 3. Opt-in lower-hip flared clearance cone
    h_orig, h_fwd, h_left, h_up = get_body_landmark_frame(wf, names, "hips", bone_map=bone_map)
    vh = p_out - h_orig
    hf, hl, hu = float(np.dot(vh, h_fwd)), float(np.dot(vh, h_left)), float(np.dot(vh, h_up))
    w_sk = _box_weight(hu, -0.35, 0.03, 0.045)
    if w_sk > 1e-4:
        t_hem = max(0.0, min(1.0, (0.04 - hu) / 0.26))
        r_min = 0.185 + 0.125 * t_hem
        r_cur = math.hypot(hf, hl)
        if r_cur < r_min:
            dir_f = max(0.38, hf / max(r_cur, 1e-4))
            dir_l = hl / max(r_cur, 1e-4)
            if abs(dir_l) < 0.25 and abs(side_sign) > 0.5:
                dir_l = 0.45 * side_sign
            dn = math.hypot(dir_f, dir_l)
            push = w_sk * (r_min - r_cur + 0.015)
            p_out = p_out + (push * dir_f / dn) * h_fwd + (push * dir_l / dn) * h_left
            if hu < -0.05:
                p_out = p_out + (w_sk * min(0.055, (-0.05 - hu) * 0.45)) * h_up
    return p_out


def solve_intent_retargeting(
    world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    intent: dict[str, Any],
    fps: float = 24.0,
    cropped_hands: dict[str, np.ndarray] | None = None,
    cam_pos_w: np.ndarray | None = None,
    rig_config: dict[str, Any] | None = None,
    bone_map: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run intent-directed cross-proportion anchor IK and hybrid 10-finger retargeting.

    Works on both full 52-bone humanoid rigs (with 30 finger bones) and 22-bone body-only rigs
    across Mixamo, plain, Blender `.L/.R`, VRM, UE5, or custom `--bone-map` naming.
    Optional `rig_config` (`rig.json`) sets `skull_clearance_m` and `outfit_clearance`.
    Returns `(solved_world, hand_L, hand_R, report)`.
    """
    t_len = len(world)
    loc = world_to_local_batch(world.copy(), parents)
    cfg = rig_config or {}
    default_min_face_clear_m = float(cfg.get("skull_clearance_m", 0.162))
    use_outfit_clearance = bool(intent.get("outfit_clearance", cfg.get("outfit_clearance", False)))

    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    for req in ("Hips", "Head", "Spine2", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "RightUpLeg"):
        if req not in bidx:
            raise ValueError(f"Intent solver missing required bone role {req!r}; pass bone_map.")
    i_hips = bidx["Hips"]
    i_head = bidx["Head"]
    i_sp2 = bidx["Spine2"]
    i_lsh = bidx.get("LeftShoulder")
    i_la, i_lfa, i_lh = bidx["LeftArm"], bidx["LeftForeArm"], bidx["LeftHand"]
    i_rsh = bidx.get("RightShoulder")
    i_ra, i_rfa, i_rh = bidx["RightArm"], bidx["RightForeArm"], bidx["RightHand"]

    arm_len_l = float(
        np.linalg.norm(rest[i_lfa, :3, 3] - rest[i_la, :3, 3])
        + np.linalg.norm(rest[i_lh, :3, 3] - rest[i_lfa, :3, 3])
    )
    arm_len_r = float(
        np.linalg.norm(rest[i_rfa, :3, 3] - rest[i_ra, :3, 3])
        + np.linalg.norm(rest[i_rh, :3, 3] - rest[i_rfa, :3, 3])
    )

    tgt_fwd, _, tgt_up = detect_rest_basis(rest, bidx)
    head_up_axis = _detect_head_up_axis(rest, bidx)

    # Calibrate rest-pose finger & palm vectors from finger bones when present,
    # falling back gracefully to forearm->hand & rest basis on body-only rigs.
    rest_hand_axes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side_key, side_name, i_fa_s, i_h_s, sgn_l in (
        ("LH", "Left", i_lfa, i_lh, +1.0),
        ("RH", "Right", i_rfa, i_rh, -1.0),
    ):
        mid_i = bidx.get(f"{side_name}HandMiddle1")
        idx_i = bidx.get(f"{side_name}HandIndex1")
        pnk_i = bidx.get(f"{side_name}HandPinky1")
        th_i = bidx.get(f"{side_name}HandThumb1")
        if mid_i is not None:
            vf = rest[mid_i, :3, 3] - rest[i_h_s, :3, 3]
        else:
            vf = rest[i_h_s, :3, 3] - rest[i_fa_s, :3, 3]
        if idx_i is not None and pnk_i is not None:
            vt = rest[idx_i, :3, 3] - rest[pnk_i, :3, 3]
        elif th_i is not None:
            vt = rest[th_i, :3, 3] - rest[i_h_s, :3, 3]
        else:
            vt = tgt_up.copy()
        vf /= max(float(np.linalg.norm(vf)), 1e-6)
        vt /= max(float(np.linalg.norm(vt)), 1e-6)
        vp = np.cross(vf, vt) if sgn_l > 0 else np.cross(vt, vf)
        vp_n = float(np.linalg.norm(vp))
        vp = vp / vp_n if vp_n > 1e-6 else tgt_fwd.copy()
        vf = vf - np.dot(vf, vp) * vp
        vf /= max(float(np.linalg.norm(vf)), 1e-6)
        rest_hand_axes[side_key] = (vp, vf)

    def apply_w_rot(f: int, b_idx: int, axis_w: np.ndarray, ang: float) -> None:
        if abs(ang) < 1e-6:
            return
        wf = local_to_world_frame(loc[f], parents)
        p = int(parents[b_idx])
        rp = wf[p, :3, :3] if p >= 0 else np.eye(3)
        ax = axis_w / max(float(np.linalg.norm(axis_w)), 1e-8)
        rdw = Rotation.from_rotvec(ax * ang).as_matrix()
        loc[f, b_idx, :3, :3] = (rp.T @ rdw @ rp) @ loc[f, b_idx, :3, :3]

    hand_l = np.broadcast_to(HAND_GESTURES["relaxed"], (t_len, 5, 4)).copy()
    hand_r = np.broadcast_to(HAND_GESTURES["relaxed"], (t_len, 5, 4)).copy()
    if cropped_hands is not None:
        src_fps = float(np.asarray(cropped_hands.get("fps", 30.0)).reshape(-1)[0])
        a_l_src = cropped_hands["angles_L"].astype(np.float64)
        a_r_src = cropped_hands["angles_R"].astype(np.float64)
        c_l_src = cropped_hands["conf_L"].astype(np.float64)
        c_r_src = cropped_hands["conf_R"].astype(np.float64)
        t_src = len(a_l_src)
        if t_src > 0:
            tq = np.clip(np.arange(t_len, dtype=np.float64) * (src_fps / fps), 0.0, float(t_src - 1))
            xs = np.arange(t_src, dtype=np.float64)
            for side_dst, src_a, src_c in ((hand_l, a_l_src, c_l_src), (hand_r, a_r_src, c_r_src)):
                c_q = np.interp(tq, xs, src_c)
                for fi_f in range(5):
                    for ci in range(4):
                        raw_v = np.interp(tq, xs, src_a[:, fi_f, ci])
                        if fi_f == 0 and ci == 3:
                            # Unified convention from extract_hand_angles_3d: >0 folds across palm, <0 splays wide
                            raw_v = np.clip(raw_v, -0.30, 1.05)
                        w_tr = np.clip((c_q - 0.15) / 0.55, 0.0, 0.85)
                        side_dst[:, fi_f, ci] = (1.0 - w_tr) * HAND_GESTURES["relaxed"][fi_f, ci] + w_tr * raw_v

    beats = intent.get("beats", [])
    n_beats = len(beats)
    w_beat = np.zeros((n_beats, t_len), dtype=np.float64)
    for bi, b_spec in enumerate(beats):
        t0, t1 = float(b_spec["t0"]), float(b_spec["t1"])
        ramp_s = float(b_spec.get("ramp_s", 0.16))
        ws = np.array([beat_envelope(f / fps, t0, t1, ramp_s) for f in range(t_len)], dtype=np.float64)
        w_beat[bi] = gaussian_filter1d(ws, sigma=1.4, mode="nearest")
    w_tot = w_beat.sum(axis=0)
    over = w_tot > 1.0
    if np.any(over):
        w_beat[:, over] /= w_tot[None, over]

    min_skull_clear_m = 999.0
    max_coop_shrug_deg = 0.0

    # Pass 1: Cooperative spine/head acting lean, rhythmic hip pulse, and hybrid gesture fusion
    for f in range(t_len):
        t_cur = f / fps
        sp_lean = h_pitch = h_roll = h_yaw = hip_bounce_z = 0.0
        for bi, b_spec in enumerate(beats):
            w = float(w_beat[bi, f])
            if w < 1e-4:
                continue
            hc = b_spec.get("head_coop", {})
            sp_lean += math.radians(float(hc.get("spine_lean_deg", 0.0))) * w
            h_pitch += math.radians(float(hc.get("pitch_deg", 0.0))) * w
            h_roll += math.radians(float(hc.get("roll_deg", 0.0))) * w
            h_yaw += math.radians(float(hc.get("yaw_deg", 0.0))) * w
            hb = b_spec.get("hip_pulse")
            if hb:
                freq = float(hb.get("freq_hz", 2.18))
                amp_z = float(hb.get("amp_z", 0.014))
                hip_bounce_z += -amp_z * (0.5 - 0.5 * math.cos(2.0 * math.pi * freq * (t_cur - float(b_spec["t0"])))) * w
        if abs(hip_bounce_z) > 1e-5:
            add_world_translation(loc[f], parents, i_hips, np.array([0.0, 0.0, hip_bounce_z], dtype=np.float64))
        if max(abs(sp_lean), abs(h_pitch), abs(h_roll), abs(h_yaw)) > 1e-4:
            wf = local_to_world_frame(loc[f], parents)
            _, fwd, left, up = get_body_landmark_frame(wf, names, "chest", bone_map=bone_map)
            apply_w_rot(f, i_sp2, left, sp_lean)
            apply_w_rot(f, i_head, left, h_pitch)
            apply_w_rot(f, i_head, fwd, h_roll)
            apply_w_rot(f, i_head, up, h_yaw)

        for side_key, hand_arr in (("LH", hand_l), ("RH", hand_r)):
            wg_sum = 0.0
            proto_acc = np.zeros((5, 4), dtype=np.float64)
            for bi, b_spec in enumerate(beats):
                spec = b_spec.get(side_key)
                if not spec:
                    continue
                g_name = spec.get("gesture")
                if g_name and g_name in HAND_GESTURES:
                    wg = float(w_beat[bi, f]) * float(spec.get("gesture_weight", 0.85))
                    wg_sum += wg
                    proto_acc += wg * HAND_GESTURES[g_name]
            if wg_sum > 1e-4:
                wg_c = min(1.0, wg_sum)
                hand_arr[f] = (1.0 - wg_c) * hand_arr[f] + wg_c * (proto_acc / wg_sum)

    # Pass 2: Cross-proportion anchor IK + cooperative clavicle shrug + continuous palm alignment
    beat_errs_l: list[list[float]] = [[] for _ in range(n_beats)]
    beat_errs_r: list[list[float]] = [[] for _ in range(n_beats)]
    for side_key, i_sh, i_a, i_fa, i_h, arm_l, sgn_l in (
        ("LH", i_lsh, i_la, i_lfa, i_lh, arm_len_l, +1.0),
        ("RH", i_rsh, i_ra, i_rfa, i_rh, arm_len_r, -1.0),
    ):
        palm_rest, fing_rest = rest_hand_axes[side_key]
        prev_r_h_w: np.ndarray | None = None
        for f in range(t_len):
            wf = local_to_world_frame(loc[f], parents)
            w_ik_sum = clear_acc = w_palm_sum = dom_w = 0.0
            tgt_acc = np.zeros(3, dtype=np.float64)
            palm_acc = np.zeros(3, dtype=np.float64)
            fing_acc = np.zeros(3, dtype=np.float64)
            dom_bi = -1
            _, ch_fwd, ch_left, ch_up = get_body_landmark_frame(wf, names, "chest", bone_map=bone_map)

            for bi, b_spec in enumerate(beats):
                spec = b_spec.get(side_key)
                if not spec or "frame" not in spec:
                    continue
                wb = float(w_beat[bi, f])
                if wb < 1e-4:
                    continue
                wik = wb * float(spec.get("ik_weight", 1.0))
                t_b = resolve_anchor_world(wf, names, spec, bone_map=bone_map, head_up_axis=head_up_axis)
                pulse = spec.get("pulse")
                if pulse:
                    pfreq = float(pulse.get("freq_hz", 2.18))
                    pph = float(pulse.get("phase_rad", 0.0))
                    pamp = pulse.get("amp_flz", [0.0, 0.0, 0.0])
                    osc = math.sin(2.0 * math.pi * pfreq * ((f / fps) - float(b_spec["t0"])) + pph)
                    _, p_fwd, p_left, p_up = get_body_landmark_frame(wf, names, spec.get("frame", "head"), bone_map=bone_map, head_up_axis=head_up_axis)
                    t_b = t_b + osc * (float(pamp[0]) * p_fwd + float(pamp[1]) * p_left + float(pamp[2]) * p_up)
                w_ik_sum += wik
                tgt_acc += wik * t_b
                clear_acc += wik * float(spec.get("min_face_clear_m", default_min_face_clear_m))
                if wik > dom_w:
                    dom_w = wik
                    dom_bi = bi

                pm = spec.get("palm_facing", "none")
                if pm != "none":
                    if pm == "camera":
                        pd = (cam_pos_w - t_b) if cam_pos_w is not None else ch_fwd
                        fd = ch_up
                    elif pm == "face":
                        pd, fd = -ch_fwd, ch_up
                    elif pm == "inward":
                        pd, fd = -sgn_l * ch_left + 0.38 * ch_fwd, ch_up
                    elif pm == "inward_point":
                        pd, fd = ch_fwd, -sgn_l * ch_left + 0.18 * ch_up
                    elif pm == "diag_up_left":
                        pd, fd = ch_fwd, 0.72 * ch_left + 0.69 * ch_up
                    elif pm == "diag_up_right":
                        pd, fd = ch_fwd, -0.72 * ch_left + 0.69 * ch_up
                    else:
                        pd, fd = ch_fwd, ch_up
                    pd = pd / max(float(np.linalg.norm(pd)), 1e-6)
                    fd = fd / max(float(np.linalg.norm(fd)), 1e-6)
                    w_palm_sum += wik
                    palm_acc += wik * pd
                    fing_acc += wik * fd

            if w_ik_sum > 1e-4:
                w_eff = min(1.0, w_ik_sum)
                tgt = enforce_skull_and_chest_clearance(
                    tgt_acc / w_ik_sum,
                    wf,
                    names,
                    min_face_clear_m=clear_acc / w_ik_sum,
                    side_sign=sgn_l,
                    outfit_clearance=use_outfit_clearance,
                    bone_map=bone_map,
                    head_up_axis=head_up_axis,
                )
                p_arm = wf[i_a, :3, 3]
                reach_ratio = float(np.linalg.norm(tgt - p_arm)) / max(arm_l, 1e-5)
                elev_u = float(np.clip((tgt[2] - p_arm[2] + 0.02) / 0.16, 0.0, 1.0))
                coop_u = max(min(1.0, max(0.0, (reach_ratio - 0.62) / 0.34)), 0.72 * elev_u) * w_eff
                if coop_u > 1e-4 and i_sh is not None:
                    shrug_rad = math.radians(14.0) * coop_u
                    protract_rad = math.radians(12.0) * coop_u
                    apply_w_rot(f, i_sh, ch_fwd, sgn_l * shrug_rad)
                    apply_w_rot(f, i_sh, ch_up, -sgn_l * protract_rad)
                    max_coop_shrug_deg = max(max_coop_shrug_deg, math.degrees(shrug_rad))

                wf2 = local_to_world_frame(loc[f], parents)
                _, c_fwd, c_left, c_up = get_body_landmark_frame(wf2, names, "chest", bone_map=bone_map)
                pole_w = -0.10 * c_fwd + (sgn_l * 0.72) * c_left - 0.68 * c_up
                err = solve_two_bone_ik_frame(
                    loc[f], parents, i_a, i_fa, i_h,
                    target_eff_w=tgt, weight=w_eff, eff_offset_world=np.zeros(3),
                    pole_hint_w=pole_w, preserve_end_orient=0.50 if w_palm_sum > 1e-4 else 0.80,
                    max_reach_frac=0.985, pure_pole=False,
                )

                # Opt-in forearm/sleeve chin & side-hair second-pass clearance (stylized outfit sleeves)
                if use_outfit_clearance:
                    wf_slv = local_to_world_frame(loc[f], parents)
                    p_slv = 0.55 * wf_slv[i_h, :3, 3] + 0.45 * wf_slv[i_fa, :3, 3]
                    h_o, h_f, h_l, h_u = get_body_landmark_frame(wf_slv, names, "head", bone_map=bone_map, head_up_axis=head_up_axis)
                    vs = p_slv - (h_o + 0.015 * h_f - 0.025 * h_u)
                    sf, sl, su = float(np.dot(vs, h_f)), float(np.dot(vs, h_l)), float(np.dot(vs, h_u))
                    w_slv = _box_weight(su, -0.10, 0.11, 0.04) * _box_weight(sl, -0.195, 0.195, 0.04) * _box_weight(sf, -0.06, 0.165, 0.04)
                    if w_slv > 1e-4 and sf < 0.165:
                        push_f = (w_slv * (0.175 - sf)) * h_f + (w_slv * 0.032 * sgn_l) * h_l
                        err = solve_two_bone_ik_frame(
                            loc[f], parents, i_a, i_fa, i_h,
                            target_eff_w=tgt + push_f, weight=w_eff, eff_offset_world=np.zeros(3),
                            pole_hint_w=pole_w + (0.35 * w_slv) * c_fwd,
                            preserve_end_orient=0.50 if w_palm_sum > 1e-4 else 0.80,
                            max_reach_frac=0.985, pure_pole=False,
                        )

                if w_palm_sum > 1e-4 and float(np.linalg.norm(palm_acc)) > 1e-4:
                    wf3 = local_to_world_frame(loc[f], parents)
                    pd = palm_acc / float(np.linalg.norm(palm_acc))
                    fd = fing_acc / max(float(np.linalg.norm(fing_acc)), 1e-6)
                    fd = fd - np.dot(fd, pd) * pd
                    fn = float(np.linalg.norm(fd))
                    if fn < 1e-3:
                        fd = ch_up - np.dot(ch_up, pd) * pd
                        fn = max(float(np.linalg.norm(fd)), 1e-6)
                    fd = fd / fn
                    b_rest = np.column_stack([palm_rest, fing_rest, np.cross(palm_rest, fing_rest)])
                    b_des = np.column_stack([pd, fd, np.cross(pd, fd)])
                    r_h_des = (b_des @ b_rest.T) @ rest[i_h, :3, :3]
                    r_h_cur = wf3[i_h, :3, :3]
                    rv = Rotation.from_matrix(r_h_des @ r_h_cur.T).as_rotvec() * min(1.0, w_palm_sum) * 0.88
                    r_h_blend = Rotation.from_rotvec(rv).as_matrix() @ r_h_cur
                    if prev_r_h_w is not None:
                        d_prev = Rotation.from_matrix(r_h_blend @ prev_r_h_w.T).as_rotvec()
                        d_mag = float(np.linalg.norm(d_prev))
                        max_step = math.radians(26.0)
                        if d_mag > max_step:
                            r_h_blend = Rotation.from_rotvec(d_prev * (max_step / d_mag)).as_matrix() @ prev_r_h_w
                    p_h = int(parents[i_h])
                    r_p_h = wf3[p_h, :3, :3] if p_h >= 0 else np.eye(3)
                    loc[f, i_h, :3, :3] = r_p_h.T @ r_h_blend
                    prev_r_h_w = r_h_blend.copy()
                else:
                    prev_r_h_w = local_to_world_frame(loc[f], parents)[i_h, :3, :3].copy()

                if dom_bi >= 0 and dom_w >= 0.80:
                    (beat_errs_l if side_key == "LH" else beat_errs_r)[dom_bi].append(err)
            else:
                p_cur = wf[i_h, :3, 3]
                p_safe = enforce_skull_and_chest_clearance(
                    p_cur,
                    wf,
                    names,
                    min_face_clear_m=default_min_face_clear_m,
                    side_sign=sgn_l,
                    outfit_clearance=use_outfit_clearance,
                    bone_map=bone_map,
                    head_up_axis=head_up_axis,
                )
                if use_outfit_clearance:
                    p_slv0 = 0.55 * wf[i_h, :3, 3] + 0.45 * wf[i_fa, :3, 3]
                    h_o, h_f, h_l, h_u = get_body_landmark_frame(wf, names, "head", bone_map=bone_map, head_up_axis=head_up_axis)
                    vs0 = p_slv0 - (h_o + 0.010 * h_f + 0.015 * h_u)
                    sf0, sl0, su0 = float(np.dot(vs0, h_f)), float(np.dot(vs0, h_l)), float(np.dot(vs0, h_u))
                    w_slv0 = _box_weight(su0, -0.14, 0.09, 0.04) * _box_weight(abs(sl0), 0.08, 0.24, 0.04) * _box_weight(sf0, -0.10, 0.165, 0.04)
                    if w_slv0 > 1e-4 and sf0 < 0.165:
                        p_safe = p_safe + (w_slv0 * (0.175 - sf0)) * h_f + (w_slv0 * 0.040 * sgn_l) * h_l
                if float(np.linalg.norm(p_safe - p_cur)) > 1e-4:
                    _, c_fwd, c_left, c_up = get_body_landmark_frame(wf, names, "chest", bone_map=bone_map)
                    pole_w = 0.05 * c_fwd + (sgn_l * 0.72) * c_left - 0.68 * c_up
                    solve_two_bone_ik_frame(
                        loc[f], parents, i_a, i_fa, i_h,
                        target_eff_w=p_safe, weight=1.0, eff_offset_world=np.zeros(3),
                        pole_hint_w=pole_w, preserve_end_orient=0.90, max_reach_frac=0.985, pure_pole=False,
                    )
                prev_r_h_w = local_to_world_frame(loc[f], parents)[i_h, :3, :3].copy()

    # Pass 2b: Bilateral palm-center clearance guard (prevents Left/Right finger fusion!)
    i_lm1 = bidx.get("LeftHandMiddle1")
    i_rm1 = bidx.get("RightHandMiddle1")
    for f in range(t_len):
        wf_h = local_to_world_frame(loc[f], parents)
        p_l = wf_h[i_lh, :3, 3].copy()
        p_r = wf_h[i_rh, :3, 3].copy()
        v_lf = (wf_h[i_lm1, :3, 3] - p_l) if i_lm1 is not None else (p_l - wf_h[i_lfa, :3, 3])
        v_lf /= max(float(np.linalg.norm(v_lf)), 1e-6)
        v_rf = (wf_h[i_rm1, :3, 3] - p_r) if i_rm1 is not None else (p_r - wf_h[i_rfa, :3, 3])
        v_rf /= max(float(np.linalg.norm(v_rf)), 1e-6)
        d_palm = float(np.linalg.norm((p_l + 0.052 * v_lf) - (p_r + 0.052 * v_rf)))
        d_wrist = float(np.linalg.norm(p_l - p_r))
        if d_palm < 0.118 or d_wrist < 0.115:
            _, c_fwd, c_left, c_up = get_body_landmark_frame(wf_h, names, "chest", bone_map=bone_map)
            need = max(0.118 - d_palm, 0.115 - d_wrist)
            sep_v = (p_l + 0.052 * v_lf) - (p_r + 0.052 * v_rf)
            sep_n = float(np.linalg.norm(sep_v))
            sep_dir = (sep_v / sep_n) if sep_n > 1e-4 else c_left
            # Push away along actual palm separation vector (works even when hands are crossed!) plus slight depth split
            p_l_new = p_l + (0.58 * need) * sep_dir + (0.20 * need) * c_up
            p_r_new = p_r - (0.58 * need) * sep_dir + (0.45 * need) * c_fwd - (0.12 * need) * c_up
            solve_two_bone_ik_frame(
                loc[f], parents, i_la, i_lfa, i_lh, target_eff_w=p_l_new, weight=1.0,
                eff_offset_world=np.zeros(3), pole_hint_w=0.05 * c_fwd + 0.72 * c_left - 0.68 * c_up,
                preserve_end_orient=0.90, max_reach_frac=0.985, pure_pole=False,
            )
            solve_two_bone_ik_frame(
                loc[f], parents, i_ra, i_rfa, i_rh, target_eff_w=p_r_new, weight=1.0,
                eff_offset_world=np.zeros(3), pole_hint_w=0.05 * c_fwd - 0.72 * c_left - 0.68 * c_up,
                preserve_end_orient=0.90, max_reach_frac=0.985, pure_pole=False,
            )

    # Pass 3: Hemisphere-aligned quaternion smoothing across arm/wrist chains
    smooth_arm_bones = [b for b in (i_lsh, i_la, i_lfa, i_lh, i_rsh, i_ra, i_rfa, i_rh) if b is not None]
    for bi in smooth_arm_bones:
        qs = Rotation.from_matrix(loc[:, bi, :3, :3]).as_quat()
        for f in range(1, t_len):
            if float(np.dot(qs[f], qs[f - 1])) < 0.0:
                qs[f] = -qs[f]
        sig = 1.35 if bi in (i_lh, i_rh) else 1.25
        for c in range(4):
            qs[:, c] = gaussian_filter1d(qs[:, c], sigma=sig, mode="nearest")
        qs /= np.maximum(np.linalg.norm(qs, axis=1, keepdims=True), 1e-8)
        loc[:, bi, :3, :3] = Rotation.from_quat(qs).as_matrix()

    for h_arr in (hand_l, hand_r):
        for fi_f in range(5):
            for ci in range(4):
                h_arr[:, fi_f, ci] = gaussian_filter1d(h_arr[:, fi_f, ci], sigma=0.8, mode="nearest")

    solved = local_to_world_batch(loc, parents)
    for f in range(t_len):
        orig, fwd, _, up = get_body_landmark_frame(solved[f], names, "head", bone_map=bone_map, head_up_axis=head_up_axis)
        skull_c = orig + 0.012 * fwd + 0.025 * up
        for i_h in (i_lh, i_rh):
            min_skull_clear_m = min(min_skull_clear_m, float(np.linalg.norm(solved[f, i_h, :3, 3] - skull_c)))

    beat_reports = [
        {
            "name": b_spec.get("name", f"beat_{bi}"),
            "t0": float(b_spec["t0"]),
            "t1": float(b_spec["t1"]),
            "LH_mean_err_cm": round(float(np.mean(beat_errs_l[bi])) * 100.0, 2) if beat_errs_l[bi] else None,
            "RH_mean_err_cm": round(float(np.mean(beat_errs_r[bi])) * 100.0, 2) if beat_errs_r[bi] else None,
        }
        for bi, b_spec in enumerate(beats)
    ]

    report = {
        "arm_length_m": round(arm_len_r, 4),
        "beats_solved": len(beat_reports),
        "beat_reports": beat_reports,
        "min_hand_to_skull_center_cm": round(min_skull_clear_m * 100.0, 2),
        "max_coop_clavicle_shrug_deg": round(max_coop_shrug_deg, 2),
        "hand_L_temporal_std": round(float(np.std(hand_l[:, :, :3], axis=0).mean()), 4),
        "hand_R_temporal_std": round(float(np.std(hand_r[:, :, :3], axis=0).mean()), 4),
    }
    return solved, hand_l, hand_r, report
