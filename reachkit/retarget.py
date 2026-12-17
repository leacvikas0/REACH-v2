"""Universal 52-joint SMPL-H (FlowHMR) to humanoid character rig retargeter.

Transfers FlowHMR `flowhmr_latest.npz` motion (`poses (T, 52, 3)`, `trans (T, 3)`, optional
`local_joints_positions`, optional `foot_contacts`) cleanly onto ANY humanoid rig:
  - Auto-detects target rig rest coordinate basis (`-Y`-facing Mixamo/Blender, `+X`-facing rigs, etc.).
  - Automatically aligns both T-pose AND A-pose target rigs to SMPL-H via exact 3D shaft & anatomical
    hand-triad calibration (`O_base` / `O_anat`), avoiding 45-deg A-pose arm droop or 90-deg palm roll.
  - Auto-scales horizontal & vertical root translation by the true target-to-SMPL leg length ratio `s_leg`.
  - Grounds feet cleanly on `floor_z` using true ankle/toe rest sole clearance while preserving jumps.
  - Works on 22-bone body-only rigs, 52-bone full-hand rigs, `Root -> Hips` hierarchies, and custom bone maps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from reachkit.hands import HAND_GESTURES
from reachkit.kinematics import (
    add_world_translation,
    local_to_world_batch,
    minimal_arc_rot,
    resample_world_slerp,
    topological_order,
    world_to_local_batch,
)
from reachkit.skeleton import (
    SMPLH_CANONICAL_NAMES,
    SMPLH_PARENTS,
    SMPLH_ROLE_TO_IDX,
    canonical_smplh_rest_joints,
    detect_rest_basis,
    resolve_humanoid_bones,
)

# Parent-child limb pairs used to compute rest-pose shaft alignment (handles both T-pose and A-pose!)
_LIMB_CHILD_ROLE: dict[str, tuple[str, tuple[int, int]]] = {
    "LeftArm": ("LeftForeArm", (16, 18)),
    "RightArm": ("RightForeArm", (17, 19)),
    "LeftForeArm": ("LeftHand", (18, 20)),
    "RightForeArm": ("RightHand", (19, 21)),
    "LeftUpLeg": ("LeftLeg", (1, 4)),
    "RightUpLeg": ("RightLeg", (2, 5)),
    "LeftLeg": ("LeftFoot", (4, 7)),
    "RightLeg": ("RightFoot", (5, 8)),
}

_SMPL_KNUCKLES = {"Left": (22, 25, 31, 28), "Right": (37, 40, 46, 43)}
_SMPL_WRIST = {"Left": 20, "Right": 21}


def _sg5_smooth(arr: np.ndarray) -> np.ndarray:
    """5-tap cubic Savitzky-Golay filter matching our proven FlowHMR retarget smoothing."""
    if len(arr) < 5:
        return arr.copy()
    k = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0
    pad = np.pad(arr, ((2, 2),) + ((0, 0),) * (arr.ndim - 1), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(5):
        out += k[i] * pad[i : i + len(arr)]
    return out


def _make_triad(u: np.ndarray, w_pref: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal triad `[u_hat, n_hat, w_hat]` in SO(3)."""
    u_hat = u / max(float(np.linalg.norm(u)), 1e-12)
    w_proj = w_pref - float(np.dot(w_pref, u_hat)) * u_hat
    wn = float(np.linalg.norm(w_proj))
    if wn < 1e-6:
        alt = np.array([0.0, 0.0, 1.0]) if abs(u_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        w_proj = alt - float(np.dot(alt, u_hat)) * u_hat
        wn = max(float(np.linalg.norm(w_proj)), 1e-12)
    w_hat = w_proj / wn
    n_hat = np.cross(w_hat, u_hat)
    n_hat /= max(float(np.linalg.norm(n_hat)), 1e-12)
    return np.column_stack([u_hat, n_hat, w_hat])


def _coronal_locked_triad(u: np.ndarray, fwd_axis: np.ndarray) -> np.ndarray:
    """Right-handed triad whose flexion hinge lies cleanly orthogonal to the character's forward plane."""
    u_hat = u / max(float(np.linalg.norm(u)), 1e-12)
    u_cor = u - float(np.dot(u, fwd_axis)) * fwd_axis
    un = float(np.linalg.norm(u_cor))
    if un < 1e-6:
        return _make_triad(u_hat, fwd_axis)
    u_cor /= un
    n_hat = np.cross(fwd_axis, u_cor)
    nn = float(np.linalg.norm(n_hat))
    if nn < 1e-6:
        return _make_triad(u_hat, fwd_axis)
    n_hat /= nn
    w_hat = np.cross(u_hat, n_hat)
    w_hat /= max(float(np.linalg.norm(w_hat)), 1e-12)
    return np.column_stack([u_hat, n_hat, w_hat])


def _load_smplh_rest_joints(smplh_model_path: Path | None = None) -> np.ndarray:
    if smplh_model_path is not None:
        with np.load(smplh_model_path, allow_pickle=True) as sm:
            j52 = (sm["J_regressor"] @ sm["v_template"]).astype(np.float64)
            return j52 - j52[0:1]
    return canonical_smplh_rest_joints()


def _estimate_smplh_leg_len(flowhmr_data: Mapping[str, Any], j52: np.ndarray) -> float:
    """Estimate the source subject's true leg length from `local_joints_positions` (rotation-invariant)."""
    if "local_joints_positions" in flowhmr_data:
        lp = np.asarray(flowhmr_data["local_joints_positions"], dtype=np.float64)
        if lp.ndim == 3 and lp.shape[1] >= 9 and len(lp) > 0:
            ll = np.linalg.norm(lp[:, 4] - lp[:, 1], axis=-1) + np.linalg.norm(lp[:, 7] - lp[:, 4], axis=-1)
            rl = np.linalg.norm(lp[:, 5] - lp[:, 2], axis=-1) + np.linalg.norm(lp[:, 8] - lp[:, 5], axis=-1)
            val = float(np.median(0.5 * (ll + rl)))
            if 0.35 <= val <= 1.45:
                return val
    ll0 = float(np.linalg.norm(j52[4] - j52[1]) + np.linalg.norm(j52[7] - j52[4]))
    rl0 = float(np.linalg.norm(j52[5] - j52[2]) + np.linalg.norm(j52[8] - j52[5]))
    return 0.5 * (ll0 + rl0)


def _resample_cropped_hands(
    cropped_hands: Mapping[str, Any],
    t_len: int,
    dst_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample Cropped-ROI MediaPipe `angles_L`/`angles_R` to `(t_len, 5, 4)` with relaxed fallback."""
    hand_l = np.broadcast_to(HAND_GESTURES["relaxed"], (t_len, 5, 4)).copy()
    hand_r = np.broadcast_to(HAND_GESTURES["relaxed"], (t_len, 5, 4)).copy()
    src_fps = float(np.asarray(cropped_hands.get("fps", 30.0)).reshape(-1)[0])
    a_l = np.asarray(cropped_hands["angles_L"], dtype=np.float64)
    a_r = np.asarray(cropped_hands["angles_R"], dtype=np.float64)
    c_l = np.asarray(cropped_hands["conf_L"], dtype=np.float64)
    c_r = np.asarray(cropped_hands["conf_R"], dtype=np.float64)
    t_src = len(a_l)
    if t_src == 0:
        return hand_l, hand_r
    tq = np.clip(np.arange(t_len, dtype=np.float64) * (src_fps / max(dst_fps, 1e-3)), 0.0, float(t_src - 1))
    xs = np.arange(t_src, dtype=np.float64)
    for dst, sa, sc in ((hand_l, a_l, c_l), (hand_r, a_r, c_r)):
        cq = np.interp(tq, xs, sc)
        w_tr = np.clip((cq - 0.15) / 0.55, 0.0, 0.90)
        for fi in range(5):
            for ci in range(4):
                rv = np.interp(tq, xs, sa[:, fi, ci])
                if fi == 0 and ci == 3:
                    rv = np.clip(rv, -0.30, 1.05)
                dst[:, fi, ci] = (1.0 - w_tr) * HAND_GESTURES["relaxed"][fi, ci] + w_tr * rv
    return hand_l, hand_r


def retarget_smplh_to_rig(
    flowhmr_data: Mapping[str, Any],
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    bone_map: Mapping[str, str] | None = None,
    keep_global_xy: bool = True,
    include_hands: bool = True,
    smooth_window: int = 5,
    floor_z: float = 0.0,
    ground_mode: str = "flat",
    target_fps: float | None = None,
    cropped_hands: Mapping[str, Any] | None = None,
    smplh_model_path: Path | None = None,
    rest_tails: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Retarget a FlowHMR SMPL-H clip (`flowhmr_latest.npz`) onto any humanoid rig.

    `ground_mode`:
      - `"flat"` (default): anchors soles to `floor_z` using constant 5th-percentile SMPL-H floor,
        preserving both hops AND monotonic climbs/stairs cleanly.
      - `"drift"`: removes linear floor-height drift across the clip (for sloped camera drift on flat ground).
      - `"none"`: preserves scaled SMPL-H vertical trajectory directly without sole grounding.

    Returns `(world_se3, payload)` where:
      - `world_se3`: `(T_out, J, 4, 4)` float64 pure SE(3) world bone transforms in target rig space.
      - `payload`: dict containing `fps`, `report`, optional `foot_contacts`, and optional `hand_L`/`hand_R`.
    """
    if ground_mode not in ("flat", "drift", "none"):
        raise ValueError(f"ground_mode must be 'flat', 'drift', or 'none', got {ground_mode!r}")
    poses_raw = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    if poses_raw.ndim == 2:
        poses_raw = poses_raw.reshape(len(poses_raw), -1, 3)
    if poses_raw.ndim != 3 or poses_raw.shape[2] != 3 or poses_raw.shape[1] < 22:
        raise ValueError(f"Expected FlowHMR poses shape (T, 52, 3) or (T, 22, 3), got {poses_raw.shape}")
    t_src = int(poses_raw.shape[0])
    if t_src == 0:
        raise ValueError("FlowHMR poses sequence is empty (0 frames)")

    # Pad 22-joint body-only poses to 52 joints cleanly
    if poses_raw.shape[1] < 52:
        padded = np.zeros((t_src, 52, 3), dtype=np.float64)
        padded[:, : poses_raw.shape[1]] = poses_raw
        poses_raw = padded
    else:
        poses_raw = poses_raw[:, :52]

    trans = np.asarray(flowhmr_data.get("trans", np.zeros((t_src, 3))), dtype=np.float64)
    if trans.shape != (t_src, 3):
        raise ValueError(f"Expected trans shape ({t_src}, 3), got {trans.shape}")

    src_fps = float(
        np.asarray(flowhmr_data.get("mocap_framerate", flowhmr_data.get("fps", 30.0))).reshape(-1)[0]
    )

    rest_arr = np.asarray(rest, dtype=np.float64)
    n_bones = len(names)
    order = topological_order(parents)
    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    if "Hips" not in bidx:
        raise ValueError(f"Could not resolve 'Hips' bone from names={list(names)[:10]}...; supply --bone-map.")

    # Auto-detect target rig world basis (works for -Y-facing, +X-facing, +Z-up, and +Y-up rigs!)
    tgt_fwd, tgt_left, tgt_up = detect_rest_basis(rest_arr, bidx)
    c_smpl_to_tgt = np.column_stack([tgt_left, tgt_up, tgt_fwd])  # det = +1, maps (+X_L, +Y_U, +Z_F) -> target world

    j52 = _load_smplh_rest_joints(smplh_model_path)
    j_rig = j52 @ c_smpl_to_tgt.T

    # Build leaf-safe SMPL-H rest shaft directions for Hands (20, 21) & Fingers (22..51)
    children_of: dict[int, list[int]] = {j: [] for j in range(52)}
    for j in range(1, 52):
        children_of[SMPLH_PARENTS[j]].append(j)
    u_shaft_smpl: dict[int, np.ndarray] = {}
    u_shaft_smpl[20] = (j_rig[25] - j_rig[20]) / max(float(np.linalg.norm(j_rig[25] - j_rig[20])), 1e-12)
    u_shaft_smpl[21] = (j_rig[40] - j_rig[21]) / max(float(np.linalg.norm(j_rig[40] - j_rig[21])), 1e-12)
    for j in range(22, 52):
        if children_of[j]:
            v = j_rig[children_of[j][0]] - j_rig[j]
            u_shaft_smpl[j] = v / max(float(np.linalg.norm(v)), 1e-12)
    for j in range(22, 52):
        if j not in u_shaft_smpl:
            u_shaft_smpl[j] = u_shaft_smpl[SMPLH_PARENTS[j]].copy()

    # Map bone index -> SMPL-H joint index (on 2-spine rigs where Spine1==Spine2, map upper chest to SMPL-H Spine2 j=9)
    idx_to_role: dict[int, str] = {}
    idx_to_smpl: dict[int, int] = {}
    two_spine_chest = (
        "Spine1" in bidx
        and "Spine2" in bidx
        and bidx["Spine1"] == bidx["Spine2"]
        and bidx.get("Spine") != bidx["Spine1"]
    )
    for role in SMPLH_CANONICAL_NAMES:
        if two_spine_chest and role == "Spine1":
            continue
        j = SMPLH_ROLE_TO_IDX[role]
        if j >= 22 and not include_hands:
            continue
        bi = bidx.get(role)
        if bi is not None and bi not in idx_to_smpl:
            idx_to_smpl[bi] = j
            idx_to_role[bi] = role

    # Estimate target bone tail vector cleanly from rest_tails or child position
    children_tgt: dict[int, list[int]] = {i: [] for i in range(n_bones)}
    for i, p in enumerate(parents):
        if int(p) >= 0:
            children_tgt[int(p)].append(i)

    def _tgt_bone_vec(bi: int, preferred_child_role: str | None = None) -> np.ndarray | None:
        if preferred_child_role and preferred_child_role in bidx:
            v = rest_arr[bidx[preferred_child_role], :3, 3] - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v
        if rest_tails is not None and len(rest_tails) == n_bones:
            v = np.asarray(rest_tails[bi], dtype=np.float64) - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v
        if children_tgt[bi]:
            c_pts = np.mean([rest_arr[c, :3, 3] for c in children_tgt[bi]], axis=0)
            v = c_pts - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v
        p = int(parents[bi])
        if p >= 0:
            v = rest_arr[bi, :3, 3] - rest_arr[p, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v
        return None

    # Compute exact 3D rest-pose alignment O_align[bi] for limbs, hands, and fingers!
    o_align: dict[int, np.ndarray] = {bi: np.eye(3, dtype=np.float64) for bi in idx_to_smpl}
    for role, (child_role, (ja, jb)) in _LIMB_CHILD_ROLE.items():
        bi = bidx.get(role)
        if bi is None or bi not in o_align:
            continue
        u_tgt = _tgt_bone_vec(bi, preferred_child_role=child_role)
        u_smpl = j_rig[jb] - j_rig[ja]
        if u_tgt is not None and float(np.linalg.norm(u_smpl)) > 1e-6:
            o_align[bi] = minimal_arc_rot(u_tgt, u_smpl)

    # Full 3D anatomical triads for Hands (LeftHand, RightHand) and all 30 finger bones
    smpl_palm_normal = -tgt_up  # In SMPL-H T-pose, palms face -Y_SMPL -> -tgt_up in target world
    for side, sgn_l in (("Left", +1.0), ("Right", -1.0)):
        hb_role = f"{side}Hand"
        bi_h = bidx.get(hb_role)
        if bi_h is None or bi_h not in o_align:
            continue
        knuck_roles = [f"{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky") if f"{side}Hand{f}1" in bidx]
        if knuck_roles:
            knuck_mean = np.mean([rest_arr[bidx[kr], :3, 3] for kr in knuck_roles], axis=0)
            u_tgt_palm = knuck_mean - rest_arr[bi_h, :3, 3]
            # Derive target rest palm normal directly from target hand geometry (works for palm-down OR palm-forward rigs!)
            idx_role, pnk_role, th_role = f"{side}HandIndex1", f"{side}HandPinky1", f"{side}HandThumb1"
            if idx_role in bidx and pnk_role in bidx:
                v_rad = rest_arr[bidx[idx_role], :3, 3] - rest_arr[bidx[pnk_role], :3, 3]
            elif th_role in bidx:
                v_rad = rest_arr[bidx[th_role], :3, 3] - rest_arr[bi_h, :3, 3]
            else:
                v_rad = None
            if v_rad is not None:
                p_nrm_tgt = np.cross(u_tgt_palm, v_rad) if sgn_l > 0 else np.cross(v_rad, u_tgt_palm)
                pn = float(np.linalg.norm(p_nrm_tgt))
                p_nrm_tgt = (p_nrm_tgt / pn) if pn > 1e-5 else tgt_fwd
            else:
                p_nrm_tgt = tgt_fwd
            smpl_knuck = np.mean([j_rig[j] for j in _SMPL_KNUCKLES[side]], axis=0)
            u_smpl_palm = smpl_knuck - j_rig[_SMPL_WRIST[side]]
            o_align[bi_h] = _make_triad(u_smpl_palm, smpl_palm_normal) @ _make_triad(u_tgt_palm, p_nrm_tgt).T

            # 30 finger bones using verified world-triad alignment
            if include_hands:
                for fn in ("Index", "Middle", "Pinky", "Ring", "Thumb"):
                    for seg in (1, 2, 3):
                        f_role = f"{side}Hand{fn}{seg}"
                        bi_f = bidx.get(f_role)
                        if bi_f is None or bi_f not in idx_to_smpl:
                            continue
                        nxt_role = f"{side}Hand{fn}{seg + 1}" if seg < 3 else None
                        u_f = _tgt_bone_vec(bi_f, preferred_child_role=nxt_role)
                        if u_f is None:
                            continue
                        j_f = idx_to_smpl[bi_f]
                        f_smpl = _make_triad(u_shaft_smpl[j_f], smpl_palm_normal)
                        if fn == "Thumb":
                            f_tgt = _make_triad(u_f, p_nrm_tgt)
                        else:
                            f_tgt = _coronal_locked_triad(u_f, p_nrm_tgt)
                        o_align[bi_f] = f_smpl @ f_tgt.T
        else:
            # Body-only rig without finger bones: align hand to forearm direction cleanly
            fa_role = f"{side}ForeArm"
            if fa_role in bidx:
                u_tgt_h = _tgt_bone_vec(bi_h)
                u_smpl_h = j_rig[_SMPL_WRIST[side]] - j_rig[18 if side == "Left" else 19]
                if u_tgt_h is not None:
                    o_align[bi_h] = minimal_arc_rot(u_tgt_h, u_smpl_h)

    # Exact SMPL-H FK across all 52 joints
    r_smpl_local = Rotation.from_rotvec(poses_raw.reshape(-1, 3)).as_matrix().reshape(t_src, 52, 3, 3)
    r_smpl_world = np.zeros((t_src, 52, 3, 3), dtype=np.float64)
    pos_smpl_world = np.zeros((t_src, 52, 3), dtype=np.float64)
    r_smpl_world[:, 0] = r_smpl_local[:, 0]
    pos_smpl_world[:, 0] = trans
    for j in range(1, 52):
        p = SMPLH_PARENTS[j]
        r_smpl_world[:, j] = r_smpl_world[:, p] @ r_smpl_local[:, j]
        pos_smpl_world[:, j] = pos_smpl_world[:, p] + np.einsum("tij,j->ti", r_smpl_world[:, p], j52[j] - j52[p])

    # Map SMPL-H global rotations into target rig's world coordinate system
    rs_world = np.einsum("ab,tjbc,dc->tjad", c_smpl_to_tgt, r_smpl_world, c_smpl_to_tgt)

    # Compute target bone local transforms in topological order (rest-relative for unmapped bones!)
    rest_local = world_to_local_batch(rest_arr[None], parents)[0]
    loc = np.repeat(rest_local[None], t_src, axis=0)
    w_rot = np.zeros((t_src, n_bones, 3, 3), dtype=np.float64)

    for bi in order:
        p = int(parents[bi])
        par_w = w_rot[:, p] if p >= 0 else np.broadcast_to(np.eye(3, dtype=np.float64), (t_src, 3, 3))
        if bi in idx_to_smpl:
            j = idx_to_smpl[bi]
            w_rot[:, bi] = rs_world[:, j] @ (o_align[bi] @ rest_arr[bi, :3, :3])[None]
        else:
            w_rot[:, bi] = par_w @ rest_local[bi, :3, :3][None]
        loc[:, bi, :3, :3] = np.einsum("tji,tjk->tik", par_w, w_rot[:, bi])

    # Hemisphere-aligned Savitzky-Golay smoothing on mapped joint local rotations
    if smooth_window >= 3 and t_src >= 5:
        for bi in idx_to_smpl:
            qs = Rotation.from_matrix(loc[:, bi, :3, :3]).as_quat()
            for f in range(1, t_src):
                if float(np.dot(qs[f], qs[f - 1])) < 0.0:
                    qs[f] = -qs[f]
            qs = _sg5_smooth(qs)
            qs /= np.maximum(np.linalg.norm(qs, axis=-1, keepdims=True), 1e-12)
            loc[:, bi, :3, :3] = Rotation.from_quat(qs).as_matrix()

    # Auto-scaled horizontal root trajectory (`s_leg = target_leg_len / smpl_leg_len`)
    smpl_leg_len = _estimate_smplh_leg_len(flowhmr_data, j52)
    tgt_legs = []
    for u_r, k_r, f_r in (("LeftUpLeg", "LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg", "RightFoot")):
        if u_r in bidx and k_r in bidx and f_r in bidx:
            tgt_legs.append(
                float(np.linalg.norm(rest_arr[bidx[k_r], :3, 3] - rest_arr[bidx[u_r], :3, 3]))
                + float(np.linalg.norm(rest_arr[bidx[f_r], :3, 3] - rest_arr[bidx[k_r], :3, 3]))
            )
    tgt_leg_len = float(np.mean(tgt_legs)) if tgt_legs else smpl_leg_len
    s_leg = tgt_leg_len / max(smpl_leg_len, 0.25)

    tr_rig = trans @ c_smpl_to_tgt.T
    tr_horiz = tr_rig - np.outer(tr_rig @ tgt_up, tgt_up)
    if keep_global_xy:
        horiz_delta = _sg5_smooth((tr_horiz - tr_horiz[0:1]) * s_leg)
    else:
        u_lin = np.linspace(0.0, 1.0, t_src)[:, None]
        drift = tr_horiz[0:1] + u_lin * (tr_horiz[-1:] - tr_horiz[0:1])
        horiz_delta = _sg5_smooth((tr_horiz - drift) * s_leg)
        horiz_delta -= horiz_delta.mean(axis=0, keepdims=True)

    # First FK pass with horizontal travel (projected orthogonal to tgt_up; works for both +Z-up and +Y-up!)
    i_hips = bidx["Hips"]
    for f in range(t_src):
        add_world_translation(loc[f], parents, i_hips, horiz_delta[f])
    world = local_to_world_batch(loc, parents)

    # True ankle/toe sole grounding + SMPL-H vertical jump/climb preservation along `tgt_up`
    smpl_foot_y = np.minimum.reduce([
        pos_smpl_world[:, 7, 1],
        pos_smpl_world[:, 8, 1],
        pos_smpl_world[:, 10, 1],
        pos_smpl_world[:, 11, 1],
    ])
    foot_roles = [r for r in ("LeftFoot", "RightFoot") if r in bidx]
    toe_roles = [r for r in ("LeftToeBase", "RightToeBase") if r in bidx]
    if ground_mode == "none":
        v_delta = _sg5_smooth(((tr_rig @ tgt_up) - float(tr_rig[0] @ tgt_up)) * s_leg)
        for f in range(t_src):
            add_world_translation(loc[f], parents, i_hips, float(v_delta[f]) * tgt_up)
        world = local_to_world_batch(loc, parents)
    elif foot_roles:
        if ground_mode == "drift":
            k_win = max(1, min(40, t_src // 3))
            smpl_floor_y = np.linspace(
                float(np.percentile(smpl_foot_y[:k_win], 15)),
                float(np.percentile(smpl_foot_y[-k_win:], 15)),
                t_src,
            )
            z_lift = _sg5_smooth(np.maximum(0.0, (smpl_foot_y - smpl_floor_y - 0.015) * s_leg))
        else:
            # Flat constant floor baseline preserves both airborne jumps AND monotonic vertical climbs/stairs!
            smpl_floor_const = float(np.percentile(smpl_foot_y, 5))
            z_lift = _sg5_smooth(np.maximum(0.0, (smpl_foot_y - smpl_floor_const - 0.010) * s_leg))

        rest_ankle_h = float(np.mean([float(rest_arr[bidx[r], :3, 3] @ tgt_up) for r in foot_roles]))
        rest_toe_h = float(np.mean([float(rest_arr[bidx[r], :3, 3] @ tgt_up) for r in toe_roles])) if toe_roles else rest_ankle_h
        min_rest_h = min(rest_ankle_h, rest_toe_h)
        # Guard against pelvis-at-origin (negative foot height) or floating bind poses (> 0.22 * leg_len)
        if 0.0 <= min_rest_h <= 0.22 * tgt_leg_len and rest_ankle_h <= 0.25 * tgt_leg_len:
            ankle_sole = max(0.025, rest_ankle_h)
            toe_sole = max(0.015, rest_toe_h) if toe_roles else ankle_sole * 0.4
        else:
            toe_sole = max(0.015, min(0.04 * tgt_leg_len, 0.035))
            rel_drop = max(0.0, rest_ankle_h - rest_toe_h) if toe_roles else 0.05 * tgt_leg_len
            ankle_sole = max(0.025, min(0.18 * tgt_leg_len, toe_sole + rel_drop))

        sole_hs = [(world[:, bidx[r], :3, 3] @ tgt_up) - ankle_sole for r in foot_roles]
        sole_hs.extend([(world[:, bidx[r], :3, 3] @ tgt_up) - toe_sole for r in toe_roles])
        raw_min_sole = np.minimum.reduce(sole_hs)
        dz_ground = _sg5_smooth((floor_z + z_lift) - raw_min_sole)
        for f in range(t_src):
            add_world_translation(loc[f], parents, i_hips, float(dz_ground[f]) * tgt_up)
        world = local_to_world_batch(loc, parents)

    out_fps = src_fps
    foot_contacts_out = None
    if "foot_contacts" in flowhmr_data:
        fc = np.asarray(flowhmr_data["foot_contacts"], dtype=np.float32)
        if len(fc) == t_src:
            foot_contacts_out = fc

    if target_fps is not None and abs(float(target_fps) - src_fps) > 1e-3:
        world = resample_world_slerp(world, parents, src_fps=src_fps, dst_fps=float(target_fps))
        out_fps = float(target_fps)
        if foot_contacts_out is not None:
            t_new = len(world)
            xq = np.linspace(0.0, float(t_src - 1), t_new)
            xs = np.arange(t_src, dtype=np.float64)
            foot_contacts_out = np.column_stack([np.interp(xq, xs, foot_contacts_out[:, c]) for c in range(foot_contacts_out.shape[1])]).astype(np.float32)

    t_out = len(world)
    hand_l = hand_r = None
    if cropped_hands is not None:
        hand_l, hand_r = _resample_cropped_hands(cropped_hands, t_out, out_fps)

    body_mapped = sum(1 for j in idx_to_smpl.values() if j < 22)
    finger_mapped = sum(1 for j in idx_to_smpl.values() if j >= 22)
    report = {
        "frames_in": t_src,
        "frames_out": t_out,
        "src_fps": round(src_fps, 3),
        "out_fps": round(out_fps, 3),
        "target_bones": n_bones,
        "mapped_body_joints": body_mapped,
        "mapped_finger_joints": finger_mapped,
        "detected_rest_fwd": [round(float(x), 3) for x in tgt_fwd],
        "detected_rest_left": [round(float(x), 3) for x in tgt_left],
        "detected_rest_up": [round(float(x), 3) for x in tgt_up],
        "smpl_leg_len_m": round(smpl_leg_len, 4),
        "target_leg_len_m": round(tgt_leg_len, 4),
        "leg_scale_ratio": round(s_leg, 4),
        "keep_global_xy": bool(keep_global_xy),
        "ground_mode": ground_mode,
        "has_cropped_hands": cropped_hands is not None,
    }
    payload: dict[str, Any] = {
        "fps": out_fps,
        "report": report,
        "foot_contacts": foot_contacts_out,
        "hand_L": hand_l,
        "hand_R": hand_r,
    }
    return world, payload
