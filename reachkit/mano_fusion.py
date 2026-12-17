"""Pure NumPy/SciPy Stage-1 WiLoR MANO -> FlowHMR SMPL-H hand & wrist fusion.

Fuses camera-space 3D hand predictions from WiLoR (`global_orient_L/R`,
`hand_pose_L/R`, `bbox_L/R`, `conf_L/R`) into a standard 52-joint FlowHMR SMPL-H
clip (`poses (T, 52, 3)`) so downstream `reachkit.retarget.retarget_smplh_to_rig`
consumes full 3-DOF wrists, 50/50 forearm pronation/supination twist, and 30
MANO finger joints seamlessly without modifying `bake_motion.py`.

Zero heavy ML dependencies: pure Python + NumPy + SciPy only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from reachkit.kinematics import minimal_arc_rot
from reachkit.skeleton import SMPLH_PARENTS, canonical_smplh_rest_joints

# SMPL-H joint indices for arms, wrists, and contiguous MANO fingers
SMPLH_LEFT_FOREARM_IDX = 18
SMPLH_RIGHT_FOREARM_IDX = 19
SMPLH_LEFT_WRIST_IDX = 20
SMPLH_RIGHT_WRIST_IDX = 21
SMPLH_LEFT_FINGER_SLICE = slice(22, 37)   # 15 joints: Index, Middle, Pinky, Ring, Thumb
SMPLH_RIGHT_FINGER_SLICE = slice(37, 52)  # 15 joints: Index, Middle, Pinky, Ring, Thumb

# YZ-plane reflection M = diag(-1, 1, 1) mapping Right MANO <-> Left MANO
MANO_MIRROR_MATRIX = np.diag([-1.0, 1.0, 1.0]).astype(np.float64)
_MANO_MIRROR_SIGN_MAT = np.array(
    [
        [+1.0, -1.0, -1.0],
        [-1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=np.float64,
)
_MANO_MIRROR_ROTVEC_SIGN = np.array([+1.0, -1.0, -1.0], dtype=np.float64)

# Nominal rotation from OpenCV camera (+X right, +Y down, +Z forward) to
# FlowHMR saved SMPL-H world (+X right/left-of-facing-dancer, +Y up, +Z toward camera).
OPENCV_TO_FLOWHMR_NOMINAL = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_EYE3 = np.eye(3, dtype=np.float64)
_SG5_KERNEL = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0


def mirror_mano_rotmat(rotmat: np.ndarray) -> np.ndarray:
    """Apply exact YZ-plane reflection conjugation `M @ R @ M` (`M = diag(-1, 1, 1)`).

    Maps right-hand canonical MANO SO(3) rotation matrices `(..., 3, 3)` into exact
    left-hand SMPL-H SO(3) rotation matrices (`det = +1`, involutory).
    """
    arr = np.asarray(rotmat, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrix shape (..., 3, 3), got {arr.shape}")
    return arr * _MANO_MIRROR_SIGN_MAT


def mirror_mano_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Apply exact YZ-plane reflection `(+wx, -wy, -wz)` to MANO axis-angle vectors `(..., 3)`.

    Algebraically equivalent to `log(M @ exp([w]_x) @ M)` where `M = diag(-1, 1, 1)`.
    """
    arr = np.asarray(rotvec, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected rotation vector shape (..., 3), got {arr.shape}")
    return arr * _MANO_MIRROR_ROTVEC_SIGN


def _quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] = -out[..., :3]
    return out


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-last `(x, y, z, w)` quaternions matching SciPy `Rotation`."""
    v1, w1 = q1[..., :3], q1[..., 3:4]
    v2, w2 = q2[..., :3], q2[..., 3:4]
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    w = w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True)
    return np.concatenate([v, w], axis=-1)


def _quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Zero-norm quaternion encountered")
    return q / norm


def _quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Shortest-arc vectorized SLERP for scalar-last `(x, y, z, w)` quaternions."""
    a = _quat_normalize_xyzw(np.asarray(q0, dtype=np.float64))
    b = _quat_normalize_xyzw(np.asarray(q1, dtype=np.float64))
    a, b = np.broadcast_arrays(a, b)
    a = a.copy()
    b = b.copy()

    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim == a.ndim - 1:
        t_arr = t_arr[..., None]
    t_arr = np.clip(t_arr, 0.0, 1.0)

    dot = np.sum(a * b, axis=-1, keepdims=True)
    flip = dot < 0.0
    b = np.where(flip, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    linear_mask = dot > (1.0 - 1e-8)
    safe_dot = np.where(linear_mask, 0.0, dot)
    theta = np.arccos(safe_dot)
    sin_theta = np.where(linear_mask, 1.0, np.sin(theta))

    w0 = np.where(linear_mask, 1.0 - t_arr, np.sin((1.0 - t_arr) * theta) / sin_theta)
    w1 = np.where(linear_mask, t_arr, np.sin(t_arr * theta) / sin_theta)
    out = w0 * a + w1 * b
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def swing_twist_decompose(q_xyzw: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact quaternion Swing-Twist decomposition `q = q_swing * q_twist` around `axis`.

    Uses scalar-last `(x, y, z, w)` convention matching `scipy.spatial.transform.Rotation.as_quat()`.
    Handles the 180-degree pure-swing singularity (`w = 0` and `v . u = 0`) cleanly by assigning
    identity twist `(0, 0, 0, 1)` and full swing `q`.

    Args:
        q_xyzw: Unit (or non-zero) quaternion(s) of shape `(4,)` or `(..., 4)` in `(x, y, z, w)` order.
        axis: Twist axis vector of shape `(3,)` or broadcastable `(..., 3)` (normalized internally).

    Returns:
        `(q_swing, q_twist)`, both unit quaternions in `(x, y, z, w)` order with the same shape as
        `q_xyzw`, satisfying `q_swing * q_twist == q_norm`, `v_twist || axis`, and `v_swing _|_ axis`.
    """
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion shape (..., 4), got {q.shape}")
    q = _quat_normalize_xyzw(q)

    u = np.asarray(axis, dtype=np.float64)
    if u.ndim < 1 or u.shape[-1] != 3:
        raise ValueError(f"Expected axis shape (..., 3), got {u.shape}")
    u_norm = np.linalg.norm(u, axis=-1, keepdims=True)
    if np.any(u_norm < 1e-12):
        raise ValueError("Zero-norm twist axis encountered")
    u = u / u_norm
    u = np.broadcast_to(u, q.shape[:-1] + (3,))

    v = q[..., :3]
    w = q[..., 3:4]
    proj_scalar = np.sum(v * u, axis=-1, keepdims=True)
    p = np.concatenate([proj_scalar * u, w], axis=-1)
    p_norm = np.linalg.norm(p, axis=-1, keepdims=True)

    singular = p_norm < 1e-10
    safe_norm = np.where(singular, 1.0, p_norm)
    q_twist_reg = p / safe_norm

    identity_q = np.zeros_like(q)
    identity_q[..., 3] = 1.0
    q_twist = np.where(singular, identity_q, q_twist_reg)

    q_swing_reg = _quat_mul_xyzw(q, _quat_conj_xyzw(q_twist))
    q_swing_reg = q_swing_reg / np.maximum(np.linalg.norm(q_swing_reg, axis=-1, keepdims=True), 1e-12)
    q_swing = np.where(singular, q, q_swing_reg)
    return q_swing, q_twist


def _clamp_swing_quat_xyzw(q_swing: np.ndarray, max_angle_rad: float) -> np.ndarray:
    """Clamp pure swing quaternion(s) to cone angle `<= max_angle_rad` while preserving swing axis."""
    q = _quat_normalize_xyzw(np.asarray(q_swing, dtype=np.float64))
    # Canonicalize to w >= 0 so angle lies in [0, pi]
    sign = np.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    q = q * sign

    v = q[..., :3]
    w = q[..., 3:4]
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, w)

    exceed = angle > float(max_angle_rad)
    if not np.any(exceed):
        return q
    half_max = 0.5 * float(max_angle_rad)
    safe_v_norm = np.where(v_norm < 1e-12, 1.0, v_norm)
    axis = v / safe_v_norm
    q_clamped = np.concatenate(
        [axis * math.sin(half_max), np.full_like(w, math.cos(half_max))],
        axis=-1,
    )
    return np.where(exceed, q_clamped, q)


def _geodesic_angle_mat(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Exact full-precision geodesic angle in radians `[0, pi]` between SO(3) matrices `r1` and `r2`."""
    rel = np.swapaxes(r1, -1, -2) @ r2
    s0 = rel[..., 2, 1] - rel[..., 1, 2]
    s1 = rel[..., 0, 2] - rel[..., 2, 0]
    s2 = rel[..., 1, 0] - rel[..., 0, 1]
    sin_term = 0.5 * np.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    cos_term = 0.5 * (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0)
    return np.arctan2(sin_term, cos_term)


def _project_so3(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize and project `(..., 3, 3)` matrices onto SO(3), returning `(R_clean, valid_mask)`."""
    arr = np.asarray(mats, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected matrix shape (..., 3, 3), got {arr.shape}")
    lead_shape = arr.shape[:-2]
    is_finite = np.all(np.isfinite(arr), axis=(-2, -1))
    clean = np.where(is_finite[..., None, None], arr, _EYE3)

    u, s, vt = np.linalg.svd(clean)
    det_raw = np.linalg.det(clean)
    valid = is_finite & (s[..., -1] > 0.5) & (s[..., 0] < 1.5) & (det_raw > 0.5)

    r = u @ vt
    det_r = np.linalg.det(r)
    neg = det_r < 0.0
    if np.any(neg):
        u_fix = u.copy()
        u_fix[..., :, -1] *= np.where(neg, -1.0, 1.0)[..., None]
        r = u_fix @ vt

    r_out = np.where(valid[..., None, None], r, _EYE3)
    return r_out.reshape(lead_shape + (3, 3)), valid.reshape(lead_shape)


def _load_smplh_rest_joints(smplh_model_path: Path | None = None) -> np.ndarray:
    if smplh_model_path is not None:
        with np.load(smplh_model_path, allow_pickle=True) as sm:
            j52 = (sm["J_regressor"] @ sm["v_template"]).astype(np.float64)
            return j52 - j52[0:1]
    return canonical_smplh_rest_joints()


def compute_smplh_fk(
    poses: np.ndarray,
    trans: np.ndarray | None = None,
    rest_joints: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 52-joint SMPL-H forward kinematics (`r_world (T, 52, 3, 3)`, `pos_world (T, 52, 3)`)."""
    poses_arr = np.asarray(poses, dtype=np.float64)
    if poses_arr.ndim != 3 or poses_arr.shape[1:] != (52, 3):
        raise ValueError(f"Expected poses shape (T, 52, 3), got {poses_arr.shape}")
    t_len = int(poses_arr.shape[0])
    j52 = canonical_smplh_rest_joints() if rest_joints is None else np.asarray(rest_joints, dtype=np.float64)
    if j52.shape != (52, 3):
        raise ValueError(f"Expected rest_joints shape (52, 3), got {j52.shape}")

    tr = np.zeros((t_len, 3), dtype=np.float64) if trans is None else np.asarray(trans, dtype=np.float64)
    if tr.shape != (t_len, 3):
        raise ValueError(f"Expected trans shape ({t_len}, 3), got {tr.shape}")

    r_local = Rotation.from_rotvec(poses_arr.reshape(-1, 3)).as_matrix().reshape(t_len, 52, 3, 3)
    r_world = np.zeros((t_len, 52, 3, 3), dtype=np.float64)
    pos_world = np.zeros((t_len, 52, 3), dtype=np.float64)
    r_world[:, 0] = r_local[:, 0]
    pos_world[:, 0] = tr
    for j in range(1, 52):
        p = SMPLH_PARENTS[j]
        r_world[:, j] = r_world[:, p] @ r_local[:, j]
        pos_world[:, j] = pos_world[:, p] + np.einsum("tij,j->ti", r_world[:, p], j52[j] - j52[p])
    return r_world, pos_world


def compute_crop_ray_rotation(bbox_xyxy: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Compute off-center crop perspective ray correction `R_ray = MinimalArcRot(e_z -> r)`.

    Maps rotations from a virtual crop camera aimed at the bbox center `(cx, cy)` into
    the full OpenCV camera frame (`+X` right, `+Y` down, `+Z` forward).

    Args:
        bbox_xyxy: Bounding box `[x1, y1, x2, y2]` of shape `(4,)` or `(T, 4)`.
        K: Camera intrinsics matrix of shape `(3, 3)` or `(T, 3, 3)`.

    Returns:
        SO(3) rotation matrix of shape `(3, 3)` (if single) or `(T, 3, 3)` (if batched).
    """
    box = np.asarray(bbox_xyxy, dtype=np.float64)
    single = box.ndim == 1
    if single:
        box = box[None, :]
    if box.ndim != 2 or box.shape[1] != 4:
        raise ValueError(f"Expected bbox_xyxy shape (4,) or (T, 4), got {bbox_xyxy.shape}")
    t_len = int(box.shape[0])

    k_arr = np.asarray(K, dtype=np.float64)
    if k_arr.ndim == 2 and k_arr.shape == (3, 3):
        k_arr = np.broadcast_to(k_arr[None], (t_len, 3, 3))
    elif k_arr.ndim != 3 or k_arr.shape != (t_len, 3, 3):
        raise ValueError(f"Expected K shape (3, 3) or ({t_len}, 3, 3), got {k_arr.shape}")

    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    out = np.broadcast_to(_EYE3, (t_len, 3, 3)).copy()
    for t in range(t_len):
        x1, y1, x2, y2 = box[t]
        if not np.all(np.isfinite(box[t])) or (x2 - x1) <= 1e-6 or (y2 - y1) <= 1e-6:
            continue
        kt = k_arr[t]
        if not np.all(np.isfinite(kt)) or abs(float(np.linalg.det(kt))) < 1e-12:
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ray = np.linalg.solve(kt, np.array([cx, cy, 1.0], dtype=np.float64))
        rn = float(np.linalg.norm(ray))
        if rn < 1e-12:
            continue
        ray /= rn
        if ray[2] < 0.0:
            ray = -ray
        out[t] = minimal_arc_rot(ez, ray)
    return out[0] if single else out


def estimate_camera_calibration_wahba(
    r_target_world: np.ndarray,
    r_source_world: np.ndarray,
    weights: np.ndarray,
    *,
    max_cal_deg: float = 35.0,
    min_frames: int = 15,
    huber_deg: float = 15.0,
    n_iters: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate clip-wide gravity calibration `R_cal in SO(3)` minimizing robust Huber Wahba loss.

    Finds constant `R_cal` such that `R_cal @ r_source_world[i] ~= r_target_world[i]`.
    Falls back to identity if fewer than `min_frames` positive-weight samples exist, and
    clamps the geodesic calibration angle to `<= max_cal_deg`.
    """
    tgt = np.asarray(r_target_world, dtype=np.float64)
    src = np.asarray(r_source_world, dtype=np.float64)
    w0 = np.asarray(weights, dtype=np.float64).reshape(-1)
    if tgt.shape != src.shape or tgt.ndim != 3 or tgt.shape[1:] != (3, 3):
        raise ValueError(f"Expected matching (N, 3, 3) rotation arrays, got {tgt.shape} vs {src.shape}")
    if len(w0) != len(tgt):
        raise ValueError(f"weights length {len(w0)} != samples {len(tgt)}")

    keep = np.isfinite(w0) & (w0 > 0.0)
    n_used = int(np.sum(keep))
    if n_used < int(min_frames):
        return _EYE3.copy(), {
            "used_samples": n_used,
            "raw_angle_deg": 0.0,
            "angle_deg": 0.0,
            "clamped": False,
            "fallback_identity": True,
            "median_residual_deg": 0.0,
            "R_cal": _EYE3.tolist(),
        }

    a = tgt[keep]
    b = src[keep]
    base_w = w0[keep]
    huber_rad = math.radians(max(float(huber_deg), 1e-3))

    def _solve_svd(cur_w: np.ndarray) -> np.ndarray:
        h = np.einsum("n,nij,nkj->ik", cur_w, a, b)
        if float(np.linalg.norm(h)) < 1e-12:
            return _EYE3.copy()
        u, _, vt = np.linalg.svd(h)
        d = np.array([1.0, 1.0, 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0], dtype=np.float64)
        return (u * d[None, :]) @ vt

    r_cal = _solve_svd(base_w)
    for _ in range(max(1, int(n_iters))):
        pred = np.einsum("ij,njk->nik", r_cal, b)
        res = _geodesic_angle_mat(a, pred)
        huber_w = np.where(res <= huber_rad, 1.0, huber_rad / np.maximum(res, 1e-8))
        r_next = _solve_svd(base_w * huber_w)
        step = float(_geodesic_angle_mat(r_cal, r_next))
        r_cal = r_next
        if step < 1e-7:
            break

    rv = Rotation.from_matrix(r_cal).as_rotvec()
    raw_angle_rad = float(np.linalg.norm(rv))
    raw_angle_deg = math.degrees(raw_angle_rad)
    max_cal_rad = math.radians(float(max_cal_deg))
    clamped = False
    if raw_angle_rad > max_cal_rad and raw_angle_rad > 1e-12:
        r_cal = Rotation.from_rotvec(rv * (max_cal_rad / raw_angle_rad)).as_matrix()
        clamped = True

    final_angle_deg = math.degrees(float(np.linalg.norm(Rotation.from_matrix(r_cal).as_rotvec())))
    final_pred = np.einsum("ij,njk->nik", r_cal, b)
    med_res_deg = math.degrees(float(np.median(_geodesic_angle_mat(a, final_pred))))

    return r_cal, {
        "used_samples": n_used,
        "raw_angle_deg": round(raw_angle_deg, 4),
        "angle_deg": round(final_angle_deg, 4),
        "clamped": clamped,
        "fallback_identity": False,
        "median_residual_deg": round(med_res_deg, 4),
        "R_cal": [[round(float(x), 6) for x in row] for row in r_cal],
    }


def split_forearm_wrist_twist(
    r_fa_loc_fh: np.ndarray,
    r_swing_fused: np.ndarray,
    r_twist_fused: np.ndarray,
    r_twist_fh: np.ndarray,
    forearm_axis: np.ndarray,
    *,
    split: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact 50/50 forearm-wrist twist split around forearm shaft `forearm_axis`.

    Computes `delta_tw = R_twist_fh^T @ R_twist_fused` (pure twist around `u_s`), transfers
    `split` of `delta_tw` onto the forearm's right side (`R_fa_new = R_fa_fh @ R_tw_half`)
    and removes it from the wrist's left side (`R_w_new = R_tw_half^T @ R_swing_fused @ R_twist_fused`).

    Exact invariants:
      - `R_fa_new @ u_s == R_fa_fh @ u_s`  (zero wrist 3D position drift!)
      - `R_fa_new @ R_w_new == R_fa_fh @ R_swing_fused @ R_twist_fused`  (zero world wrist rot error!)
    """
    u = np.asarray(forearm_axis, dtype=np.float64)
    un = float(np.linalg.norm(u))
    if un < 1e-12:
        raise ValueError("Zero-norm forearm_axis")
    u = u / un

    r_fa = np.asarray(r_fa_loc_fh, dtype=np.float64)
    r_sw = np.asarray(r_swing_fused, dtype=np.float64)
    r_tw = np.asarray(r_twist_fused, dtype=np.float64)
    r_tw0 = np.asarray(r_twist_fh, dtype=np.float64)

    single = r_fa.ndim == 2
    if single:
        r_fa = r_fa[None]
        r_sw = r_sw[None]
        r_tw = r_tw[None]
        r_tw0 = r_tw0[None]

    q_tw_fh = Rotation.from_matrix(r_tw0).as_quat()
    q_tw_fu = Rotation.from_matrix(r_tw).as_quat()
    q_delta = _quat_mul_xyzw(_quat_conj_xyzw(q_tw_fh), q_tw_fu)
    # Canonicalize to w >= 0 for shortest-arc twist angle in [-pi, pi]
    q_delta = np.where(q_delta[..., 3:4] < 0.0, -q_delta, q_delta)
    s_proj = np.sum(q_delta[..., :3] * u[None, :], axis=-1)
    delta_angle = 2.0 * np.arctan2(s_proj, q_delta[..., 3])

    split_rotvec = (float(split) * delta_angle)[:, None] * u[None, :]
    r_tw_half = Rotation.from_rotvec(split_rotvec).as_matrix()

    r_fa_new = r_fa @ r_tw_half
    r_w_new = np.swapaxes(r_tw_half, -1, -2) @ r_sw @ r_tw
    if single:
        return r_fa_new[0], r_w_new[0]
    return r_fa_new, r_w_new


def _sg5_smooth(arr: np.ndarray) -> np.ndarray:
    """5-tap cubic Savitzky-Golay filter matching `reachkit/retarget.py`."""
    if len(arr) < 5:
        return arr.copy()
    pad = np.pad(arr, ((2, 2),) + ((0, 0),) * (arr.ndim - 1), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(5):
        out += _SG5_KERNEL[i] * pad[i : i + len(arr)]
    return out


def _extract_image_size_hw(
    wilor_data: Mapping[str, Any],
    camera_data: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    for src in (wilor_data, camera_data):
        if src is not None and "image_size_hw" in src:
            hw = np.asarray(src["image_size_hw"]).reshape(-1)
            if len(hw) >= 2 and float(hw[0]) > 0 and float(hw[1]) > 0:
                return int(round(float(hw[0]))), int(round(float(hw[1])))
    return None


def _build_camera_transforms(
    t_len: int,
    wilor_data: Mapping[str, Any],
    camera_data: Mapping[str, Any] | None,
    default_focal_ratio: float,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Build per-frame `(R_world_from_cam_nom (T, 3, 3), K (T, 3, 3) | None, meta)`."""
    r_nom = np.broadcast_to(OPENCV_TO_FLOWHMR_NOMINAL[None], (t_len, 3, 3)).copy()
    has_extrinsics = False
    if camera_data is not None:
        rt_raw = None
        for key in ("camera_RT", "RT", "R_w2c"):
            if key in camera_data:
                rt_raw = np.asarray(camera_data[key], dtype=np.float64)
                break
        if rt_raw is not None:
            if rt_raw.ndim == 2 and rt_raw.shape in ((4, 4), (3, 3)):
                rt_raw = np.broadcast_to(rt_raw[None], (t_len,) + rt_raw.shape)
            elif rt_raw.ndim != 3 or rt_raw.shape[0] != t_len or rt_raw.shape[1:] not in ((4, 4), (3, 3)):
                raise ValueError(
                    f"Expected camera extrinsics shape ({t_len}, 4, 4) or ({t_len}, 3, 3), got {rt_raw.shape}"
                )
            r_w2c, valid_rt = _project_so3(rt_raw[:, :3, :3])
            if not np.all(valid_rt):
                raise ValueError("Invalid/non-SO(3) rotation encountered in camera extrinsics")
            r_c2w = np.swapaxes(r_w2c, -1, -2)
            r_cam0_from_camt = r_w2c[0:1] @ r_c2w
            r_nom = OPENCV_TO_FLOWHMR_NOMINAL[None] @ r_cam0_from_camt
            has_extrinsics = True

    wilor_hw = _extract_image_size_hw(wilor_data, None)
    cam_hw = _extract_image_size_hw({}, camera_data)
    img_hw = wilor_hw if wilor_hw is not None else cam_hw

    k_mat: np.ndarray | None = None
    has_intrinsics = False
    if camera_data is not None and "K" in camera_data:
        k_in = np.asarray(camera_data["K"], dtype=np.float64)
        if k_in.ndim == 2 and k_in.shape == (3, 3):
            k_mat = np.broadcast_to(k_in[None], (t_len, 3, 3)).copy()
        elif k_in.ndim == 3 and k_in.shape == (t_len, 3, 3):
            k_mat = k_in.copy()
        else:
            raise ValueError(f"Expected camera K shape (3, 3) or ({t_len}, 3, 3), got {k_in.shape}")
        if wilor_hw is not None and cam_hw is not None and wilor_hw != cam_hw:
            sy = float(wilor_hw[0]) / float(cam_hw[0])
            sx = float(wilor_hw[1]) / float(cam_hw[1])
            k_mat[:, 0, :] *= sx
            k_mat[:, 1, :] *= sy
        has_intrinsics = True
    elif img_hw is not None:
        h_px, w_px = img_hw
        f_px = float(default_focal_ratio) * float(max(h_px, w_px))
        k_prior = np.array(
            [
                [f_px, 0.0, 0.5 * float(w_px)],
                [0.0, f_px, 0.5 * float(h_px)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        k_mat = np.broadcast_to(k_prior[None], (t_len, 3, 3)).copy()

    return r_nom, k_mat, {
        "has_camera_extrinsics": has_extrinsics,
        "has_camera_intrinsics": has_intrinsics,
        "image_size_hw": list(img_hw) if img_hw is not None else None,
    }


def _compute_velocity_gate(r_loc: np.ndarray, c_base: np.ndarray) -> np.ndarray:
    """Compute glitch-isolated temporal velocity gate `c_vel` in `[0, 1]`.

    Measures angular speed relative to the nearest valid neighboring frames (`c_base > 0.2`)
    taking `min(speed_from_prev, speed_to_next)` so a 1-frame spike is cleanly rejected without
    penalizing its clean adjacent frames or post-occlusion re-acquisitions.
    """
    t_len = len(r_loc)
    if t_len <= 1:
        return np.ones(t_len, dtype=np.float64)

    valid_idx = np.flatnonzero(c_base > 0.2)
    if len(valid_idx) == 0:
        return np.ones(t_len, dtype=np.float64)

    # Precompute nearest strictly-prior and strictly-next valid frame index for every frame t
    prev_valid = np.full(t_len, -1, dtype=np.int64)
    last = -1
    for t in range(t_len):
        prev_valid[t] = last
        if c_base[t] > 0.2:
            last = t

    next_valid = np.full(t_len, -1, dtype=np.int64)
    nxt = -1
    for t in range(t_len - 1, -1, -1):
        next_valid[t] = nxt
        if c_base[t] > 0.2:
            nxt = t

    dtheta = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        tp = int(prev_valid[t])
        tn = int(next_valid[t])
        d_prev = float(_geodesic_angle_mat(r_loc[tp], r_loc[t])) / float(t - tp) if tp >= 0 else None
        d_next = float(_geodesic_angle_mat(r_loc[t], r_loc[tn])) / float(tn - t) if tn >= 0 else None
        if d_prev is not None and d_next is not None:
            dtheta[t] = min(d_prev, d_next)
        elif d_prev is not None:
            dtheta[t] = d_prev
        elif d_next is not None:
            dtheta[t] = d_next

    thresh = math.radians(45.0)
    sigma = math.radians(25.0)
    excess = np.maximum(0.0, dtheta - thresh)
    return np.exp(-0.5 * (excess / sigma) ** 2)


def _compute_finger_velocity_gate(
    hp_mat: np.ndarray,
    c_base: np.ndarray,
    *,
    thresh_deg: float = 55.0,
    sigma_deg: float = 25.0,
) -> np.ndarray:
    """Compute glitch-isolated temporal velocity gate `c_vel_finger` on 15 hand-local MANO joints.

    Completely independent of FlowHMR's wrist orientation. Uses the 90th-percentile (top 2-3
    joints) geodesic frame-step across the 15 finger joints against the nearest valid
    neighboring frames (`c_base > 0.2`), taking `min(speed_from_prev, speed_to_next)` so
    single-finger or whole-hand glitch spikes are cleanly damped without harming smooth
    motion or post-occlusion re-acquisitions.
    """
    t_len = len(hp_mat)
    if t_len <= 1:
        return np.ones(t_len, dtype=np.float64)

    if not np.any(c_base > 0.2):
        return np.ones(t_len, dtype=np.float64)

    prev_valid = np.full(t_len, -1, dtype=np.int64)
    last = -1
    for t in range(t_len):
        prev_valid[t] = last
        if c_base[t] > 0.2:
            last = t

    next_valid = np.full(t_len, -1, dtype=np.int64)
    nxt = -1
    for t in range(t_len - 1, -1, -1):
        next_valid[t] = nxt
        if c_base[t] > 0.2:
            nxt = t

    dtheta = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        tp = int(prev_valid[t])
        tn = int(next_valid[t])
        d_prev = (
            float(np.percentile(_geodesic_angle_mat(hp_mat[tp], hp_mat[t]), 90)) / float(t - tp)
            if tp >= 0
            else None
        )
        d_next = (
            float(np.percentile(_geodesic_angle_mat(hp_mat[t], hp_mat[tn]), 90)) / float(tn - t)
            if tn >= 0
            else None
        )
        if d_prev is not None and d_next is not None:
            dtheta[t] = min(d_prev, d_next)
        elif d_prev is not None:
            dtheta[t] = d_prev
        elif d_next is not None:
            dtheta[t] = d_next

    thresh = math.radians(float(thresh_deg))
    sigma = math.radians(max(float(sigma_deg), 1e-3))
    excess = np.maximum(0.0, dtheta - thresh)
    return np.exp(-0.5 * (excess / sigma) ** 2)


def _compute_spatial_gates(
    pos_fh_world: np.ndarray,
    r_world_from_cam_nom: np.ndarray,
    k_mat: np.ndarray | None,
    img_hw: tuple[int, int] | None,
    bbox_l: np.ndarray,
    conf_l: np.ndarray,
    bbox_r: np.ndarray,
    conf_r: np.ndarray,
    *,
    min_reproj_samples: int = 15,
    huber_px: float = 25.0,
    n_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute physics-based 3D-to-2D FlowHMR palm reprojection spatial gates (with 2D fallback).

    Rejects spatial teleport false positives (e.g. white boots / knees) and L/R proximity swaps
    by solving a single clip-level actor pinhole translation `T0 = [tx, ty, tz]` via Huber IRLS
    between FlowHMR 3D palm centers and detected 2D hand centers, falling back to a 15-frame
    temporal median trajectory outlier guard when intrinsics are unavailable or camera translation
    violates the static-offset pinhole model.
    """
    t_len = len(pos_fh_world)
    c_sp_l = np.ones(t_len, dtype=np.float64)
    c_sp_r = np.ones(t_len, dtype=np.float64)

    def _box_stats(bb: np.ndarray, cf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = np.maximum(0.0, bb[:, 2] - bb[:, 0])
        h = np.maximum(0.0, bb[:, 3] - bb[:, 1])
        sz = np.maximum(w, h)
        ctr = np.stack([0.5 * (bb[:, 0] + bb[:, 2]), 0.5 * (bb[:, 1] + bb[:, 3])], axis=-1)
        det = np.all(np.isfinite(bb), axis=-1) & (cf > 0.28) & (w > 1e-6) & (h > 1e-6)
        return ctr, sz, det

    ctr_l, sz_l, det_l = _box_stats(bbox_l, conf_l)
    ctr_r, sz_r, det_r = _box_stats(bbox_r, conf_r)

    if img_hw is not None:
        img_diag = math.hypot(float(img_hw[0]), float(img_hw[1]))
    else:
        extents: list[float] = []
        for bb, det in ((bbox_l, det_l), (bbox_r, det_r)):
            if np.any(det):
                xs = np.concatenate([bb[det, 0], bb[det, 2]])
                ys = np.concatenate([bb[det, 1], bb[det, 3]])
                extents.append(math.hypot(float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))))
        img_diag = max(max(extents) if extents else 0.0, 500.0)

    meta: dict[str, Any] = {
        "mode": "none",
        "reproj_median_px": None,
        "t0_cam_m": None,
        "img_diag_px": round(img_diag, 2),
        "rejected_spatial_left": 0,
        "rejected_spatial_right": 0,
        "rejected_swap_left": 0,
        "rejected_swap_right": 0,
    }

    # 1. Try physics-based 3D-to-2D FlowHMR palm reprojection gate
    use_reproj = False
    t0_sol: np.ndarray | None = None
    reproj_med_px: float | None = None
    pc_l = pc_r = None

    if k_mat is not None and t_len > 0:
        p_l = 0.5 * (pos_fh_world[:, SMPLH_LEFT_WRIST_IDX] + pos_fh_world[:, 25])
        p_r = 0.5 * (pos_fh_world[:, SMPLH_RIGHT_WRIST_IDX] + pos_fh_world[:, 40])
        r_c_from_w = np.swapaxes(r_world_from_cam_nom, -1, -2)
        pc_l = np.einsum("tij,tj->ti", r_c_from_w, p_l)
        pc_r = np.einsum("tij,tj->ti", r_c_from_w, p_r)

        obs_p_list: list[np.ndarray] = []
        obs_uv_list: list[np.ndarray] = []
        obs_k_list: list[np.ndarray] = []
        for pc, ctr, det, cf in ((pc_l, ctr_l, det_l, conf_l), (pc_r, ctr_r, det_r, conf_r)):
            ok = det & (cf > 0.35)
            if np.any(ok):
                obs_p_list.append(pc[ok])
                obs_uv_list.append(ctr[ok])
                obs_k_list.append(k_mat[ok])

        if obs_p_list:
            p_all = np.concatenate(obs_p_list, axis=0)
            uv_all = np.concatenate(obs_uv_list, axis=0)
            k_all = np.concatenate(obs_k_list, axis=0)
            if len(p_all) >= int(min_reproj_samples):
                fx = k_all[:, 0, 0]
                fy = k_all[:, 1, 1]
                cx = k_all[:, 0, 2]
                cy = k_all[:, 1, 2]
                n_obs = len(p_all)
                a_mat = np.zeros((2 * n_obs, 3), dtype=np.float64)
                b_vec = np.zeros(2 * n_obs, dtype=np.float64)
                du = uv_all[:, 0] - cx
                dv = uv_all[:, 1] - cy
                a_mat[0::2, 0] = fx
                a_mat[0::2, 2] = -du
                b_vec[0::2] = du * p_all[:, 2] - fx * p_all[:, 0]
                a_mat[1::2, 1] = fy
                a_mat[1::2, 2] = -dv
                b_vec[1::2] = dv * p_all[:, 2] - fy * p_all[:, 1]

                t0, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
                if np.all(np.isfinite(t0)):
                    for _ in range(max(1, int(n_iters))):
                        z_cam = p_all[:, 2] + t0[2]
                        z_safe = np.maximum(z_cam, 0.3)
                        u_pred = fx * (p_all[:, 0] + t0[0]) / z_safe + cx
                        v_pred = fy * (p_all[:, 1] + t0[1]) / z_safe + cy
                        err = np.where(z_cam > 0.1, np.hypot(u_pred - uv_all[:, 0], v_pred - uv_all[:, 1]), 1e4)
                        w_h = np.where(err <= float(huber_px), 1.0, float(huber_px) / np.maximum(err, 1e-6))
                        sw = np.sqrt(w_h) / z_safe
                        sw2 = np.repeat(sw, 2)
                        t0_next, *_ = np.linalg.lstsq(a_mat * sw2[:, None], b_vec * sw2, rcond=None)
                        if not np.all(np.isfinite(t0_next)):
                            break
                        step = float(np.linalg.norm(t0_next - t0))
                        t0 = t0_next
                        if step < 1e-6:
                            break

                    z_final = p_all[:, 2] + t0[2]
                    if np.all(np.isfinite(t0)) and float(t0[2]) > 0.3 and float(np.median(z_final)) > 0.3:
                        z_safe = np.maximum(z_final, 0.1)
                        err_final = np.where(
                            z_final > 0.1,
                            np.hypot(
                                fx * (p_all[:, 0] + t0[0]) / z_safe + cx - uv_all[:, 0],
                                fy * (p_all[:, 1] + t0[1]) / z_safe + cy - uv_all[:, 1],
                            ),
                            1e4,
                        )
                        med_err = float(np.median(err_final))
                        if med_err < 0.16 * img_diag:
                            use_reproj = True
                            t0_sol = t0
                            reproj_med_px = med_err

    if use_reproj and t0_sol is not None and k_mat is not None and pc_l is not None and pc_r is not None:
        fx_t = k_mat[:, 0, 0]
        fy_t = k_mat[:, 1, 1]
        cx_t = k_mat[:, 0, 2]
        cy_t = k_mat[:, 1, 2]

        zl = pc_l[:, 2] + t0_sol[2]
        zr = pc_r[:, 2] + t0_sol[2]
        z_ok_l = zl > 0.1
        z_ok_r = zr > 0.1
        uv_l = np.stack(
            [
                fx_t * (pc_l[:, 0] + t0_sol[0]) / np.maximum(zl, 0.1) + cx_t,
                fy_t * (pc_l[:, 1] + t0_sol[1]) / np.maximum(zl, 0.1) + cy_t,
            ],
            axis=-1,
        )
        uv_r = np.stack(
            [
                fx_t * (pc_r[:, 0] + t0_sol[0]) / np.maximum(zr, 0.1) + cx_t,
                fy_t * (pc_r[:, 1] + t0_sol[1]) / np.maximum(zr, 0.1) + cy_t,
            ],
            axis=-1,
        )

        soft_thr = 0.13 * img_diag
        for side_name, ctr_s, sz_s, det_s, uv_own, uv_oth, z_ok_own, z_ok_oth, c_dst in (
            ("left", ctr_l, sz_l, det_l, uv_l, uv_r, z_ok_l, z_ok_r, c_sp_l),
            ("right", ctr_r, sz_r, det_r, uv_r, uv_l, z_ok_r, z_ok_l, c_sp_r),
        ):
            med_box_sz = float(np.median(sz_s[det_s])) if np.any(det_s) else 40.0
            hard_thr = max(0.18 * img_diag, 3.8 * med_box_sz)
            ramp_sigma = max(0.5 * (hard_thr - soft_thr), 1e-3)
            d_own = np.linalg.norm(uv_own - ctr_s, axis=-1)
            d_oth = np.linalg.norm(uv_oth - ctr_s, axis=-1)

            c_val = np.where(
                d_own <= soft_thr,
                1.0,
                np.exp(-0.5 * ((d_own - soft_thr) / ramp_sigma) ** 2),
            )
            hard_out = d_own > hard_thr
            c_val = np.where(hard_out, 0.0, c_val)

            swap_min_dist = max(0.05 * img_diag, 1.2 * med_box_sz)
            is_swap = z_ok_oth & (d_oth < 0.42 * d_own) & (d_own > swap_min_dist)
            c_val = np.where(is_swap, 0.0, c_val)

            active = det_s & z_ok_own
            c_dst[:] = np.where(active, c_val, 1.0)
            meta[f"rejected_spatial_{side_name}"] = int(np.sum(active & (c_dst == 0.0)))
            meta[f"rejected_swap_{side_name}"] = int(np.sum(active & is_swap))

        meta["mode"] = "flowhmr_palm_reproj"
        meta["reproj_median_px"] = round(float(reproj_med_px), 3) if reproj_med_px is not None else None
        meta["t0_cam_m"] = [round(float(x), 4) for x in t0_sol]
        return c_sp_l, c_sp_r, meta

    # 2. Camera-free / moving-camera fallback: 15-frame temporal median trajectory teleport guard
    used_fallback = False
    for side_name, ctr_s, sz_s, det_s, c_dst in (
        ("left", ctr_l, sz_l, det_l, c_sp_l),
        ("right", ctr_r, sz_r, det_r, c_sp_r),
    ):
        det_idx = np.flatnonzero(det_s)
        if len(det_idx) < 3:
            continue
        used_fallback = True
        med_box_sz = float(np.median(sz_s[det_s]))
        fallback_thr = max(0.22 * img_diag, 4.0 * med_box_sz)
        for t in det_idx:
            lo = max(0, int(t) - 7)
            hi = min(t_len - 1, int(t) + 7)
            win = det_idx[(det_idx >= lo) & (det_idx <= hi)]
            if len(win) < 3:
                nearest = np.argsort(np.abs(det_idx - int(t)))[: min(7, len(det_idx))]
                win = det_idx[nearest]
            med_ctr = np.median(ctr_s[win], axis=0)
            if float(np.linalg.norm(ctr_s[int(t)] - med_ctr)) > fallback_thr:
                c_dst[int(t)] = 0.0
        meta[f"rejected_spatial_{side_name}"] = int(np.sum(det_s & (c_dst == 0.0)))

    if used_fallback:
        meta["mode"] = "trajectory_median_fallback"
    return c_sp_l, c_sp_r, meta


def _clamp_four_finger_dorsal_bend(
    r_fin: np.ndarray,
    *,
    is_left: bool,
    max_dorsal_deg: float = 15.0,
) -> tuple[np.ndarray, int]:
    """Clamp abnormal dorsal hyperextension on 4-finger joints (`0..11`) to `<= max_dorsal_deg`.

    Operates on the exact rotated phalanx shaft `v = R @ e_shaft` (`e_shaft = +X` Left, `-X` Right)
    in canonical MANO frame (`+Y` dorsal, `-Y` palmar): gimbal-lock-free, exact L/R mirror-invariant,
    and leaves Thumb joints (`12..14`) untouched.
    """
    if max_dorsal_deg is None or float(max_dorsal_deg) >= 89.9:
        return r_fin, 0

    out = r_fin.copy()
    max_rad = math.radians(max(0.0, float(max_dorsal_deg)))
    sin_max = math.sin(max_rad)
    cos_max = math.cos(max_rad)
    sgn = +1.0 if is_left else -1.0

    # For e_shaft = [sgn, 0, 0], rotated shaft is v = sgn * R[:, :, :, 0]
    v_four = sgn * out[:, :12, :, 0]
    exceed = v_four[:, :, 1] > sin_max
    if not np.any(exceed):
        return out, 0

    clamped_count = 0
    ts, ks = np.nonzero(exceed)
    for t_i, k_i in zip(ts.tolist(), ks.tolist()):
        vt = v_four[t_i, k_i]
        r_xz = math.hypot(float(vt[0]), float(vt[2]))
        if r_xz > 1e-8:
            v_clamped = np.array(
                [float(vt[0]) / r_xz * cos_max, sin_max, float(vt[2]) / r_xz * cos_max],
                dtype=np.float64,
            )
        else:
            v_clamped = np.array([sgn * cos_max, sin_max, 0.0], dtype=np.float64)
        out[t_i, k_i] = minimal_arc_rot(vt, v_clamped) @ out[t_i, k_i]
        clamped_count += 1
    return out, clamped_count


def _find_false_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive `(start, end)` intervals where boolean 1D `mask` is False."""
    runs: list[tuple[int, int]] = []
    t_len = len(mask)
    i = 0
    while i < t_len:
        if not mask[i]:
            j = i
            while j + 1 < t_len and not mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _smoothstep(u: float) -> float:
    t = max(0.0, min(1.0, float(u)))
    return t * t * (3.0 - 2.0 * t)


def _bridge_quats_and_weights(
    q_wilor: np.ndarray,
    valid_obs: np.ndarray,
    c_raw: np.ndarray,
    *,
    conf_smooth_sigma: float,
    gap_slerp_max_frames: int,
    for_fingers: bool,
    finger_conf_full: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Bridge short invalid/occluded gaps via SLERP and smoothly fade long gaps to exact zero at midpoint.

    Invalid frames in unbridged (long or boundary) gaps are gated to `0.0` BEFORE Gaussian
    smoothing, and long interior gaps apply a smooth `C1` midpoint envelope hitting exact `0.0`
    at the edge-hold switch boundary (`mid` and `mid + 1`) so midpoint discontinuities are
    mathematically impossible for any `conf_smooth_sigma`.

    Args:
        q_wilor: `(T, ..., 4)` scalar-last quaternions.
        valid_obs: `(T,)` bool mask of trustworthy WiLoR frames (`c_raw >= low_thresh`).
        c_raw: `(T,)` raw confidence in `[0, 1]`.
        conf_smooth_sigma: 1D Gaussian temporal smoothing sigma (frames).
        gap_slerp_max_frames: Max interior gap length to bridge via SLERP.
        for_fingers: If True, maps valid frames to `clip(c_raw / finger_conf_full, 0, 1)` and
            interpolates weight across short bridged gaps; otherwise operates directly on wrist `c_raw`.

    Returns:
        `(q_bridged, weight_out, short_bridged_count, long_occlusion_count)`
    """
    t_len = len(valid_obs)
    q_out = q_wilor.copy()
    short_bridged = 0
    long_occ = 0

    if not np.any(valid_obs):
        return q_out, np.zeros(t_len, dtype=np.float64), 0, t_len

    if for_fingers:
        w_valid = np.clip(c_raw / max(float(finger_conf_full), 1e-6), 0.0, 1.0)
    else:
        w_valid = np.clip(c_raw, 0.0, 1.0)

    # Gate all invalid frames to 0.0 BEFORE Gaussian smoothing so sub-threshold c_raw never leaks!
    w_pre = np.where(valid_obs, w_valid, 0.0)

    runs = _find_false_runs(valid_obs)
    long_interior_runs: list[tuple[int, int]] = []
    for a, b in runs:
        gap_len = b - a + 1
        is_interior = (a > 0) and (b < t_len - 1)
        if is_interior and gap_len <= int(gap_slerp_max_frames):
            # Short interior gap (blink, brief occlusion, or short boot/flip rejection): exact SLERP bridge
            q_left = q_wilor[a - 1]
            q_right = q_wilor[b + 1]
            w_left = float(w_valid[a - 1])
            w_right = float(w_valid[b + 1])
            denom = float((b + 1) - (a - 1))
            for t in range(a, b + 1):
                alpha = float(t - (a - 1)) / denom
                q_out[t] = _quat_slerp_xyzw(q_left, q_right, alpha)
                if for_fingers:
                    w_pre[t] = (1.0 - alpha) * w_left + alpha * w_right
            short_bridged += gap_len
        else:
            # Long occlusion or boundary gap: keep w_pre[a..b] == 0.0 and edge-hold clean neighbor
            # poses ONLY for the Gaussian fade-out/fade-in tails.
            long_occ += gap_len
            if is_interior:
                mid = (a + b) // 2
                q_out[a : mid + 1] = q_wilor[a - 1]
                q_out[mid + 1 : b + 1] = q_wilor[b + 1]
                long_interior_runs.append((a, b))
            elif a > 0:
                q_out[a : b + 1] = q_wilor[a - 1]
            else:
                q_out[a : b + 1] = q_wilor[b + 1]

    if float(conf_smooth_sigma) > 0.0 and t_len > 1:
        w_out = np.clip(
            gaussian_filter1d(w_pre, sigma=float(conf_smooth_sigma), mode="mirror"),
            0.0,
            1.0,
        )
    else:
        w_out = np.clip(w_pre, 0.0, 1.0)

    # Guarantee smooth exact-zero weight across the switch boundary (mid, mid + 1) of every long
    # interior gap even if conf_smooth_sigma is very large relative to gap length.
    for a, b in long_interior_runs:
        if b <= a:
            w_out[a] = 0.0
            continue
        mid = (a + b) // 2
        if max(float(w_out[mid]), float(w_out[mid + 1])) > 1e-4:
            r_left = float(max(1, mid - a + 1))
            r_right = float(max(1, b - mid))
            for t in range(a, mid + 1):
                w_out[t] *= _smoothstep(float(mid - t) / r_left)
            for t in range(mid + 1, b + 1):
                w_out[t] *= _smoothstep(float(t - (mid + 1)) / r_right)
        else:
            w_out[mid] = 0.0
            if mid + 1 <= b:
                w_out[mid + 1] = 0.0

    return q_out, np.clip(w_out, 0.0, 1.0), short_bridged, long_occ


def _prepare_wilor_hand_arrays(
    wilor_data: Mapping[str, Any],
    side: str,
    t_len: int,
    apply_mirror: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate, sanitize, and optionally mirror WiLoR arrays for one side (`'L'` or `'R'`)."""
    go_key = f"global_orient_{side}"
    hp_key = f"hand_pose_{side}"
    bb_key = f"bbox_{side}"
    cf_key = f"conf_{side}"
    for k in (go_key, hp_key, bb_key, cf_key):
        if k not in wilor_data:
            raise KeyError(f"wilor_data missing required key {k!r}")

    go = np.asarray(wilor_data[go_key], dtype=np.float64)
    if go.ndim == 4 and go.shape[1] == 1 and go.shape[2:] == (3, 3):
        go = go[:, 0]
    if go.shape != (t_len, 3, 3):
        raise ValueError(f"Expected {go_key} shape ({t_len}, 3, 3), got {go.shape}")

    hp = np.asarray(wilor_data[hp_key], dtype=np.float64)
    if hp.shape != (t_len, 15, 3, 3):
        raise ValueError(f"Expected {hp_key} shape ({t_len}, 15, 3, 3), got {hp.shape}")

    bbox = np.asarray(wilor_data[bb_key], dtype=np.float64)
    if bbox.shape != (t_len, 4):
        raise ValueError(f"Expected {bb_key} shape ({t_len}, 4), got {bbox.shape}")

    conf = np.asarray(wilor_data[cf_key], dtype=np.float64).reshape(-1)
    if conf.shape != (t_len,):
        raise ValueError(f"Expected {cf_key} shape ({t_len},), got {conf.shape}")

    go_clean, go_valid = _project_so3(go)
    hp_clean, hp_valid = _project_so3(hp)
    hp_frame_valid = np.all(hp_valid, axis=-1)

    bbox_finite = np.all(np.isfinite(bbox), axis=-1)
    conf_clean = np.where(np.isfinite(conf) & go_valid & hp_frame_valid & bbox_finite, np.clip(conf, 0.0, 1.0), 0.0)

    if apply_mirror:
        go_clean = mirror_mano_rotmat(go_clean)
        hp_clean = mirror_mano_rotmat(hp_clean)

    return go_clean, hp_clean, bbox, conf_clean


def fuse_wilor_into_flowhmr(
    flowhmr_data: Mapping[str, Any],
    wilor_data: Mapping[str, Any],
    *,
    camera_data: Mapping[str, Any] | None = None,
    already_mirrored_left: bool | None = None,
    smplh_model_path: Path | None = None,
    swing_weight: float = 0.85,
    twist_weight: float = 0.65,
    forearm_twist_split: float = 0.5,
    max_swing_deg: float = 85.0,
    max_cal_deg: float = 35.0,
    min_cal_frames: int = 15,
    cal_conf_thresh: float = 0.45,
    gap_slerp_max_frames: int = 15,
    finger_conf_low: float = 0.15,
    finger_conf_full: float = 0.35,
    conf_smooth_sigma: float = 1.5,
    smooth_fingers: bool = True,
    max_dorsal_deg: float = 15.0,
    default_focal_ratio: float = 1.4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse camera-space WiLoR 3D hands into a 52-joint FlowHMR SMPL-H clip.

    Preserves all non-pose FlowHMR keys (`trans`, `betas`, `foot_contacts`,
    `local_joints_positions`, `mocap_framerate`, etc.) so the output dictionary
    is a drop-in replacement for `flowhmr_latest.npz`.

    Applies a physics-based 3D-to-2D FlowHMR palm reprojection spatial gate
    (with 15-frame temporal median fallback) to reject false-positive teleports
    (e.g. white boots) and L/R proximity swaps. Wrist fusion uses
    `c_wrist_raw = c_det * c_size * c_spatial * c_agree * c_vel_wrist` so
    180-degree dorsal/palmar wrist flips are rejected cleanly. Hand-local MANO
    finger fusion is decoupled from FlowHMR wrist error via
    `c_finger_raw = c_det * c_size * c_spatial * c_vel_finger`, and applies a
    mild anatomical dorsal hyperextension clamp (`<= max_dorsal_deg`, default 15 deg)
    to 4-finger MCP/PIP/DIP joints while leaving Thumb joints untouched.

    In each side report (`report["left"]`, `report["right"]`), `wrist_valid_frames`
    and `finger_valid_frames` report wrist- and finger-valid frame counts
    separately; `valid_frames` mirrors `wrist_valid_frames` for backwards compatibility.

    Args:
        flowhmr_data: Mapping from `flowhmr_latest.npz` (`poses (T, 52, 3)` or `(T, 22, 3)`).
        wilor_data: Mapping containing `global_orient_L/R (T, 3, 3)`, `hand_pose_L/R (T, 15, 3, 3)`,
            `bbox_L/R (T, 4)`, `conf_L/R (T,)`, optional `image_size_hw (2,)`, and optional
            `already_mirrored_left` bool (defaults to `True` if omitted in both arg and dict).
        camera_data: Optional VGGT/Pi4 camera mapping (`camera_RT (T, 4, 4)`, `K (T, 3, 3)`,
            `image_size_hw (2,)`). If None, assumes static OpenCV camera with diagonal focal prior.
        already_mirrored_left: Explicit override for whether `wilor_data`'s Left hand outputs
            already have `M @ R @ M` applied. If `None`, reads `wilor_data.get("already_mirrored_left", True)`.
        smplh_model_path: Optional local SMPL-H `.npz` for custom rest joint centers.

    Returns:
        `(fused_dict, report_dict)`
    """
    if "poses" not in flowhmr_data:
        raise KeyError("flowhmr_data missing required key 'poses'")

    poses_raw = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    if poses_raw.ndim == 2:
        if poses_raw.shape[1] % 3 != 0:
            raise ValueError(f"Flat FlowHMR poses second dim must be divisible by 3, got {poses_raw.shape}")
        poses_raw = poses_raw.reshape(len(poses_raw), -1, 3)
    if poses_raw.ndim != 3 or poses_raw.shape[2] != 3 or poses_raw.shape[1] < 22:
        raise ValueError(f"Expected FlowHMR poses shape (T, 52, 3) or (T, 22, 3), got {poses_raw.shape}")

    t_len = int(poses_raw.shape[0])
    if t_len == 0:
        raise ValueError("FlowHMR poses sequence is empty (0 frames)")

    poses_in = np.zeros((t_len, 52, 3), dtype=np.float64)
    if poses_raw.shape[1] >= 52:
        poses_in[:, :52] = poses_raw[:, :52]
    else:
        poses_in[:, : poses_raw.shape[1]] = poses_raw

    trans = np.asarray(flowhmr_data.get("trans", np.zeros((t_len, 3))), dtype=np.float64)
    if trans.shape != (t_len, 3):
        raise ValueError(f"Expected trans shape ({t_len}, 3), got {trans.shape}")

    if already_mirrored_left is None:
        if "already_mirrored_left" in wilor_data:
            mirrored_left = bool(np.asarray(wilor_data["already_mirrored_left"]).reshape(-1)[0])
        else:
            mirrored_left = True
    else:
        mirrored_left = bool(already_mirrored_left)

    # 1. FlowHMR rest joints & exact FK for forearms (18, 19) and wrists (20, 21)
    j52 = _load_smplh_rest_joints(smplh_model_path)
    r_fh_world, pos_fh_world = compute_smplh_fk(poses_in, trans=trans, rest_joints=j52)
    r_fh_local = Rotation.from_rotvec(poses_in.reshape(-1, 3)).as_matrix().reshape(t_len, 52, 3, 3)

    # 2. Build camera extrinsics (R_world_from_cam_nom) and intrinsics (K)
    r_world_from_cam_nom, k_mat, cam_meta = _build_camera_transforms(
        t_len, wilor_data, camera_data, default_focal_ratio=default_focal_ratio
    )

    # 3. Prepare WiLoR L/R tensors, apply L-mirror if needed, and off-center ray correction R_ray(t)
    side_specs = (
        ("L", "left", SMPLH_LEFT_FOREARM_IDX, SMPLH_LEFT_WRIST_IDX, SMPLH_LEFT_FINGER_SLICE, not mirrored_left),
        ("R", "right", SMPLH_RIGHT_FOREARM_IDX, SMPLH_RIGHT_WRIST_IDX, SMPLH_RIGHT_FINGER_SLICE, False),
    )

    prepared: dict[str, dict[str, Any]] = {}
    for side_code, side_name, fa_idx, w_idx, fin_slice, need_mirror in side_specs:
        go_cam, hp_mat, bbox, conf = _prepare_wilor_hand_arrays(
            wilor_data, side_code, t_len, apply_mirror=need_mirror
        )

        # Per-frame crop off-center ray correction
        if k_mat is not None:
            r_ray = compute_crop_ray_rotation(bbox, k_mat)
        else:
            r_ray = np.broadcast_to(_EYE3[None], (t_len, 3, 3)).copy()

        r_cam_full = r_ray @ go_cam
        r_world_nom = r_world_from_cam_nom @ r_cam_full

        # Full-body-calibrated detection and bbox-size confidence ramps:
        #   c_det: 0.0 at <=0.28 (kills skirt/blur false positives), 1.0 at >=0.63
        #   c_size: 0.0 at <=18 px, 1.0 at >=40 px (matches WiLoR 256x256 ViT crop reliability)
        c_det = np.clip((conf - 0.28) / 0.35, 0.0, 1.0)
        box_w = np.maximum(0.0, bbox[:, 2] - bbox[:, 0])
        box_h = np.maximum(0.0, bbox[:, 3] - bbox[:, 1])
        box_sz = np.maximum(box_w, box_h)
        c_size = np.clip((box_sz - 18.0) / 22.0, 0.0, 1.0)

        prepared[side_name] = {
            "side_code": side_code,
            "fa_idx": fa_idx,
            "w_idx": w_idx,
            "fin_slice": fin_slice,
            "r_world_nom": r_world_nom,
            "hp_mat": hp_mat,
            "bbox": bbox,
            "conf": conf,
            "c_det": c_det,
            "c_size": c_size,
        }

    # 3b. Physics-based 3D-to-2D FlowHMR palm reprojection spatial gate (with 2D median fallback)
    img_hw_tuple = (
        (int(cam_meta["image_size_hw"][0]), int(cam_meta["image_size_hw"][1]))
        if cam_meta["image_size_hw"] is not None
        else None
    )
    c_spatial_l, c_spatial_r, spatial_meta = _compute_spatial_gates(
        pos_fh_world,
        r_world_from_cam_nom,
        k_mat,
        img_hw_tuple,
        prepared["left"]["bbox"],
        prepared["left"]["conf"],
        prepared["right"]["bbox"],
        prepared["right"]["conf"],
    )
    prepared["left"]["c_spatial"] = c_spatial_l
    prepared["right"]["c_spatial"] = c_spatial_r

    # 4. Clip-level IRLS/Huber-weighted Wahba SVD gravity calibration R_cal (spatial-gated!)
    cal_targets: list[np.ndarray] = []
    cal_sources: list[np.ndarray] = []
    cal_weights: list[np.ndarray] = []
    for _, side_name, _, w_idx, _, _ in side_specs:
        st = prepared[side_name]
        c_det = st["c_det"]
        c_size = st["c_size"]
        c_sp = st["c_spatial"]
        cal_mask = (c_det > float(cal_conf_thresh)) & (c_size > 0.0) & (c_sp > 0.5)
        if np.any(cal_mask):
            cal_targets.append(r_fh_world[cal_mask, w_idx])
            cal_sources.append(st["r_world_nom"][cal_mask])
            cal_weights.append(c_det[cal_mask] * c_size[cal_mask] * c_sp[cal_mask])

    if cal_targets:
        all_tgt = np.concatenate(cal_targets, axis=0)
        all_src = np.concatenate(cal_sources, axis=0)
        all_w = np.concatenate(cal_weights, axis=0)
    else:
        all_tgt = np.zeros((0, 3, 3), dtype=np.float64)
        all_src = np.zeros((0, 3, 3), dtype=np.float64)
        all_w = np.zeros((0,), dtype=np.float64)

    r_cal, cal_report = estimate_camera_calibration_wahba(
        all_tgt,
        all_src,
        all_w,
        max_cal_deg=max_cal_deg,
        min_frames=min_cal_frames,
    )

    # 5. Per-hand confidence gating, swing-twist wrist fusion, 50/50 forearm twist split & finger fusion
    poses_out = poses_in.copy()
    side_reports: dict[str, Any] = {}
    max_swing_rad = math.radians(float(max_swing_deg))

    for _, side_name, fa_idx, w_idx, fin_slice, _ in side_specs:
        st = prepared[side_name]
        c_det = st["c_det"]
        c_size = st["c_size"]
        c_spatial = st["c_spatial"]
        r_world_wilor = np.einsum("ij,tjk->tik", r_cal, st["r_world_nom"])

        # Local wrist orientation relative to FlowHMR forearm world frame
        r_fa_world_fh = r_fh_world[:, fa_idx]
        r_wilor_loc = np.swapaxes(r_fa_world_fh, -1, -2) @ r_world_wilor
        r_fh_w_loc = r_fh_local[:, w_idx]

        # Anti-palm-flip geodesic gate against FlowHMR local wrist (wrist-only!
        # Plateau 45 deg + sigma 35 deg transfers genuine 45-75 deg dance wrist turns
        # while crushing 120-180 deg back-of-hand flips).
        delta_rad = _geodesic_angle_mat(r_fh_w_loc, r_wilor_loc)
        excess_agree = np.maximum(0.0, delta_rad - math.radians(45.0))
        c_agree = np.exp(-0.5 * (excess_agree / math.radians(35.0)) ** 2)

        # Wrist confidence stream (spatial-gated + FlowHMR agreement + wrist velocity glitch gate)
        c_wrist_base = c_det * c_size * c_spatial * c_agree
        c_vel_wrist = _compute_velocity_gate(r_wilor_loc, c_wrist_base)
        c_wrist_raw = c_wrist_base * c_vel_wrist
        valid_wrist = c_wrist_raw >= float(finger_conf_low)
        rejected_flips = int(np.sum((c_det > 0.0) & (c_spatial > 0.0) & (delta_rad > math.radians(90.0))))

        # Bridge invalid/flipped wrist frames across short gaps & smoothly fade long gaps to exact zero
        q_wilor_w = Rotation.from_matrix(r_wilor_loc).as_quat()
        q_wilor_w_bridged, c_tilde_wrist, wrist_bridged_cnt, _ = _bridge_quats_and_weights(
            q_wilor_w,
            valid_wrist,
            c_wrist_raw,
            conf_smooth_sigma=conf_smooth_sigma,
            gap_slerp_max_frames=gap_slerp_max_frames,
            for_fingers=False,
            finger_conf_full=finger_conf_full,
        )

        # Forearm shaft axis u_s in rest T-pose frame
        u_vec = j52[w_idx] - j52[fa_idx]
        u_shaft = u_vec / max(float(np.linalg.norm(u_vec)), 1e-12)

        # Swing-twist decomposition of both FlowHMR and WiLoR local wrists
        q_fh_w = Rotation.from_matrix(r_fh_w_loc).as_quat()
        q_sw_fh, q_tw_fh = swing_twist_decompose(q_fh_w, u_shaft)
        q_sw_wi, q_tw_wi = swing_twist_decompose(q_wilor_w_bridged, u_shaft)

        q_sw_fused = _quat_slerp_xyzw(q_sw_fh, q_sw_wi, float(swing_weight) * c_tilde_wrist)
        q_sw_fused = _clamp_swing_quat_xyzw(q_sw_fused, max_swing_rad)

        q_tw_fused = _quat_slerp_xyzw(q_tw_fh, q_tw_wi, float(twist_weight) * c_tilde_wrist)

        r_sw_fused = Rotation.from_quat(q_sw_fused).as_matrix()
        r_tw_fused = Rotation.from_quat(q_tw_fused).as_matrix()
        r_tw_fh = Rotation.from_quat(q_tw_fh).as_matrix()

        # Exact 50/50 forearm-wrist twist split around u_shaft
        r_fa_loc_fh = r_fh_local[:, fa_idx]
        r_fa_loc_new, r_w_loc_new = split_forearm_wrist_twist(
            r_fa_loc_fh,
            r_sw_fused,
            r_tw_fused,
            r_tw_fh,
            u_shaft,
            split=forearm_twist_split,
        )

        poses_out[:, fa_idx] = Rotation.from_matrix(r_fa_loc_new).as_rotvec()
        poses_out[:, w_idx] = Rotation.from_matrix(r_w_loc_new).as_rotvec()

        # Verify exact forearm-twist invariants on fused outputs
        r_target_world_wrist = r_fa_world_fh @ r_sw_fused @ r_tw_fused
        r_fa_delta_deg = np.degrees(_geodesic_angle_mat(r_fa_loc_fh, r_fa_loc_new))
        sw_angles_deg = np.degrees(Rotation.from_quat(q_sw_fused).magnitude())

        # Decoupled hand-local MANO finger confidence stream (spatial-gated, independent of wrist error!)
        c_finger_base = c_det * c_size * c_spatial
        c_vel_finger = _compute_finger_velocity_gate(st["hp_mat"], c_finger_base, thresh_deg=55.0, sigma_deg=25.0)
        c_finger_raw = c_finger_base * c_vel_finger
        valid_finger = c_finger_raw >= float(finger_conf_low)
        c_finger_gated = np.where(valid_finger, c_finger_raw, 0.0)
        if float(conf_smooth_sigma) > 0.0 and t_len > 1:
            c_finger_smooth = np.clip(
                gaussian_filter1d(c_finger_gated, sigma=float(conf_smooth_sigma), mode="mirror"),
                0.0,
                1.0,
            )
        else:
            c_finger_smooth = c_finger_gated.copy()

        # Contiguous MANO finger fusion (15 joints per hand, zero index permutation)
        q_fin_wilor = Rotation.from_matrix(st["hp_mat"].reshape(-1, 3, 3)).as_quat().reshape(t_len, 15, 4)
        q_fin_fh = Rotation.from_matrix(r_fh_local[:, fin_slice].reshape(-1, 3, 3)).as_quat().reshape(t_len, 15, 4)

        q_fin_bridged, w_fin, fin_bridged_cnt, fin_long_occ_cnt = _bridge_quats_and_weights(
            q_fin_wilor,
            valid_finger,
            c_finger_raw,
            conf_smooth_sigma=conf_smooth_sigma,
            gap_slerp_max_frames=gap_slerp_max_frames,
            for_fingers=True,
            finger_conf_full=finger_conf_full,
        )

        q_fin_fused = _quat_slerp_xyzw(q_fin_fh, q_fin_bridged, w_fin[:, None])

        # Hemisphere-aligned 5-tap cubic Savitzky-Golay smoothing matching reachkit/retarget.py
        if smooth_fingers and t_len >= 5:
            for k in range(15):
                qs = q_fin_fused[:, k].copy()
                for f in range(1, t_len):
                    if float(np.dot(qs[f], qs[f - 1])) < 0.0:
                        qs[f] = -qs[f]
                qs = _sg5_smooth(qs)
                qs /= np.maximum(np.linalg.norm(qs, axis=-1, keepdims=True), 1e-12)
                q_fin_fused[:, k] = qs

        # Mild anatomical dorsal hyperextension clamp on 4-finger MCP/PIP/DIP (0..11; Thumb untouched!)
        r_fin_fused = Rotation.from_quat(q_fin_fused.reshape(-1, 4)).as_matrix().reshape(t_len, 15, 3, 3)
        r_fin_fused, dorsal_clamped = _clamp_four_finger_dorsal_bend(
            r_fin_fused,
            is_left=(side_name == "left"),
            max_dorsal_deg=max_dorsal_deg,
        )
        poses_out[:, fin_slice] = Rotation.from_matrix(r_fin_fused.reshape(-1, 3, 3)).as_rotvec().reshape(t_len, 15, 3)

        # Store per-side targets to compute post-FK invariant verification below
        side_reports[side_name] = {
            "detected_frames": int(np.sum(st["conf"] > 0.28)),
            "valid_frames": int(np.sum(valid_wrist)),
            "wrist_valid_frames": int(np.sum(valid_wrist)),
            "finger_valid_frames": int(np.sum(valid_finger)),
            "mean_conf_raw": round(float(np.mean(c_wrist_raw)), 4),
            "mean_conf_smooth": round(float(np.mean(c_tilde_wrist)), 4),
            "mean_wrist_conf": round(float(np.mean(c_tilde_wrist)), 4),
            "mean_finger_conf": round(float(np.mean(c_finger_smooth)), 4),
            "mean_finger_blend_weight": round(float(np.mean(w_fin)), 4),
            "rejected_flip_frames": rejected_flips,
            "rejected_spatial_frames": int(spatial_meta[f"rejected_spatial_{side_name}"]),
            "rejected_swap_frames": int(spatial_meta[f"rejected_swap_{side_name}"]),
            "dorsal_clamped_joints": int(dorsal_clamped),
            "bridged_wrist_gap_frames": int(wrist_bridged_cnt),
            "bridged_finger_gap_frames": int(fin_bridged_cnt),
            "long_occlusion_frames": int(fin_long_occ_cnt),
            "mean_wrist_delta_deg": round(
                float(np.degrees(np.mean(delta_rad[valid_wrist]))) if np.any(valid_wrist) else 0.0,
                3,
            ),
            "max_fused_swing_deg": round(float(np.max(sw_angles_deg)), 3),
            "max_forearm_twist_delta_deg": round(float(np.max(r_fa_delta_deg)), 3),
            "_target_world_wrist": r_target_world_wrist,
            "_w_idx": w_idx,
        }

    # Final FK audit verifying exact wrist position preservation & world wrist orientation
    r_out_world, pos_out_world = compute_smplh_fk(poses_out, trans=trans, rest_joints=j52)
    for side_name in ("left", "right"):
        sr = side_reports[side_name]
        w_idx = sr.pop("_w_idx")
        r_target_w = sr.pop("_target_world_wrist")
        pos_drift = float(np.max(np.linalg.norm(pos_out_world[:, w_idx] - pos_fh_world[:, w_idx], axis=-1)))
        rot_err = float(np.max(_geodesic_angle_mat(r_out_world[:, w_idx], r_target_w)))
        sr["max_wrist_pos_drift_m"] = pos_drift
        sr["max_world_wrist_rot_err_rad"] = rot_err

    # Preserve ALL non-pose keys from FlowHMR cleanly
    fused_dict: dict[str, Any] = {}
    for key, val in flowhmr_data.items():
        if key == "poses":
            continue
        if isinstance(val, np.ndarray):
            fused_dict[key] = val.copy()
        else:
            fused_dict[key] = val
    fused_dict["poses"] = poses_out

    report_dict: dict[str, Any] = {
        "frames": t_len,
        "already_mirrored_left": mirrored_left,
        **cam_meta,
        "reproj_median_px": spatial_meta["reproj_median_px"],
        "spatial_gate": {
            "mode": spatial_meta["mode"],
            "reproj_median_px": spatial_meta["reproj_median_px"],
            "t0_cam_m": spatial_meta["t0_cam_m"],
            "img_diag_px": spatial_meta["img_diag_px"],
        },
        "calibration": cal_report,
        "left": side_reports["left"],
        "right": side_reports["right"],
    }
    return fused_dict, report_dict


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="reach-mano-fusion",
        description="Fuse WiLoR 3D MANO hand predictions into a 52-joint FlowHMR SMPL-H .npz clip.",
    )
    ap.add_argument("--flowhmr", type=Path, required=True, help="Input FlowHMR SMPL-H .npz (flowhmr_latest.npz)")
    ap.add_argument("--wilor", type=Path, required=True, help="Input WiLoR hands .npz")
    ap.add_argument("--camera", type=Path, default=None, help="Optional VGGT/Pi4 camera .npz (camera_RT, K)")
    ap.add_argument("--output", type=Path, required=True, help="Output fused FlowHMR .npz path")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON fusion report path")
    ap.add_argument("--smplh-model", type=Path, default=None, help="Optional local SMPL-H .npz for custom rest joints")
    mirror_group = ap.add_mutually_exclusive_group()
    mirror_group.add_argument(
        "--already-mirrored-left",
        dest="already_mirrored_left",
        action="store_true",
        default=None,
        help="Treat WiLoR left-hand matrices as already YZ-mirrored",
    )
    mirror_group.add_argument(
        "--unmirrored-left",
        dest="already_mirrored_left",
        action="store_false",
        help="Apply YZ-plane mirror M @ R @ M to WiLoR left-hand matrices",
    )
    ap.add_argument("--no-smooth-fingers", action="store_true", help="Disable 5-tap SG finger smoothing")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output/report files")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        out_path: Path = args.output
        if out_path.exists() and not args.overwrite:
            raise FileExistsError(f"Output file already exists: {out_path} (pass --overwrite)")
        rep_path: Path | None = args.report
        if rep_path is not None and rep_path.exists() and not args.overwrite:
            raise FileExistsError(f"Report file already exists: {rep_path} (pass --overwrite)")

        with np.load(args.flowhmr, allow_pickle=True) as fh:
            flowhmr_data = {k: fh[k].copy() for k in fh.files}
        with np.load(args.wilor, allow_pickle=True) as wl:
            wilor_data = {k: wl[k].copy() for k in wl.files}
        camera_data = None
        if args.camera is not None:
            with np.load(args.camera, allow_pickle=True) as cm:
                camera_data = {k: cm[k].copy() for k in cm.files}

        fused, report = fuse_wilor_into_flowhmr(
            flowhmr_data,
            wilor_data,
            camera_data=camera_data,
            already_mirrored_left=args.already_mirrored_left,
            smplh_model_path=args.smplh_model,
            smooth_fingers=not args.no_smooth_fingers,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **fused)
        if rep_path is not None:
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print(json.dumps({"output_npz": str(out_path), "report_json": str(rep_path) if rep_path else None, **report}, indent=2))
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
