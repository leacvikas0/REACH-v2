"""Coupled Spatio-Temporal Whole-Body Differential IK Retargeting Solver for REACH.

Pure Python + NumPy + SciPy (zero MuJoCo, zero URDF, zero external QP solvers) whole-body
differential inverse kinematics retargeting operating directly on arbitrary `.glb`/`.fbx`
humanoid rigs described by `(names, parents, rest, rest_tails)`.

Mathematical Architecture:
  - Universal auto-anatomical joint parameterization (`root6`, `ball3`, `euler2`, `hinge1`)
    built automatically from bind-pose geometry and `detect_rest_basis`, immune to arbitrary
    bone local rolls, facing (`-Y`, `+X`), up-axis (`+Z`, `+Y`), A-pose vs T-pose, and
    1/2/3-spine hierarchies.
  - Exact calibration-relative `SO(3)` link-orientation tracking (`rs_world @ o_align @ rest`),
    world-frame Head / optional 3D LookAt gaze tracking with closed-form inverse-stiffness
    compliance split across `Spine -> Neck -> Head`, and singularity-free dot-product
    scapulohumeral clavicle elevation & protraction coupling.
  - Dual heel + toe virtual sole contacts with FlowHMR contact fusion, exact Schur-complement
    floating foothold locking (XRetarget Eq. 6-7), unilateral floor non-penetration via PHR-ALM,
    flat-foot roll leveling, leg-scaled root displacement tracking, anti-knee-pop singularity
    cushion, and anthropometric CoM weight-shift regularization.
  - Exact anatomical joint limits (1/2-DoF boxes + globally-C1 4-quadrant elliptical Swing-Twist
    cones + axial twist bounds) via Powell-Hestenes-Rockafellar Augmented Lagrangian (PHR-ALM)
    and exact closed-form final manifold projection (`0.00 deg` violation).
  - Coupled full-clip block-pentadiagonal Banded-Cholesky (`scipy.linalg.cholesky_banded`,
    `bw >= 65` for blocked Level-3 BLAS) + exact Schur-complement elimination of floating
    foothold anchors inside an adaptive Nielsen trust-region Levenberg-Marquardt loop, with
    overlapping cubic-smoothstep/SLERP windowing for clips longer than 240 frames.
  - Pluggable Stage-3 `GeometryHook` seam (`FKFrameState` + `pre_outer_pass`, `frame_residuals`,
    `frame_penalties`, `frame_inequalities`, `axial_stiffness_scale`) with zero Stage-3 coupling
    when `geometry_hook is None`.
"""
from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from scipy.linalg import LinAlgError, cho_solve_banded, cholesky_banded
from scipy.spatial.transform import Rotation

from reachkit.contacts import build_window_weights, extract_intervals
from reachkit.kinematics import (
    local_to_world_batch,
    minimal_arc_rot,
    resample_world_slerp,
    smoothstep,
    topological_order,
    world_to_local_batch,
)
from reachkit.retarget import (
    _LIMB_CHILD_ROLE,
    _SMPL_KNUCKLES,
    _SMPL_WRIST,
    _estimate_smplh_leg_len,
    _load_smplh_rest_joints,
    _make_triad,
    _sg5_smooth,
    retarget_smplh_to_rig,
)
from reachkit.skeleton import (
    SMPLH_CANONICAL_NAMES,
    SMPLH_PARENTS,
    SMPLH_ROLE_TO_IDX,
    detect_rest_basis,
    resolve_humanoid_bones,
)

# ---------------------------------------------------------------------------
# Vectorized SO(3), Quaternion & Swing-Twist Primitives
# ---------------------------------------------------------------------------


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric cross-product matrix `[v]_x` for shape `(..., 3)` -> `(..., 3, 3)`."""
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    return out


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exponential map `so(3) -> SO(3)` with 4-term Taylor series for `theta^2 < 1e-2`."""
    phi = np.asarray(phi, dtype=np.float64)
    theta2 = np.sum(phi * phi, axis=-1)
    small = theta2 < 1e-2
    theta_safe = np.sqrt(np.where(small, 1.0, theta2))

    # sin(t)/t and (1 - cos(t))/t^2
    t2 = np.where(small, theta2, 0.0)
    a_small = 1.0 - t2 / 6.0 * (1.0 - t2 / 20.0 * (1.0 - t2 / 42.0))
    b_small = 0.5 - t2 / 24.0 * (1.0 - t2 / 30.0 * (1.0 - t2 / 56.0))

    a_large = np.sin(theta_safe) / theta_safe
    b_large = (1.0 - np.cos(theta_safe)) / np.where(small, 1.0, theta2)

    a = np.where(small, a_small, a_large)[..., None, None]
    b = np.where(small, b_small, b_large)[..., None, None]

    k = skew(phi)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), k.shape)
    return eye + a * k + b * (k @ k)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Vectorized Shepperd `SO(3) -> (w, x, y, z)` unit quaternion canonicalized to `w >= 0`."""
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    n = Rf.shape[0]
    r00, r11, r22 = Rf[:, 0, 0], Rf[:, 1, 1], Rf[:, 2, 2]
    tr = r00 + r11 + r22

    # Pick largest diagonal branch per matrix for full precision near pi
    d0 = tr
    d1 = r00 - r11 - r22
    d2 = r11 - r00 - r22
    d3 = r22 - r00 - r11
    branch = np.argmax(np.stack([d0, d1, d2, d3], axis=-1), axis=-1)

    q = np.zeros((n, 4), dtype=np.float64)

    m0 = branch == 0
    if np.any(m0):
        s = 2.0 * np.sqrt(np.maximum(1.0 + d0[m0], 1e-16))
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (Rf[m0, 2, 1] - Rf[m0, 1, 2]) / s
        q[m0, 2] = (Rf[m0, 0, 2] - Rf[m0, 2, 0]) / s
        q[m0, 3] = (Rf[m0, 1, 0] - Rf[m0, 0, 1]) / s

    m1 = branch == 1
    if np.any(m1):
        s = 2.0 * np.sqrt(np.maximum(1.0 + d1[m1], 1e-16))
        q[m1, 0] = (Rf[m1, 2, 1] - Rf[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (Rf[m1, 0, 1] + Rf[m1, 1, 0]) / s
        q[m1, 3] = (Rf[m1, 0, 2] + Rf[m1, 2, 0]) / s

    m2 = branch == 2
    if np.any(m2):
        s = 2.0 * np.sqrt(np.maximum(1.0 + d2[m2], 1e-16))
        q[m2, 0] = (Rf[m2, 0, 2] - Rf[m2, 2, 0]) / s
        q[m2, 1] = (Rf[m2, 0, 1] + Rf[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (Rf[m2, 1, 2] + Rf[m2, 2, 1]) / s

    m3 = branch == 3
    if np.any(m3):
        s = 2.0 * np.sqrt(np.maximum(1.0 + d3[m3], 1e-16))
        q[m3, 0] = (Rf[m3, 1, 0] - Rf[m3, 0, 1]) / s
        q[m3, 1] = (Rf[m3, 0, 2] + Rf[m3, 2, 0]) / s
        q[m3, 2] = (Rf[m3, 1, 2] + Rf[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s

    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-16)
    neg = (q[:, 0] < 0.0) | ((q[:, 0] == 0.0) & (q[:, 1] < 0.0))
    q[neg] = -q[neg]
    return q.reshape(orig_shape + (4,))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion `(..., 4)` in `(w, x, y, z)` order to `SO(3)` matrix `(..., 3, 3)`."""
    q = np.asarray(q, dtype=np.float64)
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-16)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    out = np.empty(qn.shape[:-1] + (3, 3), dtype=np.float64)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for `(w, x, y, z)` quaternions."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map `SO(3) -> so(3)` safe near `0` AND `pi` via Shepperd's quaternion method."""
    q = rotmat_to_quat(R)
    w = np.clip(q[..., 0], 0.0, 1.0)
    v = q[..., 1:4]
    vn2 = np.sum(v * v, axis=-1)
    small = vn2 < 1e-4
    vn_safe = np.sqrt(np.where(small, 1.0, vn2))

    # 2 * atan2(vn, w) / vn; near vn -> 0: 2/w * (1 - vn^2/(3 w^2) + vn^4/(5 w^4) - vn^6/(7 w^6))
    w_safe = np.maximum(w, 1e-12)
    u = np.where(small, vn2 / (w_safe * w_safe), 0.0)
    fac_small = (2.0 / w_safe) * (1.0 - u / 3.0 * (1.0 - (3.0 / 5.0) * u * (1.0 - (5.0 / 7.0) * u)))
    fac_large = (2.0 * np.arctan2(vn_safe, w)) / vn_safe
    fac = np.where(small, fac_small, fac_large)
    return v * fac[..., None]


def so3_ljacinv(phi: np.ndarray) -> np.ndarray:
    """Exact inverse left Jacobian `J_l^{-1}(phi)` on `SO(3)` (4-term Taylor for `theta^2 < 1e-2`)."""
    phi = np.asarray(phi, dtype=np.float64)
    theta2 = np.sum(phi * phi, axis=-1)
    small = theta2 < 1e-2
    t2_s = np.where(small, theta2, 0.0)
    beta_small = (1.0 / 12.0) * (1.0 + (t2_s / 60.0) * (1.0 + (t2_s / 42.0) * (1.0 + t2_s / 40.0)))

    theta_l = np.sqrt(np.where(small, 1.0, theta2))
    half_t = 0.5 * theta_l
    sin_h = np.sin(half_t)
    # Near theta -> 2*pi, guard sin_h
    cot_h = np.cos(half_t) / np.where(np.abs(sin_h) < 1e-12, 1e-12, sin_h)
    beta_large = (1.0 - half_t * cot_h) / np.where(small, 1.0, theta2)

    beta = np.where(small, beta_small, beta_large)[..., None, None]
    k = skew(phi)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), k.shape)
    return eye - 0.5 * k + beta * (k @ k)


def so3_rjacinv(phi: np.ndarray) -> np.ndarray:
    """Exact inverse right Jacobian `J_r^{-1}(phi) = J_l^{-1}(-phi)` on `SO(3)`."""
    return so3_ljacinv(-np.asarray(phi, dtype=np.float64))


def swing_twist_and_jac(
    R: np.ndarray,
    *,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact Swing-Twist decomposition around local `e1 = (1, 0, 0)` and analytic `3x3` Jacobian.

    Decomposes `q = q_swing * q_twist` with `q_twist` around x-axis and `q_swing = (a, 0, y_s, z_s)`.
    Returns `(tau, sy, sz, J_st)` where `J_st` has shape `(..., 3, 3)` giving
    `d(tau, sy, sz) / d(delta_phi)` for right perturbation `R <- R @ exp([delta_phi]_x)`.
    """
    q = rotmat_to_quat(R)  # canonicalized w >= 0
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a2 = np.maximum(w * w + x * x, 1e-12)
    a = np.sqrt(a2)
    b2 = y * y + z * z
    b = np.sqrt(np.maximum(b2, 0.0))

    tau = 2.0 * np.arctan2(x, w)
    ys = (w * y - x * z) / a
    zs = (w * z + x * y) / a

    small = b < 1e-5
    b_safe = np.where(small, 1.0, b)
    theta_s = 2.0 * np.arctan2(b, a)
    sigma_small = (2.0 / a) * (1.0 + b2 / (6.0 * a2))
    sigma_large = theta_s / b_safe
    sigma = np.where(small, sigma_small, sigma_large)

    sy = sigma * ys
    sz = sigma * zs
    if not need_jac:
        return tau, sy, sz, None

    # Build Q_R(q): shape (..., 4, 3), dq = 0.5 * q * (0, dphi)
    qr = np.empty(q.shape[:-1] + (4, 3), dtype=np.float64)
    qr[..., 0, 0] = -x
    qr[..., 0, 1] = -y
    qr[..., 0, 2] = -z
    qr[..., 1, 0] = w
    qr[..., 1, 1] = -z
    qr[..., 1, 2] = y
    qr[..., 2, 0] = z
    qr[..., 2, 1] = w
    qr[..., 2, 2] = -x
    qr[..., 3, 0] = -y
    qr[..., 3, 1] = x
    qr[..., 3, 2] = w
    qr *= 0.5

    # Gradients w.r.t. q = (w, x, y, z)
    zeros = np.zeros_like(w)
    grad_a = np.stack([w / a, x / a, zeros, zeros], axis=-1)
    grad_b = np.stack([zeros, zeros, np.where(small, 0.0, y / b_safe), np.where(small, 0.0, z / b_safe)], axis=-1)

    grad_tau = np.stack([-2.0 * x / a2, 2.0 * w / a2, zeros, zeros], axis=-1)

    num_ys = np.stack([y, -z, w, -x], axis=-1)
    grad_ys = (num_ys - ys[..., None] * grad_a) / a[..., None]

    num_zs = np.stack([z, y, x, w], axis=-1)
    grad_zs = (num_zs - zs[..., None] * grad_a) / a[..., None]

    # grad_sigma
    gs_small = (-2.0 / a2)[..., None] * grad_a
    gs_large = (
        2.0 * b_safe[..., None] * (a[..., None] * grad_b - b[..., None] * grad_a)
        - theta_s[..., None] * grad_b
    ) / (b_safe * b_safe)[..., None]
    grad_sigma = np.where(small[..., None], gs_small, gs_large)

    grad_sy = ys[..., None] * grad_sigma + sigma[..., None] * grad_ys
    grad_sz = zs[..., None] * grad_sigma + sigma[..., None] * grad_zs

    J_st_q = np.stack([grad_tau, grad_sy, grad_sz], axis=-2)  # (..., 3, 4)
    J_st_phi = J_st_q @ qr  # (..., 3, 3)
    return tau, sy, sz, J_st_phi


def elliptical_cone_and_grad(
    sy: np.ndarray,
    sz: np.ndarray,
    a_pos: float | np.ndarray,
    a_neg: float | np.ndarray,
    b_pos: float | np.ndarray,
    b_neg: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Globally-C1 squared 4-quadrant asymmetric elliptical swing cone `g_swing <= 0` and partials."""
    a_ax = np.where(sy >= 0.0, a_pos, a_neg)
    b_ax = np.where(sz >= 0.0, b_pos, b_neg)
    g = 0.5 * ((sy / a_ax) ** 2 + (sz / b_ax) ** 2 - 1.0)
    dg_dsy = sy / (a_ax * a_ax)
    dg_dsz = sz / (b_ax * b_ax)
    return g, dg_dsy, dg_dsz


def project_swing_twist(
    R: np.ndarray,
    tau_min: float,
    tau_max: float,
    a_pos: float,
    a_neg: float,
    b_pos: float,
    b_neg: float,
) -> np.ndarray:
    """Exact closed-form projection of `R in SO(3)` onto Swing-Twist cone + twist interval."""
    q = rotmat_to_quat(R)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a = np.sqrt(np.maximum(w * w + x * x, 1e-12))
    b = np.sqrt(np.maximum(y * y + z * z, 0.0))

    tau = 2.0 * np.arctan2(x, w)
    ys = (w * y - x * z) / a
    zs = (w * z + x * y) / a

    small = b < 1e-6
    b_safe = np.where(small, 1.0, b)
    sigma = np.where(small, (2.0 / a) * (1.0 + (b * b) / (6.0 * a * a)), 2.0 * np.arctan2(b, a) / b_safe)
    sy = sigma * ys
    sz = sigma * zs

    # Project twist
    tau_c = np.clip(tau, tau_min, tau_max)

    # Project swing onto 4-quadrant ellipse radially
    a_ax = np.where(sy >= 0.0, a_pos, a_neg)
    b_ax = np.where(sz >= 0.0, b_pos, b_neg)
    rad = np.sqrt((sy / a_ax) ** 2 + (sz / b_ax) ** 2)
    scale = np.where(rad > 1.0, 1.0 / np.maximum(rad, 1e-12), 1.0)
    sy_c = sy * scale
    sz_c = sz * scale

    # Reconstruct q = q_swing * q_twist
    s_norm = np.sqrt(sy_c * sy_c + sz_c * sz_c)
    half_s = 0.5 * s_norm
    s_small = s_norm < 1e-7
    s_fac = np.where(s_small, 0.5 - s_norm * s_norm / 48.0, np.sin(half_s) / np.where(s_small, 1.0, s_norm))
    q_swing = np.stack([np.cos(half_s), np.zeros_like(sy_c), sy_c * s_fac, sz_c * s_fac], axis=-1)

    half_t = 0.5 * tau_c
    q_twist = np.stack([np.cos(half_t), np.sin(half_t), np.zeros_like(tau_c), np.zeros_like(tau_c)], axis=-1)
    q_proj = quat_mul(q_swing, q_twist)
    return quat_to_rotmat(q_proj)


# ---------------------------------------------------------------------------
# Configuration & Stage-3 Pluggable GeometryHook Seam
# ---------------------------------------------------------------------------


@dataclass
class WholeBodyIKConfig:
    """Hyperparameters and feature switches for `solve_wholebody_ik`."""

    # Outer PHR-ALM & inner Nielsen trust-region LM controls
    max_outer: int = 4
    max_inner: int = 4
    rho_init: float = 200.0
    rho_max: float = 2.0e4
    rho_scale: float = 4.0
    lambda_max: float = 1.0e4
    mu_init: float = 0.15
    mu_min: float = 5.0e-3
    mu_max: float = 1.0e5
    tol_limit_rad: float = 0.025  # ~1.43 deg ALM exit tol (closed-form final projection guarantees 0.00 deg)
    tol_floor_m: float = 0.0015  # 1.5 mm strict floor non-penetration tolerance

    # Overlapping windowing for long clips (O(T) runtime)
    window_trigger: int = 240
    window_size: int = 200
    window_overlap: int = 30

    # Feature switches
    enable_contacts: bool = True
    enable_floor_alm: bool = True
    enable_clavicle_coupling: bool = True
    enable_knee_cushion: bool = True
    enable_joint_limits: bool = True
    enable_com_shift: bool = True
    enable_neck_head_coupling: bool = True
    enable_final_projection: bool = True
    smooth_fingers: bool = True

    # Link orientation weights (rad^-1)
    w_orient_hips: float = 3.5
    w_orient_spine: float = 1.5
    w_orient_chest: float = 4.0
    w_orient_neck: float = 1.5
    w_orient_head: float = 5.0
    w_orient_clavicle: float = 0.4
    w_orient_arm: float = 3.0
    w_orient_forearm: float = 3.0
    w_orient_forearm_roll: float = 0.6  # softer axial roll so Hand cleanly drives forearm pronation
    w_orient_hand: float = 3.5
    w_orient_leg: float = 3.0
    w_orient_foot_swing: float = 3.5
    w_orient_foot_stance: float = 1.4
    w_orient_toe: float = 1.2

    # Gaze / Head-Neck coupling
    w_gaze: float = 5.5
    w_horizon: float = 2.5
    w_neck_head: float = 0.6
    gamma_neck_head: float = 0.85
    sigma_gaze_base: float = 0.35

    # Clavicle scapulohumeral coupling
    w_clavicle: float = 3.0
    clavicle_elev_max_deg: float = 24.0
    clavicle_prot_max_deg: float = 14.0
    clavicle_setting_deg: float = 30.0

    # Foot contacts & root tracking (normalized by target leg length internally)
    w_ground: float = 28.0
    w_stick: float = 32.0
    w_foot_roll: float = 3.5
    w_root_disp: float = 6.0
    w_root_z: float = 1.8
    w_root_xy_anchor: float = 0.04
    w_com: float = 1.4

    # Knee singularity cushion & posture regularization
    knee_soft_deg: float = 7.0
    w_knee_soft: float = 3.0
    w_posture_default: float = 0.08
    w_forearm_pronation: float = 0.06
    w_hand_twist_ratio: float = 6.0  # 6x forearm pronation stiffness (36x energy ratio!)

    # Temporal smoothness (unit-scaled by dt / dt^2)
    w_vel: float = 0.08
    w_acc: float = 0.05
    w_root_vel: float = 0.15
    w_root_acc: float = 0.25
    w_corr_joint: float = 0.55
    w_corr_root_pos: float = 2.2
    w_corr_root_rot: float = 0.65

    # Warm-start options (internal override for identity/ablation testing)
    override_target_world_rot: np.ndarray | None = field(default=None, repr=False)
    override_warm_world: np.ndarray | None = field(default=None, repr=False)


class GeometryHook(Protocol):
    """Optional Stage-3 geometry/collision/interaction-mesh hook protocol."""

    def pre_outer_pass(
        self,
        world_pos_all: np.ndarray,
        world_rot_all: np.ndarray,
        outer_iter: int,
        frame_offset: int = 0,
    ) -> None: ...

    def frame_residuals(
        self,
        state: "FKFrameState",
    ) -> list[tuple[np.ndarray, np.ndarray]]: ...

    def frame_penalties(
        self,
        state: "FKFrameState",
    ) -> tuple[float, np.ndarray, np.ndarray] | None: ...

    def frame_inequalities(
        self,
        state: "FKFrameState",
    ) -> list[tuple[float, np.ndarray]]: ...

    def axial_stiffness_scale(self) -> dict[str, float]: ...


@dataclass
class FKFrameState:
    """Single-frame kinematic state passed to Stage-3 `GeometryHook` callbacks."""

    t: int
    pos: np.ndarray  # (J, 3)
    rot: np.ndarray  # (J, 3, 3)
    bidx: Mapping[str, int]
    nv: int
    _model: "_AnatomicalRigModel" = field(repr=False)
    _S_w: np.ndarray = field(repr=False)  # (n_active, 3, 3) padded world axis columns

    def omega_jacobian(self, bone_idx: int) -> np.ndarray:
        """Exact `(3, nv)` world angular velocity Jacobian of `bone_idx`."""
        J_w = np.zeros((3, self.nv), dtype=np.float64)
        for a_idx in self._model.bone_ancestors[int(bone_idx)]:
            aj = self._model.active_joints[a_idx]
            if aj.kind == "root6":
                J_w[:, aj.q_start + 3 : aj.q_start + 6] = self._S_w[a_idx, :, :3]
            else:
                J_w[:, aj.q_start : aj.q_end] = self._S_w[a_idx, :, : aj.dof]
        return J_w

    def point_jacobian(self, bone_idx: int, world_point: np.ndarray) -> np.ndarray:
        """Exact `(3, nv)` world linear velocity Jacobian of `world_point` rigidly attached to `bone_idx`."""
        p_pt = np.asarray(world_point, dtype=np.float64)
        J_p = np.zeros((3, self.nv), dtype=np.float64)
        for a_idx in self._model.bone_ancestors[int(bone_idx)]:
            aj = self._model.active_joints[a_idx]
            if aj.kind == "root6":
                J_p[:, aj.q_start : aj.q_start + 3] = np.eye(3, dtype=np.float64)
                S = self._S_w[a_idx, :, :3]
                r = self.pos[aj.bone_idx] - p_pt
                J_p[:, aj.q_start + 3 : aj.q_start + 6] = np.cross(r[:, None], S, axis=0)
            else:
                S = self._S_w[a_idx, :, : aj.dof]
                r = self.pos[aj.bone_idx] - p_pt
                J_p[:, aj.q_start : aj.q_end] = np.cross(r[:, None], S, axis=0)
        return J_p


# ---------------------------------------------------------------------------
# Auto-Anatomical Rig Parameterization
# ---------------------------------------------------------------------------


@dataclass
class _ActiveJointSpec:
    active_idx: int
    bone_idx: int
    role: str
    kind: str  # 'root6', 'ball3', 'euler2', 'hinge1'
    dof: int
    q_start: int
    q_end: int
    A: np.ndarray  # (3, 3) R_{j,0}^T @ B_j^world
    B_world: np.ndarray  # (3, 3)
    A_T: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    P_left: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    # Index into ball_rot array (for root6 and ball3) or scalar_q array (for euler2 and hinge1)
    ball_slot: int = -1
    scalar_start: int = -1
    # Limits
    box_min: tuple[float, ...] = ()
    box_max: tuple[float, ...] = ()
    # Swing-twist limits (radians) for ball3
    has_st_limit: bool = False
    tau_min: float = -math.pi
    tau_max: float = math.pi
    a_pos: float = math.pi
    a_neg: float = math.pi
    b_pos: float = math.pi
    b_neg: float = math.pi
    # Knee / elbow rest pre-bend offset (radians)
    pre_bend: float = 0.0
    # Per-axis posture stiffness & neutral center (length = rot dof: 3 for ball3, 1 or 2 for hinge/euler)
    posture_sigma: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    posture_center: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass
class _SolePointSpec:
    name: str  # 'L_heel', 'L_toe', 'R_heel', 'R_toe'
    side: str  # 'L' or 'R'
    is_toe: bool
    bone_idx: int
    local_offset: np.ndarray  # (3,)
    fc_channel: int  # FlowHMR foot_contacts channel [0:L_heel, 1:L_toe, 2:R_heel, 3:R_toe]


@dataclass
class _ClaviclePairSpec:
    side: str
    clav_active_idx: int
    arm_active_idx: int
    chest_bone_idx: int
    clav_bone_idx: int
    arm_bone_idx: int
    chest_up_loc: np.ndarray  # (3,)
    chest_fwd_loc: np.ndarray  # (3,)
    arm_shaft_loc: np.ndarray  # (3,)


@dataclass
class _AnatomicalRigModel:
    names: list[str]
    parents: list[int]
    order: list[int]
    rest: np.ndarray  # (J, 4, 4)
    rest_local: np.ndarray  # (J, 4, 4)
    rest_local_rot: np.ndarray  # (J, 3, 3)
    rest_local_pos: np.ndarray  # (J, 3)
    bidx: dict[str, int]
    tgt_fwd: np.ndarray  # (3,)
    tgt_left: np.ndarray  # (3,)
    tgt_up: np.ndarray  # (3,)
    tgt_horiz_proj: np.ndarray  # (2, 3) orthonormal basis for horizontal plane orthogonal to tgt_up
    tgt_leg_len: float
    active_joints: list[_ActiveJointSpec]
    bone_to_active: dict[int, int]
    role_to_active: dict[str, int]
    bone_ancestors: list[list[int]]  # bone_idx -> list of active_idx ancestors (inclusive)
    nv: int
    n_ball: int
    n_scalar: int
    hips_bone_idx: int
    hips_active_idx: int
    hips_parent_idx: int
    sole_points: list[_SolePointSpec]
    clavicle_pairs: list[_ClaviclePairSpec]
    head_bone_idx: int | None
    neck_active_idx: int | None
    head_active_idx: int | None
    head_gaze_loc: np.ndarray  # (3,)
    head_left_loc: np.ndarray  # (3,)
    foot_roll_specs: list[tuple[int, int, int, np.ndarray]]  # (foot_bone_idx, heel_sole_idx, toe_sole_idx, foot_left_loc)
    com_segments: list[tuple[int, np.ndarray, float]]  # (bone_idx, mid_local_offset, mass_frac)
    body_bone_set: set[int]  # bones simulated during IK (active + ancestors)


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        return v / n
    fn = float(np.linalg.norm(fallback))
    return fallback / max(fn, 1e-12)


def _orth_unit(v: np.ndarray, ref: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    p = v - float(np.dot(v, ref)) * ref
    n = float(np.linalg.norm(p))
    if n > 1e-6:
        return p / n
    p2 = fallback - float(np.dot(fallback, ref)) * ref
    n2 = float(np.linalg.norm(p2))
    if n2 > 1e-6:
        return p2 / n2
    alt = np.array([1.0, 0.0, 0.0]) if abs(float(ref[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    p3 = alt - float(np.dot(alt, ref)) * ref
    return p3 / max(float(np.linalg.norm(p3)), 1e-12)


def _detect_hand_palm_normal(
    rest_arr: np.ndarray,
    bidx: Mapping[str, int],
    side: str,
    sgn_l: float,
    tgt_fwd: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(u_tgt_palm, p_nrm_tgt)` from knuckle geometry when finger roots exist, else `(None, None)`."""
    hb_role = f"{side}Hand"
    bi_h = bidx.get(hb_role)
    if bi_h is None:
        return None, None
    knuck_roles = [f"{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky") if f"{side}Hand{f}1" in bidx]
    if not knuck_roles:
        return None, None
    knuck_mean = np.mean([rest_arr[bidx[kr], :3, 3] for kr in knuck_roles], axis=0)
    u_tgt_palm = knuck_mean - rest_arr[bi_h, :3, 3]
    idx_r, pnk_r, th_r = f"{side}HandIndex1", f"{side}HandPinky1", f"{side}HandThumb1"
    if idx_r in bidx and pnk_r in bidx:
        v_rad = rest_arr[bidx[idx_r], :3, 3] - rest_arr[bidx[pnk_r], :3, 3]
    elif th_r in bidx:
        v_rad = rest_arr[bidx[th_r], :3, 3] - rest_arr[bi_h, :3, 3]
    else:
        v_rad = None
    if v_rad is not None:
        p_nrm_tgt = np.cross(u_tgt_palm, v_rad) if sgn_l > 0 else np.cross(v_rad, u_tgt_palm)
        pn = float(np.linalg.norm(p_nrm_tgt))
        p_nrm_tgt = (p_nrm_tgt / pn) if pn > 1e-5 else tgt_fwd.copy()
    else:
        p_nrm_tgt = tgt_fwd.copy()
    return u_tgt_palm, p_nrm_tgt


def _compute_safe_sole_heights_up(
    rest: np.ndarray,
    bidx: Mapping[str, int],
    tgt_up: np.ndarray,
    tgt_leg_len: float,
) -> tuple[float, float]:
    """Scale-safe `(ankle_sole_h, toe_sole_h)` projected along arbitrary `tgt_up` (`+Z` or `+Y`)."""
    foot_roles = [r for r in ("LeftFoot", "RightFoot") if r in bidx]
    toe_roles = [r for r in ("LeftToeBase", "RightToeBase") if r in bidx]
    if not foot_roles:
        return 0.05 * tgt_leg_len, 0.02 * tgt_leg_len
    rest_ankle_h = float(np.mean([float(rest[bidx[r], :3, 3] @ tgt_up) for r in foot_roles]))
    rest_toe_h = float(np.mean([float(rest[bidx[r], :3, 3] @ tgt_up) for r in toe_roles])) if toe_roles else rest_ankle_h
    min_h = min(rest_ankle_h, rest_toe_h)
    if 0.0 <= min_h <= 0.22 * tgt_leg_len and rest_ankle_h <= 0.25 * tgt_leg_len:
        ankle_h = max(0.025, rest_ankle_h)
        toe_h = max(0.015, rest_toe_h) if toe_roles else ankle_h * 0.4
    else:
        toe_h = max(0.015, min(0.04 * tgt_leg_len, 0.035))
        rel_drop = max(0.0, rest_ankle_h - rest_toe_h) if toe_roles else 0.05 * tgt_leg_len
        ankle_h = max(0.025, min(0.18 * tgt_leg_len, toe_h + rel_drop))
    return ankle_h, toe_h


def _build_anatomical_rig_model(
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    bone_map: Mapping[str, str] | None = None,
    rest_tails: np.ndarray | None = None,
    config: WholeBodyIKConfig,
    stiffness_overrides: Mapping[str, float] | None = None,
) -> _AnatomicalRigModel:
    """Auto-construct universal anatomical joint model directly from `(names, parents, rest)`."""
    names_l = [str(n) for n in names]
    parents_l = [int(p) for p in parents]
    rest_arr = np.asarray(rest, dtype=np.float64).copy()
    # Re-orthonormalize bind rotations (guards against float32 NPZ/GLB rigs with det != 1.0)
    rest_arr[:, :3, :3] = quat_to_rotmat(rotmat_to_quat(rest_arr[:, :3, :3]))
    rest_arr[:, 3, :] = [0.0, 0.0, 0.0, 1.0]
    n_bones = len(names_l)
    order = topological_order(parents_l)
    bidx = resolve_humanoid_bones(names_l, bone_map=bone_map)
    if "Hips" not in bidx:
        raise ValueError("Could not resolve 'Hips' bone; supply bone_map.")

    tgt_fwd, tgt_left, tgt_up = detect_rest_basis(rest_arr, bidx)
    # Horizontal plane basis (2, 3): row 0 = tgt_fwd, row 1 = tgt_left (exact orthonormal plane perp tgt_up)
    tgt_horiz_proj = np.vstack([tgt_fwd, tgt_left])

    rest_local = world_to_local_batch(rest_arr[None], parents_l)[0]
    rest_local_rot = rest_local[:, :3, :3].copy()
    rest_local_pos = rest_local[:, :3, 3].copy()

    children_tgt: dict[int, list[int]] = {i: [] for i in range(n_bones)}
    for i, p in enumerate(parents_l):
        if p >= 0:
            children_tgt[p].append(i)

    def _bone_dir(bi: int, child_role: str | None = None, fallback: np.ndarray = tgt_up) -> np.ndarray:
        if child_role and child_role in bidx:
            v = rest_arr[bidx[child_role], :3, 3] - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v / float(np.linalg.norm(v))
        if rest_tails is not None and len(rest_tails) == n_bones:
            v = np.asarray(rest_tails[bi], dtype=np.float64) - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v / float(np.linalg.norm(v))
        if children_tgt[bi]:
            c_mean = np.mean([rest_arr[c, :3, 3] for c in children_tgt[bi]], axis=0)
            v = c_mean - rest_arr[bi, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v / float(np.linalg.norm(v))
        return _unit(fallback, tgt_up)

    # Target leg length
    tgt_legs = []
    for u_r, k_r, f_r in (("LeftUpLeg", "LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg", "RightFoot")):
        if u_r in bidx and k_r in bidx and f_r in bidx:
            tgt_legs.append(
                float(np.linalg.norm(rest_arr[bidx[k_r], :3, 3] - rest_arr[bidx[u_r], :3, 3]))
                + float(np.linalg.norm(rest_arr[bidx[f_r], :3, 3] - rest_arr[bidx[k_r], :3, 3]))
            )
    tgt_leg_len = float(np.mean(tgt_legs)) if tgt_legs else 0.75

    # Deduplicate canonical body roles (< 22), handling 1- or 2-spine rigs cleanly (same rule as retarget.py)
    two_spine_chest = (
        "Spine1" in bidx
        and "Spine2" in bidx
        and bidx["Spine1"] == bidx["Spine2"]
        and bidx.get("Spine") != bidx["Spine1"]
    )
    one_spine = (
        "Spine" in bidx
        and bidx.get("Spine1") == bidx["Spine"]
        and bidx.get("Spine2") == bidx["Spine"]
    )

    body_bi_to_role: dict[int, str] = {}
    for role in SMPLH_CANONICAL_NAMES[:22]:
        if one_spine and role in ("Spine1", "Spine2"):
            continue
        if two_spine_chest and role == "Spine1":
            continue
        bi = bidx.get(role)
        if bi is not None and bi not in body_bi_to_role:
            body_bi_to_role[bi] = role

    # Count distinct spine bones for limit scaling & gaze compliance normalization
    spine_chain_roles = [r for r in ("Spine", "Spine1", "Spine2", "Neck", "Head") if r in body_bi_to_role.values()]
    n_spine_bones = sum(1 for r in ("Spine", "Spine1", "Spine2") if r in body_bi_to_role.values())
    spine_limit_scale = 1.0 if n_spine_bones >= 3 else (1.4 if n_spine_bones == 2 else 2.2)

    # Normalized biomechanical gaze compliance shares over existing chain roles
    raw_gaze_eta = {
        "Spine": np.array([0.05, 0.12, 0.06]),
        "Spine1": np.array([0.10, 0.15, 0.08]),
        "Spine2": np.array([0.15, 0.15, 0.08]),
        "Neck": np.array([0.32, 0.26, 0.36]),
        "Head": np.array([0.38, 0.32, 0.42]),
    }
    eta_sum = np.zeros(3, dtype=np.float64)
    for r in spine_chain_roles:
        eta_sum += raw_gaze_eta[r]
    eta_sum = np.maximum(eta_sum, 1e-6)
    gaze_sigma: dict[str, np.ndarray] = {}
    for r in spine_chain_roles:
        eta_norm = raw_gaze_eta[r] / eta_sum
        gaze_sigma[r] = config.sigma_gaze_base / np.sqrt(np.maximum(eta_norm, 0.02))

    # Build active joints in topological order so ancestors always precede descendants
    active_joints: list[_ActiveJointSpec] = []
    bone_to_active: dict[int, int] = {}
    role_to_active: dict[str, int] = {}
    nv = 0
    n_ball = 0
    n_scalar = 0
    stiff_ov = dict(stiffness_overrides) if stiffness_overrides else {}

    def _deg(x: float) -> float:
        return math.radians(x)

    for bi in order:
        if bi not in body_bi_to_role:
            continue
        role = body_bi_to_role[bi]
        R0 = rest_arr[bi, :3, :3]
        st_mult = float(stiff_ov.get(role, 1.0))

        # Determine joint manifold, anatomical triad B_world, limits, and posture sigma
        if role == "Hips":
            kind, dof = "root6", 6
            B_w = np.column_stack([tgt_left, tgt_up, tgt_fwd])
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                posture_sigma=np.zeros(3, dtype=np.float64),
            )
            n_ball += 1

        elif role in ("Spine", "Spine1", "Spine2", "Neck", "Head"):
            kind, dof = "ball3", 3
            next_child = {
                "Spine": "Spine1" if not (two_spine_chest or one_spine) else ("Spine2" if two_spine_chest else "Neck"),
                "Spine1": "Spine2",
                "Spine2": "Neck",
                "Neck": "Head",
                "Head": None,
            }[role]
            e1 = _bone_dir(bi, next_child, fallback=tgt_up)
            if float(np.dot(e1, tgt_up)) < 0.0:
                e1 = -e1
            e2 = _orth_unit(tgt_left, e1, fallback=tgt_fwd)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])

            if role in ("Neck", "Head"):
                t_lim = _deg(45.0)
                a_p, a_n = _deg(38.0), _deg(38.0)
                b_p, b_n = _deg(30.0), _deg(30.0)
            else:
                t_lim = _deg(min(40.0, 18.0 * spine_limit_scale))
                a_p = _deg(min(55.0, 28.0 * spine_limit_scale))
                a_n = _deg(min(42.0, 22.0 * spine_limit_scale))
                b_p = b_n = _deg(min(45.0, 24.0 * spine_limit_scale))

            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                has_st_limit=True,
                tau_min=-t_lim,
                tau_max=t_lim,
                a_pos=a_p,
                a_neg=a_n,
                b_pos=b_p,
                b_neg=b_n,
                posture_sigma=gaze_sigma[role] * st_mult,
            )
            n_ball += 1

        elif role in ("LeftShoulder", "RightShoulder"):
            kind, dof = "euler2", 2
            s = +1.0 if role.startswith("Left") else -1.0
            # e1 = s * fwd -> +theta1 elevates arm UP (+tgt_up)
            # e2 = -s * up -> +theta2 protracts arm FORWARD (+tgt_fwd)
            e1 = s * tgt_fwd
            e2 = -s * tgt_up
            e3 = np.cross(e1, e2)  # +tgt_left
            B_w = np.column_stack([e1, e2, e3])
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                scalar_start=n_scalar,
                box_min=(_deg(-7.0), _deg(-15.0)),
                box_max=(_deg(28.0), _deg(20.0)),
                posture_sigma=np.array([0.10, 0.15], dtype=np.float64) * st_mult,
            )
            n_scalar += 2

        elif role in ("LeftArm", "RightArm"):
            kind, dof = "ball3", 3
            side = "Left" if role.startswith("Left") else "Right"
            s = +1.0 if side == "Left" else -1.0
            e1 = _bone_dir(bi, f"{side}ForeArm", fallback=s * tgt_left)
            # e2 = orth(-s * up, e1): ensures (e2 x e1) points FORWARD (+tgt_fwd) so +sy = forward flexion!
            e2 = _orth_unit(-s * tgt_up, e1, fallback=-tgt_fwd)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])

            # Auto-adjust abduction/adduction cone for A-pose droop below horizontal!
            # alpha_drop > 0 when rest arm hangs below horizontal T-pose plane
            drop_rad = math.asin(float(np.clip(-np.dot(e1, tgt_up), -0.95, 0.95)))
            drop_deg = max(0.0, min(65.0, math.degrees(drop_rad)))
            b_up = _deg(min(158.0, 108.0 + drop_deg))
            b_down = _deg(max(48.0, 112.0 - drop_deg))
            # Check direction of e3 x e1 along +tgt_up:
            # For Left: e1~+L, e2~-U => e3~-F => e3 x e1 ~ -U (so +sz = DOWN, -sz = UP!)
            # For Right: e1~-L, e2~+U => e3~-F => e3 x e1 ~ +U (so +sz = UP, -sz = DOWN!)
            up_sign = float(np.dot(np.cross(e3, e1), tgt_up))
            if up_sign >= 0.0:
                b_pos, b_neg = b_up, b_down
            else:
                b_pos, b_neg = b_down, b_up

            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                has_st_limit=True,
                tau_min=_deg(-90.0),
                tau_max=_deg(95.0),
                a_pos=_deg(135.0),
                a_neg=_deg(60.0),
                b_pos=b_pos,
                b_neg=b_neg,
                posture_sigma=np.full(3, config.w_posture_default * st_mult, dtype=np.float64),
            )
            n_ball += 1

        elif role in ("LeftForeArm", "RightForeArm"):
            kind, dof = "euler2", 2
            side = "Left" if role.startswith("Left") else "Right"
            s = +1.0 if side == "Left" else -1.0
            u_fa = _bone_dir(bi, f"{side}Hand", fallback=s * tgt_left)
            # Coronal flexion axis: e1 = unit(u_fa x tgt_fwd) => e1 x u_fa = +tgt_fwd (ALWAYS bends forward/medially!)
            c_cor = np.cross(u_fa, tgt_fwd)
            if float(np.linalg.norm(c_cor)) > 1e-4:
                e1 = c_cor / float(np.linalg.norm(c_cor))
            else:
                e1 = _orth_unit(-s * tgt_up, u_fa, fallback=tgt_up)
            # Verify positive theta1 bends forearm forward (+tgt_fwd)
            if float(np.dot(np.cross(e1, u_fa), tgt_fwd)) < 0.0:
                e1 = -e1
            e2 = u_fa  # pronation/supination along forearm shaft (strictly perp to e1!)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])

            # Detect bind-pose elbow flexion pre-bend around e1 (matches knee pre-bend handling)
            pre_bend = 0.0
            ua_role = f"{side}Arm"
            if ua_role in bidx:
                u_ua = _bone_dir(bidx[ua_role], role, fallback=s * tgt_left)
                ua_p = u_ua - float(np.dot(u_ua, e1)) * e1
                fa_p = u_fa - float(np.dot(u_fa, e1)) * e1
                if float(np.linalg.norm(ua_p)) > 1e-5 and float(np.linalg.norm(fa_p)) > 1e-5:
                    ua_p /= float(np.linalg.norm(ua_p))
                    fa_p /= float(np.linalg.norm(fa_p))
                    pre_bend = float(math.atan2(float(np.dot(np.cross(ua_p, fa_p), e1)), float(np.dot(ua_p, fa_p))))
                    pre_bend = max(-_deg(8.0), min(_deg(25.0), pre_bend))

            # Auto-center pronation/supination range for palm-forward vs palm-down bind rigs!
            pron_center = 0.0
            _, p_nrm_tgt = _detect_hand_palm_normal(rest_arr, bidx, side, s, tgt_fwd)
            if p_nrm_tgt is not None:
                n_t = p_nrm_tgt - float(np.dot(p_nrm_tgt, e2)) * e2
                n_n = (-tgt_up) - float(np.dot(-tgt_up, e2)) * e2
                if float(np.linalg.norm(n_t)) > 1e-5 and float(np.linalg.norm(n_n)) > 1e-5:
                    n_t /= float(np.linalg.norm(n_t))
                    n_n /= float(np.linalg.norm(n_n))
                    pron_to_neutral = float(math.atan2(float(np.dot(np.cross(n_t, n_n), e2)), float(np.dot(n_t, n_n))))
                    # Only shift pronation neutral center for non-palm-down bind rigs (e.g. palm-forward +/-90 deg);
                    # palm-down bind rigs (within 15 deg of -tgt_up) keep exact 0.0 neutral!
                    if abs(pron_to_neutral) > _deg(15.0):
                        pron_center = max(-_deg(70.0), min(_deg(70.0), pron_to_neutral))

            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                scalar_start=n_scalar,
                box_min=(_deg(1.0) - pre_bend, pron_center - _deg(105.0)),
                box_max=(_deg(148.0) - pre_bend, pron_center + _deg(105.0)),
                pre_bend=pre_bend,
                posture_sigma=np.array([config.w_posture_default, config.w_forearm_pronation], dtype=np.float64)
                * st_mult,
                posture_center=np.array([0.0, pron_center], dtype=np.float64),
            )
            n_scalar += 2

        elif role in ("LeftHand", "RightHand"):
            # 3-DoF ball wrist with tight axial twist limit [-30, +30] and 4x higher twist stiffness than forearm
            kind, dof = "ball3", 3
            side = "Left" if role.startswith("Left") else "Right"
            s = +1.0 if side == "Left" else -1.0
            knuck_roles = [f"{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky") if f"{side}Hand{f}1" in bidx]
            if knuck_roles:
                knuck_mean = np.mean([rest_arr[bidx[kr], :3, 3] for kr in knuck_roles], axis=0)
                e1 = _unit(knuck_mean - rest_arr[bi, :3, 3], fallback=s * tgt_left)
                idx_r, pnk_r, th_r = f"{side}HandIndex1", f"{side}HandPinky1", f"{side}HandThumb1"
                if idx_r in bidx and pnk_r in bidx:
                    v_rad = rest_arr[bidx[idx_r], :3, 3] - rest_arr[bidx[pnk_r], :3, 3]
                elif th_r in bidx:
                    v_rad = rest_arr[bidx[th_r], :3, 3] - rest_arr[bi, :3, 3]
                else:
                    v_rad = None
                if v_rad is not None and float(np.linalg.norm(np.cross(e1, v_rad))) > 1e-5:
                    palm_nrm = np.cross(e1, v_rad) if s > 0 else np.cross(v_rad, e1)
                    palm_nrm = _unit(palm_nrm, fallback=tgt_fwd)
                else:
                    palm_nrm = _orth_unit(-tgt_up, e1, fallback=tgt_fwd)
                # e2: palmar flexion axis (perpendicular to shaft and palm normal, so e2 x e1 ~ palm_nrm)
                e2 = _unit(np.cross(e1, palm_nrm), fallback=tgt_fwd)
                e3 = np.cross(e1, e2)
                e3 /= max(float(np.linalg.norm(e3)), 1e-12)
                # Determine ulnar vs radial side of e3: check sign of (e3 x e1) dot v_rad
                if v_rad is not None and float(np.dot(np.cross(e3, e1), v_rad)) >= 0.0:
                    b_pos, b_neg = _deg(25.0), _deg(35.0)  # +sz = radial (25), -sz = ulnar (35)
                else:
                    b_pos, b_neg = _deg(35.0), _deg(25.0)
            else:
                e1 = _bone_dir(bi, None, fallback=s * tgt_left)
                e2 = _orth_unit(tgt_fwd, e1, fallback=tgt_up)
                e3 = np.cross(e1, e2)
                e3 /= max(float(np.linalg.norm(e3)), 1e-12)
                b_pos, b_neg = _deg(35.0), _deg(25.0)
            B_w = np.column_stack([e1, e2, e3])
            twist_sigma = config.w_forearm_pronation * config.w_hand_twist_ratio
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                has_st_limit=True,
                tau_min=_deg(-30.0),
                tau_max=_deg(30.0),
                a_pos=_deg(75.0),
                a_neg=_deg(75.0),
                b_pos=b_pos,
                b_neg=b_neg,
                posture_sigma=np.array([twist_sigma, config.w_posture_default, config.w_posture_default], dtype=np.float64)
                * st_mult,
            )
            n_ball += 1

        elif role in ("LeftUpLeg", "RightUpLeg"):
            kind, dof = "ball3", 3
            side = "Left" if role.startswith("Left") else "Right"
            e1 = _bone_dir(bi, f"{side}Leg", fallback=-tgt_up)
            # e2 = orth(-tgt_left, e1) => e2 x e1 = (-L) x (-U) = +F (so +sy = forward hip flexion!)
            e2 = _orth_unit(-tgt_left, e1, fallback=-tgt_fwd)
            e3 = np.cross(e1, e2)  # ~ -tgt_fwd; e3 x e1 ~ -tgt_left (rightward)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])
            # For Left hip, -tgt_left is adduction (+sz = add 35, -sz = abd 65); opposite for Right
            if side == "Left":
                b_pos, b_neg = _deg(35.0), _deg(65.0)
            else:
                b_pos, b_neg = _deg(65.0), _deg(35.0)
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                has_st_limit=True,
                tau_min=_deg(-50.0),
                tau_max=_deg(50.0),
                a_pos=_deg(125.0),
                a_neg=_deg(40.0),
                b_pos=b_pos,
                b_neg=b_neg,
                posture_sigma=np.array([0.16, config.w_posture_default, config.w_posture_default], dtype=np.float64)
                * st_mult,
            )
            n_ball += 1

        elif role in ("LeftLeg", "RightLeg"):
            kind, dof = "hinge1", 1
            side = "Left" if role.startswith("Left") else "Right"
            # e1 = +tgt_left => (+L) x (-U) = -F (positive theta bends shin BACKWARD!)
            e1 = tgt_left.copy()
            u_sh = _bone_dir(bi, f"{side}Foot", fallback=-tgt_up)
            e2 = _orth_unit(u_sh, e1, fallback=-tgt_up)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])

            # Detect anatomical knee pre-bend in bind pose (positive = shin angled backward vs thigh)
            pre_bend = 0.0
            up_role = f"{side}UpLeg"
            if up_role in bidx:
                u_th = _bone_dir(bidx[up_role], role, fallback=-tgt_up)
                # Sagittal projection perpendicular to tgt_left
                th_s = u_th - float(np.dot(u_th, tgt_left)) * tgt_left
                sh_s = u_sh - float(np.dot(u_sh, tgt_left)) * tgt_left
                if float(np.linalg.norm(th_s)) > 1e-5 and float(np.linalg.norm(sh_s)) > 1e-5:
                    th_s /= float(np.linalg.norm(th_s))
                    sh_s /= float(np.linalg.norm(sh_s))
                    pre_bend = float(math.atan2(float(np.dot(np.cross(th_s, sh_s), tgt_left)), float(np.dot(th_s, sh_s))))
                    pre_bend = max(-_deg(5.0), min(_deg(25.0), pre_bend))

            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                scalar_start=n_scalar,
                box_min=(_deg(2.0) - pre_bend,),
                box_max=(_deg(146.0) - pre_bend,),
                pre_bend=pre_bend,
                posture_sigma=np.array([config.w_posture_default], dtype=np.float64) * st_mult,
            )
            n_scalar += 1

        elif role in ("LeftFoot", "RightFoot"):
            kind, dof = "ball3", 3
            side = "Left" if role.startswith("Left") else "Right"
            e1 = _bone_dir(bi, f"{side}ToeBase", fallback=tgt_fwd)
            # e2 = orth(-tgt_left, e1) => (-L) x (+F) = +U (+sy = dorsiflexion, -sy = plantarflexion)
            e2 = _orth_unit(-tgt_left, e1, fallback=tgt_up)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                ball_slot=n_ball,
                has_st_limit=True,
                tau_min=_deg(-30.0),
                tau_max=_deg(30.0),
                a_pos=_deg(40.0),
                a_neg=_deg(60.0),
                b_pos=_deg(30.0),
                b_neg=_deg(30.0),
                posture_sigma=np.full(3, config.w_posture_default * st_mult, dtype=np.float64),
            )
            n_ball += 1

        elif role in ("LeftToeBase", "RightToeBase"):
            kind, dof = "hinge1", 1
            # e1 = -tgt_left => (-L) x (+F) = +U (positive theta curls toes UP!)
            e1 = -tgt_left.copy()
            e2 = _orth_unit(tgt_fwd, e1, fallback=tgt_up)
            e3 = np.cross(e1, e2)
            e3 /= max(float(np.linalg.norm(e3)), 1e-12)
            B_w = np.column_stack([e1, e2, e3])
            spec = _ActiveJointSpec(
                active_idx=len(active_joints),
                bone_idx=bi,
                role=role,
                kind=kind,
                dof=dof,
                q_start=nv,
                q_end=nv + dof,
                A=R0.T @ B_w,
                B_world=B_w,
                scalar_start=n_scalar,
                box_min=(_deg(-15.0),),
                box_max=(_deg(65.0),),
                posture_sigma=np.array([0.12], dtype=np.float64) * st_mult,
            )
            n_scalar += 1
        else:
            continue

        spec.A_T = np.ascontiguousarray(spec.A.T)
        spec.P_left = np.ascontiguousarray(rest_local_rot[bi] @ spec.A)
        bone_to_active[bi] = spec.active_idx
        role_to_active[role] = spec.active_idx
        active_joints.append(spec)
        nv += dof

    # Build ancestor lists for every bone in skeleton (used for exact Jacobians)
    bone_ancestors: list[list[int]] = [[] for _ in range(n_bones)]
    for bi in order:
        p = parents_l[bi]
        anc = list(bone_ancestors[p]) if p >= 0 else []
        if bi in bone_to_active:
            anc.append(bone_to_active[bi])
        bone_ancestors[bi] = anc

    # Body bone set: all active bones + any intermediate parent bones along their chains
    body_bone_set: set[int] = set()
    for aj in active_joints:
        cur = aj.bone_idx
        while cur >= 0 and cur not in body_bone_set:
            body_bone_set.add(cur)
            cur = parents_l[cur]

    # Dual heel + toe virtual sole points (matching FlowHMR [L_heel, L_toe, R_heel, R_toe])
    ankle_h, toe_h = _compute_safe_sole_heights_up(rest_arr, bidx, tgt_up, tgt_leg_len)
    sole_points: list[_SolePointSpec] = []
    for side, s_code, fc_h, fc_t in (("Left", "L", 0, 1), ("Right", "R", 2, 3)):
        f_role = f"{side}Foot"
        t_role = f"{side}ToeBase"
        if f_role in bidx:
            bi_f = bidx[f_role]
            off_h = -rest_arr[bi_f, :3, :3].T @ (ankle_h * tgt_up)
            sole_points.append(_SolePointSpec(f"{s_code}_heel", s_code, False, bi_f, off_h, fc_h))
            if t_role in bidx:
                bi_t = bidx[t_role]
                off_t = -rest_arr[bi_t, :3, :3].T @ (toe_h * tgt_up)
                sole_points.append(_SolePointSpec(f"{s_code}_toe", s_code, True, bi_t, off_t, fc_t))
            else:
                # Virtual toe 12% of leg length forward on foot bone when rig lacks toe bones
                off_t = rest_arr[bi_f, :3, :3].T @ (0.12 * tgt_leg_len * tgt_fwd - ankle_h * tgt_up)
                sole_points.append(_SolePointSpec(f"{s_code}_toe", s_code, True, bi_f, off_t, fc_t))

    # Foot roll leveling specs
    foot_roll_specs: list[tuple[int, int, int, np.ndarray]] = []
    sole_by_name = {sp.name: i for i, sp in enumerate(sole_points)}
    for side, s_code in (("Left", "L"), ("Right", "R")):
        f_role = f"{side}Foot"
        if f_role in bidx and f"{s_code}_heel" in sole_by_name and f"{s_code}_toe" in sole_by_name:
            bi_f = bidx[f_role]
            foot_left_loc = rest_arr[bi_f, :3, :3].T @ tgt_left
            foot_roll_specs.append((bi_f, sole_by_name[f"{s_code}_heel"], sole_by_name[f"{s_code}_toe"], foot_left_loc))

    # Scapulohumeral clavicle coupling specs
    clavicle_pairs: list[_ClaviclePairSpec] = []
    chest_role = "Spine2" if "Spine2" in role_to_active else ("Spine1" if "Spine1" in role_to_active else "Spine")
    chest_bi = bidx.get(chest_role, bidx["Hips"])
    chest_up_loc = rest_arr[chest_bi, :3, :3].T @ tgt_up
    chest_fwd_loc = rest_arr[chest_bi, :3, :3].T @ tgt_fwd
    for side in ("Left", "Right"):
        sh_r, arm_r, fa_r = f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm"
        if sh_r in role_to_active and arm_r in role_to_active:
            bi_sh = bidx[sh_r]
            bi_arm = bidx[arm_r]
            u_arm_w = _bone_dir(bi_arm, fa_r, fallback=(+1.0 if side == "Left" else -1.0) * tgt_left)
            arm_shaft_loc = rest_arr[bi_arm, :3, :3].T @ u_arm_w
            clavicle_pairs.append(
                _ClaviclePairSpec(
                    side=side,
                    clav_active_idx=role_to_active[sh_r],
                    arm_active_idx=role_to_active[arm_r],
                    chest_bone_idx=chest_bi,
                    clav_bone_idx=bi_sh,
                    arm_bone_idx=bi_arm,
                    chest_up_loc=chest_up_loc,
                    chest_fwd_loc=chest_fwd_loc,
                    arm_shaft_loc=arm_shaft_loc,
                )
            )

    # Head gaze axes
    head_bi = bidx.get("Head")
    if head_bi is not None:
        head_gaze_loc = rest_arr[head_bi, :3, :3].T @ tgt_fwd
        head_left_loc = rest_arr[head_bi, :3, :3].T @ tgt_left
    else:
        head_gaze_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        head_left_loc = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Winter's anthropometric segment CoM mass fractions
    com_raw: list[tuple[str, str | None, float]] = [
        ("Hips", "Spine", 0.142),
        (chest_role, "Neck", 0.355),
        ("Head", None, 0.081),
        ("LeftUpLeg", "LeftLeg", 0.100),
        ("RightUpLeg", "RightLeg", 0.100),
        ("LeftLeg", "LeftFoot", 0.0465),
        ("RightLeg", "RightFoot", 0.0465),
        ("LeftFoot", "LeftToeBase", 0.0145),
        ("RightFoot", "RightToeBase", 0.0145),
        ("LeftArm", "LeftForeArm", 0.028),
        ("RightArm", "RightForeArm", 0.028),
        ("LeftForeArm", "LeftHand", 0.022),
        ("RightForeArm", "RightHand", 0.022),
    ]
    com_segments: list[tuple[int, np.ndarray, float]] = []
    tot_m = 0.0
    for r_a, r_b, m_f in com_raw:
        if r_a in bidx:
            bi_a = bidx[r_a]
            if r_b and r_b in bidx:
                mid_w = 0.5 * (rest_arr[bidx[r_b], :3, 3] - rest_arr[bi_a, :3, 3])
            else:
                mid_w = np.zeros(3, dtype=np.float64)
            mid_loc = rest_arr[bi_a, :3, :3].T @ mid_w
            com_segments.append((bi_a, mid_loc, m_f))
            tot_m += m_f
    if tot_m > 0.0:
        com_segments = [(bi, off, m / tot_m) for bi, off, m in com_segments]

    hips_bi = bidx["Hips"]
    return _AnatomicalRigModel(
        names=names_l,
        parents=parents_l,
        order=order,
        rest=rest_arr,
        rest_local=rest_local,
        rest_local_rot=rest_local_rot,
        rest_local_pos=rest_local_pos,
        bidx=bidx,
        tgt_fwd=tgt_fwd,
        tgt_left=tgt_left,
        tgt_up=tgt_up,
        tgt_horiz_proj=tgt_horiz_proj,
        tgt_leg_len=tgt_leg_len,
        active_joints=active_joints,
        bone_to_active=bone_to_active,
        role_to_active=role_to_active,
        bone_ancestors=bone_ancestors,
        nv=nv,
        n_ball=n_ball,
        n_scalar=n_scalar,
        hips_bone_idx=hips_bi,
        hips_active_idx=role_to_active["Hips"],
        hips_parent_idx=parents_l[hips_bi],
        sole_points=sole_points,
        clavicle_pairs=clavicle_pairs,
        head_bone_idx=head_bi,
        neck_active_idx=role_to_active.get("Neck"),
        head_active_idx=role_to_active.get("Head"),
        head_gaze_loc=head_gaze_loc,
        head_left_loc=head_left_loc,
        foot_roll_specs=foot_roll_specs,
        com_segments=com_segments,
        body_bone_set=body_bone_set,
    )


# ---------------------------------------------------------------------------
# Trajectory State, Manifold Retraction & Vectorized Forward Kinematics
# ---------------------------------------------------------------------------


@dataclass
class _TrajectoryState:
    root_pos: np.ndarray  # (T, 3) world position of Hips
    ball_R: np.ndarray  # (T, n_ball, 3, 3) anatomical deviation rotations
    scalar_q: np.ndarray  # (T, n_scalar) 1-DoF / 2-DoF angles

    def copy(self) -> "_TrajectoryState":
        return _TrajectoryState(
            root_pos=self.root_pos.copy(),
            ball_R=self.ball_R.copy(),
            scalar_q=self.scalar_q.copy(),
        )


def _state_retract(model: _AnatomicalRigModel, state: _TrajectoryState, dq: np.ndarray) -> _TrajectoryState:
    """Exact Lie manifold retraction `Q (+) dQ` (batched across all ball joints for speed)."""
    T = len(state.root_pos)
    dq_2d = dq.reshape(T, model.nv)
    out = state.copy()
    dphi_all = np.empty((T, model.n_ball, 3), dtype=np.float64)
    for aj in model.active_joints:
        if aj.kind == "root6":
            out.root_pos += dq_2d[:, aj.q_start : aj.q_start + 3]
            dphi_all[:, aj.ball_slot] = dq_2d[:, aj.q_start + 3 : aj.q_start + 6]
        elif aj.kind == "ball3":
            dphi_all[:, aj.ball_slot] = dq_2d[:, aj.q_start : aj.q_end]
        else:
            out.scalar_q[:, aj.scalar_start : aj.scalar_start + aj.dof] += dq_2d[:, aj.q_start : aj.q_end]
    if model.n_ball > 0:
        R_new = np.matmul(out.ball_R, so3_exp(dphi_all))
        out.ball_R = quat_to_rotmat(rotmat_to_quat(R_new))
    return out


def _project_world_to_state(
    model: _AnatomicalRigModel,
    world: np.ndarray,
    *,
    clamp_limits: bool = False,
) -> _TrajectoryState:
    """Project `(T, J, 4, 4)` world transforms onto the anatomical state manifold."""
    T = len(world)
    loc = world_to_local_batch(world, model.parents)
    root_pos = world[:, model.hips_bone_idx, :3, 3].copy()
    ball_R = np.broadcast_to(np.eye(3, dtype=np.float64), (T, model.n_ball, 3, 3)).copy()
    scalar_q = np.zeros((T, model.n_scalar), dtype=np.float64)

    for aj in model.active_joints:
        bi = aj.bone_idx
        R_loc = loc[:, bi, :3, :3]
        R0_loc = model.rest_local_rot[bi]
        # R_loc = R0_loc @ A @ R_anat @ A^T  =>  R_anat = A^T @ R0_loc^T @ R_loc @ A
        R_anat = np.einsum("ij,jk,tkl,lm->tim", aj.A.T, R0_loc.T, R_loc, aj.A)

        if aj.kind in ("root6", "ball3"):
            if clamp_limits and aj.has_st_limit:
                R_anat = project_swing_twist(
                    R_anat, aj.tau_min, aj.tau_max, aj.a_pos, aj.a_neg, aj.b_pos, aj.b_neg
                )
            else:
                R_anat = quat_to_rotmat(rotmat_to_quat(R_anat))
            ball_R[:, aj.ball_slot] = R_anat

        elif aj.kind == "hinge1":
            # Nearest rotation around e1 = (1, 0, 0): unwrap around box midpoint to avoid +/-180 deg branch flips
            th = np.arctan2(R_anat[:, 2, 1] - R_anat[:, 1, 2], R_anat[:, 1, 1] + R_anat[:, 2, 2])
            if aj.box_min:
                c1 = 0.5 * (aj.box_min[0] + aj.box_max[0])
                th = c1 + ((th - c1 + math.pi) % (2.0 * math.pi) - math.pi)
                if clamp_limits:
                    th = np.clip(th, aj.box_min[0], aj.box_max[0])
            scalar_q[:, aj.scalar_start] = th

        elif aj.kind == "euler2":
            # Nearest intrinsic X-Y decomposition R_anat ~ Rx(th1) @ Ry(th2):
            th1 = np.arctan2(R_anat[:, 2, 1], R_anat[:, 1, 1])
            c1_s, s1_s = np.cos(th1), np.sin(th1)
            m00 = R_anat[:, 0, 0]
            m02 = R_anat[:, 0, 2]
            m20 = -s1_s * R_anat[:, 1, 0] + c1_s * R_anat[:, 2, 0]
            m22 = -s1_s * R_anat[:, 1, 2] + c1_s * R_anat[:, 2, 2]
            th2 = np.arctan2(m02 - m20, m00 + m22)
            # Unwrap around box midpoint BEFORE clamping so palm-forward rigs sweeping past +180 deg never flip!
            if aj.box_min:
                mid1 = 0.5 * (aj.box_min[0] + aj.box_max[0])
                mid2 = 0.5 * (aj.box_min[1] + aj.box_max[1])
                th1 = mid1 + ((th1 - mid1 + math.pi) % (2.0 * math.pi) - math.pi)
                th2 = mid2 + ((th2 - mid2 + math.pi) % (2.0 * math.pi) - math.pi)
                if clamp_limits:
                    th1 = np.clip(th1, aj.box_min[0], aj.box_max[0])
                    th2 = np.clip(th2, aj.box_min[1], aj.box_max[1])
            scalar_q[:, aj.scalar_start] = th1
            scalar_q[:, aj.scalar_start + 1] = th2

    return _TrajectoryState(root_pos=root_pos, ball_R=ball_R, scalar_q=scalar_q)


def _rx_batch(th: np.ndarray) -> np.ndarray:
    c, s = np.cos(th), np.sin(th)
    out = np.zeros(th.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0
    out[..., 1, 1] = c
    out[..., 1, 2] = -s
    out[..., 2, 1] = s
    out[..., 2, 2] = c
    return out


def _ry_batch(th: np.ndarray) -> np.ndarray:
    c, s = np.cos(th), np.sin(th)
    out = np.zeros(th.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


def _compute_fk_batch(
    model: _AnatomicalRigModel,
    state: _TrajectoryState,
    *,
    warm_local: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batched FK over all `T` frames for body bones (and all `J` bones when `warm_local` is passed).

    Returns:
      - `pos`: `(T, J, 3)`
      - `rot`: `(T, J, 3, 3)`
      - `S_w`: `(T, n_active, 3, 3)` world instantaneous angular axis columns (padded to 3 cols)
    """
    T = len(state.root_pos)
    J = len(model.names)
    pos = np.empty((T, J, 3), dtype=np.float64)
    rot = np.empty((T, J, 3, 3), dtype=np.float64)
    S_w = np.zeros((T, len(model.active_joints), 3, 3), dtype=np.float64)

    for bi in model.order:
        p = model.parents[bi]
        if bi not in model.body_bone_set:
            if warm_local is None:
                continue
            R_l = warm_local[:, bi, :3, :3]
            t_l = warm_local[:, bi, :3, 3]
            if p < 0:
                rot[:, bi] = R_l
                pos[:, bi] = t_l
            else:
                rot[:, bi] = np.matmul(rot[:, p], R_l)
                pos[:, bi] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], t_l)
            continue
        a_idx = model.bone_to_active.get(bi)
        R0_loc = model.rest_local_rot[bi]
        b_loc = model.rest_local_pos[bi]

        if a_idx is None:
            # Unmapped ancestor bone (e.g. Root above Hips): fixed at rest_local
            if p < 0:
                rot[:, bi] = R0_loc
                pos[:, bi] = b_loc
            else:
                rot[:, bi] = rot[:, p] @ R0_loc
                pos[:, bi] = pos[:, p] + np.einsum("tij,j->ti", rot[:, p], b_loc)
            continue

        aj = model.active_joints[a_idx]
        A = aj.A
        P_l = aj.P_left
        A_T = aj.A_T
        if aj.kind == "root6":
            R_anat = state.ball_R[:, aj.ball_slot]
            R_loc = (P_l @ R_anat) @ A_T
            if p < 0:
                rot[:, bi] = R_loc
            else:
                rot[:, bi] = rot[:, p] @ R_loc
            pos[:, bi] = state.root_pos
            S_w[:, a_idx, :, :3] = rot[:, bi] @ A

        elif aj.kind == "ball3":
            R_anat = state.ball_R[:, aj.ball_slot]
            R_loc = (P_l @ R_anat) @ A_T
            rot[:, bi] = rot[:, p] @ R_loc if p >= 0 else R_loc
            pos[:, bi] = (pos[:, p] + (rot[:, p] @ b_loc)) if p >= 0 else b_loc
            S_w[:, a_idx, :, :3] = rot[:, bi] @ A

        elif aj.kind == "hinge1":
            th1 = state.scalar_q[:, aj.scalar_start]
            R_anat = _rx_batch(th1)
            R_loc = (P_l @ R_anat) @ A_T
            rot[:, bi] = rot[:, p] @ R_loc if p >= 0 else R_loc
            pos[:, bi] = (pos[:, p] + (rot[:, p] @ b_loc)) if p >= 0 else b_loc
            S_w[:, a_idx, :, 0] = rot[:, bi] @ A[:, 0]

        elif aj.kind == "euler2":
            th1 = state.scalar_q[:, aj.scalar_start]
            th2 = state.scalar_q[:, aj.scalar_start + 1]
            R_anat = _rx_batch(th1) @ _ry_batch(th2)
            R_loc = (P_l @ R_anat) @ A_T
            if p >= 0:
                R_par = rot[:, p]
                rot[:, bi] = R_par @ R_loc
                pos[:, bi] = pos[:, p] + (R_par @ b_loc)
                S_w[:, a_idx, :, 0] = R_par @ P_l[:, 0]
            else:
                rot[:, bi] = R_loc
                pos[:, bi] = b_loc
                S_w[:, a_idx, :, 0] = P_l[:, 0]
            S_w[:, a_idx, :, 1] = rot[:, bi] @ A[:, 1]

    return pos, rot, S_w


def _point_jacobian_batch(
    model: _AnatomicalRigModel,
    pos: np.ndarray,
    S_w: np.ndarray,
    bone_idx: int,
    p_world: np.ndarray,
) -> np.ndarray:
    """Vectorized `(T, 3, nv)` linear velocity Jacobian for world points `p_world (T, 3)` on `bone_idx`."""
    T = pos.shape[0]
    J_p = np.zeros((T, 3, model.nv), dtype=np.float64)
    for a_idx in model.bone_ancestors[bone_idx]:
        aj = model.active_joints[a_idx]
        if aj.kind == "root6":
            J_p[:, 0, aj.q_start] = 1.0
            J_p[:, 1, aj.q_start + 1] = 1.0
            J_p[:, 2, aj.q_start + 2] = 1.0
            r = pos[:, aj.bone_idx] - p_world  # (T, 3)
            S = S_w[:, a_idx, :, :3]  # (T, 3, 3)
            J_p[:, :, aj.q_start + 3 : aj.q_start + 6] = np.cross(r[:, :, None], S, axis=1)
        else:
            r = pos[:, aj.bone_idx] - p_world  # (T, 3)
            S = S_w[:, a_idx, :, : aj.dof]  # (T, 3, d)
            J_p[:, :, aj.q_start : aj.q_end] = np.cross(r[:, :, None], S, axis=1)
    return J_p


def _omega_jacobian_batch(
    model: _AnatomicalRigModel,
    S_w: np.ndarray,
    bone_idx: int,
) -> np.ndarray:
    """Vectorized `(T, 3, nv)` world angular velocity Jacobian of `bone_idx`."""
    T = S_w.shape[0]
    J_w = np.zeros((T, 3, model.nv), dtype=np.float64)
    for a_idx in model.bone_ancestors[bone_idx]:
        aj = model.active_joints[a_idx]
        if aj.kind == "root6":
            J_w[:, :, aj.q_start + 3 : aj.q_start + 6] = S_w[:, a_idx, :, :3]
        else:
            J_w[:, :, aj.q_start : aj.q_end] = S_w[:, a_idx, :, : aj.dof]
    return J_w


# ---------------------------------------------------------------------------
# Banded-Cholesky + Exact Schur-Complement Linear Solver
# ---------------------------------------------------------------------------


def solve_banded_schur_step(
    H_diag: np.ndarray,
    H_off1: np.ndarray,
    H_off2: np.ndarray,
    U: np.ndarray | None,
    D_diag: np.ndarray | None,
    g_Q: np.ndarray,
    g_C: np.ndarray | None,
    mu: float,
    *,
    diag_damping: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the coupled KKT normal equations via upper-banded Cholesky + exact Schur complement.

    Solves:
        [ B + M_Q    U        ] [ dQ ] = -[ g_Q ]
        [ U^T        D + M_C  ] [ dC ]    [ g_C ]

    where `M_Q = mu * I` (default `diag_damping=False`) or Marquardt diagonal scaling
    `M_Q = mu * diag(max(diag(B), 1.0))` (`diag_damping=True`), `B` is symmetric
    block-pentadiagonal with diagonal blocks `H_diag (T, nv, nv)`, first super-diagonal
    blocks `H_off1 (T-1, nv, nv)` (`B[t, t+1]`), and second super-diagonal blocks
    `H_off2 (T-2, nv, nv)` (`B[t, t+2]`, supported up to bandwidth `bw`).
    """
    T, nv, _ = H_diag.shape
    N = T * nv

    # Inspect nonzero diagonals of H_off1 / H_off2 BEFORE allocating `ab` so we dynamically
    # size `bw` and never silently drop any off-diagonal coupling!
    nz1_r = nz1_c = np.empty(0, dtype=np.intp)
    nz2_r = nz2_c = np.empty(0, dtype=np.intp)
    req_bw = max(1, nv - 1)
    if T >= 2 and H_off1 is not None and H_off1.size > 0:
        nz1_r, nz1_c = np.nonzero(np.any(H_off1 != 0.0, axis=0))
        if len(nz1_r) > 0:
            req_bw = max(req_bw, nv + int(np.max(nz1_c - nz1_r)))
    if T >= 3 and H_off2 is not None and H_off2.size > 0:
        nz2_r, nz2_c = np.nonzero(np.any(H_off2 != 0.0, axis=0))
        if len(nz2_r) > 0:
            req_bw = max(req_bw, 2 * nv + int(np.max(nz2_c - nz2_r)))

    if req_bw >= N:
        raise ValueError(f"Requested banded half-bandwidth {req_bw} exceeds matrix size N={N}")

    # Keep bw >= 65 (when N > 65) so OpenBLAS LAPACK dpbtrf hits blocked Level-3 BLAS (3.4x faster!)
    bw = max(req_bw, min(N - 1, max(65, 2 * nv + 2))) if T >= 2 else req_bw
    ab = np.zeros((bw + 1, N), dtype=np.float64)

    # Diagonal blocks (t, t): upper triangle r <= c -> ab[bw + r - c, t*nv + c]
    t_idx = np.arange(T, dtype=np.intp)[:, None]
    for d in range(nv):
        if bw - d < 0:
            break
        r_idx = np.arange(nv - d, dtype=np.intp)
        c_idx = r_idx + d
        cols = (t_idx * nv + c_idx[None, :]).ravel()
        vals = H_diag[:, r_idx, c_idx].ravel()
        if d == 0:
            if diag_damping:
                vals = vals + mu * np.maximum(vals, 1.0)
            else:
                vals = vals + mu
        ab[bw - d, cols] = vals

    # First super-diagonal blocks (t, t+1): scatter all verified nonzero diagonals
    if len(nz1_r) > 0:
        t1 = np.arange(T - 1, dtype=np.intp)[:, None]
        deltas1 = nz1_c - nz1_r
        for delta in np.unique(deltas1):
            band_row = bw - nv - int(delta)
            if band_row < 0 or band_row > bw:
                raise ValueError(f"H_off1 entry out of band: band_row={band_row}, bw={bw}")
            m_d = deltas1 == delta
            r_idx = nz1_r[m_d]
            c_idx = nz1_c[m_d]
            cols = ((t1 + 1) * nv + c_idx[None, :]).ravel()
            ab[band_row, cols] += H_off1[:, r_idx, c_idx].ravel()

    # Second super-diagonal blocks (t, t+2): scatter all verified nonzero diagonals
    if len(nz2_r) > 0:
        t2 = np.arange(T - 2, dtype=np.intp)[:, None]
        deltas2 = nz2_c - nz2_r
        for delta in np.unique(deltas2):
            band_row = bw - 2 * nv - int(delta)
            if band_row < 0 or band_row > bw:
                raise ValueError(f"H_off2 entry out of band: band_row={band_row}, bw={bw}")
            m_d = deltas2 == delta
            r_idx = nz2_r[m_d]
            c_idx = nz2_c[m_d]
            cols = ((t2 + 2) * nv + c_idx[None, :]).ravel()
            ab[band_row, cols] += H_off2[:, r_idx, c_idx].ravel()

    cb = cholesky_banded(ab, lower=False, overwrite_ab=True, check_finite=False)
    rhs_q = -g_Q.reshape(N)

    if U is None or U.shape[1] == 0:
        dQ = cho_solve_banded((cb, False), rhs_q, check_finite=False)
        return dQ, np.zeros(0, dtype=np.float64)

    n_c = U.shape[1]
    rhs_all = np.empty((N, n_c + 1), dtype=np.float64)
    rhs_all[:, :n_c] = U
    rhs_all[:, n_c] = rhs_q
    sol_all = cho_solve_banded((cb, False), rhs_all, overwrite_b=True, check_finite=False)
    Y = sol_all[:, :n_c]
    z = sol_all[:, n_c]

    # Never over-damp floating foothold anchors with mu * D_diag (D_diag ~ 1e5 >> Schur eig ~ 1e2)!
    # Under Marquardt diag_damping, apply only tiny isotropic stabilization min(mu, 1e-3) to C.
    mu_c = min(mu, 1e-3) if diag_damping else mu
    d_eff = D_diag + mu_c
    S = np.diag(d_eff) - U.T @ Y
    S = 0.5 * (S + S.T)
    rhs_c = -g_C - U.T @ z
    dC = np.linalg.solve(S, rhs_c)
    dQ = z - Y @ dC
    return dQ, dC


# ---------------------------------------------------------------------------
# Contact Timing Extraction & Floating Foothold Segmentation
# ---------------------------------------------------------------------------


@dataclass
class _FootholdSegment:
    seg_idx: int
    sole_idx: int
    f0: int
    f1: int
    weights: np.ndarray  # (f1 - f0 + 1,) smooth cubic-Hermite envelope in [0, 1]
    global_id: int = -1


def _extract_contacts_and_segments(
    model: _AnatomicalRigModel,
    warm_world: np.ndarray,
    foot_contacts_raw: np.ndarray | None,
    fps: float,
    floor_z: float,
) -> tuple[np.ndarray, list[_FootholdSegment], np.ndarray]:
    """Extract smooth per-sole contact envelopes `(T, n_soles)` and floating foothold segments.

    Returns:
      - `alpha_sole`: `(T, n_soles)` in `[0, 1]`
      - `segments`: list of `_FootholdSegment`
      - `init_anchors`: `(len(segments), 2)` initial horizontal anchor positions in `tgt_horiz_proj` coords
    """
    T = len(warm_world)
    n_soles = len(model.sole_points)
    alpha_sole = np.zeros((T, n_soles), dtype=np.float64)
    segments: list[_FootholdSegment] = []
    anchors_list: list[np.ndarray] = []

    if n_soles == 0 or T < 2:
        return alpha_sole, segments, np.zeros((0, 2), dtype=np.float64)

    has_fc = (
        foot_contacts_raw is not None
        and foot_contacts_raw.ndim == 2
        and len(foot_contacts_raw) == T
        and foot_contacts_raw.shape[1] >= 4
    )
    fc_informative = False
    if has_fc:
        fc_informative = bool(np.std(foot_contacts_raw[:, :4]) > 0.04)

    leg_l = max(model.tgt_leg_len, 0.30)
    h_on = 0.050 * leg_l
    h_off = 0.078 * leg_l
    v_on = 0.42 * leg_l
    v_off = 0.65 * leg_l
    v_slide_split = 1.05 * leg_l

    for si, sp in enumerate(model.sole_points):
        R_b = warm_world[:, sp.bone_idx, :3, :3]
        p_b = warm_world[:, sp.bone_idx, :3, 3]
        p_sole = p_b + np.einsum("tij,j->ti", R_b, sp.local_offset)
        h_s = (p_sole @ model.tgt_up) - floor_z
        xy_s = p_sole @ model.tgt_horiz_proj.T  # (T, 2)
        v_xy = np.linalg.norm(np.diff(xy_s, axis=0, prepend=xy_s[0:1]), axis=-1) * fps

        # Geometry hysteresis mask
        geom_mask = np.zeros(T, dtype=bool)
        active = False
        for t in range(T):
            if not active:
                if h_s[t] <= h_on and v_xy[t] <= v_on:
                    active = True
            else:
                if h_s[t] > h_off or v_xy[t] > v_off:
                    active = False
            geom_mask[t] = active

        if has_fc and fc_informative:
            fc_ch = foot_contacts_raw[:, sp.fc_channel]
            # Trust FlowHMR timing gated by generous height clearance so airborne jumps are never pinned
            mask = ((fc_ch >= 0.50) & (h_s <= 0.11 * leg_l) & (v_xy <= 0.90 * leg_l)) | (
                (fc_ch >= 0.30) & geom_mask
            )
        else:
            mask = geom_mask

        ivs = extract_intervals(mask, min_len=3, bridge_gap=2)
        # Split only on sustained high-speed deliberate foot slides (>= 3 consecutive frames > v_slide_split)
        split_ivs: list[tuple[int, int]] = []
        for f0, f1 in ivs:
            cur_start = f0
            fast_run = 0
            for f in range(f0, f1 + 1):
                if v_xy[f] > v_slide_split:
                    fast_run += 1
                else:
                    if fast_run >= 3:
                        if f - fast_run - cur_start >= 3:
                            split_ivs.append((cur_start, f - fast_run - 1))
                        cur_start = f
                    fast_run = 0
            if f1 - cur_start + 1 >= 3:
                split_ivs.append((cur_start, f1))

        if not split_ivs:
            continue

        ramp = 2 if T < 60 else 3
        for f0, f1 in split_ivs:
            w_full = build_window_weights(T, [(f0, f1)], ramp=ramp)
            w_seg = w_full[f0 : f1 + 1].copy()
            alpha_sole[f0 : f1 + 1, si] = np.maximum(alpha_sole[f0 : f1 + 1, si], w_seg)
            seg_idx = len(segments)
            segments.append(_FootholdSegment(seg_idx=seg_idx, sole_idx=si, f0=f0, f1=f1, weights=w_seg, global_id=seg_idx))
            # Weighted mean horizontal anchor
            w_sum = max(float(np.sum(w_seg)), 1e-8)
            anchors_list.append(np.sum(w_seg[:, None] * xy_s[f0 : f1 + 1], axis=0) / w_sum)

    init_anchors = np.stack(anchors_list, axis=0) if anchors_list else np.zeros((0, 2), dtype=np.float64)
    return alpha_sole, segments, init_anchors


# ---------------------------------------------------------------------------
# Calibration & Target Orientation Extraction (Matching retarget.py:376)
# ---------------------------------------------------------------------------


def _compute_smplh_targets_and_warmstart(
    flowhmr_data: Mapping[str, Any],
    model: _AnatomicalRigModel,
    *,
    bone_map: Mapping[str, str] | None,
    keep_global_xy: bool,
    include_hands: bool,
    smooth_fingers: bool,
    floor_z: float,
    ground_mode: str,
    smplh_model_path: Path | None,
    rest_tails: np.ndarray | None,
) -> dict[str, Any]:
    """Compute exact calibration-relative target orientations `bar_R`, unsmoothed warm start, and finger locals."""
    poses_raw = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    if poses_raw.ndim == 2:
        poses_raw = poses_raw.reshape(len(poses_raw), -1, 3)
    if poses_raw.ndim != 3 or poses_raw.shape[2] != 3 or poses_raw.shape[1] < 22:
        raise ValueError(f"Expected FlowHMR poses shape (T, 52, 3) or (T, 22, 3), got {poses_raw.shape}")
    t_src = int(poses_raw.shape[0])
    if t_src == 0:
        raise ValueError("FlowHMR poses sequence is empty (0 frames)")
    if poses_raw.shape[1] < 52:
        padded = np.zeros((t_src, 52, 3), dtype=np.float64)
        padded[:, : poses_raw.shape[1]] = poses_raw
        poses_raw = padded
    else:
        poses_raw = poses_raw[:, :52]

    src_fps = float(
        np.asarray(flowhmr_data.get("mocap_framerate", flowhmr_data.get("fps", 30.0))).reshape(-1)[0]
    )

    # Unsmoothed calibrated warm-start from retarget_smplh_to_rig (preserves authentic sharp accelerations!)
    warm_world, warm_payload = retarget_smplh_to_rig(
        flowhmr_data,
        model.names,
        model.parents,
        model.rest,
        bone_map=bone_map,
        keep_global_xy=keep_global_xy,
        include_hands=include_hands,
        smooth_window=0,
        floor_z=floor_z,
        ground_mode=ground_mode,
        target_fps=None,
        smplh_model_path=smplh_model_path,
        rest_tails=rest_tails,
    )

    # Exact calibration-relative target orientations matching reachkit/retarget.py:376 verbatim:
    # bar_R[bi] = rs_world[:, j] @ (o_align[bi] @ rest[bi, :3, :3])
    bidx = model.bidx
    rest_arr = model.rest
    n_bones = len(model.names)
    c_smpl_to_tgt = np.column_stack([model.tgt_left, model.tgt_up, model.tgt_fwd])
    j52 = _load_smplh_rest_joints(smplh_model_path)
    j_rig = j52 @ c_smpl_to_tgt.T

    children_tgt: dict[int, list[int]] = {i: [] for i in range(n_bones)}
    for i, p in enumerate(model.parents):
        if p >= 0:
            children_tgt[p].append(i)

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
        p = model.parents[bi]
        if p >= 0:
            v = rest_arr[bi, :3, 3] - rest_arr[p, :3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                return v
        return None

    idx_to_smpl: dict[int, int] = {}
    for aj in model.active_joints:
        idx_to_smpl[aj.bone_idx] = SMPLH_ROLE_TO_IDX[aj.role]

    o_align: dict[int, np.ndarray] = {bi: np.eye(3, dtype=np.float64) for bi in idx_to_smpl}
    for role, (child_role, (ja, jb)) in _LIMB_CHILD_ROLE.items():
        bi = bidx.get(role)
        if bi is None or bi not in o_align:
            continue
        u_tgt = _tgt_bone_vec(bi, preferred_child_role=child_role)
        u_smpl = j_rig[jb] - j_rig[ja]
        if u_tgt is not None and float(np.linalg.norm(u_smpl)) > 1e-6:
            o_align[bi] = minimal_arc_rot(u_tgt, u_smpl)

    smpl_palm_normal = -model.tgt_up
    palm_aligned_forearms: list[tuple[int, int]] = []  # (bi_fa, bi_h)
    for side, sgn_l in (("Left", +1.0), ("Right", -1.0)):
        hb_role = f"{side}Hand"
        fa_role = f"{side}ForeArm"
        bi_h = bidx.get(hb_role)
        bi_fa = bidx.get(fa_role)
        if bi_h is None or bi_h not in o_align:
            continue
        u_tgt_palm, p_nrm_tgt = _detect_hand_palm_normal(rest_arr, bidx, side, sgn_l, model.tgt_fwd)
        if u_tgt_palm is not None and p_nrm_tgt is not None:
            smpl_knuck = np.mean([j_rig[j] for j in _SMPL_KNUCKLES[side]], axis=0)
            u_smpl_palm = smpl_knuck - j_rig[_SMPL_WRIST[side]]
            o_align[bi_h] = _make_triad(u_smpl_palm, smpl_palm_normal) @ _make_triad(u_tgt_palm, p_nrm_tgt).T
            # Align ForeArm using the EXACT same rest palm normal so ForeArm and Hand agree axially (0 deg conflict)!
            if bi_fa is not None and bi_fa in o_align:
                u_tgt_fa = _tgt_bone_vec(bi_fa, preferred_child_role=hb_role)
                u_smpl_fa = j_rig[_SMPL_WRIST[side]] - j_rig[18 if side == "Left" else 19]
                if u_tgt_fa is not None and float(np.linalg.norm(u_smpl_fa)) > 1e-6:
                    o_align[bi_fa] = _make_triad(u_smpl_fa, smpl_palm_normal) @ _make_triad(u_tgt_fa, p_nrm_tgt).T
                    palm_aligned_forearms.append((bi_fa, bi_h))
        else:
            if fa_role in bidx:
                u_tgt_h = _tgt_bone_vec(bi_h)
                u_smpl_h = j_rig[_SMPL_WRIST[side]] - j_rig[18 if side == "Left" else 19]
                if u_tgt_h is not None:
                    o_align[bi_h] = minimal_arc_rot(u_tgt_h, u_smpl_h)

    r_smpl_local = Rotation.from_rotvec(poses_raw.reshape(-1, 3)).as_matrix().reshape(t_src, 52, 3, 3)
    r_smpl_world = np.zeros((t_src, 52, 3, 3), dtype=np.float64)
    r_smpl_world[:, 0] = r_smpl_local[:, 0]
    for j in range(1, 52):
        r_smpl_world[:, j] = r_smpl_world[:, SMPLH_PARENTS[j]] @ r_smpl_local[:, j]
    rs_world = np.einsum("ab,tjbc,dc->tjad", c_smpl_to_tgt, r_smpl_world, c_smpl_to_tgt)

    # Target world orientations bar_R: (T, n_active, 3, 3)
    target_R = np.empty((t_src, len(model.active_joints), 3, 3), dtype=np.float64)
    for aj in model.active_joints:
        bi = aj.bone_idx
        j = idx_to_smpl[bi]
        target_R[:, aj.active_idx] = rs_world[:, j] @ (o_align[bi] @ rest_arr[bi, :3, :3])[None]

    # Build warm_local, align warm ForeArm/Hand to palm-consistent target_R (eliminating 90-deg init twist conflict!),
    # and apply hemisphere-aligned SG5 smoothing on mapped finger bones to preserve Stage-1 finger smoothness.
    warm_local = world_to_local_batch(warm_world, model.parents)
    if palm_aligned_forearms:
        for bi_fa, bi_h in palm_aligned_forearms:
            a_fa = model.bone_to_active.get(bi_fa)
            a_h = model.bone_to_active.get(bi_h)
            if a_fa is None or a_h is None:
                continue
            p_fa = model.parents[bi_fa]
            R_par_fa = warm_world[:, p_fa, :3, :3] if p_fa >= 0 else np.broadcast_to(np.eye(3, dtype=np.float64), (t_src, 3, 3))
            R_fa_new = target_R[:, a_fa]
            R_h_new = target_R[:, a_h]
            warm_local[:, bi_fa, :3, :3] = np.einsum("tji,tjk->tik", R_par_fa, R_fa_new)
            if model.parents[bi_h] == bi_fa:
                warm_local[:, bi_h, :3, :3] = np.einsum("tji,tjk->tik", R_fa_new, R_h_new)
        warm_world = local_to_world_batch(warm_local, model.parents)

    if include_hands and smooth_fingers and t_src >= 5:
        for role in SMPLH_CANONICAL_NAMES[22:]:
            bi_f = bidx.get(role)
            if bi_f is None:
                continue
            qs = Rotation.from_matrix(warm_local[:, bi_f, :3, :3]).as_quat()
            for f in range(1, t_src):
                if float(np.dot(qs[f], qs[f - 1])) < 0.0:
                    qs[f] = -qs[f]
            qs = _sg5_smooth(qs)
            qs /= np.maximum(np.linalg.norm(qs, axis=-1, keepdims=True), 1e-12)
            warm_local[:, bi_f, :3, :3] = Rotation.from_quat(qs).as_matrix()

    smpl_leg_len = _estimate_smplh_leg_len(flowhmr_data, j52)
    s_leg = model.tgt_leg_len / max(smpl_leg_len, 0.25)

    return {
        "warm_world": warm_world,
        "warm_local": warm_local,
        "warm_payload": warm_payload,
        "target_R": target_R,
        "src_fps": src_fps,
        "s_leg": s_leg,
        "smpl_leg_len": smpl_leg_len,
    }


# ---------------------------------------------------------------------------
# Objective, Residual, Jacobian, Hessian & ALM Assembly
# ---------------------------------------------------------------------------


@dataclass
class _ALMState:
    # Unilateral floor inequalities: (T, n_soles)
    lam_floor: np.ndarray
    rho_floor: np.ndarray
    # Box inequalities for scalar joints: (T, n_scalar, 2) -> [0]=upper (q-qmax), [1]=lower (qmin-q)
    lam_box: np.ndarray
    rho_box: np.ndarray
    # Ball joint swing-twist inequalities: (T, n_st_balls, 3) -> [0]=g_swing, [1]=tau-tmax, [2]=tmin-tau
    lam_st: np.ndarray
    rho_st: np.ndarray
    st_ball_indices: list[int]  # active_idx of ball joints with swing-twist limits
    # Dynamic hook inequalities: (T, n_hook_ineq) lazily allocated if geometry_hook emits any
    lam_hook: list[np.ndarray] | None = None
    rho_hook: list[np.ndarray] | None = None


def _init_alm_state(model: _AnatomicalRigModel, T: int, config: WholeBodyIKConfig) -> _ALMState:
    st_balls = [aj.active_idx for aj in model.active_joints if aj.kind == "ball3" and aj.has_st_limit]
    n_soles = len(model.sole_points)
    # Unit-consistent meter-to-radian scaling for floor inequality penalty (1 / leg_len^2)
    leg_inv2 = 1.0 / max(model.tgt_leg_len * model.tgt_leg_len, 0.09)
    rho_fl0 = config.rho_init * 10.0 * leg_inv2
    return _ALMState(
        lam_floor=np.zeros((T, n_soles), dtype=np.float64),
        rho_floor=np.full((T, n_soles), rho_fl0, dtype=np.float64),
        lam_box=np.zeros((T, model.n_scalar, 2), dtype=np.float64),
        rho_box=np.full((T, model.n_scalar, 2), config.rho_init, dtype=np.float64),
        lam_st=np.zeros((T, len(st_balls), 3), dtype=np.float64),
        rho_st=np.full((T, len(st_balls), 3), config.rho_init, dtype=np.float64),
        st_ball_indices=st_balls,
    )


def _orient_weight_for_role(role: str, config: WholeBodyIKConfig) -> float:
    if role == "Hips":
        return config.w_orient_hips
    if role in ("Spine", "Spine1"):
        return config.w_orient_spine
    if role == "Spine2":
        return config.w_orient_chest
    if role == "Neck":
        return config.w_orient_neck
    if role == "Head":
        return config.w_orient_head
    if role in ("LeftShoulder", "RightShoulder"):
        return config.w_orient_clavicle
    if role in ("LeftArm", "RightArm"):
        return config.w_orient_arm
    if role in ("LeftForeArm", "RightForeArm"):
        return config.w_orient_forearm
    if role in ("LeftHand", "RightHand"):
        return config.w_orient_hand
    if role in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"):
        return config.w_orient_leg
    if role in ("LeftFoot", "RightFoot"):
        return config.w_orient_foot_swing
    if role in ("LeftToeBase", "RightToeBase"):
        return config.w_orient_toe
    return 1.5


def _eval_and_assemble(
    model: _AnatomicalRigModel,
    state: _TrajectoryState,
    anchors: np.ndarray,
    state0: _TrajectoryState,
    target_R: np.ndarray,
    ref_root_pos: np.ndarray,
    ref_com_rel_xy: np.ndarray | None,
    alpha_sole: np.ndarray,
    segments: list[_FootholdSegment],
    alm: _ALMState,
    config: WholeBodyIKConfig,
    fps: float,
    floor_z: float,
    gaze_target: np.ndarray | None,
    geometry_hook: Any | None,
    *,
    frame_offset: int = 0,
    warm_local_full: np.ndarray | None = None,
    pinned_seg_anchors: Mapping[int, np.ndarray] | None = None,
    need_hessian: bool = True,
) -> dict[str, Any]:
    """Evaluate full coupled objective + exact analytic gradients/Gauss-Newton Hessian."""
    T = len(state.root_pos)
    nv = model.nv
    n_seg = len(segments)
    n_c = 2 * n_seg
    # FPS-consistent dt scaling anchored at 30 fps (dt_scale = dt / dt_30 = 30 / fps)
    dt_scale = float(np.clip(30.0 / max(fps, 1.0), 0.4, 2.5))
    vel_dt_inv = 1.0 / dt_scale
    acc_dt_inv2 = 1.0 / (dt_scale * dt_scale)
    leg_inv = 1.0 / max(model.tgt_leg_len, 0.30)

    pos, rot, S_w = _compute_fk_batch(
        model, state, warm_local=warm_local_full if geometry_hook is not None else None
    )

    cost = 0.0
    if need_hessian:
        H_diag = np.zeros((T, nv, nv), dtype=np.float64)
        H_off1 = np.zeros((max(0, T - 1), nv, nv), dtype=np.float64)
        H_off2 = np.zeros((max(0, T - 2), nv, nv), dtype=np.float64)
        g_Q = np.zeros((T, nv), dtype=np.float64)
        U = np.zeros((T * nv, n_c), dtype=np.float64) if n_c > 0 else None
        D_diag = np.zeros(n_c, dtype=np.float64) if n_c > 0 else None
        g_C = np.zeros(n_c, dtype=np.float64) if n_c > 0 else None
    else:
        H_diag = H_off1 = H_off2 = g_Q = U = D_diag = g_C = None

    # Precompute foot stance scalar [0, 1] per side for adaptive foot orientation weighting
    foot_stance_side: dict[str, np.ndarray] = {}
    for s_code in ("L", "R"):
        idxs = [i for i, sp in enumerate(model.sole_points) if sp.side == s_code]
        if idxs and config.enable_contacts:
            foot_stance_side[s_code] = np.max(alpha_sole[:, idxs], axis=1)
        else:
            foot_stance_side[s_code] = np.zeros(T, dtype=np.float64)

    # ------------------------------------------------------------------
    # (a) Calibration-relative SO(3) link orientation residuals (fully batched!)
    # ------------------------------------------------------------------
    use_gaze = gaze_target is not None and model.head_bone_idx is not None
    J_dense_rows: list[np.ndarray] = []
    r_dense_rows: list[np.ndarray] = []

    orient_joints: list[tuple[_ActiveJointSpec, np.ndarray]] = []
    for aj in model.active_joints:
        if use_gaze and aj.role == "Head":
            continue
        w_base = _orient_weight_for_role(aj.role, config)
        if w_base <= 0.0:
            continue
        if aj.role == "LeftFoot":
            w_t = (1.0 - foot_stance_side["L"]) * config.w_orient_foot_swing + foot_stance_side["L"] * config.w_orient_foot_stance
        elif aj.role == "RightFoot":
            w_t = (1.0 - foot_stance_side["R"]) * config.w_orient_foot_swing + foot_stance_side["R"] * config.w_orient_foot_stance
        else:
            w_t = np.full(T, w_base, dtype=np.float64)
        orient_joints.append((aj, w_t))

    if orient_joints:
        n_or = len(orient_joints)
        b_idx_or = [aj.bone_idx for aj, _ in orient_joints]
        a_idx_or = [aj.active_idx for aj, _ in orient_joints]
        R_cur_all = rot[:, b_idx_or]  # (T, n_or, 3, 3)
        R_tgt_all = target_R[:, a_idx_or]  # (T, n_or, 3, 3)
        R_err_all = np.matmul(R_cur_all, R_tgt_all.transpose(0, 1, 3, 2))
        phi_all = so3_log(R_err_all)  # (T, n_or, 3)
        w_all = np.stack([wt for _, wt in orient_joints], axis=1)  # (T, n_or)

        # Build per-joint 3x3 world weight matrices W_or (T, n_or, 3, 3):
        # Isotropic w_t * I for most links; anisotropic for ForeArm (full w_shaft perpendicular to
        # forearm axis, softer w_roll around forearm shaft u_tgt so Hand cleanly drives pronation!).
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]
        W_or_all = w_all[:, :, None, None] * eye3  # (T, n_or, 3, 3)
        for oi, (aj, _) in enumerate(orient_joints):
            if aj.role in ("LeftForeArm", "RightForeArm") and config.w_orient_forearm_roll < config.w_orient_forearm:
                # Constant target forearm shaft axis in world space (exact zero derivative w.r.t. q!)
                u_fa_loc = aj.A[:, 1]
                u_tgt_w = np.einsum("tij,j->ti", R_tgt_all[:, oi], u_fa_loc)  # (T, 3)
                dw_roll = config.w_orient_forearm_roll - config.w_orient_forearm
                W_or_all[:, oi] = W_or_all[:, oi] + dw_roll * np.einsum("ti,tj->tij", u_tgt_w, u_tgt_w)

        r_or_all = np.einsum("toij,toj->toi", W_or_all, phi_all)  # (T, n_or, 3)
        cost += 0.5 * float(np.sum(r_or_all * r_or_all))

        if need_hessian:
            J_linv_all = np.matmul(W_or_all, so3_ljacinv(phi_all))  # (T, n_or, 3, 3)
            J_or = np.zeros((T, n_or * 3, nv), dtype=np.float64)
            for oi, (aj, _) in enumerate(orient_joints):
                W_jl = J_linv_all[:, oi]  # (T, 3, 3)
                r0_row = oi * 3
                for anc_idx in model.bone_ancestors[aj.bone_idx]:
                    anc = model.active_joints[anc_idx]
                    if anc.kind == "root6":
                        J_or[:, r0_row : r0_row + 3, anc.q_start + 3 : anc.q_start + 6] = np.matmul(
                            W_jl, S_w[:, anc_idx, :, :3]
                        )
                    else:
                        J_or[:, r0_row : r0_row + 3, anc.q_start : anc.q_end] = np.matmul(
                            W_jl, S_w[:, anc_idx, :, : anc.dof]
                        )
            J_dense_rows.append(J_or)
            r_dense_rows.append(r_or_all.reshape(T, n_or * 3))

    # ------------------------------------------------------------------
    # (b) Active 3D Gaze Target (LookAtTask + 1D Horizon Roll) + Neck-Head Coupling
    # ------------------------------------------------------------------
    if use_gaze:
        gt = np.asarray(gaze_target, dtype=np.float64)
        if gt.ndim == 1:
            gt = np.broadcast_to(gt[None, :], (T, 3))
        bi_h = model.head_bone_idx
        R_h = rot[:, bi_h]
        p_h = pos[:, bi_h]
        v_w = gt - p_h  # (T, 3)
        r_body = np.einsum("tji,tj->ti", R_h, v_w)  # R_h^T (p* - p)
        n_r = np.maximum(np.linalg.norm(r_body, axis=-1), 1e-4)
        d_hat = r_body / n_r[:, None]
        a_g = model.head_gaze_loc[None, :]
        r_gaze = config.w_gaze * (a_g - d_hat)
        cost += 0.5 * float(np.sum(r_gaze * r_gaze))

        # 1D horizon roll stabilizer matching source head roll (or level horizon)
        head_act = model.head_active_idx
        a_left = model.head_left_loc
        cur_left_w = np.einsum("tij,j->ti", R_h, a_left)
        if head_act is not None:
            tgt_left_w = np.einsum("tij,j->ti", target_R[:, head_act], a_left)
            s_roll_tgt = tgt_left_w @ model.tgt_up
        else:
            s_roll_tgt = np.zeros(T, dtype=np.float64)
        r_hor = config.w_horizon * ((cur_left_w @ model.tgt_up) - s_roll_tgt)
        cost += 0.5 * float(np.sum(r_hor * r_hor))

        if need_hessian:
            Jp_h = _point_jacobian_batch(model, pos, S_w, bi_h, p_h)
            Jw_h = _omega_jacobian_batch(model, S_w, bi_h)
            # Body-frame linear & angular Jacobians
            Rt_Jp = np.einsum("tji,tjk->tik", R_h, Jp_h)
            Rt_Jw = np.einsum("tji,tjk->tik", R_h, Jw_h)
            # dr_body = -R^T Jp dq + [r_body]_x R^T Jw dq
            # d(a - d_hat) = -(1/n)(I - d d^T) dr_body = (1/n)(I - d d^T)(R^T Jp - [r_body]_x R^T Jw)
            proj = np.eye(3, dtype=np.float64)[None, :, :] - np.einsum("ti,tj->tij", d_hat, d_hat)
            r_cross_Jw = np.matmul(skew(r_body), Rt_Jw)
            J_gaze = (config.w_gaze / n_r)[:, None, None] * np.matmul(proj, Rt_Jp - r_cross_Jw)
            J_dense_rows.append(J_gaze)
            r_dense_rows.append(r_gaze)

            # Horizon roll Jacobian: w_h * ((R_h a_left) x tgt_up)^T Jw_h
            u_cross = np.cross(cur_left_w, model.tgt_up[None, :])  # (T, 3)
            J_hor = config.w_horizon * np.einsum("ti,tik->tk", u_cross, Jw_h)  # (T, nv)
            J_dense_rows.append(J_hor[:, None, :])
            r_dense_rows.append(r_hor[:, None])

    # Inter-vertebral Neck-Head curvature coupling
    if (
        config.enable_neck_head_coupling
        and config.w_neck_head > 0.0
        and model.neck_active_idx is not None
        and model.head_active_idx is not None
    ):
        aj_n = model.active_joints[model.neck_active_idx]
        aj_h = model.active_joints[model.head_active_idx]
        phi_n = so3_log(state.ball_R[:, aj_n.ball_slot])
        phi_h = so3_log(state.ball_R[:, aj_h.ball_slot])
        r_nh = config.w_neck_head * (phi_n - config.gamma_neck_head * phi_h)
        cost += 0.5 * float(np.sum(r_nh * r_nh))
        if need_hessian:
            Jn = config.w_neck_head * so3_rjacinv(phi_n)  # (T, 3, 3)
            Jh = (-config.w_neck_head * config.gamma_neck_head) * so3_rjacinv(phi_h)  # (T, 3, 3)
            sn0, sn1 = aj_n.q_start, aj_n.q_end
            sh0, sh1 = aj_h.q_start, aj_h.q_end
            H_diag[:, sn0:sn1, sn0:sn1] += np.matmul(Jn.transpose(0, 2, 1), Jn)
            H_diag[:, sh0:sh1, sh0:sh1] += np.matmul(Jh.transpose(0, 2, 1), Jh)
            JnT_Jh = np.matmul(Jn.transpose(0, 2, 1), Jh)
            H_diag[:, sn0:sn1, sh0:sh1] += JnT_Jh
            H_diag[:, sh0:sh1, sn0:sn1] += JnT_Jh.transpose(0, 2, 1)
            g_Q[:, sn0:sn1] += np.einsum("tji,tj->ti", Jn, r_nh)
            g_Q[:, sh0:sh1] += np.einsum("tji,tj->ti", Jh, r_nh)

    # ------------------------------------------------------------------
    # (c) Singularity-Free Scapulohumeral Clavicle Coupling
    # ------------------------------------------------------------------
    if config.enable_clavicle_coupling and config.w_clavicle > 0.0 and model.clavicle_pairs:
        s0 = -math.cos(math.radians(config.clavicle_setting_deg))
        elev_max = math.radians(config.clavicle_elev_max_deg)
        prot_max = math.radians(config.clavicle_prot_max_deg)
        w_cl = config.w_clavicle
        inv_1ms0 = 1.0 / (1.0 - s0)

        for cp in model.clavicle_pairs:
            aj_c = model.active_joints[cp.clav_active_idx]
            aj_a = model.active_joints[cp.arm_active_idx]
            u_cw = np.einsum("tij,j->ti", rot[:, cp.chest_bone_idx], cp.chest_up_loc)
            f_cw = np.einsum("tij,j->ti", rot[:, cp.chest_bone_idx], cp.chest_fwd_loc)
            u_aw = np.einsum("tij,j->ti", rot[:, cp.arm_bone_idx], cp.arm_shaft_loc)

            s_elev = np.sum(u_cw * u_aw, axis=-1)
            s_fwd = np.sum(f_cw * u_aw, axis=-1)

            x_raw = (s_elev - s0) * inv_1ms0
            x_s = np.clip(x_raw, 0.0, 1.0)
            th_elev_des = elev_max * (x_s * x_s * (3.0 - 2.0 * x_s))
            tanh_f = np.tanh(1.5 * s_fwd)
            th_prot_des = prot_max * tanh_f

            th_elev = state.scalar_q[:, aj_c.scalar_start]
            th_prot = state.scalar_q[:, aj_c.scalar_start + 1]
            r_cl = np.stack([w_cl * (th_elev - th_elev_des), w_cl * (th_prot - th_prot_des)], axis=-1)  # (T, 2)
            cost += 0.5 * float(np.sum(r_cl * r_cl))

            if need_hessian:
                d_elev_ds = np.where((x_raw > 0.0) & (x_raw < 1.0), 6.0 * elev_max * x_s * (1.0 - x_s) * inv_1ms0, 0.0)
                d_prot_ds = 1.5 * prot_max * (1.0 - tanh_f * tanh_f)

                ax_e = np.cross(u_aw, u_cw)  # (T, 3)
                ax_f = np.cross(u_aw, f_cw)  # (T, 3)

                S_c = S_w[:, cp.clav_active_idx, :, :2]  # (T, 3, 2)
                S_a = S_w[:, cp.arm_active_idx, :, :3]  # (T, 3, 3)

                # Local 2x5 Jacobian on [clav(2), arm(3)]
                J_loc = np.zeros((T, 2, 5), dtype=np.float64)
                J_loc[:, 0, 0] = w_cl
                J_loc[:, 1, 1] = w_cl
                J_loc[:, 0, 0:2] -= (w_cl * d_elev_ds)[:, None] * np.einsum("ti,tik->tk", ax_e, S_c)
                J_loc[:, 0, 2:5] -= (w_cl * d_elev_ds)[:, None] * np.einsum("ti,tik->tk", ax_e, S_a)
                J_loc[:, 1, 0:2] -= (w_cl * d_prot_ds)[:, None] * np.einsum("ti,tik->tk", ax_f, S_c)
                J_loc[:, 1, 2:5] -= (w_cl * d_prot_ds)[:, None] * np.einsum("ti,tik->tk", ax_f, S_a)

                # Scatter 5x5 block into H_diag and 5-vec into g_Q
                H5 = np.matmul(J_loc.transpose(0, 2, 1), J_loc)  # (T, 5, 5)
                g5 = np.einsum("tmi,tm->ti", J_loc, r_cl)  # (T, 5)
                sc0, sc1 = aj_c.q_start, aj_c.q_end
                sa0, sa1 = aj_a.q_start, aj_a.q_end
                H_diag[:, sc0:sc1, sc0:sc1] += H5[:, 0:2, 0:2]
                H_diag[:, sa0:sa1, sa0:sa1] += H5[:, 2:5, 2:5]
                H_diag[:, sc0:sc1, sa0:sa1] += H5[:, 0:2, 2:5]
                H_diag[:, sa0:sa1, sc0:sc1] += H5[:, 2:5, 0:2]
                g_Q[:, sc0:sc1] += g5[:, 0:2]
                g_Q[:, sa0:sa1] += g5[:, 2:5]

    # ------------------------------------------------------------------
    # (d) Dual Sole Contacts, Floating Footholds, Floor ALM, Flat-Foot Roll, Root, Knee, CoM
    # ------------------------------------------------------------------
    n_soles = len(model.sole_points)
    sole_pos = np.empty((T, n_soles, 3), dtype=np.float64)
    sole_Jp: list[np.ndarray] = []
    for si, sp in enumerate(model.sole_points):
        p_s = pos[:, sp.bone_idx] + np.einsum("tij,j->ti", rot[:, sp.bone_idx], sp.local_offset)
        sole_pos[:, si] = p_s
        if need_hessian:
            sole_Jp.append(_point_jacobian_batch(model, pos, S_w, sp.bone_idx, p_s))

    # Ground height lock on contact frames
    w_gnd_eff = config.w_ground * leg_inv
    if config.enable_contacts and w_gnd_eff > 0.0 and n_soles > 0:
        for si in range(n_soles):
            a_t = alpha_sole[:, si]
            active_m = a_t > 1e-6
            if not np.any(active_m):
                continue
            w_t = w_gnd_eff * np.sqrt(a_t)
            r_g = w_t * ((sole_pos[:, si] @ model.tgt_up) - floor_z)
            cost += 0.5 * float(np.sum(r_g[active_m] ** 2))
            if need_hessian:
                J_z = np.einsum("i,tik->tk", model.tgt_up, sole_Jp[si]) * w_t[:, None]  # (T, nv)
                J_dense_rows.append(J_z[:, None, :])
                r_dense_rows.append(r_g[:, None])

    # Floating foothold sticking via exact Schur-complement variables c_seg in R^2
    w_stk_eff = config.w_stick * leg_inv
    if config.enable_contacts and w_stk_eff > 0.0 and n_seg > 0:
        P_h = model.tgt_horiz_proj  # (2, 3)
        J_stk_full = np.zeros((T, 2 * n_soles, nv), dtype=np.float64) if need_hessian else None
        r_stk_full = np.zeros((T, 2 * n_soles), dtype=np.float64) if need_hessian else None
        for seg in segments:
            si = seg.sole_idx
            f0, f1 = seg.f0, seg.f1
            sl = slice(f0, f1 + 1)
            w_t = w_stk_eff * np.sqrt(seg.weights)  # (L,)
            xy_s = sole_pos[sl, si] @ P_h.T  # (L, 2)
            c_a = anchors[seg.seg_idx]  # (2,)
            r_st = w_t[:, None] * (xy_s - c_a[None, :])  # (L, 2)
            cost += 0.5 * float(np.sum(r_st * r_st))

            if need_hessian:
                J_xy = np.einsum("ab,tbk->tak", P_h, sole_Jp[si][sl]) * w_t[:, None, None]  # (L, 2, nv)
                J_stk_full[sl, 2 * si : 2 * si + 2, :] = J_xy
                r_stk_full[sl, 2 * si : 2 * si + 2] = r_st

                c0 = 2 * seg.seg_idx
                w2_sum = float(np.sum(w_t * w_t))
                D_diag[c0] += w2_sum
                D_diag[c0 + 1] += w2_sum
                g_C[c0 : c0 + 2] -= np.sum(w_t[:, None] * r_st, axis=0)
                U_blk = (-w_t[:, None, None] * J_xy).transpose(0, 2, 1).reshape(-1, 2)
                U[f0 * nv : (f1 + 1) * nv, c0 : c0 + 2] += U_blk
        if need_hessian:
            J_dense_rows.append(J_stk_full)
            r_dense_rows.append(r_stk_full)

        # Pin overlap-spanning stance anchors to previous window's solved foothold (prevents window-seam skate!)
        if pinned_seg_anchors:
            w_pin = 250.0 * leg_inv
            w_pin2 = w_pin * w_pin
            for seg_i, c_pin in pinned_seg_anchors.items():
                r_pin = w_pin * (anchors[seg_i] - c_pin)
                cost += 0.5 * float(np.dot(r_pin, r_pin))
                if need_hessian:
                    c0 = 2 * seg_i
                    D_diag[c0] += w_pin2
                    D_diag[c0 + 1] += w_pin2
                    g_C[c0 : c0 + 2] += w_pin * r_pin

    # Unilateral floor non-penetration via PHR-ALM on ALL frames (including swing!)
    g_floor_all = np.zeros((T, n_soles), dtype=np.float64)
    if config.enable_floor_alm and n_soles > 0:
        J_fl_full = np.zeros((T, n_soles, nv), dtype=np.float64) if need_hessian else None
        r_fl_full = np.zeros((T, n_soles), dtype=np.float64) if need_hessian else None
        any_fl = False
        for si in range(n_soles):
            g_f = floor_z - (sole_pos[:, si] @ model.tgt_up)  # <= 0 means above floor
            g_floor_all[:, si] = g_f
            lam = alm.lam_floor[:, si]
            rho = alm.rho_floor[:, si]
            u = lam + rho * g_f
            act = u > 0.0
            if np.any(act):
                any_fl = True
                r_alm = u[act] / np.sqrt(rho[act])
                cost += 0.5 * float(np.sum(r_alm * r_alm))
                if need_hessian:
                    idx_a = np.nonzero(act)[0]
                    J_g = -np.einsum("i,tik->tk", model.tgt_up, sole_Jp[si][idx_a])
                    J_fl_full[idx_a, si, :] = np.sqrt(rho[idx_a])[:, None] * J_g
                    r_fl_full[idx_a, si] = r_alm
        if need_hessian and any_fl:
            J_dense_rows.append(J_fl_full)
            r_dense_rows.append(r_fl_full)

    # Flat-foot roll leveling when both heel and toe are planted
    if config.enable_contacts and config.w_foot_roll > 0.0 and model.foot_roll_specs:
        for bi_f, h_si, t_si, fl_loc in model.foot_roll_specs:
            flat_w = alpha_sole[:, h_si] * alpha_sole[:, t_si]
            act = flat_w > 0.25
            if not np.any(act):
                continue
            w_t = config.w_foot_roll * np.sqrt(flat_w)
            fl_w = np.einsum("tij,j->ti", rot[:, bi_f], fl_loc)
            r_fr = w_t * (fl_w @ model.tgt_up)
            cost += 0.5 * float(np.sum(r_fr[act] ** 2))
            if need_hessian:
                idx_a = np.nonzero(act)[0]
                Jw_f = _omega_jacobian_batch(model, S_w, bi_f)[idx_a]
                u_cr = np.cross(fl_w[idx_a], model.tgt_up[None, :])
                J_fr = w_t[idx_a, None] * np.einsum("ti,tik->tk", u_cr, Jw_f)
                H_diag[idx_a] += np.einsum("ti,tj->tij", J_fr, J_fr)
                g_Q[idx_a] += J_fr * r_fr[idx_a, None]

    # Leg-scaled root displacement tracking + soft vertical height + ultra-weak XY drift anchor
    hips_q0 = model.active_joints[model.hips_active_idx].q_start
    p0 = state.root_pos
    w_disp = config.w_root_disp * leg_inv
    if T >= 2 and w_disp > 0.0:
        dp_cur = p0[1:] - p0[:-1]
        dp_ref = ref_root_pos[1:] - ref_root_pos[:-1]
        r_rd = w_disp * (dp_cur - dp_ref)  # (T-1, 3)
        cost += 0.5 * float(np.sum(r_rd * r_rd))
        if need_hessian:
            w2 = w_disp * w_disp
            idx3 = np.arange(hips_q0, hips_q0 + 3)
            H_diag[:-1, idx3, idx3] += w2
            H_diag[1:, idx3, idx3] += w2
            H_off1[:, idx3, idx3] -= w2
            g_Q[:-1, hips_q0 : hips_q0 + 3] -= w_disp * r_rd
            g_Q[1:, hips_q0 : hips_q0 + 3] += w_disp * r_rd

    # Soft vertical root height & ultra-weak horizontal anchor
    w_rz = config.w_root_z * leg_inv
    if w_rz > 0.0:
        r_rz = w_rz * ((p0 - ref_root_pos) @ model.tgt_up)  # (T,)
        cost += 0.5 * float(np.sum(r_rz * r_rz))
        if need_hessian:
            uu = (w_rz * w_rz) * np.outer(model.tgt_up, model.tgt_up)
            H_diag[:, hips_q0 : hips_q0 + 3, hips_q0 : hips_q0 + 3] += uu[None, :, :]
            g_Q[:, hips_q0 : hips_q0 + 3] += (w_rz * r_rz)[:, None] * model.tgt_up[None, :]

    w_rxy = config.w_root_xy_anchor * leg_inv
    if w_rxy > 0.0:
        P_h = model.tgt_horiz_proj  # (2, 3)
        r_rxy = w_rxy * ((p0 - ref_root_pos) @ P_h.T)  # (T, 2)
        cost += 0.5 * float(np.sum(r_rxy * r_rxy))
        if need_hessian:
            pp = (w_rxy * w_rxy) * (P_h.T @ P_h)
            H_diag[:, hips_q0 : hips_q0 + 3, hips_q0 : hips_q0 + 3] += pp[None, :, :]
            g_Q[:, hips_q0 : hips_q0 + 3] += (w_rxy * r_rxy) @ P_h

    # Anthropometric CoM weight-shift regularization during stance
    if config.enable_com_shift and config.enable_contacts and config.w_com > 0.0 and ref_com_rel_xy is not None and n_soles > 0:
        w_sup = np.sum(alpha_sole, axis=1)  # (T,)
        act_com = w_sup > 0.5
        if np.any(act_com):
            idx_c = np.nonzero(act_com)[0]
            P_h = model.tgt_horiz_proj
            # Live CoM
            com_w = np.zeros((len(idx_c), 3), dtype=np.float64)
            for bi_c, off_c, m_c in model.com_segments:
                com_w += m_c * (pos[idx_c, bi_c] + np.einsum("tij,j->ti", rot[idx_c, bi_c], off_c))
            # Support centroid
            a_norm = alpha_sole[idx_c] / w_sup[idx_c, None]  # (Tc, n_soles)
            sup_w = np.einsum("ts,tsi->ti", a_norm, sole_pos[idx_c])
            rel_xy = (com_w - sup_w) @ P_h.T
            w_c_eff = config.w_com * leg_inv * np.minimum(1.0, w_sup[idx_c])
            r_com = w_c_eff[:, None] * (rel_xy - ref_com_rel_xy[idx_c])
            cost += 0.5 * float(np.sum(r_com * r_com))
            if need_hessian:
                J_com = np.zeros((len(idx_c), 3, nv), dtype=np.float64)
                pos_c = pos[idx_c]
                rot_c = rot[idx_c]
                Sw_c = S_w[idx_c]
                for bi_c, off_c, m_c in model.com_segments:
                    p_seg = pos_c[:, bi_c] + np.einsum("tij,j->ti", rot_c[:, bi_c], off_c)
                    J_com += m_c * _point_jacobian_batch(model, pos_c, Sw_c, bi_c, p_seg)
                for si in range(n_soles):
                    J_com -= a_norm[:, si, None, None] * sole_Jp[si][idx_c]
                J_cxy = np.einsum("ab,tbk->tak", P_h, J_com) * w_c_eff[:, None, None]
                H_diag[idx_c] += np.matmul(J_cxy.transpose(0, 2, 1), J_cxy)
                g_Q[idx_c] += np.einsum("tmi,tm->ti", J_cxy, r_com)

    # Anti-knee-pop singularity cushion: w_ks * max(0, theta_soft - (pre_bend + theta_knee))
    if config.enable_knee_cushion and config.w_knee_soft > 0.0:
        th_soft = math.radians(config.knee_soft_deg)
        w_ks = config.w_knee_soft
        for role in ("LeftLeg", "RightLeg"):
            a_idx = model.role_to_active.get(role)
            if a_idx is None:
                continue
            aj = model.active_joints[a_idx]
            th_true = aj.pre_bend + state.scalar_q[:, aj.scalar_start]
            diff = th_soft - th_true
            act = diff > 0.0
            if np.any(act):
                r_ks = w_ks * diff[act]
                cost += 0.5 * float(np.sum(r_ks * r_ks))
                if need_hessian:
                    idx_a = np.nonzero(act)[0]
                    q_col = aj.q_start
                    H_diag[idx_a, q_col, q_col] += w_ks * w_ks
                    g_Q[idx_a, q_col] -= w_ks * r_ks

    # Anisotropic Posture Regularization (fully batched across all ball joints!)
    post_balls = [aj for aj in model.active_joints if aj.kind == "ball3" and np.any(aj.posture_sigma > 0.0)]
    if post_balls:
        slots_pb = [aj.ball_slot for aj in post_balls]
        sig_pb = np.stack([aj.posture_sigma for aj in post_balls], axis=0)  # (nb, 3)
        phi_pb = so3_log(state.ball_R[:, slots_pb])  # (T, nb, 3)
        r_pb = phi_pb * sig_pb[None, :, :]
        cost += 0.5 * float(np.sum(r_pb * r_pb))
        if need_hessian:
            J_pb = sig_pb[None, :, :, None] * so3_rjacinv(phi_pb)  # (T, nb, 3, 3)
            H_pb = np.matmul(J_pb.transpose(0, 1, 3, 2), J_pb)  # (T, nb, 3, 3)
            g_pb = np.einsum("tbji,tbj->tbi", J_pb, r_pb)  # (T, nb, 3)
            for bi_p, aj in enumerate(post_balls):
                q0, q1 = aj.q_start, aj.q_end
                H_diag[:, q0:q1, q0:q1] += H_pb[:, bi_p]
                g_Q[:, q0:q1] += g_pb[:, bi_p]
    for aj in model.active_joints:
        if aj.kind in ("root6", "ball3") or not np.any(aj.posture_sigma > 0.0):
            continue
        sig = aj.posture_sigma
        q_s = state.scalar_q[:, aj.scalar_start : aj.scalar_start + aj.dof]
        if len(aj.posture_center) == aj.dof:
            q_s = q_s - aj.posture_center[None, :]
        r_p = q_s * sig[None, :]
        cost += 0.5 * float(np.sum(r_p * r_p))
        if need_hessian:
            for k in range(aj.dof):
                qk = aj.q_start + k
                H_diag[:, qk, qk] += sig[k] * sig[k]
                g_Q[:, qk] += sig[k] * r_p[:, k]

    # ------------------------------------------------------------------
    # (e) Exact Anatomical Joint Limits via PHR-ALM (batched Swing-Twist!)
    # ------------------------------------------------------------------
    g_box_all = np.full((T, model.n_scalar, 2), -1.0, dtype=np.float64)
    g_st_all = np.full((T, len(alm.st_ball_indices), 3), -1.0, dtype=np.float64)

    if config.enable_joint_limits:
        # 1/2-DoF scalar box constraints
        for aj in model.active_joints:
            if aj.kind not in ("hinge1", "euler2") or not aj.box_min:
                continue
            for k in range(aj.dof):
                s_col = aj.scalar_start + k
                q_col = aj.q_start + k
                qv = state.scalar_q[:, s_col]
                g_hi = qv - aj.box_max[k]
                g_lo = aj.box_min[k] - qv
                g_box_all[:, s_col, 0] = g_hi
                g_box_all[:, s_col, 1] = g_lo

                for side_i, (gv, sgn_g) in enumerate(((g_hi, +1.0), (g_lo, -1.0))):
                    u = alm.lam_box[:, s_col, side_i] + alm.rho_box[:, s_col, side_i] * gv
                    act = u > 0.0
                    if np.any(act):
                        idx_a = np.nonzero(act)[0]
                        rho_a = alm.rho_box[idx_a, s_col, side_i]
                        r_a = u[idx_a] / np.sqrt(rho_a)
                        cost += 0.5 * float(np.sum(r_a * r_a))
                        if need_hessian:
                            H_diag[idx_a, q_col, q_col] += rho_a
                            g_Q[idx_a, q_col] += (sgn_g * np.sqrt(rho_a)) * r_a

        # 3-DoF Swing-Twist elliptical cone + twist bounds (ONE batched call!)
        if alm.st_ball_indices:
            st_specs = [model.active_joints[a_idx] for a_idx in alm.st_ball_indices]
            st_slots = [aj.ball_slot for aj in st_specs]
            tau_all, sy_all, sz_all, J_st_all = swing_twist_and_jac(
                state.ball_R[:, st_slots], need_jac=need_hessian
            )
            a_p_arr = np.array([aj.a_pos for aj in st_specs])[None, :]
            a_n_arr = np.array([aj.a_neg for aj in st_specs])[None, :]
            b_p_arr = np.array([aj.b_pos for aj in st_specs])[None, :]
            b_n_arr = np.array([aj.b_neg for aj in st_specs])[None, :]
            t_max_arr = np.array([aj.tau_max for aj in st_specs])[None, :]
            t_min_arr = np.array([aj.tau_min for aj in st_specs])[None, :]

            g_sw_all, dg_sy_all, dg_sz_all = elliptical_cone_and_grad(
                sy_all, sz_all, a_p_arr, a_n_arr, b_p_arr, b_n_arr
            )
            g_st_all[:, :, 0] = g_sw_all
            g_st_all[:, :, 1] = tau_all - t_max_arr
            g_st_all[:, :, 2] = t_min_arr - tau_all

            u_st = alm.lam_st + alm.rho_st * g_st_all  # (T, n_st, 3)
            act_st = u_st > 0.0
            if np.any(act_st):
                r_st_act = u_st[act_st] / np.sqrt(alm.rho_st[act_st])
                cost += 0.5 * float(np.sum(r_st_act * r_st_act))
                if need_hessian:
                    for st_i, aj in enumerate(st_specs):
                        if not np.any(act_st[:, st_i]):
                            continue
                        q0, q1 = aj.q_start, aj.q_end
                        if np.any(act_st[:, st_i, 0]):
                            idx0 = np.nonzero(act_st[:, st_i, 0])[0]
                            rho0 = alm.rho_st[idx0, st_i, 0]
                            r0 = u_st[idx0, st_i, 0] / np.sqrt(rho0)
                            g_phi = (
                                dg_sy_all[idx0, st_i, None] * J_st_all[idx0, st_i, 1, :]
                                + dg_sz_all[idx0, st_i, None] * J_st_all[idx0, st_i, 2, :]
                            )
                            J_a = np.sqrt(rho0)[:, None] * g_phi
                            H_diag[idx0, q0:q1, q0:q1] += np.einsum("ti,tj->tij", J_a, J_a)
                            g_Q[idx0, q0:q1] += J_a * r0[:, None]
                        for c_i, sgn_g in ((1, +1.0), (2, -1.0)):
                            if np.any(act_st[:, st_i, c_i]):
                                idxc = np.nonzero(act_st[:, st_i, c_i])[0]
                                rhoc = alm.rho_st[idxc, st_i, c_i]
                                rc = u_st[idxc, st_i, c_i] / np.sqrt(rhoc)
                                J_a = (sgn_g * np.sqrt(rhoc))[:, None] * J_st_all[idxc, st_i, 0, :]
                                H_diag[idxc, q0:q1, q0:q1] += np.einsum("ti,tj->tij", J_a, J_a)
                                g_Q[idxc, q0:q1] += J_a * rc[:, None]

    # ------------------------------------------------------------------
    # (f) Temporal Smoothness (Lie Velocity, Covariant Geodesic Accel, XRetarget Correction Accel)
    # ------------------------------------------------------------------
    if T >= 2:
        # 1. Root position velocity, acceleration & correction acceleration (FPS-normalized via dt_scale)
        w_rv = config.w_root_vel * leg_inv * vel_dt_inv
        w_ra = config.w_root_acc * leg_inv * acc_dt_inv2
        w_rc = config.w_corr_root_pos * leg_inv * acc_dt_inv2
        idx3 = np.arange(hips_q0, hips_q0 + 3)

        if w_rv > 0.0:
            r_v = w_rv * (p0[1:] - p0[:-1])
            cost += 0.5 * float(np.sum(r_v * r_v))
            if need_hessian:
                w2 = w_rv * w_rv
                H_diag[:-1, idx3, idx3] += w2
                H_diag[1:, idx3, idx3] += w2
                H_off1[:, idx3, idx3] -= w2
                g_Q[:-1, hips_q0 : hips_q0 + 3] -= w_rv * r_v
                g_Q[1:, hips_q0 : hips_q0 + 3] += w_rv * r_v

        if T >= 3 and w_ra > 0.0:
            r_a = w_ra * (p0[2:] - 2.0 * p0[1:-1] + p0[:-2])
            cost += 0.5 * float(np.sum(r_a * r_a))
            if need_hessian:
                w2 = w_ra * w_ra
                H_diag[:-2, idx3, idx3] += w2
                H_diag[1:-1, idx3, idx3] += 4.0 * w2
                H_diag[2:, idx3, idx3] += w2
                H_off1[:-1, idx3, idx3] -= 2.0 * w2
                H_off1[1:, idx3, idx3] -= 2.0 * w2
                H_off2[:, idx3, idx3] += w2
                g_Q[:-2, hips_q0 : hips_q0 + 3] += w_ra * r_a
                g_Q[1:-1, hips_q0 : hips_q0 + 3] -= 2.0 * w_ra * r_a
                g_Q[2:, hips_q0 : hips_q0 + 3] += w_ra * r_a

        if T >= 3 and w_rc > 0.0:
            dp0 = p0 - state0.root_pos
            r_c = w_rc * (dp0[2:] - 2.0 * dp0[1:-1] + dp0[:-2])
            cost += 0.5 * float(np.sum(r_c * r_c))
            if need_hessian:
                w2 = w_rc * w_rc
                H_diag[:-2, idx3, idx3] += w2
                H_diag[1:-1, idx3, idx3] += 4.0 * w2
                H_diag[2:, idx3, idx3] += w2
                H_off1[:-1, idx3, idx3] -= 2.0 * w2
                H_off1[1:, idx3, idx3] -= 2.0 * w2
                H_off2[:, idx3, idx3] += w2
                g_Q[:-2, hips_q0 : hips_q0 + 3] += w_rc * r_c
                g_Q[1:-1, hips_q0 : hips_q0 + 3] -= 2.0 * w_rc * r_c
                g_Q[2:, hips_q0 : hips_q0 + 3] += w_rc * r_c

        # 2. All rotational joints: batch ALL SO(3) balls in ONE call for velocity, accel & correction!
        ball_specs = [aj for aj in model.active_joints if aj.kind in ("root6", "ball3")]
        if ball_specs:
            wv_b = np.array([config.w_root_vel if aj.kind == "root6" else config.w_vel for aj in ball_specs]) * vel_dt_inv
            wa_b = np.array([config.w_root_acc if aj.kind == "root6" else config.w_acc for aj in ball_specs]) * acc_dt_inv2
            wc_b = np.array([config.w_corr_root_rot if aj.kind == "root6" else config.w_corr_joint for aj in ball_specs]) * acc_dt_inv2
            slots_b = [aj.ball_slot for aj in ball_specs]
            Rt_all = state.ball_R[:, slots_b]  # (T, nb, 3, 3)

            need_xi = bool(np.any(wv_b > 0.0) or (T >= 3 and np.any(wa_b > 0.0)))
            if need_xi:
                R_rel = np.matmul(Rt_all[:-1].transpose(0, 1, 3, 2), Rt_all[1:])  # (T-1, nb, 3, 3)
                xi_all = so3_log(R_rel)  # (T-1, nb, 3)
                Jl_xi = so3_ljacinv(xi_all) if need_hessian else None
                Jr_xi = so3_rjacinv(xi_all) if need_hessian else None

                if np.any(wv_b > 0.0):
                    rv_all = wv_b[None, :, None] * xi_all
                    cost += 0.5 * float(np.sum(rv_all * rv_all))
                    if need_hessian:
                        A0_all = -wv_b[None, :, None, None] * Jl_xi
                        A1_all = wv_b[None, :, None, None] * Jr_xi
                        H00 = np.matmul(A0_all.transpose(0, 1, 3, 2), A0_all)
                        H11 = np.matmul(A1_all.transpose(0, 1, 3, 2), A1_all)
                        H01 = np.matmul(A0_all.transpose(0, 1, 3, 2), A1_all)
                        g0 = np.einsum("tbji,tbj->tbi", A0_all, rv_all)
                        g1 = np.einsum("tbji,tbj->tbi", A1_all, rv_all)
                        for bi_b, aj in enumerate(ball_specs):
                            if wv_b[bi_b] <= 0.0:
                                continue
                            q0 = aj.q_start + 3 if aj.kind == "root6" else aj.q_start
                            q1 = q0 + 3
                            H_diag[:-1, q0:q1, q0:q1] += H00[:, bi_b]
                            H_diag[1:, q0:q1, q0:q1] += H11[:, bi_b]
                            H_off1[:, q0:q1, q0:q1] += H01[:, bi_b]
                            g_Q[:-1, q0:q1] += g0[:, bi_b]
                            g_Q[1:, q0:q1] += g1[:, bi_b]

                if T >= 3 and np.any(wa_b > 0.0):
                    ra_all = wa_b[None, :, None] * (xi_all[1:] - xi_all[:-1])
                    cost += 0.5 * float(np.sum(ra_all * ra_all))
                    if need_hessian:
                        M_p = wa_b[None, :, None, None] * Jl_xi[:-1]
                        M_c = -wa_b[None, :, None, None] * (Jl_xi[1:] + Jr_xi[:-1])
                        M_n = wa_b[None, :, None, None] * Jr_xi[1:]
                        Hpp = np.matmul(M_p.transpose(0, 1, 3, 2), M_p)
                        Hcc = np.matmul(M_c.transpose(0, 1, 3, 2), M_c)
                        Hnn = np.matmul(M_n.transpose(0, 1, 3, 2), M_n)
                        Hpc = np.matmul(M_p.transpose(0, 1, 3, 2), M_c)
                        Hcn = np.matmul(M_c.transpose(0, 1, 3, 2), M_n)
                        Hpn = np.matmul(M_p.transpose(0, 1, 3, 2), M_n)
                        gp = np.einsum("tbji,tbj->tbi", M_p, ra_all)
                        gc = np.einsum("tbji,tbj->tbi", M_c, ra_all)
                        gn = np.einsum("tbji,tbj->tbi", M_n, ra_all)
                        for bi_b, aj in enumerate(ball_specs):
                            if wa_b[bi_b] <= 0.0:
                                continue
                            q0 = aj.q_start + 3 if aj.kind == "root6" else aj.q_start
                            q1 = q0 + 3
                            H_diag[:-2, q0:q1, q0:q1] += Hpp[:, bi_b]
                            H_diag[1:-1, q0:q1, q0:q1] += Hcc[:, bi_b]
                            H_diag[2:, q0:q1, q0:q1] += Hnn[:, bi_b]
                            H_off1[:-1, q0:q1, q0:q1] += Hpc[:, bi_b]
                            H_off1[1:, q0:q1, q0:q1] += Hcn[:, bi_b]
                            H_off2[:, q0:q1, q0:q1] += Hpn[:, bi_b]
                            g_Q[:-2, q0:q1] += gp[:, bi_b]
                            g_Q[1:-1, q0:q1] += gc[:, bi_b]
                            g_Q[2:, q0:q1] += gn[:, bi_b]

            if T >= 3 and np.any(wc_b > 0.0):
                R0_all = state0.ball_R[:, slots_b]
                dphi_c_all = so3_log(np.matmul(R0_all.transpose(0, 1, 3, 2), Rt_all))  # (T, nb, 3)
                rc_all = wc_b[None, :, None] * (dphi_c_all[2:] - 2.0 * dphi_c_all[1:-1] + dphi_c_all[:-2])
                cost += 0.5 * float(np.sum(rc_all * rc_all))
                if need_hessian:
                    Jrc_all = so3_rjacinv(dphi_c_all)  # (T, nb, 3, 3)
                    C_p = wc_b[None, :, None, None] * Jrc_all[:-2]
                    C_c = (-2.0 * wc_b[None, :, None, None]) * Jrc_all[1:-1]
                    C_n = wc_b[None, :, None, None] * Jrc_all[2:]
                    Hpp = np.matmul(C_p.transpose(0, 1, 3, 2), C_p)
                    Hcc = np.matmul(C_c.transpose(0, 1, 3, 2), C_c)
                    Hnn = np.matmul(C_n.transpose(0, 1, 3, 2), C_n)
                    Hpc = np.matmul(C_p.transpose(0, 1, 3, 2), C_c)
                    Hcn = np.matmul(C_c.transpose(0, 1, 3, 2), C_n)
                    Hpn = np.matmul(C_p.transpose(0, 1, 3, 2), C_n)
                    gp = np.einsum("tbji,tbj->tbi", C_p, rc_all)
                    gc = np.einsum("tbji,tbj->tbi", C_c, rc_all)
                    gn = np.einsum("tbji,tbj->tbi", C_n, rc_all)
                    for bi_b, aj in enumerate(ball_specs):
                        if wc_b[bi_b] <= 0.0:
                            continue
                        q0 = aj.q_start + 3 if aj.kind == "root6" else aj.q_start
                        q1 = q0 + 3
                        H_diag[:-2, q0:q1, q0:q1] += Hpp[:, bi_b]
                        H_diag[1:-1, q0:q1, q0:q1] += Hcc[:, bi_b]
                        H_diag[2:, q0:q1, q0:q1] += Hnn[:, bi_b]
                        H_off1[:-1, q0:q1, q0:q1] += Hpc[:, bi_b]
                        H_off1[1:, q0:q1, q0:q1] += Hcn[:, bi_b]
                        H_off2[:, q0:q1, q0:q1] += Hpn[:, bi_b]
                        g_Q[:-2, q0:q1] += gp[:, bi_b]
                        g_Q[1:-1, q0:q1] += gc[:, bi_b]
                        g_Q[2:, q0:q1] += gn[:, bi_b]

        # 3. All 1-DoF / 2-DoF scalar joints
        for aj in model.active_joints:
            if aj.kind in ("root6", "ball3"):
                continue
            wv = config.w_vel * vel_dt_inv
            wa = config.w_acc * acc_dt_inv2
            wc = config.w_corr_joint * acc_dt_inv2
            q0, q1 = aj.q_start, aj.q_end
            s0_i, s1_i = aj.scalar_start, aj.scalar_start + aj.dof
            qs = state.scalar_q[:, s0_i:s1_i]
            q0s = state0.scalar_q[:, s0_i:s1_i]
            idx_s = np.arange(q0, q1)

            if wv > 0.0:
                r_v = wv * (qs[1:] - qs[:-1])
                cost += 0.5 * float(np.sum(r_v * r_v))
                if need_hessian:
                    w2 = wv * wv
                    H_diag[:-1, idx_s, idx_s] += w2
                    H_diag[1:, idx_s, idx_s] += w2
                    H_off1[:, idx_s, idx_s] -= w2
                    g_Q[:-1, q0:q1] -= wv * r_v
                    g_Q[1:, q0:q1] += wv * r_v

            if T >= 3 and wa > 0.0:
                r_a = wa * (qs[2:] - 2.0 * qs[1:-1] + qs[:-2])
                cost += 0.5 * float(np.sum(r_a * r_a))
                if need_hessian:
                    w2 = wa * wa
                    H_diag[:-2, idx_s, idx_s] += w2
                    H_diag[1:-1, idx_s, idx_s] += 4.0 * w2
                    H_diag[2:, idx_s, idx_s] += w2
                    H_off1[:-1, idx_s, idx_s] -= 2.0 * w2
                    H_off1[1:, idx_s, idx_s] -= 2.0 * w2
                    H_off2[:, idx_s, idx_s] += w2
                    g_Q[:-2, q0:q1] += wa * r_a
                    g_Q[1:-1, q0:q1] -= 2.0 * wa * r_a
                    g_Q[2:, q0:q1] += wa * r_a

            if T >= 3 and wc > 0.0:
                dqs = qs - q0s
                r_c = wc * (dqs[2:] - 2.0 * dqs[1:-1] + dqs[:-2])
                cost += 0.5 * float(np.sum(r_c * r_c))
                if need_hessian:
                    w2 = wc * wc
                    H_diag[:-2, idx_s, idx_s] += w2
                    H_diag[1:-1, idx_s, idx_s] += 4.0 * w2
                    H_diag[2:, idx_s, idx_s] += w2
                    H_off1[:-1, idx_s, idx_s] -= 2.0 * w2
                    H_off1[1:, idx_s, idx_s] -= 2.0 * w2
                    H_off2[:, idx_s, idx_s] += w2
                    g_Q[:-2, q0:q1] += wc * r_c
                    g_Q[1:-1, q0:q1] -= 2.0 * wc * r_c
                    g_Q[2:, q0:q1] += wc * r_c

    # ------------------------------------------------------------------
    # (g) Optional Stage-3 GeometryHook Callbacks
    # ------------------------------------------------------------------
    hook_ineq_vals: list[np.ndarray] | None = None
    if geometry_hook is not None:
        fn_res = getattr(geometry_hook, "frame_residuals", None)
        fn_pen = getattr(geometry_hook, "frame_penalties", None)
        fn_ineq = getattr(geometry_hook, "frame_inequalities", None)
        if fn_res is not None or fn_pen is not None or fn_ineq is not None:
            if fn_ineq is not None:
                hook_ineq_vals = []
            for t in range(T):
                fstate = FKFrameState(
                    t=frame_offset + t,
                    pos=pos[t],
                    rot=rot[t],
                    bidx=model.bidx,
                    nv=nv,
                    _model=model,
                    _S_w=S_w[t],
                )
                if fn_res is not None:
                    res_list = fn_res(fstate)
                    if res_list:
                        for r_h, J_h in res_list:
                            r_h = np.asarray(r_h, dtype=np.float64).reshape(-1)
                            cost += 0.5 * float(np.dot(r_h, r_h))
                            if need_hessian:
                                J_h = np.asarray(J_h, dtype=np.float64).reshape(len(r_h), nv)
                                H_diag[t] += J_h.T @ J_h
                                g_Q[t] += J_h.T @ r_h
                if fn_pen is not None:
                    pen_out = fn_pen(fstate)
                    if pen_out is not None:
                        e_p, grad_p, H_p = pen_out
                        cost += float(e_p)
                        if need_hessian:
                            g_Q[t] += np.asarray(grad_p, dtype=np.float64)
                            H_diag[t] += np.asarray(H_p, dtype=np.float64)
                if fn_ineq is not None:
                    ineq_list = fn_ineq(fstate) or []
                    n_ih = len(ineq_list)
                    g_vec = np.zeros(n_ih, dtype=np.float64)
                    if n_ih > 0:
                        if need_hessian:
                            if alm.lam_hook is None:
                                alm.lam_hook = [np.zeros(0, dtype=np.float64) for _ in range(T)]
                                alm.rho_hook = [np.zeros(0, dtype=np.float64) for _ in range(T)]
                            if len(alm.lam_hook[t]) != n_ih:
                                alm.lam_hook[t] = np.zeros(n_ih, dtype=np.float64)
                                alm.rho_hook[t] = np.full(n_ih, config.rho_init, dtype=np.float64)
                            lam_t = alm.lam_hook[t]
                            rho_t = alm.rho_hook[t]
                        else:
                            if alm.lam_hook is not None and len(alm.lam_hook[t]) == n_ih:
                                lam_t = alm.lam_hook[t]
                                rho_t = alm.rho_hook[t]
                            else:
                                lam_t = np.zeros(n_ih, dtype=np.float64)
                                rho_t = np.full(n_ih, config.rho_init, dtype=np.float64)
                        for m_i, (g_v, grad_g) in enumerate(ineq_list):
                            g_vec[m_i] = float(g_v)
                            u_m = lam_t[m_i] + rho_t[m_i] * float(g_v)
                            if u_m > 0.0:
                                rho_m = rho_t[m_i]
                                r_m = u_m / math.sqrt(rho_m)
                                cost += 0.5 * r_m * r_m
                                if need_hessian:
                                    J_m = math.sqrt(rho_m) * np.asarray(grad_g, dtype=np.float64)
                                    H_diag[t] += np.outer(J_m, J_m)
                                    g_Q[t] += J_m * r_m
                    hook_ineq_vals.append(g_vec)

    # Flush all stacked dense per-frame residuals in ONE batched BLAS DGEMM!
    if need_hessian and J_dense_rows:
        J_all = np.concatenate(J_dense_rows, axis=1)  # (T, M_total, nv)
        r_all = np.concatenate(r_dense_rows, axis=1)  # (T, M_total)
        H_diag += np.matmul(J_all.transpose(0, 2, 1), J_all)
        g_Q += np.einsum("tmi,tm->ti", J_all, r_all)

    return {
        "cost": cost,
        "pos": pos,
        "rot": rot,
        "H_diag": H_diag,
        "H_off1": H_off1,
        "H_off2": H_off2,
        "g_Q": g_Q,
        "U": U,
        "D_diag": D_diag,
        "g_C": g_C,
        "g_floor": g_floor_all,
        "g_box": g_box_all,
        "g_st": g_st_all,
        "g_hook": hook_ineq_vals,
    }


def _project_state_hard(model: _AnatomicalRigModel, state: _TrajectoryState) -> _TrajectoryState:
    """Exact closed-form projection onto hinge/2-DoF boxes and Swing-Twist cones (`0.00 deg` violation)."""
    out = state.copy()
    for aj in model.active_joints:
        if aj.kind in ("hinge1", "euler2") and aj.box_min:
            for k in range(aj.dof):
                out.scalar_q[:, aj.scalar_start + k] = np.clip(
                    out.scalar_q[:, aj.scalar_start + k], aj.box_min[k], aj.box_max[k]
                )
        elif aj.kind == "ball3" and aj.has_st_limit:
            out.ball_R[:, aj.ball_slot] = project_swing_twist(
                out.ball_R[:, aj.ball_slot],
                aj.tau_min,
                aj.tau_max,
                aj.a_pos,
                aj.a_neg,
                aj.b_pos,
                aj.b_neg,
            )
    return out


def _state_to_full_world(
    model: _AnatomicalRigModel,
    state: _TrajectoryState,
    warm_local: np.ndarray,
) -> np.ndarray:
    """Rebuild `(T, J, 4, 4)` world transforms, replaying fingers & unmapped secondary bones cleanly."""
    T = len(state.root_pos)
    J = len(model.names)
    loc = warm_local.copy()
    # Ensure unmapped / finger rotations are pure float64 SO(3) (det = +1) even for float32 rigs
    loc[:, :, :3, :3] = quat_to_rotmat(rotmat_to_quat(loc[:, :, :3, :3]))
    loc[:, :, 3, :] = [0.0, 0.0, 0.0, 1.0]
    pos_b, rot_b, _ = _compute_fk_batch(model, state)

    for aj in model.active_joints:
        bi = aj.bone_idx
        p = model.parents[bi]
        if aj.kind in ("root6", "ball3"):
            R_anat = state.ball_R[:, aj.ball_slot]
        elif aj.kind == "hinge1":
            R_anat = _rx_batch(state.scalar_q[:, aj.scalar_start])
        else:
            R_anat = _rx_batch(state.scalar_q[:, aj.scalar_start]) @ _ry_batch(
                state.scalar_q[:, aj.scalar_start + 1]
            )
        loc[:, bi, :3, :3] = (aj.P_left @ R_anat) @ aj.A_T
        if aj.kind == "root6":
            if p < 0:
                loc[:, bi, :3, 3] = state.root_pos
            else:
                loc[:, bi, :3, 3] = np.einsum("tji,tj->ti", rot_b[:, p], state.root_pos - pos_b[:, p])
        else:
            loc[:, bi, :3, 3] = model.rest_local_pos[bi]

    # Exact topological FK over all J bones (includes all 30 fingers + hair/skirt/ear secondary chains!)
    world = np.zeros((T, J, 4, 4), dtype=np.float64)
    for bi in model.order:
        p = model.parents[bi]
        if p < 0:
            world[:, bi] = loc[:, bi]
        else:
            world[:, bi] = world[:, p] @ loc[:, bi]
    return world


# ---------------------------------------------------------------------------
# Core Window Solver (PHR-ALM + Adaptive Nielsen Trust-Region LM)
# ---------------------------------------------------------------------------


def _solve_window(
    model: _AnatomicalRigModel,
    warm_world: np.ndarray,
    warm_local: np.ndarray,
    target_R: np.ndarray,
    foot_contacts_raw: np.ndarray | None,
    fps: float,
    floor_z: float,
    gaze_target: np.ndarray | None,
    geometry_hook: Any | None,
    config: WholeBodyIKConfig,
    *,
    frame_offset: int = 0,
    pre_contacts: tuple[np.ndarray, list[_FootholdSegment], np.ndarray] | None = None,
    pinned_seg_anchors: Mapping[int, np.ndarray] | None = None,
    init_overlap_world: np.ndarray | None = None,
) -> tuple[np.ndarray, _TrajectoryState, dict[str, Any]]:
    """Run coupled PHR-ALM + Banded-Cholesky/Schur LM on one clip window `[0..T-1]`."""
    T = len(warm_world)
    state0 = _project_world_to_state(model, warm_world, clamp_limits=config.enable_joint_limits)
    state = state0.copy()
    # Warm-start overlap prefix from previous window's solved pose so seams start aligned!
    if init_overlap_world is not None and len(init_overlap_world) > 0:
        n_ov = min(T, len(init_overlap_world))
        st_ov = _project_world_to_state(model, init_overlap_world[:n_ov], clamp_limits=config.enable_joint_limits)
        state.root_pos[:n_ov] = st_ov.root_pos
        state.ball_R[:n_ov] = st_ov.ball_R
        state.scalar_q[:n_ov] = st_ov.scalar_q
    ref_root_pos = warm_world[:, model.hips_bone_idx, :3, 3].copy()

    # Ensure orthonormal local transforms for full-skeleton propagation when GeometryHook is active
    warm_local_full: np.ndarray | None = None
    if geometry_hook is not None:
        warm_local_full = warm_local.copy()
        warm_local_full[:, :, :3, :3] = quat_to_rotmat(rotmat_to_quat(warm_local_full[:, :, :3, :3]))
        warm_local_full[:, :, 3, :] = [0.0, 0.0, 0.0, 1.0]

    # Contact timing & floating footholds initialized directly from clean 3D warm_world soles
    if config.enable_contacts:
        if pre_contacts is not None:
            alpha_sole, segments, anchors = pre_contacts
            anchors = anchors.copy()
        else:
            alpha_sole, segments, anchors = _extract_contacts_and_segments(
                model, warm_world, foot_contacts_raw, fps, floor_z
            )
    else:
        alpha_sole = np.zeros((T, len(model.sole_points)), dtype=np.float64)
        segments = []
        anchors = np.zeros((0, 2), dtype=np.float64)

    # Reference CoM horizontal offset relative to active support centroid from warm start
    ref_com_rel_xy: np.ndarray | None = None
    if config.enable_com_shift and config.enable_contacts and len(model.sole_points) > 0:
        w_sup = np.sum(alpha_sole, axis=1)
        P_h = model.tgt_horiz_proj
        com0 = np.zeros((T, 3), dtype=np.float64)
        for bi_c, off_c, m_c in model.com_segments:
            com0 += m_c * (warm_world[:, bi_c, :3, 3] + np.einsum("tij,j->ti", warm_world[:, bi_c, :3, :3], off_c))
        sole0 = np.empty((T, len(model.sole_points), 3), dtype=np.float64)
        for si, sp in enumerate(model.sole_points):
            sole0[:, si] = warm_world[:, sp.bone_idx, :3, 3] + np.einsum(
                "tij,j->ti", warm_world[:, sp.bone_idx, :3, :3], sp.local_offset
            )
        a_norm = alpha_sole / np.maximum(w_sup[:, None], 1e-8)
        sup0 = np.einsum("ts,tsi->ti", a_norm, sole0)
        ref_com_rel_xy = (com0 - sup0) @ P_h.T

    alm = _init_alm_state(model, T, config)
    pre_outer_fn = getattr(geometry_hook, "pre_outer_pass", None) if geometry_hook is not None else None
    pre_outer_accepts_offset = False
    if pre_outer_fn is not None:
        sig_po = inspect.signature(pre_outer_fn)
        pre_outer_accepts_offset = (
            "frame_offset" in sig_po.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_po.parameters.values())
        )

    total_lm_iters = 0
    outer_iters_run = 0
    initial_cost: float | None = None
    final_cost = 0.0
    prev_max_viol = float("inf")
    mu = config.mu_init
    nu = 2.0

    for outer in range(max(1, config.max_outer)):
        outer_iters_run = outer + 1
        if pre_outer_fn is not None:
            pos_cur, rot_cur, _ = _compute_fk_batch(model, state, warm_local=warm_local_full)
            if pre_outer_accepts_offset:
                pre_outer_fn(pos_cur, rot_cur, outer, frame_offset=frame_offset)
            else:
                pre_outer_fn(pos_cur, rot_cur, outer)

        # Evaluate at start of outer pass (with updated multipliers)
        ev = _eval_and_assemble(
            model, state, anchors, state0, target_R, ref_root_pos, ref_com_rel_xy,
            alpha_sole, segments, alm, config, fps, floor_z, gaze_target, geometry_hook,
            frame_offset=frame_offset,
            warm_local_full=warm_local_full,
            pinned_seg_anchors=pinned_seg_anchors,
            need_hessian=True,
        )
        if initial_cost is None:
            initial_cost = float(ev["cost"])
        final_cost = float(ev["cost"])

        # Inner adaptive Marquardt-Nielsen trust-region LM iterations
        n_inner_this = max(1, config.max_inner if outer == 0 else min(config.max_inner, 3))
        for inner_i in range(n_inner_this):
            g_norm = float(np.max(np.abs(ev["g_Q"])))
            if ev["g_C"] is not None and len(ev["g_C"]) > 0:
                g_norm = max(g_norm, float(np.max(np.abs(ev["g_C"]))))
            if g_norm < 1e-7:
                break

            diag_q_scale = np.maximum(np.diagonal(ev["H_diag"], axis1=1, axis2=2).ravel(), 1.0)
            accepted = False
            prev_c = float(ev["cost"])
            for _retry in range(8):
                try:
                    dQ, dC = solve_banded_schur_step(
                        ev["H_diag"],
                        ev["H_off1"],
                        ev["H_off2"],
                        ev["U"],
                        ev["D_diag"],
                        ev["g_Q"],
                        ev["g_C"],
                        mu,
                        diag_damping=True,
                    )
                except LinAlgError:
                    mu = min(config.mu_max, max(mu * 10.0, 1e-3))
                    continue

                step_norm = float(np.linalg.norm(dQ))
                if not np.isfinite(step_norm):
                    mu = min(config.mu_max, mu * 10.0)
                    continue
                if step_norm < 1e-9 and (len(dC) == 0 or float(np.linalg.norm(dC)) < 1e-9):
                    accepted = True
                    break

                # Exact quadratic reduction under Marquardt diagonal damping on Q + tiny isotropic min(mu, 1e-3) on C
                mu_c = min(mu, 1e-3)
                g_dot_d = float(np.dot(ev["g_Q"].ravel(), dQ))
                damp_quad = mu * float(np.dot(diag_q_scale * dQ, dQ))
                if len(dC) > 0:
                    g_dot_d += float(np.dot(ev["g_C"], dC))
                    damp_quad += mu_c * float(np.dot(dC, dC))
                pred_red = 0.5 * (-g_dot_d + damp_quad)

                # Cheap manifold trust-region backtracking on the already-solved descent direction
                max_dq = float(np.max(np.abs(dQ)))
                alpha0 = min(1.0, 0.45 / max(max_dq, 1e-12))
                best_trial = None
                best_alpha = 0.0
                for alpha in (alpha0, 0.5 * alpha0, 0.2 * alpha0):
                    trial_state = _state_retract(model, state, alpha * dQ)
                    trial_anchors = anchors + (alpha * dC).reshape(-1, 2) if len(dC) > 0 else anchors
                    ev_trial = _eval_and_assemble(
                        model, trial_state, trial_anchors, state0, target_R, ref_root_pos, ref_com_rel_xy,
                        alpha_sole, segments, alm, config, fps, floor_z, gaze_target, geometry_hook,
                        frame_offset=frame_offset,
                        warm_local_full=warm_local_full,
                        pinned_seg_anchors=pinned_seg_anchors,
                        need_hessian=False,
                    )
                    if float(ev_trial["cost"]) < prev_c:
                        best_trial = (trial_state, trial_anchors, ev_trial)
                        best_alpha = alpha
                        break

                if best_trial is not None:
                    state, anchors, ev_trial = best_trial
                    act_red = prev_c - float(ev_trial["cost"])
                    rho_tr = act_red / max(best_alpha * pred_red, 1e-12)
                    total_lm_iters += 1
                    final_cost = float(ev_trial["cost"])
                    if best_alpha < 0.99:
                        mu = min(config.mu_max, mu * 2.0)
                    else:
                        scale = max(1.0 / 3.0, 1.0 - (2.0 * min(rho_tr, 1.0) - 1.0) ** 3)
                        mu = max(config.mu_min, mu * scale)
                    nu = 2.0
                    accepted = True
                    rel_drop = act_red / max(prev_c, 1.0)
                    if inner_i + 1 < n_inner_this and rel_drop > 1.5e-3:
                        ev = _eval_and_assemble(
                            model, state, anchors, state0, target_R, ref_root_pos, ref_com_rel_xy,
                            alpha_sole, segments, alm, config, fps, floor_z, gaze_target, geometry_hook,
                            frame_offset=frame_offset,
                            warm_local_full=warm_local_full,
                            pinned_seg_anchors=pinned_seg_anchors,
                            need_hessian=True,
                        )
                    else:
                        ev = ev_trial
                    break
                else:
                    mu = min(config.mu_max, mu * nu)
                    nu = min(nu * 2.0, 16.0)
                    if mu >= config.mu_max:
                        break

            if not accepted or float(np.linalg.norm(dQ)) < 1e-7 or ev["H_diag"] is None:
                break

        # Outer PHR-ALM multiplier & penalty update
        max_fl_v = float(np.max(np.maximum(0.0, ev["g_floor"]))) if ev["g_floor"].size > 0 else 0.0
        max_bx_v = float(np.max(np.maximum(0.0, ev["g_box"]))) if ev["g_box"].size > 0 else 0.0
        max_st_v = float(np.max(np.maximum(0.0, ev["g_st"]))) if ev["g_st"].size > 0 else 0.0
        max_hk_v = 0.0
        if ev["g_hook"] is not None:
            for gv in ev["g_hook"]:
                if len(gv) > 0:
                    max_hk_v = max(max_hk_v, float(np.max(np.maximum(0.0, gv))))

        # Stop early when all limits and floor penetration satisfy tolerances
        cur_viol = max(max_fl_v / max(config.tol_floor_m, 1e-6), max(max_bx_v, max_st_v) / max(config.tol_limit_rad, 1e-6), max_hk_v / 1e-3)
        if (
            max_fl_v <= config.tol_floor_m
            and max_bx_v <= config.tol_limit_rad
            and max_st_v <= config.tol_limit_rad
            and max_hk_v <= 1e-3
            and outer >= 0
        ):
            break

        # Multiplier ascent with unit-consistent windup cap (elastic L1 force ceiling)
        leg_inv = 1.0 / max(model.tgt_leg_len, 0.30)
        if config.enable_floor_alm and ev["g_floor"].size > 0:
            lam_fl_max = config.lambda_max * leg_inv
            rho_fl_max = config.rho_max * 10.0 * leg_inv * leg_inv
            alm.lam_floor = np.clip(alm.lam_floor + alm.rho_floor * ev["g_floor"], 0.0, lam_fl_max)
            if cur_viol > 0.25 * prev_max_viol:
                viol_m = ev["g_floor"] > config.tol_floor_m
                alm.rho_floor[viol_m] = np.minimum(rho_fl_max, alm.rho_floor[viol_m] * config.rho_scale)

        if config.enable_joint_limits:
            if ev["g_box"].size > 0:
                alm.lam_box = np.clip(alm.lam_box + alm.rho_box * ev["g_box"], 0.0, config.lambda_max)
                if cur_viol > 0.25 * prev_max_viol:
                    viol_b = ev["g_box"] > config.tol_limit_rad
                    alm.rho_box[viol_b] = np.minimum(config.rho_max, alm.rho_box[viol_b] * config.rho_scale)
            if ev["g_st"].size > 0:
                alm.lam_st = np.clip(alm.lam_st + alm.rho_st * ev["g_st"], 0.0, config.lambda_max)
                if cur_viol > 0.25 * prev_max_viol:
                    viol_s = ev["g_st"] > config.tol_limit_rad
                    alm.rho_st[viol_s] = np.minimum(config.rho_max, alm.rho_st[viol_s] * config.rho_scale)

        if ev["g_hook"] is not None and alm.lam_hook is not None and alm.rho_hook is not None:
            for t_i, gv in enumerate(ev["g_hook"]):
                if len(gv) > 0:
                    alm.lam_hook[t_i] = np.clip(alm.lam_hook[t_i] + alm.rho_hook[t_i] * gv, 0.0, config.lambda_max)
                    if cur_viol > 0.25 * prev_max_viol:
                        vh = gv > 1e-3
                        alm.rho_hook[t_i][vh] = np.minimum(config.rho_max, alm.rho_hook[t_i][vh] * config.rho_scale)

        prev_max_viol = cur_viol
        mu = max(0.05, min(mu, 1.0))

    # Final exact manifold projection guaranteeing 0.00 deg joint limit violation
    if config.enable_joint_limits and config.enable_final_projection:
        state = _project_state_hard(model, state)

    world_out = _state_to_full_world(model, state, warm_local)

    # Telemetry computation
    telemetry = _compute_window_telemetry(
        model, state, world_out, target_R, segments, floor_z, config,
        total_lm_iters, outer_iters_run, initial_cost or 0.0, final_cost,
    )
    # Return solved anchors keyed by global segment ID for cross-window foothold pinning!
    telemetry["_solved_anchors"] = {
        (s.global_id if s.global_id >= 0 else s.seg_idx): anchors[s.seg_idx].copy()
        for s in segments
    }
    return world_out, state, telemetry


def _compute_window_telemetry(
    model: _AnatomicalRigModel,
    state: _TrajectoryState,
    world: np.ndarray,
    target_R: np.ndarray,
    segments: list[_FootholdSegment],
    floor_z: float,
    config: WholeBodyIKConfig,
    iterations: int,
    outer_iterations: int,
    initial_cost: float,
    final_cost: float,
) -> dict[str, Any]:
    """Compute physical & biomechanical verification metrics for solver telemetry."""
    # Max joint limit violation (deg)
    max_lim_rad = 0.0
    for aj in model.active_joints:
        if aj.kind in ("hinge1", "euler2") and aj.box_min:
            for k in range(aj.dof):
                qv = state.scalar_q[:, aj.scalar_start + k]
                max_lim_rad = max(
                    max_lim_rad,
                    float(np.max(np.maximum(0.0, qv - aj.box_max[k]))),
                    float(np.max(np.maximum(0.0, aj.box_min[k] - qv))),
                )
        elif aj.kind == "ball3" and aj.has_st_limit:
            tau, sy, sz, _ = swing_twist_and_jac(state.ball_R[:, aj.ball_slot])
            max_lim_rad = max(
                max_lim_rad,
                float(np.max(np.maximum(0.0, tau - aj.tau_max))),
                float(np.max(np.maximum(0.0, aj.tau_min - tau))),
            )
            a_ax = np.where(sy >= 0.0, aj.a_pos, aj.a_neg)
            b_ax = np.where(sz >= 0.0, aj.b_pos, aj.b_neg)
            rad = np.sqrt((sy / a_ax) ** 2 + (sz / b_ax) ** 2)
            over = np.maximum(0.0, rad - 1.0) * np.sqrt(sy * sy + sz * sz) / np.maximum(rad, 1e-12)
            max_lim_rad = max(max_lim_rad, float(np.max(over)))

    # Max floor penetration (mm) & max locked foot skate (mm)
    max_pen_mm = 0.0
    max_skate_mm = 0.0
    P_h = model.tgt_horiz_proj
    sole_pos = np.empty((len(world), len(model.sole_points), 3), dtype=np.float64)
    for si, sp in enumerate(model.sole_points):
        p_s = world[:, sp.bone_idx, :3, 3] + np.einsum("tij,j->ti", world[:, sp.bone_idx, :3, :3], sp.local_offset)
        sole_pos[:, si] = p_s
        pen = floor_z - (p_s @ model.tgt_up)
        max_pen_mm = max(max_pen_mm, float(np.max(np.maximum(0.0, pen))) * 1000.0)

    for seg in segments:
        locked = [i for i, wv in enumerate(seg.weights) if wv >= 0.99]
        if len(locked) < 2 and (seg.f1 - seg.f0 + 1) >= 4:
            locked = list(range(1, seg.f1 - seg.f0))
        if len(locked) >= 2:
            pts = sole_pos[[seg.f0 + i for i in locked], seg.sole_idx] @ P_h.T
            ctr = np.mean(pts, axis=0)
            skate = float(np.max(np.linalg.norm(pts - ctr[None, :], axis=-1))) * 1000.0
            # Report peak-to-peak displacement across locked window (stricter upper bound)
            p2p = float(np.max(np.linalg.norm(pts - pts[0:1], axis=-1))) * 1000.0
            max_skate_mm = max(max_skate_mm, max(skate, p2p))

    # Clavicle elevation range (deg)
    clav_vals: list[np.ndarray] = []
    for r in ("LeftShoulder", "RightShoulder"):
        a_idx = model.role_to_active.get(r)
        if a_idx is not None:
            aj = model.active_joints[a_idx]
            clav_vals.append(np.degrees(state.scalar_q[:, aj.scalar_start]))
    if clav_vals:
        all_c = np.concatenate(clav_vals)
        clav_range_deg = [round(float(np.min(all_c)), 3), round(float(np.max(all_c)), 3)]
        clav_span_deg = round(float(np.max(all_c) - np.min(all_c)), 3)
    else:
        clav_range_deg = [0.0, 0.0]
        clav_span_deg = 0.0

    # Mean head orientation error (deg)
    mean_head_err_deg = 0.0
    if model.head_active_idx is not None and model.head_bone_idx is not None:
        R_h = world[:, model.head_bone_idx, :3, :3]
        R_t = target_R[:, model.head_active_idx]
        phi_h = so3_log(np.einsum("tij,tkj->tik", R_h, R_t))
        mean_head_err_deg = float(np.mean(np.degrees(np.linalg.norm(phi_h, axis=-1))))

    return {
        "iterations": int(iterations),
        "outer_iterations": int(outer_iterations),
        "initial_cost": round(float(initial_cost), 4),
        "final_cost": round(float(final_cost), 4),
        "max_joint_limit_violation_deg": round(math.degrees(max_lim_rad), 4),
        "max_floor_penetration_mm": round(max_pen_mm, 3),
        "max_locked_foot_skate_mm": round(max_skate_mm, 3),
        "clavicle_elevation_range_deg": clav_range_deg,
        "clavicle_elevation_span_deg": clav_span_deg,
        "mean_head_orient_err_deg": round(mean_head_err_deg, 3),
        "stance_segments": len(segments),
        "nv": model.nv,
    }


def _enforce_anatomical_manifolds(
    model: _AnatomicalRigModel,
    world: np.ndarray,
    *,
    clamp_limits: bool = True,
) -> tuple[np.ndarray, _TrajectoryState]:
    """Re-project world transforms onto exact anatomical manifolds (preserves 0.000 deg elbow varus after SLERP/stitch)."""
    loc_in = world_to_local_batch(world, model.parents)
    st = _project_world_to_state(model, world, clamp_limits=clamp_limits)
    if clamp_limits:
        st = _project_state_hard(model, st)
    return _state_to_full_world(model, st, loc_in), st


def _blend_world_overlap(
    world_a: np.ndarray,
    world_b: np.ndarray,
    parents: Sequence[int],
    overlap: int,
    *,
    model: _AnatomicalRigModel | None = None,
    clamp_limits: bool = True,
) -> np.ndarray:
    """Blend two overlapping `(T, J, 4, 4)` windows via cubic smoothstep + local SO(3) SLERP."""
    ov = min(overlap, len(world_a), len(world_b))
    if ov <= 0:
        return np.concatenate([world_a, world_b], axis=0)

    loc_a = world_to_local_batch(world_a[-ov:], parents)
    loc_b = world_to_local_batch(world_b[:ov], parents)
    J = loc_a.shape[1]
    loc_blend = np.empty_like(loc_a)

    for k in range(ov):
        u = smoothstep((k + 1) / float(ov + 1))
        for j in range(J):
            Ra = loc_a[k, j, :3, :3]
            Rb = loc_b[k, j, :3, :3]
            dphi = so3_log(Ra.T @ Rb)
            loc_blend[k, j, :3, :3] = Ra @ so3_exp(u * dphi)
            loc_blend[k, j, :3, 3] = (1.0 - u) * loc_a[k, j, :3, 3] + u * loc_b[k, j, :3, 3]
            loc_blend[k, j, 3, :] = [0.0, 0.0, 0.0, 1.0]

    world_blend = local_to_world_batch(loc_blend, parents)
    if model is not None:
        world_blend, _ = _enforce_anatomical_manifolds(model, world_blend, clamp_limits=clamp_limits)
    return np.concatenate([world_a[:-ov], world_blend, world_b[ov:]], axis=0)


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def solve_wholebody_ik(
    flowhmr_data: Mapping[str, Any],
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    bone_map: Mapping[str, str] | None = None,
    keep_global_xy: bool = True,
    include_hands: bool = True,
    floor_z: float = 0.0,
    ground_mode: str = "flat",
    target_fps: float | None = None,
    smplh_model_path: Path | None = None,
    rest_tails: np.ndarray | None = None,
    gaze_target: np.ndarray | None = None,
    geometry_hook: Any | None = None,
    config: WholeBodyIKConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve coupled spatio-temporal whole-body differential IK retargeting on any humanoid rig.

    Returns `(world_se3, payload)` matching `retarget_smplh_to_rig`'s contract:
      - `world_se3`: `(T_out, J, 4, 4)` float64 pure `SE(3)` transforms (`det = +1`).
      - `payload`: dict containing `fps`, `report` (including solver telemetry), `foot_contacts`,
        `hand_L=None`, and `hand_R=None`.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else WholeBodyIKConfig()

    stiff_ov = None
    if geometry_hook is not None:
        fn_stiff = getattr(geometry_hook, "axial_stiffness_scale", None)
        if fn_stiff is not None:
            stiff_ov = fn_stiff()

    model = _build_anatomical_rig_model(
        names,
        parents,
        rest,
        bone_map=bone_map,
        rest_tails=rest_tails,
        config=cfg,
        stiffness_overrides=stiff_ov,
    )

    prep = _compute_smplh_targets_and_warmstart(
        flowhmr_data,
        model,
        bone_map=bone_map,
        keep_global_xy=keep_global_xy,
        include_hands=include_hands,
        smooth_fingers=cfg.smooth_fingers,
        floor_z=floor_z,
        ground_mode=ground_mode,
        smplh_model_path=smplh_model_path,
        rest_tails=rest_tails,
    )
    warm_world: np.ndarray = cfg.override_warm_world if cfg.override_warm_world is not None else prep["warm_world"]
    warm_local: np.ndarray = (
        world_to_local_batch(warm_world, model.parents)
        if cfg.override_warm_world is not None
        else prep["warm_local"]
    )
    target_R: np.ndarray = (
        cfg.override_target_world_rot if cfg.override_target_world_rot is not None else prep["target_R"]
    )
    src_fps = float(prep["src_fps"])
    t_src = len(warm_world)

    foot_contacts_raw: np.ndarray | None = None
    if "foot_contacts" in flowhmr_data:
        fc = np.asarray(flowhmr_data["foot_contacts"], dtype=np.float64)
        if len(fc) == t_src and fc.ndim == 2:
            foot_contacts_raw = fc

    # Normalize gaze_target shape if provided
    gaze_arr: np.ndarray | None = None
    if gaze_target is not None:
        gt = np.asarray(gaze_target, dtype=np.float64)
        if gt.ndim == 1 and gt.shape == (3,):
            gaze_arr = np.broadcast_to(gt[None, :], (t_src, 3)).copy()
        elif gt.ndim == 2 and gt.shape == (t_src, 3):
            gaze_arr = gt.copy()
        else:
            raise ValueError(f"Expected gaze_target shape (3,) or ({t_src}, 3), got {gt.shape}")

    # Disable ground contact pinning when ground_mode == "none"
    eff_cfg = cfg
    if ground_mode == "none" and (cfg.enable_contacts or cfg.enable_floor_alm):
        eff_cfg = WholeBodyIKConfig(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__})
        eff_cfg.enable_contacts = False
        eff_cfg.enable_floor_alm = False

    # Extract global contact schedule & deduplicated stance segments ONCE over the full clip
    # so single-window and overlapping multi-window solves share exact segment IDs & foothold anchors!
    if eff_cfg.enable_contacts:
        global_alpha_sole, global_segments, global_init_anchors = _extract_contacts_and_segments(
            model, warm_world, foot_contacts_raw, src_fps, floor_z
        )
    else:
        global_alpha_sole = np.zeros((t_src, len(model.sole_points)), dtype=np.float64)
        global_segments = []
        global_init_anchors = np.zeros((0, 2), dtype=np.float64)

    solved_segments: list[_FootholdSegment] = global_segments
    if t_src <= eff_cfg.window_trigger:
        world_solved, _, tel = _solve_window(
            model,
            warm_world,
            warm_local,
            target_R,
            foot_contacts_raw,
            src_fps,
            floor_z,
            gaze_arr,
            geometry_hook,
            eff_cfg,
            frame_offset=0,
            pre_contacts=(global_alpha_sole, global_segments, global_init_anchors),
        )
        tel.pop("_solved_anchors", None)
        windows_used = 1
    else:
        W = max(60, int(eff_cfg.window_size))
        ov = max(10, min(int(eff_cfg.window_overlap), W // 3))
        stride = W - ov
        starts = list(range(0, max(1, t_src - W + 1), stride))
        if starts[-1] + W < t_src:
            starts.append(max(0, t_src - W))
        windows_used = len(starts)

        world_acc: np.ndarray | None = None
        tels: list[dict[str, Any]] = []
        pinned_anchors: dict[int, np.ndarray] = {}

        for idx_w, f0 in enumerate(starts):
            f1 = min(t_src, f0 + W)
            fc_w = foot_contacts_raw[f0:f1] if foot_contacts_raw is not None else None
            gz_w = gaze_arr[f0:f1] if gaze_arr is not None else None

            # Intersect global segments cleanly with [f0, f1) and pin overlap-spanning anchors!
            win_alpha = global_alpha_sole[f0:f1]
            win_segs: list[_FootholdSegment] = []
            win_anchors_list: list[np.ndarray] = []
            win_pinned: dict[int, np.ndarray] = {}
            for gseg in global_segments:
                if gseg.f1 < f0 or gseg.f0 >= f1:
                    continue
                sf0 = max(gseg.f0, f0) - f0
                sf1 = min(gseg.f1, f1 - 1) - f0
                w_lo = max(0, f0 - gseg.f0)
                w_hi = min(gseg.f1, f1 - 1) - gseg.f0 + 1
                loc_id = len(win_segs)
                win_segs.append(
                    _FootholdSegment(
                        seg_idx=loc_id,
                        sole_idx=gseg.sole_idx,
                        f0=sf0,
                        f1=sf1,
                        weights=gseg.weights[w_lo:w_hi].copy(),
                        global_id=gseg.global_id,
                    )
                )
                if gseg.global_id in pinned_anchors:
                    c_pin = pinned_anchors[gseg.global_id].copy()
                    win_anchors_list.append(c_pin)
                    win_pinned[loc_id] = c_pin
                else:
                    win_anchors_list.append(global_init_anchors[gseg.global_id].copy())

            win_anchors = (
                np.stack(win_anchors_list, axis=0)
                if win_anchors_list
                else np.zeros((0, 2), dtype=np.float64)
            )
            init_ov_world: np.ndarray | None = None
            actual_ov = 0
            if world_acc is not None:
                prev_end = starts[idx_w - 1] + W
                actual_ov = max(0, min(prev_end - f0, len(world_acc), f1 - f0))
                if actual_ov > 0:
                    init_ov_world = world_acc[-actual_ov:]

            w_win, _, tel_w = _solve_window(
                model,
                warm_world[f0:f1],
                warm_local[f0:f1],
                target_R[f0:f1],
                fc_w,
                src_fps,
                floor_z,
                gz_w,
                geometry_hook,
                eff_cfg,
                frame_offset=f0,
                pre_contacts=(win_alpha, win_segs, win_anchors),
                pinned_seg_anchors=win_pinned if win_pinned else None,
                init_overlap_world=init_ov_world,
            )
            win_solved_anchors = tel_w.pop("_solved_anchors", {})
            for gid, c_val in win_solved_anchors.items():
                if gid not in pinned_anchors:
                    pinned_anchors[gid] = c_val
            tels.append(tel_w)
            if world_acc is None:
                world_acc = w_win
            else:
                world_acc = _blend_world_overlap(
                    world_acc,
                    w_win,
                    model.parents,
                    actual_ov,
                    model=model if (eff_cfg.enable_joint_limits and eff_cfg.enable_final_projection) else None,
                    clamp_limits=eff_cfg.enable_joint_limits,
                )
        world_solved = world_acc[:t_src]
        tel = {
            "iterations": int(sum(x["iterations"] for x in tels)),
            "outer_iterations": int(max(x["outer_iterations"] for x in tels)),
            "initial_cost": round(float(sum(x["initial_cost"] for x in tels)), 4),
            "final_cost": round(float(sum(x["final_cost"] for x in tels)), 4),
            "max_joint_limit_violation_deg": 0.0,
            "max_floor_penetration_mm": 0.0,
            "max_locked_foot_skate_mm": 0.0,
            "clavicle_elevation_range_deg": [0.0, 0.0],
            "clavicle_elevation_span_deg": 0.0,
            "mean_head_orient_err_deg": 0.0,
            "stance_segments": len(global_segments),
            "nv": model.nv,
        }

    out_fps = src_fps
    foot_contacts_out = (
        foot_contacts_raw.astype(np.float32) if foot_contacts_raw is not None else None
    )
    did_resample = target_fps is not None and abs(float(target_fps) - src_fps) > 1e-3
    if did_resample:
        world_solved = resample_world_slerp(
            world_solved, model.parents, src_fps=src_fps, dst_fps=float(target_fps)
        )
        # Preserve exact euler2/hinge1/swing-twist anatomical manifolds (0.000 deg elbow varus!) after SLERP
        if eff_cfg.enable_joint_limits and eff_cfg.enable_final_projection:
            world_solved, _ = _enforce_anatomical_manifolds(model, world_solved, clamp_limits=True)
        out_fps = float(target_fps)
        if foot_contacts_out is not None:
            t_new = len(world_solved)
            xq = np.linspace(0.0, float(t_src - 1), t_new)
            xs = np.arange(t_src, dtype=np.float64)
            foot_contacts_out = np.column_stack(
                [np.interp(xq, xs, foot_contacts_out[:, c]) for c in range(foot_contacts_out.shape[1])]
            ).astype(np.float32)

    # Recompute final physical telemetry on the EXACT returned `world_solved` after stitching / resampling!
    if windows_used > 1 or did_resample:
        t_out = len(world_solved)
        st_final = _project_world_to_state(model, world_solved, clamp_limits=False)
        if did_resample:
            scale_t = float(t_out - 1) / float(max(t_src - 1, 1))
            xq_i = np.clip(np.round(np.linspace(0.0, float(t_src - 1), t_out)).astype(np.intp), 0, t_src - 1)
            target_R_eval = target_R[xq_i]
            segs_eval: list[_FootholdSegment] = []
            for seg in solved_segments:
                locked = [seg.f0 + i for i, wv in enumerate(seg.weights) if wv >= 0.99]
                if len(locked) < 2 and (seg.f1 - seg.f0 + 1) >= 4:
                    locked = list(range(seg.f0 + 1, seg.f1))
                if len(locked) >= 2:
                    a = max(0, int(math.ceil(locked[0] * scale_t)))
                    b = min(t_out - 1, int(math.floor(locked[-1] * scale_t)))
                    if b - a >= 1:
                        segs_eval.append(
                            _FootholdSegment(
                                seg_idx=len(segs_eval),
                                sole_idx=seg.sole_idx,
                                f0=a,
                                f1=b,
                                weights=np.ones(b - a + 1, dtype=np.float64),
                            )
                        )
        else:
            target_R_eval = target_R
            segs_eval = solved_segments
        tel_final = _compute_window_telemetry(
            model,
            st_final,
            world_solved,
            target_R_eval,
            segs_eval,
            floor_z,
            eff_cfg,
            tel["iterations"],
            tel["outer_iterations"],
            tel["initial_cost"],
            tel["final_cost"],
        )
        tel.update(tel_final)

    wall_s = time.perf_counter() - t0
    base_rep = dict(prep["warm_payload"]["report"])
    base_rep.update(tel)
    base_rep.update(
        {
            "solver": "wholebody_ik",
            "frames_out": int(len(world_solved)),
            "out_fps": round(out_fps, 3),
            "windows_used": int(windows_used),
            "wall_time_s": round(wall_s, 4),
        }
    )

    payload: dict[str, Any] = {
        "fps": out_fps,
        "report": base_rep,
        "foot_contacts": foot_contacts_out,
        "hand_L": None,
        "hand_R": None,
    }
    return world_solved.astype(np.float64, copy=False), payload
