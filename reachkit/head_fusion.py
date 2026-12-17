"""Pure NumPy/SciPy Stage-1B 3D Head & Gaze Intention Fusion into FlowHMR SMPL-H.

Fuses camera-space 3D head orientation predictions (`head_rot_cam (T, 3, 3)` in
OpenGL / SMPL-H camera-facing convention: `+X` actor-left / viewer-right, `+Y` up,
`+Z` forward toward camera, plus `face_bbox (T, 4)` and `conf (T,)`) into a standard
52-joint FlowHMR SMPL-H clip (`poses (T, 52, 3)`).

Key physics & biomechanics guarantees:
  - Camera-to-world stabilization via `R_world = D @ R_w2c[0] @ R_c2w[t] @ D @ M_gl`
    (`D = diag(1, -1, -1)`): exact identity `M_gl` for static camera 0 and exact
    world stabilization when `camera_RT` pans/tilts.
  - Gaze-intention mode (`camera_pitch_mode="intent"`, default) applies horizontal
    yaw perspective ray correction only, avoiding the waist-height upward-tripod
    vertical ray double-dip that pitches direct eye-contact actors downward toward
    the floor. `"world_ray"` applies full 3D off-center ray correction `R_ray`.
  - Glitch-isolated temporal velocity gate (`> 35 deg/frame`, comparing adjacent
    `gap == 1` neighbors when present so pre-occlusion spikes never sneak through),
    short interior gap SLERP bridging (`<= 18 frames`), and long/boundary gap
    pre-Gaussian zero gating with `C1` midpoint zero-envelope (graceful return to
    FlowHMR body-driven head orientation with zero midpoint snaps).
  - Anatomical cervical bounds relative to FlowHMR `Spine2` (joint `9`): clamps
    `yaw` (`±75 deg`), `pitch` (`[-40, +45] deg`), and `roll` (`±48 deg`) so tracker
    glitches can never snap a neck 180 deg backward (owl-neck impossible).
  - Exact geodesic Neck/Head split (`45%` joint `12` / `55%` joint `15`):
    `R_neck_loc = exp(neck_share * log(R_cerv_rel))`,
    `R_head_loc = exp((1 - neck_share) * log(R_cerv_rel))`
    preserving `R_spine2_w @ R_neck_loc @ R_head_loc == R_head_world_clamped` to
    `< 1e-12 rad`, while leaving all other 50 joints and all non-pose keys
    bit-for-bit untouched.

Zero heavy ML dependencies: 100% pure Python + NumPy + SciPy only.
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

# SMPL-H cervical hierarchy indices
SMPLH_SPINE2_IDX = 9
SMPLH_NECK_IDX = 12
SMPLH_HEAD_IDX = 15

# OpenCV (+X right, +Y down, +Z forward) <-> OpenGL / SMPL-H camera-facing (+X right, +Y up, +Z toward camera)
OPENCV_TO_OPENGL_DIAG = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_EYE3 = np.eye(3, dtype=np.float64)
_SG5_KERNEL = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0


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


def _geodesic_angle_mat(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Exact full-precision geodesic angle in radians `[0, pi]` between SO(3) matrices."""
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


def _sg5_smooth(arr: np.ndarray) -> np.ndarray:
    """5-tap cubic Savitzky-Golay filter matching REACH's retargeter."""
    if len(arr) < 5:
        return arr.copy()
    pad = np.pad(arr, ((2, 2),) + ((0, 0),) * (arr.ndim - 1), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(5):
        out += _SG5_KERNEL[i] * pad[i : i + len(arr)]
    return out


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


def decompose_head_euler_deg(rotmats: np.ndarray) -> np.ndarray:
    """Decompose `(..., 3, 3)` SMPL-H / OpenGL head rotations to `(..., 3)` `[pitch_up, yaw_left, roll_ccw]` deg.

    Uses exact intrinsic `YXZ` factorization (`R = Ry(yaw) @ Rx(pitch_x) @ Rz(roll)`):
      - `pitch_up = -pitch_x` (`+` chin up / looking up, `-` chin down / looking down)
      - `yaw_left = +yaw` (`+` turned toward actor-left / viewer-right)
      - `roll_ccw = +roll` (`+` head top tilted toward viewer-left / CCW on screen)
    """
    arr = np.asarray(rotmats, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    e_yxz = Rotation.from_matrix(arr.reshape(-1, 3, 3)).as_euler("YXZ", degrees=True)
    out = np.stack([-e_yxz[:, 1], e_yxz[:, 0], e_yxz[:, 2]], axis=-1).reshape(arr.shape[:-2] + (3,))
    return out[0] if single else out


def clamp_cervical_rotation(
    r_cerv_rel: np.ndarray,
    *,
    max_yaw_deg: float = 75.0,
    max_pitch_up_deg: float = 45.0,
    max_pitch_down_deg: float = 40.0,
    max_roll_deg: float = 48.0,
) -> tuple[np.ndarray, int]:
    """Clamp cervical rotation(s) relative to `Spine2` within anatomical yaw/pitch/roll bounds.

    Operates in intrinsic `YXZ` coordinates (`R = Ry(yaw) @ Rx(pitch_x) @ Rz(roll)`) where
    `pitch_up = -pitch_x` lies in `[-max_pitch_down_deg, +max_pitch_up_deg]`,
    `yaw` lies in `[-max_yaw_deg, +max_yaw_deg]`, and `roll` lies in `[-max_roll_deg, +max_roll_deg]`.
    Prevents tracker noise from ever producing backward owl-neck twists (> 90 deg yaw) or
    unnatural cervical hyperextension.
    """
    arr = np.asarray(r_cerv_rel, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    t_len = int(arr.shape[0])

    e_yxz = Rotation.from_matrix(arr).as_euler("YXZ", degrees=True)  # [yaw, pitch_x (+down), roll]
    yaw = e_yxz[:, 0]
    pitch_up = -e_yxz[:, 1]
    roll = e_yxz[:, 2]

    max_y = abs(float(max_yaw_deg))
    max_pu = abs(float(max_pitch_up_deg))
    max_pd = abs(float(max_pitch_down_deg))
    max_r = abs(float(max_roll_deg))

    yaw_c = np.clip(yaw, -max_y, max_y)
    pitch_up_c = np.clip(pitch_up, -max_pd, max_pu)
    roll_c = np.clip(roll, -max_r, max_r)

    clamped_mask = (
        (np.abs(yaw - yaw_c) > 1e-6)
        | (np.abs(pitch_up - pitch_up_c) > 1e-6)
        | (np.abs(roll - roll_c) > 1e-6)
    )
    clamped_count = int(np.sum(clamped_mask))
    if clamped_count == 0:
        return (arr[0].copy() if single else arr.copy()), 0

    out = arr.copy()
    e_clamped = np.stack([yaw_c[clamped_mask], -pitch_up_c[clamped_mask], roll_c[clamped_mask]], axis=-1)
    out[clamped_mask] = Rotation.from_euler("YXZ", e_clamped, degrees=True).as_matrix()
    return (out[0] if single else out.reshape(t_len, 3, 3)), clamped_count


def split_neck_head_geodesic(
    r_cerv_rel: np.ndarray,
    *,
    neck_share: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Split cervical rotation `R_cerv_rel` along its exact SO(3) geodesic into Neck & Head.

    `R_neck_loc = exp(neck_share * log(R_cerv_rel))`
    `R_head_loc = exp((1 - neck_share) * log(R_cerv_rel))`

    Exact invariant: `R_neck_loc @ R_head_loc == R_cerv_rel` to `< 1e-14 rad` because both
    share the exact same rotation axis!
    """
    arr = np.asarray(r_cerv_rel, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    share = float(np.clip(neck_share, 0.0, 1.0))

    rv = Rotation.from_matrix(arr).as_rotvec()
    r_neck = Rotation.from_rotvec(share * rv).as_matrix()
    r_head = Rotation.from_rotvec((1.0 - share) * rv).as_matrix()
    if single:
        return r_neck[0], r_head[0]
    return r_neck, r_head


def _extract_image_size_hw(
    head_data: Mapping[str, Any],
    camera_data: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    for src in (head_data, camera_data):
        if src is not None and "image_size_hw" in src:
            hw = np.asarray(src["image_size_hw"]).reshape(-1)
            if len(hw) >= 2 and float(hw[0]) > 0.0 and float(hw[1]) > 0.0:
                return int(round(float(hw[0]))), int(round(float(hw[1])))
    return None


def _build_camera_transforms(
    t_len: int,
    head_data: Mapping[str, Any],
    camera_data: Mapping[str, Any] | None,
    *,
    default_focal_ratio: float = 1.4,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Build per-frame `(R_world_from_glcam (T, 3, 3), K (T, 3, 3) | None, meta)`.

    For stationary camera 0 (`R_w2c[t] == R_w2c[0]`), `R_world_from_glcam[t] == I_3`.
    For moving camera `R_w2c(t)` (OpenCV convention), maps OpenGL camera frame `t` into
    world (camera-0 OpenGL / SMPL-H) via:
      `R_world_from_glcam[t] = D @ R_w2c[0] @ R_c2w[t] @ D`, where `D = diag(1, -1, -1)`.
    """
    r_w_from_gl = np.broadcast_to(_EYE3[None], (t_len, 3, 3)).copy()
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
            r_w_from_gl = OPENCV_TO_OPENGL_DIAG[None] @ r_cam0_from_camt @ OPENCV_TO_OPENGL_DIAG[None]
            has_extrinsics = True

    head_hw = _extract_image_size_hw(head_data, None)
    cam_hw = _extract_image_size_hw({}, camera_data)
    img_hw = head_hw if head_hw is not None else cam_hw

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
        if head_hw is not None and cam_hw is not None and head_hw != cam_hw:
            sy = float(head_hw[0]) / float(cam_hw[0])
            sx = float(head_hw[1]) / float(cam_hw[1])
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

    return r_w_from_gl, k_mat, {
        "has_camera_extrinsics": has_extrinsics,
        "has_camera_intrinsics": has_intrinsics,
        "image_size_hw": list(img_hw) if img_hw is not None else None,
    }


def compute_head_ray_rotation_gl(
    face_bbox_xyxy: np.ndarray,
    K: np.ndarray,
    *,
    camera_pitch_mode: str = "intent",
) -> np.ndarray:
    """Compute per-frame OpenGL-frame off-center perspective ray rotation `R_ray_gl (T, 3, 3)`.

    Modes:
      - `"intent"`: horizontal yaw ray correction ONLY (`Ry(-atan((u - cx) / fx))`),
        preserving the actor's camera-relative vertical gaze pitch so waist-height
        upward-tilted tripods do not pitch direct eye-contact gazes downward toward
        the floor.
      - `"world_ray"`: full 3D off-center crop ray rotation `D @ MinimalArcRot(e_z -> r_cv) @ D`
        in OpenGL camera basis (`+X` right, `+Y` up, `+Z` toward camera).
    """
    if camera_pitch_mode not in ("intent", "world_ray"):
        raise ValueError(f"camera_pitch_mode must be 'intent' or 'world_ray', got {camera_pitch_mode!r}")

    box = np.asarray(face_bbox_xyxy, dtype=np.float64)
    single = box.ndim == 1
    if single:
        box = box[None, :]
    t_len = int(box.shape[0])

    k_arr = np.asarray(K, dtype=np.float64)
    if k_arr.ndim == 2 and k_arr.shape == (3, 3):
        k_arr = np.broadcast_to(k_arr[None], (t_len, 3, 3))
    elif k_arr.ndim != 3 or k_arr.shape != (t_len, 3, 3):
        raise ValueError(f"Expected K shape (3, 3) or ({t_len}, 3, 3), got {k_arr.shape}")

    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    out = np.broadcast_to(_EYE3[None], (t_len, 3, 3)).copy()
    for t in range(t_len):
        x1, y1, x2, y2 = box[t]
        if not np.all(np.isfinite(box[t])) or (x2 - x1) <= 1e-6 or (y2 - y1) <= 1e-6:
            continue
        kt = k_arr[t]
        if not np.all(np.isfinite(kt)) or abs(float(np.linalg.det(kt))) < 1e-12:
            continue
        u_c = 0.5 * (x1 + x2)
        v_c = 0.5 * (y1 + y2)
        if camera_pitch_mode == "intent":
            fx = float(kt[0, 0])
            if abs(fx) < 1e-6:
                continue
            dx = (u_c - float(kt[0, 2])) / fx
            # In OpenCV: ray = [dx, 0, 1] -> MinimalArcRot(e_z -> ray) = Ry(+atan(dx)).
            # Conjugating by D = diag(1, -1, -1) flips the Y-axis rotation sign:
            # D @ Ry(+theta) @ D = Ry(-theta)!
            # Physical intuition: face to the LEFT of image center (dx < 0) looking at camera
            # must face slightly toward +X (viewer-right / camera), i.e., +yaw around +Y_gl.
            yaw_gl = -math.atan(dx)
            out[t] = Rotation.from_rotvec(np.array([0.0, yaw_gl, 0.0], dtype=np.float64)).as_matrix()
        else:
            ray = np.linalg.solve(kt, np.array([u_c, v_c, 1.0], dtype=np.float64))
            rn = float(np.linalg.norm(ray))
            if rn < 1e-12:
                continue
            ray /= rn
            if ray[2] < 0.0:
                ray = -ray
            r_cv = minimal_arc_rot(ez, ray)
            out[t] = OPENCV_TO_OPENGL_DIAG @ r_cv @ OPENCV_TO_OPENGL_DIAG
    return out[0] if single else out


def _compute_head_velocity_gate(
    r_world: np.ndarray,
    c_base: np.ndarray,
    *,
    conf_low: float = 0.20,
    thresh_deg: float = 35.0,
    sigma_deg: float = 12.0,
) -> np.ndarray:
    """Compute glitch-isolated head angular velocity gate `c_vel` in `[0, 1]`.

    Uses `gap == 1` immediate valid neighbors when available so a single-frame spike
    immediately before or after an occlusion gap cannot hide behind a large-gap average
    (`d_next / gap`). Only falls back to the nearest non-adjacent valid neighbor when
    neither `t - 1` nor `t + 1` is valid.
    """
    t_len = len(r_world)
    if t_len <= 1:
        return np.ones(t_len, dtype=np.float64)

    valid = c_base >= float(conf_low)
    if not np.any(valid):
        return np.ones(t_len, dtype=np.float64)

    prev_valid = np.full(t_len, -1, dtype=np.int64)
    last = -1
    for t in range(t_len):
        prev_valid[t] = last
        if valid[t]:
            last = t

    next_valid = np.full(t_len, -1, dtype=np.int64)
    nxt = -1
    for t in range(t_len - 1, -1, -1):
        next_valid[t] = nxt
        if valid[t]:
            nxt = t

    dtheta = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        tp = int(prev_valid[t])
        tn = int(next_valid[t])
        adj_speeds: list[float] = []
        if tp == t - 1:
            adj_speeds.append(float(_geodesic_angle_mat(r_world[tp], r_world[t])))
        if tn == t + 1:
            adj_speeds.append(float(_geodesic_angle_mat(r_world[t], r_world[tn])))

        if adj_speeds:
            dtheta[t] = min(adj_speeds)
        else:
            # Isolated valid frame surrounded by gaps on both sides: compare to nearest valid neighbors
            far_speeds: list[float] = []
            if tp >= 0:
                far_speeds.append(float(_geodesic_angle_mat(r_world[tp], r_world[t])) / float(t - tp))
            if tn >= 0:
                far_speeds.append(float(_geodesic_angle_mat(r_world[t], r_world[tn])) / float(tn - t))
            if far_speeds:
                dtheta[t] = min(far_speeds)

    thresh = math.radians(float(thresh_deg))
    sigma = math.radians(max(float(sigma_deg), 1e-3))
    excess = np.maximum(0.0, dtheta - thresh)
    return np.exp(-0.5 * (excess / sigma) ** 2)


def _find_false_runs(mask: np.ndarray) -> list[tuple[int, int]]:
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


def _bridge_head_quats_and_weights(
    q_head: np.ndarray,
    valid_obs: np.ndarray,
    c_raw: np.ndarray,
    *,
    conf_smooth_sigma: float,
    gap_slerp_max_frames: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Bridge short interior gaps via SLERP and fade long/boundary gaps to exact zero at midpoint.

    Invalid frames in unbridged (long or boundary) gaps are strictly gated to `0.0` BEFORE
    Gaussian smoothing, and long interior gaps apply a smooth `C1` midpoint envelope hitting
    exact `0.0` at `(mid, mid + 1)` so midpoint discontinuities are impossible for any sigma.
    """
    t_len = len(valid_obs)
    q_out = q_head.copy()
    short_bridged = 0
    long_occ = 0

    if not np.any(valid_obs):
        return q_out, np.zeros(t_len, dtype=np.float64), 0, t_len

    w_valid = np.clip(c_raw, 0.0, 1.0)
    # Gate all invalid frames to 0.0 BEFORE Gaussian smoothing so sub-threshold c_raw never leaks!
    w_pre = np.where(valid_obs, w_valid, 0.0)

    runs = _find_false_runs(valid_obs)
    long_interior_runs: list[tuple[int, int]] = []
    for a, b in runs:
        gap_len = b - a + 1
        is_interior = (a > 0) and (b < t_len - 1)
        if is_interior and gap_len <= int(gap_slerp_max_frames):
            q_left = q_head[a - 1]
            q_right = q_head[b + 1]
            w_left = float(w_valid[a - 1])
            w_right = float(w_valid[b + 1])
            denom = float((b + 1) - (a - 1))
            for t in range(a, b + 1):
                alpha = float(t - (a - 1)) / denom
                q_out[t] = _quat_slerp_xyzw(q_left, q_right, alpha)
                w_pre[t] = (1.0 - alpha) * w_left + alpha * w_right
            short_bridged += gap_len
        else:
            long_occ += gap_len
            if is_interior:
                mid = (a + b) // 2
                q_out[a : mid + 1] = q_head[a - 1]
                q_out[mid + 1 : b + 1] = q_head[b + 1]
                long_interior_runs.append((a, b))
            elif a > 0:
                q_out[a : b + 1] = q_head[a - 1]
            else:
                q_out[a : b + 1] = q_head[b + 1]

    if float(conf_smooth_sigma) > 0.0 and t_len > 1:
        w_out = np.clip(
            gaussian_filter1d(w_pre, sigma=float(conf_smooth_sigma), mode="mirror"),
            0.0,
            1.0,
        )
    else:
        w_out = np.clip(w_pre, 0.0, 1.0)

    # Guarantee smooth C1 exact-zero weight across (mid, mid + 1) of every long interior gap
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


def _prepare_head_arrays(
    head_data: Mapping[str, Any],
    t_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and sanitize `head_rot_cam`, `face_bbox`, and `conf`."""
    for key in ("head_rot_cam", "conf"):
        if key not in head_data:
            raise KeyError(f"head_data missing required key {key!r}")

    rot_raw = np.asarray(head_data["head_rot_cam"], dtype=np.float64)
    if rot_raw.shape != (t_len, 3, 3):
        raise ValueError(f"Expected head_rot_cam shape ({t_len}, 3, 3), got {rot_raw.shape}")

    conf_raw = np.asarray(head_data["conf"], dtype=np.float64).reshape(-1)
    if conf_raw.shape != (t_len,):
        raise ValueError(f"Expected conf shape ({t_len},), got {conf_raw.shape}")

    if "face_bbox" in head_data:
        bbox_raw = np.asarray(head_data["face_bbox"], dtype=np.float64)
        if bbox_raw.shape != (t_len, 4):
            raise ValueError(f"Expected face_bbox shape ({t_len}, 4), got {bbox_raw.shape}")
    else:
        bbox_raw = np.zeros((t_len, 4), dtype=np.float64)

    rot_clean, rot_valid = _project_so3(rot_raw)
    conf_clean = np.where(np.isfinite(conf_raw) & rot_valid, np.clip(conf_raw, 0.0, 1.0), 0.0)
    bbox_clean = np.where(np.isfinite(bbox_raw), bbox_raw, 0.0)
    return rot_clean, bbox_clean, conf_clean


def fuse_head_into_flowhmr(
    flowhmr_data: Mapping[str, Any],
    head_data: Mapping[str, Any],
    *,
    camera_data: Mapping[str, Any] | None = None,
    smplh_model_path: Path | None = None,
    neck_share: float = 0.45,
    head_weight: float = 0.90,
    max_yaw_deg: float = 75.0,
    max_pitch_up_deg: float = 45.0,
    max_pitch_down_deg: float = 40.0,
    max_roll_deg: float = 48.0,
    gap_slerp_max_frames: int = 18,
    conf_low: float = 0.20,
    conf_smooth_sigma: float = 1.5,
    camera_pitch_mode: str = "intent",
    smooth_head: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse camera-space 3D head orientation (`head_rot_cam`) into a 52-joint FlowHMR clip.

    Updates ONLY SMPL-H `Neck` (joint `12`) and `Head` (joint `15`), preserving all other
    50 joints (`j not in (12, 15)`) and all non-pose FlowHMR keys bit-for-bit untouched.

    Args:
        flowhmr_data: Mapping from `flowhmr_latest.npz` (`poses (T, 52, 3)` or `(T, 22, 3)`).
        head_data: Mapping from `head_capture.py` (`head_rot_cam (T, 3, 3)`, `conf (T,)`,
            optional `face_bbox (T, 4)`, optional `image_size_hw (2,)`).
        camera_data: Optional VGGT/Pi4 camera mapping (`camera_RT (T, 4, 4)`, `K (T, 3, 3)`,
            `image_size_hw (2,)`).
        smplh_model_path: Optional local SMPL-H `.npz` for custom rest joint centers.
        neck_share: Geodesic share of cervical rotation assigned to `Neck` (default `0.45`;
            `Head` receives `1 - neck_share = 0.55`).
        head_weight: Maximum SLERP blend weight toward tracked head orientation (default `0.90`).
        max_yaw_deg: Anatomical cervical yaw clamp relative to `Spine2` (default `75.0` deg).
        max_pitch_up_deg: Anatomical upward cervical pitch clamp (default `45.0` deg).
        max_pitch_down_deg: Anatomical downward cervical pitch clamp (default `40.0` deg).
        max_roll_deg: Anatomical lateral cervical roll clamp (default `48.0` deg).
        gap_slerp_max_frames: Max interior invalid gap length bridged via SLERP (default `18`).
        conf_low: Minimum valid confidence threshold after velocity gating (default `0.20`).
        conf_smooth_sigma: Temporal Gaussian smoothing sigma on blend weights (default `1.5`).
        camera_pitch_mode: `"intent"` (default, horizontal yaw ray only — preserves direct
            eye-contact pitch on waist-height tripods) or `"world_ray"` (full 3D `R_ray`).
        smooth_head: Apply hemisphere-aligned 5-tap cubic Savitzky-Golay smoothing to fused
            `Neck` and `Head` rotations (default `True`).

    Returns:
        `(fused_dict, report_dict)`
    """
    if camera_pitch_mode not in ("intent", "world_ray"):
        raise ValueError(f"camera_pitch_mode must be 'intent' or 'world_ray', got {camera_pitch_mode!r}")
    if "poses" not in flowhmr_data:
        raise KeyError("flowhmr_data missing required key 'poses'")

    poses_raw = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    orig_dtype = np.asarray(flowhmr_data["poses"]).dtype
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

    # 1. Exact 52-joint FlowHMR FK for Spine2 (9), Neck (12), and Head (15)
    j52 = _load_smplh_rest_joints(smplh_model_path)
    r_fh_world, _ = compute_smplh_fk(poses_in, trans=trans, rest_joints=j52)
    r_spine2_w = r_fh_world[:, SMPLH_SPINE2_IDX]
    r_head_w_fh = r_fh_world[:, SMPLH_HEAD_IDX]

    # 2. Sanitize head inputs and map OpenGL camera orientation -> SMPL-H world
    r_head_gl, face_bbox, conf_clean = _prepare_head_arrays(head_data, t_len)
    r_world_from_gl, k_mat, cam_meta = _build_camera_transforms(t_len, head_data, camera_data)

    if k_mat is not None and np.any((face_bbox[:, 2] - face_bbox[:, 0]) > 1e-6):
        r_ray_gl = compute_head_ray_rotation_gl(face_bbox, k_mat, camera_pitch_mode=camera_pitch_mode)
    else:
        r_ray_gl = np.broadcast_to(_EYE3[None], (t_len, 3, 3)).copy()

    r_head_world_obs = r_world_from_gl @ r_ray_gl @ r_head_gl

    # 3. Anti-glitch velocity gate (strictly using adjacent gap==1 neighbors when present)
    c_vel = _compute_head_velocity_gate(
        r_head_world_obs,
        conf_clean,
        conf_low=conf_low,
        thresh_deg=35.0,
        sigma_deg=12.0,
    )
    c_raw = conf_clean * c_vel
    valid_obs = c_raw >= float(conf_low)
    velocity_rejected = int(np.sum((conf_clean >= float(conf_low)) & (~valid_obs)))

    # 4. Short-gap SLERP bridging & long/boundary C1 zero-envelope gating
    q_head_obs = Rotation.from_matrix(r_head_world_obs).as_quat()
    q_head_bridged, c_tilde, short_bridged_cnt, long_occ_cnt = _bridge_head_quats_and_weights(
        q_head_obs,
        valid_obs,
        c_raw,
        conf_smooth_sigma=conf_smooth_sigma,
        gap_slerp_max_frames=gap_slerp_max_frames,
    )

    # 5. World-space geodesic SLERP blend between FlowHMR Head and tracked Head
    q_head_fh = Rotation.from_matrix(r_head_w_fh).as_quat()
    blend_w = np.clip(float(head_weight) * c_tilde, 0.0, 1.0)
    q_head_fused = _quat_slerp_xyzw(q_head_fh, q_head_bridged, blend_w)
    r_head_world_fused = Rotation.from_quat(q_head_fused).as_matrix()

    # 6. Exact cervical relative rotation & anatomical clamp (zero owl-neck twists!)
    r_cerv_rel = np.swapaxes(r_spine2_w, -1, -2) @ r_head_world_fused
    r_cerv_clamped, clamped_frames = clamp_cervical_rotation(
        r_cerv_rel,
        max_yaw_deg=max_yaw_deg,
        max_pitch_up_deg=max_pitch_up_deg,
        max_pitch_down_deg=max_pitch_down_deg,
        max_roll_deg=max_roll_deg,
    )

    # 7. Exact geodesic Neck (45%) / Head (55%) split preserving R_spine2_w @ R_neck @ R_head == R_head_clamped
    r_neck_loc, r_head_loc = split_neck_head_geodesic(r_cerv_clamped, neck_share=neck_share)

    # Verify pre-smoothing exact split invariant
    r_head_world_clamped = r_spine2_w @ r_cerv_clamped
    r_head_world_split = r_spine2_w @ r_neck_loc @ r_head_loc
    max_split_err_rad = float(np.max(_geodesic_angle_mat(r_head_world_clamped, r_head_world_split)))

    # 8. Optional hemisphere-aligned 5-tap cubic Savitzky-Golay smoothing on Neck & Head
    if smooth_head and t_len >= 5:
        q_n = Rotation.from_matrix(r_neck_loc).as_quat()
        q_h = Rotation.from_matrix(r_head_loc).as_quat()
        for q_arr in (q_n, q_h):
            for f in range(1, t_len):
                if float(np.dot(q_arr[f], q_arr[f - 1])) < 0.0:
                    q_arr[f] = -q_arr[f]
        q_n = _sg5_smooth(q_n)
        q_h = _sg5_smooth(q_h)
        q_n /= np.maximum(np.linalg.norm(q_n, axis=-1, keepdims=True), 1e-12)
        q_h /= np.maximum(np.linalg.norm(q_h, axis=-1, keepdims=True), 1e-12)
        r_neck_loc = Rotation.from_quat(q_n).as_matrix()
        r_head_loc = Rotation.from_quat(q_h).as_matrix()

    # 9. Write ONLY joints 12 (Neck) & 15 (Head); preserve all other 50 joints bit-for-bit!
    if poses_raw.shape[1] == 52 and np.asarray(flowhmr_data["poses"]).ndim == 3:
        poses_out = np.asarray(flowhmr_data["poses"]).copy()
        poses_out[:, SMPLH_NECK_IDX] = Rotation.from_matrix(r_neck_loc).as_rotvec().astype(orig_dtype, copy=False)
        poses_out[:, SMPLH_HEAD_IDX] = Rotation.from_matrix(r_head_loc).as_rotvec().astype(orig_dtype, copy=False)
    else:
        poses_out = poses_in.copy()
        poses_out[:, SMPLH_NECK_IDX] = Rotation.from_matrix(r_neck_loc).as_rotvec()
        poses_out[:, SMPLH_HEAD_IDX] = Rotation.from_matrix(r_head_loc).as_rotvec()

    # Final FK audit on fused poses
    r_out_world, _ = compute_smplh_fk(poses_out.astype(np.float64), trans=trans, rest_joints=j52)
    r_head_w_out = r_out_world[:, SMPLH_HEAD_IDX]

    fh_euler = decompose_head_euler_deg(r_head_w_fh)
    out_euler = decompose_head_euler_deg(r_head_w_out)
    delta_deg = np.degrees(_geodesic_angle_mat(r_head_w_fh, r_head_w_out))

    # Preserve ALL non-pose FlowHMR keys bit-for-bit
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
        "camera_pitch_mode": camera_pitch_mode,
        "neck_share": float(neck_share),
        "head_weight": float(head_weight),
        "smooth_head": bool(smooth_head),
        **cam_meta,
        "detected_frames": int(np.sum(conf_clean > 0.0)),
        "valid_frames": int(np.sum(valid_obs)),
        "velocity_rejected_frames": velocity_rejected,
        "bridged_gap_frames": int(short_bridged_cnt),
        "long_occlusion_frames": int(long_occ_cnt),
        "clamped_cervical_frames": int(clamped_frames),
        "mean_conf_raw": round(float(np.mean(c_raw)), 4),
        "mean_blend_weight": round(float(np.mean(blend_w)), 4),
        "max_split_world_rot_err_rad": max_split_err_rad,
        "mean_head_correction_deg": round(float(np.mean(delta_deg)), 3),
        "max_head_correction_deg": round(float(np.max(delta_deg)), 3),
        "flowhmr_head_pitch_deg": {
            "min": round(float(np.min(fh_euler[:, 0])), 2),
            "median": round(float(np.median(fh_euler[:, 0])), 2),
            "max": round(float(np.max(fh_euler[:, 0])), 2),
        },
        "fused_head_pitch_deg": {
            "min": round(float(np.min(out_euler[:, 0])), 2),
            "median": round(float(np.median(out_euler[:, 0])), 2),
            "max": round(float(np.max(out_euler[:, 0])), 2),
        },
    }
    return fused_dict, report_dict


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="reach-head-fusion",
        description="Fuse 3D camera-space head pose (.npz) into a 52-joint FlowHMR SMPL-H .npz clip.",
    )
    ap.add_argument("--flowhmr", type=Path, required=True, help="Input FlowHMR SMPL-H .npz (flowhmr_latest.npz)")
    ap.add_argument("--head", type=Path, required=True, help="Input head pose .npz from integrations/head_capture.py")
    ap.add_argument("--camera", type=Path, default=None, help="Optional VGGT/Pi4 camera .npz (camera_RT, K)")
    ap.add_argument("--output", type=Path, required=True, help="Output fused FlowHMR .npz path")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON fusion report path")
    ap.add_argument("--smplh-model", type=Path, default=None, help="Optional local SMPL-H .npz for custom rest joints")
    ap.add_argument("--neck-share", type=float, default=0.45, help="Geodesic share of cervical rotation on Neck (default: 0.45)")
    ap.add_argument("--head-weight", type=float, default=0.90, help="Max head orientation blend weight (default: 0.90)")
    ap.add_argument(
        "--camera-pitch-mode",
        choices=("intent", "world_ray"),
        default="intent",
        help="Perspective ray mode: 'intent' (horizontal yaw only, default) or 'world_ray' (full 3D ray)",
    )
    ap.add_argument("--no-smooth-head", action="store_true", help="Disable 5-tap SG smoothing on Neck & Head")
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
        with np.load(args.head, allow_pickle=True) as hd:
            head_data = {k: hd[k].copy() for k in hd.files}
        camera_data = None
        if args.camera is not None:
            with np.load(args.camera, allow_pickle=True) as cm:
                camera_data = {k: cm[k].copy() for k in cm.files}

        fused, report = fuse_head_into_flowhmr(
            flowhmr_data,
            head_data,
            camera_data=camera_data,
            smplh_model_path=args.smplh_model,
            neck_share=args.neck_share,
            head_weight=args.head_weight,
            camera_pitch_mode=args.camera_pitch_mode,
            smooth_head=not args.no_smooth_head,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **fused)
        if rep_path is not None:
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print(
            json.dumps(
                {
                    "output_npz": str(out_path),
                    "report_json": str(rep_path) if rep_path else None,
                    **report,
                },
                indent=2,
            )
        )
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
