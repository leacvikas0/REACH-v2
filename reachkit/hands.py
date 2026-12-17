"""10-finger anatomical angle extraction, gesture prototypes, and bilateral rig chirality math.

Unified 5x4 convention across `extract_hand_angles_3d`, `HAND_GESTURES`, `bilateral_finger_rig_rotations`,
and `reachkit.intent`:
  - Rows: `[Thumb, Index, Middle, Ring, Pinky]`
  - Finger cols (rows 1..4): `[mcp_curl, pip_curl, dip_curl, splay_rad]`
    - `curl >= 0`: positive bends palmward (`0 = straight`, `~1.5 = tight fist`); backward hyperextension clamps to `0`.
    - `splay_rad`: positive fans toward Thumb (radial), negative fans toward Pinky (ulnar).
  - Thumb cols (row 0): `[opp_curl_Z, ip1_curl, ip2_curl, fold_twist_Y]`
    - `fold_twist_Y`: positive (`+0.94`) folds thumb INWARD across the palm (fist/pinch);
      negative (`-0.12`) opens/splays thumb OUTWARD away from palm.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

FINGER_ORDER: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")

FINGER_IDXS: dict[str, tuple[int, int, int, int]] = {
    "Thumb": (1, 2, 3, 4),
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}

FINGER_RGB: dict[str, tuple[int, int, int]] = {
    "Thumb": (245, 40, 36),    # Red
    "Index": (250, 220, 26),   # Yellow
    "Middle": (36, 220, 60),   # Green
    "Ring": (26, 210, 245),    # Cyan
    "Pinky": (240, 46, 225),   # Magenta
    "Palm": (245, 245, 245),   # White
}

HAND_GESTURES: dict[str, np.ndarray] = {
    "relaxed": np.array(
        [
            [0.22, 0.15, 0.12, 0.18],
            [0.18, 0.22, 0.14, 0.08],
            [0.24, 0.28, 0.18, 0.00],
            [0.32, 0.36, 0.22, -0.06],
            [0.40, 0.42, 0.26, -0.14],
        ],
        dtype=np.float64,
    ),
    "open_splay": np.array(
        [
            [0.10, 0.06, 0.05, -0.12],
            [-0.06, 0.04, 0.02, 0.22],
            [-0.06, 0.04, 0.02, 0.04],
            [-0.06, 0.04, 0.02, -0.14],
            [-0.06, 0.06, 0.04, -0.30],
        ],
        dtype=np.float64,
    ),
    "peekaboo_spread": np.array(
        [
            [0.34, 0.20, 0.14, 0.20],
            [0.22, 0.26, 0.16, 0.20],
            [0.18, 0.22, 0.14, 0.04],
            [0.24, 0.28, 0.18, -0.12],
            [0.32, 0.34, 0.22, -0.26],
        ],
        dtype=np.float64,
    ),
    "index_point": np.array(
        [
            [0.86, 0.56, 0.46, 0.96],
            [-0.04, 0.02, 0.02, 0.06],
            [1.36, 1.56, 1.16, -0.02],
            [1.40, 1.60, 1.18, -0.10],
            [1.42, 1.62, 1.20, -0.18],
        ],
        dtype=np.float64,
    ),
    "cheek_L_frame": np.array(
        [
            [0.14, 0.06, 0.04, -0.14],
            [-0.04, 0.02, 0.02, 0.14],
            [1.34, 1.54, 1.14, -0.04],
            [1.38, 1.58, 1.16, -0.12],
            [1.40, 1.60, 1.18, -0.20],
        ],
        dtype=np.float64,
    ),
    "peace": np.array(
        [
            [0.88, 0.56, 0.46, 0.98],
            [-0.04, 0.02, 0.02, 0.20],
            [-0.04, 0.02, 0.02, -0.16],
            [1.38, 1.58, 1.18, -0.12],
            [1.42, 1.62, 1.20, -0.20],
        ],
        dtype=np.float64,
    ),
    "fist": np.array(
        [
            [0.72, 0.45, 0.45, 0.84],
            [1.34, 1.54, 1.14, 0.02],
            [1.36, 1.56, 1.16, 0.00],
            [1.38, 1.58, 1.18, -0.04],
            [1.40, 1.60, 1.20, -0.08],
        ],
        dtype=np.float64,
    ),
    "pinch": np.array(
        [
            [0.58, 0.42, 0.36, 0.98],
            [0.98, 1.18, 0.82, 0.12],
            [0.14, 0.16, 0.10, -0.02],
            [0.14, 0.16, 0.12, -0.14],
            [0.14, 0.16, 0.14, -0.26],
        ],
        dtype=np.float64,
    ),
}


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    un, vn = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if un < 1e-7 or vn < 1e-7:
        return 0.0
    return math.acos(float(np.clip(np.dot(u, v) / (un * vn), -1.0, 1.0)))


def extract_hand_angles_3d(landmarks_21x3: np.ndarray, is_right: bool) -> np.ndarray:
    """Convert 21x3 MediaPipe-order 3D world landmarks into unified 5x4 anatomical angles (radians).

    Coordinate convention (right-handed 3D world coordinates where `palm_fwd = middle_mcp - wrist`,
    `palm_rad = index_mcp - pinky_mcp`):
      - Right hand: `palm_nrm = cross(palm_rad, palm_fwd)` points out of the palm face (palmar).
      - Left hand:  `palm_nrm = cross(palm_fwd, palm_rad)` points out of the palm face (palmar).
    Signed palmar projection separates true palmward MCP curl (`> 0`) from dorsal hyperextension (`0`),
    and Thumb col 3 outputs canonical `fold_twist_Y` (`> 0` folded across palm, `< 0` splayed wide)
    matching `HAND_GESTURES` and `bilateral_finger_rig_rotations` directly without hidden sign flips.
    """
    wl = np.asarray(landmarks_21x3, dtype=np.float64)
    if wl.shape != (21, 3):
        raise ValueError(f"Expected landmarks of shape (21, 3), got {wl.shape}")

    w = wl[0]
    p_idx, p_mid, p_pnk = wl[5], wl[9], wl[17]
    palm_fwd = p_mid - w
    palm_fwd /= max(float(np.linalg.norm(palm_fwd)), 1e-6)
    palm_rad = p_idx - p_pnk
    palm_rad -= np.dot(palm_rad, palm_fwd) * palm_fwd
    palm_rad /= max(float(np.linalg.norm(palm_rad)), 1e-6)
    palm_nrm = np.cross(palm_rad, palm_fwd) if is_right else np.cross(palm_fwd, palm_rad)
    palm_nrm /= max(float(np.linalg.norm(palm_nrm)), 1e-6)

    out = np.zeros((5, 4), dtype=np.float64)
    for fi, fname in enumerate(FINGER_ORDER):
        i0, i1, i2, i3 = FINGER_IDXS[fname]
        v0 = wl[i0] - w
        v1 = wl[i1] - wl[i0]
        v2 = wl[i2] - wl[i1]
        v3 = wl[i3] - wl[i2]

        if fname == "Thumb":
            t_dir = wl[i3] - wl[i0]
            t_dir /= max(float(np.linalg.norm(t_dir)), 1e-6)
            opp_fwd = float(np.clip(_angle_between(v0, v1) * 0.9, 0.0, 1.1))
            ip1 = float(np.clip(_angle_between(v1, v2), 0.0, 1.3))
            ip2 = float(np.clip(_angle_between(v2, v3), 0.0, 1.2))
            # Unified fold_twist_Y: positive when thumb folds inward across palm (low rad_dot / high palmar dot),
            # negative when thumb splays outward radially (high rad_dot).
            rad_dot = float(np.dot(t_dir, palm_rad))
            palmar_dot = max(0.0, float(np.dot(t_dir, palm_nrm)))
            fold_y = float(np.clip((0.52 - rad_dot) * 1.15 + 0.35 * palmar_dot, -0.30, 1.05))
            out[fi] = [opp_fwd, ip1, ip2, fold_y]
        else:
            # Signed sagittal-plane projection: curling toward palm_nrm yields positive MCP curl,
            # while dorsal hyperextension (v1_n < 0) clamps cleanly to 0.0.
            v1_f = float(np.dot(v1, palm_fwd))
            v1_n = float(np.dot(v1, palm_nrm))
            mcp_curl = float(np.clip(math.atan2(v1_n, max(1e-6, v1_f)), 0.0, 1.5))
            pip_curl = float(np.clip(_angle_between(v1, v2), 0.0, 1.6))
            dip_curl = float(np.clip(_angle_between(v2, v3), 0.0, 1.3))
            v1_u = v1 / max(float(np.linalg.norm(v1)), 1e-6)
            splay = float(
                np.clip(
                    math.atan2(float(np.dot(v1_u, palm_rad)), max(0.25, float(np.dot(v1_u, palm_fwd)))),
                    -0.45,
                    0.45,
                )
            )
            out[fi] = [mcp_curl, pip_curl, dip_curl, splay]
    return out


def bilateral_finger_rig_rotations(
    angles_5x4: np.ndarray,
    side: Literal["Left", "Right"],
) -> dict[str, list[tuple[tuple[float, float, float], float]]]:
    """Map canonical 5x4 anatomical hand angles to signed rig-space `(axis_xyz, angle_rad)` ops.

    Operations in each returned list are composed via left-multiplication (`q = rot(ax, ang) @ q`),
    so `ops[0]` is applied FIRST in rest space and `ops[-1]` is applied LAST (outermost):
      - For `Thumb1`: apply `Z_RIG` palmar swing first (`-sgn * opp`), then `X_RIG` CMC adduction
        (`-sgn * 0.48 * fold`), then `Y_RIG` palmar fold LAST (`+fold`), wrapping the thumb forward
        across the palm onto Index/Middle rather than backward toward the wrist cuff.
      - For `Thumb2`/`Thumb3`: apply `Z_RIG` curl first (`-sgn * ip`), then coupled `Y_RIG` palmar
        wrap (`+0.50 * max(0, fold)` / `+0.40 * max(0, fold)`).

    For a `+X`-facing T-pose rig where BOTH palms face `+X_RIG` and BOTH radial thumbs
    point `+Z_RIG`, while fingers extend `+Y_RIG` (Left) vs `-Y_RIG` (Right):
      - `Z_RIG` finger curl is ODD under L/R mirror (`-sgn * curl`).
      - `X_RIG` finger splay is ODD under L/R mirror (`+sgn * splay`).
      - `Y_RIG` thumb opposition (`+Z -> +X` palmward fold) is EVEN (`+fold` on BOTH hands!).
    """
    if side not in ("Left", "Right"):
        raise ValueError(f"side must be 'Left' or 'Right', got {side!r}")
    sgn = 1.0 if side == "Left" else -1.0
    ang = np.asarray(angles_5x4, dtype=np.float64)
    if ang.shape != (5, 4):
        raise ValueError(f"Expected angles of shape (5, 4), got {ang.shape}")

    x_rig = (1.0, 0.0, 0.0)
    y_rig = (0.0, 1.0, 0.0)
    z_rig = (0.0, 0.0, 1.0)

    ops: dict[str, list[tuple[tuple[float, float, float], float]]] = {}
    t_opp, t_ip1, t_ip2, t_fold = [float(x) for x in ang[0]]
    t_pos = max(0.0, t_fold)
    ops[f"mixamorig:{side}HandThumb1"] = [
        (z_rig, -sgn * t_opp),
        (x_rig, -sgn * (0.48 * t_fold)),
        (y_rig, t_fold),
    ]
    ops[f"mixamorig:{side}HandThumb2"] = [(z_rig, -sgn * t_ip1), (y_rig, 0.50 * t_pos)]
    ops[f"mixamorig:{side}HandThumb3"] = [(z_rig, -sgn * t_ip2), (y_rig, 0.40 * t_pos)]

    for fi, fname in enumerate(FINGER_ORDER[1:], start=1):
        mcp, pip, dip, splay = [float(x) for x in ang[fi]]
        ops[f"mixamorig:{side}Hand{fname}1"] = [(z_rig, -sgn * mcp), (x_rig, sgn * splay)]
        ops[f"mixamorig:{side}Hand{fname}2"] = [(z_rig, -sgn * pip)]
        ops[f"mixamorig:{side}Hand{fname}3"] = [(z_rig, -sgn * dip)]
    return ops
