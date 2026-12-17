"""Stage-1B Local CPU Cropped-ROI 3D Head & Gaze Extractor via MediaPipe FaceLandmarker.

Extracts clean per-frame 3D head orientation matrices (`head_rot_cam (T, 3, 3)` in
OpenGL / SMPL-H camera-facing convention: `+X` actor-left / viewer-right, `+Y` up,
`+Z` forward toward camera) from full-body videos at $0 GPU cost on CPU.

Features:
  - Person-bbox upper-head ROI auto-crop (`--bbox *_bbox.npz`) for full-body videos
    where full-frame MediaPipe FaceLandmarker fails completely, with tracked-face
    fallback when raised arms temporarily shift the person bbox top edge.
  - Standalone temporal face-track fallback when `--bbox` is omitted (coarse
    multi-window scan on first/lost frames, then 2.6x previous-face tracking).
  - SVD nearest-SO(3) matrix sanitization (`det = +1`, zero NaNs) and calibrated
    geometric/visibility confidence `conf (T,)` in `[0, 1]`.
  - Optional 4x4 16-frame `--debug-sheet` PNG rendering face bbox, projected 3D RGB
    head-pose axes (`Red=Left, Green=Up, Blue=Gaze`) on the nose, and `(P, Y, R, c)`.
  - Lazy `cv2` / `mediapipe` imports so pure geometric helpers stay cleanly importable
    in lightweight environments without vision dependencies.

Usage:
  python integrations/head_capture.py \\
    --video runs/mina_muslin/flowhmr/mina_muslin/mina_muslin_30fps.mp4 \\
    --bbox runs/mina_muslin/flowhmr/mina_muslin/mina_muslin_bbox.npz \\
    --output runs/ablation_v2/stage1b_head_pose/muslin_head_pose.npz \\
    --debug-sheet runs/ablation_v2/stage1b_head_pose/muslin_head_debug.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Official Google MediaPipe FaceLandmarker float16 task bundle (~3.7 MB)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
FACE_LANDMARKER_SHA256 = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

# Canonical MediaPipe FaceMesh landmark indices
LM_NOSE_TIP = 1
LM_FOREHEAD_TOP = 10
LM_RIGHT_EYE_OUTER = 33
LM_CHIN = 152
LM_LEFT_EYE_OUTER = 263

_EYE3 = np.eye(3, dtype=np.float64)


def resolve_default_model_path() -> Path:
    """Return user-agnostic default cache path for `face_landmarker.task`."""
    return Path.home() / ".cache" / "reach" / "face_landmarker.task"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_face_landmarker_model(
    model_path: Path | None = None,
    *,
    verify_sha256: bool = False,
    expected_sha256: str = FACE_LANDMARKER_SHA256,
    url: str = FACE_LANDMARKER_URL,
) -> Path:
    """Ensure Google's official `face_landmarker.task` exists locally (atomic download)."""
    dst = resolve_default_model_path() if model_path is None else Path(model_path)
    if not dst.is_file() or dst.stat().st_size < 1_000_000:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".download")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < 1_000_000:
                raise RuntimeError(
                    f"Downloaded face_landmarker.task is unexpectedly small ({tmp.stat().st_size} bytes)"
                )
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    if verify_sha256:
        got = sha256_file(dst)
        if got.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA256 mismatch for {dst}: expected {expected_sha256}, got {got}"
            )
    return dst


def project_nearest_so3(mat: np.ndarray) -> tuple[np.ndarray, bool]:
    """Project a `(3, 3)` matrix onto nearest proper rotation `SO(3)` (`det = +1`).

    Returns `(R_clean, is_valid)` where `is_valid` is False if non-finite,
    singular/sheared outside `[0.5, 1.5]`, or negatively oriented (`det <= 0.5`).
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return _EYE3.copy(), False
    u, s, vt = np.linalg.svd(arr)
    det_raw = float(np.linalg.det(arr))
    if float(s[-1]) <= 0.5 or float(s[0]) >= 1.5 or det_raw <= 0.5:
        return _EYE3.copy(), False
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u = u.copy()
        u[:, -1] *= -1.0
        r = u @ vt
    return r, True


def rotmat_to_head_euler_deg(rotmat: np.ndarray) -> tuple[float, float, float]:
    """Extract intuitive `(pitch_up_deg, yaw_left_deg, roll_ccw_deg)` from OpenGL/SMPL-H `R`.

    Coordinate convention (`+X` actor-left / viewer-right, `+Y` up, `+Z` toward camera):
      - `pitch_up_deg`: `+` chin up / looking up, `-` chin down / looking down (`-euler_X` of `YXZ`).
      - `yaw_left_deg`: `+` turned toward actor-left (viewer-right), `-` actor-right (viewer-left).
      - `roll_ccw_deg`: `+` head top tilted toward viewer-left (CCW on screen), `-` viewer-right (CW).
    """
    r = np.asarray(rotmat, dtype=np.float64)
    # Intrinsic YXZ factorization: R = Ry(yaw) @ Rx(pitch_x) @ Rz(roll)
    #   R[1, 2] = -sin(pitch_x)  =>  pitch_up = -pitch_x = asin(R[1, 2])
    sin_p_up = float(np.clip(r[1, 2], -1.0, 1.0))
    pitch_up = math.asin(sin_p_up)
    cos_p = math.cos(pitch_up)
    if abs(cos_p) > 1e-6:
        yaw = math.atan2(float(r[0, 2]), float(r[2, 2]))
        roll = math.atan2(float(r[1, 0]), float(r[1, 1]))
    else:
        yaw = math.atan2(-float(r[2, 0]), float(r[0, 0]))
        roll = 0.0
    return math.degrees(pitch_up), math.degrees(yaw), math.degrees(roll)


def compute_person_head_roi(person_bbox_xyxy: Sequence[float]) -> tuple[float, float, float]:
    """Compute square head crop `(cx, cy, side)` from upper ~42% of person `[x1, y1, x2, y2]`."""
    x1, y1, x2, y2 = (float(person_bbox_xyxy[0]), float(person_bbox_xyxy[1]), float(person_bbox_xyxy[2]), float(person_bbox_xyxy[3]))
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + 0.16 * bh
    side = max(0.36 * bh, 0.75 * bw, 96.0)
    return cx, cy, side


def compute_tracked_face_roi(
    face_bbox_xyxy: Sequence[float],
    *,
    expand: float = 2.6,
    min_side: float = 96.0,
) -> tuple[float, float, float]:
    """Compute square tracking ROI `(cx, cy, side)` centered on previous face bbox."""
    x1, y1, x2, y2 = (float(face_bbox_xyxy[0]), float(face_bbox_xyxy[1]), float(face_bbox_xyxy[2]), float(face_bbox_xyxy[3]))
    fw = max(0.0, x2 - x1)
    fh = max(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(float(expand) * max(fw, fh), float(min_side))
    return cx, cy, side


def coarse_scan_rois(img_h: int, img_w: int) -> list[tuple[float, float, float]]:
    """Return ordered `(cx, cy, side)` coarse search crops for standalone full-body videos."""
    h = float(img_h)
    w = float(img_w)
    side_u = max(0.55 * min(w, h), 96.0)
    side_s = max(0.38 * min(w, h), 96.0)
    return [
        (0.50 * w, 0.25 * h, side_u),
        (0.50 * w, 0.28 * h, side_s),
        (0.32 * w, 0.28 * h, side_u),
        (0.68 * w, 0.28 * h, side_u),
        (0.50 * w, 0.45 * h, side_u),
        (0.50 * w, 0.50 * h, max(w, h)),
    ]


def compute_face_confidence(
    rotmat: np.ndarray,
    face_bbox_xyxy: Sequence[float],
    *,
    eye_dist_px: float,
    forehead_chin_px: float,
    eye_vec_2d: tuple[float, float] | None = None,
    visibility_score: float | None = None,
    presence_score: float | None = None,
) -> float:
    """Compute calibrated `[0, 1]` head-pose confidence from landmark geometry, scale, and pose sanity.

    Combines:
      - Landmark visibility/presence when available (defaults cleanly to `1.0` if None).
      - Face bounding box pixel scale (`0` at `<= 18 px`, `1` at `>= 44 px`).
      - Inter-ocular (outer eye corner) pixel span (`0` at `<= 6 px`, `1` at `>= 20 px`).
      - Aspect-ratio and forehead-to-chin sanity (downweights hair-whip squashed boxes).
      - Rotation visibility (`gaze_z = R[2, 2]`, drops smoothly near extreme >75 deg profile)
        and uprightness (`R[1, 1]`, drops if inverted), plus 2D eye-axis orientation consistency.
    """
    r, ok = project_nearest_so3(rotmat)
    if not ok:
        return 0.0

    x1, y1, x2, y2 = (float(face_bbox_xyxy[0]), float(face_bbox_xyxy[1]), float(face_bbox_xyxy[2]), float(face_bbox_xyxy[3]))
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return 0.0
    fw = max(0.0, x2 - x1)
    fh = max(0.0, y2 - y1)
    box_px = max(fw, fh)
    if box_px <= 1e-3 or not math.isfinite(eye_dist_px) or eye_dist_px <= 0.0:
        return 0.0
    if not math.isfinite(forehead_chin_px) or forehead_chin_px <= 0.0:
        return 0.0

    # Consistency check: 2D eye vector (RightEye 33 -> LeftEye 263) must align positively with
    # projected OpenGL +X axis `(R[0, 0], -R[1, 0])` in image coordinates (+u right, +v down).
    if eye_vec_2d is not None:
        ex, ey = float(eye_vec_2d[0]), float(eye_vec_2d[1])
        proj_dot = ex * float(r[0, 0]) + ey * (-float(r[1, 0]))
        if proj_dot <= 0.0:
            return 0.0

    c_vis = 1.0
    if visibility_score is not None and math.isfinite(visibility_score):
        c_vis *= float(np.clip(visibility_score, 0.0, 1.0))
    if presence_score is not None and math.isfinite(presence_score):
        c_vis *= float(np.clip(presence_score, 0.0, 1.0))

    c_size = float(np.clip((box_px - 18.0) / 26.0, 0.0, 1.0))
    c_eye = float(np.clip((float(eye_dist_px) - 6.0) / 14.0, 0.0, 1.0))

    aspect = min(fw, fh) / max(box_px, 1e-6)
    c_aspect = float(np.clip((aspect - 0.35) / 0.35, 0.0, 1.0))
    c_fc = float(np.clip((float(forehead_chin_px) - 12.0) / 18.0, 0.0, 1.0))

    gaze_z = float(r[2, 2])
    up_y = float(r[1, 1])
    c_front = float(np.clip((gaze_z - 0.15) / 0.45, 0.0, 1.0))
    c_upright = float(np.clip((up_y + 0.15) / 0.55, 0.0, 1.0))

    return float(np.clip(c_vis * c_size * c_eye * c_aspect * c_fc * c_front * c_upright, 0.0, 1.0))


def _load_person_bboxes(bbox_path: Path, t_len: int) -> np.ndarray:
    """Load `(T, 4)` person bounding boxes from FlowHMR `*_bbox.npz`."""
    with np.load(bbox_path, allow_pickle=True) as z:
        arr = None
        for key in ("bbox", "bboxes", "person_bbox"):
            if key in z.files:
                arr = np.asarray(z[key], dtype=np.float64)
                break
        if arr is None:
            raise KeyError(
                f"No bbox key ('bbox'/'bboxes'/'person_bbox') found in {bbox_path}; keys={z.files}"
            )
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Expected bbox shape (T, 4), got {arr.shape}")
    arr = arr[:, :4]
    if len(arr) != t_len:
        if len(arr) > t_len:
            arr = arr[:t_len]
        else:
            pad = np.repeat(arr[-1:], t_len - len(arr), axis=0)
            arr = np.concatenate([arr, pad], axis=0)
    return arr


def _import_cv2() -> Any:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (`opencv-python`) is required to run head_capture.py on video files."
        ) from exc
    return cv2


def _import_mediapipe() -> tuple[Any, Any, Any]:
    try:
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_py  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision as mp_vis  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe (`mediapipe>=0.10`) is required to run head_capture.py on video files."
        ) from exc
    return mp, mp_py, mp_vis


def _extract_square_crop(
    cv2: Any,
    bgr: np.ndarray,
    cx: float,
    cy: float,
    side: float,
    crop_size: int = 320,
) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
    """Extract replicate-padded square RGB crop resized to `(crop_size, crop_size)`."""
    h_img, w_img = bgr.shape[:2]
    half = 0.5 * max(float(side), 16.0)
    rx0 = int(round(float(cx) - half))
    ry0 = int(round(float(cy) - half))
    rx1 = int(round(float(cx) + half))
    ry1 = int(round(float(cy) + half))
    if rx1 <= rx0:
        rx1 = rx0 + 16
    if ry1 <= ry0:
        ry1 = ry0 + 16

    ix0, iy0 = max(0, rx0), max(0, ry0)
    ix1, iy1 = min(w_img, rx1), min(h_img, ry1)
    if (ix1 - ix0) < 12 or (iy1 - iy0) < 12:
        return None, (rx0, ry0, rx1, ry1)

    sub = bgr[iy0:iy1, ix0:ix1]
    pad_l = max(0, -rx0)
    pad_r = max(0, rx1 - w_img)
    pad_t = max(0, -ry0)
    pad_b = max(0, ry1 - h_img)
    if pad_l or pad_r or pad_t or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

    interp = cv2.INTER_CUBIC if sub.shape[0] < crop_size else cv2.INTER_AREA
    resized = cv2.resize(sub, (crop_size, crop_size), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb, (rx0, ry0, rx1, ry1)


def _parse_face_detection(
    res: Any,
    roi_rect: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float]] | None:
    """Extract `(R_gl, face_bbox_xyxy, conf, nose_xy)` from a MediaPipe FaceLandmarkerResult."""
    if not res.facial_transformation_matrixes or not res.face_landmarks:
        return None

    m4 = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
    if m4.shape != (4, 4):
        return None
    r_gl, ok = project_nearest_so3(m4[:3, :3])
    if not ok:
        return None

    lms = res.face_landmarks[0]
    if len(lms) <= max(LM_NOSE_TIP, LM_FOREHEAD_TOP, LM_RIGHT_EYE_OUTER, LM_CHIN, LM_LEFT_EYE_OUTER):
        return None

    rx0, ry0, rx1, ry1 = roi_rect
    rw = float(rx1 - rx0)
    rh = float(ry1 - ry0)

    xs = [rx0 + float(lm.x) * rw for lm in lms]
    ys = [ry0 + float(lm.y) * rh for lm in lms]
    fbox = np.array([min(xs), min(ys), max(xs), max(ys)], dtype=np.float64)

    nose_xy = (rx0 + float(lms[LM_NOSE_TIP].x) * rw, ry0 + float(lms[LM_NOSE_TIP].y) * rh)

    ex = (float(lms[LM_LEFT_EYE_OUTER].x) - float(lms[LM_RIGHT_EYE_OUTER].x)) * rw
    ey = (float(lms[LM_LEFT_EYE_OUTER].y) - float(lms[LM_RIGHT_EYE_OUTER].y)) * rh
    eye_dist = math.hypot(ex, ey)

    fcx = (float(lms[LM_CHIN].x) - float(lms[LM_FOREHEAD_TOP].x)) * rw
    fcy = (float(lms[LM_CHIN].y) - float(lms[LM_FOREHEAD_TOP].y)) * rh
    fc_dist = math.hypot(fcx, fcy)

    vis_vals = [float(lm.visibility) for lm in lms if getattr(lm, "visibility", None) is not None]
    pres_vals = [float(lm.presence) for lm in lms if getattr(lm, "presence", None) is not None]
    vis_score = float(np.mean(vis_vals)) if vis_vals else None
    pres_score = float(np.mean(pres_vals)) if pres_vals else None

    conf = compute_face_confidence(
        r_gl,
        fbox,
        eye_dist_px=eye_dist,
        forehead_chin_px=fc_dist,
        eye_vec_2d=(ex, ey),
        visibility_score=vis_score,
        presence_score=pres_score,
    )
    return r_gl, fbox, conf, nose_xy


def _draw_debug_tile(
    cv2: Any,
    bgr: np.ndarray,
    frame_idx: int,
    rotmat: np.ndarray,
    face_bbox: np.ndarray,
    conf: float,
    nose_xy: tuple[float, float] | None,
    person_bbox: np.ndarray | None,
    tile_size: int = 280,
) -> np.ndarray:
    """Render one zoomed face-audit tile with face bbox, 3D XYZ nose axes, and Euler header."""
    h_img, w_img = bgr.shape[:2]
    detected = conf > 0.0 and (face_bbox[2] - face_bbox[0]) > 1.0 and (face_bbox[3] - face_bbox[1]) > 1.0

    if detected:
        cx = 0.5 * float(face_bbox[0] + face_bbox[2])
        cy = 0.5 * float(face_bbox[1] + face_bbox[3])
        side = max(3.2 * max(float(face_bbox[2] - face_bbox[0]), float(face_bbox[3] - face_bbox[1])), 120.0)
    elif person_bbox is not None and (person_bbox[2] - person_bbox[0]) > 1.0:
        cx, cy, side = compute_person_head_roi(person_bbox)
    else:
        cx, cy, side = 0.5 * w_img, 0.28 * h_img, 0.55 * min(w_img, h_img)

    half = 0.5 * side
    rx0, ry0 = int(round(cx - half)), int(round(cy - half))
    rx1, ry1 = int(round(cx + half)), int(round(cy + half))
    ix0, iy0 = max(0, rx0), max(0, ry0)
    ix1, iy1 = min(w_img, rx1), min(h_img, ry1)
    if (ix1 - ix0) < 8 or (iy1 - iy0) < 8:
        tile = np.full((tile_size, tile_size, 3), 24, dtype=np.uint8)
    else:
        sub = bgr[iy0:iy1, ix0:ix1]
        if rx0 < 0 or ry0 < 0 or rx1 > w_img or ry1 > h_img:
            sub = cv2.copyMakeBorder(
                sub,
                max(0, -ry0),
                max(0, ry1 - h_img),
                max(0, -rx0),
                max(0, rx1 - w_img),
                cv2.BORDER_REPLICATE,
            )
        tile = cv2.resize(sub, (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)

    sx = float(tile_size) / max(float(rx1 - rx0), 1.0)
    sy = float(tile_size) / max(float(ry1 - ry0), 1.0)

    def _to_tile(px: float, py: float) -> tuple[int, int]:
        return int(round((px - rx0) * sx)), int(round((py - ry0) * sy))

    if detected:
        p1 = _to_tile(float(face_bbox[0]), float(face_bbox[1]))
        p2 = _to_tile(float(face_bbox[2]), float(face_bbox[3]))
        cv2.rectangle(tile, p1, p2, (0, 225, 255), 2, cv2.LINE_AA)

        ox_f, oy_f = nose_xy if nose_xy is not None else (
            0.5 * float(face_bbox[0] + face_bbox[2]),
            0.5 * float(face_bbox[1] + face_bbox[3]),
        )
        origin = _to_tile(ox_f, oy_f)
        axis_len = max(38.0, 0.48 * max(float(face_bbox[2] - face_bbox[0]) * sx, float(face_bbox[3] - face_bbox[1]) * sy))

        # Project OpenGL (+X right/actor-left, +Y up, +Z gaze toward camera) onto screen (+u right, +v down)
        axes_spec = (
            (rotmat[:, 0], (40, 40, 255), "X"),    # Red = Actor-Left (+X)
            (rotmat[:, 1], (40, 235, 60), "Y"),    # Green = Head-Up (+Y)
            (rotmat[:, 2], (255, 165, 30), "Z"),   # Blue/Cyan = Gaze (+Z)
        )
        # Draw back-to-front by Z component so closer axes overlay cleanly
        for vec, color_bgr, _ in sorted(axes_spec, key=lambda item: float(item[0][2])):
            end = (
                int(round(origin[0] + axis_len * float(vec[0]))),
                int(round(origin[1] - axis_len * float(vec[1]))),
            )
            cv2.arrowedLine(tile, origin, end, (12, 12, 12), 5, cv2.LINE_AA, tipLength=0.22)
            cv2.arrowedLine(tile, origin, end, color_bgr, 3, cv2.LINE_AA, tipLength=0.22)
        cv2.circle(tile, origin, 4, (255, 255, 255), -1, cv2.LINE_AA)

        p_up, y_l, r_ccw = rotmat_to_head_euler_deg(rotmat)
        header = f"f{frame_idx:03d} P{p_up:+5.1f} Y{y_l:+5.1f} R{r_ccw:+5.1f} c{conf:.2f}"
        hdr_color = (240, 255, 240)
    else:
        header = f"f{frame_idx:03d} UNDETECTED (c=0.00)"
        hdr_color = (90, 90, 255)

    cv2.rectangle(tile, (0, 0), (tile_size, 26), (18, 18, 22), -1)
    cv2.putText(tile, header, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hdr_color, 1, cv2.LINE_AA)
    return tile


def capture_video_head_pose(
    video_path: Path,
    output_npz: Path,
    *,
    bbox_path: Path | None = None,
    model_path: Path | None = None,
    debug_sheet: Path | None = None,
    crop_size: int = 320,
    min_detection_confidence: float = 0.25,
    min_presence_confidence: float = 0.25,
    verify_sha256: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run local CPU Cropped-ROI MediaPipe 3D head-pose extraction on a video clip."""
    video_p = Path(video_path)
    out_p = Path(output_npz)
    dbg_p = Path(debug_sheet) if debug_sheet is not None else None

    if not video_p.is_file():
        raise FileNotFoundError(f"Video not found: {video_p}")
    if out_p.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {out_p} (pass --overwrite)")
    if dbg_p is not None and dbg_p.exists() and not overwrite:
        raise FileExistsError(f"Debug sheet already exists: {dbg_p} (pass --overwrite)")

    cv2 = _import_cv2()
    mp, mp_py, mp_vis = _import_mediapipe()

    task_p = ensure_face_landmarker_model(model_path, verify_sha256=verify_sha256)

    t_start = time.perf_counter()
    cap = cv2.VideoCapture(str(video_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames_bgr: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_bgr.append(frame)
    cap.release()

    t_len = len(frames_bgr)
    if t_len == 0:
        raise RuntimeError(f"Video has 0 readable frames: {video_p}")

    h_img, w_img = int(frames_bgr[0].shape[0]), int(frames_bgr[0].shape[1])
    person_bboxes = _load_person_bboxes(Path(bbox_path), t_len) if bbox_path is not None else None

    head_rot_cam = np.broadcast_to(_EYE3[None], (t_len, 3, 3)).copy()
    face_bbox = np.zeros((t_len, 4), dtype=np.float64)
    conf = np.zeros((t_len,), dtype=np.float64)
    nose_xy_list: list[tuple[float, float] | None] = [None] * t_len

    opts = mp_vis.FaceLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(task_p)),
        running_mode=mp_vis.RunningMode.IMAGE,
        num_faces=1,
        output_facial_transformation_matrixes=True,
        output_face_blendshapes=False,
        min_face_detection_confidence=float(min_detection_confidence),
        min_face_presence_confidence=float(min_presence_confidence),
    )

    prev_face_box: np.ndarray | None = None
    frames_since_face = 999
    coarse_rois = coarse_scan_rois(h_img, w_img)

    with mp_vis.FaceLandmarker.create_from_options(opts) as detector:
        for fi, bgr in enumerate(frames_bgr):
            candidates: list[tuple[float, float, float]] = []
            pbox = person_bboxes[fi] if person_bboxes is not None else None

            if pbox is not None and np.all(np.isfinite(pbox)) and (pbox[2] - pbox[0]) > 4.0 and (pbox[3] - pbox[1]) > 4.0:
                candidates.append(compute_person_head_roi(pbox))
                if prev_face_box is not None and frames_since_face <= 6:
                    fcx = 0.5 * float(prev_face_box[0] + prev_face_box[2])
                    fcy = 0.5 * float(prev_face_box[1] + prev_face_box[3])
                    pbw = float(pbox[2] - pbox[0])
                    pbh = float(pbox[3] - pbox[1])
                    # Guard against locking onto another person outside this person's bbox
                    if (
                        (pbox[0] - 0.25 * pbw) <= fcx <= (pbox[2] + 0.25 * pbw)
                        and (pbox[1] - 0.25 * pbh) <= fcy <= (pbox[3] + 0.10 * pbh)
                    ):
                        candidates.append(compute_tracked_face_roi(prev_face_box, expand=2.6))
            else:
                if prev_face_box is not None and frames_since_face <= 6:
                    candidates.append(compute_tracked_face_roi(prev_face_box, expand=2.6))
                    candidates.append(compute_tracked_face_roi(prev_face_box, expand=4.2, min_side=160.0))
                candidates.extend(coarse_rois)

            parsed = None
            for cx, cy, side in candidates:
                rgb, rect = _extract_square_crop(cv2, bgr, cx, cy, side, crop_size=int(crop_size))
                if rgb is None:
                    continue
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                parsed = _parse_face_detection(res, rect)
                if parsed is not None:
                    break

            if parsed is not None:
                r_gl, fbox, cf, nxy = parsed
                head_rot_cam[fi] = r_gl
                face_bbox[fi] = fbox
                conf[fi] = cf
                nose_xy_list[fi] = nxy
                if cf >= 0.15:
                    prev_face_box = fbox
                    frames_since_face = 0
                else:
                    frames_since_face += 1
            else:
                frames_since_face += 1

    if dbg_p is not None:
        pick = np.linspace(0, t_len - 1, min(16, t_len), dtype=int)
        tiles = [
            _draw_debug_tile(
                cv2,
                frames_bgr[int(fi)],
                int(fi),
                head_rot_cam[int(fi)],
                face_bbox[int(fi)],
                float(conf[int(fi)]),
                nose_xy_list[int(fi)],
                person_bboxes[int(fi)] if person_bboxes is not None else None,
            )
            for fi in pick
        ]
        tile_sz = tiles[0].shape[0]
        blank = np.full((tile_sz, tile_sz, 3), 24, dtype=np.uint8)
        while len(tiles) < 16:
            tiles.append(blank)
        grid = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)])
        banner = np.full((34, grid.shape[1], 3), 18, dtype=np.uint8)
        det_pct = 100.0 * float(np.mean(conf > 0.0))
        title = (
            f"{video_p.name} | det={int(np.sum(conf > 0.0))}/{t_len} ({det_pct:.1f}%) | "
            "Red=+X(Left)  Green=+Y(Up)  Blue=+Z(Gaze) | P=+Up Y=+Left R=+CCW"
        )
        cv2.putText(banner, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 240), 1, cv2.LINE_AA)
        dbg_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dbg_p), np.vstack([banner, grid]))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        head_rot_cam=head_rot_cam.astype(np.float32),
        face_bbox=face_bbox.astype(np.float32),
        conf=conf.astype(np.float32),
        image_size_hw=np.array([h_img, w_img], dtype=np.int32),
        fps=np.float32(fps),
    )
    elapsed_s = time.perf_counter() - t_start

    det_mask = conf > 0.0
    return {
        "video": str(video_p),
        "output_npz": str(out_p),
        "debug_sheet": str(dbg_p) if dbg_p is not None else None,
        "model_path": str(task_p),
        "used_person_bbox": bbox_path is not None,
        "frames": t_len,
        "fps": round(fps, 3),
        "image_size_hw": [h_img, w_img],
        "detected_frames": int(np.sum(det_mask)),
        "detected_pct": round(100.0 * float(np.mean(det_mask)), 2),
        "mean_conf": round(float(np.mean(conf)), 4),
        "mean_conf_detected": round(float(np.mean(conf[det_mask])) if np.any(det_mask) else 0.0, 4),
        "elapsed_s": round(elapsed_s, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="reach-head-capture",
        description="Local CPU Cropped-ROI MediaPipe FaceLandmarker 3D head-pose extractor.",
    )
    ap.add_argument("--video", type=Path, required=True, help="Input video path (.mp4)")
    ap.add_argument("--output", "--out-npz", dest="output", type=Path, required=True, help="Output head pose .npz path")
    ap.add_argument("--bbox", type=Path, default=None, help="Optional FlowHMR person *_bbox.npz for upper-body head ROI")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to face_landmarker.task (default: ~/.cache/reach/face_landmarker.task; auto-downloaded if missing)",
    )
    ap.add_argument("--debug-sheet", type=Path, default=None, help="Optional 4x4 16-frame audit PNG with 3D XYZ nose axes")
    ap.add_argument("--crop-size", type=int, default=320, help="Square ROI input size for MediaPipe (default: 320)")
    ap.add_argument("--verify-sha256", action="store_true", help="Verify face_landmarker.task SHA-256 checksum")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output/debug files")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = capture_video_head_pose(
            args.video,
            args.output,
            bbox_path=args.bbox,
            model_path=args.model,
            debug_sheet=args.debug_sheet,
            crop_size=args.crop_size,
            verify_sha256=args.verify_sha256,
            overwrite=args.overwrite,
        )
        print(json.dumps(report, indent=2))
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
