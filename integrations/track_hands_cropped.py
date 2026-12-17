"""Two-stage Cropped-ROI 2x MediaPipe 3D HandLandmarker tracker.

Recovers articulated 20-DOF finger curl/splay/thumb-opposition curves from full-body videos
where monocular whole-body mocap models (e.g. FlowHMR) output frozen mean hands.

Features:
  - Aspect-ratio-preserving square-padded wrist crops (no border stretching distortion).
  - Crop-center proximity + handedness disambiguation when two hands appear in one ROI.
  - Optional `--debug-sheet` contact sheet drawn with REACH's 5-color semantic finger palette.

Requires optional extras:
  python -m pip install -e ".[hands]"

Usage:
  python integrations/track_hands_cropped.py \
    --video input_dance.mp4 \
    --out-npz runs/cropped_hands.npz \
    --debug-sheet runs/cropped_hands_debug.png \
    --models-dir models/mediapipe
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision as mp_vis
import numpy as np
from scipy.ndimage import gaussian_filter1d

from reachkit.hands import FINGER_IDXS, FINGER_RGB, HAND_GESTURES, extract_hand_angles_3d

POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def ensure_models(models_dir: Path) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    pose_p = models_dir / "pose_landmarker_heavy.task"
    hand_p = models_dir / "hand_landmarker.task"
    if not pose_p.is_file():
        urllib.request.urlretrieve(POSE_URL, pose_p)
    if not hand_p.is_file():
        urllib.request.urlretrieve(HAND_URL, hand_p)
    return pose_p, hand_p


def extract_square_padded_crop(rgb: np.ndarray, cx: int, cy: int, half_px: int) -> np.ndarray | None:
    """Extract an exact `(2*half_px, 2*half_px)` square crop centered at `(cx, cy)` with replicate border padding."""
    h_img, w_img = rgb.shape[:2]
    x0, x1 = cx - half_px, cx + half_px
    y0, y1 = cy - half_px, cy + half_px
    ix0, ix1 = max(0, x0), min(w_img, x1)
    iy0, iy1 = max(0, y0), min(h_img, y1)
    if (ix1 - ix0) < 24 or (iy1 - iy0) < 24:
        return None
    sub = rgb[iy0:iy1, ix0:ix1]
    pad_l = max(0, -x0)
    pad_r = max(0, x1 - w_img)
    pad_t = max(0, -y0)
    pad_b = max(0, y1 - h_img)
    if pad_l or pad_r or pad_t or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return sub


def select_target_hand_index(hres, expected_is_right: bool) -> int | None:
    """Select the detected hand closest to the centered wrist ROI, avoiding L/R swaps on close two-hand frames."""
    n_det = len(hres.hand_world_landmarks or [])
    if n_det == 0:
        return None
    best_idx: int | None = None
    best_cost = 1e9
    for k in range(n_det):
        lms_2d = hres.hand_landmarks[k]
        # Blend wrist (0) and middle MCP (9) to match our 0.65*wrist + 0.35*index crop center
        ux = 0.65 * float(lms_2d[0].x) + 0.35 * float(lms_2d[9].x)
        uy = 0.65 * float(lms_2d[0].y) + 0.35 * float(lms_2d[9].y)
        dist = float(np.hypot(ux - 0.5, uy - 0.5))
        # Reject stray peripheral hands far from the crop center
        if dist > 0.38:
            continue
        # Mild tie-breaker using MediaPipe handedness score if two hands are nearly equidistant
        handed_pen = 0.0
        if hres.handedness and k < len(hres.handedness) and hres.handedness[k]:
            cat = (hres.handedness[k][0].category_name or "").lower()
            # Note: MediaPipe assumes selfie-flipped input; on unflipped full-body footage,
            # camera-facing person's anatomical Right hand is often labeled "Left". Use proximity
            # as primary criterion and only apply a tiny score reward for high detection confidence.
            score = float(hres.handedness[k][0].score)
            handed_pen = 0.05 * (1.0 - score)
            _ = cat, expected_is_right
        cost = dist + handed_pen
        if cost < best_cost:
            best_cost = cost
            best_idx = k
    return best_idx


def draw_colored_hand(crop_bgr: np.ndarray, lms_2d: list) -> np.ndarray:
    vis = crop_bgr.copy()
    h, w = vis.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in lms_2d]
    palm_loop = np.array([pts[0], pts[1], pts[5], pts[9], pts[13], pts[17]], dtype=np.int32)
    cv2.polylines(vis, [palm_loop], True, (245, 245, 245), 2, cv2.LINE_AA)
    for fname, (i0, i1, i2, i3) in FINGER_IDXS.items():
        r, g, b = FINGER_RGB[fname]
        bgr = (b, g, r)
        chain = [0, i0, i1, i2, i3] if fname == "Thumb" else [i0, i1, i2, i3]
        for a, b_i in zip(chain[:-1], chain[1:]):
            cv2.line(vis, pts[a], pts[b_i], bgr, 3, cv2.LINE_AA)
        for p_i in (i0, i1, i2, i3):
            cv2.circle(vis, pts[p_i], 4, bgr, -1, cv2.LINE_AA)
    return vis


def track_video_hands(
    video_path: Path,
    out_npz: Path,
    models_dir: Path,
    crop_half_px: int | None = None,
    debug_sheet: Path | None = None,
) -> dict:
    pose_p, hand_p = ensure_models(models_dir)
    pose_opts = mp_vis.PoseLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(pose_p)),
        running_mode=mp_vis.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.35,
    )
    hand_opts = mp_vis.HandLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(hand_p)),
        running_mode=mp_vis.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames_bgr = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_bgr.append(frame)
    cap.release()
    t_len = len(frames_bgr)
    if t_len == 0:
        raise RuntimeError(f"Could not read any frames from {video_path}")

    angles_l = np.zeros((t_len, 5, 4), dtype=np.float64)
    angles_r = np.zeros((t_len, 5, 4), dtype=np.float64)
    conf_l = np.zeros(t_len, dtype=np.float64)
    conf_r = np.zeros(t_len, dtype=np.float64)

    detected_vis: dict[str, list[tuple[int, np.ndarray]]] = {"L": [], "R": []}

    with mp_vis.PoseLandmarker.create_from_options(pose_opts) as pose_det, mp_vis.HandLandmarker.create_from_options(hand_opts) as hand_det:
        for fi, bgr in enumerate(frames_bgr):
            h_img, w_img = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pres = pose_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not pres.pose_landmarks:
                continue
            plm = pres.pose_landmarks[0]
            # MediaPipe Pose indices: Left elbow=13/wrist=15/index=19, Right elbow=14/wrist=16/index=20
            for side_tag, is_right, e_idx, w_idx, i_idx, dst_a, dst_c in (
                ("L", False, 13, 15, 19, angles_l, conf_l),
                ("R", True, 14, 16, 20, angles_r, conf_r),
            ):
                cx = int(round((0.65 * plm[w_idx].x + 0.35 * plm[i_idx].x) * w_img))
                cy = int(round((0.65 * plm[w_idx].y + 0.35 * plm[i_idx].y) * h_img))
                if crop_half_px is None:
                    fa_px = float(np.hypot((plm[w_idx].x - plm[e_idx].x) * w_img, (plm[w_idx].y - plm[e_idx].y) * h_img))
                    half_px = int(np.clip(round(max(0.11 * min(h_img, w_img), 0.95 * fa_px)), 44, 120))
                else:
                    half_px = int(crop_half_px)
                sq = extract_square_padded_crop(rgb, cx, cy, half_px)
                if sq is None:
                    continue
                crop_up = cv2.resize(sq, (half_px * 4, half_px * 4), interpolation=cv2.INTER_CUBIC)
                hres = hand_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_up))
                k = select_target_hand_index(hres, expected_is_right=is_right)
                if k is None:
                    continue
                wl = np.array([[p.x, p.y, p.z] for p in hres.hand_world_landmarks[k]], dtype=np.float64)
                # Keep PoseLandmarker's anatomical `is_right` matching the unflipped camera-space 3D landmarks
                # (MediaPipe HandLandmarker's `handedness` string assumes selfie-flipped input and inverts L/R
                # on unflipped full-body footage, which would flip palm_nrm dorsal and zero out MCP curls).
                if hres.handedness and k < len(hres.handedness) and hres.handedness[k]:
                    score = float(hres.handedness[k][0].score)
                else:
                    score = 0.7
                dst_a[fi] = extract_hand_angles_3d(wl, is_right=is_right)
                dst_c[fi] = score
                if debug_sheet is not None:
                    crop_bgr = cv2.cvtColor(crop_up, cv2.COLOR_RGB2BGR)
                    vis = cv2.resize(draw_colored_hand(crop_bgr, hres.hand_landmarks[k]), (256, 256))
                    cv2.putText(vis, f"f={fi} {side_tag} c={score:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
                    detected_vis[side_tag].append((fi, vis))

    if debug_sheet is not None:
        blank = np.full((256, 256, 3), 28, dtype=np.uint8)
        rows = []
        for side_tag in ("L", "R"):
            items = detected_vis[side_tag]
            if items:
                pick = np.linspace(0, len(items) - 1, min(4, len(items)), dtype=int)
                tiles = [items[i][1] for i in pick]
                while len(tiles) < 4:
                    tiles.append(blank)
            else:
                tiles = [blank] * 4
            rows.append(np.hstack(tiles))
        debug_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_sheet), np.vstack(rows))

    # Interpolate occluded frames and apply gentle temporal smoothing
    xs = np.arange(t_len, dtype=np.float64)
    for arr, conf in ((angles_l, conf_l), (angles_r, conf_r)):
        valid = np.flatnonzero(conf > 0.15)
        if len(valid) >= 2:
            for d in range(5):
                for c in range(4):
                    arr[:, d, c] = gaussian_filter1d(np.interp(xs, valid.astype(np.float64), arr[valid, d, c]), sigma=1.1, mode="nearest")
        else:
            arr[:] = HAND_GESTURES["relaxed"]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        angles_L=angles_l.astype(np.float32),
        angles_R=angles_r.astype(np.float32),
        conf_L=conf_l.astype(np.float32),
        conf_R=conf_r.astype(np.float32),
        fps=np.float32(fps),
    )
    return {
        "frames": t_len,
        "fps": fps,
        "detected_L_pct": round(float(np.mean(conf_l > 0.15)) * 100.0, 1),
        "detected_R_pct": round(float(np.mean(conf_r > 0.15)) * 100.0, 1),
        "std_L_rad": round(float(np.std(angles_l[:, :, :3], axis=0).mean()), 4),
        "std_R_rad": round(float(np.std(angles_r[:, :, :3], axis=0).mean()), 4),
        "out_npz": str(out_npz),
        "debug_sheet": str(debug_sheet) if debug_sheet else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-stage Cropped-ROI 2x MediaPipe 3D hand tracker")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--debug-sheet", type=Path, default=None, help="Optional color-coded 2x4 hand overlay sheet PNG")
    ap.add_argument("--models-dir", type=Path, default=Path("models/mediapipe"))
    ap.add_argument("--crop-half-px", type=int, default=None, help="Override half-width of wrist crop in pixels (auto-scaled when omitted)")
    args = ap.parse_args()
    print(
        json.dumps(
            track_video_hands(
                args.video,
                args.out_npz,
                args.models_dir,
                crop_half_px=args.crop_half_px,
                debug_sheet=args.debug_sheet,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
