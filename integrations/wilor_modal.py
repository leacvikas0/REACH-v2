"""Parameterized Modal GPU runner for official `rolpotamias/WiLoR` 3D MANO hand capture.

Upstream project:
  WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild (CVPR 2025)
  https://github.com/rolpotamias/WiLoR
  Model weights: CC-BY-NC-ND 4.0 (research / non-commercial).
  MANO hand model: Max Planck Institute non-commercial research license.
  YOLO detector: Ultralytics AGPL-3.0.

Caching & billing guardrails:
  - Zero hardcoded Modal profiles, paths, or tokens. Configure via `MODAL_PROFILE`
    (or `--profile` in standalone mode) and `REACH_FLOWHMR_VOLUME` (default `flowhmr-data`).
  - Downloads and SHA256-verifies all WiLoR checkpoints once onto `/work/models/wilor/`
    on the persistent Modal volume (sanitizing Chumpy objects in `MANO_RIGHT.pkl` once
    into plain NumPy arrays so `smplx==0.1.28` loads cleanly without building `chumpy`).
  - Runs on Modal `L40S` with `scaledown_window=2` and `single_use_containers=True`
    so GPU billing terminates immediately after returning the `.npz` and debug sheet.

Output `.npz` schema:
  - `global_orient_L`: (T, 3, 3) float32 — Left wrist SO(3) in camera frame (M @ R @ M mirrored)
  - `global_orient_R`: (T, 3, 3) float32 — Right wrist SO(3) in camera frame
  - `hand_pose_L`:     (T, 15, 3, 3) float32 — Left 15 MANO finger local SO(3) (M @ R @ M mirrored)
  - `hand_pose_R`:     (T, 15, 3, 3) float32 — Right 15 MANO finger local SO(3)
  - `bbox_L`:          (T, 4) float32 — Left hand [x1, y1, x2, y2] in pixels (0 if undetected)
  - `bbox_R`:          (T, 4) float32 — Right hand [x1, y1, x2, y2] in pixels (0 if undetected)
  - `conf_L`:          (T,) float32 — YOLO confidence for Left hand (0 if undetected)
  - `conf_R`:          (T,) float32 — YOLO confidence for Right hand (0 if undetected)
  - `image_size_hw`:   (2,) int32 — [height, width] of input video
  - `fps`:             scalar float32 — frame rate of input video
  - `already_mirrored_left`: scalar bool (True)
  - `keypoints_2d_L`:  (T, 21, 2) float32 — projected OpenPose-order 2D keypoints (NaN if undetected)
  - `keypoints_2d_R`:  (T, 21, 2) float32 — projected OpenPose-order 2D keypoints (NaN if undetected)
  - `betas_L`, `betas_R`: (T, 10) float32 — MANO shape betas

Usage (Modal CLI):
  modal run integrations/wilor_modal.py \
    --video path/to/clip_30fps.mp4 \
    --bbox-npz path/to/clip_bbox.npz \
    --output runs/wilor_hands.npz \
    --debug-sheet runs/wilor_debug.png

Usage (standalone Python CLI / local $0 dry-run):
  python integrations/wilor_modal.py \
    --video path/to/clip_30fps.mp4 \
    --bbox-npz path/to/clip_bbox.npz \
    --output runs/wilor_hands.npz \
    --debug-sheet runs/wilor_debug.png \
    --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import sys
import tempfile
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Allow standalone CLI flags (`--profile`, `--volume`, `--gpu`, `--dry-run`) to configure
# environment before importing Modal. Never hardcode any profile name or credential here.
_CLI_DRY_RUN = False
if __name__ == "__main__":
    _argv = sys.argv[1:]
    _CLI_DRY_RUN = "--dry-run" in _argv
    for _i, _tok in enumerate(_argv):
        if _tok == "--profile" and _i + 1 < len(_argv):
            os.environ["MODAL_PROFILE"] = _argv[_i + 1]
        elif _tok.startswith("--profile="):
            os.environ["MODAL_PROFILE"] = _tok.split("=", 1)[1]
        elif _tok == "--volume" and _i + 1 < len(_argv):
            os.environ["REACH_FLOWHMR_VOLUME"] = _argv[_i + 1]
        elif _tok.startswith("--volume="):
            os.environ["REACH_FLOWHMR_VOLUME"] = _tok.split("=", 1)[1]
        elif _tok == "--gpu" and _i + 1 < len(_argv):
            os.environ["REACH_WILOR_GPU"] = _argv[_i + 1]
        elif _tok.startswith("--gpu="):
            os.environ["REACH_WILOR_GPU"] = _tok.split("=", 1)[1]

FLOWHMR_VOLUME_NAME = os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data")
WILOR_GPU = os.environ.get("REACH_WILOR_GPU", "L40S")
WILOR_CACHE_ROOT = "/work/models/wilor"

# Verified upstream checkpoint sources & SHA256 digests.
WILOR_ASSETS: dict[str, dict[str, Any]] = {
    "wilor_final.ckpt": {
        "relpath": "wilor_final.ckpt",
        "url": "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt",
        "sha256": "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2",
        "expected_bytes": 2_564_989_533,
    },
    "detector.pt": {
        "relpath": "detector.pt",
        "url": "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt",
        "sha256": "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
        "expected_bytes": 53_582_271,
    },
    "model_config.yaml": {
        "relpath": "model_config.yaml",
        "url": "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/model_config.yaml",
        "sha256": "f69cb52704df88ef29a7cfe03f35a677a92c1ce08169b729ca7f5862f05d4297",
        "expected_bytes": 2_233,
    },
    "mano_mean_params.npz": {
        "relpath": "mano_data/mano_mean_params.npz",
        "url": "https://raw.githubusercontent.com/rolpotamias/WiLoR/main/mano_data/mano_mean_params.npz",
        "sha256": "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988",
        "expected_bytes": 1_178,
    },
    "MANO_RIGHT.pkl": {
        "relpath": "mano_data/MANO_RIGHT.pkl",
        "url": "https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/MANO_RIGHT.pkl",
        "sha256": "45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767",
        "expected_bytes": 3_821_356,
        "sanitize_chumpy": True,
    },
}

# Exact reflection matrix across camera YZ plane for Left-hand MANO conjugation: R_L = M @ R @ M.
MIRROR_X_MAT = np.diag([-1.0, 1.0, 1.0]).astype(np.float64)

# OpenPose-order 21-keypoint hand skeleton connections (matching WiLoR MANO wrapper).
HAND_BONES_21: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
)


# ---------------------------------------------------------------------------
# Pure Python / NumPy helpers (shared locally for dry-run / tests & remotely)
# ---------------------------------------------------------------------------

class _ChumpyStub:
    """Minimal pickle placeholder for Chumpy arrays (`Ch` / `Select`) in MANO_RIGHT.pkl."""

    _chumpy_name: str = "Ch"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._state: Any = None

    def __setstate__(self, state: Any) -> None:
        self._state = state


def _resolve_chumpy_obj(obj: Any) -> Any:
    """Recursively resolve Chumpy stubs and sparse matrices into plain NumPy arrays."""
    if isinstance(obj, _ChumpyStub):
        state = getattr(obj, "_state", None)
        if not isinstance(state, dict):
            raise ValueError(f"Unexpected Chumpy stub state: {type(state).__name__}")
        if "x" in state:
            return np.asarray(_resolve_chumpy_obj(state["x"]))
        if "a" in state and "idxs" in state:
            base = np.asarray(_resolve_chumpy_obj(state["a"]))
            idxs = np.asarray(state["idxs"], dtype=np.int64)
            out = base.ravel()[idxs]
            pref_shape = state.get("preferred_shape")
            if pref_shape is not None:
                out = out.reshape(pref_shape)
            return np.asarray(out)
        raise ValueError(f"Unsupported Chumpy class {obj._chumpy_name!r} keys={list(state.keys())}")
    if hasattr(obj, "toarray") and "scipy.sparse" in type(obj).__module__:
        return np.asarray(obj.toarray(), dtype=np.float64)
    if isinstance(obj, dict):
        return {k: _resolve_chumpy_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_chumpy_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_chumpy_obj(v) for v in obj)
    return obj


def sanitize_mano_pkl_bytes(raw_pkl_bytes: bytes) -> bytes:
    """Convert raw MANO_RIGHT.pkl containing Chumpy objects into a pure-NumPy pickle."""

    class _StubUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module.startswith("chumpy"):
                return type(name, (_ChumpyStub,), {"_chumpy_name": f"{module}.{name}"})
            return super().find_class(module, name)

    raw_data = _StubUnpickler(io.BytesIO(raw_pkl_bytes), encoding="latin1").load()
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected dict in MANO_RIGHT.pkl, got {type(raw_data).__name__}")
    clean_data = _resolve_chumpy_obj(raw_data)

    # Sanity-check essential MANO keys and pure NumPy shapes.
    required = ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "hands_mean")
    missing = [k for k in required if k not in clean_data]
    if missing:
        raise ValueError(f"Sanitized MANO_RIGHT.pkl missing required keys: {missing}")
    if tuple(clean_data["shapedirs"].shape) != (778, 3, 10):
        raise ValueError(f"Unexpected MANO shapedirs shape: {clean_data['shapedirs'].shape}")

    out_bytes = pickle.dumps(clean_data, protocol=4)
    # Round-trip verify with standard pickle.loads (proving zero Chumpy dependency).
    verified = pickle.loads(out_bytes)
    assert tuple(verified["v_template"].shape) == (778, 3)
    return out_bytes


def project_so3(rotmats: np.ndarray) -> np.ndarray:
    """Project (..., 3, 3) matrices onto exact proper SO(3) (det=+1, R^T R=I) via SVD.

    Non-finite (NaN/Inf) or near-zero degenerate 3x3 slices are sanitized to identity
    before SVD so downstream callers always receive finite proper rotation matrices.
    """
    arr = np.asarray(rotmats, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation array, got shape {arr.shape}")
    orig_shape = arr.shape
    flat = arr.reshape(-1, 3, 3).copy()

    finite_ok = np.all(np.isfinite(flat), axis=(-2, -1))
    norms = np.linalg.norm(np.where(np.isfinite(flat), flat, 0.0), axis=(-2, -1))
    bad = (~finite_ok) | (norms < 1e-8)
    if np.any(bad):
        flat[bad] = np.eye(3, dtype=np.float64)

    u, _, vt = np.linalg.svd(flat)
    r = u @ vt
    det = np.linalg.det(r)
    neg = det < 0.0
    if np.any(neg):
        u[neg, :, -1] *= -1.0
        r = u @ vt
    return r.reshape(orig_shape).astype(np.float32)


def mirror_left_rotmats(rotmats: np.ndarray) -> np.ndarray:
    """Exact YZ-plane conjugation M @ R @ M for Left-hand MANO global_orient and hand_pose."""
    clean = project_so3(rotmats).astype(np.float64)
    mirrored = MIRROR_X_MAT @ clean @ MIRROR_X_MAT
    return project_so3(mirrored)


def expand_bbox_xyxy(bbox: np.ndarray, scale: float) -> np.ndarray:
    """Expand an [x1, y1, x2, y2] bounding box about its center by `scale`."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    hw = 0.5 * (x2 - x1) * float(scale)
    hh = 0.5 * (y2 - y1) * float(scale)
    return np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float32)


def boxes_intersect(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if two [x1, y1, x2, y2] boxes have positive intersection area."""
    return (min(float(a[2]), float(b[2])) > max(float(a[0]), float(b[0]))) and (
        min(float(a[3]), float(b[3])) > max(float(a[1]), float(b[1]))
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _cluster_duplicate_detections(
    dets: list[tuple[np.ndarray, int, float]],
    dup_iou: float = 0.65,
) -> list[dict[str, Any]]:
    """Merge near-identical overlapping YOLO detections (e.g. class-0/1 duplicates on one hand).

    Each returned candidate corresponds to one physical hand box and records the strongest
    YOLO confidence observed for cls=0 (Left) and cls=1 (Right) inside that overlap cluster.
    """
    ordered = sorted(dets, key=lambda d: d[2], reverse=True)
    clusters: list[dict[str, Any]] = []
    for box, cls_id, conf in ordered:
        merged = False
        for cl in clusters:
            if box_iou(box, cl["box"]) >= dup_iou:
                cl["cls_conf"][cls_id] = max(cl["cls_conf"][cls_id], float(conf))
                if conf > cl["conf"]:
                    cl["box"] = box.astype(np.float32)
                    cl["conf"] = float(conf)
                    cl["best_cls"] = int(cls_id)
                merged = True
                break
        if not merged:
            cls_conf = [0.0, 0.0]
            cls_conf[int(cls_id)] = float(conf)
            clusters.append(
                {
                    "box": box.astype(np.float32),
                    "conf": float(conf),
                    "best_cls": int(cls_id),
                    "cls_conf": cls_conf,
                }
            )
    return clusters


def associate_hands_across_frames(
    raw_dets_per_frame: list[list[tuple[np.ndarray, int, float]]],
    image_hw: tuple[int, int] | None = None,
    person_bboxes: np.ndarray | None = None,
    person_expand: float = 1.25,
    *,
    image_size_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Filter detections by person bbox and track Left (0) / Right (1) hands smoothly.

    Guards against sudden false-positive teleports (e.g. white shoes/boots when a real hand
    temporarily drops out) using a physically scaled per-gap displacement limit and a
    foot-zone plunge gate relative to the person bbox. Rejected teleports never overwrite
    the active track center, preventing multi-frame false-positive lock-in.

    Returns:
      bbox_L (T, 4) f32, bbox_R (T, 4) f32, conf_L (T,) f32, conf_R (T,) f32, stats dict.
    """
    n_frames = len(raw_dets_per_frame)
    hw = image_hw if image_hw is not None else image_size_hw
    if hw is not None:
        img_h, img_w = int(hw[0]), int(hw[1])
    elif person_bboxes is not None and len(person_bboxes) > 0:
        img_w = max(1, int(math.ceil(float(np.max(person_bboxes[:, 2])))))
        img_h = max(1, int(math.ceil(float(np.max(person_bboxes[:, 3])))))
    else:
        img_h, img_w = 720, 720
    img_diag = math.hypot(img_w, img_h)

    bbox_l = np.zeros((n_frames, 4), dtype=np.float32)
    bbox_r = np.zeros((n_frames, 4), dtype=np.float32)
    conf_l = np.zeros((n_frames,), dtype=np.float32)
    conf_r = np.zeros((n_frames,), dtype=np.float32)

    # Recent track states per side: 0=Left, 1=Right
    last_center: list[np.ndarray | None] = [None, None]
    last_diag: list[float] = [0.0, 0.0]
    last_frame: list[int] = [-10_000, -10_000]
    last_y_rel: list[float | None] = [None, None]
    box_sizes: list[list[float]] = [[], []]

    stats = {
        "raw_detections": 0,
        "after_person_filter": 0,
        "after_dedup": 0,
        "cls_continuity_overrides": 0,
        "teleport_rejections": 0,
        "foot_zone_rejections": 0,
    }

    max_track_gap = 8
    max_teleport_gap = 10
    override_conf_ceiling = 0.65
    foot_zone_y_rel = 0.82   # Bottom 18% of raw person bbox (ankles / feet / boots)
    upper_body_y_rel = 0.70  # Upper 70% of raw person bbox (above knees)

    for t in range(n_frames):
        raw_t = raw_dets_per_frame[t]
        stats["raw_detections"] += len(raw_t)

        # 1. Person bbox spatial gate (1.25x expanded FlowHMR person bbox).
        pb_raw: np.ndarray | None = None
        if person_bboxes is not None and len(person_bboxes) > 0:
            if len(person_bboxes) == n_frames:
                pb_raw = np.asarray(person_bboxes[t], dtype=np.float32)
            else:
                idx = int(round(t * (len(person_bboxes) - 1) / max(n_frames - 1, 1)))
                pb_raw = np.asarray(person_bboxes[min(max(idx, 0), len(person_bboxes) - 1)], dtype=np.float32)
            exp_pb = expand_bbox_xyxy(pb_raw, person_expand)
            filtered = [d for d in raw_t if boxes_intersect(d[0], exp_pb)]
        else:
            filtered = list(raw_t)
        stats["after_person_filter"] += len(filtered)

        # 2. Deduplicate near-identical dual-class YOLO boxes on the same physical hand.
        cands = _cluster_duplicate_detections(filtered, dup_iou=0.65)
        stats["after_dedup"] += len(cands)
        if not cands:
            continue

        # 3. Compute (candidate, side) affinity matrix combining YOLO cls + centroid continuity,
        #    with physically scaled teleport and foot-zone plunge rejection.
        k = len(cands)
        centers = [
            np.array([0.5 * (c["box"][0] + c["box"][2]), 0.5 * (c["box"][1] + c["box"][3])], dtype=np.float64)
            for c in cands
        ]
        cand_y_rels: list[float | None] = [None] * k
        if pb_raw is not None:
            pb_h = max(float(pb_raw[3] - pb_raw[1]), 1.0)
            for ci, ctr in enumerate(centers):
                cand_y_rels[ci] = float((ctr[1] - float(pb_raw[1])) / pb_h)

        # Score table: -inf means invalid assignment for that (cand, side)
        scores = np.full((k, 2), -1e9, dtype=np.float64)
        is_override = np.zeros((k, 2), dtype=bool)

        for ci, c in enumerate(cands):
            ctr = centers[ci]
            y_rel_c = cand_y_rels[ci]
            for s in (0, 1):
                gap_s = t - last_frame[s]
                has_track = last_center[s] is not None and 1 <= gap_s <= max_teleport_gap
                track_active = last_center[s] is not None and 1 <= gap_s <= max_track_gap
                dist_s = float(np.linalg.norm(ctr - last_center[s])) if has_track else float("inf")

                cls_s_conf = c["cls_conf"][s]
                opp_s_conf = c["cls_conf"][1 - s]
                is_direct = cls_s_conf > 0.0
                if not is_direct and not (opp_s_conf > 0.0 and opp_s_conf < override_conf_ceiling and track_active):
                    continue

                # Physically scaled spatial displacement & foot-zone plunge gates for active tracks.
                if has_track:
                    ref_box_sz = (
                        float(np.median(box_sizes[s]))
                        if box_sizes[s]
                        else (last_diag[s] / math.sqrt(2.0))
                    )
                    max_step = max(0.18 * img_diag, 4.0 * ref_box_sz) * min(3.0, math.sqrt(float(max(1, gap_s))))
                    in_foot_zone = y_rel_c is not None and y_rel_c >= foot_zone_y_rel
                    prev_upper = last_y_rel[s] is not None and last_y_rel[s] <= upper_body_y_rel

                    # Reject sudden plunge from upper body into feet/boots zone (allows smooth descent
                    # where the hand passes through y_rel in (0.70, 0.82) before reaching the floor).
                    if in_foot_zone and prev_upper:
                        if is_direct:
                            stats["foot_zone_rejections"] += 1
                        continue

                    # Reject physically implausible single/short-gap teleports across the frame.
                    if dist_s > max_step:
                        if is_direct:
                            stats["teleport_rejections"] += 1
                        continue

                sigma_s = (
                    max(1.5 * last_diag[s], 0.10 * img_diag) * (1.0 + 0.25 * (gap_s - 1))
                    if track_active
                    else 1.0
                )
                cont_bonus = 0.35 * math.exp(-((dist_s / max(sigma_s, 1e-6)) ** 2)) if track_active else 0.0

                if is_direct:
                    # Direct YOLO evidence for side s (prefer highest conf + smooth continuity).
                    scores[ci, s] = cls_s_conf + cont_bonus
                elif opp_s_conf > 0.0 and opp_s_conf < override_conf_ceiling and track_active:
                    # Allow continuity override only on low/moderate-conf YOLO flips when strongly
                    # anchored to side s's recent track and closer to s than to (1-s).
                    # Keep override score strictly below own-class evidence so a single real hand
                    # is never stolen onto an absent opposite track.
                    max_reach = max(1.8 * last_diag[s], 0.12 * img_diag) * (1.0 + 0.25 * (gap_s - 1))
                    gap_opp = t - last_frame[1 - s]
                    opp_active = last_center[1 - s] is not None and 1 <= gap_opp <= max_track_gap
                    dist_opp = float(np.linalg.norm(ctr - last_center[1 - s])) if opp_active else float("inf")
                    if dist_s < max_reach and dist_s < 0.75 * dist_opp:
                        scores[ci, s] = 0.50 * opp_s_conf + 0.30 * cont_bonus
                        is_override[ci, s] = True

        # 4. Exact global assignment over (cand_L, cand_R) with cand_L != cand_R.
        best_val = 0.0
        best_pair: tuple[int | None, int | None] = (None, None)
        choices: list[int | None] = [None] + list(range(k))
        for i_l in choices:
            val_l = 0.0 if i_l is None else scores[i_l, 0]
            if val_l < -1e8:
                continue
            for i_r in choices:
                if i_l is not None and i_r == i_l:
                    continue
                val_r = 0.0 if i_r is None else scores[i_r, 1]
                if val_r < -1e8:
                    continue
                tot = val_l + val_r
                if tot > best_val:
                    best_val = tot
                    best_pair = (i_l, i_r)

        i_l, i_r = best_pair
        if i_l is not None:
            c = cands[i_l]
            bw = float(c["box"][2] - c["box"][0])
            bh = float(c["box"][3] - c["box"][1])
            bbox_l[t] = c["box"]
            conf_l[t] = c["conf"]
            last_center[0] = centers[i_l]
            last_diag[0] = math.hypot(bw, bh)
            last_frame[0] = t
            last_y_rel[0] = cand_y_rels[i_l]
            box_sizes[0].append(max(bw, bh))
            if is_override[i_l, 0]:
                stats["cls_continuity_overrides"] += 1
        if i_r is not None:
            c = cands[i_r]
            bw = float(c["box"][2] - c["box"][0])
            bh = float(c["box"][3] - c["box"][1])
            bbox_r[t] = c["box"]
            conf_r[t] = c["conf"]
            last_center[1] = centers[i_r]
            last_diag[1] = math.hypot(bw, bh)
            last_frame[1] = t
            last_y_rel[1] = cand_y_rels[i_r]
            box_sizes[1].append(max(bw, bh))
            if is_override[i_r, 1]:
                stats["cls_continuity_overrides"] += 1

    return bbox_l, bbox_r, conf_l, conf_r, stats


def build_execution_plan(
    *,
    video: str,
    output: str,
    bbox_npz: str = "",
    debug_sheet: str = "",
    conf: float = 0.25,
    batch_size: int = 32,
    rescale_factor: float = 2.0,
    person_expand: float = 1.25,
    volume: str = FLOWHMR_VOLUME_NAME,
    gpu: str = WILOR_GPU,
    profile: str | None = None,
) -> dict[str, Any]:
    """Validate local inputs and construct a $0 dry-run execution plan."""
    if not video:
        raise ValueError("--video is required")
    if not output:
        raise ValueError("--output is required")
    vid_p = Path(video)
    out_p = Path(output)
    bbox_p = Path(bbox_npz) if bbox_npz else None
    dbg_p = Path(debug_sheet) if debug_sheet else None

    video_meta: dict[str, Any] = {"exists": vid_p.is_file()}
    if vid_p.is_file():
        video_meta["size_bytes"] = vid_p.stat().st_size
        try:
            import cv2

            cap = cv2.VideoCapture(str(vid_p))
            if cap.isOpened():
                video_meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                video_meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                video_meta["fps"] = round(float(cap.get(cv2.CAP_PROP_FPS)), 3)
                video_meta["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        except ImportError:
            pass

    bbox_meta: dict[str, Any] | None = None
    if bbox_p is not None:
        bbox_meta = {"path": str(bbox_p), "exists": bbox_p.is_file()}
        if bbox_p.is_file():
            with np.load(bbox_p, allow_pickle=False) as d:
                bbox_meta["keys"] = list(d.files)
                if "bbox" in d:
                    bbox_meta["bbox_shape"] = list(d["bbox"].shape)

    return {
        "video": str(vid_p),
        "video_meta": video_meta,
        "bbox_npz": bbox_meta,
        "output": str(out_p),
        "debug_sheet": str(dbg_p) if dbg_p else None,
        "modal": {
            "app": "reach-wilor-hands",
            "gpu": gpu,
            "volume": volume,
            "cache_root": WILOR_CACHE_ROOT,
            "profile": profile or os.environ.get("MODAL_PROFILE") or "(default)",
            "scaledown_window": 2,
            "single_use_containers": True,
        },
        "inference": {
            "model": "rolpotamias/WiLoR (official, init_renderer=False, FP16, skip_blocks=True, no torch.compile)",
            "yolo_conf": float(conf),
            "batch_size": int(batch_size),
            "rescale_factor": float(rescale_factor),
            "person_expand": float(person_expand),
            "already_mirrored_left": True,
        },
        "checkpoints": {
            k: {"relpath": v["relpath"], "sha256": v["sha256"], "expected_bytes": v["expected_bytes"]}
            for k, v in WILOR_ASSETS.items()
        },
    }


# ---------------------------------------------------------------------------
# Modal App & Remote GPU Worker
# ---------------------------------------------------------------------------

try:
    if _CLI_DRY_RUN:
        modal = None
    else:
        import modal
except ImportError:
    modal = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(url: str, expected_sha256: str, expected_bytes: int | None = None) -> bytes:
    """Download URL into memory/buffer with streaming SHA256 verification."""
    req = urllib.request.Request(url, headers={"User-Agent": "REACH-WiLoR-Modal/1.0"})
    h = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            chunks.append(buf)
            total += len(buf)
    digest = h.hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(
            f"SHA256 mismatch for {url}: expected {expected_sha256}, got {digest} ({total} bytes)"
        )
    if expected_bytes is not None and total != expected_bytes:
        raise RuntimeError(f"Size mismatch for {url}: expected {expected_bytes} bytes, got {total}")
    return b"".join(chunks)


def _download_verified_to_file(
    url: str, dst: Path, expected_sha256: str, expected_bytes: int | None = None
) -> None:
    """Stream-download a large file to disk, verifying exact SHA256 before atomic rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "REACH-WiLoR-Modal/1.0"})
    h = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as f:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
                f.write(buf)
                total += len(buf)
        digest = h.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(
                f"SHA256 mismatch for {dst.name}: expected {expected_sha256}, got {digest} ({total} bytes)"
            )
        if expected_bytes is not None and total != expected_bytes:
            raise RuntimeError(f"Size mismatch for {dst.name}: expected {expected_bytes}, got {total}")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _ensure_wilor_checkpoints(cache_root: Path) -> tuple[dict[str, Path], bool]:
    """Ensure all 5 WiLoR checkpoints are cached, verified, and MANO_RIGHT.pkl is Chumpy-free.

    Returns (paths_dict, volume_dirty_bool).
    """
    cache_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    dirty = False

    for key, spec in WILOR_ASSETS.items():
        dst = cache_root / spec["relpath"]
        marker = dst.with_name(dst.name + ".sha256")
        paths[key] = dst

        if spec.get("sanitize_chumpy"):
            need_fetch = True
            if dst.is_file() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec["sha256"]:
                try:
                    with dst.open("rb") as f:
                        d = pickle.load(f)
                    if isinstance(d, dict) and tuple(d["shapedirs"].shape) == (778, 3, 10):
                        need_fetch = False
                except Exception:
                    need_fetch = True
            if need_fetch:
                print(f"[wilor-cache] Downloading & sanitizing {key}...", flush=True)
                raw_bytes = _download_verified(spec["url"], spec["sha256"], spec.get("expected_bytes"))
                clean_bytes = sanitize_mano_pkl_bytes(raw_bytes)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".pkl.tmp")
                tmp.write_bytes(clean_bytes)
                os.replace(tmp, dst)
                marker.write_text(spec["sha256"] + "\n", encoding="utf-8")
                dirty = True
            continue

        # Standard binary/text checkpoint file
        cache_ok = False
        if dst.is_file():
            size_ok = spec.get("expected_bytes") is None or dst.stat().st_size == spec["expected_bytes"]
            if size_ok and marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec["sha256"]:
                cache_ok = True
            elif size_ok:
                # Marker absent: verify SHA256 directly on existing file.
                actual = _sha256_file(dst)
                if actual == spec["sha256"]:
                    marker.write_text(spec["sha256"] + "\n", encoding="utf-8")
                    dirty = True
                    cache_ok = True

        if not cache_ok:
            print(f"[wilor-cache] Downloading & verifying {key} ({spec['expected_bytes'] / (1024**2):.1f} MiB)...", flush=True)
            _download_verified_to_file(spec["url"], dst, spec["sha256"], spec.get("expected_bytes"))
            marker.write_text(spec["sha256"] + "\n", encoding="utf-8")
            dirty = True

    return paths, dirty


def _install_headless_wilor_stubs() -> None:
    """Stub `pyrender` and `trimesh` so official `rolpotamias/WiLoR` imports cleanly headless."""
    _stub_type = type("_HeadlessStub", (), {})

    def _make_stub(mod_name: str) -> types.ModuleType:
        mod = types.ModuleType(mod_name)

        def _getattr(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _stub_type

        mod.__getattr__ = _getattr  # type: ignore[method-assign]
        return mod

    for name in ("pyrender", "trimesh"):
        if name not in sys.modules:
            sys.modules[name] = _make_stub(name)


def _cam_crop_to_full_np(
    cam_bbox: np.ndarray,
    box_center: np.ndarray,
    box_size: np.ndarray,
    img_size_wh: np.ndarray,
    focal_length: float,
) -> np.ndarray:
    """NumPy equivalent of `wilor.utils.renderer.cam_crop_to_full`."""
    img_w = img_size_wh[:, 0]
    img_h = img_size_wh[:, 1]
    cx = box_center[:, 0]
    cy = box_center[:, 1]
    bs = box_size * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_length / bs
    tx = (2.0 * (cx - 0.5 * img_w) / bs) + cam_bbox[:, 1]
    ty = (2.0 * (cy - 0.5 * img_h) / bs) + cam_bbox[:, 2]
    return np.stack([tx, ty, tz], axis=-1)


def _render_debug_sheet_png(
    frames_bgr: list[np.ndarray],
    bbox_l: np.ndarray,
    bbox_r: np.ndarray,
    conf_l: np.ndarray,
    conf_r: np.ndarray,
    kpts_2d_l: np.ndarray,
    kpts_2d_r: np.ndarray,
    person_bboxes: np.ndarray | None,
    person_expand: float,
    fps: float,
    clip_label: str,
) -> bytes:
    """Render a compact 4x4 visual debug contact sheet (blue=Left, red=Right + 2D keypoints)."""
    import cv2

    n_frames = len(frames_bgr)
    indices = np.linspace(0, max(n_frames - 1, 0), 16).round().astype(int).tolist()
    img_h, img_w = frames_bgr[0].shape[:2]

    # Target crisp tile height ~340 px preserving aspect ratio
    tile_h = 340
    tile_w = max(180, int(round(tile_h * img_w / max(img_h, 1))))
    sx = tile_w / float(img_w)
    sy = tile_h / float(img_h)

    blue_box = (255, 110, 20)   # BGR: vivid blue for Left
    blue_kpt = (255, 200, 90)
    red_box = (30, 55, 255)     # BGR: vivid red for Right
    red_kpt = (90, 140, 255)
    person_col = (120, 200, 120)

    tiles: list[np.ndarray] = []
    for fidx in indices:
        tile = cv2.resize(frames_bgr[fidx], (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        # Optional 1.25x person bbox reference outline
        if person_bboxes is not None and len(person_bboxes) > 0:
            pidx = fidx if len(person_bboxes) == n_frames else int(
                round(fidx * (len(person_bboxes) - 1) / max(n_frames - 1, 1))
            )
            epb = expand_bbox_xyxy(person_bboxes[pidx], person_expand)
            p1 = (int(round(epb[0] * sx)), int(round(epb[1] * sy)))
            p2 = (int(round(epb[2] * sx)), int(round(epb[3] * sy)))
            cv2.rectangle(tile, p1, p2, person_col, 1, cv2.LINE_AA)

        # Overlay Left (blue) and Right (red) hand boxes + projected 2D hand skeletons
        for side_lbl, box, conf, kpts, bcol, kcol in (
            ("L", bbox_l[fidx], float(conf_l[fidx]), kpts_2d_l[fidx], blue_box, blue_kpt),
            ("R", bbox_r[fidx], float(conf_r[fidx]), kpts_2d_r[fidx], red_box, red_kpt),
        ):
            if conf <= 0.0:
                continue
            x1, y1 = int(round(box[0] * sx)), int(round(box[1] * sy))
            x2, y2 = int(round(box[2] * sx)), int(round(box[3] * sy))
            cv2.rectangle(tile, (x1, y1), (x2, y2), bcol, 2, cv2.LINE_AA)

            # Draw projected 21-joint hand skeleton when finite
            if np.all(np.isfinite(kpts)):
                pts = np.stack([kpts[:, 0] * sx, kpts[:, 1] * sy], axis=-1)
                for a, b in HAND_BONES_21:
                    pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
                    pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
                    cv2.line(tile, pa, pb, kcol, 1, cv2.LINE_AA)
                for j in range(len(pts)):
                    pj = (int(round(pts[j, 0])), int(round(pts[j, 1])))
                    cv2.circle(tile, pj, 1 if j > 0 else 2, bcol, -1, cv2.LINE_AA)

            txt = f"{side_lbl} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ly = max(th + 4, y1 - 2)
            lx = max(2, min(x1, tile_w - tw - 6))
            cv2.rectangle(tile, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 2), bcol, -1)
            cv2.putText(tile, txt, (lx, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # Frame label top-left
        ftxt = f"f{fidx:03d} ({fidx / max(fps, 1e-3):.2f}s)"
        (fw, fh), _ = cv2.getTextSize(ftxt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(tile, (3, 3), (fw + 11, fh + 11), (20, 20, 20), -1)
        cv2.putText(tile, ftxt, (7, fh + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)

        # Bottom-left status badge if either hand missing
        miss = []
        if conf_l[fidx] <= 0.0:
            miss.append("L:--")
        if conf_r[fidx] <= 0.0:
            miss.append("R:--")
        if miss:
            mtxt = " ".join(miss)
            (mw, mh), _ = cv2.getTextSize(mtxt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.rectangle(tile, (3, tile_h - mh - 10), (mw + 11, tile_h - 3), (30, 30, 30), -1)
            cv2.putText(tile, mtxt, (7, tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 190, 190), 1, cv2.LINE_AA)

        tiles.append(tile)

    # Assemble 4x4 grid with thin dark borders + summary header
    pad = 4
    header_h = 40
    grid_w = 4 * tile_w + 5 * pad
    grid_h = header_h + 4 * tile_h + 5 * pad
    canvas = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)

    l_det = int(np.sum(conf_l > 0.0))
    r_det = int(np.sum(conf_r > 0.0))
    l_mean = float(np.mean(conf_l[conf_l > 0.0])) if l_det > 0 else 0.0
    r_mean = float(np.mean(conf_r[conf_r > 0.0])) if r_det > 0 else 0.0
    header = (
        f"WiLoR Stage-1 Audit | {clip_label} ({img_w}x{img_h} @ {fps:.1f}fps, T={n_frames}) | "
        f"L(BLUE): {l_det}/{n_frames} ({100.0 * l_det / max(n_frames, 1):.1f}%, conf={l_mean:.2f}) | "
        f"R(RED): {r_det}/{n_frames} ({100.0 * r_det / max(n_frames, 1):.1f}%, conf={r_mean:.2f})"
    )
    font_scale = 0.50
    (hw, _), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    if hw > grid_w - 20:
        font_scale = max(0.32, font_scale * (grid_w - 20) / float(hw))
    cv2.putText(canvas, header, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (240, 240, 240), 1, cv2.LINE_AA)

    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 4)
        y0 = header_h + pad + r * (tile_h + pad)
        x0 = pad + c * (tile_w + pad)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("Failed to encode 4x4 debug sheet PNG")
    return encoded.tobytes()


if modal is not None:
    app = modal.App("reach-wilor-hands")
    flowhmr_vol = modal.Volume.from_name(FLOWHMR_VOLUME_NAME, create_if_missing=False)

    # Lean CUDA image for official rolpotamias/WiLoR (zero pyrender, zero gradio, zero chumpy).
    wilor_image = (
        modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04", add_python="3.10")
        .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            extra_index_url="https://download.pytorch.org/whl/cu121",
        )
        .pip_install(
            "numpy<2",
            "scipy>=1.11,<2",
            "opencv-python-headless",
            "scikit-image",
            "smplx==0.1.28",
            "yacs",
            "timm==0.9.16",
            "einops",
            "pytorch-lightning>=2.0,<2.5",
            "ultralytics==8.1.34",
            "huggingface_hub>=0.25",
            "Pillow>=10",
        )
        .run_commands("git clone --depth 1 https://github.com/rolpotamias/WiLoR.git /opt/WiLoR")
        .pip_install("dill")
    )

    @app.function(
        image=wilor_image,
        gpu=WILOR_GPU,
        volumes={"/work": flowhmr_vol},
        cpu=4.0,
        memory=16384,
        timeout=900,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_wilor_gpu(
        video_bytes: bytes,
        video_name: str,
        bbox_npz_bytes: bytes | None = None,
        conf: float = 0.25,
        batch_size: int = 32,
        rescale_factor: float = 2.0,
        person_expand: float = 1.25,
        render_debug_sheet: bool = True,
    ) -> dict[str, Any]:
        """Run official rolpotamias/WiLoR (FP16 + skip_blocks, no torch.compile) on one video."""
        import cv2
        import torch

        t_total0 = time.perf_counter()

        # 1. Ensure checkpoints are cached & SHA256-verified on persistent /work/models/wilor
        t_cache0 = time.perf_counter()
        ckpt_paths, vol_dirty = _ensure_wilor_checkpoints(Path(WILOR_CACHE_ROOT))
        if vol_dirty:
            print("[wilor-cache] Committing verified checkpoints to Modal volume...", flush=True)
            flowhmr_vol.commit()
        t_cache = time.perf_counter() - t_cache0

        # 2. Decode video frames (BGR)
        t_dec0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="wilor_vid_") as tmp_dir:
            vid_path = Path(tmp_dir) / (Path(video_name).name or "clip.mp4")
            vid_path.write_bytes(video_bytes)
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV failed to open uploaded video {video_name!r}")
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            frames_bgr: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames_bgr.append(frame)
            cap.release()
        if not frames_bgr:
            raise RuntimeError(f"Decoded 0 frames from {video_name!r}")
        n_frames = len(frames_bgr)
        img_h, img_w = frames_bgr[0].shape[:2]
        t_decode = time.perf_counter() - t_dec0

        # Optional FlowHMR person bbox filter
        person_bboxes: np.ndarray | None = None
        if bbox_npz_bytes is not None:
            with np.load(io.BytesIO(bbox_npz_bytes), allow_pickle=False) as bd:
                if "bbox" not in bd:
                    raise KeyError(f"Expected 'bbox' array in --bbox-npz, found keys: {bd.files}")
                person_bboxes = np.asarray(bd["bbox"], dtype=np.float32)

        # 3. Import official rolpotamias/WiLoR cleanly headless + YOLO detector
        t_load0 = time.perf_counter()
        if "/opt/WiLoR" not in sys.path:
            sys.path.insert(0, "/opt/WiLoR")
        _install_headless_wilor_stubs()

        from ultralytics import YOLO
        from wilor.configs import get_config
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.models.wilor import WiLoR

        model_cfg = get_config(str(ckpt_paths["model_config.yaml"]), update_cachedir=False)
        model_cfg.defrost()
        assert model_cfg.MODEL.IMAGE_SIZE == 256, f"Unexpected IMAGE_SIZE={model_cfg.MODEL.IMAGE_SIZE}"
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
            model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        mano_dir = str(ckpt_paths["MANO_RIGHT.pkl"].parent)
        model_cfg.MANO.DATA_DIR = mano_dir
        model_cfg.MANO.MODEL_PATH = mano_dir
        model_cfg.MANO.MEAN_PARAMS = str(ckpt_paths["mano_mean_params.npz"])
        model_cfg.freeze()

        model = WiLoR(model_cfg, init_renderer=False)
        ckpt = torch.load(str(ckpt_paths["wilor_final.ckpt"]), map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing_k, unexpected_k = model.load_state_dict(state_dict, strict=False)
        del ckpt, state_dict

        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
        model = model.to(device).half().eval()
        model.backbone.skip_blocks = True  # Drops ViT blocks [25, 27, 26, 23, 24], no torch.compile

        detector = YOLO(str(ckpt_paths["detector.pt"]))
        t_load = time.perf_counter() - t_load0

        # 4. Run YOLO hand detector in FP16 GPU chunks
        t_det0 = time.perf_counter()
        raw_dets_per_frame: list[list[tuple[np.ndarray, int, float]]] = []
        det_chunk = max(1, int(batch_size))
        for start in range(0, n_frames, det_chunk):
            batch_frames = frames_bgr[start : start + det_chunk]
            results = detector(
                batch_frames,
                conf=float(conf),
                device=0,
                half=True,
                verbose=False,
            )
            for res in results:
                frame_dets: list[tuple[np.ndarray, int, float]] = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                    clss = res.boxes.cls.detach().cpu().numpy().astype(np.int32)
                    confs = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                    for b, c_id, cf in zip(xyxy, clss, confs):
                        if c_id in (0, 1):
                            frame_dets.append((b, int(c_id), float(cf)))
                raw_dets_per_frame.append(frame_dets)
        t_detect = time.perf_counter() - t_det0

        # 5. Associate Left (0) & Right (1) hands across frames within 1.25x person bbox
        t_assoc0 = time.perf_counter()
        bbox_l, bbox_r, conf_l, conf_r, assoc_stats = associate_hands_across_frames(
            raw_dets_per_frame,
            image_hw=(img_h, img_w),
            person_bboxes=person_bboxes,
            person_expand=person_expand,
        )
        t_assoc = time.perf_counter() - t_assoc0

        # 6. Prepare flat list of ViTDetDataset crops (ALWAYS using assigned anatomical is_right!)
        t_crop0 = time.perf_counter()
        crop_meta: list[tuple[int, int]] = []  # (frame_idx, side: 0=L, 1=R)
        crop_imgs: list[torch.Tensor] = []
        crop_centers: list[np.ndarray] = []
        crop_sizes: list[float] = []
        crop_rights: list[float] = []

        for fidx in range(n_frames):
            f_boxes = []
            f_rights = []
            f_sides = []
            if conf_l[fidx] > 0.0:
                f_boxes.append(bbox_l[fidx])
                f_rights.append(0.0)
                f_sides.append(0)
            if conf_r[fidx] > 0.0:
                f_boxes.append(bbox_r[fidx])
                f_rights.append(1.0)
                f_sides.append(1)
            if not f_boxes:
                continue
            ds = ViTDetDataset(
                model_cfg,
                frames_bgr[fidx],
                np.stack(f_boxes, axis=0),
                np.array(f_rights, dtype=np.float32),
                rescale_factor=float(rescale_factor),
                fp16=True,
            )
            for j, side in enumerate(f_sides):
                item = ds[j]
                crop_meta.append((fidx, side))
                crop_imgs.append(item["img"])
                crop_centers.append(np.asarray(item["box_center"], dtype=np.float32))
                crop_sizes.append(float(item["box_size"]))
                crop_rights.append(float(side))
        t_crop = time.perf_counter() - t_crop0

        # 7. Allocate outputs (identity SO(3) default on undetected frames)
        eye3 = np.eye(3, dtype=np.float32)
        global_orient_l = np.broadcast_to(eye3, (n_frames, 3, 3)).copy()
        global_orient_r = np.broadcast_to(eye3, (n_frames, 3, 3)).copy()
        hand_pose_l = np.broadcast_to(eye3, (n_frames, 15, 3, 3)).copy()
        hand_pose_r = np.broadcast_to(eye3, (n_frames, 15, 3, 3)).copy()
        betas_l = np.zeros((n_frames, 10), dtype=np.float32)
        betas_r = np.zeros((n_frames, 10), dtype=np.float32)
        keypoints_2d_l = np.full((n_frames, 21, 2), np.nan, dtype=np.float32)
        keypoints_2d_r = np.full((n_frames, 21, 2), np.nan, dtype=np.float32)

        # 8. Batched FP16 WiLoR forward pass + Left-hand M @ R @ M mirroring + 2D projection
        t_inf0 = time.perf_counter()
        n_crops = len(crop_imgs)
        fp32_fallback_batches = 0
        scaled_focal = float(model_cfg.EXTRA.FOCAL_LENGTH) / float(model_cfg.MODEL.IMAGE_SIZE) * float(max(img_w, img_h))

        with torch.no_grad():
            for start in range(0, n_crops, int(batch_size)):
                end = min(start + int(batch_size), n_crops)
                imgs_t = torch.stack(crop_imgs[start:end], dim=0).to(device, non_blocking=True)
                out = model({"img": imgs_t})

                go_t = out["pred_mano_params"]["global_orient"]
                hp_t = out["pred_mano_params"]["hand_pose"]
                bt_t = out["pred_mano_params"]["betas"]
                cam_t = out["pred_cam"]
                kp3d_t = out["pred_keypoints_3d"]

                if not (torch.isfinite(go_t).all() and torch.isfinite(hp_t).all()):
                    # Defensive FP32 fallback if an extreme crop ever overflows FP16.
                    fp32_fallback_batches += 1
                    model.float()
                    out = model({"img": imgs_t.float()})
                    go_t = out["pred_mano_params"]["global_orient"]
                    hp_t = out["pred_mano_params"]["hand_pose"]
                    bt_t = out["pred_mano_params"]["betas"]
                    cam_t = out["pred_cam"]
                    kp3d_t = out["pred_keypoints_3d"]
                    model.half()

                go_np = go_t.float().cpu().numpy()[:, 0]       # (B, 3, 3)
                hp_np = hp_t.float().cpu().numpy()             # (B, 15, 3, 3)
                bt_np = bt_t.float().cpu().numpy()             # (B, 10)
                cam_np = cam_t.float().cpu().numpy()           # (B, 3)
                kp3d_np = kp3d_t.float().cpu().numpy()         # (B, 21, 3)

                b_centers = np.stack(crop_centers[start:end], axis=0)
                b_sizes = np.array(crop_sizes[start:end], dtype=np.float32)
                b_rights = np.array(crop_rights[start:end], dtype=np.float32)
                b_img_wh = np.tile(np.array([[float(img_w), float(img_h)]], dtype=np.float32), (end - start, 1))

                mult = 2.0 * b_rights - 1.0  # -1 for Left, +1 for Right
                cam_adj = cam_np.copy()
                cam_adj[:, 1] *= mult
                cam_full = _cam_crop_to_full_np(cam_adj, b_centers, b_sizes, b_img_wh, scaled_focal)

                for bi in range(end - start):
                    fidx, side = crop_meta[start + bi]
                    kp3 = kp3d_np[bi].copy()
                    kp3[:, 0] *= mult[bi]
                    pts = kp3 + cam_full[bi][None, :]
                    z_safe = np.where(np.abs(pts[:, 2]) < 1e-6, 1e-6, pts[:, 2])
                    k2d = np.stack(
                        [
                            scaled_focal * (pts[:, 0] / z_safe) + 0.5 * img_w,
                            scaled_focal * (pts[:, 1] / z_safe) + 0.5 * img_h,
                        ],
                        axis=-1,
                    ).astype(np.float32)

                    if side == 0:
                        # Left hand: mirror via exact M @ R @ M conjugation (M = diag(-1, 1, 1))
                        global_orient_l[fidx] = mirror_left_rotmats(go_np[bi])
                        hand_pose_l[fidx] = mirror_left_rotmats(hp_np[bi])
                        betas_l[fidx] = bt_np[bi]
                        keypoints_2d_l[fidx] = k2d
                    else:
                        global_orient_r[fidx] = project_so3(go_np[bi])
                        hand_pose_r[fidx] = project_so3(hp_np[bi])
                        betas_r[fidx] = bt_np[bi]
                        keypoints_2d_r[fidx] = k2d

        torch.cuda.synchronize()
        t_infer = time.perf_counter() - t_inf0

        # 9. Serialize output NPZ into bytes
        npz_buf = io.BytesIO()
        np.savez_compressed(
            npz_buf,
            global_orient_L=global_orient_l,
            global_orient_R=global_orient_r,
            hand_pose_L=hand_pose_l,
            hand_pose_R=hand_pose_r,
            bbox_L=bbox_l,
            bbox_R=bbox_r,
            conf_L=conf_l,
            conf_R=conf_r,
            image_size_hw=np.array([img_h, img_w], dtype=np.int32),
            fps=np.float32(fps),
            already_mirrored_left=np.bool_(True),
            keypoints_2d_L=keypoints_2d_l,
            keypoints_2d_R=keypoints_2d_r,
            betas_L=betas_l,
            betas_R=betas_r,
        )

        # 10. Optional 4x4 visual debug contact sheet PNG
        t_dbg0 = time.perf_counter()
        debug_png_bytes: bytes | None = None
        if render_debug_sheet:
            debug_png_bytes = _render_debug_sheet_png(
                frames_bgr=frames_bgr,
                bbox_l=bbox_l,
                bbox_r=bbox_r,
                conf_l=conf_l,
                conf_r=conf_r,
                kpts_2d_l=keypoints_2d_l,
                kpts_2d_r=keypoints_2d_r,
                person_bboxes=person_bboxes,
                person_expand=person_expand,
                fps=fps,
                clip_label=Path(video_name).stem,
            )
        t_debug = time.perf_counter() - t_dbg0
        t_total = time.perf_counter() - t_total0

        l_det = int(np.sum(conf_l > 0.0))
        r_det = int(np.sum(conf_r > 0.0))
        both_det = int(np.sum((conf_l > 0.0) & (conf_r > 0.0)))
        report = {
            "clip": Path(video_name).stem,
            "gpu": torch.cuda.get_device_name(0),
            "frames": n_frames,
            "image_size_hw": [img_h, img_w],
            "fps": round(fps, 3),
            "total_crops": n_crops,
            "cache_downloaded": vol_dirty,
            "ckpt_missing_keys": len(missing_k),
            "ckpt_unexpected_keys": len(unexpected_k),
            "fp32_fallback_batches": fp32_fallback_batches,
            "detection": {
                "left_detected": l_det,
                "left_coverage_pct": round(100.0 * l_det / max(n_frames, 1), 2),
                "left_mean_conf": round(float(np.mean(conf_l[conf_l > 0.0])), 4) if l_det else 0.0,
                "right_detected": r_det,
                "right_coverage_pct": round(100.0 * r_det / max(n_frames, 1), 2),
                "right_mean_conf": round(float(np.mean(conf_r[conf_r > 0.0])), 4) if r_det else 0.0,
                "both_detected": both_det,
                "both_coverage_pct": round(100.0 * both_det / max(n_frames, 1), 2),
                **assoc_stats,
            },
            "timings_s": {
                "cache_check": round(t_cache, 2),
                "decode": round(t_decode, 2),
                "model_load": round(t_load, 2),
                "yolo_detect": round(t_detect, 2),
                "associate": round(t_assoc, 3),
                "crop_prep": round(t_crop, 2),
                "wilor_fp16_infer": round(t_infer, 2),
                "debug_sheet": round(t_debug, 2),
                "total_remote": round(t_total, 2),
            },
        }
        print(json.dumps(report, indent=2), flush=True)
        return {
            "npz_bytes": npz_buf.getvalue(),
            "debug_png_bytes": debug_png_bytes,
            "report": report,
        }

    @app.local_entrypoint()
    def main(
        video: str = "",
        output: str = "",
        bbox_npz: str = "",
        debug_sheet: str = "",
        conf: float = 0.25,
        batch_size: int = 32,
        rescale_factor: float = 2.0,
        person_expand: float = 1.25,
        dry_run: bool = False,
    ) -> None:
        plan = build_execution_plan(
            video=video,
            output=output,
            bbox_npz=bbox_npz,
            debug_sheet=debug_sheet,
            conf=conf,
            batch_size=batch_size,
            rescale_factor=rescale_factor,
            person_expand=person_expand,
        )
        if dry_run:
            print(json.dumps({"dry_run": True, **plan}, indent=2))
            return

        vid_p = Path(video)
        if not vid_p.is_file():
            raise FileNotFoundError(f"Input video not found: {vid_p}")
        bbox_bytes: bytes | None = None
        if bbox_npz:
            bp = Path(bbox_npz)
            if not bp.is_file():
                raise FileNotFoundError(f"FlowHMR bbox NPZ not found: {bp}")
            bbox_bytes = bp.read_bytes()

        t_wall0 = time.perf_counter()
        res = run_wilor_gpu.remote(
            video_bytes=vid_p.read_bytes(),
            video_name=vid_p.name,
            bbox_npz_bytes=bbox_bytes,
            conf=conf,
            batch_size=batch_size,
            rescale_factor=rescale_factor,
            person_expand=person_expand,
            render_debug_sheet=bool(debug_sheet),
        )
        t_wall = time.perf_counter() - t_wall0

        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(res["npz_bytes"])

        if debug_sheet and res.get("debug_png_bytes"):
            dbg_p = Path(debug_sheet)
            dbg_p.parent.mkdir(parents=True, exist_ok=True)
            dbg_p.write_bytes(res["debug_png_bytes"])

        summary = {
            "ok": True,
            "output": str(out_p),
            "debug_sheet": str(Path(debug_sheet)) if debug_sheet else None,
            "wall_elapsed_s": round(t_wall, 2),
            "report": res["report"],
        }
        print(json.dumps(summary, indent=2), flush=True)


def _cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run official rolpotamias/WiLoR 3D hand capture on Modal GPU (or --dry-run locally)."
    )
    ap.add_argument("--video", required=True, help="Local 30 fps FlowHMR working video (.mp4)")
    ap.add_argument("--output", required=True, help="Destination path for wilor_hands.npz")
    ap.add_argument("--bbox-npz", default="", help="Optional FlowHMR *_bbox.npz for 1.25x person filtering")
    ap.add_argument("--debug-sheet", default="", help="Optional destination PNG for 4x4 visual debug audit")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO hand detector confidence threshold (default 0.25)")
    ap.add_argument("--batch-size", type=int, default=32, help="FP16 WiLoR batch size (default 32)")
    ap.add_argument("--rescale-factor", type=float, default=2.0, help="WiLoR bbox padding factor (default 2.0)")
    ap.add_argument("--person-expand", type=float, default=1.25, help="Person bbox expansion factor (default 1.25)")
    ap.add_argument("--volume", default=FLOWHMR_VOLUME_NAME, help="Modal volume name (default: REACH_FLOWHMR_VOLUME or flowhmr-data)")
    ap.add_argument("--gpu", default=WILOR_GPU, help="Modal GPU spec (default: REACH_WILOR_GPU or L40S)")
    ap.add_argument("--profile", default=os.environ.get("MODAL_PROFILE"), help="Optional Modal profile name")
    ap.add_argument("--dry-run", action="store_true", help="Inspect execution plan locally at $0 compute cost")
    args = ap.parse_args(argv)

    plan = build_execution_plan(
        video=args.video,
        output=args.output,
        bbox_npz=args.bbox_npz,
        debug_sheet=args.debug_sheet,
        conf=args.conf,
        batch_size=args.batch_size,
        rescale_factor=args.rescale_factor,
        person_expand=args.person_expand,
        volume=args.volume,
        gpu=args.gpu,
        profile=args.profile,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return 0

    if modal is None:
        raise ImportError(
            "Modal Python SDK not installed. Run `python -m pip install modal` and `modal setup`."
        )

    vid_p = Path(args.video)
    if not vid_p.is_file():
        raise FileNotFoundError(f"Input video not found: {vid_p}")
    bbox_bytes = Path(args.bbox_npz).read_bytes() if args.bbox_npz else None

    t_wall0 = time.perf_counter()
    with app.run():
        res = run_wilor_gpu.remote(
            video_bytes=vid_p.read_bytes(),
            video_name=vid_p.name,
            bbox_npz_bytes=bbox_bytes,
            conf=args.conf,
            batch_size=args.batch_size,
            rescale_factor=args.rescale_factor,
            person_expand=args.person_expand,
            render_debug_sheet=bool(args.debug_sheet),
        )
    t_wall = time.perf_counter() - t_wall0

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(res["npz_bytes"])

    if args.debug_sheet and res.get("debug_png_bytes"):
        dbg_p = Path(args.debug_sheet)
        dbg_p.parent.mkdir(parents=True, exist_ok=True)
        dbg_p.write_bytes(res["debug_png_bytes"])

    print(
        json.dumps(
            {
                "ok": True,
                "output": str(out_p),
                "debug_sheet": str(Path(args.debug_sheet)) if args.debug_sheet else None,
                "wall_elapsed_s": round(t_wall, 2),
                "report": res["report"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
