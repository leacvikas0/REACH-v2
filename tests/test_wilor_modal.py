"""Fast $0 local unit tests for `integrations/wilor_modal.py` (CPU-only, no Modal/GPU required)."""
from __future__ import annotations

import importlib.util
import io
import json
import pickle
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
WILOR_MODAL_PATH = REPO_ROOT / "integrations" / "wilor_modal.py"


def _load_wilor_modal():
    spec = importlib.util.spec_from_file_location("_test_wilor_modal", WILOR_MODAL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _box_xyxy(cx: float, cy: float, size: float = 40.0) -> np.ndarray:
    half = 0.5 * size
    return np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def _make_mock_chumpy_mano_pkl() -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Serialize a synthetic MANO_RIGHT.pkl containing genuine `chumpy.ch.Ch`,
    `chumpy.reordering.Select`, and `scipy.sparse.csc_matrix` opcodes, then clean up
    the temporary fake `chumpy` modules so the caller tests with zero `chumpy` installed.
    """
    rng = np.random.default_rng(7)
    base_sd = rng.normal(0.0, 0.01, size=(778, 3, 20)).astype(np.float64)
    # Exact flat indices selecting base_sd[:, :, :10]
    grid_v, grid_c, grid_k = np.meshgrid(
        np.arange(778), np.arange(3), np.arange(10), indexing="ij"
    )
    idxs = (grid_v * 60 + grid_c * 20 + grid_k).ravel().astype(np.int64)
    v_template = rng.normal(0.0, 0.05, size=(778, 3)).astype(np.float64)
    j_dense = np.zeros((16, 778), dtype=np.float64)
    for j in range(16):
        j_dense[j, j * 10 : j * 10 + 5] = 0.2
    j_sparse = csc_matrix(j_dense)

    chumpy_pkg = types.ModuleType("chumpy")
    chumpy_ch = types.ModuleType("chumpy.ch")
    chumpy_reord = types.ModuleType("chumpy.reordering")

    class Ch:
        def __init__(self, x):
            self.x = x

        def __getstate__(self):
            return {"x": self.x, "_dirty_vars": set()}

    class Select:
        def __init__(self, a, idxs_arr, preferred_shape):
            self.a = a
            self.idxs = idxs_arr
            self.preferred_shape = preferred_shape

        def __getstate__(self):
            return {
                "a": self.a,
                "idxs": self.idxs,
                "preferred_shape": self.preferred_shape,
                "_dirty_vars": set(),
            }

    Ch.__module__ = "chumpy.ch"
    Ch.__qualname__ = "Ch"
    Select.__module__ = "chumpy.reordering"
    Select.__qualname__ = "Select"
    chumpy_ch.Ch = Ch  # type: ignore[attr-defined]
    chumpy_reord.Select = Select  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in ("chumpy", "chumpy.ch", "chumpy.reordering")}
    try:
        sys.modules["chumpy"] = chumpy_pkg
        sys.modules["chumpy.ch"] = chumpy_ch
        sys.modules["chumpy.reordering"] = chumpy_reord

        payload = {
            "v_template": v_template,
            "shapedirs": Select(Ch(base_sd), idxs, (778, 3, 10)),
            "posedirs": np.zeros((778, 3, 135), dtype=np.float64),
            "J_regressor": j_sparse,
            "weights": np.full((778, 16), 1.0 / 16.0, dtype=np.float64),
            "kintree_table": np.zeros((2, 16), dtype=np.int64),
            "hands_mean": np.zeros((45,), dtype=np.float64),
            "hands_components": np.eye(45, dtype=np.float64),
            "f": np.zeros((1538, 3), dtype=np.uint32),
        }
        raw = pickle.dumps(payload, protocol=2)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    return raw, v_template, base_sd[:, :, :10], j_dense


class TestWiLoRModal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wm = _load_wilor_modal()

    def test_cluster_duplicate_detections_merges_dual_class_and_keeps_adjacent(self) -> None:
        # 1. Near-identical dual-class boxes on the same physical hand (IoU > 0.85) -> merged
        box_hi = _box_xyxy(200.0, 300.0, 44.0)
        box_lo = _box_xyxy(201.5, 299.0, 44.0)
        self.assertGreaterEqual(self.wm.box_iou(box_hi, box_lo), 0.65)
        clusters = self.wm._cluster_duplicate_detections(
            [(box_lo, 0, 0.34), (box_hi, 1, 0.86)], dup_iou=0.65
        )
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["best_cls"], 1)
        self.assertAlmostEqual(clusters[0]["conf"], 0.86, places=5)
        self.assertAlmostEqual(clusters[0]["cls_conf"][0], 0.34, places=5)
        self.assertAlmostEqual(clusters[0]["cls_conf"][1], 0.86, places=5)
        np.testing.assert_allclose(clusters[0]["box"], box_hi)

        # 2. Distinct adjacent / partially overlapping hands (IoU ~ 0.36 < 0.65) -> kept separate
        hand_l = _box_xyxy(200.0, 300.0, 44.0)
        hand_r = _box_xyxy(218.0, 300.0, 44.0)
        iou_adj = self.wm.box_iou(hand_l, hand_r)
        self.assertGreater(iou_adj, 0.25)
        self.assertLess(iou_adj, 0.65)
        clusters_adj = self.wm._cluster_duplicate_detections(
            [(hand_l, 0, 0.78), (hand_r, 1, 0.82)], dup_iou=0.65
        )
        self.assertEqual(len(clusters_adj), 2)

    def test_associate_crossing_arms_without_lr_swap(self) -> None:
        # Left hand sweeps left-to-right (x: 200 -> 400); Right hand sweeps right-to-left (x: 400 -> 200)
        # passing directly past each other around x=300 without swapping sides.
        t_len = 11
        pb = np.tile(np.array([[100.0, 100.0, 500.0, 620.0]], dtype=np.float32), (t_len, 1))
        xs_l = np.linspace(200.0, 400.0, t_len)
        xs_r = np.linspace(400.0, 200.0, t_len)
        dets = []
        for t in range(t_len):
            # Slight vertical offset (18 px) at crossover so IoU < 0.65 (two distinct real hands)
            dets.append(
                [
                    (_box_xyxy(float(xs_l[t]), 280.0, 40.0), 0, 0.82),
                    (_box_xyxy(float(xs_r[t]), 298.0, 40.0), 1, 0.84),
                ]
            )
        bl, br, cl, cr, st = self.wm.associate_hands_across_frames(
            dets, image_size_hw=(682, 720), person_bboxes=pb, person_expand=1.25
        )
        self.assertTrue(np.all(cl > 0.80))
        self.assertTrue(np.all(cr > 0.80))
        cx_l = 0.5 * (bl[:, 0] + bl[:, 2])
        cx_r = 0.5 * (br[:, 0] + br[:, 2])
        np.testing.assert_allclose(cx_l, xs_l, atol=1e-4)
        np.testing.assert_allclose(cx_r, xs_r, atol=1e-4)
        self.assertEqual(st["teleport_rejections"], 0)
        self.assertEqual(st["foot_zone_rejections"], 0)

    def test_associate_rejects_multiframe_white_boot_teleport_and_reacquires(self) -> None:
        # Reproduces real white-boot teleport lock-in:
        #   t=0..3: real Right hand stable at upper torso (cy=280, y_rel=0.23)
        #   t=4:    real Right hand drops out
        #   t=5..9: 5 consecutive false-positive white boot detections 325 px lower in bottom 15%
        #           (cy=605, y_rel=0.93) with cls=1 conf=0.58
        #   t=10..12: real Right hand reappears near (cy=295, y_rel=0.27)
        t_len = 13
        pb = np.tile(np.array([[150.0, 170.0, 410.0, 640.0]], dtype=np.float32), (t_len, 1))
        dets: list[list[tuple[np.ndarray, int, float]]] = []
        for t in range(t_len):
            frame_d: list[tuple[np.ndarray, int, float]] = [
                (_box_xyxy(350.0, 290.0, 40.0), 0, 0.80),  # Left hand stays steady
            ]
            if t <= 3:
                frame_d.append((_box_xyxy(220.0 + 3.0 * t, 280.0, 40.0), 1, 0.78))
            elif t == 4:
                pass  # 1-frame real hand dropout
            elif 5 <= t <= 9:
                # 5 consecutive boot false positives in bottom 15% of person bbox (y_rel = 0.926)
                frame_d.append((_box_xyxy(195.0, 605.0, 46.0), 1, 0.58))
            else:
                # Real Right hand returns near previous torso location
                frame_d.append((_box_xyxy(235.0 + 3.0 * (t - 10), 295.0, 40.0), 1, 0.72))
            dets.append(frame_d)

        bl, br, cl, cr, st = self.wm.associate_hands_across_frames(
            dets, image_hw=(682, 720), person_bboxes=pb, person_expand=1.25
        )
        # Left hand tracked on every frame
        self.assertTrue(np.all(cl > 0.75))
        # Right hand: present t=0..3, ALL 5 boot frames t=5..9 rejected (plus dropout t=4),
        # cleanly re-acquired at t=10..12
        self.assertTrue(np.all(cr[:4] > 0.70))
        self.assertTrue(np.all(cr[4:10] == 0.0), msg=f"Boot frames leaked into conf_R: {cr[4:10]}")
        self.assertTrue(np.all(cr[10:] > 0.70), msg=f"Failed to re-acquire real hand: {cr[10:]}")
        cy_reacq = 0.5 * (br[10, 1] + br[10, 3])
        self.assertAlmostEqual(cy_reacq, 295.0, places=3)
        self.assertEqual(st["foot_zone_rejections"], 5)

    def test_associate_rejects_horizontal_teleport_without_person_bbox(self) -> None:
        # Even without person_bboxes, a sudden 360 px 1-frame teleport must be rejected.
        dets = [
            [(_box_xyxy(140.0, 260.0, 40.0), 0, 0.85)],
            [(_box_xyxy(146.0, 262.0, 40.0), 0, 0.84)],
            [(_box_xyxy(510.0, 260.0, 40.0), 0, 0.55)],  # 364 px 1-frame teleport (> 0.18*diag)
            [(_box_xyxy(152.0, 265.0, 40.0), 0, 0.83)],
        ]
        bl, _, cl, _, st = self.wm.associate_hands_across_frames(
            dets, image_hw=(682, 720), person_bboxes=None
        )
        self.assertGreater(cl[0], 0.8)
        self.assertGreater(cl[1], 0.8)
        self.assertEqual(cl[2], 0.0)
        self.assertGreater(cl[3], 0.8)
        self.assertAlmostEqual(0.5 * (bl[3, 0] + bl[3, 2]), 152.0, places=3)
        self.assertEqual(st["teleport_rejections"], 1)

    def test_associate_preserves_smooth_downward_reach_to_floor(self) -> None:
        # A real hand smoothly descending from chest (y_rel=0.25) down to touch toes/floor (y_rel=0.95)
        # must NOT be falsely rejected by either the teleport or foot-zone plunge gate.
        t_len = 14
        pb = np.tile(np.array([[150.0, 170.0, 410.0, 640.0]], dtype=np.float32), (t_len, 1))
        ys = np.linspace(288.0, 616.0, t_len)  # ~25 px/frame, y_rel 0.25 -> 0.95
        dets = [[(_box_xyxy(260.0, float(y), 42.0), 1, 0.78)] for y in ys]

        _, br, _, cr, st = self.wm.associate_hands_across_frames(
            dets, image_hw=(682, 720), person_bboxes=pb, person_expand=1.25
        )
        self.assertTrue(np.all(cr > 0.70), msg=f"Smooth reach falsely dropped frames: {cr}")
        cy = 0.5 * (br[:, 1] + br[:, 3])
        np.testing.assert_allclose(cy, ys, atol=1e-4)
        self.assertEqual(st["teleport_rejections"], 0)
        self.assertEqual(st["foot_zone_rejections"], 0)

    def test_associate_does_not_steal_single_hand_onto_absent_side(self) -> None:
        # When Right hand drops out on boot and Left hand moves moderately near Right's old spot
        # with cls=0 conf=0.39, Left must keep its own class instead of being stolen by Right.
        pb = np.tile(np.array([[150.0, 170.0, 410.0, 640.0]], dtype=np.float32), (3, 1))
        dets = [
            [(_box_xyxy(330.0, 290.0, 40.0), 0, 0.80), (_box_xyxy(245.0, 290.0, 40.0), 1, 0.80)],
            [(_box_xyxy(320.0, 290.0, 40.0), 0, 0.75), (_box_xyxy(190.0, 605.0, 46.0), 1, 0.55)],  # R boot rejected
            [(_box_xyxy(255.0, 290.0, 40.0), 0, 0.39), (_box_xyxy(190.0, 605.0, 46.0), 1, 0.55)],  # L moved left
        ]
        _, _, cl, cr, st = self.wm.associate_hands_across_frames(
            dets, image_hw=(682, 720), person_bboxes=pb, person_expand=1.25
        )
        self.assertGreater(cl[2], 0.38)
        self.assertEqual(cr[2], 0.0)
        self.assertEqual(st["cls_continuity_overrides"], 0)
        self.assertEqual(st["foot_zone_rejections"], 2)

    def test_mirror_left_rotmats_and_project_so3_invariants_and_sanitization(self) -> None:
        rng = np.random.default_rng(123)
        rotvecs = rng.normal(0.0, 0.8, size=(15, 3))
        mats = Rotation.from_rotvec(rotvecs).as_matrix()

        # 1. Noisy matrix + improper reflection matrix projected onto exact SO(3)
        noisy = mats + rng.normal(0.0, 0.03, size=mats.shape)
        proj = self.wm.project_so3(noisy)
        self.assertEqual(proj.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.det(proj), np.ones(15), atol=1e-5)
        np.testing.assert_allclose(proj @ np.swapaxes(proj, -1, -2), np.broadcast_to(np.eye(3), (15, 3, 3)), atol=1e-5)

        refl = np.diag([-1.0, 1.0, 1.0]) @ mats[0]
        self.assertLess(np.linalg.det(refl), 0.0)
        proj_refl = self.wm.project_so3(refl)
        self.assertAlmostEqual(float(np.linalg.det(proj_refl)), 1.0, places=5)

        # 2. Exact Left-hand mirror involution M(M(R)) == R and rotvec sign [+wx, -wy, -wz]
        mirrored = self.wm.mirror_left_rotmats(mats)
        double_mirrored = self.wm.mirror_left_rotmats(mirrored)
        np.testing.assert_allclose(double_mirrored, mats.astype(np.float32), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(mirrored), np.ones(15), atol=1e-5)
        rv_mir = Rotation.from_matrix(mirrored).as_rotvec()
        np.testing.assert_allclose(rv_mir, rotvecs * np.array([1.0, -1.0, -1.0]), atol=1e-5)

        # 3. NaN / Inf / zero sanitization -> exact finite identity SO(3)
        degenerate = np.stack(
            [
                np.zeros((3, 3), dtype=np.float64),
                np.full((3, 3), np.nan, dtype=np.float64),
                np.full((3, 3), np.inf, dtype=np.float64),
                mats[0],
            ],
            axis=0,
        )
        sanitized = self.wm.project_so3(degenerate)
        self.assertTrue(np.all(np.isfinite(sanitized)))
        np.testing.assert_allclose(np.linalg.det(sanitized), np.ones(4), atol=1e-5)
        for idx in (0, 1, 2):
            np.testing.assert_allclose(sanitized[idx], np.eye(3, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(sanitized[3], mats[0].astype(np.float32), atol=1e-5)

        mir_sanitized = self.wm.mirror_left_rotmats(degenerate)
        self.assertTrue(np.all(np.isfinite(mir_sanitized)))
        np.testing.assert_allclose(np.linalg.det(mir_sanitized), np.ones(4), atol=1e-5)
        for idx in (0, 1, 2):
            np.testing.assert_allclose(mir_sanitized[idx], np.eye(3, dtype=np.float32), atol=1e-6)

    def test_sanitize_mano_pkl_bytes_strips_chumpy_and_sparse(self) -> None:
        raw_bytes, exp_v, exp_sd, exp_j = _make_mock_chumpy_mano_pkl()
        self.assertNotIn("chumpy", sys.modules)
        # Confirm raw bytes genuinely cannot be loaded by standard pickle without chumpy
        with self.assertRaises(ModuleNotFoundError):
            pickle.loads(raw_bytes)

        clean_bytes = self.wm.sanitize_mano_pkl_bytes(raw_bytes)
        loaded = pickle.loads(clean_bytes)
        self.assertIsInstance(loaded, dict)
        self.assertIsInstance(loaded["shapedirs"], np.ndarray)
        self.assertEqual(loaded["shapedirs"].shape, (778, 3, 10))
        np.testing.assert_allclose(loaded["shapedirs"], exp_sd, atol=1e-12)
        self.assertIsInstance(loaded["J_regressor"], np.ndarray)
        self.assertEqual(loaded["J_regressor"].shape, (16, 778))
        np.testing.assert_allclose(loaded["J_regressor"], exp_j, atol=1e-12)
        np.testing.assert_allclose(loaded["v_template"], exp_v, atol=1e-12)

    def test_cam_crop_to_full_np_accuracy_and_symmetry(self) -> None:
        # Centered crop at image center (360, 341) with cam=[0.8, 0.1, -0.05], box_size=100, focal=5000
        cam_bbox = np.array([[0.8, 0.1, -0.05], [0.8, -0.1, -0.05]], dtype=np.float32)
        box_center = np.array([[360.0, 341.0], [360.0, 341.0]], dtype=np.float32)
        box_size = np.array([100.0, 100.0], dtype=np.float32)
        img_size_wh = np.array([[720.0, 682.0], [720.0, 682.0]], dtype=np.float32)
        focal = 5000.0

        full = self.wm._cam_crop_to_full_np(cam_bbox, box_center, box_size, img_size_wh, focal)
        self.assertEqual(full.shape, (2, 3))
        # At image center, tx = cam_bbox[:, 1], ty = cam_bbox[:, 2], tz = 2*f / (b*s) = 10000 / 80 = 125.0
        np.testing.assert_allclose(full[0], [0.1, -0.05, 125.0], atol=1e-5)
        np.testing.assert_allclose(full[1], [-0.1, -0.05, 125.0], atol=1e-5)

        # Off-center crop: box shifted +80 px right of center -> tx shifts by 2*80 / 80 = +2.0
        box_shifted = np.array([[440.0, 341.0]], dtype=np.float32)
        full_shift = self.wm._cam_crop_to_full_np(
            cam_bbox[:1], box_shifted, box_size[:1], img_size_wh[:1], focal
        )
        np.testing.assert_allclose(full_shift[0], [2.1, -0.05, 125.0], atol=1e-5)

    def test_build_execution_plan_dry_run_cpu_import_and_zero_credential_leaks(self) -> None:
        # 1. Validation errors
        with self.assertRaises(ValueError):
            self.wm.build_execution_plan(video="", output="out.npz")
        with self.assertRaises(ValueError):
            self.wm.build_execution_plan(video="clip.mp4", output="")

        # 2. Dry-run CLI execution ($0, no Modal invoked) + bbox npz metadata inspection
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_vid = root / "clip_30fps.mp4"
            fake_vid.write_bytes(b"not-a-real-mp4")
            fake_bbox = root / "clip_bbox.npz"
            np.savez(fake_bbox, bbox=np.zeros((24, 4), dtype=np.float32), start_end=np.array([0, 23]))
            out_npz = root / "hands.npz"
            dbg_png = root / "debug.png"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(WILOR_MODAL_PATH),
                    "--video",
                    str(fake_vid),
                    "--bbox-npz",
                    str(fake_bbox),
                    "--output",
                    str(out_npz),
                    "--debug-sheet",
                    str(dbg_png),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"dry-run stderr: {proc.stderr}")
            plan = json.loads(proc.stdout)
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["bbox_npz"]["bbox_shape"], [24, 4])
            self.assertTrue(plan["modal"]["single_use_containers"])
            self.assertEqual(plan["modal"]["scaledown_window"], 2)
            self.assertTrue(plan["inference"]["already_mirrored_left"])
            self.assertEqual(
                set(plan["checkpoints"].keys()),
                {"wilor_final.ckpt", "detector.pt", "model_config.yaml", "mano_mean_params.npz", "MANO_RIGHT.pkl"},
            )

        # 3. Clean CPU-only importability when modal, torch, and cv2 are unavailable
        probe = (
            "import sys, importlib.util\n"
            "class _Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('modal', 'torch', 'cv2'):\n"
            "            raise ModuleNotFoundError(name)\n"
            "sys.meta_path.insert(0, _Block())\n"
            f"spec = importlib.util.spec_from_file_location('wm_cpu', r'{WILOR_MODAL_PATH}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert mod.modal is None\n"
            "print('CPU_IMPORT_OK')\n"
        )
        proc_cpu = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_cpu.returncode, 0, msg=f"CPU import failed: {proc_cpu.stderr}")
        self.assertIn("CPU_IMPORT_OK", proc_cpu.stdout)

        # 4. Zero hardcoded personal Modal profiles, tokens, or local user paths
        src = WILOR_MODAL_PATH.read_text(encoding="utf-8")
        forbidden_patterns = (
            re.compile(r'MODAL_PROFILE\s*=\s*["\'](?!\s*["\'])[A-Za-z0-9_.-]+["\']'),
            re.compile(r'profile\s*=\s*["\'](?!default|\(default\))[A-Za-z0-9_.-]+["\']'),
            re.compile(r"hf_[A-Za-z0-9]{20,}"),
            re.compile(r"(?<![A-Za-z0-9])(ak|as)-[A-Za-z0-9]{12,}"),
            re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9_.-]+"),
            re.compile(r"BEGIN (OPENSSH|RSA|EC) PRIVATE KEY"),
        )
        for pat in forbidden_patterns:
            self.assertIsNone(
                pat.search(src),
                msg=f"Forbidden credential/profile/path pattern {pat.pattern!r} found in wilor_modal.py",
            )


if __name__ == "__main__":
    unittest.main()
