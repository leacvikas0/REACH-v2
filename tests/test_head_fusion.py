"""Unit and end-to-end invariant tests for Stage-1B 3D Head & Gaze Intention Fusion."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from _fixtures import build_diverse_rig, make_synthetic_flowhmr_clip
from integrations.head_capture import (
    compute_face_confidence,
    compute_person_head_roi,
    compute_tracked_face_roi,
    project_nearest_so3,
    rotmat_to_head_euler_deg,
)
from reachkit.head_fusion import (
    OPENCV_TO_OPENGL_DIAG,
    SMPLH_HEAD_IDX,
    SMPLH_NECK_IDX,
    SMPLH_SPINE2_IDX,
    _bridge_head_quats_and_weights,
    _compute_head_velocity_gate,
    clamp_cervical_rotation,
    compute_head_ray_rotation_gl,
    compute_smplh_fk,
    decompose_head_euler_deg,
    fuse_head_into_flowhmr,
    main as head_fusion_main,
    split_neck_head_geodesic,
)
from reachkit.kinematics import check_smoothness
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.skeleton import detect_rest_basis, resolve_humanoid_bones
from reachkit.synthetic import build_chibi_humanoid_rig


def _geodesic_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    s0 = rel[2, 1] - rel[1, 2]
    s1 = rel[0, 2] - rel[2, 0]
    s2 = rel[1, 0] - rel[0, 1]
    sin_term = 0.5 * math.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    cos_term = 0.5 * (float(np.trace(rel)) - 1.0)
    return math.degrees(math.atan2(sin_term, cos_term))


def _make_head_rot_euler(pitch_up_deg: float, yaw_left_deg: float, roll_ccw_deg: float) -> np.ndarray:
    """Construct exact OpenGL / SMPL-H head rotation from `(pitch_up, yaw_left, roll_ccw)` deg."""
    return Rotation.from_euler(
        "YXZ", [float(yaw_left_deg), -float(pitch_up_deg), float(roll_ccw_deg)], degrees=True
    ).as_matrix()


def _make_synthetic_head_data(
    r_head_cam: np.ndarray,
    *,
    conf: np.ndarray | float = 0.95,
    face_bbox: np.ndarray | None = None,
    image_size_hw: tuple[int, int] = (720, 540),
    fps: float = 30.0,
) -> dict[str, np.ndarray]:
    t_len = len(r_head_cam)
    h_px, w_px = image_size_hw
    if face_bbox is None:
        # Centered face bbox so off-center ray correction is exact identity unless explicitly shifted
        cx, cy = 0.5 * w_px, 0.5 * h_px
        face_bbox = np.tile(np.array([cx - 32.0, cy - 32.0, cx + 32.0, cy + 32.0], dtype=np.float32), (t_len, 1))
    if np.isscalar(conf):
        conf_arr = np.full(t_len, float(conf), dtype=np.float32)
    else:
        conf_arr = np.asarray(conf, dtype=np.float32)
    return {
        "head_rot_cam": np.asarray(r_head_cam, dtype=np.float32),
        "face_bbox": np.asarray(face_bbox, dtype=np.float32),
        "conf": conf_arr,
        "image_size_hw": np.array([h_px, w_px], dtype=np.int32),
        "fps": np.float32(fps),
    }


class TestPurityAndCaptureHelpers(unittest.TestCase):
    def test_head_fusion_has_zero_heavy_ml_imports(self) -> None:
        """reachkit/head_fusion.py must be 100% pure Python + NumPy + SciPy."""
        mod_path = Path(__file__).resolve().parents[1] / "reachkit" / "head_fusion.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        forbidden = {"cv2", "mediapipe", "torch", "torchvision", "bpy", "modal", "ultralytics", "smplx"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), msg=f"Forbidden imports found: {imported & forbidden}")

    def test_head_capture_has_lazy_vision_imports_and_clean_helpers(self) -> None:
        """integrations/head_capture.py keeps cv2/mediapipe out of top-level imports and validates SO(3)/conf."""
        mod_path = Path(__file__).resolve().parents[1] / "integrations" / "head_capture.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        top_level: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level.add(node.module.split(".")[0])
        self.assertEqual(top_level & {"cv2", "mediapipe"}, set())

        # SO(3) projection sanitizes noise, rejects zeros/NaNs/reflections
        r_gt = _make_head_rot_euler(12.0, -18.0, 24.0)
        r_proj, ok = project_nearest_so3(r_gt + 1e-3 * np.array([[1, -1, 0], [0, 1, 1], [-1, 0, 1]]))
        self.assertTrue(ok)
        self.assertAlmostEqual(float(np.linalg.det(r_proj)), 1.0, places=12)
        np.testing.assert_allclose(r_proj.T @ r_proj, np.eye(3), atol=1e-12)
        p, y, rl = rotmat_to_head_euler_deg(r_gt)
        self.assertAlmostEqual(p, 12.0, delta=1e-5)
        self.assertAlmostEqual(y, -18.0, delta=1e-5)
        self.assertAlmostEqual(rl, 24.0, delta=1e-5)

        for bad in (np.zeros((3, 3)), np.full((3, 3), np.nan), np.diag([-1.0, 1.0, 1.0])):
            r_bad, ok_bad = project_nearest_so3(bad)
            self.assertFalse(ok_bad)
            np.testing.assert_allclose(r_bad, np.eye(3), atol=1e-15)

        # Confidence scoring: strong frontal face vs zero/tiny/extreme-profile/flipped eyes
        c_good = compute_face_confidence(
            np.eye(3), [100.0, 100.0, 160.0, 160.0], eye_dist_px=34.0, forehead_chin_px=56.0, eye_vec_2d=(34.0, 0.0)
        )
        self.assertGreater(c_good, 0.95)
        c_tiny = compute_face_confidence(
            np.eye(3), [100.0, 100.0, 114.0, 114.0], eye_dist_px=5.0, forehead_chin_px=10.0, eye_vec_2d=(5.0, 0.0)
        )
        self.assertEqual(c_tiny, 0.0)
        c_flipped = compute_face_confidence(
            np.eye(3), [100.0, 100.0, 160.0, 160.0], eye_dist_px=34.0, forehead_chin_px=56.0, eye_vec_2d=(-34.0, 0.0)
        )
        self.assertEqual(c_flipped, 0.0)

        # ROI helpers
        cx, cy, side = compute_person_head_roi([100.0, 60.0, 400.0, 660.0])
        self.assertAlmostEqual(cx, 250.0)
        self.assertAlmostEqual(cy, 60.0 + 0.16 * 600.0)
        self.assertAlmostEqual(side, max(0.36 * 600.0, 0.75 * 300.0, 96.0))
        tcx, tcy, tside = compute_tracked_face_roi([200.0, 100.0, 250.0, 150.0])
        self.assertAlmostEqual(tcx, 225.0)
        self.assertAlmostEqual(tcy, 125.0)
        self.assertAlmostEqual(tside, 130.0)


class TestSO3HygieneAndPreservation(unittest.TestCase):
    def test_nan_zero_sanitization_and_bit_exact_preservation(self) -> None:
        """NaN/zero/reflection matrices are sanitized cleanly; all 50 non-head joints & non-pose keys stay bit-exact."""
        t_len = 32
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["betas"] = np.linspace(-0.5, 0.5, 16, dtype=np.float32).reshape(1, 16)
        clip["Rh"] = np.zeros((t_len, 3), dtype=np.float32)
        clip["gender"] = np.array("neutral")
        clip["num_frames"] = np.int64(t_len)

        r_head = np.broadcast_to(_make_head_rot_euler(5.0, -10.0, 12.0)[None], (t_len, 3, 3)).copy()
        r_head[4] = np.nan
        r_head[5] = 0.0
        r_head[6] = np.diag([-1.0, 1.0, 1.0])  # Improper reflection (det = -1)
        head = _make_synthetic_head_data(r_head, conf=0.95)
        head["conf"][7] = np.nan

        fused, rep = fuse_head_into_flowhmr(clip, head)
        self.assertTrue(np.all(np.isfinite(fused["poses"])))
        self.assertEqual(fused["poses"].dtype, clip["poses"].dtype)
        self.assertEqual(rep["frames"], t_len)
        self.assertEqual(rep["detected_frames"], t_len - 4)  # frames 4,5,6,7 sanitized to conf=0

        # Every joint j not in (12, 15) MUST be bit-for-bit identical to FlowHMR input!
        other_joints = [j for j in range(52) if j not in (SMPLH_NECK_IDX, SMPLH_HEAD_IDX)]
        np.testing.assert_array_equal(fused["poses"][:, other_joints], clip["poses"][:, other_joints])

        # Every non-pose key MUST be bit-for-bit preserved!
        for key in ("trans", "betas", "foot_contacts", "local_joints_positions", "mocap_framerate", "Rh", "gender", "num_frames"):
            self.assertIn(key, fused)
            if isinstance(clip[key], np.ndarray) and clip[key].dtype.kind in "fiu":
                np.testing.assert_array_equal(fused[key], clip[key])
            else:
                self.assertEqual(str(fused[key]), str(clip[key]))


class TestExactNeckHeadGeodesicSplit(unittest.TestCase):
    def test_45_55_split_exact_world_head_across_arbitrary_spine2(self) -> None:
        """Exact 45/55 Neck+Head geodesic split matches world Head to < 1e-12 rad across arbitrary Spine2 poses."""
        rng = np.random.default_rng(2026)
        n = 50
        # Arbitrary rotated Spine2 frames and cervical target rotations strictly inside anatomical bounds
        r_spine2 = Rotation.random(n, random_state=rng).as_matrix()
        r_cerv = np.array(
            [
                _make_head_rot_euler(
                    rng.uniform(-30.0, 35.0),
                    rng.uniform(-60.0, 60.0),
                    rng.uniform(-38.0, 38.0),
                )
                for _ in range(n)
            ],
            dtype=np.float64,
        )
        r_head_target_w = r_spine2 @ r_cerv

        r_neck, r_head = split_neck_head_geodesic(r_cerv, neck_share=0.45)
        r_world_rec = r_spine2 @ r_neck @ r_head
        for i in range(n):
            err_rad = math.radians(_geodesic_deg(r_head_target_w[i], r_world_rec[i]))
            self.assertLess(err_rad, 1e-12, msg=f"Sample {i} split error {err_rad:.3e} rad")
            # Confirm exact 45% / 55% geodesic angle split
            ang_tot = Rotation.from_matrix(r_cerv[i]).magnitude()
            ang_n = Rotation.from_matrix(r_neck[i]).magnitude()
            ang_h = Rotation.from_matrix(r_head[i]).magnitude()
            self.assertAlmostEqual(ang_n, 0.45 * ang_tot, delta=1e-12)
            self.assertAlmostEqual(ang_h, 0.55 * ang_tot, delta=1e-12)

        # End-to-end inside fuse_head_into_flowhmr (head_weight=1.0, smooth_head=False, float64 poses)
        # Use a smooth sequence of rotated Spine2 poses (< 15 deg/frame) so velocity gate stays 1.0!
        t_vals = np.linspace(0.0, 1.0, n)
        r_spine2_seq = np.array(
            [
                Rotation.from_euler(
                    "yxz",
                    [35.0 * math.sin(2.0 * math.pi * u), 18.0 * math.cos(2.0 * math.pi * u), 22.0 * math.sin(math.pi * u)],
                    degrees=True,
                ).as_matrix()
                for u in t_vals
            ],
            dtype=np.float64,
        )
        r_cerv_seq = np.array(
            [
                _make_head_rot_euler(
                    25.0 * math.sin(2.0 * math.pi * u),
                    45.0 * math.cos(2.0 * math.pi * u),
                    28.0 * math.sin(2.0 * math.pi * u),
                )
                for u in t_vals
            ],
            dtype=np.float64,
        )
        r_head_target_seq = r_spine2_seq @ r_cerv_seq

        poses = np.zeros((n, 52, 3), dtype=np.float64)
        # Put arbitrary smoothly-varying torso orientation across Hips (0) + Spine2 (9)
        poses[:, 0] = Rotation.from_matrix(r_spine2_seq).as_rotvec()
        poses[:, SMPLH_NECK_IDX] = [0.25, -0.1, 0.05]
        poses[:, SMPLH_HEAD_IDX] = [0.30, 0.05, -0.1]
        clip = {"poses": poses, "trans": np.zeros((n, 3), dtype=np.float64)}
        head = _make_synthetic_head_data(r_head_target_seq, conf=1.0)
        head["head_rot_cam"] = r_head_target_seq  # keep full float64 precision for 1e-12 check

        fused, rep = fuse_head_into_flowhmr(
            clip,
            head,
            neck_share=0.45,
            head_weight=1.0,
            conf_smooth_sigma=0.0,
            smooth_head=False,
        )
        self.assertLess(rep["max_split_world_rot_err_rad"], 1e-12)
        self.assertEqual(rep["clamped_cervical_frames"], 0)
        self.assertEqual(rep["velocity_rejected_frames"], 0)
        r_out_w, _ = compute_smplh_fk(fused["poses"])
        for i in range(n):
            err_rad = math.radians(_geodesic_deg(r_head_target_seq[i], r_out_w[i, SMPLH_HEAD_IDX]))
            self.assertLess(err_rad, 1e-12)


class TestMovingCameraAndPitchIntentModes(unittest.TestCase):
    def test_moving_camera_30deg_recovers_constant_world_head(self) -> None:
        """Rotating camera_RT by 30 deg recovers constant world head orientation to < 1e-6 rad."""
        t_len = 40
        poses = np.zeros((t_len, 52, 3), dtype=np.float64)
        clip = {"poses": poses, "trans": np.zeros((t_len, 3), dtype=np.float64)}

        r_world_const = _make_head_rot_euler(6.0, -14.0, 9.0)
        cam_rt = np.broadcast_to(np.eye(4, dtype=np.float64), (t_len, 4, 4)).copy()
        r_head_cam = np.zeros((t_len, 3, 3), dtype=np.float64)

        d_mat = OPENCV_TO_OPENGL_DIAG
        for t in range(t_len):
            u = t / float(t_len - 1)
            # Smooth 30 deg camera pan + tilt + mild roll in OpenCV w2c convention
            r_w2c = Rotation.from_euler("yxz", [30.0 * u, 10.0 * math.sin(math.pi * u), 5.0 * u], degrees=True).as_matrix()
            cam_rt[t, :3, :3] = r_w2c
            # World->GL_cam_t is inverse of (D @ R_w2c[0] @ R_c2w[t] @ D) = D @ R_w2c[t] @ R_c2w[0] @ D
            r_w2c0 = cam_rt[0, :3, :3]
            r_gl_from_w = d_mat @ r_w2c @ r_w2c0.T @ d_mat
            r_head_cam[t] = r_gl_from_w @ r_world_const

        camera_data = {
            "camera_RT": cam_rt,
            "K": np.array([[960.0, 0.0, 270.0], [0.0, 960.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            "image_size_hw": np.array([720, 540], dtype=np.int64),
        }
        head = _make_synthetic_head_data(r_head_cam, conf=1.0)
        head["head_rot_cam"] = r_head_cam

        fused, rep = fuse_head_into_flowhmr(
            clip,
            head,
            camera_data=camera_data,
            head_weight=1.0,
            conf_smooth_sigma=0.0,
            smooth_head=False,
        )
        self.assertTrue(rep["has_camera_extrinsics"])
        r_out_w, _ = compute_smplh_fk(fused["poses"])
        max_err_rad = max(
            math.radians(_geodesic_deg(r_world_const, r_out_w[t, SMPLH_HEAD_IDX])) for t in range(t_len)
        )
        self.assertLess(max_err_rad, 1e-6, msg=f"Moving camera error {max_err_rad:.3e} rad")

    def test_intent_vs_world_ray_preserves_eye_contact_pitch_on_waist_tripod(self) -> None:
        """camera_pitch_mode='intent' corrects horizontal yaw without waist-tripod downward pitch dip."""
        k_cam = np.array([[990.0, 0.0, 270.0], [0.0, 990.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Face high in upper frame (cy=130 vs principal cy=360 -> ~13 deg above optical axis) AND left (cx=170 -> ~5.8 deg left)
        fbox = np.array([[140.0, 100.0, 200.0, 160.0]], dtype=np.float64)

        r_ray_intent = compute_head_ray_rotation_gl(fbox, k_cam, camera_pitch_mode="intent")[0]
        r_ray_world = compute_head_ray_rotation_gl(fbox, k_cam, camera_pitch_mode="world_ray")[0]

        p_int, y_int, r_int = decompose_head_euler_deg(r_ray_intent)
        p_wld, y_wld, _ = decompose_head_euler_deg(r_ray_world)

        # Intent mode keeps vertical pitch strictly 0.0 deg while applying horizontal yaw (~+5.8 deg toward camera)!
        self.assertAlmostEqual(p_int, 0.0, places=10)
        self.assertAlmostEqual(r_int, 0.0, places=10)
        self.assertAlmostEqual(y_int, math.degrees(math.atan(100.0 / 990.0)), delta=1e-6)
        # World ray mode dips pitch downward by ~-13 deg!
        self.assertLess(p_wld, -12.0)
        self.assertAlmostEqual(y_wld, y_int, delta=0.5)


class TestAnatomicalClampVelocityGateAndGapBridging(unittest.TestCase):
    def test_owl_neck_clamp_prevents_backward_neck_twist(self) -> None:
        """160-deg tracker yaw glitch is clamped cleanly <= 75 deg (zero owl-neck twist)."""
        t_len = 24
        clip = {"poses": np.zeros((t_len, 52, 3), dtype=np.float64), "trans": np.zeros((t_len, 3), dtype=np.float64)}
        # Persistent 160-deg yaw, +65 deg up-pitch, and -70 deg roll beyond anatomical limits
        r_owl = np.broadcast_to(_make_head_rot_euler(65.0, 160.0, -70.0)[None], (t_len, 3, 3)).copy()
        head = _make_synthetic_head_data(r_owl, conf=0.95)

        fused, rep = fuse_head_into_flowhmr(
            clip,
            head,
            head_weight=1.0,
            max_yaw_deg=75.0,
            max_pitch_up_deg=45.0,
            max_pitch_down_deg=40.0,
            max_roll_deg=48.0,
            smooth_head=False,
        )
        self.assertEqual(rep["clamped_cervical_frames"], t_len)
        r_out_w, _ = compute_smplh_fk(fused["poses"])
        e_out = decompose_head_euler_deg(r_out_w[:, SMPLH_HEAD_IDX])
        self.assertLessEqual(float(np.max(np.abs(e_out[:, 1]))), 75.01)
        self.assertLessEqual(float(np.max(e_out[:, 0])), 45.01)
        self.assertGreaterEqual(float(np.min(e_out[:, 0])), -40.01)
        self.assertLessEqual(float(np.max(np.abs(e_out[:, 2]))), 48.01)

        # Direct clamp_cervical_rotation check on downward pitch too
        r_down = _make_head_rot_euler(-70.0, -140.0, 62.0)
        r_cl, cnt = clamp_cervical_rotation(r_down, max_yaw_deg=75.0, max_pitch_up_deg=45.0, max_pitch_down_deg=40.0, max_roll_deg=48.0)
        self.assertEqual(cnt, 1)
        p_c, y_c, rl_c = decompose_head_euler_deg(r_cl)
        self.assertAlmostEqual(p_c, -40.0, delta=1e-4)
        self.assertAlmostEqual(y_c, -75.0, delta=1e-4)
        self.assertAlmostEqual(rl_c, 48.0, delta=1e-4)

    def test_velocity_gate_catches_isolated_and_pre_occlusion_spikes(self) -> None:
        """Velocity gate catches >35 deg single-frame spikes including immediately before an occlusion gap."""
        t_len = 36
        r_seq = np.broadcast_to(_make_head_rot_euler(0.0, 10.0, 0.0)[None], (t_len, 3, 3)).copy()
        c_base = np.full(t_len, 0.95, dtype=np.float64)

        # 1. Interior isolated 65-deg glitch at frame 10
        r_seq[10] = _make_head_rot_euler(0.0, 75.0, 0.0)
        # 2. Pre-occlusion 65-deg glitch at frame 19 right before a 10-frame occlusion gap (20..29)!
        #    A naive min(d_prev/1, d_next/11) would divide 65/11 = 5.9 deg and let frame 19 sneak through!
        r_seq[19] = _make_head_rot_euler(0.0, 75.0, 0.0)
        c_base[20:30] = 0.0

        c_vel = _compute_head_velocity_gate(r_seq, c_base, conf_low=0.20, thresh_deg=35.0, sigma_deg=12.0)
        self.assertLess(float(c_vel[10]), 0.10, msg=f"Interior spike not rejected: c_vel[10]={c_vel[10]:.4f}")
        self.assertLess(float(c_vel[19]), 0.10, msg=f"Pre-occlusion spike snuck through: c_vel[19]={c_vel[19]:.4f}")
        # Clean adjacent neighbors stay unaffected!
        self.assertGreater(float(c_vel[9]), 0.99)
        self.assertGreater(float(c_vel[11]), 0.99)
        self.assertGreater(float(c_vel[18]), 0.99)

    def test_short_gap_slerp_and_subthreshold_long_gap_zero_midpoint_snap(self) -> None:
        """Short gap (<=18f) SLERPs cleanly; 25f sub-threshold gap has 0.000 mid weight and <2 deg max step."""
        t_len = 90
        clip = {"poses": np.zeros((t_len, 52, 3), dtype=np.float64), "trans": np.zeros((t_len, 3), dtype=np.float64)}
        # Distinct FlowHMR base head pose (-15 deg pitch) so return-to-FlowHMR is clearly measurable
        clip["poses"][:, SMPLH_HEAD_IDX] = [math.radians(15.0), 0.0, 0.0]

        r_head = np.zeros((t_len, 3, 3), dtype=np.float64)
        for t in range(t_len):
            if t < 50:
                # Smooth ramp from -10 deg yaw to +20 deg yaw across frames 0..49
                yaw = -10.0 + 30.0 * (t / 49.0)
                r_head[t] = _make_head_rot_euler(5.0, yaw, 0.0)
            else:
                # Completely different pose on the far side of the long gap (+45 deg yaw, +25 deg roll)
                r_head[t] = _make_head_rot_euler(15.0, 45.0, 25.0)

        conf = np.full(t_len, 0.95, dtype=np.float32)
        # 1. Short interior gap: 12 frames (12..23) <= 18
        conf[12:24] = 0.0
        r_head[12:24] = np.eye(3)
        # 2. Long interior gap: 25 frames (40..64) > 18 with NON-ZERO sub-threshold confidence (0 < c = 0.14 < 0.20)!
        conf[40:65] = 0.14

        head = _make_synthetic_head_data(r_head, conf=conf)

        for sigma in (1.5, 6.0):
            q_in = Rotation.from_matrix(r_head).as_quat()
            valid = conf >= 0.20
            _, w_out, short_cnt, long_cnt = _bridge_head_quats_and_weights(
                q_in, valid, conf.astype(np.float64), conf_smooth_sigma=sigma, gap_slerp_max_frames=18
            )
            self.assertEqual(short_cnt, 12)
            self.assertEqual(long_cnt, 25)
            mid = (40 + 64) // 2  # frame 52
            self.assertEqual(float(w_out[mid]), 0.0, msg=f"sigma={sigma}: w_out[mid]={w_out[mid]}")
            self.assertEqual(float(w_out[mid + 1]), 0.0, msg=f"sigma={sigma}: w_out[mid+1]={w_out[mid+1]}")

            fused, rep = fuse_head_into_flowhmr(
                clip, head, conf_smooth_sigma=sigma, gap_slerp_max_frames=18, conf_low=0.20, head_weight=0.95
            )
            self.assertEqual(rep["bridged_gap_frames"], 12)
            self.assertEqual(rep["long_occlusion_frames"], 25)

            r_out_w, _ = compute_smplh_fk(fused["poses"])
            e_out = decompose_head_euler_deg(r_out_w[:, SMPLH_HEAD_IDX])

            # Short-gap midpoint (frame 18): smoothly bridged near +5 deg pitch & interpolated yaw (~+1 deg)!
            self.assertAlmostEqual(float(e_out[18, 0]), 4.0, delta=2.0)

            # Long-gap midpoint (frame 52..53): zero midpoint snap (< 2 deg step across 49..56) and back on FlowHMR (-15 deg)!
            steps_deg = [
                _geodesic_deg(r_out_w[t, SMPLH_HEAD_IDX], r_out_w[t + 1, SMPLH_HEAD_IDX]) for t in range(49, 56)
            ]
            self.assertLess(max(steps_deg), 2.0, msg=f"sigma={sigma}: midpoint snap {max(steps_deg):.2f} deg")
            self.assertAlmostEqual(float(e_out[mid, 0]), -15.0, delta=0.5)


class TestEndToEndRetargetAndCLI(unittest.TestCase):
    def test_retarget_recovers_level_gaze_on_plus_x_chibi_and_minus_y_rig(self) -> None:
        """Slumped FlowHMR (-28 deg chin-on-chest) fused with level head recovers ~0 deg world pitch on +X chibi & -Y rig."""
        t_len = 24
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = clip["poses"].astype(np.float64)
        # Inject FlowHMR's exact slump failure: Neck (+13 deg) + Head (+15 deg) -> -28 deg downward gaze!
        clip["poses"][:, 3] = 0.0
        clip["poses"][:, 6] = 0.0
        clip["poses"][:, 9] = 0.0
        clip["poses"][:, SMPLH_NECK_IDX] = [math.radians(13.0), 0.0, 0.0]
        clip["poses"][:, SMPLH_HEAD_IDX] = [math.radians(15.0), 0.0, 0.0]

        # Level-gaze tracked head looking straight at camera (0 deg pitch, 0 deg yaw, 0 deg roll)
        r_level = np.broadcast_to(np.eye(3, dtype=np.float64)[None], (t_len, 3, 3)).copy()
        head = _make_synthetic_head_data(r_level, conf=1.0)
        fused, _ = fuse_head_into_flowhmr(clip, head, head_weight=1.0, smooth_head=True)

        rigs = [
            ("chibi_plus_x_synthetic", build_chibi_humanoid_rig()),
            ("chibi_plus_x_apose", build_diverse_rig(scale=0.55, facing="+X", a_pose_deg=25.0, naming="mixamo")),
            ("mixamo_minus_y_apose", build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=35.0, naming="mixamo")),
        ]
        for rig_name, (names, parents, rest) in rigs:
            bidx = resolve_humanoid_bones(names)
            tgt_fwd, _, tgt_up = detect_rest_basis(rest, bidx)
            i_head = bidx["Head"]
            # Head local forward vector in bind rest frame
            head_local_fwd = rest[i_head, :3, :3].T @ tgt_fwd

            world_fh, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=5)
            world_fu, _ = retarget_smplh_to_rig(fused, names, parents, rest, smooth_window=5)
            self.assertTrue(np.all(np.isfinite(world_fu)), msg=rig_name)

            sm = check_smoothness(world_fu, names)
            self.assertLess(sm["max_limb_jump_deg"], 20.0, msg=f"{rig_name}: {sm}")

            # Measure actual retargeted Head forward gaze pitch relative to target world horizon (tgt_up)
            gaze_fh = world_fh[12, i_head, :3, :3] @ head_local_fwd
            gaze_fu = world_fu[12, i_head, :3, :3] @ head_local_fwd
            pitch_fh_deg = math.degrees(math.asin(float(np.clip(np.dot(gaze_fh, tgt_up), -1.0, 1.0))))
            pitch_fu_deg = math.degrees(math.asin(float(np.clip(np.dot(gaze_fu, tgt_up), -1.0, 1.0))))

            # Unfused FlowHMR slumped ~-28 deg downward; fused recovers ~0 deg level gaze!
            self.assertLess(pitch_fh_deg, -25.0, msg=f"{rig_name} baseline pitch={pitch_fh_deg:.2f}")
            self.assertAlmostEqual(pitch_fu_deg, 0.0, delta=0.5, msg=f"{rig_name} fused pitch={pitch_fu_deg:.2f}")

    def test_cli_entrypoint_and_overwrite_guard(self) -> None:
        """python -m reachkit.head_fusion fuses --flowhmr --head --camera -> --output and --report cleanly."""
        t_len = 20
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        r_head = np.broadcast_to(_make_head_rot_euler(4.0, -8.0, 6.0)[None], (t_len, 3, 3)).copy()
        head = _make_synthetic_head_data(r_head, conf=0.92)
        cam = {
            "camera_RT": np.broadcast_to(np.eye(4, dtype=np.float32), (t_len, 4, 4)).copy(),
            "K": np.array([[990.0, 0.0, 270.0], [0.0, 994.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            "image_size_hw": np.array([720, 540], dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fh_p = td / "flowhmr.npz"
            hd_p = td / "head.npz"
            cm_p = td / "camera.npz"
            out_p = td / "fused_head.npz"
            rep_p = td / "report.json"

            np.savez_compressed(fh_p, **clip)
            np.savez_compressed(hd_p, **head)
            np.savez_compressed(cm_p, **cam)

            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc = head_fusion_main(
                    [
                        "--flowhmr", str(fh_p),
                        "--head", str(hd_p),
                        "--camera", str(cm_p),
                        "--output", str(out_p),
                        "--report", str(rep_p),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.exists())
            self.assertTrue(rep_p.exists())
            payload = json.loads(buf_out.getvalue())
            self.assertEqual(payload["frames"], t_len)
            self.assertLess(payload["max_split_world_rot_err_rad"], 1e-12)

            with np.load(out_p, allow_pickle=True) as res:
                self.assertEqual(res["poses"].shape, (t_len, 52, 3))
                self.assertIn("trans", res.files)
                self.assertIn("foot_contacts", res.files)

            buf_err = io.StringIO()
            with contextlib.redirect_stderr(buf_err):
                rc_dup = head_fusion_main(
                    ["--flowhmr", str(fh_p), "--head", str(hd_p), "--output", str(out_p)]
                )
            self.assertEqual(rc_dup, 1)
            self.assertIn("already exists", buf_err.getvalue())


if __name__ == "__main__":
    unittest.main()
