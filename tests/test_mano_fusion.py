"""Unit and end-to-end invariant tests for Stage-1 WiLoR MANO -> FlowHMR SMPL-H fusion."""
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
from reachkit.kinematics import check_smoothness
from reachkit.mano_fusion import (
    MANO_MIRROR_MATRIX,
    OPENCV_TO_FLOWHMR_NOMINAL,
    SMPLH_LEFT_FINGER_SLICE,
    SMPLH_LEFT_FOREARM_IDX,
    SMPLH_LEFT_WRIST_IDX,
    SMPLH_RIGHT_FINGER_SLICE,
    SMPLH_RIGHT_FOREARM_IDX,
    SMPLH_RIGHT_WRIST_IDX,
    compute_crop_ray_rotation,
    compute_smplh_fk,
    estimate_camera_calibration_wahba,
    fuse_wilor_into_flowhmr,
    main as mano_fusion_main,
    mirror_mano_rotmat,
    mirror_mano_rotvec,
    split_forearm_wrist_twist,
    swing_twist_decompose,
    _bridge_quats_and_weights,
)
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.skeleton import canonical_smplh_rest_joints, detect_rest_basis, resolve_humanoid_bones
from reachkit.synthetic import build_chibi_humanoid_rig


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    v1, w1 = q1[..., :3], q1[..., 3:4]
    v2, w2 = q2[..., :3], q2[..., 3:4]
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    w = w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True)
    return np.concatenate([v, w], axis=-1)


def _geodesic_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    s0 = rel[2, 1] - rel[1, 2]
    s1 = rel[0, 2] - rel[2, 0]
    s2 = rel[1, 0] - rel[0, 1]
    sin_term = 0.5 * math.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    cos_term = 0.5 * (float(np.trace(rel)) - 1.0)
    return math.degrees(math.atan2(sin_term, cos_term))


def _make_symmetric_wilor_from_flowhmr(
    flowhmr_data: dict[str, np.ndarray],
    *,
    wrist_delta_r: np.ndarray | None = None,
    hand_pose_r: np.ndarray | None = None,
    camera_rt: np.ndarray | None = None,
    K: np.ndarray | None = None,
    r_tilt: np.ndarray | None = None,
    bbox_r: np.ndarray | None = None,
    bbox_l: np.ndarray | None = None,
    image_size_hw: tuple[int, int] = (720, 540),
    conf: float = 0.92,
    already_mirrored_left: bool = False,
) -> dict[str, np.ndarray]:
    """Synthesize physically consistent camera-space WiLoR L/R outputs from a FlowHMR clip."""
    poses = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    t_len = len(poses)
    h_px, w_px = image_size_hw
    r_fh_world, _ = compute_smplh_fk(poses)

    if r_tilt is None:
        r_tilt = np.eye(3, dtype=np.float64)
    if camera_rt is None:
        r_w2c = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 3, 3)).copy()
    else:
        r_w2c = np.asarray(camera_rt, dtype=np.float64)[:, :3, :3]
    r_c2w = np.swapaxes(r_w2c, -1, -2)
    r_world_from_cam_true = r_tilt[None] @ OPENCV_TO_FLOWHMR_NOMINAL[None] @ (r_w2c[0:1] @ r_c2w)
    r_cam_from_world_true = np.swapaxes(r_world_from_cam_true, -1, -2)

    if K is None:
        f_px = 1.4 * float(max(h_px, w_px))
        k_use = np.array([[f_px, 0.0, 0.5 * w_px], [0.0, f_px, 0.5 * h_px], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        k_use = np.asarray(K, dtype=np.float64)

    if bbox_r is None:
        bbox_r = np.tile(np.array([120.0, 260.0, 220.0, 360.0], dtype=np.float64), (t_len, 1))
    if bbox_l is None:
        # Exact horizontal image reflection of bbox_r across x = W/2
        bbox_l = np.stack(
            [w_px - bbox_r[:, 2], bbox_r[:, 1], w_px - bbox_r[:, 0], bbox_r[:, 3]],
            axis=-1,
        )

    r_ray_r = compute_crop_ray_rotation(bbox_r, k_use)
    r_ray_l = compute_crop_ray_rotation(bbox_l, k_use)

    if wrist_delta_r is None:
        wrist_delta_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 3, 3)).copy()
    elif wrist_delta_r.ndim == 2:
        wrist_delta_r = np.broadcast_to(wrist_delta_r[None], (t_len, 3, 3)).copy()
    wrist_delta_l = mirror_mano_rotmat(wrist_delta_r)

    r_w_world_r = r_fh_world[:, SMPLH_RIGHT_WRIST_IDX] @ wrist_delta_r
    r_w_world_l = r_fh_world[:, SMPLH_LEFT_WRIST_IDX] @ wrist_delta_l

    go_r = np.swapaxes(r_ray_r, -1, -2) @ r_cam_from_world_true @ r_w_world_r
    go_l_mirrored = np.swapaxes(r_ray_l, -1, -2) @ r_cam_from_world_true @ r_w_world_l
    go_l = go_l_mirrored if already_mirrored_left else mirror_mano_rotmat(go_l_mirrored)

    if hand_pose_r is None:
        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
    elif hand_pose_r.ndim == 3:
        hp_r = np.broadcast_to(hand_pose_r[None], (t_len, 15, 3, 3)).copy()
    else:
        hp_r = hand_pose_r.copy()

    hp_l = mirror_mano_rotmat(hp_r) if already_mirrored_left else hp_r.copy()

    return {
        "global_orient_L": go_l,
        "global_orient_R": go_r,
        "hand_pose_L": hp_l,
        "hand_pose_R": hp_r,
        "bbox_L": bbox_l,
        "bbox_R": bbox_r,
        "conf_L": np.full(t_len, float(conf), dtype=np.float64),
        "conf_R": np.full(t_len, float(conf), dtype=np.float64),
        "image_size_hw": np.array([h_px, w_px], dtype=np.int64),
        "already_mirrored_left": np.bool_(already_mirrored_left),
    }


class TestPurityAndDependencies(unittest.TestCase):
    def test_mano_fusion_has_zero_heavy_ml_imports(self) -> None:
        """reachkit/mano_fusion.py must be 100% pure Python + NumPy + SciPy."""
        mod_path = Path(__file__).resolve().parents[1] / "reachkit" / "mano_fusion.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        forbidden = {"torch", "torchvision", "cv2", "mediapipe", "modal", "ultralytics", "smplx", "pyrender", "bpy"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), msg=f"Forbidden imports found: {imported & forbidden}")


class TestMirrorManoSymmetry(unittest.TestCase):
    def test_mirror_rotmat_and_rotvec_exact_algebra(self) -> None:
        rng = np.random.default_rng(42)
        w = rng.uniform(-1.5, 1.5, size=(12, 15, 3))
        r = Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(12, 15, 3, 3)

        r_mir = mirror_mano_rotmat(r)
        w_mir = mirror_mano_rotvec(w)
        r_from_w_mir = Rotation.from_rotvec(w_mir.reshape(-1, 3)).as_matrix().reshape(12, 15, 3, 3)

        # Exact conjugation M @ R @ M, proper SO(3), involutory, and rotvec equivalence
        m = MANO_MIRROR_MATRIX
        r_explicit = np.einsum("ij,...jk,kl->...il", m, r, m)
        np.testing.assert_allclose(r_mir, r_explicit, atol=1e-15)
        np.testing.assert_allclose(r_mir, r_from_w_mir, atol=1e-13)
        np.testing.assert_allclose(mirror_mano_rotmat(r_mir), r, atol=1e-15)
        np.testing.assert_allclose(np.linalg.det(r_mir), 1.0, atol=1e-14)

    def test_anatomical_curl_splay_thumb_opposition_and_zero_fk_mismatch(self) -> None:
        """Curl palmward, splay toward thumb, thumb opposition same-sign palmward, and 0 FK mismatch."""
        j52 = canonical_smplh_rest_joints()
        m = MANO_MIRROR_MATRIX

        # 1. Finger curl palmward (-Y): Right Index (+Rz) vs mirrored Left Index (-Rz)
        poses_curl = np.zeros((1, 52, 3), dtype=np.float64)
        w_curl_r = np.array([0.0, 0.0, +0.9])
        w_curl_l = mirror_mano_rotvec(w_curl_r)
        self.assertAlmostEqual(float(w_curl_l[2]), -0.9, places=14)
        poses_curl[0, 37:40] = w_curl_r  # Right Index 1..3
        poses_curl[0, 22:25] = w_curl_l  # Left Index 1..3
        _, pos_curl = compute_smplh_fk(poses_curl, rest_joints=j52)
        d_r = pos_curl[0, 39] - pos_curl[0, 37]  # Right index distal offset
        d_l = pos_curl[0, 24] - pos_curl[0, 22]  # Left index distal offset
        # Both curled palmward (-Y) and exact YZ mirror!
        self.assertLess(float(d_r[1]), -0.02)
        self.assertLess(float(d_l[1]), -0.02)
        np.testing.assert_allclose(d_l, m @ d_r, atol=1e-14)

        # 2. Radial splay toward thumb (+Z): Right Index (+Ry) vs mirrored Left Index (-Ry)
        poses_splay = np.zeros((1, 52, 3), dtype=np.float64)
        w_splay_r = np.array([0.0, +0.35, 0.0])
        w_splay_l = mirror_mano_rotvec(w_splay_r)
        poses_splay[0, 37] = w_splay_r
        poses_splay[0, 22] = w_splay_l
        _, pos_splay = compute_smplh_fk(poses_splay, rest_joints=j52)
        _, pos_rest = compute_smplh_fk(np.zeros((1, 52, 3)), rest_joints=j52)
        dz_r = float((pos_splay[0, 39, 2] - pos_rest[0, 39, 2]))
        dz_l = float((pos_splay[0, 24, 2] - pos_rest[0, 24, 2]))
        # Both splayed radially toward +Z (thumb side) equally!
        self.assertGreater(dz_r, 0.01)
        self.assertGreater(dz_l, 0.01)
        self.assertAlmostEqual(dz_l, dz_r, places=14)

        # 3. Thumb opposition palmward (same-sign +Rx on both L and R!)
        poses_thumb = np.zeros((1, 52, 3), dtype=np.float64)
        w_thumb_r = np.array([+0.8, 0.0, 0.0])
        w_thumb_l = mirror_mano_rotvec(w_thumb_r)
        self.assertAlmostEqual(float(w_thumb_l[0]), +0.8, places=14)  # Same sign!
        poses_thumb[0, 49:52] = w_thumb_r  # Right Thumb 1..3
        poses_thumb[0, 34:37] = w_thumb_l  # Left Thumb 1..3
        _, pos_thumb = compute_smplh_fk(poses_thumb, rest_joints=j52)
        dy_r = float(pos_thumb[0, 51, 1] - pos_rest[0, 51, 1])
        dy_l = float(pos_thumb[0, 36, 1] - pos_rest[0, 36, 1])
        # Both thumbs fold palmward (-Y) across the palm!
        self.assertLess(dy_r, -0.02)
        self.assertLess(dy_l, -0.02)
        self.assertAlmostEqual(dy_l, dy_r, places=14)

        # 4. Random full 15-joint + wrist chain FK exact mirror equivalence
        rng = np.random.default_rng(7)
        poses_rand = np.zeros((5, 52, 3), dtype=np.float64)
        w_wr_r = rng.uniform(-0.8, 0.8, size=(5, 3))
        w_fin_r = rng.uniform(-0.7, 0.7, size=(5, 15, 3))
        poses_rand[:, SMPLH_RIGHT_WRIST_IDX] = w_wr_r
        poses_rand[:, SMPLH_LEFT_WRIST_IDX] = mirror_mano_rotvec(w_wr_r)
        poses_rand[:, SMPLH_RIGHT_FINGER_SLICE] = w_fin_r
        poses_rand[:, SMPLH_LEFT_FINGER_SLICE] = mirror_mano_rotvec(w_fin_r)
        _, pos_rand = compute_smplh_fk(poses_rand, rest_joints=j52)
        for k in range(15):
            p_l = pos_rand[:, 22 + k]
            p_r_mir = pos_rand[:, 37 + k] @ m.T
            np.testing.assert_allclose(p_l, p_r_mir, atol=1e-14)


class TestSwingTwistDecompose(unittest.TestCase):
    def test_random_and_near_180_edge_cases(self) -> None:
        rng = np.random.default_rng(123)
        axes = [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.3, -0.7, 0.64807407]),
        ]
        for ax in axes:
            u = ax / np.linalg.norm(ax)
            # Construct orthogonal unit axis for pure swing
            orth = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
            a_perp = np.cross(u, orth)
            a_perp /= np.linalg.norm(a_perp)

            # A. Known (swing_deg, twist_deg) combinations including near-180 deg!
            for sw_deg, tw_deg in (
                (0.0, 0.0),
                (35.0, 60.0),
                (85.0, -120.0),
                (170.0, 45.0),
                (179.99, -75.0),
                (0.0, 180.0),
                (180.0, 0.0),
                (180.0, 60.0),
            ):
                q_sw_gt = Rotation.from_rotvec(a_perp * math.radians(sw_deg)).as_quat()
                q_tw_gt = Rotation.from_rotvec(u * math.radians(tw_deg)).as_quat()
                q_in = _quat_mul_xyzw(q_sw_gt, q_tw_gt)

                for sign in (+1.0, -1.0):
                    q_s, q_t = swing_twist_decompose(sign * q_in, u)
                    self.assertTrue(np.all(np.isfinite(q_s)) and np.all(np.isfinite(q_t)))
                    # Exact reconstruction R_s @ R_t == R
                    r_in = Rotation.from_quat(q_in).as_matrix()
                    r_rec = Rotation.from_quat(q_s).as_matrix() @ Rotation.from_quat(q_t).as_matrix()
                    np.testing.assert_allclose(r_rec, r_in, atol=1e-12)
                    # Exact quaternion product sign preservation
                    np.testing.assert_allclose(_quat_mul_xyzw(q_s, q_t), sign * q_in, atol=1e-12)
                    # Twist axis parallel to u; swing axis orthogonal to u
                    self.assertLess(float(np.linalg.norm(np.cross(q_t[:3], u))), 1e-12)
                    self.assertLess(abs(float(np.dot(q_s[:3], u))), 1e-10)
                    # Away from exact 180-deg swing singularity, recover exact swing & twist angles
                    if sw_deg < 179.999 and abs(tw_deg) < 179.999:
                        got_sw = math.degrees(Rotation.from_quat(q_s).magnitude())
                        got_tw = math.degrees(Rotation.from_quat(q_t).magnitude())
                        self.assertAlmostEqual(got_sw, sw_deg, delta=1e-4)
                        self.assertAlmostEqual(got_tw, abs(tw_deg), delta=1e-4)

            # B. 180-deg rotation about 45-deg oblique axis
            oblique = (u + a_perp) / math.sqrt(2.0)
            q_ob = Rotation.from_rotvec(oblique * math.pi).as_quat()
            q_s, q_t = swing_twist_decompose(q_ob, u)
            r_rec = Rotation.from_quat(q_s).as_matrix() @ Rotation.from_quat(q_t).as_matrix()
            np.testing.assert_allclose(r_rec, Rotation.from_quat(q_ob).as_matrix(), atol=1e-12)
            self.assertLess(float(np.linalg.norm(np.cross(q_t[:3], u))), 1e-12)
            self.assertLess(abs(float(np.dot(q_s[:3], u))), 1e-12)

            # C. Batched random quaternions
            q_batch = Rotation.random(200, random_state=rng).as_quat()
            qs_b, qt_b = swing_twist_decompose(q_batch, u)
            self.assertEqual(qs_b.shape, (200, 4))
            self.assertEqual(qt_b.shape, (200, 4))
            np.testing.assert_allclose(_quat_mul_xyzw(qs_b, qt_b), q_batch, atol=1e-12)
            self.assertLess(float(np.max(np.abs(np.sum(qs_b[:, :3] * u[None], axis=-1)))), 1e-10)
            self.assertLess(float(np.max(np.linalg.norm(np.cross(qt_b[:, :3], u[None]), axis=-1))), 1e-12)


class TestForearmWristTwistSplit(unittest.TestCase):
    def test_50_50_twist_split_zero_pos_drift_and_zero_rot_err(self) -> None:
        """50/50 forearm twist split preserves wrist 3D pos (<1e-12 m) and world wrist rot (<1e-12 rad)."""
        clip = make_synthetic_flowhmr_clip(frames=40, fps=30.0)
        clip["poses"] = clip["poses"].astype(np.float64)
        j52 = canonical_smplh_rest_joints()
        u_r = j52[SMPLH_RIGHT_WRIST_IDX] - j52[SMPLH_RIGHT_FOREARM_IDX]
        u_r /= np.linalg.norm(u_r)
        u_l = j52[SMPLH_LEFT_WRIST_IDX] - j52[SMPLH_LEFT_FOREARM_IDX]
        u_l /= np.linalg.norm(u_l)

        # Inject significant pronation/supination twist (+70 deg) + wrist flexion swing (30 deg)
        # while staying inside agreement cone so full blend triggers!
        t_vals = np.linspace(0.0, 1.0, 40)
        wrist_delta_r = np.zeros((40, 3, 3), dtype=np.float64)
        for f, tv in enumerate(t_vals):
            ang_tw = math.radians(50.0 * math.sin(2.0 * math.pi * tv))
            ang_sw = math.radians(25.0 * math.cos(2.0 * math.pi * tv))
            r_tw = Rotation.from_rotvec(u_r * ang_tw).as_matrix()
            r_sw = Rotation.from_rotvec(np.array([0.0, 0.0, ang_sw])).as_matrix()
            wrist_delta_r[f] = r_sw @ r_tw

        wilor = _make_symmetric_wilor_from_flowhmr(clip, wrist_delta_r=wrist_delta_r, conf=0.95)
        fused, report = fuse_wilor_into_flowhmr(clip, wilor)

        # Verify report self-audit AND independent FK recomputation
        _, pos_before = compute_smplh_fk(clip["poses"], trans=clip["trans"], rest_joints=j52)
        r_after, pos_after = compute_smplh_fk(fused["poses"], trans=fused["trans"], rest_joints=j52)

        for side_name, fa_idx, w_idx in (
            ("left", SMPLH_LEFT_FOREARM_IDX, SMPLH_LEFT_WRIST_IDX),
            ("right", SMPLH_RIGHT_FOREARM_IDX, SMPLH_RIGHT_WRIST_IDX),
        ):
            pos_drift = float(np.max(np.linalg.norm(pos_after[:, w_idx] - pos_before[:, w_idx], axis=-1)))
            self.assertLess(pos_drift, 1e-12, msg=f"{side_name} wrist pos drift {pos_drift}")
            self.assertLess(report[side_name]["max_wrist_pos_drift_m"], 1e-12)
            self.assertLess(report[side_name]["max_world_wrist_rot_err_rad"], 1e-12)
            # Confirm forearm actually absorbed substantial pronation/supination twist!
            self.assertGreater(report[side_name]["max_forearm_twist_delta_deg"], 10.0)
            # Confirm finite world wrist matrices
            self.assertTrue(np.all(np.isfinite(r_after[:, w_idx])))

        # Direct exact algebra test of split_forearm_wrist_twist with extreme 110-deg twist + 55-deg swing
        r_fa0 = Rotation.from_euler("xyz", [0.4, -0.7, 0.3]).as_matrix()
        r_tw_fh = Rotation.from_rotvec(u_l * math.radians(15.0)).as_matrix()
        r_tw_fu = Rotation.from_rotvec(u_l * math.radians(125.0)).as_matrix()  # delta = +110 deg
        a_perp = np.cross(u_l, np.array([0.0, 0.0, 1.0]))
        a_perp /= np.linalg.norm(a_perp)
        r_sw_fu = Rotation.from_rotvec(a_perp * math.radians(55.0)).as_matrix()

        r_fa_new, r_w_new = split_forearm_wrist_twist(r_fa0, r_sw_fu, r_tw_fu, r_tw_fh, u_l, split=0.5)
        # Zero position drift along forearm vector
        d_fa = j52[SMPLH_LEFT_WRIST_IDX] - j52[SMPLH_LEFT_FOREARM_IDX]
        self.assertLess(float(np.linalg.norm(r_fa_new @ d_fa - r_fa0 @ d_fa)), 1e-15)
        # Zero world wrist orientation error
        r_target = r_fa0 @ r_sw_fu @ r_tw_fu
        r_got = r_fa_new @ r_w_new
        self.assertLess(_geodesic_deg(r_target, r_got) * math.pi / 180.0, 1e-14)
        # Forearm absorbed exactly 55 deg (half of 110 deg); wrist residual twist is 15 + 55 = 70 deg
        fa_delta_deg = _geodesic_deg(r_fa0, r_fa_new)
        self.assertAlmostEqual(fa_delta_deg, 55.0, delta=1e-10)
        q_sw_res, q_tw_res = swing_twist_decompose(Rotation.from_matrix(r_w_new).as_quat(), u_l)
        self.assertAlmostEqual(math.degrees(Rotation.from_quat(q_sw_res).magnitude()), 55.0, delta=1e-10)
        self.assertAlmostEqual(math.degrees(Rotation.from_quat(q_tw_res).magnitude()), 70.0, delta=1e-10)

    def test_swing_cone_clamp_85_deg(self) -> None:
        """Swing angles exceeding 85 deg are clamped cleanly to <= 85 deg."""
        clip = make_synthetic_flowhmr_clip(frames=20, fps=30.0)
        clip["poses"] = np.zeros((20, 52, 3), dtype=np.float64)
        # Start FlowHMR wrist at 75 deg flexion, and push WiLoR to 105 deg flexion (only 30 deg delta -> full conf!)
        clip["poses"][:, SMPLH_RIGHT_WRIST_IDX] = [0.0, 0.0, math.radians(75.0)]
        clip["poses"][:, SMPLH_LEFT_WRIST_IDX] = [0.0, 0.0, -math.radians(75.0)]
        delta_30 = Rotation.from_rotvec([0.0, 0.0, math.radians(30.0)]).as_matrix()
        wilor = _make_symmetric_wilor_from_flowhmr(clip, wrist_delta_r=delta_30, conf=0.95)
        _, report = fuse_wilor_into_flowhmr(clip, wilor, max_swing_deg=85.0)
        self.assertLessEqual(report["right"]["max_fused_swing_deg"], 85.001)
        self.assertLessEqual(report["left"]["max_fused_swing_deg"], 85.001)
        self.assertGreater(report["right"]["max_fused_swing_deg"], 84.5)


class TestAntiPalmFlipAndConfidenceGating(unittest.TestCase):
    def test_anti_palm_flip_rejects_180_deg_single_frame_glitches(self) -> None:
        """Single-frame 180-deg palm flips (interior & boundary) leak < 5 deg into fused wrist."""
        clip = make_synthetic_flowhmr_clip(frames=40, fps=30.0)
        clip["poses"] = clip["poses"].astype(np.float64)
        wrist_delta_clean = Rotation.from_rotvec([0.15, -0.10, 0.20]).as_matrix()

        wilor_clean = _make_symmetric_wilor_from_flowhmr(clip, wrist_delta_r=wrist_delta_clean, conf=0.95)
        fused_clean, _ = fuse_wilor_into_flowhmr(clip, wilor_clean)
        r_clean_w, _ = compute_smplh_fk(fused_clean["poses"])

        # Inject 180-deg palm flips at interior frame 20 (Right), interior frame 15 (Left),
        # and boundary frames 0 (Right) & 39 (Left)!
        wilor_glitched = {k: v.copy() for k, v in wilor_clean.items()}
        r_flip = Rotation.from_rotvec([math.pi, 0.0, 0.0]).as_matrix()
        wilor_glitched["global_orient_R"][20] = wilor_glitched["global_orient_R"][20] @ r_flip
        wilor_glitched["global_orient_R"][0] = wilor_glitched["global_orient_R"][0] @ r_flip
        wilor_glitched["global_orient_L"][15] = wilor_glitched["global_orient_L"][15] @ r_flip
        wilor_glitched["global_orient_L"][39] = wilor_glitched["global_orient_L"][39] @ r_flip

        fused_glitched, report = fuse_wilor_into_flowhmr(clip, wilor_glitched)
        r_glitched_w, _ = compute_smplh_fk(fused_glitched["poses"])

        self.assertGreaterEqual(report["right"]["rejected_flip_frames"], 2)
        self.assertGreaterEqual(report["left"]["rejected_flip_frames"], 2)

        for frame_idx, w_idx, tag in (
            (20, SMPLH_RIGHT_WRIST_IDX, "right_interior_20"),
            (0, SMPLH_RIGHT_WRIST_IDX, "right_boundary_0"),
            (15, SMPLH_LEFT_WRIST_IDX, "left_interior_15"),
            (39, SMPLH_LEFT_WRIST_IDX, "left_boundary_39"),
        ):
            leak_deg = _geodesic_deg(r_clean_w[frame_idx, w_idx], r_glitched_w[frame_idx, w_idx])
            self.assertLess(leak_deg, 5.0, msg=f"{tag} leaked {leak_deg:.2f} deg from 180-deg flip")
            dist_to_flip = _geodesic_deg(r_clean_w[frame_idx, w_idx] @ r_flip, r_glitched_w[frame_idx, w_idx])
            self.assertGreater(dist_to_flip, 175.0, msg=f"{tag} moved toward 180-deg flip ({dist_to_flip:.2f} deg)")

        # Long 20-frame persistent 180-deg flip block (> gap_slerp_max_frames=15): must stay clean (< 5 deg leak)
        wilor_long_flip = {k: v.copy() for k, v in wilor_clean.items()}
        wilor_long_flip["global_orient_R"][10:30] = wilor_long_flip["global_orient_R"][10:30] @ r_flip[None]
        fused_lf, rep_lf = fuse_wilor_into_flowhmr(clip, wilor_long_flip)
        self.assertGreaterEqual(rep_lf["right"]["rejected_flip_frames"], 20)
        r_fh_w, _ = compute_smplh_fk(clip["poses"])
        r_lf_w, _ = compute_smplh_fk(fused_lf["poses"])
        # At the interior midpoint of the 20-frame flip (frame 20), must fall back cleanly to FlowHMR (< 0.5 deg)
        self.assertLess(_geodesic_deg(r_fh_w[20, SMPLH_RIGHT_WRIST_IDX], r_lf_w[20, SMPLH_RIGHT_WRIST_IDX]), 0.5)

        # Also test all-flipped clip (no valid reference frames at all!): must stay on FlowHMR (< 5 deg leak)
        wilor_all_flip = {k: v.copy() for k, v in wilor_clean.items()}
        wilor_all_flip["global_orient_R"] = wilor_all_flip["global_orient_R"] @ r_flip[None]
        wilor_all_flip["global_orient_L"] = wilor_all_flip["global_orient_L"] @ r_flip[None]
        fused_all_flip, _ = fuse_wilor_into_flowhmr(clip, wilor_all_flip)
        r_af_w, _ = compute_smplh_fk(fused_all_flip["poses"])
        max_all_flip_leak = max(
            _geodesic_deg(r_fh_w[t, SMPLH_RIGHT_WRIST_IDX], r_af_w[t, SMPLH_RIGHT_WRIST_IDX])
            for t in range(40)
        )
        self.assertLess(max_all_flip_leak, 5.0, msg=f"All-flipped clip leaked {max_all_flip_leak:.2f} deg")

    def test_finger_short_gap_slerp_and_long_occlusion_blend_and_nan_sanitization(self) -> None:
        """Short gaps (<=15 f) SLERP smoothly; long occlusions (>15 f) blend back to FlowHMR; NaNs sanitized."""
        t_len = 80
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = np.zeros((t_len, 52, 3), dtype=np.float64)
        # Non-zero FlowHMR base finger pose (20 deg) so we can distinguish it from WiLoR (80 deg)!
        clip["poses"][:, 37] = [0.0, 0.0, math.radians(20.0)]

        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        # Index MCP (slot 0) ramps smoothly from 70 deg to 90 deg across the clip
        for t in range(t_len):
            ang = math.radians(70.0 + 20.0 * (t / float(t_len - 1)))
            hp_r[t, 0] = Rotation.from_rotvec([0.0, 0.0, ang]).as_matrix()

        wilor = _make_symmetric_wilor_from_flowhmr(clip, hand_pose_r=hp_r, conf=0.95)
        # 1. Short interior gap: 10 frames (15..24) with zero/corrupt matrices and conf=0
        wilor["conf_R"][15:25] = 0.0
        wilor["hand_pose_R"][15:25] = 0.0  # Singular zero matrices!
        wilor["global_orient_R"][15:20] = np.nan  # NaNs!
        # 2. Long interior occlusion: 24 frames (40..63) with conf=0
        wilor["conf_R"][40:64] = 0.0
        wilor["hand_pose_R"][40:64] = np.eye(3)

        fused, report = fuse_wilor_into_flowhmr(clip, wilor)
        self.assertTrue(np.all(np.isfinite(fused["poses"])))
        self.assertEqual(report["right"]["bridged_finger_gap_frames"], 10)
        self.assertEqual(report["right"]["long_occlusion_frames"], 24)

        # Midpoint of short gap (frame 20): stays close to SLERP (~75 deg), NOT collapsed to FlowHMR (20 deg)!
        ang_short_mid = math.degrees(float(np.linalg.norm(fused["poses"][20, 37])))
        self.assertAlmostEqual(ang_short_mid, 75.0, delta=3.0)

        # Midpoint of long occlusion (frame 52): cleanly blended back to FlowHMR base pose (20 deg)!
        ang_long_mid = math.degrees(float(np.linalg.norm(fused["poses"][52, 37])))
        self.assertAlmostEqual(ang_long_mid, 20.0, delta=1.0)

    def test_decoupled_finger_fusion_on_40px_hand_with_90deg_wrist_mismatch_and_180deg_wrist_flip(self) -> None:
        """Clean 40px hand (conf=0.55) with 90-deg wrist error still fuses fingers (>0.85 weight) while rejecting 180-deg wrist flip (<5 deg)."""
        t_len = 40
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = np.zeros((t_len, 52, 3), dtype=np.float64)  # Flat open FlowHMR hands & neutral wrists

        # Expressive curled finger pose (75 deg curl across Index/Middle/Pinky/Ring, 55 deg thumb opposition)
        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        for base in (0, 3, 6, 9):
            hp_r[:, base + 0] = Rotation.from_rotvec([0.0, 0.0, math.radians(75.0)]).as_matrix()
            hp_r[:, base + 1] = Rotation.from_rotvec([0.0, 0.0, math.radians(65.0)]).as_matrix()
        hp_r[:, 12] = Rotation.from_rotvec([math.radians(55.0), 0.0, 0.0]).as_matrix()

        # 40 px wide full-body hand bboxes + YOLO conf=0.55 + 90-deg wrist mismatch vs FlowHMR!
        bbox_r_40 = np.tile(np.array([150.0, 260.0, 190.0, 300.0], dtype=np.float64), (t_len, 1))
        # Use a fixed identity camera_data with <15 cal samples (or set wrist mismatch after cal by varying side/frame)
        # Specifically: give Left hand 0-deg mismatch on frames 0..19 so R_cal stays ~I, and give Right hand a full 90-deg mismatch!
        wilor = _make_symmetric_wilor_from_flowhmr(
            clip,
            hand_pose_r=hp_r,
            bbox_r=bbox_r_40,
            conf=0.55,
            already_mirrored_left=False,
        )
        r_90 = Rotation.from_rotvec([0.0, math.radians(90.0), 0.0]).as_matrix()
        # Apply 90-deg mismatch to Right wrist on all frames, while Left wrist stays aligned (so R_cal stays near I, or disable cal via min_cal_frames)
        wilor["global_orient_R"] = wilor["global_orient_R"] @ r_90[None]

        fused, rep = fuse_wilor_into_flowhmr(clip, wilor, min_cal_frames=9999)
        self.assertEqual(rep["right"]["finger_valid_frames"], t_len)
        self.assertGreater(rep["right"]["mean_finger_blend_weight"], 0.85)
        self.assertGreater(rep["right"]["mean_finger_conf"], 0.70)

        # Actual fused Right Index MCP curl (joint 37) must match target 75 deg (> 0.85 * 75 = 63.75 deg)!
        fused_curl_deg = math.degrees(float(np.linalg.norm(fused["poses"][20, 37])))
        self.assertGreater(fused_curl_deg, 70.0, msg=f"40px hand finger curl suppressed to {fused_curl_deg:.2f} deg")
        fused_thumb_deg = math.degrees(float(np.linalg.norm(fused["poses"][20, 49])))
        self.assertGreater(fused_thumb_deg, 50.0, msg=f"40px hand thumb opposition suppressed to {fused_thumb_deg:.2f} deg")

        # Now test genuine 180-deg wrist palm flip on this exact 40px conf=0.55 clip: wrist leak < 5 deg!
        r_180 = Rotation.from_rotvec([math.pi, 0.0, 0.0]).as_matrix()
        wilor_flip = _make_symmetric_wilor_from_flowhmr(
            clip,
            hand_pose_r=hp_r,
            bbox_r=bbox_r_40,
            conf=0.55,
            already_mirrored_left=False,
        )
        # Single-frame 180-deg flip at frame 20 + all-flipped Left wrist
        wilor_flip["global_orient_R"][20] = wilor_flip["global_orient_R"][20] @ r_180
        wilor_flip["global_orient_L"] = wilor_flip["global_orient_L"] @ r_180[None]
        fused_flip, rep_flip = fuse_wilor_into_flowhmr(clip, wilor_flip, min_cal_frames=9999)
        r_fh_w, _ = compute_smplh_fk(clip["poses"])
        r_fl_w, _ = compute_smplh_fk(fused_flip["poses"])

        leak_r20 = _geodesic_deg(r_fh_w[20, SMPLH_RIGHT_WRIST_IDX], r_fl_w[20, SMPLH_RIGHT_WRIST_IDX])
        max_leak_l = max(
            _geodesic_deg(r_fh_w[t, SMPLH_LEFT_WRIST_IDX], r_fl_w[t, SMPLH_LEFT_WRIST_IDX])
            for t in range(t_len)
        )
        self.assertLess(leak_r20, 5.0, msg=f"Single-frame 180-deg wrist flip leaked {leak_r20:.2f} deg")
        self.assertLess(max_leak_l, 5.0, msg=f"All-flipped 180-deg Left wrist leaked {max_leak_l:.2f} deg")
        # Even while Left wrist is 180-deg rejected, Left local fingers STILL fuse cleanly!
        self.assertGreater(rep_flip["left"]["mean_finger_blend_weight"], 0.85)
        self.assertGreater(math.degrees(float(np.linalg.norm(fused_flip["poses"][20, 22]))), 70.0)

        # Low-confidence false positive (conf=0.27, e.g. skirt blur) must be strictly killed (0.0 weight)
        wilor_fp = {k: v.copy() for k, v in wilor.items()}
        wilor_fp["conf_R"][:] = 0.27
        fused_fp, rep_fp = fuse_wilor_into_flowhmr(clip, wilor_fp, min_cal_frames=9999)
        self.assertEqual(rep_fp["right"]["detected_frames"], 0)
        self.assertEqual(rep_fp["right"]["finger_valid_frames"], 0)
        self.assertEqual(rep_fp["right"]["mean_finger_blend_weight"], 0.0)
        np.testing.assert_allclose(fused_fp["poses"][:, SMPLH_RIGHT_FINGER_SLICE], 0.0, atol=1e-12)

        # Single-frame finger glitch explosion (140 deg across all 15 joints) caught by c_vel_finger & bridged
        wilor_fglitch = _make_symmetric_wilor_from_flowhmr(
            clip, hand_pose_r=hp_r, bbox_r=bbox_r_40, conf=0.55, already_mirrored_left=False
        )
        r_boom = Rotation.from_rotvec([math.radians(140.0), 0.0, 0.0]).as_matrix()
        wilor_fglitch["hand_pose_R"][20] = wilor_fglitch["hand_pose_R"][20] @ r_boom[None]
        fused_fg, rep_fg = fuse_wilor_into_flowhmr(clip, wilor_fglitch, min_cal_frames=9999)
        self.assertEqual(rep_fg["right"]["bridged_finger_gap_frames"], 1)
        self.assertAlmostEqual(math.degrees(float(np.linalg.norm(fused_fg["poses"][20, 37]))), 75.0, delta=3.0)

    def test_boot_teleport_plateau_and_lr_swap_rejected_by_spatial_gate(self) -> None:
        """5-frame boot teleport (280+ px) and L/R proximity swaps are zeroed by spatial gate (< 3 deg leak)."""
        t_len = 50
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = clip["poses"].astype(np.float64)
        clip["poses"][:, SMPLH_LEFT_FINGER_SLICE] = 0.0
        clip["poses"][:, SMPLH_RIGHT_FINGER_SLICE] = 0.0
        # Keep hands gentle/upright so projected palms stay cleanly inside 720x682 frame
        clip["trans"][:, 2] = 0.0

        h_px, w_px = 720, 682
        k_cam = np.array([[980.0, 0.0, 341.0], [0.0, 980.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_rt = np.broadcast_to(np.eye(4, dtype=np.float64), (t_len, 4, 4)).copy()
        camera_data = {
            "camera_RT": cam_rt,
            "K": np.broadcast_to(k_cam[None], (t_len, 3, 3)).copy(),
            "image_size_hw": np.array([h_px, w_px], dtype=np.int64),
        }

        # Compute exact pinhole-projected 2D FlowHMR palm centers at realistic depth tz = 2.9 m
        _, pos_fh = compute_smplh_fk(clip["poses"], trans=clip["trans"])
        p_l = 0.5 * (pos_fh[:, SMPLH_LEFT_WRIST_IDX] + pos_fh[:, 25])
        p_r = 0.5 * (pos_fh[:, SMPLH_RIGHT_WRIST_IDX] + pos_fh[:, 40])
        pc_l = p_l @ OPENCV_TO_FLOWHMR_NOMINAL.T
        pc_r = p_r @ OPENCV_TO_FLOWHMR_NOMINAL.T
        t0_gt = np.array([0.0, 1.25, 2.90], dtype=np.float64)

        def _proj(pc: np.ndarray) -> np.ndarray:
            p = pc + t0_gt[None]
            return np.stack([k_cam[0, 0] * p[:, 0] / p[:, 2] + k_cam[0, 2], k_cam[1, 1] * p[:, 1] / p[:, 2] + k_cam[1, 2]], axis=-1)

        uv_l = _proj(pc_l)
        uv_r = _proj(pc_r)
        bbox_l = np.stack([uv_l[:, 0] - 20.0, uv_l[:, 1] - 20.0, uv_l[:, 0] + 20.0, uv_l[:, 1] + 20.0], axis=-1)
        bbox_r = np.stack([uv_r[:, 0] - 20.0, uv_r[:, 1] - 20.0, uv_r[:, 0] + 20.0, uv_r[:, 1] + 20.0], axis=-1)

        # Real hands are flat open (0 deg); inject hallucinated 80-deg curls on boot & swap frames!
        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        wilor = _make_symmetric_wilor_from_flowhmr(
            clip,
            hand_pose_r=hp_r,
            camera_rt=cam_rt,
            K=k_cam,
            bbox_r=bbox_r,
            bbox_l=bbox_l,
            image_size_hw=(h_px, w_px),
            conf=0.62,
            already_mirrored_left=False,
        )

        r_boot_curl = Rotation.from_rotvec([0.0, 0.0, math.radians(80.0)]).as_matrix()
        # 5-frame white-boot teleport plateau on Right hand (frames 20..24): +300 px down to boots!
        wilor["bbox_R"][20:25, 1] += 300.0
        wilor["bbox_R"][20:25, 3] += 300.0
        wilor["hand_pose_R"][20:25, 0:12] = r_boot_curl

        # 2-frame L/R proximity swap on Left hand (frames 32..33): Left box snaps onto Right palm!
        wilor["bbox_L"][32:34] = bbox_r[32:34].copy()
        wilor["hand_pose_L"][32:34, 0:12] = r_boot_curl

        fused, rep = fuse_wilor_into_flowhmr(clip, wilor, camera_data=camera_data)
        self.assertEqual(rep["spatial_gate"]["mode"], "flowhmr_palm_reproj")
        self.assertIsNotNone(rep["reproj_median_px"])
        self.assertLess(rep["reproj_median_px"], 5.0)
        self.assertGreaterEqual(rep["right"]["rejected_spatial_frames"], 5)
        self.assertGreaterEqual(rep["left"]["rejected_spatial_frames"], 2)
        self.assertGreaterEqual(rep["left"]["rejected_swap_frames"], 2)

        # Boot-hallucinated & swap-hallucinated finger curls must leak < 3 deg!
        max_boot_leak_deg = float(np.max(np.degrees(np.linalg.norm(fused["poses"][20:25, SMPLH_RIGHT_FINGER_SLICE], axis=-1))))
        max_swap_leak_deg = float(np.max(np.degrees(np.linalg.norm(fused["poses"][32:34, SMPLH_LEFT_FINGER_SLICE], axis=-1))))
        self.assertLess(max_boot_leak_deg, 3.0, msg=f"Boot teleport leaked {max_boot_leak_deg:.2f} deg")
        self.assertLess(max_swap_leak_deg, 3.0, msg=f"L/R swap leaked {max_swap_leak_deg:.2f} deg")

        # Also verify camera-free 2D trajectory median fallback catches the 5-frame boot teleport!
        wilor_nocam = {k: v.copy() for k, v in wilor.items() if k != "image_size_hw"}
        fused_fb, rep_fb = fuse_wilor_into_flowhmr(clip, wilor_nocam, camera_data=None)
        self.assertEqual(rep_fb["spatial_gate"]["mode"], "trajectory_median_fallback")
        self.assertGreaterEqual(rep_fb["right"]["rejected_spatial_frames"], 5)
        max_fb_leak_deg = float(np.max(np.degrees(np.linalg.norm(fused_fb["poses"][20:25, SMPLH_RIGHT_FINGER_SLICE], axis=-1))))
        self.assertLess(max_fb_leak_deg, 3.0, msg=f"Fallback spatial guard leaked {max_fb_leak_deg:.2f} deg")

    def test_long_gap_subthreshold_conf_zero_midpoint_snap(self) -> None:
        """20-frame gap with 0 < c_raw < finger_conf_low (conf=0.325, 5->85 deg) has <3 deg midpoint step & <0.01 mid weight."""
        t_len = 50
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = np.zeros((t_len, 52, 3), dtype=np.float64)

        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        hp_r[:25, 0] = Rotation.from_rotvec([0.0, 0.0, math.radians(5.0)]).as_matrix()
        hp_r[25:, 0] = Rotation.from_rotvec([0.0, 0.0, math.radians(85.0)]).as_matrix()

        wilor = _make_symmetric_wilor_from_flowhmr(clip, hand_pose_r=hp_r, conf=0.90, already_mirrored_left=False)
        # 20-frame long gap (15..34) with sub-threshold conf=0.325 -> c_det = 0.045/0.35 = 0.1286 < 0.15!
        wilor["conf_R"][15:35] = 0.325

        for sigma in (1.5, 6.0):
            # Direct check on _bridge_quats_and_weights midpoint blend weight
            q_in = Rotation.from_matrix(hp_r[:, 0]).as_quat()
            c_raw = np.full(t_len, 0.90, dtype=np.float64)
            c_raw[15:35] = (0.325 - 0.28) / 0.35  # 0.1286 < 0.15
            valid_obs = c_raw >= 0.15
            _, w_out, _, long_cnt = _bridge_quats_and_weights(
                q_in,
                valid_obs,
                c_raw,
                conf_smooth_sigma=sigma,
                gap_slerp_max_frames=15,
                for_fingers=True,
                finger_conf_full=0.35,
            )
            self.assertEqual(long_cnt, 20)
            self.assertLess(float(w_out[24]), 0.01, msg=f"sigma={sigma}: w_out[24]={w_out[24]:.4f}")
            self.assertLess(float(w_out[25]), 0.01, msg=f"sigma={sigma}: w_out[25]={w_out[25]:.4f}")

            # End-to-end fuse_wilor_into_flowhmr check across the midpoint switch region
            fused, _ = fuse_wilor_into_flowhmr(clip, wilor, conf_smooth_sigma=sigma)
            angs = np.degrees(np.linalg.norm(fused["poses"][:, 37], axis=-1))
            mid_steps = np.abs(np.diff(angs[21:29]))
            self.assertLess(float(np.max(mid_steps)), 3.0, msg=f"sigma={sigma}: max midpoint step={np.max(mid_steps):.2f} deg")
            self.assertLess(float(angs[24]), 0.5, msg=f"sigma={sigma}: midpoint angle={angs[24]:.2f} deg")
            self.assertLess(float(angs[25]), 0.5, msg=f"sigma={sigma}: midpoint+1 angle={angs[25]:.2f} deg")

    def test_four_finger_dorsal_clamp_15_deg_preserves_thumb(self) -> None:
        """Anatomical dorsal clamp keeps 4-finger backward bend <= 15 deg (curl >= -15 deg) without restricting thumb."""
        t_len = 16
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = np.zeros((t_len, 52, 3), dtype=np.float64)

        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        # Inject abnormal -32 deg dorsal hyperextension on Pinky & Index (slots 0..11)
        r_dorsal_32 = Rotation.from_rotvec([0.0, 0.0, math.radians(-32.0)]).as_matrix()
        hp_r[:, 0:3] = r_dorsal_32
        hp_r[:, 6:9] = r_dorsal_32
        # Large unrestricted thumb rotations (both +50 deg opposition and -40 deg retro-extension!)
        hp_r[:, 12] = Rotation.from_rotvec([math.radians(50.0), 0.0, math.radians(-40.0)]).as_matrix()

        wilor = _make_symmetric_wilor_from_flowhmr(clip, hand_pose_r=hp_r, conf=0.95, already_mirrored_left=False)
        fused, rep = fuse_wilor_into_flowhmr(clip, wilor, max_dorsal_deg=15.0)

        self.assertGreater(rep["right"]["dorsal_clamped_joints"], 0)
        self.assertGreater(rep["left"]["dorsal_clamped_joints"], 0)

        # Verify physical dorsal elevation angle <= 15 deg on all 12 four-finger joints (both L and R)
        for slc, sgn, label in ((SMPLH_LEFT_FINGER_SLICE, +1.0, "left"), (SMPLH_RIGHT_FINGER_SLICE, -1.0, "right")):
            r_fin = Rotation.from_rotvec(fused["poses"][:, slc].reshape(-1, 3)).as_matrix().reshape(t_len, 15, 3, 3)
            v_four = sgn * r_fin[:, :12, :, 0]
            dorsal_deg = np.degrees(np.arcsin(np.clip(v_four[:, :, 1], -1.0, 1.0)))
            self.assertLessEqual(float(np.max(dorsal_deg)), 15.01, msg=f"{label} exceeded 15 deg dorsal clamp: {np.max(dorsal_deg):.2f}")
            # Confirm clamped joints sit right near 15 deg (not zeroed!)
            self.assertGreater(float(np.max(dorsal_deg[:, 6])), 14.5)

        # Exact L/R mirror symmetry still preserved after dorsal clamp!
        np.testing.assert_allclose(
            fused["poses"][:, SMPLH_LEFT_FINGER_SLICE],
            mirror_mano_rotvec(fused["poses"][:, SMPLH_RIGHT_FINGER_SLICE]),
            atol=1e-11,
        )

        # Thumb CMC (slot 12 -> joint 49 R / 34 L) preserved completely unrestricted!
        thumb_gt_mag = math.degrees(Rotation.from_matrix(hp_r[0, 12]).magnitude())
        thumb_r_mag = math.degrees(float(np.linalg.norm(fused["poses"][8, 49])))
        thumb_l_mag = math.degrees(float(np.linalg.norm(fused["poses"][8, 34])))
        self.assertAlmostEqual(thumb_r_mag, thumb_gt_mag, delta=0.5)
        self.assertAlmostEqual(thumb_l_mag, thumb_gt_mag, delta=0.5)


class TestCropRayAndWahbaCalibration(unittest.TestCase):
    def test_off_center_ray_and_wahba_cal_recover_synthetic_camera_tilt(self) -> None:
        """Off-center R_ray + IRLS Wahba R_cal recover known 22-deg moving camera tilt to < 0.5 deg."""
        t_len = 60
        clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
        clip["poses"] = clip["poses"].astype(np.float64)

        # Known camera-0 gravity tilt (~22 deg combined pitch + roll)
        r_tilt_gt = Rotation.from_euler("xyz", [18.0, -4.0, 12.0], degrees=True).as_matrix()

        # Dynamic moving camera extrinsics camera_RT(t) (panning yaw + gentle pitch)
        cam_rt = np.broadcast_to(np.eye(4, dtype=np.float64), (t_len, 4, 4)).copy()
        for t in range(t_len):
            u = t / float(t_len - 1)
            cam_rt[t, :3, :3] = Rotation.from_euler(
                "yxz", [25.0 * math.sin(math.pi * u), 8.0 * u, 5.0 * math.cos(math.pi * u)], degrees=True
            ).as_matrix()

        # Real-like VGGT intrinsics for 720x540 video
        h_px, w_px = 720, 540
        k_single = np.array([[990.0, 0.0, 270.0], [0.0, 994.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        k_seq = np.broadcast_to(k_single[None], (t_len, 3, 3)).copy()

        # Strongly off-center moving hand bboxes (corners/edges: ~12-16 deg off optical axis!)
        bbox_r = np.zeros((t_len, 4), dtype=np.float64)
        bbox_l = np.zeros((t_len, 4), dtype=np.float64)
        for t in range(t_len):
            u = t / float(t_len - 1)
            cx_r = 60.0 + 130.0 * math.sin(2.0 * math.pi * u) ** 2  # far left/right off-center
            cy_r = 120.0 + 460.0 * u                                 # top to bottom edge!
            bbox_r[t] = [cx_r - 40.0, cy_r - 40.0, cx_r + 40.0, cy_r + 40.0]
            cx_l = 470.0 - 110.0 * math.cos(2.0 * math.pi * u) ** 2
            cy_l = 580.0 - 440.0 * u
            bbox_l[t] = [cx_l - 42.0, cy_l - 42.0, cx_l + 42.0, cy_l + 42.0]

        # Verify compute_crop_ray_rotation maps e_z onto exact pixel ray
        r_ray_check = compute_crop_ray_rotation(bbox_r[0], k_single)
        cx0, cy0 = 0.5 * (bbox_r[0, 0] + bbox_r[0, 2]), 0.5 * (bbox_r[0, 1] + bbox_r[0, 3])
        ray_gt = np.linalg.solve(k_single, np.array([cx0, cy0, 1.0]))
        ray_gt /= np.linalg.norm(ray_gt)
        np.testing.assert_allclose(r_ray_check @ np.array([0.0, 0.0, 1.0]), ray_gt, atol=1e-13)
        self.assertGreater(math.degrees(math.acos(float(ray_gt[2]))), 10.0)

        # Build synthetic WiLoR with known tilt + moving camera + off-center bboxes + 10% outlier flips!
        wilor = _make_symmetric_wilor_from_flowhmr(
            clip,
            camera_rt=cam_rt,
            K=k_seq,
            r_tilt=r_tilt_gt,
            bbox_r=bbox_r,
            bbox_l=bbox_l,
            image_size_hw=(h_px, w_px),
            conf=0.92,
            already_mirrored_left=False,
        )
        # Add mild realistic Gaussian rotation noise (~1.5 deg) + 5% gross 180-deg flip outliers!
        rng = np.random.default_rng(2026)
        for key in ("global_orient_L", "global_orient_R"):
            noise = Rotation.from_rotvec(rng.normal(0.0, math.radians(1.0), size=(t_len, 3))).as_matrix()
            wilor[key] = wilor[key] @ noise
        r_flip = Rotation.from_rotvec([math.pi, 0.0, 0.0]).as_matrix()
        wilor["global_orient_R"][[5, 25, 45]] = wilor["global_orient_R"][[5, 25, 45]] @ r_flip[None]
        wilor["global_orient_L"][[10, 30, 50]] = wilor["global_orient_L"][[10, 30, 50]] @ r_flip[None]

        camera_data = {
            "camera_RT": cam_rt,
            "K": k_seq,
            "image_size_hw": np.array([h_px, w_px], dtype=np.int64),
        }
        _, report = fuse_wilor_into_flowhmr(clip, wilor, camera_data=camera_data)
        r_cal_est = np.asarray(report["calibration"]["R_cal"], dtype=np.float64)
        cal_err_deg = _geodesic_deg(r_tilt_gt, r_cal_est)
        self.assertFalse(report["calibration"]["clamped"])
        self.assertFalse(report["calibration"]["fallback_identity"])
        self.assertLess(cal_err_deg, 0.5, msg=f"Wahba R_cal tilt recovery error = {cal_err_deg:.3f} deg")

    def test_wahba_cal_clamp_and_min_frame_fallback(self) -> None:
        """Wahba R_cal clamps angles > 35 deg and falls back to I when < 15 samples exist."""
        rng = np.random.default_rng(99)
        src = Rotation.random(30, random_state=rng).as_matrix()
        r_big = Rotation.from_rotvec([math.radians(60.0), 0.0, 0.0]).as_matrix()
        tgt = np.einsum("ij,njk->nik", r_big, src)
        w = np.ones(30, dtype=np.float64)

        r_cal, info = estimate_camera_calibration_wahba(tgt, src, w, max_cal_deg=35.0, min_frames=15)
        self.assertTrue(info["clamped"])
        self.assertAlmostEqual(info["angle_deg"], 35.0, delta=1e-3)
        self.assertAlmostEqual(_geodesic_deg(np.eye(3), r_cal), 35.0, delta=1e-3)

        # Fewer than 15 confident frames -> fallback identity
        r_fb, info_fb = estimate_camera_calibration_wahba(tgt[:10], src[:10], w[:10], max_cal_deg=35.0, min_frames=15)
        self.assertTrue(info_fb["fallback_identity"])
        np.testing.assert_allclose(r_fb, np.eye(3), atol=1e-15)


class TestEndToEndFusionAndRetargetSymmetry(unittest.TestCase):
    def test_preserves_all_non_pose_keys_and_already_mirrored_flag(self) -> None:
        """Fused dict preserves all FlowHMR metadata keys and respects already_mirrored_left."""
        clip = make_synthetic_flowhmr_clip(frames=24, fps=30.0)
        clip["betas"] = np.ones((1, 16), dtype=np.float32) * 0.25
        clip["Rh"] = np.zeros((24, 3), dtype=np.float32)
        clip["gender"] = np.array("neutral")
        clip["num_frames"] = np.int64(24)

        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (24, 15, 3, 3)).copy()
        hp_r[:, 0:3] = Rotation.from_rotvec([0.0, 0.12, 0.65]).as_matrix()
        hp_r[:, 12:15] = Rotation.from_rotvec([0.55, 0.10, -0.15]).as_matrix()
        w_delta = Rotation.from_rotvec([0.2, -0.15, 0.25]).as_matrix()

        wilor_unmir = _make_symmetric_wilor_from_flowhmr(
            clip, wrist_delta_r=w_delta, hand_pose_r=hp_r, already_mirrored_left=False
        )
        wilor_mir = _make_symmetric_wilor_from_flowhmr(
            clip, wrist_delta_r=w_delta, hand_pose_r=hp_r, already_mirrored_left=True
        )

        fused_unmir, rep_unmir = fuse_wilor_into_flowhmr(clip, wilor_unmir)
        fused_mir, rep_mir = fuse_wilor_into_flowhmr(clip, wilor_mir)

        self.assertFalse(rep_unmir["already_mirrored_left"])
        self.assertTrue(rep_mir["already_mirrored_left"])
        np.testing.assert_allclose(fused_unmir["poses"], fused_mir["poses"], atol=1e-12)

        for key in ("trans", "betas", "foot_contacts", "local_joints_positions", "mocap_framerate", "Rh", "gender", "num_frames"):
            self.assertIn(key, fused_mir)
            if isinstance(clip[key], np.ndarray) and clip[key].dtype.kind in "fiu":
                np.testing.assert_array_equal(fused_mir[key], clip[key])
            else:
                self.assertEqual(str(fused_mir[key]), str(clip[key]))

    def test_end_to_end_retarget_lr_symmetry_on_minus_y_mixamo_and_plus_x_chibi(self) -> None:
        """Full fuse_wilor_into_flowhmr -> retarget_smplh_to_rig preserves exact L/R hand symmetry on -Y Mixamo & +X chibi."""
        t_len = 24
        # Build symmetric FlowHMR base clip (symmetric shoulders/elbows/wrists, upright torso)
        clip = {
            "poses": np.zeros((t_len, 52, 3), dtype=np.float64),
            "trans": np.zeros((t_len, 3), dtype=np.float64),
            "mocap_framerate": np.float32(30.0),
        }
        clip["trans"][:, 1] = 0.92
        t_arr = np.linspace(0.0, 1.0, t_len)
        for f, tv in enumerate(t_arr):
            r_arm_r = np.array([0.15, 0.20, 0.35 + 0.15 * math.sin(2.0 * math.pi * tv)])
            r_fa_r = np.array([0.0, 0.40, 0.0])
            clip["poses"][f, 17] = r_arm_r
            clip["poses"][f, 16] = mirror_mano_rotvec(r_arm_r)
            clip["poses"][f, 19] = r_fa_r
            clip["poses"][f, 18] = mirror_mano_rotvec(r_fa_r)

        # Expressive MANO hand pose: curled Index/Middle/Pinky/Ring, slight radial splay, opposed Thumb
        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 15, 3, 3)).copy()
        for f, tv in enumerate(t_arr):
            curl = 0.55 + 0.25 * math.sin(2.0 * math.pi * tv)
            splay = 0.15
            thumb_opp = 0.60 + 0.15 * math.cos(2.0 * math.pi * tv)
            for base in (0, 3, 6, 9):
                hp_r[f, base + 0] = Rotation.from_rotvec([0.0, splay, curl]).as_matrix()
                hp_r[f, base + 1] = Rotation.from_rotvec([0.0, 0.0, 0.9 * curl]).as_matrix()
                hp_r[f, base + 2] = Rotation.from_rotvec([0.0, 0.0, 0.6 * curl]).as_matrix()
            hp_r[f, 12] = Rotation.from_rotvec([thumb_opp, 0.12, 0.10]).as_matrix()
            hp_r[f, 13] = Rotation.from_rotvec([0.45 * thumb_opp, 0.0, 0.15]).as_matrix()
            hp_r[f, 14] = Rotation.from_rotvec([0.35 * thumb_opp, 0.0, 0.12]).as_matrix()

        wrist_delta_r = Rotation.from_rotvec([0.22, -0.10, 0.28]).as_matrix()
        wilor = _make_symmetric_wilor_from_flowhmr(
            clip,
            wrist_delta_r=wrist_delta_r,
            hand_pose_r=hp_r,
            conf=0.95,
            already_mirrored_left=False,
        )

        fused, report = fuse_wilor_into_flowhmr(clip, wilor)
        self.assertLess(report["left"]["max_wrist_pos_drift_m"], 1e-12)
        self.assertLess(report["right"]["max_wrist_pos_drift_m"], 1e-12)

        rigs = [
            ("mixamo_minus_y_apose", build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=35.0, naming="mixamo", include_fingers=True)),
            ("chibi_plus_x_synthetic", build_chibi_humanoid_rig()),
            ("chibi_plus_x_apose", build_diverse_rig(scale=0.55, facing="+X", a_pose_deg=25.0, naming="mixamo", include_fingers=True)),
        ]

        for rig_name, (names, parents, rest) in rigs:
            world, payload = retarget_smplh_to_rig(fused, names, parents, rest, smooth_window=5)
            self.assertTrue(np.all(np.isfinite(world)), msg=rig_name)
            self.assertEqual(payload["report"]["mapped_finger_joints"], 30, msg=rig_name)
            sm = check_smoothness(world, names)
            self.assertLess(sm["max_limb_jump_deg"], 25.0, msg=f"{rig_name}: {sm}")

            bidx = resolve_humanoid_bones(names)
            _, tgt_left, _ = detect_rest_basis(rest, bidx)
            # Exact sagittal reflection matrix across the rig's symmetry plane: I - 2 * left * left^T
            s_sag = np.eye(3, dtype=np.float64) - 2.0 * np.outer(tgt_left, tgt_left)

            i_lh = bidx["LeftHand"]
            i_rh = bidx["RightHand"]

            # Verify every single finger bone (15 pairs: Index, Middle, Pinky, Ring, Thumb x 1..3)
            # is an exact sagittal mirror of its contralateral counterpart relative to the wrist!
            for fname in ("Index", "Middle", "Pinky", "Ring", "Thumb"):
                for seg in (1, 2, 3):
                    il = bidx[f"LeftHand{fname}{seg}"]
                    ir = bidx[f"RightHand{fname}{seg}"]
                    dl = world[:, il, :3, 3] - world[:, i_lh, :3, 3]
                    dr_mir = (world[:, ir, :3, 3] - world[:, i_rh, :3, 3]) @ s_sag.T
                    max_sym_err = float(np.max(np.linalg.norm(dl - dr_mir, axis=-1)))
                    self.assertLess(
                        max_sym_err,
                        1e-4,
                        msg=f"{rig_name} {fname}{seg} L/R mirror mismatch: {max_sym_err:.6f} m",
                    )

            # Verify fingers actually curled (not frozen at flat rest pose)
            world_flat, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=5)
            for side in ("Left", "Right"):
                ih = bidx[f"{side}Hand"]
                i_idx3 = bidx[f"{side}HandIndex3"]
                i_thm3 = bidx[f"{side}HandThumb3"]
                disp_idx = float(np.mean(np.linalg.norm(
                    (world[:, i_idx3, :3, 3] - world[:, ih, :3, 3])
                    - (world_flat[:, i_idx3, :3, 3] - world_flat[:, ih, :3, 3]),
                    axis=-1,
                )))
                disp_thm = float(np.mean(np.linalg.norm(
                    (world[:, i_thm3, :3, 3] - world[:, ih, :3, 3])
                    - (world_flat[:, i_thm3, :3, 3] - world_flat[:, ih, :3, 3]),
                    axis=-1,
                )))
                self.assertGreater(disp_idx, 0.005, msg=f"{rig_name} {side} Index did not curl")
                self.assertGreater(disp_thm, 0.003, msg=f"{rig_name} {side} Thumb did not oppose")

    def test_short_clips_22_joint_flat_poses_singleton_orient_and_k_rescale(self) -> None:
        """Handles T=1/2/4, 22-joint & flat-156 poses, (T,1,3,3) orient, K rescaling, and missing camera."""
        # 1. T=1, T=2, T=4 edge lengths with camera_data=None and no image_size_hw
        for t_len in (1, 2, 4):
            clip = make_synthetic_flowhmr_clip(frames=t_len, fps=30.0)
            wilor = _make_symmetric_wilor_from_flowhmr(clip, already_mirrored_left=True)
            wilor.pop("image_size_hw")
            # Also test (T, 1, 3, 3) singleton shape directly from raw WiLoR output
            wilor["global_orient_L"] = wilor["global_orient_L"][:, None, :, :]
            wilor["global_orient_R"] = wilor["global_orient_R"][:, None, :, :]
            fused, rep = fuse_wilor_into_flowhmr(clip, wilor, camera_data=None)
            self.assertEqual(fused["poses"].shape, (t_len, 52, 3))
            self.assertTrue(np.all(np.isfinite(fused["poses"])))
            self.assertIsNone(rep["image_size_hw"])
            self.assertLess(rep["left"]["max_wrist_pos_drift_m"], 1e-12)
            self.assertLess(rep["right"]["max_world_wrist_rot_err_rad"], 1e-12)

        # 2. 22-joint body-only and flat (T, 156) FlowHMR poses
        clip20 = make_synthetic_flowhmr_clip(frames=20, fps=30.0)
        hp_r = np.broadcast_to(np.eye(3, dtype=np.float64), (20, 15, 3, 3)).copy()
        hp_r[:, 0] = Rotation.from_rotvec([0.0, 0.0, 0.75]).as_matrix()
        wilor20 = _make_symmetric_wilor_from_flowhmr(clip20, hand_pose_r=hp_r, already_mirrored_left=False)

        clip_22 = {**clip20, "poses": clip20["poses"][:, :22, :].copy()}
        fused_22, _ = fuse_wilor_into_flowhmr(clip_22, wilor20)
        self.assertEqual(fused_22["poses"].shape, (20, 52, 3))
        self.assertAlmostEqual(float(np.linalg.norm(fused_22["poses"][10, 37])), 0.75, delta=1e-2)

        clip_flat = {**clip20, "poses": clip20["poses"].reshape(20, 156).copy()}
        fused_flat, _ = fuse_wilor_into_flowhmr(clip_flat, wilor20)
        self.assertEqual(fused_flat["poses"].shape, (20, 52, 3))

        # 3. Rescaled K when wilor image_size_hw is half of camera_data image_size_hw
        k_full = np.array([[990.0, 0.0, 270.0], [0.0, 994.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        k_half = k_full.copy()
        k_half[0, :] *= 0.5
        k_half[1, :] *= 0.5
        r_tilt = Rotation.from_euler("xyz", [14.0, -5.0, 8.0], degrees=True).as_matrix()
        bbox_r_half = np.tile(np.array([30.0, 60.0, 75.0, 105.0], dtype=np.float64), (20, 1))
        wilor_half = _make_symmetric_wilor_from_flowhmr(
            clip20,
            K=k_half,
            r_tilt=r_tilt,
            bbox_r=bbox_r_half,
            image_size_hw=(360, 270),
            already_mirrored_left=False,
        )
        cam_full = {
            "camera_RT": np.broadcast_to(np.eye(4, dtype=np.float64), (20, 4, 4)).copy(),
            "K": k_full,
            "image_size_hw": np.array([720, 540], dtype=np.int64),
        }
        _, rep_half = fuse_wilor_into_flowhmr(clip20, wilor_half, camera_data=cam_full)
        r_cal_est = np.asarray(rep_half["calibration"]["R_cal"], dtype=np.float64)
        self.assertLess(_geodesic_deg(r_tilt, r_cal_est), 0.1)

    def test_cli_entrypoint_and_overwrite_guard(self) -> None:
        """CLI fuses --flowhmr, --wilor, --camera -> --output and --report cleanly."""
        clip = make_synthetic_flowhmr_clip(frames=20, fps=30.0)
        k_cam = np.array([[990.0, 0.0, 270.0], [0.0, 994.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        wilor = _make_symmetric_wilor_from_flowhmr(clip, K=k_cam, already_mirrored_left=False)
        cam = {
            "camera_RT": np.broadcast_to(np.eye(4, dtype=np.float32), (20, 4, 4)).copy(),
            "K": np.broadcast_to(k_cam.astype(np.float32), (20, 3, 3)).copy(),
            "image_size_hw": np.array([720, 540], dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fh_p = td / "flowhmr.npz"
            wl_p = td / "wilor.npz"
            cm_p = td / "camera.npz"
            out_p = td / "fused.npz"
            rep_p = td / "report.json"

            np.savez_compressed(fh_p, **clip)
            np.savez_compressed(wl_p, **wilor)
            np.savez_compressed(cm_p, **cam)

            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc = mano_fusion_main(
                    ["--flowhmr", str(fh_p), "--wilor", str(wl_p), "--camera", str(cm_p), "--output", str(out_p), "--report", str(rep_p)]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.exists())
            self.assertTrue(rep_p.exists())
            stdout_payload = json.loads(buf_out.getvalue())
            self.assertEqual(stdout_payload["frames"], 20)

            with np.load(out_p, allow_pickle=True) as res:
                self.assertEqual(res["poses"].shape, (20, 52, 3))
                self.assertIn("trans", res.files)
                self.assertIn("foot_contacts", res.files)
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["frames"], 20)
            self.assertLess(rep["left"]["max_wrist_pos_drift_m"], 1e-12)
            self.assertLess(rep["left"]["max_world_wrist_rot_err_rad"], 1e-12)

            # Overwrite guard rejects writing over existing file without --overwrite
            buf_err = io.StringIO()
            with contextlib.redirect_stderr(buf_err):
                rc_dup = mano_fusion_main(
                    ["--flowhmr", str(fh_p), "--wilor", str(wl_p), "--output", str(out_p)]
                )
            self.assertEqual(rc_dup, 1)
            self.assertIn("already exists", buf_err.getvalue())


if __name__ == "__main__":
    unittest.main()
