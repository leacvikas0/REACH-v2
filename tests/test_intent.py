"""Unit tests for cross-proportion intent retargeting on short stylized chibi arms."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
import numpy as np

from reachkit.hands import HAND_GESTURES
from reachkit.intent import (
    enforce_skull_and_chest_clearance,
    get_body_landmark_frame,
    solve_intent_retargeting,
)
from reachkit.kinematics import check_smoothness
from reachkit.synthetic import build_chibi_humanoid_rig, make_synthetic_dance

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestIntentRetargeting(unittest.TestCase):
    def setUp(self) -> None:
        self.names, self.parents, self.rest = build_chibi_humanoid_rig()

    def test_chibi_face_cover_intent_reach_and_clearance(self) -> None:
        world = make_synthetic_dance(self.names, self.parents, self.rest, frames=72, fps=24.0)
        intent = {
            "name": "test_face_cover",
            "beats": [
                {
                    "name": "peekaboo_face_cover",
                    "t0": 0.55,
                    "t1": 1.45,
                    "ramp_s": 0.28,
                    "head_coop": {"spine_lean_deg": 4.0, "pitch_deg": 5.0},
                    "LH": {"frame": "head", "offset_flz": [0.16, 0.10, 0.02], "gesture": "peekaboo_spread", "palm_facing": "camera"},
                    "RH": {"frame": "head", "offset_flz": [0.16, -0.10, 0.02], "gesture": "peekaboo_spread", "palm_facing": "camera"},
                }
            ],
        }
        solved, hand_l, hand_r, rep = solve_intent_retargeting(
            world, self.names, self.parents, self.rest, intent, fps=24.0
        )
        self.assertEqual(solved.shape, world.shape)
        self.assertEqual(hand_l.shape, (72, 5, 4))
        self.assertEqual(hand_r.shape, (72, 5, 4))
        self.assertAlmostEqual(rep["arm_length_m"], 0.288, places=2)
        self.assertLess(rep["beat_reports"][0]["LH_mean_err_cm"], 2.5)
        self.assertLess(rep["beat_reports"][0]["RH_mean_err_cm"], 2.5)
        self.assertGreaterEqual(rep["min_hand_to_skull_center_cm"], 15.0)
        self.assertGreater(rep["max_coop_clavicle_shrug_deg"], 3.0)
        smooth = check_smoothness(solved, self.names)
        self.assertLess(smooth["max_limb_jump_deg"], 30.0)

    def test_min_face_clear_m_and_opt_in_outfit_clearance_honored(self) -> None:
        """Caller `min_face_clear_m` is honored without sleeve-box override, and outfit boxes are opt-in."""
        orig, fwd, left, up = get_body_landmark_frame(self.rest, self.names, "head")
        skull_c = orig + 0.012 * fwd + 0.025 * up
        p_near = skull_c + 0.135 * fwd

        p_small = enforce_skull_and_chest_clearance(p_near, self.rest, self.names, min_face_clear_m=0.10, outfit_clearance=False)
        p_large = enforce_skull_and_chest_clearance(p_near, self.rest, self.names, min_face_clear_m=0.22, outfit_clearance=False)
        d_small = float(np.dot(p_small - skull_c, fwd))
        d_large = float(np.dot(p_large - skull_c, fwd))
        self.assertLess(d_small, 0.15)
        self.assertGreaterEqual(d_large, 0.22)

        # Pass-2 forearm sleeve box must stay disabled when outfit_clearance=False so small min_face_clear_m works
        world = make_synthetic_dance(self.names, self.parents, self.rest, frames=36, fps=24.0)
        intent_close = {
            "beats": [
                {
                    "name": "close_chin",
                    "t0": 0.4,
                    "t1": 1.1,
                    "ramp_s": 0.15,
                    "LH": {"frame": "head", "offset_flz": [0.125, 0.09, -0.02], "min_face_clear_m": 0.08},
                }
            ]
        }
        solved, _, _, rep = solve_intent_retargeting(
            world, self.names, self.parents, self.rest, intent_close,
            fps=24.0, rig_config={"skull_clearance_m": 0.08, "outfit_clearance": False},
        )
        i_lh = self.names.index("mixamorig:LeftHand")
        ho, hf, _, hu = get_body_landmark_frame(solved[18], self.names, "head")
        sc = ho + 0.012 * hf + 0.025 * hu
        self.assertLess(float(np.dot(solved[18, i_lh, :3, 3] - sc, hf)), 0.145)
        self.assertLess(rep["beat_reports"][0]["LH_mean_err_cm"], 2.0)

        # Chest belt-pouch zone: untouched when outfit_clearance=False, pushed forward when True
        c_orig, c_fwd, c_left, c_up = get_body_landmark_frame(self.rest, self.names, "chest")
        p_pouch = c_orig + 0.10 * c_fwd + 0.10 * c_left - 0.18 * c_up
        p_generic = enforce_skull_and_chest_clearance(p_pouch, self.rest, self.names, outfit_clearance=False)
        p_outfit = enforce_skull_and_chest_clearance(p_pouch, self.rest, self.names, outfit_clearance=True)
        self.assertAlmostEqual(float(np.linalg.norm(p_generic - p_pouch)), 0.0, places=5)
        self.assertGreater(float(np.dot(p_outfit - p_pouch, c_fwd)), 0.05)

    def test_body_only_mixamo_rig_without_finger_bones(self) -> None:
        """22-bone body-only Mixamo rigs without HandMiddle1/HandThumb1 run cleanly without crashing."""
        names22 = self.names[:22]
        parents22 = self.parents[:22]
        rest22 = self.rest[:22]
        world22 = make_synthetic_dance(self.names, self.parents, self.rest, frames=48, fps=24.0)[:, :22]
        intent = {
            "beats": [
                {
                    "name": "body_only_wave",
                    "t0": 0.4,
                    "t1": 1.3,
                    "ramp_s": 0.2,
                    "LH": {"frame": "head", "offset_flz": [0.18, 0.14, 0.02], "palm_facing": "camera"},
                    "RH": {"frame": "chest", "offset_flz": [0.18, -0.14, 0.04], "palm_facing": "camera"},
                }
            ]
        }
        solved, hand_l, hand_r, rep = solve_intent_retargeting(
            world22, names22, parents22, rest22, intent, fps=24.0, rig_config={"skull_clearance_m": 0.16}
        )
        self.assertEqual(solved.shape, world22.shape)
        self.assertEqual(hand_l.shape, (48, 5, 4))
        self.assertEqual(hand_r.shape, (48, 5, 4))
        self.assertLess(rep["beat_reports"][0]["LH_mean_err_cm"], 2.5)

    def test_cropped_hands_thumb_fold_not_sign_flipped(self) -> None:
        """High-confidence folded-thumb tracked hands preserve positive fold_twist_Y into output hand_L/R."""
        world = make_synthetic_dance(self.names, self.parents, self.rest, frames=36, fps=24.0)
        fist_stream = np.repeat(HAND_GESTURES["fist"][None], 45, axis=0)
        cropped = {
            "angles_L": fist_stream.astype(np.float32),
            "angles_R": fist_stream.astype(np.float32),
            "conf_L": np.ones(45, dtype=np.float32),
            "conf_R": np.ones(45, dtype=np.float32),
            "fps": np.float32(30.0),
        }
        _, hand_l, hand_r, _ = solve_intent_retargeting(
            world, self.names, self.parents, self.rest, {"beats": []}, fps=24.0, cropped_hands=cropped
        )
        self.assertGreater(float(hand_l[:, 0, 3].mean()), 0.70)
        self.assertGreater(float(hand_r[:, 0, 3].mean()), 0.70)

        # Empty 0-frame cropped_hands must fall back to relaxed gesture without crashing
        empty_cropped = {
            "angles_L": np.zeros((0, 5, 4), dtype=np.float32),
            "angles_R": np.zeros((0, 5, 4), dtype=np.float32),
            "conf_L": np.zeros((0,), dtype=np.float32),
            "conf_R": np.zeros((0,), dtype=np.float32),
            "fps": np.float32(30.0),
        }
        _, hl0, hr0, _ = solve_intent_retargeting(
            world, self.names, self.parents, self.rest, {"beats": []}, fps=24.0, cropped_hands=empty_cropped
        )
        self.assertEqual(hl0.shape, (36, 5, 4))
        self.assertEqual(hr0.shape, (36, 5, 4))

    def test_rotated_root_parent_hip_pulse_moves_world_z(self) -> None:
        """When a 90-deg-X rotated Root bone sits above Hips, hip_pulse displaces purely along world Z."""
        r_x90 = np.eye(4, dtype=np.float64)
        r_x90[1, 1], r_x90[1, 2], r_x90[2, 1], r_x90[2, 2] = 0.0, -1.0, 1.0, 0.0
        names_r = ["Root"] + list(self.names)
        parents_r = [-1] + [0 if p < 0 else p + 1 for p in self.parents]
        rest_r = np.concatenate([r_x90[None], self.rest], axis=0)
        world = make_synthetic_dance(self.names, self.parents, self.rest, frames=48, fps=24.0)
        world_r = np.concatenate([np.repeat(r_x90[None, None], 48, axis=0), world], axis=1)

        intent = {"beats": [{"name": "pulse", "t0": 0.2, "t1": 1.6, "ramp_s": 0.1, "hip_pulse": {"freq_hz": 2.0, "amp_z": 0.05}}]}
        solved_r, _, _, _ = solve_intent_retargeting(world_r, names_r, parents_r, rest_r, intent, fps=24.0)
        delta_hips = solved_r[:, 1, :3, 3] - world_r[:, 1, :3, 3]
        self.assertLess(float(np.abs(delta_hips[:, 1]).max()), 1e-5)
        self.assertGreater(float(np.abs(delta_hips[:, 2]).max()), 0.03)

    def test_magnetic_intent_example_manifest_runs_smoothly(self) -> None:
        """Bundled 11-beat `examples/synthetic/magnetic_intent.json` solves cleanly under 30 deg max limb jump."""
        manifest = json.loads((REPO_ROOT / "examples" / "synthetic" / "magnetic_intent.json").read_text(encoding="utf-8"))
        world = make_synthetic_dance(self.names, self.parents, self.rest, frames=192, fps=24.0)
        solved, _, _, rep = solve_intent_retargeting(world, self.names, self.parents, self.rest, manifest, fps=24.0)
        self.assertEqual(rep["beats_solved"], len(manifest["beats"]))
        smooth = check_smoothness(solved, self.names)
        self.assertLess(smooth["max_limb_jump_deg"], 30.0)

    def test_ue5_x_up_head_bone_landmark_frame(self) -> None:
        """UE5 head bone (+X world up) yields exact up=+Z at rest AND tracks continuously past 60-deg pitch!"""
        from scipy.spatial.transform import Rotation
        from _fixtures import build_diverse_rig
        from reachkit.intent import _detect_head_up_axis
        from reachkit.skeleton import resolve_humanoid_bones

        names_u, _, rest_u = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=30.0, naming="ue5")
        i_head = names_u.index("head")
        # UE5 convention: local +X -> world +Z, local +Y -> world -Y, local +Z -> world +X
        rest_u[i_head, :3, :3] = np.column_stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        head_axis = _detect_head_up_axis(rest_u, resolve_humanoid_bones(names_u))
        self.assertEqual(head_axis, (0, 1.0))

        # Pitch head 60 deg forward around world +X (left) and verify continuous tracking (0 deg snap!)
        wf_bow = rest_u.copy()
        r_pitch = Rotation.from_rotvec(np.array([np.radians(60.0), 0.0, 0.0])).as_matrix()
        wf_bow[i_head, :3, :3] = r_pitch @ rest_u[i_head, :3, :3]
        _, _, _, up_bow = get_body_landmark_frame(wf_bow, names_u, "head", head_up_axis=head_axis)
        expected_up = r_pitch @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(up_bow, expected_up, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
