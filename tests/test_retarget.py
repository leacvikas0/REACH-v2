"""TDD tests for universal bone resolution and SMPL-H -> diverse humanoid rig retargeting."""
from __future__ import annotations

import math
import unittest

import numpy as np

from _fixtures import build_diverse_rig, make_synthetic_flowhmr_clip
from reachkit.contacts import solve_ground_locomotion, solve_world_climb_contacts
from reachkit.kinematics import check_smoothness
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.skeleton import (
    SMPLH_CANONICAL_NAMES,
    canonical_smplh_rest_joints,
    detect_rest_basis,
    resolve_humanoid_bones,
)
from reachkit.synthetic import build_chibi_humanoid_rig


class TestSkeletonResolution(unittest.TestCase):
    def test_resolve_all_naming_conventions_52_joints(self) -> None:
        for naming in ("mixamo", "plain", "vrm", "ue5"):
            names, _, _ = build_diverse_rig(naming=naming, include_fingers=True)
            bidx = resolve_humanoid_bones(names)
            self.assertEqual(
                len(bidx), 52,
                msg=f"Convention {naming!r} missed roles: {set(SMPLH_CANONICAL_NAMES) - set(bidx)}",
            )
            self.assertNotEqual(bidx["LeftArm"], bidx["RightArm"])
            self.assertNotEqual(bidx["LeftUpLeg"], bidx["RightUpLeg"])
            self.assertNotEqual(bidx["LeftHandPinky1"], bidx["RightHandPinky1"])

    def test_resolve_mixamo_no_colon_blender_dot_lr_and_rigify(self) -> None:
        """Mixamo without colon, Blender Spine.001/.L/.R, and Rigify DEF- names all resolve cleanly."""
        mix_no_colon = [f"mixamorig{n}" for n in SMPLH_CANONICAL_NAMES[:22]]
        self.assertEqual(len(resolve_humanoid_bones(mix_no_colon)), 22)

        mix_num_us = [f"mixamorig1_{n}" for n in SMPLH_CANONICAL_NAMES[:22]]
        self.assertEqual(len(resolve_humanoid_bones(mix_num_us)), 22)

        blender_names = [
            "Hips", "Spine", "Spine.001", "Spine.002", "Neck", "Head",
            "Shoulder.L", "UpperArm.L", "ForeArm.L", "Hand.L",
            "Shoulder.R", "UpperArm.R", "ForeArm.R", "Hand.R",
            "Thigh.L", "Shin.L", "Foot.L", "Toe.L",
            "Thigh.R", "Shin.R", "Foot.R", "Toe.R",
            "Thumb.01.L", "Index.01.L", "Pinky.01.R",
        ]
        b_bl = resolve_humanoid_bones(blender_names)
        self.assertEqual(len(set([b_bl["Spine"], b_bl["Spine1"], b_bl["Spine2"]])), 3)
        self.assertEqual(b_bl["LeftArm"], blender_names.index("UpperArm.L"))
        self.assertEqual(b_bl["RightHandPinky1"], blender_names.index("Pinky.01.R"))

        rigify_names = [
            "DEF-spine", "DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-spine.004", "DEF-spine.006",
            "DEF-shoulder.L", "DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L",
            "DEF-shoulder.R", "DEF-upper_arm.R", "DEF-forearm.R", "DEF-hand.R",
            "DEF-thigh.L", "DEF-shin.L", "DEF-foot.L", "DEF-toe.L",
            "DEF-thigh.R", "DEF-shin.R", "DEF-foot.R", "DEF-toe.R",
            "DEF-f_index.01.L", "DEF-f_pinky.03.R",
        ]
        b_rg = resolve_humanoid_bones(rigify_names)
        self.assertEqual(b_rg["Hips"], 0)
        self.assertEqual(b_rg["Spine2"], 3)
        self.assertEqual(b_rg["Head"], 5)
        self.assertEqual(b_rg["LeftHandIndex1"], rigify_names.index("DEF-f_index.01.L"))
        self.assertEqual(b_rg["RightHandPinky3"], rigify_names.index("DEF-f_pinky.03.R"))

        # Full Rigify armature containing ORG-/MCH- BEFORE DEF- MUST resolve to DEF-, never ORG-/MCH-!
        full_rigify = ["ORG-spine", "ORG-upper_arm.L", "MCH-spine.001"] + rigify_names
        b_full = resolve_humanoid_bones(full_rigify)
        self.assertEqual(full_rigify[b_full["Hips"]], "DEF-spine")
        self.assertEqual(full_rigify[b_full["LeftArm"]], "DEF-upper_arm.L")

        # VRM 1.0 / Unity Humanoid camelCase finger names resolve cleanly too
        vrm1_fingers = ["leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal", "rightLittleProximal", "rightThumbDistal"]
        b_v1 = resolve_humanoid_bones(vrm1_fingers)
        self.assertEqual(b_v1["LeftHandIndex1"], 0)
        self.assertEqual(b_v1["LeftHandIndex2"], 1)
        self.assertEqual(b_v1["LeftHandIndex3"], 2)
        self.assertEqual(b_v1["RightHandPinky1"], 3)
        self.assertEqual(b_v1["RightHandThumb3"], 4)

    def test_custom_bone_map_override(self) -> None:
        names = ["root_cog", "torso_a", "thigh_left_custom", "thigh_right_custom", "head_ball"]
        bidx = resolve_humanoid_bones(
            names,
            bone_map={
                "Hips": "root_cog",
                "Spine": "torso_a",
                "LeftUpLeg": "thigh_left_custom",
                "RightUpLeg": "thigh_right_custom",
                "Head": "head_ball",
            },
        )
        self.assertEqual(bidx["Hips"], 0)
        self.assertEqual(bidx["Spine2"], 1)
        self.assertEqual(bidx["LeftUpLeg"], 2)
        self.assertEqual(bidx["RightUpLeg"], 3)
        self.assertEqual(bidx["Head"], 4)


class TestUniversalRetarget(unittest.TestCase):
    def test_a_pose_minus_y_rig_matches_smplh_t_pose_without_droop(self) -> None:
        """A 45-deg A-pose -Y-facing rig driven by zero SMPL-H pose MUST match SMPL-H's T-pose shafts to <0.1 deg."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=45.0, naming="plain")
        bidx = resolve_humanoid_bones(names)
        fwd, left, up = detect_rest_basis(rest, bidx)
        np.testing.assert_allclose(fwd, [0.0, -1.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(left, [1.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-5)

        # Confirm rest upper arm really IS drooped ~45 deg down before retargeting
        u_rest_l = rest[bidx["LeftForeArm"], :3, 3] - rest[bidx["LeftArm"], :3, 3]
        u_rest_l /= np.linalg.norm(u_rest_l)
        self.assertLess(u_rest_l[2], -0.60)

        # Expected SMPL-H T-pose arm directions mapped into target world
        c_smpl_to_tgt = np.column_stack([left, up, fwd])
        j_rig = canonical_smplh_rest_joints() @ c_smpl_to_tgt.T
        exp_l = j_rig[18] - j_rig[16]
        exp_l /= np.linalg.norm(exp_l)
        exp_r = j_rig[19] - j_rig[17]
        exp_r /= np.linalg.norm(exp_r)

        zero_clip = {
            "poses": np.zeros((10, 52, 3), dtype=np.float32),
            "trans": np.zeros((10, 3), dtype=np.float32),
            "mocap_framerate": np.float32(30.0),
        }
        world, payload = retarget_smplh_to_rig(zero_clip, names, parents, rest, smooth_window=0)
        u_out_l = world[5, bidx["LeftForeArm"], :3, 3] - world[5, bidx["LeftArm"], :3, 3]
        u_out_l /= np.linalg.norm(u_out_l)
        u_out_r = world[5, bidx["RightForeArm"], :3, 3] - world[5, bidx["RightArm"], :3, 3]
        u_out_r /= np.linalg.norm(u_out_r)

        err_l = math.degrees(math.acos(float(np.clip(np.dot(u_out_l, exp_l), -1.0, 1.0))))
        err_r = math.degrees(math.acos(float(np.clip(np.dot(u_out_r, exp_r), -1.0, 1.0))))
        self.assertLess(err_l, 0.1, msg=f"Left A-pose arm failed to calibrate to SMPL-H T-pose: err={err_l:.3f} deg")
        self.assertLess(err_r, 0.1, msg=f"Right A-pose arm failed to calibrate to SMPL-H T-pose: err={err_r:.3f} deg")
        self.assertEqual(payload["report"]["mapped_body_joints"], 22)
        self.assertEqual(payload["report"]["mapped_finger_joints"], 30)

    def test_diverse_characters_scaling_grounding_and_resampling(self) -> None:
        clip = make_synthetic_flowhmr_clip(frames=48, fps=30.0)
        configs = [
            ("adult_180_tpose_vrm", dict(scale=1.05, facing="-Y", a_pose_deg=0.0, naming="vrm", include_fingers=True, with_root=False)),
            ("teen_165_apose_plain", dict(scale=0.92, facing="-Y", a_pose_deg=40.0, naming="plain", include_fingers=True, with_root=True)),
            ("chibi_115_plus_x", dict(scale=0.52, facing="+X", a_pose_deg=25.0, naming="mixamo", include_fingers=True, with_root=False)),
            ("body_only_22_ue5", dict(scale=1.00, facing="-Y", a_pose_deg=35.0, naming="ue5", include_fingers=False, with_root=False)),
        ]
        travels = {}
        for tag, kw in configs:
            names, parents, rest = build_diverse_rig(**kw)
            world, payload = retarget_smplh_to_rig(clip, names, parents, rest, target_fps=24.0, floor_z=0.0)
            rep = payload["report"]
            self.assertTrue(np.isfinite(world).all(), msg=tag)
            self.assertEqual(rep["out_fps"], 24.0)
            self.assertGreaterEqual(len(world), 37)
            self.assertLessEqual(len(world), 40)

            bidx = resolve_humanoid_bones(names)
            i_hips = bidx["Hips"]
            travel = float(np.linalg.norm(world[-1, i_hips, :2, 3] - world[0, i_hips, :2, 3]))
            travels[tag] = travel
            expected = 1.2 * kw["scale"]
            self.assertAlmostEqual(travel, expected, delta=0.18 * expected, msg=f"{tag}: travel={travel:.3f} vs {expected:.3f}")

            ankle_sole = float(0.5 * (rest[bidx["LeftFoot"], 2, 3] + rest[bidx["RightFoot"], 2, 3]))
            min_sole_z = np.minimum(world[:, bidx["LeftFoot"], 2, 3], world[:, bidx["RightFoot"], 2, 3]) - ankle_sole
            self.assertGreater(float(min_sole_z.min()), -0.025, msg=f"{tag}: foot buried at {min_sole_z.min():.4f}")
            self.assertGreater(float(min_sole_z.max()), 0.05 * kw["scale"], msg=f"{tag}: jump lift lost")

            sm = check_smoothness(world, names)
            self.assertLess(sm["max_limb_jump_deg"], 35.0, msg=f"{tag}: smoothness={sm}")

        self.assertLess(travels["chibi_115_plus_x"], travels["adult_180_tpose_vrm"] * 0.60)

    def test_retarget_with_cropped_hands_and_non_mixamo_contacts(self) -> None:
        """Cropped hands attach cleanly and contact solvers run on VRM bone names (zero mixamorig: prefix)."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="vrm", include_fingers=True)
        clip = make_synthetic_flowhmr_clip(frames=60, fps=30.0)
        cropped = {
            "angles_L": np.full((60, 5, 4), 0.7, dtype=np.float32),
            "angles_R": np.full((60, 5, 4), 0.5, dtype=np.float32),
            "conf_L": np.ones(60, dtype=np.float32),
            "conf_R": np.ones(60, dtype=np.float32),
            "fps": np.float32(30.0),
        }
        world, payload = retarget_smplh_to_rig(clip, names, parents, rest, target_fps=24.0, cropped_hands=cropped)
        self.assertIsNotNone(payload["hand_L"])
        self.assertEqual(payload["hand_L"].shape, (len(world), 5, 4))

        solved_w, info_w = solve_ground_locomotion(world, names, parents, rest, mode="walk", fps=24.0)
        self.assertTrue(np.isfinite(solved_w).all())
        self.assertIn("root_travel_xy_m", info_w)

        solved_c, info_c = solve_world_climb_contacts(world, names, parents, rest, climb_type="ladder", fps=24.0)
        self.assertTrue(np.isfinite(solved_c).all())
        self.assertEqual(info_c["double_airborne_frames"], 0)
        self.assertGreater(info_c["hips_vertical_rise_m"], 0.50)

    def test_chibi_synthetic_rig_retarget(self) -> None:
        names, parents, rest = build_chibi_humanoid_rig()
        clip = make_synthetic_flowhmr_clip(frames=30, fps=30.0)
        world, payload = retarget_smplh_to_rig(clip, names, parents, rest, keep_global_xy=False)
        self.assertEqual(world.shape, (30, len(names), 4, 4))
        self.assertEqual(payload["report"]["detected_rest_fwd"], [1.0, 0.0, 0.0])
        self.assertFalse(payload["report"]["keep_global_xy"])

    def test_y_up_rig_preserves_forward_travel_and_vertical_grounding(self) -> None:
        """A +Y-up target rig preserves forward +Z travel and grounds vertical Y cleanly (no Z-up corruption)."""
        names, parents, rest_z = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=0.0, naming="plain")
        # Rotate Z-up (-Y facing) rig +90 deg around X -> +Y-up, +Z-forward!
        rx90 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        # Check: rx90 @ [0,0,1] = [0,1,0] (+Y up); rx90 @ [0,-1,0] = [0,0,1] (+Z fwd); rx90 @ [1,0,0] = [1,0,0] (+X left)
        rest_y = rx90[None] @ rest_z
        clip = make_synthetic_flowhmr_clip(frames=30, fps=30.0)
        world, payload = retarget_smplh_to_rig(clip, names, parents, rest_y, smooth_window=0)
        self.assertEqual(payload["report"]["detected_rest_up"], [0.0, 1.0, 0.0])
        bidx = resolve_humanoid_bones(names)
        delta = world[-1, bidx["Hips"], :3, 3] - world[0, bidx["Hips"], :3, 3]
        # 1.2 m forward SMPL-H travel must map to +Z in +Y-up space, with Y remaining upright!
        self.assertAlmostEqual(float(delta[2]), 1.2, delta=0.15)
        self.assertLess(abs(float(delta[0])), 0.10)
        self.assertGreater(float(world[:, bidx["Head"], 1, 3].mean()), 1.2)

    def test_monotonic_vertical_climb_preserved_under_default_flat_ground_mode(self) -> None:
        """Default ground_mode='flat' preserves >=85% of a 1.50m monotonic vertical climb (never flattens it)."""
        names, parents, rest = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=35.0, naming="plain")
        clip = make_synthetic_flowhmr_clip(frames=40, fps=30.0)
        clip["trans"] = np.zeros((40, 3), dtype=np.float32)
        clip["trans"][:, 1] = np.linspace(0.92, 2.42, 40, dtype=np.float32)  # +1.50 m vertical climb!

        world_flat, _ = retarget_smplh_to_rig(clip, names, parents, rest, ground_mode="flat")
        bidx = resolve_humanoid_bones(names)
        rise_flat = float(world_flat[-1, bidx["Hips"], 2, 3] - world_flat[0, bidx["Hips"], 2, 3])
        self.assertGreater(rise_flat, 1.30, msg=f"Vertical climb flattened under flat ground_mode: {rise_flat:.3f} m")

        world_none, _ = retarget_smplh_to_rig(clip, names, parents, rest, ground_mode="none")
        rise_none = float(world_none[-1, bidx["Hips"], 2, 3] - world_none[0, bidx["Hips"], 2, 3])
        self.assertGreater(rise_none, 1.35)

    def test_pelvis_origin_and_floating_bind_poses_ground_cleanly(self) -> None:
        """Rigs whose rest feet sit at Z=-0.85m (pelvis-at-origin) or Z=+1.0m (floating) still ground near Z=0."""
        names, parents, rest = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=30.0, naming="plain")
        clip = make_synthetic_flowhmr_clip(frames=24, fps=30.0)
        bidx = resolve_humanoid_bones(names)
        for z_off in (-0.95, +1.00):
            r_shift = rest.copy()
            r_shift[:, 2, 3] += z_off
            world, _ = retarget_smplh_to_rig(clip, names, parents, r_shift, floor_z=0.0)
            min_foot_z = float(min(world[:, bidx["LeftFoot"], 2, 3].min(), world[:, bidx["RightFoot"], 2, 3].min()))
            self.assertGreater(min_foot_z, 0.01, msg=f"z_off={z_off}: foot buried at {min_foot_z:.3f}")
            self.assertLess(min_foot_z, 0.25, msg=f"z_off={z_off}: foot hovering at {min_foot_z:.3f}")


if __name__ == "__main__":
    unittest.main()
