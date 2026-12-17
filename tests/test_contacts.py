"""Unit tests for kinematics, 2-bone IK, zero-skate walk dead-reckoning, and climb contacts."""
from __future__ import annotations

import unittest
import numpy as np

from reachkit.contacts import solve_ground_locomotion, solve_world_climb_contacts
from reachkit.kinematics import (
    check_smoothness,
    local_to_world_batch,
    local_to_world_frame,
    resample_world_slerp,
    solve_two_bone_ik_frame,
    topological_order,
    world_to_local_batch,
)
from reachkit.synthetic import (
    build_chibi_humanoid_rig,
    make_synthetic_climb,
    make_synthetic_treadmill_walk,
)


class TestWorldContacts(unittest.TestCase):
    def setUp(self) -> None:
        self.names, self.parents, self.rest = build_chibi_humanoid_rig()

    def test_non_topological_bone_order_fk_roundtrip_and_cycle_guard(self) -> None:
        """FK works identically when children precede parents, and cycles raise ValueError."""
        world = make_synthetic_treadmill_walk(self.names, self.parents, self.rest, frames=10, fps=24.0)
        n = len(self.names)
        perm = np.arange(n - 1, -1, -1)
        inv_perm = np.argsort(perm)
        shuf_parents = [-1 if self.parents[old] < 0 else int(inv_perm[self.parents[old]]) for old in perm]
        shuf_world = world[:, perm]

        shuf_loc = world_to_local_batch(shuf_world, shuf_parents)
        rebuilt_batch = local_to_world_batch(shuf_loc, shuf_parents)
        rebuilt_frame = local_to_world_frame(shuf_loc[5], shuf_parents)
        self.assertLess(float(np.abs(rebuilt_batch - shuf_world).max()), 1e-10)
        self.assertLess(float(np.abs(rebuilt_frame - shuf_world[5]).max()), 1e-10)

        with self.assertRaises(ValueError):
            topological_order([1, 0])

    def test_two_bone_ik_exact_reach_and_smooth_partial_weight(self) -> None:
        loc0 = world_to_local_batch(self.rest[None], self.parents)[0]
        i_a = self.names.index("mixamorig:RightArm")
        i_fa = self.names.index("mixamorig:RightForeArm")
        i_h = self.names.index("mixamorig:RightHand")
        p_a = self.rest[i_a, :3, 3]
        l1 = float(np.linalg.norm(self.rest[i_fa, :3, 3] - p_a))
        l2 = float(np.linalg.norm(self.rest[i_h, :3, 3] - self.rest[i_fa, :3, 3]))
        target = p_a + np.array([0.62 * (l1 + l2), -0.10, 0.08], dtype=np.float64)

        loc = loc0.copy()
        err = solve_two_bone_ik_frame(loc, self.parents, i_a, i_fa, i_h, target_eff_w=target, weight=1.0)
        wf = local_to_world_frame(loc, self.parents)
        self.assertLess(err, 1e-4)
        self.assertAlmostEqual(float(np.linalg.norm(wf[i_fa, :3, 3] - wf[i_a, :3, 3])), l1, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(wf[i_h, :3, 3] - wf[i_fa, :3, 3])), l2, places=5)

        prev_elbow = None
        for w in np.linspace(0.0, 1.0, 11):
            lc = loc0.copy()
            solve_two_bone_ik_frame(lc, self.parents, i_a, i_fa, i_h, target_eff_w=target, weight=float(w))
            elbow = local_to_world_frame(lc, self.parents)[i_fa, :3, 3]
            if prev_elbow is not None:
                self.assertLess(float(np.linalg.norm(elbow - prev_elbow)), 0.04)
            prev_elbow = elbow

    def test_ground_locomotion_honest_skate_metric_on_treadmill_walk(self) -> None:
        """Walk solver measures real stance intervals (never fake 0.0 from empty list) and stays under 12 mm."""
        world = make_synthetic_treadmill_walk(self.names, self.parents, self.rest, frames=120, fps=24.0)
        solved, info = solve_ground_locomotion(world, self.names, self.parents, self.rest, mode="walk", floor_z=0.0, fps=24.0)
        self.assertEqual(info["fps"], 24.0)
        self.assertGreater(info["root_travel_xy_m"], 0.8)
        self.assertGreaterEqual(info["measured_stance_intervals"], 6)
        self.assertIsNotNone(info["max_locked_foot_skate_mm"])
        self.assertLess(info["max_locked_foot_skate_mm"], 12.0)
        smooth = check_smoothness(solved, self.names)
        self.assertGreater(smooth["unique_frame_ratio"], 0.95)

    def test_ladder_climb_contact_pinning(self) -> None:
        world = make_synthetic_climb(self.names, self.parents, self.rest, frames=144, climb_type="ladder")
        solved, info = solve_world_climb_contacts(world, self.names, self.parents, self.rest, climb_type="ladder", min_climb_rise_m=0.75)
        self.assertGreaterEqual(info["hips_vertical_rise_m"], 0.70)
        self.assertLess(info["mean_active_contact_err_m"], 0.015)
        self.assertEqual(info["double_airborne_frames"], 0)
        self.assertGreaterEqual(len(info["props"]["rungs"]), 6)
        self.assertEqual(solved.shape, world.shape)

    def test_rock_climb_contact_pinning_honors_rise_and_forward_knees(self) -> None:
        world = make_synthetic_climb(self.names, self.parents, self.rest, frames=144, climb_type="rock")
        solved, info = solve_world_climb_contacts(
            world, self.names, self.parents, self.rest, climb_type="rock", min_climb_rise_m=0.90, fps=30.0
        )
        self.assertEqual(info["fps"], 30.0)
        self.assertGreaterEqual(info["hips_vertical_rise_m"], 0.85)
        self.assertLess(info["mean_active_contact_err_m"], 0.020)
        self.assertEqual(info["double_airborne_frames"], 0)
        self.assertGreaterEqual(len(info["props"]["holds"]), 4)
        smooth = check_smoothness(solved, self.names)
        self.assertLess(smooth["max_limb_jump_deg"], 30.0)

        # Verify rock knees bend forward toward wall (-X since face_sign=-1), never backward behind hip-ankle line!
        face_sign = float(info["props"]["face_sign"])
        for u_nm, k_nm, f_nm in (
            ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot"),
            ("mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot"),
        ):
            iu, ik, ift = self.names.index(u_nm), self.names.index(k_nm), self.names.index(f_nm)
            mid_x = 0.5 * (solved[:, iu, 0, 3] + solved[:, ift, 0, 3])
            knee_fwd = (solved[:, ik, 0, 3] - mid_x) * face_sign
            self.assertGreater(float(knee_fwd.min()), -0.015, msg=f"{k_nm} bent backward: {knee_fwd.min():.4f} m")

    def test_adult_175m_rig_scales_climb_geometry_cleanly(self) -> None:
        """Scaling rig 1.52x to a 1.75m adult preserves low contact error and smooth limbs on ladder & rock."""
        rest_adult = self.rest.copy()
        rest_adult[:, :3, 3] *= 1.52
        for ctype in ("ladder", "rock"):
            w_adult = make_synthetic_climb(self.names, self.parents, rest_adult, frames=144, climb_type=ctype)
            solved, info = solve_world_climb_contacts(
                w_adult, self.names, self.parents, rest_adult, climb_type=ctype, min_climb_rise_m=1.05
            )
            self.assertEqual(info["double_airborne_frames"], 0, msg=ctype)
            self.assertLess(info["mean_active_contact_err_m"], 0.025, msg=ctype)
            self.assertLess(info["max_active_contact_err_m"], 0.060, msg=ctype)
            smooth = check_smoothness(solved, self.names)
            self.assertLess(smooth["max_limb_jump_deg"], 30.0, msg=f"adult {ctype} jump={smooth['max_limb_jump_deg']}")

    def test_short_climbs_disjoint_holds_and_zero_double_airborne(self) -> None:
        """Ultra-short and short climbs (T=8..48) keep strictly disjoint holds and 0 double-airborne frames."""
        for ctype in ("ladder", "rock"):
            for frames in (8, 12, 24, 36, 48):
                world = make_synthetic_climb(self.names, self.parents, self.rest, frames=frames, climb_type=ctype)
                solved, info = solve_world_climb_contacts(
                    world, self.names, self.parents, self.rest, climb_type=ctype, min_climb_rise_m=0.55
                )
                self.assertEqual(solved.shape, world.shape)
                self.assertEqual(info["double_airborne_frames"], 0, msg=f"{ctype} T={frames}")
                for lname, recs in info["contacts"].items():
                    for k in range(len(recs) - 1):
                        self.assertLess(recs[k]["f1"], recs[k + 1]["f0"], msg=f"{ctype} T={frames} {lname} overlap")

    def test_ground_locomotion_heel_strike_preserves_ankle_sole_clearance(self) -> None:
        """Dorsiflexed toes on heel strike must never sink the boot heel below floor_z."""
        from scipy.spatial.transform import Rotation

        world = make_synthetic_treadmill_walk(self.names, self.parents, self.rest, frames=96, fps=24.0)
        loc = world_to_local_batch(world, self.parents)
        i_lf, i_rf = self.names.index("mixamorig:LeftFoot"), self.names.index("mixamorig:RightFoot")
        r_dorsi = Rotation.from_rotvec(np.array([0.0, -0.60, 0.0])).as_matrix()  # Pitch toes upward +0.6 rad
        for i_f in (i_lf, i_rf):
            loc[:, i_f, :3, :3] = r_dorsi[None] @ loc[:, i_f, :3, :3]
        world_hs = local_to_world_batch(loc, self.parents)

        solved, _ = solve_ground_locomotion(world_hs, self.names, self.parents, self.rest, mode="walk", floor_z=0.0)
        ankle_sole = 0.5 * float(self.rest[i_lf, 2, 3] + self.rest[i_rf, 2, 3])
        min_ankle_z = float(min(solved[:, i_lf, 2, 3].min(), solved[:, i_rf, 2, 3].min()))
        self.assertGreaterEqual(min_ankle_z, ankle_sole - 0.005)

    def test_normal_3s_t72_ladder_climb_zero_knee_flip(self) -> None:
        """Normal 3-second (T=72) ladder climb avoids collinear knee-pole flips (< 30 deg max jump)."""
        world = make_synthetic_climb(self.names, self.parents, self.rest, frames=72, climb_type="ladder")
        solved, info = solve_world_climb_contacts(
            world, self.names, self.parents, self.rest, climb_type="ladder", min_climb_rise_m=0.75
        )
        self.assertEqual(info["double_airborne_frames"], 0)
        self.assertLess(info["mean_active_contact_err_m"], 0.015)
        smooth = check_smoothness(solved, self.names)
        self.assertLess(smooth["max_limb_jump_deg"], 30.0)

    def test_continuous_slerp_resampling_preserves_duration(self) -> None:
        w30 = make_synthetic_treadmill_walk(self.names, self.parents, self.rest, frames=61, fps=30.0)
        w24 = resample_world_slerp(w30, self.parents, src_fps=30.0, dst_fps=24.0)
        self.assertEqual(len(w24), 49)
        self.assertAlmostEqual(float(np.linalg.norm(w24[0, 0, :3, 3] - w30[0, 0, :3, 3])), 0.0, places=5)
        with self.assertRaises(ValueError):
            resample_world_slerp(w30, self.parents, src_fps=0.0, dst_fps=24.0)

    def test_empty_clip_and_preserve_yaw_and_vrm_adult_and_pelvis_origin_climbs(self) -> None:
        """Guards empty input, honors preserve_yaw on -Y walks, and keeps 1.85m VRM & pelvis-origin ladder climbs tight."""
        from _fixtures import build_diverse_rig, make_synthetic_flowhmr_clip
        from reachkit.retarget import retarget_smplh_to_rig

        with self.assertRaises(ValueError):
            solve_ground_locomotion(np.zeros((0, len(self.names), 4, 4)), self.names, self.parents, self.rest)

        # Preserve -Y facing yaw on a -Y-facing VRM walk
        names_v, parents_v, rest_v = build_diverse_rig(scale=1.05, facing="-Y", a_pose_deg=35.0, naming="vrm")
        clip = make_synthetic_flowhmr_clip(frames=48, fps=24.0)
        w_dir, _ = retarget_smplh_to_rig(clip, names_v, parents_v, rest_v)
        solved_keep, _ = solve_ground_locomotion(w_dir, names_v, parents_v, rest_v, mode="walk", preserve_yaw=True, fps=24.0)
        i_hips_v = names_v.index("J_Bip_C_Hips")
        d_xy = solved_keep[-1, i_hips_v, :2, 3] - solved_keep[0, i_hips_v, :2, 3]
        self.assertGreater(abs(float(d_xy[1])), abs(float(d_xy[0])), msg=f"preserve_yaw failed: d_xy={d_xy}")

        # Tall 1.05x VRM adult ladder climb (`leg_len ~ 0.82 m`) stays tightly pinned (< 8 cm max err)
        solved_lad, info_lad = solve_world_climb_contacts(
            w_dir, names_v, parents_v, rest_v, climb_type="ladder", min_climb_rise_m=1.0, fps=24.0
        )
        self.assertEqual(info_lad["double_airborne_frames"], 0)
        self.assertLess(info_lad["mean_active_contact_err_m"], 0.030)
        self.assertLess(info_lad["max_active_contact_err_m"], 0.080)

        # Pelvis-at-origin bind pose (feet at Z=-0.85m) never produces negative ankle_sole_z!
        rest_pelv = rest_v.copy()
        rest_pelv[:, 2, 3] -= float(rest_v[i_hips_v, 2, 3])
        _, info_pelv = solve_world_climb_contacts(
            w_dir, names_v, parents_v, rest_pelv, climb_type="ladder", min_climb_rise_m=1.0, fps=24.0
        )
        self.assertEqual(info_pelv["double_airborne_frames"], 0)
        self.assertLess(info_pelv["mean_active_contact_err_m"], 0.035)
        self.assertLess(info_pelv["max_active_contact_err_m"], 0.090)


if __name__ == "__main__":
    unittest.main()
