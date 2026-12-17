"""TDD tests for generic KinRef C_GEO bundle pack & unpack round-trip across diverse rigs."""
from __future__ import annotations

import unittest

import numpy as np

from _fixtures import build_diverse_rig, make_dummy_skinned_mesh, make_synthetic_flowhmr_clip
from reachkit.kinematics import world_to_local_batch
from reachkit.kinref_bridge import pack_kinref_bundle, unpack_kinref_output
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.skeleton import resolve_humanoid_bones


class TestKinRefBridge(unittest.TestCase):
    def test_pack_and_unpack_roundtrip_qhat_and_geofk_on_apose_minus_y_rig(self) -> None:
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=40.0, naming="plain", include_fingers=True)
        clip = make_synthetic_flowhmr_clip(frames=24, fps=30.0)
        direct, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=0)
        verts, faces, weights = make_dummy_skinned_mesh(rest, parents)

        bundle = pack_kinref_bundle(direct, names, parents, rest, verts, faces, weights, fps=30.0, samples=200)
        self.assertLess(float(bundle["roundtrip_err_m"]), 1e-6)
        self.assertIn("LeftHand_End", bundle["names"].tolist())
        self.assertIn("RightHand_End", bundle["names"].tolist())
        # Body hierarchy excludes the 30 finger bones (22 body + 2 synthetic Hand_End = 24)
        self.assertEqual(len(bundle["names"]), 24)

        # 1. Test `q_hat` unpack path: feeding exact local rotations of normalized_global MUST recover direct world!
        b_glob = bundle["normalized_global"].astype(np.float64)
        b_parents = bundle["parents"].tolist()
        q_exact = world_to_local_batch(b_glob, b_parents)[:, :, :3, :3]
        unpacked_q = unpack_kinref_output({"q_hat": q_exact}, bundle, direct, names, parents)
        err_q = float(np.abs(unpacked_q - direct).max())
        self.assertLess(err_q, 1e-4, msg=f"q_hat round-trip mismatch: {err_q:.6f}")

        # 2. Test `(geo_fk, geo_r)` unpack path (exact schema emitted by `integrations/kinref_modal.py`):
        # Construct canonical heading-removed `geo_fk` + per-frame `(dyaw, dx, dz)` deltas `geo_r`
        t_len, n_body = b_glob.shape[:2]
        geo_fk = np.zeros_like(b_glob)
        geo_r = np.zeros((t_len, 3), dtype=np.float64)
        fwd0 = b_glob[0, 0, :3, 2]
        yaw = float(np.arctan2(fwd0[0], fwd0[2]))
        xz = b_glob[0, 0, [0, 2], 3].copy()
        for f in range(t_len):
            fwd_f = b_glob[f, 0, :3, 2]
            yaw_f = float(np.arctan2(fwd_f[0], fwd_f[2]))
            xz_f = b_glob[f, 0, [0, 2], 3]
            dxz_w = xz_f - xz
            cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
            # Invert: dxz_w[0] = cy*dx + sy*dz; dxz_w[1] = -sy*dx + cy*dz
            dx_l = cy * dxz_w[0] - sy * dxz_w[1]
            dz_l = sy * dxz_w[0] + cy * dxz_w[1]
            dyaw = yaw_f - yaw
            geo_r[f] = [dyaw, dx_l, dz_l]
            xz = xz_f.copy()
            yaw = yaw_f
            cy2, sy2 = float(np.cos(yaw)), float(np.sin(yaw))
            ry = np.array(
                [[cy2, 0.0, sy2, xz[0]], [0.0, 1.0, 0.0, 0.0], [-sy2, 0.0, cy2, xz[1]], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            geo_fk[f] = np.linalg.inv(ry)[None] @ b_glob[f]

        unpacked_geo = unpack_kinref_output({"geo_fk": geo_fk, "geo_r": geo_r}, bundle, direct, names, parents)
        err_geo = float(np.abs(unpacked_geo - direct).max())
        self.assertLess(err_geo, 1e-4, msg=f"geo_fk/geo_r round-trip mismatch: {err_geo:.6f}")

        # Verify finger bones preserved relative local transforms faithfully!
        bidx = resolve_humanoid_bones(names)
        idx_l1 = bidx["LeftHandIndex1"]
        loc_direct = world_to_local_batch(direct, parents)[:, idx_l1]
        loc_unpacked = world_to_local_batch(unpacked_geo, parents)[:, idx_l1]
        self.assertLess(float(np.abs(loc_direct - loc_unpacked).max()), 1e-4)

    def test_pack_and_unpack_on_plus_x_chibi_rig(self) -> None:
        names, parents, rest = build_diverse_rig(scale=0.55, facing="+X", a_pose_deg=20.0, naming="mixamo", include_fingers=True)
        clip = make_synthetic_flowhmr_clip(frames=16, fps=30.0)
        direct, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=0)
        verts, faces, weights = make_dummy_skinned_mesh(rest, parents)
        bundle = pack_kinref_bundle(direct, names, parents, rest, verts, faces, weights, samples=160)
        b_glob = bundle["normalized_global"].astype(np.float64)
        q_exact = world_to_local_batch(b_glob, bundle["parents"].tolist())[:, :, :3, :3]
        unpacked = unpack_kinref_output({"q_hat": q_exact}, bundle, direct, names, parents)
        self.assertLess(float(np.abs(unpacked - direct).max()), 1e-4)

    def test_root_above_hips_preserves_full_hips_travel_and_spine_middle_intact(self) -> None:
        """`Root -> Hips` preserves 100% of Hips world travel, and `Spine_Middle` is never stripped as a finger."""
        names, parents, rest = build_diverse_rig(
            scale=0.95, facing="-Y", a_pose_deg=40.0, naming="plain", include_fingers=True, with_root=True
        )
        # Rename Spine1 -> Spine_Middle to ensure body bone substring never collides with finger filtering!
        names[names.index("Spine1")] = "Spine_Middle"
        bmap = {"Spine1": "Spine_Middle"}
        clip = make_synthetic_flowhmr_clip(frames=24, fps=30.0)
        direct, _ = retarget_smplh_to_rig(clip, names, parents, rest, bone_map=bmap, smooth_window=0)
        verts, faces, weights = make_dummy_skinned_mesh(rest, parents)

        bundle = pack_kinref_bundle(direct, names, parents, rest, verts, faces, weights, samples=180, bone_map=bmap)
        b_names = bundle["names"].tolist()
        b_parents = bundle["parents"].tolist()
        self.assertEqual(b_parents.count(-1), 1, msg=f"KinRef skeleton must have exactly 1 root, got {b_parents}")
        self.assertEqual(b_names[0], "Hips")
        self.assertIn("Spine_Middle", b_names)

        b_glob = bundle["normalized_global"].astype(np.float64)
        q_exact = world_to_local_batch(b_glob, b_parents)[:, :, :3, :3]
        unpacked = unpack_kinref_output({"q_hat": q_exact}, bundle, direct, names, parents)
        self.assertLess(float(np.abs(unpacked - direct).max()), 1e-4)
        i_hips = names.index("Hips")
        travel_dir = float(np.linalg.norm(direct[-1, i_hips, :2, 3] - direct[0, i_hips, :2, 3]))
        travel_unp = float(np.linalg.norm(unpacked[-1, i_hips, :2, 3] - unpacked[0, i_hips, :2, 3]))
        self.assertGreater(travel_dir, 0.9)
        self.assertAlmostEqual(travel_unp, travel_dir, places=4)


if __name__ == "__main__":
    unittest.main()
