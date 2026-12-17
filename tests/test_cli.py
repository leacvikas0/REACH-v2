"""End-to-end CLI and script tests for `reach demo`, `reach intent`, `reach contact`, and `scripts/demo.py`."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _fixtures import build_diverse_rig, make_dummy_skinned_mesh, make_synthetic_flowhmr_clip
from reachkit.cli import main as cli_main
from reachkit.kinematics import world_to_local_batch

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def test_demo_and_subcommands_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo_out = root / "demo"
            rc = cli_main(["demo", "--output", str(demo_out)])
            self.assertEqual(rc, 0)

            summary = json.loads((demo_out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["hand_chirality_check"]["thumb_Y_is_even"])
            self.assertTrue(summary["hand_chirality_check"]["index_Z_is_odd"])
            self.assertEqual(summary["ladder_climb"]["double_airborne_frames"], 0)
            self.assertGreaterEqual(summary["ground_locomotion"]["measured_stance_intervals"], 6)
            self.assertIsNotNone(summary["ground_locomotion"]["max_locked_foot_skate_mm"])
            self.assertLess(summary["ground_locomotion"]["max_locked_foot_skate_mm"], 12.0)

            # Verify every demo NPZ stores fps
            for npz_name in ("intent_dance_solved.npz", "walk_zero_skate.npz", "ladder_climb_solved.npz"):
                with np.load(demo_out / npz_name) as d:
                    self.assertIn("fps", d)
                    self.assertAlmostEqual(float(d["fps"]), 24.0, places=3)

            # Re-run `reach intent` with --rig and explicit --fps 30
            intent_out = root / "intent_run"
            rc_int = cli_main([
                "intent",
                "--input", str(demo_out / "intent_dance_solved.npz"),
                "--intent", str(REPO_ROOT / "examples" / "synthetic" / "intent_dance.json"),
                "--rig", str(demo_out / "rig.json"),
                "--fps", "30",
                "--output", str(intent_out),
            ])
            self.assertEqual(rc_int, 0)
            with np.load(intent_out / "solved_intent.npz") as d_int:
                self.assertAlmostEqual(float(d_int["fps"]), 30.0, places=3)

            # Re-run `reach contact` CLI with explicit --fps 30
            contact_out = root / "contact_run"
            rc2 = cli_main([
                "contact",
                "--input", str(demo_out / "walk_zero_skate.npz"),
                "--mode", "walk",
                "--fps", "30",
                "--output", str(contact_out),
            ])
            self.assertEqual(rc2, 0)
            cjson = json.loads((contact_out / "world_contacts.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(cjson["fps"]), 30.0, places=3)
            with np.load(contact_out / "solved_walk.npz") as d_wk:
                self.assertAlmostEqual(float(d_wk["fps"]), 30.0, places=3)

            # Existing output dir without --overwrite returns clean rc=1 (no uncaught traceback)
            self.assertEqual(cli_main(["demo", "--output", str(demo_out)]), 1)
            # Missing input file returns clean rc=1
            self.assertEqual(
                cli_main(["contact", "--input", str(root / "missing.npz"), "--output", str(root / "bad")]),
                1,
            )

    def test_scripts_demo_entrypoint_generates_preview(self) -> None:
        """Running `python scripts/demo.py` from repo root works cleanly and creates preview PNG if Pillow is present."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "script_demo"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "demo.py"), "--output", str(out_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out_dir / "summary.json").is_file())
            try:
                import PIL  # noqa: F401
                has_pil = True
            except ImportError:
                has_pil = False
            if has_pil:
                self.assertTrue((out_dir / "synthetic_demo_preview.png").is_file())

    def test_retarget_and_kinref_cli_end_to_end(self) -> None:
        """Exercise `reach retarget`, `reach kinref-pack`, and `reach kinref-unpack` via CLI."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=40.0, naming="plain")
            verts, faces, weights = make_dummy_skinned_mesh(rest, parents)

            rig_npz = root / "char_rest.npz"
            np.savez_compressed(
                rig_npz,
                names=np.array(names),
                parents=np.array(parents, dtype=np.int32),
                rest=rest.astype(np.float32),
                verts=verts.astype(np.float32),
                faces=faces.astype(np.int32),
                weights=weights.astype(np.float32),
            )
            flow_npz = root / "flowhmr_latest.npz"
            np.savez_compressed(flow_npz, **make_synthetic_flowhmr_clip(frames=24, fps=30.0))

            ret_npz = root / "char_retargeted.npz"
            rc = cli_main([
                "retarget",
                "--flowhmr", str(flow_npz),
                "--rig-npz", str(rig_npz),
                "--fps", "24",
                "--ground-mode", "flat",
                "--output", str(ret_npz),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(ret_npz.is_file())
            self.assertTrue((root / "char_retargeted_report.json").is_file())
            # Overwrite guard triggers rc=1 without --overwrite
            self.assertEqual(cli_main(["retarget", "--flowhmr", str(flow_npz), "--rig-npz", str(rig_npz), "--output", str(ret_npz)]), 1)

            bundle_npz = root / "char_bundle.npz"
            rc_p = cli_main([
                "kinref-pack",
                "--input", str(ret_npz),
                "--mesh-npz", str(rig_npz),
                "--samples", "160",
                "--output", str(bundle_npz),
            ])
            self.assertEqual(rc_p, 0)
            self.assertTrue(bundle_npz.is_file())

            with np.load(bundle_npz) as bd:
                b_glob = bd["normalized_global"].astype(np.float64)
                b_par = bd["parents"].tolist()
            q_exact = world_to_local_batch(b_glob, b_par)[:, :, :3, :3]
            kr_npz = root / "kinref_geo.npz"
            np.savez_compressed(kr_npz, q_hat=q_exact.astype(np.float32), fps=np.float32(24.0))

            unpacked_npz = root / "char_refined.npz"
            rc_u = cli_main([
                "kinref-unpack",
                "--kinref", str(kr_npz),
                "--bundle", str(bundle_npz),
                "--direct", str(ret_npz),
                "--output", str(unpacked_npz),
            ])
            self.assertEqual(rc_u, 0)
            with np.load(ret_npz) as d_dir, np.load(unpacked_npz) as d_ref:
                self.assertEqual(d_dir["world"].shape, d_ref["world"].shape)
                self.assertLess(float(np.abs(d_dir["world"] - d_ref["world"]).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
