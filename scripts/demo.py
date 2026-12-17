"""CPU-only synthetic demonstration for REACH.

Runs in ~2 seconds with NumPy + SciPy only (no Blender, GPU, model weights, or downloads):
  1. Builds a procedural 52-bone stylized chibi humanoid (`arm_length = 0.288 m`, 22 body + 30 fingers).
  2. Runs cross-proportion intent retargeting (face-cover + cheek L-frame beats).
  3. Runs zero-skate ground locomotion dead-reckoning on a synthetic treadmill walk.
  4. Runs 4-limb world-contact ladder climbing IK (0 double-airborne frames).
  5. Verifies bilateral hand chirality (`Y_RIG` thumb fold EVEN, `Z_RIG` curl ODD).
  6. Renders an auto-framed 2D stick-figure preview sheet when Pillow is installed.

Usage:
  python scripts/demo.py --output runs/demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from reachkit.cli import run_synthetic_demo


def main() -> int:
    ap = argparse.ArgumentParser(description="Run REACH CPU-only synthetic demonstration")
    ap.add_argument("--output", type=Path, default=Path("runs/demo"), help="New output folder")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-preview", action="store_true", help="Skip optional Pillow stick-figure preview PNG")
    args = ap.parse_args()

    try:
        summary = run_synthetic_demo(args.output, overwrite=args.overwrite, render_preview=not args.no_preview)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
