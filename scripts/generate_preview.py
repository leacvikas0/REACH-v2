"""CLI wrapper to render the optional Pillow stick-figure preview sheet for a REACH demo folder."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from reachkit.preview import render_demo_preview


def main() -> int:
    ap = argparse.ArgumentParser(description="Render stick-figure preview from REACH demo outputs")
    ap.add_argument("--demo-dir", type=Path, required=True)
    args = ap.parse_args()
    print(render_demo_preview(args.demo_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
