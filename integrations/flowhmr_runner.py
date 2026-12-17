"""Parameterized local/sandbox CLI runner for upstream FlowHMR 52-joint SMPL-H video-to-mocap.

Upstream project:
  FlowHMR (https://github.com/flowhmr/flowhmr, arXiv:2610.03691)

Downscales both landscape and 9:16 portrait input videos cleanly so the long edge never exceeds
`--max-dim` (default 960 px, even dimensions for yuv420p) and invokes upstream FlowHMR:
  python run_v2m_demo_generation.py <video.mp4> --postprocess --vggt_interval 5

Bring your own local CUDA GPU or cloud sandbox (e.g. Modal L40S, ~$0.23-$0.29 per 6-8s clip).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def downscale_video(src: Path, dst: Path, max_dim: int = 960) -> Path:
    """Cap the longest video edge to `max_dim` (both landscape and portrait) with even dimensions."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale=w='if(gte(iw,ih),min({max_dim},iw),-2)'"
        f":h='if(gte(iw,ih),-2,min({max_dim},ih))'"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-an",
            str(dst),
        ],
        check=True,
    )
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare video and run upstream FlowHMR V2M capture")
    ap.add_argument("--video", type=Path, required=True, help="Source human video (.mp4)")
    ap.add_argument("--flowhmr-repo", type=Path, required=True, help="Local checkout of github.com/flowhmr/flowhmr")
    ap.add_argument("--python-bin", default="python", help="Python executable in FlowHMR CUDA environment")
    ap.add_argument("--max-dim", type=int, default=960, help="Cap longest edge in pixels (landscape or portrait)")
    ap.add_argument("--vggt-interval", type=int, default=5)
    ap.add_argument("--work-dir", type=Path, default=Path("runs/flowhmr_prep"))
    ap.add_argument("--dry-run", action="store_true", help="Prepare downscaled video and print command without executing")
    args = ap.parse_args()

    scaled = downscale_video(args.video, args.work_dir / f"{args.video.stem}_scaled.mp4", max_dim=args.max_dim)
    cmd = [
        args.python_bin,
        str(args.flowhmr_repo / "run_v2m_demo_generation.py"),
        str(scaled.resolve()),
        "--postprocess",
        "--vggt_interval",
        str(args.vggt_interval),
    ]
    print("FlowHMR command:", " ".join(cmd))
    if not args.dry_run:
        subprocess.run(cmd, cwd=str(args.flowhmr_repo), check=True)
        out_root = args.flowhmr_repo / "output"
        hits = sorted(
            out_root.rglob("flowhmr_latest.npz"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ) if out_root.is_dir() else []
        print(
            json.dumps(
                {
                    "ok": True,
                    "video": str(scaled.resolve()),
                    "flowhmr_npz": str(hits[0]) if hits else None,
                    "output_root": str(out_root),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
