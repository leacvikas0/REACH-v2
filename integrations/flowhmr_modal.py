"""Parameterized Modal GPU runner for upstream FlowHMR 52-joint SMPL-H video mocap.

Upstream project:
  FlowHMR (https://github.com/flowhmr/flowhmr)
  Upstream access prerequisites (installed once onto your Modal volume):
    - FlowHMR checkout + Python env on `/work/FlowHMR`
    - Meta SAM 3D Body (requires HuggingFace access approval + Modal secret)
    - VGGT camera / depth frontend
    - SMPL-H body model weights (requires Max Planck Institute registration)
    - Entry script `/work/inputs/run_clip.sh <clip_name>` on the volume (or override via `--remote-cmd`)

Security & billing guardrails:
  - Zero hardcoded Modal profiles, paths, or tokens. Set `MODAL_PROFILE` (or pass `--profile`)
    and `REACH_FLOWHMR_VOLUME` (or pass `--volume`, default `flowhmr-data`).
  - Sandbox termination ALWAYS executes inside `finally:` so failed runs never leak GPU billing.

Usage:
  python integrations/flowhmr_modal.py \
    --video path/to/dance.mp4 \
    --output-dir runs/my_clip/flowhmr \
    --clip-name my_clip \
    --gpu L40S
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def sanitize_clip_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid clip name: {name!r}")
    return cleaned


def downscale_video(src: Path, dst: Path, max_dim: int = 720) -> Path:
    """Downscale long edge to <= `max_dim` (even dimensions, stripped audio, portrait+landscape safe)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Install ffmpeg or pass --skip-downscale to upload the raw MP4."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale='if(gt(iw,ih),min({max_dim},iw),-2)':'if(gt(iw,ih),-2,min({max_dim},ih))'"
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an",
            str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst


def _ssh_opts(key_path: Path, hosts_path: Path, port: int) -> list[str]:
    return [
        "-i", str(key_path),
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"UserKnownHostsFile={hosts_path}",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=30",
        "-p", str(port),
    ]


def _scp_opts(key_path: Path, hosts_path: Path, port: int) -> list[str]:
    opts = _ssh_opts(key_path, hosts_path, port)
    opts[opts.index("-p")] = "-P"
    return opts


def run_flowhmr_on_modal(
    video_path: Path,
    output_dir: Path,
    *,
    clip_name: str | None = None,
    volume_name: str = "flowhmr-data",
    app_name: str = "reach-flowhmr",
    hf_secret_name: str | None = "huggingface-secret",
    gpu: str = "L40S",
    timeout_s: int = 1800,
    max_dim: int = 720,
    skip_downscale: bool = False,
    remote_cmd_template: str = "bash /work/inputs/run_clip.sh {clip}",
    remote_output_template: str = "/work/FlowHMR/output/{clip}",
    profile: str | None = None,
) -> dict:
    """Upload one video to a Modal GPU sandbox, run FlowHMR, pull outputs locally, and stop sandbox."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    for bin_name in ("ssh", "scp", "ssh-keygen"):
        if shutil.which(bin_name) is None:
            raise FileNotFoundError(f"Required OpenSSH client binary '{bin_name}' not found on PATH.")

    if profile:
        os.environ["MODAL_PROFILE"] = profile

    try:
        import modal
    except ImportError as exc:
        raise ImportError(
            "Modal Python SDK not installed. Run `python -m pip install -e \".[modal]\"` and `modal setup`."
        ) from exc

    clip = sanitize_clip_name(clip_name or video_path.stem)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with tempfile.TemporaryDirectory(prefix="reach_flowhmr_") as tmp_s:
        tmp = Path(tmp_s)
        key_path = tmp / "id_ed25519"
        hosts_path = tmp / "known_hosts"
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path)], check=True, capture_output=True)

        upload_src = video_path
        if not skip_downscale:
            upload_src = downscale_video(video_path, tmp / f"{clip}.mp4", max_dim=max_dim)

        image = (
            modal.Image.from_registry("ubuntu:22.04", add_python="3.10")
            .apt_install(
                "openssh-server", "git", "curl", "wget", "rsync", "gzip", "zstd",
                "ffmpeg", "libgl1", "libglib2.0-0", "pkg-config",
            )
            .add_local_file(f"{key_path}.pub", "/opt/authorized_keys", copy=True)
        )
        volume = modal.Volume.from_name(volume_name, create_if_missing=False)
        app = modal.App.lookup(app_name, create_if_missing=True)
        secrets = [modal.Secret.from_name(hf_secret_name)] if hf_secret_name else []

        boot = r"""set -eu
mkdir -p /run/sshd /root/.ssh /root/.cache/huggingface /work/inputs
cp /opt/authorized_keys /root/.ssh/authorized_keys
chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys
python - <<'PY'
import os, pathlib
for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_TOKEN', 'HUGGINGFACE_API_KEY'):
    if os.environ.get(key):
        p = pathlib.Path('/root/.cache/huggingface/token')
        p.write_text(os.environ[key].strip())
        p.chmod(0o600)
        break
PY
ssh-keygen -A >/dev/null 2>&1
printf '\nPasswordAuthentication no\nPermitRootLogin prohibit-password\n' >> /etc/ssh/sshd_config
exec /usr/sbin/sshd -D -e
"""
        sb = modal.Sandbox.create(
            "bash", "-lc", boot,
            app=app,
            image=image,
            volumes={"/work": volume},
            secrets=secrets,
            unencrypted_ports=[22],
            cpu=2,
            memory=32768,
            timeout=timeout_s,
            gpu=gpu,
            env={"PYTHONUNBUFFERED": "1"},
            tags={"project": "reach-flowhmr", "clip": clip},
        )
        host = port = None
        try:
            host, port = sb.tunnels(timeout=180)[22].tcp_socket
            ssh_cmd = ["ssh", *_ssh_opts(key_path, hosts_path, port), f"root@{host}"]
            scp_cmd = ["scp", *_scp_opts(key_path, hosts_path, port)]

            # Wait briefly for sshd inside the sandbox
            for attempt in range(12):
                probe = subprocess.run([*ssh_cmd, "echo ready"], capture_output=True, text=True)
                if probe.returncode == 0:
                    break
                time.sleep(2.0)
            else:
                raise RuntimeError("Timed out waiting for Modal sandbox SSH daemon to accept connections.")

            remote_video = f"/work/inputs/{clip}.mp4"
            subprocess.run([*scp_cmd, str(upload_src), f"root@{host}:{remote_video}"], check=True)

            remote_cmd = remote_cmd_template.format(clip=clip, video=remote_video)
            run_res = subprocess.run([*ssh_cmd, remote_cmd], check=False)
            if run_res.returncode != 0:
                raise RuntimeError(f"Remote FlowHMR command failed with exit code {run_res.returncode}: {remote_cmd}")

            remote_out = remote_output_template.format(clip=clip)
            subprocess.run([*scp_cmd, "-r", f"root@{host}:{remote_out}", str(output_dir)], check=True)
            subprocess.run([*ssh_cmd, "sync /work"], check=False)
        finally:
            if sb.poll() is None:
                sb.terminate(wait=True)

    hits = sorted(output_dir.rglob("flowhmr_latest.npz"))
    if not hits:
        hits = sorted(output_dir.rglob("*.npz"))
    return {
        "ok": True,
        "clip": clip,
        "gpu": gpu,
        "volume": volume_name,
        "elapsed_s": round(time.time() - t_start, 2),
        "output_dir": str(output_dir),
        "flowhmr_npz": str(hits[0]) if hits else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run upstream FlowHMR 52-joint SMPL-H mocap on a Modal GPU sandbox")
    ap.add_argument("--video", type=Path, required=True, help="Local input MP4/MOV video")
    ap.add_argument("--output-dir", type=Path, required=True, help="Local destination folder for FlowHMR outputs")
    ap.add_argument("--clip-name", default=None, help="Sanitized clip identifier (defaults to video stem)")
    ap.add_argument("--volume", default=os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data"), help="Modal volume name")
    ap.add_argument("--app", default=os.environ.get("REACH_FLOWHMR_APP", "reach-flowhmr"), help="Modal app name")
    ap.add_argument("--hf-secret", default=os.environ.get("REACH_HF_SECRET", "huggingface-secret"), help="Modal secret name (or empty string to disable)")
    ap.add_argument("--profile", default=os.environ.get("MODAL_PROFILE"), help="Optional Modal profile name")
    ap.add_argument("--gpu", default="L40S", help="Modal GPU spec (default: L40S)")
    ap.add_argument("--timeout", type=int, default=1800, help="Sandbox timeout in seconds (default: 1800)")
    ap.add_argument("--max-dim", type=int, default=720, help="Max long-edge video pixels before upload (default: 720)")
    ap.add_argument("--skip-downscale", action="store_true", help="Upload source video directly without ffmpeg downscale")
    ap.add_argument("--remote-cmd", default="bash /work/inputs/run_clip.sh {clip}", help="Remote FlowHMR execution command template")
    ap.add_argument("--remote-output", default="/work/FlowHMR/output/{clip}", help="Remote output directory template to pull back")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without starting a Modal sandbox")
    args = ap.parse_args()

    clip = sanitize_clip_name(args.clip_name or args.video.stem)
    if args.dry_run:
        plan = {
            "dry_run": True,
            "video": str(args.video),
            "video_exists": args.video.is_file(),
            "clip": clip,
            "volume": args.volume,
            "gpu": args.gpu,
            "profile": args.profile,
            "remote_cmd": args.remote_cmd.format(clip=clip, video=f"/work/inputs/{clip}.mp4"),
            "remote_output": args.remote_output.format(clip=clip),
            "output_dir": str(args.output_dir),
            "ffmpeg_found": shutil.which("ffmpeg") is not None,
            "ssh_found": shutil.which("ssh") is not None,
        }
        print(json.dumps(plan, indent=2))
        return 0

    report = run_flowhmr_on_modal(
        args.video,
        args.output_dir,
        clip_name=clip,
        volume_name=args.volume,
        app_name=args.app,
        hf_secret_name=(args.hf_secret or None),
        gpu=args.gpu,
        timeout_s=args.timeout,
        max_dim=args.max_dim,
        skip_downscale=args.skip_downscale,
        remote_cmd_template=args.remote_cmd,
        remote_output_template=args.remote_output,
        profile=args.profile,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
