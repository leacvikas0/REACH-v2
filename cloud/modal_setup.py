"""One-command Modal volume provisioner & zero-cost readiness checker for REACH.

Lets anyone (or any AI agent) provision their own FlowHMR and/or KinRef Modal volumes
from scratch on a cheap CPU sandbox (~$0.09, zero GPU billing during setup), without
needing local CUDA, Linux, or OpenSSH.

What `setup-flowhmr` installs onto the volume automatically:
  - Pinned upstream `flowhmr/flowhmr` (`534f5a1f...`) + standalone Python 3.10 environment
  - C++ post-processing (`KimodoMotionCorrection` + `RGBMocapCorrection`)
  - Ungated weights: `fafsaf1/flowhmr-0.46B`, `Ultralytics/YOLO26` (`yolo26m.pt`),
    `yyfz233/Pi4` (`model.safetensors`), `smpl_neutral_J_regressor.pt`
  - MediaPipe Pose & Hand `.task` models for offline close-up hand tracking
  - SMPL-H neutral `model.npz` (from `--smplh-model <file.npz>`, or SHA256-verified public mirror
    when `--smplh-source auto|mirror`, with original MPI SMPL-H terms remaining applicable)
  - Optional gated `facebook/sam-3d-body-dinov3` (auto-downloaded if HF secret is approved)

Subcommands:
  python cloud/modal_setup.py setup-flowhmr --volume flowhmr-data [--smplh-model model.npz]
  python cloud/modal_setup.py upload-smplh  --volume flowhmr-data --smplh-model model.npz
  python cloud/modal_setup.py download-sam  --volume flowhmr-data --hf-secret huggingface-secret
  python cloud/modal_setup.py setup-kinref  --volume kinref-volume [--checkpoint last_model.pt]
  python cloud/modal_setup.py check         --volume flowhmr-data [--kinref-volume kinref-volume]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

CLOUD_DIR = Path(__file__).resolve().parent


def validate_smplh_npz(path: Path) -> dict[str, Any]:
    """Validate a user-supplied SMPL-H neutral `.npz` strictly with `allow_pickle=False`."""
    if not path.is_file():
        raise FileNotFoundError(f"SMPL-H model file not found: {path}")
    expected = {
        "v_template": (6890, 3),
        "J_regressor": (52, 6890),
        "weights": (6890, 52),
        "kintree_table": (2, 52),
    }
    shapes: dict[str, list[int]] = {}
    with np.load(path, allow_pickle=False) as data:
        for key, exp_shape in expected.items():
            if key not in data:
                raise ValueError(f"SMPL-H file {path} missing required array {key!r}")
            arr = data[key]
            if tuple(arr.shape) != exp_shape:
                raise ValueError(f"SMPL-H array {key!r} has shape {arr.shape}, expected {exp_shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"SMPL-H array {key!r} contains NaN/Inf values")
            shapes[key] = list(arr.shape)
    return {"path": str(path), "bytes": path.stat().st_size, "shapes": shapes}


def _import_modal(profile: str | None = None):
    if profile:
        os.environ["MODAL_PROFILE"] = profile
    try:
        import modal
        return modal
    except ImportError as exc:
        raise ImportError(
            "Modal SDK not installed. Run `python -m pip install -e \".[modal]\"` and `modal setup`."
        ) from exc


def _open_volume(modal: Any, name: str, *, create_if_missing: bool = False):
    """Open an existing v1 or v2 Modal Volume cleanly, creating new ones as v2."""
    try:
        vol = modal.Volume.from_name(name, create_if_missing=False)
        vol.hydrate()
        return vol
    except modal.exception.NotFoundError:
        if not create_if_missing:
            raise
        return modal.Volume.from_name(name, create_if_missing=True, version=2)


def _resolve_optional_secret(modal: Any, secret_name: str | None, *, required: bool = False) -> list[Any]:
    """Look up a Modal secret cleanly without crashing setup when HF approval isn't created yet."""
    if not secret_name:
        return []
    sec = modal.Secret.from_name(secret_name)
    try:
        sec.hydrate()
        return [sec]
    except modal.exception.NotFoundError:
        if required:
            raise RuntimeError(
                f"Modal secret {secret_name!r} not found. Create it with:\n"
                f"  modal secret create {secret_name} HF_TOKEN=<your_huggingface_token>"
            )
        print(
            f"[WARN] Modal secret {secret_name!r} not found; continuing with ungated downloads only.\n"
            f"       Create it later (`modal secret create {secret_name} HF_TOKEN=...`) and run `download-sam`.",
            flush=True,
        )
        return []


def _run_cpu_sandbox_script(
    modal: Any,
    *,
    app_name: str,
    volume: Any,
    command: list[str],
    env: dict[str, str] | None = None,
    secrets: list[Any] | None = None,
    timeout_s: int = 3600,
    memory_mb: int = 16384,
) -> int:
    """Run a provisioning command on a cheap CPU Modal Sandbox and ALWAYS terminate in finally."""
    image = (
        modal.Image.from_registry("ubuntu:22.04", add_python="3.10")
        .apt_install(
            "git", "curl", "wget", "build-essential", "cmake", "libeigen3-dev",
            "tar", "gzip", "zstd", "ffmpeg", "libgl1", "libglib2.0-0", "pkg-config",
        )
        .pip_install("uv")
    )
    app = modal.App.lookup(app_name, create_if_missing=True)
    sb_env = {"PYTHONUNBUFFERED": "1", **(env or {})}

    sb = modal.Sandbox.create(
        app=app,
        image=image,
        volumes={"/work": volume},
        secrets=secrets or [],
        cpu=2.0,
        memory=memory_mb,
        timeout=timeout_s,
        env=sb_env,
        tags={"project": "reach-setup"},
    )
    try:
        # Mirror Modal secret token into HuggingFace cache file inside ephemeral sandbox
        prep_py = (
            "import os, pathlib\n"
            "for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HUGGINGFACE_TOKEN','HUGGINGFACE_API_KEY'):\n"
            "    if os.environ.get(k):\n"
            "        p = pathlib.Path.home() / '.cache' / 'huggingface' / 'token'\n"
            "        p.parent.mkdir(parents=True, exist_ok=True)\n"
            "        p.write_text(os.environ[k].strip()); p.chmod(0o600); break\n"
        )
        sb.exec("python", "-c", prep_py).wait()

        proc = sb.exec(*command)
        for line in proc.stdout:
            print(line, end="", flush=True)
        err_tail = proc.stderr.read()
        rc = int(proc.wait())
        if err_tail:
            print(err_tail, file=sys.stderr, flush=True)
        sb.exec("sync", "/work").wait()
        return rc
    finally:
        if sb.poll() is None:
            sb.terminate(wait=True)


def cmd_setup_flowhmr(args: argparse.Namespace) -> int:
    bootstrap_sh = CLOUD_DIR / "bootstrap_flowhmr.sh"
    if not bootstrap_sh.is_file():
        raise FileNotFoundError(f"Missing bootstrap script: {bootstrap_sh}")
    smplh_info = validate_smplh_npz(args.smplh_model) if args.smplh_model else None

    plan = {
        "action": "setup-flowhmr",
        "dry_run": bool(args.dry_run),
        "volume": args.volume,
        "app": args.app,
        "hf_secret": args.hf_secret or None,
        "profile": args.profile,
        "bootstrap_script": str(bootstrap_sh),
        "smplh_model": smplh_info,
        "smplh_source": args.smplh_source,
        "archive_env": True,
        "compute": "CPU-only sandbox (2 CPU, 16 GiB RAM; zero GPU cost)",
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    modal = _import_modal(args.profile)
    vol = _open_volume(modal, args.volume, create_if_missing=True)
    secrets = _resolve_optional_secret(modal, args.hf_secret or None, required=False)

    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(bootstrap_sh), "/_reach_setup/bootstrap_flowhmr.sh")
        if args.smplh_model:
            batch.put_file(str(args.smplh_model), "/FlowHMR/assets/body_models/smplh/neutral/model.npz")

    env = {
        "WORK_DIR": "/work",
        "VENV_DIR": "/opt/flowhmr-env",
        "ARCHIVE_ENV": "1",
        "SMPLH_SOURCE": args.smplh_source,
    }
    if args.flowhmr_rev:
        env["FLOWHMR_REV"] = args.flowhmr_rev
    if args.smplh_model:
        env["SMPLH_MODEL_PATH"] = "/work/FlowHMR/assets/body_models/smplh/neutral/model.npz"

    rc = _run_cpu_sandbox_script(
        modal,
        app_name=args.app,
        volume=vol,
        command=["bash", "/work/_reach_setup/bootstrap_flowhmr.sh"],
        env=env,
        secrets=secrets,
        timeout_s=args.timeout,
    )
    if rc != 0:
        raise RuntimeError(f"FlowHMR Modal setup exited with code {rc}")
    print(json.dumps({"ok": True, "volume": args.volume, "next": f"Run `python cloud/modal_setup.py check --volume {args.volume}`"}, indent=2))
    return 0


def cmd_upload_smplh(args: argparse.Namespace) -> int:
    info = validate_smplh_npz(args.smplh_model)
    remote_path = "/FlowHMR/assets/body_models/smplh/neutral/model.npz"
    if args.dry_run:
        print(json.dumps({"action": "upload-smplh", "dry_run": True, "volume": args.volume, "remote_path": remote_path, **info}, indent=2))
        return 0

    modal = _import_modal(args.profile)
    vol = _open_volume(modal, args.volume, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(args.smplh_model), remote_path)
    print(json.dumps({"ok": True, "volume": args.volume, "remote_path": remote_path, **info}, indent=2))
    return 0


def cmd_download_sam(args: argparse.Namespace) -> int:
    if args.dry_run:
        print(
            json.dumps(
                {
                    "action": "download-sam",
                    "dry_run": True,
                    "volume": args.volume,
                    "hf_secret": args.hf_secret,
                    "repo": "facebook/sam-3d-body-dinov3",
                    "dest": "/work/FlowHMR/ckpts/sam-3d-body-dinov3",
                },
                indent=2,
            )
        )
        return 0

    modal = _import_modal(args.profile)
    vol = _open_volume(modal, args.volume, create_if_missing=False)
    secrets = _resolve_optional_secret(modal, args.hf_secret or "huggingface-secret", required=True)

    py_code = (
        "import json, pathlib\n"
        "from huggingface_hub import HfApi, snapshot_download\n"
        "repo = 'facebook/sam-3d-body-dinov3'\n"
        "dest = pathlib.Path('/work/FlowHMR/ckpts/sam-3d-body-dinov3')\n"
        "info = HfApi().model_info(repo)\n"
        "print('Downloading', repo, 'rev', info.sha[:10], flush=True)\n"
        "snapshot_download(repo, revision=info.sha, local_dir=str(dest),\n"
        "    allow_patterns=['model.ckpt', 'model_config.yaml', 'assets/mhr_model.pt', 'LICENSE'], max_workers=2)\n"
        "pathlib.Path('/work/manifests').mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path('/work/manifests/sam_download.json').write_text(json.dumps({'repo': repo, 'revision': info.sha, 'status': 'READY'}, indent=2))\n"
        "print('SAM_3D_BODY_READY', flush=True)\n"
    )
    b64_py = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    shell_cmd = (
        "uv pip install --system --quiet 'huggingface_hub>=0.30,<1.0' && "
        f"python3 -c 'import base64; exec(base64.b64decode({b64_py!r}).decode())'"
    )
    rc = _run_cpu_sandbox_script(
        modal,
        app_name=args.app,
        volume=vol,
        command=["bash", "-lc", shell_cmd],
        secrets=secrets,
        timeout_s=1800,
        memory_mb=8192,
    )
    if rc != 0:
        raise RuntimeError(
            f"SAM 3D Body download failed (exit={rc}). Ensure HF access is approved at https://huggingface.co/facebook/sam-3d-body-dinov3"
        )
    return 0


def cmd_setup_kinref(args: argparse.Namespace) -> int:
    bootstrap_sh = CLOUD_DIR / "bootstrap_kinref.sh"
    if not bootstrap_sh.is_file():
        raise FileNotFoundError(f"Missing bootstrap script: {bootstrap_sh}")
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(f"KinRef checkpoint not found: {args.checkpoint}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "action": "setup-kinref",
                    "dry_run": True,
                    "volume": args.volume,
                    "bootstrap_script": str(bootstrap_sh),
                    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                    "archive_env": True,
                },
                indent=2,
            )
        )
        return 0

    modal = _import_modal(args.profile)
    vol = _open_volume(modal, args.volume, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(bootstrap_sh), "/_reach_setup/bootstrap_kinref.sh")
        if args.checkpoint:
            batch.put_file(str(args.checkpoint), "/_reach_setup/last_model.pt")

    env = {"WORK_DIR": "/work", "VENV_DIR": "/opt/kinref-env", "ARCHIVE_ENV": "1"}
    if args.checkpoint:
        env["KINREF_CKPT_PATH"] = "/work/_reach_setup/last_model.pt"

    rc = _run_cpu_sandbox_script(
        modal,
        app_name=args.app,
        volume=vol,
        command=["bash", "/work/_reach_setup/bootstrap_kinref.sh"],
        env=env,
        timeout_s=args.timeout,
    )
    if rc != 0:
        raise RuntimeError(f"KinRef Modal setup exited with code {rc}")
    print(json.dumps({"ok": True, "volume": args.volume}, indent=2))
    return 0


def _vol_path_exists(vol: Any, path: str) -> bool:
    try:
        entries = vol.listdir(path)
        return len(entries) > 0
    except Exception:
        return False


def cmd_check(args: argparse.Namespace) -> int:
    if args.dry_run:
        print(
            json.dumps(
                {
                    "action": "check",
                    "dry_run": True,
                    "flowhmr_volume": args.volume,
                    "kinref_volume": args.kinref_volume,
                    "profile": args.profile,
                    "compute_cost": "$0 (Modal Volume listdir API only)",
                },
                indent=2,
            )
        )
        return 0

    modal = _import_modal(args.profile)
    report: dict[str, Any] = {}
    try:
        vol = _open_volume(modal, args.volume, create_if_missing=False)
        det_yolo26 = _vol_path_exists(vol, "/FlowHMR/ckpts/yolo26m/yolo26m.pt")
        det_yolox = _vol_path_exists(vol, "/FlowHMR/ckpts/yolox/yolox_l.pth")
        cam_pi4 = _vol_path_exists(vol, "/FlowHMR/ckpts/pi4/model.safetensors")
        cam_vggt = _vol_path_exists(vol, "/FlowHMR/ckpts/vggt-omega/vggt_omega_1b_512.pt")
        fh_checks = {
            "exists": True,
            "flowhmr_repo": _vol_path_exists(vol, "/FlowHMR/flowhmr"),
            "flowhmr_ckpt": _vol_path_exists(vol, "/FlowHMR/checkpoints/flowhmr_latest/flowhmr_latest.ckpt"),
            "detector_ckpt": det_yolo26 or det_yolox,
            "detector_backend": "yolo26m" if det_yolo26 else ("yolox" if det_yolox else None),
            "camera_ckpt": cam_pi4 or cam_vggt,
            "camera_backend": "pi4" if cam_pi4 else ("vggt" if cam_vggt else None),
            "sam_3d_body": _vol_path_exists(vol, "/FlowHMR/ckpts/sam-3d-body-dinov3/model.ckpt"),
            "smplh_neutral": _vol_path_exists(vol, "/FlowHMR/assets/body_models/smplh/neutral/model.npz"),
            "env_archive": _vol_path_exists(vol, "/environments/flowhmr-python310-cu118.tar.zst"),
            "run_clip_sh": _vol_path_exists(vol, "/inputs/run_clip.sh"),
        }
        fh_checks["ready_for_gpu_capture"] = all(
            fh_checks[k]
            for k in (
                "exists", "flowhmr_repo", "flowhmr_ckpt", "detector_ckpt",
                "camera_ckpt", "sam_3d_body", "smplh_neutral", "env_archive", "run_clip_sh",
            )
        )
        report["flowhmr_volume"] = {"name": args.volume, **fh_checks}
    except modal.exception.NotFoundError:
        report["flowhmr_volume"] = {"name": args.volume, "exists": False, "ready_for_gpu_capture": False}

    if args.kinref_volume:
        try:
            kvol = _open_volume(modal, args.kinref_volume, create_if_missing=False)
            kr_checks = {
                "exists": True,
                "kinref_repo": _vol_path_exists(kvol, "/kinref/repo/src"),
                "kinref_ckpt": _vol_path_exists(kvol, "/kinref/repo/result/geo/last_model.pt"),
                "env_archive": _vol_path_exists(kvol, "/kinref/runtime_env.tar.gz"),
            }
            kr_checks["ready_for_kinref"] = all(kr_checks.values())
            report["kinref_volume"] = {"name": args.kinref_volume, **kr_checks}
        except modal.exception.NotFoundError:
            report["kinref_volume"] = {"name": args.kinref_volume, "exists": False, "ready_for_kinref": False}

    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="modal_setup.py", description="Provision & verify REACH Modal cloud volumes")
    sub = ap.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, default_vol: str) -> None:
        p.add_argument("--volume", default=default_vol, help=f"Modal Volume name (default: {default_vol})")
        p.add_argument("--app", default=os.environ.get("REACH_SETUP_APP", "reach-volume-setup"))
        p.add_argument("--profile", default=os.environ.get("MODAL_PROFILE"), help="Optional Modal profile name")
        p.add_argument("--dry-run", action="store_true", help="Validate inputs & print plan without calling Modal")

    p_fh = sub.add_parser("setup-flowhmr", help="Provision FlowHMR volume from scratch on cheap CPU sandbox")
    add_common(p_fh, os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data"))
    p_fh.add_argument("--hf-secret", default=os.environ.get("REACH_HF_SECRET", "huggingface-secret"))
    p_fh.add_argument("--smplh-model", type=Path, default=None, help="Optional local registered SMPL-H neutral model.npz")
    p_fh.add_argument("--smplh-source", choices=("auto", "local", "mirror"), default="auto", help="SMPL-H source when --smplh-model is omitted (default: auto SHA256 mirror)")
    p_fh.add_argument("--flowhmr-rev", default=None, help="Optional git revision of github.com/flowhmr/flowhmr")
    p_fh.add_argument("--timeout", type=int, default=3600)

    p_sm = sub.add_parser("upload-smplh", help="Validate & upload registered SMPL-H neutral model.npz ($0 compute)")
    add_common(p_sm, os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data"))
    p_sm.add_argument("--smplh-model", type=Path, required=True, help="Local SMPL-H neutral model.npz")

    p_sam = sub.add_parser("download-sam", help="Download gated facebook/sam-3d-body-dinov3 after HF approval")
    add_common(p_sam, os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data"))
    p_sam.add_argument("--hf-secret", default=os.environ.get("REACH_HF_SECRET", "huggingface-secret"))

    p_kr = sub.add_parser("setup-kinref", help="Provision optional KinRef C_GEO volume on cheap CPU sandbox")
    add_common(p_kr, os.environ.get("REACH_KINREF_VOLUME", "kinref-volume"))
    p_kr.add_argument("--checkpoint", type=Path, default=None, help="Optional local pretrained result/geo/last_model.pt")
    p_kr.add_argument("--timeout", type=int, default=3600)

    p_chk = sub.add_parser("check", help="Inspect Modal volume readiness ($0 compute, uses Volume listdir)")
    add_common(p_chk, os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data"))
    p_chk.add_argument("--kinref-volume", default=os.environ.get("REACH_KINREF_VOLUME"), help="Optional KinRef volume to check")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "setup-flowhmr":
            return cmd_setup_flowhmr(args)
        if args.command == "upload-smplh":
            return cmd_upload_smplh(args)
        if args.command == "download-sam":
            return cmd_download_sam(args)
        if args.command == "setup-kinref":
            return cmd_setup_kinref(args)
        if args.command == "check":
            return cmd_check(args)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
