"""Zero-PC, zero-local-Blender, zero-local-GPU full end-to-end Modal runner for REACH.

Anyone (or any cloud AI agent) with ONLY Python + Modal can animate ANY `.glb`, `.fbx`, or `.blend`
character from a monocular `.mp4` video in one command, using cost-split compute:
  1. GPU (`L40S`, ~$0.25/clip): runs FlowHMR 52-joint SMPL-H capture ONLY with `single_use_containers=True`
     so GPU billing stops immediately after returning `flowhmr_latest.npz`.
     (Skip GPU completely with `--flowhmr-npz existing.npz` when retargeting onto additional characters!)
  2. Cheap CPU (`2 CPU / 4 GiB`, ~$0.02/clip): runs cached headless Blender 5.2.1 LTS + `reach retarget`
     + optional cropped-ROI hands (with pre-cached MediaPipe models) / ground & climb contacts
     + `bake_motion.py` + `verify_glb.py`, returning the verified `animated.glb` directly to `--output-dir`.

First-time volume setup (once, ~$0.09 CPU):
  python cloud/modal_setup.py setup-flowhmr --volume flowhmr-data

Run end-to-end from ANY machine:
  modal run cloud/modal_e2e.py \
    --video input/dance.mp4 \
    --character characters/character.glb \
    --output-dir runs/my_clip

Inspect plan locally at $0 cost:
  python cloud/modal_e2e.py --video input/dance.mp4 --character characters/character.glb --output-dir runs/my_clip --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FLOWHMR_VOLUME_NAME = os.environ.get("REACH_FLOWHMR_VOLUME", "flowhmr-data")
FLOWHMR_GPU = os.environ.get("REACH_FLOWHMR_GPU", "L40S")
BLENDER_URL = os.environ.get(
    "REACH_BLENDER_URL",
    "https://download.blender.org/release/Blender5.2/blender-5.2.1-linux-x64.tar.xz",
)


def sanitize_clip_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid clip name: {name!r}")
    return cleaned


def build_execution_plan(
    *,
    video: str,
    character: str,
    output_dir: str,
    flowhmr_npz: str = "",
    fps: float = 24.0,
    ground_mode: str = "flat",
    remove_drift: bool = False,
    track_hands: bool = False,
    contact_mode: str = "",
    bone_map: str = "",
    vggt_interval: int = 5,
    max_dim: int = 720,
) -> dict[str, Any]:
    if not character:
        raise ValueError("--character is required (.glb, .gltf, .fbx, or .blend)")
    if not video and not flowhmr_npz:
        raise ValueError("Provide either --video <clip.mp4> or --flowhmr-npz <flowhmr_latest.npz>")
    if ground_mode not in ("flat", "drift", "none"):
        raise ValueError(f"Invalid --ground-mode {ground_mode!r}")
    if contact_mode and contact_mode not in ("walk", "playful", "ladder", "rock"):
        raise ValueError(f"Invalid --contact-mode {contact_mode!r}")

    char_p = Path(character)
    vid_p = Path(video) if video else None
    fh_p = Path(flowhmr_npz) if flowhmr_npz else None
    clip = sanitize_clip_name((vid_p.stem if vid_p else fh_p.stem) + "_" + char_p.stem)
    return {
        "clip": clip,
        "stages": {
            "1A_flowhmr_gpu": "SKIP (using local --flowhmr-npz)" if fh_p else f"Modal GPU ({FLOWHMR_GPU}) on volume '{FLOWHMR_VOLUME_NAME}'",
            "1B_2_3_retarget_bake_verify_cpu": "Modal CPU (Blender 5.2 headless + reach retarget + verify_glb)",
        },
        "video": str(vid_p) if vid_p else None,
        "character": str(char_p),
        "flowhmr_npz": str(fh_p) if fh_p else None,
        "output_dir": str(Path(output_dir)),
        "fps": float(fps),
        "ground_mode": ground_mode,
        "remove_drift": bool(remove_drift),
        "track_hands": bool(track_hands),
        "contact_mode": contact_mode or None,
        "bone_map": bone_map or None,
        "vggt_interval": int(vggt_interval),
        "max_dim": int(max_dim),
        "blender_url": BLENDER_URL,
    }


try:
    import modal
except ImportError:
    modal = None


if modal is not None:
    app = modal.App("reach-e2e-cloud")
    # Never create empty volumes on typo; check readiness cleanly at $0 in main()
    flowhmr_vol = modal.Volume.from_name(FLOWHMR_VOLUME_NAME, create_if_missing=False)

    gpu_image = (
        modal.Image.from_registry("ubuntu:22.04", add_python="3.10")
        .apt_install("ffmpeg", "zstd", "tar", "libgl1", "libglib2.0-0")
    )

    # Cached CPU image with headless Blender 5.2.1 LTS, REACH, MediaPipe (brings opencv-contrib-python),
    # and pre-cached MediaPipe 3D Pose+Hand .task models for instant offline hand tracking
    cpu_blender_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "curl", "xz-utils",
            "libx11-6", "libxrender1", "libxi6", "libxkbcommon0", "libsm6",
            "libgl1", "libglu1-mesa", "libxxf86vm1", "libxfixes3", "libglib2.0-0",
        )
        .run_commands(
            f"mkdir -p /opt/blender && curl -L --fail '{BLENDER_URL}' | tar -xJ --strip-components=1 -C /opt/blender",
            "ln -sf /opt/blender/blender /usr/local/bin/blender",
            "mkdir -p /opt/mediapipe_models && "
            "curl -fsSL -o /opt/mediapipe_models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task && "
            "curl -fsSL -o /opt/mediapipe_models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        )
        .pip_install("numpy>=1.26,<3", "scipy>=1.11,<2", "Pillow>=10", "mediapipe>=0.10")
        .add_local_dir(REPO_ROOT / "reachkit", "/app/reachkit", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_dir(REPO_ROOT / "blender", "/app/blender", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_dir(REPO_ROOT / "integrations", "/app/integrations", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_file(REPO_ROOT / "pyproject.toml", "/app/pyproject.toml", copy=True)
        .add_local_file(REPO_ROOT / "README.md", "/app/README.md", copy=True)
        .run_commands("pip install --no-deps -e /app")
    )

    @app.function(
        image=gpu_image,
        gpu=FLOWHMR_GPU,
        volumes={"/work": flowhmr_vol},
        cpu=2.0,
        memory=32768,
        timeout=1800,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_flowhmr_gpu(
        video_bytes: bytes,
        video_ext: str,
        clip_name: str,
        max_dim: int = 720,
        vggt_interval: int = 5,
    ) -> dict[str, Any]:
        """Run FlowHMR 52-joint SMPL-H capture on a Modal GPU and return flowhmr_latest.npz bytes."""
        import shutil
        import subprocess
        import tempfile
        import time

        t0 = time.time()
        out_root = Path("/work/FlowHMR/output") / clip_name
        if out_root.exists():
            shutil.rmtree(out_root, ignore_errors=True)

        with tempfile.TemporaryDirectory(prefix="reach_fh_") as td:
            raw_vid = Path(td) / f"raw{video_ext or '.mp4'}"
            raw_vid.write_bytes(video_bytes)
            scaled_vid = Path("/work/inputs") / f"{clip_name}.mp4"
            scaled_vid.parent.mkdir(parents=True, exist_ok=True)
            vf = (
                f"scale='trunc(if(gt(iw,ih),min({max_dim},iw),-2)/2)*2':"
                f"'trunc(if(gt(iw,ih),-2,min({max_dim},ih))/2)*2'"
            )
            res = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_vid), "-vf", vf, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an", str(scaled_vid)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg transcode failed: {res.stderr}")

        run_sh = Path("/work/inputs/run_clip.sh")
        if not run_sh.is_file():
            raise FileNotFoundError(
                "Missing /work/inputs/run_clip.sh on FlowHMR volume. "
                "Provision the volume first with `python cloud/modal_setup.py setup-flowhmr`."
            )
        subprocess.run(["bash", str(run_sh), clip_name, str(vggt_interval)], check=True)

        hits = sorted(out_root.rglob("flowhmr_latest.npz"))
        if not hits:
            hits = sorted(out_root.rglob("*.npz"))
        if not hits:
            raise FileNotFoundError(f"FlowHMR finished but no .npz found under {out_root}")
        flowhmr_vol.commit()
        return {
            "flowhmr_npz_bytes": hits[0].read_bytes(),
            "elapsed_s": round(time.time() - t0, 2),
            "gpu": FLOWHMR_GPU,
        }

    @app.function(
        image=cpu_blender_image,
        cpu=2.0,
        memory=4096,
        timeout=600,
    )
    def retarget_and_bake_cpu(
        flowhmr_npz_bytes: bytes,
        character_bytes: bytes,
        character_filename: str,
        *,
        video_bytes: bytes | None = None,
        video_filename: str = "input.mp4",
        bone_map_bytes: bytes | None = None,
        fps: float = 24.0,
        ground_mode: str = "flat",
        remove_drift: bool = False,
        track_hands: bool = False,
        contact_mode: str = "",
    ) -> dict[str, bytes]:
        """Run Stages 1B, 2, optional hands/contacts, and Stage 3 (bake + verify) on cheap Modal CPU."""
        import subprocess
        import tempfile

        def _run(cmd: list[str]) -> None:
            res = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
                    f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
                )

        with tempfile.TemporaryDirectory(prefix="reach_cpu_") as td:
            work = Path(td)
            char_path = work / Path(character_filename).name
            char_path.write_bytes(character_bytes)
            flow_path = work / "flowhmr_latest.npz"
            flow_path.write_bytes(flowhmr_npz_bytes)
            bmap_path = None
            if bone_map_bytes is not None:
                bmap_path = work / "bone_map.json"
                bmap_path.write_bytes(bone_map_bytes)

            # Stage 1B: Export character rest skeleton via headless Blender 5.2
            rest_npz = work / "character_rest.npz"
            _run([
                "blender", "--background", "--factory-startup", "--python-exit-code", "1",
                "--python", "/app/blender/export_canonical_npz.py", "--",
                "--input", str(char_path), "--rest-only", "--output", str(rest_npz),
            ])

            outputs: dict[str, bytes] = {}
            hands_npz = None
            if track_hands and video_bytes is not None:
                vid_path = work / Path(video_filename).name
                vid_path.write_bytes(video_bytes)
                hands_npz = work / "cropped_hands.npz"
                hands_dbg = work / "cropped_hands_debug.png"
                _run([
                    sys.executable, "/app/integrations/track_hands_cropped.py",
                    "--video", str(vid_path),
                    "--out-npz", str(hands_npz),
                    "--debug-sheet", str(hands_dbg),
                    "--models-dir", "/opt/mediapipe_models",
                ])
                outputs["cropped_hands.npz"] = hands_npz.read_bytes()
                if hands_dbg.is_file():
                    outputs["cropped_hands_debug.png"] = hands_dbg.read_bytes()

            # Stage 2: Universal retargeting
            ret_npz = work / "character_retargeted.npz"
            ret_cmd = [
                sys.executable, "-m", "reachkit", "retarget",
                "--flowhmr", str(flow_path),
                "--rig-npz", str(rest_npz),
                "--fps", str(fps),
                "--ground-mode", ground_mode,
                "--overwrite",
                "--output", str(ret_npz),
            ]
            if remove_drift:
                ret_cmd.append("--remove-drift")
            if bmap_path is not None:
                ret_cmd.extend(["--bone-map", str(bmap_path)])
            if hands_npz is not None:
                ret_cmd.extend(["--hands", str(hands_npz)])
            _run(ret_cmd)
            outputs["character_retargeted.npz"] = ret_npz.read_bytes()
            ret_rep = work / "character_retargeted_report.json"
            if ret_rep.is_file():
                outputs["retarget_report.json"] = ret_rep.read_bytes()

            final_npz = ret_npz
            contacts_json = None
            if contact_mode:
                c_dir = work / f"contact_{contact_mode}"
                c_cmd = [
                    sys.executable, "-m", "reachkit", "contact",
                    "--input", str(ret_npz),
                    "--mode", contact_mode,
                    "--fps", str(fps),
                    "--overwrite",
                    "--output", str(c_dir),
                ]
                if contact_mode in ("walk", "playful"):
                    c_cmd.append("--preserve-yaw")
                if bmap_path is not None:
                    c_cmd.extend(["--bone-map", str(bmap_path)])
                _run(c_cmd)
                final_npz = c_dir / f"solved_{contact_mode}.npz"
                contacts_json = c_dir / "world_contacts.json"
                outputs[final_npz.name] = final_npz.read_bytes()
                outputs["world_contacts.json"] = contacts_json.read_bytes()

            # Stage 3: Bake & verify unified single-clip GLB
            out_glb = work / "animated.glb"
            verify_json = work / "glb_verify.json"
            bake_cmd = [
                "blender", "--background", "--factory-startup", "--python-exit-code", "1",
                "--python", "/app/blender/bake_motion.py", "--",
                "--rig", str(char_path),
                "--npz", str(final_npz),
                "--output-glb", str(out_glb),
            ]
            verify_cmd = [
                "blender", "--background", "--factory-startup", "--python-exit-code", "1",
                "--python", "/app/blender/verify_glb.py", "--",
                "--glbs", str(out_glb),
                "--out-json", str(verify_json),
            ]
            if bmap_path is not None:
                bake_cmd.extend(["--bone-map", str(bmap_path)])
                verify_cmd.extend(["--bone-map", str(bmap_path)])
            if contacts_json is not None and contacts_json.is_file():
                bake_cmd.extend(["--contacts", str(contacts_json)])
            _run(bake_cmd)
            _run(verify_cmd)

            outputs["animated.glb"] = out_glb.read_bytes()
            outputs["glb_verify.json"] = verify_json.read_bytes()
            return outputs

    @app.local_entrypoint()
    def main(
        character: str,
        output_dir: str,
        video: str = "",
        flowhmr_npz: str = "",
        fps: float = 24.0,
        ground_mode: str = "flat",
        remove_drift: bool = False,
        track_hands: bool = False,
        contact_mode: str = "",
        bone_map: str = "",
        vggt_interval: int = 5,
        max_dim: int = 720,
        dry_run: bool = False,
    ) -> None:
        plan = build_execution_plan(
            video=video,
            character=character,
            output_dir=output_dir,
            flowhmr_npz=flowhmr_npz,
            fps=fps,
            ground_mode=ground_mode,
            remove_drift=remove_drift,
            track_hands=track_hands,
            contact_mode=contact_mode,
            bone_map=bone_map,
            vggt_interval=vggt_interval,
            max_dim=max_dim,
        )
        if dry_run:
            print(json.dumps({"dry_run": True, **plan}, indent=2))
            return

        char_p = Path(character)
        if not char_p.is_file():
            raise FileNotFoundError(f"Character file not found: {char_p}")
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        vid_bytes = None
        vid_name = "input.mp4"
        if video:
            vid_p = Path(video)
            if not vid_p.is_file():
                raise FileNotFoundError(f"Video file not found: {vid_p}")
            vid_bytes = vid_p.read_bytes()
            vid_name = vid_p.name

        if flowhmr_npz:
            fh_p = Path(flowhmr_npz)
            if not fh_p.is_file():
                raise FileNotFoundError(f"FlowHMR NPZ not found: {fh_p}")
            fh_bytes = fh_p.read_bytes()
            print(f"[1A/3] Skipping GPU capture — reusing {fh_p}", flush=True)
        else:
            assert vid_bytes is not None
            # $0 preflight BEFORE booting any L40S GPU so volume typos never waste GPU compute
            try:
                has_runner = len(flowhmr_vol.listdir("/inputs/run_clip.sh")) > 0
            except Exception as exc:
                raise RuntimeError(
                    f"Modal volume {FLOWHMR_VOLUME_NAME!r} is missing or unreachable ({type(exc).__name__}: {exc}).\n"
                    f"Run `python cloud/modal_setup.py setup-flowhmr --volume {FLOWHMR_VOLUME_NAME}` first."
                ) from exc
            if not has_runner:
                raise RuntimeError(
                    f"Modal volume {FLOWHMR_VOLUME_NAME!r} is missing /inputs/run_clip.sh.\n"
                    f"Run `python cloud/modal_setup.py setup-flowhmr --volume {FLOWHMR_VOLUME_NAME}` first."
                )

            print(f"[1A/3] Running FlowHMR on Modal GPU ({FLOWHMR_GPU}) for clip '{plan['clip']}'...", flush=True)
            gpu_res = run_flowhmr_gpu.remote(
                vid_bytes,
                Path(vid_name).suffix or ".mp4",
                plan["clip"],
                max_dim=max_dim,
                vggt_interval=vggt_interval,
            )
            fh_bytes = gpu_res["flowhmr_npz_bytes"]
            (out_p / "flowhmr_latest.npz").write_bytes(fh_bytes)
            print(f"[1A/3] FlowHMR GPU complete in {gpu_res['elapsed_s']}s (GPU released).", flush=True)

        bmap_bytes = Path(bone_map).read_bytes() if bone_map else None
        print("[1B-3/3] Running headless Blender 5.2 + REACH retarget/bake/verify on cheap Modal CPU...", flush=True)
        cpu_outputs = retarget_and_bake_cpu.remote(
            fh_bytes,
            char_p.read_bytes(),
            char_p.name,
            video_bytes=vid_bytes if track_hands else None,
            video_filename=vid_name,
            bone_map_bytes=bmap_bytes,
            fps=fps,
            ground_mode=ground_mode,
            remove_drift=remove_drift,
            track_hands=track_hands,
            contact_mode=contact_mode,
        )

        written = []
        for fname, raw in cpu_outputs.items():
            dst = out_p / fname
            dst.write_bytes(raw)
            written.append(str(dst))

        summary = {
            "ok": True,
            "output_dir": str(out_p),
            "animated_glb": str(out_p / "animated.glb"),
            "files": sorted(written),
            "verify": json.loads(cpu_outputs["glb_verify.json"].decode("utf-8")),
        }
        print(json.dumps(summary, indent=2), flush=True)


def _cli_dry_run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect REACH Modal E2E execution plan (`--dry-run`)")
    ap.add_argument("--character", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--video", default="")
    ap.add_argument("--flowhmr-npz", default="")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--ground-mode", default="flat")
    ap.add_argument("--remove-drift", action="store_true")
    ap.add_argument("--track-hands", action="store_true")
    ap.add_argument("--contact-mode", default="")
    ap.add_argument("--bone-map", default="")
    ap.add_argument("--vggt-interval", type=int, default=5)
    ap.add_argument("--max-dim", type=int, default=720)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    plan = build_execution_plan(
        video=args.video,
        character=args.character,
        output_dir=args.output_dir,
        flowhmr_npz=args.flowhmr_npz,
        fps=args.fps,
        ground_mode=args.ground_mode,
        remove_drift=args.remove_drift,
        track_hands=args.track_hands,
        contact_mode=args.contact_mode,
        bone_map=args.bone_map,
        vggt_interval=args.vggt_interval,
        max_dim=args.max_dim,
    )
    if not args.dry_run:
        print("Use `modal run cloud/modal_e2e.py ...` to execute remotely on Modal (or pass `--dry-run`).", file=sys.stderr)
        return 2
    print(json.dumps({"dry_run": True, **plan}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_dry_run())
