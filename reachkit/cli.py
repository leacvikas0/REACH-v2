"""Command-line entry point for REACH (`reach` / `reachkit`)."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from reachkit.contacts import save_contacts_json, solve_ground_locomotion, solve_world_climb_contacts
from reachkit.hands import HAND_GESTURES, bilateral_finger_rig_rotations
from reachkit.intent import solve_intent_retargeting
from reachkit.kinematics import check_smoothness
from reachkit.kinref_bridge import pack_kinref_bundle, unpack_kinref_output
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.synthetic import (
    build_chibi_humanoid_rig,
    default_rig_config,
    make_synthetic_climb,
    make_synthetic_dance,
    make_synthetic_treadmill_walk,
)


def _ensure_new_output_dir(out_dir: Path, overwrite: bool = False) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory already exists and is non-empty: {out_dir} (pass --overwrite or choose a new folder)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)


def _ensure_new_output_file(out_file: Path, overwrite: bool = False) -> None:
    if out_file.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {out_file} (pass --overwrite or choose a new path)"
        )
    out_file.parent.mkdir(parents=True, exist_ok=True)


def _load_bone_map(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"--bone-map JSON must be an object mapping role->bone_name, got {type(raw).__name__}")
    return {str(k): str(v) for k, v in raw.items()}


def _resolve_fps(
    cli_fps: float | None,
    npz_data: Any | None = None,
    intent: dict[str, Any] | None = None,
    rig_config: dict[str, Any] | None = None,
    default: float = 24.0,
) -> float:
    if cli_fps is not None:
        return float(cli_fps)
    if intent is not None and "fps" in intent:
        return float(intent["fps"])
    if npz_data is not None and "fps" in npz_data:
        return float(np.asarray(npz_data["fps"]).reshape(-1)[0])
    if rig_config is not None and "fps" in rig_config:
        return float(rig_config["fps"])
    return float(default)


def run_synthetic_demo(out_dir: Path, overwrite: bool = False, render_preview: bool = True) -> dict[str, Any]:
    """Run the CPU-only synthetic demo covering intent retargeting, walk, climb, and hand chirality."""
    _ensure_new_output_dir(out_dir, overwrite=overwrite)
    names, parents, rest = build_chibi_humanoid_rig()
    rig_cfg = default_rig_config(names, rest)
    (out_dir / "rig.json").write_text(json.dumps(rig_cfg, indent=2) + "\n", encoding="utf-8")

    # 1. Cross-proportion dance intent retargeting
    dance_in = make_synthetic_dance(names, parents, rest, frames=96, fps=24.0)
    intent_spec = {
        "name": "synthetic_chibi_dance_demo",
        "fps": 24,
        "beats": [
            {
                "name": "peekaboo_face_cover",
                "t0": 0.55,
                "t1": 1.60,
                "ramp_s": 0.28,
                "head_coop": {"spine_lean_deg": 4.0, "pitch_deg": 5.0},
                "LH": {"frame": "head", "offset_flz": [0.16, 0.11, 0.02], "gesture": "peekaboo_spread", "palm_facing": "camera"},
                "RH": {"frame": "head", "offset_flz": [0.16, -0.11, 0.02], "gesture": "peekaboo_spread", "palm_facing": "camera"},
            },
            {
                "name": "cheek_L_frame",
                "t0": 2.1,
                "t1": 3.4,
                "ramp_s": 0.20,
                "head_coop": {"roll_deg": 4.0},
                "LH": {"frame": "head", "offset_flz": [0.18, 0.14, -0.02], "gesture": "cheek_L_frame", "palm_facing": "camera"},
                "RH": {"frame": "head", "offset_flz": [0.18, -0.14, -0.02], "gesture": "cheek_L_frame", "palm_facing": "camera"},
            },
        ],
    }
    solved_dance, hand_l, hand_r, intent_rep = solve_intent_retargeting(
        dance_in, names, parents, rest, intent_spec, fps=24.0, rig_config=rig_cfg
    )
    intent_rep["smoothness"] = check_smoothness(solved_dance, names)
    np.savez_compressed(
        out_dir / "intent_dance_solved.npz",
        world=solved_dance.astype(np.float32),
        names=np.array(names),
        parents=np.array(parents, dtype=np.int32),
        rest=rest.astype(np.float32),
        hand_L=hand_l.astype(np.float32),
        hand_R=hand_r.astype(np.float32),
        fps=np.float32(24.0),
    )

    # 2. Zero-skate ground locomotion
    walk_in = make_synthetic_treadmill_walk(names, parents, rest, frames=120, fps=24.0)
    solved_walk, walk_info = solve_ground_locomotion(walk_in, names, parents, rest, mode="walk", floor_z=0.0, fps=24.0)
    walk_info["smoothness"] = check_smoothness(solved_walk, names)
    np.savez_compressed(
        out_dir / "walk_zero_skate.npz",
        world=solved_walk.astype(np.float32),
        names=np.array(names),
        parents=np.array(parents, dtype=np.int32),
        rest=rest.astype(np.float32),
        fps=np.float32(24.0),
    )
    save_contacts_json(out_dir / "walk_contacts.json", walk_info)

    # 3. 4-limb ladder climb world-contact IK
    climb_in = make_synthetic_climb(names, parents, rest, frames=144, climb_type="ladder")
    solved_climb, climb_info = solve_world_climb_contacts(
        climb_in, names, parents, rest, climb_type="ladder", min_climb_rise_m=0.75, fps=24.0
    )
    climb_info["smoothness"] = check_smoothness(solved_climb, names)
    np.savez_compressed(
        out_dir / "ladder_climb_solved.npz",
        world=solved_climb.astype(np.float32),
        names=np.array(names),
        parents=np.array(parents, dtype=np.int32),
        rest=rest.astype(np.float32),
        fps=np.float32(24.0),
    )
    save_contacts_json(out_dir / "ladder_contacts.json", climb_info)

    # 4. Bilateral hand chirality invariant verification (Y_RIG thumb fold is outermost op -> index -1)
    l_ops = bilateral_finger_rig_rotations(HAND_GESTURES["fist"], "Left")
    r_ops = bilateral_finger_rig_rotations(HAND_GESTURES["fist"], "Right")
    l_thumb_y = next(ang for ax, ang in l_ops["mixamorig:LeftHandThumb1"] if ax == (0.0, 1.0, 0.0))
    r_thumb_y = next(ang for ax, ang in r_ops["mixamorig:RightHandThumb1"] if ax == (0.0, 1.0, 0.0))
    l_idx_z = next(ang for ax, ang in l_ops["mixamorig:LeftHandIndex1"] if ax == (0.0, 0.0, 1.0))
    r_idx_z = next(ang for ax, ang in r_ops["mixamorig:RightHandIndex1"] if ax == (0.0, 0.0, 1.0))

    preview_path: str | None = None
    if render_preview:
        try:
            from reachkit.preview import render_demo_preview

            preview_path = str(render_demo_preview(out_dir))
        except ImportError:
            preview_path = None

    summary: dict[str, Any] = {
        "rig": rig_cfg,
        "intent_retarget": intent_rep,
        "ground_locomotion": {
            "root_travel_xy_m": walk_info["root_travel_xy_m"],
            "measured_stance_intervals": walk_info["measured_stance_intervals"],
            "max_locked_foot_skate_mm": walk_info["max_locked_foot_skate_mm"],
            "smoothness": walk_info["smoothness"],
        },
        "ladder_climb": {
            "hips_vertical_rise_m": climb_info["hips_vertical_rise_m"],
            "mean_active_contact_err_m": climb_info["mean_active_contact_err_m"],
            "double_airborne_frames": climb_info["double_airborne_frames"],
            "rungs": len(climb_info["props"]["rungs"]),
            "smoothness": climb_info["smoothness"],
        },
        "hand_chirality_check": {
            "thumb_Y_fold_left": round(l_thumb_y, 3),
            "thumb_Y_fold_right": round(r_thumb_y, 3),
            "thumb_Y_is_even": abs(l_thumb_y - r_thumb_y) < 1e-6 and l_thumb_y > 0.0,
            "index_Z_curl_left": round(l_idx_z, 3),
            "index_Z_curl_right": round(r_idx_z, 3),
            "index_Z_is_odd": abs(l_idx_z + r_idx_z) < 1e-6,
        },
    }
    if preview_path is not None:
        summary["preview_png"] = preview_path
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def cmd_retarget(args: argparse.Namespace) -> int:
    with np.load(args.flowhmr, allow_pickle=True) as fh:
        flow_data = {k: fh[k].copy() for k in fh.files}
    with np.load(args.rig_npz) as rig:
        names = [str(x) for x in rig["names"].tolist()]
        parents = [int(x) for x in rig["parents"].tolist()]
        rest = rig["rest"].astype(np.float64)
        rest_tails = rig["rest_tails"].astype(np.float64) if "rest_tails" in rig else None

    bone_map = _load_bone_map(args.bone_map)
    cropped = None
    if args.hands is not None:
        with np.load(args.hands) as ch:
            cropped = {k: ch[k].copy() for k in ch.files}

    world, payload = retarget_smplh_to_rig(
        flow_data,
        names,
        parents,
        rest,
        bone_map=bone_map,
        keep_global_xy=not args.remove_drift,
        include_hands=not args.body_only,
        floor_z=float(args.floor_z),
        ground_mode=("none" if args.no_ground else args.ground_mode),
        target_fps=args.fps,
        cropped_hands=cropped,
        smplh_model_path=args.smplh_model,
        rest_tails=rest_tails,
    )
    report = payload["report"]
    report["smoothness"] = check_smoothness(world, names, bone_map=bone_map)

    out_path = Path(args.output)
    if out_path.suffix.lower() == ".npz":
        _ensure_new_output_file(out_path, overwrite=args.overwrite)
        npz_path = out_path
        rep_path = out_path.with_name(f"{out_path.stem}_report.json")
    else:
        _ensure_new_output_dir(out_path, overwrite=args.overwrite)
        npz_path = out_path / "retargeted.npz"
        rep_path = out_path / "retarget_report.json"

    save_dict: dict[str, Any] = {
        "world": world.astype(np.float32),
        "names": np.array(names),
        "parents": np.array(parents, dtype=np.int32),
        "rest": rest.astype(np.float32),
        "fps": np.float32(payload["fps"]),
    }
    if payload["foot_contacts"] is not None:
        save_dict["foot_contacts"] = payload["foot_contacts"]
    if payload["hand_L"] is not None and payload["hand_R"] is not None:
        save_dict["hand_L"] = payload["hand_L"].astype(np.float32)
        save_dict["hand_R"] = payload["hand_R"].astype(np.float32)
    np.savez_compressed(npz_path, **save_dict)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_npz": str(npz_path), "report_json": str(rep_path), **report}, indent=2))
    return 0


def cmd_kinref_pack(args: argparse.Namespace) -> int:
    with np.load(args.input) as data:
        world = data["world"].astype(np.float64)
        names = [str(x) for x in data["names"].tolist()]
        parents = [int(x) for x in data["parents"].tolist()]
        rest = data["rest"].astype(np.float64)
        fps = _resolve_fps(args.fps, npz_data={"fps": data["fps"].copy()} if "fps" in data else None, default=30.0)
        verts = data["verts"].astype(np.float64) if "verts" in data else None
        faces = data["faces"].astype(np.int32) if "faces" in data else None
        weights = data["weights"].astype(np.float64) if "weights" in data else None

    if args.mesh_npz is not None:
        with np.load(args.mesh_npz) as md:
            verts = md["verts"].astype(np.float64)
            faces = md["faces"].astype(np.int32)
            weights = md["weights"].astype(np.float64)

    if verts is None or faces is None or weights is None:
        raise KeyError(
            "Mesh bind arrays ('verts', 'faces', 'weights') missing. Export your rig with "
            "`blender/export_canonical_npz.py --rest-only --include-mesh` and pass `--mesh-npz`."
        )

    bone_map = _load_bone_map(args.bone_map)
    bundle = pack_kinref_bundle(
        world,
        names,
        parents,
        rest,
        verts,
        faces,
        weights,
        fps=fps,
        samples=int(args.samples),
        bone_map=bone_map,
    )
    out_file = Path(args.output)
    _ensure_new_output_file(out_file, overwrite=args.overwrite)
    np.savez_compressed(out_file, **bundle)
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(out_file),
                "frames": int(len(world)),
                "body_joints": int(len(bundle["names"])),
                "proxy_vertices": int(len(bundle["vp"])),
                "fps": float(fps),
                "roundtrip_err_m": float(bundle["roundtrip_err_m"]),
            },
            indent=2,
        )
    )
    return 0


def cmd_kinref_unpack(args: argparse.Namespace) -> int:
    with np.load(args.kinref) as kr:
        kinref_data = {k: kr[k].copy() for k in kr.files}
    with np.load(args.bundle) as bd:
        bundle_data = {k: bd[k].copy() for k in bd.files}
    with np.load(args.direct) as dr:
        direct = dr["world"].astype(np.float64)
        names = [str(x) for x in dr["names"].tolist()]
        parents = [int(x) for x in dr["parents"].tolist()]
        rest = dr["rest"].astype(np.float64)
        extras = {
            k: dr[k].copy()
            for k in ("fps", "hand_L", "hand_R", "foot_contacts")
            if k in dr
        }

    refined = unpack_kinref_output(kinref_data, bundle_data, direct, names, parents)
    bone_map = _load_bone_map(args.bone_map)
    smooth = check_smoothness(refined, names, bone_map=bone_map)

    out_file = Path(args.output)
    _ensure_new_output_file(out_file, overwrite=args.overwrite)
    save_dict: dict[str, Any] = {
        "world": refined.astype(np.float32),
        "names": np.array(names),
        "parents": np.array(parents, dtype=np.int32),
        "rest": rest.astype(np.float32),
        **extras,
    }
    if "fps" not in save_dict:
        save_dict["fps"] = np.float32(float(np.asarray(bundle_data.get("fps", 30.0)).reshape(-1)[0]))
    np.savez_compressed(out_file, **save_dict)
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(out_file),
                "frames": int(len(refined)),
                "bones": int(len(names)),
                "smoothness": smooth,
            },
            indent=2,
        )
    )
    return 0


def cmd_intent(args: argparse.Namespace) -> int:
    with np.load(args.input) as data:
        world = data["world"].astype(np.float64)
        names = [str(x) for x in data["names"].tolist()]
        parents = [int(x) for x in data["parents"].tolist()]
        rest = data["rest"].astype(np.float64)
        npz_fps = {"fps": data["fps"].copy()} if "fps" in data else None
    intent = json.loads(Path(args.intent).read_text(encoding="utf-8"))
    rig_cfg = json.loads(Path(args.rig).read_text(encoding="utf-8")) if args.rig else None
    bone_map = _load_bone_map(args.bone_map)
    cropped = None
    if args.hands:
        with np.load(args.hands) as ch:
            cropped = {k: ch[k].copy() for k in ch.files}
    fps = _resolve_fps(args.fps, npz_data=npz_fps, intent=intent, rig_config=rig_cfg)

    solved, hand_l, hand_r, report = solve_intent_retargeting(
        world,
        names,
        parents,
        rest,
        intent,
        fps=fps,
        cropped_hands=cropped,
        rig_config=rig_cfg,
        bone_map=bone_map,
    )
    report["fps"] = fps
    report["smoothness"] = check_smoothness(solved, names, bone_map=bone_map)

    out_dir = Path(args.output)
    _ensure_new_output_dir(out_dir, overwrite=args.overwrite)
    np.savez_compressed(
        out_dir / "solved_intent.npz",
        world=solved.astype(np.float32),
        names=np.array(names),
        parents=np.array(parents, dtype=np.int32),
        rest=rest.astype(np.float32),
        hand_L=hand_l.astype(np.float32),
        hand_R=hand_r.astype(np.float32),
        fps=np.float32(fps),
    )
    (out_dir / "intent_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_contact(args: argparse.Namespace) -> int:
    with np.load(args.input) as data:
        world = data["world"].astype(np.float64)
        names = [str(x) for x in data["names"].tolist()]
        parents = [int(x) for x in data["parents"].tolist()]
        rest = data["rest"].astype(np.float64)
        npz_fps = {"fps": data["fps"].copy()} if "fps" in data else None
        extras = {k: data[k].copy() for k in ("hand_L", "hand_R") if k in data}
    bone_map = _load_bone_map(args.bone_map)
    fps = _resolve_fps(args.fps, npz_data=npz_fps)

    if args.mode in ("walk", "playful"):
        solved, info = solve_ground_locomotion(
            world,
            names,
            parents,
            rest,
            mode=args.mode,
            floor_z=float(args.floor_z),
            align_yaw_deg=args.align_yaw,
            preserve_yaw=bool(args.preserve_yaw),
            fps=fps,
            bone_map=bone_map,
        )
    else:
        solved, info = solve_world_climb_contacts(
            world, names, parents, rest, climb_type=args.mode, min_climb_rise_m=float(args.min_rise), fps=fps, bone_map=bone_map
        )
    info["smoothness"] = check_smoothness(solved, names, bone_map=bone_map)

    out_dir = Path(args.output)
    _ensure_new_output_dir(out_dir, overwrite=args.overwrite)
    np.savez_compressed(
        out_dir / f"solved_{args.mode}.npz",
        world=solved.astype(np.float32),
        names=np.array(names),
        parents=np.array(parents, dtype=np.int32),
        rest=rest.astype(np.float32),
        fps=np.float32(fps),
        **extras,
    )
    save_contacts_json(out_dir / "world_contacts.json", info)
    compact = {k: v for k, v in info.items() if k not in ("props", "contacts", "grip_L", "grip_R", "stance_L", "stance_R")}
    print(json.dumps(compact, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="reach", description="REACH: Universal humanoid mocap retargeting, hands & contact CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run CPU-only synthetic demo (intent + walk + climb + chirality)")
    p_demo.add_argument("--output", type=Path, required=True, help="New output folder for demo artifacts")
    p_demo.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output folder")
    p_demo.add_argument("--no-preview", action="store_true", help="Skip optional Pillow stick-figure preview PNG")

    p_ret = sub.add_parser("retarget", help="Retarget a FlowHMR SMPL-H clip (flowhmr_latest.npz) onto any humanoid rig")
    p_ret.add_argument("--flowhmr", type=Path, required=True, help="FlowHMR output NPZ (poses, trans, local_joints_positions)")
    p_ret.add_argument("--rig-npz", type=Path, required=True, help="Target character rest NPZ from blender/export_canonical_npz.py --rest-only")
    p_ret.add_argument("--output", type=Path, required=True, help="Output retargeted canonical .npz file (or directory)")
    p_ret.add_argument("--bone-map", type=Path, default=None, help="Optional JSON mapping canonical roles to custom rig bone names")
    p_ret.add_argument("--hands", type=Path, default=None, help="Optional Cropped-ROI MediaPipe hands NPZ to bundle as hand_L/hand_R")
    p_ret.add_argument("--fps", type=float, default=None, help="Optional target FPS (SO(3) SLERP resamples from FlowHMR FPS)")
    p_ret.add_argument("--floor-z", type=float, default=0.0, help="Ground plane height in meters (default 0.0)")
    p_ret.add_argument("--ground-mode", choices=("flat", "drift", "none"), default="flat", help="Vertical floor grounding mode (default: flat; preserves hops & climbs)")
    p_ret.add_argument("--no-ground", action="store_true", help="Alias for --ground-mode none (keep raw scaled vertical trajectory)")
    p_ret.add_argument("--remove-drift", action="store_true", help="Remove linear global XY travel drift (for stationary dances)")
    p_ret.add_argument("--body-only", action="store_true", help="Retarget 22 body joints only (leave finger bones in rest pose)")
    p_ret.add_argument("--smplh-model", type=Path, default=None, help="Optional local SMPL-H .npz model for custom rest joint centers")
    p_ret.add_argument("--overwrite", action="store_true")

    p_kp = sub.add_parser("kinref-pack", help="Pack a canonical motion NPZ + bind mesh into a KinRef C_GEO bundle")
    p_kp.add_argument("--input", type=Path, required=True, help="Direct retargeted canonical motion NPZ")
    p_kp.add_argument("--mesh-npz", type=Path, default=None, help="Rig NPZ with verts/faces/weights (from --rest-only --include-mesh)")
    p_kp.add_argument("--output", type=Path, required=True, help="Output KinRef bundle .npz path")
    p_kp.add_argument("--samples", type=int, default=1600, help="Stratified proxy vertex sample count (default 1600)")
    p_kp.add_argument("--fps", type=float, default=None, help="Optional FPS override")
    p_kp.add_argument("--bone-map", type=Path, default=None, help="Optional JSON bone map")
    p_kp.add_argument("--overwrite", action="store_true")

    p_ku = sub.add_parser("kinref-unpack", help="Unpack KinRef C_GEO output back into REACH canonical world SE(3) NPZ")
    p_ku.add_argument("--kinref", type=Path, required=True, help="Output NPZ from integrations/kinref_modal.py")
    p_ku.add_argument("--bundle", type=Path, required=True, help="KinRef bundle NPZ created by `reach kinref-pack`")
    p_ku.add_argument("--direct", type=Path, required=True, help="Original direct retargeted canonical NPZ")
    p_ku.add_argument("--output", type=Path, required=True, help="Output refined canonical .npz path")
    p_ku.add_argument("--bone-map", type=Path, default=None, help="Optional JSON bone map")
    p_ku.add_argument("--overwrite", action="store_true")

    p_int = sub.add_parser("intent", help="Apply cross-proportion intent retargeting to a canonical NPZ clip")
    p_int.add_argument("--input", type=Path, required=True, help="Canonical input NPZ (world, names, parents, rest)")
    p_int.add_argument("--intent", type=Path, required=True, help="Beat-level intent JSON manifest")
    p_int.add_argument("--rig", type=Path, default=None, help="Optional rig.json metadata (skull_clearance_m, outfit_clearance, fps)")
    p_int.add_argument("--hands", type=Path, default=None, help="Optional Cropped-ROI MediaPipe hands NPZ")
    p_int.add_argument("--bone-map", type=Path, default=None, help="Optional JSON bone map")
    p_int.add_argument("--fps", type=float, default=None, help="Clip FPS (defaults to intent/NPZ/rig fps or 24.0)")
    p_int.add_argument("--output", type=Path, required=True)
    p_int.add_argument("--overwrite", action="store_true")

    p_con = sub.add_parser("contact", help="Apply ground zero-skate or climb world-contact IK to a canonical NPZ clip")
    p_con.add_argument("--input", type=Path, required=True)
    p_con.add_argument("--mode", choices=("walk", "playful", "ladder", "rock"), default="walk")
    p_con.add_argument("--floor-z", type=float, default=0.0)
    p_con.add_argument("--align-yaw", type=float, default=None, help="Optional target initial yaw in degrees for walk/playful")
    p_con.add_argument("--preserve-yaw", action="store_true", help="Keep character's original facing yaw instead of aligning walk to +X")
    p_con.add_argument("--min-rise", type=float, default=0.72)
    p_con.add_argument("--bone-map", type=Path, default=None, help="Optional JSON bone map")
    p_con.add_argument("--fps", type=float, default=None, help="Clip FPS (defaults to NPZ fps or 24.0)")
    p_con.add_argument("--output", type=Path, required=True)
    p_con.add_argument("--overwrite", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            summary = run_synthetic_demo(args.output, overwrite=args.overwrite, render_preview=not args.no_preview)
            print(json.dumps(summary, indent=2))
            return 0
        if args.command == "retarget":
            return cmd_retarget(args)
        if args.command == "kinref-pack":
            return cmd_kinref_pack(args)
        if args.command == "kinref-unpack":
            return cmd_kinref_unpack(args)
        if args.command == "intent":
            return cmd_intent(args)
        if args.command == "contact":
            return cmd_contact(args)
        return 2
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, OSError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
