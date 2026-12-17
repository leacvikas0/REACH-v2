"""Binary glTF header + fresh-scene Blender re-import verifier for unified 1-clip game-ready GLBs.

Run inside Blender 5.2+:
  blender --background --factory-startup --python blender/verify_glb.py -- \
    --glbs path/to/clip_a.glb path/to/clip_b.glb --out-json report.json
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _rig_io import load_bone_map_json, resolve_armature_roles


def verify_one_glb(
    glb_path: Path,
    min_bones: int = 18,
    require_morphs: bool = False,
    require_root_motion: bool = False,
    bone_map: dict[str, str] | None = None,
) -> dict:
    with open(glb_path, "rb") as f:
        magic, _ver, _length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Bad GLB magic in {glb_path.name}"
        clen, _ctype = struct.unpack("<II", f.read(8))
        gltf_json = json.loads(f.read(clen).decode("utf-8"))

    anims = gltf_json.get("animations", [])
    assert len(anims) == 1, f"{glb_path.name}: expected 1 unified animation clip, got {len(anims)}"
    ch_paths: dict[str, int] = {}
    for ch in anims[0].get("channels", []):
        tp = ch["target"]["path"]
        ch_paths[tp] = ch_paths.get(tp, 0) + 1
    assert ch_paths.get("rotation", 0) >= min_bones, f"{glb_path.name}: expected >={min_bones} rotation channels, got {ch_paths}"
    if require_morphs:
        assert ch_paths.get("weights", 0) >= 1, f"{glb_path.name}: missing animated morph weight channels ({ch_paths})"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"Expected 1 armature in {glb_path.name}, got {len(arms)}"
    arm = arms[0]
    n_bones = len(arm.data.bones)
    assert n_bones >= min_bones, f"{glb_path.name}: expected >={min_bones} bones, got {n_bones}"
    assert arm.animation_data and arm.animation_data.action, f"{glb_path.name}: missing armature animation"

    scene = bpy.context.scene
    f_end = max(24, int(round(arm.animation_data.action.frame_range[1])))
    roles = resolve_armature_roles(arm, bone_map=bone_map)
    hips_bone = roles.get(
        "Hips",
        next(
            (b.name for b in arm.data.bones if any(k in b.name.lower() for k in ("hips", "pelvis"))),
            next((b.name for b in arm.data.bones if b.parent is None), arm.data.bones[0].name),
        ),
    )
    finger_bones = [
        roles[f"{side}Hand{fn}{seg}"]
        for side in ("Left", "Right")
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for seg in ("1", "2", "3")
        if f"{side}Hand{fn}{seg}" in roles
    ]
    hips_pos, finger_angles = [], []
    first_quats: dict[str, tuple[float, float, float, float]] = {}
    max_bone_rot_deg = 0.0
    for fr in range(1, f_end + 1, 4):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        hips_pos.append(np.array(arm.matrix_world @ arm.pose.bones[hips_bone].head))
        for pb in arm.pose.bones:
            q = pb.rotation_quaternion
            qt = (float(q.w), float(q.x), float(q.y), float(q.z))
            if pb.name not in first_quats:
                first_quats[pb.name] = qt
            else:
                q0 = first_quats[pb.name]
                dot = abs(q0[0] * qt[0] + q0[1] * qt[1] + q0[2] * qt[2] + q0[3] * qt[3])
                ang = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))
                max_bone_rot_deg = max(max_bone_rot_deg, ang)
        fmx = 0.0
        for fb in finger_bones:
            q = arm.pose.bones[fb].rotation_quaternion
            fmx = max(fmx, 2.0 * math.acos(max(-1.0, min(1.0, abs(q.w)))))
        finger_angles.append(fmx)

    hips_span = float(np.linalg.norm(np.ptp(np.array(hips_pos), axis=0)))
    finger_max_deg = float(math.degrees(max(finger_angles))) if finger_angles else 0.0
    if require_root_motion:
        assert hips_span > 0.01, f"{glb_path.name}: root appears static (span={hips_span:.4f} m)"
    else:
        assert hips_span > 0.01 or max_bone_rot_deg > 3.0, (
            f"{glb_path.name}: animation appears completely static "
            f"(hips_span={hips_span:.4f} m, max_bone_rot_deg={max_bone_rot_deg:.2f})"
        )

    return {
        "glb": glb_path.name,
        "size_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "bones": n_bones,
        "rotation_channels": ch_paths.get("rotation", 0),
        "morph_weight_channels": ch_paths.get("weights", 0),
        "finger_bones": len(finger_bones),
        "finger_bone_max_deg": round(finger_max_deg, 1),
        "max_bone_rot_deg": round(max_bone_rot_deg, 1),
        "hips_travel_m": round(hips_span, 3),
        "passed": True,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Verify unified single-clip game-ready GLB exports")
    ap.add_argument("--glbs", nargs="+", type=Path, required=True)
    ap.add_argument("--min-bones", type=int, default=18)
    ap.add_argument("--require-morphs", action="store_true")
    ap.add_argument("--require-root-motion", action="store_true")
    ap.add_argument("--bone-map", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    bmap = load_bone_map_json(args.bone_map)
    results = [
        verify_one_glb(
            p,
            min_bones=args.min_bones,
            require_morphs=args.require_morphs,
            require_root_motion=args.require_root_motion,
            bone_map=bmap,
        )
        for p in args.glbs
    ]
    payload = {"all_passed": all(r["passed"] for r in results), "glbs": results}
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
