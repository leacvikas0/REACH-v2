"""Shared Blender character I/O, bone resolution, and rest-pose hand-basis helpers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Mapping

import bpy
from mathutils import Vector


def _load_resolve_humanoid_bones():
    """Load `reachkit/skeleton.py` directly without triggering `reachkit/__init__.py` (avoids SciPy inside Blender)."""
    skel_path = Path(__file__).resolve().parents[1] / "reachkit" / "skeleton.py"
    spec = importlib.util.spec_from_file_location("_reach_skeleton_standalone", skel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load skeleton module from {skel_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.resolve_humanoid_bones


resolve_humanoid_bones = _load_resolve_humanoid_bones()


def load_character_file(path: Path) -> None:
    """Open `.blend` or cleanly import `.glb`/`.gltf`/`.fbx` into an empty Blender scene."""
    ext = path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        raise ValueError(f"Unsupported character format {ext!r} for {path} (expected .blend, .glb, .gltf, or .fbx)")


def find_armature(armature_name: str | None = None):
    """Return the requested Armature object, or auto-detect the primary Armature when omitted."""
    arms = [ob for ob in bpy.data.objects if ob.type == "ARMATURE"]
    if not arms:
        raise KeyError("No Armature object found in loaded character scene.")
    if armature_name and armature_name.lower() != "auto":
        ob = bpy.data.objects.get(armature_name)
        if ob is not None and ob.type == "ARMATURE":
            return ob
        # Friendly fallback only if default "Armature" wasn't found and there is exactly 1 armature
        if armature_name == "Armature" and len(arms) == 1:
            return arms[0]
        avail = [a.name for a in arms]
        raise KeyError(f"Armature {armature_name!r} not found. Available armatures: {avail}")
    by_name = {a.name: a for a in arms}
    if "Armature" in by_name:
        return by_name["Armature"]
    return max(arms, key=lambda a: len(a.data.bones))


def load_bone_map_json(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"--bone-map must be a JSON object, got {type(raw).__name__}")
    return {str(k): str(v) for k, v in raw.items()}


def resolve_armature_roles(
    arm,
    bone_map: Mapping[str, str] | None = None,
    bone_prefix: str | None = None,
) -> dict[str, str]:
    """Return `{canonical_role: actual_blender_bone_name}` for an armature."""
    names = [b.name for b in arm.data.bones]
    merged_map = dict(bone_map) if bone_map else {}
    if bone_prefix:
        name_set = set(names)
        for side in ("Left", "Right"):
            for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                for seg in ("1", "2", "3"):
                    role = f"{side}Hand{fn}{seg}"
                    cand = f"{bone_prefix}{role}"
                    if role not in merged_map and cand in name_set:
                        merged_map[role] = cand
            hrole = f"{side}Hand"
            hcand = f"{bone_prefix}{hrole}"
            if hrole not in merged_map and hcand in name_set:
                merged_map[hrole] = hcand
    idx_map = resolve_humanoid_bones(names, bone_map=merged_map or None)
    return {role: names[i] for role, i in idx_map.items()}


def detect_hand_rig_basis(
    arm,
    role_to_bone: Mapping[str, str],
    side: str,
) -> tuple[Vector, Vector, Vector]:
    """Derive exact right-handed `(x_rig=palm_nrm, y_rig=sgn*finger_dir, z_rig=radial)` in world space.

    Matches `reachkit.hands.bilateral_finger_rig_rotations` across ANY rest orientation
    (`+X`-facing palm-forward rigs, `-Y`-facing Mixamo/SMPL-H palm-down T-pose rigs, and A-pose rigs).
    """
    sgn = 1.0 if side == "Left" else -1.0
    hb = role_to_bone.get(f"{side}Hand")
    if hb is None or hb not in arm.data.bones:
        return Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))

    mw = arm.matrix_world
    p_wrist = mw @ arm.data.bones[hb].head_local

    knuck_pts = []
    for fn in ("Index", "Middle", "Ring", "Pinky"):
        bn = role_to_bone.get(f"{side}Hand{fn}1")
        if bn and bn in arm.data.bones:
            knuck_pts.append(mw @ arm.data.bones[bn].head_local)
    if knuck_pts:
        p_knuck = sum(knuck_pts, Vector((0.0, 0.0, 0.0))) / float(len(knuck_pts))
        f_dir = p_knuck - p_wrist
    else:
        f_dir = (mw @ arm.data.bones[hb].tail_local) - p_wrist
    if f_dir.length < 1e-6:
        return Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))
    f_dir.normalize()

    b_idx1 = role_to_bone.get(f"{side}HandIndex1")
    b_pnk1 = role_to_bone.get(f"{side}HandPinky1")
    b_th1 = role_to_bone.get(f"{side}HandThumb1")
    if b_idx1 and b_pnk1 and b_idx1 in arm.data.bones and b_pnk1 in arm.data.bones:
        rad_raw = (mw @ arm.data.bones[b_idx1].head_local) - (mw @ arm.data.bones[b_pnk1].head_local)
    elif b_th1 and b_th1 in arm.data.bones:
        rad_raw = (mw @ arm.data.bones[b_th1].head_local) - p_wrist
    else:
        rad_raw = Vector((0.0, 0.0, 1.0))

    rad = rad_raw - f_dir * rad_raw.dot(f_dir)
    if rad.length < 1e-6:
        alt = Vector((0.0, 0.0, 1.0)) if abs(f_dir.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        rad = alt - f_dir * alt.dot(f_dir)
    rad.normalize()

    palm = f_dir.cross(rad) if side == "Left" else rad.cross(f_dir)
    if palm.length < 1e-6:
        return Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))
    palm.normalize()

    x_rig = palm
    y_rig = (f_dir * sgn).normalized()
    z_rig = x_rig.cross(y_rig).normalized()
    return x_rig, y_rig, z_rig
