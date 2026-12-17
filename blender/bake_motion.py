"""Bake a REACH solved canonical NPZ clip onto ANY character rig (`.blend`, `.glb`, `.gltf`, `.fbx`)
and export `.blend` and/or a unified 1-clip `.glb`.

Run inside Blender 5.2+:
  blender --background --factory-startup --python blender/bake_motion.py -- \
    --rig character.glb --npz runs/clip_retargeted.npz \
    --output-glb runs/clip_animated.glb

Supports:
  - Direct `.blend`, `.glb`, `.gltf`, and `.fbx` character inputs with automatic armature detection.
  - Full armature-transform & scale invariance (1.0-scale Blender rigs AND 0.01-scale Mixamo FBX imports).
  - Universal bone naming (Mixamo `mixamorig:*`, plain `Hips`/`LeftHandThumb1`, Blender `.L/.R`,
    VRM `J_Bip_*`, UE5, or explicit `--bone-map`).
  - Optional 10-finger anatomical angles (`hand_L`, `hand_R` in NPZ) or climb grip curves
    (`grip_L`, `grip_R` in `--contacts world_contacts.json`) with automatic rest-pose palm-basis
    calibration (accurate on `-Y`-facing, `+X`-facing, T-pose, and A-pose rigs).
  - Unified single-clip glTF 2.0 / GLB export verified by `blender/verify_glb.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _rig_io import (
    detect_hand_rig_basis,
    find_armature,
    load_bone_map_json,
    load_character_file,
    resolve_armature_roles,
)

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")

RELAXED_HAND = np.array(
    [
        [0.22, 0.15, 0.12, 0.18],
        [0.18, 0.22, 0.14, 0.08],
        [0.24, 0.28, 0.18, 0.00],
        [0.32, 0.36, 0.22, -0.06],
        [0.40, 0.42, 0.26, -0.14],
    ],
    dtype=np.float64,
)

FIST_HAND = np.array(
    [
        [0.72, 0.45, 0.45, 0.84],
        [1.34, 1.54, 1.14, 0.02],
        [1.36, 1.56, 1.16, 0.00],
        [1.38, 1.58, 1.18, -0.04],
        [1.40, 1.60, 1.20, -0.08],
    ],
    dtype=np.float64,
)


def topological_order(parents: list[int]) -> list[int]:
    n = len(parents)
    order: list[int] = []
    state = [0] * n

    def visit(i: int) -> None:
        if state[i] == 2:
            return
        if state[i] == 1:
            raise ValueError(f"Cycle detected in bone hierarchy at index {i}")
        state[i] = 1
        p = int(parents[i])
        if p >= 0:
            visit(p)
        state[i] = 2
        order.append(i)

    for idx in range(n):
        visit(idx)
    return order


def bone_local_rot(arm, bone, axis_world: Vector, angle_rad: float) -> Quaternion:
    """Convert a world-space canonical rig axis rotation into bone-local space (immune to arm rotation & scale)."""
    if abs(angle_rad) < 1e-6:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    axis_arm = arm.matrix_world.to_quaternion().inverted() @ axis_world
    axis_local = (bone.matrix_local.to_3x3().inverted() @ axis_arm).normalized()
    return Quaternion(axis_local, angle_rad)


def apply_hand_angles_frame(
    arm,
    side: str,
    angles_5x4: np.ndarray,
    role_to_bone: Mapping[str, str],
    hand_basis: tuple[Vector, Vector, Vector],
) -> list[str]:
    """Apply canonical 5x4 hand angles to pose bones using auto-calibrated rest hand basis."""
    sgn = 1.0 if side == "Left" else -1.0
    x_rig, y_rig, z_rig = hand_basis
    touched: list[str] = []

    t_opp, t_ip1, t_ip2, t_fold = [float(x) for x in angles_5x4[0]]
    t_pos = max(0.0, t_fold)
    for sfx, ops in (
        ("Thumb1", [(z_rig, -sgn * t_opp), (x_rig, -sgn * (0.48 * t_fold)), (y_rig, t_fold)]),
        ("Thumb2", [(z_rig, -sgn * t_ip1), (y_rig, 0.50 * t_pos)]),
        ("Thumb3", [(z_rig, -sgn * t_ip2), (y_rig, 0.40 * t_pos)]),
    ):
        bn = role_to_bone.get(f"{side}Hand{sfx}")
        if bn and bn in arm.pose.bones:
            q = Quaternion((1.0, 0.0, 0.0, 0.0))
            for ax, ang in ops:
                q = bone_local_rot(arm, arm.data.bones[bn], ax, ang) @ q
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q
            touched.append(bn)

    for fi, fname in enumerate(FINGERS[1:], start=1):
        mcp, pip, dip, splay = [float(x) for x in angles_5x4[fi]]
        for sfx, ops in (
            (f"{fname}1", [(z_rig, -sgn * mcp), (x_rig, sgn * splay)]),
            (f"{fname}2", [(z_rig, -sgn * pip)]),
            (f"{fname}3", [(z_rig, -sgn * dip)]),
        ):
            bn = role_to_bone.get(f"{side}Hand{sfx}")
            if bn and bn in arm.pose.bones:
                q = Quaternion((1.0, 0.0, 0.0, 0.0))
                for ax, ang in ops:
                    q = bone_local_rot(arm, arm.data.bones[bn], ax, ang) @ q
                pb = arm.pose.bones[bn]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = q
                touched.append(bn)
    return touched


def orthonormal_mat3(m3: np.ndarray) -> Matrix:
    u, _, vt = np.linalg.svd(m3)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return Matrix(((r[0, 0], r[0, 1], r[0, 2]), (r[1, 0], r[1, 1], r[1, 2]), (r[2, 0], r[2, 1], r[2, 2])))


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Bake REACH solved NPZ onto a character rig (.blend/.glb/.gltf/.fbx) and export .blend/.glb")
    ap.add_argument("--rig", type=Path, required=True, help="Input character .blend, .glb, .gltf, or .fbx file")
    ap.add_argument("--npz", type=Path, required=True, help="Solved canonical NPZ file")
    ap.add_argument("--armature", default=None, help="Armature object name (auto-detected when omitted)")
    ap.add_argument("--contacts", type=Path, default=None, help="Optional world_contacts.json for grip_L/grip_R")
    ap.add_argument("--bone-map", type=Path, default=None, help="Optional JSON bone map for custom finger/hips naming")
    ap.add_argument("--output-blend", type=Path, default=None, help="Optional baked .blend output path")
    ap.add_argument("--output-glb", type=Path, default=None, help="Optional unified single-clip .glb output path")
    ap.add_argument("--fps", type=float, default=None, help="Override playback FPS (defaults to NPZ fps or 24)")
    ap.add_argument("--action-name", default="REACH_Motion", help="Action clip name")
    ap.add_argument("--bone-prefix", default=None, help="Optional legacy finger prefix hint (e.g. 'mixamorig:')")
    args = ap.parse_args(argv)

    if args.output_blend is None and args.output_glb is None:
        raise ValueError("Provide at least one of --output-blend or --output-glb")

    with np.load(args.npz) as data:
        world = data["world"].astype(np.float64)
        names = [str(x) for x in data["names"].tolist()]
        parents = [int(x) for x in data["parents"].tolist()]
        t_len = int(world.shape[0])
        fps = float(args.fps) if args.fps is not None else (float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 24.0)
        hand_l = data["hand_L"].astype(np.float64) if "hand_L" in data else None
        hand_r = data["hand_R"].astype(np.float64) if "hand_R" in data else None
    if hand_l is None and hand_r is None and args.contacts is not None and args.contacts.is_file():
        cinfo = json.loads(args.contacts.read_text(encoding="utf-8"))
        if "grip_L" in cinfo and "grip_R" in cinfo:
            gl = np.clip(np.asarray(cinfo["grip_L"], dtype=np.float64), 0.0, 1.0)
            gr = np.clip(np.asarray(cinfo["grip_R"], dtype=np.float64), 0.0, 1.0)
            hand_l = np.array([(1.0 - gl[min(f, len(gl) - 1)]) * RELAXED_HAND + gl[min(f, len(gl) - 1)] * FIST_HAND for f in range(t_len)])
            hand_r = np.array([(1.0 - gr[min(f, len(gr) - 1)]) * RELAXED_HAND + gr[min(f, len(gr) - 1)] * FIST_HAND for f in range(t_len)])

    load_character_file(args.rig)
    scene = bpy.context.scene
    arm = find_armature(args.armature)
    user_bmap = load_bone_map_json(args.bone_map)
    role_to_bone = resolve_armature_roles(arm, bone_map=user_bmap, bone_prefix=args.bone_prefix)
    hips_bone_name = role_to_bone.get("Hips", "")

    # Clear prior actions/NLA tracks on all objects so glTF exports a single clean clip
    for ob in bpy.data.objects:
        if ob.animation_data:
            ob.animation_data.action = None
            for tr in list(ob.animation_data.nla_tracks):
                ob.animation_data.nla_tracks.remove(tr)

    arm.animation_data_create()
    action = bpy.data.actions.new(name=args.action_name)
    arm.animation_data.action = action
    if hasattr(action, "slots") and len(action.slots) == 0:
        slot = action.slots.new(id_type="OBJECT", name=arm.name)
        arm.animation_data.action_slot = slot

    scene.render.fps = max(1, int(round(fps)))
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = t_len

    # Decompose armature world transform cleanly so 0.01-scaled Mixamo rigs bake without scale blowup
    arm_w_inv = arm.matrix_world.inverted()
    arm_rot_w = arm.matrix_world.to_quaternion().to_matrix()
    arm_rot_w_inv = arm_rot_w.transposed()

    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))

    order = topological_order(parents)
    pose_map = {n: arm.pose.bones[n] for n in names if n in arm.pose.bones}
    bone_map = {n: arm.data.bones[n] for n in names if n in arm.data.bones}

    hand_basis_l = detect_hand_rig_basis(arm, role_to_bone, "Left") if hand_l is not None else None
    hand_basis_r = detect_hand_rig_basis(arm, role_to_bone, "Right") if hand_r is not None else None

    finger_override_names: set[str] = set()
    for side, h_arr in (("Left", hand_l), ("Right", hand_r)):
        if h_arr is None:
            continue
        for fn in FINGERS:
            for ph in ("1", "2", "3"):
                bn = role_to_bone.get(f"{side}Hand{fn}{ph}")
                if bn:
                    finger_override_names.add(bn)

    driven_bones: set[str] = set()
    prev_quats: dict[str, Quaternion] = {}

    for f in range(t_len):
        fr = f + 1
        scene.frame_set(fr)
        arm_pose_mats: dict[str, Matrix] = {}

        for idx in order:
            bname = names[idx]
            if bname not in pose_map:
                continue
            r_w = orthonormal_mat3(world[f, idx, :3, :3])
            p_w = Vector((float(world[f, idx, 0, 3]), float(world[f, idx, 1, 3]), float(world[f, idx, 2, 3])))
            r_arm = arm_rot_w_inv @ r_w
            p_arm = arm_w_inv @ p_w
            m_arm = Matrix.Translation(p_arm) @ r_arm.to_4x4()
            arm_pose_mats[bname] = m_arm

            if bname in finger_override_names:
                continue

            pb = pose_map[bname]
            bn = bone_map[bname]
            if bn.parent is None:
                m_basis = bn.matrix_local.inverted() @ m_arm
                pb.location = m_basis.to_translation()
                q = m_basis.to_quaternion()
                key_loc = True
            else:
                pname = bn.parent.name
                m_par = arm_pose_mats.get(pname)
                if m_par is None:
                    # Parent wasn't in NPZ (e.g. Root bone above Hips); use current armature-space parent pose
                    m_par = arm.pose.bones[pname].matrix.copy()
                m_basis = bn.matrix_local.inverted() @ bn.parent.matrix_local @ m_par.inverted() @ m_arm
                q = m_basis.to_quaternion()
                t_basis = m_basis.to_translation()
                is_hips = (bname == hips_bone_name) or bname.lower().endswith("hips") or bname.lower().endswith("pelvis")
                if not bn.use_connect and (is_hips or t_basis.length > 1e-4):
                    pb.location = t_basis
                    key_loc = True
                else:
                    pb.location = Vector((0.0, 0.0, 0.0))
                    key_loc = False

            if bname in prev_quats and q.dot(prev_quats[bname]) < 0.0:
                q = -q
            prev_quats[bname] = q.copy()
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)
            if key_loc:
                pb.keyframe_insert(data_path="location", frame=fr)
            driven_bones.add(bname)

        if hand_l is not None and hand_basis_l is not None:
            for bn in apply_hand_angles_frame(arm, "Left", hand_l[min(f, len(hand_l) - 1)], role_to_bone, hand_basis_l):
                pb = arm.pose.bones[bn]
                q = pb.rotation_quaternion.copy()
                if bn in prev_quats and q.dot(prev_quats[bn]) < 0.0:
                    q = -q
                    pb.rotation_quaternion = q
                prev_quats[bn] = q.copy()
                pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)
                driven_bones.add(bn)
        if hand_r is not None and hand_basis_r is not None:
            for bn in apply_hand_angles_frame(arm, "Right", hand_r[min(f, len(hand_r) - 1)], role_to_bone, hand_basis_r):
                pb = arm.pose.bones[bn]
                q = pb.rotation_quaternion.copy()
                if bn in prev_quats and q.dot(prev_quats[bn]) < 0.0:
                    q = -q
                    pb.rotation_quaternion = q
                prev_quats[bn] = q.copy()
                pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)
                driven_bones.add(bn)

    bpy.context.view_layer.update()

    if args.output_blend is not None:
        args.output_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output_blend))

    if args.output_glb is not None:
        args.output_glb.parent.mkdir(parents=True, exist_ok=True)
        # Export only armature + skinned/parented meshes cleanly as one unified clip
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        for ob in bpy.data.objects:
            if ob.type == "MESH" and (ob.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers)):
                ob.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.export_scene.gltf(
            filepath=str(args.output_glb),
            export_format="GLB",
            use_selection=True,
            export_animations=True,
            export_animation_mode="ACTIVE_ACTIONS",
            export_nla_strips=False,
            export_force_sampling=True,
            export_frame_range=True,
            export_optimize_animation_size=False,
        )

    print(
        json.dumps(
            {
                "ok": True,
                "armature": arm.name,
                "frames": t_len,
                "fps": fps,
                "driven_bones": len(driven_bones),
                "has_hand_L": hand_l is not None,
                "has_hand_R": hand_r is not None,
                "output_blend": str(args.output_blend) if args.output_blend else None,
                "output_glb": str(args.output_glb) if args.output_glb else None,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
