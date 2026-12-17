"""Export a character rig (`.blend`, `.glb`, `.gltf`, or `.fbx`) into REACH's canonical NPZ format.

Two common modes inside Blender 5.2+:

  1. Rest-pose export for `reach retarget` (and optional `--include-mesh` for `reach kinref-pack`):
     blender --background --factory-startup --python blender/export_canonical_npz.py -- \
       --input character.glb --rest-only --include-mesh --output runs/character_rest.npz

  2. Full animated clip export (`world`, `names`, `parents`, `rest`, `rest_tails`, `fps`):
     blender --background --factory-startup --python blender/export_canonical_npz.py -- \
       --input character_animated.blend --output runs/clip_canonical.npz

Guarantees:
  - Strict topological bone ordering (`parents[i] < i` for every non-root bone).
  - Exact unit-determinant `SO(3)` rotation blocks even on scaled Mixamo FBX rigs (`Armature.scale = 0.01`).
  - Meter-scale world translations + `rest_tails` + optional skinned bind mesh (`verts`, `faces`, `weights`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _rig_io import find_armature, load_character_file


def _topological_bones(arm) -> list:
    bones = list(arm.data.bones)
    by_name = {b.name: b for b in bones}
    visited: set[str] = set()
    ordered = []

    def visit(b) -> None:
        if b.name in visited:
            return
        if b.parent is not None and b.parent.name in by_name:
            visit(b.parent)
        visited.add(b.name)
        ordered.append(b)

    for b in bones:
        visit(b)
    return ordered


def _rigid_world_mat4(m_world) -> np.ndarray:
    """Convert a Blender 4x4 world matrix into a pure SE(3) matrix (unit SO(3) rotation + meter translation)."""
    q = m_world.to_quaternion()
    r = q.to_matrix()
    p = m_world.to_translation()
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = np.array(r, dtype=np.float64)
    out[:3, 3] = np.array([p.x, p.y, p.z], dtype=np.float64)
    return out


def _extract_skinned_bind_mesh(arm, bone_idx_map: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect all meshes skinned to `arm` in world bind pose with triangulated faces and normalized weights."""
    # Force armature into REST pose so exported mesh vertices match `rest` exactly
    prev_pos = arm.data.pose_position
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()

    n_bones = len(bone_idx_map)
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    v_offset = 0

    try:
        mesh_objs = [
            ob for ob in bpy.data.objects
            if ob.type == "MESH"
            and (ob.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers))
        ]
        for ob in mesh_objs:
            me = ob.data
            if len(me.vertices) == 0:
                continue
            mw = ob.matrix_world
            n_v = len(me.vertices)
            v_arr = np.empty((n_v, 3), dtype=np.float64)
            w_arr = np.zeros((n_v, n_bones), dtype=np.float64)
            vgs = {vg.index: vg.name for vg in ob.vertex_groups}

            for vi, v in enumerate(me.vertices):
                pw = mw @ v.co
                v_arr[vi] = (pw.x, pw.y, pw.z)
                for g in v.groups:
                    bname = vgs.get(g.group)
                    bi = bone_idx_map.get(bname) if bname is not None else None
                    if bi is not None and g.weight > 0.0:
                        w_arr[vi, bi] += float(g.weight)

            # Triangulate polygons cleanly via bmesh copy without altering original mesh
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.verts.ensure_lookup_table()
            tris = np.array([[loop.vert.index + v_offset for loop in f.loops] for f in bm.faces if len(f.loops) == 3], dtype=np.int32)
            bm.free()

            w_sum = w_arr.sum(axis=1, keepdims=True)
            # Only keep meshes that have skinning weights on this armature (or attach rigidly to parent bone if parented)
            if float(w_sum.max()) < 1e-6:
                if ob.parent == arm and ob.parent_bone in bone_idx_map:
                    w_arr[:, bone_idx_map[ob.parent_bone]] = 1.0
                else:
                    continue
            else:
                zero_mask = (w_sum[:, 0] < 1e-6)
                if np.any(zero_mask):
                    w_arr[zero_mask, 0] = 1.0
                    w_sum = w_arr.sum(axis=1, keepdims=True)
                w_arr /= np.maximum(w_sum, 1e-8)

            all_verts.append(v_arr)
            all_weights.append(w_arr)
            if len(tris):
                all_faces.append(tris)
            v_offset += n_v
    finally:
        arm.data.pose_position = prev_pos
        bpy.context.view_layer.update()

    if not all_verts:
        raise ValueError(f"No skinned meshes found attached to armature {arm.name!r} for --include-mesh.")
    verts = np.concatenate(all_verts, axis=0)
    weights = np.concatenate(all_weights, axis=0)
    faces = np.concatenate(all_faces, axis=0) if all_faces else np.empty((0, 3), dtype=np.int32)
    return verts, faces, weights


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Export a character rig (.blend/.glb/.gltf/.fbx) to REACH canonical NPZ")
    ap.add_argument("--input", type=Path, required=True, help="Input .blend, .glb, .gltf, or .fbx file")
    ap.add_argument("--output", type=Path, required=True, help="Destination .npz file")
    ap.add_argument("--armature", default=None, help="Armature object name (auto-detected when omitted)")
    ap.add_argument("--rest-only", action="store_true", help="Export rest bind skeleton only (1 frame) for `reach retarget`")
    ap.add_argument("--include-mesh", action="store_true", help="Also export bind-pose skinned verts/faces/weights for `reach kinref-pack`")
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    args = ap.parse_args(argv)

    load_character_file(args.input)
    scene = bpy.context.scene
    arm = find_armature(args.armature)

    bones = _topological_bones(arm)
    names = [b.name for b in bones]
    idx_map = {n: i for i, n in enumerate(names)}
    parents = [-1 if b.parent is None else idx_map[b.parent.name] for b in bones]
    rest = np.stack([_rigid_world_mat4(arm.matrix_world @ b.matrix_local) for b in bones], axis=0)
    rest_tails = np.array(
        [[float(v.x), float(v.y), float(v.z)] for v in (arm.matrix_world @ b.tail_local for b in bones)],
        dtype=np.float64,
    )

    fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    save_payload: dict[str, np.ndarray] = {
        "names": np.array(names),
        "parents": np.array(parents, dtype=np.int32),
        "rest": rest.astype(np.float32),
        "rest_tails": rest_tails.astype(np.float32),
        "fps": np.float32(fps),
    }

    if args.rest_only:
        save_payload["world"] = rest[None].astype(np.float32)
        n_frames = 1
    else:
        f0 = args.start_frame if args.start_frame is not None else int(scene.frame_start)
        f1 = args.end_frame if args.end_frame is not None else int(scene.frame_end)
        frames = list(range(f0, f1 + 1))
        world = np.zeros((len(frames), len(bones), 4, 4), dtype=np.float64)
        for fi, fr in enumerate(frames):
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            for bi, bname in enumerate(names):
                world[fi, bi] = _rigid_world_mat4(arm.matrix_world @ arm.pose.bones[bname].matrix)
        save_payload["world"] = world.astype(np.float32)
        n_frames = len(frames)

    mesh_stats: dict[str, int] = {}
    if args.include_mesh:
        verts, faces, weights = _extract_skinned_bind_mesh(arm, idx_map)
        save_payload["verts"] = verts.astype(np.float32)
        save_payload["faces"] = faces.astype(np.int32)
        save_payload["weights"] = weights.astype(np.float32)
        mesh_stats = {"verts": int(len(verts)), "faces": int(len(faces))}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **save_payload)
    print(
        json.dumps(
            {
                "ok": True,
                "armature": arm.name,
                "rest_only": bool(args.rest_only),
                "frames": n_frames,
                "bones": len(bones),
                "fps": round(fps, 3),
                **mesh_stats,
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
