"""Upgrade any humanoid character's hand meshes to seamless geodesic palm-knuckle skinning.

Run inside Blender 5.2+:
  blender --background --factory-startup --python blender/upgrade_hand_rig.py -- \
    --input character.blend --output character_v5_hands.blend \
    --armature Armature --left-mesh LeftHandMesh --right-mesh RightHandMesh

Features:
  - Armature-local vertex transform invariance (works with non-identity mesh/armature transforms).
  - Scale-adaptive geodesic palm-to-MCP smoothstep falloff (scales automatically from chibi to adult rigs).
  - Safe on combined full-body meshes: only modifies vertices belonging to the targeted hand, preserving
    all torso/head/leg vertex groups intact.
  - Strict 0.0% cross-finger bleed (index bending never drags middle/ring/pinky).
  - 8 passes of bidirectional Palm <-> Finger1 Laplacian diffusion.
  - Dual Quaternion volume preservation (`use_deform_preserve_volume = True`).
  - Top-4 weight normalization per vertex for 100% lossless glTF 2.0 / GLB export.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _rig_io import find_armature, load_bone_map_json, load_character_file, resolve_armature_roles

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def smoothstep(u: float) -> float:
    t = max(0.0, min(1.0, u))
    return t * t * (3.0 - 2.0 * t)


def finger_cat(vg_name: str) -> str:
    low = vg_name.lower()
    for f in FINGERS:
        if f.lower() in low:
            return f
    if "little" in low:
        return "Pinky"
    if "hand" in low or "wrist" in low:
        return "Palm"
    return "Other"


def pt_seg_dist_and_t(pt: Vector, a: Vector, b: Vector) -> tuple[float, float]:
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-12:
        return (pt - a).length, 0.0
    t = max(0.0, min(1.0, float((pt - a).dot(ab) / l2)))
    return (pt - (a + ab * t)).length, t


def upgrade_hand_mesh(
    ob,
    arm,
    side: str,
    bone_prefix: str | None = None,
    bone_map: dict[str, str] | None = None,
) -> dict:
    """Apply seamless geodesic Palm <-> Finger1 skinning with 0% cross-finger bleed and <=4 weights/vert."""
    me = ob.data
    vgs = {vg.index: vg.name for vg in ob.vertex_groups}
    role_to_bone = resolve_armature_roles(arm, bone_map=bone_map, bone_prefix=bone_prefix)
    palm_name = role_to_bone[f"{side}Hand"]
    forearm_name = role_to_bone[f"{side}ForeArm"]

    # Transform mesh vertices into armature-local space so non-identity object transforms match bone.head_local
    mesh_to_arm = arm.matrix_world.inverted() @ ob.matrix_world
    pts_arm = {v.index: (mesh_to_arm @ v.co) for v in me.vertices}

    chains: dict[str, list[tuple[str, Vector, Vector]]] = {}
    phalanx_lens: list[float] = []
    for fn in FINGERS:
        n1 = role_to_bone[f"{side}Hand{fn}1"]
        n2 = role_to_bone[f"{side}Hand{fn}2"]
        n3 = role_to_bone[f"{side}Hand{fn}3"]
        b1 = arm.data.bones[n1]
        b2 = arm.data.bones[n2]
        b3 = arm.data.bones[n3]
        chains[fn] = [
            (n1, b1.head_local.copy(), b1.tail_local.copy()),
            (n2, b2.head_local.copy(), b2.tail_local.copy()),
            (n3, b3.head_local.copy(), b3.tail_local.copy()),
        ]
        phalanx_lens.append(float((b1.tail_local - b1.head_local).length))
    hand_head = arm.data.bones[palm_name].head_local.copy()

    # Account for armature world scale (e.g. 0.01 on Mixamo FBX imports) so physical falloffs stay invariant
    arm_sc_v = arm.matrix_world.to_scale()
    arm_scale = max(1e-6, (abs(arm_sc_v.x) + abs(arm_sc_v.y) + abs(arm_sc_v.z)) / 3.0)
    ref_l1_arm = sorted(phalanx_lens)[len(phalanx_lens) // 2]
    ref_l1_m = ref_l1_arm * arm_scale
    s_phys = max(0.70, min(2.4, ref_l1_m / 0.014))
    s_hand = s_phys / arm_scale

    # Identify target vertices: 100% of vertices on an isolated hand mesh, OR strictly vertices that ALREADY
    # carry hand weight (`w_hand > 0.05`) on a combined single-mesh character so pure ForeArm/body weights are never touched!
    hand_group_names = {palm_name} | {seg[0] for segs in chains.values() for seg in segs}
    other_body_verts = 0
    target_vids: set[int] = set()
    for v in me.vertices:
        w_hand = sum(g.weight for g in v.groups if vgs[g.group] in hand_group_names)
        w_other = sum(g.weight for g in v.groups if vgs[g.group] not in hand_group_names and vgs[g.group] != forearm_name)
        if w_other > 0.25:
            other_body_verts += 1
        if w_hand > 0.05:
            target_vids.add(v.index)

    is_combined_mesh = other_body_verts > 0
    if not is_combined_mesh:
        target_vids = {v.index for v in me.vertices}
    if not target_vids:
        raise ValueError(f"No vertices associated with {side} hand found on mesh {ob.name!r}")

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    adj = {
        v.index: [
            (e.other_vert(v).index, float((pts_arm[v.index] - pts_arm[e.other_vert(v).index]).length))
            for e in v.link_edges
            if e.other_vert(v).index in target_vids
        ]
        for v in bm.verts
        if v.index in target_vids
    }
    bm.free()

    def chain_arc_and_dist(pt: Vector, fn: str) -> tuple[float, float, float, float]:
        segs = chains[fn]
        _, p0, p1 = segs[0]
        _, _, p2 = segs[1]
        _, _, p3 = segs[2]
        d1 = (p1 - p0).normalized()
        d2 = (p2 - p1).normalized()
        d3 = (p3 - p2).normalized()
        l1 = (p1 - p0).length
        l2 = (p2 - p1).length
        s1 = float((pt - p0).dot(d1))
        if s1 <= l1:
            s = s1
        else:
            s2 = float((pt - p1).dot(d2))
            s = (l1 + max(0.0, s2)) if s2 <= l2 else (l1 + l2 + max(0.0, float((pt - p2).dot(d3))))
        md = min(
            pt_seg_dist_and_t(pt, p0, p1)[0],
            pt_seg_dist_and_t(pt, p1, p2)[0],
            pt_seg_dist_and_t(pt, p2, p3)[0],
        )
        return s, md, l1, l2

    v_forearm_w = {}
    for vi in target_vids:
        v = me.vertices[vi]
        fw = sum(g.weight for g in v.groups if vgs[g.group] == forearm_name)
        v_forearm_w[vi] = min(0.95 if is_combined_mesh else 0.60, fw)

    v_owner: dict[int, str] = {}
    v_gap_ratio: dict[int, float] = {}
    for vi in target_vids:
        pt = pts_arm[vi]
        scored = []
        for fn in FINGERS:
            s, md, l1, l2 = chain_arc_and_dist(pt, fn)
            pen = md + (abs(s + 0.018 * s_hand) * 1.4 if s < -0.018 * s_hand else 0.0)
            scored.append((pen, fn, s, md, l1, l2))
        scored.sort(key=lambda x: x[0])
        pen0, fn0 = scored[0][0], scored[0][1]
        pen1, fn1 = scored[1][0], scored[1][1]
        v_gap_ratio[vi] = 1.0 if ("Thumb" in (fn0, fn1)) else smoothstep(max(0.0, pen1 - pen0) / (0.0040 * s_hand))
        v_owner[vi] = fn0

    # 3 majority-smoothing passes remove stray isolated ownership islands
    for _ in range(3):
        nxt = dict(v_owner)
        for vi, ow in v_owner.items():
            nbrs = [nb for nb, _ in adj[vi]]
            if not nbrs:
                continue
            top_o, top_c = collections.Counter(v_owner[nb] for nb in nbrs).most_common(1)[0]
            if top_o != ow and top_c >= max(3, int(len(nbrs) * 0.65)):
                nxt[vi] = top_o
        v_owner = nxt

    weights: dict[int, dict[str, float]] = {}
    for vi in target_vids:
        pt = pts_arm[vi]
        fn = v_owner[vi]
        segs = chains[fn]
        b1_nm, b2_nm, b3_nm = segs[0][0], segs[1][0], segs[2][0]
        s, md, l1, l2 = chain_arc_and_dist(pt, fn)

        if fn == "Thumb":
            u_mcp = smoothstep((s + 0.0135 * s_hand) / (0.0215 * s_hand))
            u_rad = 1.0 - smoothstep((md - 0.013 * s_hand) / (0.014 * s_hand))
            u_base = u_mcp * (u_rad if s < 0.002 * s_hand else 1.0)
            b_pip, b_dip = 0.0055 * s_hand, 0.0045 * s_hand
        else:
            u_mcp = smoothstep((s + 0.0105 * s_hand) / (0.0190 * s_hand))
            if s < 0.002 * s_hand:
                web_guard = 0.35 + 0.65 * v_gap_ratio[vi]
                u_rad = 1.0 - smoothstep((md - 0.010 * s_hand) / (0.011 * s_hand))
                u_base = u_mcp * u_rad * web_guard
            else:
                u_base = u_mcp
            b_pip, b_dip = 0.0050 * s_hand, 0.0042 * s_hand

        u_pip = smoothstep((s - (l1 - b_pip)) / (2.0 * b_pip))
        u_dip = smoothstep((s - (l1 + l2 - b_dip)) / (2.0 * b_dip))
        w_palm = 1.0 - u_base
        w_f1 = u_base * (1.0 - u_pip)
        w_f2 = u_base * u_pip * (1.0 - u_dip)
        w_f3 = u_base * u_pip * u_dip

        fw = v_forearm_w[vi]
        if fw > 0.01 and (is_combined_mesh or (pt - hand_head).length < 0.022 * s_hand):
            rem = max(0.0, 1.0 - fw)
            raw_w = {forearm_name: fw, palm_name: rem * w_palm, b1_nm: rem * w_f1, b2_nm: rem * w_f2, b3_nm: rem * w_f3}
        else:
            raw_w = {palm_name: w_palm, b1_nm: w_f1, b2_nm: w_f2, b3_nm: w_f3}
        tot = sum(raw_w.values())
        weights[vi] = {k: val / tot for k, val in raw_w.items() if val / tot > 1e-4}

    # 8 passes of bidirectional Palm <-> Finger1 Laplacian diffusion (0% cross-finger bleed!)
    for _ in range(8):
        next_w: dict[int, dict[str, float]] = {}
        for vi, w_cur in weights.items():
            my_f = v_owner[vi]
            nbrs = [nb for nb, _ in adj[vi]]
            if not nbrs:
                next_w[vi] = dict(w_cur)
                continue
            my_f_wt = sum(val for k, val in w_cur.items() if finger_cat(k) == my_f)
            valid_nbrs = [
                nb
                for nb in nbrs
                if v_owner[nb] == my_f
                or sum(val for k, val in weights[nb].items() if finger_cat(k) == v_owner[nb]) < 0.35
                or my_f_wt < 0.35
            ]
            if not valid_nbrs:
                next_w[vi] = dict(w_cur)
                continue
            acc: dict[str, float] = {k: 0.52 * val for k, val in w_cur.items()}
            n_wt = 0.48 / len(valid_nbrs)
            for nb in valid_nbrs:
                for k, val in weights[nb].items():
                    c_k = finger_cat(k)
                    dst_k = palm_name if (c_k in FINGERS and c_k != my_f) else k
                    acc[dst_k] = acc.get(dst_k, 0.0) + n_wt * val
            # Clamp to top 4 weights for lossless glTF 2.0 export
            top4 = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
            tot = sum(val for _, val in top4)
            next_w[vi] = {k: v_ / tot for k, v_ in top4 if v_ / tot > 1e-4} if tot > 1e-6 else {palm_name: 1.0}
        weights = next_w

    target_list = sorted(target_vids)
    for vg in ob.vertex_groups:
        vg.remove(target_list)
    vg_by_name = {vg.name: vg for vg in ob.vertex_groups}
    for vi, w_map in weights.items():
        for bname, val in w_map.items():
            vg = vg_by_name.get(bname) or ob.vertex_groups.new(name=bname)
            vg_by_name[bname] = vg
            vg.add([vi], float(val), "REPLACE")

    dqs_enabled = False
    for mod in ob.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = True
            dqs_enabled = True

    bleed = sum(
        1
        for w_map in weights.values()
        if len({finger_cat(k) for k, val in w_map.items() if finger_cat(k) in FINGERS and val >= 0.01}) >= 2
    )
    bridge_verts = sum(
        1
        for w_map in weights.values()
        if 0.05 < w_map.get(palm_name, 0.0) < 0.95
        and 0.05 < sum(val for k, val in w_map.items() if finger_cat(k) in FINGERS) < 0.95
    )
    return {
        "object": ob.name,
        "side": side,
        "combined_body_mesh": is_combined_mesh,
        "verts_modified": len(target_vids),
        "verts_total": len(me.vertices),
        "hand_scale_factor": round(s_phys, 3),
        "armature_scale": round(arm_scale, 4),
        "max_influences": max(len(w) for w in weights.values()),
        "dqs_preserve_volume": dqs_enabled,
        "cross_finger_bleed_verts": bleed,
        "smooth_palm_bridge_verts": bridge_verts,
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Upgrade hand meshes to V5 seamless geodesic skinning")
    ap.add_argument("--input", type=Path, required=True, help="Source .blend, .glb, .gltf, or .fbx file")
    ap.add_argument("--output", type=Path, required=True, help="Destination .blend file")
    ap.add_argument("--armature", default=None)
    ap.add_argument("--left-mesh", required=True, help="Blender mesh object name for Left hand (or shared body mesh)")
    ap.add_argument("--right-mesh", required=True, help="Blender mesh object name for Right hand (or shared body mesh)")
    ap.add_argument("--bone-map", type=Path, default=None)
    ap.add_argument("--bone-prefix", default=None)
    args = ap.parse_args(argv)

    load_character_file(args.input)
    arm = find_armature(args.armature)
    bmap = load_bone_map_json(args.bone_map)
    avail_meshes = [o.name for o in bpy.data.objects if o.type == "MESH"]
    for flag, mname in (("--left-mesh", args.left_mesh), ("--right-mesh", args.right_mesh)):
        if mname not in bpy.data.objects or bpy.data.objects[mname].type != "MESH":
            raise KeyError(f"{flag} {mname!r} not found. Available meshes: {avail_meshes}")
    res_l = upgrade_hand_mesh(bpy.data.objects[args.left_mesh], arm, "Left", bone_prefix=args.bone_prefix, bone_map=bmap)
    res_r = upgrade_hand_mesh(bpy.data.objects[args.right_mesh], arm, "Right", bone_prefix=args.bone_prefix, bone_map=bmap)
    assert res_l["cross_finger_bleed_verts"] == 0 and res_r["cross_finger_bleed_verts"] == 0
    assert res_l["max_influences"] <= 4 and res_r["max_influences"] <= 4

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output))
    print(json.dumps({"ok": True, "saved": str(args.output), "left": res_l, "right": res_r}, indent=2), flush=True)


if __name__ == "__main__":
    main()
