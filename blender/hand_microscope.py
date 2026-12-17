"""Biomechanical 6-pose 5-color hand rig microscope for Blender 5.2+.

Run inside Blender 5.2+:
  blender --background --factory-startup --python blender/hand_microscope.py -- \
    --input character_v5_hands.blend --output hand_microscope.png \
    --armature Armature --hand-mesh LeftHandMesh --side Left

Renders six stress poses (Rest, Splay, Fist, Peace, Pinch, Peekaboo) in both Palm
and 3/4 Side views with color-coded digits (Thumb=Red, Index=Yellow, Middle=Green,
Ring=Cyan, Pinky=Magenta, Palm=White), automatic neutral studio lighting, and
disabled Solidify/GreasePencil outline overrides so knuckle spikes, cross-finger
bleed, palm detachment, and bilateral thumb chirality bugs are exposed immediately.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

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
PALETTE = {
    "Palm": (0.94, 0.94, 0.96, 1.0),
    "Thumb": (0.96, 0.16, 0.14, 1.0),
    "Index": (0.98, 0.86, 0.10, 1.0),
    "Middle": (0.14, 0.86, 0.24, 1.0),
    "Ring": (0.10, 0.82, 0.96, 1.0),
    "Pinky": (0.94, 0.18, 0.88, 1.0),
}

# 6 stress poses matching reachkit.hands.HAND_GESTURES (Thumb row: [opp_Z, ip1, ip2, fold_Y])
MICROSCOPE_POSES = {
    "01_rest": [[0.10, 0.08, 0.06, 0.12], [0.10, 0.12, 0.08, 0.04], [0.12, 0.14, 0.10, 0.0], [0.16, 0.18, 0.12, -0.04], [0.20, 0.22, 0.14, -0.08]],
    "02_splay": [[0.06, 0.04, 0.04, -0.18], [-0.08, 0.02, 0.02, 0.22], [-0.08, 0.02, 0.02, 0.02], [-0.08, 0.02, 0.02, -0.16], [-0.08, 0.04, 0.02, -0.32]],
    "03_fist": [[0.72, 0.45, 0.45, 0.84], [1.18, 1.35, 0.90, 0.02], [1.18, 1.35, 0.90, 0.0], [1.18, 1.35, 0.90, -0.04], [1.18, 1.35, 0.90, -0.08]],
    "04_peace": [[0.82, 0.52, 0.42, 0.95], [-0.05, 0.02, 0.02, 0.18], [-0.05, 0.02, 0.02, -0.16], [1.28, 1.42, 0.92, -0.12], [1.28, 1.42, 0.92, -0.20]],
    "05_pinch": [[0.58, 0.42, 0.36, 0.98], [0.98, 1.18, 0.82, 0.12], [0.14, 0.16, 0.10, -0.02], [0.14, 0.16, 0.12, -0.14], [0.14, 0.16, 0.14, -0.26]],
    "06_peekaboo": [[0.38, 0.22, 0.14, 0.20], [0.24, 0.28, 0.18, 0.20], [0.18, 0.24, 0.18, 0.04], [0.26, 0.30, 0.18, -0.12], [0.34, 0.36, 0.18, -0.28]],
}


def bone_local_rot(arm, bone, axis_world: Vector, angle_rad: float) -> Quaternion:
    """Convert a world-space canonical rig axis rotation into bone-local space (immune to arm rotation & scale)."""
    if abs(angle_rad) < 1e-6:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    axis_arm = arm.matrix_world.to_quaternion().inverted() @ axis_world
    axis_local = (bone.matrix_local.to_3x3().inverted() @ axis_arm).normalized()
    return Quaternion(axis_local, angle_rad)


def setup_studio_lighting(
    scene,
    center: Vector,
    hand_span: float,
    palm_nrm: Vector = Vector((1.0, 0.0, 0.0)),
    side_axis: Vector = Vector((0.0, 1.0, 0.0)),
    up_axis: Vector = Vector((0.0, 0.0, 1.0)),
) -> None:
    """Create a fresh dark-charcoal studio world and balanced 3-point area lights around the hand."""
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True

    scene.render.use_compositing = False
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("MicroscopeWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.035, 0.042, 0.058, 1.0)
    bg.inputs["Strength"].default_value = 0.65
    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    dist = max(0.35, hand_span * 4.5)
    lights = [
        ("MicroKey", center + palm_nrm * dist + side_axis * (dist * 0.55) + up_axis * (dist * 0.75), 9.0 * (dist ** 2), dist * 0.7, (1.0, 0.98, 0.96)),
        ("MicroFill", center + palm_nrm * (dist * 0.85) - side_axis * (dist * 0.85) + up_axis * (dist * 0.15), 4.5 * (dist ** 2), dist * 0.9, (0.86, 0.92, 1.0)),
        ("MicroRim", center - palm_nrm * (dist * 0.85) + up_axis * (dist * 0.85), 7.0 * (dist ** 2), dist * 0.6, (1.0, 1.0, 1.0)),
    ]
    for name, loc, energy, size, col in lights:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)


def apply_color_coded_materials(hand_obj) -> None:
    """Assign exact 6-slot semantic colors and disable Solidify outline modifiers that shift material_index."""
    for mod in hand_obj.modifiers:
        if mod.type == "SOLIDIFY":
            mod.show_render = False
            mod.show_viewport = False

    vgs = {g.index: g.name for g in hand_obj.vertex_groups}
    hand_obj.data.materials.clear()
    mat_idx = {}
    for idx, (cat, rgba) in enumerate(PALETTE.items()):
        mat = bpy.data.materials.new(f"Microscope_{cat}")
        if mat.node_tree is None:
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = 0.48
            if "Emission Color" in bsdf.inputs and "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = rgba
                bsdf.inputs["Emission Strength"].default_value = 0.04
        hand_obj.data.materials.append(mat)
        mat_idx[cat] = idx

    def vert_cat(v) -> str:
        scores: dict[str, float] = {}
        for g in v.groups:
            low = vgs[g.group].lower()
            c = next((f for f in FINGERS if f.lower() in low), "Pinky" if "little" in low else "Palm")
            scores[c] = scores.get(c, 0.0) + g.weight
        return max(scores.items(), key=lambda x: x[1])[0] if scores else "Palm"

    vcats = {v.index: vert_cat(v) for v in hand_obj.data.vertices}
    for poly in hand_obj.data.polygons:
        counts: dict[str, int] = {}
        for vi in poly.vertices:
            c = vcats[vi]
            counts[c] = counts.get(c, 0) + 1
        dom = max(counts.items(), key=lambda x: x[1])[0]
        poly.material_index = mat_idx[dom]


def pose_hand(
    arm,
    side: str,
    angles_5x4: list[list[float]],
    role_to_bone: dict[str, str],
    hand_basis: tuple[Vector, Vector, Vector],
) -> None:
    sgn = 1.0 if side == "Left" else -1.0
    x_rig, y_rig, z_rig = hand_basis
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))

    # Thumb composition order (matches reachkit.hands.bilateral_finger_rig_rotations):
    # Apply Z_RIG swing 1st, X_RIG CMC adduction 2nd, Y_RIG palmar fold LAST/OUTERMOST (+fold EVEN on both hands!).
    t_opp, t_ip1, t_ip2, t_fold = angles_5x4[0]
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
            arm.pose.bones[bn].rotation_quaternion = q

    for fi, fname in enumerate(FINGERS[1:], start=1):
        mcp, pip, dip, splay = angles_5x4[fi]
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
                arm.pose.bones[bn].rotation_quaternion = q


_FONT_3X5: dict[str, tuple[str, ...]] = {
    "A": ("010", "101", "111", "101", "101"), "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"), "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"), "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"), "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"), "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"), "M": ("101", "111", "101", "101", "101"),
    "N": ("110", "101", "101", "101", "101"), "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"), "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"), "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"), "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "101", "111", "101"), "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"), "/": ("001", "001", "010", "100", "100"),
    "3": ("110", "001", "010", "001", "110"), "4": ("101", "101", "111", "001", "001"),
    " ": ("000", "000", "000", "000", "000"),
}


def _draw_text_bottom_up(canvas: np.ndarray, text: str, x0: int, y_top_bu: int, scale: int, rgba: tuple[float, float, float, float]) -> None:
    """Draw crisp bitmap text onto Blender's bottom-up float RGBA canvas (`y_top_bu` = top pixel row in bottom-up coords)."""
    col = np.array(rgba, dtype=np.float32)
    h_img, w_img = canvas.shape[:2]
    cx = x0
    for ch in text.upper():
        glyph = _FONT_3X5.get(ch, _FONT_3X5[" "])
        for gr, row_bits in enumerate(glyph):
            for gc, bit in enumerate(row_bits):
                if bit == "1":
                    yb = y_top_bu - (gr + 1) * scale
                    yt = y_top_bu - gr * scale
                    xl = cx + gc * scale
                    xr = xl + scale
                    if 0 <= yb and yt <= h_img and 0 <= xl and xr <= w_img:
                        canvas[yb:yt, xl:xr] = col
        cx += 4 * scale


def stitch_contact_sheet(
    frame_paths: list[list[Path]],
    out_path: Path,
    tile_size: int = 384,
    pose_labels: list[str] | None = None,
) -> None:
    """Stitch a labeled 2-row x 6-column contact sheet (Row 0 = Palm, Row 1 = 3/4 Side) using native bpy.data.images."""
    n_rows = len(frame_paths)
    n_cols = len(frame_paths[0])
    pad = 8
    header_h = 28
    legend_h = 38
    row_lbl_w = 56
    w = row_lbl_w + n_cols * tile_size + (n_cols + 1) * pad
    h = header_h + n_rows * tile_size + (n_rows + 1) * pad + legend_h
    canvas = np.full((h, w, 4), (0.09, 0.11, 0.14, 1.0), dtype=np.float32)

    # Bottom color legend bar with crisp text labels
    sw_w = (w - (len(PALETTE) + 1) * pad) // len(PALETTE)
    for idx, (cat, rgba) in enumerate(PALETTE.items()):
        x0 = pad + idx * (sw_w + pad)
        canvas[pad : legend_h - pad // 2, x0 : x0 + sw_w] = np.array(rgba, dtype=np.float32)
        txt_col = (0.06, 0.08, 0.10, 1.0) if cat in ("Palm", "Index", "Middle", "Ring") else (0.98, 0.98, 1.0, 1.0)
        _draw_text_bottom_up(canvas, cat, x0 + 10, legend_h - pad // 2 - 6, 2, txt_col)

    # Top pose column headers
    labels = pose_labels or ["REST", "SPLAY", "FIST", "PEACE", "PINCH", "PEEKABOO"]
    for c_idx, lbl in enumerate(labels[:n_cols]):
        x_base = row_lbl_w + pad + c_idx * (tile_size + pad)
        _draw_text_bottom_up(canvas, lbl, x_base + 10, h - 8, 2, (0.94, 0.96, 1.0, 1.0))

    row_names = ["PALM", "SIDE"]
    for r_idx, row in enumerate(frame_paths):
        # Row 0 (Palm) at TOP of image -> higher y index in Blender's bottom-up pixel array
        y_base = legend_h + pad + (n_rows - 1 - r_idx) * (tile_size + pad)
        _draw_text_bottom_up(canvas, row_names[r_idx] if r_idx < len(row_names) else f"R{r_idx}", pad + 4, y_base + tile_size // 2 + 6, 2, (0.85, 0.90, 0.96, 1.0))
        for c_idx, pth in enumerate(row):
            im = bpy.data.images.load(str(pth), check_existing=False)
            im.colorspace_settings.name = "Non-Color"
            im.scale(tile_size, tile_size)
            pix = np.empty(tile_size * tile_size * 4, dtype=np.float32)
            im.pixels.foreach_get(pix)
            arr = pix.reshape((tile_size, tile_size, 4))
            x_base = row_lbl_w + pad + c_idx * (tile_size + pad)
            canvas[y_base : y_base + tile_size, x_base : x_base + tile_size] = arr
            bpy.data.images.remove(im)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = bpy.data.images.new("MicroscopeSheet", width=w, height=h, alpha=True)
    sheet.colorspace_settings.name = "Non-Color"
    sheet.pixels.foreach_set(canvas.ravel())
    sheet.filepath_raw = str(out_path)
    sheet.file_format = "PNG"
    sheet.save()
    bpy.data.images.remove(sheet)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Render 6-pose 5-color hand rig microscope sheet & frames")
    ap.add_argument("--input", type=Path, required=True, help="Character .blend, .glb, .gltf, or .fbx file")
    ap.add_argument("--output", type=Path, default=None, help="Stitched 6x2 contact sheet PNG path")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional folder for all 12 individual PNG frames")
    ap.add_argument("--armature", default=None)
    ap.add_argument("--hand-mesh", required=True)
    ap.add_argument("--side", choices=("Left", "Right"), default="Left")
    ap.add_argument("--bone-map", type=Path, default=None)
    ap.add_argument("--bone-prefix", default=None)
    ap.add_argument("--resolution", type=int, default=384)
    args = ap.parse_args(argv)

    if args.output is None and args.out_dir is None:
        raise ValueError("Provide --output <sheet.png> and/or --out-dir <frames_dir>")

    load_character_file(args.input)
    scene = bpy.context.scene
    arm = find_armature(args.armature)
    if args.hand_mesh not in bpy.data.objects or bpy.data.objects[args.hand_mesh].type != "MESH":
        avail = [o.name for o in bpy.data.objects if o.type == "MESH"]
        raise KeyError(f"--hand-mesh {args.hand_mesh!r} not found. Available meshes: {avail}")
    hand_ob = bpy.data.objects[args.hand_mesh]
    role_to_bone = resolve_armature_roles(arm, bone_map=load_bone_map_json(args.bone_map), bone_prefix=args.bone_prefix)
    hand_basis = detect_hand_rig_basis(arm, role_to_bone, args.side)
    x_rig, y_rig, z_rig = hand_basis

    # Hide every other renderable object including Grease Pencil ink overlays
    for ob in bpy.data.objects:
        if ob != hand_ob and ob.type in {"MESH", "GREASEPENCIL", "GPENCIL", "CURVE", "SURFACE", "META"}:
            ob.hide_render = True
    hand_ob.hide_render = False
    hand_ob.hide_viewport = False
    apply_color_coded_materials(hand_ob)

    # Clear active animations so poses evaluate cleanly
    if arm.animation_data:
        arm.animation_data.action = None

    b_wrist = arm.data.bones[role_to_bone[f"{args.side}Hand"]]
    b_mid1 = arm.data.bones[role_to_bone[f"{args.side}HandMiddle1"]]
    b_mid3 = arm.data.bones[role_to_bone[f"{args.side}HandMiddle3"]]
    center = arm.matrix_world @ b_mid1.head_local
    # Measure from wrist head -> distal phalanx head * 1.25 (immune to huge synthetic glTF leaf bone tails)
    hand_span = max(0.05, 1.25 * float((arm.matrix_world @ b_mid3.head_local - arm.matrix_world @ b_wrist.head_local).length))
    setup_studio_lighting(scene, center, hand_span, palm_nrm=x_rig, side_axis=y_rig, up_axis=z_rig)

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.0

    cam_d = bpy.data.cameras.new("MicroCam")
    cam_d.lens = 65.0
    cam = bpy.data.objects.new("MicroCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    sgn = 1.0 if args.side == "Left" else -1.0
    cam_dist = max(0.24, hand_span * 2.8)
    views = {
        "palm": center + x_rig * cam_dist + z_rig * (cam_dist * 0.04),
        "side": center + x_rig * (cam_dist * 0.65) + y_rig * (sgn * cam_dist * 0.78) + z_rig * (cam_dist * 0.22),
    }

    tmp_ctx = tempfile.TemporaryDirectory() if args.out_dir is None else None
    frames_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.out_dir
    frames_dir.mkdir(parents=True, exist_ok=True)

    palm_paths: list[Path] = []
    side_paths: list[Path] = []
    try:
        for pname, angs in MICROSCOPE_POSES.items():
            pose_hand(arm, args.side, angs, role_to_bone=role_to_bone, hand_basis=hand_basis)
            bpy.context.view_layer.update()
            for vname, cam_pos in views.items():
                cam.location = cam_pos
                cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
                out_f = frames_dir / f"{pname}_{vname}.png"
                scene.render.filepath = str(out_f)
                bpy.ops.render.render(write_still=True)
                (palm_paths if vname == "palm" else side_paths).append(out_f)

        sheet_path = args.output if args.output is not None else (frames_dir / "hand_microscope_sheet.png")
        stitch_contact_sheet([palm_paths, side_paths], sheet_path, tile_size=args.resolution)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    print(
        json.dumps(
            {
                "ok": True,
                "side": args.side,
                "poses": len(MICROSCOPE_POSES),
                "sheet": str(sheet_path),
                "out_dir": str(args.out_dir) if args.out_dir else None,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
