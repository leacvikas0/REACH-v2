"""Optional Pillow stick-figure visual verification sheet for the CPU-only synthetic demo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from reachkit.skeleton import resolve_humanoid_bones


def _draw_skeleton_panel(
    draw,
    pts_3d: np.ndarray,
    parents: list[int],
    names: list[str],
    box: tuple[int, int, int, int],
    proj: str,
    title: str,
    rungs: list[dict] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    header_h = 28
    draw.rectangle(box, fill=(246, 248, 250), outline=(210, 218, 226), width=1)
    draw.rectangle((x0, y0, x1, y0 + header_h), fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 7), title, fill=(255, 255, 255))

    # Auto-fit vertical and horizontal bounds inside the padded panel area so tall climbs never clip
    pad_top = header_h + 18
    pad_bot = 22
    pad_side = 24
    usable_h = max(40.0, float((y1 - pad_bot) - (y0 + pad_top)))
    usable_w = max(40.0, float((x1 - pad_side) - (x0 + pad_side)))

    bidx = resolve_humanoid_bones(names)
    hips_idx = bidx.get("Hips", next((i for i, p in enumerate(parents) if p < 0), 0))
    ee_set = {bidx[r] for r in ("LeftHand", "RightHand", "LeftFoot", "RightFoot") if r in bidx}
    finger_set = {
        idx for role, idx in bidx.items()
        if any(f"Hand{fn}" in role for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"))
    }

    hip = pts_3d[hips_idx]
    u_vals = (pts_3d[:, 1] - hip[1]) if proj == "front" else (pts_3d[:, 0] - hip[0])
    z_vals = pts_3d[:, 2]

    z_lo = float(z_vals.min()) - 0.08
    z_hi = float(z_vals.max()) + 0.14
    u_span = max(0.75, float(u_vals.max() - u_vals.min()) + 0.25)
    z_span = max(1.05, z_hi - z_lo)
    scale = min(usable_h / z_span, usable_w / u_span)

    cx = (x0 + x1) * 0.5
    u_mid = 0.5 * float(u_vals.min() + u_vals.max())
    z_mid = 0.5 * (z_lo + z_hi)
    cy = (y0 + pad_top) + usable_h * 0.5

    def project(p: np.ndarray) -> tuple[float, float]:
        u = float(p[1] - hip[1]) if proj == "front" else float(p[0] - hip[0])
        return cx + (u - u_mid) * scale, cy - (float(p[2]) - z_mid) * scale

    # Optional ladder rungs in side projection
    if rungs and proj == "side":
        for r in rungs:
            rx, _, rz = r["center_xyz"]
            if z_lo - 0.1 <= rz <= z_hi + 0.1:
                px, py = project(np.array([rx, hip[1], rz], dtype=np.float64))
                draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(180, 118, 68), outline=(105, 62, 34))

    for j, p_idx in enumerate(parents):
        if p_idx < 0:
            continue
        draw.line([project(pts_3d[p_idx]), project(pts_3d[j])], fill=(37, 99, 235), width=3)
    for j in range(len(pts_3d)):
        px, py = project(pts_3d[j])
        r = 2 if j in finger_set else 4
        col = (234, 88, 12) if j in ee_set else (15, 23, 42)
        draw.ellipse((px - r, py - r, px + r, py + r), fill=col)


def render_demo_preview(demo_dir: Path) -> Path:
    """Render a 3-panel auto-framed stick-figure PNG verifying intent, walk, and ladder climb."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (1020, 380), (255, 255, 255))
    draw = ImageDraw.Draw(im)

    ladder_rungs = None
    lc_path = demo_dir / "ladder_contacts.json"
    if lc_path.is_file():
        ladder_rungs = json.loads(lc_path.read_text(encoding="utf-8")).get("props", {}).get("rungs")

    panels = [
        ("intent_dance_solved.npz", 28, "front", "1. Intent Retarget (Peekaboo)", None),
        ("walk_zero_skate.npz", 60, "side", "2. Zero-Skate Walk (Dead-Reckoned)", None),
        ("ladder_climb_solved.npz", 100, "side", "3. World-Contact Ladder IK", ladder_rungs),
    ]
    for idx, (fname, fr, proj, title, rungs) in enumerate(panels):
        with np.load(demo_dir / fname) as d:
            w = d["world"].copy()
            parents = d["parents"].tolist()
            names = [str(x) for x in d["names"].tolist()]
        f_i = min(fr, len(w) - 1)
        _draw_skeleton_panel(
            draw,
            w[f_i, :, :3, 3],
            parents,
            names,
            (15 + idx * 335, 15, 335 + idx * 335, 365),
            proj=proj,
            title=title,
            rungs=rungs,
        )
    out = demo_dir / "synthetic_demo_preview.png"
    im.save(out)
    return out
