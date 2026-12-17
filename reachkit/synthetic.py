"""Procedural stylized chibi humanoid rig & synthetic mocap fixtures for CPU-only demos and tests."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from reachkit.kinematics import local_to_world_batch, local_to_world_frame, world_to_local_batch


def build_chibi_humanoid_rig() -> tuple[list[str], list[int], np.ndarray]:
    """Build a self-contained 52-bone Mixamo-named chibi humanoid rig (`~1.15 m` tall, `0.288 m` arm reach, 22 body + 30 fingers).

    Rest convention matches `+X` forward, `+Y` left, `+Z` up:
      - `mixamorig:Head` local +Y points skull UP (`(0, 0, 1)` in world rest).
      - Both palms face `+X`, both radial thumbs point `+Z`, Left fingers `+Y`, Right fingers `-Y`.
      - Ankle height `0.072 m` (matching stylized boot sole clearance).
    """
    specs: list[tuple[str, str | None, tuple[float, float, float]]] = [
        ("mixamorig:Hips", None, (0.06, 0.0, 0.50)),
        ("mixamorig:Spine", "mixamorig:Hips", (0.06, 0.0, 0.57)),
        ("mixamorig:Spine1", "mixamorig:Spine", (0.06, 0.0, 0.64)),
        ("mixamorig:Spine2", "mixamorig:Spine1", (0.06, 0.0, 0.72)),
        ("mixamorig:Neck", "mixamorig:Spine2", (0.06, 0.0, 0.80)),
        ("mixamorig:Head", "mixamorig:Neck", (0.06, 0.0, 0.86)),
        # Left arm (L1=0.144 + L2=0.144 = 0.288m stylized chibi reach!)
        ("mixamorig:LeftShoulder", "mixamorig:Spine2", (0.06, 0.055, 0.76)),
        ("mixamorig:LeftArm", "mixamorig:LeftShoulder", (0.06, 0.115, 0.75)),
        ("mixamorig:LeftForeArm", "mixamorig:LeftArm", (0.06, 0.259, 0.75)),
        ("mixamorig:LeftHand", "mixamorig:LeftForeArm", (0.06, 0.403, 0.75)),
        # Right arm
        ("mixamorig:RightShoulder", "mixamorig:Spine2", (0.06, -0.055, 0.76)),
        ("mixamorig:RightArm", "mixamorig:RightShoulder", (0.06, -0.115, 0.75)),
        ("mixamorig:RightForeArm", "mixamorig:RightArm", (0.06, -0.259, 0.75)),
        ("mixamorig:RightHand", "mixamorig:RightForeArm", (0.06, -0.403, 0.75)),
        # Left leg (thigh 0.20 + shin 0.195 = 0.395m, ankle at z=0.072m)
        ("mixamorig:LeftUpLeg", "mixamorig:Hips", (0.06, 0.055, 0.467)),
        ("mixamorig:LeftLeg", "mixamorig:LeftUpLeg", (0.06, 0.062, 0.267)),
        ("mixamorig:LeftFoot", "mixamorig:LeftLeg", (0.06, 0.065, 0.072)),
        ("mixamorig:LeftToeBase", "mixamorig:LeftFoot", (0.135, 0.065, 0.025)),
        # Right leg
        ("mixamorig:RightUpLeg", "mixamorig:Hips", (0.06, -0.055, 0.467)),
        ("mixamorig:RightLeg", "mixamorig:RightUpLeg", (0.06, -0.062, 0.267)),
        ("mixamorig:RightFoot", "mixamorig:RightLeg", (0.06, -0.065, 0.072)),
        ("mixamorig:RightToeBase", "mixamorig:RightFoot", (0.135, -0.065, 0.025)),
    ]

    # Add all 30 finger bones (Thumb/Index/Middle/Ring/Pinky x 3 phalanges x L/R)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        hx, hy, hz = 0.06, sgn * 0.403, 0.75
        specs.extend(
            [
                (f"mixamorig:{side}HandThumb1", f"mixamorig:{side}Hand", (hx + 0.015, hy + sgn * 0.018, hz + 0.022)),
                (f"mixamorig:{side}HandThumb2", f"mixamorig:{side}HandThumb1", (hx + 0.020, hy + sgn * 0.032, hz + 0.040)),
                (f"mixamorig:{side}HandThumb3", f"mixamorig:{side}HandThumb2", (hx + 0.024, hy + sgn * 0.044, hz + 0.054)),
            ]
        )
        for fname, z_off in (("Index", 0.018), ("Middle", 0.005), ("Ring", -0.008), ("Pinky", -0.020)):
            specs.extend(
                [
                    (f"mixamorig:{side}Hand{fname}1", f"mixamorig:{side}Hand", (hx, hy + sgn * 0.048, hz + z_off)),
                    (f"mixamorig:{side}Hand{fname}2", f"mixamorig:{side}Hand{fname}1", (hx, hy + sgn * 0.072, hz + z_off)),
                    (f"mixamorig:{side}Hand{fname}3", f"mixamorig:{side}Hand{fname}2", (hx, hy + sgn * 0.092, hz + z_off)),
                ]
            )

    names = [s[0] for s in specs]
    idx_map = {n: i for i, n in enumerate(names)}
    parents = [-1 if s[1] is None else idx_map[s[1]] for s in specs]

    rest = np.broadcast_to(np.eye(4, dtype=np.float64), (len(names), 4, 4)).copy()
    # Mixamo head convention: local +Y = world +Z (skull UP), local +X = world +Y (left), local +Z = world +X (fwd)
    r_head_rest = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    for i, (nm, _, pos) in enumerate(specs):
        rest[i, :3, 3] = np.array(pos, dtype=np.float64)
        if nm in ("mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head"):
            rest[i, :3, :3] = r_head_rest
    return names, parents, rest


def _rot_world_in_place(loc_f: np.ndarray, parents: list[int], b_idx: int, axis_w: np.ndarray, ang: float) -> None:
    wf = local_to_world_frame(loc_f, parents)
    p = parents[b_idx]
    rp = wf[p, :3, :3] if p >= 0 else np.eye(3)
    ax = np.asarray(axis_w, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
    rdw = Rotation.from_rotvec(ax * float(ang)).as_matrix()
    loc_f[b_idx, :3, :3] = (rp.T @ rdw @ rp) @ loc_f[b_idx, :3, :3]


def make_synthetic_dance(
    names: list[str],
    parents: list[int],
    rest: np.ndarray,
    frames: int = 96,
    fps: float = 24.0,
) -> np.ndarray:
    """Generate a bouncy idle/dance body groove clip (for intent retargeting demos/tests)."""
    loc = np.repeat(world_to_local_batch(rest[None], parents), frames, axis=0)
    i_hips = names.index("mixamorig:Hips")
    i_sp2 = names.index("mixamorig:Spine2")
    i_la, i_lfa = names.index("mixamorig:LeftArm"), names.index("mixamorig:LeftForeArm")
    i_ra, i_rfa = names.index("mixamorig:RightArm"), names.index("mixamorig:RightForeArm")
    for f in range(frames):
        t = f / float(fps)
        phase = 2.0 * math.pi * 2.0 * t
        loc[f, i_hips, 2, 3] += 0.018 * math.sin(phase)
        loc[f, i_hips, 1, 3] += 0.025 * math.sin(0.5 * phase)
        _rot_world_in_place(loc[f], parents, i_sp2, np.array([1.0, 0.0, 0.0]), 0.07 * math.sin(0.5 * phase))
        # Natural relaxed dance ready stance (arms angled down-forward with soft elbow bend)
        _rot_world_in_place(loc[f], parents, i_la, np.array([1.0, 0.0, 0.0]), -0.68)
        _rot_world_in_place(loc[f], parents, i_lfa, np.array([0.0, 0.0, 1.0]), -0.55)
        _rot_world_in_place(loc[f], parents, i_ra, np.array([1.0, 0.0, 0.0]), 0.68)
        _rot_world_in_place(loc[f], parents, i_rfa, np.array([0.0, 0.0, 1.0]), 0.55)
    return local_to_world_batch(loc, parents)


def make_synthetic_treadmill_walk(
    names: list[str],
    parents: list[int],
    rest: np.ndarray,
    frames: int = 120,
    fps: float = 24.0,
) -> np.ndarray:
    """Generate a drifting treadmill-like walk cycle to test zero-skate stance dead-reckoning."""
    loc = np.repeat(world_to_local_batch(rest[None], parents), frames, axis=0)
    i_lu, i_ll = names.index("mixamorig:LeftUpLeg"), names.index("mixamorig:LeftLeg")
    i_ru, i_rl = names.index("mixamorig:RightUpLeg"), names.index("mixamorig:RightLeg")
    i_hips = names.index("mixamorig:Hips")
    left_ax = np.array([0.0, 1.0, 0.0])
    for f in range(frames):
        ph = 2.0 * math.pi * (f / float(fps)) * 1.15
        sl, sr = math.sin(ph), math.sin(ph + math.pi)
        _rot_world_in_place(loc[f], parents, i_lu, left_ax, -0.42 * sl)
        _rot_world_in_place(loc[f], parents, i_ll, left_ax, 0.50 * max(0.0, -sl))
        _rot_world_in_place(loc[f], parents, i_ru, left_ax, -0.42 * sr)
        _rot_world_in_place(loc[f], parents, i_rl, left_ax, 0.50 * max(0.0, -sr))
        loc[f, i_hips, 2, 3] += 0.014 * abs(math.cos(ph))
    return local_to_world_batch(loc, parents)


def make_synthetic_climb(
    names: list[str],
    parents: list[int],
    rest: np.ndarray,
    frames: int = 144,
    climb_type: str = "ladder",
) -> np.ndarray:
    """Generate a synthetic upward climb clip to verify 4-limb world-contact IK."""
    loc = np.repeat(world_to_local_batch(rest[None], parents), frames, axis=0)
    i_hips = names.index("mixamorig:Hips")
    i_la, i_ra = names.index("mixamorig:LeftArm"), names.index("mixamorig:RightArm")
    left_ax = np.array([0.0, 1.0, 0.0])
    for f in range(frames):
        u = f / float(max(1, frames - 1))
        if climb_type == "ladder":
            step = 0.26 * (math.floor(u * 3.0) + min(1.0, (u * 3.0 - math.floor(u * 3.0)) * 2.2))
            loc[f, i_hips, 2, 3] += step
            loc[f, i_hips, 0, 3] += step * math.tan(math.radians(16.0))
        else:
            step = 0.22 * (math.floor(u * 2.8) + min(1.0, (u * 2.8 - math.floor(u * 2.8)) * 2.0))
            loc[f, i_hips, 2, 3] += step
        _rot_world_in_place(loc[f], parents, i_la, left_ax, -1.65)
        _rot_world_in_place(loc[f], parents, i_ra, left_ax, -1.50)
    return local_to_world_batch(loc, parents)


def default_rig_config(names: list[str], rest: np.ndarray) -> dict[str, Any]:
    """Generate canonical `rig.json` metadata describing proportions, axes, and chirality."""
    i_la = names.index("mixamorig:LeftArm")
    i_lfa = names.index("mixamorig:LeftForeArm")
    i_lh = names.index("mixamorig:LeftHand")
    i_lf = names.index("mixamorig:LeftFoot")
    arm_len = float(
        np.linalg.norm(rest[i_lfa, :3, 3] - rest[i_la, :3, 3])
        + np.linalg.norm(rest[i_lh, :3, 3] - rest[i_lfa, :3, 3])
    )
    return {
        "name": "synthetic_chibi_humanoid",
        "fps": 24,
        "world_up": "+Z",
        "rest_facing": "+X",
        "rest_left": "+Y",
        "meters_per_unit": 1.0,
        "arm_length_m": round(arm_len, 4),
        "ankle_sole_height_m": round(float(rest[i_lf, 2, 3]), 4),
        "skull_clearance_m": 0.162,
        "outfit_clearance": False,
        "hand_chirality": {
            "curl_axis_rig": "+Z",
            "curl_parity": "odd",
            "splay_axis_rig": "+X",
            "splay_parity": "odd",
            "thumb_fold_axis_rig": "+Y",
            "thumb_fold_parity": "even",
        },
    }
