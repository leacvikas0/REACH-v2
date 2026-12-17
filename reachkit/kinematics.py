"""Core forward/inverse kinematics, SO(3) resampling, and smoothness verification."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from reachkit.skeleton import resolve_humanoid_bones


def smoothstep(u: float) -> float:
    """C1 cubic Hermite ramp clamped cleanly to [0, 1]."""
    t = max(0.0, min(1.0, float(u)))
    return t * t * (3.0 - 2.0 * t)


def rot_z_mat4(angle_rad: float) -> np.ndarray:
    """4x4 homogeneous rotation matrix around world +Z."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def topological_order(parents: Sequence[int]) -> list[int]:
    """Return a valid parent-before-child traversal order for arbitrary bone ordering.

    Raises `ValueError` on out-of-range parent indices or cyclic hierarchies.
    """
    n = len(parents)
    state = [0] * n  # 0=unvisited, 1=visiting, 2=done
    order: list[int] = []

    def visit(j: int) -> None:
        if state[j] == 2:
            return
        if state[j] == 1:
            raise ValueError(f"Cycle detected in skeleton hierarchy at bone index {j}")
        state[j] = 1
        p = int(parents[j])
        if p >= n or p < -1:
            raise ValueError(f"Invalid parent index {p} for bone {j} (n_bones={n})")
        if p >= 0:
            visit(p)
        state[j] = 2
        order.append(j)

    for idx in range(n):
        visit(idx)
    return order


def local_to_world_frame(
    loc_f: np.ndarray,
    parents: Sequence[int],
    order: Sequence[int] | None = None,
) -> np.ndarray:
    """Forward kinematics for a single frame of shape (J, 4, 4), safe for any parent order."""
    trav = topological_order(parents) if order is None else order
    world = np.zeros_like(loc_f)
    for j in trav:
        p = int(parents[j])
        world[j] = loc_f[j] if p < 0 else (world[p] @ loc_f[j])
    return world


def local_to_world_batch(loc: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """Forward kinematics for a clip of shape (T, J, 4, 4), safe for any parent order."""
    order = topological_order(parents)
    out = np.zeros_like(loc)
    for f in range(len(loc)):
        out[f] = local_to_world_frame(loc[f], parents, order=order)
    return out


def add_world_translation(loc_f: np.ndarray, parents: Sequence[int], b_idx: int, delta_w: np.ndarray) -> None:
    """Apply a world-space translation delta to bone `b_idx` safely even under a rotated parent bone."""
    p = int(parents[b_idx])
    if p < 0:
        loc_f[b_idx, :3, 3] += delta_w
    else:
        wf = local_to_world_frame(loc_f, parents)
        loc_f[b_idx, :3, 3] += wf[p, :3, :3].T @ delta_w


def world_to_local_batch(world: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """Inverse hierarchy projection from world transforms (T, J, 4, 4) to local transforms."""
    loc = np.zeros_like(world)
    for j, p in enumerate(parents):
        p_idx = int(p)
        if p_idx < 0:
            loc[:, j] = world[:, j]
        else:
            loc[:, j] = np.linalg.inv(world[:, p_idx]) @ world[:, j]
    return loc


def minimal_arc_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return 3x3 SO(3) rotation mapping unit vector u -> unit vector v along shortest arc."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    un, vn = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if un < 1e-10 or vn < 1e-10:
        return np.eye(3)
    u = u / un
    v = v / vn
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3)
    if dot < -1.0 + 1e-8:
        orth = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(u, orth)
        ax /= max(float(np.linalg.norm(ax)), 1e-10)
        return Rotation.from_rotvec(ax * math.pi).as_matrix()
    ax = np.cross(u, v)
    s = float(np.linalg.norm(ax))
    ax /= s
    return Rotation.from_rotvec(ax * math.atan2(s, dot)).as_matrix()


def bone_local_rot_from_rig_axis_matrix(
    rest_bone_rot_3x3: np.ndarray,
    axis_rig: np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    """Roll-immune bone-local 3x3 rotation about a rig-space axis."""
    if abs(angle_rad) < 1e-8:
        return np.eye(3, dtype=np.float64)
    ax = np.asarray(axis_rig, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-10)
    axis_local = rest_bone_rot_3x3.T @ ax
    axis_local /= max(float(np.linalg.norm(axis_local)), 1e-10)
    return Rotation.from_rotvec(axis_local * float(angle_rad)).as_matrix()


def get_facing_vectors(
    world: np.ndarray,
    names: Sequence[str],
    bone_map: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame horizontal unit `(fwd_xy, left_xy)` vectors of shape (T, 3)."""
    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    if "LeftUpLeg" in bidx and "RightUpLeg" in bidx:
        i_lu, i_ru = bidx["LeftUpLeg"], bidx["RightUpLeg"]
    elif "LeftArm" in bidx and "RightArm" in bidx:
        i_lu, i_ru = bidx["LeftArm"], bidx["RightArm"]
    else:
        raise ValueError("Could not resolve Left/Right leg or arm bones for facing vector; pass bone_map.")
    v_left = world[:, i_lu, :3, 3] - world[:, i_ru, :3, 3]
    v_left[:, 2] = 0.0
    v_left = v_left / np.maximum(np.linalg.norm(v_left, axis=-1, keepdims=True), 1e-6)
    fwd = np.stack([v_left[:, 1], -v_left[:, 0], np.zeros(len(world))], axis=-1)
    return fwd, v_left


def resample_world_slerp(
    world: np.ndarray,
    parents: Sequence[int],
    src_fps: float,
    dst_fps: float,
) -> np.ndarray:
    """Continuous SO(3) SLERP + linear translation resampling from `src_fps` to `dst_fps`."""
    if float(src_fps) <= 0.0 or float(dst_fps) <= 0.0:
        raise ValueError(f"src_fps and dst_fps must be positive, got src_fps={src_fps}, dst_fps={dst_fps}")
    t_src = len(world)
    if t_src < 2 or abs(src_fps - dst_fps) < 1e-6:
        return world.copy()
    duration = (t_src - 1) / float(src_fps)
    t_dst = max(2, int(round(duration * float(dst_fps))) + 1)
    times_src = np.arange(t_src, dtype=np.float64)
    times_dst = np.linspace(0.0, float(t_src - 1), t_dst, dtype=np.float64)

    loc_src = world_to_local_batch(world, parents)
    j_count = loc_src.shape[1]
    loc_dst = np.broadcast_to(np.eye(4, dtype=np.float64), (t_dst, j_count, 4, 4)).copy()
    for j in range(j_count):
        slerp = Slerp(times_src, Rotation.from_matrix(loc_src[:, j, :3, :3]))
        loc_dst[:, j, :3, :3] = slerp(times_dst).as_matrix()
        for ax in range(3):
            loc_dst[:, j, ax, 3] = np.interp(times_dst, times_src, loc_src[:, j, ax, 3])
    return local_to_world_batch(loc_dst, parents)


def solve_two_bone_ik_frame(
    loc_f: np.ndarray,
    parents: Sequence[int],
    i_root: int,
    i_mid: int,
    i_end: int,
    target_eff_w: np.ndarray,
    weight: float = 1.0,
    eff_offset_world: np.ndarray | None = None,
    pole_hint_w: np.ndarray | None = None,
    preserve_end_orient: float = 0.75,
    max_reach_frac: float = 0.992,
    pure_pole: bool = False,
) -> float:
    """Exact pole-preserving analytical 2-bone IK in place on `loc_f`.

    Solves the full geometric target then geodesic-SLERPs root and mid rotations by `weight`,
    guaranteeing C1-smooth partial-weight ramps with zero elbow-plane pops.
    """
    w = max(0.0, min(1.0, float(weight)))
    if w < 1e-5:
        return 0.0

    order = topological_order(parents)
    wf = local_to_world_frame(loc_f, parents, order=order)
    p_a = wf[i_root, :3, 3].copy()
    p_b = wf[i_mid, :3, 3].copy()
    p_c = wf[i_end, :3, 3].copy()
    r_end_orig = wf[i_end, :3, :3].copy()

    off = np.zeros(3, dtype=np.float64) if eff_offset_world is None else np.asarray(eff_offset_world, dtype=np.float64)
    target_end_w = np.asarray(target_eff_w, dtype=np.float64) - off

    v1 = p_b - p_a
    v2 = p_c - p_b
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-5 or l2 < 1e-5:
        return float(np.linalg.norm(target_end_w - p_c))

    d_vec = target_end_w - p_a
    d = float(np.linalg.norm(d_vec))
    d_min = max(0.04, abs(l1 - l2) + 0.015)
    d_max = max(d_min + 0.01, max_reach_frac * (l1 + l2))
    d_clamped = max(d_min, min(d_max, d))
    dir_t = d_vec / max(d, 1e-9)
    p_t = p_a + dir_t * d_clamped

    cur_bend = np.cross(v1, v2)
    bend_mag = float(np.linalg.norm(cur_bend))
    u1 = v1 / l1
    ph_u = None
    if pole_hint_w is not None:
        ph = np.asarray(pole_hint_w, dtype=np.float64)
        ph = ph - np.dot(ph, dir_t) * dir_t
        pn = float(np.linalg.norm(ph))
        if pn > 1e-5:
            ph_u = ph / pn

    if pure_pole and ph_u is not None:
        bend_dir = ph_u
    else:
        mid_off = (p_b - p_a) - np.dot(p_b - p_a, dir_t) * dir_t
        mn = float(np.linalg.norm(mid_off))
        cur_w = smoothstep((bend_mag / (l1 * l2) - 0.06) / 0.22) if mn > 1e-4 else 0.0
        cur_dir = (mid_off / mn) if mn > 1e-4 else (ph_u if ph_u is not None else np.array([1.0, 0.0, 0.0]))
        if ph_u is not None:
            if float(np.dot(cur_dir, ph_u)) < 0.0:
                cur_w = 0.0
            blend = (0.35 * cur_w) * cur_dir + (1.0 - 0.35 * cur_w) * ph_u
            bn = float(np.linalg.norm(blend))
            bend_dir = (blend / bn) if bn > 1e-5 else ph_u
        elif mn > 1e-4:
            bend_dir = cur_dir
        else:
            orth = np.array([1.0, 0.0, 0.0]) if abs(dir_t[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            bend_dir = np.cross(dir_t, orth)
            bend_dir /= max(float(np.linalg.norm(bend_dir)), 1e-9)

    cos_alpha = np.clip((l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped), -1.0, 1.0)
    sin_alpha = math.sqrt(max(0.0, 1.0 - float(cos_alpha) ** 2))
    p_b_new = p_a + l1 * (float(cos_alpha) * dir_t + sin_alpha * bend_dir)

    r_root_orig = loc_f[i_root, :3, :3].copy()
    r_mid_orig = loc_f[i_mid, :3, :3].copy()

    r_da = minimal_arc_rot(u1, (p_b_new - p_a) / l1)
    p_root = int(parents[i_root])
    r_parent_a = wf[p_root, :3, :3] if p_root >= 0 else np.eye(3)
    r_root_full = (r_parent_a.T @ r_da @ r_parent_a) @ r_root_orig
    if w < 0.999:
        rv_r = Rotation.from_matrix(r_root_full @ r_root_orig.T).as_rotvec() * w
        loc_f[i_root, :3, :3] = Rotation.from_rotvec(rv_r).as_matrix() @ r_root_orig
    else:
        loc_f[i_root, :3, :3] = r_root_full

    wf2 = local_to_world_frame(loc_f, parents, order=order)
    p_b2 = wf2[i_mid, :3, 3]
    p_c2 = wf2[i_end, :3, 3]
    r_db = minimal_arc_rot(p_c2 - p_b2, p_t - p_b2)
    r_parent_b = wf2[i_root, :3, :3]
    r_mid_full = (r_parent_b.T @ r_db @ r_parent_b) @ r_mid_orig
    if w < 0.999:
        rv_m = Rotation.from_matrix(r_mid_full @ r_mid_orig.T).as_rotvec() * w
        loc_f[i_mid, :3, :3] = Rotation.from_rotvec(rv_m).as_matrix() @ r_mid_orig
    else:
        loc_f[i_mid, :3, :3] = r_mid_full

    if preserve_end_orient > 0.0:
        wf3 = local_to_world_frame(loc_f, parents, order=order)
        r_end_now = wf3[i_end, :3, :3]
        rv = Rotation.from_matrix(r_end_orig @ r_end_now.T).as_rotvec() * (preserve_end_orient * w)
        r_step = Rotation.from_rotvec(rv).as_matrix()
        r_mid_w = wf3[i_mid, :3, :3]
        loc_f[i_end, :3, :3] = (r_mid_w.T @ r_step @ r_mid_w) @ loc_f[i_end, :3, :3]

    wf_final = local_to_world_frame(loc_f, parents, order=order)
    return float(np.linalg.norm((wf_final[i_end, :3, 3] + off) - np.asarray(target_eff_w, dtype=np.float64)))


def check_smoothness(
    world: np.ndarray,
    names: Sequence[str],
    bone_map: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Verify continuous motion with zero frozen duplicate frames or 1-frame limb pops."""
    t_len = len(world)
    bidx = resolve_humanoid_bones(names, bone_map=bone_map)
    i_hips = bidx.get("Hips", 0)
    diffs = np.linalg.norm(np.diff(world[:, :, :3, 3], axis=0), axis=-1).max(axis=-1)
    unique_ratio = float(np.mean(diffs > 1e-6)) if len(diffs) else 1.0
    check_bones = [
        bidx[role]
        for role in (
            "LeftArm",
            "LeftForeArm",
            "RightArm",
            "RightForeArm",
            "LeftUpLeg",
            "LeftLeg",
            "RightUpLeg",
            "RightLeg",
        )
        if role in bidx
    ]
    max_jump_deg = 0.0
    for b in check_bones:
        rs = world[:, b, :3, :3]
        for f in range(1, t_len):
            dr = rs[f] @ rs[f - 1].T
            tr = float(np.clip((np.trace(dr) - 1.0) * 0.5, -1.0, 1.0))
            max_jump_deg = max(max_jump_deg, math.degrees(math.acos(tr)))
    hips_step_max = float(np.max(np.linalg.norm(np.diff(world[:, i_hips, :3, 3], axis=0), axis=-1))) if t_len > 1 else 0.0
    return {
        "unique_frame_ratio": round(unique_ratio, 4),
        "max_limb_jump_deg": round(max_jump_deg, 2),
        "max_hips_step_m": round(hips_step_max, 4),
    }
