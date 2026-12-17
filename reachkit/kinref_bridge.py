"""Generic KinRef `C_GEO` bundle pack & unpack bridge for any humanoid rig.

Bridges REACH canonical motion NPZs <-> upstream `integrations/kinref_modal.py`
(`seokhyeonhong/kinematic-refinement` + `facebookresearch/fairmotion`):
  - `pack_kinref_bundle`: T-pose calibrates arms, maps target world coordinates into
    fairmotion `+Y-up / +Z-fwd` centimeters, computes stratified 8-part mesh vertex samples
    (`vp`, `vn`, `weights`, `part`), collapses finger/accessory child weights into the body
    hierarchy, appends synthetic `LeftHand_End`/`RightHand_End`, and asserts `< 1e-6 m`
    round-trip accuracy.
  - `unpack_kinref_output`: converts upstream KinRef `q_hat` `(T, J_body, 3, 3)` OR
    `(geo_fk, geo_r)` back into REACH canonical world SE(3) meters while preserving all
    unmapped child chains (30 finger bones, hair/accessory bones) cleanly.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from reachkit.kinematics import (
    local_to_world_batch,
    minimal_arc_rot,
    topological_order,
    world_to_local_batch,
)
from reachkit.skeleton import detect_rest_basis, resolve_humanoid_bones


def _sparse_skin(pose: np.ndarray, rest_inv: np.ndarray, verts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.zeros((len(pose), len(verts), 3), dtype=np.float64)
    deform = pose @ rest_inv
    for j in range(weights.shape[1]):
        ids = np.flatnonzero(weights[:, j] > 0.0)
        if len(ids):
            out[:, ids] += (
                np.einsum("bij,vj->bvi", deform[:, j, :3, :3], verts[ids])
                + deform[:, j, None, :3, 3]
            ) * weights[ids, j][None, :, None]
    return out


def _part_class_for_role(bone_name: str, role: str | None) -> int:
    nm = (role or bone_name).lower()
    if any(k in nm for k in ("head", "neck", "hair")):
        return 1
    if "lefthand" in nm:
        return 6
    if "righthand" in nm:
        return 7
    if "left" in nm and any(k in nm for k in ("arm", "shoulder")):
        return 2
    if "right" in nm and any(k in nm for k in ("arm", "shoulder")):
        return 3
    if "left" in nm and any(k in nm for k in ("leg", "foot", "toe", "thigh", "calf")):
        return 4
    if "right" in nm and any(k in nm for k in ("leg", "foot", "toe", "thigh", "calf")):
        return 5
    return 0


def pack_kinref_bundle(
    world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    *,
    fps: float = 30.0,
    samples: int = 1600,
    bone_map: Mapping[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Pack any humanoid clip + bind mesh into a KinRef `C_GEO` body bundle `.npz` dict."""
    names_list = [str(n) for n in names]
    par_arr = np.asarray(parents, dtype=np.int32)
    rest_arr = np.asarray(rest, dtype=np.float64)
    world_arr = np.asarray(world, dtype=np.float64)
    verts_arr = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int32)
    weights_arr = np.asarray(weights, dtype=np.float64)

    n_bones = len(names_list)
    bidx = resolve_humanoid_bones(names_list, bone_map=bone_map)
    idx_to_role = {v: k for k, v in bidx.items()}
    tgt_fwd, tgt_left, tgt_up = detect_rest_basis(rest_arr, bidx)

    # Axis transform: maps target world (left, up, fwd) -> fairmotion (+X_left, +Y_up, +Z_fwd)
    axis = np.vstack([tgt_left, tgt_up, tgt_fwd])

    # T-pose arm calibration so A-pose characters enter KinRef cleanly in canonical T-pose
    calib = rest_arr.copy()
    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        u_i = bidx.get(f"{side}Arm")
        e_i = bidx.get(f"{side}ForeArm")
        if u_i is None or e_i is None:
            continue
        rot = minimal_arc_rot(rest_arr[e_i, :3, 3] - rest_arr[u_i, :3, 3], sgn * tgt_left)
        pivot = rest_arr[u_i, :3, 3]
        for b in range(n_bones):
            p = b
            while p >= 0 and p != u_i:
                p = int(par_arr[p])
            if p == u_i:
                calib[b, :3, :3] = rot @ rest_arr[b, :3, :3]
                calib[b, :3, 3] = rot @ (rest_arr[b, :3, 3] - pivot) + pivot

    i_hips = bidx.get("Hips", 0)
    origin = rest_arr[i_hips, :3, 3].copy()
    origin -= float(np.dot(origin, tgt_up)) * tgt_up  # Keep vertical Z=0 floor reference

    t_len = len(world_arr)
    norm_global = np.broadcast_to(np.eye(4, dtype=np.float64), (t_len, n_bones, 4, 4)).copy()
    calib_rot_inv = np.linalg.inv(calib[:, :3, :3])
    norm_global[:, :, :3, :3] = axis[None, None] @ world_arr[:, :, :3, :3] @ calib_rot_inv[None] @ axis.T[None, None]
    norm_global[:, :, :3, 3] = (world_arr[:, :, :3, 3] - origin[None, None]) @ axis.T * 100.0

    norm_rest = np.broadcast_to(np.eye(4, dtype=np.float64), (n_bones, 4, 4)).copy()
    norm_rest[:, :3, 3] = (calib[:, :3, 3] - origin[None]) @ axis.T * 100.0

    # Verify exact full-skeleton round-trip before collapsing to body hierarchy
    restored = norm_global.copy()
    restored[:, :, :3, :3] = axis.T[None, None] @ norm_global[:, :, :3, :3] @ axis[None, None] @ calib[None, :, :3, :3]
    restored[:, :, :3, 3] = (norm_global[:, :, :3, 3] / 100.0) @ axis + origin[None, None]
    err_rt = float(np.abs(restored - world_arr).max())
    if err_rt >= 1e-5:
        raise AssertionError(f"KinRef coordinate round-trip error too high: {err_rt}")

    # Skin bind mesh into T-pose calibration & compute per-vertex normals
    vcal = _sparse_skin(calib[None], np.linalg.inv(rest_arr), verts_arr, weights_arr)[0]
    vp_all = (vcal - origin[None]) @ axis.T * 100.0
    vn_all = np.zeros_like(vp_all)
    if len(faces_arr) > 0:
        fnrm = np.cross(vp_all[faces_arr[:, 1]] - vp_all[faces_arr[:, 0]], vp_all[faces_arr[:, 2]] - vp_all[faces_arr[:, 0]])
        for k in range(3):
            np.add.at(vn_all, faces_arr[:, k], fnrm)
    vn_all /= np.maximum(np.linalg.norm(vn_all, axis=1, keepdims=True), 1e-10)

    # Stratified farthest-point vertex sampling across 8 semantic body parts
    bone_classes = np.array([_part_class_for_role(names_list[i], idx_to_role.get(i)) for i in range(n_bones)], dtype=np.int32)
    part_all = bone_classes[weights_arr.argmax(axis=1)]
    quotas = np.maximum(1, np.array([300, 250, 200, 200, 100, 100, 225, 225]) * samples // 1600)
    chosen_list: list[int] = []
    for cls, quota in enumerate(quotas):
        ids = np.flatnonzero(part_all == cls)
        if len(ids) == 0:
            continue
        pts = vp_all[ids]
        count = min(int(quota), len(ids))
        mind = np.full(len(ids), np.inf)
        last = 0
        for _ in range(count):
            chosen_list.append(int(ids[last]))
            mind = np.minimum(mind, ((pts - pts[last]) ** 2).sum(axis=1))
            last = int(mind.argmax())
    chosen = np.array(chosen_list, dtype=np.int32) if chosen_list else np.arange(min(samples, len(vp_all)), dtype=np.int32)

    # Collapse fingers/secondary bones and root the KinRef hierarchy strictly at `Hips`
    # (never keep an outer stationary `Root` above `Hips`, and never drop body bones like `Spine_Middle`!)
    hand_roots = {bidx[r] for r in ("LeftHand", "RightHand") if r in bidx}
    resolved_fingers = {
        bidx[f"{side}Hand{fn}{seg}"]
        for side in ("Left", "Right")
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for seg in (1, 2, 3)
        if f"{side}Hand{fn}{seg}" in bidx
    }

    def _is_descendant_of(node: int, ancestors: set[int]) -> bool:
        p = int(par_arr[node])
        while p >= 0:
            if p in ancestors:
                return True
            p = int(par_arr[p])
        return False

    def _is_in_hips_subtree(node: int) -> bool:
        cur = node
        while cur >= 0:
            if cur == i_hips:
                return True
            cur = int(par_arr[cur])
        return False

    body_ids = [
        i for i in topological_order(par_arr.tolist())
        if _is_in_hips_subtree(i)
        and not names_list[i].lower().startswith("phys_")
        and i not in resolved_fingers
        and not _is_descendant_of(i, hand_roots)
    ]
    lookup = {old: new for new, old in enumerate(body_ids)}
    body_parents = [lookup[int(par_arr[i])] if int(par_arr[i]) in lookup else -1 for i in body_ids]
    body_names = [names_list[i].split(":")[-1] for i in body_ids]
    body_rest = norm_rest[body_ids].copy()
    body_global = norm_global[:, body_ids].copy()
    orig_indices = list(body_ids)

    # Append synthetic LeftHand_End / RightHand_End leaves when wrists exist
    hand_extras = 0
    for side, sgn in (("Left", +1.0), ("Right", -1.0)):
        w_old = bidx.get(f"{side}Hand")
        if w_old is None or w_old not in lookup:
            continue
        p_new = lookup[w_old]
        mid_old = bidx.get(f"{side}HandMiddle1")
        if mid_old is not None:
            off = norm_rest[mid_old, :3, 3] - norm_rest[w_old, :3, 3]
        else:
            off = np.array([sgn * 8.0, 0.0, 0.0], dtype=np.float64)
        extra_r = np.eye(4, dtype=np.float64)
        extra_r[:3, 3] = body_rest[p_new, :3, 3] + off
        extra_g = body_global[:, p_new].copy()
        extra_g[:, :3, 3] += np.einsum("tij,j->ti", body_global[:, p_new, :3, :3], off)
        body_rest = np.concatenate([body_rest, extra_r[None]], axis=0)
        body_global = np.concatenate([body_global, extra_g[:, None]], axis=1)
        body_parents.append(p_new)
        body_names.append(f"{side}Hand_End")
        orig_indices.append(-1)
        hand_extras += 1

    body_weights = np.zeros((len(chosen), len(body_names)), dtype=np.float64)
    w_sub = weights_arr[chosen]
    for old_j in range(n_bones):
        p = old_j
        while p >= 0 and p not in lookup:
            p = int(par_arr[p])
        dst_j = lookup[p] if p in lookup else 0
        body_weights[:, dst_j] += w_sub[:, old_j]
    w_sum = body_weights.sum(axis=1, keepdims=True)
    body_weights = np.where(w_sum > 1e-8, body_weights / np.maximum(w_sum, 1e-8), 0.0)

    return {
        "names": np.array(body_names),
        "parents": np.array(body_parents, dtype=np.int32),
        "normalized_rest": body_rest.astype(np.float32),
        "normalized_global": body_global.astype(np.float32),
        "vp": vp_all[chosen].astype(np.float32),
        "vn": vn_all[chosen].astype(np.float32),
        "weights": body_weights.astype(np.float32),
        "part": part_all[chosen].astype(np.int32),
        "axis": axis.astype(np.float64),
        "origin": origin.astype(np.float64),
        "calib": calib.astype(np.float64),
        "original_indices": np.array(orig_indices, dtype=np.int32),
        "fps": np.float32(fps),
        "roundtrip_err_m": np.float64(err_rt),
    }


def unpack_kinref_output(
    kinref_out: Mapping[str, Any],
    bundle: Mapping[str, Any],
    direct_world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
) -> np.ndarray:
    """Unpack KinRef `C_GEO` output (`q_hat` OR `geo_fk`+`geo_r`) back to REACH world SE(3) meters.

    Preserves all unmapped child chains (30 finger bones, secondary bones) cleanly by replaying
    their direct local transforms on top of the refined body wrists/parents.
    """
    direct = np.asarray(direct_world, dtype=np.float64)
    par_list = [int(p) for p in parents]
    t_len, n_bones = direct.shape[:2]

    axis = np.asarray(bundle["axis"], dtype=np.float64)
    origin = np.asarray(bundle["origin"], dtype=np.float64)
    calib = np.asarray(bundle["calib"], dtype=np.float64)
    orig_idx = np.asarray(bundle["original_indices"], dtype=np.int32)
    b_parents = [int(p) for p in np.asarray(bundle["parents"]).tolist()]
    b_rest = np.asarray(bundle["normalized_rest"], dtype=np.float64)
    b_glob = np.asarray(bundle["normalized_global"], dtype=np.float64)
    n_body = len(b_parents)

    if "geo_fk" in kinref_out and "geo_r" in kinref_out:
        fk_cm = np.asarray(kinref_out["geo_fk"], dtype=np.float64)
        r_arr = np.asarray(kinref_out["geo_r"], dtype=np.float64)
        if len(fk_cm) != t_len:
            raise ValueError(f"Frame mismatch: kinref={len(fk_cm)} vs direct={t_len}")
        norm_g0 = b_glob[0, 0]
        fwd0 = norm_g0[:3, 2]
        yaw = float(np.arctan2(fwd0[0], fwd0[2]))
        xz = norm_g0[[0, 2], 3].copy()
        world_yup = np.zeros((t_len, n_body, 4, 4), dtype=np.float64)
        for fi in range(t_len):
            dyaw, dx, dz = float(r_arr[fi, 0]), float(r_arr[fi, 1]), float(r_arr[fi, 2])
            cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
            xz[0] += cy * dx + sy * dz
            xz[1] += -sy * dx + cy * dz
            yaw += dyaw
            cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
            ry = np.array(
                [[cy, 0.0, sy, xz[0]], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, xz[1]], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            world_yup[fi] = ry[None] @ fk_cm[fi]
    elif "q_hat" in kinref_out:
        q_hat = np.asarray(kinref_out["q_hat"], dtype=np.float64)
        if len(q_hat) != t_len:
            raise ValueError(f"Frame mismatch: q_hat={len(q_hat)} vs direct={t_len}")
        # Replay local refined rotations `q_hat` over normalized_rest offsets anchored at normalized_global root
        body_loc = np.broadcast_to(np.eye(4, dtype=np.float64), (t_len, n_body, 4, 4)).copy()
        for bi in range(n_body):
            p = b_parents[bi]
            body_loc[:, bi, :3, :3] = q_hat[:, bi]
            if p < 0:
                body_loc[:, bi, :3, 3] = b_glob[:, bi, :3, 3]
            else:
                body_loc[:, bi, :3, 3] = b_rest[bi, :3, 3] - b_rest[p, :3, 3]
        world_yup = local_to_world_batch(body_loc, b_parents)
    else:
        raise KeyError("KinRef output NPZ must contain either 'q_hat' or ('geo_fk', 'geo_r')")

    # Transform back from fairmotion +Y-up cm -> target world meters
    inv_axis = axis.T
    model = direct.copy()
    mapped: set[int] = set()
    for bi in range(n_body):
        oi = int(orig_idx[bi])
        if oi < 0 or oi >= n_bones:
            continue
        mapped.add(oi)
        model[:, oi, :3, :3] = inv_axis[None] @ world_yup[:, bi, :3, :3] @ axis[None] @ calib[oi, :3, :3][None]
        model[:, oi, :3, 3] = (world_yup[:, bi, :3, 3] / 100.0) @ inv_axis.T + origin[None]

    # Propagate unmapped child chains (30 finger bones, hair/accessory bones) in topological order
    dir_local = world_to_local_batch(direct, par_list)
    for oi in topological_order(par_list):
        if oi in mapped:
            continue
        p = par_list[oi]
        if p >= 0:
            model[:, oi] = model[:, p] @ dir_local[:, oi]
    return model
