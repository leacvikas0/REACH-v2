"""Comprehensive TDD suite for REACH Stage-3 Interaction Mesh, Zero-Config Auto-Fitter, Exact SDFs & Mesh Auditor."""
from __future__ import annotations

import ast
import math
import time
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

try:
    from _fixtures import build_diverse_rig, make_dummy_skinned_mesh, make_synthetic_flowhmr_clip
except ImportError:
    from tests._fixtures import build_diverse_rig, make_dummy_skinned_mesh, make_synthetic_flowhmr_clip

from reachkit.geometry import (
    CharacterCollisionModel,
    CollisionPrimitive,
    GeometryGuidance,
    GeometryGuidanceConfig,
    _fast_point_jacobian,
    _sdf_points_ellipsoid_batch,
    _sdf_spheres_ellipsoids_batch,
    audit_mesh_penetration,
    c2_barrier,
    eval_primitive_pair_sdf,
    fit_character_collision_model,
    sdf_capsule_capsule,
    sdf_sphere_ellipsoid,
    sdf_sphere_round_cone,
)
from reachkit.ik_solver import (
    FKFrameState,
    WholeBodyIKConfig,
    _build_anatomical_rig_model,
    _compute_fk_batch,
    _project_world_to_state,
    _state_retract,
    solve_wholebody_ik,
)
from reachkit.kinematics import check_smoothness
from reachkit.retarget import retarget_smplh_to_rig
from reachkit.skeleton import SMPLH_ROLE_TO_IDX, canonical_smplh_rest_joints


# ---------------------------------------------------------------------------
# Synthetic Mesh & Chibi Fixture Helpers
# ---------------------------------------------------------------------------


def _make_sphere_mesh(
    center: np.ndarray,
    radii: np.ndarray,
    n_lat: int = 12,
    n_lon: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated UV ellipsoid mesh `(V, 3)`, `(F, 3)` with outward-facing normals."""
    center = np.asarray(center, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    verts = []
    # Top pole
    verts.append(center + np.array([0.0, 0.0, radii[2]]))
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append(center + np.array([radii[0] * sp * math.cos(th), radii[1] * sp * math.sin(th), radii[2] * cp]))
    # Bottom pole
    verts.append(center + np.array([0.0, 0.0, -radii[2]]))
    v_arr = np.asarray(verts, dtype=np.float64)

    faces = []
    # Top cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    # Middle bands
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    # Bottom cap
    bot = len(v_arr) - 1
    r_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([r_last + j, bot, r_last + jn])
    return v_arr, np.asarray(faces, dtype=np.int32)


def _make_frustum_mesh(
    p_top: np.ndarray,
    p_bot: np.ndarray,
    r_top: float,
    r_bot: float,
    n_rings: int = 10,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated frustum/cone mesh between `p_top` and `p_bot` (great for skirts/sleeves)."""
    axis = p_bot - p_top
    length = float(np.linalg.norm(axis))
    u = axis / max(length, 1e-8)
    alt = np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = alt - float(np.dot(alt, u)) * u
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)

    verts = []
    for ri in range(n_rings):
        t = ri / float(n_rings - 1)
        c = (1.0 - t) * p_top + t * p_bot
        r = (1.0 - t) * r_top + t * r_bot
        for si in range(n_seg):
            th = 2.0 * math.pi * si / n_seg
            verts.append(c + r * (math.cos(th) * e1 + math.sin(th) * e2))
    faces = []
    for ri in range(n_rings - 1):
        for si in range(n_seg):
            sn = (si + 1) % n_seg
            a = ri * n_seg + si
            b = ri * n_seg + sn
            c = (ri + 1) * n_seg + si
            d = (ri + 1) * n_seg + sn
            faces.append([a, c, d])
            faces.append([a, d, b])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _build_chibi_rig_and_mesh(
    *,
    with_skirt: bool = False,
    with_twintails: bool = False,
    with_puffy_sleeve: bool = False,
    with_cape: bool = False,
    head_radius: float = 0.17,
    mesh_subdiv: int = 1,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 1.0 m non-uniform stylized chibi rig (short arms, oversized head) with real skinned mesh."""
    names, parents, rest = build_diverse_rig(
        scale=0.58, facing="-Y", a_pose_deg=25.0, naming="plain", include_fingers=True
    )
    # Exaggerate chibi proportions: shorten arms to 0.80x
    b_map = {n: i for i, n in enumerate(names)}
    for side in ("Left", "Right"):
        i_arm = b_map[f"{side}Arm"]
        p_arm = rest[i_arm, :3, 3].copy()
        # Scale entire arm subtree around shoulder by 0.80
        for bi in range(len(names)):
            cur = bi
            while cur >= 0 and cur != i_arm:
                cur = parents[cur]
            if cur == i_arm and bi != i_arm:
                rest[bi, :3, 3] = p_arm + 0.80 * (rest[bi, :3, 3] - p_arm)

    # Optional secondary bones for skirt, cape/shawl, and twin-tails
    extra_bones: list[tuple[str, int, np.ndarray]] = []
    if with_twintails:
        i_head = b_map["Head"]
        p_hd = rest[i_head, :3, 3]
        for sgn, nm in ((+1.0, "Hair_TwinTail_L"), (-1.0, "Hair_TwinTail_R")):
            m = rest[i_head].copy()
            m[:3, 3] = p_hd + np.array([sgn * (head_radius + 0.04), 0.04, 0.06])
            extra_bones.append((nm, i_head, m))
    if with_skirt:
        i_hips = b_map["Hips"]
        m = rest[i_hips].copy()
        m[:3, 3] = rest[i_hips, :3, 3] + np.array([0.0, 0.0, -0.05])
        extra_bones.append(("Skirt_Hem", i_hips, m))
    if with_cape:
        i_sp2 = b_map["Spine2"]
        m = rest[i_sp2].copy()
        m[:3, 3] = rest[i_sp2, :3, 3] + np.array([0.0, 0.08, 0.02])
        extra_bones.append(("Cape_Back", i_sp2, m))

    for nm, par, mat in extra_bones:
        names.append(nm)
        parents.append(par)
        rest = np.concatenate([rest, mat[None]], axis=0)
    b_map = {n: i for i, n in enumerate(names)}
    n_bones = len(names)

    # Build rest_tails
    rest_tails = np.zeros((n_bones, 3), dtype=np.float64)
    children_of: list[list[int]] = [[] for _ in range(n_bones)]
    for i, p in enumerate(parents):
        if p >= 0:
            children_of[p].append(i)
    for i in range(n_bones):
        if children_of[i]:
            rest_tails[i] = np.mean([rest[c, :3, 3] for c in children_of[i]], axis=0)
        elif names[i] == "Head":
            rest_tails[i] = rest[i, :3, 3] + np.array([0.0, 0.0, 2.0 * head_radius])
        else:
            p = parents[i]
            d = rest[i, :3, 3] - rest[p, :3, 3] if p >= 0 else np.array([0.0, 0.0, 0.05])
            rest_tails[i] = rest[i, :3, 3] + 0.5 * d

    # Assemble clean watertight triangulated sub-meshes per body part
    s_lat = max(10, 10 * int(mesh_subdiv))
    s_lon = max(14, 14 * int(mesh_subdiv))
    s_ring = max(10, 10 * int(mesh_subdiv))
    s_seg = max(14, 14 * int(mesh_subdiv))

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    v_off = 0

    def _add_part(v: np.ndarray, f: np.ndarray, bone_idx: int) -> None:
        nonlocal v_off
        w = np.zeros((len(v), n_bones), dtype=np.float64)
        w[:, bone_idx] = 1.0
        all_v.append(v)
        all_f.append(f + v_off)
        all_w.append(w)
        v_off += len(v)

    # Giant chibi Head
    i_head = b_map["Head"]
    head_c = rest[i_head, :3, 3] + np.array([0.0, 0.0, head_radius * 0.85])
    vh, fh = _make_sphere_mesh(
        head_c, np.array([head_radius * 0.96, head_radius * 0.92, head_radius * 1.02]), n_lat=s_lat, n_lon=s_lon
    )
    _add_part(vh, fh, i_head)

    if with_twintails:
        for sgn, nm in ((+1.0, "Hair_TwinTail_L"), (-1.0, "Hair_TwinTail_R")):
            bi_tt = b_map[nm]
            p_top = head_c + np.array([sgn * (head_radius + 0.03), 0.05, 0.06])
            p_bot = head_c + np.array([sgn * (head_radius + 0.07), 0.08, -0.22])
            vt, ft = _make_frustum_mesh(p_top, p_bot, 0.030, 0.025, n_rings=s_ring, n_seg=s_seg)
            _add_part(vt, ft, bi_tt)

    # Torso: Spine, Spine1, Spine2 (+ optional rear cape/shawl lobe on Spine2)
    for r, rads in (
        ("Spine", np.array([0.085, 0.065, 0.055])),
        ("Spine1", np.array([0.090, 0.068, 0.055])),
        ("Spine2", np.array([0.095, 0.070, 0.065])),
    ):
        bi = b_map[r]
        c = rest[bi, :3, 3] + np.array([0.0, 0.0, 0.03])
        vt, ft = _make_sphere_mesh(c, rads, n_lat=s_lat, n_lon=s_lon)
        _add_part(vt, ft, bi)

    if with_cape:
        i_sp2 = b_map["Spine2"]
        c_cape = rest[i_sp2, :3, 3] + np.array([0.0, 0.13, -0.02])
        vc, fc = _make_sphere_mesh(c_cape, np.array([0.115, 0.055, 0.105]), n_lat=s_lat, n_lon=s_lon)
        _add_part(vc, fc, b_map["Cape_Back"])

    # Hips: flared skirt vs tight pants
    i_hips = b_map["Hips"]
    p_hips = rest[i_hips, :3, 3]
    if with_skirt:
        vs, fs = _make_frustum_mesh(
            p_hips + np.array([0.0, 0.0, 0.04]),
            p_hips + np.array([0.0, 0.0, -0.18]),
            r_top=0.085,
            r_bot=0.165,
            n_rings=max(12, 12 * int(mesh_subdiv)),
            n_seg=max(24, 24 * int(mesh_subdiv)),
        )
        _add_part(vs, fs, b_map["Skirt_Hem"])
        vhp, fhp = _make_sphere_mesh(
            p_hips + np.array([0.0, 0.0, 0.01]), np.array([0.082, 0.068, 0.045]), n_lat=s_lat, n_lon=s_lon
        )
        _add_part(vhp, fhp, i_hips)
    else:
        vhp, fhp = _make_sphere_mesh(p_hips, np.array([0.092, 0.068, 0.058]), n_lat=s_lat, n_lon=s_lon)
        _add_part(vhp, fhp, i_hips)

    # Tubular limbs
    limb_specs = [
        ("LeftArm", "LeftForeArm", 0.026, 0.024),
        ("RightArm", "RightForeArm", 0.026, 0.024),
        ("LeftForeArm", "LeftHand", 0.022, 0.048 if with_puffy_sleeve else 0.020),
        ("RightForeArm", "RightHand", 0.022, 0.048 if with_puffy_sleeve else 0.020),
        ("LeftUpLeg", "LeftLeg", 0.046, 0.038),
        ("RightUpLeg", "RightLeg", 0.046, 0.038),
        ("LeftLeg", "LeftFoot", 0.034, 0.028),
        ("RightLeg", "RightFoot", 0.034, 0.028),
        ("LeftFoot", "LeftToeBase", 0.026, 0.024),
        ("RightFoot", "RightToeBase", 0.026, 0.024),
    ]
    for r_a, r_b, ra, rb in limb_specs:
        bi_a, bi_b = b_map[r_a], b_map[r_b]
        vl, fl = _make_frustum_mesh(rest[bi_a, :3, 3], rest[bi_b, :3, 3], ra, rb, n_rings=s_ring, n_seg=s_seg)
        _add_part(vl, fl, bi_a)

    # Thin hands (palm thickness ~1.6 cm!)
    for side in ("Left", "Right"):
        bi_h = b_map[f"{side}Hand"]
        bi_m = b_map[f"{side}HandMiddle1"]
        u_h = rest[bi_m, :3, 3] - rest[bi_h, :3, 3]
        lh = float(np.linalg.norm(u_h))
        u_hat = u_h / max(lh, 1e-6)
        # Palm normal along -Z in T-pose / tilted with A-pose
        fwd = np.array([0.0, -1.0, 0.0])
        p_nrm = np.cross(u_hat, fwd)
        p_nrm /= max(float(np.linalg.norm(p_nrm)), 1e-6)
        rad_ax = np.cross(p_nrm, u_hat)
        R_h = np.column_stack([u_hat, rad_ax, p_nrm])
        c_h = rest[bi_h, :3, 3] + 0.70 * u_h
        vs_loc, fs_loc = _make_sphere_mesh(np.zeros(3), np.array([0.052, 0.028, 0.015]), n_lat=s_lat, n_lon=s_lon)
        vs_w = c_h[None, :] + vs_loc @ R_h.T
        _add_part(vs_w, fs_loc, bi_h)

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    weights = np.concatenate(all_w, axis=0)
    return names, parents, rest, rest_tails, verts, faces, weights


def _make_pose_clip_from_joint_angles(
    frames: int,
    joint_rotvecs: dict[str, np.ndarray],
    fps: float = 30.0,
) -> dict[str, np.ndarray]:
    """Build a FlowHMR-format clip with specified SMPL-H local axis-angle rotations."""
    poses = np.zeros((frames, 52, 3), dtype=np.float64)
    for role, rv in joint_rotvecs.items():
        j = SMPLH_ROLE_TO_IDX[role]
        rv_arr = np.asarray(rv, dtype=np.float64)
        if rv_arr.ndim == 1:
            poses[:, j] = rv_arr[None, :]
        else:
            poses[:, j] = rv_arr
    trans = np.zeros((frames, 3), dtype=np.float64)
    trans[:, 1] = 0.92
    j52 = canonical_smplh_rest_joints()
    return {
        "poses": poses.astype(np.float32),
        "trans": trans.astype(np.float32),
        "local_joints_positions": np.repeat(j52[None], frames, axis=0).astype(np.float32),
        "foot_contacts": np.ones((frames, 4), dtype=np.float32),
        "mocap_framerate": np.float32(fps),
    }


# ---------------------------------------------------------------------------
# 1. Pure NumPy/SciPy AST Purity Check
# ---------------------------------------------------------------------------


class TestPurityAndImports(unittest.TestCase):
    """Ensure `reachkit/geometry.py` uses 100% pure Python + NumPy + SciPy only."""

    def test_zero_forbidden_imports_in_geometry(self) -> None:
        geo_path = Path(__file__).resolve().parents[1] / "reachkit" / "geometry.py"
        tree = ast.parse(geo_path.read_text(encoding="utf-8"))
        forbidden = {"torch", "jax", "cv2", "bpy", "mujoco", "modal", "trimesh", "open3d", "cvxpy"}
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        bad = found & forbidden
        self.assertEqual(bad, set(), msg=f"Forbidden dependencies imported in geometry.py: {bad}")


# ---------------------------------------------------------------------------
# 2. Exact SDF, Normal & C2 Barrier Finite-Difference Tests (< 1e-6 / < 1e-7)
# ---------------------------------------------------------------------------


class TestExactSDFsAndBarrier(unittest.TestCase):
    """Numerically verify every closed-form SDF, surface normal, and C2 barrier derivative."""

    def test_capsule_capsule_sdf_and_normal_fd(self) -> None:
        eps = 1e-7
        cases = [
            # Skew separated
            ("skew_sep", np.array([0.0, 0.0, 0.0]), np.array([0.4, 0.1, 0.0]), 0.05,
             np.array([0.1, 0.35, -0.2]), np.array([0.2, 0.30, 0.3]), 0.06),
            # Skew deep penetrating
            ("skew_pen", np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.05, 0.0]), 0.08,
             np.array([0.15, 0.04, -0.2]), np.array([0.15, 0.04, 0.2]), 0.07),
            # Parallel separated
            ("parallel_sep", np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), 0.04,
             np.array([0.1, 0.20, 0.05]), np.array([0.6, 0.20, 0.05]), 0.04),
            # Parallel deep penetrating
            ("parallel_pen", np.array([0.0, 0.0, 0.0]), np.array([0.4, 0.0, 0.0]), 0.07,
             np.array([0.05, 0.05, 0.02]), np.array([0.45, 0.05, 0.02]), 0.06),
            # Endpoint-to-endpoint
            ("end_to_end", np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), 0.04,
             np.array([0.35, 0.12, 0.05]), np.array([0.65, 0.22, 0.15]), 0.05),
        ]
        for label, a1, b1, ra, a2, b2, rb in cases:
            phi, ca, cb, nw = sdf_capsule_capsule(a1, b1, ra, a2, b2, rb)
            self.assertAlmostEqual(float(np.linalg.norm(nw)), 1.0, places=10, msg=label)
            # Check d(phi)/d(translate A) == +nw and d(phi)/d(translate B) == -nw
            g_a_fd = np.zeros(3)
            g_b_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                g_a_fd[k] = (
                    sdf_capsule_capsule(a1 + e, b1 + e, ra, a2, b2, rb)[0]
                    - sdf_capsule_capsule(a1 - e, b1 - e, ra, a2, b2, rb)[0]
                ) / (2.0 * eps)
                g_b_fd[k] = (
                    sdf_capsule_capsule(a1, b1, ra, a2 + e, b2 + e, rb)[0]
                    - sdf_capsule_capsule(a1, b1, ra, a2 - e, b2 - e, rb)[0]
                ) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(nw - g_a_fd))), 1e-6, msg=f"{label} grad_A err")
            self.assertLess(float(np.max(np.abs(-nw - g_b_fd))), 1e-6, msg=f"{label} grad_B err")

            # Also check rotation of capsule A around origin matches Envelope Theorem: (ca x nw)
            rot_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                Rp = Rotation.from_rotvec(e).as_matrix()
                Rm = Rotation.from_rotvec(-e).as_matrix()
                rot_fd[k] = (
                    sdf_capsule_capsule(Rp @ a1, Rp @ b1, ra, a2, b2, rb)[0]
                    - sdf_capsule_capsule(Rm @ a1, Rm @ b1, ra, a2, b2, rb)[0]
                ) / (2.0 * eps)
            rot_ana = np.cross(ca, nw)
            self.assertLess(float(np.max(np.abs(rot_ana - rot_fd))), 1e-6, msg=f"{label} rot_A err")

    def test_sphere_ellipsoid_eberly_sdf_and_normal_fd(self) -> None:
        eps = 1e-7
        center = np.array([0.12, -0.05, 0.80], dtype=np.float64)
        rot = Rotation.from_euler("xyz", [0.35, -0.5, 0.7]).as_matrix()
        radii = np.array([0.18, 0.14, 0.10], dtype=np.float64)  # asymmetric chibi skull!
        r_a = 0.025

        # Test points in local frame: outside, shallow inside, deep near-center inside, coordinate plane outside focal
        local_pts = [
            ("outside_generic", np.array([0.22, -0.15, 0.14])),
            ("shallow_inside", np.array([0.11, 0.06, -0.04])),
            ("deep_near_center", np.array([0.02, -0.015, 0.012])),
            ("plane_outside_focal", np.array([0.24, 0.10, 0.0])),
            ("axis_major_outside", np.array([0.25, 0.0, 0.0])),
        ]
        for label, y_loc in local_pts:
            x = center + rot @ y_loc
            phi, ca, cb, nw = sdf_sphere_ellipsoid(x, r_a, center, rot, radii)
            # Closest point must lie strictly on the ellipsoid surface!
            y_star = rot.T @ (cb - center)
            surf_err = abs(float(np.sum((y_star / radii) ** 2)) - 1.0)
            self.assertLess(surf_err, 1e-10, msg=f"{label} surface err={surf_err}")
            self.assertAlmostEqual(float(np.linalg.norm(nw)), 1.0, places=10, msg=label)

            # Deep near-center MUST NOT collapse to 0 (defeating Quilez bug!)
            if label == "deep_near_center":
                self.assertLess(phi, -0.08 - r_a, msg=f"Ellipsoid SDF collapsed near center: {phi}")

            # Central FD for d(phi)/dx == nw
            g_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                g_fd[k] = (
                    sdf_sphere_ellipsoid(x + e, r_a, center, rot, radii)[0]
                    - sdf_sphere_ellipsoid(x - e, r_a, center, rot, radii)[0]
                ) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(nw - g_fd))), 1e-6, msg=f"{label} grad_x err")

            # Central FD for ellipsoid rotation around `center`: -( (cb - center) x nw )
            rot_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                Rp = Rotation.from_rotvec(e).as_matrix() @ rot
                Rm = Rotation.from_rotvec(-e).as_matrix() @ rot
                rot_fd[k] = (
                    sdf_sphere_ellipsoid(x, r_a, center, Rp, radii)[0]
                    - sdf_sphere_ellipsoid(x, r_a, center, Rm, radii)[0]
                ) / (2.0 * eps)
            rot_ana = -np.cross(cb - center, nw)
            self.assertLess(float(np.max(np.abs(rot_ana - rot_fd))), 1e-6, msg=f"{label} rot_E err")

        # Also test exact Eberly interior focal-ellipse lift (`z2 = 0` inside focal ellipse!)
        y_focal = np.array([0.04, 0.02, 0.0])
        x_focal = center + rot @ y_focal
        phi_f, _, cb_f, _ = sdf_sphere_ellipsoid(x_focal, 0.0, center, rot, radii)
        y_star_f = rot.T @ (cb_f - center)
        self.assertLess(abs(float(np.sum((y_star_f / radii) ** 2)) - 1.0), 1e-10)
        self.assertGreater(abs(float(y_star_f[2])), 0.05, msg="Focal ellipse lift failed to lift off z2=0!")
        # Verify optimality against dense random surface sampling
        rng = np.random.default_rng(7)
        u = rng.normal(size=(5000, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        surf_pts = u * radii[None, :]
        min_d_sample = float(np.min(np.linalg.norm(surf_pts - y_focal[None, :], axis=1)))
        self.assertLessEqual(abs(phi_f), min_d_sample + 1e-6)

    def test_eberly_interior_focal_ellipse_all_three_implementations(self) -> None:
        """Exhaustively verify interior focal-ellipse & near-plane accuracy (< 1e-6 m) on ALL 3 Eberly SDFs."""

        def _exact_ref_ellipsoid_sdf(y_loc: np.ndarray, rad: np.ndarray) -> tuple[float, np.ndarray]:
            """Independent exact ground-truth ellipsoid SDF in local frame via brentq in u = t + 1."""
            order = np.argsort(-rad)
            e = rad[order].astype(np.float64)
            y_ord = y_loc[order].astype(np.float64)
            sgn = np.where(y_ord < 0.0, -1.0, 1.0)
            y = np.abs(y_ord)
            e0, e1, e2 = float(e[0]), float(e[1]), float(e[2])
            y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])
            if e0 - e2 <= 1e-12 * max(e0, 1.0):
                d = float(np.linalg.norm(y))
                x_ord = (e0 / d) * y if d > 1e-15 else np.array([0.0, 0.0, e0])
                x_loc = np.empty(3)
                x_loc[order] = sgn * x_ord
                return d - e0, x_loc
            z = np.array([y0 / e0, y1 / e1, y2 / e2], dtype=np.float64)
            s_ell = float(z[0] ** 2 + z[1] ** 2 + z[2] ** 2)
            inside = s_ell < 1.0
            r0 = (e0 / e2) ** 2
            r1 = (e1 / e2) ** 2
            # Prolate case (e0 > e1 == e2): exact 2D reduction in (y0, hypot(y1, y2))
            if e1 - e2 <= 1e-12 * max(e0, 1.0):
                y_rad = math.hypot(y1, y2)
                z_rad = y_rad / e2
                if z_rad == 0.0:
                    s_f = (r0 * z[0] / (r0 - 1.0)) ** 2
                    if s_f < 1.0:
                        x0 = e0 * r0 * z[0] / (r0 - 1.0)
                        xr = e2 * math.sqrt(max(0.0, 1.0 - s_f))
                        x_ord = np.array([x0, 0.0, xr])
                    else:
                        x_ord = np.array([e0, 0.0, 0.0])
                else:
                    def _g2(u_v: float) -> float:
                        return (r0 * z[0] / (u_v + (r0 - 1.0))) ** 2 + (z_rad / u_v) ** 2 - 1.0
                    u_lo = z_rad
                    u_hi = 1.0 if inside else max(1.0, math.hypot(r0 * z[0], z_rad) + 1.0)
                    while _g2(u_hi) > 0.0:
                        u_hi *= 2.0
                    u_star = brentq(_g2, u_lo, u_hi, xtol=1e-30, rtol=1e-15, maxiter=200)
                    x0 = e0 * r0 * z[0] / (u_star + (r0 - 1.0))
                    xr = e2 * z_rad / u_star
                    x_ord = np.array([x0, xr * (y1 / y_rad), xr * (y2 / y_rad)])
                d = float(np.linalg.norm(y - x_ord))
                x_loc = np.empty(3)
                x_loc[order] = sgn * x_ord
                return (-d if inside else d), x_loc
            # Triaxial / oblate (e0 >= e1 > e2)
            if y2 == 0.0:
                s_f = (r0 * z[0] / (r0 - 1.0)) ** 2 + (r1 * z[1] / (r1 - 1.0)) ** 2
                if inside and s_f < 1.0:
                    x0 = e0 * r0 * z[0] / (r0 - 1.0)
                    x1 = e1 * r1 * z[1] / (r1 - 1.0)
                    x2 = e2 * math.sqrt(max(0.0, 1.0 - s_f))
                    x_ord = np.array([x0, x1, x2])
                else:
                    # Exact 2D root on (e0, e1) ellipse
                    r01 = (e0 / e1) ** 2
                    if y1 == 0.0:
                        if inside and (r01 - 1.0) > 1e-12 and (r01 * (y0 / e0) / (r01 - 1.0)) < 1.0:
                            x0 = e0 * r01 * (y0 / e0) / (r01 - 1.0)
                            x1 = e1 * math.sqrt(max(0.0, 1.0 - (x0 / e0) ** 2))
                            x_ord = np.array([x0, x1, 0.0])
                        else:
                            x_ord = np.array([e0, 0.0, 0.0])
                    else:
                        z0_2 = y0 / e0
                        z1_2 = y1 / e1
                        def _g2d(u_v: float) -> float:
                            return (r01 * z0_2 / (u_v + (r01 - 1.0))) ** 2 + (z1_2 / u_v) ** 2 - 1.0
                        u_lo = z1_2
                        u_hi = 1.0 if inside else max(1.0, math.hypot(r01 * z0_2, z1_2) + 1.0)
                        while _g2d(u_hi) > 0.0:
                            u_hi *= 2.0
                        u_star = brentq(_g2d, u_lo, u_hi, xtol=1e-30, rtol=1e-15, maxiter=200)
                        x0 = e0 * r01 * z0_2 / (u_star + (r01 - 1.0))
                        x1 = e1 * z1_2 / u_star
                        x_ord = np.array([x0, x1, 0.0])
            else:
                def _g3(u_v: float) -> float:
                    return (
                        (r0 * z[0] / (u_v + (r0 - 1.0))) ** 2
                        + (r1 * z[1] / (u_v + (r1 - 1.0))) ** 2
                        + (z[2] / u_v) ** 2
                        - 1.0
                    )
                u_lo = z[2]
                u_hi = 1.0 if inside else max(1.0, math.sqrt((r0 * z[0]) ** 2 + (r1 * z[1]) ** 2 + z[2] ** 2) + 1.0)
                while _g3(u_hi) > 0.0:
                    u_hi *= 2.0
                u_star = brentq(_g3, u_lo, u_hi, xtol=1e-30, rtol=1e-15, maxiter=200)
                x0 = e0 * r0 * z[0] / (u_star + (r0 - 1.0))
                x1 = e1 * r1 * z[1] / (u_star + (r1 - 1.0))
                x2 = e2 * z[2] / u_star
                x_ord = np.array([x0, x1, x2])
            d = float(np.linalg.norm(y - x_ord))
            x_loc = np.empty(3)
            x_loc[order] = sgn * x_ord
            return (-d if inside else d), x_loc

        y2_sweep = [0.0, 1e-13, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-4, 1e-3]
        center = np.array([0.23, -0.17, 0.91], dtype=np.float64)
        rot = Rotation.from_euler("xyz", [0.42, -0.63, 0.85]).as_matrix()
        ellipsoid_cases = [
            ("triaxial_sorted", np.array([0.18, 0.14, 0.10])),
            ("triaxial_unsorted", np.array([0.10, 0.18, 0.14])),
            ("oblate", np.array([0.16, 0.16, 0.09])),
            ("prolate", np.array([0.19, 0.10, 0.10])),
            ("sphere", np.array([0.12, 0.12, 0.12])),
        ]

        for ename, radii in ellipsoid_cases:
            order = np.argsort(-radii)
            pts_loc: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
            # Interior focal-ellipse, near-caustic, outside-focal, and near-center across full y2 sweep
            xy_pairs = [(0.04, 0.02), (-0.03, 0.015), (0.075, 0.025), (0.14, 0.02), (1e-4, -1e-5)]
            for y2_v in y2_sweep:
                for x0_v, x1_v in xy_pairs:
                    y_ord = np.array([x0_v, x1_v, y2_v], dtype=np.float64)
                    # Keep unsorted cases testing the TRUE minor axis (`order[2]`)!
                    y_l = np.empty(3, dtype=np.float64)
                    y_l[order] = y_ord
                    pts_loc.append(y_l)

            pts_loc_arr = np.stack(pts_loc, axis=0)
            pts_w = center[None, :] + pts_loc_arr @ rot.T
            M = len(pts_w)
            r_a = 0.025

            # Reference ground truth
            phi_ref = np.array([_exact_ref_ellipsoid_sdf(yl, radii)[0] for yl in pts_loc_arr], dtype=np.float64)

            # 1. Scalar sdf_sphere_ellipsoid
            phi_sc = np.empty(M, dtype=np.float64)
            surf_sc = np.empty(M, dtype=np.float64)
            for i in range(M):
                p_i, _, cb_i, nw_i = sdf_sphere_ellipsoid(pts_w[i], r_a, center, rot, radii)
                phi_sc[i] = p_i + r_a
                ys_i = rot.T @ (cb_i - center)
                surf_sc[i] = abs(float(np.sum((ys_i / radii) ** 2)) - 1.0)
                self.assertAlmostEqual(float(np.linalg.norm(nw_i)), 1.0, places=10, msg=f"{ename}[{i}] scalar |n|")

            # 2. Vectorized _sdf_spheres_ellipsoids_batch
            phi_se, cb_se, nw_se = _sdf_spheres_ellipsoids_batch(
                pts_w,
                np.full(M, r_a, dtype=np.float64),
                np.broadcast_to(center[None, :], (M, 3)),
                np.broadcast_to(rot[None, :, :], (M, 3, 3)),
                np.broadcast_to(radii[None, :], (M, 3)),
            )
            phi_se_0 = phi_se + r_a
            ys_se = np.einsum("ij,mj->mi", rot.T, cb_se - center[None, :])
            surf_se = np.abs(np.sum((ys_se / radii[None, :]) ** 2, axis=1) - 1.0)
            np.testing.assert_allclose(np.linalg.norm(nw_se, axis=1), 1.0, atol=1e-10)

            # 3. Vectorized _sdf_points_ellipsoid_batch (takes sorted or unsorted radii)
            phi_pt = _sdf_points_ellipsoid_batch(pts_w, center, rot, radii)

            err_sc = float(np.max(np.abs(phi_sc - phi_ref)))
            err_se = float(np.max(np.abs(phi_se_0 - phi_ref)))
            err_pt = float(np.max(np.abs(phi_pt - phi_ref)))
            max_surf_sc = float(np.max(surf_sc))
            max_surf_se = float(np.max(surf_se))

            self.assertLess(err_sc, 1e-6, msg=f"{ename} scalar SDF error={err_sc:.3e}")
            self.assertLess(err_se, 1e-6, msg=f"{ename} _sdf_spheres_ellipsoids_batch error={err_se:.3e}")
            self.assertLess(err_pt, 1e-6, msg=f"{ename} _sdf_points_ellipsoid_batch error={err_pt:.3e}")
            self.assertLess(max_surf_sc, 1e-6, msg=f"{ename} scalar witness surface error={max_surf_sc:.3e}")
            self.assertLess(max_surf_se, 1e-6, msg=f"{ename} batch witness surface error={max_surf_se:.3e}")
            # Explicit center [0,0,0] check: must equal -min(radii), never collapse to 0!
            min_r = float(np.min(radii))
            self.assertAlmostEqual(float(phi_sc[0]), -min_r, places=10, msg=f"{ename} scalar center")
            self.assertAlmostEqual(float(phi_se_0[0]), -min_r, places=10, msg=f"{ename} se_batch center")
            self.assertAlmostEqual(float(phi_pt[0]), -min_r, places=10, msg=f"{ename} pt_batch center")

    def test_round_cone_vs_round_cone_symmetry(self) -> None:
        """round_cone-vs-round_cone evaluation must be symmetric in (A, B) vs (B, A) with opposite normals."""
        def _make_rc(label: str, p1: np.ndarray, p2: np.ndarray, r1: float, r2: float) -> CollisionPrimitive:
            return CollisionPrimitive(
                kind="round_cone", bone_idx=0, role=label, label=label,
                p1_local=p1, p2_local=p2, r1=r1, r2=r2,
            )

        rc_a = _make_rc("RC_A", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.24]), 0.03, 0.07)
        rc_b = _make_rc("RC_B", np.array([0.0, 0.0, 0.0]), np.array([0.20, 0.0, 0.0]), 0.05, 0.11)
        pa = np.array([0.02, -0.01, 0.10])
        ra = Rotation.from_euler("xyz", [0.25, -0.4, 0.3]).as_matrix()
        pb = np.array([0.09, 0.04, 0.16])
        rb = Rotation.from_euler("xyz", [-0.5, 0.6, -0.2]).as_matrix()

        hits_ab = eval_primitive_pair_sdf(rc_a, pa, ra, rc_b, pb, rb)
        hits_ba = eval_primitive_pair_sdf(rc_b, pb, rb, rc_a, pa, ra)
        # Symmetric evaluation emits A-spheres-vs-B AND B-spheres-vs-A (3 + 3 = 6 hits)
        self.assertEqual(len(hits_ab), len(rc_a.inscribed_radii) + len(rc_b.inscribed_radii))
        self.assertEqual(len(hits_ba), len(rc_a.inscribed_radii) + len(rc_b.inscribed_radii))
        # Sorted phi multisets match identically
        np.testing.assert_allclose(sorted(h[0] for h in hits_ab), sorted(h[0] for h in hits_ba), atol=1e-12)
        best_ab = min(hits_ab, key=lambda h: h[0])
        best_ba = min(hits_ba, key=lambda h: h[0])
        self.assertAlmostEqual(best_ab[0], best_ba[0], places=12)
        np.testing.assert_allclose(best_ab[3], -best_ba[3], atol=1e-12)

    def test_sphere_round_cone_sdf_and_normal_fd(self) -> None:
        eps = 1e-7
        p1 = np.array([0.05, 0.02, 0.55], dtype=np.float64)
        p2 = np.array([0.08, -0.01, 0.25], dtype=np.float64)
        r1, r2 = 0.09, 0.17  # flared skirt!
        r_a = 0.022

        test_pts = [
            ("cap1_out", p1 + np.array([0.03, 0.02, 0.16])),
            ("cap1_in", p1 + np.array([0.01, -0.01, 0.05])),
            ("cap2_out", p2 + np.array([0.08, 0.04, -0.22])),
            ("cap2_in", p2 + np.array([0.03, -0.02, -0.10])),
            ("body_out", 0.5 * (p1 + p2) + np.array([0.22, 0.05, 0.01])),
            ("body_in", 0.5 * (p1 + p2) + np.array([0.06, -0.03, 0.01])),
        ]
        for label, x in test_pts:
            phi, ca, cb, nw = sdf_sphere_round_cone(x, r_a, p1, p2, r1, r2)
            self.assertAlmostEqual(float(np.linalg.norm(nw)), 1.0, places=10, msg=label)
            g_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                g_fd[k] = (
                    sdf_sphere_round_cone(x + e, r_a, p1, p2, r1, r2)[0]
                    - sdf_sphere_round_cone(x - e, r_a, p1, p2, r1, r2)[0]
                ) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(nw - g_fd))), 1e-6, msg=f"{label} grad_x err")

            # Verify rotation of round-cone around p1 matches Envelope Theorem: -((cb - p1) x nw)
            rot_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                Rp = Rotation.from_rotvec(e).as_matrix()
                Rm = Rotation.from_rotvec(-e).as_matrix()
                rot_fd[k] = (
                    sdf_sphere_round_cone(x, r_a, p1, p1 + Rp @ (p2 - p1), r1, r2)[0]
                    - sdf_sphere_round_cone(x, r_a, p1, p1 + Rm @ (p2 - p1), r1, r2)[0]
                ) / (2.0 * eps)
            rot_ana = -np.cross(cb - p1, nw)
            self.assertLess(float(np.max(np.abs(rot_ana - rot_fd))), 1e-6, msg=f"{label} rot_RC err")

        # Degenerate sphere-enclosure guard: l = 0.02 < |r1 - r2| = 0.10
        phi_deg, _, _, nw_deg = sdf_sphere_round_cone(
            np.array([0.25, 0.0, 0.0]), 0.01, np.array([0.0, 0.0, 0.0]), np.array([0.02, 0.0, 0.0]), 0.05, 0.15
        )
        self.assertAlmostEqual(phi_deg, (0.23 - 0.15) - 0.01, places=10)
        self.assertAlmostEqual(float(np.linalg.norm(nw_deg)), 1.0, places=10)

    def test_c2_barrier_continuity_and_derivatives(self) -> None:
        delta = 0.015
        eps = 1e-7

        # Continuity across u = 0 and u = delta
        p0m, d0m, dd0m = c2_barrier(-1e-12, delta)
        p0p, d0p, dd0p = c2_barrier(+1e-12, delta)
        self.assertLess(abs(p0p - p0m), 1e-12)
        self.assertLess(abs(d0p - d0m), 1e-12)
        self.assertLess(abs(dd0p - dd0m), 1e-9)

        pdm, ddm, dddm = c2_barrier(delta - 1e-10, delta)
        pdp, ddp, dddp = c2_barrier(delta + 1e-10, delta)
        self.assertLess(abs(pdp - pdm), 1e-10)
        self.assertLess(abs(ddp - ddm), 1e-9)
        self.assertLess(abs(dddp - dddm), 1e-7)

        # Central FD for Psi' and Psi'' across all regimes including deep penetration (0.15 m!)
        for u in (-0.02, 0.002, 0.0075, 0.014, 0.02, 0.15):
            val, dp, d2p = c2_barrier(u, delta)
            self.assertTrue(math.isfinite(val) and math.isfinite(dp) and math.isfinite(d2p))
            vp, dpp, _ = c2_barrier(u + eps, delta)
            vm, dpm, _ = c2_barrier(u - eps, delta)
            dp_fd = (vp - vm) / (2.0 * eps)
            d2p_fd = (dpp - dpm) / (2.0 * eps)
            self.assertLess(abs(dp - dp_fd), 1e-7, msg=f"Psi' mismatch at u={u}")
            self.assertLess(abs(d2p - d2p_fd), 1e-7, msg=f"Psi'' mismatch at u={u}")


# ---------------------------------------------------------------------------
# 3. Exact Analytical Screw-Jacobians Integrated with FKFrameState (< 1e-6)
# ---------------------------------------------------------------------------


class TestFKFrameStateJacobians(unittest.TestCase):
    """Verify Collision Barrier, Hemisphere Ordering, Interaction Mesh & Inequalities vs central FD (< 1e-6)."""

    def _build_penetrating_setup(self, *, gamma_axial: float = 1.0):
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=True, with_twintails=False, head_radius=0.17
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Source clip where RightHand stabs deeply into chibi Head & LeftHand crosses into torso/skirt!
        clip = _make_pose_clip_from_joint_angles(
            frames=3,
            joint_rotvecs={
                "RightArm": np.array([-0.8, 1.0, -0.8]),
                "RightForeArm": np.array([0.0, 1.5, 0.0]),
                "LeftArm": np.array([0.0, -1.20, -0.65]),
                "LeftForeArm": np.array([0.0, -1.50, 0.0]),
            },
        )
        cfg_ik = WholeBodyIKConfig()
        model = _build_anatomical_rig_model(names, parents, rest, rest_tails=rest_tails, config=cfg_ik)
        # Build a pose where LeftHand stabs deeply into Head & RightHand stabs into Hips skirt
        warm_w, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        state = _project_world_to_state(model, warm_w, clamp_limits=False)
        # Perturb slightly so all joints are off symmetry planes
        rng = np.random.default_rng(17)
        dq = rng.uniform(-0.10, 0.10, size=(3, model.nv))
        state = _state_retract(model, state, dq.ravel())
        pos, rot, S_w = _compute_fk_batch(model, state)
        return cm, clip, rest, rest_tails, model, state, pos, rot, S_w

    def test_interaction_mesh_collision_ordering_and_ineq_jacobians_fd(self) -> None:
        eps = 1e-6
        cm, clip, rest, rest_tails, model, state, pos, rot, S_w = self._build_penetrating_setup(gamma_axial=1.0)

        def _make_fstate(st, t_idx: int = 1) -> FKFrameState:
            p, r, sw = _compute_fk_batch(model, st)
            return FKFrameState(t=t_idx, pos=p[t_idx], rot=r[t_idx], bidx=model.bidx, nv=model.nv, _model=model, _S_w=sw[t_idx])

        # (a) Pure Interaction Mesh Laplacian residual Jacobian
        g_im = GeometryGuidance(
            clip, cm, rest,
            config=GeometryGuidanceConfig(enable_im=True, enable_collision=False, enable_ordering=False, enable_hard_alm=False),
        )
        g_im.pre_outer_pass(pos, rot, outer_iter=0)
        fs0 = _make_fstate(state, 1)
        r0, J0 = g_im.frame_residuals(fs0)[0]
        g_im_ana = J0.T @ r0
        g_im_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((3, model.nv))
            dq[1, col] = eps
            rp = g_im.frame_residuals(_make_fstate(_state_retract(model, state, dq.ravel()), 1))[0][0]
            rm = g_im.frame_residuals(_make_fstate(_state_retract(model, state, (-dq).ravel()), 1))[0][0]
            g_im_fd[col] = (0.5 * float(np.dot(rp, rp)) - 0.5 * float(np.dot(rm, rm))) / (2.0 * eps)
        rel_im = float(np.max(np.abs(g_im_ana - g_im_fd))) / max(1.0, float(np.max(np.abs(g_im_fd))))
        self.assertLess(rel_im, 1e-6, msg=f"Interaction Mesh FD mismatch: rel={rel_im:.2e}")

        # Verify zero-np.cross fast screw Jacobians match FKFrameState.point_jacobian / omega_jacobian bit-identically!
        bi_rh = model.bidx["RightHand"]
        bi_hd = model.bidx["Head"]
        pt_a = fs0.pos[bi_rh] + np.array([0.01, -0.02, 0.03])
        pt_b = fs0.pos[bi_hd] + np.array([-0.02, 0.01, 0.04])
        n_test = np.array([0.26726124, -0.53452248, 0.80178373])
        np.testing.assert_allclose(_fast_point_jacobian(fs0, bi_rh, pt_a), fs0.point_jacobian(bi_rh, pt_a), atol=1e-13)
        np.testing.assert_allclose(
            g_im._fast_rel_normal_jacobian(fs0, bi_rh, pt_a, bi_hd, pt_b, n_test),
            n_test @ (fs0.point_jacobian(bi_rh, pt_a) - fs0.point_jacobian(bi_hd, pt_b)),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            g_im._fast_ordering_jacobian(fs0, bi_rh, pt_a, bi_hd, pt_b, n_test),
            n_test @ (fs0.point_jacobian(bi_rh, pt_a) - fs0.point_jacobian(bi_hd, pt_b))
            + np.cross(n_test, pt_a - pt_b) @ fs0.omega_jacobian(bi_hd),
            atol=1e-13,
        )

        # (b) Pure Collision Barrier Jacobian (gamma_axial = 1.0 -> exact across ALL nv DoFs!)
        g_col = GeometryGuidance(
            clip, cm, rest,
            config=GeometryGuidanceConfig(
                enable_im=False, enable_collision=True, enable_ordering=False, enable_hard_alm=True, gamma_axial=1.0
            ),
        )
        g_col.pre_outer_pass(pos, rot, outer_iter=0)
        e_col, g_col_ana, H_col = g_col.frame_penalties(fs0)
        self.assertGreater(e_col, 1e-4, msg="Expected active collision in penetrating test pose!")
        # Verify PSD Gauss-Newton Hessian
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (H_col + H_col.T))))
        self.assertGreaterEqual(min_eig, -1e-9, msg=f"Collision Hessian not PSD: min_eig={min_eig}")
        g_col_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((3, model.nv))
            dq[1, col] = eps
            ep = g_col.frame_penalties(_make_fstate(_state_retract(model, state, dq.ravel()), 1))[0]
            em = g_col.frame_penalties(_make_fstate(_state_retract(model, state, (-dq).ravel()), 1))[0]
            g_col_fd[col] = (ep - em) / (2.0 * eps)
        rel_col = float(np.max(np.abs(g_col_ana - g_col_fd))) / max(1.0, float(np.max(np.abs(g_col_fd))))
        self.assertLess(rel_col, 1e-6, msg=f"Collision Barrier FD mismatch: rel={rel_col:.2e}")

        # Verify rigid-body common-ancestor cancellation: root translation gradient is identically 0!
        hips_q0 = model.active_joints[model.hips_active_idx].q_start
        self.assertLess(float(np.max(np.abs(g_col_ana[hips_q0 : hips_q0 + 3]))), 1e-11)

        # (c) Asymmetric axial weighting (gamma_axial = 0.15): exact 1.0x on limbs, 0.15x on axial, 0 on root trans!
        g_asym = GeometryGuidance(
            clip, cm, rest,
            config=GeometryGuidanceConfig(
                enable_im=False, enable_collision=True, enable_ordering=False, enable_hard_alm=False, gamma_axial=0.15
            ),
        )
        g_asym.pre_outer_pass(pos, rot, outer_iter=0)
        _, g_asym_ana, _ = g_asym.frame_penalties(fs0)
        self.assertLess(float(np.max(np.abs(g_asym_ana[hips_q0 : hips_q0 + 3]))), 1e-11)
        for aj in model.active_joints:
            sl = slice(aj.q_start, aj.q_end)
            if aj.role in ("LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"):
                np.testing.assert_allclose(g_asym_ana[sl], g_col_ana[sl], atol=1e-10)
            elif aj.role in ("Neck", "Head"):
                np.testing.assert_allclose(g_asym_ana[sl], 0.15 * g_col_ana[sl], atol=1e-10)

        # (d) Pure Hemisphere Ordering Penalty (E_ord) Jacobian — force hand behind head center!
        clip_front = _make_pose_clip_from_joint_angles(
            frames=3,
            joint_rotvecs={
                "RightArm": np.array([-0.8, 1.0, -0.8]),
                "RightForeArm": np.array([0.0, 1.5, 0.0]),
            },
        )
        g_ord = GeometryGuidance(
            clip_front, cm, rest, rest_tails=rest_tails,
            config=GeometryGuidanceConfig(
                enable_im=False, enable_collision=False, enable_ordering=True, enable_hard_alm=False, gamma_axial=1.0
            ),
        )
        # Swing RightArm behind the skull center so ordering penalty activates cleanly!
        aj_ra = model.active_joints[model.role_to_active["RightArm"]]
        dq_back = np.zeros((3, model.nv))
        dq_back[:, aj_ra.q_start + 1] = -1.3
        st_deep = _state_retract(model, state, dq_back.ravel())
        p_d, r_d, _ = _compute_fk_batch(model, st_deep)
        g_ord.pre_outer_pass(p_d, r_d, outer_iter=0)
        fs_d = _make_fstate(st_deep, 1)
        e_ord, g_ord_ana, _ = g_ord.frame_penalties(fs_d)
        self.assertGreater(e_ord, 1e-4, msg="Expected active Hemisphere Ordering penalty!")
        g_ord_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((3, model.nv))
            dq[1, col] = eps
            ep = g_ord.frame_penalties(_make_fstate(_state_retract(model, st_deep, dq.ravel()), 1))[0]
            em = g_ord.frame_penalties(_make_fstate(_state_retract(model, st_deep, (-dq).ravel()), 1))[0]
            g_ord_fd[col] = (ep - em) / (2.0 * eps)
        rel_ord = float(np.max(np.abs(g_ord_ana - g_ord_fd))) / max(1.0, float(np.max(np.abs(g_ord_fd))))
        self.assertLess(rel_ord, 1e-6, msg=f"Hemisphere Ordering FD mismatch: rel={rel_ord:.2e}")
        # Verify exact SE(3) invariance on root6 translation AND rotation for E_ord!
        self.assertLess(float(np.max(np.abs(g_ord_ana[hips_q0 : hips_q0 + 6]))), 1e-9)

        # (e) Hard-core inequalities Jacobian check on active violating pair
        ineqs0 = g_col.frame_inequalities(fs0)
        act_idx = max(range(len(ineqs0)), key=lambda i: ineqs0[i][0])
        gv0, grad_gv = ineqs0[act_idx]
        self.assertGreater(gv0, 0.0, msg="Expected at least one violating hard inequality")
        grad_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((3, model.nv))
            dq[1, col] = eps
            gp = g_col.frame_inequalities(_make_fstate(_state_retract(model, state, dq.ravel()), 1))[act_idx][0]
            gm = g_col.frame_inequalities(_make_fstate(_state_retract(model, state, (-dq).ravel()), 1))[act_idx][0]
            grad_fd[col] = (gp - gm) / (2.0 * eps)
        rel_iq = float(np.max(np.abs(grad_gv - grad_fd))) / max(1.0, float(np.max(np.abs(grad_fd))))
        self.assertLess(rel_iq, 1e-6, msg=f"Inequality FD mismatch: rel={rel_iq:.2e}")

    def test_whole_window_batch_matches_single_frame_bit_identically(self) -> None:
        """Whole-window vectorized batch path must match single-frame path (< 1e-11) & refresh on in-place mutation."""
        cm, clip, rest, rest_tails, model, state, pos, rot, S_w = self._build_penetrating_setup(gamma_axial=0.15)
        for enable_im in (True, False):
            cfg = GeometryGuidanceConfig(
                enable_im=enable_im,
                enable_collision=True,
                enable_ordering=True,
                enable_hard_alm=True,
                gamma_axial=0.15,
            )
            g_batch = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails, config=cfg)
            g_single = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails, config=cfg)
            g_batch.pre_outer_pass(pos, rot, outer_iter=0)
            g_single.pre_outer_pass(pos, rot, outer_iter=0)

            pos_buf = pos.copy()
            rot_buf = rot.copy()
            sw_buf = S_w.copy()

            # Pass 1: original pose; Pass 2: mutate pos_buf/rot_buf/sw_buf IN-PLACE to test cache safety!
            rng = np.random.default_rng(99)
            dq2 = rng.uniform(-0.12, 0.12, size=(len(pos), model.nv))
            p2, r2, sw2 = _compute_fk_batch(model, _state_retract(model, state, dq2.ravel()))

            for pass_i in range(2):
                if pass_i == 1:
                    pos_buf[:] = p2
                    rot_buf[:] = r2
                    sw_buf[:] = sw2

                for t in range(len(pos_buf)):
                    fs_b = FKFrameState(
                        t=t, pos=pos_buf[t], rot=rot_buf[t], bidx=model.bidx, nv=model.nv, _model=model, _S_w=sw_buf[t]
                    )
                    fs_s = FKFrameState(
                        t=t,
                        pos=pos_buf[t].copy(),
                        rot=rot_buf[t].copy(),
                        bidx=model.bidx,
                        nv=model.nv,
                        _model=model,
                        _S_w=sw_buf[t].copy(),
                    )
                    res_b = g_batch.frame_residuals(fs_b)
                    res_s = g_single.frame_residuals(fs_s)
                    self.assertEqual(len(res_b), len(res_s))
                    for (rb, Jb), (rs, Js) in zip(res_b, res_s):
                        np.testing.assert_allclose(rb, rs, atol=1e-11, rtol=1e-11)
                        np.testing.assert_allclose(Jb, Js, atol=1e-11, rtol=1e-11)

                    eb, gb, Hb = g_batch.frame_penalties(fs_b)
                    es, gs, Hs = g_single.frame_penalties(fs_s)
                    self.assertAlmostEqual(eb, es, places=10)
                    np.testing.assert_allclose(gb, gs, atol=1e-10, rtol=1e-10)
                    np.testing.assert_allclose(Hb, Hs, atol=1e-10, rtol=1e-10)

                    iq_b = g_batch.frame_inequalities(fs_b)
                    iq_s = g_single.frame_inequalities(fs_s)
                    self.assertEqual(len(iq_b), len(iq_s))
                    for (gvb, grb), (gvs, grs) in zip(iq_b, iq_s):
                        self.assertAlmostEqual(gvb, gvs, places=10)
                        np.testing.assert_allclose(grb, grs, atol=1e-10, rtol=1e-10)

    def test_3bone_crossing_ordering_and_forearm_roll_jacobians_fd(self) -> None:
        """Verify 3-bone SE(3)-invariant crossing ordering & forearm-roll Hopf-fibration Jacobians vs FD (< 1e-6)."""
        eps = 1e-6
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, with_puffy_sleeve=True, head_radius=0.17
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Source clip with LeftForeArm crossing strictly in front of RightForeArm in front of chest
        clip_cross = _make_pose_clip_from_joint_angles(
            frames=4,
            joint_rotvecs={
                "LeftShoulder": np.array([0.0, -0.25, 0.0]),
                "LeftArm": np.array([-0.10, -1.25, -0.45]),
                "LeftForeArm": np.array([0.0, -1.70, 0.0]),
                "RightShoulder": np.array([0.0, 0.30, 0.0]),
                "RightArm": np.array([0.10, 1.48, 0.45]),
                "RightForeArm": np.array([0.0, 1.50, 0.0]),
            },
        )
        # Target state with inverted crossing (Right in front of Left) so contralateral ordering activates strongly!
        clip_inv = _make_pose_clip_from_joint_angles(
            frames=4,
            joint_rotvecs={
                "LeftShoulder": np.array([0.0, -0.30, 0.0]),
                "LeftArm": np.array([-0.10, -1.48, -0.45]),
                "LeftForeArm": np.array([0.0, -1.50, 0.0]),
                "RightShoulder": np.array([0.0, 0.25, 0.0]),
                "RightArm": np.array([0.10, 1.25, 0.45]),
                "RightForeArm": np.array([0.0, 1.70, 0.0]),
            },
        )
        model = _build_anatomical_rig_model(names, parents, rest, rest_tails=rest_tails, config=WholeBodyIKConfig())
        warm_w, _ = retarget_smplh_to_rig(clip_cross, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        state0 = _project_world_to_state(model, warm_w, clamp_limits=False)
        pos0, rot0, sw0 = _compute_fk_batch(model, state0)

        warm_inv, _ = retarget_smplh_to_rig(clip_inv, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        state_inv0 = _project_world_to_state(model, warm_inv, clamp_limits=False)
        rng = np.random.default_rng(43)
        dq_pert = rng.uniform(-0.15, 0.15, size=(4, model.nv))
        state = _state_retract(model, state_inv0, dq_pert.ravel())
        pos, rot, sw = _compute_fk_batch(model, state)

        def _make_fstate(st, t_idx: int = 1) -> FKFrameState:
            p, r, s_w = _compute_fk_batch(model, st)
            return FKFrameState(t=t_idx, pos=p[t_idx], rot=r[t_idx], bidx=model.bidx, nv=model.nv, _model=model, _S_w=s_w[t_idx])

        fs1 = _make_fstate(state, 1)
        hips_q0 = model.active_joints[model.hips_active_idx].q_start

        # (a) Exact 3-bone _fast_ordering_jacobian bit-parity (ref_bi != bi_b)
        g_ord = GeometryGuidance(
            clip_cross, cm, rest, rest_tails=rest_tails,
            config=GeometryGuidanceConfig(
                enable_im=False, enable_collision=False, enable_ordering=True, enable_hard_alm=False, gamma_axial=1.0
            ),
        )
        g_ord.pre_outer_pass(pos, rot, outer_iter=0)
        bi_lfa = model.bidx["LeftForeArm"]
        bi_rfa = model.bidx["RightForeArm"]
        bi_sp2 = model.bidx["Spine2"]
        pt_a = fs1.pos[bi_lfa] + np.array([0.02, -0.01, 0.03])
        pt_b = fs1.pos[bi_rfa] + np.array([-0.01, 0.02, -0.02])
        h_test = np.array([0.37139068, -0.55708601, 0.74278135])
        g3_fast = g_ord._fast_ordering_jacobian(fs1, bi_lfa, pt_a, bi_rfa, pt_b, h_test, ref_bi=bi_sp2)
        g3_exact = (
            h_test @ (fs1.point_jacobian(bi_lfa, pt_a) - fs1.point_jacobian(bi_rfa, pt_b))
            + np.cross(h_test, pt_a - pt_b) @ fs1.omega_jacobian(bi_sp2)
        )
        np.testing.assert_allclose(g3_fast, g3_exact, atol=1e-13)
        self.assertLess(float(np.max(np.abs(g3_fast[hips_q0 : hips_q0 + 6]))), 1e-11)

        # (b) Full contralateral ordering penalty central FD + SE(3) root6 invariance
        # Filter ordering specs to contralateral crossing specs only (is_ax=False) to test 3-bone ordering directly!
        g_ord._ord_specs = [s for s in g_ord._ord_specs if not s[8]]
        g_ord._compile_collision_tables()
        e_o, g_o_ana, _ = g_ord.frame_penalties(fs1)
        state_o = state
        self.assertGreater(e_o, 1e-5, msg="Expected active contralateral crossing ordering penalty!")
        g_o_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((4, model.nv))
            dq[1, col] = eps
            ep = g_ord.frame_penalties(_make_fstate(_state_retract(model, state_o, dq.ravel()), 1))[0]
            em = g_ord.frame_penalties(_make_fstate(_state_retract(model, state_o, (-dq).ravel()), 1))[0]
            g_o_fd[col] = (ep - em) / (2.0 * eps)
        rel_o = float(np.max(np.abs(g_o_ana - g_o_fd))) / max(1.0, float(np.max(np.abs(g_o_fd))))
        self.assertLess(rel_o, 1e-6, msg=f"3-bone crossing ordering FD mismatch: rel={rel_o:.2e}")
        self.assertLess(float(np.max(np.abs(g_o_ana[hips_q0 : hips_q0 + 6]))), 1e-9)

        # (c) Forearm roll stabilization residual: batch-vs-scalar parity + central FD (< 1e-6) + SE(3) root6 invariance
        g_roll = GeometryGuidance(
            clip_cross, cm, rest, rest_tails=rest_tails,
            config=GeometryGuidanceConfig(
                enable_im=False, enable_collision=True, enable_ordering=False, enable_hard_alm=False, w_forearm_roll=4.0
            ),
        )
        # Anchor warm-start roll on unperturbed pose0, then evaluate perturbed state!
        g_roll.pre_outer_pass(pos0, rot0, outer_iter=0)
        for sp in g_roll._roll_specs:
            bi_a, bi_f = sp[0], sp[1]
            phi_b, gw_b = g_roll._forearm_roll_angle_batch(rot[:, bi_a], rot[:, bi_f], sp)
            for ti in range(len(rot)):
                phi_s, gw_s = g_roll._forearm_roll_angle(rot[ti, bi_a], rot[ti, bi_f], sp)
                self.assertAlmostEqual(float(phi_b[ti]), phi_s, places=12)
                np.testing.assert_allclose(gw_b[ti], gw_s, atol=1e-12)

        r_rl, J_rl = g_roll.frame_residuals(fs1)[0]
        self.assertEqual(len(r_rl), len(g_roll._roll_specs))
        self.assertGreater(float(np.linalg.norm(r_rl)), 1e-3, msg="Expected non-zero forearm roll residual!")
        g_rl_ana = J_rl.T @ r_rl
        g_rl_fd = np.zeros(model.nv)
        for col in range(model.nv):
            dq = np.zeros((4, model.nv))
            dq[1, col] = eps
            rp = g_roll.frame_residuals(_make_fstate(_state_retract(model, state, dq.ravel()), 1))[0][0]
            rm = g_roll.frame_residuals(_make_fstate(_state_retract(model, state, (-dq).ravel()), 1))[0][0]
            g_rl_fd[col] = (0.5 * float(np.dot(rp, rp)) - 0.5 * float(np.dot(rm, rm))) / (2.0 * eps)
        rel_rl = float(np.max(np.abs(g_rl_ana - g_rl_fd))) / max(1.0, float(np.max(np.abs(g_rl_fd))))
        self.assertLess(rel_rl, 1e-6, msg=f"Forearm roll Hopf-fibration FD mismatch: rel={rel_rl:.2e}")
        self.assertLess(float(np.max(np.abs(g_rl_ana[hips_q0 : hips_q0 + 6]))), 1e-9)


# ---------------------------------------------------------------------------
# 4. Zero-Config Auto-Fitter Laws + High-Density Synthetic Mesh Benchmark
# ---------------------------------------------------------------------------


class TestAutoFitterLaws(unittest.TestCase):
    """Verify bone-0 orphan immunity, flared skirt detection, multi-lobe hair, taper upgrade, fallback & dense fit."""

    def test_bone0_orphan_outlier_invariance(self) -> None:
        """Injecting 50 stray vertices 2 m away with `weights[:, 0] = 1.0` must not bloat Hips by > 5 mm."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(with_skirt=False)
        cm_clean = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Inject 50 orphan vertices 2.0 m away assigned to bone 0 (simulating export_canonical_npz.py:120)
        rng = np.random.default_rng(99)
        stray_v = rng.uniform(1.8, 2.5, size=(50, 3))
        stray_w = np.zeros((50, len(names)), dtype=np.float64)
        stray_w[:, 0] = 1.0
        # Attach degenerate/isolated faces to stray vertices
        v_base = len(verts)
        stray_f = np.array([[v_base + i, v_base + (i + 1) % 50, v_base + (i + 2) % 50] for i in range(48)], dtype=np.int32)
        verts_bad = np.concatenate([verts, stray_v], axis=0)
        faces_bad = np.concatenate([faces, stray_f], axis=0)
        weights_bad = np.concatenate([weights, stray_w], axis=0)

        cm_bad = fit_character_collision_model(
            names, parents, rest, verts=verts_bad, faces=faces_bad, weights=weights_bad, rest_tails=rest_tails
        )
        self.assertGreaterEqual(cm_bad.n_orphans_rejected, 50)
        p_clean = cm_clean.primitives[cm_clean.role_to_prim_indices["Hips"][0]]
        p_bad = cm_bad.primitives[cm_bad.role_to_prim_indices["Hips"][0]]
        self.assertEqual(p_clean.kind, p_bad.kind)
        diff_rad = float(np.max(np.abs(p_clean.radii - p_bad.radii)))
        diff_ctr = float(np.linalg.norm(p_clean.center_local - p_bad.center_local))
        self.assertLess(diff_rad, 0.005, msg=f"Hips radii bloated by {diff_rad*1000:.2f} mm!")
        self.assertLess(diff_ctr, 0.005, msg=f"Hips center shifted by {diff_ctr*1000:.2f} mm!")

    def test_flared_skirt_vs_pants_and_puffy_sleeve_detection(self) -> None:
        # Skirted mesh -> Flared Round-Cone on Hips
        names, parents, rest, tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=True, with_puffy_sleeve=True
        )
        cm_skirt = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=tails
        )
        hips_p = cm_skirt.primitives[cm_skirt.role_to_prim_indices["Hips"][0]]
        self.assertTrue(cm_skirt.skirt_detected)
        self.assertEqual(hips_p.kind, "round_cone", msg=f"Expected flared skirt Round-Cone, got {hips_p.kind}")
        self.assertGreater(hips_p.r2, 1.22 * hips_p.r1)
        # Puffy sleeve on ForeArm -> auto-upgraded to Round-Cone!
        lfa_p = cm_skirt.primitives[cm_skirt.role_to_prim_indices["LeftForeArm"][0]]
        self.assertEqual(lfa_p.kind, "round_cone", msg=f"Expected puffy sleeve Round-Cone, got {lfa_p.kind}")

        # Pants mesh + standard sleeve -> Ellipsoid on Hips + Capsule on ForeArm
        names2, parents2, rest2, tails2, verts2, faces2, weights2 = _build_chibi_rig_and_mesh(
            with_skirt=False, with_puffy_sleeve=False
        )
        cm_pants = fit_character_collision_model(
            names2, parents2, rest2, verts=verts2, faces=faces2, weights=weights2, rest_tails=tails2
        )
        hips_p2 = cm_pants.primitives[cm_pants.role_to_prim_indices["Hips"][0]]
        lfa_p2 = cm_pants.primitives[cm_pants.role_to_prim_indices["LeftForeArm"][0]]
        self.assertFalse(cm_pants.skirt_detected)
        self.assertEqual(hips_p2.kind, "ellipsoid")
        self.assertEqual(lfa_p2.kind, "capsule")

    def test_multilobe_twintail_hair_vs_bald_head(self) -> None:
        # Bald head -> 1 ellipsoid
        names_b, parents_b, rest_b, tails_b, verts_b, faces_b, weights_b = _build_chibi_rig_and_mesh(
            with_twintails=False, head_radius=0.16
        )
        cm_bald = fit_character_collision_model(
            names_b, parents_b, rest_b, verts=verts_b, faces=faces_b, weights=weights_b, rest_tails=tails_b
        )
        self.assertEqual(len(cm_bald.role_to_prim_indices["Head"]), 1)

        # Twin-tails head -> core skull stays tight + 2 separate hair capsule lobes!
        names_t, parents_t, rest_t, tails_t, verts_t, faces_t, weights_t = _build_chibi_rig_and_mesh(
            with_twintails=True, head_radius=0.16
        )
        cm_tt = fit_character_collision_model(
            names_t, parents_t, rest_t, verts=verts_t, faces=faces_t, weights=weights_t, rest_tails=tails_t
        )
        head_idxs = cm_tt.role_to_prim_indices["Head"]
        self.assertGreaterEqual(len(head_idxs), 3, msg=f"Expected core + 2 twin-tail lobes, got {len(head_idxs)}")
        core_skull = cm_tt.primitives[head_idxs[0]]
        self.assertEqual(core_skull.kind, "ellipsoid")
        # Core skull must stay tight around 0.16 m radius (not bloated to 0.30 m swallowing twin-tails!)
        self.assertLess(float(np.max(core_skull.radii)), 0.19)
        lobes = [cm_tt.primitives[i] for i in head_idxs[1:]]
        self.assertTrue(any(lb.kind == "capsule" for lb in lobes), msg="Expected elongated twin-tail capsule lobe")

    def test_meshless_skeleton_only_fallback(self) -> None:
        names, parents, rest = build_diverse_rig(scale=0.95, facing="+X", a_pose_deg=30.0, naming="vrm")
        cm = fit_character_collision_model(names, parents, rest)
        self.assertFalse(cm.has_mesh)
        self.assertGreaterEqual(len(cm.primitives), 15)
        self.assertGreaterEqual(len(cm.pairs), 20)
        rep = cm.report()
        self.assertIn("primitives", rep)

    def test_dense_stylized_chibi_mesh_fit_benchmark(self) -> None:
        """Auto-fit a 30k+ vertex stylized chibi mesh (flared skirt, twin-tails, cape, puffy sleeves) in < 150 ms."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=True,
            with_twintails=True,
            with_puffy_sleeve=True,
            with_cape=True,
            head_radius=0.18,
            mesh_subdiv=3,
        )
        self.assertGreater(len(verts), 25000, msg=f"Expected high-density mesh (>25k verts), got {len(verts)}")

        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        rep = cm.report()
        print(
            f"\n[AUTO-FIT synthetic stylized chibi ({len(verts)} verts, {len(faces)} faces)]\n"
            f"  fit_time_ms   : {rep['fit_time_ms']:.2f} ms\n"
            f"  height_m      : {rep['height_m']} m\n"
            f"  primitives    : {rep['num_primitives']} ({rep['by_kind']})\n"
            f"  pairs         : {rep['num_pairs']}\n"
            f"  skirt_detected: {rep['skirt_detected']}\n"
            f"  head_lobes    : {rep['head_lobes']}, spine2_lobes: {rep['spine2_lobes']}"
        )

        self.assertLess(cm.fit_time_ms, 150.0, msg=f"Auto-fitter exceeded 150 ms budget: {cm.fit_time_ms:.1f} ms")
        self.assertTrue(cm.skirt_detected, msg="Expected flared skirt to be auto-detected!")
        self.assertGreaterEqual(rep["head_lobes"], 2, msg="Expected twin-tail hair lobes to be captured!")
        self.assertGreaterEqual(rep["spine2_lobes"], 2, msg="Expected rear cape/shawl lobe on Spine2!")
        # Verify thin hand palm thickness (< 3.5 cm)
        lh_p = cm.primitives[cm.role_to_prim_indices["LeftHand"][0]]
        self.assertEqual(lh_p.kind, "ellipsoid")
        self.assertLess(float(np.min(lh_p.radii)), 0.035)
        # Verify bind-pose calmness: every pair has tilde_phi(rest) >= +0.0019 m
        for cp in cm.pairs:
            pa, pb = cm.primitives[cp.idx_a], cm.primitives[cp.idx_b]
            hits = eval_primitive_pair_sdf(
                pa, rest[pa.bone_idx, :3, 3], rest[pa.bone_idx, :3, :3],
                pb, rest[pb.bone_idx, :3, 3], rest[pb.bone_idx, :3, :3],
            )
            tilde_phi = min(h[0] for h in hits) - cp.phi_floor
            self.assertGreaterEqual(tilde_phi, 0.0019)

    def test_shoulder_overlapping_loose_collar_lobe_softening(self) -> None:
        """Wide shoulder-draping Spine2 collar/shawl lobes must soften to <= 0.30 & stay off hard ALM while core stays 1.0."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, with_cape=False, head_radius=0.16
        )
        b_map = {n: i for i, n in enumerate(names)}
        i_sp2 = b_map["Spine2"]
        p_sp2 = rest[i_sp2, :3, 3]
        p_la = rest[b_map["LeftArm"], :3, 3]
        p_ra = rest[b_map["RightArm"], :3, 3]
        sh_vec = p_la - p_ra
        sh_half = 0.5 * float(np.linalg.norm(sh_vec))
        left_dir = sh_vec / max(2.0 * sh_half, 1e-6)

        # Attach two wide loose collar/capelet cloth flaps on secondary bones parented to Spine2
        # extending laterally PAST both shoulders!
        names = list(names)
        parents = list(parents)
        rest_list = [rest]
        tails_list = [rest_tails]
        collar_bidxs: list[int] = []
        for sgn, cname in ((+1.0, "Collar_Drape_L"), (-1.0, "Collar_Drape_R")):
            c_flap = p_sp2 + sgn * (sh_half * 1.25) * left_dir + np.array([0.0, 0.015, 0.02])
            m = rest[i_sp2].copy()
            m[:3, 3] = c_flap
            collar_bidxs.append(len(names))
            names.append(cname)
            parents.append(i_sp2)
            rest_list.append(m[None])
            tails_list.append((c_flap + np.array([0.0, 0.0, -0.05]))[None])
        rest_c = np.concatenate(rest_list, axis=0)
        rest_tails_c = np.concatenate(tails_list, axis=0)
        n_bones_c = len(names)

        # Pad original weights to include the 2 new secondary cloth bones
        w_pad = np.zeros((len(verts), n_bones_c), dtype=np.float64)
        w_pad[:, : weights.shape[1]] = weights

        extra_v, extra_f, extra_w = [], [], []
        v_off = len(verts)
        for (sgn, c_bi) in ((+1.0, collar_bidxs[0]), (-1.0, collar_bidxs[1])):
            c_flap = p_sp2 + sgn * (sh_half * 1.25) * left_dir + np.array([0.0, 0.015, 0.02])
            vf, ff = _make_sphere_mesh(c_flap, np.array([0.075, 0.055, 0.070]), n_lat=12, n_lon=18)
            wf = np.zeros((len(vf), n_bones_c), dtype=np.float64)
            wf[:, c_bi] = 1.0
            extra_v.append(vf)
            extra_f.append(ff + v_off)
            extra_w.append(wf)
            v_off += len(vf)

        verts_c = np.concatenate([verts, *extra_v], axis=0)
        faces_c = np.concatenate([faces, *extra_f], axis=0)
        weights_c = np.concatenate([w_pad, *extra_w], axis=0)

        cm = fit_character_collision_model(
            names, parents, rest_c, verts=verts_c, faces=faces_c, weights=weights_c, rest_tails=rest_tails_c
        )
        sp2_idxs = cm.role_to_prim_indices["Spine2"]
        self.assertGreaterEqual(len(sp2_idxs), 3, msg=f"Expected Spine2 core + 2 collar flaps, got {len(sp2_idxs)}")
        core_prim = cm.primitives[sp2_idxs[0]]
        self.assertAlmostEqual(core_prim.weight, 1.0, places=6, msg="Spine2_core must stay rigid weight=1.0")

        soft_lobes = [cm.primitives[i] for i in sp2_idxs[1:]]
        for lb in soft_lobes:
            self.assertLessEqual(
                lb.weight, 0.30,
                msg=f"Shoulder-overlapping loose collar lobe {lb.label} was not softened: weight={lb.weight}",
            )

        # Pairs touching softened collar lobes must stay compliant (weight <= 0.30) and OFF hard-core ALM,
        # while ForeArm-vs-Spine2_core remains rigid weight=1.0 and ON hard-core ALM!
        soft_idx_set = set(sp2_idxs[1:])
        core_idx = sp2_idxs[0]
        found_soft_pair = False
        found_core_hard_pair = False
        for cp in cm.pairs:
            pname = f"{cp.role_a}_vs_{cp.role_b}"
            if cp.idx_a in soft_idx_set or cp.idx_b in soft_idx_set:
                found_soft_pair = True
                self.assertLessEqual(cp.weight, 0.30, msg=f"Soft collar pair {pname} got rigid weight {cp.weight}")
                self.assertFalse(cp.is_hard_core, msg=f"Soft collar pair {pname} must not be in hard-core ALM!")
            if (cp.idx_a == core_idx or cp.idx_b == core_idx) and (
                "LeftForeArm" in (cp.role_a, cp.role_b) or "RightForeArm" in (cp.role_a, cp.role_b)
            ):
                found_core_hard_pair = True
                self.assertAlmostEqual(cp.weight, 1.0, places=6)
                self.assertTrue(cp.is_hard_core, msg=f"Spine2_core pair {pname} must remain hard-core ALM!")
        self.assertTrue(found_soft_pair, msg="Expected at least one collision pair with softened Spine2 collar lobes")
        self.assertTrue(found_core_hard_pair, msg="Expected hard-core ForeArm-vs-Spine2_core pair")


# ---------------------------------------------------------------------------
# 5. Integration Laws with `solve_wholebody_ik` & 200-Frame Synthetic Benchmark
# ---------------------------------------------------------------------------


class TestGeometryGuidanceIntegration(unittest.TestCase):
    """Verify zero rest-pose energy, clap preservation, deep skull-stab expulsion, reach projection & global offsets."""

    def test_zero_rest_pose_energy_on_nonuniform_chibi(self) -> None:
        """1.8 m SMPL-H T-pose -> 1.0 m giant-headed chibi T-pose must produce exact ~0 Interaction Mesh energy."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, head_radius=0.18
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        clip_tpose = _make_pose_clip_from_joint_angles(frames=3, joint_rotvecs={})
        guidance = GeometryGuidance(
            clip_tpose, cm, rest, rest_tails=rest_tails,
            config=GeometryGuidanceConfig(enable_im=True, enable_collision=False, enable_ordering=False, enable_reach_projection=False),
        )
        # Calibrated T-pose of target chibi (what direct FK outputs for zero poses)
        warm_w, _ = retarget_smplh_to_rig(clip_tpose, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        cfg_ik = WholeBodyIKConfig()
        model = _build_anatomical_rig_model(names, parents, rest, rest_tails=rest_tails, config=cfg_ik)
        st = _project_world_to_state(model, warm_w, clamp_limits=False)
        pos, rot, S_w = _compute_fk_batch(model, st)
        guidance.pre_outer_pass(pos, rot, outer_iter=0)
        fs = FKFrameState(t=1, pos=pos[1], rot=rot[1], bidx=model.bidx, nv=model.nv, _model=model, _S_w=S_w[1])
        r_im, _ = guidance.frame_residuals(fs)[0]
        e_im = 0.5 * float(np.dot(r_im, r_im))
        self.assertLess(e_im, 1e-6, msg=f"Non-uniform chibi T-pose energy not zero: E_IM={e_im:.3e}")

    def test_clap_preservation_with_intent_adaptive_margin(self) -> None:
        """When source palms meet in front of chest (clap), target palms meet cleanly (< 1.5 cm gap)."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, head_radius=0.15
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Exact front-of-chest clap where SMPL-H LeftHand* and RightHand* touch cleanly (~0 cm gap)!
        clip_clap = _make_pose_clip_from_joint_angles(
            frames=8,
            joint_rotvecs={
                "LeftArm": np.array([0.0, -1.18, -0.35]),
                "LeftForeArm": np.array([0.0, -1.36, 0.0]),
                "RightArm": np.array([0.0, 1.18, 0.35]),
                "RightForeArm": np.array([0.0, 1.36, 0.0]),
            },
        )
        guidance = GeometryGuidance(clip_clap, cm, rest, rest_tails=rest_tails)
        # Check the LeftHand-RightHand pair index and verify its intent-adaptive margin shrank near m_con!
        lh_rh_idx = None
        for idx, cp in enumerate(cm.pairs):
            if {cp.role_a, cp.role_b} == {"LeftHand", "RightHand"}:
                lh_rh_idx = idx
                break
        self.assertIsNotNone(lh_rh_idx)
        assert lh_rh_idx is not None
        src_gap = float(guidance._pair_src_gap[4, lh_rh_idx])
        m_used = float(guidance._pair_margin[4, lh_rh_idx])
        # Verify our source pose really is a close clap (g_s < 0.04 m) and margin dropped below m_free!
        self.assertLess(src_gap, 0.04, msg=f"Synthetic clap source gap too wide: {src_gap:.4f} m")
        self.assertLess(m_used, 0.010 * cm.height, msg=f"Intent-adaptive margin failed to shrink on clap: {m_used:.4f} m")

        world_s3, _ = solve_wholebody_ik(
            clip_clap, names, parents, rest,
            rest_tails=rest_tails,
            geometry_hook=guidance,
            config=WholeBodyIKConfig(enable_contacts=False, max_outer=4, max_inner=4),
        )
        # Measure actual target LeftHand vs RightHand surface distance at middle frame
        cp = cm.pairs[lh_rh_idx]
        pa, pb = cm.primitives[cp.idx_a], cm.primitives[cp.idx_b]
        hits = eval_primitive_pair_sdf(
            pa, world_s3[4, pa.bone_idx, :3, 3], world_s3[4, pa.bone_idx, :3, :3],
            pb, world_s3[4, pb.bone_idx, :3, 3], world_s3[4, pb.bone_idx, :3, :3],
        )
        surf_gap = min(h[0] for h in hits) - cp.phi_floor
        self.assertLess(surf_gap, 0.015, msg=f"Clap over-repelled! Target palm surface gap = {surf_gap*100:.2f} cm")
        self.assertGreaterEqual(surf_gap, -0.004, msg=f"Clap palms interpenetrated deeply: {surf_gap*100:.2f} cm")

    def test_chibi_head_stab_expulsion_front_hemisphere_and_low_head_recoil(self) -> None:
        """On a giant-headed chibi where Stage-0 FK stabs deep into the skull, Stage-3 expels hand out FRONT <= 2 mm."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, head_radius=0.19
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Source pose: right hand cleanly 3.6 cm outside face in FRONT (+13.3 cm) on 1.8 m human,
        # yet Stage-0 FK stabs ~87 mm DEEP straight into the 0.19 m chibi skull!
        clip_face = _make_pose_clip_from_joint_angles(
            frames=8,
            joint_rotvecs={
                "RightArm": np.array([-0.8, 1.0, -0.8]),
                "RightForeArm": np.array([0.0, 1.5, 0.0]),
            },
        )
        world_s0, _ = retarget_smplh_to_rig(clip_face, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        # Confirm Stage-0 FK actually penetrates the chibi head deeply!
        bi_head = cm.bidx["Head"]
        bi_rh = cm.bidx["RightHand"]
        p_head_core = cm.primitives[cm.role_to_prim_indices["Head"][0]]
        p_rh = cm.primitives[cm.role_to_prim_indices["RightHand"][0]]
        s0_hits = eval_primitive_pair_sdf(
            p_rh, world_s0[4, bi_rh, :3, 3], world_s0[4, bi_rh, :3, :3],
            p_head_core, world_s0[4, bi_head, :3, 3], world_s0[4, bi_head, :3, :3],
        )
        s0_pen_mm = max(0.0, -min(h[0] for h in s0_hits)) * 1000.0
        self.assertGreater(s0_pen_mm, 15.0, msg=f"Expected deep Stage-0 chibi skull stab, got {s0_pen_mm:.1f} mm")

        guidance = GeometryGuidance(clip_face, cm, rest, rest_tails=rest_tails)
        world_s3, payload_s3 = solve_wholebody_ik(
            clip_face, names, parents, rest,
            rest_tails=rest_tails,
            geometry_hook=guidance,
            config=WholeBodyIKConfig(enable_contacts=False, max_outer=4, max_inner=4),
        )

        # 1. Residual hand-in-skull penetration <= 2 mm!
        s3_hits = eval_primitive_pair_sdf(
            p_rh, world_s3[4, bi_rh, :3, 3], world_s3[4, bi_rh, :3, :3],
            p_head_core, world_s3[4, bi_head, :3, 3], world_s3[4, bi_head, :3, :3],
        )
        s3_pen_mm = max(0.0, -min(h[0] for h in s3_hits)) * 1000.0
        self.assertLessEqual(s3_pen_mm, 2.0, msg=f"Hand still penetrates chibi skull: {s3_pen_mm:.2f} mm (Stage-0 was {s0_pen_mm:.1f} mm)")

        # 2. Zero wrong-side tunneling: hand MUST remain in FRONT hemisphere of Head (`dot(p_hand - c_head, head_fwd) > 0`)!
        c_head_w = world_s3[4, bi_head, :3, 3] + world_s3[4, bi_head, :3, :3] @ cm.head_center_local
        c_rh_w = world_s3[4, bi_rh, :3, 3] + world_s3[4, bi_rh, :3, :3] @ cm.right_hand_center_local
        head_fwd_loc = rest[bi_head, :3, :3].T @ cm.fwd
        head_fwd_w = world_s3[4, bi_head, :3, :3] @ head_fwd_loc
        front_proj = float(np.dot(c_rh_w - c_head_w, head_fwd_w))
        self.assertGreater(front_proj, 0.02, msg=f"Wrong-side skull tunneling! front_proj={front_proj:.4f} m")

        # 3. Minimal head recoil (head orientation error stays small!)
        head_recoil_deg = float(payload_s3["report"]["mean_head_orient_err_deg"])
        self.assertLess(head_recoil_deg, 12.0, msg=f"Excessive head recoil: {head_recoil_deg:.2f} deg")

    def test_saig_reachability_projection_on_unreachable_chibi_crown(self) -> None:
        """Unreachable top-of-crown target on a short-armed giant-headed chibi projects onto reachable head surface."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, head_radius=0.20
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        # Source pose: left arm raised straight up touching crown of head
        clip_crown = _make_pose_clip_from_joint_angles(
            frames=4,
            joint_rotvecs={
                "LeftArm": np.array([0.0, 0.0, 1.35]),
                "LeftForeArm": np.array([0.0, 0.0, 1.35]),
            },
        )
        g_no_proj = GeometryGuidance(
            clip_crown, cm, rest, config=GeometryGuidanceConfig(enable_reach_projection=False)
        )
        g_proj = GeometryGuidance(
            clip_crown, cm, rest, config=GeometryGuidanceConfig(enable_reach_projection=True)
        )
        warm_w, _ = retarget_smplh_to_rig(clip_crown, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        pos_w = warm_w[:, :, :3, 3]
        rot_w = warm_w[:, :, :3, :3]
        g_no_proj.pre_outer_pass(pos_w, rot_w, outer_iter=0)
        g_proj.pre_outer_pass(pos_w, rot_w, outer_iter=0)
        # Verify reachability projection actually altered the unreachable target Laplacian cleanly
        diff = float(np.linalg.norm(g_proj._win_L_star[2] - g_no_proj._win_L_star[2]))
        self.assertGreater(diff, 1e-3, msg="SAIG reachability projection did not adapt unreachable crown target!")

    def test_windowed_mode_automatic_global_offset_alignment(self) -> None:
        """GeometryGuidance aligns local `state.t` cleanly across overlapping windows (`windows_used >= 2`)."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(with_skirt=False)
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        clip = make_synthetic_flowhmr_clip(frames=90, fps=30.0)
        guidance = GeometryGuidance(clip, cm, rest)
        cfg = WholeBodyIKConfig(window_trigger=50, window_size=60, window_overlap=15, max_outer=2, max_inner=3)
        world, payload = solve_wholebody_ik(
            clip, names, parents, rest, rest_tails=rest_tails, geometry_hook=guidance, config=cfg
        )
        self.assertEqual(world.shape, (90, len(names), 4, 4))
        self.assertGreaterEqual(payload["report"]["windows_used"], 2)
        self.assertGreater(guidance._win_offset, 0, msg="Window offset never advanced on second window!")
        self.assertTrue(np.isfinite(world).all())
        np.testing.assert_allclose(np.linalg.det(world[:, :, :3, :3]), 1.0, atol=1e-7)
        sm = check_smoothness(world, names)
        self.assertLess(sm["max_limb_jump_deg"], 28.0, msg=f"Window seam pop detected: {sm}")

    def test_explicit_frame_offset_and_global_state_t_batch_and_single(self) -> None:
        """Upgraded GeometryHook protocol (`frame_offset=f0` + global `state.t = f0 + local_t`) matches full clip."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=True, head_radius=0.18
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )
        T_full = 60
        f0 = 25
        T_win = 20
        t_ax = np.linspace(0.0, 1.0, T_full)
        # Smooth time-varying clip with head-near and skirt-near crossings across [25..44]
        poses = np.zeros((T_full, 52, 3), dtype=np.float64)
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 0] = -0.75 * np.sin(np.pi * t_ax)
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 1] = 1.05 * np.sin(np.pi * t_ax)
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 2] = -0.75 * np.sin(np.pi * t_ax)
        poses[:, SMPLH_ROLE_TO_IDX["RightForeArm"], 1] = 1.45 * np.sin(np.pi * t_ax)
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"], 1] = -1.10 * np.cos(0.5 * np.pi * t_ax)
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"], 2] = -0.60 * np.ones(T_full)
        poses[:, SMPLH_ROLE_TO_IDX["LeftForeArm"], 1] = -1.30 * np.cos(0.5 * np.pi * t_ax)
        trans = np.zeros((T_full, 3), dtype=np.float64)
        trans[:, 1] = 0.92
        clip = {
            "poses": poses.astype(np.float32),
            "trans": trans.astype(np.float32),
            "local_joints_positions": np.repeat(canonical_smplh_rest_joints()[None], T_full, axis=0).astype(np.float32),
            "foot_contacts": np.ones((T_full, 4), dtype=np.float32),
            "mocap_framerate": np.float32(30.0),
        }

        warm_w, _ = retarget_smplh_to_rig(clip, names, parents, rest, smooth_window=0, rest_tails=rest_tails)
        model = _build_anatomical_rig_model(names, parents, rest, rest_tails=rest_tails, config=WholeBodyIKConfig())
        st_full = _project_world_to_state(model, warm_w, clamp_limits=False)
        pos_full, rot_full, sw_full = _compute_fk_batch(model, st_full)

        # Reference: full-clip guidance (frame_offset=0, state.t = 0..T_full-1)
        g_ref = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails)
        g_ref.pre_outer_pass(pos_full, rot_full, outer_iter=0, frame_offset=0)
        self.assertEqual(g_ref._window_offset, 0)
        ref_res, ref_pen, ref_iq = [], [], []
        for tg in range(T_full):
            fs = FKFrameState(t=tg, pos=pos_full[tg], rot=rot_full[tg], bidx=model.bidx, nv=model.nv, _model=model, _S_w=sw_full[tg])
            ref_res.append(g_ref.frame_residuals(fs))
            ref_pen.append(g_ref.frame_penalties(fs))
            ref_iq.append(g_ref.frame_inequalities(fs))

        # Windowed slice [f0 : f0 + T_win] with explicit frame_offset=f0 & global state.t = f0 + local_t
        pos_win = pos_full[f0 : f0 + T_win].copy()
        rot_win = rot_full[f0 : f0 + T_win].copy()
        sw_win = sw_full[f0 : f0 + T_win].copy()

        g_win_batch = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails)
        g_win_single = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails)
        g_win_batch.pre_outer_pass(pos_win, rot_win, outer_iter=0, frame_offset=f0)
        g_win_single.pre_outer_pass(pos_win, rot_win, outer_iter=0, frame_offset=f0)
        self.assertEqual(g_win_batch._window_offset, f0)
        self.assertEqual(g_win_single._window_offset, f0)

        for local_t in range(T_win):
            tg = f0 + local_t
            fs_b = FKFrameState(
                t=tg, pos=pos_win[local_t], rot=rot_win[local_t], bidx=model.bidx, nv=model.nv, _model=model, _S_w=sw_win[local_t]
            )
            fs_s = FKFrameState(
                t=tg,
                pos=pos_win[local_t].copy(),
                rot=rot_win[local_t].copy(),
                bidx=model.bidx,
                nv=model.nv,
                _model=model,
                _S_w=sw_win[local_t].copy(),
            )
            # Both batched and single-frame windowed calls with global `t = f0 + local_t` must match full-clip ref[tg]!
            for fs_cur, g_cur in ((fs_b, g_win_batch), (fs_s, g_win_single)):
                r_cur, J_cur = g_cur.frame_residuals(fs_cur)[0]
                r_ref, J_ref = ref_res[tg][0]
                np.testing.assert_allclose(r_cur, r_ref, atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose(J_cur, J_ref, atol=1e-10, rtol=1e-10)

                e_cur, gr_cur, H_cur = g_cur.frame_penalties(fs_cur)
                e_ref, gr_ref, H_ref = ref_pen[tg]
                self.assertAlmostEqual(e_cur, e_ref, places=9)
                np.testing.assert_allclose(gr_cur, gr_ref, atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(H_cur, H_ref, atol=1e-9, rtol=1e-9)

                iq_cur = g_cur.frame_inequalities(fs_cur)
                self.assertEqual(len(iq_cur), len(ref_iq[tg]))
                for (gvc, grc), (gvr, grr) in zip(iq_cur, ref_iq[tg]):
                    self.assertAlmostEqual(gvc, gvr, places=9)
                    np.testing.assert_allclose(grc, grr, atol=1e-9, rtol=1e-9)

        # Also verify backward-compat standalone caller: frame_offset=0 with local_t == 0..T_win-1
        g_compat = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails)
        g_compat.pre_outer_pass(pos_full[:T_win].copy(), rot_full[:T_win].copy(), outer_iter=0, frame_offset=0)
        fs_c = FKFrameState(
            t=5, pos=pos_full[5].copy(), rot=rot_full[5].copy(), bidx=model.bidx, nv=model.nv, _model=model, _S_w=sw_full[5].copy()
        )
        np.testing.assert_allclose(g_compat.frame_residuals(fs_c)[0][0], ref_res[5][0][0], atol=1e-10)

    def test_arm_over_arm_crossing_ordering_and_cross_arm_hand_alm(self) -> None:
        """Tight arm-over-arm crossing preserves crossing side with zero 180-deg flip-flop, <40 mm step & <10 mm pen."""
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=False, with_puffy_sleeve=True, head_radius=0.16
        )
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )

        # Verify LeftForeArm_vs_RightHand and LeftHand_vs_RightForeArm are active hard-core ALM pairs!
        cross_hand_pairs = [
            cp for cp in cm.pairs
            if {cp.role_a, cp.role_b} in ({"LeftForeArm", "RightHand"}, {"LeftHand", "RightForeArm"})
        ]
        self.assertEqual(len(cross_hand_pairs), 2, msg="Expected both cross-arm ForeArm-vs-Hand collision pairs")
        for cp in cross_hand_pairs:
            self.assertTrue(cp.is_hard_core, msg=f"Cross-arm pair {cp.role_a}_vs_{cp.role_b} must be hard-core ALM!")

        # 24-frame crossing clip: LeftForeArm crosses tightly IN FRONT (+Z) of RightForeArm across the chest
        # (source segment gap dips down to 12 mm at t=6 so thick puffy sleeves overlap deeply in Stage 2!)
        T = 24
        u = np.linspace(0.0, 1.0, T)
        osc = np.sin(2.0 * np.pi * u)
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        poses[:, SMPLH_ROLE_TO_IDX["LeftShoulder"], 1] = -0.25
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"], 0] = -0.10 + 0.08 * osc
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"], 1] = -1.25
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"], 2] = -0.45 + 0.06 * osc
        poses[:, SMPLH_ROLE_TO_IDX["LeftForeArm"], 1] = -1.70

        poses[:, SMPLH_ROLE_TO_IDX["RightShoulder"], 1] = 0.30
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 0] = 0.10 - 0.08 * osc
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 1] = 1.48
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"], 2] = 0.45 - 0.06 * osc
        poses[:, SMPLH_ROLE_TO_IDX["RightForeArm"], 1] = 1.50

        trans = np.zeros((T, 3), dtype=np.float64)
        trans[:, 1] = 0.92
        clip = {
            "poses": poses.astype(np.float32),
            "trans": trans.astype(np.float32),
            "local_joints_positions": np.repeat(canonical_smplh_rest_joints()[None], T, axis=0).astype(np.float32),
            "foot_contacts": np.ones((T, 4), dtype=np.float32),
            "mocap_framerate": np.float32(30.0),
        }

        # Confirm Stage-2 (no geometry guidance) actually has substantial arm/hand crossing penetration!
        world_s2, _ = solve_wholebody_ik(
            clip, names, parents, rest, rest_tails=rest_tails,
            config=WholeBodyIKConfig(enable_contacts=False, max_outer=3, max_inner=4),
        )
        guidance = GeometryGuidance(clip, cm, rest, rest_tails=rest_tails)
        world_s3, _ = solve_wholebody_ik(
            clip, names, parents, rest, rest_tails=rest_tails,
            geometry_hook=guidance,
            config=WholeBodyIKConfig(enable_contacts=False, max_outer=4, max_inner=4),
        )

        def _max_pair_pen_mm(world_arr: np.ndarray, ra: str, rb: str) -> float:
            best_pen = 0.0
            for cp in cm.pairs:
                if {cp.role_a, cp.role_b} == {ra, rb}:
                    pa, pb = cm.primitives[cp.idx_a], cm.primitives[cp.idx_b]
                    for ti in range(len(world_arr)):
                        hits = eval_primitive_pair_sdf(
                            pa, world_arr[ti, pa.bone_idx, :3, 3], world_arr[ti, pa.bone_idx, :3, :3],
                            pb, world_arr[ti, pb.bone_idx, :3, 3], world_arr[ti, pb.bone_idx, :3, :3],
                        )
                        pen = max(0.0, -(min(h[0] for h in hits) - cp.phi_floor)) * 1000.0
                        best_pen = max(best_pen, pen)
            return best_pen

        s2_cross_pen = max(
            _max_pair_pen_mm(world_s2, "LeftForeArm", "RightForeArm"),
            _max_pair_pen_mm(world_s2, "LeftForeArm", "RightHand"),
            _max_pair_pen_mm(world_s2, "LeftHand", "RightForeArm"),
        )
        self.assertGreater(s2_cross_pen, 10.0, msg=f"Expected deep Stage-2 arm-crossing overlap, got {s2_cross_pen:.1f} mm")

        # 1. Cross-arm forearm & hand penetrations must be < 10 mm in Stage 3!
        s3_ff_pen = _max_pair_pen_mm(world_s3, "LeftForeArm", "RightForeArm")
        s3_fr_pen = _max_pair_pen_mm(world_s3, "LeftForeArm", "RightHand")
        s3_lf_pen = _max_pair_pen_mm(world_s3, "LeftHand", "RightForeArm")
        self.assertLess(s3_ff_pen, 10.0, msg=f"LeftForeArm_vs_RightForeArm pen too high: {s3_ff_pen:.2f} mm")
        self.assertLess(s3_fr_pen, 10.0, msg=f"LeftForeArm_vs_RightHand pen too high: {s3_fr_pen:.2f} mm")
        self.assertLess(s3_lf_pen, 10.0, msg=f"LeftHand_vs_RightForeArm pen too high: {s3_lf_pen:.2f} mm")

        # 2. Zero 180-deg crossing-side flip-flop: LeftForeArm midpoint stays consistently in FRONT of RightForeArm!
        bi_lfa = cm.bidx["LeftForeArm"]
        bi_rfa = cm.bidx["RightForeArm"]
        bi_sp2 = cm.bidx["Spine2"]
        p_lfa_prim = cm.primitives[cm.role_to_prim_indices["LeftForeArm"][0]]
        p_rfa_prim = cm.primitives[cm.role_to_prim_indices["RightForeArm"][0]]
        sp2_fwd_loc = rest[bi_sp2, :3, :3].T @ cm.fwd
        fwd_seps = []
        for ti in range(T):
            c_l = world_s3[ti, bi_lfa, :3, 3] + world_s3[ti, bi_lfa, :3, :3] @ p_lfa_prim.bs_center_local
            c_r = world_s3[ti, bi_rfa, :3, 3] + world_s3[ti, bi_rfa, :3, :3] @ p_rfa_prim.bs_center_local
            fwd_w = world_s3[ti, bi_sp2, :3, :3] @ sp2_fwd_loc
            fwd_seps.append(float(np.dot(c_l - c_r, fwd_w)))
        self.assertTrue(
            all(s > 0.0 for s in fwd_seps),
            msg=f"Arm-crossing side flipped across frames! fwd_seps_mm={[round(s*1000, 1) for s in fwd_seps]}",
        )

        # 3. Zero 1-frame crossing flip-flop teleports: max 1-frame hand step < 40 mm!
        for h_role in ("LeftHand", "RightHand"):
            bi_h = cm.bidx[h_role]
            steps_mm = np.linalg.norm(np.diff(world_s3[:, bi_h, :3, 3], axis=0), axis=1) * 1000.0
            self.assertLess(
                float(np.max(steps_mm)), 40.0,
                msg=f"{h_role} 1-frame teleport during arm crossing: max={float(np.max(steps_mm)):.1f} mm",
            )


class TestSynthetic200fBenchmarkStage0VsStage2VsStage3(unittest.TestCase):
    """Self-contained 200-frame Stage-0 -> Stage-2 -> Stage-3 penetration & wall-time benchmark on a stylized chibi."""

    @staticmethod
    def _make_200f_choreography(frames: int = 200, fps: float = 30.0) -> dict[str, np.ndarray]:
        """Synthetic 200f motion mixing skull-crossing gestures, skirt-crossing swings, claps & walking steps."""
        t = np.linspace(0.0, float(frames - 1) / fps, frames)
        poses = np.zeros((frames, 52, 3), dtype=np.float64)

        def _window_env(i0: int, i1: int) -> np.ndarray:
            idx = np.arange(frames, dtype=np.float64)
            u = np.clip((idx - i0) / max(i1 - i0, 1), 0.0, 1.0)
            return np.sin(np.pi * u) ** 2

        # Phase 1 (frames 5..70): Right hand crosses face/head (deep chibi skull stab on FK/Stage-2!)
        w1 = _window_env(5, 70)
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"]] += w1[:, None] * np.array([-0.80, 1.00, -0.80])
        poses[:, SMPLH_ROLE_TO_IDX["RightForeArm"]] += w1[:, None] * np.array([0.0, 1.50, 0.0])

        # Phase 2 (frames 65..125): Front-of-chest clap & torso twist
        w2 = _window_env(65, 125)
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"]] += w2[:, None] * np.array([0.0, -1.16, -0.35])
        poses[:, SMPLH_ROLE_TO_IDX["LeftForeArm"]] += w2[:, None] * np.array([0.0, -1.34, 0.0])
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"]] += w2[:, None] * np.array([0.0, 1.16, 0.35])
        poses[:, SMPLH_ROLE_TO_IDX["RightForeArm"]] += w2[:, None] * np.array([0.0, 1.34, 0.0])
        poses[:, SMPLH_ROLE_TO_IDX["Spine2"], 1] += 0.18 * np.sin(2.0 * np.pi * t * 0.5)

        # Phase 3 (frames 115..195): Left arm sweeps into giant head + arms cross flared skirt
        w3 = _window_env(115, 195)
        poses[:, SMPLH_ROLE_TO_IDX["LeftArm"]] += w3[:, None] * np.array([-0.75, -1.00, 0.80])
        poses[:, SMPLH_ROLE_TO_IDX["LeftForeArm"]] += w3[:, None] * np.array([0.0, -1.48, 0.0])
        poses[:, SMPLH_ROLE_TO_IDX["RightArm"]] += w3[:, None] * np.array([0.15, 0.25, 1.32])
        poses[:, SMPLH_ROLE_TO_IDX["RightForeArm"]] += w3[:, None] * np.array([0.0, 0.45, 0.0])

        # Gentle alternating step cycle with clean stance contacts
        phase = 2.0 * np.pi * 0.75 * t
        s_leg = np.sin(phase)
        poses[:, SMPLH_ROLE_TO_IDX["LeftUpLeg"], 0] = -0.22 * s_leg
        poses[:, SMPLH_ROLE_TO_IDX["RightUpLeg"], 0] = 0.22 * s_leg
        poses[:, SMPLH_ROLE_TO_IDX["LeftLeg"], 0] = 0.28 * np.maximum(0.0, s_leg)
        poses[:, SMPLH_ROLE_TO_IDX["RightLeg"], 0] = 0.28 * np.maximum(0.0, -s_leg)

        trans = np.zeros((frames, 3), dtype=np.float64)
        trans[:, 0] = 0.06 * np.sin(phase)
        trans[:, 1] = 0.92 + 0.015 * np.abs(np.cos(phase))
        trans[:, 2] = 0.25 * t

        fc = np.zeros((frames, 4), dtype=np.float32)
        fc[:, 0] = (s_leg <= 0.15).astype(np.float32)
        fc[:, 1] = (s_leg <= 0.15).astype(np.float32)
        fc[:, 2] = (s_leg >= -0.15).astype(np.float32)
        fc[:, 3] = (s_leg >= -0.15).astype(np.float32)

        return {
            "poses": poses.astype(np.float32),
            "trans": trans.astype(np.float32),
            "local_joints_positions": np.repeat(canonical_smplh_rest_joints()[None], frames, axis=0).astype(np.float32),
            "foot_contacts": fc,
            "mocap_framerate": np.float32(fps),
        }

    def test_200f_synthetic_chibi_stage0_vs_stage2_vs_stage3(self) -> None:
        names, parents, rest, rest_tails, verts, faces, weights = _build_chibi_rig_and_mesh(
            with_skirt=True,
            with_twintails=True,
            with_puffy_sleeve=True,
            with_cape=True,
            head_radius=0.19,
            mesh_subdiv=1,
        )
        T_bench = 200
        clip_200 = self._make_200f_choreography(frames=T_bench, fps=30.0)

        # Auto-fit collision model (zero config)
        cm = fit_character_collision_model(
            names, parents, rest, verts=verts, faces=faces, weights=weights, rest_tails=rest_tails
        )

        # Stage 0: Direct FK retargeting
        world_s0, _ = retarget_smplh_to_rig(
            clip_200, names, parents, rest, rest_tails=rest_tails, smooth_window=0, floor_z=0.0
        )

        # Stage 2: Whole-body IK WITHOUT GeometryGuidance
        world_s2, payload_s2 = solve_wholebody_ik(
            clip_200, names, parents, rest, rest_tails=rest_tails, floor_z=0.0
        )

        # Stage 3: Whole-body IK WITH GeometryGuidance
        t0 = time.perf_counter()
        guidance = GeometryGuidance(clip_200, cm, rest, rest_tails=rest_tails)
        t_init = time.perf_counter() - t0
        world_s3, payload_s3 = solve_wholebody_ik(
            clip_200, names, parents, rest, rest_tails=rest_tails, floor_z=0.0, geometry_hook=guidance
        )
        wall_s3 = time.perf_counter() - t0

        # Independent LBS skinned-mesh + exact primitive penetration audit across all 3 stages
        audit_s0 = audit_mesh_penetration(
            world_s0, names, parents, rest, verts=verts, faces=faces, weights=weights,
            rest_tails=rest_tails, collision_model=cm, sample_count=1600, frame_stride=2,
        )
        audit_s2 = audit_mesh_penetration(
            world_s2, names, parents, rest, verts=verts, faces=faces, weights=weights,
            rest_tails=rest_tails, collision_model=cm, sample_count=1600, frame_stride=2,
        )
        audit_s3 = audit_mesh_penetration(
            world_s3, names, parents, rest, verts=verts, faces=faces, weights=weights,
            rest_tails=rest_tails, collision_model=cm, sample_count=1600, frame_stride=2,
        )
        rep_s3 = payload_s3["report"]
        sm_s3 = check_smoothness(world_s3, names)

        print(
            f"\n[STAGE 0 -> STAGE 2 -> STAGE 3 BENCHMARK: 200f synthetic stylized chibi]\n"
            f"  Stage-3 wall time          : {wall_s3:.3f} s (init={t_init:.3f} s, solve={rep_s3['wall_time_s']} s)\n"
            f"  Stage-3 outer/LM iters     : {rep_s3['outer_iterations']} / {rep_s3['iterations']}\n"
            f"  Stage-3 joint limit viol   : {rep_s3['max_joint_limit_violation_deg']} deg\n"
            f"  Stage-3 floor pen / skate  : {rep_s3['max_floor_penetration_mm']} mm / {rep_s3['max_locked_foot_skate_mm']} mm\n"
            f"  Stage-3 head orient err    : {rep_s3['mean_head_orient_err_deg']} deg (S2: {payload_s2['report']['mean_head_orient_err_deg']} deg)\n"
            f"  Stage-3 smoothness         : {sm_s3}\n"
            f"  --- Independent Mesh + Primitive Penetration Audit ---\n"
            f"  Stage 0 (FK)   : prim_max={audit_s0['prim_max_pen_mm']} mm, prim_pair_f={audit_s0['prim_pen_pair_frames']}, "
            f"mesh_vert={audit_s0['mesh_pen_vert_pct']}%, mesh_depth_max={audit_s0['mesh_pen_depth_max_mm']} mm ({audit_s0['worst_prim_pair']})\n"
            f"  Stage 2 (IK)   : prim_max={audit_s2['prim_max_pen_mm']} mm, prim_pair_f={audit_s2['prim_pen_pair_frames']}, "
            f"mesh_vert={audit_s2['mesh_pen_vert_pct']}%, mesh_depth_max={audit_s2['mesh_pen_depth_max_mm']} mm ({audit_s2['worst_prim_pair']})\n"
            f"  Stage 3 (IK+G) : prim_max={audit_s3['prim_max_pen_mm']} mm, prim_pair_f={audit_s3['prim_pen_pair_frames']}, "
            f"mesh_vert={audit_s3['mesh_pen_vert_pct']}%, mesh_depth_max={audit_s3['mesh_pen_depth_max_mm']} mm ({audit_s3['worst_prim_pair']})"
        )

        # Hard correctness & budget invariants
        self.assertEqual(world_s3.shape, (T_bench, len(names), 4, 4))
        self.assertTrue(np.isfinite(world_s3).all())
        np.testing.assert_allclose(np.linalg.det(world_s3[:, :, :3, :3]), 1.0, atol=1e-7)
        self.assertLess(rep_s3["max_joint_limit_violation_deg"], 0.01)
        self.assertLess(wall_s3, 8.0, msg=f"Stage-3 200f benchmark exceeded 8.0 s budget: {wall_s3:.3f} s")

        # Real penetration drop vs Stage 2 (both primitive AND independent skinned mesh!)
        self.assertGreater(audit_s2["prim_max_pen_mm"], 25.0, msg="Expected deep Stage-2 penetration in synthetic clip")
        self.assertLess(
            audit_s3["prim_max_pen_mm"],
            audit_s2["prim_max_pen_mm"] * 0.50,
            msg=f"Stage 3 did not drop max primitive penetration meaningfully: {audit_s3['prim_max_pen_mm']} vs {audit_s2['prim_max_pen_mm']}",
        )
        self.assertLess(
            audit_s3["prim_pen_pair_frames"],
            audit_s2["prim_pen_pair_frames"],
            msg=f"Stage 3 did not drop primitive penetration pair-frames: {audit_s3['prim_pen_pair_frames']} vs {audit_s2['prim_pen_pair_frames']}",
        )
        self.assertLess(
            audit_s3["mesh_pen_vert_pct"],
            audit_s2["mesh_pen_vert_pct"],
            msg=f"Stage 3 did not drop real skinned-mesh penetration %: {audit_s3['mesh_pen_vert_pct']} vs {audit_s2['mesh_pen_vert_pct']}",
        )


if __name__ == "__main__":
    unittest.main()
