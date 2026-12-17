"""Stage-3 Zero-Config Collision Auto-Fitter, Exact Differentiable SDFs, Interaction Mesh & Mesh Penetration Auditor.

Pure Python + NumPy + SciPy implementation (zero PyTorch/JAX/OpenCV/Blender/MuJoCo) of REACH's
geometry-aware retargeting layer, plugging cleanly into `reachkit.ik_solver.solve_wholebody_ik`
via the `GeometryHook` protocol.

Four integrated components:
  1. Zero-Config Auto-Fitter (`fit_character_collision_model`):
     Fits tight, stylized-aware analytical collision primitives (Capsules, Flared Round-Cones,
     Oriented Ellipsoids, Core Skull + Multi-Lobe Hair/Accessories) directly from a character's
     bind mesh `(verts, faces, weights, names, parents, rest, rest_tails)` in < 100 ms, with a
     conservative skeleton-only fallback when bind mesh arrays are omitted.
  2. Exact Closed-Form Differentiable Primitives & C2 Penetration Barrier:
     - Ericson clamped segment-segment Capsule-Capsule SDF (parallel-safe)
     - Eberly exact safeguarded Newton-secular Sphere-Ellipsoid SDF (exact inside & outside,
       no center collapse, exact focal-ellipse lift)
     - Exact closed-form Sphere-Round-Cone SDF (with sphere-enclosure guard)
     - Strictly C2 Cubic-to-Quadratic Penetration Barrier `Psi(u; delta)`
     - Intent-adaptive margin `m_pq(t)` preserving intentional claps & cheek touches
     - Analytical Screw-Jacobians via `FKFrameState.point_jacobian` with KinRef-style
       common-ancestor-preserving asymmetric axial damping (`gamma_axial = 0.15`)
     - SAIG-style hemisphere ordering penalty preventing wrong-side skull/chest tunneling
  3. Zero-Training Sparse Interaction Mesh Across Non-Uniform Scale (`GeometryGuidance`):
     - 11-node smooth complete non-bone semantic graph (C^inf in time, zero Delaunay pops)
     - Pelvis Facing Frame canonicalization (`det = +1`)
     - Contact-boosted smooth inverse-distance weights (Ho 2010 + SAIG/ReConForM)
     - Anisotropic rest-pose + surface-offset edge scaling (exact 0 rest-pose energy on
       non-uniform 1.8 m human -> 1.0 m chibi, automatic source penetration sanitization)
     - Pre-IK SAIG reachability surface projection in `pre_outer_pass`
     - Automatic full-clip AND overlapping-window global frame alignment
  4. Independent Vertex-Level Mesh Penetration Auditor (`audit_mesh_penetration`):
     Evaluates real LBS-deformed skinned mesh vertices via KinRef's 3-gate part-aware
     Chamfer-NN detector (plus contralateral L/R leg checks) alongside exact analytical
     primitive SDF audits across all frames.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reachkit.kinematics import minimal_arc_rot, smoothstep, topological_order
from reachkit.retarget import _load_smplh_rest_joints, retarget_smplh_to_rig
from reachkit.skeleton import (
    SMPLH_PARENTS,
    SMPLH_ROLE_TO_IDX,
    detect_rest_basis,
    resolve_humanoid_bones,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Role Definitions
# ---------------------------------------------------------------------------

CANONICAL_COLLISION_ROLES: tuple[str, ...] = (
    "Hips",
    "Spine",
    "Spine1",
    "Spine2",
    "Head",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
)

AXIAL_ROLES: frozenset[str] = frozenset({"Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"})

TUBULAR_LIMB_ROLES: frozenset[str] = frozenset(
    {
        "LeftArm",
        "LeftForeArm",
        "RightArm",
        "RightForeArm",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
    }
)

TORSO_ROLES: frozenset[str] = frozenset({"Spine", "Spine1", "Spine2"})

HAND_ROLES: frozenset[str] = frozenset({"LeftHand", "RightHand"})

# Contralateral pairs explicitly kept even when skeletal graph distance <= 2
CONTRALATERAL_KEEP_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"LeftHand", "RightHand"}),
        frozenset({"LeftForeArm", "RightForeArm"}),
        frozenset({"LeftForeArm", "RightHand"}),
        frozenset({"LeftHand", "RightForeArm"}),
        frozenset({"LeftUpLeg", "RightUpLeg"}),
        frozenset({"LeftLeg", "RightLeg"}),
        frozenset({"LeftFoot", "RightFoot"}),
        frozenset({"LeftUpLeg", "RightLeg"}),
        frozenset({"RightUpLeg", "LeftLeg"}),
    }
)

# Contralateral arm/hand crossing pairs subject to smoothed crossing-side ordering & deep-overlap normal guidance
CONTRALATERAL_ARM_CROSS_PAIRS: tuple[tuple[str, str], ...] = (
    ("LeftForeArm", "RightForeArm"),
    ("LeftHand", "RightForeArm"),
    ("LeftForeArm", "RightHand"),
    ("LeftHand", "RightHand"),
)

# Preferred child role for defining tubular limb bone segments
_LIMB_DISTAL_CHILD: dict[str, str] = {
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "LeftUpLeg": "LeftLeg",
    "LeftLeg": "LeftFoot",
    "LeftFoot": "LeftToeBase",
    "RightUpLeg": "RightLeg",
    "RightLeg": "RightFoot",
    "RightFoot": "RightToeBase",
}

# 11-node semantic Interaction Mesh node roles
INTERACTION_NODE_ROLES: tuple[str, ...] = (
    "Hips",
    "Spine2",
    "Head",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
    "LeftLeg",
    "RightLeg",
    "LeftFoot",
    "RightFoot",
)

_END_EFFECTOR_ROLES: frozenset[str] = frozenset({"LeftHand", "RightHand", "LeftFoot", "RightFoot"})


# ---------------------------------------------------------------------------
# Basic Vector, Quantile & Orthonormalization Utilities
# ---------------------------------------------------------------------------


def _orthonormalize_rot(R: np.ndarray) -> np.ndarray:
    """Nearest proper rotation matrix in SO(3) (det = +1) via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    out = U @ Vt
    if float(np.linalg.det(out)) < 0.0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def _unit_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-12:
        return v / n
    fn = float(np.linalg.norm(fallback))
    return fallback / max(fn, 1e-12)


def _arbitrary_perp(u: np.ndarray) -> np.ndarray:
    """Deterministic unit vector orthogonal to unit vector `u`."""
    alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u[0])) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    p = alt - float(np.dot(alt, u)) * u
    return p / max(float(np.linalg.norm(p)), 1e-12)


def _weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    q: float | Sequence[float],
) -> float | np.ndarray:
    """Exact linear-interpolated weighted quantile for scalar or array `q in [0, 1]`."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    is_scalar = np.isscalar(q)
    if len(vals) == 0:
        return 0.0 if is_scalar else np.zeros(len(q), dtype=np.float64)  # type: ignore[arg-type]
    if len(vals) == 1:
        return float(vals[0]) if is_scalar else np.full(len(q), float(vals[0]), dtype=np.float64)  # type: ignore[arg-type]
    order = np.argsort(vals)
    vs = vals[order]
    ws = np.maximum(w[order], 0.0)
    wsum = float(ws.sum())
    if wsum <= 1e-18:
        ws = np.ones_like(vs)
        wsum = float(len(vs))
    cdf = (np.cumsum(ws) - 0.5 * ws) / wsum
    res = np.interp(q, cdf, vs)
    return float(res) if is_scalar else np.asarray(res, dtype=np.float64)


def _weiszfeld_median(pts: np.ndarray, weights: np.ndarray, iters: int = 5) -> np.ndarray:
    """Weighted geometric median via safeguarded Weiszfeld iterations (outlier-immune)."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    wsum = float(w.sum())
    if wsum <= 1e-18:
        w = np.ones(len(pts), dtype=np.float64)
        wsum = float(len(pts))
    w = w / wsum
    med = w @ pts
    for _ in range(iters):
        d = np.linalg.norm(pts - med[None, :], axis=1)
        inv_d = w / np.maximum(d, 1e-8)
        s = float(inv_d.sum())
        if s <= 1e-18:
            break
        med = (inv_d @ pts) / s
    return med


# ---------------------------------------------------------------------------
# Exact Closed-Form Differentiable Primitives & C2 Barrier
# ---------------------------------------------------------------------------


def c2_barrier(u: float, delta: float) -> tuple[float, float, float]:
    """Strictly C2 Cubic-to-Quadratic Penetration Barrier `Psi(u; delta)`.

    Returns `(Psi, dPsi/du, d2Psi/du2)`:
      - `u <= 0`:       `0`, `0`, `0`
      - `0 < u < d`:    `u^3 / (3 d)`, `u^2 / d`, `2 u / d`
      - `u >= d`:       `u^2 - d u + d^2 / 3`, `2 u - d`, `2`
    """
    if u <= 0.0:
        return 0.0, 0.0, 0.0
    d = max(float(delta), 1e-8)
    if u < d:
        inv_d = 1.0 / d
        return (u * u * u) * (inv_d / 3.0), (u * u) * inv_d, 2.0 * u * inv_d
    return u * u - d * u + (d * d) / 3.0, 2.0 * u - d, 2.0


def sdf_capsule_capsule(
    a1: np.ndarray,
    b1: np.ndarray,
    r_a: float,
    a2: np.ndarray,
    b2: np.ndarray,
    r_b: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Capsule-vs-Capsule SDF via Ericson clamped segment-segment LCP (parallel-safe).

    Returns `(phi, c_a, c_b, n_w)` where:
      - `phi`: signed surface distance (`< 0` = penetrating)
      - `c_a`: witness point on capsule A's axis segment
      - `c_b`: witness point on capsule B's axis segment
      - `n_w`: unit separating normal pointing from B toward A (`dphi = n_w . (dc_a - dc_b)`)
    """
    a1 = np.asarray(a1, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)

    d1 = b1 - a1
    d2 = b2 - a2
    r = a1 - a2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    eps = 1e-12
    if a <= eps and e <= eps:
        s = 0.0
        t = 0.0
    elif a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom <= 1e-10 * a * e:
                # Near-parallel segments: use midpoint of exact projected overlap interval
                s0 = float(np.dot(a2 - a1, d1)) / a
                s1 = float(np.dot(b2 - a1, d1)) / a
                lo = max(0.0, min(s0, s1))
                hi = min(1.0, max(s0, s1))
                if lo <= hi:
                    s = 0.5 * (lo + hi)
                elif max(s0, s1) < 0.0:
                    s = 0.0
                else:
                    s = 1.0
                t = float(np.clip((b * s + f) / e, 0.0, 1.0))
            else:
                s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
                t = (b * s + f) / e
                if t < 0.0:
                    t = 0.0
                    s = float(np.clip(-c / a, 0.0, 1.0))
                elif t > 1.0:
                    t = 1.0
                    s = float(np.clip((b - c) / a, 0.0, 1.0))

    c_a = a1 + s * d1
    c_b = a2 + t * d2
    v = c_a - c_b
    dist = float(np.linalg.norm(v))
    if dist > 1e-10:
        n_w = v / dist
    else:
        u1 = d1 / math.sqrt(a) if a > eps else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n_w = _arbitrary_perp(u1)
    phi = dist - (float(r_a) + float(r_b))
    return phi, c_a, c_b, n_w


def _sdf_capsules_capsules_batch(
    A1: np.ndarray,
    B1: np.ndarray,
    RA: np.ndarray,
    A2: np.ndarray,
    B2: np.ndarray,
    RB: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized Ericson Capsule-Capsule SDF for `K` pairs (scalar fallback on rare parallel/degenerate pairs)."""
    K = len(A1)
    if K == 0:
        z3 = np.zeros((0, 3), dtype=np.float64)
        return np.zeros(0, dtype=np.float64), z3, z3, z3

    d1 = B1 - A1
    d2 = B2 - A2
    r = A1 - A2
    a = np.sum(d1 * d1, axis=1)
    e = np.sum(d2 * d2, axis=1)
    f = np.sum(d2 * r, axis=1)
    c = np.sum(d1 * r, axis=1)
    b = np.sum(d1 * d2, axis=1)
    denom = a * e - b * b

    special = (a <= 1e-12) | (e <= 1e-12) | (denom <= 1e-10 * a * e)
    a_s = np.where(special, 1.0, a)
    e_s = np.where(special, 1.0, e)
    denom_s = np.where(special, 1.0, denom)

    s = np.clip((b * f - c * e_s) / denom_s, 0.0, 1.0)
    t = (b * s + f) / e_s
    t_neg = t < 0.0
    t_hi = t > 1.0
    s = np.where(t_neg, np.clip(-c / a_s, 0.0, 1.0), np.where(t_hi, np.clip((b - c) / a_s, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)

    c_a = A1 + s[:, None] * d1
    c_b = A2 + t[:, None] * d2
    v = c_a - c_b
    dist = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2 + v[:, 2] ** 2)
    special |= dist <= 1e-10
    n_w = v / np.maximum(dist, 1e-12)[:, None]
    phi = dist - (RA + RB)

    if np.any(special):
        for k in np.flatnonzero(special):
            ki = int(k)
            pk, cak, cbk, nwk = sdf_capsule_capsule(A1[ki], B1[ki], float(RA[ki]), A2[ki], B2[ki], float(RB[ki]))
            phi[ki] = pk
            c_a[ki] = cak
            c_b[ki] = cbk
            n_w[ki] = nwk
    return phi, c_a, c_b, n_w


def _eberly_secular_u_2d(r0: float, z0: float, z1: float, g0: float) -> float:
    """Safeguarded Newton-bisection root `u = t + 1 > 0` of `(r0*z0/(u+r0-1))^2 + (z1/u)^2 - 1 = 0`, `z1 > 0`."""
    rm0 = r0 - 1.0
    n0 = r0 * z0
    if g0 < 0.0:
        u_lo = z1
        u_hi = 1.0
        if rm0 > 1e-12:
            d0 = n0 / rm0
            s_focal = d0 * d0
            if s_focal < 1.0:
                u_asym = z1 / math.sqrt(max(1.0 - s_focal, 1e-30))
                if u_asym < u_hi:
                    u_hi = max(u_lo, u_asym)
        u = math.sqrt(u_lo * u_hi) if (u_lo > 0.0 and u_hi > 4.0 * u_lo) else 0.5 * (u_lo + u_hi)
    else:
        u_lo = 1.0
        u_hi = max(1.0, math.hypot(n0, z1))
        u = 0.5 * (u_lo + u_hi)

    for _ in range(50):
        d0 = u + rm0
        d1 = u
        a0 = n0 / d0
        a1 = z1 / d1
        g = a0 * a0 + a1 * a1 - 1.0
        if abs(g) < 1e-14:
            break
        if g > 0.0:
            u_lo = u
        else:
            u_hi = u
        u_mid = math.sqrt(u_lo * u_hi) if (u_lo > 0.0 and u_hi > 4.0 * u_lo) else 0.5 * (u_lo + u_hi)
        gp = -2.0 * (a0 * a0 / d0 + a1 * a1 / d1)
        if gp < -1e-300:
            u_new = u - g / gp
            u = u_new if (u_lo < u_new < u_hi) else u_mid
        else:
            u = u_mid
        if (u_hi - u_lo) <= 1e-14 * max(u, 1e-300):
            break
    return u


def _eberly_secular_root_2d(r0: float, z0: float, z1: float, g0: float) -> float:
    """Safeguarded Newton-bisection root of `(r0*z0/(t+r0))^2 + (z1/(t+1))^2 - 1 = 0`, `z1 > 0`."""
    return _eberly_secular_u_2d(r0, z0, z1, g0) - 1.0


def _eberly_secular_u_3d(
    r0: float,
    r1: float,
    z0: float,
    z1: float,
    z2: float,
    g0: float,
) -> float:
    """Safeguarded Newton-bisection root `u = t + 1 > 0` of `(r0*z0/(u+r0-1))^2 + (r1*z1/(u+r1-1))^2 + (z2/u)^2 - 1 = 0`."""
    rm0 = r0 - 1.0
    rm1 = r1 - 1.0
    n0 = r0 * z0
    n1 = r1 * z1
    if g0 < 0.0:
        u_lo = z2
        u_hi = 1.0
        if rm0 > 1e-12 and rm1 > 1e-12:
            d0 = n0 / rm0
            d1 = n1 / rm1
            s_focal = d0 * d0 + d1 * d1
            if s_focal < 1.0:
                u_asym = z2 / math.sqrt(max(1.0 - s_focal, 1e-30))
                if u_asym < u_hi:
                    u_hi = max(u_lo, u_asym)
        u = math.sqrt(u_lo * u_hi) if (u_lo > 0.0 and u_hi > 4.0 * u_lo) else 0.5 * (u_lo + u_hi)
    else:
        u_lo = 1.0
        u_hi = max(1.0, math.sqrt(n0 * n0 + n1 * n1 + z2 * z2))
        u = 0.5 * (u_lo + u_hi)

    for _ in range(50):
        d0 = u + rm0
        d1 = u + rm1
        d2 = u
        a0 = n0 / d0
        a1 = n1 / d1
        a2 = z2 / d2
        g = a0 * a0 + a1 * a1 + a2 * a2 - 1.0
        if abs(g) < 1e-14:
            break
        if g > 0.0:
            u_lo = u
        else:
            u_hi = u
        u_mid = math.sqrt(u_lo * u_hi) if (u_lo > 0.0 and u_hi > 4.0 * u_lo) else 0.5 * (u_lo + u_hi)
        gp = -2.0 * (a0 * a0 / d0 + a1 * a1 / d1 + a2 * a2 / d2)
        if gp < -1e-300:
            u_new = u - g / gp
            u = u_new if (u_lo < u_new < u_hi) else u_mid
        else:
            u = u_mid
        if (u_hi - u_lo) <= 1e-14 * max(u, 1e-300):
            break
    return u


def _eberly_secular_root_3d(
    r0: float,
    r1: float,
    z0: float,
    z1: float,
    z2: float,
    g0: float,
) -> float:
    """Safeguarded Newton-bisection root of `(r0*z0/(t+r0))^2 + (r1*z1/(t+r1))^2 + (z2/(t+1))^2 - 1 = 0`."""
    return _eberly_secular_u_3d(r0, r1, z0, z1, z2, g0) - 1.0


def _closest_point_ellipsoid_octant(
    e0: float,
    e1: float,
    e2: float,
    y0: float,
    y1: float,
    y2: float,
) -> tuple[float, float, float, bool]:
    """Exact Eberly closest point on axis-aligned ellipsoid `e0 >= e1 >= e2 > 0` for `y0, y1, y2 >= 0`."""
    z0 = y0 / e0
    z1 = y1 / e1
    z2 = y2 / e2
    g0 = z0 * z0 + z1 * z1 + z2 * z2 - 1.0
    inside = g0 < 0.0

    # Degenerate exact sphere (e0 == e1 == e2)
    if (e0 - e2) <= 1e-12 * e0:
        nrm = math.sqrt(y0 * y0 + y1 * y1 + y2 * y2)
        if nrm > 1e-14:
            s = e0 / nrm
            return y0 * s, y1 * s, y2 * s, inside
        return 0.0, 0.0, e2, True

    # Degenerate prolate spheroid (e0 > e1 == e2): exact reduction to 2D ellipse (e0, e1)
    if (e1 - e2) <= 1e-12 * e1:
        y_perp = math.hypot(y1, y2)
        z_perp = y_perp / e1
        if z_perp > 1e-14:
            if z0 > 1e-14:
                r01 = (e0 / e1) ** 2
                u2 = _eberly_secular_u_2d(r01, z0, z_perp, g0)
                w0 = r01 * y0 / (u2 + r01 - 1.0)
                w_p = y_perp / u2
                return w0, w_p * (y1 / y_perp), w_p * (y2 / y_perp), inside
            return 0.0, e1 * (y1 / y_perp), e2 * (y2 / y_perp), inside
        r01 = (e0 / e1) ** 2
        d0 = r01 * z0 / (r01 - 1.0)
        if d0 < 1.0:
            return e0 * d0, 0.0, e2 * math.sqrt(max(0.0, 1.0 - d0 * d0)), True
        return e0, 0.0, 0.0, inside

    # General triaxial or oblate (e0 >= e1 > e2)
    r0 = (e0 / e2) ** 2
    r1 = (e1 / e2) ** 2
    if z2 > 1e-14:
        if z1 > 1e-14 or z0 > 1e-14:
            u = _eberly_secular_u_3d(r0, r1, z0, z1, z2, g0)
            return r0 * y0 / (u + r0 - 1.0), r1 * y1 / (u + r1 - 1.0), y2 / u, inside
        # On z2-axis strictly (y0 = y1 = 0, y2 > 0) -> closest pole is (0, 0, e2)
        return 0.0, 0.0, e2, inside

    # z2 == 0 (including [0, 0, 0] center): exact Eberly 2D focal-ellipse interior lift first!
    d0 = r0 * z0 / (r0 - 1.0)
    d1 = r1 * z1 / (r1 - 1.0)
    s_focal = d0 * d0 + d1 * d1
    if s_focal < 1.0:
        return e0 * d0, e1 * d1, e2 * math.sqrt(max(0.0, 1.0 - s_focal)), True

    # Otherwise closest point lies on the z2 = 0 ellipse (2D problem on (e0, e1))
    g2d = z0 * z0 + z1 * z1 - 1.0
    if z1 > 1e-14:
        if (e0 - e1) <= 1e-12 * e0:
            nrm = math.hypot(y0, y1)
            return e0 * y0 / nrm, e1 * y1 / nrm, 0.0, inside
        if z0 > 1e-14:
            r01 = (e0 / e1) ** 2
            u2 = _eberly_secular_u_2d(r01, z0, z1, g2d)
            return r01 * y0 / (u2 + r01 - 1.0), y1 / u2, 0.0, inside
        return 0.0, e1, 0.0, inside

    # z1 == 0 and z2 == 0: 1D focal segment check along major axis e0
    if e0 > e1 * (1.0 + 1e-12):
        r01 = (e0 / e1) ** 2
        d01 = r01 * z0 / (r01 - 1.0)
        if d01 < 1.0:
            return e0 * d01, e1 * math.sqrt(max(0.0, 1.0 - d01 * d01)), 0.0, True
    return e0, 0.0, 0.0, inside


def sdf_sphere_ellipsoid(
    x: np.ndarray,
    r_a: float,
    center: np.ndarray,
    rot: np.ndarray,
    radii: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Point/Sphere vs Oriented Ellipsoid SDF via Eberly's safeguarded Newton-secular solver.

    Exact both outside AND deep inside (no Quilez center collapse, handles focal ellipse cleanly).
    Returns `(phi, c_a, c_b, n_w)` where `c_a = x`, `c_b` is the exact closest surface point on
    the ellipsoid, and `n_w` is the unit outward normal at `c_b`.
    """
    x = np.asarray(x, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    radii = np.maximum(np.asarray(radii, dtype=np.float64), 1e-6)

    y = rot.T @ (x - center)
    # Sort semi-axes descending: e0 >= e1 >= e2
    a0, a1, a2 = float(radii[0]), float(radii[1]), float(radii[2])
    if a0 >= a1 and a0 >= a2:
        if a1 >= a2:
            p0, p1, p2 = 0, 1, 2
        else:
            p0, p1, p2 = 0, 2, 1
    elif a1 >= a0 and a1 >= a2:
        if a0 >= a2:
            p0, p1, p2 = 1, 0, 2
        else:
            p0, p1, p2 = 1, 2, 0
    else:
        if a0 >= a1:
            p0, p1, p2 = 2, 0, 1
        else:
            p0, p1, p2 = 2, 1, 0

    e0, e1, e2 = float(radii[p0]), float(radii[p1]), float(radii[p2])
    yp0, yp1, yp2 = float(y[p0]), float(y[p1]), float(y[p2])
    s0 = 1.0 if yp0 >= 0.0 else -1.0
    s1 = 1.0 if yp1 >= 0.0 else -1.0
    s2 = 1.0 if yp2 >= 0.0 else -1.0

    w0, w1, w2, inside = _closest_point_ellipsoid_octant(e0, e1, e2, abs(yp0), abs(yp1), abs(yp2))

    y_star = np.empty(3, dtype=np.float64)
    y_star[p0] = s0 * w0
    y_star[p1] = s1 * w1
    y_star[p2] = s2 * w2

    diff = y - y_star
    dist = float(np.linalg.norm(diff))
    phi = (-dist if inside else dist) - float(r_a)

    # Exact outward surface normal at y_star: proportional to A^{-2} y_star
    n_loc = y_star / (radii * radii)
    nn = float(np.linalg.norm(n_loc))
    if nn > 1e-14:
        n_loc /= nn
    else:
        n_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    n_w = rot @ n_loc
    c_b = center + rot @ y_star
    return phi, x.copy(), c_b, n_w


def sdf_sphere_round_cone(
    x: np.ndarray,
    r_a: float,
    p1: np.ndarray,
    p2: np.ndarray,
    r1: float,
    r2: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form Point/Sphere vs Flared Round-Cone (Tapered Capsule) SDF & unit normal.

    Includes sphere-enclosure guard when `a^2 = l^2 - (r1 - r2)^2 <= 1e-10`.
    Returns `(phi, c_a, c_b, n_w)`.
    """
    x = np.asarray(x, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    r1_f = float(r1)
    r2_f = float(r2)

    ba = p2 - p1
    l2 = float(np.dot(ba, ba))
    dr = r1_f - r2_f
    a2 = l2 - dr * dr

    # Degenerate enclosure guard: larger sphere completely encloses smaller
    if l2 <= 1e-12 or a2 <= 1e-10:
        if r1_f >= r2_f:
            pm, rm = p1, r1_f
        else:
            pm, rm = p2, r2_f
        v = x - pm
        d = float(np.linalg.norm(v))
        n_w = (v / d) if d > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        phi_rc = d - rm
        c_b = pm + rm * n_w
        return phi_rc - float(r_a), x.copy(), c_b, n_w

    pa = x - p1
    y = float(np.dot(pa, ba))
    z = y - l2
    v = l2 * pa - y * ba
    x2 = float(np.dot(v, v))
    y2 = y * y * l2
    z2 = z * z * l2

    sgn_dr = 1.0 if dr > 0.0 else (-1.0 if dr < 0.0 else 0.0)
    k = sgn_dr * (dr * dr) * x2
    sgn_z = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
    sgn_y = 1.0 if y > 0.0 else (-1.0 if y < 0.0 else 0.0)

    if sgn_z * a2 * z2 > k:
        # Cap 2 (s* = 1)
        pb = x - p2
        d = float(np.linalg.norm(pb))
        n_w = (pb / d) if d > 1e-12 else (ba / math.sqrt(l2))
        phi_rc = d - r2_f
        c_b = p2 + r2_f * n_w
    elif sgn_y * a2 * y2 < k:
        # Cap 1 (s* = 0)
        d = float(np.linalg.norm(pa))
        n_w = (pa / d) if d > 1e-12 else (-ba / math.sqrt(l2))
        phi_rc = d - r1_f
        c_b = p1 + r1_f * n_w
    else:
        # Conical body
        l = math.sqrt(l2)
        u_hat = ba / l
        s_ax = y / l
        r_perp = pa - s_ax * u_hat
        rho = float(np.linalg.norm(r_perp))
        c_th = math.sqrt(a2) / l
        s_th = dr / l
        phi_rc = rho * c_th + s_ax * s_th - r1_f
        v_hat = (r_perp / rho) if rho > 1e-12 else _arbitrary_perp(u_hat)
        n_w = c_th * v_hat + s_th * u_hat
        n_w /= max(float(np.linalg.norm(n_w)), 1e-12)
        c_b = x - phi_rc * n_w

    return phi_rc - float(r_a), x.copy(), c_b, n_w


def _sdf_spheres_ellipsoids_batch(
    X: np.ndarray,
    r_a: np.ndarray,
    C: np.ndarray,
    R_e: np.ndarray,
    radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized Eberly SDF for `K` heterogeneous `(sphere_k, ellipsoid_k)` queries.

    Handles both pre-sorted (`e0 >= e1 >= e2 > 0`) and arbitrary semi-axis orderings cleanly,
    using cancellation-free `u = t + 1` focal-ellipse-bounded Newton-bisection and exact scalar
    handling for focal-plane (`z2 < 1e-12`) or degenerate sphere/prolate queries.
    Returns `(phi (K,), c_b (K, 3), n_w (K, 3))`.
    """
    K = len(X)
    if K == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    radii = np.maximum(np.asarray(radii, dtype=np.float64), 1e-6)
    if np.any((radii[:, 0] < radii[:, 1]) | (radii[:, 1] < radii[:, 2])):
        perm = np.argsort(radii, axis=1)[:, ::-1]
        rows = np.arange(K)[:, None]
        radii = radii[rows, perm]
        R_e = R_e[rows, :, perm].transpose(0, 2, 1)

    e0 = radii[:, 0]
    e1 = radii[:, 1]
    e2 = radii[:, 2]
    diff_w = X - C  # (K, 3)
    # y = R_e^T @ (X - C)
    y = np.einsum("kji,kj->ki", R_e, diff_w)
    ay = np.abs(y)
    sgn = np.where(y >= 0.0, 1.0, -1.0)

    z0 = ay[:, 0] / e0
    z1 = ay[:, 1] / e1
    z2 = ay[:, 2] / e2
    g0 = z0 * z0 + z1 * z1 + z2 * z2 - 1.0
    inside = g0 < 0.0

    # Rare exact focal-plane or degenerate sphere/prolate entries get exact scalar Eberly handling
    special = (z2 < 1e-12) | ((e0 - e2) <= 1e-11 * e0) | ((e1 - e2) <= 1e-11 * e1)
    active = ~special

    z2_s = np.where(special, 1.0, z2)
    r0 = (e0 / e2) ** 2
    r1 = (e1 / e2) ** 2
    rm0_s = np.where(special, 1.0, r0 - 1.0)
    rm1_s = np.where(special, 1.0, r1 - 1.0)
    n0 = r0 * z0
    n1 = r1 * z1

    s_focal = (n0 / rm0_s) ** 2 + (n1 / rm1_s) ** 2
    u_lo = np.where(inside, z2_s, 1.0)
    in_focal = inside & (s_focal < 1.0)
    u_asym = np.where(in_focal, z2_s / np.sqrt(np.maximum(1.0 - s_focal, 1e-30)), 1.0)
    u_hi = np.where(
        inside,
        np.minimum(1.0, np.maximum(u_lo, u_asym)),
        np.maximum(1.0, np.sqrt(n0 * n0 + n1 * n1 + z2_s * z2_s)),
    )
    u = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))

    if np.any(active):
        for it in range(36):
            d0 = u + rm0_s
            d1 = u + rm1_s
            d2 = u
            a0 = n0 / d0
            a1 = n1 / d1
            a2 = z2_s / d2
            g = a0 * a0 + a1 * a1 + a2 * a2 - 1.0
            if it >= 4:
                g_act = np.abs(g[active])
                w_act = (u_hi[active] - u_lo[active]) / np.maximum(u[active], 1e-300)
                if float(np.max(g_act)) < 1e-13 or float(np.max(w_act)) < 1e-13:
                    break
            u_lo = np.where(g > 0.0, u, u_lo)
            u_hi = np.where(g <= 0.0, u, u_hi)
            gp = -2.0 * (a0 * a0 / d0 + a1 * a1 / d1 + a2 * a2 / d2)
            u_new = u - g / np.minimum(gp, -1e-300)
            u_mid = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))
            u = np.where((u_new > u_lo) & (u_new < u_hi), u_new, u_mid)

    y_star = np.empty((K, 3), dtype=np.float64)
    y_star[:, 0] = sgn[:, 0] * (r0 * ay[:, 0] / (u + rm0_s))
    y_star[:, 1] = sgn[:, 1] * (r1 * ay[:, 1] / (u + rm1_s))
    y_star[:, 2] = sgn[:, 2] * (ay[:, 2] / u)

    d_loc = y - y_star
    dist = np.sqrt(d_loc[:, 0] ** 2 + d_loc[:, 1] ** 2 + d_loc[:, 2] ** 2)
    phi = np.where(inside, -dist, dist) - r_a

    n_loc = y_star / (radii * radii)
    nn = np.sqrt(n_loc[:, 0] ** 2 + n_loc[:, 1] ** 2 + n_loc[:, 2] ** 2)
    n_loc /= np.maximum(nn, 1e-14)[:, None]

    c_b = C + np.einsum("kij,kj->ki", R_e, y_star)
    n_w = np.einsum("kij,kj->ki", R_e, n_loc)

    if np.any(special):
        for k in np.flatnonzero(special):
            ki = int(k)
            p_k, _, cb_k, nw_k = sdf_sphere_ellipsoid(X[ki], float(r_a[ki]), C[ki], R_e[ki], radii[ki])
            phi[ki] = p_k
            c_b[ki] = cb_k
            n_w[ki] = nw_k
    return phi, c_b, n_w


def _sdf_spheres_round_cones_batch(
    X: np.ndarray,
    r_a: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized closed-form SDF for `K` heterogeneous `(sphere_k, round_cone_k)` queries."""
    K = len(X)
    if K == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    ba = P2 - P1
    l2 = np.sum(ba * ba, axis=1)
    dr = R1 - R2
    a2 = l2 - dr * dr
    degen = (l2 <= 1e-12) | (a2 <= 1e-10)

    l2_s = np.where(degen, 1.0, l2)
    a2_s = np.where(degen, 1.0, a2)
    l_s = np.sqrt(l2_s)

    pa = X - P1
    pb = X - P2
    y = np.sum(pa * ba, axis=1)
    z = y - l2_s
    v = l2_s[:, None] * pa - y[:, None] * ba
    x2 = np.sum(v * v, axis=1)
    y2 = y * y * l2_s
    z2 = z * z * l2_s

    k_val = np.sign(dr) * (dr * dr) * x2
    is_cap2 = (np.sign(z) * a2_s * z2) > k_val
    is_cap1 = (~is_cap2) & ((np.sign(y) * a2_s * y2) < k_val)

    # Cap 2
    d_pb = np.sqrt(np.sum(pb * pb, axis=1))
    n_c2 = pb / np.maximum(d_pb, 1e-12)[:, None]
    phi_c2 = d_pb - R2
    cb_c2 = P2 + R2[:, None] * n_c2

    # Cap 1
    d_pa = np.sqrt(np.sum(pa * pa, axis=1))
    n_c1 = pa / np.maximum(d_pa, 1e-12)[:, None]
    phi_c1 = d_pa - R1
    cb_c1 = P1 + R1[:, None] * n_c1

    # Conical body
    u_hat = ba / l_s[:, None]
    s_ax = y / l_s
    r_perp = pa - s_ax[:, None] * u_hat
    rho = np.sqrt(np.sum(r_perp * r_perp, axis=1))
    c_th = np.sqrt(a2_s) / l_s
    s_th = dr / l_s
    phi_body = rho * c_th + s_ax * s_th - R1
    v_hat = r_perp / np.maximum(rho, 1e-12)[:, None]
    n_body = c_th[:, None] * v_hat + s_th[:, None] * u_hat
    n_body /= np.maximum(np.sqrt(np.sum(n_body * n_body, axis=1)), 1e-12)[:, None]
    cb_body = X - phi_body[:, None] * n_body

    phi_rc = np.where(is_cap2, phi_c2, np.where(is_cap1, phi_c1, phi_body))
    n_w = np.where(is_cap2[:, None], n_c2, np.where(is_cap1[:, None], n_c1, n_body))
    c_b = np.where(is_cap2[:, None], cb_c2, np.where(is_cap1[:, None], cb_c1, cb_body))
    phi = phi_rc - r_a

    # Scalar exact fallback for any degenerate enclosure or exact centerline hit
    fix = degen | ((~is_cap1) & (~is_cap2) & (rho <= 1e-12)) | (is_cap1 & (d_pa <= 1e-12)) | (is_cap2 & (d_pb <= 1e-12))
    if np.any(fix):
        for k in np.flatnonzero(fix):
            ki = int(k)
            p_k, _, cb_k, nw_k = sdf_sphere_round_cone(X[ki], float(r_a[ki]), P1[ki], P2[ki], float(R1[ki]), float(R2[ki]))
            phi[ki] = p_k
            c_b[ki] = cb_k
            n_w[ki] = nw_k
    return phi, c_b, n_w


def _sdf_points_ellipsoid_batch(
    pts: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Exact vectorized Eberly signed distance of `(N, 3)` points to an oriented ellipsoid."""
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    radii = np.maximum(np.asarray(radii, dtype=np.float64), 1e-6)
    perm = np.argsort(radii)[::-1]
    e = radii[perm]
    e0, e1, e2 = float(e[0]), float(e[1]), float(e[2])
    y = ((pts - center[None, :]) @ rot)[:, perm]
    ay = np.abs(y)

    # Degenerate sphere (e0 == e1 == e2): exact closed form including [0, 0, 0] center
    if (e0 - e2) <= 1e-11 * e0:
        return np.sqrt(ay[:, 0] ** 2 + ay[:, 1] ** 2 + ay[:, 2] ** 2) - e0

    z0 = ay[:, 0] / e0
    z1 = ay[:, 1] / e1
    z2 = ay[:, 2] / e2
    g0 = z0 * z0 + z1 * z1 + z2 * z2 - 1.0
    inside = g0 < 0.0

    # Degenerate prolate spheroid (e0 > e1 == e2): exact 2D reduction
    if (e1 - e2) <= 1e-11 * e1:
        y_perp = np.hypot(ay[:, 1], ay[:, 2])
        z_perp = y_perp / e1
        r01 = (e0 / e1) ** 2
        rm01 = r01 - 1.0
        n0 = r01 * z0
        d0_f = n0 / rm01
        s_focal = d0_f * d0_f
        is_tiny = z_perp < 1e-12
        is_lift = is_tiny & (s_focal < 1.0)
        is_end = is_tiny & (~is_lift)
        zp_s = np.where(is_tiny, 1.0, z_perp)
        u_lo = np.where(inside, zp_s, 1.0)
        u_asym = np.where(inside & (s_focal < 1.0), zp_s / np.sqrt(np.maximum(1.0 - s_focal, 1e-30)), 1.0)
        u_hi = np.where(inside, np.minimum(1.0, np.maximum(u_lo, u_asym)), np.maximum(1.0, np.hypot(n0, zp_s)))
        u = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))
        active = ~is_tiny
        if np.any(active):
            for it in range(36):
                d0 = u + rm01
                a0 = n0 / d0
                a1 = zp_s / u
                g = a0 * a0 + a1 * a1 - 1.0
                if it >= 4:
                    if (
                        float(np.max(np.abs(g[active]))) < 1e-13
                        or float(np.max((u_hi[active] - u_lo[active]) / np.maximum(u[active], 1e-300))) < 1e-13
                    ):
                        break
                u_lo = np.where(g > 0.0, u, u_lo)
                u_hi = np.where(g <= 0.0, u, u_hi)
                gp = -2.0 * (a0 * a0 / d0 + a1 * a1 / u)
                u_new = u - g / np.minimum(gp, -1e-300)
                u_mid = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))
                u = np.where((u_new > u_lo) & (u_new < u_hi), u_new, u_mid)
        w0 = np.where(is_lift, e0 * d0_f, np.where(is_end, e0, r01 * ay[:, 0] / (u + rm01)))
        wp = np.where(is_lift, e1 * np.sqrt(np.maximum(0.0, 1.0 - s_focal)), np.where(is_end, 0.0, y_perp / u))
        dist = np.hypot(ay[:, 0] - w0, y_perp - wp)
        return np.where(inside | is_lift, -dist, dist)

    # General triaxial or oblate (e0 >= e1 > e2)
    r0 = (e0 / e2) ** 2
    r1 = (e1 / e2) ** 2
    rm0 = r0 - 1.0
    rm1 = r1 - 1.0
    n0 = r0 * z0
    n1 = r1 * z1
    d0_f = n0 / rm0
    d1_f = n1 / rm1
    s_focal = d0_f * d0_f + d1_f * d1_f

    is_tiny = z2 < 1e-12
    is_lift = is_tiny & (s_focal < 1.0)
    is_plane_2d = is_tiny & (~is_lift)
    active = ~is_tiny

    z2_s = np.where(is_tiny, 1.0, z2)
    u_lo = np.where(inside, z2_s, 1.0)
    in_focal = inside & (s_focal < 1.0)
    u_asym = np.where(in_focal, z2_s / np.sqrt(np.maximum(1.0 - s_focal, 1e-30)), 1.0)
    u_hi = np.where(
        inside,
        np.minimum(1.0, np.maximum(u_lo, u_asym)),
        np.maximum(1.0, np.sqrt(n0 * n0 + n1 * n1 + z2_s * z2_s)),
    )
    u = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))

    if np.any(active):
        for it in range(36):
            d0 = u + rm0
            d1 = u + rm1
            d2 = u
            a0 = n0 / d0
            a1 = n1 / d1
            a2 = z2_s / d2
            g = a0 * a0 + a1 * a1 + a2 * a2 - 1.0
            if it >= 4:
                if (
                    float(np.max(np.abs(g[active]))) < 1e-13
                    or float(np.max((u_hi[active] - u_lo[active]) / np.maximum(u[active], 1e-300))) < 1e-13
                ):
                    break
            u_lo = np.where(g > 0.0, u, u_lo)
            u_hi = np.where(g <= 0.0, u, u_hi)
            gp = -2.0 * (a0 * a0 / d0 + a1 * a1 / d1 + a2 * a2 / d2)
            u_new = u - g / np.minimum(gp, -1e-300)
            u_mid = np.where((u_lo > 0.0) & (u_hi > 4.0 * u_lo), np.sqrt(u_lo * u_hi), 0.5 * (u_lo + u_hi))
            u = np.where((u_new > u_lo) & (u_new < u_hi), u_new, u_mid)

    w0 = np.where(is_lift, e0 * d0_f, r0 * ay[:, 0] / (u + rm0))
    w1 = np.where(is_lift, e1 * d1_f, r1 * ay[:, 1] / (u + rm1))
    w2 = np.where(is_lift, e2 * np.sqrt(np.maximum(0.0, 1.0 - s_focal)), ay[:, 2] / u)

    if np.any(is_plane_2d):
        for k in np.flatnonzero(is_plane_2d):
            ki = int(k)
            wk0, wk1, wk2, ins_k = _closest_point_ellipsoid_octant(
                e0, e1, e2, float(ay[ki, 0]), float(ay[ki, 1]), float(ay[ki, 2])
            )
            w0[ki] = wk0
            w1[ki] = wk1
            w2[ki] = wk2
            inside[ki] = ins_k

    dist = np.sqrt((ay[:, 0] - w0) ** 2 + (ay[:, 1] - w1) ** 2 + (ay[:, 2] - w2) ** 2)
    return np.where(inside | is_lift, -dist, dist)


def _sdf_points_capsule_batch(
    pts: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Fast vectorized signed distance of `(N, 3)` points to a capsule."""
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    ba = p2 - p1
    l2 = float(np.dot(ba, ba))
    if l2 <= 1e-12:
        return np.linalg.norm(pts - p1[None, :], axis=1) - float(radius)
    s = np.clip(((pts - p1[None, :]) @ ba) / l2, 0.0, 1.0)
    closest = p1[None, :] + s[:, None] * ba[None, :]
    return np.linalg.norm(pts - closest, axis=1) - float(radius)


# ---------------------------------------------------------------------------
# Collision Primitive & Character Collision Model Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CollisionPrimitive:
    """Single rigid collision primitive rigidly attached to one bone in its bind-local frame."""

    kind: str  # 'capsule', 'round_cone', 'ellipsoid'
    bone_idx: int
    role: str
    label: str
    weight: float = 1.0
    is_axial: bool = False
    # Capsule / Round-Cone fields
    p1_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    p2_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    radius: float = 0.0
    r1: float = 0.0
    r2: float = 0.0
    # Ellipsoid fields
    center_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rot_local: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    radii: np.ndarray = field(default_factory=lambda: np.full(3, 0.03, dtype=np.float64))
    # Precomputed bounding sphere & inscribed sphere approximations in bone-local frame
    bs_center_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bs_radius: float = 0.05
    inscribed_centers_local: np.ndarray = field(default_factory=lambda: np.zeros((1, 3), dtype=np.float64))
    inscribed_radii: np.ndarray = field(default_factory=lambda: np.array([0.03], dtype=np.float64))

    def __post_init__(self) -> None:
        self.p1_local = np.asarray(self.p1_local, dtype=np.float64)
        self.p2_local = np.asarray(self.p2_local, dtype=np.float64)
        self.center_local = np.asarray(self.center_local, dtype=np.float64)
        self.rot_local = np.asarray(self.rot_local, dtype=np.float64)
        self.radii = np.asarray(self.radii, dtype=np.float64)
        self._finalize_caches()

    def _finalize_caches(self) -> None:
        if self.kind == "capsule":
            mid = 0.5 * (self.p1_local + self.p2_local)
            half_l = 0.5 * float(np.linalg.norm(self.p2_local - self.p1_local))
            self.center_local = mid
            self.bs_center_local = mid
            self.bs_radius = half_l + float(self.radius)
            # 3 inscribed spheres along capsule segment: endpoints + midpoint
            self.inscribed_centers_local = np.stack(
                [self.p1_local, mid, self.p2_local], axis=0
            )
            self.inscribed_radii = np.full(3, float(self.radius), dtype=np.float64)
        elif self.kind == "round_cone":
            mid = 0.5 * (self.p1_local + self.p2_local)
            half_l = 0.5 * float(np.linalg.norm(self.p2_local - self.p1_local))
            self.center_local = mid
            self.bs_center_local = mid
            self.bs_radius = half_l + max(float(self.r1), float(self.r2))
            self.inscribed_centers_local = np.stack(
                [self.p1_local, mid, self.p2_local], axis=0
            )
            self.inscribed_radii = np.array(
                [float(self.r1), 0.5 * (float(self.r1) + float(self.r2)), float(self.r2)],
                dtype=np.float64,
            )
        elif self.kind == "ellipsoid":
            self.bs_center_local = self.center_local.copy()
            self.bs_radius = float(np.max(self.radii))
            # 3 inscribed spheres along major axis so thin hands/palms retain thin palm thickness
            order = np.argsort(self.radii)[::-1]
            a1 = float(self.radii[order[0]])
            a3 = float(self.radii[order[2]])
            q1 = self.rot_local[:, order[0]]
            d_off = 0.65 * max(0.0, a1 - a3)
            if d_off > 1e-4:
                r_end = max(0.70 * a3, a3 * math.sqrt(max(0.25, 1.0 - (d_off / max(a1, 1e-6)) ** 2)))
                self.inscribed_centers_local = np.stack(
                    [self.center_local - d_off * q1, self.center_local, self.center_local + d_off * q1],
                    axis=0,
                )
                self.inscribed_radii = np.array([r_end, a3, r_end], dtype=np.float64)
            else:
                self.inscribed_centers_local = self.center_local[None, :].copy()
                self.inscribed_radii = np.array([a3], dtype=np.float64)
        else:
            raise ValueError(f"Unknown CollisionPrimitive kind: {self.kind!r}")

    def support_radius_local(self, u_local: np.ndarray) -> float:
        """Exact directional surface support radius from `center_local` along unit vector `u_local`."""
        u = np.asarray(u_local, dtype=np.float64)
        un = float(np.linalg.norm(u))
        if un <= 1e-12:
            return float(self.bs_radius)
        u = u / un
        if self.kind == "ellipsoid":
            v = self.rot_local.T @ u
            return float(np.linalg.norm(self.radii * v))
        if self.kind == "round_cone":
            c = self.center_local
            return float(
                max(
                    float(np.dot(self.p1_local - c, u)) + self.r1,
                    float(np.dot(self.p2_local - c, u)) + self.r2,
                )
            )
        # Capsule: radial cross-section for tubular limbs (or full convex hull if queried)
        return float(self.radius)

    def to_summary_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "label": self.label,
            "role": self.role,
            "bone_idx": int(self.bone_idx),
            "kind": self.kind,
            "weight": round(float(self.weight), 3),
            "is_axial": bool(self.is_axial),
        }
        if self.kind == "capsule":
            d["length_m"] = round(float(np.linalg.norm(self.p2_local - self.p1_local)), 4)
            d["radius_m"] = round(float(self.radius), 4)
        elif self.kind == "round_cone":
            d["length_m"] = round(float(np.linalg.norm(self.p2_local - self.p1_local)), 4)
            d["r1_m"] = round(float(self.r1), 4)
            d["r2_m"] = round(float(self.r2), 4)
        else:
            d["radii_m"] = [round(float(x), 4) for x in self.radii]
            d["center_local_m"] = [round(float(x), 4) for x in self.center_local]
        return d


@dataclass
class CollisionPair:
    """Active self-collision primitive pair with rest-pose baseline clearance calibration."""

    idx_a: int
    idx_b: int
    phi_floor: float
    weight: float
    is_limb_vs_axial: bool
    role_a: str
    role_b: str
    is_hard_core: bool = True


@dataclass
class CharacterCollisionModel:
    """Auto-fitted zero-config collision rig for any humanoid character."""

    names: list[str]
    parents: list[int]
    bidx: dict[str, int]
    height: float
    fwd: np.ndarray
    left: np.ndarray
    up: np.ndarray
    primitives: list[CollisionPrimitive]
    role_to_prim_indices: dict[str, list[int]]
    pairs: list[CollisionPair]
    head_center_local: np.ndarray
    left_hand_center_local: np.ndarray
    right_hand_center_local: np.ndarray
    has_mesh: bool
    fit_time_ms: float
    n_orphans_rejected: int = 0
    skirt_detected: bool = False

    def report(self) -> dict[str, Any]:
        """Return a clean human-readable JSON-serializable summary of fitted primitives."""
        by_kind: dict[str, int] = {}
        for p in self.primitives:
            by_kind[p.kind] = by_kind.get(p.kind, 0) + 1
        return {
            "has_mesh": bool(self.has_mesh),
            "height_m": round(float(self.height), 4),
            "fit_time_ms": round(float(self.fit_time_ms), 2),
            "num_primitives": len(self.primitives),
            "num_pairs": len(self.pairs),
            "by_kind": by_kind,
            "skirt_detected": bool(self.skirt_detected),
            "n_orphans_rejected": int(self.n_orphans_rejected),
            "head_lobes": len(self.role_to_prim_indices.get("Head", [])),
            "spine2_lobes": len(self.role_to_prim_indices.get("Spine2", [])),
            "primitives": [p.to_summary_dict() for p in self.primitives],
        }


# ---------------------------------------------------------------------------
# Unified Pair Evaluation (World-Space Exact SDFs)
# ---------------------------------------------------------------------------


def eval_primitive_pair_sdf(
    prim_a: CollisionPrimitive,
    pos_a: np.ndarray,
    rot_a: np.ndarray,
    prim_b: CollisionPrimitive,
    pos_b: np.ndarray,
    rot_b: np.ndarray,
) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Evaluate exact differentiable SDF contact term(s) between two world-posed primitives.

    Returns a list of `(phi, c_a_world, c_b_world, n_w_B_to_A, sub_weight)` tuples:
      - Capsule vs Capsule: 1 exact Ericson segment-segment contact (`sub_weight = 1.0`).
      - Any primitive A vs Ellipsoid/Round-Cone B: `K_s` inscribed spheres of A against exact
        Eberly Ellipsoid or closed-form Round-Cone B (`sub_weight = 1.0` each for independent
        wrist/elbow or heel/fingertip torque!).
      - Ellipsoid A vs Ellipsoid B (e.g. LeftHand vs RightHand): symmetric evaluation of A's
        spheres vs B and B's spheres vs A (`sub_weight = 0.5` each, reversing normal sign cleanly
        so `n_w` ALWAYS points from B toward A and `c_a` is on A, `c_b` is on B!).
    """
    ka, kb = prim_a.kind, prim_b.kind

    # 1. Exact Capsule vs Capsule
    if ka == "capsule" and kb == "capsule":
        a1 = pos_a + rot_a @ prim_a.p1_local
        b1 = pos_a + rot_a @ prim_a.p2_local
        a2 = pos_b + rot_b @ prim_b.p1_local
        b2 = pos_b + rot_b @ prim_b.p2_local
        phi, ca, cb, nw = sdf_capsule_capsule(a1, b1, prim_a.radius, a2, b2, prim_b.radius)
        return [(phi, ca, cb, nw, 1.0)]

    # 2. Any A vs Ellipsoid B
    if kb == "ellipsoid":
        cb_w = pos_b + rot_b @ prim_b.center_local
        rb_w = rot_b @ prim_b.rot_local
        # Symmetric evaluation when BOTH are ellipsoids (e.g. LeftHand vs RightHand)
        if ka == "ellipsoid":
            ca_w = pos_a + rot_a @ prim_a.center_local
            ra_w = rot_a @ prim_a.rot_local
            out: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []
            # A's inscribed spheres vs B ellipsoid
            ctrs_a = pos_a[None, :] + prim_a.inscribed_centers_local @ rot_a.T
            for k in range(len(ctrs_a)):
                phi, c_a, c_b, nw = sdf_sphere_ellipsoid(ctrs_a[k], float(prim_a.inscribed_radii[k]), cb_w, rb_w, prim_b.radii)
                out.append((phi, c_a, c_b, nw, 0.5))
            # B's inscribed spheres vs A ellipsoid (flip c_a/c_b and negate normal so n_w points B -> A!)
            ctrs_b = pos_b[None, :] + prim_b.inscribed_centers_local @ rot_b.T
            for k in range(len(ctrs_b)):
                phi, c_b_pt, c_a_pt, nw_ab = sdf_sphere_ellipsoid(ctrs_b[k], float(prim_b.inscribed_radii[k]), ca_w, ra_w, prim_a.radii)
                out.append((phi, c_a_pt, c_b_pt, -nw_ab, 0.5))
            return out
        # Capsule or Round-Cone A -> inscribed spheres vs Ellipsoid B
        ctrs_a = pos_a[None, :] + prim_a.inscribed_centers_local @ rot_a.T
        out = []
        for k in range(len(ctrs_a)):
            phi, c_a, c_b, nw = sdf_sphere_ellipsoid(ctrs_a[k], float(prim_a.inscribed_radii[k]), cb_w, rb_w, prim_b.radii)
            out.append((phi, c_a, c_b, nw, 1.0))
        return out

    # 3. Any A vs Round-Cone B (symmetric when BOTH are round-cones!)
    if kb == "round_cone":
        p1_b = pos_b + rot_b @ prim_b.p1_local
        p2_b = pos_b + rot_b @ prim_b.p2_local
        ctrs_a = pos_a[None, :] + prim_a.inscribed_centers_local @ rot_a.T
        if ka == "round_cone":
            p1_a = pos_a + rot_a @ prim_a.p1_local
            p2_a = pos_a + rot_a @ prim_a.p2_local
            ctrs_b = pos_b[None, :] + prim_b.inscribed_centers_local @ rot_b.T
            out = []
            for k in range(len(ctrs_a)):
                phi, c_a, c_b, nw = sdf_sphere_round_cone(ctrs_a[k], float(prim_a.inscribed_radii[k]), p1_b, p2_b, prim_b.r1, prim_b.r2)
                out.append((phi, c_a, c_b, nw, 0.5))
            for k in range(len(ctrs_b)):
                phi, c_b_pt, c_a_pt, nw_ab = sdf_sphere_round_cone(ctrs_b[k], float(prim_b.inscribed_radii[k]), p1_a, p2_a, prim_a.r1, prim_a.r2)
                out.append((phi, c_a_pt, c_b_pt, -nw_ab, 0.5))
            return out
        out = []
        for k in range(len(ctrs_a)):
            phi, c_a, c_b, nw = sdf_sphere_round_cone(ctrs_a[k], float(prim_a.inscribed_radii[k]), p1_b, p2_b, prim_b.r1, prim_b.r2)
            out.append((phi, c_a, c_b, nw, 1.0))
        return out

    # 4. Ellipsoid/Round-Cone A vs Capsule B -> flip and evaluate B's spheres vs A!
    if ka == "ellipsoid" and kb == "capsule":
        ca_w = pos_a + rot_a @ prim_a.center_local
        ra_w = rot_a @ prim_a.rot_local
        ctrs_b = pos_b[None, :] + prim_b.inscribed_centers_local @ rot_b.T
        out = []
        for k in range(len(ctrs_b)):
            phi, c_b_pt, c_a_pt, nw_ab = sdf_sphere_ellipsoid(ctrs_b[k], float(prim_b.inscribed_radii[k]), ca_w, ra_w, prim_a.radii)
            out.append((phi, c_a_pt, c_b_pt, -nw_ab, 1.0))
        return out

    # 5. Round-Cone A vs Capsule B
    p1_a = pos_a + rot_a @ prim_a.p1_local
    p2_a = pos_a + rot_a @ prim_a.p2_local
    ctrs_b = pos_b[None, :] + prim_b.inscribed_centers_local @ rot_b.T
    out = []
    for k in range(len(ctrs_b)):
        phi, c_b_pt, c_a_pt, nw_ab = sdf_sphere_round_cone(ctrs_b[k], float(prim_b.inscribed_radii[k]), p1_a, p2_a, prim_a.r1, prim_a.r2)
        out.append((phi, c_a_pt, c_b_pt, -nw_ab, 1.0))
    return out


# ---------------------------------------------------------------------------
# Component 1: Zero-Config Auto-Fitter (`fit_character_collision_model`)
# ---------------------------------------------------------------------------


def _fit_oriented_ellipsoid_pts(
    pts: np.ndarray,
    mass: np.ndarray,
    h_t: float,
    *,
    box_q: tuple[float, float] = (0.04, 0.96),
    scale_q: float = 0.92,
    min_axis_frac: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit an area-weighted, quantile-enclosed oriented ellipsoid `(c, Q, radii, evals)`."""
    w = np.maximum(np.asarray(mass, dtype=np.float64), 0.0)
    wsum = float(w.sum())
    if wsum <= 1e-18:
        w = np.ones(len(pts), dtype=np.float64)
        wsum = float(len(pts))
    w = w / wsum

    mu = w @ pts
    d = pts - mu[None, :]
    cov = (d * w[:, None]).T @ d
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals[::-1], 1e-14)
    Q = evecs[:, ::-1].copy()
    if float(np.linalg.det(Q)) < 0.0:
        Q[:, 2] *= -1.0

    z = d @ Q
    lo = np.empty(3, dtype=np.float64)
    hi = np.empty(3, dtype=np.float64)
    a0 = np.empty(3, dtype=np.float64)
    min_ax = min_axis_frac * h_t
    for k in range(3):
        qs = _weighted_quantile(z[:, k], w, box_q)
        lo[k], hi[k] = float(qs[0]), float(qs[1])  # type: ignore[index]
        a0[k] = max(0.5 * (hi[k] - lo[k]), min_ax)

    c = mu + Q @ (0.5 * (lo + hi))
    zc = (pts - c[None, :]) @ Q
    r_mah = np.sqrt(np.sum((zc / a0[None, :]) ** 2, axis=1))
    kappa = float(np.clip(_weighted_quantile(r_mah, w, scale_q), 0.85, 1.30))
    radii = np.maximum(kappa * a0, min_ax)
    return c, Q, radii, evals


def _fit_capsule_from_pca(
    pts: np.ndarray,
    mass: np.ndarray,
    h_t: float,
    *,
    q_rad: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a principal-axis capsule `(p1, p2, radius)` to an elongated residual lobe."""
    w = np.maximum(np.asarray(mass, dtype=np.float64), 0.0)
    w = w / max(float(w.sum()), 1e-18)
    mu = w @ pts
    d = pts - mu[None, :]
    cov = (d * w[:, None]).T @ d
    _, evecs = np.linalg.eigh(cov)
    u = evecs[:, 2]  # major principal axis
    s = d @ u
    r_perp = d - np.outer(s, u)
    rho = np.linalg.norm(r_perp, axis=1)
    rad = max(float(_weighted_quantile(rho, w, q_rad)), 0.010 * h_t)
    qs = _weighted_quantile(s, w, (0.04, 0.96))
    s_lo, s_hi = float(qs[0]), float(qs[1])  # type: ignore[index]
    # Inset endpoints by radius so hemispherical caps match true lobe span
    s_a = s_lo + 0.65 * rad
    s_b = s_hi - 0.65 * rad
    if s_b <= s_a + 1e-4:
        mid = 0.5 * (s_lo + s_hi)
        s_a = mid - 0.005 * h_t
        s_b = mid + 0.005 * h_t
    p1 = mu + s_a * u
    p2 = mu + s_b * u
    return p1, p2, rad


def _deterministic_weighted_kmeans(
    pts: np.ndarray,
    weights: np.ndarray,
    k: int,
    anchor_center: np.ndarray,
    iters: int = 8,
) -> np.ndarray:
    """Deterministic farthest-point seeded weighted k-means returning cluster labels `(N,)`."""
    n = len(pts)
    if k <= 1 or n <= k:
        return np.zeros(n, dtype=np.int32)
    # Seed 0: farthest point from core anchor center
    d0 = np.sum((pts - anchor_center[None, :]) ** 2, axis=1)
    seeds = [int(np.argmax(d0))]
    min_d2 = np.sum((pts - pts[seeds[0]][None, :]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        seeds.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((pts - pts[nxt][None, :]) ** 2, axis=1))
    centers = pts[seeds].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        # Assign each point to nearest center
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)  # (N, k)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for ci in range(k):
            m_c = labels == ci
            if np.any(m_c):
                wc = weights[m_c]
                ws = float(wc.sum())
                if ws > 1e-18:
                    centers[ci] = (wc @ pts[m_c]) / ws
                else:
                    centers[ci] = np.mean(pts[m_c], axis=0)
    return labels


def _prim_volume(prim: CollisionPrimitive) -> float:
    """Analytical 3D volume of a collision primitive (used for multi-lobe tightness selection)."""
    if prim.kind == "ellipsoid":
        return (4.0 / 3.0) * math.pi * float(prim.radii[0] * prim.radii[1] * prim.radii[2])
    if prim.kind == "capsule":
        l = float(np.linalg.norm(prim.p2_local - prim.p1_local))
        r = float(prim.radius)
        return math.pi * r * r * l + (4.0 / 3.0) * math.pi * r * r * r
    l = float(np.linalg.norm(prim.p2_local - prim.p1_local))
    r1, r2 = float(prim.r1), float(prim.r2)
    return (math.pi * l / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2) + (2.0 / 3.0) * math.pi * (r1**3 + r2**3)


def _fit_residual_multi_lobes(
    pts_all: np.ndarray,
    area_all: np.ndarray,
    mass_all: np.ndarray,
    core_prim: CollisionPrimitive,
    bone_idx: int,
    role: str,
    h_t: float,
    *,
    k_max: int = 3,
    tau_frac: float = 0.018,
    stop_area_frac: float = 0.05,
    target_cov_frac: float = 0.94,
    bone_pos_world: np.ndarray,
    bone_rot_world: np.ndarray,
    fwd_world: np.ndarray,
    up_world: np.ndarray,
    left_world: np.ndarray | None = None,
    spine2_height: float | None = None,
    shoulder_half_width: float | None = None,
    sec_mask_all: np.ndarray | None = None,
    soften_rear_hanging: bool = False,
) -> list[CollisionPrimitive]:
    """Fit up to `k_max` residual ellipsoids/capsules using coverage + volume-efficiency selection."""
    tot_area = float(area_all.sum())
    if tot_area <= 1e-18 or len(pts_all) < 20:
        return []

    tau_res = tau_frac * h_t
    phi_core = _sdf_points_ellipsoid_batch(pts_all, core_prim.center_local, core_prim.rot_local, core_prim.radii)
    uncov_mask = phi_core > tau_res
    uncov_area = float(area_all[uncov_mask].sum())
    if uncov_area < stop_area_frac * tot_area or int(np.sum(uncov_mask)) < 12:
        return []

    u_pts = pts_all[uncov_mask]
    u_area = area_all[uncov_mask]
    u_mass = mass_all[uncov_mask]
    u_sec = sec_mask_all[uncov_mask] if sec_mask_all is not None else None

    candidates: list[tuple[int, float, float, list[CollisionPrimitive]]] = []

    for k in range(1, k_max + 1):
        labels = _deterministic_weighted_kmeans(u_pts, u_mass, k, core_prim.center_local)
        cand_lobes: list[CollisionPrimitive] = []
        phi_cur = phi_core.copy()

        for ci in range(k):
            cm = labels == ci
            if int(np.sum(cm)) < 8:
                continue
            if float(u_area[cm].sum()) < 0.015 * tot_area:
                continue
            c_pts = u_pts[cm]
            c_mass = u_mass[cm]
            c_el, Q_el, r_el, evals = _fit_oriented_ellipsoid_pts(
                c_pts, c_mass, h_t, box_q=(0.04, 0.96), scale_q=0.90, min_axis_frac=0.008
            )
            elong = math.sqrt(float(evals[0]) / max(float(evals[1]), 1e-10))
            if elong > 2.2:
                p1, p2, rad = _fit_capsule_from_pca(c_pts, c_mass, h_t, q_rad=0.90)
                lobe = CollisionPrimitive(
                    kind="capsule",
                    bone_idx=bone_idx,
                    role=role,
                    label=f"{role}_lobe_{len(cand_lobes) + 1}",
                    weight=1.0,
                    is_axial=True,
                    p1_local=p1,
                    p2_local=p2,
                    radius=rad,
                )
                phi_lobe = _sdf_points_capsule_batch(pts_all, p1, p2, rad)
            else:
                lobe = CollisionPrimitive(
                    kind="ellipsoid",
                    bone_idx=bone_idx,
                    role=role,
                    label=f"{role}_lobe_{len(cand_lobes) + 1}",
                    weight=1.0,
                    is_axial=True,
                    center_local=c_el,
                    rot_local=Q_el,
                    radii=r_el,
                )
                phi_lobe = _sdf_points_ellipsoid_batch(pts_all, c_el, Q_el, r_el)

            # Soften long hanging rear-hemisphere back hair (dynamic cloth/hair yields to arms)
            c_w = bone_pos_world + bone_rot_world @ lobe.center_local
            if soften_rear_hanging:
                if lobe.kind == "capsule":
                    p1_w = bone_pos_world + bone_rot_world @ lobe.p1_local
                    p2_w = bone_pos_world + bone_rot_world @ lobe.p2_local
                    low_h = min(float(p1_w @ up_world), float(p2_w @ up_world)) - lobe.radius
                else:
                    low_h = float(c_w @ up_world) - float(np.max(lobe.radii))
                ref_h = spine2_height if spine2_height is not None else (float(bone_pos_world @ up_world) - 0.05 * h_t)
                core_w = bone_pos_world + bone_rot_world @ core_prim.center_local
                fwd_off = float((c_w - core_w) @ fwd_world)
                if low_h < ref_h and fwd_off < -0.02 * h_t:
                    lobe.weight = 0.35

            # Soften loose torso/collar/capelet/shawl lobes extending laterally into the shoulder span
            if role in TORSO_ROLES and left_world is not None:
                lobe_max_r = float(np.max(lobe.radii)) if lobe.kind == "ellipsoid" else float(lobe.bs_radius)
                lat_center = abs(float((c_w - bone_pos_world) @ left_world))
                lat_extent = lat_center + 0.5 * lobe_max_r
                core_lat_r = core_prim.support_radius_local(bone_rot_world.T @ left_world)
                overlaps_shoulder = (
                    shoulder_half_width is not None
                    and shoulder_half_width > 1e-4
                    and lat_extent > 0.85 * shoulder_half_width
                )
                sec_cloth_lateral = False
                if u_sec is not None:
                    c_area = u_area[cm]
                    sec_frac = float(c_area[u_sec[cm]].sum()) / max(float(c_area.sum()), 1e-18)
                    if sec_frac >= 0.50 and lat_extent > 1.05 * core_lat_r:
                        sec_cloth_lateral = True
                if overlaps_shoulder or sec_cloth_lateral:
                    lobe.weight = min(lobe.weight, 0.22)

            cand_lobes.append(lobe)
            phi_cur = np.minimum(phi_cur, phi_lobe)

        if cand_lobes:
            cov = float(area_all[phi_cur <= tau_res].sum()) / tot_area
            vol = sum(_prim_volume(lb) for lb in cand_lobes)
            candidates.append((k, cov, vol, cand_lobes))

    if not candidates:
        return []

    # Select tightest K: start from K=1, upgrade to larger K if coverage improves meaningfully (> 2.5%)
    # OR if splitting disconnected islands (e.g. twin-tails, left/right hair locks) cuts empty-air volume by > 25%!
    _, best_cov, best_vol, best_lobes = candidates[0]
    for _, cov, vol, lobes in candidates[1:]:
        if cov > best_cov + 0.025:
            best_cov, best_vol, best_lobes = cov, vol, lobes
        elif cov >= best_cov - 0.015 and vol < 0.75 * best_vol:
            best_cov, best_vol, best_lobes = cov, vol, lobes
        elif best_cov < target_cov_frac and cov > best_cov + 0.005:
            best_cov, best_vol, best_lobes = cov, vol, lobes

    # Re-number labels sequentially 1..M
    for idx_lb, lb in enumerate(best_lobes):
        lb.label = f"{role}_lobe_{idx_lb + 1}"
    return best_lobes


def _skeleton_graph_distances(parents: Sequence[int]) -> np.ndarray:
    """Compute all-pairs undirected shortest-path bone graph distances `(J, J)`."""
    n = len(parents)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        pi = int(p)
        if pi >= 0:
            adj[i].append(pi)
            adj[pi].append(i)
    dist = np.full((n, n), 999, dtype=np.int32)
    for src in range(n):
        dist[src, src] = 0
        queue = [src]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            du = dist[src, u] + 1
            for v in adj[u]:
                if du < dist[src, v]:
                    dist[src, v] = du
                    queue.append(v)
    return dist


def _build_collision_pairs(
    primitives: list[CollisionPrimitive],
    parents: Sequence[int],
    rest: np.ndarray,
) -> list[CollisionPair]:
    """Automatically build active collision pairs with topology exclusion & bind-pose calibration."""
    dist_mat = _skeleton_graph_distances(parents)
    n_p = len(primitives)
    pairs: list[CollisionPair] = []

    for i in range(n_p):
        for j in range(i + 1, n_p):
            pi = primitives[i]
            pj = primitives[j]
            if pi.bone_idx == pj.bone_idx:
                continue
            # Exclude axial-vs-axial pairs (torso stack / skull vs chest / cape vs skirt)
            if pi.is_axial and pj.is_axial:
                continue

            d_sk = int(dist_mat[pi.bone_idx, pj.bone_idx])
            role_pair = frozenset({pi.role, pj.role})
            if d_sk <= 2 and role_pair not in CONTRALATERAL_KEEP_PAIRS:
                continue

            # Canonical ordering: whenever limb vs axial, put limb as A and axial body as B
            if pi.is_axial and not pj.is_axial:
                idx_a, idx_b = j, i
                pa, pb = pj, pi
            else:
                idx_a, idx_b = i, j
                pa, pb = pi, pj

            is_limb_vs_axial = (not pa.is_axial) and pb.is_axial
            pair_w = min(float(pa.weight), float(pb.weight))

            # Bind-pose clearance calibration: phi_floor = min(0.0, phi(rest) - 0.002)
            hits = eval_primitive_pair_sdf(
                pa,
                rest[pa.bone_idx, :3, 3],
                rest[pa.bone_idx, :3, :3],
                pb,
                rest[pb.bone_idx, :3, 3],
                rest[pb.bone_idx, :3, :3],
            )
            phi_rest = min(h[0] for h in hits)
            phi_floor = min(0.0, phi_rest - 0.002)

            # Hard-ALM escalation focuses on primary anatomical pairs (all 128 pairs remain enforced by C2 barrier!)
            is_primary_alm = (
                pair_w >= 0.9
                and (
                    (
                        pa.role in ("LeftHand", "RightHand", "LeftForeArm", "RightForeArm")
                        and pb.label in ("Head_core", "Spine2_core", "Spine1", "Spine", "Hips", "Hips_skirt")
                    )
                    or role_pair in CONTRALATERAL_KEEP_PAIRS
                )
            )
            pairs.append(
                CollisionPair(
                    idx_a=idx_a,
                    idx_b=idx_b,
                    phi_floor=phi_floor,
                    weight=pair_w,
                    is_limb_vs_axial=is_limb_vs_axial,
                    role_a=pa.role,
                    role_b=pb.role,
                    is_hard_core=is_primary_alm,
                )
            )
    return pairs


def fit_character_collision_model(
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    rest_tails: np.ndarray | None = None,
    bone_map: Mapping[str, str] | None = None,
) -> CharacterCollisionModel:
    """Zero-config auto-fitter producing tight anatomical + stylized collision primitives.

    Works directly on REACH's canonical NPZ schema `(names, parents, rest, rest_tails, verts, faces,
    weights)` with automatic fallback to conservative anatomical primitives when mesh arrays are
    omitted. Runs in < 100 ms on 32k-vertex anime rigs.
    """
    t0 = time.perf_counter()
    names_l = [str(n) for n in names]
    parents_l = [int(p) for p in parents]
    n_bones = len(names_l)
    rest_arr = np.asarray(rest, dtype=np.float64).copy()
    for bi in range(n_bones):
        rest_arr[bi, :3, :3] = _orthonormalize_rot(rest_arr[bi, :3, :3])
        rest_arr[bi, 3, :] = [0.0, 0.0, 0.0, 1.0]

    tails_arr = (
        np.asarray(rest_tails, dtype=np.float64)
        if rest_tails is not None and len(rest_tails) == n_bones
        else None
    )

    bidx = resolve_humanoid_bones(names_l, bone_map=bone_map)
    if "Hips" not in bidx:
        raise ValueError("Could not resolve 'Hips' bone; supply bone_map.")
    fwd, left, up = detect_rest_basis(rest_arr, bidx)

    # Deduplicate canonical collision roles cleanly (handles 1- and 2-spine VRM rigs)
    two_spine_chest = (
        "Spine1" in bidx
        and "Spine2" in bidx
        and bidx["Spine1"] == bidx["Spine2"]
        and bidx.get("Spine") != bidx["Spine1"]
    )
    one_spine = (
        "Spine" in bidx
        and bidx.get("Spine1") == bidx["Spine"]
        and bidx.get("Spine2") == bidx["Spine"]
    )
    col_roles: list[str] = []
    col_bone_to_idx: dict[int, int] = {}
    col_role_to_bone: dict[str, int] = {}
    for role in CANONICAL_COLLISION_ROLES:
        if one_spine and role in ("Spine1", "Spine2"):
            continue
        if two_spine_chest and role == "Spine1":
            continue
        bi = bidx.get(role)
        if bi is not None and bi not in col_bone_to_idx:
            col_bone_to_idx[bi] = len(col_roles)
            col_roles.append(role)
            col_role_to_bone[role] = bi
    n_col = len(col_roles)

    # Children lookup for fallback bone directions
    children_of: list[list[int]] = [[] for _ in range(n_bones)]
    for i, p in enumerate(parents_l):
        if p >= 0:
            children_of[p].append(i)

    # Skeleton AABB over canonical bones + tails (for orphan rejection and fallback height)
    skel_pts = [rest_arr[bi, :3, 3] for bi in set(bidx.values())]
    if tails_arr is not None:
        for role in ("Head", "LeftToeBase", "RightToeBase", "LeftHand", "RightHand"):
            bi = bidx.get(role)
            if bi is not None:
                v = tails_arr[bi]
                if np.all(np.isfinite(v)) and float(np.linalg.norm(v - rest_arr[bi, :3, 3])) < 0.8:
                    skel_pts.append(v)
    skel_pts_arr = np.stack(skel_pts, axis=0)
    skel_min = skel_pts_arr.min(axis=0)
    skel_max = skel_pts_arr.max(axis=0)
    skel_proj_up = skel_pts_arr @ up
    h_skel = max(float(skel_proj_up.max() - skel_proj_up.min()), 0.25)
    # If Head tail was absent, add ~12% cranial crown above Head joint
    if tails_arr is None and "Head" in bidx:
        h_skel *= 1.12

    has_mesh = verts is not None and weights is not None and len(verts) > 0 and len(weights) == len(verts)
    n_orphans_rejected = 0
    skirt_detected = False

    if has_mesh:
        v_arr = np.asarray(verts, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)
        f_arr = np.asarray(faces, dtype=np.int32) if faces is not None and len(faces) > 0 else None

        # Guard against export_canonical_npz.py:120 bone-0 orphan fallback
        d_out = np.linalg.norm(
            np.maximum(0.0, skel_min[None, :] - v_arr) + np.maximum(0.0, v_arr - skel_max[None, :]),
            axis=1,
        )
        orphan_mask = (w_arr[:, 0] > 0.999) & (d_out > 0.25 * h_skel)
        n_orphans_rejected = int(np.sum(orphan_mask))

        # Character height h_t from non-orphan vertices
        valid_v = v_arr[~orphan_mask] if n_orphans_rejected < len(v_arr) else v_arr
        v_up = valid_v @ up
        h_t = max(float(np.percentile(v_up, 99.8) - np.percentile(v_up, 0.2)), h_skel * 0.85, 0.25)

        # Voronoi/barycentric per-vertex surface area A_v
        if f_arr is not None and len(f_arr) > 0:
            v0 = v_arr[f_arr[:, 0]]
            v1 = v_arr[f_arr[:, 1]]
            v2 = v_arr[f_arr[:, 2]]
            tri_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            vert_area = np.zeros(len(v_arr), dtype=np.float64)
            third = tri_area / 3.0
            np.add.at(vert_area, f_arr[:, 0], third)
            np.add.at(vert_area, f_arr[:, 1], third)
            np.add.at(vert_area, f_arr[:, 2], third)
            pos_a = vert_area > 0.0
            mean_a = float(np.mean(vert_area[pos_a])) if np.any(pos_a) else 1.0
            vert_area = np.where(pos_a, vert_area, 1e-6 * mean_a)
        else:
            vert_area = np.ones(len(v_arr), dtype=np.float64)

        # Hierarchical weight collapse of ALL non-canonical bones up `parents` onto canonical set
        c_mat = np.zeros((n_bones, n_col), dtype=np.float64)
        primary_bones = set(col_bone_to_idx.keys())
        for aux_r in ("Neck", "LeftShoulder", "RightShoulder", "LeftToeBase", "RightToeBase"):
            if aux_r in bidx:
                primary_bones.add(bidx[aux_r])
        sec_bone_vec = np.zeros(n_bones, dtype=np.float64)
        hips_col_idx = col_bone_to_idx[bidx["Hips"]]
        for j in range(n_bones):
            if j not in primary_bones:
                sec_bone_vec[j] = 1.0
            cur = j
            while cur >= 0 and cur not in col_bone_to_idx:
                cur = parents_l[cur]
            dst = col_bone_to_idx[cur] if cur >= 0 else hips_col_idx
            c_mat[j, dst] = 1.0

        w_col = w_arr @ c_mat  # (V, n_col)
        if n_orphans_rejected > 0:
            w_col[orphan_mask, :] = 0.0
        is_secondary = (w_arr @ sec_bone_vec) > 0.35
    else:
        h_t = h_skel
        v_arr = None
        vert_area = None
        w_col = None
        is_secondary = None

    def _bone_segment_local(role: str, bi: int) -> tuple[np.ndarray, float]:
        """Return `(unit_axis_local, length_m)` of bone `bi` in its own bind-local frame."""
        R_b = rest_arr[bi, :3, :3]
        p_b = rest_arr[bi, :3, 3]
        v_w: np.ndarray | None = None
        if role in ("LeftFoot", "RightFoot"):
            side = "Left" if role.startswith("Left") else "Right"
            toe_bi = bidx.get(f"{side}ToeBase")
            if toe_bi is not None:
                # Extend to toe tail if available (captures full foot length from ankle to toes)
                if tails_arr is not None and float(np.linalg.norm(tails_arr[toe_bi] - rest_arr[toe_bi, :3, 3])) > 1e-4:
                    v_w = tails_arr[toe_bi] - p_b
                else:
                    v_w = (rest_arr[toe_bi, :3, 3] - p_b) * 1.45
        if v_w is None:
            child_r = _LIMB_DISTAL_CHILD.get(role)
            if child_r and child_r in bidx:
                cand = rest_arr[bidx[child_r], :3, 3] - p_b
                if float(np.linalg.norm(cand)) > 1e-5:
                    v_w = cand
        if v_w is None and tails_arr is not None:
            cand = tails_arr[bi] - p_b
            if float(np.linalg.norm(cand)) > 1e-5:
                v_w = cand
        if v_w is None and children_of[bi]:
            c_mean = np.mean([rest_arr[c, :3, 3] for c in children_of[bi]], axis=0)
            cand = c_mean - p_b
            if float(np.linalg.norm(cand)) > 1e-5:
                v_w = cand
        if v_w is None:
            if "Arm" in role or "Hand" in role:
                v_w = (+1.0 if role.startswith("Left") else -1.0) * left * (0.14 * h_t)
            elif "Foot" in role:
                v_w = fwd * (0.12 * h_t)
            elif "Leg" in role:
                v_w = -up * (0.22 * h_t)
            else:
                v_w = up * (0.12 * h_t)
        v_loc = R_b.T @ v_w
        length = float(np.linalg.norm(v_loc))
        if length < 1e-5:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64), 0.10 * h_t
        return v_loc / length, length

    def _fallback_primitive(role: str, bi: int) -> CollisionPrimitive:
        """Conservative anatomical primitive estimated purely from skeleton rest/rest_tails."""
        R_b = rest_arr[bi, :3, :3]
        u_loc, length = _bone_segment_local(role, bi)
        is_ax = role in AXIAL_ROLES
        if role in TUBULAR_LIMB_ROLES:
            r_map = {
                "LeftArm": 0.030, "RightArm": 0.030,
                "LeftForeArm": 0.025, "RightForeArm": 0.025,
                "LeftUpLeg": 0.048, "RightUpLeg": 0.048,
                "LeftLeg": 0.034, "RightLeg": 0.034,
                "LeftFoot": 0.028, "RightFoot": 0.028,
            }
            rad = r_map.get(role, 0.030) * h_t
            return CollisionPrimitive(
                kind="capsule",
                bone_idx=bi,
                role=role,
                label=role,
                weight=1.0,
                is_axial=False,
                p1_local=0.10 * length * u_loc,
                p2_local=0.90 * length * u_loc,
                radius=rad,
            )
        if role in HAND_ROLES:
            side = "Left" if role.startswith("Left") else "Right"
            knucks = [bidx[f"{side}Hand{f}1"] for f in ("Index", "Middle", "Ring", "Pinky") if f"{side}Hand{f}1" in bidx]
            if knucks:
                k_mean = np.mean([rest_arr[k, :3, 3] for k in knucks], axis=0)
                v_palm = R_b.T @ (k_mean - rest_arr[bi, :3, 3])
                pl = max(float(np.linalg.norm(v_palm)), 0.03 * h_t)
                q1 = v_palm / pl
                center = 0.65 * v_palm
            else:
                q1 = u_loc
                pl = max(length, 0.06 * h_t)
                center = 0.45 * pl * q1
            q2_w = fwd
            q2 = R_b.T @ q2_w
            q2 = q2 - float(np.dot(q2, q1)) * q1
            q2 = _unit_vec(q2, _arbitrary_perp(q1))
            q3 = np.cross(q1, q2)
            Q_h = _orthonormalize_rot(np.column_stack([q1, q2, q3]))
            return CollisionPrimitive(
                kind="ellipsoid",
                bone_idx=bi,
                role=role,
                label=role,
                weight=1.0,
                is_axial=False,
                center_local=center,
                rot_local=Q_h,
                radii=np.array([max(0.75 * pl, 0.042 * h_t), 0.024 * h_t, 0.011 * h_t], dtype=np.float64),
            )
        if role == "Head":
            c_loc = 0.50 * length * u_loc if tails_arr is not None else (R_b.T @ (0.065 * h_t * up))
            Q_loc = _orthonormalize_rot(R_b.T @ np.column_stack([left, up, fwd]))
            return CollisionPrimitive(
                kind="ellipsoid",
                bone_idx=bi,
                role=role,
                label="Head_core",
                weight=1.0,
                is_axial=True,
                center_local=c_loc,
                rot_local=Q_loc,
                radii=np.array([0.055 * h_t, 0.068 * h_t, 0.062 * h_t], dtype=np.float64),
            )
        # Torso / Hips fallback ellipsoid
        Q_loc = _orthonormalize_rot(R_b.T @ np.column_stack([left, up, fwd]))
        if role == "Hips":
            radii = np.array([0.095 * h_t, 0.068 * h_t, 0.068 * h_t], dtype=np.float64)
            c_loc = np.zeros(3, dtype=np.float64)
        else:
            radii = np.array([0.092 * h_t, 0.070 * h_t, 0.062 * h_t], dtype=np.float64)
            c_loc = 0.45 * length * u_loc
        return CollisionPrimitive(
            kind="ellipsoid",
            bone_idx=bi,
            role=role,
            label=f"{role}_core" if role == "Spine2" else role,
            weight=1.0,
            is_axial=is_ax,
            center_local=c_loc,
            rot_local=Q_loc,
            radii=radii,
        )

    primitives: list[CollisionPrimitive] = []
    role_to_prim_indices: dict[str, list[int]] = {}
    spine2_height = float(rest_arr[bidx["Spine2"], :3, 3] @ up) if "Spine2" in bidx else None
    shoulder_half_width: float | None = None
    if "LeftArm" in bidx and "RightArm" in bidx:
        sh_span = abs(float((rest_arr[bidx["LeftArm"], :3, 3] - rest_arr[bidx["RightArm"], :3, 3]) @ left))
        if sh_span > 1e-4:
            shoulder_half_width = 0.5 * sh_span

    for c_idx, role in enumerate(col_roles):
        bi = col_role_to_bone[role]
        R_b = rest_arr[bi, :3, :3]
        p_b = rest_arr[bi, :3, 3]

        if not has_mesh or w_col is None or v_arr is None or vert_area is None or is_secondary is None:
            prim = _fallback_primitive(role, bi)
            role_to_prim_indices[role] = [len(primitives)]
            primitives.append(prim)
            continue

        # Support vertex set I_b = {v : W_col[v, b] >= 0.50} (fallback argmax if < 16)
        wb = w_col[:, c_idx]
        sel = wb >= 0.50
        if int(np.sum(sel)) < 16:
            row_max = w_col.max(axis=1)
            sel = (w_col.argmax(axis=1) == c_idx) & (row_max > 0.05)
        ids = np.flatnonzero(sel)
        if len(ids) < 8:
            prim = _fallback_primitive(role, bi)
            role_to_prim_indices[role] = [len(primitives)]
            primitives.append(prim)
            continue

        y_loc = (v_arr[ids] - p_b[None, :]) @ R_b
        area_b = vert_area[ids]
        wb_b = wb[ids]
        mass_b = area_b * wb_b
        if float(mass_b.sum()) <= 1e-18:
            mass_b = np.ones(len(ids), dtype=np.float64)
        sec_b = is_secondary[ids]

        # ---- A. Tubular Limbs -> Seam-Trimmed Capsule or Tapered Round-Cone ----
        if role in TUBULAR_LIMB_ROLES:
            u_b, L_b = _bone_segment_local(role, bi)
            s_v = y_loc @ u_b
            # For feet, ensure L_b covers true toe tip span
            if role in ("LeftFoot", "RightFoot"):
                s95 = float(_weighted_quantile(s_v, mass_b, 0.95))
                if s95 > L_b:
                    L_b = s95
            r_perp = y_loc - np.outer(s_v, u_b)

            trim = (s_v >= 0.10 * L_b) & (s_v <= 0.90 * L_b) & (wb_b >= 0.65)
            if int(np.sum(trim)) < 12:
                trim = (s_v >= 0.05 * L_b) & (s_v <= 0.95 * L_b)
            if int(np.sum(trim)) < 8:
                trim = np.ones(len(ids), dtype=bool)

            m_trim = mass_b[trim]
            m_trim_n = m_trim / max(float(m_trim.sum()), 1e-18)
            r_perp_mean = m_trim_n @ r_perp[trim]
            rho_trim = np.linalg.norm(r_perp[trim] - r_perp_mean[None, :], axis=1)
            s_trim = s_v[trim]

            # Taper check: proximal vs distal halves
            s_mid = 0.5 * L_b
            prox = s_trim <= s_mid
            dist = s_trim > s_mid
            min_rad = 0.010 * h_t
            if int(np.sum(prox)) >= 6 and int(np.sum(dist)) >= 6:
                r1 = max(float(_weighted_quantile(rho_trim[prox], m_trim[prox], 0.93)), min_rad)
                r2 = max(float(_weighted_quantile(rho_trim[dist], m_trim[dist], 0.93)), min_rad)
            else:
                r_all = max(float(_weighted_quantile(rho_trim, m_trim, 0.93)), min_rad)
                r1 = r2 = r_all

            s_q = _weighted_quantile(s_v, mass_b, (0.05, 0.95))
            s_lo, s_hi = float(s_q[0]), float(s_q[1])  # type: ignore[index]
            s_a = min(max(0.0, s_lo + 0.5 * r1), 0.45 * L_b)
            s_b = max(min(L_b, s_hi - 0.5 * r2), 0.55 * L_b)
            if s_b <= s_a + 1e-4:
                s_a, s_b = 0.25 * L_b, 0.75 * L_b

            p1 = s_a * u_b + r_perp_mean
            p2 = s_b * u_b + r_perp_mean
            taper_ratio = max(r1, r2) / max(min(r1, r2), 1e-6)
            if taper_ratio > 1.25 and abs(r1 - r2) < 0.90 * (s_b - s_a):
                prim = CollisionPrimitive(
                    kind="round_cone",
                    bone_idx=bi,
                    role=role,
                    label=role,
                    weight=1.0,
                    is_axial=False,
                    p1_local=p1,
                    p2_local=p2,
                    r1=r1,
                    r2=r2,
                )
            else:
                r_cap = max(float(_weighted_quantile(rho_trim, m_trim, 0.93)), min_rad)
                prim = CollisionPrimitive(
                    kind="capsule",
                    bone_idx=bi,
                    role=role,
                    label=role,
                    weight=1.0,
                    is_axial=False,
                    p1_local=p1,
                    p2_local=p2,
                    radius=r_cap,
                )
            role_to_prim_indices[role] = [len(primitives)]
            primitives.append(prim)

        # ---- B. Hands -> Thin Oriented Ellipsoid ----
        elif role in HAND_ROLES:
            c_h, Q_h, rad_h, _ = _fit_oriented_ellipsoid_pts(
                y_loc, mass_b, h_t, box_q=(0.04, 0.96), scale_q=0.92, min_axis_frac=0.008
            )
            prim = CollisionPrimitive(
                kind="ellipsoid",
                bone_idx=bi,
                role=role,
                label=role,
                weight=1.0,
                is_axial=False,
                center_local=c_h,
                rot_local=Q_h,
                radii=rad_h,
            )
            role_to_prim_indices[role] = [len(primitives)]
            primitives.append(prim)

        # ---- C. Torso (`Spine`, `Spine1`, `Spine2` + optional residual lobes on `Spine2`) ----
        elif role in TORSO_ROLES:
            if role == "Spine2":
                core_m = ~sec_b
                if int(np.sum(core_m)) >= 32:
                    c_t, Q_t, rad_t, _ = _fit_oriented_ellipsoid_pts(
                        y_loc[core_m], mass_b[core_m], h_t, box_q=(0.04, 0.96), scale_q=0.92
                    )
                else:
                    c_t, Q_t, rad_t, _ = _fit_oriented_ellipsoid_pts(
                        y_loc, mass_b, h_t, box_q=(0.04, 0.96), scale_q=0.92
                    )
                core_p = CollisionPrimitive(
                    kind="ellipsoid",
                    bone_idx=bi,
                    role=role,
                    label="Spine2_core",
                    weight=1.0,
                    is_axial=True,
                    center_local=c_t,
                    rot_local=Q_t,
                    radii=rad_t,
                )
                idx_list = [len(primitives)]
                primitives.append(core_p)
                lobes = _fit_residual_multi_lobes(
                    y_loc,
                    area_b,
                    mass_b,
                    core_p,
                    bi,
                    role,
                    h_t,
                    k_max=2,
                    tau_frac=0.020,
                    stop_area_frac=0.06,
                    target_cov_frac=0.93,
                    bone_pos_world=p_b,
                    bone_rot_world=R_b,
                    fwd_world=fwd,
                    up_world=up,
                    left_world=left,
                    spine2_height=spine2_height,
                    shoulder_half_width=shoulder_half_width,
                    sec_mask_all=sec_b,
                    soften_rear_hanging=True,
                )
                for lb in lobes:
                    idx_list.append(len(primitives))
                    primitives.append(lb)
                role_to_prim_indices[role] = idx_list
            else:
                c_t, Q_t, rad_t, _ = _fit_oriented_ellipsoid_pts(
                    y_loc, mass_b, h_t, box_q=(0.04, 0.96), scale_q=0.92
                )
                prim = CollisionPrimitive(
                    kind="ellipsoid",
                    bone_idx=bi,
                    role=role,
                    label=role,
                    weight=1.0,
                    is_axial=True,
                    center_local=c_t,
                    rot_local=Q_t,
                    radii=rad_t,
                )
                role_to_prim_indices[role] = [len(primitives)]
                primitives.append(prim)

        # ---- D. Hips / Flared Skirt / Coat -> Flared Round-Cone vs Oriented Ellipsoid ----
        elif role == "Hips":
            u_up_loc = _unit_vec(R_b.T @ up, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            h_v = y_loc @ u_up_loc
            r_horiz = y_loc - np.outer(h_v, u_up_loc)
            m_n = mass_b / max(float(mass_b.sum()), 1e-18)
            c_horiz = m_n @ r_horiz
            rho_v = np.linalg.norm(r_horiz - c_horiz[None, :], axis=1)

            h_q = _weighted_quantile(h_v, mass_b, (0.04, 0.96))
            h_bot, h_top = float(h_q[0]), float(h_q[1])  # type: ignore[index]
            span = h_top - h_bot

            upper_m = h_v >= h_top - 0.35 * span
            lower_m = h_v <= h_bot + 0.35 * span
            r_top = float(_weighted_quantile(rho_v[upper_m], mass_b[upper_m], 0.95)) if np.any(upper_m) else 0.0
            r_bot = float(_weighted_quantile(rho_v[lower_m], mass_b[lower_m], 0.95)) if np.any(lower_m) else 0.0

            if r_top > 1e-4 and r_bot > 1.22 * r_top and span > 0.10 * h_t:
                skirt_detected = True
                z1 = h_top - 0.30 * r_top
                z2 = h_bot + 0.30 * r_bot
                # Ensure valid non-degenerate flared round-cone (|z1 - z2| > |r_bot - r_top| / 0.92)
                min_len = max(0.03 * h_t, abs(r_bot - r_top) / 0.90)
                if (z1 - z2) < min_len:
                    mid_z = 0.5 * (h_top + h_bot)
                    z1 = mid_z + 0.5 * min_len
                    z2 = mid_z - 0.5 * min_len
                prim = CollisionPrimitive(
                    kind="round_cone",
                    bone_idx=bi,
                    role=role,
                    label="Hips_skirt",
                    weight=1.0,
                    is_axial=True,
                    p1_local=c_horiz + z1 * u_up_loc,
                    p2_local=c_horiz + z2 * u_up_loc,
                    r1=r_top,
                    r2=r_bot,
                )
            else:
                c_hp, Q_hp, rad_hp, _ = _fit_oriented_ellipsoid_pts(
                    y_loc, mass_b, h_t, box_q=(0.04, 0.96), scale_q=0.92
                )
                prim = CollisionPrimitive(
                    kind="ellipsoid",
                    bone_idx=bi,
                    role=role,
                    label="Hips",
                    weight=1.0,
                    is_axial=True,
                    center_local=c_hp,
                    rot_local=Q_hp,
                    radii=rad_hp,
                )
            role_to_prim_indices[role] = [len(primitives)]
            primitives.append(prim)

        # ---- E. Head + Bulky Anime Hair -> Weiszfeld Core Cranial Ellipsoid + Multi-Lobe ----
        elif role == "Head":
            core_m = ~sec_b
            if int(np.sum(core_m)) >= 32:
                pts_cand = y_loc[core_m]
                mass_cand = mass_b[core_m]
            else:
                pts_cand = y_loc
                mass_cand = mass_b

            # Weiszfeld geometric-median outlier guard (defeats baked ponytails / long pointed ears / hats!)
            med = _weiszfeld_median(pts_cand, mass_cand, iters=5)
            d_med = np.linalg.norm(pts_cand - med[None, :], axis=1)
            dq = _weighted_quantile(d_med, mass_cand, (0.50, 0.82, 0.95))
            d50, d82, d95 = float(dq[0]), float(dq[1]), float(dq[2])  # type: ignore[index]
            if int(np.sum(core_m)) < 32 or (d50 > 1e-4 and d95 > 1.45 * d50):
                in_core = d_med <= max(d82, 1e-4)
                pts_core = pts_cand[in_core]
                mass_core = mass_cand[in_core]
            else:
                pts_core = pts_cand
                mass_core = mass_cand

            c0, Q0, rad0, _ = _fit_oriented_ellipsoid_pts(
                pts_core, mass_core, h_t, box_q=(0.04, 0.96), scale_q=0.90, min_axis_frac=0.012
            )
            core_head = CollisionPrimitive(
                kind="ellipsoid",
                bone_idx=bi,
                role="Head",
                label="Head_core",
                weight=1.0,
                is_axial=True,
                center_local=c0,
                rot_local=Q0,
                radii=rad0,
            )
            idx_list = [len(primitives)]
            primitives.append(core_head)

            lobes = _fit_residual_multi_lobes(
                y_loc,
                area_b,
                mass_b,
                core_head,
                bi,
                "Head",
                h_t,
                k_max=3,
                tau_frac=0.018,
                stop_area_frac=0.05,
                target_cov_frac=0.94,
                bone_pos_world=p_b,
                bone_rot_world=R_b,
                fwd_world=fwd,
                up_world=up,
                spine2_height=spine2_height,
                soften_rear_hanging=True,
            )
            for lb in lobes:
                idx_list.append(len(primitives))
                primitives.append(lb)
            role_to_prim_indices["Head"] = idx_list

    # Extract semantic landmark centers (Head* cranial center, L/R Hand* palm centers)
    if "Head" in role_to_prim_indices:
        head_center_local = primitives[role_to_prim_indices["Head"][0]].center_local.copy()
    else:
        head_center_local = np.zeros(3, dtype=np.float64)

    if "LeftHand" in role_to_prim_indices:
        left_hand_center_local = primitives[role_to_prim_indices["LeftHand"][0]].center_local.copy()
    else:
        left_hand_center_local = np.zeros(3, dtype=np.float64)

    if "RightHand" in role_to_prim_indices:
        right_hand_center_local = primitives[role_to_prim_indices["RightHand"][0]].center_local.copy()
    else:
        right_hand_center_local = np.zeros(3, dtype=np.float64)

    # Automatic collision-pair list + bind-pose clearance calibration
    pairs = _build_collision_pairs(primitives, parents_l, rest_arr)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    return CharacterCollisionModel(
        names=names_l,
        parents=parents_l,
        bidx=bidx,
        height=h_t,
        fwd=fwd,
        left=left,
        up=up,
        primitives=primitives,
        role_to_prim_indices=role_to_prim_indices,
        pairs=pairs,
        head_center_local=head_center_local,
        left_hand_center_local=left_hand_center_local,
        right_hand_center_local=right_hand_center_local,
        has_mesh=has_mesh,
        fit_time_ms=fit_ms,
        n_orphans_rejected=n_orphans_rejected,
        skirt_detected=skirt_detected,
    )


# ---------------------------------------------------------------------------
# Component 3: Zero-Training Sparse Interaction Mesh & `GeometryGuidance` Hook
# ---------------------------------------------------------------------------


@dataclass
class GeometryGuidanceConfig:
    """Hyperparameters for REACH Stage-3 Interaction Mesh & Collision Clearance Guidance."""

    # Relative objective weights (height-normalized so one set works from 0.5 m fairy to 2.5 m ogre)
    w_im: float = 2.4              # Sparse Interaction Mesh Laplacian weight
    w_pen: float = 380.0           # C2 collision penetration barrier weight
    w_ord: float = 720.0           # SAIG hemisphere ordering weight (beats inverted SDF inside skull!)
    w_forearm_roll: float = 4.0    # Forearm pronation stability vs collision-lever-arm snap (exact SE(3)-invariant)
    enable_im: bool = True
    enable_collision: bool = True
    enable_ordering: bool = True
    enable_reach_projection: bool = True
    enable_hard_alm: bool = True   # Fixed-length core non-penetration inequalities for multi-outer ALM

    # KinRef-style asymmetric axial damping (0.15 = hands route around head/torso with minimal recoil)
    gamma_axial: float = 0.15

    # Axial posture stiffness overrides passed to solve_wholebody_ik via axial_stiffness_scale()
    axial_stiffness_spine: float = 1.4
    axial_stiffness_chest: float = 1.6
    axial_stiffness_neck: float = 2.0
    axial_stiffness_head: float = 2.2

    # Interaction Mesh smooth contact-boosted weighting constants (height-normalized)
    im_eps0: float = 0.08
    im_gamma_con: float = 6.0
    im_alpha_con: float = 3.0
    im_g_min_frac: float = 0.015
    im_g_max_frac: float = 0.14

    # Intent-adaptive collision margin & C2 barrier ramp (fractions of target height h_t)
    margin_free_frac: float = 0.015
    margin_con_frac: float = 0.002
    delta_free_frac: float = 0.015
    delta_con_frac: float = 0.004
    src_gap_con_frac: float = 0.015
    src_gap_free_frac: float = 0.055

    # Hard ALM slack & dimensionless scale (4.0 / h_t matches ik_solver.py's floor ALM stiffness!)
    hard_alm_slack_frac: float = 0.0
    hard_alm_scale: float = 4.0


def _pelvis_facing_frame(
    p_lhip: np.ndarray | None,
    p_rhip: np.ndarray | None,
    p_larm: np.ndarray | None,
    p_rarm: np.ndarray | None,
    R_hips: np.ndarray,
    rest_left_in_hips: np.ndarray,
    up_world: np.ndarray,
) -> np.ndarray:
    """Right-handed Pelvis Facing Frame `R_face = [left_h, up_world, fwd_h]` (`det = +1`)."""
    cand = None
    if p_lhip is not None and p_rhip is not None:
        v = p_lhip - p_rhip
        v = v - float(np.dot(v, up_world)) * up_world
        if float(np.linalg.norm(v)) > 1e-4:
            cand = v
    if cand is None and p_larm is not None and p_rarm is not None:
        v = p_larm - p_rarm
        v = v - float(np.dot(v, up_world)) * up_world
        if float(np.linalg.norm(v)) > 1e-4:
            cand = v
    if cand is None:
        v = R_hips @ rest_left_in_hips
        v = v - float(np.dot(v, up_world)) * up_world
        cand = v if float(np.linalg.norm(v)) > 1e-4 else _arbitrary_perp(up_world)

    l_h = cand / max(float(np.linalg.norm(cand)), 1e-12)
    f_h = np.cross(l_h, up_world)
    f_h /= max(float(np.linalg.norm(f_h)), 1e-12)
    l_h = np.cross(up_world, f_h)
    l_h /= max(float(np.linalg.norm(l_h)), 1e-12)
    return np.column_stack([l_h, up_world, f_h])


def _build_smplh_source_kinematics(
    flowhmr_data: Mapping[str, Any],
    smplh_model_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact source SMPL-H FK joint positions, rotations, and anatomical surface proxy."""
    poses_raw = np.asarray(flowhmr_data["poses"], dtype=np.float64)
    if poses_raw.ndim == 2:
        poses_raw = poses_raw.reshape(len(poses_raw), -1, 3)
    if poses_raw.ndim != 3 or poses_raw.shape[2] != 3 or poses_raw.shape[1] < 22:
        raise ValueError(f"Expected FlowHMR poses shape (T, 52, 3) or (T, 22, 3), got {poses_raw.shape}")
    T = int(poses_raw.shape[0])
    if poses_raw.shape[1] < 52:
        padded = np.zeros((T, 52, 3), dtype=np.float64)
        padded[:, : poses_raw.shape[1]] = poses_raw
        poses_raw = padded
    else:
        poses_raw = poses_raw[:, :52]

    j52 = _load_smplh_rest_joints(smplh_model_path)
    # Calibrate subject-specific bone lengths from local_joints_positions when valid
    lp_arr = None
    if "local_joints_positions" in flowhmr_data:
        lp = np.asarray(flowhmr_data["local_joints_positions"], dtype=np.float64)
        if lp.ndim == 3 and lp.shape[1] >= 22 and len(lp) > 0:
            lp_arr = lp

    rest_offsets = np.zeros((52, 3), dtype=np.float64)
    j52_scaled = np.zeros((52, 3), dtype=np.float64)
    for j in range(1, 52):
        p = SMPLH_PARENTS[j]
        off = j52[j] - j52[p]
        n_off = float(np.linalg.norm(off))
        if lp_arr is not None and j < lp_arr.shape[1] and n_off > 1e-5:
            l_lp = float(np.median(np.linalg.norm(lp_arr[:, j] - lp_arr[:, p], axis=-1)))
            if 0.3 * n_off <= l_lp <= 2.5 * n_off:
                off = off * (l_lp / n_off)
        rest_offsets[j] = off
        j52_scaled[j] = j52_scaled[p] + off

    # Compute source subject height h_s in canonical +Y-up SMPL-H space
    y_head_top = float(j52_scaled[15, 1]) + 0.165
    y_foot_bot = float(min(j52_scaled[7, 1], j52_scaled[8, 1], j52_scaled[10, 1], j52_scaled[11, 1])) - 0.035
    h_s = max(y_head_top - y_foot_bot, 0.50)

    # Exact batched SMPL-H FK in canonical (+X left, +Y up, +Z fwd) frame
    R_loc = Rotation.from_rotvec(poses_raw.reshape(-1, 3)).as_matrix().reshape(T, 52, 3, 3)
    R_w = np.zeros((T, 52, 3, 3), dtype=np.float64)
    p_w = np.zeros((T, 52, 3), dtype=np.float64)
    R_w[:, 0] = R_loc[:, 0]
    for j in range(1, 52):
        p = SMPLH_PARENTS[j]
        R_w[:, j] = R_w[:, p] @ R_loc[:, j]
        p_w[:, j] = p_w[:, p] + np.einsum("tij,j->ti", R_w[:, p], rest_offsets[j])

    # Source anatomical directional ellipsoid radii in each SMPL-H bone's local frame (scaled by h_s/1.72)
    sc = h_s / 1.72
    src_local_centers: dict[str, np.ndarray] = {
        "Hips": np.zeros(3, dtype=np.float64),
        "Spine": 0.5 * rest_offsets[6],
        "Spine1": 0.5 * rest_offsets[9],
        "Spine2": 0.45 * rest_offsets[12],
        "Head": np.array([0.0, 0.080 * sc, 0.015 * sc], dtype=np.float64),
        "LeftArm": 0.5 * rest_offsets[18],
        "RightArm": 0.5 * rest_offsets[19],
        "LeftForeArm": 0.5 * rest_offsets[20],
        "RightForeArm": 0.5 * rest_offsets[21],
        "LeftHand": 0.45 * (j52_scaled[25] - j52_scaled[20]),
        "RightHand": 0.45 * (j52_scaled[40] - j52_scaled[21]),
        "LeftUpLeg": 0.5 * rest_offsets[4],
        "RightUpLeg": 0.5 * rest_offsets[5],
        "LeftLeg": 0.5 * rest_offsets[7],
        "RightLeg": 0.5 * rest_offsets[8],
        "LeftFoot": 0.5 * rest_offsets[10],
        "RightFoot": 0.5 * rest_offsets[11],
    }
    src_radii: dict[str, np.ndarray] = {
        "Hips": np.array([0.155, 0.110, 0.105], dtype=np.float64) * sc,
        "Spine": np.array([0.135, 0.100, 0.095], dtype=np.float64) * sc,
        "Spine1": np.array([0.145, 0.110, 0.100], dtype=np.float64) * sc,
        "Spine2": np.array([0.155, 0.125, 0.105], dtype=np.float64) * sc,
        "Head": np.array([0.085, 0.105, 0.098], dtype=np.float64) * sc,
        "LeftArm": np.array([0.048, 0.048, 0.048], dtype=np.float64) * sc,
        "RightArm": np.array([0.048, 0.048, 0.048], dtype=np.float64) * sc,
        "LeftForeArm": np.array([0.040, 0.040, 0.040], dtype=np.float64) * sc,
        "RightForeArm": np.array([0.040, 0.040, 0.040], dtype=np.float64) * sc,
        "LeftHand": np.array([0.065, 0.018, 0.040], dtype=np.float64) * sc,
        "RightHand": np.array([0.065, 0.018, 0.040], dtype=np.float64) * sc,
        "LeftUpLeg": np.array([0.075, 0.075, 0.075], dtype=np.float64) * sc,
        "RightUpLeg": np.array([0.075, 0.075, 0.075], dtype=np.float64) * sc,
        "LeftLeg": np.array([0.052, 0.052, 0.052], dtype=np.float64) * sc,
        "RightLeg": np.array([0.052, 0.052, 0.052], dtype=np.float64) * sc,
        "LeftFoot": np.array([0.045, 0.038, 0.085], dtype=np.float64) * sc,
        "RightFoot": np.array([0.045, 0.038, 0.085], dtype=np.float64) * sc,
    }

    # Build source collision primitives in canonical SMPL-H space (for accurate per-pair source gap g^s!)
    src_prims: dict[str, CollisionPrimitive] = {}
    for role in CANONICAL_COLLISION_ROLES:
        j = SMPLH_ROLE_TO_IDX[role]
        if role in TUBULAR_LIMB_ROLES:
            child_r = _LIMB_DISTAL_CHILD[role]
            j_c = SMPLH_ROLE_TO_IDX[child_r]
            v = rest_offsets[j_c]
            rad = float(src_radii[role][0])
            src_prims[role] = CollisionPrimitive(
                kind="capsule",
                bone_idx=j,
                role=role,
                label=f"src_{role}",
                p1_local=0.12 * v,
                p2_local=0.88 * v,
                radius=rad,
            )
        else:
            src_prims[role] = CollisionPrimitive(
                kind="ellipsoid",
                bone_idx=j,
                role=role,
                label=f"src_{role}",
                center_local=src_local_centers[role],
                rot_local=np.eye(3, dtype=np.float64),
                radii=src_radii[role],
            )

    # Pelvis Facing Frame per source frame in SMPL-H (+Y up)
    up_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    left_s = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    R_face_s = np.empty((T, 3, 3), dtype=np.float64)
    for t in range(T):
        R_face_s[t] = _pelvis_facing_frame(
            p_w[t, 1], p_w[t, 2], p_w[t, 16], p_w[t, 17], R_w[t, 0], left_s, up_s
        )

    return {
        "T": T,
        "h_s": h_s,
        "j52_rest": j52_scaled,
        "p_w": p_w,
        "R_w": R_w,
        "R_face": R_face_s,
        "src_local_centers": src_local_centers,
        "src_radii": src_radii,
        "src_prims": src_prims,
    }


def _tpose_calibrate_rest(
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    bone_map: Mapping[str, str] | None = None,
    rest_tails: np.ndarray | None = None,
    smplh_model_path: Path | None = None,
) -> np.ndarray:
    """Return exact SMPL-H zero-pose calibrated target T-pose world transforms (matches `retarget.py`)."""
    zero_clip = {
        "poses": np.zeros((1, 52, 3), dtype=np.float64),
        "trans": np.zeros((1, 3), dtype=np.float64),
        "mocap_framerate": np.float64(30.0),
    }
    w_tp, _ = retarget_smplh_to_rig(
        zero_clip,
        names,
        parents,
        rest,
        bone_map=bone_map,
        include_hands=False,
        smooth_window=0,
        ground_mode="none",
        smplh_model_path=smplh_model_path,
        rest_tails=rest_tails,
    )
    return w_tp[0]


def _fast_point_jacobian(state: Any, bone_idx: int, p_pt: np.ndarray) -> np.ndarray:
    """Zero-`np.cross` exact `(3, nv)` point Jacobian bit-identical to `FKFrameState.point_jacobian`."""
    model = getattr(state, "_model", None)
    S_w = getattr(state, "_S_w", None)
    if model is None or S_w is None:
        return state.point_jacobian(bone_idx, p_pt)
    nv = int(state.nv)
    J_p = np.zeros((3, nv), dtype=np.float64)
    pos = state.pos
    px, py, pz = float(p_pt[0]), float(p_pt[1]), float(p_pt[2])
    ajs = model.active_joints
    for a_idx in model.bone_ancestors[int(bone_idx)]:
        aj = ajs[a_idx]
        p_j = pos[aj.bone_idx]
        rx = float(p_j[0]) - px
        ry = float(p_j[1]) - py
        rz = float(p_j[2]) - pz
        S = S_w[a_idx]
        if aj.kind == "root6":
            q0 = aj.q_start
            J_p[0, q0] = 1.0
            J_p[1, q0 + 1] = 1.0
            J_p[2, q0 + 2] = 1.0
            q_r = q0 + 3
            for c in range(3):
                sx, sy, sz = float(S[0, c]), float(S[1, c]), float(S[2, c])
                J_p[0, q_r + c] = ry * sz - rz * sy
                J_p[1, q_r + c] = rz * sx - rx * sz
                J_p[2, q_r + c] = rx * sy - ry * sx
        else:
            q_r = aj.q_start
            for c in range(aj.dof):
                sx, sy, sz = float(S[0, c]), float(S[1, c]), float(S[2, c])
                J_p[0, q_r + c] = ry * sz - rz * sy
                J_p[1, q_r + c] = rz * sx - rx * sz
                J_p[2, q_r + c] = rx * sy - ry * sx
    return J_p


class GeometryGuidance:
    """Stage-3 Interaction Mesh & Collision Clearance hook implementing `reachkit.ik_solver.GeometryHook`.

    Handles BOTH full-clip AND overlapping-window solves transparently (automatically aligning local
    window `state.t` to global source frame indices in `pre_outer_pass`).
    """

    def __init__(
        self,
        flowhmr_data: Mapping[str, Any],
        collision_model: CharacterCollisionModel,
        rest: np.ndarray,
        *,
        rest_tails: np.ndarray | None = None,
        bone_map: Mapping[str, str] | None = None,
        smplh_model_path: Path | None = None,
        config: GeometryGuidanceConfig | None = None,
    ) -> None:
        self.cm = collision_model
        self.cfg = config if config is not None else GeometryGuidanceConfig()
        self._rest_tails = rest_tails
        self._bone_map = bone_map
        self._smplh_model_path = smplh_model_path
        self.rest = np.asarray(rest, dtype=np.float64).copy()
        for bi in range(len(self.rest)):
            self.rest[bi, :3, :3] = _orthonormalize_rot(self.rest[bi, :3, :3])
            self.rest[bi, 3, :] = [0.0, 0.0, 0.0, 1.0]

        self.bidx = self.cm.bidx
        self.h_t = max(float(self.cm.height), 0.25)
        self.inv_ht2 = 1.0 / (self.h_t * self.h_t)
        self.c_smpl_to_tgt = np.column_stack([self.cm.left, self.cm.up, self.cm.fwd])
        self.hips_bi = self.bidx["Hips"]
        self.rest_left_in_hips = self.rest[self.hips_bi, :3, :3].T @ self.cm.left

        # 1. Source SMPL-H kinematics
        src = _build_smplh_source_kinematics(flowhmr_data, smplh_model_path=smplh_model_path)
        self.T_total: int = int(src["T"])
        self.h_s: float = float(src["h_s"])
        self._src_p_w: np.ndarray = src["p_w"]
        self._src_R_w: np.ndarray = src["R_w"]
        self._src_R_face: np.ndarray = src["R_face"]
        self._src_prims: dict[str, CollisionPrimitive] = src["src_prims"]

        # 2. Resolve 11-node Interaction Mesh on target and source
        self.node_roles: list[str] = []
        self.node_tgt_bones: list[int] = []
        self.node_tgt_offsets: list[np.ndarray] = []
        self.node_tgt_prims: list[CollisionPrimitive | None] = []
        self.node_src_joints: list[int] = []
        self.node_src_offsets: list[np.ndarray] = []
        self.node_src_radii: list[np.ndarray] = []
        self.node_alphas: list[float] = []

        for r in INTERACTION_NODE_ROLES:
            eff_r = r
            if r == "Spine2" and "Spine2" not in self.bidx:
                eff_r = "Spine1" if "Spine1" in self.bidx else ("Spine" if "Spine" in self.bidx else "")
            if not eff_r or eff_r not in self.bidx:
                continue
            bi = self.bidx[eff_r]
            p_idxs = self.cm.role_to_prim_indices.get(eff_r, [])
            prim0 = self.cm.primitives[p_idxs[0]] if p_idxs else None
            if eff_r == "Head":
                off_t = self.cm.head_center_local.copy()
            elif eff_r == "LeftHand":
                off_t = self.cm.left_hand_center_local.copy()
            elif eff_r == "RightHand":
                off_t = self.cm.right_hand_center_local.copy()
            elif prim0 is not None:
                off_t = prim0.center_local.copy()
            else:
                off_t = np.zeros(3, dtype=np.float64)

            self.node_roles.append(r)
            self.node_tgt_bones.append(bi)
            self.node_tgt_offsets.append(off_t)
            self.node_tgt_prims.append(prim0)
            self.node_src_joints.append(SMPLH_ROLE_TO_IDX[eff_r])
            self.node_src_offsets.append(src["src_local_centers"][eff_r].copy())
            self.node_src_radii.append(src["src_radii"][eff_r].copy())
            self.node_alphas.append(2.0 if r in _END_EFFECTOR_ROLES else 1.0)

        self.N_nodes = len(self.node_roles)
        self._node_role_to_idx = {r: i for i, r in enumerate(self.node_roles)}
        self._node_alpha_arr = np.asarray(self.node_alphas, dtype=np.float64)

        # Build non-rigid-bone adjacency mask (N, N)
        self._edge_mask = np.ones((self.N_nodes, self.N_nodes), dtype=bool)
        np.fill_diagonal(self._edge_mask, False)
        rigid_role_pairs = {
            frozenset({"LeftForeArm", "LeftHand"}),
            frozenset({"RightForeArm", "RightHand"}),
            frozenset({"LeftLeg", "LeftFoot"}),
            frozenset({"RightLeg", "RightFoot"}),
        }
        for i in range(self.N_nodes):
            for j in range(self.N_nodes):
                if i == j:
                    continue
                bi, bj = self.node_tgt_bones[i], self.node_tgt_bones[j]
                if (
                    self.cm.parents[bi] == bj
                    or self.cm.parents[bj] == bi
                    or frozenset({self.node_roles[i], self.node_roles[j]}) in rigid_role_pairs
                ):
                    self._edge_mask[i, j] = False

        # 3. T-pose rest calibration for anisotropic surface-offset edge scaling (exact 0 rest energy!)
        self._precompute_interaction_mesh(src)

        # 4. Precompute per-frame source surface gaps & intent-adaptive collision margins
        self._precompute_collision_margins()

        # 5. Precompute SAIG hemisphere ordering targets per source frame
        self._precompute_hemisphere_ordering(src)

        # 6. Precompute source window-alignment signature (for automatic windowed-mode offset tracking)
        self._precompute_window_signature()

        # 7. Arm reach lengths for pre-IK SAIG reachability surface projection
        self._arm_reach_specs: list[tuple[int, int, float, float]] = []
        self._roll_specs: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for side in ("Left", "Right"):
            h_r, arm_r, fa_r = f"{side}Hand", f"{side}Arm", f"{side}ForeArm"
            if h_r in self._node_role_to_idx and arm_r in self.bidx and fa_r in self.bidx:
                bi_arm = self.bidx[arm_r]
                bi_fa = self.bidx[fa_r]
                bi_h = self.bidx[h_r]
                l_up = float(np.linalg.norm(self.rest[bi_fa, :3, 3] - self.rest[bi_arm, :3, 3]))
                l_lo = float(np.linalg.norm(self.rest[bi_h, :3, 3] - self.rest[bi_fa, :3, 3]))
                hand_off_len = float(np.linalg.norm(self.node_tgt_offsets[self._node_role_to_idx[h_r]]))
                # Max reach to palm center (0.985 * arm + 0.03 clavicle shrug allowance + palm center)
                l_max = 1.015 * (l_up + l_lo) + hand_off_len
                h_prim = self.node_tgt_prims[self._node_role_to_idx[h_r]]
                r_palm = float(np.min(h_prim.radii)) if (h_prim is not None and h_prim.kind == "ellipsoid") else 0.015 * self.h_t
                self._arm_reach_specs.append((self._node_role_to_idx[h_r], bi_arm, l_max, r_palm))

                # Forearm pronation reference triad for exact SE(3)-invariant roll stabilization
                u_w = self.rest[bi_h, :3, 3] - self.rest[bi_fa, :3, 3]
                u_fa_loc = self.rest[bi_fa, :3, :3].T @ u_w
                u_n = float(np.linalg.norm(u_fa_loc))
                if u_n > 1e-5:
                    u_fa_loc /= u_n
                    alt = self.rest[bi_fa, :3, :3].T @ self.cm.fwd
                    e_p = alt - float(np.dot(alt, u_fa_loc)) * u_fa_loc
                    if float(np.linalg.norm(e_p)) < 1e-4:
                        alt = self.rest[bi_fa, :3, :3].T @ self.cm.up
                        e_p = alt - float(np.dot(alt, u_fa_loc)) * u_fa_loc
                    e_p /= max(float(np.linalg.norm(e_p)), 1e-8)
                    e_q = np.cross(u_fa_loc, e_p)
                    R_fa0_in_arm0 = self.rest[bi_arm, :3, :3].T @ self.rest[bi_fa, :3, :3]
                    self._roll_specs.append(
                        (
                            bi_arm,
                            bi_fa,
                            u_fa_loc,
                            e_p,
                            e_q,
                            R_fa0_in_arm0 @ u_fa_loc,
                            R_fa0_in_arm0 @ e_p,
                            R_fa0_in_arm0 @ e_q,
                        )
                    )

        # Runtime window buffers (populated by pre_outer_pass; initialized to full clip defaults)
        self._win_offset: int = 0
        self._explicit_frame_offset: bool = False
        self._prev_win_offset: int | None = None
        self._win_T: int = self.T_total
        self._win_L_mat: np.ndarray = np.empty((0, self.N_nodes, self.N_nodes), dtype=np.float64)
        self._win_L_star: np.ndarray = np.empty((0, self.N_nodes, 3), dtype=np.float64)
        self._win_R_face: np.ndarray = np.empty((0, 3, 3), dtype=np.float64)
        self._win_warm_roll: np.ndarray | None = None
        self._outer_iter: int = 0

        # Cached axial DoF mask, per-pair ancestor specs & Plucker screw DoF index arrays
        self._cached_model_id: int = -1
        self._cached_nv: int = -1
        self._axial_dof_mask: np.ndarray = np.ones(0, dtype=np.float64)
        self._pair_anc_cache: dict[tuple[int, int], tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = {}
        self._root_q0: int = 0
        self._rot_ai_idx: np.ndarray = np.zeros(0, dtype=np.int32)
        self._rot_col_c: np.ndarray = np.zeros(0, dtype=np.int32)
        self._rot_bone_idx: np.ndarray = np.zeros(0, dtype=np.int32)
        self._rot_q_cols: np.ndarray = np.zeros(0, dtype=np.int32)
        self._nr_ai_idx: np.ndarray = np.zeros(0, dtype=np.int32)
        self._nr_col_c: np.ndarray = np.zeros(0, dtype=np.int32)
        self._nr_bone_idx: np.ndarray = np.zeros(0, dtype=np.int32)
        self._nr_q_cols: np.ndarray = np.zeros(0, dtype=np.int32)
        self._bone_nr_anc_f: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._node_rot_anc_f: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._nr_axial_mask: np.ndarray = np.ones(0, dtype=np.float64)

        # Per-frame cache linking frame_residuals -> frame_penalties -> frame_inequalities
        self._last_fstate: Any = None
        self._last_plucker_state: Any = None
        self._last_S_rot: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._last_M_rot: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._last_S_nr: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._last_M_nr: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._last_ineq_list: list[tuple[float, np.ndarray]] = []
        self._hard_pair_indices: list[int] = [i for i, cp in enumerate(self.cm.pairs) if cp.is_hard_core]
        self._pair_to_hard_slot: dict[int, int] = {pi: si for si, pi in enumerate(self._hard_pair_indices)}
        self._alm_ever_mask: np.ndarray = np.zeros((self.T_total, len(self._hard_pair_indices)), dtype=bool)

        # Whole-window sequential batch caches (populated once at t=0 of each _eval_and_assemble sweep)
        self._bres_key: tuple[int, int, int] = (-1, -1, -1)
        self._bres_last_t: int = -2
        self._bres_r: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._bres_J: np.ndarray = np.zeros((0, 0, 0), dtype=np.float64)
        self._bpen_key: tuple[int, int, int] = (-1, -1, -1)
        self._bpen_last_t: int = -2
        self._bpen_e: np.ndarray = np.zeros(0, dtype=np.float64)
        self._bpen_g: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._bpen_H: np.ndarray = np.zeros((0, 0, 0), dtype=np.float64)
        self._bpen_ineq: list[list[tuple[float, np.ndarray]]] = []
        self._bplk_key: tuple[int, int, int] = (-1, -1, -1)
        self._bplk_gen: str = ""
        self._bplk_S_rot: np.ndarray = np.zeros((0, 0, 3), dtype=np.float64)
        self._bplk_M_rot: np.ndarray = np.zeros((0, 0, 3), dtype=np.float64)
        self._bplk_S_nr: np.ndarray = np.zeros((0, 0, 3), dtype=np.float64)
        self._bplk_M_nr: np.ndarray = np.zeros((0, 0, 3), dtype=np.float64)

        # Precompile all collision pairs into 3 flat vectorized tables (SE, RC, CC) + unique primitive caches
        self._compile_collision_tables()

        # Initialize default L_mat / L_star for full clip so direct unit tests without pre_outer_pass work
        self._init_default_window_targets()

    def _compile_collision_tables(self) -> None:
        """Flatten all collision pairs into unique primitive caches + contiguous SE/RC/CC index tables."""
        prims = self.cm.primitives

        # 1. Deduplicated per-primitive world-transform tables (transform each sphere/ellipsoid/RC ONCE per frame!)
        sp_bones: list[int] = []
        sp_locs: list[np.ndarray] = []
        prim_sp_start: list[int] = []
        el_bones: list[int] = []
        el_ctrs: list[np.ndarray] = []
        el_rots: list[np.ndarray] = []
        el_rads: list[np.ndarray] = []
        prim_to_el: dict[int, int] = {}
        rc_p_bones: list[int] = []
        rc_p_p1: list[np.ndarray] = []
        rc_p_p2: list[np.ndarray] = []
        rc_p_bsc: list[np.ndarray] = []
        prim_to_rc: dict[int, int] = {}

        for pidx, pr in enumerate(prims):
            prim_sp_start.append(len(sp_bones))
            for k in range(len(pr.inscribed_centers_local)):
                sp_bones.append(pr.bone_idx)
                sp_locs.append(pr.inscribed_centers_local[k])
            if pr.kind == "ellipsoid":
                prim_to_el[pidx] = len(el_bones)
                perm = np.argsort(pr.radii)[::-1]
                el_bones.append(pr.bone_idx)
                el_ctrs.append(pr.center_local)
                el_rots.append(pr.rot_local[:, perm])
                el_rads.append(pr.radii[perm])
            elif pr.kind == "round_cone":
                prim_to_rc[pidx] = len(rc_p_bones)
                rc_p_bones.append(pr.bone_idx)
                rc_p_p1.append(pr.p1_local)
                rc_p_p2.append(pr.p2_local)
                rc_p_bsc.append(pr.bs_center_local)

        self._n_sp = len(sp_bones)
        self._sp_bones = np.array(sp_bones, dtype=np.int32)
        self._sp_locs = np.array(sp_locs, dtype=np.float64).reshape(self._n_sp, 3)

        self._n_el_prims = len(el_bones)
        self._el_bones = np.array(el_bones, dtype=np.int32)
        self._el_ctrs = np.array(el_ctrs, dtype=np.float64).reshape(self._n_el_prims, 3)
        self._el_rots = np.array(el_rots, dtype=np.float64).reshape(self._n_el_prims, 3, 3)
        self._el_rads = np.array(el_rads, dtype=np.float64).reshape(self._n_el_prims, 3)
        self._el_rmax = self._el_rads[:, 0].copy() if self._n_el_prims > 0 else np.zeros(0, dtype=np.float64)

        self._n_rc_prims = len(rc_p_bones)
        self._rc_p_bones = np.array(rc_p_bones, dtype=np.int32)
        self._rc_p_p1 = np.array(rc_p_p1, dtype=np.float64).reshape(self._n_rc_prims, 3)
        self._rc_p_p2 = np.array(rc_p_p2, dtype=np.float64).reshape(self._n_rc_prims, 3)
        self._rc_p_bsc = np.array(rc_p_bsc, dtype=np.float64).reshape(self._n_rc_prims, 3)

        # 2. Flat query index tables referencing unique spheres / ellipsoids / round-cones
        se_pair, se_sp, se_el, se_ba, se_bb, se_ra, se_rmaxb, se_fl, se_w, se_la, se_hs, se_cross, se_csgn = (
            [], [], [], [], [], [], [], [], [], [], [], [], [],
        )
        rc_pair, rc_sp, rc_rp, rc_ba, rc_bb, rc_ra, rc_r1, rc_r2, rc_bs_r, rc_fl, rc_w, rc_la, rc_hs, rc_cross, rc_csgn = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],
        )
        cc_rows: list[tuple[int, int, int, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float, np.ndarray, float, np.ndarray, float, float, float, bool, int, int, float]] = []

        for p_idx, cp in enumerate(self.cm.pairs):
            pa = prims[cp.idx_a]
            pb = prims[cp.idx_b]
            hs = self._pair_to_hard_slot.get(p_idx, -1)
            ka, kb = pa.kind, pb.kind
            c_idx_ab = -1
            c_sgn_ab = 1.0
            if (pa.role, pb.role) in self._cross_role_to_idx:
                c_idx_ab = self._cross_role_to_idx[(pa.role, pb.role)]
                c_sgn_ab = 1.0
            elif (pb.role, pa.role) in self._cross_role_to_idx:
                c_idx_ab = self._cross_role_to_idx[(pb.role, pa.role)]
                c_sgn_ab = -1.0

            if ka == "capsule" and kb == "capsule":
                cc_rows.append(
                    (
                        p_idx, pa.bone_idx, pb.bone_idx,
                        pa.p1_local, pa.p2_local, float(pa.radius),
                        pb.p1_local, pb.p2_local, float(pb.radius),
                        pa.bs_center_local, float(pa.bs_radius),
                        pb.bs_center_local, float(pb.bs_radius),
                        float(cp.phi_floor), float(cp.weight), bool(cp.is_limb_vs_axial), hs,
                        c_idx_ab, c_sgn_ab,
                    )
                )
            elif kb == "ellipsoid":
                ei_b = prim_to_el[cp.idx_b]
                sp0_a = prim_sp_start[cp.idx_a]
                sub_w = 0.5 if ka == "ellipsoid" else 1.0
                for k in range(len(pa.inscribed_centers_local)):
                    se_pair.append(p_idx)
                    se_sp.append(sp0_a + k)
                    se_el.append(ei_b)
                    se_ba.append(pa.bone_idx)
                    se_bb.append(pb.bone_idx)
                    se_ra.append(float(pa.inscribed_radii[k]))
                    se_rmaxb.append(float(self._el_rmax[ei_b]))
                    se_fl.append(float(cp.phi_floor))
                    se_w.append(float(cp.weight) * sub_w)
                    se_la.append(bool(cp.is_limb_vs_axial))
                    se_hs.append(hs)
                    se_cross.append(c_idx_ab)
                    se_csgn.append(c_sgn_ab)
                if ka == "ellipsoid":
                    ei_a = prim_to_el[cp.idx_a]
                    sp0_b = prim_sp_start[cp.idx_b]
                    for k in range(len(pb.inscribed_centers_local)):
                        se_pair.append(p_idx)
                        se_sp.append(sp0_b + k)
                        se_el.append(ei_a)
                        se_ba.append(pb.bone_idx)
                        se_bb.append(pa.bone_idx)
                        se_ra.append(float(pb.inscribed_radii[k]))
                        se_rmaxb.append(float(self._el_rmax[ei_a]))
                        se_fl.append(float(cp.phi_floor))
                        se_w.append(float(cp.weight) * 0.5)
                        se_la.append(bool(cp.is_limb_vs_axial))
                        se_hs.append(hs)
                        se_cross.append(c_idx_ab)
                        se_csgn.append(-c_sgn_ab)
            elif kb == "round_cone":
                ri_b = prim_to_rc[cp.idx_b]
                sp0_a = prim_sp_start[cp.idx_a]
                sub_w = 0.5 if ka == "round_cone" else 1.0
                for k in range(len(pa.inscribed_centers_local)):
                    rc_pair.append(p_idx)
                    rc_sp.append(sp0_a + k)
                    rc_rp.append(ri_b)
                    rc_ba.append(pa.bone_idx)
                    rc_bb.append(pb.bone_idx)
                    rc_ra.append(float(pa.inscribed_radii[k]))
                    rc_r1.append(float(pb.r1))
                    rc_r2.append(float(pb.r2))
                    rc_bs_r.append(float(pb.bs_radius))
                    rc_fl.append(float(cp.phi_floor))
                    rc_w.append(float(cp.weight) * sub_w)
                    rc_la.append(bool(cp.is_limb_vs_axial))
                    rc_hs.append(hs)
                    rc_cross.append(c_idx_ab)
                    rc_csgn.append(c_sgn_ab)
                if ka == "round_cone":
                    ri_a = prim_to_rc[cp.idx_a]
                    sp0_b = prim_sp_start[cp.idx_b]
                    for k in range(len(pb.inscribed_centers_local)):
                        rc_pair.append(p_idx)
                        rc_sp.append(sp0_b + k)
                        rc_rp.append(ri_a)
                        rc_ba.append(pb.bone_idx)
                        rc_bb.append(pa.bone_idx)
                        rc_ra.append(float(pb.inscribed_radii[k]))
                        rc_r1.append(float(pa.r1))
                        rc_r2.append(float(pa.r2))
                        rc_bs_r.append(float(pa.bs_radius))
                        rc_fl.append(float(cp.phi_floor))
                        rc_w.append(float(cp.weight) * 0.5)
                        rc_la.append(bool(cp.is_limb_vs_axial))
                        rc_hs.append(hs)
                        rc_cross.append(c_idx_ab)
                        rc_csgn.append(-c_sgn_ab)
            elif ka == "ellipsoid" and kb == "capsule":
                ei_a = prim_to_el[cp.idx_a]
                sp0_b = prim_sp_start[cp.idx_b]
                for k in range(len(pb.inscribed_centers_local)):
                    se_pair.append(p_idx)
                    se_sp.append(sp0_b + k)
                    se_el.append(ei_a)
                    se_ba.append(pb.bone_idx)
                    se_bb.append(pa.bone_idx)
                    se_ra.append(float(pb.inscribed_radii[k]))
                    se_rmaxb.append(float(self._el_rmax[ei_a]))
                    se_fl.append(float(cp.phi_floor))
                    se_w.append(float(cp.weight))
                    se_la.append(bool(cp.is_limb_vs_axial))
                    se_hs.append(hs)
                    se_cross.append(c_idx_ab)
                    se_csgn.append(-c_sgn_ab)
            else:
                ri_a = prim_to_rc[cp.idx_a]
                sp0_b = prim_sp_start[cp.idx_b]
                for k in range(len(pb.inscribed_centers_local)):
                    rc_pair.append(p_idx)
                    rc_sp.append(sp0_b + k)
                    rc_rp.append(ri_a)
                    rc_ba.append(pb.bone_idx)
                    rc_bb.append(pa.bone_idx)
                    rc_ra.append(float(pb.inscribed_radii[k]))
                    rc_r1.append(float(pa.r1))
                    rc_r2.append(float(pa.r2))
                    rc_bs_r.append(float(pa.bs_radius))
                    rc_fl.append(float(cp.phi_floor))
                    rc_w.append(float(cp.weight))
                    rc_la.append(bool(cp.is_limb_vs_axial))
                    rc_hs.append(hs)
                    rc_cross.append(c_idx_ab)
                    rc_csgn.append(-c_sgn_ab)

        self._n_se = len(se_pair)
        self._se_pair = np.array(se_pair, dtype=np.int32)
        self._se_sp = np.array(se_sp, dtype=np.int32)
        self._se_el = np.array(se_el, dtype=np.int32)
        self._se_ba = np.array(se_ba, dtype=np.int32)
        self._se_bb = np.array(se_bb, dtype=np.int32)
        self._se_ra = np.array(se_ra, dtype=np.float64)
        self._se_rsum_fl = (np.array(se_ra, dtype=np.float64) + np.array(se_rmaxb, dtype=np.float64)) + np.array(se_fl, dtype=np.float64)
        self._se_fl = np.array(se_fl, dtype=np.float64)
        self._se_w = np.array(se_w, dtype=np.float64)
        self._se_la = np.array(se_la, dtype=bool)
        self._se_hs = np.array(se_hs, dtype=np.int32)
        self._se_has_hs = self._se_hs >= 0
        self._se_cross = np.array(se_cross, dtype=np.int32)
        self._se_csgn = np.array(se_csgn, dtype=np.float64)
        self._se_rsum = (
            self._se_ra + np.min(self._el_rads[self._se_el], axis=1)
            if self._n_se > 0
            else np.zeros(0, dtype=np.float64)
        )

        self._n_rc = len(rc_pair)
        self._rc_pair = np.array(rc_pair, dtype=np.int32)
        self._rc_sp = np.array(rc_sp, dtype=np.int32)
        self._rc_rp = np.array(rc_rp, dtype=np.int32)
        self._rc_ba = np.array(rc_ba, dtype=np.int32)
        self._rc_bb = np.array(rc_bb, dtype=np.int32)
        self._rc_ra = np.array(rc_ra, dtype=np.float64)
        self._rc_r1 = np.array(rc_r1, dtype=np.float64)
        self._rc_r2 = np.array(rc_r2, dtype=np.float64)
        self._rc_rsum_fl = (np.array(rc_ra, dtype=np.float64) + np.array(rc_bs_r, dtype=np.float64)) + np.array(rc_fl, dtype=np.float64)
        self._rc_fl = np.array(rc_fl, dtype=np.float64)
        self._rc_w = np.array(rc_w, dtype=np.float64)
        self._rc_la = np.array(rc_la, dtype=bool)
        self._rc_hs = np.array(rc_hs, dtype=np.int32)
        self._rc_has_hs = self._rc_hs >= 0
        self._rc_cross = np.array(rc_cross, dtype=np.int32)
        self._rc_csgn = np.array(rc_csgn, dtype=np.float64)
        self._rc_rsum = np.array(rc_ra, dtype=np.float64) + np.maximum(np.array(rc_r1, dtype=np.float64), np.array(rc_r2, dtype=np.float64))

        self._cc_rows = cc_rows
        self._n_cc = len(cc_rows)
        self._cc_pair = np.array([r[0] for r in cc_rows], dtype=np.int32)
        self._cc_ba = np.array([r[1] for r in cc_rows], dtype=np.int32)
        self._cc_bb = np.array([r[2] for r in cc_rows], dtype=np.int32)
        self._cc_p1a = np.array([r[3] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_p2a = np.array([r[4] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_ra = np.array([r[5] for r in cc_rows], dtype=np.float64)
        self._cc_p1b = np.array([r[6] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_p2b = np.array([r[7] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_rb = np.array([r[8] for r in cc_rows], dtype=np.float64)
        self._cc_bs_ca = np.array([r[9] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_bs_ra = np.array([r[10] for r in cc_rows], dtype=np.float64)
        self._cc_bs_cb = np.array([r[11] for r in cc_rows], dtype=np.float64).reshape(self._n_cc, 3)
        self._cc_bs_rb = np.array([r[12] for r in cc_rows], dtype=np.float64)
        self._cc_fl = np.array([r[13] for r in cc_rows], dtype=np.float64)
        self._cc_w = np.array([r[14] for r in cc_rows], dtype=np.float64)
        self._cc_la = np.array([r[15] for r in cc_rows], dtype=bool)
        self._cc_rsum_fl = (self._cc_bs_ra + self._cc_bs_rb) + self._cc_fl
        self._cc_hs = np.array([r[16] for r in cc_rows], dtype=np.int32)
        self._cc_has_hs = self._cc_hs >= 0
        self._cc_cross = np.array([r[17] for r in cc_rows], dtype=np.int32)
        self._cc_csgn = np.array([r[18] for r in cc_rows], dtype=np.float64)
        self._cc_rsum = self._cc_ra + self._cc_rb

        # Pre-stack Interaction Mesh node bone indices & offsets
        self._node_bones_arr = np.array(self.node_tgt_bones, dtype=np.int32)
        self._node_offs_arr = np.array(self.node_tgt_offsets, dtype=np.float64).reshape(self.N_nodes, 3)
        self._node_scales_im = np.sqrt(max(0.0, float(self.cfg.w_im)) * self._node_alpha_arr) / self.h_t

        # Pre-stack SAIG hemisphere ordering tables (distal-vs-axial + contralateral arm crossings)
        n_ord = len(self._ord_specs)
        self._n_ord = n_ord
        if n_ord > 0:
            self._ord_ba = np.array([s[0] for s in self._ord_specs], dtype=np.int32)
            self._ord_off_a = np.stack([s[1] for s in self._ord_specs], axis=0)
            self._ord_bb = np.array([s[2] for s in self._ord_specs], dtype=np.int32)
            self._ord_off_b = np.stack([s[3] for s in self._ord_specs], axis=0)
            self._ord_h_loc = np.stack([s[4] for s in self._ord_specs], axis=1)   # (T_total, n_ord, 3)
            self._ord_s_min = np.stack([s[5] for s in self._ord_specs], axis=1)   # (T_total, n_ord)
            self._ord_w_gate = np.stack([s[6] for s in self._ord_specs], axis=1)  # (T_total, n_ord)
            self._ord_ref_b = np.array([s[7] for s in self._ord_specs], dtype=np.int32)
            self._ord_is_ax = np.array([s[8] for s in self._ord_specs], dtype=bool)
        else:
            self._ord_ba = np.zeros(0, dtype=np.int32)
            self._ord_off_a = np.zeros((0, 3), dtype=np.float64)
            self._ord_bb = np.zeros(0, dtype=np.int32)
            self._ord_off_b = np.zeros((0, 3), dtype=np.float64)
            self._ord_h_loc = np.zeros((self.T_total, 0, 3), dtype=np.float64)
            self._ord_s_min = np.zeros((self.T_total, 0), dtype=np.float64)
            self._ord_w_gate = np.zeros((self.T_total, 0), dtype=np.float64)
            self._ord_ref_b = np.zeros(0, dtype=np.int32)
            self._ord_is_ax = np.zeros(0, dtype=bool)

    def _tgt_support_radius_canon(self, node_idx: int, u_canon: np.ndarray, R_bone_in_canon: np.ndarray) -> float:
        prim = self.node_tgt_prims[node_idx]
        if prim is None:
            return 0.025 * self.h_t
        u_loc = R_bone_in_canon.T @ u_canon
        return prim.support_radius_local(u_loc)

    def _src_support_radius_canon(self, node_idx: int, u_canon: np.ndarray, R_bone_in_canon: np.ndarray) -> float:
        rad = self.node_src_radii[node_idx]
        u_loc = R_bone_in_canon.T @ u_canon
        return float(np.linalg.norm(rad * u_loc))

    def _precompute_interaction_mesh(self, src: Mapping[str, Any]) -> None:
        """Precompute T-pose calibrated scale ratios, smooth weights, and base adapted edge vectors."""
        N = self.N_nodes
        T = self.T_total
        cfg = self.cfg

        # Source T-pose node positions in canonical facing frame (R_face_rest_s = I_3!)
        j52_r = src["j52_rest"]
        p_rest_s = np.zeros((N, 3), dtype=np.float64)
        for i in range(N):
            sj = self.node_src_joints[i]
            p_rest_s[i] = j52_r[sj] + self.node_src_offsets[i]
        p_rest_s -= p_rest_s[self._node_role_to_idx["Hips"]][None, :]

        # Target T-pose calibrated node positions in canonical facing frame (matches retarget.py verbatim!)
        rest_tp = _tpose_calibrate_rest(
            self.cm.names,
            self.cm.parents,
            self.rest,
            bone_map=self._bone_map,
            rest_tails=self._rest_tails,
            smplh_model_path=self._smplh_model_path,
        )
        R_face_tp = _pelvis_facing_frame(
            rest_tp[self.bidx["LeftUpLeg"], :3, 3] if "LeftUpLeg" in self.bidx else None,
            rest_tp[self.bidx["RightUpLeg"], :3, 3] if "RightUpLeg" in self.bidx else None,
            rest_tp[self.bidx["LeftArm"], :3, 3] if "LeftArm" in self.bidx else None,
            rest_tp[self.bidx["RightArm"], :3, 3] if "RightArm" in self.bidx else None,
            rest_tp[self.hips_bi, :3, :3],
            self.rest_left_in_hips,
            self.cm.up,
        )
        p_rest_t = np.zeros((N, 3), dtype=np.float64)
        R_rest_t_canon = np.zeros((N, 3, 3), dtype=np.float64)
        p_hips_tp = rest_tp[self.hips_bi, :3, 3]
        for i in range(N):
            bi = self.node_tgt_bones[i]
            pw = rest_tp[bi, :3, 3] + rest_tp[bi, :3, :3] @ self.node_tgt_offsets[i]
            p_rest_t[i] = R_face_tp.T @ (pw - p_hips_tp)
            R_rest_t_canon[i] = R_face_tp.T @ rest_tp[bi, :3, :3]
        p_rest_t -= p_rest_t[self._node_role_to_idx["Hips"]][None, :]

        # Rest edge metrics: gap scale ratios + rest morphological angle offset (exact 0 energy at T-pose!)
        self._s_gap = np.full((N, N), self.h_t / max(self.h_s, 1e-4), dtype=np.float64)
        self._c_s_scale = np.ones((N, N), dtype=np.float64)
        self._c_t_scale = np.ones((N, N), dtype=np.float64)
        self._u_rest_s = np.zeros((N, N, 3), dtype=np.float64)
        self._rotvec_rest = np.zeros((N, N, 3), dtype=np.float64)
        self._g_rest_s = np.zeros((N, N), dtype=np.float64)
        h_ratio = self.h_t / max(self.h_s, 1e-4)

        for i in range(N):
            for j in range(N):
                if not self._edge_mask[i, j]:
                    continue
                es = p_rest_s[i] - p_rest_s[j]
                et = p_rest_t[i] - p_rest_t[j]
                ds = float(np.linalg.norm(es))
                dt = float(np.linalg.norm(et))
                us = es / max(ds, 1e-8)
                ut = et / max(dt, 1e-8)
                self._u_rest_s[i, j] = us
                R_ij = minimal_arc_rot(us, ut)
                self._rotvec_rest[i, j] = Rotation.from_matrix(R_ij).as_rotvec()

                d_con_s_raw = (
                    self._src_support_radius_canon(i, us, np.eye(3))
                    + self._src_support_radius_canon(j, -us, np.eye(3))
                )
                d_con_t_raw = (
                    self._tgt_support_radius_canon(i, ut, R_rest_t_canon[i])
                    + self._tgt_support_radius_canon(j, -ut, R_rest_t_canon[j])
                )
                # Ensure rest-overlapping pairs (e.g. mega-chibi Head touching Spine2) calibrate cleanly to 0 rest energy!
                cs_sc = min(1.0, max(0.0, ds - 0.01 * self.h_s) / max(d_con_s_raw, 1e-6)) if d_con_s_raw > ds - 0.01 * self.h_s else 1.0
                ct_sc = min(1.0, max(0.0, dt - 0.005 * self.h_t) / max(d_con_t_raw, 1e-6)) if d_con_t_raw > dt - 0.005 * self.h_t else 1.0
                self._c_s_scale[i, j] = cs_sc
                self._c_t_scale[i, j] = ct_sc

                gs_rest = ds - cs_sc * d_con_s_raw
                gt_rest = dt - ct_sc * d_con_t_raw
                self._g_rest_s[i, j] = gs_rest
                if gs_rest > 1e-5 and gt_rest >= 0.0:
                    ratio = gt_rest / gs_rest
                    self._s_gap[i, j] = float(np.clip(ratio, 0.02 * h_ratio, 3.0 * h_ratio))
                else:
                    num = max(gt_rest, 0.02 * self.h_t)
                    den = max(gs_rest, 0.02 * self.h_s)
                    self._s_gap[i, j] = float(np.clip(num / den, 0.35 * h_ratio, 2.2 * h_ratio))

        # Per-frame source canonical nodes, weights w_im(t), and adapted canonical edges e_star(t)
        p_s_canon = np.zeros((T, N, 3), dtype=np.float64)
        R_s_canon = np.zeros((T, N, 3, 3), dtype=np.float64)
        p_hips_s = self._src_p_w[:, 0]
        for i in range(N):
            sj = self.node_src_joints[i]
            pw = self._src_p_w[:, sj] + np.einsum("tij,j->ti", self._src_R_w[:, sj], self.node_src_offsets[i])
            p_s_canon[:, i] = np.einsum("tji,tj->ti", self._src_R_face, pw - p_hips_s)
            R_s_canon[:, i] = np.einsum("tji,tjk->tik", self._src_R_face, self._src_R_w[:, sj])

        self._w_im = np.zeros((T, N, N), dtype=np.float64)
        self._base_e_star = np.zeros((T, N, N, 3), dtype=np.float64)
        self._g_src_node = np.zeros((T, N, N), dtype=np.float64)

        g_min_s = cfg.im_g_min_frac * self.h_s
        g_max_s = cfg.im_g_max_frac * self.h_s
        inv_g_span = 1.0 / max(g_max_s - g_min_s, 1e-6)

        # Precompute target canonical bone frames for all frames & nodes once!
        Rt_all = np.matmul(R_s_canon, R_rest_t_canon[None, :, :, :])  # (T, N, 3, 3)

        for t in range(T):
            w_raw = np.zeros((N, N), dtype=np.float64)
            p_st = p_s_canon[t]
            R_st = R_s_canon[t]
            Rt_t = Rt_all[t]
            for i in range(N):
                for j in range(i + 1, N):
                    if not self._edge_mask[i, j]:
                        continue
                    e_s = p_st[i] - p_st[j]
                    d_s = math.sqrt(float(e_s[0] * e_s[0] + e_s[1] * e_s[1] + e_s[2] * e_s[2]))
                    inv_ds = 1.0 / max(d_s, 1e-8)
                    u_s = e_s * inv_ds

                    d_con_s_raw = (
                        self._src_support_radius_canon(i, u_s, R_st[i])
                        + self._src_support_radius_canon(j, -u_s, R_st[j])
                    )
                    g_s_raw = d_s - d_con_s_raw
                    g_s_eff = d_s - self._c_s_scale[i, j] * d_con_s_raw
                    self._g_src_node[t, i, j] = g_s_raw
                    self._g_src_node[t, j, i] = g_s_raw

                    # Contact-boosted smooth inverse-distance weight (Ho 2010 + SAIG/ReConForM)
                    w_ho = 1.0 / ((d_s / self.h_s) + cfg.im_eps0)
                    w_con = cfg.im_gamma_con * math.exp(-cfg.im_alpha_con * max(g_s_raw - g_min_s, 0.0) * inv_g_span)
                    w_ij = w_ho + w_con
                    w_raw[i, j] = w_ij
                    w_raw[j, i] = w_ij

                    # Contact-aware morphological direction via closed-form Rodrigues rotation (no SciPy object alloc!)
                    gs_r = self._g_rest_s[i, j]
                    if gs_r <= 0.025 * self.h_s:
                        sig_far = smoothstep((g_s_eff - (gs_r - 0.02 * self.h_s)) / max(0.02 * self.h_s, 1e-5))
                    else:
                        hi_knee = min(0.12 * self.h_s, gs_r)
                        lo_knee = min(0.02 * self.h_s, 0.4 * hi_knee)
                        sig_far = smoothstep((g_s_eff - lo_knee) / max(hi_knee - lo_knee, 1e-5))
                    ur = self._u_rest_s[i, j]
                    align_pos = max(0.0, float(u_s[0] * ur[0] + u_s[1] * ur[1] + u_s[2] * ur[2]))
                    beta = sig_far * align_pos * align_pos
                    rv_b = beta * self._rotvec_rest[i, j]
                    rv_n = math.sqrt(float(rv_b[0] * rv_b[0] + rv_b[1] * rv_b[1] + rv_b[2] * rv_b[2]))
                    if rv_n > 1e-8:
                        kx, ky, kz = rv_b[0] / rv_n, rv_b[1] / rv_n, rv_b[2] / rv_n
                        ux, uy, uz = float(u_s[0]), float(u_s[1]), float(u_s[2])
                        ct, st = math.cos(rv_n), math.sin(rv_n)
                        kdu = (kx * ux + ky * uy + kz * uz) * (1.0 - ct)
                        u_t = np.array(
                            [
                                ux * ct + (ky * uz - kz * uy) * st + kx * kdu,
                                uy * ct + (kz * ux - kx * uz) * st + ky * kdu,
                                uz * ct + (kx * uy - ky * ux) * st + kz * kdu,
                            ],
                            dtype=np.float64,
                        )
                    else:
                        u_t = u_s

                    # Directional target surface-contact sum along u_t
                    d_con_t = self._c_t_scale[i, j] * (
                        self._tgt_support_radius_canon(i, u_t, Rt_t[i])
                        + self._tgt_support_radius_canon(j, -u_t, Rt_t[j])
                    )
                    # Anisotropic surface-offset length (auto-sanitizes negative source penetration!)
                    d_star_t = d_con_t + self._s_gap[i, j] * max(0.0, g_s_eff)
                    e_star = d_star_t * u_t
                    self._base_e_star[t, i, j] = e_star
                    self._base_e_star[t, j, i] = -e_star

            row_sums = np.maximum(w_raw.sum(axis=1, keepdims=True), 1e-12)
            self._w_im[t] = w_raw / row_sums

    def _precompute_collision_margins(self) -> None:
        """Precompute per-frame source surface gaps and intent-adaptive margins for all collision pairs."""
        T = self.T_total
        n_pairs = len(self.cm.pairs)
        cfg = self.cfg

        self._pair_margin = np.full((T, n_pairs), cfg.margin_free_frac * self.h_t, dtype=np.float64)
        self._pair_delta = np.full((T, n_pairs), cfg.delta_free_frac * self.h_t, dtype=np.float64)
        self._pair_src_gap = np.full((T, n_pairs), self.h_s, dtype=np.float64)

        m_free = cfg.margin_free_frac * self.h_t
        m_con = cfg.margin_con_frac * self.h_t
        d_free = cfg.delta_free_frac * self.h_t
        d_con = cfg.delta_con_frac * self.h_t
        g_lo = cfg.src_gap_con_frac * self.h_s
        g_hi = cfg.src_gap_free_frac * self.h_s
        inv_span = 1.0 / max(g_hi - g_lo, 1e-6)

        # Precompute world bounding sphere centers of all source primitives (fast broadphase!)
        src_bs_w: dict[str, np.ndarray] = {}
        for r_s, pr_s in self._src_prims.items():
            js = pr_s.bone_idx
            src_bs_w[r_s] = self._src_p_w[:, js] + np.einsum("tij,j->ti", self._src_R_w[:, js], pr_s.bs_center_local)

        # Deduplicate unique (role_a, role_b) pairs so multiple lobes on Head/Spine2 share 1 source gap calc
        role_pair_gaps: dict[tuple[str, str], np.ndarray] = {}
        for p_idx, cp in enumerate(self.cm.pairs):
            key = (cp.role_a, cp.role_b)
            if key not in role_pair_gaps:
                pa_s = self._src_prims.get(cp.role_a)
                pb_s = self._src_prims.get(cp.role_b)
                gaps = np.full(T, self.h_s, dtype=np.float64)
                if pa_s is not None and pb_s is not None:
                    ja, jb = pa_s.bone_idx, pb_s.bone_idx
                    # Vectorized bounding-sphere broadphase over all T frames!
                    d_bs = np.linalg.norm(src_bs_w[cp.role_a] - src_bs_w[cp.role_b], axis=1)
                    lb_g = d_bs - (pa_s.bs_radius + pb_s.bs_radius)
                    near_frames = np.flatnonzero(lb_g < g_hi + 0.02 * self.h_s)
                    gaps = np.maximum(lb_g, g_hi)
                    for t in near_frames:
                        ti = int(t)
                        hits = eval_primitive_pair_sdf(
                            pa_s,
                            self._src_p_w[ti, ja],
                            self._src_R_w[ti, ja],
                            pb_s,
                            self._src_p_w[ti, jb],
                            self._src_R_w[ti, jb],
                        )
                        gaps[ti] = min(h[0] for h in hits)
                role_pair_gaps[key] = gaps
            g_arr = role_pair_gaps[key]
            self._pair_src_gap[:, p_idx] = g_arr
            u_s = np.clip((g_arr - g_lo) * inv_span, 0.0, 1.0)
            sig = u_s * u_s * (3.0 - 2.0 * u_s)
            self._pair_margin[:, p_idx] = m_con + (m_free - m_con) * sig
            self._pair_delta[:, p_idx] = d_con + (d_free - d_con) * sig

    @staticmethod
    def _smooth_vec_series(arr: np.ndarray, radius: int = 4) -> np.ndarray:
        """Gaussian temporal smoothing over `(T, 3)` vectors with reflected edges (zero phase lag)."""
        T = len(arr)
        if T <= 1 or radius <= 0:
            return arr.copy()
        r = min(radius, max(1, T - 1))
        offs = np.arange(-r, r + 1, dtype=np.float64)
        sigma = max(0.45 * r, 0.8)
        kern = np.exp(-0.5 * (offs / sigma) ** 2)
        kern /= float(kern.sum())
        padded = np.pad(arr, ((r, r), (0, 0)), mode="edge")
        out = np.zeros_like(arr)
        for k, w_k in enumerate(kern):
            out += w_k * padded[k : k + T]
        return out

    def _precompute_hemisphere_ordering(self, src: Mapping[str, Any]) -> None:
        """Precompute SAIG hemisphere ordering for distal-vs-axial AND contralateral arm/hand crossing pairs."""
        T = self.T_total
        distal_roles = ("LeftHand", "RightHand", "LeftForeArm", "RightForeArm")
        axial_roles = ("Head", "Spine2", "Hips")

        # Each entry: (bi_a, off_a_local, bi_b, off_b_local, h_loc_all (T,3), s_min_all (T,), w_gate_all (T,), ref_bone_idx, is_axial_ord)
        self._ord_specs: list[
            tuple[int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool]
        ] = []

        for r_a in distal_roles:
            if r_a not in self._node_role_to_idx:
                continue
            ni_a = self._node_role_to_idx[r_a]
            bi_a = self.node_tgt_bones[ni_a]
            off_a = self.node_tgt_offsets[ni_a]
            sj_a = self.node_src_joints[ni_a]
            soff_a = self.node_src_offsets[ni_a]

            for r_b in axial_roles:
                if r_b not in self._node_role_to_idx:
                    continue
                ni_b = self._node_role_to_idx[r_b]
                bi_b = self.node_tgt_bones[ni_b]
                off_b = self.node_tgt_offsets[ni_b]
                prim_b = self.node_tgt_prims[ni_b]
                sj_b = self.node_src_joints[ni_b]
                soff_b = self.node_src_offsets[ni_b]

                # Exclude direct/adjacent pairs (d_skel <= 2)
                if self.cm.parents[bi_a] == bi_b or self.cm.parents[bi_b] == bi_a:
                    continue

                R_b_rest_T = self.rest[bi_b, :3, :3].T
                # Maps SMPL-H canonical local frame -> target bone B bind-local frame
                M_smpl_to_bloc = R_b_rest_T @ self.c_smpl_to_tgt

                h_loc_all = np.zeros((T, 3), dtype=np.float64)
                s_min_all = np.zeros(T, dtype=np.float64)
                w_gate_all = np.zeros(T, dtype=np.float64)

                pa_s = self._src_p_w[:, sj_a] + np.einsum("tij,j->ti", self._src_R_w[:, sj_a], soff_a)
                pb_s = self._src_p_w[:, sj_b] + np.einsum("tij,j->ti", self._src_R_w[:, sj_b], soff_b)
                # Source relative displacement expressed in source bone B's own local frame!
                v_s_bloc = np.einsum("tji,tj->ti", self._src_R_w[:, sj_b], pa_s - pb_s)

                for t in range(T):
                    vs = v_s_bloc[t]
                    dn = float(np.linalg.norm(vs))
                    if dn < 1e-4:
                        h_s_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # +Z forward in SMPL-H
                    else:
                        h_s_loc = vs / dn
                    h_b_loc = M_smpl_to_bloc @ h_s_loc
                    h_b_loc /= max(float(np.linalg.norm(h_b_loc)), 1e-12)
                    h_loc_all[t] = h_b_loc

                    # Keep distal node strictly past 35% of body radius in the source hemisphere
                    r_dir = prim_b.support_radius_local(h_b_loc) if prim_b is not None else 0.06 * self.h_t
                    s_min_all[t] = 0.35 * r_dir

                    # Gate smoothly by source proximity (full strength when g_s <= 0.16 h_s, 0 when >= 0.36 h_s)
                    gs = float(self._g_src_node[t, ni_a, ni_b])
                    w_gate_all[t] = smoothstep((0.36 * self.h_s - gs) / max(0.20 * self.h_s, 1e-5))

                self._ord_specs.append((bi_a, off_a, bi_b, off_b, h_loc_all, s_min_all, w_gate_all, bi_b, True))

        # Contralateral Arm/Hand Crossing-Side Ordering (prevents 180-deg flip-flop across crossing windows!)
        # Express smoothed source crossing hemisphere in the source & target chest/torso reference frame
        # (`Spine2`, fallback `Spine1`/`Hips`) so ordering is SE(3)-invariant AND invariant to torso pitch/twist!
        ref_role = "Spine2" if "Spine2" in self.bidx else ("Spine1" if "Spine1" in self.bidx else "Hips")
        ref_bi = self.bidx[ref_role]
        ref_sj = SMPLH_ROLE_TO_IDX[ref_role]
        R_src_ref = self._src_R_w[:, ref_sj]  # (T, 3, 3)
        M_smpl_to_ref = self.rest[ref_bi, :3, :3].T @ self.c_smpl_to_tgt
        self._cross_ref_bi: int = int(ref_bi)
        self._cross_role_to_idx: dict[tuple[str, str], int] = {}
        cross_u_ref_list: list[np.ndarray] = []
        cross_gate_list: list[np.ndarray] = []

        def _window_align_smooth(v_raw: np.ndarray, near_mask: np.ndarray) -> np.ndarray:
            v_sm = self._smooth_vec_series(v_raw, radius=5)
            t_cur = 0
            while t_cur < T:
                if not near_mask[t_cur]:
                    t_cur += 1
                    continue
                t_end = t_cur
                while t_end < T and near_mask[t_end]:
                    t_end += 1
                seg = v_sm[t_cur:t_end]
                seg_mean = np.mean(seg, axis=0)
                sm_nrm = float(np.linalg.norm(seg_mean))
                if sm_nrm > 1e-6:
                    u_dom = seg_mean / sm_nrm
                    for ti in range(t_cur, t_end):
                        vi = v_sm[ti]
                        if float(np.dot(vi, u_dom)) < 0.25 * float(np.linalg.norm(vi)):
                            v_sm[ti] = 0.25 * vi + 0.75 * seg_mean
                t_cur = t_end
            return self._smooth_vec_series(v_sm, radius=2)

        # Precompute master skew-line crossing normal for (LeftForeArm, RightForeArm) in Spine2 frame:
        # For crossed segments (u_L, u_R), the even signed common perpendicular
        #   v_perp = ((m_L - m_R) . p / ||p||^2) * p,  p = u_L x u_R
        # is sign-invariant, orthogonal to both forearm axes, and cleanly isolates front/back & over/under
        # crossing order without being drowned out by the trivial lateral shoulder-to-shoulder X offset!
        arm_u_smpl_all: np.ndarray | None = None
        arm_gate_all: np.ndarray | None = None
        if "LeftForeArm" in self._node_role_to_idx and "RightForeArm" in self._node_role_to_idx:
            ni_lfa = self._node_role_to_idx["LeftForeArm"]
            ni_rfa = self._node_role_to_idx["RightForeArm"]
            lfa_sp = self._src_prims.get("LeftForeArm")
            rfa_sp = self._src_prims.get("RightForeArm")
            v_arm_raw = np.zeros((T, 3), dtype=np.float64)
            d_arm = np.zeros(T, dtype=np.float64)
            g_arm = self._g_src_node[:, ni_lfa, ni_rfa]
            if lfa_sp is not None and rfa_sp is not None:
                a1_all = self._src_p_w[:, lfa_sp.bone_idx] + np.einsum("tij,j->ti", self._src_R_w[:, lfa_sp.bone_idx], lfa_sp.p1_local)
                b1_all = self._src_p_w[:, lfa_sp.bone_idx] + np.einsum("tij,j->ti", self._src_R_w[:, lfa_sp.bone_idx], lfa_sp.p2_local)
                a2_all = self._src_p_w[:, rfa_sp.bone_idx] + np.einsum("tij,j->ti", self._src_R_w[:, rfa_sp.bone_idx], rfa_sp.p1_local)
                b2_all = self._src_p_w[:, rfa_sp.bone_idx] + np.einsum("tij,j->ti", self._src_R_w[:, rfa_sp.bone_idx], rfa_sp.p2_local)
                m1_all = 0.5 * (a1_all + b1_all)
                m2_all = 0.5 * (a2_all + b2_all)
                d_mid_w = m1_all - m2_all
                d_mid_ref = np.einsum("tji,tj->ti", R_src_ref, d_mid_w)
                d_arm = np.linalg.norm(d_mid_ref, axis=1)
                u1_all = b1_all - a1_all
                u1_all /= np.maximum(np.linalg.norm(u1_all, axis=1, keepdims=True), 1e-8)
                u2_all = b2_all - a2_all
                u2_all /= np.maximum(np.linalg.norm(u2_all, axis=1, keepdims=True), 1e-8)
                perp_w = np.cross(u1_all, u2_all)
                pn_all = np.linalg.norm(perp_w, axis=1)
                for t in range(T):
                    dm_r = d_mid_ref[t]
                    mag_yz = math.hypot(float(dm_r[1]), float(dm_r[2]))
                    x_sc = 1.0 - 0.85 * smoothstep((mag_yz - 0.015 * self.h_s) / max(0.025 * self.h_s, 1e-5))
                    v_par = np.array([dm_r[0] * x_sc, dm_r[1], dm_r[2]], dtype=np.float64)
                    pn = float(pn_all[t])
                    w_skew = smoothstep((pn - 0.18) / 0.35)
                    if pn > 1e-4 and w_skew > 1e-4:
                        p_hat = perp_w[t] / pn
                        sd = float(np.dot(d_mid_w[t], p_hat))
                        v_skew_r = R_src_ref[t].T @ (sd * p_hat)
                        v_arm_raw[t] = w_skew * (v_skew_r + 0.15 * v_par) + (1.0 - w_skew) * v_par
                    else:
                        v_arm_raw[t] = v_par
            else:
                sj_a, sj_b = self.node_src_joints[ni_lfa], self.node_src_joints[ni_rfa]
                pa_s = self._src_p_w[:, sj_a] + np.einsum("tij,j->ti", self._src_R_w[:, sj_a], self.node_src_offsets[ni_lfa])
                pb_s = self._src_p_w[:, sj_b] + np.einsum("tij,j->ti", self._src_R_w[:, sj_b], self.node_src_offsets[ni_rfa])
                v_arm_raw = np.einsum("tji,tj->ti", R_src_ref, pa_s - pb_s)
                d_arm = np.linalg.norm(v_arm_raw, axis=1)

            near_arm = (g_arm < 0.22 * self.h_s) | (d_arm < 0.30 * self.h_s)
            v_arm_sm = _window_align_smooth(v_arm_raw, near_arm)
            arm_u_smpl_all = np.zeros((T, 3), dtype=np.float64)
            arm_gate_all = np.zeros(T, dtype=np.float64)
            for t in range(T):
                vs = v_arm_sm[t]
                vn = float(np.linalg.norm(vs))
                arm_u_smpl_all[t] = (vs / vn) if vn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                g_g = smoothstep((0.24 * self.h_s - float(g_arm[t])) / max(0.10 * self.h_s, 1e-5))
                d_g = smoothstep((0.32 * self.h_s - float(d_arm[t])) / max(0.10 * self.h_s, 1e-5))
                arm_gate_all[t] = max(g_g, d_g)

        hips_bi = self.hips_bi
        M_smpl_to_hips = self.rest[hips_bi, :3, :3].T @ self.c_smpl_to_tgt

        for r_a, r_b in CONTRALATERAL_ARM_CROSS_PAIRS:
            if r_a not in self._node_role_to_idx or r_b not in self._node_role_to_idx:
                continue
            ni_a = self._node_role_to_idx[r_a]
            ni_b = self._node_role_to_idx[r_b]
            bi_a = self.node_tgt_bones[ni_a]
            bi_b = self.node_tgt_bones[ni_b]
            off_a = self.node_tgt_offsets[ni_a]
            off_b = self.node_tgt_offsets[ni_b]
            sj_a = self.node_src_joints[ni_a]
            sj_b = self.node_src_joints[ni_b]
            soff_a = self.node_src_offsets[ni_a]
            soff_b = self.node_src_offsets[ni_b]

            pa_s = self._src_p_w[:, sj_a] + np.einsum("tij,j->ti", self._src_R_w[:, sj_a], soff_a)
            pb_s = self._src_p_w[:, sj_b] + np.einsum("tij,j->ti", self._src_R_w[:, sj_b], soff_b)
            g_s = self._g_src_node[:, ni_a, ni_b]

            h_ref_all = np.zeros((T, 3), dtype=np.float64)
            h_ord_all = np.zeros((T, 3), dtype=np.float64)
            s_min_all = np.zeros(T, dtype=np.float64)
            w_gate_all = np.zeros(T, dtype=np.float64)

            prim_a = self.node_tgt_prims[ni_a]
            prim_b = self.node_tgt_prims[ni_b]
            r_a_est = float(prim_a.radius) if (prim_a is not None and prim_a.kind == "capsule") else (
                float(np.min(prim_a.radii)) if (prim_a is not None and prim_a.kind == "ellipsoid") else 0.025 * self.h_t
            )
            r_b_est = float(prim_b.radius) if (prim_b is not None and prim_b.kind == "capsule") else (
                float(np.min(prim_b.radii)) if (prim_b is not None and prim_b.kind == "ellipsoid") else 0.025 * self.h_t
            )

            is_fa_pair = (r_a == "LeftForeArm" and r_b == "RightForeArm")

            if is_fa_pair and arm_u_smpl_all is not None and arm_gate_all is not None:
                gate_base = arm_gate_all
                s_cross_min = 0.25 * (r_a_est + r_b_est)
                ord_scale = 0.65
                ord_ref_bi = ref_bi
                for t in range(T):
                    hr = M_smpl_to_ref @ arm_u_smpl_all[t]
                    hr /= max(float(np.linalg.norm(hr)), 1e-12)
                    h_ref_all[t] = hr
                    h_ord_all[t] = hr
                    s_min_all[t] = s_cross_min
                    w_gate_all[t] = ord_scale * float(gate_base[t])
            else:
                # For hand-vs-forearm and hand-vs-hand crossings, smooth exact source closest-point normal
                # + separation in the upright Pelvis Facing Frame `R_face` (immune to torso side-bend!)
                v_face = np.einsum("tji,tj->ti", self._src_R_face, pa_s - pb_s)
                d_s = np.linalg.norm(v_face, axis=1)
                v_cue = v_face.copy()
                v_cue[:, 0] *= 0.35
                v_cue[:, 1] *= 1.25
                v_cue[:, 2] *= 1.25

                pa_spr = self._src_prims.get(r_a)
                pb_spr = self._src_prims.get(r_b)
                if pa_spr is not None and pb_spr is not None:
                    for t in range(T):
                        if d_s[t] < 0.32 * self.h_s or g_s[t] < 0.24 * self.h_s:
                            hits_s = eval_primitive_pair_sdf(
                                pa_spr,
                                self._src_p_w[t, pa_spr.bone_idx],
                                self._src_R_w[t, pa_spr.bone_idx],
                                pb_spr,
                                self._src_p_w[t, pb_spr.bone_idx],
                                self._src_R_w[t, pb_spr.bone_idx],
                            )
                            best_s = min(hits_s, key=lambda h: h[0])
                            ns_f = self._src_R_face[t].T @ best_s[3]
                            ns_w = np.array([0.35 * ns_f[0], 1.25 * ns_f[1], 1.25 * ns_f[2]], dtype=np.float64)
                            nrm_c = float(np.linalg.norm(v_cue[t]))
                            v_cue[t] = v_cue[t] + (0.75 * max(nrm_c, 0.05 * self.h_s)) * ns_w

                near_p = (g_s < 0.20 * self.h_s) | (d_s < 0.28 * self.h_s)
                v_sm = _window_align_smooth(v_cue, near_p)
                u_face = v_sm / np.maximum(np.linalg.norm(v_sm, axis=1, keepdims=True), 1e-8)
                u_w_src = np.einsum("tij,tj->ti", self._src_R_face, u_face)
                u_in_sp2 = np.einsum("tji,tj->ti", R_src_ref, u_w_src)
                u_in_hips = np.einsum("tji,tj->ti", self._src_R_w[:, 0], u_w_src)

                gate_base = np.zeros(T, dtype=np.float64)
                s_cross_min = 0.25 * (r_a_est + r_b_est)
                ord_scale = 0.55
                ord_ref_bi = hips_bi
                for t in range(T):
                    hr_sp2 = M_smpl_to_ref @ u_in_sp2[t]
                    hr_sp2 /= max(float(np.linalg.norm(hr_sp2)), 1e-12)
                    h_ref_all[t] = hr_sp2

                    hr_hp = M_smpl_to_hips @ u_in_hips[t]
                    hr_hp /= max(float(np.linalg.norm(hr_hp)), 1e-12)
                    h_ord_all[t] = hr_hp

                    g_g = smoothstep((0.20 * self.h_s - float(g_s[t])) / max(0.10 * self.h_s, 1e-5))
                    d_g = smoothstep((0.30 * self.h_s - float(d_s[t])) / max(0.10 * self.h_s, 1e-5))
                    gate_base[t] = max(g_g, d_g)
                    s_min_all[t] = s_cross_min
                    w_gate_all[t] = ord_scale * float(gate_base[t])

            c_id = len(cross_u_ref_list)
            self._cross_role_to_idx[(r_a, r_b)] = c_id
            cross_u_ref_list.append(h_ref_all)
            cross_gate_list.append(gate_base)
            self._ord_specs.append((bi_a, off_a, bi_b, off_b, h_ord_all, s_min_all, w_gate_all, ord_ref_bi, False))

        if cross_u_ref_list:
            self._cross_u_ref = np.stack(cross_u_ref_list, axis=1)   # (T, n_cross, 3)
            self._cross_gate = np.stack(cross_gate_list, axis=1)     # (T, n_cross)
        else:
            self._cross_u_ref = np.zeros((T, 0, 3), dtype=np.float64)
            self._cross_gate = np.zeros((T, 0), dtype=np.float64)

    def _precompute_window_signature(self) -> None:
        """Scale-invariant per-frame limb direction signature for automatic windowed offset detection."""
        T = self.T_total
        pairs_sig = [
            ("Hips", "Head"),
            ("LeftArm", "LeftForeArm"),
            ("LeftForeArm", "LeftHand"),
            ("RightArm", "RightForeArm"),
            ("RightForeArm", "RightHand"),
            ("LeftUpLeg", "LeftLeg"),
            ("RightUpLeg", "RightLeg"),
        ]
        self._sig_pairs: list[tuple[int, int, int, int]] = []
        for ra, rb in pairs_sig:
            if ra in self.bidx and rb in self.bidx:
                self._sig_pairs.append(
                    (self.bidx[ra], self.bidx[rb], SMPLH_ROLE_TO_IDX[ra], SMPLH_ROLE_TO_IDX[rb])
                )
        n_s = len(self._sig_pairs)
        sig = np.zeros((T, n_s, 3), dtype=np.float64)
        for k, (_, _, sja, sjb) in enumerate(self._sig_pairs):
            v = self._src_p_w[:, sjb] - self._src_p_w[:, sja]
            v_c = np.einsum("tji,tj->ti", self._src_R_face, v)
            nrm = np.maximum(np.linalg.norm(v_c, axis=-1, keepdims=True), 1e-6)
            sig[:, k] = v_c / nrm
        self._src_sig = sig.reshape(T, n_s * 3)

    def _detect_window_offset(self, world_pos_all: np.ndarray, world_rot_all: np.ndarray) -> int:
        """Automatically detect exact global frame offset `f0` for overlapping-window solves."""
        T_win = len(world_pos_all)
        if T_win >= self.T_total or len(self._sig_pairs) == 0:
            return 0
        # Build matching canonical unit-direction signature for the window
        n_s = len(self._sig_pairs)
        win_sig = np.zeros((T_win, n_s, 3), dtype=np.float64)
        i_lu = self.bidx.get("LeftUpLeg")
        i_ru = self.bidx.get("RightUpLeg")
        i_la = self.bidx.get("LeftArm")
        i_ra = self.bidx.get("RightArm")

        R_face_w = np.empty((T_win, 3, 3), dtype=np.float64)
        for t in range(T_win):
            R_face_w[t] = _pelvis_facing_frame(
                world_pos_all[t, i_lu] if i_lu is not None else None,
                world_pos_all[t, i_ru] if i_ru is not None else None,
                world_pos_all[t, i_la] if i_la is not None else None,
                world_pos_all[t, i_ra] if i_ra is not None else None,
                world_rot_all[t, self.hips_bi],
                self.rest_left_in_hips,
                self.cm.up,
            )
        for k, (bia, bib, _, _) in enumerate(self._sig_pairs):
            v = world_pos_all[:, bib] - world_pos_all[:, bia]
            v_c = np.einsum("tji,tj->ti", R_face_w, v)
            nrm = np.maximum(np.linalg.norm(v_c, axis=-1, keepdims=True), 1e-6)
            win_sig[:, k] = v_c / nrm
        ws_flat = win_sig.reshape(T_win, n_s * 3)

        max_f0 = self.T_total - T_win
        # Search all valid offsets with tiny monotonic tie-breaker after previous window
        best_f0 = 0
        best_err = float("inf")
        prefer_after = (
            self._prev_win_offset is not None
            and self._prev_win_offset + T_win < self.T_total
        )
        for f0 in range(max_f0 + 1):
            diff = ws_flat - self._src_sig[f0 : f0 + T_win]
            err = float(np.mean(diff * diff))
            # Monotonic tie-breaker ONLY when two windows have near-identical MSE (e.g. static clips)
            if prefer_after and f0 <= (self._prev_win_offset or 0):
                err += 1e-6
            if err < best_err:
                best_err = err
                best_f0 = f0
        return best_f0

    def set_window_offset(self, offset: int, *, explicit_global_t: bool = False) -> None:
        """Manually set the global frame offset (useful for custom external window slicing)."""
        self._win_offset = max(0, min(int(offset), max(0, self.T_total - 1)))
        self._explicit_frame_offset = bool(explicit_global_t)
        self._prev_win_offset = self._win_offset
        self._bres_key = (-1, -1, -1)
        self._bpen_key = (-1, -1, -1)
        self._bplk_key = (-1, -1, -1)
        self._bplk_gen = ""
        self._last_fstate = None
        self._last_plucker_state = None

    @property
    def _window_offset(self) -> int:
        """Active global clip frame offset for the current solve window."""
        return self._win_offset

    def _init_default_window_targets(self) -> None:
        """Populate default world-space Laplacian targets for full-clip direct calls."""
        T = self.T_total
        N = self.N_nodes
        self._win_offset = 0
        self._win_T = T
        self._win_L_mat = np.empty((T, N, N), dtype=np.float64)
        self._win_L_star = np.empty((T, N, 3), dtype=np.float64)
        self._win_R_face = np.empty((T, 3, 3), dtype=np.float64)
        eye_n = np.eye(N, dtype=np.float64)
        R_face_rest = np.column_stack([self.cm.left, self.cm.up, self.cm.fwd])
        for t in range(T):
            w_t = self._w_im[t]
            self._win_L_mat[t] = eye_n - w_t
            self._win_R_face[t] = R_face_rest
            L_c = np.einsum("ij,ijk->ik", w_t, self._base_e_star[t])
            self._win_L_star[t] = L_c @ R_face_rest.T

    def _ensure_model_caches(self, state: Any) -> np.ndarray:
        """Build per-DoF axial mask & Plucker screw DoF index arrays once per IK model."""
        model = getattr(state, "_model", None)
        mid = id(model) if model is not None else -1
        if self._cached_model_id == mid and self._cached_nv == state.nv and len(self._axial_dof_mask) == state.nv:
            return self._axial_dof_mask
        mask = np.ones(state.nv, dtype=np.float64)
        rot_ai, rot_c, rot_bi, rot_q = [], [], [], []
        nr_ai, nr_c, nr_bi, nr_q = [], [], [], []
        self._root_q0 = 0
        if model is not None:
            n_bones = len(model.names)
            for aj in model.active_joints:
                if aj.role in AXIAL_ROLES:
                    mask[aj.q_start : aj.q_end] = float(self.cfg.gamma_axial)
                if aj.kind == "root6":
                    self._root_q0 = int(aj.q_start)
                    for c in range(3):
                        rot_ai.append(aj.active_idx)
                        rot_c.append(c)
                        rot_bi.append(aj.bone_idx)
                        rot_q.append(aj.q_start + 3 + c)
                else:
                    for c in range(aj.dof):
                        rot_ai.append(aj.active_idx)
                        rot_c.append(c)
                        rot_bi.append(aj.bone_idx)
                        rot_q.append(aj.q_start + c)
                        nr_ai.append(aj.active_idx)
                        nr_c.append(c)
                        nr_bi.append(aj.bone_idx)
                        nr_q.append(aj.q_start + c)
            self._rot_ai_idx = np.array(rot_ai, dtype=np.int32)
            self._rot_col_c = np.array(rot_c, dtype=np.int32)
            self._rot_bone_idx = np.array(rot_bi, dtype=np.int32)
            self._rot_q_cols = np.array(rot_q, dtype=np.int32)
            self._nr_ai_idx = np.array(nr_ai, dtype=np.int32)
            self._nr_col_c = np.array(nr_c, dtype=np.int32)
            self._nr_bone_idx = np.array(nr_bi, dtype=np.int32)
            self._nr_q_cols = np.array(nr_q, dtype=np.int32)

            # Build float64 ancestor masks (n_bones, n_nr) and (N_nodes, n_rot) for zero-loop Plucker BLAS!
            n_act = len(model.active_joints)
            anc_act = np.zeros((n_bones, n_act), dtype=np.float64)
            for bi in range(n_bones):
                for ai in model.bone_ancestors[bi]:
                    anc_act[bi, ai] = 1.0
            self._bone_nr_anc_f = np.ascontiguousarray(anc_act[:, self._nr_ai_idx])
            self._node_rot_anc_f = (
                np.ascontiguousarray(anc_act[self._node_bones_arr][:, self._rot_ai_idx])
                if self.N_nodes > 0
                else np.zeros((0, len(rot_ai)), dtype=np.float64)
            )
            self._nr_axial_mask = mask[self._nr_q_cols].copy()
        else:
            self._rot_ai_idx = np.zeros(0, dtype=np.int32)
            self._nr_ai_idx = np.zeros(0, dtype=np.int32)
            self._bone_nr_anc_f = np.zeros((0, 0), dtype=np.float64)
            self._node_rot_anc_f = np.zeros((0, 0), dtype=np.float64)
            self._nr_axial_mask = np.ones(0, dtype=np.float64)
        self._cached_model_id = mid
        self._cached_nv = state.nv
        self._axial_dof_mask = mask
        self._pair_anc_cache.clear()
        self._last_plucker_state = None
        self._last_fstate = None
        self._bres_key = (-1, -1, -1)
        self._bpen_key = (-1, -1, -1)
        self._bplk_key = (-1, -1, -1)
        self._bplk_gen = ""
        return mask

    def _get_plucker_frame(self, state: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute and cache per-frame 6D Plucker screw axes `(S_rot, M_rot, S_nr, M_nr)` ONCE per `FKFrameState`."""
        if state is self._last_plucker_state:
            return self._last_S_rot, self._last_M_rot, self._last_S_nr, self._last_M_nr
        pos = state.pos
        S_w = state._S_w
        # All rotational DoFs (including root6 rot): S (n_rot, 3), M = P x S (n_rot, 3)
        S_rot = S_w[self._rot_ai_idx, :, self._rot_col_c]
        P_rot = pos[self._rot_bone_idx]
        M_rot = np.empty_like(S_rot)
        M_rot[:, 0] = P_rot[:, 1] * S_rot[:, 2] - P_rot[:, 2] * S_rot[:, 1]
        M_rot[:, 1] = P_rot[:, 2] * S_rot[:, 0] - P_rot[:, 0] * S_rot[:, 2]
        M_rot[:, 2] = P_rot[:, 0] * S_rot[:, 1] - P_rot[:, 1] * S_rot[:, 0]

        S_nr = S_w[self._nr_ai_idx, :, self._nr_col_c]
        P_nr = pos[self._nr_bone_idx]
        M_nr = np.empty_like(S_nr)
        M_nr[:, 0] = P_nr[:, 1] * S_nr[:, 2] - P_nr[:, 2] * S_nr[:, 1]
        M_nr[:, 1] = P_nr[:, 2] * S_nr[:, 0] - P_nr[:, 0] * S_nr[:, 2]
        M_nr[:, 2] = P_nr[:, 0] * S_nr[:, 1] - P_nr[:, 1] * S_nr[:, 0]

        self._last_plucker_state = state
        self._last_S_rot = S_rot
        self._last_M_rot = M_rot
        self._last_S_nr = S_nr
        self._last_M_nr = M_nr
        return S_rot, M_rot, S_nr, M_nr

    def _batch_rel_normal_jacobians(
        self,
        state: Any,
        bi_a: np.ndarray,
        c_a: np.ndarray,
        bi_b: np.ndarray,
        c_b: np.ndarray,
        n_w: np.ndarray,
        is_limb_ax: np.ndarray,
        use_asym: bool,
        axial_mask: np.ndarray,
    ) -> np.ndarray:
        """Zero-loop Plucker BLAS `(K, nv)` screw Jacobians `n_w_k @ (J_p(bi_a_k, c_a_k) - J_p(bi_b_k, c_b_k))`."""
        K = len(bi_a)
        nv = int(state.nv)
        if K == 0:
            return np.zeros((0, nv), dtype=np.float64)
        model = getattr(state, "_model", None)
        S_w = getattr(state, "_S_w", None)
        if model is None or S_w is None:
            G = np.empty((K, nv), dtype=np.float64)
            for k in range(K):
                G[k] = n_w[k] @ (state.point_jacobian(int(bi_a[k]), c_a[k]) - state.point_jacobian(int(bi_b[k]), c_b[k]))
            if use_asym and np.any(is_limb_ax):
                G[is_limb_ax] *= axial_mask[None, :]
            return G

        _, _, S_nr, M_nr = self._get_plucker_frame(state)
        # ((c - P_d) x n) . S_d = (c x n) . S_d + n . M_d  (rank-6 Plucker factorization!)
        ca_x_n = np.empty_like(c_a)
        ca_x_n[:, 0] = c_a[:, 1] * n_w[:, 2] - c_a[:, 2] * n_w[:, 1]
        ca_x_n[:, 1] = c_a[:, 2] * n_w[:, 0] - c_a[:, 0] * n_w[:, 2]
        ca_x_n[:, 2] = c_a[:, 0] * n_w[:, 1] - c_a[:, 1] * n_w[:, 0]

        cb_x_n = np.empty_like(c_b)
        cb_x_n[:, 0] = c_b[:, 1] * n_w[:, 2] - c_b[:, 2] * n_w[:, 1]
        cb_x_n[:, 1] = c_b[:, 2] * n_w[:, 0] - c_b[:, 0] * n_w[:, 2]
        cb_x_n[:, 2] = c_b[:, 0] * n_w[:, 1] - c_b[:, 1] * n_w[:, 0]

        n_dot_M = n_w @ M_nr.T  # (K, n_nr)
        term_a = ca_x_n @ S_nr.T + n_dot_M
        term_b = cb_x_n @ S_nr.T + n_dot_M

        G_nr = self._bone_nr_anc_f[bi_a] * term_a - self._bone_nr_anc_f[bi_b] * term_b
        if use_asym and np.any(is_limb_ax):
            G_nr[is_limb_ax] *= self._nr_axial_mask[None, :]

        G = np.zeros((K, nv), dtype=np.float64)
        G[:, self._nr_q_cols] = G_nr
        return G

    def _get_pair_ancestors(
        self,
        model: Any,
        bi_a: int,
        bi_b: int,
    ) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
        """Return cached `(anc_a_only, anc_b_only, anc_common)` specs `(a_idx, bone_idx, rot_q0, rot_dof)`."""
        key = (bi_a, bi_b)
        cached = self._pair_anc_cache.get(key)
        if cached is not None:
            return cached
        anc_a = model.bone_ancestors[bi_a]
        anc_b = model.bone_ancestors[bi_b]
        set_a = set(anc_a)
        set_b = set(anc_b)
        ajs = model.active_joints

        def _spec(ai: int) -> tuple[int, int, int, int]:
            aj = ajs[ai]
            if aj.kind == "root6":
                return (ai, aj.bone_idx, aj.q_start + 3, 3)
            return (ai, aj.bone_idx, aj.q_start, aj.dof)

        a_only = [_spec(ai) for ai in anc_a if ai not in set_b]
        b_only = [_spec(ai) for ai in anc_b if ai not in set_a]
        common = [_spec(ai) for ai in anc_a if ai in set_b]
        res = (a_only, b_only, common)
        self._pair_anc_cache[key] = res
        return res

    def _fast_rel_normal_jacobian(
        self,
        state: Any,
        bi_a: int,
        c_a: np.ndarray,
        bi_b: int,
        c_b: np.ndarray,
        n_w: np.ndarray,
    ) -> np.ndarray:
        """Exact `n_w @ (J_p(bi_a, c_a) - J_p(bi_b, c_b))` without `np.cross` overhead (< 5 us)."""
        model = getattr(state, "_model", None)
        S_w = getattr(state, "_S_w", None)
        if model is None or S_w is None:
            return n_w @ (state.point_jacobian(bi_a, c_a) - state.point_jacobian(bi_b, c_b))

        nv = int(state.nv)
        g = np.zeros(nv, dtype=np.float64)
        pos = state.pos
        nx, ny, nz = float(n_w[0]), float(n_w[1]), float(n_w[2])
        ax, ay, az = float(c_a[0]), float(c_a[1]), float(c_a[2])
        bx, by, bz = float(c_b[0]), float(c_b[1]), float(c_b[2])
        a_only, b_only, common = self._get_pair_ancestors(model, bi_a, bi_b)

        # Pure A ancestors: ((c_a - p_k) x n_w) . S_k
        for ai, j_bi, q0, dof in a_only:
            pj = pos[j_bi]
            rx = ax - float(pj[0])
            ry = ay - float(pj[1])
            rz = az - float(pj[2])
            mx = ry * nz - rz * ny
            my = rz * nx - rx * nz
            mz = rx * ny - ry * nx
            S = S_w[ai]
            for c in range(dof):
                g[q0 + c] = mx * float(S[0, c]) + my * float(S[1, c]) + mz * float(S[2, c])

        # Pure B ancestors: -((c_b - p_k) x n_w) . S_k
        for ai, j_bi, q0, dof in b_only:
            pj = pos[j_bi]
            rx = bx - float(pj[0])
            ry = by - float(pj[1])
            rz = bz - float(pj[2])
            mx = ry * nz - rz * ny
            my = rz * nx - rx * nz
            mz = rx * ny - ry * nx
            S = S_w[ai]
            for c in range(dof):
                g[q0 + c] = -(mx * float(S[0, c]) + my * float(S[1, c]) + mz * float(S[2, c]))

        # Common ancestors: ((c_a - c_b) x n_w) . S_k (identically 0 for exact closest witness pairs!)
        dx, dy, dz = ax - bx, ay - by, az - bz
        mx = dy * nz - dz * ny
        my = dz * nx - dx * nz
        mz = dx * ny - dy * nx
        if abs(mx) + abs(my) + abs(mz) > 1e-12:
            for ai, _, q0, dof in common:
                S = S_w[ai]
                for c in range(dof):
                    g[q0 + c] = mx * float(S[0, c]) + my * float(S[1, c]) + mz * float(S[2, c])
        return g

    def _fast_ordering_jacobian(
        self,
        state: Any,
        bi_a: int,
        p_a: np.ndarray,
        bi_b: int,
        c_b: np.ndarray,
        h_w: np.ndarray,
        ref_bi: int | None = None,
    ) -> np.ndarray:
        """Exact SE(3)-invariant screw Jacobian of `(R_ref h_loc)^T (p_a - c_b)` without `np.cross`."""
        rb = bi_b if ref_bi is None else int(ref_bi)
        model = getattr(state, "_model", None)
        S_w = getattr(state, "_S_w", None)
        if model is None or S_w is None:
            return h_w @ (state.point_jacobian(bi_a, p_a) - state.point_jacobian(bi_b, c_b)) + np.cross(h_w, p_a - c_b) @ state.omega_jacobian(rb)

        nv = int(state.nv)
        g = np.zeros(nv, dtype=np.float64)
        pos = state.pos
        hx, hy, hz = float(h_w[0]), float(h_w[1]), float(h_w[2])
        ax, ay, az = float(p_a[0]), float(p_a[1]), float(p_a[2])
        if rb == bi_b:
            a_only, b_only, _ = self._get_pair_ancestors(model, bi_a, bi_b)
            # Common ancestors cancel identically! Pure A gets +((p_a - p_k) x h_w) . S_k, pure B gets -((p_a - p_k) x h_w) . S_k!
            for ai, j_bi, q0, dof in a_only:
                pj = pos[j_bi]
                rx = ax - float(pj[0])
                ry = ay - float(pj[1])
                rz = az - float(pj[2])
                mx = ry * hz - rz * hy
                my = rz * hx - rx * hz
                mz = rx * hy - ry * hx
                S = S_w[ai]
                for c in range(dof):
                    g[q0 + c] = mx * float(S[0, c]) + my * float(S[1, c]) + mz * float(S[2, c])

            for ai, j_bi, q0, dof in b_only:
                pj = pos[j_bi]
                rx = ax - float(pj[0])
                ry = ay - float(pj[1])
                rz = az - float(pj[2])
                mx = ry * hz - rz * hy
                my = rz * hx - rx * hz
                mz = rx * hy - ry * hx
                S = S_w[ai]
                for c in range(dof):
                    g[q0 + c] = -(mx * float(S[0, c]) + my * float(S[1, c]) + mz * float(S[2, c]))
            return g

        # General 3-bone SE(3)-invariant Jacobian: (R_ref h_loc)^T (p_a - c_b)
        # Note: root6/ref ancestors cancel identically; compute exact Plucker terms over non-root joints!
        self._ensure_model_caches(state)
        bx, by, bz = float(c_b[0]), float(c_b[1]), float(c_b[2])
        _, _, S_nr, M_nr = self._get_plucker_frame(state)
        pax = np.array([ay * hz - az * hy, az * hx - ax * hz, ax * hy - ay * hx], dtype=np.float64)
        cbx = np.array([by * hz - bz * hy, bz * hx - bx * hz, bx * hy - by * hx], dtype=np.float64)
        h_dot_M = h_w @ M_nr.T
        term_a = pax @ S_nr.T + h_dot_M
        term_b = cbx @ S_nr.T + h_dot_M
        term_r = (pax - cbx) @ S_nr.T
        g_nr = (
            self._bone_nr_anc_f[bi_a] * term_a
            - self._bone_nr_anc_f[bi_b] * term_b
            - self._bone_nr_anc_f[rb] * term_r
        )
        g[self._nr_q_cols] = g_nr
        return g

    def _orient_crossing_normals_batch(
        self,
        nw: np.ndarray,
        phi: np.ndarray,
        r_sum: np.ndarray,
        cross_idx: np.ndarray,
        cross_sgn: np.ndarray,
        rot_ref: np.ndarray,
        tg_vals: np.ndarray,
    ) -> np.ndarray:
        """Smoothly align contralateral arm/hand contact normals with smoothed crossing hemisphere on deep overlap."""
        if self._cross_u_ref.shape[1] == 0 or len(nw) == 0:
            return nw
        deep = (cross_idx >= 0) & (phi < -0.20 * np.maximum(r_sum, 1e-4))
        if not np.any(deep):
            return nw
        out = nw.copy()
        di = np.flatnonzero(deep)
        ci = cross_idx[di]
        tg_d = tg_vals[di]
        gate_d = self._cross_gate[tg_d, ci]
        use = gate_d > 1e-3
        if not np.any(use):
            return out
        di = di[use]
        ci = ci[use]
        tg_d = tg_d[use]
        gate_d = gate_d[use]
        u_loc = self._cross_u_ref[tg_d, ci]  # (M, 3)
        u_w = np.einsum("mij,mj->mi", rot_ref[di], u_loc) * cross_sgn[di, None]
        # Smooth depth weight: 0 at phi = -0.20*(rA+rB), ramping smoothly to 1 by phi = -0.55*(rA+rB)
        r_d = np.maximum(r_sum[di], 1e-4)
        alpha = np.clip((-phi[di] / r_d - 0.20) / 0.35, 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha) * np.minimum(1.0, gate_d * 2.0)
        # If raw normal points opposite to smoothed source crossing hemisphere, flip its component along u_w cleanly!
        dot_nu = np.sum(out[di] * u_w, axis=1)
        n_aligned = np.where((dot_nu < 0.0)[:, None], out[di] - (2.0 * dot_nu)[:, None] * u_w, out[di])
        blended = (1.0 - alpha[:, None]) * out[di] + alpha[:, None] * (0.45 * n_aligned + 0.55 * u_w)
        bnrm = np.linalg.norm(blended, axis=1, keepdims=True)
        out[di] = np.where(bnrm > 1e-8, blended / np.maximum(bnrm, 1e-8), u_w)
        return out

    # ------------------------------------------------------------------
    # Exact GeometryHook Protocol Implementation
    # ------------------------------------------------------------------

    def axial_stiffness_scale(self) -> dict[str, float]:
        """Boost axial posture compliance resistance to prevent torso/head recoil."""
        return {
            "Spine": float(self.cfg.axial_stiffness_spine),
            "Spine1": float(self.cfg.axial_stiffness_spine),
            "Spine2": float(self.cfg.axial_stiffness_chest),
            "Neck": float(self.cfg.axial_stiffness_neck),
            "Head": float(self.cfg.axial_stiffness_head),
        }

    @staticmethod
    def _forearm_roll_angle(
        R_arm: np.ndarray,
        R_fa: np.ndarray,
        spec: tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[float, np.ndarray]:
        """Exact minimal-arc swing-twist forearm pronation angle `phi` and Hopf-fibration world gradient axis `g_w`."""
        _, _, u_fa_loc, e_p, _, u_r_a, ep_r_a, eq_r_a = spec
        R_rel = R_arm.T @ R_fa
        u_cur = R_rel @ u_fa_loc
        R_bend = minimal_arc_rot(u_r_a, u_cur)
        ep_cur = R_rel @ e_p
        phi = math.atan2(float(np.dot(ep_cur, R_bend @ eq_r_a)), float(np.dot(ep_cur, R_bend @ ep_r_a)))
        denom = max(1.0 + float(np.dot(u_r_a, u_cur)), 1e-4)
        g_w = (R_arm @ (u_cur + u_r_a)) / denom
        return phi, g_w

    @classmethod
    def _forearm_roll_angle_batch(
        cls,
        R_arm_all: np.ndarray,
        R_fa_all: np.ndarray,
        spec: tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized `(T,)` pronation angles and `(T, 3)` Hopf-fibration gradient axes (exact parallel-transport identity)."""
        _, _, u_fa_loc, e_p, _, u_r_a, ep_r_a, eq_r_a = spec
        R_rel = np.matmul(R_arm_all.swapaxes(-1, -2), R_fa_all)  # (T, 3, 3)
        u_cur = np.einsum("tij,j->ti", R_rel, u_fa_loc)          # (T, 3)
        ep_cur = np.einsum("tij,j->ti", R_rel, e_p)              # (T, 3)
        c = u_cur @ u_r_a                                         # (T,)
        one_plus_c = 1.0 + c
        denom = np.maximum(one_plus_c, 1e-4)
        # Since ep_r_a, eq_r_a are perp to u_r_a and ep_cur is perp to u_cur:
        #   ep_cur . (R_bend x) = (ep_cur . x) - ((u_cur . x) * (ep_cur . u_r_a)) / (1 + c)
        ep_dot_ur = ep_cur @ u_r_a
        inv_opc = 1.0 / np.maximum(one_plus_c, 1e-12)
        cos_num = (ep_cur @ ep_r_a) - (u_cur @ ep_r_a) * ep_dot_ur * inv_opc
        sin_num = (ep_cur @ eq_r_a) - (u_cur @ eq_r_a) * ep_dot_ur * inv_opc
        phi = np.arctan2(sin_num, cos_num)
        g_w = np.einsum("tij,tj->ti", R_arm_all, u_cur + u_r_a[None, :]) / denom[:, None]
        # Exact fallback for near-antipodal (180-deg elbow hyper-extension) edge frames
        antipodal = one_plus_c < 1e-6
        if np.any(antipodal):
            for ti in np.flatnonzero(antipodal):
                ti_i = int(ti)
                phi[ti_i], g_w[ti_i] = cls._forearm_roll_angle(R_arm_all[ti_i], R_fa_all[ti_i], spec)
        return phi, g_w

    def pre_outer_pass(
        self,
        world_pos_all: np.ndarray,
        world_rot_all: np.ndarray,
        outer_iter: int,
        frame_offset: int | None = None,
    ) -> None:
        """Pre-IK SAIG reachability surface projection + target Laplacian update before each outer pass."""
        self._outer_iter = int(outer_iter)
        self._bres_key = (-1, -1, -1)
        self._bpen_key = (-1, -1, -1)
        self._bplk_key = (-1, -1, -1)
        self._bplk_gen = ""
        self._last_fstate = None
        self._last_plucker_state = None
        T_win = len(world_pos_all)
        if frame_offset is not None:
            self._win_offset = max(0, min(int(frame_offset), max(0, self.T_total - 1)))
            self._explicit_frame_offset = True
            self._prev_win_offset = self._win_offset
            if outer_iter == 0:
                self._alm_ever_mask = np.zeros((T_win, len(self._hard_pair_indices)), dtype=bool)
        elif outer_iter == 0:
            self._explicit_frame_offset = False
            if T_win >= self.T_total:
                self._win_offset = 0
            else:
                self._win_offset = self._detect_window_offset(world_pos_all, world_rot_all)
            self._prev_win_offset = self._win_offset
            self._alm_ever_mask = np.zeros((T_win, len(self._hard_pair_indices)), dtype=bool)

        if outer_iter == 0 and self._roll_specs:
            warm_roll = np.empty((T_win, len(self._roll_specs)), dtype=np.float64)
            for k, sp in enumerate(self._roll_specs):
                bi_arm, bi_fa = sp[0], sp[1]
                warm_roll[:, k], _ = self._forearm_roll_angle_batch(
                    world_rot_all[:, bi_arm], world_rot_all[:, bi_fa], sp
                )
            self._win_warm_roll = warm_roll

        self._win_T = T_win
        N = self.N_nodes
        self._win_L_mat = np.empty((T_win, N, N), dtype=np.float64)
        self._win_L_star = np.empty((T_win, N, 3), dtype=np.float64)
        self._win_R_face = np.empty((T_win, 3, 3), dtype=np.float64)

        eye_n = np.eye(N, dtype=np.float64)
        i_lu = self.bidx.get("LeftUpLeg")
        i_ru = self.bidx.get("RightUpLeg")
        i_la = self.bidx.get("LeftArm")
        i_ra = self.bidx.get("RightArm")

        # Anchor roles subject to SAIG reachability projection
        anchor_roles_info: list[tuple[int, int, np.ndarray, list[CollisionPrimitive]]] = []
        for ar in ("Head", "Spine2", "Hips"):
            if ar in self._node_role_to_idx:
                ni = self._node_role_to_idx[ar]
                bi = self.node_tgt_bones[ni]
                off = self.node_tgt_offsets[ni]
                eff_r = ar if ar in self.cm.role_to_prim_indices else ("Spine1" if "Spine1" in self.cm.role_to_prim_indices else "Spine")
                p_list = [self.cm.primitives[pi] for pi in self.cm.role_to_prim_indices.get(eff_r, [])]
                anchor_roles_info.append((ni, bi, off, p_list))

        for t in range(T_win):
            tg = min(self._win_offset + t, self.T_total - 1)
            pos_t = world_pos_all[t]
            rot_t = world_rot_all[t]

            R_face = _pelvis_facing_frame(
                pos_t[i_lu] if i_lu is not None else None,
                pos_t[i_ru] if i_ru is not None else None,
                pos_t[i_la] if i_la is not None else None,
                pos_t[i_ra] if i_ra is not None else None,
                rot_t[self.hips_bi],
                self.rest_left_in_hips,
                self.cm.up,
            )
            self._win_R_face[t] = R_face

            w_t = self._w_im[tg]
            self._win_L_mat[t] = eye_n - w_t
            e_star = self._base_e_star[tg].copy()

            # Pre-IK SAIG Reachability Surface Projection (alternating BEFORE IK solves!)
            if self.cfg.enable_reach_projection and self._arm_reach_specs:
                for ni_hand, bi_sh, l_max, r_palm in self._arm_reach_specs:
                    s_e = pos_t[bi_sh]
                    for ni_anc, bi_anc, off_anc, prim_list in anchor_roles_info:
                        if not self._edge_mask[ni_hand, ni_anc]:
                            continue
                        p_anc = pos_t[bi_anc] + rot_t[bi_anc] @ off_anc
                        a_w = p_anc + R_face @ e_star[ni_hand, ni_anc]
                        dv = a_w - s_e
                        d_reach = float(np.linalg.norm(dv))
                        if d_reach > l_max:
                            # 6-step alternating projection onto B(s_e, l_max) \cap {phi_Cj >= r_palm}
                            a = a_w.copy()
                            for _ in range(6):
                                dvec = a - s_e
                                dn = float(np.linalg.norm(dvec))
                                if dn > l_max:
                                    a = s_e + (l_max / dn) * dvec
                                for pr in prim_list:
                                    pb = pos_t[pr.bone_idx]
                                    rb = rot_t[pr.bone_idx]
                                    if pr.kind == "ellipsoid":
                                        phi, _, _, nw = sdf_sphere_ellipsoid(
                                            a, r_palm, pb + rb @ pr.center_local, rb @ pr.rot_local, pr.radii
                                        )
                                    elif pr.kind == "round_cone":
                                        phi, _, _, nw = sdf_sphere_round_cone(
                                            a, r_palm, pb + rb @ pr.p1_local, pb + rb @ pr.p2_local, pr.r1, pr.r2
                                        )
                                    else:
                                        phi, _, _, nw = sdf_capsule_capsule(
                                            a, a, r_palm, pb + rb @ pr.p1_local, pb + rb @ pr.p2_local, pr.radius
                                        )
                                    if phi < 0.0:
                                        a = a - phi * nw
                            e_new = R_face.T @ (a - p_anc)
                            e_star[ni_hand, ni_anc] = e_new
                            e_star[ni_anc, ni_hand] = -e_new

            L_canon = np.einsum("ij,ijk->ik", w_t, e_star)
            self._win_L_star[t] = L_canon @ R_face.T

    def _resolve_frame_indices(self, state: Any) -> tuple[int, int]:
        """Map `state.t` (global `frame_offset + local_t` OR legacy window-local `local_t`) to `(local_t, global_t)`."""
        raw_t = int(state.t)
        f0 = self._win_offset
        T_w = self._win_T
        t_max_g = max(0, self.T_total - 1)

        # When `state.pos` is a view into a `(T_win, ...)` batch array, memory sharing disambiguates cleanly!
        pb = getattr(state.pos, "base", None)
        if isinstance(pb, np.ndarray) and pb.ndim == 3 and pb.shape[0] == T_w and T_w > 0:
            cand_g = raw_t - f0
            if self._explicit_frame_offset:
                if 0 <= cand_g < T_w and np.shares_memory(state.pos, pb[cand_g]):
                    return cand_g, min(raw_t, t_max_g)
                if 0 <= raw_t < T_w and np.shares_memory(state.pos, pb[raw_t]):
                    return raw_t, min(f0 + raw_t, t_max_g)
            else:
                if 0 <= raw_t < T_w and np.shares_memory(state.pos, pb[raw_t]):
                    return raw_t, min(f0 + raw_t, t_max_g)
                if 0 <= cand_g < T_w and np.shares_memory(state.pos, pb[cand_g]):
                    return cand_g, min(raw_t, t_max_g)

        if self._explicit_frame_offset:
            cand_g = raw_t - f0
            if 0 <= cand_g < T_w:
                return cand_g, min(raw_t, t_max_g)
            if 0 <= raw_t < T_w:
                return raw_t, min(f0 + raw_t, t_max_g)
            t_loc = max(0, min(cand_g, max(0, T_w - 1)))
            return t_loc, max(0, min(raw_t, t_max_g))

        if 0 <= raw_t < T_w:
            return raw_t, min(f0 + raw_t, t_max_g)
        cand_g = raw_t - f0
        if 0 <= cand_g < T_w:
            return cand_g, min(raw_t, t_max_g)
        t_loc = max(0, min(raw_t, max(0, T_w - 1)))
        return t_loc, max(0, min(f0 + t_loc, t_max_g))

    def _extract_window_bases(
        self, state: Any, t_loc: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]] | None:
        """If `state` is a slice view into a full `(T_win, ...)` FK batch, return `(pos_all, rot_all, Sw_all, key)`."""
        model = getattr(state, "_model", None)
        sw = getattr(state, "_S_w", None)
        if model is None or sw is None:
            return None
        pb = state.pos.base
        rb = state.rot.base
        sb = sw.base
        if not (isinstance(pb, np.ndarray) and isinstance(rb, np.ndarray) and isinstance(sb, np.ndarray)):
            return None
        T_w = self._win_T
        if T_w < 2 or pb.ndim != 3 or rb.ndim != 4 or sb.ndim != 4:
            return None
        if pb.shape[0] != T_w or rb.shape[0] != T_w or sb.shape[0] != T_w:
            return None
        if t_loc < 0 or t_loc >= T_w:
            return None
        if not (
            np.shares_memory(state.pos, pb[t_loc])
            and np.shares_memory(state.rot, rb[t_loc])
            and np.shares_memory(sw, sb[t_loc])
        ):
            return None
        return pb, rb, sb, (id(pb), id(rb), id(sb))

    def _get_batch_plucker(
        self,
        pos_all: np.ndarray,
        Sw_all: np.ndarray,
        key: tuple[int, int, int],
        *,
        force: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute & cache 6D Plucker screw axes `(S_rot, M_rot, S_nr, M_nr)` for all `T_win` frames at once."""
        if not force and key == self._bplk_key:
            return self._bplk_S_rot, self._bplk_M_rot, self._bplk_S_nr, self._bplk_M_nr
        # Sw_all[:, rot_ai, :, rot_c] has shape (n_rot, T, 3) -> transpose to (T, n_rot, 3)
        S_rot = np.ascontiguousarray(Sw_all[:, self._rot_ai_idx, :, self._rot_col_c].transpose(1, 0, 2))
        P_rot = pos_all[:, self._rot_bone_idx]
        M_rot = np.empty_like(S_rot)
        M_rot[:, :, 0] = P_rot[:, :, 1] * S_rot[:, :, 2] - P_rot[:, :, 2] * S_rot[:, :, 1]
        M_rot[:, :, 1] = P_rot[:, :, 2] * S_rot[:, :, 0] - P_rot[:, :, 0] * S_rot[:, :, 2]
        M_rot[:, :, 2] = P_rot[:, :, 0] * S_rot[:, :, 1] - P_rot[:, :, 1] * S_rot[:, :, 0]

        S_nr = np.ascontiguousarray(Sw_all[:, self._nr_ai_idx, :, self._nr_col_c].transpose(1, 0, 2))
        P_nr = pos_all[:, self._nr_bone_idx]
        M_nr = np.empty_like(S_nr)
        M_nr[:, :, 0] = P_nr[:, :, 1] * S_nr[:, :, 2] - P_nr[:, :, 2] * S_nr[:, :, 1]
        M_nr[:, :, 1] = P_nr[:, :, 2] * S_nr[:, :, 0] - P_nr[:, :, 0] * S_nr[:, :, 2]
        M_nr[:, :, 2] = P_nr[:, :, 0] * S_nr[:, :, 1] - P_nr[:, :, 1] * S_nr[:, :, 0]

        self._bplk_key = key
        self._bplk_S_rot = S_rot
        self._bplk_M_rot = M_rot
        self._bplk_S_nr = S_nr
        self._bplk_M_nr = M_nr
        return S_rot, M_rot, S_nr, M_nr

    def _eval_window_residuals_batch(
        self,
        pos_all: np.ndarray,
        rot_all: np.ndarray,
        Sw_all: np.ndarray,
        key: tuple[int, int, int],
        nv: int,
    ) -> None:
        """Vectorized all-frame Interaction Mesh & forearm-roll stability residuals across `T_win` frames."""
        T = len(pos_all)
        N = self.N_nodes
        S_rot, M_rot, S_nr, _ = self._get_batch_plucker(pos_all, Sw_all, key, force=True)
        self._bplk_gen = "res"

        use_im = bool(self.cfg.enable_im and self.cfg.w_im > 0.0 and N >= 2)
        use_roll = bool(
            self.cfg.enable_collision
            and self.cfg.w_forearm_roll > 0.0
            and self._roll_specs
            and self._win_warm_roll is not None
            and len(self._win_warm_roll) >= T
        )

        r_parts: list[np.ndarray] = []
        J_parts: list[np.ndarray] = []

        if use_im:
            P_t = pos_all[:, self._node_bones_arr] + np.einsum(
                "tnij,nj->tni", rot_all[:, self._node_bones_arr], self._node_offs_arr
            )
            scales = self._node_scales_im
            L_mat = self._win_L_mat[:T]
            L_star = self._win_L_star[:T]
            r_im = ((np.matmul(L_mat, P_t) - L_star) * scales[None, :, None]).reshape(T, 3 * N)

            anc = self._node_rot_anc_f[None, :, :]  # (1, N, n_rot)
            n_rot = len(self._rot_q_cols)
            J_rot = np.empty((T, N, 3, n_rot), dtype=np.float64)
            J_rot[:, :, 0, :] = (S_rot[:, None, :, 1] * P_t[:, :, 2:3] - S_rot[:, None, :, 2] * P_t[:, :, 1:2] + M_rot[:, None, :, 0]) * anc
            J_rot[:, :, 1, :] = (S_rot[:, None, :, 2] * P_t[:, :, 0:1] - S_rot[:, None, :, 0] * P_t[:, :, 2:3] + M_rot[:, None, :, 1]) * anc
            J_rot[:, :, 2, :] = (S_rot[:, None, :, 0] * P_t[:, :, 1:2] - S_rot[:, None, :, 1] * P_t[:, :, 0:1] + M_rot[:, None, :, 2]) * anc

            J_V = np.zeros((T, N, 3, nv), dtype=np.float64)
            q0 = self._root_q0
            J_V[:, :, 0, q0] = 1.0
            J_V[:, :, 1, q0 + 1] = 1.0
            J_V[:, :, 2, q0 + 2] = 1.0
            J_V[:, :, :, self._rot_q_cols] = J_rot

            L_scaled = L_mat * scales[None, :, None]
            J_L = np.matmul(L_scaled, J_V.reshape(T, N, 3 * nv)).reshape(T, 3 * N, nv)
            r_parts.append(r_im)
            J_parts.append(J_L)

        if use_roll and self._win_warm_roll is not None:
            n_rl = len(self._roll_specs)
            w_rl = float(self.cfg.w_forearm_roll)
            r_rl = np.empty((T, n_rl), dtype=np.float64)
            J_rl = np.zeros((T, n_rl, nv), dtype=np.float64)
            q_cols = self._nr_q_cols
            for k, sp in enumerate(self._roll_specs):
                bi_arm, bi_fa = sp[0], sp[1]
                anc_diff = self._bone_nr_anc_f[bi_fa] - self._bone_nr_anc_f[bi_arm]  # (n_nr,)
                phi_all, gw_all = self._forearm_roll_angle_batch(rot_all[:, bi_arm], rot_all[:, bi_fa], sp)
                diff = (phi_all - self._win_warm_roll[:T, k] + math.pi) % (2.0 * math.pi) - math.pi
                r_rl[:, k] = w_rl * diff
                # Vectorized Plucker angular Jacobian: w_rl * anc_diff * (gw_all @ S_nr^T)
                J_nr_k = np.einsum("ti,tdi->td", gw_all, S_nr) * (w_rl * anc_diff[None, :])
                J_rl[:, k, q_cols] = J_nr_k
            r_parts.append(r_rl)
            J_parts.append(J_rl)

        self._bres_key = key
        self._bres_last_t = 0
        if len(r_parts) == 1:
            self._bres_r = r_parts[0]
            self._bres_J = J_parts[0]
        elif len(r_parts) > 1:
            self._bres_r = np.concatenate(r_parts, axis=1)
            self._bres_J = np.concatenate(J_parts, axis=1)
        else:
            self._bres_r = np.zeros((T, 0), dtype=np.float64)
            self._bres_J = np.zeros((T, 0, nv), dtype=np.float64)

    def _eval_window_penalties_batch(
        self,
        pos_all: np.ndarray,
        rot_all: np.ndarray,
        Sw_all: np.ndarray,
        key: tuple[int, int, int],
        nv: int,
    ) -> None:
        """Vectorized all-frame C2 Collision Barrier, SAIG Ordering & Hard ALM across `T_win` frames."""
        T = len(pos_all)
        tg_arr = np.minimum(self._win_offset + np.arange(T, dtype=np.int32), self.T_total - 1)
        _, _, S_nr, M_nr = self._get_batch_plucker(pos_all, Sw_all, key, force=(self._bplk_gen != "res"))
        self._bplk_gen = "done"
        n_nr = S_nr.shape[1]
        use_asym = abs(float(self.cfg.gamma_axial) - 1.0) > 1e-9

        e_all = np.zeros(T, dtype=np.float64)
        g_nr_all = np.zeros((T, n_nr), dtype=np.float64)
        H_nr_all = np.zeros((T, n_nr, n_nr), dtype=np.float64)

        n_hard = len(self._hard_pair_indices)
        hard_slack = self.cfg.hard_alm_slack_frac * self.h_t
        alm_scale = float(self.cfg.hard_alm_scale) / self.h_t
        alm_broad = 0.008 * self.h_t
        ever_mat = self._alm_ever_mask[:T] if (n_hard > 0 and len(self._alm_ever_mask) >= T) else np.zeros((T, n_hard), dtype=bool)

        hard_best_phi = np.full((T, n_hard), 1.0, dtype=np.float64)
        hard_best_ba = np.full((T, n_hard), -1, dtype=np.int32)
        hard_best_bb = np.full((T, n_hard), -1, dtype=np.int32)
        hard_best_ca = np.zeros((T, n_hard, 3), dtype=np.float64)
        hard_best_cb = np.zeros((T, n_hard, 3), dtype=np.float64)
        hard_best_nw = np.zeros((T, n_hard, 3), dtype=np.float64)
        hard_best_la = np.zeros((T, n_hard), dtype=bool)

        act_t_l: list[np.ndarray] = []
        act_ba_l: list[np.ndarray] = []
        act_bb_l: list[np.ndarray] = []
        act_ca_l: list[np.ndarray] = []
        act_cb_l: list[np.ndarray] = []
        act_nw_l: list[np.ndarray] = []
        act_la_l: list[np.ndarray] = []
        act_wg_l: list[np.ndarray] = []
        act_wh_l: list[np.ndarray] = []

        if self.cfg.enable_collision and self.cfg.w_pen > 0.0:
            w_pen_ht2 = float(self.cfg.w_pen) * self.inv_ht2
            margins_w = self._pair_margin[tg_arr]  # (T, n_pairs)
            deltas_w = self._pair_delta[tg_arr]

            sp_w = (
                pos_all[:, self._sp_bones] + np.einsum("tkij,kj->tki", rot_all[:, self._sp_bones], self._sp_locs)
                if self._n_sp > 0
                else np.zeros((T, 0, 3), dtype=np.float64)
            )

            # --- 1A. All-frame Sphere-vs-Ellipsoid Batch ---
            if self._n_se > 0:
                el_C_w = pos_all[:, self._el_bones] + np.einsum("tkij,kj->tki", rot_all[:, self._el_bones], self._el_ctrs)
                X_se = sp_w[:, self._se_sp]
                C_se = el_C_w[:, self._se_el]
                diff = X_se - C_se
                d_bs = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
                lb = d_bs - self._se_rsum_fl[None, :]
                m_se = margins_w[:, self._se_pair]
                thresh = np.maximum(m_se + 1e-4, np.where(self._se_has_hs, alm_broad, -1e9)[None, :])
                need = lb < thresh
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    if np.any(ever_mat):
                        need |= self._se_has_hs[None, :] & ever_mat[:, np.maximum(self._se_hs, 0)]
                    pruned_hs = (~need) & self._se_has_hs[None, :]
                    if np.any(pruned_hs):
                        pt_i, pq_i = np.nonzero(pruned_hs)
                        np.minimum.at(hard_best_phi, (pt_i, self._se_hs[pq_i]), lb[pt_i, pq_i])

                t_idx, q_idx = np.nonzero(need)
                if len(t_idx) > 0:
                    el_R_w = np.matmul(rot_all[:, self._el_bones], self._el_rots[None, :, :, :])
                    el_q = self._se_el[q_idx]
                    X_n = X_se[t_idx, q_idx]
                    phi_n, cb_n, nw_n = _sdf_spheres_ellipsoids_batch(
                        X_n, self._se_ra[q_idx], C_se[t_idx, q_idx], el_R_w[t_idx, el_q], self._el_rads[el_q]
                    )
                    nw_n = self._orient_crossing_normals_batch(
                        nw_n, phi_n, self._se_rsum[q_idx], self._se_cross[q_idx], self._se_csgn[q_idx],
                        rot_all[t_idx, self._cross_ref_bi], tg_arr[t_idx],
                    )
                    tphi_n = phi_n - self._se_fl[q_idx]

                    if n_hard > 0 and self.cfg.enable_hard_alm:
                        hs_n = self._se_hs[q_idx]
                        for ki in np.flatnonzero(hs_n >= 0):
                            k_i = int(ki)
                            ti = int(t_idx[k_i])
                            si = int(hs_n[k_i])
                            tp = float(tphi_n[k_i])
                            if tp < hard_best_phi[ti, si]:
                                qi = int(q_idx[k_i])
                                hard_best_phi[ti, si] = tp
                                hard_best_ba[ti, si] = int(self._se_ba[qi])
                                hard_best_bb[ti, si] = int(self._se_bb[qi])
                                hard_best_ca[ti, si] = X_n[k_i]
                                hard_best_cb[ti, si] = cb_n[k_i]
                                hard_best_nw[ti, si] = nw_n[k_i]
                                hard_best_la[ti, si] = bool(self._se_la[qi])

                    u_n = m_se[t_idx, q_idx] - tphi_n
                    act = u_n > 0.0
                    if np.any(act):
                        ia = np.flatnonzero(act)
                        ta = t_idx[ia]
                        qa = q_idx[ia]
                        u_a = u_n[ia]
                        d_a = np.maximum(deltas_w[ta, self._se_pair[qa]], 1e-8)
                        is_cub = u_a < d_a
                        psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * d_a), u_a * u_a - d_a * u_a + (d_a * d_a) / 3.0)
                        dpsi_a = np.where(is_cub, (u_a * u_a) / d_a, 2.0 * u_a - d_a)
                        d2psi_a = np.where(is_cub, (2.0 * u_a) / d_a, 2.0)
                        w_eff = w_pen_ht2 * self._se_w[qa]
                        np.add.at(e_all, ta, w_eff * psi_a)
                        act_t_l.append(ta)
                        act_ba_l.append(self._se_ba[qa])
                        act_bb_l.append(self._se_bb[qa])
                        act_ca_l.append(X_n[ia])
                        act_cb_l.append(cb_n[ia])
                        act_nw_l.append(nw_n[ia])
                        act_la_l.append(self._se_la[qa])
                        act_wg_l.append(w_eff * dpsi_a)
                        act_wh_l.append(w_eff * d2psi_a)

            # --- 1B. All-frame Sphere-vs-Round-Cone Batch ---
            if self._n_rc > 0:
                rc_C_w = pos_all[:, self._rc_p_bones] + np.einsum("tkij,kj->tki", rot_all[:, self._rc_p_bones], self._rc_p_bsc)
                X_rc = sp_w[:, self._rc_sp]
                C_rc = rc_C_w[:, self._rc_rp]
                diff = X_rc - C_rc
                d_bs = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
                lb = d_bs - self._rc_rsum_fl[None, :]
                m_rc = margins_w[:, self._rc_pair]
                thresh = np.maximum(m_rc + 1e-4, np.where(self._rc_has_hs, alm_broad, -1e9)[None, :])
                need = lb < thresh
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    if np.any(ever_mat):
                        need |= self._rc_has_hs[None, :] & ever_mat[:, np.maximum(self._rc_hs, 0)]
                    pruned_hs = (~need) & self._rc_has_hs[None, :]
                    if np.any(pruned_hs):
                        pt_i, pq_i = np.nonzero(pruned_hs)
                        np.minimum.at(hard_best_phi, (pt_i, self._rc_hs[pq_i]), lb[pt_i, pq_i])

                t_idx, q_idx = np.nonzero(need)
                if len(t_idx) > 0:
                    rc_P1_w = pos_all[:, self._rc_p_bones] + np.einsum("tkij,kj->tki", rot_all[:, self._rc_p_bones], self._rc_p_p1)
                    rc_P2_w = pos_all[:, self._rc_p_bones] + np.einsum("tkij,kj->tki", rot_all[:, self._rc_p_bones], self._rc_p_p2)
                    rp_q = self._rc_rp[q_idx]
                    X_n = X_rc[t_idx, q_idx]
                    phi_n, cb_n, nw_n = _sdf_spheres_round_cones_batch(
                        X_n, self._rc_ra[q_idx], rc_P1_w[t_idx, rp_q], rc_P2_w[t_idx, rp_q], self._rc_r1[q_idx], self._rc_r2[q_idx]
                    )
                    nw_n = self._orient_crossing_normals_batch(
                        nw_n, phi_n, self._rc_rsum[q_idx], self._rc_cross[q_idx], self._rc_csgn[q_idx],
                        rot_all[t_idx, self._cross_ref_bi], tg_arr[t_idx],
                    )
                    tphi_n = phi_n - self._rc_fl[q_idx]

                    if n_hard > 0 and self.cfg.enable_hard_alm:
                        hs_n = self._rc_hs[q_idx]
                        for ki in np.flatnonzero(hs_n >= 0):
                            k_i = int(ki)
                            ti = int(t_idx[k_i])
                            si = int(hs_n[k_i])
                            tp = float(tphi_n[k_i])
                            if tp < hard_best_phi[ti, si]:
                                qi = int(q_idx[k_i])
                                hard_best_phi[ti, si] = tp
                                hard_best_ba[ti, si] = int(self._rc_ba[qi])
                                hard_best_bb[ti, si] = int(self._rc_bb[qi])
                                hard_best_ca[ti, si] = X_n[k_i]
                                hard_best_cb[ti, si] = cb_n[k_i]
                                hard_best_nw[ti, si] = nw_n[k_i]
                                hard_best_la[ti, si] = bool(self._rc_la[qi])

                    u_n = m_rc[t_idx, q_idx] - tphi_n
                    act = u_n > 0.0
                    if np.any(act):
                        ia = np.flatnonzero(act)
                        ta = t_idx[ia]
                        qa = q_idx[ia]
                        u_a = u_n[ia]
                        d_a = np.maximum(deltas_w[ta, self._rc_pair[qa]], 1e-8)
                        is_cub = u_a < d_a
                        psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * d_a), u_a * u_a - d_a * u_a + (d_a * d_a) / 3.0)
                        dpsi_a = np.where(is_cub, (u_a * u_a) / d_a, 2.0 * u_a - d_a)
                        d2psi_a = np.where(is_cub, (2.0 * u_a) / d_a, 2.0)
                        w_eff = w_pen_ht2 * self._rc_w[qa]
                        np.add.at(e_all, ta, w_eff * psi_a)
                        act_t_l.append(ta)
                        act_ba_l.append(self._rc_ba[qa])
                        act_bb_l.append(self._rc_bb[qa])
                        act_ca_l.append(X_n[ia])
                        act_cb_l.append(cb_n[ia])
                        act_nw_l.append(nw_n[ia])
                        act_la_l.append(self._rc_la[qa])
                        act_wg_l.append(w_eff * dpsi_a)
                        act_wh_l.append(w_eff * d2psi_a)

            # --- 1C. All-frame Capsule-vs-Capsule Batch ---
            if self._n_cc > 0:
                Ca_cc = pos_all[:, self._cc_ba] + np.einsum("tkij,kj->tki", rot_all[:, self._cc_ba], self._cc_bs_ca)
                Cb_cc = pos_all[:, self._cc_bb] + np.einsum("tkij,kj->tki", rot_all[:, self._cc_bb], self._cc_bs_cb)
                diff = Ca_cc - Cb_cc
                d_bs = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
                lb = d_bs - self._cc_rsum_fl[None, :]
                m_cc = margins_w[:, self._cc_pair]
                thresh = np.maximum(m_cc + 1e-4, np.where(self._cc_has_hs, alm_broad, -1e9)[None, :])
                need = lb < thresh
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    if np.any(ever_mat):
                        need |= self._cc_has_hs[None, :] & ever_mat[:, np.maximum(self._cc_hs, 0)]
                    pruned_hs = (~need) & self._cc_has_hs[None, :]
                    if np.any(pruned_hs):
                        pt_i, pq_i = np.nonzero(pruned_hs)
                        np.minimum.at(hard_best_phi, (pt_i, self._cc_hs[pq_i]), lb[pt_i, pq_i])

                t_idx, q_idx = np.nonzero(need)
                if len(t_idx) > 0:
                    ba_q = self._cc_ba[q_idx]
                    bb_q = self._cc_bb[q_idx]
                    A1 = pos_all[t_idx, ba_q] + np.einsum("mij,mj->mi", rot_all[t_idx, ba_q], self._cc_p1a[q_idx])
                    B1 = pos_all[t_idx, ba_q] + np.einsum("mij,mj->mi", rot_all[t_idx, ba_q], self._cc_p2a[q_idx])
                    A2 = pos_all[t_idx, bb_q] + np.einsum("mij,mj->mi", rot_all[t_idx, bb_q], self._cc_p1b[q_idx])
                    B2 = pos_all[t_idx, bb_q] + np.einsum("mij,mj->mi", rot_all[t_idx, bb_q], self._cc_p2b[q_idx])
                    phi_n, ca_n, cb_n, nw_n = _sdf_capsules_capsules_batch(
                        A1, B1, self._cc_ra[q_idx], A2, B2, self._cc_rb[q_idx]
                    )
                    nw_n = self._orient_crossing_normals_batch(
                        nw_n, phi_n, self._cc_rsum[q_idx], self._cc_cross[q_idx], self._cc_csgn[q_idx],
                        rot_all[t_idx, self._cross_ref_bi], tg_arr[t_idx],
                    )
                    tphi_n = phi_n - self._cc_fl[q_idx]

                    if n_hard > 0 and self.cfg.enable_hard_alm:
                        hs_n = self._cc_hs[q_idx]
                        for ki in np.flatnonzero(hs_n >= 0):
                            k_i = int(ki)
                            ti = int(t_idx[k_i])
                            si = int(hs_n[k_i])
                            tp = float(tphi_n[k_i])
                            if tp < hard_best_phi[ti, si]:
                                qi = int(q_idx[k_i])
                                hard_best_phi[ti, si] = tp
                                hard_best_ba[ti, si] = int(self._cc_ba[qi])
                                hard_best_bb[ti, si] = int(self._cc_bb[qi])
                                hard_best_ca[ti, si] = ca_n[k_i]
                                hard_best_cb[ti, si] = cb_n[k_i]
                                hard_best_nw[ti, si] = nw_n[k_i]
                                hard_best_la[ti, si] = bool(self._cc_la[qi])

                    u_n = m_cc[t_idx, q_idx] - tphi_n
                    act = u_n > 0.0
                    if np.any(act):
                        ia = np.flatnonzero(act)
                        ta = t_idx[ia]
                        qa = q_idx[ia]
                        u_a = u_n[ia]
                        d_a = np.maximum(deltas_w[ta, self._cc_pair[qa]], 1e-8)
                        is_cub = u_a < d_a
                        psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * d_a), u_a * u_a - d_a * u_a + (d_a * d_a) / 3.0)
                        dpsi_a = np.where(is_cub, (u_a * u_a) / d_a, 2.0 * u_a - d_a)
                        d2psi_a = np.where(is_cub, (2.0 * u_a) / d_a, 2.0)
                        w_eff = w_pen_ht2 * self._cc_w[qa]
                        np.add.at(e_all, ta, w_eff * psi_a)
                        act_t_l.append(ta)
                        act_ba_l.append(self._cc_ba[qa])
                        act_bb_l.append(self._cc_bb[qa])
                        act_ca_l.append(ca_n[ia])
                        act_cb_l.append(cb_n[ia])
                        act_nw_l.append(nw_n[ia])
                        act_la_l.append(self._cc_la[qa])
                        act_wg_l.append(w_eff * dpsi_a)
                        act_wh_l.append(w_eff * d2psi_a)

            # --- 1D. Single All-Frame Plucker Screw Jacobian + Per-Frame BLAS Rank-K Hessian ---
            if act_t_l:
                all_t = np.concatenate(act_t_l, axis=0)
                all_ba = np.concatenate(act_ba_l, axis=0)
                all_bb = np.concatenate(act_bb_l, axis=0)
                all_ca = np.concatenate(act_ca_l, axis=0)
                all_cb = np.concatenate(act_cb_l, axis=0)
                all_nw = np.concatenate(act_nw_l, axis=0)
                all_la = np.concatenate(act_la_l, axis=0)
                all_wg = np.concatenate(act_wg_l, axis=0)
                all_wh = np.concatenate(act_wh_l, axis=0)

                # Sort by frame `t` so each frame is a contiguous slice for fast BLAS DGEMM!
                order_t = np.argsort(all_t, kind="mergesort")
                all_t = all_t[order_t]
                all_ba = all_ba[order_t]
                all_bb = all_bb[order_t]
                all_ca = all_ca[order_t]
                all_cb = all_cb[order_t]
                all_nw = all_nw[order_t]
                all_la = all_la[order_t]
                all_wg = all_wg[order_t]
                all_wh = all_wh[order_t]

                ca_x_n = np.empty_like(all_ca)
                ca_x_n[:, 0] = all_ca[:, 1] * all_nw[:, 2] - all_ca[:, 2] * all_nw[:, 1]
                ca_x_n[:, 1] = all_ca[:, 2] * all_nw[:, 0] - all_ca[:, 0] * all_nw[:, 2]
                ca_x_n[:, 2] = all_ca[:, 0] * all_nw[:, 1] - all_ca[:, 1] * all_nw[:, 0]

                cb_x_n = np.empty_like(all_cb)
                cb_x_n[:, 0] = all_cb[:, 1] * all_nw[:, 2] - all_cb[:, 2] * all_nw[:, 1]
                cb_x_n[:, 1] = all_cb[:, 2] * all_nw[:, 0] - all_cb[:, 0] * all_nw[:, 2]
                cb_x_n[:, 2] = all_cb[:, 0] * all_nw[:, 1] - all_cb[:, 1] * all_nw[:, 0]

                counts = np.bincount(all_t, minlength=T)
                starts = np.empty(T + 1, dtype=np.intp)
                starts[0] = 0
                np.cumsum(counts, out=starts[1:])

                anc_f = self._bone_nr_anc_f
                nr_ax = self._nr_axial_mask[None, :]
                for ti in np.flatnonzero(counts > 0):
                    t_i = int(ti)
                    s0, s1 = int(starts[t_i]), int(starts[t_i + 1])
                    S_t = S_nr[t_i].T  # (3, n_nr)
                    M_t = M_nr[t_i].T  # (3, n_nr)
                    n_dot_M = all_nw[s0:s1] @ M_t
                    G_t = anc_f[all_ba[s0:s1]] * (ca_x_n[s0:s1] @ S_t + n_dot_M) - anc_f[all_bb[s0:s1]] * (cb_x_n[s0:s1] @ S_t + n_dot_M)
                    if use_asym:
                        la_t = all_la[s0:s1]
                        if np.any(la_t):
                            G_t[la_t] *= nr_ax
                    g_nr_all[t_i] -= all_wg[s0:s1] @ G_t
                    H_nr_all[t_i] += (G_t.T * all_wh[s0:s1][None, :]) @ G_t

        # ---- 2. All-Frame Vectorized SAIG Hemisphere & Contralateral Crossing Ordering ----
        if self.cfg.enable_ordering and self.cfg.w_ord > 0.0 and self._n_ord > 0:
            w_ord_ht2 = float(self.cfg.w_ord) * self.inv_ht2
            delta_ord = 0.04 * self.h_t
            wg_w = self._ord_w_gate[tg_arr]  # (T, n_ord)
            pa_w = pos_all[:, self._ord_ba] + np.einsum("tkij,kj->tki", rot_all[:, self._ord_ba], self._ord_off_a)
            cb_w = pos_all[:, self._ord_bb] + np.einsum("tkij,kj->tki", rot_all[:, self._ord_bb], self._ord_off_b)
            hw_w = np.einsum("tkij,tkj->tki", rot_all[:, self._ord_ref_b], self._ord_h_loc[tg_arr])
            d_w = pa_w - cb_w
            s_ord = d_w[:, :, 0] * hw_w[:, :, 0] + d_w[:, :, 1] * hw_w[:, :, 1] + d_w[:, :, 2] * hw_w[:, :, 2]
            u_ord = self._ord_s_min[tg_arr] - s_ord
            act_o = (wg_w > 1e-6) & (u_ord > 0.0)
            if np.any(act_o):
                ot, oq = np.nonzero(act_o)
                u_a = u_ord[ot, oq]
                is_cub = u_a < delta_ord
                psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * delta_ord), u_a * u_a - delta_ord * u_a + (delta_ord * delta_ord) / 3.0)
                dpsi_a = np.where(is_cub, (u_a * u_a) / delta_ord, 2.0 * u_a - delta_ord)
                d2psi_a = np.where(is_cub, (2.0 * u_a) / delta_ord, 2.0)
                w_eff = w_ord_ht2 * wg_w[ot, oq]
                np.add.at(e_all, ot, w_eff * psi_a)

                # Exact SE(3)-invariant 3-bone Plucker ordering Jacobian:
                # anc_a*((p_a x h).S + h.M) - anc_b*((c_b x h).S + h.M) - anc_ref*(((p_a - c_b) x h).S)
                pa_a = pa_w[ot, oq]
                cb_a = cb_w[ot, oq]
                hw_a = hw_w[ot, oq]
                pa_x_h = np.empty_like(pa_a)
                pa_x_h[:, 0] = pa_a[:, 1] * hw_a[:, 2] - pa_a[:, 2] * hw_a[:, 1]
                pa_x_h[:, 1] = pa_a[:, 2] * hw_a[:, 0] - pa_a[:, 0] * hw_a[:, 2]
                pa_x_h[:, 2] = pa_a[:, 0] * hw_a[:, 1] - pa_a[:, 1] * hw_a[:, 0]
                cb_x_h = np.empty_like(cb_a)
                cb_x_h[:, 0] = cb_a[:, 1] * hw_a[:, 2] - cb_a[:, 2] * hw_a[:, 1]
                cb_x_h[:, 1] = cb_a[:, 2] * hw_a[:, 0] - cb_a[:, 0] * hw_a[:, 2]
                cb_x_h[:, 2] = cb_a[:, 0] * hw_a[:, 1] - cb_a[:, 1] * hw_a[:, 0]
                anc_a = self._bone_nr_anc_f[self._ord_ba[oq]]
                anc_b = self._bone_nr_anc_f[self._ord_bb[oq]]
                anc_r = self._bone_nr_anc_f[self._ord_ref_b[oq]]
                is_ax_o = self._ord_is_ax[oq]

                counts_o = np.bincount(ot, minlength=T)
                starts_o = np.empty(T + 1, dtype=np.intp)
                starts_o[0] = 0
                np.cumsum(counts_o, out=starts_o[1:])
                wg_o = w_eff * dpsi_a
                wh_o = w_eff * d2psi_a
                nr_ax = self._nr_axial_mask[None, :]
                for ti in np.flatnonzero(counts_o > 0):
                    t_i = int(ti)
                    s0, s1 = int(starts_o[t_i]), int(starts_o[t_i + 1])
                    S_t = S_nr[t_i].T
                    M_t = M_nr[t_i].T
                    hM = hw_a[s0:s1] @ M_t
                    t_a = pa_x_h[s0:s1] @ S_t + hM
                    t_b = cb_x_h[s0:s1] @ S_t + hM
                    t_r = (pa_x_h[s0:s1] - cb_x_h[s0:s1]) @ S_t
                    G_o = anc_a[s0:s1] * t_a - anc_b[s0:s1] * t_b - anc_r[s0:s1] * t_r
                    if use_asym:
                        ax_s = is_ax_o[s0:s1]
                        if np.any(ax_s):
                            G_o[ax_s] *= nr_ax
                    g_nr_all[t_i] -= wg_o[s0:s1] @ G_o
                    H_nr_all[t_i] += (G_o.T * wh_o[s0:s1][None, :]) @ G_o

        # Scatter non-root (n_nr) gradients & Hessians into full (T, nv) and (T, nv, nv) arrays
        g_all = np.zeros((T, nv), dtype=np.float64)
        H_all = np.zeros((T, nv, nv), dtype=np.float64)
        q_cols = self._nr_q_cols
        g_all[:, q_cols] = g_nr_all
        H_all[:, q_cols[:, None], q_cols[None, :]] = H_nr_all

        # ---- 3. Build Per-Frame Hard-ALM Inequality Lists ----
        ineq_all: list[list[tuple[float, np.ndarray]]] = []
        if self.cfg.enable_collision and self.cfg.enable_hard_alm and n_hard > 0:
            zero_nv = np.zeros(nv, dtype=np.float64)
            g_vals = (-hard_best_phi - hard_slack) * alm_scale
            if len(self._alm_ever_mask) >= T:
                self._alm_ever_mask[:T] |= g_vals > 0.0
                ever_mat = self._alm_ever_mask[:T]
            need_g = (hard_best_ba >= 0) & ((g_vals > -0.02) | ever_mat)
            ht_i, hs_i = np.nonzero(need_g)
            grad_lookup: dict[tuple[int, int], np.ndarray] = {}
            if len(ht_i) > 0:
                ba_h = hard_best_ba[ht_i, hs_i]
                bb_h = hard_best_bb[ht_i, hs_i]
                ca_h = hard_best_ca[ht_i, hs_i]
                cb_h = hard_best_cb[ht_i, hs_i]
                nw_h = hard_best_nw[ht_i, hs_i]
                la_h = hard_best_la[ht_i, hs_i]
                cax = np.empty_like(ca_h)
                cax[:, 0] = ca_h[:, 1] * nw_h[:, 2] - ca_h[:, 2] * nw_h[:, 1]
                cax[:, 1] = ca_h[:, 2] * nw_h[:, 0] - ca_h[:, 0] * nw_h[:, 2]
                cax[:, 2] = ca_h[:, 0] * nw_h[:, 1] - ca_h[:, 1] * nw_h[:, 0]
                cbx = np.empty_like(cb_h)
                cbx[:, 0] = cb_h[:, 1] * nw_h[:, 2] - cb_h[:, 2] * nw_h[:, 1]
                cbx[:, 1] = cb_h[:, 2] * nw_h[:, 0] - cb_h[:, 0] * nw_h[:, 2]
                cbx[:, 2] = cb_h[:, 0] * nw_h[:, 1] - cb_h[:, 1] * nw_h[:, 0]
                anc_f = self._bone_nr_anc_f
                nr_ax = self._nr_axial_mask[None, :]
                counts_h = np.bincount(ht_i, minlength=T)
                starts_h = np.empty(T + 1, dtype=np.intp)
                starts_h[0] = 0
                np.cumsum(counts_h, out=starts_h[1:])
                for ti in np.flatnonzero(counts_h > 0):
                    t_i = int(ti)
                    s0, s1 = int(starts_h[t_i]), int(starts_h[t_i + 1])
                    S_t = S_nr[t_i].T
                    M_t = M_nr[t_i].T
                    nM = nw_h[s0:s1] @ M_t
                    G_h = anc_f[ba_h[s0:s1]] * (cax[s0:s1] @ S_t + nM) - anc_f[bb_h[s0:s1]] * (cbx[s0:s1] @ S_t + nM)
                    if use_asym:
                        la_t = la_h[s0:s1]
                        if np.any(la_t):
                            G_h[la_t] *= nr_ax
                    G_h *= -alm_scale
                    G_full = np.zeros((s1 - s0, nv), dtype=np.float64)
                    G_full[:, q_cols] = G_h
                    for k_off in range(s1 - s0):
                        grad_lookup[(t_i, int(hs_i[s0 + k_off]))] = G_full[k_off]
            for ti in range(T):
                gv_row = g_vals[ti]
                ineq_all.append([(float(gv_row[si]), grad_lookup.get((ti, si), zero_nv)) for si in range(n_hard)])
        else:
            ineq_all = [[] for _ in range(T)]

        self._bpen_key = key
        self._bpen_last_t = 0
        self._bpen_e = e_all
        self._bpen_g = g_all
        self._bpen_H = H_all
        self._bpen_ineq = ineq_all

    def frame_residuals(self, state: Any) -> list[tuple[np.ndarray, np.ndarray]]:
        """Scale-invariant Interaction Mesh Laplacian & forearm-roll stability residuals with analytical Jacobians."""
        use_im = bool(self.cfg.enable_im and self.cfg.w_im > 0.0 and self.N_nodes >= 2)
        t_loc, _ = self._resolve_frame_indices(state)
        use_roll = bool(
            self.cfg.enable_collision
            and self.cfg.w_forearm_roll > 0.0
            and self._roll_specs
            and self._win_warm_roll is not None
            and t_loc < len(self._win_warm_roll)
        )
        if not use_im and not use_roll:
            return []

        self._ensure_model_caches(state)
        bases = self._extract_window_bases(state, t_loc)
        if bases is not None:
            pb, rb, sb, key = bases
            if t_loc == 0:
                self._eval_window_residuals_batch(pb, rb, sb, key, int(state.nv))
                return [(self._bres_r[0], self._bres_J[0])] if self._bres_r.shape[1] > 0 else []
            if key == self._bres_key and t_loc == self._bres_last_t + 1:
                self._bres_last_t = t_loc
                return [(self._bres_r[t_loc], self._bres_J[t_loc])] if self._bres_r.shape[1] > 0 else []

        N = self.N_nodes
        nv = int(state.nv)
        pos = state.pos
        rot = state.rot
        model = getattr(state, "_model", None)
        S_w = getattr(state, "_S_w", None)

        r_parts: list[np.ndarray] = []
        J_parts: list[np.ndarray] = []

        if use_im:
            t = min(t_loc, len(self._win_L_mat) - 1)
            L_mat = self._win_L_mat[t]       # (N, N)
            L_star = self._win_L_star[t]     # (N, 3)

            P_t = pos[self._node_bones_arr] + np.einsum("nij,nj->ni", rot[self._node_bones_arr], self._node_offs_arr)
            if model is not None and S_w is not None:
                S_rot, M_rot, _, _ = self._get_plucker_frame(state)
                # J_V[n, :, d] = (S_d x P_n) + M_d masked by node_rot_anc_f[n, d] (ZERO Python loops!)
                anc = self._node_rot_anc_f  # (N, n_rot)
                J_rot = np.empty((N, 3, len(self._rot_q_cols)), dtype=np.float64)
                J_rot[:, 0, :] = (S_rot[None, :, 1] * P_t[:, 2:3] - S_rot[None, :, 2] * P_t[:, 1:2] + M_rot[None, :, 0]) * anc
                J_rot[:, 1, :] = (S_rot[None, :, 2] * P_t[:, 0:1] - S_rot[None, :, 0] * P_t[:, 2:3] + M_rot[None, :, 1]) * anc
                J_rot[:, 2, :] = (S_rot[None, :, 0] * P_t[:, 1:2] - S_rot[None, :, 1] * P_t[:, 0:1] + M_rot[None, :, 2]) * anc
                J_V = np.zeros((N, 3, nv), dtype=np.float64)
                q0 = self._root_q0
                J_V[:, 0, q0] = 1.0
                J_V[:, 1, q0 + 1] = 1.0
                J_V[:, 2, q0 + 2] = 1.0
                J_V[:, :, self._rot_q_cols] = J_rot
            else:
                J_V = np.empty((N, 3, nv), dtype=np.float64)
                for i in range(N):
                    J_V[i] = _fast_point_jacobian(state, self.node_tgt_bones[i], P_t[i])

            # Residual: sqrt(w_im * alpha_i) / h_t * (L_i(q) - L_i^*)
            scales = self._node_scales_im
            L_cur = L_mat @ P_t  # (N, 3)
            r_mat = (L_cur - L_star) * scales[:, None]  # (N, 3)
            L_scaled = L_mat * scales[:, None]  # (N, N)
            J_L = (L_scaled @ J_V.reshape(N, 3 * nv)).reshape(3 * N, nv)
            r_parts.append(r_mat.reshape(3 * N))
            J_parts.append(J_L)

        if use_roll and self._win_warm_roll is not None:
            n_rl = len(self._roll_specs)
            w_rl = float(self.cfg.w_forearm_roll)
            r_rl = np.empty(n_rl, dtype=np.float64)
            J_rl = np.zeros((n_rl, nv), dtype=np.float64)
            if model is not None and S_w is not None:
                _, _, S_nr, _ = self._get_plucker_frame(state)
                q_cols = self._nr_q_cols
                for k, sp in enumerate(self._roll_specs):
                    bi_arm, bi_fa = sp[0], sp[1]
                    phi_c, gw_c = self._forearm_roll_angle(rot[bi_arm], rot[bi_fa], sp)
                    diff = (phi_c - float(self._win_warm_roll[t_loc, k]) + math.pi) % (2.0 * math.pi) - math.pi
                    r_rl[k] = w_rl * diff
                    anc_diff = self._bone_nr_anc_f[bi_fa] - self._bone_nr_anc_f[bi_arm]
                    J_rl[k, q_cols] = (gw_c @ S_nr.T) * (w_rl * anc_diff)
            else:
                for k, sp in enumerate(self._roll_specs):
                    bi_arm, bi_fa = sp[0], sp[1]
                    phi_c, gw_c = self._forearm_roll_angle(rot[bi_arm], rot[bi_fa], sp)
                    diff = (phi_c - float(self._win_warm_roll[t_loc, k]) + math.pi) % (2.0 * math.pi) - math.pi
                    r_rl[k] = w_rl * diff
                    J_rl[k] = w_rl * (gw_c @ (state.omega_jacobian(bi_fa) - state.omega_jacobian(bi_arm)))
            r_parts.append(r_rl)
            J_parts.append(J_rl)

        if len(r_parts) == 1:
            return [(r_parts[0], J_parts[0])]
        return [(np.concatenate(r_parts, axis=0), np.concatenate(J_parts, axis=0))]

    def frame_penalties(self, state: Any) -> tuple[float, np.ndarray, np.ndarray] | None:
        """Vectorized C2 Collision Penetration Barrier + SAIG Hemisphere Ordering energy, gradient & PSD Hessian."""
        if not self.cfg.enable_collision and not self.cfg.enable_ordering:
            return None

        t_loc, tg = self._resolve_frame_indices(state)
        axial_mask = self._ensure_model_caches(state)
        bases = self._extract_window_bases(state, t_loc)
        if bases is not None:
            pb, rb, sb, key = bases
            if t_loc == 0:
                self._eval_window_penalties_batch(pb, rb, sb, key, int(state.nv))
                return float(self._bpen_e[0]), self._bpen_g[0], self._bpen_H[0]
            if key == self._bpen_key and t_loc == self._bpen_last_t + 1:
                self._bpen_last_t = t_loc
                return float(self._bpen_e[t_loc]), self._bpen_g[t_loc], self._bpen_H[t_loc]

        nv = int(state.nv)
        pos = state.pos
        rot = state.rot

        energy = 0.0
        grad = np.zeros(nv, dtype=np.float64)
        hess = np.zeros((nv, nv), dtype=np.float64)

        use_asym = abs(float(self.cfg.gamma_axial) - 1.0) > 1e-9

        n_hard = len(self._hard_pair_indices)
        hard_slack = self.cfg.hard_alm_slack_frac * self.h_t
        alm_scale = float(self.cfg.hard_alm_scale) / self.h_t
        zero_nv = np.zeros(nv, dtype=np.float64)
        ever_row = self._alm_ever_mask[t_loc] if (n_hard > 0 and t_loc < len(self._alm_ever_mask)) else None

        hard_best_phi = np.full(n_hard, 1.0, dtype=np.float64)
        hard_best_info: list[tuple[int, np.ndarray, int, np.ndarray, np.ndarray, bool] | None] = [None] * n_hard

        act_ba_l: list[np.ndarray] = []
        act_bb_l: list[np.ndarray] = []
        act_ca_l: list[np.ndarray] = []
        act_cb_l: list[np.ndarray] = []
        act_nw_l: list[np.ndarray] = []
        act_la_l: list[np.ndarray] = []
        act_wg_l: list[np.ndarray] = []
        act_wh_l: list[np.ndarray] = []

        # ---- 1. Vectorized C2 Collision Penetration Barrier ----
        if self.cfg.enable_collision and self.cfg.w_pen > 0.0:
            w_pen_ht2 = float(self.cfg.w_pen) * self.inv_ht2
            margins_t = self._pair_margin[tg]
            deltas_t = self._pair_delta[tg]
            alm_broad = 0.008 * self.h_t

            # Transform all unique inscribed spheres ONCE per frame!
            sp_w = pos[self._sp_bones] + np.einsum("kij,kj->ki", rot[self._sp_bones], self._sp_locs) if self._n_sp > 0 else np.zeros((0, 3))

            # --- 1A. Vectorized Sphere-vs-Ellipsoid Batch (unique ellipsoid transforms!) ---
            if self._n_se > 0:
                el_C_w = pos[self._el_bones] + np.einsum("kij,kj->ki", rot[self._el_bones], self._el_ctrs)
                X_all = sp_w[self._se_sp]
                C_all = el_C_w[self._se_el]
                diff = X_all - C_all
                d_bs = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
                lb = d_bs - self._se_rsum_fl
                m_se = margins_t[self._se_pair]
                thresh = np.maximum(m_se + 1e-4, np.where(self._se_has_hs, alm_broad, -1e9))
                need = lb < thresh
                if ever_row is not None and np.any(ever_row):
                    need |= self._se_has_hs & ever_row[np.maximum(self._se_hs, 0)]
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    pruned_hs = (~need) & self._se_has_hs
                    if np.any(pruned_hs):
                        np.minimum.at(hard_best_phi, self._se_hs[pruned_hs], lb[pruned_hs])

                if np.any(need):
                    idx_n = np.flatnonzero(need)
                    el_R_w = np.matmul(rot[self._el_bones], self._el_rots)
                    el_idx_n = self._se_el[idx_n]
                    phi_n, cb_n, nw_n = _sdf_spheres_ellipsoids_batch(
                        X_all[idx_n], self._se_ra[idx_n], C_all[idx_n], el_R_w[el_idx_n], self._el_rads[el_idx_n]
                    )
                    nw_n = self._orient_crossing_normals_batch(
                        nw_n, phi_n, self._se_rsum[idx_n], self._se_cross[idx_n], self._se_csgn[idx_n],
                        np.broadcast_to(rot[self._cross_ref_bi][None, :, :], (len(idx_n), 3, 3)),
                        np.full(len(idx_n), tg, dtype=np.int32),
                    )
                    tphi_n = phi_n - self._se_fl[idx_n]

                    if n_hard > 0 and self.cfg.enable_hard_alm:
                        hs_n = self._se_hs[idx_n]
                        for ki in np.flatnonzero(hs_n >= 0):
                            k_int = int(ki)
                            s_i = int(hs_n[k_int])
                            tp = float(tphi_n[k_int])
                            if tp < hard_best_phi[s_i]:
                                hard_best_phi[s_i] = tp
                                orig = int(idx_n[k_int])
                                hard_best_info[s_i] = (
                                    int(self._se_ba[orig]), X_all[orig],
                                    int(self._se_bb[orig]), cb_n[k_int], nw_n[k_int],
                                    bool(self._se_la[orig]),
                                )

                    u_n = m_se[idx_n] - tphi_n
                    act = u_n > 0.0
                    if np.any(act):
                        ia = np.flatnonzero(act)
                        orig_a = idx_n[ia]
                        u_a = u_n[ia]
                        d_a = np.maximum(deltas_t[self._se_pair[orig_a]], 1e-8)
                        is_cub = u_a < d_a
                        psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * d_a), u_a * u_a - d_a * u_a + (d_a * d_a) / 3.0)
                        dpsi_a = np.where(is_cub, (u_a * u_a) / d_a, 2.0 * u_a - d_a)
                        d2psi_a = np.where(is_cub, (2.0 * u_a) / d_a, 2.0)
                        w_eff = w_pen_ht2 * self._se_w[orig_a]
                        energy += float(np.dot(w_eff, psi_a))
                        act_ba_l.append(self._se_ba[orig_a])
                        act_bb_l.append(self._se_bb[orig_a])
                        act_ca_l.append(X_all[orig_a])
                        act_cb_l.append(cb_n[ia])
                        act_nw_l.append(nw_n[ia])
                        act_la_l.append(self._se_la[orig_a])
                        act_wg_l.append(w_eff * dpsi_a)
                        act_wh_l.append(w_eff * d2psi_a)

            # --- 1B. Vectorized Sphere-vs-Round-Cone Batch ---
            if self._n_rc > 0:
                rc_C_w = pos[self._rc_p_bones] + np.einsum("kij,kj->ki", rot[self._rc_p_bones], self._rc_p_bsc)
                X_rc = sp_w[self._rc_sp]
                C_rc = rc_C_w[self._rc_rp]
                diff = X_rc - C_rc
                d_bs = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
                lb = d_bs - self._rc_rsum_fl
                m_rc = margins_t[self._rc_pair]
                need = lb < np.maximum(m_rc + 1e-4, np.where(self._rc_has_hs, alm_broad, -1e9))
                if ever_row is not None and np.any(ever_row):
                    need |= self._rc_has_hs & ever_row[np.maximum(self._rc_hs, 0)]
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    pruned_hs = (~need) & self._rc_has_hs
                    if np.any(pruned_hs):
                        np.minimum.at(hard_best_phi, self._rc_hs[pruned_hs], lb[pruned_hs])

                if np.any(need):
                    idx_n = np.flatnonzero(need)
                    rc_P1_w = pos[self._rc_p_bones] + np.einsum("kij,kj->ki", rot[self._rc_p_bones], self._rc_p_p1)
                    rc_P2_w = pos[self._rc_p_bones] + np.einsum("kij,kj->ki", rot[self._rc_p_bones], self._rc_p_p2)
                    rp_n = self._rc_rp[idx_n]
                    phi_n, cb_n, nw_n = _sdf_spheres_round_cones_batch(
                        X_rc[idx_n], self._rc_ra[idx_n], rc_P1_w[rp_n], rc_P2_w[rp_n], self._rc_r1[idx_n], self._rc_r2[idx_n]
                    )
                    nw_n = self._orient_crossing_normals_batch(
                        nw_n, phi_n, self._rc_rsum[idx_n], self._rc_cross[idx_n], self._rc_csgn[idx_n],
                        np.broadcast_to(rot[self._cross_ref_bi][None, :, :], (len(idx_n), 3, 3)),
                        np.full(len(idx_n), tg, dtype=np.int32),
                    )
                    tphi_n = phi_n - self._rc_fl[idx_n]

                    if n_hard > 0 and self.cfg.enable_hard_alm:
                        hs_n = self._rc_hs[idx_n]
                        for ki in np.flatnonzero(hs_n >= 0):
                            k_int = int(ki)
                            s_i = int(hs_n[k_int])
                            tp = float(tphi_n[k_int])
                            if tp < hard_best_phi[s_i]:
                                hard_best_phi[s_i] = tp
                                orig = int(idx_n[k_int])
                                hard_best_info[s_i] = (
                                    int(self._rc_ba[orig]), X_rc[orig],
                                    int(self._rc_bb[orig]), cb_n[k_int], nw_n[k_int],
                                    bool(self._rc_la[orig]),
                                )

                    u_n = m_rc[idx_n] - tphi_n
                    act = u_n > 0.0
                    if np.any(act):
                        ia = np.flatnonzero(act)
                        orig_a = idx_n[ia]
                        u_a = u_n[ia]
                        d_a = np.maximum(deltas_t[self._rc_pair[orig_a]], 1e-8)
                        is_cub = u_a < d_a
                        psi_a = np.where(is_cub, (u_a ** 3) / (3.0 * d_a), u_a * u_a - d_a * u_a + (d_a * d_a) / 3.0)
                        dpsi_a = np.where(is_cub, (u_a * u_a) / d_a, 2.0 * u_a - d_a)
                        d2psi_a = np.where(is_cub, (2.0 * u_a) / d_a, 2.0)
                        w_eff = w_pen_ht2 * self._rc_w[orig_a]
                        energy += float(np.dot(w_eff, psi_a))
                        act_ba_l.append(self._rc_ba[orig_a])
                        act_bb_l.append(self._rc_bb[orig_a])
                        act_ca_l.append(X_rc[orig_a])
                        act_cb_l.append(cb_n[ia])
                        act_nw_l.append(nw_n[ia])
                        act_la_l.append(self._rc_la[orig_a])
                        act_wg_l.append(w_eff * dpsi_a)
                        act_wh_l.append(w_eff * d2psi_a)

            # --- 1C. Capsule-vs-Capsule Pairs (vectorized broadphase + exact Ericson) ---
            if self._n_cc > 0:
                Ca_cc = pos[self._cc_ba] + np.einsum("kij,kj->ki", rot[self._cc_ba], self._cc_bs_ca)
                Cb_cc = pos[self._cc_bb] + np.einsum("kij,kj->ki", rot[self._cc_bb], self._cc_bs_cb)
                diff = Ca_cc - Cb_cc
                d_bs = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
                lb = d_bs - self._cc_rsum_fl
                m_cc = margins_t[self._cc_pair]
                need = lb < np.maximum(m_cc + 1e-4, np.where(self._cc_has_hs, alm_broad, -1e9))
                if ever_row is not None and np.any(ever_row):
                    need |= self._cc_has_hs & ever_row[np.maximum(self._cc_hs, 0)]
                if n_hard > 0 and self.cfg.enable_hard_alm:
                    pruned_hs = (~need) & self._cc_has_hs
                    if np.any(pruned_hs):
                        np.minimum.at(hard_best_phi, self._cc_hs[pruned_hs], lb[pruned_hs])

                cc_ba_l, cc_bb_l, cc_ca_l, cc_cb_l, cc_nw_l, cc_la_l, cc_wg_l, cc_wh_l = [], [], [], [], [], [], [], []
                for ci in np.flatnonzero(need):
                    row = self._cc_rows[int(ci)]
                    p_idx, ba_i, bb_i, p1a, p2a, ra_f, p1b, p2b, rb_f, _, _, _, _, fl_f, w_f, la_b, hs_i, c_idx_i, c_sgn_i = row
                    a1 = pos[ba_i] + rot[ba_i] @ p1a
                    b1 = pos[ba_i] + rot[ba_i] @ p2a
                    a2 = pos[bb_i] + rot[bb_i] @ p1b
                    b2 = pos[bb_i] + rot[bb_i] @ p2b
                    phi, c_a, c_b, n_w = sdf_capsule_capsule(a1, b1, ra_f, a2, b2, rb_f)
                    if c_idx_i >= 0 and phi < -0.20 * (ra_f + rb_f):
                        n_w = self._orient_crossing_normals_batch(
                            n_w[None, :],
                            np.array([phi], dtype=np.float64),
                            np.array([ra_f + rb_f], dtype=np.float64),
                            np.array([c_idx_i], dtype=np.int32),
                            np.array([c_sgn_i], dtype=np.float64),
                            rot[self._cross_ref_bi][None, :, :],
                            np.array([tg], dtype=np.int32),
                        )[0]
                    tphi = phi - fl_f
                    if hs_i >= 0 and self.cfg.enable_hard_alm and tphi < hard_best_phi[hs_i]:
                        hard_best_phi[hs_i] = tphi
                        hard_best_info[hs_i] = (ba_i, c_a, bb_i, c_b, n_w, la_b)
                    u = float(margins_t[p_idx]) - tphi
                    if u > 0.0:
                        psi, dpsi, d2psi = c2_barrier(u, float(deltas_t[p_idx]))
                        w_eff = w_pen_ht2 * w_f
                        energy += w_eff * psi
                        cc_ba_l.append(ba_i)
                        cc_bb_l.append(bb_i)
                        cc_ca_l.append(c_a)
                        cc_cb_l.append(c_b)
                        cc_nw_l.append(n_w)
                        cc_la_l.append(la_b)
                        cc_wg_l.append(w_eff * dpsi)
                        cc_wh_l.append(w_eff * d2psi)
                if cc_ba_l:
                    act_ba_l.append(np.array(cc_ba_l, dtype=np.int32))
                    act_bb_l.append(np.array(cc_bb_l, dtype=np.int32))
                    act_ca_l.append(np.stack(cc_ca_l, axis=0))
                    act_cb_l.append(np.stack(cc_cb_l, axis=0))
                    act_nw_l.append(np.stack(cc_nw_l, axis=0))
                    act_la_l.append(np.array(cc_la_l, dtype=bool))
                    act_wg_l.append(np.array(cc_wg_l, dtype=np.float64))
                    act_wh_l.append(np.array(cc_wh_l, dtype=np.float64))

            # --- 1D. Single Plucker BLAS Jacobian + BLAS Rank-K Hessian ---
            if act_ba_l:
                all_ba = np.concatenate(act_ba_l, axis=0)
                all_bb = np.concatenate(act_bb_l, axis=0)
                all_ca = np.concatenate(act_ca_l, axis=0)
                all_cb = np.concatenate(act_cb_l, axis=0)
                all_nw = np.concatenate(act_nw_l, axis=0)
                all_la = np.concatenate(act_la_l, axis=0)
                all_wg = np.concatenate(act_wg_l, axis=0)
                all_wh = np.concatenate(act_wh_l, axis=0)

                G_act = self._batch_rel_normal_jacobians(
                    state, all_ba, all_ca, all_bb, all_cb, all_nw, all_la, use_asym, axial_mask
                )
                grad -= all_wg @ G_act
                hess += (G_act.T * all_wh[None, :]) @ G_act

        # Build hard-core ALM inequality cache in ONE batched Plucker call!
        ineq_cache: list[tuple[float, np.ndarray]] = []
        if self.cfg.enable_collision and self.cfg.enable_hard_alm and n_hard > 0:
            g_vals = (-hard_best_phi - hard_slack) * alm_scale
            act_slots: list[int] = []
            h_ba, h_bb, h_ca, h_cb, h_nw, h_la = [], [], [], [], [], []
            for s_i in range(n_hard):
                gv = float(g_vals[s_i])
                is_ever = bool(ever_row[s_i]) if ever_row is not None else False
                info = hard_best_info[s_i]
                if info is not None and (gv > -0.02 or is_ever):
                    if gv > 0.0 and ever_row is not None:
                        ever_row[s_i] = True
                    act_slots.append(s_i)
                    h_ba.append(info[0])
                    h_ca.append(info[1])
                    h_bb.append(info[2])
                    h_cb.append(info[3])
                    h_nw.append(info[4])
                    h_la.append(info[5])
            grad_map: dict[int, np.ndarray] = {}
            if act_slots:
                G_hard = self._batch_rel_normal_jacobians(
                    state,
                    np.array(h_ba, dtype=np.int32),
                    np.stack(h_ca, axis=0),
                    np.array(h_bb, dtype=np.int32),
                    np.stack(h_cb, axis=0),
                    np.stack(h_nw, axis=0),
                    np.array(h_la, dtype=bool),
                    use_asym,
                    axial_mask,
                )
                G_hard *= -alm_scale
                for idx_s, s_i in enumerate(act_slots):
                    grad_map[s_i] = G_hard[idx_s]
            for s_i in range(n_hard):
                ineq_cache.append((float(g_vals[s_i]), grad_map.get(s_i, zero_nv)))

        # ---- 2. SAIG-Style Hemisphere & Contralateral Crossing Ordering Penalty ----
        if self.cfg.enable_ordering and self.cfg.w_ord > 0.0 and self._ord_specs:
            w_ord_ht2 = float(self.cfg.w_ord) * self.inv_ht2
            delta_ord = 0.04 * self.h_t
            ord_G: list[np.ndarray] = []
            ord_wg: list[float] = []
            ord_wh: list[float] = []
            for bi_a, off_a, bi_b, off_b, h_loc_all, s_min_all, w_gate_all, ref_bi, is_ax_ord in self._ord_specs:
                wg = float(w_gate_all[tg])
                if wg <= 1e-6:
                    continue
                p_a = pos[bi_a] + rot[bi_a] @ off_a
                c_b = pos[bi_b] + rot[bi_b] @ off_b
                h_w = rot[ref_bi] @ h_loc_all[tg]
                d_vec = p_a - c_b
                s_ord = float(h_w[0] * d_vec[0] + h_w[1] * d_vec[1] + h_w[2] * d_vec[2])
                u_ord = float(s_min_all[tg]) - s_ord
                if u_ord <= 0.0:
                    continue

                psi, dpsi, d2psi = c2_barrier(u_ord, delta_ord)
                w_eff = w_ord_ht2 * wg
                energy += w_eff * psi

                g_s = self._fast_ordering_jacobian(state, bi_a, p_a, bi_b, c_b, h_w, ref_bi=ref_bi)
                if use_asym and is_ax_ord:
                    g_s = g_s * axial_mask
                ord_G.append(g_s)
                ord_wg.append(w_eff * dpsi)
                ord_wh.append(w_eff * d2psi)

            if ord_G:
                G_o = np.stack(ord_G, axis=0)
                wg_o = np.array(ord_wg, dtype=np.float64)
                wh_o = np.array(ord_wh, dtype=np.float64)
                grad -= wg_o @ G_o
                hess += (G_o.T * wh_o[None, :]) @ G_o

        self._last_fstate = state
        self._last_ineq_list = ineq_cache
        return energy, grad, hess

    def frame_inequalities(self, state: Any) -> list[tuple[float, np.ndarray]]:
        """Fixed-length core non-penetration inequalities for multi-outer PHR-ALM escalation."""
        if not self.cfg.enable_collision or not self.cfg.enable_hard_alm or not self._hard_pair_indices:
            return []
        t_loc, _ = self._resolve_frame_indices(state)
        bases = self._extract_window_bases(state, t_loc)
        if bases is not None and bases[3] == self._bpen_key and t_loc == self._bpen_last_t and t_loc < len(self._bpen_ineq):
            return self._bpen_ineq[t_loc]
        if state is self._last_fstate and len(self._last_ineq_list) == len(self._hard_pair_indices):
            return self._last_ineq_list

        # Standalone call fallback (e.g. unit test calling frame_inequalities directly)
        _, tg = self._resolve_frame_indices(state)
        pos, rot = state.pos, state.rot
        prims = self.cm.primitives
        hard_slack = self.cfg.hard_alm_slack_frac * self.h_t
        alm_scale = float(self.cfg.hard_alm_scale) / self.h_t
        axial_mask = self._ensure_model_caches(state)
        use_asym = abs(float(self.cfg.gamma_axial) - 1.0) > 1e-9

        out: list[tuple[float, np.ndarray]] = []
        for p_idx in self._hard_pair_indices:
            cp = self.cm.pairs[p_idx]
            pa, pb = prims[cp.idx_a], prims[cp.idx_b]
            hits = eval_primitive_pair_sdf(
                pa, pos[pa.bone_idx], rot[pa.bone_idx], pb, pos[pb.bone_idx], rot[pb.bone_idx]
            )
            best = min(hits, key=lambda h: h[0])
            phi_b, ca_b, cb_b, nw_b = best[0], best[1], best[2], best[3]
            c_idx_ab = -1
            c_sgn_ab = 1.0
            if (pa.role, pb.role) in self._cross_role_to_idx:
                c_idx_ab = self._cross_role_to_idx[(pa.role, pb.role)]
            elif (pb.role, pa.role) in self._cross_role_to_idx:
                c_idx_ab = self._cross_role_to_idx[(pb.role, pa.role)]
                c_sgn_ab = -1.0
            if c_idx_ab >= 0:
                ra_e = float(pa.radius) if pa.kind == "capsule" else (
                    float(np.min(pa.radii)) if pa.kind == "ellipsoid" else max(float(pa.r1), float(pa.r2))
                )
                rb_e = float(pb.radius) if pb.kind == "capsule" else (
                    float(np.min(pb.radii)) if pb.kind == "ellipsoid" else max(float(pb.r1), float(pb.r2))
                )
                nw_b = self._orient_crossing_normals_batch(
                    nw_b[None, :],
                    np.array([phi_b], dtype=np.float64),
                    np.array([ra_e + rb_e], dtype=np.float64),
                    np.array([c_idx_ab], dtype=np.int32),
                    np.array([c_sgn_ab], dtype=np.float64),
                    rot[self._cross_ref_bi][None, :, :],
                    np.array([tg], dtype=np.int32),
                )[0]
            tilde_phi = phi_b - cp.phi_floor
            g_val = (-tilde_phi - hard_slack) * alm_scale
            g_phi = self._fast_rel_normal_jacobian(state, pa.bone_idx, ca_b, pb.bone_idx, cb_b, nw_b)
            if use_asym and cp.is_limb_vs_axial:
                g_phi = g_phi * axial_mask
            out.append((g_val, -alm_scale * g_phi))
        return out


# ---------------------------------------------------------------------------
# Component 4: Independent Vertex-Level Mesh Penetration Auditor
# ---------------------------------------------------------------------------


def _audit_part_class(bone_name: str, role: str | None) -> int:
    """8-part semantic partition matching KinRef (`0=body, 1=head, 2=larm, 3=rarm, 4=lleg, 5=rleg, 6=lhand, 7=rhand`)."""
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


def _lbs_deform_verts_and_normals(
    world: np.ndarray,
    rest_inv: np.ndarray,
    verts: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sparse Linear Blend Skinning of sampled vertices & vertex normals `(T, N, 3)`."""
    T = len(world)
    N = len(verts)
    vp = np.zeros((T, N, 3), dtype=np.float64)
    vn = np.zeros((T, N, 3), dtype=np.float64)
    deform = world @ rest_inv[None]  # (T, J, 4, 4)
    for j in range(weights.shape[1]):
        ids = np.flatnonzero(weights[:, j] > 1e-6)
        if len(ids) == 0:
            continue
        wj = weights[ids, j][None, :, None]
        R_j = deform[:, j, :3, :3]  # (T, 3, 3)
        t_j = deform[:, j, :3, 3]   # (T, 3)
        vp[:, ids] += (np.einsum("tij,vj->tvi", R_j, verts[ids]) + t_j[:, None, :]) * wj
        vn[:, ids] += np.einsum("tij,vj->tvi", R_j, normals[ids]) * wj
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-10)
    return vp, vn


def audit_mesh_penetration(
    world: np.ndarray,
    names: Sequence[str],
    parents: Sequence[int],
    rest: np.ndarray,
    *,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    rest_tails: np.ndarray | None = None,
    bone_map: Mapping[str, str] | None = None,
    collision_model: CharacterCollisionModel | None = None,
    sample_count: int = 1600,
    frame_stride: int = 1,
    dist_threshold_frac: float = 0.04,
) -> dict[str, Any]:
    """Honest, independent mesh & primitive self-penetration auditor.

    Computes TWO independent penetration signals:
      1. Real skinned-mesh 3-gate part-aware Chamfer-NN penetration (KinRef Eq. 14-16 +
         contralateral L/R leg checks) directly on LBS-deformed vertices & normals from
         `(verts, faces, weights)`, reporting both raw and rest-seam-calibrated metrics.
      2. Exact analytical fitted-primitive SDF penetration across all frames & pairs
         (immune to KinRef's > 5 cm deep-tunneling blind spot).
    """
    world_arr = np.asarray(world, dtype=np.float64)
    rest_arr = np.asarray(rest, dtype=np.float64)
    names_l = [str(n) for n in names]
    parents_l = [int(p) for p in parents]
    T = len(world_arr)
    stride = max(1, int(frame_stride))
    frame_ids = list(range(0, T, stride))

    cm = collision_model
    if cm is None:
        cm = fit_character_collision_model(
            names_l,
            parents_l,
            rest_arr,
            verts=verts,
            faces=faces,
            weights=weights,
            rest_tails=rest_tails,
            bone_map=bone_map,
        )
    h_t = max(float(cm.height), 0.25)

    # ---- Part 1: Exact Analytical Primitive SDF Audit (all frames) ----
    prims = cm.primitives
    prim_max_pen_mm = 0.0
    prim_pen_depths: list[float] = []
    prim_pen_frames = 0
    prim_pen_pair_frames = 0
    worst_pair_label = "none"
    worst_pair_frame = -1

    for t in frame_ids:
        pos_t = world_arr[t, :, :3, 3]
        rot_t = world_arr[t, :, :3, :3]
        frame_max_mm = 0.0
        for cp in cm.pairs:
            pa, pb = prims[cp.idx_a], prims[cp.idx_b]
            hits = eval_primitive_pair_sdf(
                pa, pos_t[pa.bone_idx], rot_t[pa.bone_idx], pb, pos_t[pb.bone_idx], rot_t[pb.bone_idx]
            )
            tilde_phi = min(h[0] for h in hits) - cp.phi_floor
            pen_mm = max(0.0, -tilde_phi) * 1000.0
            if pen_mm > 2.0:
                prim_pen_pair_frames += 1
                prim_pen_depths.append(pen_mm)
            if pen_mm > frame_max_mm:
                frame_max_mm = pen_mm
            if pen_mm > prim_max_pen_mm:
                prim_max_pen_mm = pen_mm
                worst_pair_label = f"{pa.label}_vs_{pb.label}"
                worst_pair_frame = int(t)
        if frame_max_mm > 2.0:
            prim_pen_frames += 1

    out: dict[str, Any] = {
        "frames_audited": len(frame_ids),
        "height_m": round(h_t, 4),
        "prim_max_pen_mm": round(prim_max_pen_mm, 3),
        "prim_mean_pen_mm": round(float(np.mean(prim_pen_depths)) if prim_pen_depths else 0.0, 3),
        "prim_pen_frame_pct": round(100.0 * prim_pen_frames / max(len(frame_ids), 1), 2),
        "prim_pen_pair_frames": int(prim_pen_pair_frames),
        "worst_prim_pair": worst_pair_label,
        "worst_prim_frame": int(worst_pair_frame),
        "has_mesh_audit": False,
    }

    # ---- Part 2: Real Skinned-Mesh 3-Gate Part-Aware Chamfer-NN Audit ----
    if verts is None or faces is None or weights is None or len(verts) == 0 or len(faces) == 0:
        return out

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    w_arr = np.asarray(weights, dtype=np.float64)
    n_bones = len(names_l)
    bidx = cm.bidx
    idx_to_role = {v: k for k, v in bidx.items()}

    # Compute exact rest vertex normals on full mesh BEFORE subsampling
    vn_all = np.zeros_like(v_arr)
    fnrm = np.cross(v_arr[f_arr[:, 1]] - v_arr[f_arr[:, 0]], v_arr[f_arr[:, 2]] - v_arr[f_arr[:, 0]])
    for k in range(3):
        np.add.at(vn_all, f_arr[:, k], fnrm)
    vn_all /= np.maximum(np.linalg.norm(vn_all, axis=1, keepdims=True), 1e-10)

    # Assign 8-part semantic labels via parent-chain hierarchy (hair->Head, skirt->Body, fingers->Hand)
    bone_classes = np.zeros(n_bones, dtype=np.int32)
    for bi in range(n_bones):
        cur = bi
        cls = 0
        while cur >= 0:
            role_c = idx_to_role.get(cur)
            if role_c is not None or any(
                k in names_l[cur].lower() for k in ("hair", "head", "hand", "arm", "leg", "foot", "toe")
            ):
                cls = _audit_part_class(names_l[cur], role_c)
                break
            cur = parents_l[cur]
        bone_classes[bi] = cls

    part_all = bone_classes[w_arr.argmax(axis=1)]

    # Stratified deterministic farthest-point vertex sampling across the 8 semantic parts
    quotas = np.maximum(1, np.array([320, 260, 200, 200, 120, 120, 190, 190]) * int(sample_count) // 1600)
    chosen_list: list[int] = []
    for cls, quota in enumerate(quotas):
        ids = np.flatnonzero(part_all == cls)
        if len(ids) == 0:
            continue
        pts = v_arr[ids]
        cnt = min(int(quota), len(ids))
        mind = np.full(len(ids), np.inf, dtype=np.float64)
        last = 0
        for _ in range(cnt):
            chosen_list.append(int(ids[last]))
            mind = np.minimum(mind, np.sum((pts - pts[last]) ** 2, axis=1))
            last = int(np.argmax(mind))
    chosen = np.array(chosen_list, dtype=np.int32)
    v_sub = v_arr[chosen]
    vn_sub = vn_all[chosen]
    w_sub = w_arr[chosen]
    part_sub = part_all[chosen]

    rest_inv = np.linalg.inv(rest_arr)
    vp_rest, vn_rest = _lbs_deform_verts_and_normals(rest_arr[None], rest_inv, v_sub, vn_sub, w_sub)
    vp_seq, vn_seq = _lbs_deform_verts_and_normals(world_arr[frame_ids], rest_inv, v_sub, vn_sub, w_sub)

    dist_thresh = float(dist_threshold_frac) * h_t
    depth_gate_m = 0.002  # > 2 mm behind reference tangent plane

    # Asymmetric + contralateral part rules (KinRef + contralateral L/R leg checks)
    part_rules: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = [
        ("larm_lhand", (2, 6), (0, 1, 3, 7, 4, 5)),
        ("rarm_rhand", (3, 7), (0, 1, 2, 6, 4, 5)),
        ("lleg", (4,), (0, 1, 5)),
        ("rleg", (5,), (0, 1, 4)),
    ]

    rule_indices: list[tuple[str, np.ndarray, np.ndarray]] = []
    for rname, q_parts, r_parts in part_rules:
        q_idx = np.flatnonzero(np.isin(part_sub, q_parts))
        r_idx = np.flatnonzero(np.isin(part_sub, r_parts))
        if len(q_idx) > 0 and len(r_idx) > 0:
            rule_indices.append((rname, q_idx, r_idx))

    def _eval_3gate_frame(vp_f: np.ndarray, vn_f: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        res: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for rname, q_idx, r_idx in rule_indices:
            q_pos = vp_f[q_idx]
            q_nrm = vn_f[q_idx]
            r_pos = vp_f[r_idx]
            r_nrm = vn_f[r_idx]
            tree = cKDTree(r_pos)
            dists, nn = tree.query(q_pos, k=1, distance_upper_bound=dist_thresh)
            valid = np.isfinite(dists) & (nn < len(r_pos))
            pen_mask = np.zeros(len(q_idx), dtype=bool)
            pen_depth = np.zeros(len(q_idx), dtype=np.float64)
            if np.any(valid):
                vi = np.flatnonzero(valid)
                nn_v = nn[vi]
                disp = r_pos[nn_v] - q_pos[vi]
                proj = np.sum(disp * r_nrm[nn_v], axis=1)
                n_dot = np.sum(q_nrm[vi] * r_nrm[nn_v], axis=1)
                hit = (proj > depth_gate_m) & (n_dot < 0.0)
                pen_mask[vi] = hit
                pen_depth[vi] = np.where(hit, proj, 0.0)
            res[rname] = (pen_mask, pen_depth)
        return res

    # Calibrate rest-pose seam overlaps (e.g. cape/collar grazing upper arm in bind pose)
    rest_eval = _eval_3gate_frame(vp_rest[0], vn_rest[0])

    total_q_verts = sum(len(qi) for _, qi, _ in rule_indices)
    raw_pen_counts: list[int] = []
    cal_pen_counts: list[int] = []
    cal_depths_mm: list[float] = []
    by_group_counts: dict[str, list[int]] = {rn: [] for rn, _, _ in rule_indices}
    by_group_max_mm: dict[str, float] = {rn: 0.0 for rn, _, _ in rule_indices}

    for fi in range(len(frame_ids)):
        ev_f = _eval_3gate_frame(vp_seq[fi], vn_seq[fi])
        raw_c = 0
        cal_c = 0
        for rname, _, _ in rule_indices:
            pm, pd = ev_f[rname]
            raw_c += int(np.sum(pm))
            rest_pm = rest_eval[rname][0]
            cal_pm = pm & (~rest_pm)
            c_cnt = int(np.sum(cal_pm))
            cal_c += c_cnt
            by_group_counts[rname].append(c_cnt)
            if c_cnt > 0:
                d_mm = pd[cal_pm] * 1000.0
                cal_depths_mm.extend(d_mm.tolist())
                by_group_max_mm[rname] = max(by_group_max_mm[rname], float(np.max(d_mm)))
        raw_pen_counts.append(raw_c)
        cal_pen_counts.append(cal_c)

    denom_q = max(total_q_verts, 1)
    n_f = max(len(frame_ids), 1)
    out.update(
        {
            "has_mesh_audit": True,
            "mesh_sampled_verts": int(len(chosen)),
            "mesh_query_verts": int(total_q_verts),
            "mesh_pen_vert_pct": round(100.0 * float(np.mean(cal_pen_counts)) / denom_q, 3),
            "mesh_pen_vert_pct_raw": round(100.0 * float(np.mean(raw_pen_counts)) / denom_q, 3),
            "mesh_pen_frame_pct": round(100.0 * sum(1 for c in cal_pen_counts if c > 0) / n_f, 2),
            "mesh_pen_depth_mean_mm": round(float(np.mean(cal_depths_mm)) if cal_depths_mm else 0.0, 3),
            "mesh_pen_depth_max_mm": round(float(np.max(cal_depths_mm)) if cal_depths_mm else 0.0, 3),
            "mesh_pen_by_group_mean_verts": {
                k: round(float(np.mean(v)), 2) for k, v in by_group_counts.items()
            },
            "mesh_pen_by_group_max_mm": {
                k: round(float(v), 2) for k, v in by_group_max_mm.items()
            },
        }
    )
    return out


__all__ = [
    "AXIAL_ROLES",
    "CANONICAL_COLLISION_ROLES",
    "CharacterCollisionModel",
    "CollisionPair",
    "CollisionPrimitive",
    "GeometryGuidance",
    "GeometryGuidanceConfig",
    "INTERACTION_NODE_ROLES",
    "audit_mesh_penetration",
    "c2_barrier",
    "eval_primitive_pair_sdf",
    "fit_character_collision_model",
    "sdf_capsule_capsule",
    "sdf_sphere_ellipsoid",
    "sdf_sphere_round_cone",
]
