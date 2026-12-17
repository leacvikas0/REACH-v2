"""Universal humanoid bone resolution and rest-pose coordinate-frame detection.

Allows REACH's retargeter, contact solver, intent solver, and KinRef bridge to operate
across diverse humanoid rigs (Mixamo `mixamorig:*`, Mixamo numbered `mixamorig1:*`,
plain `Hips`/`LeftArm`, Blender `.L`/`.R`, VRM/Unity `J_Bip_*`, Unreal `pelvis`/`thigh_l`,
or explicit user JSON `--bone-map` overrides) without hardcoding one character's naming.
"""
from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np

# Exact 52-joint SMPL-H parent hierarchy (-1 = pelvis root)
SMPLH_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
    20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35,
    21, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50,
)

# Canonical role name for each of the 52 SMPL-H joints (indices 0..51)
SMPLH_CANONICAL_NAMES: tuple[str, ...] = (
    "Hips",
    "LeftUpLeg", "RightUpLeg", "Spine",
    "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine2",
    "LeftToeBase", "RightToeBase", "Neck",
    "LeftShoulder", "RightShoulder", "Head",
    "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm",
    "LeftHand", "RightHand",
    # Left fingers (22..36): Index, Middle, Pinky, Ring, Thumb (SMPL-H MANO order!)
    "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3",
    "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3",
    "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3",
    "LeftHandRing1", "LeftHandRing2", "LeftHandRing3",
    "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3",
    # Right fingers (37..51)
    "RightHandIndex1", "RightHandIndex2", "RightHandIndex3",
    "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3",
    "RightHandPinky1", "RightHandPinky2", "RightHandPinky3",
    "RightHandRing1", "RightHandRing2", "RightHandRing3",
    "RightHandThumb1", "RightHandThumb2", "RightHandThumb3",
)

SMPLH_ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(SMPLH_CANONICAL_NAMES)}


def _norm_token(name: str) -> str:
    """Normalize a rig bone name by stripping common prefixes and punctuation."""
    s = name.strip()
    if ":" in s:
        s = s.split(":")[-1]
    if "|" in s:
        s = s.split("|")[-1]
    # Strip Mixamo prefixes even when FBX/glTF/Unity strips the colon (`mixamorigHips`, `mixamorig1_LeftArm`)
    s = re.sub(r"^mixamorig\d*[ _-]?", "", s, flags=re.IGNORECASE)
    # Preserve L/R side markers on VRM (`J_Bip_L_UpperArm` -> `l_UpperArm`) while stripping center prefix
    s = re.sub(r"^j_bip_c_", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^j_bip_([lr])_", r"\1_", s, flags=re.IGNORECASE)
    s = re.sub(r"^(bip0*\d+[ _-]?|def[._-]|org[._-]|mch[._-])", "", s, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _build_role_aliases() -> dict[str, tuple[str, ...]]:
    """Build normalized alias lookup covering Mixamo, plain, Blender .L/.R, Rigify, VRM, and UE5 skeletons."""
    aliases: dict[str, list[str]] = {
        "Hips": ["hips", "pelvis", "hip", "rootpelvis", "cog"],
        "Spine": ["spine", "spine01", "spine0", "spinelower", "abdomen", "waist"],
        "Spine1": ["spine1", "spine02", "chest", "spine001", "spineupper", "torso"],
        "Spine2": ["spine2", "spine03", "upperchest", "spine002", "spine003", "chestupper"],
        "Neck": ["neck", "neck01", "neck001", "neck1", "spine004"],
        "Head": ["head", "headtop", "spine006"],
        "LeftShoulder": ["leftshoulder", "shoulderl", "claviclel", "lclavicle", "lshoulder", "collarl", "lcollar"],
        "RightShoulder": ["rightshoulder", "shoulderr", "clavicler", "rclavicle", "rshoulder", "collarr", "rcollar"],
        "LeftArm": ["leftarm", "leftupperarm", "upperarml", "lupperarm", "arml", "larm", "lshoulderarm"],
        "RightArm": ["rightarm", "rightupperarm", "upperarmr", "rupperarm", "armr", "rarm", "rshoulderarm"],
        "LeftForeArm": ["leftforearm", "leftlowerarm", "lowerarml", "llowerarm", "forearml", "lforearm", "elbowl", "lelbow"],
        "RightForeArm": ["rightforearm", "rightlowerarm", "lowerarmr", "rlowerarm", "forearmr", "rforearm", "elbowr", "relbow"],
        "LeftHand": ["lefthand", "handl", "lhand", "wristl", "lwrist"],
        "RightHand": ["righthand", "handr", "rhand", "wristr", "rwrist"],
        "LeftUpLeg": ["leftupleg", "leftupperleg", "leftthigh", "thighl", "lthigh", "uplegl", "lupleg", "upperlegl", "lupperleg", "lhip"],
        "RightUpLeg": ["rightupleg", "rightupperleg", "rightthigh", "thighr", "rthigh", "uplegr", "rupleg", "upperlegr", "rupperleg", "rhip"],
        "LeftLeg": ["leftleg", "leftlowerleg", "leftcalf", "leftshin", "calfl", "lcalf", "shinl", "lshin", "legl", "lleg", "lowerlegl", "llowerleg", "lknee"],
        "RightLeg": ["rightleg", "rightlowerleg", "rightcalf", "rightshin", "calfr", "rcalf", "shinr", "rshin", "legr", "rleg", "lowerlegr", "rlowerleg", "rknee"],
        "LeftFoot": ["leftfoot", "footl", "lfoot", "anklel", "lankle"],
        "RightFoot": ["rightfoot", "footr", "rfoot", "ankler", "rankle"],
        "LeftToeBase": ["lefttoebase", "lefttoes", "lefttoe", "toebasel", "ltoebase", "toel", "toesl", "balll", "lball", "ltoe"],
        "RightToeBase": ["righttoebase", "righttoes", "righttoe", "toebaser", "rtoebase", "toer", "toesr", "ballr", "rball", "rtoe"],
    }
    for side, sc in (("Left", "l"), ("Right", "r")):
        s_lo = side.lower()
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            fn_lo = fn.lower()
            alt_fn = ("little", "pinky") if fn == "Pinky" else (fn_lo,)
            vrm1_segs = {
                1: ("proximal", "metacarpal") if fn == "Thumb" else ("proximal",),
                2: ("intermediate", "proximal") if fn == "Thumb" else ("intermediate",),
                3: ("distal",),
            }
            for seg in (1, 2, 3):
                role = f"{side}Hand{fn}{seg}"
                cands = []
                for af in alt_fn:
                    cands.extend([
                        f"{s_lo}hand{af}{seg}",
                        f"{s_lo}{af}{seg}",
                        f"{af}0{seg}{sc}",
                        f"{af}00{seg}{sc}",
                        f"f{af}0{seg}{sc}",
                        f"f{af}{seg}{sc}",
                        f"{af}{seg}{sc}",
                        f"{sc}{af}{seg}",
                        f"hand{af}{seg}{sc}",
                        f"finger{af}{seg}{sc}",
                        f"{s_lo}finger{af}{seg}",
                    ])
                    for v1 in vrm1_segs[seg]:
                        cands.append(f"{s_lo}{af}{v1}")
                aliases[role] = cands
    return {k: tuple(v) for k, v in aliases.items()}


ROLE_ALIASES: dict[str, tuple[str, ...]] = _build_role_aliases()


def resolve_humanoid_bones(
    names: Sequence[str],
    bone_map: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Resolve canonical REACH humanoid roles (`Hips`, `LeftArm`, ..., `RightHandThumb3`) -> indices in `names`.

    Priority:
      1. Explicit `bone_map` entries (`{canonical_role: actual_bone_name}` or `{actual_bone_name: canonical_role}`).
      2. Exact match on `mixamorig:{role}` or `{role}`.
      3. Normalized alias match across Mixamo, plain, Blender `.L/.R`, VRM, and UE5 naming conventions.
    """
    name_to_idx = {str(n): i for i, n in enumerate(names)}
    # Prioritize deforming/plain bones over Rigify helper prefixes (`ORG-`, `MCH-`)
    norm_to_idx: dict[str, int] = {}
    helper_re = re.compile(r"^(org|mch)[._-]", flags=re.IGNORECASE)
    for is_helper_pass in (False, True):
        for i, n in enumerate(names):
            raw_s = str(n).strip()
            is_helper = bool(helper_re.match(raw_s))
            if is_helper != is_helper_pass:
                continue
            nt = _norm_token(raw_s)
            if nt and nt not in norm_to_idx:
                norm_to_idx[nt] = i

    resolved: dict[str, int] = {}
    used_indices: set[int] = set()

    # 1. Explicit user bone_map overrides
    if bone_map:
        for k, v in bone_map.items():
            if k in ROLE_ALIASES and v in name_to_idx:
                resolved[k] = name_to_idx[v]
                used_indices.add(name_to_idx[v])
            elif v in ROLE_ALIASES and k in name_to_idx:
                resolved[v] = name_to_idx[k]
                used_indices.add(name_to_idx[k])

    # 2. Exact Mixamo / canonical name match
    for role in SMPLH_CANONICAL_NAMES:
        if role in resolved:
            continue
        for cand in (f"mixamorig:{role}", role):
            if cand in name_to_idx and name_to_idx[cand] not in used_indices:
                resolved[role] = name_to_idx[cand]
                used_indices.add(name_to_idx[cand])
                break

    # 3. Normalized alias fallback
    for role in SMPLH_CANONICAL_NAMES:
        if role in resolved:
            continue
        for alias in ROLE_ALIASES[role]:
            idx = norm_to_idx.get(alias)
            if idx is not None and idx not in used_indices:
                resolved[role] = idx
                used_indices.add(idx)
                break

    # 3b. Rigify fallback: if no explicit Hips/pelvis exists but `DEF-spine` + `DEF-spine.001..003` exist,
    # map `spine` -> Hips and shift `spine.001/.002/.003` cleanly onto Spine/Spine1/Spine2.
    if "Hips" not in resolved and "spine" in norm_to_idx and "spine001" in norm_to_idx:
        # Rebuild spine mapping for Rigify convention
        rigify_pairs = [
            ("Hips", "spine"),
            ("Spine", "spine001"),
            ("Spine1", "spine002"),
            ("Spine2", "spine003"),
        ]
        for r_role, tok in rigify_pairs:
            if tok in norm_to_idx:
                resolved[r_role] = norm_to_idx[tok]

    # 4. Graceful spine chain fallback for rigs with only 1-2 spine bones (e.g. VRM Hips->Spine->Chest)
    if "Spine2" not in resolved:
        for fb in ("Spine1", "Spine"):
            if fb in resolved:
                resolved["Spine2"] = resolved[fb]
                break
    if "Spine1" not in resolved and "Spine" in resolved:
        resolved["Spine1"] = resolved["Spine"]

    return resolved


def detect_rest_basis(
    rest: np.ndarray,
    bone_idx: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal `(fwd, left, up)` world rest basis directly from a character's bind pose.

    Supports both `+X`-facing rigs (`left=+Y, up=+Z -> fwd=+X`) and standard Mixamo/Blender
    `-Y`-facing rigs (`left=+X, up=+Z -> fwd=-Y`) automatically.
    """
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if "Hips" in bone_idx and "Head" in bone_idx:
        v_up = rest[bone_idx["Head"], :3, 3] - rest[bone_idx["Hips"], :3, 3]
        # Snap to principal world vertical axis (+Z or +Y) while keeping upright alignment
        if abs(float(v_up[1])) > abs(float(v_up[2])) * 1.5:
            up = np.array([0.0, 1.0 if v_up[1] >= 0 else -1.0, 0.0], dtype=np.float64)
        else:
            up = np.array([0.0, 0.0, 1.0 if v_up[2] >= 0 else -1.0], dtype=np.float64)

    left = None
    for l_role, r_role in (("LeftUpLeg", "RightUpLeg"), ("LeftArm", "RightArm"), ("LeftShoulder", "RightShoulder")):
        if l_role in bone_idx and r_role in bone_idx:
            cand = rest[bone_idx[l_role], :3, 3] - rest[bone_idx[r_role], :3, 3]
            cand = cand - float(np.dot(cand, up)) * up
            n = float(np.linalg.norm(cand))
            if n > 1e-4:
                left = cand / n
                break
    if left is None:
        left = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up[1])) > 0.5 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    fwd = np.cross(left, up)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    left = np.cross(up, fwd)
    left /= max(float(np.linalg.norm(left)), 1e-6)
    return fwd, left, up


def canonical_smplh_rest_joints() -> np.ndarray:
    """Return symmetric canonical 52-joint SMPL-H T-pose joint centers in meters (+X Left, +Y Up, +Z Forward).

    Used to compute clean rest-pose shaft directions (`u_smpl`) and hand triads without requiring
    licensed SMPL-H mesh/regressor weight files at retargeting time.
    """
    j = np.zeros((52, 3), dtype=np.float64)
    # Pelvis & torso
    j[0] = [0.0, 0.0, 0.0]
    j[3] = [0.0, 0.11, -0.02]
    j[6] = [0.0, 0.24, -0.02]
    j[9] = [0.0, 0.30, 0.00]
    j[12] = [0.0, 0.51, -0.04]
    j[15] = [0.0, 0.58, 0.01]

    # Symmetric legs (leg length ~0.858 m)
    for idx_hip, idx_kn, idx_an, idx_toe, sgn in ((1, 4, 7, 10, +1.0), (2, 5, 8, 11, -1.0)):
        j[idx_hip] = [sgn * 0.070, -0.091, -0.006]
        j[idx_kn] = [sgn * 0.105, -0.470, -0.012]
        j[idx_an] = [sgn * 0.090, -0.868, -0.055]
        j[idx_toe] = [sgn * 0.116, -0.920, 0.066]

    # Symmetric arms & T-pose hands (palms down -Y, fingers along +/-X, thumb radial +Z)
    for idx_sh, idx_ar, idx_el, idx_wr, f0, sgn in (
        (13, 16, 18, 20, 22, +1.0),
        (14, 17, 19, 21, 37, -1.0),
    ):
        j[idx_sh] = [sgn * 0.080, 0.417, -0.036]
        j[idx_ar] = [sgn * 0.174, 0.449, -0.045]
        j[idx_el] = [sgn * 0.431, 0.436, -0.070]
        j[idx_wr] = [sgn * 0.683, 0.444, -0.073]
        # Index (f0+0..2), Middle (f0+3..5), Pinky (f0+6..8), Ring (f0+9..11)
        for offset_idx, x_mcp, z_off, l1, l2 in (
            (0, 0.784, -0.050, 0.032, 0.022),   # Index
            (3, 0.791, -0.074, 0.031, 0.023),   # Middle
            (6, 0.766, -0.113, 0.018, 0.016),   # Pinky
            (9, 0.779, -0.097, 0.028, 0.022),   # Ring
        ):
            base = f0 + offset_idx
            j[base + 0] = [sgn * x_mcp, 0.436, z_off]
            j[base + 1] = [sgn * (x_mcp + l1), 0.438, z_off]
            j[base + 2] = [sgn * (x_mcp + l1 + l2), 0.437, z_off]
        # Thumb (f0+12..14) angling distally +X and forward +Z
        tb = f0 + 12
        j[tb + 0] = [sgn * 0.723, 0.424, -0.045]
        j[tb + 1] = [sgn * 0.740, 0.425, -0.021]
        j[tb + 2] = [sgn * 0.761, 0.421, -0.006]
    return j
