"""Shared synthetic multi-character rig & FlowHMR clip fixtures for REACH tests."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from reachkit.skeleton import (
    SMPLH_CANONICAL_NAMES,
    SMPLH_PARENTS,
    canonical_smplh_rest_joints,
)


def build_diverse_rig(
    *,
    scale: float = 1.0,
    facing: str = "-Y",
    a_pose_deg: float = 0.0,
    naming: str = "plain",
    include_fingers: bool = True,
    with_root: bool = False,
) -> tuple[list[str], list[int], np.ndarray]:
    """Construct an exact realistic/anime/chibi humanoid rig with configurable facing, A-pose, and naming."""
    j52 = canonical_smplh_rest_joints() * float(scale)
    z_shift = -float(min(j52[7, 1], j52[8, 1], j52[10, 1], j52[11, 1])) + 0.035 * scale

    if facing == "-Y":
        c_mat = np.column_stack([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    elif facing == "+X":
        c_mat = np.column_stack([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    else:
        raise ValueError(facing)

    pts = j52 @ c_mat.T
    pts[:, 2] += z_shift

    count = 52 if include_fingers else 22
    parents = list(SMPLH_PARENTS[:count])
    rest = np.broadcast_to(np.eye(4, dtype=np.float64), (count, 4, 4)).copy()
    for i in range(count):
        rest[i, :3, 3] = pts[i]
        rest[i, :3, :3] = c_mat

    if abs(a_pose_deg) > 1e-3:
        fwd = c_mat[:, 2]
        for arm_idx, sgn in ((16, +1.0), (17, -1.0)):
            rot = Rotation.from_rotvec(fwd * math.radians(-sgn * a_pose_deg)).as_matrix()
            pivot = rest[arm_idx, :3, 3].copy()
            for j in range(count):
                p = j
                while p >= 0 and p != arm_idx:
                    p = parents[p]
                if p == arm_idx:
                    rest[j, :3, 3] = rot @ (rest[j, :3, 3] - pivot) + pivot
                    rest[j, :3, :3] = rot @ rest[j, :3, :3]

    canon = list(SMPLH_CANONICAL_NAMES[:count])
    if naming == "mixamo":
        names = [f"mixamorig:{n}" for n in canon]
    elif naming == "plain":
        names = list(canon)
    elif naming == "vrm":
        vrm_map = {
            "Hips": "J_Bip_C_Hips", "Spine": "J_Bip_C_Spine", "Spine1": "J_Bip_C_Chest",
            "Spine2": "J_Bip_C_UpperChest", "Neck": "J_Bip_C_Neck", "Head": "J_Bip_C_Head",
            "LeftShoulder": "J_Bip_L_Shoulder", "RightShoulder": "J_Bip_R_Shoulder",
            "LeftArm": "J_Bip_L_UpperArm", "RightArm": "J_Bip_R_UpperArm",
            "LeftForeArm": "J_Bip_L_LowerArm", "RightForeArm": "J_Bip_R_LowerArm",
            "LeftHand": "J_Bip_L_Hand", "RightHand": "J_Bip_R_Hand",
            "LeftUpLeg": "J_Bip_L_UpperLeg", "RightUpLeg": "J_Bip_R_UpperLeg",
            "LeftLeg": "J_Bip_L_LowerLeg", "RightLeg": "J_Bip_R_LowerLeg",
            "LeftFoot": "J_Bip_L_Foot", "RightFoot": "J_Bip_R_Foot",
            "LeftToeBase": "J_Bip_L_ToeBase", "RightToeBase": "J_Bip_R_ToeBase",
        }
        names = []
        for n in canon:
            if n in vrm_map:
                names.append(vrm_map[n])
            elif n.startswith("LeftHand"):
                names.append("J_Bip_L_" + n.replace("LeftHand", "").replace("Pinky", "Little"))
            elif n.startswith("RightHand"):
                names.append("J_Bip_R_" + n.replace("RightHand", "").replace("Pinky", "Little"))
            else:
                names.append(n)
    elif naming == "ue5":
        ue5_map = {
            "Hips": "pelvis", "Spine": "spine_01", "Spine1": "spine_02", "Spine2": "spine_03",
            "Neck": "neck_01", "Head": "head",
            "LeftShoulder": "clavicle_l", "RightShoulder": "clavicle_r",
            "LeftArm": "upperarm_l", "RightArm": "upperarm_r",
            "LeftForeArm": "lowerarm_l", "RightForeArm": "lowerarm_r",
            "LeftHand": "hand_l", "RightHand": "hand_r",
            "LeftUpLeg": "thigh_l", "RightUpLeg": "thigh_r",
            "LeftLeg": "calf_l", "RightLeg": "calf_r",
            "LeftFoot": "foot_l", "RightFoot": "foot_r",
            "LeftToeBase": "ball_l", "RightToeBase": "ball_r",
        }
        names = []
        for n in canon:
            if n in ue5_map:
                names.append(ue5_map[n])
            elif n.startswith("LeftHand"):
                tail = n.replace("LeftHand", "").lower()
                names.append(f"{tail[:-1]}_0{tail[-1]}_l")
            elif n.startswith("RightHand"):
                tail = n.replace("RightHand", "").lower()
                names.append(f"{tail[:-1]}_0{tail[-1]}_r")
            else:
                names.append(n)
    else:
        raise ValueError(naming)

    if with_root:
        root_m = np.eye(4, dtype=np.float64)
        names = ["Root", *names]
        parents = [-1, *[p + 1 for p in parents]]
        rest = np.concatenate([root_m[None], rest], axis=0)
    return names, parents, rest


def make_synthetic_flowhmr_clip(frames: int = 48, fps: float = 30.0) -> dict[str, np.ndarray]:
    """Build a synthetic FlowHMR SMPL-H clip with arm raise, forward stride, hop, and finger curl."""
    t = np.linspace(0.0, (frames - 1) / fps, frames, dtype=np.float64)
    poses = np.zeros((frames, 52, 3), dtype=np.float64)
    trans = np.zeros((frames, 3), dtype=np.float64)
    trans[:, 2] = 1.2 * (t / max(t[-1], 1e-6))
    hop = np.exp(-0.5 * ((np.arange(frames) - frames * 0.5) / 2.2) ** 2) * 0.18
    trans[:, 1] = 0.92 + hop

    poses[:, 0, 1] = 0.12 * np.sin(2.0 * math.pi * t)
    poses[:, 16, 2] = -0.35 + 0.55 * np.sin(2.0 * math.pi * t)
    poses[:, 17, 2] = +0.35 - 0.55 * np.sin(2.0 * math.pi * t)
    poses[:, 18, 1] = -0.45 * (0.5 + 0.5 * np.sin(2.0 * math.pi * t))
    poses[:, 19, 1] = +0.45 * (0.5 + 0.5 * np.sin(2.0 * math.pi * t))
    poses[:, 1, 0] = 0.35 * np.sin(2.0 * math.pi * 1.2 * t)
    poses[:, 2, 0] = -0.35 * np.sin(2.0 * math.pi * 1.2 * t)
    poses[:, 4, 0] = 0.35 * np.maximum(0.0, -np.sin(2.0 * math.pi * 1.2 * t))
    poses[:, 5, 0] = 0.35 * np.maximum(0.0, np.sin(2.0 * math.pi * 1.2 * t))
    poses[:, 22, 2] = -0.5 * (0.5 + 0.5 * np.sin(2.0 * math.pi * t))
    poses[:, 37, 2] = +0.5 * (0.5 + 0.5 * np.sin(2.0 * math.pi * t))

    j52 = canonical_smplh_rest_joints()
    local_joints = np.repeat(j52[None], frames, axis=0)
    return {
        "poses": poses.astype(np.float32),
        "trans": trans.astype(np.float32),
        "local_joints_positions": local_joints.astype(np.float32),
        "foot_contacts": np.ones((frames, 4), dtype=np.float32),
        "mocap_framerate": np.float32(fps),
    }


def make_dummy_skinned_mesh(rest: np.ndarray, parents: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a triangulated box cluster around every bone for KinRef stratified 8-part sampling."""
    _ = parents
    n_bones = len(rest)
    verts_list = []
    faces_list = []
    weights_list = []
    offs = np.array(
        [
            [-0.03, -0.03, -0.03], [0.03, -0.03, -0.03], [0.03, 0.03, -0.03], [-0.03, 0.03, -0.03],
            [-0.03, -0.03, 0.03], [0.03, -0.03, 0.03], [0.03, 0.03, 0.03], [-0.03, 0.03, 0.03],
        ],
        dtype=np.float64,
    )
    box_tris = np.array(
        [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int32,
    )
    for b in range(n_bones):
        base_v = len(verts_list) * 8
        c = rest[b, :3, 3]
        verts_list.append(c[None] + offs)
        faces_list.append(box_tris + base_v)
        w = np.zeros((8, n_bones), dtype=np.float64)
        w[:, b] = 1.0
        weights_list.append(w)
    return (
        np.concatenate(verts_list, axis=0),
        np.concatenate(faces_list, axis=0),
        np.concatenate(weights_list, axis=0),
    )
