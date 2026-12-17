"""REACH: Retargeting, End-effectors, Articulation and Contacts for Humanoids."""
from __future__ import annotations

from reachkit.contacts import (
    compute_sole_offset,
    solve_ground_locomotion,
    solve_world_climb_contacts,
)
from reachkit.hands import (
    FINGER_ORDER,
    FINGER_RGB,
    HAND_GESTURES,
    bilateral_finger_rig_rotations,
    extract_hand_angles_3d,
)
from reachkit.intent import (
    enforce_skull_and_chest_clearance,
    get_body_landmark_frame,
    solve_intent_retargeting,
)
from reachkit.kinematics import (
    check_smoothness,
    local_to_world_batch,
    local_to_world_frame,
    minimal_arc_rot,
    resample_world_slerp,
    smoothstep,
    solve_two_bone_ik_frame,
    topological_order,
    world_to_local_batch,
)
from reachkit.kinref_bridge import (
    pack_kinref_bundle,
    unpack_kinref_output,
)
from reachkit.retarget import (
    retarget_smplh_to_rig,
)
from reachkit.skeleton import (
    SMPLH_CANONICAL_NAMES,
    SMPLH_PARENTS,
    canonical_smplh_rest_joints,
    detect_rest_basis,
    resolve_humanoid_bones,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "FINGER_ORDER",
    "FINGER_RGB",
    "HAND_GESTURES",
    "SMPLH_CANONICAL_NAMES",
    "SMPLH_PARENTS",
    "bilateral_finger_rig_rotations",
    "canonical_smplh_rest_joints",
    "check_smoothness",
    "compute_sole_offset",
    "detect_rest_basis",
    "enforce_skull_and_chest_clearance",
    "extract_hand_angles_3d",
    "get_body_landmark_frame",
    "local_to_world_batch",
    "local_to_world_frame",
    "minimal_arc_rot",
    "pack_kinref_bundle",
    "resample_world_slerp",
    "resolve_humanoid_bones",
    "retarget_smplh_to_rig",
    "smoothstep",
    "solve_ground_locomotion",
    "solve_intent_retargeting",
    "solve_two_bone_ik_frame",
    "solve_world_climb_contacts",
    "topological_order",
    "unpack_kinref_output",
    "world_to_local_batch",
]
