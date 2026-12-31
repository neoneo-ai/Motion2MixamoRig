"""Human → Mixamo per-frame retarget.

FK is T_bind * R_bind * R_anim. Mixamo rest bone lengths are never scaled.
Optional previous-frame rotations pick the 180-degree twist closest to the
last frame and enforce quaternion sign continuity. No temporal smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import (
    MixamoRig,
    R_BODY_ALIGN,
    anim_from_world_rotation,
    continue_quaternion,
    forward_kinematics,
    frame_anim_from_axes,
    frame_anim_from_two_vectors,
    human_to_mixamo,
    local_aim_axis,
    normalize,
    orthonormal_frame,
    pick_closest_aim_twist,
    quat_wxyz,
    rotation_aligning,
    swing_anim_to_direction,
    world_positions_m,
)

CONTROLLED = (
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:LeftShoulder",
    "mixamorig:RightShoulder",
    "mixamorig:LeftArm",
    "mixamorig:RightArm",
    "mixamorig:LeftForeArm",
    "mixamorig:RightForeArm",
    "mixamorig:LeftHand",
    "mixamorig:RightHand",
    "mixamorig:LeftUpLeg",
    "mixamorig:RightUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:RightLeg",
    "mixamorig:LeftFoot",
    "mixamorig:RightFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightToeBase",
)

# Mixamo bone → (human parent joint, human child joint) used as the aim vector.
# Spine2 uses a chest frame (not a single swing) so clavicle attachments keep the right twist.
#
# Spine/Spine1 aim global pelvis→torso vectors, not pelvis→spine1 / spine1→spine2
# local segment vectors. SMPL's spine chain is dense (pelvis, spine1, spine2, spine3,
# neck); mapping each Mixamo spine bone to its adjacent SMPL segment transfers the
# local curvature, producing a strongly arched back. Aiming global torso vectors keeps
# the Mixamo spine chain straight while preserving lean/yaw.
#
# Neck/Head must not aim along SMPL neck→head. That vector is a short (~9 cm)
# skull-center offset, often 50–70° from vertical, and flops Mixamo's longer
# neck/head bones. spine3→head is the stable head-up (skull above the chest)
# while still using the Human head joint. Joint mapping remains
# neck→mixamorig:Neck and head→mixamorig:Head.
#
# Mixamo Neck→Head and Head→HeadTop rest translations are not along local +Y
# (they include a forward +Z offset). Aiming that offset at head-up tilts the
# neck/head bones. Neck/Head therefore swing local +Y.
NECK_HEAD = ("mixamorig:Neck", "mixamorig:Head")
NECK_HEAD_AIM_LOCAL = np.array([0.0, 1.0, 0.0])
SPINE_GLOBAL_AIM = {
    "mixamorig:Spine": ("pelvis", "spine3"),
    "mixamorig:Spine1": ("pelvis", "neck"),
    "mixamorig:Spine2": ("pelvis", "neck"),
}

# Mixamo Head rest local axes. The bone's animation channel is rest-relative;
# Head rest identity gives local +X = anatomical left and +Y = head up.
HEAD_REST_LEFT = np.array([1.0, 0.0, 0.0])
HEAD_REST_UP = np.array([0.0, 1.0, 0.0])

SWING_TARGETS = {
    "mixamorig:Spine": SPINE_GLOBAL_AIM["mixamorig:Spine"],
    "mixamorig:Spine1": SPINE_GLOBAL_AIM["mixamorig:Spine1"],
    "mixamorig:Neck": ("spine3", "head"),
    "mixamorig:Head": ("spine3", "head"),
    "mixamorig:LeftShoulder": ("left_collar", "left_shoulder"),
    "mixamorig:LeftArm": ("left_shoulder", "left_elbow"),
    "mixamorig:LeftForeArm": ("left_elbow", "left_wrist"),
    "mixamorig:RightShoulder": ("right_collar", "right_shoulder"),
    "mixamorig:RightArm": ("right_shoulder", "right_elbow"),
    "mixamorig:RightForeArm": ("right_elbow", "right_wrist"),
    "mixamorig:LeftUpLeg": ("left_hip", "left_knee"),
    "mixamorig:LeftLeg": ("left_knee", "left_ankle"),
    "mixamorig:RightUpLeg": ("right_hip", "right_knee"),
    "mixamorig:RightLeg": ("right_knee", "right_ankle"),
}

SWING_TARGETS_NO_CLAVICLE = {
    "mixamorig:Spine": SPINE_GLOBAL_AIM["mixamorig:Spine"],
    "mixamorig:Spine1": SPINE_GLOBAL_AIM["mixamorig:Spine1"],
    "mixamorig:Spine2": SPINE_GLOBAL_AIM["mixamorig:Spine2"],
    "mixamorig:LeftArm": ("left_shoulder", "left_elbow"),
    "mixamorig:LeftForeArm": ("left_elbow", "left_wrist"),
    "mixamorig:RightArm": ("right_shoulder", "right_elbow"),
    "mixamorig:RightForeArm": ("right_elbow", "right_wrist"),
}

# Child that defines this bone's rest axis (local +Y after the full bind rotation).
AIM_CHILD = {
    "mixamorig:Spine": "mixamorig:Spine1",
    "mixamorig:Spine1": "mixamorig:Spine2",
    "mixamorig:Spine2": "mixamorig:Neck",
    "mixamorig:Neck": "mixamorig:Head",
    "mixamorig:Head": "mixamorig:HeadTop_End",
    "mixamorig:LeftShoulder": "mixamorig:LeftArm",
    "mixamorig:LeftArm": "mixamorig:LeftForeArm",
    "mixamorig:LeftForeArm": "mixamorig:LeftHand",
    "mixamorig:RightShoulder": "mixamorig:RightArm",
    "mixamorig:RightArm": "mixamorig:RightForeArm",
    "mixamorig:RightForeArm": "mixamorig:RightHand",
    "mixamorig:LeftUpLeg": "mixamorig:LeftLeg",
    "mixamorig:LeftLeg": "mixamorig:LeftFoot",
    "mixamorig:LeftFoot": "mixamorig:LeftToeBase",
    "mixamorig:LeftToeBase": "mixamorig:LeftToe_End",
    "mixamorig:RightUpLeg": "mixamorig:RightLeg",
    "mixamorig:RightLeg": "mixamorig:RightFoot",
    "mixamorig:RightFoot": "mixamorig:RightToeBase",
    "mixamorig:RightToeBase": "mixamorig:RightToe_End",
}


def swing_aim_local(rig: MixamoRig, bone_name: str) -> np.ndarray:
    """Rest axis that swing_anim_to_direction aligns with the Human target."""
    if bone_name in NECK_HEAD:
        return NECK_HEAD_AIM_LOCAL.copy()
    return rig.child_offset_cm(bone_name, AIM_CHILD[bone_name])


MIXAMO_TO_HUMAN = {
    "mixamorig:Hips": "pelvis",
    "mixamorig:Spine": "spine1",
    "mixamorig:Spine1": "spine2",
    "mixamorig:Spine2": "spine3",
    "mixamorig:Neck": "neck",
    "mixamorig:Head": "head",
    "mixamorig:LeftShoulder": "left_collar",
    "mixamorig:LeftArm": "left_shoulder",
    "mixamorig:LeftForeArm": "left_elbow",
    "mixamorig:LeftHand": "left_wrist",
    "mixamorig:RightShoulder": "right_collar",
    "mixamorig:RightArm": "right_shoulder",
    "mixamorig:RightForeArm": "right_elbow",
    "mixamorig:RightHand": "right_wrist",
    "mixamorig:LeftUpLeg": "left_hip",
    "mixamorig:LeftLeg": "left_knee",
    "mixamorig:LeftFoot": "left_ankle",
    "mixamorig:LeftToeBase": "left_foot",
    "mixamorig:RightUpLeg": "right_hip",
    "mixamorig:RightLeg": "right_knee",
    "mixamorig:RightFoot": "right_ankle",
    "mixamorig:RightToeBase": "right_foot",
}

ARM_POSITION_MARKERS = {
    "left_elbow": "mixamorig:LeftForeArm",
    "left_wrist": "mixamorig:LeftHand",
    "right_elbow": "mixamorig:RightForeArm",
    "right_wrist": "mixamorig:RightHand",
}

LEG_POSITION_MARKERS = {
    "left_hip": "mixamorig:LeftUpLeg",
    "left_knee": "mixamorig:LeftLeg",
    "left_ankle": "mixamorig:LeftFoot",
    "right_hip": "mixamorig:RightUpLeg",
    "right_knee": "mixamorig:RightLeg",
    "right_ankle": "mixamorig:RightFoot",
}

LEG_BONES = (
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:LeftToe_End",
    "mixamorig:RightUpLeg",
    "mixamorig:RightLeg",
    "mixamorig:RightFoot",
    "mixamorig:RightToeBase",
    "mixamorig:RightToe_End",
)

WORLD_UP = np.array([0.0, 1.0, 0.0])
HAND_LOCAL_AXIS = np.array([0.0, 1.0, 0.0])

MIXAMO_EDGES = [
    ("mixamorig:Hips", "mixamorig:Spine"),
    ("mixamorig:Spine", "mixamorig:Spine1"),
    ("mixamorig:Spine1", "mixamorig:Spine2"),
    ("mixamorig:Spine2", "mixamorig:Neck"),
    ("mixamorig:Neck", "mixamorig:Head"),
    ("mixamorig:Head", "mixamorig:HeadTop_End"),
    ("mixamorig:Spine2", "mixamorig:LeftShoulder"),
    ("mixamorig:LeftShoulder", "mixamorig:LeftArm"),
    ("mixamorig:LeftArm", "mixamorig:LeftForeArm"),
    ("mixamorig:LeftForeArm", "mixamorig:LeftHand"),
    ("mixamorig:Spine2", "mixamorig:RightShoulder"),
    ("mixamorig:RightShoulder", "mixamorig:RightArm"),
    ("mixamorig:RightArm", "mixamorig:RightForeArm"),
    ("mixamorig:RightForeArm", "mixamorig:RightHand"),
    ("mixamorig:Hips", "mixamorig:LeftUpLeg"),
    ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg"),
    ("mixamorig:LeftLeg", "mixamorig:LeftFoot"),
    ("mixamorig:LeftFoot", "mixamorig:LeftToeBase"),
    ("mixamorig:LeftToeBase", "mixamorig:LeftToe_End"),
    ("mixamorig:Hips", "mixamorig:RightUpLeg"),
    ("mixamorig:RightUpLeg", "mixamorig:RightLeg"),
    ("mixamorig:RightLeg", "mixamorig:RightFoot"),
    ("mixamorig:RightFoot", "mixamorig:RightToeBase"),
    ("mixamorig:RightToeBase", "mixamorig:RightToe_End"),
]

HUMAN_EDGES = [
    ("pelvis", "spine1"),
    ("spine1", "spine2"),
    ("spine2", "spine3"),
    ("spine3", "neck"),
    ("neck", "head"),
    ("spine3", "left_collar"),
    ("left_collar", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_hand"),
    ("spine3", "right_collar"),
    ("right_collar", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_hand"),
    ("pelvis", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot"),
    ("pelvis", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot"),
]

LENGTH_EDGES = [
    ("mixamorig:Spine2", "mixamorig:LeftShoulder"),
    ("mixamorig:LeftShoulder", "mixamorig:LeftArm"),
    ("mixamorig:LeftArm", "mixamorig:LeftForeArm"),
    ("mixamorig:LeftForeArm", "mixamorig:LeftHand"),
    ("mixamorig:Spine2", "mixamorig:RightShoulder"),
    ("mixamorig:RightShoulder", "mixamorig:RightArm"),
    ("mixamorig:RightArm", "mixamorig:RightForeArm"),
    ("mixamorig:RightForeArm", "mixamorig:RightHand"),
    ("mixamorig:Hips", "mixamorig:Spine"),
    ("mixamorig:Spine", "mixamorig:Spine1"),
    ("mixamorig:Spine1", "mixamorig:Spine2"),
    ("mixamorig:Spine2", "mixamorig:Neck"),
    ("mixamorig:Neck", "mixamorig:Head"),
    ("mixamorig:Head", "mixamorig:HeadTop_End"),
    ("mixamorig:Hips", "mixamorig:LeftUpLeg"),
    ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg"),
    ("mixamorig:LeftLeg", "mixamorig:LeftFoot"),
    ("mixamorig:LeftFoot", "mixamorig:LeftToeBase"),
    ("mixamorig:Hips", "mixamorig:RightUpLeg"),
    ("mixamorig:RightUpLeg", "mixamorig:RightLeg"),
    ("mixamorig:RightLeg", "mixamorig:RightFoot"),
    ("mixamorig:RightFoot", "mixamorig:RightToeBase"),
]


@dataclass
class FrameRetarget:
    r_anim: dict[str, np.ndarray]
    q_anim: dict[str, np.ndarray]
    r_anim_raw: dict[str, np.ndarray] = field(default_factory=dict)
    twist_flips: list[str] = field(default_factory=list)
    sign_flips: list[str] = field(default_factory=list)


def joint_mixamo(motion, frame: int, name: str) -> np.ndarray:
    return human_to_mixamo(motion.joint(frame, name))


def human_dir(motion, frame: int, start: str, end: str) -> np.ndarray:
    return joint_mixamo(motion, frame, end) - joint_mixamo(motion, frame, start)


def verify_rest_fk(rig: MixamoRig, atol: float = 1e-4) -> float:
    """Identity R_anim must reproduce the FBX rest pose (the full bind rotation included)."""
    world = forward_kinematics(rig, {})
    err = 0.0
    for name, bone in rig.bones.items():
        err = max(err, float(np.linalg.norm(world[name] - bone.rest_world)))
    if err > atol:
        raise RuntimeError(f"rest FK mismatch {err:.4g} > {atol} — bind-rotation composition is wrong")
    return err


def mixamo_proportioned_from(
    rig: MixamoRig,
    motion,
    frame: int,
    rest_pos: dict[str, np.ndarray],
    root_name: str,
    root_pos_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Rebuild descendants of root_name with Human directions and Mixamo rest lengths."""
    target: dict[str, np.ndarray] = {root_name: np.asarray(root_pos_m, dtype=np.float64).copy()}
    for name in rig.order:
        if name == root_name:
            continue
        parent = rig.bones[name].parent
        if parent is None or parent not in target:
            continue
        length = float(np.linalg.norm(rest_pos[name] - rest_pos[parent]))
        if name in MIXAMO_TO_HUMAN and parent in MIXAMO_TO_HUMAN:
            direction = human_dir(motion, frame, MIXAMO_TO_HUMAN[parent], MIXAMO_TO_HUMAN[name])
        else:
            direction = rest_pos[name] - rest_pos[parent]
        target[name] = target[parent] + normalize(direction) * length
    return target


def position_errors(
    posed: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    markers: dict[str, str],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label, bone in markers.items():
        delta = posed[bone] - target[bone]
        out[label] = {
            "error_m": float(np.linalg.norm(delta)),
            "dx": float(delta[0]),
            "dy": float(delta[1]),
            "dz": float(delta[2]),
            "mixamo_bone": bone,
        }
    return out


def _hips_rotation(rig: MixamoRig, motion, frame: int) -> np.ndarray:
    rest_world = forward_kinematics(rig, {})
    rest_pos = world_positions_m(rig, rest_world)
    r_rest_frame = orthonormal_frame(
        rest_pos["mixamorig:LeftUpLeg"] - rest_pos["mixamorig:RightUpLeg"],
        rest_pos["mixamorig:Neck"] - rest_pos["mixamorig:Hips"],
    )
    r_tgt_frame = orthonormal_frame(
        joint_mixamo(motion, frame, "left_hip") - joint_mixamo(motion, frame, "right_hip"),
        joint_mixamo(motion, frame, "neck") - joint_mixamo(motion, frame, "pelvis"),
    )
    r_hips_world = (r_tgt_frame @ r_rest_frame.T) @ rest_world["mixamorig:Hips"][:3, :3]
    return anim_from_world_rotation(rig.bones["mixamorig:Hips"], np.eye(3), r_hips_world)


def _spine2_chest_rotation(rig: MixamoRig, world: dict[str, np.ndarray], motion, frame: int) -> np.ndarray:
    bone = rig.bones["mixamorig:Spine2"]
    parent_r = world[bone.parent][:3, :3] if bone.parent else np.eye(3)
    rest_left = rig.child_offset_cm("mixamorig:Spine2", "mixamorig:LeftShoulder") - rig.child_offset_cm(
        "mixamorig:Spine2", "mixamorig:RightShoulder"
    )
    rest_up = rig.child_offset_cm("mixamorig:Spine2", "mixamorig:Neck")
    return frame_anim_from_axes(
        bone,
        parent_r,
        rest_left,
        rest_up,
        joint_mixamo(motion, frame, "left_collar") - joint_mixamo(motion, frame, "right_collar"),
        human_dir(motion, frame, "pelvis", "neck"),
    )


def _foot_rotation(rig: MixamoRig, world: dict[str, np.ndarray], motion, frame: int, side: str) -> np.ndarray:
    foot = f"mixamorig:{side}Foot"
    toe = f"mixamorig:{side}ToeBase"
    bone = rig.bones[foot]
    parent_r = world[bone.parent][:3, :3] if bone.parent else np.eye(3)
    along_local = rig.child_offset_cm(foot, toe)
    r_rest = parent_r @ bone.rest_rotation
    up_local = r_rest.T @ WORLD_UP
    ankle = "left_ankle" if side == "Left" else "right_ankle"
    foot_j = "left_foot" if side == "Left" else "right_foot"
    knee = "left_knee" if side == "Left" else "right_knee"
    tgt_along = human_dir(motion, frame, ankle, foot_j)
    tgt_up = WORLD_UP.copy()
    if abs(float(normalize(tgt_along) @ normalize(tgt_up))) > 0.95:
        tgt_up = human_dir(motion, frame, knee, ankle)
        if bone.parent:
            up_local = r_rest.T @ (parent_r @ rig.child_offset_cm(bone.parent, foot))
    return frame_anim_from_two_vectors(
        bone,
        parent_r,
        along_local,
        up_local,
        tgt_along,
        tgt_up,
    )


def _hand_rotation(rig: MixamoRig, world: dict[str, np.ndarray], motion, frame: int, side: str,
                   d_local: np.ndarray | None = None, *, hands=None, hand_mapping=None) -> np.ndarray:
    """Aim Mixamo Hand using MANO data when available.

    [local patch 2026-12-29] Rest axis is measured from the full rig (Hand→Middle1
    bind-local offset, passed in by build_animation from ybot_rig), not the hardcoded
    local +Y: in Y_Bot.fbx (from ybot.glb) the Hand bone's local +Y is the palm normal
    (world up in T-pose), 90° from the fingers — aiming +Y at the wrist→hand direction
    bent every wrist ~90° in all clips.

    The wrist→palm direction only fixes the finger axis; palm twist is free. When the
    hand pass is present, use the MANO wrist global rotation through the measured
    MANO→Mixamo Hand basis to lock finger/lateral axes, which fixes palm normal.
    """
    hand = f"mixamorig:{side}Hand"
    wrist_j = "left_wrist" if side == "Left" else "right_wrist"
    palm_j = "left_hand" if side == "Left" else "right_hand"
    tgt = human_dir(motion, frame, wrist_j, palm_j)
    bone = rig.bones[hand]
    parent_r = world[bone.parent][:3, :3] if bone.parent else np.eye(3)
    if hand_mapping is not None and hands is not None and frame < int(hands.n_frames):
        side_idx = 0 if side == "Left" else 1
        c = hand_mapping.basis.get(side)
        valid = np.asarray(hands.valid[frame], dtype=bool)
        if c is not None and bool(valid[side_idx]):
            orient = getattr(hands, "orient", None)
            cam_to_world = getattr(motion, "hand_cam_to_world", None)
            if orient is not None and cam_to_world is not None:
                # [local patch 2026-12-30] true hand orientation from HaMeR's wrist
                # global_orient (camera frame, MANO template axes). hand_pose[..., 0]
                # is the index1 finger joint, not the wrist — the old path below
                # derived the palm twist from a finger curl.
                #   D = R_BODY_ALIGN @ R_c2w @ Q_cam   (template axes -> Mixamo world)
                #   hand axes in world = D @ A_side ; local rest axes B_side = C @ A_side
                from .hand_retarget import _mano_frame

                q_cam = np.asarray(orient[frame, side_idx], dtype=np.float64)
                a = _mano_frame(hands.template_joints, side)
                b = c @ a
                d_mat = R_BODY_ALIGN @ np.asarray(cam_to_world, dtype=np.float64) @ q_cam
                return frame_anim_from_axes(
                    bone,
                    parent_r,
                    b[:, 0],
                    b[:, 1],
                    d_mat @ a[:, 0],
                    d_mat @ a[:, 1],
                )
            r_mano = np.asarray(hands.pose[frame, side_idx, 0], dtype=np.float64)
            r_rest = bone.rest_rotation
            r_hand_rest_world = parent_r @ r_rest
            tgt_finger_world = normalize(r_hand_rest_world @ (c @ r_mano[:, 0]), tgt.copy())
            tgt_lateral_world = normalize(r_hand_rest_world @ (c @ r_mano[:, 1]), tgt.copy())
            return frame_anim_from_axes(
                bone,
                parent_r,
                c[:, 0],
                c[:, 1],
                tgt_finger_world,
                tgt_lateral_world,
            )
    if float(np.linalg.norm(tgt)) < 1e-4:
        return np.eye(3)
    if d_local is None:
        middle = f"mixamorig:{side}HandMiddle1"
        if middle in rig.bones:
            d_local = rig.child_offset_cm(hand, middle)
        else:
            d_local = HAND_LOCAL_AXIS
    return swing_anim_to_direction(rig, world, hand, None, tgt, d_local=d_local)


def _head_rotation(rig: MixamoRig, world: dict[str, np.ndarray], motion, frame: int) -> np.ndarray:
    """Map SMPL head global orientation to Mixamo Head twist.

    Head aim alone does not preserve yaw: the neck/head bones only get pitched
    when we aim local +Y. Older clips therefore have a frozen Head bone. When
    the skeleton carries `joint_rotations`, use SMPL head local X/Y axes as the
    Mixamo Head left/up target frame.
    """
    bone = rig.bones["mixamorig:Head"]
    parent_r = world[bone.parent][:3, :3] if bone.parent else np.eye(3)
    rotations = getattr(motion, "joint_rotations", None)
    if rotations is None:
        return swing_anim_to_direction(
            rig,
            world,
            "mixamorig:Head",
            AIM_CHILD.get("mixamorig:Head"),
            human_dir(motion, frame, "spine3", "head"),
            d_local=NECK_HEAD_AIM_LOCAL,
        )
    idx = motion.index("head")
    r_head = np.asarray(rotations[frame, idx], dtype=np.float64)
    # SMPL head local axes: +X is anatomical left, +Y is head up, +Z is face
    # forward. human_to_mixamo maps human -X to Mixamo +X and -Z to +Z, so
    # R0/R1 land on the Mixamo Head rest axes (left/up) directly.
    tgt_left = normalize(R_BODY_ALIGN @ r_head[:, 0], HEAD_REST_LEFT.copy())
    tgt_up = normalize(R_BODY_ALIGN @ r_head[:, 1], HEAD_REST_UP.copy())
    return frame_anim_from_axes(bone, parent_r, HEAD_REST_LEFT, HEAD_REST_UP, tgt_left, tgt_up)


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    k = normalize(axis)
    kx = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


def _hand_has_mano_orient(motion, frame: int, side: str, hands, hand_mapping) -> bool:
    if hands is None or hand_mapping is None or frame >= int(hands.n_frames):
        return False
    if hand_mapping.basis.get(side) is None:
        return False
    side_idx = 0 if side == "Left" else 1
    if not bool(np.asarray(hands.valid[frame], dtype=bool)[side_idx]):
        return False
    return (
        getattr(hands, "orient", None) is not None
        and getattr(motion, "hand_cam_to_world", None) is not None
    )


FOREARM_TWIST_SHARE = 0.5


def _roll_about(r: np.ndarray, axis: np.ndarray) -> float:
    """Signed roll of rotation `r` about its own rest axis (radians, mod 2π).

    r = swing(axis -> r·axis) · Rot(axis, roll); the swing is removed with the
    shortest rotation taking `axis` onto `r @ axis`.
    """
    swing = rotation_aligning(axis, r @ axis)
    roll_m = swing.T @ r
    q = quat_wxyz(roll_m)
    if float(q[0]) < 0.0:
        q = -q
    return 2.0 * float(np.arctan2(float(q[1:] @ axis), float(q[0])))


def _angle_wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _distribute_wrist_twist(
    rig: MixamoRig,
    r_anim: dict[str, np.ndarray],
    q_anim: dict[str, np.ndarray],
    prev_r_anim: dict[str, np.ndarray] | None,
    prev_q_anim: dict[str, np.ndarray] | None,
    side: str,
    frame: int = -1,
) -> bool:
    """Split wrist pronation/supination between the ForeArm roll and the Hand joint.

    [local patch 2026-12-31] The body retarget only aims the arm bones
    (`swing_anim_to_direction`, roll continuity), while the HaMeR hand pass
    sets the Hand's absolute world orientation. Any supination the forearm did
    not pick up (e.g. palms-up with the forearm aimed forward) therefore lands
    as a 100-180 deg twist on the Hand joint: the hand's final world direction
    is right, but the wrist looks wrung around. Moving all of it onto the
    ForeArm roll (its own long axis) then makes the forearm look twisted
    instead; with no twist bones in this rig the minimax is to split the twist
    between the two joints. Rolling the ForeArm about the elbow->wrist axis
    changes neither the elbow/wrist positions nor the Hand's world orientation;
    the Hand keeps the remaining share (in the forearm frame, about the same
    axis), so each joint's local roll stays around half.
    """
    fore_name = f"mixamorig:{side}ForeArm"
    hand_name = f"mixamorig:{side}Hand"
    hand_bone = rig.bones[hand_name]
    r_fore = np.asarray(r_anim[fore_name], dtype=np.float64)
    r_hand = np.asarray(r_anim[hand_name], dtype=np.float64)
    rest_hand = np.asarray(hand_bone.rest_rotation, dtype=np.float64)
    axis = normalize(rig.child_offset_cm(fore_name, hand_name), np.array([0.0, 1.0, 0.0]))
    # wrist rotation relative to rest, expressed in the forearm-local frame
    delta = (rest_hand @ r_hand) @ rest_hand.T
    q = quat_wxyz(delta)
    if float(q[0]) < 0.0:
        q = -q
    twist = 2.0 * float(np.arctan2(float(q[1:] @ axis), float(q[0])))
    if abs(twist) < 1e-9:
        return False
    # A split twist is no longer invariant under 2π changes of the minimal twist
    # (half of 2π rotates the forearm by π): near a 180° supinated wrist the
    # minimal representation flips sign each time the relative rotation crosses
    # the quaternion double-cover boundary, which would snap both bones by 90°.
    # Track the continuous branch by comparing the rolled ForeArm's roll about
    # its own axis (aim swing excluded) with the previous frame's roll.
    prev_fore = None if prev_r_anim is None else prev_r_anim.get(fore_name)
    prev_roll = None if prev_fore is None else _roll_about(np.asarray(prev_fore, dtype=np.float64), axis)
    base_roll = _roll_about(r_fore, axis)
    # total pronation/supination relative to the twist-free swing (variant invariant)
    total = base_roll + twist
    best = None
    _dbg = []
    for turns in (0, 1):
        forearm_roll = FOREARM_TWIST_SHARE * total + turns * np.pi
        hand_twist = _angle_wrap(total - forearm_roll)
        if prev_roll is None:
            score = abs(hand_twist)
        else:
            score = abs(_angle_wrap(forearm_roll - prev_roll))
        _dbg.append((turns, round(float(np.degrees(forearm_roll)), 1), round(float(np.degrees(hand_twist)), 1), round(float(np.degrees(score)), 1)))
        if best is None or score < best[0]:
            best = (score, forearm_roll, r_fore)
    _, forearm_roll, _ = best
    import os as _os
    if _os.environ.get("M2MR_TWIST_DEBUG"):
        import sys as _sys
        _sys.stderr.write(
            f"[twist] f{frame} {side} base={np.degrees(base_roll):.1f} twist={np.degrees(twist):.1f} total={np.degrees(_angle_wrap(total)):.1f} "
            f"prev={None if prev_roll is None else round(float(np.degrees(prev_roll)), 1)} cand={_dbg} chosen={np.degrees(forearm_roll):.1f}\n"
        )
    forearm_twist = forearm_roll - base_roll
    r_fore_new = r_fore @ _axis_angle_matrix(axis, forearm_twist)
    r_hand_new = (
        rest_hand.T
        @ _axis_angle_matrix(axis, -forearm_twist)
        @ rest_hand
        @ r_hand
    )
    r_anim[fore_name] = r_fore_new
    r_anim[hand_name] = r_hand_new
    for name in (fore_name, hand_name):
        q_prev = None if prev_q_anim is None else prev_q_anim.get(name)
        q_new, _ = continue_quaternion(quat_wxyz(r_anim[name]), q_prev)
        q_anim[name] = q_new
    return True


# Bones whose rotation is built from two independent human directions (or is
# constant). They are fully determined by the current frame's data, so there is
# no twist ambiguity for the continuity rule to resolve. Letting the rule
# prefer the 180-degree twist variant anyway lets one transient glitch in the
# extracted data latch permanently: once the previous frame is in the flipped
# state, the flipped variant of every later (correct) rotation stays closest
# to it, and the character finishes the clip facing backwards.
FULLY_DETERMINED = frozenset({
    "mixamorig:Hips",
    "mixamorig:Spine2",
    "mixamorig:LeftFoot",
    "mixamorig:RightFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightToeBase",
})


def retarget_one_frame(
    rig: MixamoRig,
    motion,
    frame: int,
    *,
    clavicles: bool = True,
    legs: bool = True,
    prev_r_anim: dict[str, np.ndarray] | None = None,
    prev_q_anim: dict[str, np.ndarray] | None = None,
    hand_axes: dict[str, np.ndarray] | None = None,
    hands=None,
    hand_mapping=None,
) -> FrameRetarget:
    hips_t_cm = joint_mixamo(motion, frame, "pelvis") / rig.meters_per_unit
    r_anim = {name: np.eye(3) for name in rig.order}
    q_anim = {name: np.array([1.0, 0.0, 0.0, 0.0]) for name in rig.order}
    twist_flips: list[str] = []
    sign_flips: list[str] = []

    def fk() -> dict[str, np.ndarray]:
        return forward_kinematics(rig, r_anim, hips_translation_cm=hips_t_cm)

    def commit(name: str, rotation: np.ndarray) -> None:
        q_prev = None if prev_q_anim is None else prev_q_anim.get(name)
        head_is_framed = name == "mixamorig:Head" and getattr(motion, "joint_rotations", None) is not None
        # [local patch 2026-12-30 C] 带手数据的手骨不走 twist 闩：MANO 路径每帧唯一确定旋转，
        # 闩只会把早期锁错的 180° 变体续成一整条（掌向 180° 的真凶候选）。
        # 无手数据的手骨保持闩（aim 不定）。测试 C：不翻目标符号，只去闩。
        hand_is_framed = (
            name in ("mixamorig:LeftHand", "mixamorig:RightHand")
            and hands is not None
            and hand_mapping is not None
            and frame < int(hands.n_frames)
        )
        if name in FULLY_DETERMINED or head_is_framed or hand_is_framed:
            r_pick, did_twist = np.asarray(rotation, dtype=np.float64), False
        else:
            axis = swing_aim_local(rig, name) if name in AIM_CHILD or name in NECK_HEAD else local_aim_axis(rig, name)
            r_prev = None if prev_r_anim is None else prev_r_anim.get(name)
            r_pick, did_twist = pick_closest_aim_twist(rotation, r_prev, axis)
        q = quat_wxyz(r_pick)
        q, did_sign = continue_quaternion(q, q_prev)
        r_anim[name] = r_pick
        q_anim[name] = q
        if did_twist:
            twist_flips.append(name)
        if did_sign:
            sign_flips.append(name)

    def apply_swings(targets: dict[str, tuple[str, str]]) -> None:
        for bone_name, (h_a, h_b) in targets.items():
            rotation = swing_anim_to_direction(
                rig,
                fk(),
                bone_name,
                AIM_CHILD.get(bone_name),
                human_dir(motion, frame, h_a, h_b),
                d_local=swing_aim_local(rig, bone_name),
            )
            commit(bone_name, rotation)

    commit("mixamorig:Hips", _hips_rotation(rig, motion, frame))
    if clavicles:
        apply_swings(
            {
                "mixamorig:Spine": SWING_TARGETS["mixamorig:Spine"],
                "mixamorig:Spine1": SWING_TARGETS["mixamorig:Spine1"],
            }
        )
        commit("mixamorig:Spine2", _spine2_chest_rotation(rig, fk(), motion, frame))
        apply_swings(
            {
                "mixamorig:Neck": SWING_TARGETS["mixamorig:Neck"],
                "mixamorig:LeftShoulder": SWING_TARGETS["mixamorig:LeftShoulder"],
                "mixamorig:LeftArm": SWING_TARGETS["mixamorig:LeftArm"],
                "mixamorig:LeftForeArm": SWING_TARGETS["mixamorig:LeftForeArm"],
                "mixamorig:RightShoulder": SWING_TARGETS["mixamorig:RightShoulder"],
                "mixamorig:RightArm": SWING_TARGETS["mixamorig:RightArm"],
                "mixamorig:RightForeArm": SWING_TARGETS["mixamorig:RightForeArm"],
            }
        )
        commit("mixamorig:Head", _head_rotation(rig, fk(), motion, frame))
        commit("mixamorig:LeftHand", _hand_rotation(rig, fk(), motion, frame, "Left",
                                                      None if hand_axes is None else hand_axes.get("Left"),
                                                      hands=hands, hand_mapping=hand_mapping))
        commit("mixamorig:RightHand", _hand_rotation(rig, fk(), motion, frame, "Right",
                                                      None if hand_axes is None else hand_axes.get("Right"),
                                                      hands=hands, hand_mapping=hand_mapping))
        for side in ("Left", "Right"):
            if _hand_has_mano_orient(motion, frame, side, hands, hand_mapping):
                _distribute_wrist_twist(rig, r_anim, q_anim, prev_r_anim, prev_q_anim, side, frame)
    else:
        apply_swings(SWING_TARGETS_NO_CLAVICLE)
        apply_swings(
            {
                "mixamorig:Neck": SWING_TARGETS["mixamorig:Neck"],
            }
        )
        commit("mixamorig:Head", _head_rotation(rig, fk(), motion, frame))
    if legs:
        apply_swings(
            {
                "mixamorig:LeftUpLeg": SWING_TARGETS["mixamorig:LeftUpLeg"],
                "mixamorig:LeftLeg": SWING_TARGETS["mixamorig:LeftLeg"],
                "mixamorig:RightUpLeg": SWING_TARGETS["mixamorig:RightUpLeg"],
                "mixamorig:RightLeg": SWING_TARGETS["mixamorig:RightLeg"],
            }
        )
        commit("mixamorig:LeftFoot", _foot_rotation(rig, fk(), motion, frame, "Left"))
        commit("mixamorig:LeftToeBase", np.eye(3))
        commit("mixamorig:RightFoot", _foot_rotation(rig, fk(), motion, frame, "Right"))
        commit("mixamorig:RightToeBase", np.eye(3))
    r_raw = {name: np.asarray(rot, dtype=np.float64).copy() for name, rot in r_anim.items()}
    return FrameRetarget(
        r_anim=r_anim,
        q_anim=q_anim,
        r_anim_raw=r_raw,
        twist_flips=twist_flips,
        sign_flips=sign_flips,
    )
