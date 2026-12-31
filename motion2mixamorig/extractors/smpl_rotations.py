"""SMPL-X world parameters -> 24-joint global rotations.

`skeleton_motion.npz` retargets joint positions. Positions do not carry head
twist, so the Mixamo Head bone stays at rest unless the SMPL rotations are
preserved. This module computes the head (and other joint) global rotations
from GVHMR's world SMPL parameters for use by the retarget.
"""

from __future__ import annotations

import numpy as np

SMPL24_PARENTS = np.array(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 22],
    dtype=np.int64,
)

_BODY_POSE_JOINTS = 21


def _axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    aa = np.asarray(aa, dtype=np.float64)
    return Rotation.from_rotvec(aa).as_matrix().astype(np.float32)


def smpl24_global_rotations_from_world_params(smpl_params_world) -> np.ndarray:
    """Return `(F, 24, 3, 3)` global rotations in SMPL-X world coordinates.

    `smpl_params_world` is GVHMR's dict with `global_orient` (`F, 3`) and
    `body_pose` (`F, 63`). Body-pose axis-angle entries map to SMPL-24 joints
    1..21 in kinematic-tree order.
    """
    global_orient = np.asarray(smpl_params_world["global_orient"], dtype=np.float64)
    body_pose = np.asarray(smpl_params_world["body_pose"], dtype=np.float64)
    if global_orient.ndim != 2 or global_orient.shape[1] != 3:
        raise ValueError(f"global_orient must be (F, 3), got {global_orient.shape}")
    if body_pose.ndim != 2 or body_pose.shape[1] != _BODY_POSE_JOINTS * 3:
        raise ValueError(f"body_pose must be (F, {_BODY_POSE_JOINTS * 3}), got {body_pose.shape}")

    frames = global_orient.shape[0]
    out = np.zeros((frames, len(SMPL24_PARENTS), 3, 3), dtype=np.float32)
    out[:, 0] = _axis_angle_to_matrix(global_orient)
    for joint in range(1, len(SMPL24_PARENTS)):
        parent = int(SMPL24_PARENTS[joint])
        if joint <= _BODY_POSE_JOINTS:
            start = (joint - 1) * 3
            local = _axis_angle_to_matrix(body_pose[:, start:start + 3])
        else:
            local = np.broadcast_to(np.eye(3, dtype=np.float32), (frames, 3, 3))
        out[:, joint] = np.einsum("fij,fjk->fik", out[:, parent], local)
    return out
