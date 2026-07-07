"""Small SE(3) helpers. Quaternions follow PyBullet convention (x, y, z, w)."""

from typing import Sequence

import numpy as np
import pybullet as p


def top_down_orientation(yaw: float = 0.0) -> np.ndarray:
    """TCP orientation with the tool axis pointing down (world -Z).

    At yaw = pi/2 the gripper closes across the belt (belt runs along +Y).
    """
    return np.array(p.getQuaternionFromEuler([np.pi, 0.0, yaw]))


def quat_rotate(quat: Sequence[float], vec: Sequence[float]) -> np.ndarray:
    rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
    return rot @ np.asarray(vec, dtype=float)


def yaw_from_quat(quat: Sequence[float]) -> float:
    return p.getEulerFromQuaternion(quat)[2]
