"""Robotiq 2F-140 gripper picking profile."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim_cell.config import CameraConfig, RobotConfig

try:
    from .follow_and_pick import PickerProfile, run_picker
except ImportError:
    from follow_and_pick import PickerProfile, run_picker

ROBOTIQ_2F140_GRIPPER = "robotiq_2f140_gripper"

# Robot frame mapping. Keep this block fully explicit for every gripper.
ROBOT_CONFIG = RobotConfig(
    end_effector=ROBOTIQ_2F140_GRIPPER,
    base_position=[0.0, 0.0, 0.25],
    pedestal_half_extents=[0.13, 0.13, 0.125],
    wrist_link="link6",
    tcp_link="tcp",
    configure_tool_frames=True,
    arm_joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    gripper_base_position_from_wrist=[0.0, 0.0, 0.008],
    gripper_base_rpy_from_wrist=[0.0, 0.0, 0.0],
    tcp_position_from_wrist=[0.0, 0.0, 0.185],
    tcp_rpy_from_wrist=[0.0, 0.0, -1.57079632679],
    home_joints=[-0.0531, 0.1471, 1.4768, 0.0, 1.5175, 3.0882],
    ik_max_iterations=200,
    ik_residual_threshold=1.0e-5,
    arm_max_forces=[346.0, 346.0, 163.0, 50.0, 50.0, 50.0],
    default_move_duration=1.5,
)

# Camera preview only. The picker never uses RGBD/depth for tracking.
CAMERA_CONFIG = CameraConfig(
    # Rotate the D435 bracket/mount around tool0 for the Robotiq 2F-140 layout.
    bracket_rpy_from_tool=[0.0, 0.0, -np.pi / 2],
)

# Picker behavior. Keep the same field list in every gripper profile.
PROFILE = PickerProfile(
    name=ROBOTIQ_2F140_GRIPPER,
    robot_cfg=ROBOT_CONFIG,
    grasp_mode="finger",
    tool_yaw_offset=0.0,
    hover_offset=0.18,
    camera_cfg=CAMERA_CONFIG,
    finger_pad_clearance=0.035,
    finger_squeeze_margin=0.018,
    suction_approach_gap=0.018,
    suction_safe_hold_z=0.78,
)


def main(argv: list[str] | None = None):
    run_picker(PROFILE, argv)


if __name__ == "__main__":
    main()
