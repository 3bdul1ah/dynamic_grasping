"""OnRobot VGC10 gripper picking profile."""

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

VGC10_GRIPPER = "vgc10_gripper"

# Robot frame mapping. Keep this block fully explicit for every gripper.
ROBOT_CONFIG = RobotConfig(
    end_effector=VGC10_GRIPPER,
    base_position=[0.0, 0.0, 0.25],
    pedestal_half_extents=[0.13, 0.13, 0.125],
    wrist_link="link_6",
    tcp_link="suction",
    configure_tool_frames=True,
    arm_joint_names=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    gripper_base_position_from_wrist=[0.0, 0.0, 0.0],
    gripper_base_rpy_from_wrist=[0.0, 0.0, 0.0],
    tcp_position_from_wrist=[0.0, 0.0, 0.0835],
    tcp_rpy_from_wrist=[0.0, 0.0, 0.0],
    home_joints=[-0.0531, 0.1471, 1.4768, 0.0, 1.5175, 3.0882],
    ik_max_iterations=200,
    ik_residual_threshold=1.0e-5,
    arm_max_forces=[800.0, 800.0, 400.0, 200.0, 200.0, 200.0],
    default_move_duration=1.5,
)

# Camera preview only. The picker never uses RGBD/depth for tracking.
CAMERA_CONFIG = CameraConfig(
    # Keep the D435 bracket/mount aligned with tool0 for the VGC10 layout.
    bracket_rpy_from_tool=[0.0, 0.0, -np.pi / 2],
)

# Picker behavior. Keep the same field list in every gripper profile.
PROFILE = PickerProfile(
    name=VGC10_GRIPPER,
    robot_cfg=ROBOT_CONFIG,
    grasp_mode="suction",
    tool_yaw_offset=np.pi / 2,
    hover_offset=0.16,
    camera_cfg=CAMERA_CONFIG,
    finger_pad_clearance=0.058,
    finger_squeeze_margin=0.012,
    # Clearance between the cup lips and the object top at the descend
    # target; the lip drop below the TCP is added by the picker from the
    # gripper's calibrated tip_offset.
    suction_approach_gap=0.002,
    suction_safe_hold_z=0.78,
    # Half of the random episodes spawn airport-luggage parcels; the other
    # half keep the shared primitive shape pool.
    luggage_share=0.5,
)


def main(argv: list[str] | None = None):
    run_picker(PROFILE, argv)


if __name__ == "__main__":
    main()
