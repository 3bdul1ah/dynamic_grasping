"""All tunable numbers for the standalone simulation environment.

Plain dataclasses, no YAML. Edit values here directly.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

SIM_ENV_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = SIM_ENV_ROOT / "assets"
GENERATED_ASSET_DIR = ASSET_ROOT / "generated"

DOOSAN_ASSET_DIR = ASSET_ROOT / "robots" / "doosan_m1013"
DOOSAN_VISUAL_MESH_DIR = DOOSAN_ASSET_DIR / "meshes" / "visual"
DOOSAN_COLLISION_MESH_DIR = DOOSAN_ASSET_DIR / "meshes" / "collision"
ROBOTIQ_2F140_GRIPPER_URDF_PATH = (
    DOOSAN_ASSET_DIR / "urdf" / "m1013_with_robotiq_2f140_gripper.urdf"
)
VGC10_GRIPPER_URDF_PATH = DOOSAN_ASSET_DIR / "urdf" / "m1013_with_vgc10_gripper.urdf"

ROBOTIQ_2F140_GRIPPER_VISUAL_MESH_DIR = (
    ASSET_ROOT / "end_effectors" / "robotiq_2f140_gripper" / "meshes" / "visual"
)
ROBOTIQ_2F140_GRIPPER_COLLISION_MESH_DIR = (
    ASSET_ROOT / "end_effectors" / "robotiq_2f140_gripper" / "meshes" / "collision"
)
VGC10_GRIPPER_VISUAL_MESH_DIR = (
    ASSET_ROOT / "end_effectors" / "vgc10_gripper" / "meshes" / "visual"
)
VGC10_GRIPPER_COLLISION_MESH_DIR = (
    ASSET_ROOT / "end_effectors" / "vgc10_gripper" / "meshes" / "collision"
)

CAMERA_ASSET_DIR = ASSET_ROOT / "cameras" / "d435"
CAMERA_BRACKET_MESH = CAMERA_ASSET_DIR / "vision_bracket.dae"
D435_MESH = CAMERA_ASSET_DIR / "d435.dae"

# Default random spawn pool (finger-graspable primitives).
SHAPES = ("box", "small_box", "flat_box", "long_box", "wide_box", "tall_box", "cylinder")
# Airport-luggage style flat square-ish parcels: too wide for the 2F-140,
# ideal for multi-cup suction. Mixed into VGC10 episodes via the profile's
# luggage_share; also selectable explicitly with --shape luggage.
LUGGAGE_SHAPE = "luggage"
ALL_SHAPES = SHAPES + (LUGGAGE_SHAPE,)


@dataclass
class SimConfig:
    timestep: float = 1.0 / 240.0
    gravity: float = -9.81
    solver_iterations: int = 220
    contact_erp: float = 0.20
    friction_erp: float = 0.20
    # Error reduction for non-contact constraints (joints, the gripper's
    # closed parallelogram loops). Soft values let the finger linkage stretch
    # under load, tilting the pads and bleeding grip force.
    constraint_erp: float = 0.9
    solver_residual_threshold: float = 1.0e-7
    # In GUI mode, sleep each step so the simulation runs at wall-clock speed.
    slow_to_realtime: bool = True
    # Empty = PyBullet's normal GUI renderer. Set SIM_ENV_SAFE_GUI=1 to force
    # software OpenGL2 if the local graphics driver crashes.
    gui_options: str = ""
    gui_force_software_gl: bool = False
    gui_shadows: bool = True
    # PyBullet debug-line drawing can crash some OpenGL2/Mesa GUI sessions.
    gui_show_floor_grid: bool = False


@dataclass
class ConveyorConfig:
    # Belt axis is world +Y. Objects travel from spawn_y toward despawn_y.
    center_x: float = 0.65
    length: float = 2.0
    width: float = 0.35
    surface_z: float = 0.45
    speed: float = 0.13
    spawn_y: float = -0.80
    despawn_y: float = 0.95
    # A dropped object re-attaches to the belt after this long without
    # gripper contact.
    recapture_delay: float = 1.0


@dataclass
class BoxConfig:
    half_extents: List[float] = field(default_factory=lambda: [0.03, 0.03, 0.025])
    mass: float = 0.3
    friction: float = 0.8
    color: List[float] = field(default_factory=lambda: [0.85, 0.3, 0.1, 1.0])


@dataclass
class RobotConfig:
    # Technical end-effector name: "robotiq_2f140_gripper" or "vgc10_gripper".
    end_effector: str = "robotiq_2f140_gripper"
    base_position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.25])
    pedestal_half_extents: List[float] = field(default_factory=lambda: [0.13, 0.13, 0.125])
    # Real-robot calibration point. Configure camera/gripper/TCP poses relative
    # to this link when you replace the approximate values with measured ones.
    wrist_link: str = "link6"
    tcp_link: str = "tcp"
    # Runtime-generated URDF fixed joints use these values, so the simulated
    # gripper geometry and the control TCP move together.
    configure_tool_frames: bool = True
    gripper_base_position_from_wrist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.008])
    gripper_base_rpy_from_wrist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tcp_position_from_wrist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.185])
    tcp_rpy_from_wrist: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.57079632679])
    arm_joint_names: List[str] = field(
        default_factory=lambda: ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    )
    # Ready posture over the belt (found by IK, TCP at [0.65, 0, 0.68]).
    home_joints: List[float] = field(
        default_factory=lambda: [-0.0531, 0.1471, 1.4768, 0.0, 1.5175, 3.0882]
    )
    ik_max_iterations: int = 200
    ik_residual_threshold: float = 1.0e-5
    # Per-joint force limits for position control, from the URDF effort tags.
    arm_max_forces: List[float] = field(
        default_factory=lambda: [346.0, 346.0, 163.0, 50.0, 50.0, 50.0]
    )
    # Per-joint acceleration limits, rad/s^2 (each joint reaches its URDF
    # velocity limit in ~0.4 s, typical for a 10 kg-payload cobot).
    arm_max_accels: List[float] = field(
        default_factory=lambda: [5.2, 5.2, 7.9, 9.8, 9.8, 9.8]
    )
    # Fallback duration for a blocking move when the limit-based minimum
    # cannot be computed, seconds.
    default_move_duration: float = 1.5


@dataclass
class GripperConfig:
    open_width: float = 0.125
    max_force: float = 80.0
    # Real 2F-140 closing speed tops out at 250 mm/s; the linkage moves the
    # gap ~0.2 m per rad of finger_joint, so 1.25 rad/s ~= 250 mm/s.
    max_joint_velocity: float = 1.25
    pad_friction: float = 2.0
    # Normal force per pad that counts as an established grasp contact.
    contact_force_threshold: float = 0.5


@dataclass
class CameraConfig:
    width: int = 160
    height: int = 120
    fov_deg: float = 75.0
    near: float = 0.02
    far: float = 1.5
    preview_hz: float = 20.0
    show_visual: bool = True
    drive_gui_camera_from_hand_eye: bool = False
    # Hand-in-eye preview frame. The generated URDF attaches the D435 mesh at
    # this link; position/rpy below move from the mesh frame to the optical
    # frame used by PyBullet rendering. This is only for GUI viewing.
    parent_link: str = "d435i_camera"
    position_from_parent: List[float] = field(default_factory=lambda: [0.0, -0.12, 0.0555])
    rpy_from_parent: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Mesh-frame calibration from tool0, copied from the new M1013 xacro.
    bracket_position_from_tool: List[float] = field(default_factory=lambda: [0.0, 0.0, -0.004])
    bracket_rpy_from_tool: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    d435_position_from_bracket: List[float] = field(default_factory=lambda: [0.0, 0.12, 0.0455])
    d435_rpy_from_bracket: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class DomainRandomizationConfig:
    conveyor_speed_range: List[float] = field(default_factory=lambda: [0.04, 0.28])
    spawn_y_range: List[float] = field(default_factory=lambda: [-0.98, -0.50])
    spawn_z_clearance_range: List[float] = field(default_factory=lambda: [0.001, 0.040])
    lateral_offset_range: List[float] = field(default_factory=lambda: [-0.145, 0.145])
    yaw_range: List[float] = field(default_factory=lambda: [-3.1416, 3.1416])
    size_scale_range: List[float] = field(default_factory=lambda: [0.75, 1.30])
    height_scale_range: List[float] = field(default_factory=lambda: [0.70, 1.35])
    mass_scale_range: List[float] = field(default_factory=lambda: [0.35, 1.65])
    object_friction_range: List[float] = field(default_factory=lambda: [0.20, 1.65])
    object_restitution_range: List[float] = field(default_factory=lambda: [0.0, 0.16])
    object_spinning_friction_range: List[float] = field(default_factory=lambda: [0.0003, 0.014])
    object_rolling_friction_range: List[float] = field(default_factory=lambda: [0.0001, 0.006])
    color_brightness_range: List[float] = field(default_factory=lambda: [0.55, 1.35])
