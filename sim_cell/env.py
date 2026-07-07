"""SimEnv: the complete standalone simulation cell.

Builds the world, conveyor, pedestal, Doosan M1013, and Robotiq 2F-140, and
provides simple blocking commands so the arm moves cleanly anywhere:

    env = SimEnv(gui=True)
    box = env.spawn_box()
    env.move_arm_to([0.65, 0.0, 0.60])          # smooth TCP move, tool down
    env.move_arm_joints(env.robot.home)          # smooth joint-space move
    env.close_gripper()
    env.run(5.0)                                 # just let the sim run 5 s

Blocking commands step the physics (and the belt) internally, so objects keep
moving while the arm does.
"""

from typing import Optional, Sequence

import numpy as np
import pybullet as p

from .config import (
    BoxConfig, CameraConfig, ConveyorConfig, DomainRandomizationConfig, GripperConfig,
    RobotConfig, ROBOTIQ_2F140_GRIPPER_URDF_PATH, SimConfig,
)
from .camera_preview import HandEyeCameraPreview
from .conveyor import Conveyor
from .objects import (
    ObjectSpec, belt_safe_lateral_offset, random_object_spec, randomize_object_spec,
    spawn_object,
)
from .robots.doosan_m1013 import DoosanM1013
from .robots.robotiq_2f140_gripper import Robotiq2F140Gripper
from .robots.tool_frames import configured_urdf_path
from .robots.vgc10_gripper import VGC10Gripper
from .transforms import top_down_orientation
from .world import BulletWorld

_PEDESTAL_RGBA = (0.18, 0.20, 0.23, 1.0)


class SimEnv:
    def __init__(self, gui: bool = True, seed: int = 0,
                 sim_cfg: Optional[SimConfig] = None,
                 conveyor_cfg: Optional[ConveyorConfig] = None,
                 robot_cfg: Optional[RobotConfig] = None,
                 camera_cfg: Optional[CameraConfig] = None,
                 gripper_cfg: Optional[GripperConfig] = None,
                 randomization_cfg: Optional[DomainRandomizationConfig] = None):
        self.rng = np.random.default_rng(seed)
        self.sim_cfg = sim_cfg or SimConfig()
        self.conveyor_cfg = conveyor_cfg or ConveyorConfig()
        self.robot_cfg = robot_cfg or RobotConfig()
        self.camera_cfg = camera_cfg or CameraConfig()
        self.gripper_cfg = gripper_cfg or GripperConfig()
        self.randomization_cfg = randomization_cfg or DomainRandomizationConfig()

        self.world = BulletWorld(self.sim_cfg, gui=gui)
        self.conveyor = Conveyor(self.world, self.conveyor_cfg)

        ped = self.robot_cfg.pedestal_half_extents
        base = self.robot_cfg.base_position
        self.world.add_static_box(
            half_extents=ped, position=[base[0], base[1], ped[2]], rgba=_PEDESTAL_RGBA,
        )
        urdf_path = configured_urdf_path(
            self.robot_cfg, ROBOTIQ_2F140_GRIPPER_URDF_PATH, self.camera_cfg,
        )
        self.robot = DoosanM1013(self.world, self.robot_cfg, str(urdf_path))
        if self.robot_cfg.end_effector == "vgc10_gripper":
            self.gripper = VGC10Gripper(
                self.world, self.robot.body_id, self.gripper_cfg, self.robot.link_index,
            )
        else:
            self.gripper = Robotiq2F140Gripper(
                self.world, self.robot.body_id, self.gripper_cfg,
                self.robot.joint_index, self.robot.link_index,
            )
        self.robot.reset_joints(self.robot_cfg.home_joints)
        self.gripper.reset_open()
        self.camera_preview = HandEyeCameraPreview(self.camera_cfg) if gui else None

        self.boxes = []
        self.step_callbacks = []

    # ---------------------------------------------------------------- objects

    def randomize_conveyor_speed(self):
        lo, hi = self.randomization_cfg.conveyor_speed_range
        self.conveyor.set_speed(float(self.rng.uniform(lo, hi)))

    def spawn_object(self, spec: Optional[ObjectSpec] = None,
                     shape: Optional[str] = None,
                     position: Optional[Sequence[float]] = None,
                     on_belt: bool = True,
                     domain_randomization: bool = False):
        """Spawn a (by default random) graspable object on the belt.

        Returns (body_id, spec). Pass a spec for a specific object, or a
        shape name to restrict the primitive object family.
        """
        if spec is None:
            spec = random_object_spec(self.rng, shape=shape)
        if domain_randomization:
            spec = randomize_object_spec(spec, self.rng, self.randomization_cfg)
            if position is None:
                spawn_y = float(self.rng.uniform(*self.randomization_cfg.spawn_y_range))
                clearance = float(
                    self.rng.uniform(*self.randomization_cfg.spawn_z_clearance_range)
                )
                position = [
                    self.conveyor_cfg.center_x
                    + belt_safe_lateral_offset(spec, self.conveyor_cfg),
                    spawn_y,
                    self.conveyor_cfg.surface_z + spec.half_extents[2] + clearance,
                ]
        body = spawn_object(self.world, self.conveyor_cfg, spec, position=position)
        self.boxes.append(body)
        if on_belt:
            self.conveyor.capture(body)
        return body, spec

    def spawn_box(self, position: Optional[Sequence[float]] = None,
                  yaw: float = 0.0, cfg: Optional[BoxConfig] = None,
                  on_belt: bool = True) -> int:
        """Spawn a plain fixed box (the original Phase 1 object)."""
        cfg = cfg or BoxConfig()
        spec = ObjectSpec(
            shape="box", half_extents=list(cfg.half_extents), mass=cfg.mass,
            friction=cfg.friction, yaw=yaw, color=list(cfg.color),
        )
        body, _ = self.spawn_object(spec=spec, position=position, on_belt=on_belt)
        return body

    def remove_box(self, body_id: int):
        if self.gripper.holding(body_id):
            self.gripper.open()
        self.conveyor.forget(body_id)
        self.boxes.remove(body_id)
        p.removeBody(body_id, physicsClientId=self.world.cid)

    def box_pose(self, body_id: int):
        pos, orn = p.getBasePositionAndOrientation(body_id, physicsClientId=self.world.cid)
        return np.array(pos), np.array(orn)

    # --------------------------------------------------------------- stepping

    def step(self):
        """Advance one physics step, including belt transport and the
        belt-to-gripper handoff for every spawned box."""
        if hasattr(self.gripper, "step"):
            self.gripper.step()
        for body in self.boxes:
            self._manage_belt_capture(body)
            if hasattr(self.gripper, "update"):
                self.gripper.update(body)
            if self.gripper.holding(body):
                self.conveyor.release(body)
        self.conveyor.step()
        self.world.step()
        if self.camera_preview is not None:
            self.camera_preview.maybe_update(self)
        for callback in self.step_callbacks:
            callback(self)

    def run(self, duration: float):
        """Let the simulation run for a duration with no new commands."""
        t_end = self.world.t + duration
        while self.world.t < t_end and self.world.connected():
            self.step()

    def _manage_belt_capture(self, body: int):
        if self.conveyor.is_captured(body):
            if self.gripper.holding(body) or self.gripper.touching(body):
                self.conveyor.release(body)
        else:
            free_for = self.conveyor.released_since(body)
            if (free_for > self.conveyor_cfg.recapture_delay
                    and not self.gripper.holding(body)
                    and not self.gripper.touching(body)
                    and self.conveyor.on_belt(body)):
                self.conveyor.capture(body)

    # ------------------------------------------------------------- arm motion

    def move_arm_joints(self, q: Sequence[float],
                        duration: Optional[float] = None):
        """Smoothly move the arm to a joint posture (blocking)."""
        ramp = self.robot.ramp_to(q, duration)
        while not ramp.done(self.world.t) and self.world.connected():
            self.robot.command_joints(ramp.value(self.world.t))
            self.step()
        # A short settle so the motors converge on the final target.
        self.robot.command_joints(ramp.q1)
        self.run(0.1)

    def move_arm_to(self, position: Sequence[float], yaw: float = np.pi / 2,
                    orientation: Optional[Sequence[float]] = None,
                    duration: Optional[float] = None):
        """Smoothly move the TCP to a world position (blocking).

        Default orientation is tool-down with the fingers closing across the
        belt; pass `yaw` to rotate about vertical or a full quaternion via
        `orientation` for anything else.
        """
        orn = orientation if orientation is not None else top_down_orientation(yaw)
        q = self.robot.ik(position, orn)
        self.move_arm_joints(q, duration)

    def move_home(self, duration: Optional[float] = None):
        self.move_arm_joints(self.robot_cfg.home_joints, duration)

    # ---------------------------------------------------------------- gripper

    def open_gripper(self, wait: float = 0.5):
        self.gripper.open()
        self.run(wait)

    def close_gripper(self, width: float = 0.0, wait: float = 0.8):
        """Close toward a width (0 = fully closed; the object stalls the
        fingers and the motor force limit sets the grip force)."""
        self.gripper.close(width)
        self.run(wait)

    # ------------------------------------------------------------------ misc

    def tcp_position(self) -> np.ndarray:
        return self.robot.tcp_pose()[0]

    def close(self):
        self.world.disconnect()
