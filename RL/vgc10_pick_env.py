"""Joint-space RL environment for VGC10 suction picking in PyBullet.

The policy observes robot state, object state, and conveyor belt speed. It
outputs bounded Doosan joint residuals plus a suction gate. PyBullet still
decides whether the suction cups seal and whether the object stays attached
while lifting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import sys

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import vgc10_gripper as vgc10_profile
from scripts.follow_and_pick import (
    ACQUIRE_START_Y,
    APPROACH_READY_TOL,
    DESCEND_READY_TOL,
    LIFT_DZ,
    LOOKAHEAD,
    REACH_X_MARGIN,
    REACH_Y_MAX,
    REACH_Y_MIN,
    REACH_Z_MAX,
    SETTLE_HOP_DZ,
    SUCTION_CENTER_LOOKAHEAD,
    SUCTION_PRESS_DEPTH,
    box_state,
    grasp_targets,
    tool_yaw,
)
from sim_cell.config import ALL_SHAPES, LUGGAGE_SHAPE
from sim_cell.env import SimEnv
from sim_cell.objects import belt_safe_lateral_offset
from sim_cell.robots.vgc10_gripper import FOOTPRINT_MARGIN, SEAL_GAP
from sim_cell.transforms import top_down_orientation, yaw_from_quat


@dataclass
class VGC10PickEnvConfig:
    """Configuration for the VGC10 RL environment."""

    gui: bool = True
    seed: int = 0
    shape: Optional[str] = LUGGAGE_SHAPE
    domain_randomization: bool = True
    randomize_speed: bool = True
    speed: Optional[float] = 0.13
    max_episode_steps: int = 160
    control_hz: float = 20.0
    joint_action_step: float = 0.08
    joint_residual_step: float = 0.025
    expert_residual_control: bool = True
    suction_threshold: float = 0.0
    reset_y_range: tuple[float, float] = (-0.72, -0.26)
    success_lift_height: float = 0.12
    success_lift_clearance: float = 0.10
    success_stable_steps: int = 3
    lift_settle_seconds: float = 0.15
    settle_seconds: float = 0.18
    min_tcp_z_margin: float = 0.035
    max_tcp_z: float = REACH_Z_MAX
    reset_hover_gap: float = 0.085
    reset_xy_noise: float = 0.035
    reset_z_noise: float = 0.018
    max_tool_tilt: float = 0.35
    include_tool_tilt_observation: bool = True
    allowed_shapes: tuple[str, ...] = field(default_factory=lambda: ALL_SHAPES)

    def to_jsonable(self) -> dict:
        data = asdict(self)
        data["allowed_shapes"] = list(self.allowed_shapes)
        data["reset_y_range"] = list(self.reset_y_range)
        return data


class VGC10PickEnv:
    """Minimal Gym-like environment without requiring gymnasium.

    Observation: normalized robot state, object state, and belt speed.
    Action: seven floats in [-1, 1]:
      0-5. normalized joint residuals around the scripted top-down IK target
      6. suction gate; positive turns suction on for the rest of the episode
    """

    action_dim = 7
    observation_dim = 37

    def __init__(self, config: VGC10PickEnvConfig | None = None):
        self.config = config or VGC10PickEnvConfig()
        if self.config.shape not in (None, "random") and self.config.shape not in self.config.allowed_shapes:
            raise ValueError(f"unknown shape {self.config.shape!r}; expected one of {self.config.allowed_shapes}")

        self.env = SimEnv(
            gui=self.config.gui,
            seed=self.config.seed,
            robot_cfg=vgc10_profile.ROBOT_CONFIG,
            camera_cfg=vgc10_profile.CAMERA_CONFIG,
        )
        # RL needs the main PyBullet GUI, not the hand-eye RGB preview. The
        # preview uses hardware OpenGL camera rendering and can segfault on
        # Intel/Mesa while training.
        self.env.camera_preview = None
        self.rng = np.random.default_rng(self.config.seed)
        self.profile = vgc10_profile.PROFILE
        self.box: Optional[int] = None
        self.spec = None
        self.steps = 0
        self.suction_active = False
        self._expert_phase = "approach"
        self.command_yaw = 0.0
        self.last_info: dict = {}
        self._cached_expert_command: Optional[tuple[np.ndarray, float]] = None
        self._hold_start_step: Optional[int] = None
        self._success_streak = 0
        self.control_steps = max(
            1,
            int(round(1.0 / (self.config.control_hz * self.env.sim_cfg.timestep))),
        )
        self.joint_lower_limits, self.joint_upper_limits = self.env.robot.joint_limits()
        self.observation_dim = int(self.reset().shape[0])

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.env.rng = np.random.default_rng(seed)

        if self.box is not None:
            try:
                self.env.remove_box(self.box)
            except ValueError:
                p.removeBody(self.box, physicsClientId=self.env.world.cid)
            self.box = None

        self.steps = 0
        self.suction_active = False
        self._expert_phase = "approach"
        self._cached_expert_command = None
        self._hold_start_step = None
        self._success_streak = 0
        self.env.gripper.open()
        self.env.robot.reset_joints(self.env.robot_cfg.home_joints)

        if self.config.randomize_speed:
            self.env.randomize_conveyor_speed()
        elif self.config.speed is not None:
            self.env.conveyor.set_speed(float(self.config.speed))

        shape = self._sample_shape()
        self.box, self.spec = self.env.spawn_object(
            shape=shape,
            domain_randomization=self.config.domain_randomization,
        )
        self._place_object_for_episode()

        state = box_state(self.env, self.box)
        self.command_yaw = float(state.yaw)
        self._reset_robot_near_object(state)
        self._settle()
        return self._observe()

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.box is None:
            raise RuntimeError("reset() must be called before step()")

        self.steps += 1
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.action_dim,):
            raise ValueError(f"expected action shape {(self.action_dim,)}, got {action.shape}")
        action = np.clip(action, -1.0, 1.0)

        if (not self.suction_active) and action[-1] > self.config.suction_threshold:
            self.env.gripper.close()
            self.suction_active = True

        self._command_action(action)
        for _ in range(self.control_steps):
            if not self.env.world.connected():
                break
            self.env.step()

        obs = self._observe()
        reward, terminated, info = self._reward_and_status(action)
        truncated = self.steps >= self.config.max_episode_steps and not terminated
        if terminated:
            info["done_reason"] = "grasp_lifted"
        elif truncated:
            info["timeout"] = True
            info["done_reason"] = self._failure_reason(info)
        else:
            info["done_reason"] = ""
        self.last_info = info
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self):
        self.env.close()

    def expert_action(self) -> np.ndarray:
        """Scripted picker expressed as the RL action target.

        In residual-control mode the scripted IK path is the controller anchor,
        so behavior cloning teaches zero joint residual plus the expert suction
        gate. This keeps training on the same top-down motion family as
        scripts/follow_and_pick.py instead of letting raw joints freely tilt the
        wrist.
        """
        if self.config.expert_residual_control:
            q_target, suction = self._expert_joint_target()
            self._cached_expert_command = (q_target.copy(), float(suction))
            action = np.zeros(self.action_dim, dtype=np.float32)
            action[-1] = np.clip(suction, -1.0, 1.0)
            return action

        q_target, suction = self._expert_joint_target()
        self._cached_expert_command = (q_target.copy(), float(suction))
        return self._joint_action_toward(q_target, suction)

    def _expert_joint_target(self) -> tuple[np.ndarray, float]:
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, _ = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        grasp_z, hover_z, _ = grasp_targets(self.env, self.profile, self.spec, state)

        if self.env.gripper.holding(self.box):
            self._expert_phase = "lift"
            if self._hold_start_step is None:
                self._hold_start_step = self.steps
            hold_steps = self.steps - self._hold_start_step
            settle_steps = max(1, int(round(self.config.lift_settle_seconds * self.config.control_hz)))
            if hold_steps <= settle_steps:
                belt_drift = min(max(float(self.env.conveyor.speed), 0.0), 0.35) / self.config.control_hz
                target = np.array([
                    tcp_pos[0],
                    tcp_pos[1] + belt_drift,
                    min(tcp_pos[2] + SETTLE_HOP_DZ, self.profile.suction_safe_hold_z),
                ], dtype=float)
            else:
                target = np.array([
                    tcp_pos[0],
                    tcp_pos[1],
                    min(tcp_pos[2] + LIFT_DZ, self.profile.suction_safe_hold_z),
                ], dtype=float)
            return self._q_toward(target, state.yaw), 1.0

        self._hold_start_step = None

        if self._expert_phase == "approach":
            pred = state.position + state.velocity * LOOKAHEAD
            target = np.array([pred[0], pred[1], hover_z], dtype=float)
            pos_err = float(np.linalg.norm(target - tcp_pos))
            if pos_err <= APPROACH_READY_TOL:
                self._expert_phase = "descend"
            return self._q_toward(target, state.yaw), -1.0

        if self._expert_phase == "descend":
            pred = state.position + state.velocity * LOOKAHEAD
            target = np.array([pred[0], pred[1], grasp_z], dtype=float)
            xy_err = float(np.linalg.norm(target[:2] - tcp_pos[:2]))
            z_err = abs(float(target[2] - tcp_pos[2]))
            if xy_err <= DESCEND_READY_TOL and z_err <= 0.018:
                self._expert_phase = "seal"
            return self._q_toward(target, state.yaw), 1.0

        if self._expert_phase == "seal":
            pred = state.position + state.velocity * SUCTION_CENTER_LOOKAHEAD
            tip_drop = float(getattr(self.env.gripper, "tip_offset", 0.0))
            target_z = min(tcp_pos[2], state.top_z + tip_drop - SUCTION_PRESS_DEPTH)
            target = np.array([pred[0], pred[1], target_z], dtype=float)
            return self._q_toward(target, state.yaw), 1.0

        target = np.array([
            tcp_pos[0],
            tcp_pos[1],
            min(tcp_pos[2] + SETTLE_HOP_DZ, self.profile.suction_safe_hold_z),
        ], dtype=float)
        return self._q_toward(target, state.yaw), 1.0

    # ------------------------------------------------------------------ core

    def _sample_shape(self) -> Optional[str]:
        if self.config.shape == "random":
            if self.rng.random() < self.profile.luggage_share:
                return LUGGAGE_SHAPE
            return None
        return self.config.shape

    def _place_object_for_episode(self):
        assert self.box is not None and self.spec is not None
        x = self.env.conveyor_cfg.center_x + belt_safe_lateral_offset(
            self.spec,
            self.env.conveyor_cfg,
        )
        y = float(self.rng.uniform(*self.config.reset_y_range))
        z = self.env.conveyor_cfg.surface_z + self.spec.half_extents[2] + 0.003
        orn = p.getQuaternionFromEuler([0.0, 0.0, self.spec.yaw])
        p.resetBasePositionAndOrientation(
            self.box,
            [x, y, z],
            orn,
            physicsClientId=self.env.world.cid,
        )
        p.resetBaseVelocity(
            self.box,
            linearVelocity=[0.0, float(self.env.conveyor.speed), 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.env.world.cid,
        )

    def _reset_robot_near_object(self, state):
        pred = state.position + state.velocity * LOOKAHEAD
        tip_drop = float(getattr(self.env.gripper, "tip_offset", 0.0))
        target = np.array(
            [
                pred[0] + float(self.rng.uniform(-self.config.reset_xy_noise, self.config.reset_xy_noise)),
                pred[1] + float(self.rng.uniform(-self.config.reset_xy_noise, self.config.reset_xy_noise)),
                state.top_z + tip_drop + self.config.reset_hover_gap
                + float(self.rng.uniform(-self.config.reset_z_noise, self.config.reset_z_noise)),
            ],
            dtype=float,
        )
        x_half = self.env.conveyor_cfg.width * 0.5 + REACH_X_MARGIN
        target[0] = float(np.clip(
            target[0],
            self.env.conveyor_cfg.center_x - x_half,
            self.env.conveyor_cfg.center_x + x_half,
        ))
        target[1] = float(np.clip(target[1], REACH_Y_MIN - 0.12, REACH_Y_MAX + 0.16))
        target[2] = float(np.clip(
            target[2],
            self.env.conveyor_cfg.surface_z + self.config.min_tcp_z_margin,
            self.config.max_tcp_z,
        ))
        orientation = top_down_orientation(tool_yaw(self.profile, self.command_yaw))
        q = self.env.robot.ik(target, orientation, rest=self.env.robot_cfg.home_joints)
        self.env.robot.reset_joints(q)
        self.env.robot.command_joints(q)

    def _settle(self):
        for _ in range(max(1, int(self.config.settle_seconds / self.env.sim_cfg.timestep))):
            self.env.step()

    def _command_action(self, action: np.ndarray):
        current_q = self.env.robot.joint_positions()
        if self.config.expert_residual_control:
            if self._cached_expert_command is not None:
                expert_q, _ = self._cached_expert_command
                self._cached_expert_command = None
            else:
                expert_q, _ = self._expert_joint_target()
            joint_delta = action[:6].astype(float) * self.config.joint_residual_step
            target_q = np.clip(
                expert_q + joint_delta,
                self.joint_lower_limits,
                self.joint_upper_limits,
            )
        else:
            joint_delta = action[:6].astype(float) * self.config.joint_action_step
            target_q = np.clip(
                current_q + joint_delta,
                self.joint_lower_limits,
                self.joint_upper_limits,
            )
        self.env.robot.command_joints(target_q)

    def _q_toward(self, target: np.ndarray, yaw: float) -> np.ndarray:
        orientation = top_down_orientation(tool_yaw(self.profile, yaw))
        return self.env.robot.ik(
            target,
            orientation,
            rest=self.env.robot.joint_positions(),
        )

    def _action_toward(self, target: np.ndarray, yaw: float, suction: float) -> np.ndarray:
        return self._joint_action_toward(self._q_toward(target, yaw), suction)

    def _joint_action_toward(self, q_target: np.ndarray, suction: float) -> np.ndarray:
        current_q = self.env.robot.joint_positions()
        q_target = np.clip(q_target, self.joint_lower_limits, self.joint_upper_limits)
        normalized_delta = (q_target - current_q) / self.config.joint_action_step
        action = np.zeros(self.action_dim, dtype=np.float32)
        action[:6] = np.clip(normalized_delta, -1.0, 1.0)
        action[-1] = np.clip(suction, -1.0, 1.0)
        return action

    def _observe(self) -> np.ndarray:
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, tcp_orn = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        tip_z = tcp_pos[2] - float(getattr(self.env.gripper, "tip_offset", 0.0))
        q = self.env.robot.joint_positions()
        q_dot = self.env.robot.joint_velocities()
        q_home = np.asarray(self.env.robot_cfg.home_joints, dtype=float)
        velocity_limits = np.maximum(self.env.robot.velocity_limits, 1.0e-6)
        tool_yaw_now = _wrap_angle(yaw_from_quat(tcp_orn) - self.profile.tool_yaw_offset)
        tool_tilt, tool_down_alignment = _tool_down_metrics(tcp_orn)
        yaw_err = _wrap_angle(state.yaw - tool_yaw_now)

        obs_values = [
            (state.position[0] - tcp_pos[0]) / 0.35,
            (state.position[1] - tcp_pos[1]) / 0.85,
            (state.top_z - tip_z) / 0.20,
            (state.position[0] - self.env.conveyor_cfg.center_x) / 0.30,
            state.position[1] / 0.85,
            (state.top_z - self.env.conveyor_cfg.surface_z) / 0.16,
            state.velocity[0] / 0.35,
            state.velocity[1] / 0.35,
            state.velocity[2] / 0.35,
            (tcp_pos[0] - self.env.conveyor_cfg.center_x) / 0.45,
            tcp_pos[1] / 0.90,
            (tcp_pos[2] - self.env.conveyor_cfg.surface_z) / 0.55,
            *((q - q_home) / np.pi),
            *(q_dot / velocity_limits),
            np.sin(state.yaw),
            np.cos(state.yaw),
            np.sin(yaw_err),
            np.cos(yaw_err),
            np.sin(tool_yaw_now),
            np.cos(tool_yaw_now),
        ]
        if self.config.include_tool_tilt_observation:
            obs_values.extend([tool_tilt / np.pi, tool_down_alignment])
        obs_values.extend([
            float(self.env.conveyor.speed) / 0.35,
            float(self.suction_active),
            float(self.env.gripper.holding(self.box)),
            self.steps / max(1, self.config.max_episode_steps),
            state.height / 0.16,
        ])
        obs = np.array(obs_values, dtype=np.float32)
        return np.clip(obs, -5.0, 5.0)

    def _reward_and_status(self, action: np.ndarray) -> tuple[float, bool, dict]:
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, tcp_orn = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        tip_z = tcp_pos[2] - float(getattr(self.env.gripper, "tip_offset", 0.0))
        tool_yaw_now = _wrap_angle(yaw_from_quat(tcp_orn) - self.profile.tool_yaw_offset)
        tool_tilt, _ = _tool_down_metrics(tcp_orn)
        xy_error = float(np.linalg.norm(state.position[:2] - tcp_pos[:2]))
        z_error = abs(float(state.top_z - tip_z))
        yaw_error = abs(_wrap_angle(state.yaw - tool_yaw_now))
        cup_edge_error, cup_gap_error, cup_inside_ratio = self._suction_alignment()
        holding = bool(self.env.gripper.holding(self.box))
        object_bottom_z = float(state.top_z - state.height)
        lift_clearance = object_bottom_z - float(self.env.conveyor_cfg.surface_z)
        lifted = holding and lift_clearance >= self.config.success_lift_clearance
        expert_like_posture = tool_tilt <= self.config.max_tool_tilt
        lift_ready = lifted and expert_like_posture
        self._success_streak = self._success_streak + 1 if lift_ready else 0
        success = self._success_streak >= self.config.success_stable_steps
        out_of_window = state.position[1] > REACH_Y_MAX + 0.25 or state.position[1] < ACQUIRE_START_Y - 0.25

        reward = -0.01
        reward -= 0.80 * min(xy_error, 0.45)
        reward -= 0.55 * min(z_error, 0.28)
        reward -= 0.06 * min(yaw_error, np.pi)
        reward -= 0.55 * min(tool_tilt, np.pi / 2.0)
        reward -= 0.020 * float(np.linalg.norm(action[:6]))
        reward += 0.12 * float(np.exp(-xy_error / 0.055))
        reward += 0.10 * float(np.exp(-cup_edge_error / 0.018))
        reward += 0.08 * float(np.exp(-cup_gap_error / 0.018))
        reward += 0.10 * cup_inside_ratio

        close_xy = xy_error < 0.035
        close_z = z_error < 0.014
        suction_ready = cup_inside_ratio >= 0.75 and cup_edge_error < 0.008 and cup_gap_error <= SEAL_GAP * 2.5
        if close_xy:
            reward += 0.05
        if close_z:
            reward += 0.05
        if suction_ready and not self.suction_active:
            reward += 0.12 * max(float(action[-1]), 0.0)
        if self.suction_active and not holding:
            reward += 0.10 if suction_ready and expert_like_posture else -1.20
        if close_xy and close_z and self.suction_active:
            reward += 0.12
        if holding:
            reward += 0.80 if expert_like_posture else -1.50
            lift_progress = min(max(lift_clearance, 0.0), self.config.success_lift_clearance)
            reward += 8.0 * lift_progress if expert_like_posture else 0.0
        if lifted:
            reward += 2.0
        if success:
            reward += 80.0
        if lifted and not expert_like_posture:
            reward -= 12.0
        if self.steps >= self.config.max_episode_steps and not success:
            reward -= 80.0 if not holding else 45.0
        if out_of_window and not holding:
            reward -= 12.0

        terminated = bool(success)
        info = {
            "success": bool(success),
            "holding": holding,
            "lifted": bool(lifted),
            "lift_clearance": lift_clearance,
            "object_bottom_z": object_bottom_z,
            "stable_lift_steps": self._success_streak,
            "required_stable_lift_steps": self.config.success_stable_steps,
            "xy_error": xy_error,
            "z_error": z_error,
            "yaw_error": yaw_error,
            "tool_tilt": tool_tilt,
            "expert_like_posture": bool(expert_like_posture),
            "cup_edge_error": cup_edge_error,
            "cup_gap_error": cup_gap_error,
            "cup_inside_ratio": cup_inside_ratio,
            "object_y": float(state.position[1]),
            "object_z": float(state.position[2]),
            "out_of_window": bool(out_of_window),
            "suction_active": bool(self.suction_active),
            "expert_phase": self._expert_phase,
        }
        return reward, terminated, info

    def _failure_reason(self, info: dict) -> str:
        if bool(info.get("holding", False)) and not bool(info.get("lifted", False)):
            return "holding_not_lifted"
        if bool(info.get("suction_active", False)) and not bool(info.get("holding", False)):
            return "suction_no_hold"
        if bool(info.get("out_of_window", False)):
            return "object_out_of_window"
        if not bool(info.get("expert_like_posture", True)):
            return "tool_not_top_down"
        return "timeout_no_grasp"

    def _suction_alignment(self) -> tuple[float, float, float]:
        assert self.box is not None
        aabb_min, aabb_max = p.getAABB(self.box, physicsClientId=self.env.world.cid)
        top_z = float(aabb_max[2])
        tips = self.env.gripper._cup_tips_world()
        edge_errors = []
        gap_errors = []
        inside = 0
        for tip in tips:
            x_low = aabb_min[0] + FOOTPRINT_MARGIN
            x_high = aabb_max[0] - FOOTPRINT_MARGIN
            y_low = aabb_min[1] + FOOTPRINT_MARGIN
            y_high = aabb_max[1] - FOOTPRINT_MARGIN
            dx = max(x_low - float(tip[0]), 0.0, float(tip[0]) - x_high)
            dy = max(y_low - float(tip[1]), 0.0, float(tip[1]) - y_high)
            edge_error = float(np.hypot(dx, dy))
            edge_errors.append(edge_error)
            gap_errors.append(abs(float(tip[2]) - top_z))
            if edge_error <= 1.0e-9:
                inside += 1
        return (
            float(np.mean(edge_errors)) if edge_errors else 1.0,
            float(np.mean(gap_errors)) if gap_errors else 1.0,
            inside / max(len(tips), 1),
        )


def _tool_down_metrics(quat) -> tuple[float, float]:
    rot = np.array(p.getMatrixFromQuaternion(quat), dtype=float).reshape(3, 3)
    local_z_world = rot[:, 2]
    down_alignment = float(np.clip(np.dot(local_z_world, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
    tilt = float(np.arccos(down_alignment))
    return tilt, down_alignment


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))
