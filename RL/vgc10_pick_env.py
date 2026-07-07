"""Task-space RL environment for VGC10 suction picking in PyBullet.

The environment reuses the repository's Doosan/VGC10 simulation. It deliberately
keeps the action space small: the policy chooses TCP deltas, yaw deltas, and
when to turn suction on. PyBullet still decides whether the suction cups seal
and whether the object stays attached while lifting.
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
    action_xy_step: float = 0.018
    action_z_step: float = 0.012
    action_yaw_step: float = 0.08
    suction_threshold: float = 0.0
    reset_y_range: tuple[float, float] = (-0.72, -0.26)
    success_lift_height: float = 0.12
    settle_seconds: float = 0.18
    min_tcp_z_margin: float = 0.035
    max_tcp_z: float = REACH_Z_MAX
    reset_hover_gap: float = 0.085
    reset_xy_noise: float = 0.035
    reset_z_noise: float = 0.018
    allowed_shapes: tuple[str, ...] = field(default_factory=lambda: ALL_SHAPES)

    def to_jsonable(self) -> dict:
        data = asdict(self)
        data["allowed_shapes"] = list(self.allowed_shapes)
        data["reset_y_range"] = list(self.reset_y_range)
        return data


class VGC10PickEnv:
    """Minimal Gym-like environment without requiring gymnasium.

    Observation: normalized robot/object state.
    Action: five floats in [-1, 1]:
      0. TCP x delta
      1. TCP y delta
      2. TCP z delta
      3. tool yaw delta
      4. suction gate; positive turns suction on for the rest of the episode
    """

    action_dim = 5
    observation_dim = 23

    def __init__(self, config: VGC10PickEnvConfig | None = None):
        self.config = config or VGC10PickEnvConfig()
        if self.config.shape not in (None, "random") and self.config.shape not in self.config.allowed_shapes:
            raise ValueError(f"unknown shape {self.config.shape!r}; expected one of {self.config.allowed_shapes}")

        self.env = SimEnv(
            gui=True,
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
        self.control_steps = max(
            1,
            int(round(1.0 / (self.config.control_hz * self.env.sim_cfg.timestep))),
        )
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

        if (not self.suction_active) and action[4] > self.config.suction_threshold:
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
        if truncated:
            info["timeout"] = True
        self.last_info = info
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self):
        self.env.close()

    def expert_action(self) -> np.ndarray:
        """VGC10 scripted picker logic converted into one RL action.

        This mirrors the suction path in scripts/follow_and_pick.py:
        approach hover with LOOKAHEAD, activate suction before descent, center
        cups with SUCTION_CENTER_LOOKAHEAD while pressing to the calibrated cup
        lip depth, then lift after PyBullet reports a hold.
        """
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, _ = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        grasp_z, hover_z, _ = grasp_targets(self.env, self.profile, self.spec, state)

        if self.env.gripper.holding(self.box):
            self._expert_phase = "lift"
            belt_drift = min(max(float(self.env.conveyor.speed), 0.0), 0.35) / self.config.control_hz
            target = np.array([
                tcp_pos[0],
                tcp_pos[1] + belt_drift,
                min(tcp_pos[2] + LIFT_DZ, self.profile.suction_safe_hold_z),
            ], dtype=float)
            return self._action_toward(target, state.yaw, suction=1.0)

        if self._expert_phase == "approach":
            pred = state.position + state.velocity * LOOKAHEAD
            target = np.array([pred[0], pred[1], hover_z], dtype=float)
            pos_err = float(np.linalg.norm(target - tcp_pos))
            if pos_err <= APPROACH_READY_TOL:
                self._expert_phase = "descend"
            return self._action_toward(target, state.yaw, suction=-1.0)

        if self._expert_phase == "descend":
            pred = state.position + state.velocity * LOOKAHEAD
            target = np.array([pred[0], pred[1], grasp_z], dtype=float)
            xy_err = float(np.linalg.norm(target[:2] - tcp_pos[:2]))
            z_err = abs(float(target[2] - tcp_pos[2]))
            if xy_err <= DESCEND_READY_TOL and z_err <= 0.018:
                self._expert_phase = "seal"
            return self._action_toward(target, state.yaw, suction=1.0)

        if self._expert_phase == "seal":
            pred = state.position + state.velocity * SUCTION_CENTER_LOOKAHEAD
            tip_drop = float(getattr(self.env.gripper, "tip_offset", 0.0))
            target_z = min(tcp_pos[2], state.top_z + tip_drop - SUCTION_PRESS_DEPTH)
            target = np.array([pred[0], pred[1], target_z], dtype=float)
            return self._action_toward(target, state.yaw, suction=1.0)

        target = np.array([
            tcp_pos[0],
            tcp_pos[1],
            min(tcp_pos[2] + SETTLE_HOP_DZ, self.profile.suction_safe_hold_z),
        ], dtype=float)
        return self._action_toward(target, state.yaw, suction=1.0)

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
        tcp_pos, tcp_orn = self.env.robot.tcp_pose()
        target = np.asarray(tcp_pos, dtype=float).copy()
        target[0] += float(action[0]) * self.config.action_xy_step
        target[1] += float(action[1]) * self.config.action_xy_step
        target[2] += float(action[2]) * self.config.action_z_step
        self.command_yaw = _wrap_angle(self.command_yaw + float(action[3]) * self.config.action_yaw_step)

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
        joints = self.env.robot.ik(target, orientation, rest=self.env.robot.joint_positions())
        self.env.robot.command_joints(joints)

    def _action_toward(self, target: np.ndarray, yaw: float, suction: float) -> np.ndarray:
        tcp_pos, _ = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        delta = np.asarray(target, dtype=float) - tcp_pos
        action = np.zeros(self.action_dim, dtype=np.float32)
        action[0] = np.clip(delta[0] / self.config.action_xy_step, -1.0, 1.0)
        action[1] = np.clip(delta[1] / self.config.action_xy_step, -1.0, 1.0)
        action[2] = np.clip(delta[2] / self.config.action_z_step, -1.0, 1.0)
        action[3] = np.clip(_wrap_angle(yaw - self.command_yaw) / self.config.action_yaw_step, -1.0, 1.0)
        action[4] = np.clip(suction, -1.0, 1.0)
        return action

    def _observe(self) -> np.ndarray:
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, tcp_orn = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        tip_z = tcp_pos[2] - float(getattr(self.env.gripper, "tip_offset", 0.0))
        yaw_err = _wrap_angle(state.yaw - self.command_yaw)
        tool_yaw_now = _wrap_angle(yaw_from_quat(tcp_orn) - self.profile.tool_yaw_offset)

        obs = np.array(
            [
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
                np.sin(state.yaw),
                np.cos(state.yaw),
                np.sin(yaw_err),
                np.cos(yaw_err),
                np.sin(tool_yaw_now),
                np.cos(tool_yaw_now),
                float(self.env.conveyor.speed) / 0.35,
                float(self.suction_active),
                float(self.env.gripper.holding(self.box)),
                self.steps / max(1, self.config.max_episode_steps),
                state.height / 0.16,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -5.0, 5.0)

    def _reward_and_status(self, action: np.ndarray) -> tuple[float, bool, dict]:
        assert self.box is not None
        state = box_state(self.env, self.box)
        tcp_pos, _ = self.env.robot.tcp_pose()
        tcp_pos = np.asarray(tcp_pos, dtype=float)
        tip_z = tcp_pos[2] - float(getattr(self.env.gripper, "tip_offset", 0.0))
        xy_error = float(np.linalg.norm(state.position[:2] - tcp_pos[:2]))
        z_error = abs(float(state.top_z - tip_z))
        yaw_error = abs(_wrap_angle(state.yaw - self.command_yaw))
        cup_edge_error, cup_gap_error, cup_inside_ratio = self._suction_alignment()
        holding = bool(self.env.gripper.holding(self.box))
        lifted = holding and state.position[2] > self.env.conveyor_cfg.surface_z + self.config.success_lift_height
        out_of_window = state.position[1] > REACH_Y_MAX + 0.25 or state.position[1] < ACQUIRE_START_Y - 0.25

        reward = -0.01
        reward -= 0.80 * min(xy_error, 0.45)
        reward -= 0.55 * min(z_error, 0.28)
        reward -= 0.06 * min(yaw_error, np.pi)
        reward -= 0.015 * float(np.linalg.norm(action[:4]))
        reward += 0.55 * float(np.exp(-xy_error / 0.055))
        reward += 0.50 * float(np.exp(-cup_edge_error / 0.018))
        reward += 0.35 * float(np.exp(-cup_gap_error / 0.018))
        reward += 0.45 * cup_inside_ratio

        close_xy = xy_error < 0.035
        close_z = z_error < 0.014
        suction_ready = cup_inside_ratio >= 0.75 and cup_edge_error < 0.008 and cup_gap_error <= SEAL_GAP * 2.5
        if close_xy:
            reward += 0.18
        if close_z:
            reward += 0.16
        if suction_ready and not self.suction_active:
            reward += 0.30 * max(float(action[4]), 0.0)
        if self.suction_active and not holding:
            reward += 0.45 if suction_ready else -0.35
        if close_xy and close_z and self.suction_active:
            reward += 0.60
        if holding:
            reward += 4.0
            start_center_z = self.env.conveyor_cfg.surface_z + 0.5 * state.height
            lift_progress = min(max(float(state.position[2]) - start_center_z, 0.0), 0.18)
            reward += 5.0 * lift_progress
            reward += 0.25 * max(float(action[2]), 0.0)
        if lifted:
            reward += 24.0
        if out_of_window and not holding:
            reward -= 5.0

        terminated = bool(lifted or (out_of_window and not holding))
        info = {
            "success": bool(lifted),
            "holding": holding,
            "xy_error": xy_error,
            "z_error": z_error,
            "yaw_error": yaw_error,
            "cup_edge_error": cup_edge_error,
            "cup_gap_error": cup_gap_error,
            "cup_inside_ratio": cup_inside_ratio,
            "object_y": float(state.position[1]),
            "object_z": float(state.position[2]),
            "suction_active": bool(self.suction_active),
        }
        return reward, terminated, info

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


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))
