"""Doosan M1013 arm interface for PyBullet.

Loads the combined arm + Robotiq URDF and exposes the arm side: joint state,
position control, forward kinematics of the TCP frame, damped-least-squares
IK, and smooth joint-space ramps for clean point-to-point motion.
"""

from typing import Optional, Sequence

import numpy as np
import pybullet as p

from ..config import RobotConfig
from ..world import BulletWorld


class JointRamp:
    """Smoothstep joint-space interpolation between two postures.

    Produces zero velocity at both ends, so motions start and stop cleanly.
    """

    def __init__(self, q0: Sequence[float], q1: Sequence[float],
                 t0: float, duration: float):
        self.q0 = np.asarray(q0, dtype=float)
        self.q1 = np.asarray(q1, dtype=float)
        self.t0 = t0
        self.duration = max(duration, 1e-3)

    def value(self, t: float) -> np.ndarray:
        s = np.clip((t - self.t0) / self.duration, 0.0, 1.0)
        s = 3 * s**2 - 2 * s**3
        return (1 - s) * self.q0 + s * self.q1

    def done(self, t: float) -> bool:
        return t >= self.t0 + self.duration


class DoosanM1013:
    def __init__(self, world: BulletWorld, cfg: RobotConfig, urdf_path: str):
        self.world = world
        self.cfg = cfg
        self.body_id = p.loadURDF(
            urdf_path,
            basePosition=cfg.base_position,
            useFixedBase=True,
            flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES,
            physicsClientId=world.cid,
        )

        self.joint_index = {}
        self.link_index = {}
        self._movable = []
        for j in range(p.getNumJoints(self.body_id, physicsClientId=world.cid)):
            info = p.getJointInfo(self.body_id, j, physicsClientId=world.cid)
            self.joint_index[info[1].decode()] = j
            self.link_index[info[12].decode()] = j
            if info[2] != p.JOINT_FIXED:
                self._movable.append(j)

        self.arm_joints = [self.joint_index[n] for n in cfg.arm_joint_names]
        self.wrist_link = self.link_index[cfg.wrist_link]
        self.tcp_link = self.link_index[cfg.tcp_link]
        self.home = np.asarray(cfg.home_joints, dtype=float)
        # Real M1013 joint speed limits come from the URDF velocity tags
        # (120/120/180/225/225/225 deg/s); accel limits from config.
        self.velocity_limits = np.array([
            p.getJointInfo(self.body_id, j, physicsClientId=world.cid)[11]
            for j in self.arm_joints
        ])
        self.lower_limits = np.array([
            p.getJointInfo(self.body_id, j, physicsClientId=world.cid)[8]
            for j in self.arm_joints
        ])
        self.upper_limits = np.array([
            p.getJointInfo(self.body_id, j, physicsClientId=world.cid)[9]
            for j in self.arm_joints
        ])
        self.accel_limits = np.asarray(cfg.arm_max_accels, dtype=float)

        # IK arrays cover every movable joint in index order; the arm joints
        # come first in this URDF.
        self._ik_lower, self._ik_upper, self._ik_ranges = [], [], []
        for j in self._movable:
            info = p.getJointInfo(self.body_id, j, physicsClientId=world.cid)
            self._ik_lower.append(info[8])
            self._ik_upper.append(info[9])
            self._ik_ranges.append(info[9] - info[8])

    # ------------------------------------------------------------------ state

    def joint_positions(self) -> np.ndarray:
        states = p.getJointStates(self.body_id, self.arm_joints, physicsClientId=self.world.cid)
        return np.array([s[0] for s in states])

    def joint_velocities(self) -> np.ndarray:
        states = p.getJointStates(self.body_id, self.arm_joints, physicsClientId=self.world.cid)
        return np.array([s[1] for s in states])

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lower_limits.copy(), self.upper_limits.copy()

    def tcp_pose(self):
        """Return (position, quaternion) of the TCP frame in world coordinates."""
        if self.cfg.configure_tool_frames:
            return self.pose_from_link(
                self.cfg.wrist_link,
                self.cfg.tcp_position_from_wrist,
                self.cfg.tcp_rpy_from_wrist,
            )
        state = p.getLinkState(
            self.body_id, self.tcp_link, computeForwardKinematics=True,
            physicsClientId=self.world.cid,
        )
        return np.array(state[4]), np.array(state[5])

    def link_pose(self, link_name: str):
        """Return (position, quaternion) for a named link frame in world."""
        state = p.getLinkState(
            self.body_id,
            self.link_index[link_name],
            computeForwardKinematics=True,
            physicsClientId=self.world.cid,
        )
        return np.array(state[4]), np.array(state[5])

    def pose_from_link(self, link_name: str, local_position: Sequence[float],
                       local_rpy: Sequence[float]):
        """Return a configured local frame pose attached to a named link."""
        parent_pos, parent_orn = self.link_pose(link_name)
        pos, orn = p.multiplyTransforms(
            parent_pos,
            parent_orn,
            list(local_position),
            p.getQuaternionFromEuler(list(local_rpy)),
        )
        return np.array(pos), np.array(orn)

    # ---------------------------------------------------------------- control

    def reset_joints(self, q: Sequence[float]):
        """Teleport the arm. Use for initial setup, not for motion."""
        for j, qi in zip(self.arm_joints, q):
            p.resetJointState(self.body_id, j, qi, targetVelocity=0.0,
                              physicsClientId=self.world.cid)
        self.command_joints(q)

    def command_joints(self, q: Sequence[float]):
        # Per-joint calls so each motor also enforces the URDF velocity limit;
        # a jumping IK target then saturates at real joint speed instead of
        # snapping the arm unrealistically fast.
        for j, qi, force, v_max in zip(
                self.arm_joints, q, self.cfg.arm_max_forces, self.velocity_limits):
            p.setJointMotorControl2(
                self.body_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(qi),
                force=float(force),
                maxVelocity=float(v_max),
                physicsClientId=self.world.cid,
            )

    def min_move_duration(self, q0: Sequence[float], q1: Sequence[float]) -> float:
        """Shortest smoothstep duration that respects every joint's velocity
        and acceleration limit (smoothstep peaks: v = 1.5*dq/T, a = 6*dq/T^2)."""
        dq = np.abs(np.asarray(q1, dtype=float) - np.asarray(q0, dtype=float))
        t_vel = float(np.max(1.5 * dq / self.velocity_limits))
        t_acc = float(np.max(np.sqrt(6.0 * dq / self.accel_limits)))
        return max(t_vel, t_acc, 1e-3)

    def ramp_to(self, q_target: Sequence[float],
                duration: Optional[float] = None) -> JointRamp:
        """Build a smooth ramp from the current posture to q_target.

        With no duration, the move takes exactly as long as the joint
        velocity/acceleration limits require. An explicit duration is
        stretched to that minimum if it would demand impossible speeds.
        """
        q0 = self.joint_positions()
        feasible = self.min_move_duration(q0, q_target)
        duration = feasible if duration is None else max(duration, feasible)
        return JointRamp(q0, q_target, self.world.t, duration)

    def ik(self, position: Sequence[float], orientation: Sequence[float],
           rest: Optional[Sequence[float]] = None) -> np.ndarray:
        """Arm joint solution for a TCP pose, biased toward `rest` (home)."""
        rest_arm = np.asarray(rest if rest is not None else self.home, dtype=float)
        rest_all = []
        states = p.getJointStates(self.body_id, self._movable, physicsClientId=self.world.cid)
        for k, j in enumerate(self._movable):
            if j in self.arm_joints:
                rest_all.append(float(rest_arm[self.arm_joints.index(j)]))
            else:
                rest_all.append(states[k][0])
        solution = p.calculateInverseKinematics(
            self.body_id,
            self.tcp_link,
            list(position),
            list(orientation),
            lowerLimits=self._ik_lower,
            upperLimits=self._ik_upper,
            jointRanges=self._ik_ranges,
            restPoses=rest_all,
            maxNumIterations=self.cfg.ik_max_iterations,
            residualThreshold=self.cfg.ik_residual_threshold,
            physicsClientId=self.world.cid,
        )
        return np.array(solution[: len(self.arm_joints)])
