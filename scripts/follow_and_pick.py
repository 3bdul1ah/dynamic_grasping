"""Common moving-object picker logic.

Gripper-specific scripts provide a PickerProfile with robot frames, yaw, and
grasp behavior. This module only handles state-following, motion timing, object
randomization, and the shared pick sequence.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pybullet as p

from sim_cell.config import (
    ALL_SHAPES, CameraConfig, DATA_DIR_NAMES, DATA_ROOT, LUGGAGE_SHAPE, RobotConfig,
)
from sim_cell.env import SimEnv
from sim_cell.objects import ObjectSpec
from sim_cell.recorder import EpisodeRecorder
from sim_cell.transforms import top_down_orientation, yaw_from_quat

GraspMode = Literal["finger", "suction"]

# Small prediction lookahead compensating servo and filter lag, seconds.
LOOKAHEAD = 0.08
# During the final suction descent the cups must land on the object CENTER;
# measured tracking lag there is ~0.1 s beyond LOOKAHEAD (state filter +
# servo), so the seal-phase target uses this larger horizon.
SUCTION_CENTER_LOOKAHEAD = 0.22
ACQUIRE_START_Y = -0.98
REACH_Y_MIN = -0.68
REACH_Y_MAX = 0.42
REACH_X_MARGIN = 0.05
REACH_Z_MAX = 0.95

APPROACH_TIMEOUT = 3.2
APPROACH_TCP_SPEED = 0.62
TRACK_TCP_SPEED = 0.50
DESCEND_Z_SPEED = 0.24
DESCEND_TIME = 0.65
CLOSE_TIMEOUT = 1.1
SUCTION_CLOSE_TIMEOUT = 1.8
# How far past the object top the cup lips may press while waiting to seal.
SUCTION_PRESS_DEPTH = 0.001
FINGER_SETTLE_TIME = 0.30
# Immediate post-grasp hop: clear the belt right away so the held object is
# not dragged along the surface before the main lift.
SETTLE_HOP_DZ = 0.03
SETTLE_HOP_Z_SPEED = 0.15
LIFT_DZ = 0.25
LIFT_TCP_SPEED = 0.28
ROUND_OBJECT_LIFT_TCP_SPEED = 0.20
EPISODE_START_HOME_TIME = 1.2
POST_PICK_HOME_TIME = 1.8
POST_PICK_HOME_HOLD_TIME = 1.0
CONTROL_HZ = 60.0
MAX_YAW_RATE = 1.8
MAX_TCP_ACCEL = 1.45
MAX_Z_ACCEL = 0.80
MAX_YAW_ACCEL = 4.0
POSITION_TOL = 0.012
YAW_TOL = 0.06
APPROACH_READY_TOL = 0.035
APPROACH_READY_YAW_TOL = 0.15
DESCEND_READY_TOL = 0.035
DESCEND_READY_YAW_TOL = 0.15
STATE_POS_TAU = 0.08
STATE_Z_TAU = 0.06
STATE_VEL_TAU = 0.18
STATE_YAW_TAU = 0.14


@dataclass(frozen=True)
class PickerProfile:
    name: str
    robot_cfg: RobotConfig
    grasp_mode: GraspMode
    tool_yaw_offset: float
    hover_offset: float
    camera_cfg: CameraConfig = field(default_factory=CameraConfig)
    finger_pad_clearance: float = 0.058
    finger_squeeze_margin: float = 0.012
    suction_approach_gap: float = 0.018
    suction_safe_hold_z: float = 0.78
    # Fraction of random episodes that spawn airport-luggage parcels instead
    # of a default-pool primitive (0 = never; suction profiles use ~0.5).
    luggage_share: float = 0.0

    @property
    def uses_suction(self) -> bool:
        return self.grasp_mode == "suction"


@dataclass
class TrackedState:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float
    top_z: float
    center_z: float
    height: float
    grasp_width: float


@dataclass
class MotionState:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float
    yaw_rate: float
    last_t: float


class StateSource:
    def __init__(self, env: SimEnv, box: int):
        self.env = env
        self.box = box
        self.last_state = None
        self.last_t = None

    def observe(self):
        raw = box_state(self.env, self.box)
        self.last_state = self._filtered(raw)
        return self.last_state

    def _filtered(self, raw: TrackedState) -> TrackedState:
        if self.last_state is None or self.last_t is None:
            self.last_t = self.env.world.t
            return raw

        dt = max(self.env.world.t - self.last_t, 1.0 / CONTROL_HZ)
        self.last_t = self.env.world.t
        prev = self.last_state
        pos_alpha = _lowpass_alpha(dt, STATE_POS_TAU)
        z_alpha = _lowpass_alpha(dt, STATE_Z_TAU)
        vel_alpha = _lowpass_alpha(dt, STATE_VEL_TAU)
        yaw_alpha = _lowpass_alpha(dt, STATE_YAW_TAU)
        position = prev.position + pos_alpha * (raw.position - prev.position)
        velocity = prev.velocity + vel_alpha * (raw.velocity - prev.velocity)
        return TrackedState(
            position=position,
            velocity=velocity,
            yaw=_wrap_angle(prev.yaw + yaw_alpha * _angle_delta(raw.yaw, prev.yaw)),
            top_z=float(prev.top_z + z_alpha * (raw.top_z - prev.top_z)),
            center_z=float(prev.center_z + z_alpha * (raw.center_z - prev.center_z)),
            height=float(prev.height + z_alpha * (raw.height - prev.height)),
            grasp_width=float(prev.grasp_width + pos_alpha * (raw.grasp_width - prev.grasp_width)),
        )


def box_state(env: SimEnv, box: int):
    pos, orn = p.getBasePositionAndOrientation(box, physicsClientId=env.world.cid)
    vel, _ = p.getBaseVelocity(box, physicsClientId=env.world.cid)
    aabb_min, aabb_max = p.getAABB(box, physicsClientId=env.world.cid)
    aabb_min = np.asarray(aabb_min, dtype=float)
    aabb_max = np.asarray(aabb_max, dtype=float)
    center = 0.5 * (aabb_min + aabb_max)
    spans = aabb_max - aabb_min
    # Track the AABB center instead of the body frame. This gives a better
    # pickup point for randomized object sizes and orientations.
    return TrackedState(
        position=center,
        velocity=np.array(vel),
        yaw=yaw_from_quat(orn),
        top_z=float(aabb_max[2]),
        center_z=float(center[2]),
        height=float(spans[2]),
        grasp_width=float(min(spans[0], spans[1])),
    )


def tool_yaw(profile: PickerProfile, object_yaw: float) -> float:
    return profile.tool_yaw_offset + object_yaw


def servo(env: SimEnv, profile: PickerProfile, position, yaw: float):
    orn = top_down_orientation(tool_yaw(profile, yaw))
    env.robot.command_joints(env.robot.ik(position, orn, rest=env.robot.joint_positions()))


def start_motion(env: SimEnv, profile: PickerProfile) -> MotionState:
    pos, orn = env.robot.tcp_pose()
    tool_yaw_now = yaw_from_quat(orn)
    return MotionState(
        position=np.asarray(pos, dtype=float),
        velocity=np.zeros(3, dtype=float),
        yaw=float(_wrap_angle(tool_yaw_now - profile.tool_yaw_offset)),
        yaw_rate=0.0,
        last_t=env.world.t,
    )


def step_motion(env: SimEnv, profile: PickerProfile, motion: MotionState,
                target_position, target_yaw: float,
                xy_speed: float, z_speed: float | None = None,
                yaw_rate: float = MAX_YAW_RATE) -> bool:
    dt = max(env.world.t - motion.last_t, 1.0 / CONTROL_HZ)
    motion.last_t = env.world.t
    target = np.asarray(target_position, dtype=float)
    delta = target - motion.position

    if z_speed is None:
        dist = float(np.linalg.norm(delta))
        desired_velocity = np.zeros(3, dtype=float)
        if dist > 1e-9:
            desired_speed = min(xy_speed, np.sqrt(2.0 * MAX_TCP_ACCEL * dist))
            desired_velocity = delta / dist * desired_speed
        motion.velocity = _accelerate_vector(
            motion.velocity, desired_velocity, MAX_TCP_ACCEL, dt,
        )
    else:
        xy_delta = delta[:2]
        xy_dist = float(np.linalg.norm(xy_delta))
        desired_velocity = np.zeros(3, dtype=float)
        if xy_dist > 1e-9:
            xy_desired_speed = min(xy_speed, np.sqrt(2.0 * MAX_TCP_ACCEL * xy_dist))
            desired_velocity[:2] = xy_delta / xy_dist * xy_desired_speed
        z_delta = float(delta[2])
        if abs(z_delta) > 1e-9:
            z_desired_speed = min(z_speed, np.sqrt(2.0 * MAX_Z_ACCEL * abs(z_delta)))
            desired_velocity[2] = np.sign(z_delta) * z_desired_speed
        motion.velocity[:2] = _accelerate_vector(
            motion.velocity[:2], desired_velocity[:2], MAX_TCP_ACCEL, dt,
        )
        motion.velocity[2] = _accelerate_scalar(
            motion.velocity[2], desired_velocity[2], MAX_Z_ACCEL, dt,
        )

    previous = motion.position.copy()
    motion.position = motion.position + motion.velocity * dt
    motion.position = _clamp_overshoot(previous, motion.position, target, motion.velocity)

    yaw_err = _angle_delta(target_yaw, motion.yaw)
    desired_yaw_rate = float(np.clip(
        np.sign(yaw_err) * min(yaw_rate, np.sqrt(2.0 * MAX_YAW_ACCEL * abs(yaw_err))),
        -yaw_rate,
        yaw_rate,
    ))
    motion.yaw_rate = _accelerate_scalar(
        motion.yaw_rate, desired_yaw_rate, MAX_YAW_ACCEL, dt,
    )
    yaw_step = motion.yaw_rate * dt
    if abs(yaw_step) > abs(yaw_err):
        motion.yaw = _wrap_angle(target_yaw)
        motion.yaw_rate = 0.0
    else:
        motion.yaw = _wrap_angle(motion.yaw + yaw_step)
    servo(env, profile, motion.position, motion.yaw)

    pos_done = float(np.linalg.norm(target - motion.position)) <= POSITION_TOL
    yaw_done = abs(_angle_delta(target_yaw, motion.yaw)) <= YAW_TOL
    return pos_done and yaw_done


def run_ticks(env: SimEnv, duration: float, tick):
    period = 1.0 / CONTROL_HZ
    t_end = env.world.t + duration
    next_tick = env.world.t
    while env.world.t < t_end and env.world.connected():
        if env.world.t >= next_tick:
            if tick(env.world.t):
                return True
            next_tick += period
        env.step()
    return False


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _angle_delta(target: float, current: float) -> float:
    return _wrap_angle(target - current)


def _lowpass_alpha(dt: float, tau: float) -> float:
    return 1.0 if tau <= 0.0 else float(1.0 - np.exp(-dt / tau))


def _accelerate_scalar(current: float, target: float,
                       max_accel: float, dt: float) -> float:
    step = max_accel * dt
    return float(current + np.clip(target - current, -step, step))


def _accelerate_vector(current: np.ndarray, target: np.ndarray,
                       max_accel: float, dt: float) -> np.ndarray:
    delta = np.asarray(target, dtype=float) - np.asarray(current, dtype=float)
    max_step = max_accel * dt
    norm = float(np.linalg.norm(delta))
    if norm <= max_step or norm <= 1e-12:
        return np.asarray(target, dtype=float)
    return np.asarray(current, dtype=float) + delta / norm * max_step


def _clamp_overshoot(previous: np.ndarray, current: np.ndarray,
                     target: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    corrected = current.copy()
    before = target - previous
    after = target - corrected
    for axis in range(3):
        if before[axis] == 0.0:
            continue
        if np.sign(before[axis]) != np.sign(after[axis]):
            corrected[axis] = target[axis]
            velocity[axis] = 0.0
    return corrected


def wait_for_reachable_state(env: SimEnv, profile: PickerProfile,
                             state_source: StateSource, spec: ObjectSpec,
                             timeout: float = 15.0):
    period = 1.0 / CONTROL_HZ
    t_end = env.world.t + timeout
    next_tick = env.world.t
    while env.world.t < t_end and env.world.connected():
        if env.world.t >= next_tick:
            state = state_source.observe()
            if state.position[1] >= ACQUIRE_START_Y:
                if object_in_reach(env, profile, spec, state):
                    return state
                if state.position[1] > REACH_Y_MAX:
                    return None
            next_tick += period
        env.step()
    return None


def object_in_reach(env: SimEnv, profile: PickerProfile,
                    spec: ObjectSpec, state: TrackedState) -> bool:
    _, hover_z, _ = grasp_targets(env, profile, spec, state)
    x_min = env.conveyor_cfg.center_x - env.conveyor_cfg.width * 0.5 - REACH_X_MARGIN
    x_max = env.conveyor_cfg.center_x + env.conveyor_cfg.width * 0.5 + REACH_X_MARGIN
    x, y = float(state.position[0]), float(state.position[1])
    return (
        x_min <= x <= x_max
        and REACH_Y_MIN <= y <= REACH_Y_MAX
        and hover_z <= REACH_Z_MAX
    )


def approach_reachable_object(env: SimEnv, profile: PickerProfile,
                              state_source: StateSource, spec: ObjectSpec):
    motion = start_motion(env, profile)
    ok = True

    def approach_tick(t):
        nonlocal ok
        state = state_source.observe()
        if state is None or state.position[1] > REACH_Y_MAX:
            ok = False
            return True
        pred = state.position + state.velocity * LOOKAHEAD
        _, hover_z, _ = grasp_targets(env, profile, spec, state)
        target = np.array([pred[0], pred[1], hover_z], dtype=float)
        done = step_motion(
            env, profile, motion, target, state.yaw,
            xy_speed=APPROACH_TCP_SPEED,
        )
        pos_err = float(np.linalg.norm(target - motion.position))
        yaw_err = abs(_angle_delta(state.yaw, motion.yaw))
        return done or (pos_err <= APPROACH_READY_TOL and yaw_err <= APPROACH_READY_YAW_TOL)

    reached = run_ticks(env, APPROACH_TIMEOUT, approach_tick)
    return motion if ok and reached else None


def follow_for_duration(env: SimEnv, profile: PickerProfile, state_source: StateSource,
                        spec: ObjectSpec, motion: MotionState,
                        duration: float) -> bool:
    ok = True

    def follow_tick(t):
        del t
        nonlocal ok
        state = state_source.observe()
        if state is None or state.position[1] > REACH_Y_MAX:
            ok = False
            return True
        pred = state.position + state.velocity * LOOKAHEAD
        _, hover_z, _ = grasp_targets(env, profile, spec, state)
        step_motion(
            env, profile, motion, [pred[0], pred[1], hover_z], state.yaw,
            xy_speed=TRACK_TCP_SPEED,
        )
        return False

    run_ticks(env, duration, follow_tick)
    return ok


def pick_one(env: SimEnv, profile: PickerProfile, box: int, spec: ObjectSpec,
             recorder=None) -> bool:
    state_source = StateSource(env, box)

    print("  waiting until object is reachable")
    _record_phase(recorder, "waiting_reach")
    state = wait_for_reachable_state(env, profile, state_source, spec)
    if state is None:
        print("  target never entered reachable pickup window")
        _record_phase(recorder, "failed_unreachable")
        env.move_home(1.2)
        return False
    grasp_z, hover_z, close_width = grasp_targets(env, profile, spec, state)
    speed = max(abs(float(state.velocity[1])), abs(float(env.conveyor.speed)), 0.03)

    print(
        f"  object reachable at x {state.position[0]:+.2f} m"
        f" y {state.position[1]:+.2f} m"
        f" speed {speed:.2f} m/s"
        f" close {close_width * 1000:.0f} mm"
    )
    _record_phase(recorder, "approach")
    motion = approach_reachable_object(env, profile, state_source, spec)
    if motion is None:
        print("  target left reachable window during approach")
        _record_phase(recorder, "failed_approach")
        env.open_gripper(wait=0.2)
        env.move_home(1.2)
        return False

    print("  following reachable object")
    _record_phase(recorder, "follow")
    if not follow_for_duration(env, profile, state_source, spec, motion, 0.2):
        print("  target was lost before descend")
        _record_phase(recorder, "failed_before_descend")
        env.open_gripper(wait=0.2)
        env.move_home(1.2)
        return False

    if profile.uses_suction:
        print("  descending with suction active")
        _record_phase(recorder, "descend_suction")
        env.gripper.close(close_width)
    else:
        print("  descending while following")
        _record_phase(recorder, "descend_finger")
    t0 = env.world.t
    def descend_tick(t):
        if profile.uses_suction and env.gripper.holding(box):
            return True
        s = min((t - t0) / DESCEND_TIME, 1.0)
        state = state_source.observe()
        if state is None:
            return False
        if state.position[1] > REACH_Y_MAX and not (profile.uses_suction and env.gripper.holding(box)):
            return False
        pred = state.position + state.velocity * LOOKAHEAD
        grasp_z, hover_z, _ = grasp_targets(env, profile, spec, state)
        z = hover_z + s * (grasp_z - hover_z)
        done = step_motion(
            env, profile, motion, [pred[0], pred[1], z], state.yaw,
            xy_speed=TRACK_TCP_SPEED,
            z_speed=DESCEND_Z_SPEED,
        )
        pos_err = float(np.linalg.norm(np.array([pred[0], pred[1], z]) - motion.position))
        yaw_err = abs(_angle_delta(state.yaw, motion.yaw))
        ready = pos_err <= DESCEND_READY_TOL and yaw_err <= DESCEND_READY_YAW_TOL
        return s >= 1.0 and (done or ready)
    if not run_ticks(env, DESCEND_TIME + 0.5, descend_tick):
        print("  target was lost during descend")
        _record_phase(recorder, "failed_descend")
        env.open_gripper(wait=0.2)
        env.move_home(1.2)
        return False

    if not (profile.uses_suction and env.gripper.holding(box)):
        print("  activating gripper")
        _record_phase(recorder, "close")
        close_tcp = motion.position.copy()
        close_hold_position = None
        close_hold_yaw = None
        close_hold_velocity = None
        close_hold_t = None
        if not profile.uses_suction:
            env.gripper.close(close_width)
        t0 = env.world.t
        def close_tick(t):
            nonlocal close_hold_position, close_hold_yaw
            nonlocal close_hold_velocity, close_hold_t
            if env.gripper.holding(box):
                return True
            state = state_source.observe()
            if state is None:
                return False
            if profile.uses_suction:
                pred = state.position + state.velocity * SUCTION_CENTER_LOOKAHEAD
                suction_target = np.array([pred[0], pred[1], close_tcp[2]], dtype=float)
                # Press until the cup lips just kiss the surface (1 mm past
                # the top); the per-cup seal check attaches within that band.
                tip_drop = getattr(env.gripper, "tip_offset", 0.0)
                suction_target[2] = min(
                    suction_target[2],
                    state.top_z + tip_drop - SUCTION_PRESS_DEPTH,
                )
                step_motion(
                    env, profile, motion, suction_target, state.yaw,
                    xy_speed=TRACK_TCP_SPEED,
                    z_speed=0.08,
                )
                return env.gripper.holding(box)
            if close_hold_position is None and env.gripper.touching(box):
                # Velocity-matched close: keep translating with the belt while
                # the fingers wrap, as a real dynamic-grasping controller does,
                # instead of freezing and letting the object drift into one pad.
                close_hold_position = motion.position.copy()
                close_hold_yaw = motion.yaw
                close_hold_velocity = np.array([
                    0.0, float(np.clip(state.velocity[1], 0.0, 0.35)), 0.0,
                ])
                close_hold_t = t
            if close_hold_position is not None:
                target = close_hold_position + close_hold_velocity * (t - close_hold_t)
                step_motion(
                    env, profile, motion, target, close_hold_yaw,
                    xy_speed=TRACK_TCP_SPEED,
                    z_speed=0.05,
                )
                return t - t0 > 0.2 and env.gripper.holding(box)
            pred = state.position + state.velocity * LOOKAHEAD
            grasp_z, _, _ = grasp_targets(env, profile, spec, state)
            step_motion(
                env, profile, motion, [pred[0], pred[1], grasp_z], state.yaw,
                xy_speed=TRACK_TCP_SPEED,
                z_speed=DESCEND_Z_SPEED,
            )
            return t - t0 > 0.2 and env.gripper.holding(box)
        close_timeout = SUCTION_CLOSE_TIMEOUT if profile.uses_suction else CLOSE_TIMEOUT
        if not run_ticks(env, close_timeout, close_tick):
            print("  gripper did not establish a stable hold")
            _record_phase(recorder, "failed_close")
            env.open_gripper(wait=0.2)
            env.move_home(1.2)
            return False
    lift_yaw = state_source.last_state.yaw if state_source.last_state is not None else 0.0
    settle_goal = motion.position.copy()
    # Hop up right away so the held object clears the belt instead of being
    # dragged across it while the grasp settles.
    settle_goal[2] += SETTLE_HOP_DZ
    settle_t0 = env.world.t
    # Keep drifting with the belt while the grasp settles so the fresh
    # contact is not sheared by an instant stop.
    settle_velocity = np.array([
        0.0, float(np.clip(env.conveyor.speed, 0.0, 0.35)), 0.0,
    ])
    def settle_tick(t):
        target = settle_goal + settle_velocity * (t - settle_t0)
        step_motion(
            env, profile, motion, target, lift_yaw,
            xy_speed=TRACK_TCP_SPEED,
            z_speed=SETTLE_HOP_Z_SPEED,
        )
        return False
    settle_time = 0.15 if profile.uses_suction else FINGER_SETTLE_TIME
    _record_phase(recorder, "settle")
    run_ticks(env, settle_time, settle_tick)

    print("  lifting")
    _record_phase(recorder, "lift")
    lift_speed = (
        ROUND_OBJECT_LIFT_TCP_SPEED
        if not profile.uses_suction and spec.shape == "cylinder"
        else LIFT_TCP_SPEED
    )
    lift_goal = np.array([
        motion.position[0],
        motion.position[1],
        motion.position[2] + LIFT_DZ,
    ])
    def lift_tick(t):
        return step_motion(
            env, profile, motion, lift_goal, lift_yaw,
            xy_speed=lift_speed,
            z_speed=lift_speed,
        )
    run_ticks(env, LIFT_DZ / lift_speed + 0.8, lift_tick)
    env.run(0.3)

    state = box_state(env, box)
    lifted = state.position[2] > env.conveyor_cfg.surface_z + 0.10
    success = lifted and env.gripper.holding(box)

    if success:
        env.gripper.close(close_width)
        print(f"  returning home with object for {POST_PICK_HOME_HOLD_TIME:.0f} s")
        _record_phase(recorder, "return_home")
        env.move_home(POST_PICK_HOME_TIME)
        env.gripper.close(close_width)
        env.run(POST_PICK_HOME_HOLD_TIME)
        success = env.gripper.holding(box)
        if not success:
            print("  object was lost before home")
            _record_phase(recorder, "failed_return_home")
        else:
            _record_phase(recorder, "home_holding")
    else:
        _record_phase(recorder, "failed_lift")
        env.open_gripper(wait=0.2)
        env.move_home(1.2)
    return success


def grasp_targets(env: SimEnv, profile: PickerProfile, spec: ObjectSpec,
                  state: TrackedState | None = None):
    top_z = state.top_z if state is not None else env.conveyor_cfg.surface_z + spec.height
    center_z = (
        state.center_z
        if state is not None
        else env.conveyor_cfg.surface_z + spec.half_extents[2]
    )
    if profile.uses_suction:
        # TCP targets are for the suction frame; the cup lips hang below it
        # (gripper-calibrated), so add that drop to keep the lips — not the
        # frame — the configured gap above the object surface.
        tip_drop = getattr(env.gripper, "tip_offset", 0.0)
        grasp_z = top_z + tip_drop + profile.suction_approach_gap
        return grasp_z, grasp_z + profile.hover_offset, 0.0

    grasp_z = max(
        center_z,
        env.conveyor_cfg.surface_z + profile.finger_pad_clearance,
    )
    close_width = max(spec.grasp_width - profile.finger_squeeze_margin, 0.0)
    return grasp_z, grasp_z + profile.hover_offset, close_width


def reset_episode_start(env: SimEnv):
    """Start each episode from the same observable state."""
    env.open_gripper(wait=0.15)
    env.move_home(EPISODE_START_HOME_TIME)
    env.open_gripper(wait=0.15)


def _record_phase(recorder, phase: str):
    if recorder is not None:
        recorder.set_phase(phase)


def run_picker(profile: PickerProfile, argv: list[str] | None = None, recorder=None):
    parser = argparse.ArgumentParser(description=f"Run {profile.name} picking.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("-n", "--picks", type=int, default=0,
                        help="stop after this many attempts (0 = run forever)")
    parser.add_argument("--speed", type=float, default=None, help="belt speed, m/s")
    parser.add_argument("--seed", type=int, default=0, help="randomization seed")
    parser.add_argument("--shape", default=None, choices=ALL_SHAPES,
                        help="restrict to one shape family (default: all)")
    parser.add_argument("--no-domain-randomization", action="store_true",
                        help="disable randomized speed, spawn position, yaw, mass, and contact parameters")
    parser.add_argument("--no-record", action="store_true",
                        help="do not save episode training data")
    parser.add_argument("--data-dir", default=None,
                        help="episode data folder (default: data/data_2f140 or data/data_vgc10)")
    args = parser.parse_args(argv)

    if recorder is None and not args.no_record:
        data_dir = args.data_dir or (
            DATA_ROOT / DATA_DIR_NAMES.get(profile.name, f"data_{profile.name}")
        )
        recorder = EpisodeRecorder(data_dir)

    env = SimEnv(
        gui=not args.headless,
        seed=args.seed,
        robot_cfg=profile.robot_cfg,
        camera_cfg=profile.camera_cfg,
    )
    if recorder is not None:
        recorder.attach(env)
    if args.speed is not None:
        env.conveyor.set_speed(args.speed)

    attempt, successes = 0, 0
    attempt_speeds = []
    try:
        while env.world.connected():
            attempt += 1
            print(f"episode {attempt}: reset home/open")
            reset_episode_start(env)
            randomize = not args.no_domain_randomization
            if randomize and args.speed is None:
                env.randomize_conveyor_speed()
            attempt_speeds.append(env.conveyor.speed)
            shape = args.shape
            if shape is None and profile.luggage_share > 0.0:
                if env.rng.random() < profile.luggage_share:
                    shape = LUGGAGE_SHAPE
            box, spec = env.spawn_object(
                shape=shape,
                domain_randomization=randomize,
            )
            spawn_pos, _ = env.box_pose(box)
            if recorder is not None:
                recorder.start_episode(
                    env=env,
                    profile=profile,
                    episode_index=attempt,
                    body_id=box,
                    spec=spec,
                    spawn_position=spawn_pos,
                    seed=args.seed,
                    domain_randomization=randomize,
                )
            print(f"pick {attempt}: {spec.shape}"
                  f"  grasp width {spec.grasp_width * 1000:.0f} mm"
                  f"  height {spec.height * 1000:.0f} mm"
                  f"  mass {spec.mass:.2f} kg"
                  f"  offset {spec.lateral_offset * 1000:+.0f} mm"
                  f"  spawn y {spawn_pos[1]:+.2f} m"
                  f"  belt speed {env.conveyor.speed:.2f} m/s")
            success = pick_one(env, profile, box, spec, recorder=recorder)
            successes += int(success)
            print(f"pick {attempt}: {'SUCCESS' if success else 'FAILED'}"
                  f"  ({successes}/{attempt})")
            if recorder is not None:
                recorder.finish_episode(env=env, success=success)
            last_requested_episode = bool(args.picks and attempt >= args.picks)
            if last_requested_episode:
                if not success:
                    env.remove_box(box)
                break
            env.remove_box(box)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    if attempt:
        print(f"\ntotal: {successes}/{attempt} successful picks")
        print(f"belt speeds this run: {min(attempt_speeds):.2f}-{max(attempt_speeds):.2f} m/s")
