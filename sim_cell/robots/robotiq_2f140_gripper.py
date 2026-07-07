"""Robotiq 2F-140 gripper interface for PyBullet.

PyBullet ignores URDF <mimic> tags, so the mimic linkage is emulated the way
the real parallelogram behaves: only finger_joint receives the width command,
and every step the five follower joints are servoed to the *measured*
finger_joint angle times their mimic multiplier. When the fingers stall on an
object the whole linkage stalls consistently and the pads stay parallel
(driving followers to the command target instead tilts the pads into a wedge
that squeezes objects out). The motor force limit provides the grip force.

The width <-> finger-joint-angle mapping is calibrated numerically at startup
by sweeping the joint and measuring the pad gap with forward kinematics, so
swapping in a corrected URDF later cannot silently break the mapping.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pybullet as p

from ..config import GripperConfig
from ..world import BulletWorld

# Mimic multipliers relative to finger_joint, from the URDF.
MIMIC_JOINTS: Dict[str, float] = {
    "finger_joint": 1.0,
    "right_outer_knuckle_joint": -1.0,
    "left_inner_knuckle_joint": -1.0,
    "right_inner_knuckle_joint": -1.0,
    "left_inner_finger_joint": 1.0,
    "right_inner_finger_joint": 1.0,
}

PAD_LINKS = ("left_inner_finger_pad", "right_inner_finger_pad")
# Collision pad thickness from the URDF box geometry.
_PAD_THICKNESS = 0.0075

# The URDF is an open tree, but the real hand is a four-bar parallelogram:
# the inner knuckle bar physically pins to the inner finger. These are the
# mutual pivot points (solved numerically from the URDF over the full
# stroke, rms residual < 1e-6 m), expressed in each link's URDF frame.
_LOOP_PIVOT_IN_KNUCKLE = (0.0, 0.09998, -0.00222)
_LOOP_PIVOT_IN_FINGER = (0.0, 0.00652, -0.0179)

FINGER_LINKS = (
    "left_outer_knuckle", "left_outer_finger", "left_inner_finger",
    "left_inner_finger_pad", "left_inner_knuckle",
    "right_outer_knuckle", "right_outer_finger", "right_inner_finger",
    "right_inner_finger_pad", "right_inner_knuckle",
)


class Robotiq2F140Gripper:
    def __init__(self, world: BulletWorld, body_id: int, cfg: GripperConfig,
                 joint_index: Dict[str, int], link_index: Dict[str, int]):
        self.world = world
        self.body_id = body_id
        self.cfg = cfg
        self.joints = {name: joint_index[name] for name in MIMIC_JOINTS}
        self.pad_links = tuple(link_index[n] for n in PAD_LINKS)
        self.finger_links = tuple(link_index[n] for n in FINGER_LINKS)
        self._finger_joint = self.joints["finger_joint"]
        theta_hi = p.getJointInfo(
            body_id, self._finger_joint, physicsClientId=world.cid
        )[9]

        for name in FINGER_LINKS:
            p.changeDynamics(
                body_id, link_index[name],
                lateralFriction=cfg.pad_friction,
                spinningFriction=0.05,
                rollingFriction=0.01,
                physicsClientId=world.cid,
            )

        self._theta_table, self._width_table = self._calibrate_width_map(theta_hi)
        self.max_width = float(self._width_table[0])
        self._close_parallelogram_loops(link_index)

    def _close_parallelogram_loops(self, link_index: Dict[str, int]):
        """Pin each inner knuckle bar to its inner finger, closing the
        four-bar loop the URDF tree cannot express. This is what physically
        keeps the pads parallel when the fingers stall on an object; without
        it the pads tilt into a wedge and grip force cannot build up."""
        for side in ("left", "right"):
            knuckle = link_index[f"{side}_inner_knuckle"]
            finger = link_index[f"{side}_inner_finger"]
            constraint = p.createConstraint(
                parentBodyUniqueId=self.body_id,
                parentLinkIndex=knuckle,
                childBodyUniqueId=self.body_id,
                childLinkIndex=finger,
                jointType=p.JOINT_POINT2POINT,
                jointAxis=[0.0, 0.0, 0.0],
                parentFramePosition=self._to_com_frame(knuckle, _LOOP_PIVOT_IN_KNUCKLE),
                childFramePosition=self._to_com_frame(finger, _LOOP_PIVOT_IN_FINGER),
                physicsClientId=self.world.cid,
            )
            p.changeConstraint(
                constraint, maxForce=2000.0, physicsClientId=self.world.cid,
            )

    def _to_com_frame(self, link: int, point_in_urdf_frame) -> list:
        """Constraint anchors are given relative to the link COM frame."""
        dyn = p.getDynamicsInfo(self.body_id, link, physicsClientId=self.world.cid)
        inertial_pos, inertial_orn = dyn[3], dyn[4]
        inv = p.invertTransform(inertial_pos, inertial_orn)
        point, _ = p.multiplyTransforms(
            inv[0], inv[1], list(point_in_urdf_frame), [0.0, 0.0, 0.0, 1.0],
        )
        return list(point)

    def _calibrate_width_map(self, theta_hi: float) -> Tuple[np.ndarray, np.ndarray]:
        """Sample pad gap vs finger angle with FK. Only valid before stepping."""
        saved = {
            j: p.getJointState(self.body_id, j, physicsClientId=self.world.cid)[0]
            for j in self.joints.values()
        }
        thetas = np.linspace(0.0, theta_hi, 20)
        widths = []
        for theta in thetas:
            self._reset_linkage(theta)
            widths.append(self._measured_gap())
        for j, q in saved.items():
            p.resetJointState(self.body_id, j, q, physicsClientId=self.world.cid)
        return thetas, np.array(widths)

    def _reset_linkage(self, theta: float):
        for name, mult in MIMIC_JOINTS.items():
            p.resetJointState(
                self.body_id, self.joints[name], mult * theta,
                physicsClientId=self.world.cid,
            )

    def _measured_gap(self) -> float:
        pads = []
        for link in self.pad_links:
            state = p.getLinkState(
                self.body_id, link, computeForwardKinematics=True,
                physicsClientId=self.world.cid,
            )
            pads.append(np.array(state[4]))
        return float(np.linalg.norm(pads[0] - pads[1])) - _PAD_THICKNESS

    # ------------------------------------------------------------------- api

    def width_to_angle(self, width: float) -> float:
        # width decreases as theta grows, so interpolate on reversed arrays.
        return float(np.interp(width, self._width_table[::-1], self._theta_table[::-1]))

    def angle_to_width(self, theta: float) -> float:
        return float(np.interp(theta, self._theta_table, self._width_table))

    def width(self) -> float:
        theta = p.getJointState(
            self.body_id, self._finger_joint, physicsClientId=self.world.cid
        )[0]
        return self.angle_to_width(theta)

    def set_width(self, width: float):
        theta = self.width_to_angle(np.clip(width, 0.0, self.max_width))
        p.setJointMotorControl2(
            self.body_id,
            self._finger_joint,
            p.POSITION_CONTROL,
            targetPosition=theta,
            force=self.cfg.max_force,
            maxVelocity=self.cfg.max_joint_velocity,
            physicsClientId=self.world.cid,
        )
        self.step()

    def step(self):
        """Slave the follower joints to the measured finger_joint angle.

        Call once per physics step. This reproduces the rigid parallelogram
        of the real hand: followers track wherever the drive joint actually
        is, so a stalled grasp keeps the pads parallel.
        """
        theta = p.getJointState(
            self.body_id, self._finger_joint, physicsClientId=self.world.cid
        )[0]
        for name, mult in MIMIC_JOINTS.items():
            if name == "finger_joint":
                continue
            p.setJointMotorControl2(
                self.body_id,
                self.joints[name],
                p.POSITION_CONTROL,
                targetPosition=mult * theta,
                force=self.cfg.max_force,
                maxVelocity=4.0 * self.cfg.max_joint_velocity,
                physicsClientId=self.world.cid,
            )

    def open(self):
        self.set_width(self.cfg.open_width)

    def close(self, width: float = 0.0):
        """Close toward a width (0 = fully closed). The object stalls the
        closed-loop linkage and the motor force limit sets the grip force,
        exactly like the real hand pressing at its force setting."""
        self.set_width(width)

    def reset_open(self):
        self._reset_linkage(self.width_to_angle(self.cfg.open_width))
        self.open()

    def pad_forces(self, body_id: int) -> Tuple[float, float]:
        """Total contact normal force between each pad and the given body."""
        forces = []
        for link in self.pad_links:
            contacts = p.getContactPoints(
                bodyA=self.body_id, bodyB=body_id, linkIndexA=link,
                physicsClientId=self.world.cid,
            )
            forces.append(sum(c[9] for c in contacts))
        return forces[0], forces[1]

    def holding(self, body_id: int) -> bool:
        left, right = self.pad_forces(body_id)
        thr = self.cfg.contact_force_threshold
        return left > thr and right > thr

    def touching(self, body_id: int) -> bool:
        """Any gripper/object contact, including one-sided pre-grasp contact."""
        for link in self.finger_links:
            contacts = p.getContactPoints(
                bodyA=self.body_id,
                bodyB=body_id,
                linkIndexA=link,
                physicsClientId=self.world.cid,
            )
            if contacts:
                return True
        return False
