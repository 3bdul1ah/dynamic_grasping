"""OnRobot VGC10 end-effector interface for PyBullet.

The visual/collision geometry comes from the VGC10 URDF. Suction is modeled
per cup: a cup seals only when its lip is essentially on the object surface
(within a few millimetres, footprint over the object), like a real vacuum
cup. On seal the object is pulled flush against the cup plane with a slight
lip compression, and held by a fixed constraint whose force budget scales
with the number of sealed cups, so partial seals hold less payload.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as p

from ..config import GripperConfig
from ..world import BulletWorld

SUCTION_LINKS = ("suction1", "suction2", "suction3", "suction4")
# Cup lip centers in the suction frame (from the URDF cup joints).
CUP_OFFSETS_XY = ((0.0175, 0.0175), (0.0175, -0.0175), (-0.0175, 0.0175), (-0.0175, -0.0175))
# A cup seals when its lip is within this band of the object top surface:
# up to 4 mm shy of contact (bellows reach) or 4 mm compressed into it.
SEAL_GAP = 0.004
# The cup footprint must be on the object: cup center inside the object
# AABB shrunk by this margin.
FOOTPRINT_MARGIN = 0.003
# After sealing, the object top sits this far past the lip plane (the
# bellows compress), so cups visibly sit ON the object, not above it.
SEAL_COMPRESSION = 0.002
# Vacuum budget per sealed cup. Four sealed cups ~= 180 N, in line with the
# VGC10's rated payload; one sealed cup holds proportionally less.
FORCE_PER_CUP = 45.0
# If the object's top face is at least this wide (half extent) in both
# horizontal axes, it can host the full four-cup pattern (cup centers at
# +/-17.5 mm plus cup radius and seal margin) — then attaching waits for a
# centered, all-cups seal instead of grabbing off-center with fewer cups.
FULL_PATTERN_MIN_HALF = 0.038


class VGC10Gripper:
    kind = "vgc10_gripper"

    def __init__(self, world: BulletWorld, body_id: int, cfg: GripperConfig,
                 link_index: Dict[str, int]):
        self.world = world
        self.body_id = body_id
        self.cfg = cfg
        self.suction_links = tuple(link_index[n] for n in SUCTION_LINKS if n in link_index)
        self.suction_link = link_index.get("suction")
        self._active = False
        self._constraint: Optional[int] = None
        self._held_body: Optional[int] = None
        self._sealed_cups = 0
        self._disabled_collision_pairs = []

        for link in self.suction_links:
            p.changeDynamics(
                body_id,
                link,
                lateralFriction=max(cfg.pad_friction, 1.5),
                spinningFriction=0.05,
                rollingFriction=0.01,
                physicsClientId=world.cid,
            )

        # Where the cup lips end along the suction frame's +z (toward the
        # object), calibrated from the cup collision geometry so a swapped
        # mesh cannot silently break the seal distances.
        self.tip_offset = self._calibrate_tip_offset()

    def _calibrate_tip_offset(self) -> float:
        if not self.suction_links or self.suction_link is None:
            return 0.0
        state = p.getLinkState(
            self.body_id, self.suction_link, computeForwardKinematics=True,
            physicsClientId=self.world.cid,
        )
        inv = p.invertTransform(state[4], state[5])
        tip = 0.0
        for link in self.suction_links:
            aabb_min, aabb_max = p.getAABB(self.body_id, link, physicsClientId=self.world.cid)
            for x in (aabb_min[0], aabb_max[0]):
                for y in (aabb_min[1], aabb_max[1]):
                    for z in (aabb_min[2], aabb_max[2]):
                        local, _ = p.multiplyTransforms(
                            inv[0], inv[1], [x, y, z], [0.0, 0.0, 0.0, 1.0],
                        )
                        tip = max(tip, local[2])
        return tip

    # ------------------------------------------------------------------- api

    def reset_open(self):
        self.open()

    def open(self):
        self._active = False
        self._release_constraint()

    def close(self, width: float = 0.0):
        del width
        self._active = True

    def holding(self, body_id: int) -> bool:
        return self._constraint is not None and self._held_body == body_id

    def touching(self, body_id: int) -> bool:
        for link in self.suction_links:
            contacts = p.getContactPoints(
                bodyA=self.body_id,
                bodyB=body_id,
                linkIndexA=link,
                physicsClientId=self.world.cid,
            )
            if contacts:
                return True
        return False

    def update(self, body_id: int):
        if not self._active or self._constraint is not None:
            return
        sealed, pull_dz = self._sealed_cup_state(body_id)
        if sealed < self._required_cups(body_id):
            return
        self._attach(body_id, sealed, pull_dz)

    def _required_cups(self, body_id: int) -> int:
        """All four cups must seal on objects that can host the full pattern
        (e.g. luggage); small tops may attach with a partial seal."""
        aabb_min, aabb_max = p.getAABB(body_id, physicsClientId=self.world.cid)
        half_x = (aabb_max[0] - aabb_min[0]) / 2.0
        half_y = (aabb_max[1] - aabb_min[1]) / 2.0
        return 4 if min(half_x, half_y) >= FULL_PATTERN_MIN_HALF else 1

    # -------------------------------------------------------------- sealing

    def _cup_tips_world(self) -> List[np.ndarray]:
        """World positions of the four cup lip centers."""
        state = p.getLinkState(
            self.body_id, self.suction_link, computeForwardKinematics=True,
            physicsClientId=self.world.cid,
        )
        tips = []
        for ox, oy in CUP_OFFSETS_XY:
            pos, _ = p.multiplyTransforms(
                state[4], state[5], [ox, oy, self.tip_offset], [0.0, 0.0, 0.0, 1.0],
            )
            tips.append(np.asarray(pos))
        return tips

    def _sealed_cup_state(self, body_id: int) -> Tuple[int, float]:
        """Count cups sealed on the object top and the flush pull distance.

        A cup seals when its lip is within SEAL_GAP of the top surface and
        its footprint lies on the object. Returns (count, dz) where dz is
        the world-z shift that seats the object top SEAL_COMPRESSION past
        the lip plane.
        """
        aabb_min, aabb_max = p.getAABB(body_id, physicsClientId=self.world.cid)
        top_z = float(aabb_max[2])
        sealed = 0
        lip_z = None
        for tip in self._cup_tips_world():
            gap = float(tip[2]) - top_z
            if abs(gap) > SEAL_GAP:
                continue
            inside_x = aabb_min[0] + FOOTPRINT_MARGIN <= tip[0] <= aabb_max[0] - FOOTPRINT_MARGIN
            inside_y = aabb_min[1] + FOOTPRINT_MARGIN <= tip[1] <= aabb_max[1] - FOOTPRINT_MARGIN
            if not (inside_x and inside_y):
                continue
            sealed += 1
            lip_z = float(tip[2]) if lip_z is None else min(lip_z, float(tip[2]))
        if sealed == 0:
            return 0, 0.0
        pull_dz = (lip_z + SEAL_COMPRESSION) - top_z
        return sealed, pull_dz

    # ------------------------------------------------------------- constraint

    def _attach(self, body_id: int, sealed_cups: int, pull_dz: float):
        parent_state = p.getLinkState(
            self.body_id,
            self.suction_link,
            computeForwardKinematics=True,
            physicsClientId=self.world.cid,
        )
        child_pos, child_orn = p.getBasePositionAndOrientation(
            body_id,
            physicsClientId=self.world.cid,
        )
        p.resetBaseVelocity(
            body_id,
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.world.cid,
        )
        self._set_held_collision(body_id, enabled=False)
        # Anchor the object flush against the cup plane: the vacuum seats the
        # part on the lips instead of freezing the approach gap into the hold.
        seated_pos = [child_pos[0], child_pos[1], child_pos[2] + pull_dz]
        inv_parent = p.invertTransform(parent_state[4], parent_state[5])
        parent_frame_pos, parent_frame_orn = p.multiplyTransforms(
            inv_parent[0],
            inv_parent[1],
            seated_pos,
            child_orn,
        )
        self._constraint = p.createConstraint(
            parentBodyUniqueId=self.body_id,
            parentLinkIndex=self.suction_link,
            childBodyUniqueId=body_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0.0, 0.0, 0.0],
            parentFramePosition=parent_frame_pos,
            childFramePosition=[0.0, 0.0, 0.0],
            parentFrameOrientation=parent_frame_orn,
            childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.world.cid,
        )
        self._sealed_cups = sealed_cups
        p.changeConstraint(
            self._constraint,
            maxForce=FORCE_PER_CUP * sealed_cups,
            physicsClientId=self.world.cid,
        )
        self._held_body = body_id

    def _release_constraint(self):
        if self._held_body is not None:
            self._set_held_collision(self._held_body, enabled=True)
        if self._constraint is not None:
            p.removeConstraint(self._constraint, physicsClientId=self.world.cid)
        self._constraint = None
        self._held_body = None
        self._sealed_cups = 0

    def _set_held_collision(self, body_id: int, enabled: bool):
        if enabled:
            pairs = list(self._disabled_collision_pairs)
        else:
            pairs = [(-1, -1)]
            pairs.extend((link, -1) for link in range(p.getNumJoints(
                self.body_id, physicsClientId=self.world.cid
            )))

        for robot_link, object_link in pairs:
            p.setCollisionFilterPair(
                self.body_id,
                body_id,
                robot_link,
                object_link,
                enableCollision=1 if enabled else 0,
                physicsClientId=self.world.cid,
            )

        self._disabled_collision_pairs = [] if enabled else pairs
