"""Kinematic conveyor belt.

PyBullet has no native conveyor surface, so the belt is a static frictionless
box and belt motion is applied kinematically: every physics step, each object
"captured" by the belt is accelerated toward the belt velocity at the rate
dry friction allows (a = mu * g, mass-independent, using the object's own
friction coefficient), so freshly spawned or dropped objects slide before
locking to belt speed exactly like on a real belt. Release an object (or let
SimEnv do it automatically on gripper contact) and normal contact dynamics
take over.
"""

from typing import Dict, Sequence

import pybullet as p

from .config import ConveyorConfig
from .world import BulletWorld

_FRAME_RGBA = (0.26, 0.28, 0.31, 1.0)
_BELT_RGBA = (0.07, 0.08, 0.09, 1.0)
_RAIL_RGBA = (0.58, 0.60, 0.62, 1.0)
_ROLLER_RGBA = (0.42, 0.44, 0.47, 1.0)
_LANE_RGBA = (0.63, 0.68, 0.70, 1.0)
_EDGE_RGBA = (0.10, 0.36, 0.46, 1.0)
_LEG_RGBA = (0.18, 0.20, 0.23, 1.0)


def _clamp(delta: float, limit: float) -> float:
    return max(-limit, min(limit, delta))


class Conveyor:
    def __init__(self, world: BulletWorld, cfg: ConveyorConfig):
        self.world = world
        self.cfg = cfg
        self.speed = cfg.speed
        # Support frame under the belt surface.
        frame_h = cfg.surface_z - 0.02
        self.frame_id = world.add_static_box(
            half_extents=[cfg.width / 2 + 0.02, cfg.length / 2, frame_h / 2],
            position=[cfg.center_x, 0.0, frame_h / 2],
            rgba=_FRAME_RGBA,
        )
        # Belt surface, a thin frictionless box whose top face is at surface_z
        # (friction would fight the enforced velocity in the contact solver).
        self.belt_id = world.add_static_box(
            half_extents=[cfg.width / 2, cfg.length / 2, 0.01],
            position=[cfg.center_x, 0.0, cfg.surface_z - 0.01],
            rgba=_BELT_RGBA,
            friction=0.0,
        )
        self.visual_ids = []
        self._add_visual_detail()
        self._captured: Dict[int, None] = {}
        self._released: Dict[int, float] = {}
        self._friction_cache: Dict[int, float] = {}

    def set_speed(self, speed: float):
        self.speed = float(speed)

    def capture(self, body_id: int):
        self._released.pop(body_id, None)
        self._captured[body_id] = None

    def release(self, body_id: int):
        if body_id in self._captured:
            del self._captured[body_id]
            self._released[body_id] = self.world.t

    def forget(self, body_id: int):
        self._captured.pop(body_id, None)
        self._released.pop(body_id, None)
        self._friction_cache.pop(body_id, None)

    def is_captured(self, body_id: int) -> bool:
        return body_id in self._captured

    def released_since(self, body_id: int) -> float:
        """Seconds since release, or -1 if the body was never released."""
        t0 = self._released.get(body_id)
        return -1.0 if t0 is None else self.world.t - t0

    def on_belt(self, body_id: int) -> bool:
        contacts = p.getContactPoints(
            bodyA=body_id, bodyB=self.belt_id, physicsClientId=self.world.cid
        )
        return len(contacts) > 0

    def past_end(self, position: Sequence[float]) -> bool:
        return position[1] > self.cfg.despawn_y

    def step(self):
        """Pull captured objects toward belt velocity at the friction limit.

        Dry friction can change an object's horizontal velocity by at most
        mu * g per second regardless of mass, so the per-step correction is
        clamped to mu * g * dt. At steady state this is identical to riding
        the belt; during spawn, drops, and failed grasps the object slips
        realistically instead of snapping to belt speed in one step.
        """
        g = abs(self.world.cfg.gravity)
        dt = self.world.dt
        for body_id in list(self._captured):
            if not self.on_belt(body_id):
                continue
            mu = self._object_friction(body_id)
            dv_max = mu * g * dt
            lin, ang = p.getBaseVelocity(body_id, physicsClientId=self.world.cid)
            vx = lin[0] + _clamp(0.0 - lin[0], dv_max)
            vy = lin[1] + _clamp(self.speed - lin[1], dv_max)
            p.resetBaseVelocity(
                body_id,
                linearVelocity=[vx, vy, lin[2]],
                angularVelocity=ang,
                physicsClientId=self.world.cid,
            )

    def _object_friction(self, body_id: int) -> float:
        mu = self._friction_cache.get(body_id)
        if mu is None:
            mu = max(float(p.getDynamicsInfo(
                body_id, -1, physicsClientId=self.world.cid
            )[1]), 0.05)
            self._friction_cache[body_id] = mu
        return mu

    def _add_visual_detail(self):
        """Add visual-only conveyor detail without changing contact physics."""
        cfg = self.cfg
        rail_z = cfg.surface_z + 0.022
        rail_half = [0.012, cfg.length / 2 + 0.035, 0.018]
        rail_offset = cfg.width / 2 + 0.026
        for sign in (-1.0, 1.0):
            self.visual_ids.append(
                self.world.add_static_box(
                    half_extents=rail_half,
                    position=[cfg.center_x + sign * rail_offset, 0.0, rail_z],
                    rgba=_RAIL_RGBA,
                    collision=False,
                )
            )

        edge_half = [0.004, cfg.length / 2 - 0.035, 0.002]
        edge_z = cfg.surface_z + 0.003
        edge_offset = cfg.width / 2 - 0.010
        for sign in (-1.0, 1.0):
            self.visual_ids.append(
                self.world.add_static_box(
                    half_extents=edge_half,
                    position=[cfg.center_x + sign * edge_offset, 0.0, edge_z],
                    rgba=_EDGE_RGBA,
                    collision=False,
                )
            )

        self.visual_ids.append(
            self.world.add_static_box(
                half_extents=[0.002, cfg.length / 2 - 0.055, 0.002],
                position=[cfg.center_x, 0.0, edge_z + 0.001],
                rgba=_LANE_RGBA,
                collision=False,
            )
        )

        roller_orientation = p.getQuaternionFromEuler([0.0, 1.57079632679, 0.0])
        for sign in (-1.0, 1.0):
            self.visual_ids.append(
                self.world.add_static_cylinder(
                    radius=0.028,
                    length=cfg.width + 0.10,
                    position=[
                        cfg.center_x,
                        sign * (cfg.length / 2 + 0.022),
                        cfg.surface_z - 0.016,
                    ],
                    orientation=roller_orientation,
                    rgba=_ROLLER_RGBA,
                    collision=False,
                )
            )

        leg_half = [0.014, 0.014, max(0.02, cfg.surface_z / 2 - 0.03)]
        leg_z = leg_half[2]
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                self.visual_ids.append(
                    self.world.add_static_box(
                        half_extents=leg_half,
                        position=[
                            cfg.center_x + x_sign * (cfg.width / 2 + 0.055),
                            y_sign * (cfg.length / 2 - 0.14),
                            leg_z,
                        ],
                        rgba=_LEG_RGBA,
                        collision=False,
                    )
                )
