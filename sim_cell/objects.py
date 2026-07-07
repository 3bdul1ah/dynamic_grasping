"""Randomized primitive objects that ride the conveyor."""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pybullet as p

from .config import ConveyorConfig, DomainRandomizationConfig, LUGGAGE_SHAPE, SHAPES
from .world import BulletWorld

# Per-shape half-extent ranges [x (grasp), y (along belt), z (height)], m.
# For cylinders x is the radius and y is ignored.
_DIM_RANGES = {
    "box": ([0.020, 0.045], [0.020, 0.052], [0.016, 0.038]),
    "small_box": ([0.014, 0.030], [0.014, 0.036], [0.012, 0.028]),
    "flat_box": ([0.026, 0.056], [0.028, 0.075], [0.009, 0.020]),
    "long_box": ([0.017, 0.038], [0.070, 0.130], [0.012, 0.034]),
    "wide_box": ([0.038, 0.058], [0.025, 0.065], [0.014, 0.036]),
    "tall_box": ([0.018, 0.040], [0.018, 0.046], [0.034, 0.056]),
    "cylinder": ([0.018, 0.048], [0.018, 0.048], [0.018, 0.055]),
    # Belt-scale airport luggage: flat square-ish parcels whose top face
    # always hosts the full VGC10 four-cup pattern.
    LUGGAGE_SHAPE: ([0.045, 0.080], [0.050, 0.100], [0.020, 0.050]),
}

_MASS_RANGE = (0.05, 1.10)
# Luggage is denser than the small primitives.
_MASS_RANGES = {LUGGAGE_SHAPE: (0.50, 2.50)}
# Randomized luggage keeps a top face large enough for all four cups.
_LUGGAGE_MIN_HALF_XY = 0.040
_LUGGAGE_MAX_HALF_X = 0.100
_FRICTION_RANGE = (0.30, 1.35)
_YAW_RANGE = (-1.1, 1.1)
_LATERAL_RANGE = (-0.10, 0.10)
_MAX_GRASP_HALF_WIDTH = 0.058


@dataclass
class ObjectSpec:
    shape: str = "box"
    # Half extents [x, y, z]. For cylinders x = y = radius, z = half height.
    half_extents: List[float] = field(default_factory=lambda: [0.03, 0.03, 0.025])
    mass: float = 0.3
    friction: float = 0.8
    restitution: float = 0.02
    spinning_friction: float = 0.002
    rolling_friction: float = 0.0005
    yaw: float = 0.0
    lateral_offset: float = 0.0
    color: List[float] = field(default_factory=lambda: [0.85, 0.3, 0.1, 1.0])

    @property
    def grasp_width(self) -> float:
        return 2.0 * self.half_extents[0]

    @property
    def height(self) -> float:
        return 2.0 * self.half_extents[2]


def random_object_spec(rng: np.random.Generator,
                       shape: Optional[str] = None) -> ObjectSpec:
    """Sample a random primitive object: shape, size, mass, color, placement."""
    shape = shape or str(rng.choice(SHAPES))
    ranges = _DIM_RANGES[shape]
    half = [float(rng.uniform(*r)) for r in ranges]
    if shape == "cylinder":
        half[1] = half[0]

    hue = rng.uniform(0.0, 3.0)
    color = [
        float(np.clip(0.25 + abs(((hue + o) % 3.0) - 1.5), 0.15, 1.0))
        for o in (0.0, 1.0, 2.0)
    ] + [1.0]

    return ObjectSpec(
        shape=shape,
        half_extents=half,
        mass=float(rng.uniform(*_MASS_RANGES.get(shape, _MASS_RANGE))),
        friction=float(rng.uniform(*_FRICTION_RANGE)),
        restitution=float(rng.uniform(0.0, 0.04)),
        spinning_friction=float(rng.uniform(0.001, 0.004)),
        rolling_friction=float(rng.uniform(0.0002, 0.001)),
        yaw=0.0 if shape == "cylinder" else float(rng.uniform(*_YAW_RANGE)),
        lateral_offset=float(rng.uniform(*_LATERAL_RANGE)),
        color=color,
    )


def randomize_object_spec(spec: ObjectSpec, rng: np.random.Generator,
                          cfg: DomainRandomizationConfig) -> ObjectSpec:
    """Return a copy with wider belt-domain randomized geometry/contact values."""
    half = _randomized_half_extents(spec, rng, cfg)
    color = _randomized_color(spec.color, rng, cfg)
    return ObjectSpec(
        shape=spec.shape,
        half_extents=half,
        mass=float(spec.mass * rng.uniform(*cfg.mass_scale_range)),
        friction=float(rng.uniform(*cfg.object_friction_range)),
        restitution=float(rng.uniform(*cfg.object_restitution_range)),
        spinning_friction=float(rng.uniform(*cfg.object_spinning_friction_range)),
        rolling_friction=float(rng.uniform(*cfg.object_rolling_friction_range)),
        yaw=0.0 if spec.shape == "cylinder" else float(rng.uniform(*cfg.yaw_range)),
        lateral_offset=float(rng.uniform(*cfg.lateral_offset_range)),
        color=color,
    )


def belt_safe_lateral_offset(spec: ObjectSpec, conveyor_cfg: ConveyorConfig,
                             margin: float = 0.01) -> float:
    """Clamp the spec's lateral offset so the object stays fully on the belt
    (yaw-aware horizontal reach across the belt)."""
    reach = (
        spec.half_extents[0] * abs(np.cos(spec.yaw))
        + spec.half_extents[1] * abs(np.sin(spec.yaw))
    )
    max_offset = max(conveyor_cfg.width / 2 - reach - margin, 0.0)
    return float(np.clip(spec.lateral_offset, -max_offset, max_offset))


def spawn_object(world: BulletWorld, conveyor_cfg: ConveyorConfig,
                 spec: ObjectSpec,
                 position: Optional[Sequence[float]] = None) -> int:
    """Spawn an object at the upstream end of the belt by default."""
    if position is None:
        position = [
            conveyor_cfg.center_x + belt_safe_lateral_offset(spec, conveyor_cfg),
            conveyor_cfg.spawn_y,
            conveyor_cfg.surface_z + spec.half_extents[2] + 0.002,
        ]

    if spec.shape == "cylinder":
        col = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=spec.half_extents[0],
            height=2.0 * spec.half_extents[2],
            physicsClientId=world.cid,
        )
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=spec.half_extents[0],
            length=2.0 * spec.half_extents[2],
            rgbaColor=spec.color,
            physicsClientId=world.cid,
        )
    else:
        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=spec.half_extents,
            physicsClientId=world.cid,
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=spec.half_extents,
            rgbaColor=spec.color,
            physicsClientId=world.cid,
        )

    body = p.createMultiBody(
        baseMass=spec.mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=list(position),
        baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, spec.yaw]),
        physicsClientId=world.cid,
    )
    p.changeDynamics(
        body,
        -1,
        lateralFriction=spec.friction,
        restitution=spec.restitution,
        spinningFriction=spec.spinning_friction,
        rollingFriction=spec.rolling_friction,
        physicsClientId=world.cid,
    )
    return body


def _randomized_half_extents(spec: ObjectSpec, rng: np.random.Generator,
                             cfg: DomainRandomizationConfig) -> List[float]:
    xy_scale = float(rng.uniform(*cfg.size_scale_range))
    z_scale = float(rng.uniform(*cfg.height_scale_range))
    half = [
        spec.half_extents[0] * xy_scale,
        spec.half_extents[1] * xy_scale,
        spec.half_extents[2] * z_scale,
    ]
    if spec.shape == LUGGAGE_SHAPE:
        # Luggage is a suction-only shape: skip the finger-width clamp but
        # keep the top face big enough for the full four-cup pattern.
        half[0] = float(np.clip(half[0], _LUGGAGE_MIN_HALF_XY, _LUGGAGE_MAX_HALF_X))
        half[1] = float(np.clip(half[1], _LUGGAGE_MIN_HALF_XY, 0.140))
        half[2] = float(np.clip(half[2], 0.015, 0.065))
        return half
    half[0] = float(np.clip(half[0], 0.012, _MAX_GRASP_HALF_WIDTH))
    half[1] = float(np.clip(half[1], 0.012, 0.140))
    half[2] = float(np.clip(half[2], 0.008, 0.065))
    if spec.shape == "cylinder":
        radius = float(np.clip((half[0] + half[1]) * 0.5, 0.014, _MAX_GRASP_HALF_WIDTH))
        half[0] = radius
        half[1] = radius
    return half


def _randomized_color(color: Sequence[float], rng: np.random.Generator,
                      cfg: DomainRandomizationConfig) -> List[float]:
    brightness = float(rng.uniform(*cfg.color_brightness_range))
    jitter = rng.uniform(-0.12, 0.12, size=3)
    rgb = np.clip(np.asarray(color[:3], dtype=float) * brightness + jitter, 0.05, 1.0)
    return [float(v) for v in rgb] + [1.0]
