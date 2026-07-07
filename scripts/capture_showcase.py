"""Render the README showcase images into docs/ (headless, no GUI needed).

Usage:
    python scripts/capture_showcase.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pybullet as p
from PIL import Image

from sim_cell.env import SimEnv
from sim_cell.objects import ObjectSpec

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
# Rendered at 2x and downscaled for anti-aliasing.
WIDTH, HEIGHT = 1280, 800
SUPERSAMPLE = 2
LIGHT_DIRECTION = [-0.35, -0.5, 0.8]

SHAPE_COLORS = {
    "box": [0.85, 0.33, 0.16, 1.0],
    "small_box": [0.94, 0.74, 0.18, 1.0],
    "flat_box": [0.30, 0.62, 0.86, 1.0],
    "long_box": [0.36, 0.72, 0.34, 1.0],
    "wide_box": [0.62, 0.44, 0.78, 1.0],
    "tall_box": [0.86, 0.42, 0.58, 1.0],
    "cylinder": [0.35, 0.76, 0.72, 1.0],
    "luggage": [0.42, 0.40, 0.44, 1.0],
}


def render(env: SimEnv, path: Path, target, distance, yaw, pitch, fov=48.0):
    w, h = WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=list(target), distance=distance,
        yaw=yaw, pitch=pitch, roll=0.0, upAxisIndex=2,
    )
    proj = p.computeProjectionMatrixFOV(fov=fov, aspect=w / h, nearVal=0.05, farVal=8.0)
    _, _, rgba, _, _ = p.getCameraImage(
        w, h, view, proj,
        shadow=1,
        lightDirection=LIGHT_DIRECTION,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=env.world.cid,
    )
    rgb = np.reshape(rgba, (h, w, 4))[:, :, :3].astype(np.uint8)
    img = Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.LANCZOS)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(path)
    print(f"saved {path}")


def spec_for(shape: str, half, yaw=0.0, lateral=0.0) -> ObjectSpec:
    return ObjectSpec(
        shape=shape, half_extents=list(half), mass=0.5, friction=0.8,
        yaw=yaw, lateral_offset=lateral, color=SHAPE_COLORS[shape],
    )


def capture_cell_overview():
    env = SimEnv(gui=False, seed=0)
    layout = [
        ("luggage", [0.070, 0.080, 0.035], -0.62, 0.02, 0.25),
        ("box", [0.032, 0.036, 0.028], -0.25, -0.06, 0.5),
        ("cylinder", [0.030, 0.030, 0.040], 0.10, 0.07, 0.0),
        ("flat_box", [0.045, 0.055, 0.014], 0.45, -0.03, -0.4),
    ]
    for shape, half, y, lateral, yaw in layout:
        spec = spec_for(shape, half, yaw=yaw, lateral=lateral)
        env.spawn_object(spec=spec, position=[
            env.conveyor_cfg.center_x + lateral, y,
            env.conveyor_cfg.surface_z + half[2] + 0.001,
        ])
    env.run(0.3)
    render(env, DOCS_DIR / "cell_overview.png",
           target=[0.52, 0.05, 0.45], distance=1.9, yaw=52, pitch=-27)
    env.close()


def capture_shape_lineup():
    env = SimEnv(gui=False, seed=0)
    shapes = [
        ("small_box", [0.022, 0.026, 0.020]),
        ("box", [0.032, 0.036, 0.028]),
        ("flat_box", [0.045, 0.055, 0.014]),
        ("long_box", [0.026, 0.095, 0.022]),
        ("wide_box", [0.048, 0.040, 0.024]),
        ("tall_box", [0.028, 0.030, 0.045]),
        ("cylinder", [0.032, 0.032, 0.036]),
        ("luggage", [0.065, 0.075, 0.032]),
    ]
    y = -0.78
    for shape, half in shapes:
        spec = spec_for(shape, half)
        env.spawn_object(spec=spec, position=[
            env.conveyor_cfg.center_x, y, env.conveyor_cfg.surface_z + half[2] + 0.001,
        ], on_belt=False)
        y += max(2.2 * half[1], 0.11) + 0.045
    env.run(0.3)
    render(env, DOCS_DIR / "object_shapes.png",
           target=[0.65, 0.03, 0.46], distance=1.25, yaw=90, pitch=-38, fov=52)
    env.close()


def capture_2f140_grasp():
    env = SimEnv(gui=False, seed=0)
    half = [0.030, 0.034, 0.028]
    spec = spec_for("box", half)
    box, _ = env.spawn_object(spec=spec, position=[
        0.65, 0.0, env.conveyor_cfg.surface_z + half[2] + 0.001,
    ], on_belt=False)
    grasp_z = max(env.conveyor_cfg.surface_z + half[2],
                  env.conveyor_cfg.surface_z + 0.035)
    env.move_arm_to([0.65, 0.0, grasp_z], duration=1.4)
    env.close_gripper(width=2 * half[0] - 0.018, wait=1.0)
    render(env, DOCS_DIR / "robotiq_2f140_grasp.png",
           target=[0.65, 0.0, 0.52], distance=0.62, yaw=38, pitch=-16)
    env.move_arm_to([0.65, 0.0, 0.66], duration=1.2)
    env.run(0.3)
    render(env, DOCS_DIR / "robotiq_2f140_lift.png",
           target=[0.65, 0.0, 0.58], distance=0.85, yaw=55, pitch=-18)
    env.close()


def capture_vgc10_luggage():
    import scripts.vgc10_gripper as prof

    env = SimEnv(gui=False, seed=0, robot_cfg=prof.ROBOT_CONFIG,
                 camera_cfg=prof.CAMERA_CONFIG)
    half = [0.062, 0.072, 0.032]
    spec = spec_for("luggage", half)
    box, _ = env.spawn_object(spec=spec, position=[
        0.65, 0.0, env.conveyor_cfg.surface_z + half[2] + 0.001,
    ], on_belt=False)
    top_z = env.conveyor_cfg.surface_z + 2 * half[2]
    env.gripper.close()
    env.move_arm_to(
        [0.65, 0.0, top_z + env.gripper.tip_offset + 0.002],
        yaw=np.pi / 2 + prof.PROFILE.tool_yaw_offset,
        duration=1.4,
    )
    env.run(0.5)
    assert env.gripper.holding(box), "suction did not seal for the showcase shot"
    render(env, DOCS_DIR / "vgc10_luggage_seal.png",
           target=[0.65, 0.0, 0.52], distance=0.62, yaw=35, pitch=-14)
    env.move_arm_to([0.65, 0.0, 0.68], yaw=np.pi / 2 + prof.PROFILE.tool_yaw_offset,
                    duration=1.2)
    env.run(0.3)
    render(env, DOCS_DIR / "vgc10_luggage_lift.png",
           target=[0.65, 0.0, 0.58], distance=0.9, yaw=55, pitch=-18)
    env.close()


if __name__ == "__main__":
    capture_cell_overview()
    capture_shape_lineup()
    capture_2f140_grasp()
    capture_vgc10_luggage()
