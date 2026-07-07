"""PyBullet physics client wrapper: connection, clock, ground plane."""

import math
import os
import time

import pybullet as p
import pybullet_data

from .config import SimConfig

_FLOOR_RGBA = (0.76, 0.78, 0.79, 1.0)
_FLOOR_CENTER = (0.45, 0.0, 0.001)
_FLOOR_HALF_EXTENTS = (1.65, 1.45, 0.001)
_GRID_RGB = (0.58, 0.61, 0.63)
_GRID_MAJOR_RGB = (0.46, 0.49, 0.51)
_GRID_STEP = 0.25


class BulletWorld:
    def __init__(self, cfg: SimConfig, gui: bool = False):
        self.cfg = cfg
        self.gui = gui
        if gui:
            safe_gui = os.environ.get("SIM_ENV_SAFE_GUI", "").lower() in {"1", "true", "yes"}
            if cfg.gui_force_software_gl or safe_gui:
                os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
            options = "--opengl2" if safe_gui else cfg.gui_options
            if options:
                self.cid = p.connect(p.GUI, options=options)
            else:
                self.cid = p.connect(p.GUI)
        else:
            self.cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setTimeStep(cfg.timestep, physicsClientId=self.cid)
        p.setGravity(0.0, 0.0, cfg.gravity, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=cfg.solver_iterations,
            erp=cfg.constraint_erp,
            contactERP=cfg.contact_erp,
            frictionERP=cfg.friction_erp,
            solverResidualThreshold=cfg.solver_residual_threshold,
            enableConeFriction=1,
            deterministicOverlappingPairs=1,
            physicsClientId=self.cid,
        )
        if gui:
            self._configure_gui_view()
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.floor_visual_id = self.add_static_box(
            half_extents=_FLOOR_HALF_EXTENTS,
            position=_FLOOR_CENTER,
            rgba=_FLOOR_RGBA,
            collision=False,
        )
        if gui and cfg.gui_show_floor_grid:
            self._add_floor_grid()
        self.t = 0.0
        self._wall_deadline = None

    @property
    def dt(self) -> float:
        return self.cfg.timestep

    def step(self):
        p.stepSimulation(physicsClientId=self.cid)
        self.t += self.cfg.timestep
        if self.gui and self.cfg.slow_to_realtime:
            self._pace_to_wall_clock()

    def _pace_to_wall_clock(self):
        """Keep sim time locked to wall time, accounting for compute time."""
        now = time.perf_counter()
        if self._wall_deadline is None:
            self._wall_deadline = now
        self._wall_deadline += self.cfg.timestep
        remaining = self._wall_deadline - now
        if remaining > 0.0:
            time.sleep(remaining)
        elif remaining < -0.25:
            # Fell far behind (e.g. window dragged); resync instead of racing.
            self._wall_deadline = now

    def add_static_box(self, half_extents, position, rgba,
                       friction: float = 0.8, collision: bool = True) -> int:
        col = -1
        if collision:
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=half_extents, physicsClientId=self.cid
            )
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba, physicsClientId=self.cid
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position,
            physicsClientId=self.cid,
        )
        if collision:
            p.changeDynamics(body, -1, lateralFriction=friction, physicsClientId=self.cid)
        return body

    def add_static_cylinder(self, radius: float, length: float, position, rgba,
                            orientation=None, friction: float = 0.8,
                            collision: bool = True) -> int:
        orientation = orientation or [0.0, 0.0, 0.0, 1.0]
        col = -1
        if collision:
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=radius,
                height=length,
                physicsClientId=self.cid,
            )
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=length,
            rgbaColor=rgba,
            physicsClientId=self.cid,
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position,
            baseOrientation=orientation,
            physicsClientId=self.cid,
        )
        if collision:
            p.changeDynamics(body, -1, lateralFriction=friction, physicsClientId=self.cid)
        return body

    def connected(self) -> bool:
        return p.isConnected(physicsClientId=self.cid)

    def disconnect(self):
        if self.connected():
            p.disconnect(physicsClientId=self.cid)

    def _configure_gui_view(self):
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
        p.configureDebugVisualizer(
            p.COV_ENABLE_SHADOWS,
            1 if self.cfg.gui_shadows else 0,
            physicsClientId=self.cid,
        )
        p.resetDebugVisualizerCamera(
            cameraDistance=2.15,
            cameraYaw=42.0,
            cameraPitch=-33.0,
            cameraTargetPosition=[0.48, 0.0, 0.52],
            physicsClientId=self.cid,
        )

    def _add_floor_grid(self):
        z = _FLOOR_CENTER[2] + _FLOOR_HALF_EXTENTS[2] + 0.003
        x_min = _FLOOR_CENTER[0] - _FLOOR_HALF_EXTENTS[0]
        x_max = _FLOOR_CENTER[0] + _FLOOR_HALF_EXTENTS[0]
        y_min = _FLOOR_CENTER[1] - _FLOOR_HALF_EXTENTS[1]
        y_max = _FLOOR_CENTER[1] + _FLOOR_HALF_EXTENTS[1]
        x_count = int(math.floor((x_max - x_min) / _GRID_STEP))
        y_count = int(math.floor((y_max - y_min) / _GRID_STEP))

        for index in range(x_count + 1):
            x = x_min + index * _GRID_STEP
            rgb = _GRID_MAJOR_RGB if index % 4 == 0 else _GRID_RGB
            p.addUserDebugLine(
                [x, y_min, z], [x, y_max, z],
                lineColorRGB=rgb,
                lineWidth=0.8,
                lifeTime=0.0,
                physicsClientId=self.cid,
            )
        for index in range(y_count + 1):
            y = y_min + index * _GRID_STEP
            rgb = _GRID_MAJOR_RGB if index % 4 == 0 else _GRID_RGB
            p.addUserDebugLine(
                [x_min, y, z], [x_max, y, z],
                lineColorRGB=rgb,
                lineWidth=0.8,
                lifeTime=0.0,
                physicsClientId=self.cid,
            )
