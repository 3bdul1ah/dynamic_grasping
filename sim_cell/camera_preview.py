"""Hand-in-eye camera preview for the PyBullet GUI.

This module only drives the RGB preview pane and the visible camera/frustum.
It does not save frames, estimate targets, or feed control.
"""

from typing import Optional, Sequence

import numpy as np
import pybullet as p

from .config import CameraConfig
from .transforms import quat_rotate


class HandEyeCameraPreview:
    def __init__(self, cfg: Optional[CameraConfig] = None):
        self.cfg = cfg or CameraConfig()
        self._visual_body: Optional[int] = None
        self._visual_constraint: Optional[int] = None
        self._debug_lines = []
        self._next_update_t = -1.0
        self._projection = np.array(
            p.computeProjectionMatrixFOV(
                fov=self.cfg.fov_deg,
                aspect=self.cfg.width / self.cfg.height,
                nearVal=self.cfg.near,
                farVal=self.cfg.far,
            ),
            dtype=float,
        )

    def maybe_update(self, env):
        if not env.world.gui:
            return
        period = 1.0 / max(self.cfg.preview_hz, 1.0)
        if env.world.t < self._next_update_t:
            return
        self.update(env)
        self._next_update_t = env.world.t + period

    def update(self, env):
        self.ensure_visual(env)
        eye, camera_orn = self._camera_pose(env)
        forward = _unit(quat_rotate(camera_orn, [0.0, 0.0, 1.0]))
        up_hint = _unit(quat_rotate(camera_orn, [0.0, -1.0, 0.0]))
        right = _unit(np.cross(forward, up_hint))
        up = _unit(np.cross(right, forward))
        self._update_debug_frustum(env, eye, forward, right, up)
        self._drive_debug_camera(env, eye, forward)

        view = p.computeViewMatrix(
            cameraEyePosition=eye.tolist(),
            cameraTargetPosition=(eye + forward).tolist(),
            cameraUpVector=up.tolist(),
        )
        p.getCameraImage(
            width=self.cfg.width,
            height=self.cfg.height,
            viewMatrix=view,
            projectionMatrix=self._projection.tolist(),
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=env.world.cid,
        )

    def ensure_visual(self, env):
        self._configure_rgb_preview(env)
        if not self.cfg.show_visual or not env.world.gui or self._visual_body is not None:
            return
        if self.cfg.parent_link in env.robot.link_index:
            # The generated URDF already contains the D435/bracket mesh.
            self._visual_body = -1
            return

        eye, camera_orn = self._camera_pose(env)
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.026, 0.018, 0.014],
            rgbaColor=[0.02, 0.20, 0.95, 1.0],
            visualFramePosition=[0.0, 0.0, -0.035],
            physicsClientId=env.world.cid,
        )
        self._visual_body = p.createMultiBody(
            baseMass=0.001,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis,
            basePosition=eye.tolist(),
            baseOrientation=camera_orn.tolist(),
            physicsClientId=env.world.cid,
        )
        self._visual_constraint = p.createConstraint(
            parentBodyUniqueId=env.robot.body_id,
            parentLinkIndex=env.robot.link_index[self.cfg.parent_link],
            childBodyUniqueId=self._visual_body,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0.0, 0.0, 0.0],
            parentFramePosition=self.cfg.position_from_parent,
            childFramePosition=[0.0, 0.0, 0.0],
            parentFrameOrientation=p.getQuaternionFromEuler(self.cfg.rpy_from_parent),
            childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
            physicsClientId=env.world.cid,
        )

    def _camera_pose(self, env):
        return env.robot.pose_from_link(
            self.cfg.parent_link,
            self.cfg.position_from_parent,
            self.cfg.rpy_from_parent,
        )

    def _configure_rgb_preview(self, env):
        if not env.world.gui:
            return
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1, physicsClientId=env.world.cid)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 1, physicsClientId=env.world.cid)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0, physicsClientId=env.world.cid)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0, physicsClientId=env.world.cid)

    def _drive_debug_camera(self, env, eye, forward):
        if not self.cfg.drive_gui_camera_from_hand_eye or not env.world.gui:
            return
        target = eye + forward * 0.6
        xy = float(np.linalg.norm(forward[:2]))
        yaw = np.rad2deg(np.arctan2(forward[1], forward[0])) - 90.0
        pitch = np.rad2deg(np.arctan2(forward[2], max(xy, 1e-6)))
        p.resetDebugVisualizerCamera(
            cameraDistance=0.6,
            cameraYaw=float(yaw),
            cameraPitch=float(pitch),
            cameraTargetPosition=target.tolist(),
            physicsClientId=env.world.cid,
        )

    def _update_debug_frustum(self, env, eye, forward, right, up):
        if not self.cfg.show_visual or not env.world.gui:
            return

        dist = 0.22
        half_h = np.tan(np.deg2rad(self.cfg.fov_deg) / 2.0) * dist
        half_w = half_h * self.cfg.width / self.cfg.height
        center = eye + forward * dist
        corners = [
            center - right * half_w - up * half_h,
            center + right * half_w - up * half_h,
            center + right * half_w + up * half_h,
            center - right * half_w + up * half_h,
        ]
        segments = [
            (eye, corners[0]), (eye, corners[1]), (eye, corners[2]), (eye, corners[3]),
            (corners[0], corners[1]), (corners[1], corners[2]),
            (corners[2], corners[3]), (corners[3], corners[0]),
        ]
        for i, (a, b) in enumerate(segments):
            replace_id = self._debug_lines[i] if i < len(self._debug_lines) else -1
            line_id = p.addUserDebugLine(
                a.tolist(),
                b.tolist(),
                lineColorRGB=[0.0, 0.9, 1.0],
                lineWidth=1.5,
                lifeTime=0.0,
                replaceItemUniqueId=replace_id,
                physicsClientId=env.world.cid,
            )
            if i >= len(self._debug_lines):
                self._debug_lines.append(line_id)


def _unit(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        return arr
    return arr / norm
