"""Configure local PyBullet URDF variants for the Doosan workcell."""

from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

import pybullet as p

from ..config import (
    CAMERA_BRACKET_MESH, CameraConfig, D435_MESH, DOOSAN_COLLISION_MESH_DIR,
    DOOSAN_VISUAL_MESH_DIR, GENERATED_ASSET_DIR,
    ROBOTIQ_2F140_GRIPPER_COLLISION_MESH_DIR,
    ROBOTIQ_2F140_GRIPPER_URDF_PATH, ROBOTIQ_2F140_GRIPPER_VISUAL_MESH_DIR,
    RobotConfig, VGC10_GRIPPER_COLLISION_MESH_DIR, VGC10_GRIPPER_URDF_PATH,
    VGC10_GRIPPER_VISUAL_MESH_DIR,
)


def configured_urdf_path(cfg: RobotConfig,
                         source: Path = ROBOTIQ_2F140_GRIPPER_URDF_PATH,
                         camera_cfg: Optional[CameraConfig] = None) -> Path:
    """Return a URDF path whose fixed tool frames match RobotConfig.

    `cfg.end_effector` selects only the end-effector source. Both variants
    rewrite arm/camera mesh paths to the same canonical asset folders so the
    Doosan appearance and collision geometry are identical across robot modes.
    """
    if not cfg.configure_tool_frames:
        return _source_for_end_effector(cfg, source)

    camera_cfg = camera_cfg or CameraConfig()
    source = _source_for_end_effector(cfg, source)
    tree = ET.parse(source)
    root = tree.getroot()
    _fix_mesh_paths(root)

    if cfg.end_effector == "vgc10_gripper":
        _configure_vgc10_gripper_frames(root, cfg)
        generated = GENERATED_ASSET_DIR / "m1013_with_vgc10_gripper.urdf"
    else:
        _configure_robotiq_2f140_gripper_frames(root, cfg)
        generated = GENERATED_ASSET_DIR / "m1013_with_robotiq_2f140_gripper.urdf"

    _append_camera_mount(root, tool_link=_tool_link_name(cfg), camera_cfg=camera_cfg)
    _ensure_missing_inertials(root)
    GENERATED_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    tree.write(generated, encoding="utf-8", xml_declaration=True)
    return generated


def _source_for_end_effector(cfg: RobotConfig, source: Path) -> Path:
    if cfg.end_effector == "vgc10_gripper":
        return VGC10_GRIPPER_URDF_PATH
    if cfg.end_effector == "robotiq_2f140_gripper":
        return source
    raise ValueError(f"Unknown end effector: {cfg.end_effector}")


def _configure_robotiq_2f140_gripper_frames(root, cfg: RobotConfig):
    if root.find(".//link[@name='tool0']") is None:
        _add_empty_link(root, "tool0")
    tool_joint = root.find(".//joint[@name='tool_joint']")
    if tool_joint is None:
        tool_joint = ET.SubElement(root, "joint", {"name": "tool_joint", "type": "fixed"})
        ET.SubElement(tool_joint, "parent", {"link": cfg.wrist_link})
        ET.SubElement(tool_joint, "child", {"link": "tool0"})
    _set_joint_origin(
        root,
        "tool_joint",
        cfg.gripper_base_position_from_wrist,
        cfg.gripper_base_rpy_from_wrist,
    )
    _set_joint_origin(root, "robotiq_mount_joint", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    gripper_quat = p.getQuaternionFromEuler(cfg.gripper_base_rpy_from_wrist)
    tcp_quat = p.getQuaternionFromEuler(cfg.tcp_rpy_from_wrist)
    inv_gripper = p.invertTransform(cfg.gripper_base_position_from_wrist, gripper_quat)
    tcp_from_gripper = p.multiplyTransforms(
        inv_gripper[0],
        inv_gripper[1],
        cfg.tcp_position_from_wrist,
        tcp_quat,
    )
    _set_joint_origin(
        root,
        "tcp_joint",
        tcp_from_gripper[0],
        p.getEulerFromQuaternion(tcp_from_gripper[1]),
    )


def _configure_vgc10_gripper_frames(root, cfg: RobotConfig):
    _set_joint_origin(
        root,
        "joint_6-tool0",
        cfg.gripper_base_position_from_wrist,
        cfg.gripper_base_rpy_from_wrist,
    )
    _set_joint_origin(root, "gripper_joint", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    _set_joint_origin(root, "gripper_to_vgc10", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    gripper_quat = p.getQuaternionFromEuler(cfg.gripper_base_rpy_from_wrist)
    tcp_quat = p.getQuaternionFromEuler(cfg.tcp_rpy_from_wrist)
    inv_gripper = p.invertTransform(cfg.gripper_base_position_from_wrist, gripper_quat)
    tcp_from_gripper = p.multiplyTransforms(
        inv_gripper[0],
        inv_gripper[1],
        cfg.tcp_position_from_wrist,
        tcp_quat,
    )
    _set_joint_origin(
        root,
        "grasp_joint",
        tcp_from_gripper[0],
        p.getEulerFromQuaternion(tcp_from_gripper[1]),
    )


def _fix_mesh_paths(root):
    replacements = {
        "../meshes/visual/": _mesh_dir(DOOSAN_VISUAL_MESH_DIR),
        "../meshes/collision/": _mesh_dir(DOOSAN_COLLISION_MESH_DIR),
        "../../../end_effectors/robotiq_2f140_gripper/meshes/visual/": _mesh_dir(ROBOTIQ_2F140_GRIPPER_VISUAL_MESH_DIR),
        "../../../end_effectors/robotiq_2f140_gripper/meshes/collision/": _mesh_dir(ROBOTIQ_2F140_GRIPPER_COLLISION_MESH_DIR),
        "../../../end_effectors/vgc10_gripper/meshes/visual/": _mesh_dir(VGC10_GRIPPER_VISUAL_MESH_DIR),
        "../../../end_effectors/vgc10_gripper/meshes/collision/": _mesh_dir(VGC10_GRIPPER_COLLISION_MESH_DIR),
    }
    for mesh in root.findall(".//mesh"):
        filename = mesh.get("filename")
        if not filename:
            continue
        for old, new in replacements.items():
            if filename.startswith(old):
                mesh.set("filename", filename.replace(old, new, 1))
                break


def _append_camera_mount(root, tool_link: str, camera_cfg: CameraConfig):
    _remove_link_and_parent_joint(root, "d435i_camera")
    _remove_link_and_parent_joint(root, "vision_bracket")

    _add_empty_link(root, "vision_bracket")
    joint = ET.SubElement(root, "joint", {"name": "vision_bracket_joint", "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": tool_link})
    ET.SubElement(joint, "child", {"link": "vision_bracket"})
    ET.SubElement(joint, "origin", {
        "xyz": _fmt_vec(camera_cfg.bracket_position_from_tool),
        "rpy": _fmt_vec(camera_cfg.bracket_rpy_from_tool),
    })
    _add_mesh_visual(root.find(".//link[@name='vision_bracket']"), CAMERA_BRACKET_MESH)

    _add_empty_link(root, "d435i_camera")
    joint = ET.SubElement(root, "joint", {"name": "d435i_camera_joint", "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": "vision_bracket"})
    ET.SubElement(joint, "child", {"link": "d435i_camera"})
    ET.SubElement(joint, "origin", {
        "xyz": _fmt_vec(camera_cfg.d435_position_from_bracket),
        "rpy": _fmt_vec(camera_cfg.d435_rpy_from_bracket),
    })
    _add_mesh_visual(root.find(".//link[@name='d435i_camera']"), D435_MESH)


def _tool_link_name(cfg: RobotConfig) -> str:
    return "tool0"


def _add_empty_link(root, name: str):
    if root.find(f".//link[@name='{name}']") is None:
        ET.SubElement(root, "link", {"name": name})


def _add_mesh_visual(link, mesh_path: Path):
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "mesh", {"filename": mesh_path.resolve().as_posix()})


def _remove_link_and_parent_joint(root, link_name: str):
    for joint in list(root.findall(".//joint")):
        child = joint.find("child")
        if child is not None and child.get("link") == link_name:
            root.remove(joint)
    link = root.find(f".//link[@name='{link_name}']")
    if link is not None:
        root.remove(link)


def _set_joint_origin(root, joint_name, xyz, rpy):
    joint = root.find(f".//joint[@name='{joint_name}']")
    if joint is None:
        raise ValueError(f"URDF joint not found: {joint_name}")
    origin = joint.find("origin")
    if origin is None:
        origin = ET.SubElement(joint, "origin")
    origin.set("xyz", _fmt_vec(xyz))
    origin.set("rpy", _fmt_vec(rpy))


def _ensure_missing_inertials(root):
    for link in root.findall(".//link"):
        if link.find("inertial") is None:
            inertial = ET.Element("inertial")
            ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            ET.SubElement(inertial, "mass", {"value": "0.01"})
            ET.SubElement(inertial, "inertia", {
                "ixx": "0.0001",
                "ixy": "0",
                "ixz": "0",
                "iyy": "0.0001",
                "iyz": "0",
                "izz": "0.0001",
            })
            link.insert(0, inertial)


def _fmt_vec(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def _mesh_dir(path: Path) -> str:
    return path.resolve().as_posix() + "/"
