# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Interactive Piper arm control page driven by curobo_py IK and joint-space planning.

The script serves a small browser UI from this directory. The page streams a
server-rendered MuJoCo view of the Piper arm and lets the operator choose a
target pose for the gripper-center TCP with the mouse: click sets the position
on the current work plane, right-drag changes pitch/yaw, and Shift+wheel raises
or lowers the plane. Three cylindrical pillars can be selected and dragged on
the tabletop; moving one rebuilds the planner scene. Every target change runs
`Robot.solve_ik` and `Planner.plan_cspace` against the table and pillars; the
planned path is drawn as a dotted tool trace and can be replayed kinematically
in the rendered scene.
"""

import argparse
import json
import math
import struct
import sys
import threading
import time
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import curobo_py
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mujoco_replay import (  # noqa: E402
    PIPER_HOME,
    axis_quat,
    build_mjcf,
    quaternion_multiply,
)

DEFAULT_FRAME_WIDTH = 720
DEFAULT_FRAME_HEIGHT = 480
MIN_FRAME_WIDTH = 320
MIN_FRAME_HEIGHT = 240
MAX_FRAME_WIDTH = 1200
MAX_FRAME_HEIGHT = 800
FRAME_FOVY = 45.0
FRAME_INTERVAL = 1.0 / 24.0
TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
DEFAULT_TARGET = (0.30, 0.0, 0.10)
TARGET_HEIGHT_RANGE = (0.03, 0.30)
PITCH_RANGE = (-90.0, 90.0)
YAW_RANGE = (-180.0, 180.0)
GRIPPER_OPEN = 0.03
MAX_JOINT_SPEED = 1.2
PATH_SPHERE_RADIUS = 0.0045
PATH_COLOR = np.array([0.20, 0.85, 1.0, 0.95])
MARKER_DOWN = (0.0, 0.0, 1.0, 0.0)
# build_mjcf only resolves links that exist in the URDF; the cuRobo tool frame
# (gripper_center) is an extra fixed link, so the MJCF site stays on link6.
MJCF_TOOL_LINK = "link6"
DEFAULT_CAMERA = {
    "lookat": (0.31, 0.0, 0.13),
    "distance": 1.02,
    "azimuth": 130.0,
    "elevation": -20.0,
}
# Cylindrical pillars stand on the tabletop (z=0). The planner uses a square
# cuboid footprint equal to the diameter so the collision model stays conservative.
OBSTACLE_SPECS = (
    {
        "name": "pillar_1",
        "label": "柱 1",
        "x": 0.24,
        "y": -0.20,
        "radius": 0.030,
        "height": 0.16,
        "rgba": (0.85, 0.45, 0.18, 1.0),
    },
    {
        "name": "pillar_2",
        "label": "柱 2",
        "x": 0.47,
        "y": 0.03,
        "radius": 0.035,
        "height": 0.24,
        "rgba": (0.22, 0.62, 0.85, 1.0),
    },
    {
        "name": "pillar_3",
        "label": "柱 3",
        "x": 0.40,
        "y": 0.20,
        "radius": 0.028,
        "height": 0.14,
        "rgba": (0.33, 0.72, 0.42, 1.0),
    },
)
OBSTACLE_HIGHLIGHT = (1.0, 0.86, 0.20, 1.0)
PLAN_STATUS_LABELS = {
    "Success": "成功",
    "AttemptsExhausted": "尝试次数耗尽（路径可能被障碍物阻挡或不可达）",
}


def plan_status_label(status: str) -> str:
    """Translate a planner status for the UI message."""
    return PLAN_STATUS_LABELS.get(status, status)


def tool_orientation(yaw_deg: float, pitch_deg: float) -> tuple[float, ...]:
    """Return the tool quaternion for a yaw and forward tilt in degrees."""
    yaw = axis_quat((0.0, 0.0, 1.0), math.radians(yaw_deg))
    pitch = axis_quat((0.0, -1.0, 0.0), math.radians(pitch_deg))
    return quaternion_multiply(yaw, quaternion_multiply(pitch, MARKER_DOWN))


def camera_basis(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera position, forward, and up vectors for a MuJoCo free camera."""
    azimuth = math.radians(camera["azimuth"])
    elevation = math.radians(camera["elevation"])
    distance = camera["distance"]
    lookat = np.asarray(camera["lookat"], dtype=np.float64)
    position = lookat - distance * np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    forward = lookat - position
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    up -= forward * float(up @ forward)
    up /= np.linalg.norm(up)
    return position, forward, up


def ray_from_pixel(
    camera: dict[str, Any], u: float, v: float, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build a world-space ray through a normalized viewport pixel."""
    position, forward, up = camera_basis(camera)
    right = np.cross(forward, up)
    half_height = math.tan(math.radians(FRAME_FOVY) * 0.5)
    direction = (
        forward
        + right * ((2.0 * u - 1.0) * half_height * width / height)
        + up * ((1.0 - 2.0 * v) * half_height)
    )
    direction /= np.linalg.norm(direction)
    return position, direction


def plane_point(
    camera: dict[str, Any],
    u: float,
    v: float,
    z: float,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Intersect a viewport pixel with the horizontal plane at height z."""
    position, direction = ray_from_pixel(camera, u, v, width, height)
    if abs(direction[2]) < 1e-6:
        return None
    distance = (z - position[2]) / direction[2]
    if distance <= 0.0:
        return None
    return position + distance * direction


def pick_on_plane(
    camera: dict[str, Any],
    u: float,
    v: float,
    height: float,
    width: int,
    height_px: int,
) -> list[float] | None:
    """Intersect a viewport pixel with a horizontal work plane."""
    point = plane_point(camera, u, v, height, width, height_px)
    if point is None:
        return None
    return [
        float(np.clip(point[0], 0.02, 0.60)),
        float(np.clip(point[1], -0.45, 0.45)),
        float(height),
    ]


def ray_cylinder(
    origin: np.ndarray, direction: np.ndarray, obstacle: dict[str, Any]
) -> float | None:
    """Return the nearest positive ray parameter hitting a vertical cylinder."""
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    cx, cy = float(obstacle["x"]), float(obstacle["y"])
    radius = float(obstacle["radius"])
    height = float(obstacle["height"])
    candidates: list[float] = []
    a = dx * dx + dy * dy
    if a > 1e-12:
        fx, fy = ox - cx, oy - cy
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - radius * radius
        discriminant = b * b - 4.0 * a * c
        if discriminant >= 0.0:
            root = math.sqrt(discriminant)
            for distance in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)):
                if distance > 1e-6:
                    z = oz + distance * dz
                    if 0.0 <= z <= height:
                        candidates.append(distance)
    if abs(dz) > 1e-9:
        for plane_z in (0.0, height):
            distance = (plane_z - oz) / dz
            if distance <= 1e-6:
                continue
            x = ox + distance * dx
            y = oy + distance * dy
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                candidates.append(distance)
    return min(candidates) if candidates else None


def png_bytes(image: np.ndarray, level: int = 1) -> bytes:
    """Encode an RGB uint8 image as PNG without external dependencies."""
    height, width, _ = image.shape
    stride = width * 3 + 1
    raw = bytearray(height * stride)
    for row in range(height):
        raw[row * stride + 1 : (row + 1) * stride] = image[row].tobytes()
    compressed = zlib.compress(bytes(raw), level)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def build_control_xml(
    urdf_path: Path,
    joint_names: Sequence[str],
    tool_link: str,
    obstacles: Sequence[dict[str, Any]] = (),
) -> str:
    """Build the kinematic MJCF with lighting, obstacles, a work plane, and a marker."""
    xml = build_mjcf(urdf_path, joint_names, tool_link, boxes=())
    visual = (
        "  <visual>\n"
        f'    <global offwidth="{MAX_FRAME_WIDTH}" offheight="{MAX_FRAME_HEIGHT}"\n'
        f'            fovy="{FRAME_FOVY}"/>\n'
        '    <headlight ambient="0.34 0.34 0.38" diffuse="0.55 0.55 0.55"/>\n'
        "  </visual>\n"
    )
    sky = (
        '    <texture name="control_sky" type="skybox" builtin="gradient" '
        'rgb1="0.13 0.16 0.22" rgb2="0.02 0.03 0.05" width="32" height="512"/>\n'
    )
    xml = xml.replace("  <asset>\n", visual + "  <asset>\n" + sky, 1)
    obstacle_xml = "".join(
        (
            f'    <body name="{obstacle["name"]}" mocap="true"\n'
            f'          pos="{obstacle["x"]} {obstacle["y"]} {float(obstacle["height"]) / 2}">\n'
            f'      <geom name="{obstacle["name"]}_geom" type="cylinder"\n'
            f'            size="{obstacle["radius"]} {float(obstacle["height"]) / 2}"\n'
            f'            rgba="{obstacle["rgba"][0]} {obstacle["rgba"][1]} '
            f'{obstacle["rgba"][2]} {obstacle["rgba"][3]}"\n'
            '            contype="0" conaffinity="0"/>\n'
            "    </body>\n"
        )
        for obstacle in obstacles
    )
    marker = f"""
    <light name="control_key" pos="1.1 1.1 1.9" dir="-1 -1 -2"
           directional="true" diffuse="0.85 0.85 0.85"/>
{obstacle_xml}    <body name="pose_marker" mocap="true"
          pos="{DEFAULT_TARGET[0]} {DEFAULT_TARGET[1]} {DEFAULT_TARGET[2]}" quat="0 0 1 0">
      <geom name="marker_dot" type="sphere" size="0.012" rgba="1 0.28 0.85 1"
            contype="0" conaffinity="0"/>
      <geom name="marker_x" type="capsule" fromto="0 0 0 0.07 0 0" size="0.0035"
            rgba="1 0.32 0.32 1" contype="0" conaffinity="0"/>
      <geom name="marker_y" type="capsule" fromto="0 0 0 0 0.07 0" size="0.0035"
            rgba="0.32 1 0.42 1" contype="0" conaffinity="0"/>
      <geom name="marker_z" type="capsule" fromto="0 0 0 0 0 0.07" size="0.0035"
            rgba="0.38 0.58 1 1" contype="0" conaffinity="0"/>
    </body>
    <body name="work_plane" mocap="true"
          pos="{DEFAULT_TARGET[0]} {DEFAULT_TARGET[1]} {DEFAULT_TARGET[2]}">
      <geom name="work_plane_geom" type="box" size="0.24 0.24 0.0005"
            rgba="0.36 0.60 1 0.05" contype="0" conaffinity="0"/>
      <geom name="work_plane_edge_0" type="capsule"
            fromto="-0.24 -0.24 0 0.24 -0.24 0" size="0.0018"
            rgba="0.45 0.75 1 0.85" contype="0" conaffinity="0"/>
      <geom name="work_plane_edge_1" type="capsule"
            fromto="0.24 -0.24 0 0.24 0.24 0" size="0.0018"
            rgba="0.45 0.75 1 0.85" contype="0" conaffinity="0"/>
      <geom name="work_plane_edge_2" type="capsule"
            fromto="0.24 0.24 0 -0.24 0.24 0" size="0.0018"
            rgba="0.45 0.75 1 0.85" contype="0" conaffinity="0"/>
      <geom name="work_plane_edge_3" type="capsule"
            fromto="-0.24 0.24 0 -0.24 -0.24 0" size="0.0018"
            rgba="0.45 0.75 1 0.85" contype="0" conaffinity="0"/>
    </body>
"""
    return xml.replace("  <worldbody>\n", "  <worldbody>\n" + marker, 1)


class ControlApp:
    """Own the planner, MuJoCo scene, rendering loop, and shared UI state."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Load the robot, build the scene, and initialize shared state."""
        repo = Path(__file__).resolve().parents[4]
        default_assets = repo.parent / "RoboTwin" / "assets" / "embodiments" / "piper"
        piper_assets = args.assets_root or default_assets
        urdf_path = args.urdf or piper_assets / "urdf" / "piper_description.urdf"
        robot_yaml = Path(__file__).resolve().parent / args.robot_yaml
        self.robot = curobo_py.Robot(str(robot_yaml), str(piper_assets))
        self.joint_names = list(self.robot.joint_names)
        self.tool_frame = self.robot.tool_frames[0]
        self.home = list(PIPER_HOME)
        self.obstacles = [dict(spec) for spec in OBSTACLE_SPECS]

        xml = build_control_xml(urdf_path, self.joint_names, MJCF_TOOL_LINK, self.obstacles)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.frame_width = int(args.width)
        self.frame_height = int(args.height)
        self.renderer = mujoco.Renderer(self.model, self.frame_height, self.frame_width)
        self.camera = mujoco.MjvCamera()
        self.marker_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pose_marker")
        )
        self.plane_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "work_plane"))
        self.marker_mocap = int(self.model.body_mocapid[self.marker_id])
        self.plane_mocap = int(self.model.body_mocapid[self.plane_id])
        self.obstacle_body_ids = {
            obstacle["name"]: int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obstacle["name"])
            )
            for obstacle in self.obstacles
        }
        self.obstacle_geom_ids = {
            obstacle["name"]: int(
                mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    obstacle["name"] + "_geom",
                )
            )
            for obstacle in self.obstacles
        }
        self.obstacle_mocap_ids = {
            name: int(self.model.body_mocapid[body_id])
            for name, body_id in self.obstacle_body_ids.items()
        }

        self.scene = self._collision_scene()
        self.robot.update_scene(self.scene)
        self.planner = curobo_py.Planner(self.robot, self.scene)

        self.lock = threading.Lock()
        self.frame_condition = threading.Condition()
        self.frame_payload: bytes | None = None
        self.frame_index = 0
        self.clients = 0
        self.running = True
        self.html_path = Path(__file__).resolve().with_name("piper_control.html")

        self.camera_state = {
            "lookat": list(DEFAULT_CAMERA["lookat"]),
            "distance": DEFAULT_CAMERA["distance"],
            "azimuth": DEFAULT_CAMERA["azimuth"],
            "elevation": DEFAULT_CAMERA["elevation"],
        }
        self.q = list(self.home)
        self.target = list(DEFAULT_TARGET)
        self.yaw = 0.0
        self.pitch = 0.0
        self.target_version = 0
        self.plan_due = time.monotonic() + 0.25
        self.resolution_request: tuple[int, int] | None = None
        self.selected_obstacle: str | None = None
        self.obstacle_drag_offset = (0.0, 0.0)
        self.obstacles_dirty = False
        self.pending_execute = False
        self.home_requested = False
        self.plan_positions: list[list[float]] = []
        self.plan_path_points: list[list[float]] = []
        self.plan_ik = {"ok": False, "position_error": 0.0, "rotation_error": 0.0, "ms": 0.0}
        self.plan_info = {"ok": False, "status": "-", "steps": 0, "ms": 0.0}
        self.message = "拖动蓝色平面设定目标，拖动柱体移动障碍"
        self.exec_active = False
        self.exec_progress = 0.0
        self.exec_t0 = 0.0
        self.exec_duration = 0.0
        self.exec_positions: list[list[float]] = []
        self.exec_cumulative: list[float] = []
        self.exec_total = 1.0
        self._apply_q_to_data()
        self._sync_marker(self.target, self.yaw, self.pitch)
        self._sync_obstacles(self.obstacles, None)
        mujoco.mj_forward(self.model, self.data)
        self.tool_pose_cache = self._forward_tool(self.q)

    # ------------------------------------------------------------------
    # state helpers
    # ------------------------------------------------------------------
    def _apply_q_to_data(self) -> None:
        self.data.qpos[: len(self.q)] = self.q
        self.data.qpos[len(self.q) : len(self.q) + 2] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)

    def _sync_marker(self, target: Sequence[float], yaw: float, pitch: float) -> None:
        quat = tool_orientation(yaw, pitch)
        self.data.mocap_pos[self.marker_mocap] = target
        self.data.mocap_quat[self.marker_mocap] = quat
        self.data.mocap_pos[self.plane_mocap] = target
        self.data.mocap_quat[self.plane_mocap] = (1.0, 0.0, 0.0, 0.0)

    def _sync_obstacles(self, obstacles: Sequence[dict[str, Any]], selected: str | None) -> None:
        for obstacle in obstacles:
            name = str(obstacle["name"])
            self.data.mocap_pos[self.obstacle_mocap_ids[name]] = (
                float(obstacle["x"]),
                float(obstacle["y"]),
                float(obstacle["height"]) / 2.0,
            )
            rgba = OBSTACLE_HIGHLIGHT if selected == name else tuple(obstacle["rgba"])
            self.model.geom_rgba[self.obstacle_geom_ids[name]] = rgba

    def _collision_scene(
        self, obstacles: Sequence[dict[str, Any]] | None = None
    ) -> curobo_py.Scene:
        """Build the planner scene from the table and current pillar positions."""
        scene = curobo_py.Scene()
        scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
        for obstacle in self.obstacles if obstacles is None else obstacles:
            radius = float(obstacle["radius"])
            height = float(obstacle["height"])
            scene.add_cuboid(
                str(obstacle["name"]),
                (
                    float(obstacle["x"]),
                    float(obstacle["y"]),
                    height / 2.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ),
                (2.0 * radius, 2.0 * radius, height),
            )
        return scene

    def _ensure_scene(self) -> None:
        """Refresh the planner world when an obstacle has moved."""
        with self.lock:
            if not self.obstacles_dirty:
                return
            self.obstacles_dirty = False
            obstacles = [dict(obstacle) for obstacle in self.obstacles]
        scene = self._collision_scene(obstacles)
        self.robot.update_scene(scene)
        self.planner.update_scene(scene)
        self.scene = scene

    def _forward_tool(self, q: Sequence[float]) -> list[float]:
        pose = self.robot.forward([float(value) for value in q])[self.tool_frame]
        return [float(value) for value in pose]

    def camera_dict(self) -> dict[str, Any]:
        """Return the current camera as plain Python values."""
        return {
            "lookat": list(self.camera_state["lookat"]),
            "distance": self.camera_state["distance"],
            "azimuth": self.camera_state["azimuth"],
            "elevation": self.camera_state["elevation"],
        }

    def tool_pose(self) -> list[float]:
        """Return the last measured tool pose as xyz plus wxyz quaternion."""
        return list(self.tool_pose_cache)

    def status(self) -> dict[str, Any]:
        """Return a JSON-friendly snapshot of the control state."""
        with self.lock:
            return {
                "joints": [round(float(value), 4) for value in self.q],
                "tool": [round(float(value), 4) for value in self.tool_pose()],
                "target": {
                    "position": [round(float(value), 4) for value in self.target],
                    "yaw": round(float(self.yaw), 2),
                    "pitch": round(float(self.pitch), 2),
                    "quaternion": [
                        round(float(value), 4) for value in tool_orientation(self.yaw, self.pitch)
                    ],
                },
                "ik": {
                    "ok": bool(self.plan_ik["ok"]),
                    "position_error": round(float(self.plan_ik["position_error"]), 5),
                    "rotation_error": round(float(self.plan_ik["rotation_error"]), 5),
                    "ms": round(float(self.plan_ik["ms"]), 2),
                },
                "plan": {
                    "ok": bool(self.plan_info["ok"]),
                    "status": self.plan_info["status"],
                    "steps": int(self.plan_info["steps"]),
                    "ms": round(float(self.plan_info["ms"]), 2),
                    "points": len(self.plan_path_points),
                },
                "execution": {
                    "active": bool(self.exec_active),
                    "progress": round(float(self.exec_progress), 4),
                },
                "obstacles": [
                    {
                        "name": obstacle["name"],
                        "label": obstacle.get("label", obstacle["name"]),
                        "position": [
                            round(float(obstacle["x"]), 4),
                            round(float(obstacle["y"]), 4),
                        ],
                        "radius": round(float(obstacle["radius"]), 4),
                        "height": round(float(obstacle["height"]), 4),
                        "selected": obstacle["name"] == self.selected_obstacle,
                    }
                    for obstacle in self.obstacles
                ],
                "selected_obstacle": self.selected_obstacle,
                "message": self.message,
                "camera": {
                    "azimuth": round(float(self.camera_state["azimuth"]), 2),
                    "elevation": round(float(self.camera_state["elevation"]), 2),
                    "distance": round(float(self.camera_state["distance"]), 3),
                },
                "frame": [self.frame_width, self.frame_height],
                "home": [round(float(value), 4) for value in self.home],
            }

    # ------------------------------------------------------------------
    # input handlers
    # ------------------------------------------------------------------
    def _touch_target(self) -> None:
        self.target_version += 1
        self.plan_positions = []
        self.plan_path_points = []
        self.plan_info = {"ok": False, "status": "-", "steps": 0, "ms": 0.0}
        self.plan_ik = {"ok": False, "position_error": 0.0, "rotation_error": 0.0, "ms": 0.0}
        self.exec_active = False
        self.exec_progress = 0.0
        self.plan_due = time.monotonic() + 0.18

    def _touch_scene(self) -> None:
        """Invalidate the plan after an obstacle moves and schedule a replan."""
        self.obstacles_dirty = True
        self.target_version += 1
        self.plan_positions = []
        self.plan_path_points = []
        self.plan_info = {"ok": False, "status": "-", "steps": 0, "ms": 0.0}
        self.exec_active = False
        self.exec_progress = 0.0
        self.plan_due = time.monotonic() + 0.18
        self.message = "障碍物已移动，正在重新规划"

    def _hit_obstacle(
        self, camera: dict[str, Any], u: float, v: float, width: int, height: int
    ) -> tuple[int, float] | None:
        origin, direction = ray_from_pixel(camera, u, v, width, height)
        best: tuple[int, float] | None = None
        for index, obstacle in enumerate(self.obstacles):
            distance = ray_cylinder(origin, direction, obstacle)
            if distance is not None and (best is None or distance < best[1]):
                best = (index, distance)
        return best

    def handle_input(self, payload: dict[str, Any]) -> None:
        """Apply an orbit/zoom/rotate/height mouse event."""
        event_type = payload.get("type")
        with self.lock:
            if event_type == "orbit":
                azimuth = self.camera_state["azimuth"] - float(payload.get("dx", 0.0)) * 0.35
                self.camera_state["azimuth"] = azimuth % 360.0
                elevation = self.camera_state["elevation"] - float(payload.get("dy", 0.0)) * 0.28
                self.camera_state["elevation"] = float(np.clip(elevation, -82.0, 8.0))
            elif event_type == "zoom":
                factor = math.exp(float(payload.get("delta", 0.0)) * 0.0012)
                distance = self.camera_state["distance"] * factor
                self.camera_state["distance"] = float(np.clip(distance, 0.35, 2.4))
            elif event_type == "rotate":
                yaw = self.yaw + float(payload.get("dyaw", 0.0))
                pitch = self.pitch + float(payload.get("dpitch", 0.0))
                self.yaw = float(np.clip(yaw, *YAW_RANGE))
                self.pitch = float(np.clip(pitch, *PITCH_RANGE))
                self._touch_target()
            elif event_type == "height":
                height = self.target[2] - float(payload.get("delta", 0.0)) * 0.0009
                self.target[2] = float(np.clip(height, *TARGET_HEIGHT_RANGE))
                self._touch_target()
            else:
                return

    def handle_pick(self, u: float, v: float) -> None:
        """Set the target position by intersecting a viewport pixel with the work plane."""
        with self.lock:
            camera = self.camera_dict()
            height = self.target[2]
            point = pick_on_plane(camera, u, v, height, self.frame_width, self.frame_height)
            if point is None:
                self.message = "该方向与工作平面平行，无法选取"
                return
            self.target = point
            self._touch_target()
            self.message = "目标已更新，正在求解"

    def handle_press(self, u: float, v: float) -> dict[str, Any]:
        """Select an obstacle under the cursor, or pick a target position."""
        with self.lock:
            camera = self.camera_dict()
            width, height = self.frame_width, self.frame_height
            hit = self._hit_obstacle(camera, u, v, width, height)
            if hit is not None:
                index, _ = hit
                obstacle = self.obstacles[index]
                ground = plane_point(camera, u, v, 0.0, width, height)
                if ground is None:
                    self.obstacle_drag_offset = (0.0, 0.0)
                else:
                    self.obstacle_drag_offset = (
                        float(obstacle["x"]) - float(ground[0]),
                        float(obstacle["y"]) - float(ground[1]),
                    )
                self.selected_obstacle = obstacle["name"]
                label = obstacle.get("label", obstacle["name"])
                self.message = f"已选中{label}，拖动可移动障碍物"
                return {
                    "mode": "obstacle",
                    "obstacle": obstacle["name"],
                    "label": label,
                }
            self.selected_obstacle = None
            target_z = self.target[2]
            point = pick_on_plane(camera, u, v, target_z, width, height)
            if point is None:
                return {"mode": "none", "obstacle": None}
            self.target = point
            self._touch_target()
            self.message = "目标已更新，正在求解"
            return {"mode": "target", "obstacle": None, "target": point}

    def handle_drag_obstacle(self, u: float, v: float) -> None:
        """Move the selected obstacle on the tabletop under the cursor."""
        with self.lock:
            if self.selected_obstacle is None:
                return
            index = next(
                (
                    position
                    for position, obstacle in enumerate(self.obstacles)
                    if obstacle["name"] == self.selected_obstacle
                ),
                None,
            )
            if index is None:
                return
            camera = self.camera_dict()
            width, height = self.frame_width, self.frame_height
            ground = plane_point(camera, u, v, 0.0, width, height)
            if ground is None:
                return
            obstacle = self.obstacles[index]
            radius = float(obstacle["radius"])
            x_min = TABLE_POSE[0] - TABLE_DIMS[0] / 2 + radius
            x_max = TABLE_POSE[0] + TABLE_DIMS[0] / 2 - radius
            y_min = TABLE_POSE[1] - TABLE_DIMS[1] / 2 + radius
            y_max = TABLE_POSE[1] + TABLE_DIMS[1] / 2 - radius
            x = float(np.clip(float(ground[0]) + self.obstacle_drag_offset[0], x_min, x_max))
            y = float(np.clip(float(ground[1]) + self.obstacle_drag_offset[1], y_min, y_max))
            if abs(x - float(obstacle["x"])) < 1e-4 and abs(y - float(obstacle["y"])) < 1e-4:
                return
            obstacle["x"] = x
            obstacle["y"] = y
            self._touch_scene()
            label = obstacle.get("label", obstacle["name"])
            self.message = f"{label}已移动，正在重新规划"

    def handle_target(self, payload: dict[str, Any]) -> None:
        """Apply absolute target values from sliders or presets."""
        with self.lock:
            if "x" in payload:
                self.target[0] = float(np.clip(float(payload["x"]), 0.02, 0.60))
            if "y" in payload:
                self.target[1] = float(np.clip(float(payload["y"]), -0.45, 0.45))
            if "z" in payload:
                self.target[2] = float(np.clip(float(payload["z"]), *TARGET_HEIGHT_RANGE))
            if "yaw" in payload:
                self.yaw = float(np.clip(float(payload["yaw"]), *YAW_RANGE))
            if "pitch" in payload:
                self.pitch = float(np.clip(float(payload["pitch"]), *PITCH_RANGE))
            self._touch_target()
            self.message = "目标已更新，正在求解"

    def handle_command(self, payload: dict[str, Any]) -> None:
        """Apply an UI button command."""
        command = payload.get("command")
        now = time.monotonic()
        with self.lock:
            if command == "plan":
                self.exec_active = False
                self.exec_progress = 0.0
                self.pending_execute = False
                self.plan_due = now
                self.message = "正在求解 IK 与路径"
            elif command == "execute":
                if self.exec_active:
                    return
                self.pending_execute = True
                if not self.plan_positions:
                    self.plan_due = now
                self.message = "准备执行" if self.plan_positions else "正在求解并准备执行"
            elif command == "stop":
                self.exec_active = False
                self.exec_progress = 0.0
                self.pending_execute = False
                self.message = "已停止"
            elif command == "home":
                self.home_requested = True
                self.pending_execute = False
                self.exec_active = False
                self.message = "正在规划回零路径"
            elif command == "resolution":
                width = int(payload.get("width", self.frame_width))
                height = int(payload.get("height", self.frame_height))
                if not (
                    MIN_FRAME_WIDTH <= width <= MAX_FRAME_WIDTH
                    and MIN_FRAME_HEIGHT <= height <= MAX_FRAME_HEIGHT
                ):
                    self.message = (
                        f"分辨率超出范围：{width}x{height}，允许 "
                        f"{MIN_FRAME_WIDTH}–{MAX_FRAME_WIDTH} x "
                        f"{MIN_FRAME_HEIGHT}–{MAX_FRAME_HEIGHT}"
                    )
                else:
                    self.resolution_request = (width, height)
                    self.message = f"正在切换渲染分辨率：{width}x{height}"
            elif command == "reset_view":
                self.camera_state = {
                    "lookat": list(DEFAULT_CAMERA["lookat"]),
                    "distance": DEFAULT_CAMERA["distance"],
                    "azimuth": DEFAULT_CAMERA["azimuth"],
                    "elevation": DEFAULT_CAMERA["elevation"],
                }
            else:
                return

    # ------------------------------------------------------------------
    # planning and execution
    # ------------------------------------------------------------------
    def _tool_path_points(self, positions: list[list[float]]) -> list[list[float]]:
        step = max(1, len(positions) // 80)
        rows = positions[::step]
        if positions and (len(positions) - 1) % step != 0:
            rows.append(positions[-1])
        points: list[list[float]] = []
        for row in rows:
            pose = self.robot.forward(row)[self.tool_frame]
            points.append([float(pose[0]), float(pose[1]), float(pose[2])])
        return points

    def _store_plan(self, start: Sequence[float], goal: Sequence[float]) -> tuple[bool, str]:
        started = time.perf_counter()
        try:
            plan = self.planner.plan_cspace(list(start), list(goal))
        except ValueError as error:
            self.plan_info = {"ok": False, "status": "error", "steps": 0, "ms": 0.0}
            return False, f"规划异常：{error}"
        elapsed = (time.perf_counter() - started) * 1000.0
        if not plan.success:
            self.plan_info = {
                "ok": False,
                "status": plan.status,
                "steps": len(plan.positions) // len(self.joint_names),
                "ms": elapsed,
            }
            return False, f"规划失败：{plan_status_label(plan.status)}"
        if len(plan.positions) % len(self.joint_names) != 0:
            self.plan_info = {"ok": False, "status": "bad-length", "steps": 0, "ms": elapsed}
            return False, "规划返回的路径长度与关节数不匹配"
        rows = [
            [float(value) for value in plan.positions[index : index + len(self.joint_names)]]
            for index in range(0, len(plan.positions), len(self.joint_names))
        ]
        if not rows:
            self.plan_info = {"ok": False, "status": "empty", "steps": 0, "ms": elapsed}
            return False, "规划返回了空路径"
        rows[0] = [float(value) for value in start]
        rows[-1] = [float(value) for value in goal]
        self.plan_positions = rows
        self.plan_path_points = self._tool_path_points(rows)
        self.plan_info = {"ok": True, "status": plan.status, "steps": len(rows), "ms": elapsed}
        self.message = f"规划成功：{len(rows)} 个路点，耗时 {elapsed:.1f} ms"
        return True, self.message

    def _plan(
        self, start: list[float], position: Sequence[float], quaternion: Sequence[float]
    ) -> tuple[bool, str]:
        self.plan_positions = []
        self.plan_path_points = []
        self._ensure_scene()
        ik_started = time.perf_counter()
        try:
            ik = self.robot.solve_ik(self.tool_frame, [*position, *quaternion], seed=list(start))
        except ValueError as error:
            self.plan_ik = {"ok": False, "position_error": 0.0, "rotation_error": 0.0, "ms": 0.0}
            return False, f"IK 求解异常：{error}"
        ik_ms = (time.perf_counter() - ik_started) * 1000.0
        self.plan_ik = {
            "ok": bool(ik.success),
            "position_error": float(ik.position_error),
            "rotation_error": float(ik.rotation_error),
            "ms": ik_ms,
        }
        if not ik.success:
            return False, "IK 无解：目标可能被障碍物阻挡，或超出工作空间/姿态不可达"
        return self._store_plan(start, ik.positions)

    def _plan_home(self, start: list[float]) -> tuple[bool, str]:
        self.plan_positions = []
        self.plan_path_points = []
        self._ensure_scene()
        self.plan_ik = {"ok": True, "position_error": 0.0, "rotation_error": 0.0, "ms": 0.0}
        return self._store_plan(start, self.home)

    def _start_execution(self, positions: list[list[float]], now: float) -> None:
        cumulative = [0.0]
        for previous, current in zip(positions[:-1], positions[1:]):
            cumulative.append(cumulative[-1] + math.dist(previous, current))
        total = cumulative[-1]
        if total < 1e-9:
            self.q = list(positions[-1])
            self.exec_active = False
            self.exec_progress = 1.0
            self.message = "已在目标位姿"
            return
        self.exec_positions = positions
        self.exec_cumulative = cumulative
        self.exec_total = total
        self.exec_duration = min(6.0, max(0.45, total / MAX_JOINT_SPEED))
        self.exec_t0 = now
        self.exec_active = True
        self.exec_progress = 0.0
        self.message = "执行中"
        self.pending_execute = False

    @staticmethod
    def _interpolate(
        positions: list[list[float]],
        cumulative: list[float],
        distance: float,
    ) -> list[float]:
        for index in range(1, len(cumulative)):
            if cumulative[index] >= distance or index == len(cumulative) - 1:
                previous = cumulative[index - 1]
                span = cumulative[index] - previous
                ratio = 0.0 if span <= 0.0 else (distance - previous) / span
                ratio = min(1.0, max(0.0, ratio))
                return [
                    positions[index - 1][joint]
                    + (positions[index][joint] - positions[index - 1][joint]) * ratio
                    for joint in range(len(positions[index]))
                ]
        return list(positions[-1])

    def _advance(self, now: float) -> None:
        updated = False
        with self.lock:
            if not self.exec_active:
                return
            progress = min(1.0, (now - self.exec_t0) / self.exec_duration)
            eased = progress * progress * (3.0 - 2.0 * progress)
            self.q = self._interpolate(
                self.exec_positions, self.exec_cumulative, self.exec_total * eased
            )
            self.exec_progress = progress
            if progress >= 1.0:
                self.q = list(self.exec_positions[-1])
                self.exec_active = False
                self.exec_progress = 1.0
                self.message = "已到达目标位姿"
                self.plan_positions = []
                self.plan_path_points = []
            updated = True
        if updated:
            self._apply_q_to_data()
            self.tool_pose_cache = self._forward_tool(self.q)

    # ------------------------------------------------------------------
    # render loop
    # ------------------------------------------------------------------
    def _render_frame(self) -> None:
        with self.lock:
            q = list(self.q)
            path = list(self.plan_path_points)
            camera = self.camera_dict()
            target = list(self.target)
            yaw = self.yaw
            pitch = self.pitch
            obstacles = [dict(obstacle) for obstacle in self.obstacles]
            selected = self.selected_obstacle
        self.data.qpos[: len(q)] = q
        self._sync_marker(target, yaw, pitch)
        self._sync_obstacles(obstacles, selected)
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = camera["lookat"]
        self.camera.distance = camera["distance"]
        self.camera.azimuth = camera["azimuth"]
        self.camera.elevation = camera["elevation"]
        self.renderer.update_scene(self.data, camera=self.camera)
        if path:
            geom_count = self.renderer.scene.ngeom
            identity = np.eye(3, dtype=np.float64).flatten()
            for point in path:
                if geom_count >= self.renderer.scene.maxgeom:
                    break
                geom = self.renderer.scene.geoms[geom_count]
                mujoco.mjv_initGeom(
                    geom,
                    int(mujoco.mjtGeom.mjGEOM_SPHERE),
                    np.array([PATH_SPHERE_RADIUS, 0.0, 0.0]),
                    np.array(point, dtype=np.float64),
                    identity,
                    PATH_COLOR,
                )
                geom_count += 1
            self.renderer.scene.ngeom = geom_count
        image = self.renderer.render()
        payload = png_bytes(image)
        with self.frame_condition:
            self.frame_payload = payload
            self.frame_index += 1
            self.frame_condition.notify_all()

    def run(self) -> None:
        """Run the planning, animation, and rendering loop."""
        last_render = 0.0
        while self.running:
            now = time.monotonic()
            with self.lock:
                home_requested = self.home_requested
                self.home_requested = False
                execute_requested = self.pending_execute
                plan_due = self.plan_due
                version = self.target_version
                target = list(self.target)
                yaw = self.yaw
                pitch = self.pitch
                start = list(self.q)
                resolution = self.resolution_request
                self.resolution_request = None
            if resolution is not None and resolution != (self.frame_width, self.frame_height):
                width, height = resolution
                self.renderer.close()
                self.renderer = mujoco.Renderer(self.model, height, width)
                self.frame_width = width
                self.frame_height = height
                with self.lock:
                    self.message = f"渲染分辨率已切换：{width} × {height}"
            if home_requested:
                ok, message = self._plan_home(start)
                with self.lock:
                    self.plan_due = float("inf")
                    self.pending_execute = False
                    if ok:
                        self._start_execution(self.plan_positions, now)
                    else:
                        self.message = message
            elif execute_requested and self.plan_positions:
                with self.lock:
                    if (
                        self.plan_positions
                        and self.pending_execute
                        and version == self.target_version
                    ):
                        self.plan_due = float("inf")
                        self.pending_execute = False
                        self._start_execution(self.plan_positions, now)
            elif plan_due <= now:
                quat = tool_orientation(yaw, pitch)
                try:
                    ok, message = self._plan(start, target, quat)
                except Exception as error:  # noqa: BLE001 - surface any solver failure in the UI
                    ok, message = False, f"规划异常：{error}"
                    self.plan_info = {"ok": False, "status": "error", "steps": 0, "ms": 0.0}
                with self.lock:
                    if version != self.target_version:
                        # A newer target arrived while planning; keep the pending replan.
                        self.plan_positions = []
                        self.plan_path_points = []
                    elif ok:
                        self.plan_due = float("inf")
                        if self.pending_execute:
                            self.pending_execute = False
                            self._start_execution(self.plan_positions, now)
                    else:
                        self.plan_due = float("inf")
                        self.pending_execute = False
                        self.message = message
            self._advance(now)
            if self.clients > 0 and now - last_render >= FRAME_INTERVAL:
                self._render_frame()
                last_render = now
            time.sleep(0.01)

    def shutdown(self) -> None:
        """Stop the planning and rendering loop."""
        self.running = False


class ControlHandler(BaseHTTPRequestHandler):
    """Serve the control page, MJPEG frames, and the JSON control API."""

    server_version = "PiperControl/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> ControlApp:
        """Return the control application attached to this server."""
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress per-request logging to keep the console readable."""
        del format, args

    def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        """Serve the page, the status API, or the MJPEG stream."""
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/piper_control.html"):
            try:
                html = self.app.html_path.read_bytes()
            except OSError as error:
                self._send_json({"ok": False, "error": str(error)}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(html)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif path == "/api/status":
            self._send_json({"ok": True, **self.app.status()})
        elif path == "/stream.mjpg":
            self._serve_stream()
        else:
            self._send_json({"ok": False, "error": "not found"}, 404)

    def _serve_stream(self) -> None:
        app = self.app
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last_index = -1
        with app.lock:
            app.clients += 1
        with app.frame_condition:
            last_index = app.frame_index
        try:
            while app.running:
                with app.frame_condition:
                    while app.frame_index == last_index and app.running:
                        app.frame_condition.wait(0.25)
                    payload = app.frame_payload
                    last_index = app.frame_index
                if payload is None:
                    continue
                header = (
                    b"--frame\r\nContent-Type: image/png\r\nContent-Length: "
                    + str(len(payload)).encode("ascii")
                    + b"\r\n\r\n"
                )
                self.wfile.write(header + payload + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with app.lock:
                app.clients -= 1

    def do_POST(self) -> None:
        """Accept a JSON control request and apply it to the shared state."""
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"ok": False, "error": "invalid json"}, 400)
            return
        if not isinstance(payload, dict):
            self._send_json({"ok": False, "error": "invalid payload"}, 400)
            return
        if path == "/api/input":
            self.app.handle_input(payload)
        elif path == "/api/pick":
            self.app.handle_pick(float(payload.get("u", 0.5)), float(payload.get("v", 0.5)))
        elif path == "/api/press":
            result = self.app.handle_press(
                float(payload.get("u", 0.5)), float(payload.get("v", 0.5))
            )
            self._send_json({"ok": True, **result})
            return
        elif path == "/api/drag_obstacle":
            self.app.handle_drag_obstacle(
                float(payload.get("u", 0.5)), float(payload.get("v", 0.5))
            )
        elif path == "/api/target":
            self.app.handle_target(payload)
        elif path == "/api/command":
            self.app.handle_command(payload)
        else:
            self._send_json({"ok": False, "error": "not found"}, 404)
            return
        self._send_json({"ok": True})


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Serve the interactive Piper control page")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--assets-root", type=Path, help="Piper asset directory (URDF and meshes)")
    parser.add_argument("--urdf", type=Path, help="Piper URDF path")
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_FRAME_WIDTH,
        help="initial render width in pixels",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_FRAME_HEIGHT,
        help="initial render height in pixels",
    )
    parser.add_argument(
        "--robot-yaml",
        default="piper_gripper_center.yml",
        help="cuRobo robot YAML in this directory",
    )
    args = parser.parse_args()
    if not (
        MIN_FRAME_WIDTH <= args.width <= MAX_FRAME_WIDTH
        and MIN_FRAME_HEIGHT <= args.height <= MAX_FRAME_HEIGHT
    ):
        parser.error(
            f"render size must be between {MIN_FRAME_WIDTH}x{MIN_FRAME_HEIGHT} "
            f"and {MAX_FRAME_WIDTH}x{MAX_FRAME_HEIGHT}"
        )
    return args


def main() -> int:
    """Construct the app, start the HTTP server, and run the render loop."""
    args = parse_args()
    app = ControlApp(args)
    server = ThreadingHTTPServer((args.host, args.port), ControlHandler)
    server.daemon_threads = True
    server.app = app  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{args.host}:{args.port}/"
    print(f"Piper control page: {url}")
    print("按 Ctrl+C 结束。")
    if args.open:
        webbrowser.open(url)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\n正在退出…")
    finally:
        app.shutdown()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
