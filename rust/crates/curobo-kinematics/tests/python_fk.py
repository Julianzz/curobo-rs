# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the independent URDF forward-kinematics dump for the T10 tests.

Run from the repository root:

    python rust/crates/curobo-kinematics/tests/python_fk.py \
        rust/crates/curobo-kinematics/tests/expected/fk_dump.json

The dump is the expectation of `tests/fk_independent.rs` for UR10e and the G1
29dof humanoid. Link transforms come from yourdfpy, so they are the URDF's own
forward kinematics; the six G1 floating-base joints, which cuRobo models as extra
links, are composed analytically on top of the pelvis. Jacobian columns use the
joint-axis formula of `rust/tools/export_golden.py` and are cross-checked with a
1e-6 central difference of the same forward kinematics. Nothing here imports the
Rust implementation, so a matching mistake cannot hide in both sides.

Only the model's *topology* (link order, joint order, joint axes, tool frames,
mimic multipliers) is read from the committed `model_dump.json` of
`curobo-model`; every matrix is rebuilt from the URDF by yourdfpy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import yourdfpy

REPO_ROOT = Path(__file__).resolve().parents[4]
MODEL_DUMP = REPO_ROOT / "rust/crates/curobo-model/tests/expected/model_dump.json"
ASSETS_ROOT = REPO_ROOT / "curobo/content/assets"

#: cuRobo models the G1 floating base as extra links hanging off `base_link`:
#: `(joint name, cardinal axis, is prismatic)`, in chain order.
G1_FLOATING = [
    ("base_j_x", 0, True),
    ("base_j_y", 1, True),
    ("base_j_z", 2, True),
    ("base_j_xtheta", 0, False),
    ("base_j_ytheta", 1, False),
    ("base_j_ztheta", 2, False),
]

ROBOTS = {
    "ur10e": {"config": "ur10e.yml", "floating": []},
    "unitree_g1_29dof": {"config": "unitree_g1_29dof.yml", "floating": G1_FLOATING},
}

UNIT = (
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
)
FD_STEP = 1.0e-6
FD_TOLERANCE = 1.0e-7
CONSISTENCY_TOLERANCE = 1.0e-9
SEED = 20261121
CONFIGS = ("zero", "pattern", "noise")


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """Right-handed rotation of `angle` about a cardinal axis."""
    sine, cosine = math.sin(angle), math.cos(angle)
    if axis == 0:
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]], dtype=np.float64
        )
    if axis == 1:
        return np.array(
            [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]], dtype=np.float64
        )
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    """`wxyz` quaternion of a rotation, canonicalized to nonnegative `w`."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        scale = 2.0 * math.sqrt(trace + 1.0)
        quaternion = np.array(
            [
                0.25 * scale,
                (m[2, 1] - m[1, 2]) / scale,
                (m[0, 2] - m[2, 0]) / scale,
                (m[1, 0] - m[0, 1]) / scale,
            ]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        quaternion = np.array(
            [
                (m[2, 1] - m[1, 2]) / scale,
                0.25 * scale,
                (m[0, 1] + m[1, 0]) / scale,
                (m[0, 2] + m[2, 0]) / scale,
            ]
        )
    elif m[1, 1] > m[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        quaternion = np.array(
            [
                (m[0, 2] - m[2, 0]) / scale,
                (m[0, 1] + m[1, 0]) / scale,
                0.25 * scale,
                (m[1, 2] + m[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        quaternion = np.array(
            [
                (m[1, 0] - m[0, 1]) / scale,
                (m[0, 2] + m[2, 0]) / scale,
                (m[1, 2] + m[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    quaternion = quaternion / np.linalg.norm(quaternion)
    return -quaternion if quaternion[0] < 0.0 else quaternion


def rotvec(rotation: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation; zero for a negligible rotation."""
    quaternion = quat_wxyz(rotation)
    vector = quaternion[1:]
    sine = float(np.linalg.norm(vector))
    if sine < 1.0e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(sine, float(quaternion[0]))
    return vector * (angle / sine)


def ancestors(link_map: list[int], link: int) -> set[int]:
    """Tree indices from the base link to `link`, inclusive."""
    chain = {link}
    current = link
    while link_map[current] != current:
        current = link_map[current]
        chain.add(current)
    return chain


def solve_configurations(dof: int) -> np.ndarray:
    """Three deterministic configurations: zero, a smooth pattern, seeded noise."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 43]))
    zero = np.zeros(dof, dtype=np.float64)
    pattern = np.array([0.3 * math.sin(1.7 * index + 0.4) for index in range(dof)])
    noise = 0.35 * rng.standard_normal(dof)
    return np.stack((zero, pattern, noise), axis=0)


class Robot:
    """Forward kinematics of one model, evaluated from the URDF."""

    def __init__(self, name: str, spec: dict[str, Any], model: dict[str, Any]) -> None:
        self.name = name
        self.floating = spec["floating"]
        self.floating_names = [step[0] for step in self.floating]
        self.joint_names: list[str] = list(model["joint_names"])
        self.link_names: list[str] = list(model["links"])
        self.tool_frames: list[str] = list(model["tool_frames"])
        self.tool_map: list[int] = [int(value) for value in model["tool_frame_map"]]
        self.link_map: list[int] = [int(value) for value in model["link_map"]]
        self.joint_map: list[int] = [int(value) for value in model["joint_map"]]
        self.joint_types: list[int] = [int(value) for value in model["joint_map_type"]]
        self.multipliers: list[float] = [
            float(entry[0]) for entry in model["joint_offset_map"]
        ]
        self.dof = len(self.joint_names)
        self.urdf = yourdfpy.URDF.load(
            str(ASSETS_ROOT / spec["urdf"]),
            load_meshes=False,
            build_scene_graph=True,
            build_collision_scene_graph=False,
        )
        # Model link driving each joint (a mimic link shares its driver's joint).
        self.joint_link: dict[int, int] = {}
        for link, joint in enumerate(self.joint_map):
            if joint >= 0 and joint not in self.joint_link:
                self.joint_link[joint] = link
        self.axis: dict[int, int] = {}
        self.prismatic: dict[int, bool] = {}
        for link, joint in enumerate(self.joint_map):
            if joint < 0:
                continue
            kind = self.joint_types[link]
            self.axis[joint] = kind % 3
            self.prismatic[joint] = kind < 3
        for joint, index, prismatic in self.floating:
            self.prismatic[self.joint_names.index(joint)] = prismatic
            self.axis[self.joint_names.index(joint)] = index
        self.urdf_links = set(self.urdf.link_map)
        extra_links = [link for link in self.link_names if link not in self.urdf_links]
        expected = {name.replace("base_j_", "base_link_", 1) for name in self.floating_names}
        if set(extra_links) != expected:
            raise AssertionError(
                f"{name}: model extra links {extra_links} are not the floating chain {expected}"
            )

    def transforms(self, values: dict[str, float]) -> tuple[dict[int, np.ndarray], list[tuple[np.ndarray, np.ndarray, bool]]]:
        """Link transforms in the base frame plus the floating-joint frames."""
        configuration = np.array(
            [values.get(joint.name, 0.0) for joint in self.urdf.actuated_joints],
            dtype=np.float64,
        )
        self.urdf.update_cfg(configuration)
        root = np.eye(4)
        floating: list[tuple[np.ndarray, np.ndarray, bool]] = []
        chain: dict[str, np.ndarray] = {}
        for joint, axis, prismatic in self.floating:
            origin = root[:3, 3].copy()
            direction = root[:3, :3] @ UNIT[axis]
            floating.append((origin, direction, prismatic))
            motion = np.eye(4)
            if prismatic:
                motion[:3, 3] = UNIT[axis] * values[joint]
            else:
                motion[:3, :3] = axis_rotation(axis, values[joint])
            root = root @ motion
            chain[joint.replace("base_j_", "base_link_", 1)] = root.copy()
        # Only the subtree below the floating chain moves with it; links above
        # it (the URDF `base_link`) stay fixed in the base frame.
        pelvis = self.link_names.index("pelvis") if self.floating else None
        link_transforms: dict[int, np.ndarray] = {}
        for index, link in enumerate(self.link_names):
            if link in chain:
                link_transforms[index] = chain[link]
            elif pelvis is not None and pelvis in ancestors(self.link_map, index):
                link_transforms[index] = root @ np.asarray(
                    self.urdf.get_transform(link, "pelvis")
                )
            else:
                link_transforms[index] = np.asarray(
                    self.urdf.get_transform(link, "base_link")
                )
        return link_transforms, floating

    def tool_matrices(self, values: dict[str, float]) -> list[np.ndarray]:
        link_transforms, _ = self.transforms(values)
        return [link_transforms[link] for link in self.tool_map]

    def jacobians(self, values: dict[str, float]) -> np.ndarray:
        link_transforms, floating = self.transforms(values)
        out = np.zeros((len(self.tool_frames), 6, self.dof), dtype=np.float64)
        for tool, link in enumerate(self.tool_map):
            end = link_transforms[link][:3, 3]
            chain = ancestors(self.link_map, link)
            for joint in range(self.dof):
                owner = self.joint_link[joint]
                if owner not in chain:
                    continue
                if self.joint_names[joint] in self.floating_names:
                    step = self.floating_names.index(self.joint_names[joint])
                    origin, direction, prismatic = floating[step]
                else:
                    direction = link_transforms[owner][:3, :3] @ UNIT[self.axis[joint]]
                    origin = link_transforms[owner][:3, 3]
                    prismatic = self.prismatic[joint]
                direction = direction * self.multipliers[owner]
                if prismatic:
                    out[tool, :3, joint] = direction
                else:
                    out[tool, :3, joint] = np.cross(direction, end - origin)
                    out[tool, 3:, joint] = direction
        return out


def pack(array: np.ndarray) -> dict[str, Any]:
    """A tensor as an explicit shape plus a flat `float32` row-major buffer."""
    values = np.asarray(array, dtype=np.float32)
    return {"shape": list(values.shape), "data": values.reshape(-1).tolist()}


def build(name: str, spec: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    robot = Robot(name, spec, model)
    configurations = solve_configurations(robot.dof)
    rows = len(configurations)

    link_position = np.zeros((rows, len(robot.link_names), 3), dtype=np.float64)
    link_quaternion = np.zeros((rows, len(robot.link_names), 4), dtype=np.float64)
    tool_position = np.zeros((rows, len(robot.tool_frames), 3), dtype=np.float64)
    tool_quaternion = np.zeros((rows, len(robot.tool_frames), 4), dtype=np.float64)
    jacobian = np.zeros((rows, len(robot.tool_frames), 6, robot.dof), dtype=np.float64)
    finite_difference_error = 0.0
    composition_error = 0.0

    for row, configuration in enumerate(configurations):
        values = {
            joint: float(value) for joint, value in zip(robot.joint_names, configuration)
        }
        link_transforms, _ = robot.transforms(values)
        for index in range(len(robot.link_names)):
            matrix = link_transforms[index]
            link_position[row, index] = matrix[:3, 3]
            link_quaternion[row, index] = quat_wxyz(matrix[:3, :3])
        for tool, link in enumerate(robot.tool_map):
            matrix = link_transforms[link]
            tool_position[row, tool] = matrix[:3, 3]
            tool_quaternion[row, tool] = quat_wxyz(matrix[:3, :3])
        jacobian[row] = robot.jacobians(values)

        if robot.floating:
            pelvis = robot.link_names.index("pelvis")
            for index, link in enumerate(robot.link_names):
                if link not in robot.urdf_links:
                    continue
                if pelvis not in ancestors(robot.link_map, index):
                    continue
                direct = np.asarray(robot.urdf.get_transform(link, "base_link"))
                composed = np.asarray(
                    robot.urdf.get_transform("pelvis", "base_link")
                ) @ np.asarray(robot.urdf.get_transform(link, "pelvis"))
                composition_error = max(
                    composition_error, float(np.max(np.abs(direct - composed)))
                )
        for joint in range(robot.dof):
            for direction in (+1.0, -1.0):
                shifted = configuration.copy()
                shifted[joint] += direction * FD_STEP
                values_shifted = {
                    joint_name: float(value)
                    for joint_name, value in zip(robot.joint_names, shifted)
                }
                if direction > 0.0:
                    plus = robot.tool_matrices(values_shifted)
                else:
                    minus = robot.tool_matrices(values_shifted)
            for tool in range(len(robot.tool_frames)):
                numeric = np.zeros(6)
                numeric[:3] = (plus[tool][:3, 3] - minus[tool][:3, 3]) / (2.0 * FD_STEP)
                numeric[3:] = rotvec(
                    plus[tool][:3, :3] @ minus[tool][:3, :3].T
                ) / (2.0 * FD_STEP)
                finite_difference_error = max(
                    finite_difference_error,
                    float(np.max(np.abs(numeric - jacobian[row, tool, :, joint]))),
                )
    if finite_difference_error > FD_TOLERANCE:
        raise AssertionError(
            f"{name}: analytic jacobian differs from central difference by "
            f"{finite_difference_error} > {FD_TOLERANCE}"
        )
    if composition_error > CONSISTENCY_TOLERANCE:
        raise AssertionError(
            f"{name}: pelvis-rooted transforms differ from the URDF chain by "
            f"{composition_error} > {CONSISTENCY_TOLERANCE}"
        )

    return {
        "urdf": str(Path(spec["urdf"])),
        "joint_names": robot.joint_names,
        "link_names": robot.link_names,
        "tool_frames": robot.tool_frames,
        "configs": list(CONFIGS),
        "q": pack(configurations),
        "link_position": pack(link_position),
        "link_quaternion": pack(link_quaternion),
        "tool_position": pack(tool_position),
        "tool_quaternion": pack(tool_quaternion),
        "jacobian": pack(jacobian),
        "checks": {
            "max_finite_difference_error": finite_difference_error,
            "max_pelvis_composition_error": composition_error,
            "finite_difference_step": FD_STEP,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination json file")
    args = parser.parse_args()

    model_dump = json.loads(MODEL_DUMP.read_text())
    robots = {}
    for name, spec in ROBOTS.items():
        robot_cfg = yaml.safe_load(
            (REPO_ROOT / "curobo/content/configs/robot" / spec["config"]).read_text()
        )
        node = robot_cfg.get("robot_cfg", robot_cfg)
        urdf_path = node["kinematics"]["urdf_path"]
        robots[name] = build(name, {**spec, "urdf": urdf_path}, model_dump[name])
        checks = robots[name]["checks"]
        print(
            f"{name}: dof {len(robots[name]['joint_names'])}, "
            f"links {len(robots[name]['link_names'])}, "
            f"tools {len(robots[name]['tool_frames'])}, "
            f"fd error {checks['max_finite_difference_error']:.3e}, "
            f"pelvis error {checks['max_pelvis_composition_error']:.3e}"
        )

    dump = {
        "generator": "rust/crates/curobo-kinematics/tests/python_fk.py",
        "method": (
            "yourdfpy URDF forward kinematics (float64); G1 floating base composed "
            "analytically from the cuRobo extra links; analytic joint-axis Jacobian "
            "validated against a 1e-6 central difference"
        ),
        "tolerance": {"atol": 1e-5, "rtol": 1e-5},
        "quaternion_layout": "wxyz, canonical nonnegative w",
        "jacobian_row_order": [
            "linear_x",
            "linear_y",
            "linear_z",
            "angular_x",
            "angular_y",
            "angular_z",
        ],
        "seed": SEED,
        "robots": robots,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dump, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
