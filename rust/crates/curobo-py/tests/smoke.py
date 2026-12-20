# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# ─── How to run ──────────────────────────────────────────────────────────────
# maturin develop -m rust/crates/curobo-py/Cargo.toml
# CUROBO_PY_NO_FEATURE_LIB=/absolute/path/to/no-feature/curobo_py.so \
#   uv run rust/crates/curobo-py/tests/smoke.py
# ─────────────────────────────────────────────────────────────────────────────

import importlib.util
import math
import os
import struct
from pathlib import Path

import curobo_py


def main() -> None:
    """Exercise the shipped Python entry points and their boundary errors."""
    repo = Path(__file__).resolve().parents[4]
    robot_yaml = repo / "curobo/content/configs/robot/franka.yml"
    assets_root = repo / "curobo/content/assets"
    defaults_file = repo / "rust/fixtures/artifacts/franka/default_joint_position.f32"
    assert robot_yaml.is_file() and assets_root.is_dir() and defaults_file.is_file()

    payload = defaults_file.read_bytes()
    assert len(payload) % 4 == 0
    joints = list(struct.unpack(f"<{len(payload) // 4}f", payload))
    assert all(math.isfinite(value) for value in joints)

    assert curobo_py.version()
    robot = curobo_py.Robot(str(robot_yaml), str(assets_root))
    assert len(robot.joint_names) == len(joints)
    assert robot.tool_frames

    frame = robot.tool_frames[0]
    target = robot.forward(joints)[frame]
    assert len(target) == 7
    assert all(math.isfinite(value) for value in target)

    solution = robot.solve_ik(frame, target, seed=joints)
    assert solution.success
    assert solution.positions == solution.positions
    assert len(solution.positions) == len(joints)
    assert solution.joint_names == robot.joint_names
    roundtrip = robot.forward(solution.positions)[frame]
    assert all(abs(a - b) < 0.02 for a, b in zip(target[:3], roundtrip[:3]))
    quaternion_dot = sum(a * b for a, b in zip(target[3:], roundtrip[3:]))
    assert abs(quaternion_dot) > 0.995

    try:
        robot.forward([*joints, 0.0])
    except ValueError as error:
        assert "invalid joint state" in str(error)
    else:
        raise AssertionError("mismatched joint count did not raise")

    try:
        robot.forward([math.inf] * len(joints))
    except ValueError as error:
        assert "non-finite" in str(error)
    else:
        raise AssertionError("non-finite joint position did not raise")

    try:
        robot.forward(["bad"] * len(joints))
    except TypeError as error:
        assert str(error)
    else:
        raise AssertionError("non-numeric joint position did not raise")

    scene = curobo_py.Scene()
    scene.add_cuboid("table", [0.0, 0.0, -0.2, 1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 0.1])
    assert len(scene) == 1
    robot.update_scene(scene)

    planner = curobo_py.Planner(robot)
    planner.update_scene(scene)
    goal = list(joints)
    goal[0] += 0.05
    plan = planner.plan_cspace(joints, goal)
    assert plan.success
    assert plan.positions
    assert plan.joint_names == robot.joint_names

    mapper = curobo_py.Mapper([8, 8, 8])
    checkpoint = mapper.checkpoint()
    mapper.restore(checkpoint)
    assert mapper.integrated_frames == 0
    assert len(mapper.compute_esdf()) > 0

    no_feature_lib = os.environ.get("CUROBO_PY_NO_FEATURE_LIB")
    assert no_feature_lib is not None, "set CUROBO_PY_NO_FEATURE_LIB to a no-feature cdylib"
    spec = importlib.util.spec_from_file_location("curobo_py._native", Path(no_feature_lib))
    assert spec is not None and spec.loader is not None
    try:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    except ImportError as error:
        assert "PyInit__native" in str(error)
    else:
        raise AssertionError("extension built without the python feature imported")


if __name__ == "__main__":
    main()
