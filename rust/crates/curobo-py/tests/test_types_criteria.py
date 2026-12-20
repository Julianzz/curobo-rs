# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import dataclasses
import enum
import inspect
import json
import math
import os
import subprocess
import sys
import types as pytypes
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from curobo_py import types as curobo_types
from curobo_py.types import (
    CameraObservation,
    ContentPath,
    ControlSpace,
    DeviceCfg,
    JointState,
    LidarObservation,
    Pose,
    PoseErrorFrame,
    SplineLayout,
    SplineTrajectory,
    TimeOptTiming,
    ToolPose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget,
    ToolVelocityLimitCriteria,
    UniformTiming,
)

_MISSING = object()
_HAS_FACTORY = getattr(dataclasses, "_HAS_DEFAULT_FACTORY", object())
_EMPTY = inspect.Parameter.empty

_T8_CLASS_NAMES = (
    "ToolPoseCriteria",
    "PoseErrorFrame",
    "ToolRelativeTransformTarget",
    "ToolRelativeTransformCriteria",
    "ToolVelocityLimitCriteria",
    "CameraObservation",
    "LidarObservation",
    "SplineLayout",
    "SplineTrajectory",
    "UniformTiming",
    "TimeOptTiming",
    "ContentPath",
)


@contextlib.contextmanager
def _without_torch():
    saved = sys.modules.pop("torch", _MISSING)
    try:
        yield
    finally:
        if saved is not _MISSING:
            sys.modules["torch"] = saved


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __str__(self) -> str:
        return f"torch.{self.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


class _FakeTensor:
    def __init__(
        self,
        array: object,
        *,
        device: str = "cpu",
        dtype: str = "float32",
        requires_grad: bool = False,
    ):
        self._array = (
            array if isinstance(array, np.ndarray) else np.asarray(array)
        )
        self.device = device
        self.dtype = _FakeDType(dtype) if isinstance(dtype, str) else dtype
        self.requires_grad = requires_grad

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    @property
    def ndim(self) -> int:
        return self._array.ndim

    @property
    def size(self) -> int:
        return int(self._array.size)

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(
            self._array,
            device=self.device,
            dtype=self.dtype,
            requires_grad=False,
        )

    def numpy(self) -> np.ndarray:
        return self._array

    def contiguous(self) -> "_FakeTensor":
        if self._array.flags.c_contiguous:
            return self
        return _FakeTensor(
            np.ascontiguousarray(self._array),
            device=self.device,
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(
            self._array.copy(),
            device=self.device,
            dtype=self.dtype,
            requires_grad=self.requires_grad,
        )

    def copy_(self, source: Any) -> "_FakeTensor":
        source_array = source.numpy() if hasattr(source, "numpy") else np.asarray(source)
        self._array[...] = source_array
        return self

    def to(self, *, device: Any = None, dtype: Any = None) -> "_FakeTensor":
        array = self._array
        name = self.dtype.name
        if dtype is not None:
            name = (
                dtype.name
                if isinstance(dtype, _FakeDType)
                else str(dtype).replace("torch.", "")
            )
            if name == "float32":
                array = array.astype(np.float32, copy=False)
            elif name == "int32":
                array = array.astype(np.int32, copy=False)
            elif name == "uint8":
                array = array.astype(np.uint8, copy=False)
        return _FakeTensor(
            array,
            device=self.device if device is None else str(device),
            dtype=name,
            requires_grad=self.requires_grad,
        )


def _fake_torch_module() -> pytypes.ModuleType:
    module = pytypes.ModuleType("torch")
    module.Tensor = _FakeTensor
    module.float32 = _FakeDType("float32")
    module.int32 = _FakeDType("int32")
    module.uint8 = _FakeDType("uint8")

    def from_numpy(array: Any) -> _FakeTensor:
        arr = np.array(array, copy=False)
        return _FakeTensor(arr, dtype=arr.dtype.name)

    module.from_numpy = from_numpy
    module.is_tensor = lambda value: isinstance(value, _FakeTensor)
    return module


@contextlib.contextmanager
def _with_fake_torch():
    saved = sys.modules.get("torch", _MISSING)
    sys.modules["torch"] = _fake_torch_module()
    try:
        yield sys.modules["torch"]
    finally:
        if saved is _MISSING:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


@contextlib.contextmanager
def _patched_content_path_helpers(robot: Any, assets: Any, scene: Any):
    content = __import__("curobo_py.content", fromlist=["_"])
    names = ("get_robot_configs_path", "get_assets_path", "get_scene_configs_path")
    saved = {name: getattr(content, name) for name in names}
    content.get_robot_configs_path = lambda: robot
    content.get_assets_path = lambda: assets
    content.get_scene_configs_path = lambda: scene
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(content, name, value)


def _f32(values: Any) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _assert_raises_value(test: unittest.TestCase, call: Any, fragment: str | None = None) -> None:
    with test.assertRaises(ValueError) as ctx:
        call()
    test.assertIs(type(ctx.exception), ValueError)
    if fragment is not None:
        test.assertIn(fragment, str(ctx.exception))


def _clock_q(angle_rad: float) -> list[float]:
    half = angle_rad / 2.0
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


class PoseErrorFrameTests(unittest.TestCase):
    def test_enum_values_and_membership(self) -> None:
        self.assertTrue(issubclass(PoseErrorFrame, enum.IntEnum))
        self.assertEqual(int(PoseErrorFrame.WORLD), 0)
        self.assertEqual(int(PoseErrorFrame.GOAL), 1)
        self.assertEqual(PoseErrorFrame.WORLD.name, "WORLD")
        self.assertEqual(PoseErrorFrame.GOAL.name, "GOAL")
        self.assertEqual(list(PoseErrorFrame), [PoseErrorFrame.WORLD, PoseErrorFrame.GOAL])
        with self.assertRaises(ValueError):
            PoseErrorFrame(2)


class ToolPoseCriteriaTests(unittest.TestCase):
    def test_defaults_and_canonical_tensors(self) -> None:
        crit = ToolPoseCriteria()
        np.testing.assert_array_equal(crit.terminal_position_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(crit.terminal_rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(crit.path_position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(crit.path_rotation_projector, _f32(np.zeros((3, 3))))
        for name in (
            "terminal_position_axis_scale",
            "terminal_rotation_axis_scale",
            "path_position_axis_scale",
            "path_rotation_axis_scale",
        ):
            np.testing.assert_array_equal(getattr(crit, name), _f32([1.0, 1.0, 1.0]))
        for name in ("terminal_tolerance", "path_tolerance"):
            np.testing.assert_array_equal(getattr(crit, name), _f32([0.0, 0.0]))
        for name in ("enforce_path_tolerance", "enforce_terminal_tolerance"):
            self.assertEqual(getattr(crit, name).shape, ())
            self.assertEqual(float(getattr(crit, name)), 0.0)
        self.assertEqual(crit.error_frame.shape, ())
        self.assertEqual(crit.error_frame.dtype, np.int32)
        self.assertEqual(int(crit.error_frame), int(PoseErrorFrame.WORLD))
        self.assertEqual(crit.device_cfg, DeviceCfg())
        for name in crit.tensor_field_names():
            value = getattr(crit, name)
            if name != "error_frame":
                self.assertEqual(value.dtype, np.float32)

    def test_tensor_field_names(self) -> None:
        self.assertEqual(
            ToolPoseCriteria.tensor_field_names(),
            (
                "terminal_position_projector",
                "terminal_rotation_projector",
                "path_position_projector",
                "path_rotation_projector",
                "terminal_position_axis_scale",
                "terminal_rotation_axis_scale",
                "path_position_axis_scale",
                "path_rotation_axis_scale",
                "terminal_tolerance",
                "path_tolerance",
                "enforce_path_tolerance",
                "enforce_terminal_tolerance",
                "error_frame",
            ),
        )

    def test_static_constructors(self) -> None:
        pose = ToolPoseCriteria.track_pose(
            xyz=(2.0, 0.0, 3.0), rpy=(1.0, 2.0, 0.0), non_terminal_scale=0.5
        )
        np.testing.assert_array_equal(
            pose.terminal_position_projector, _f32(np.diag([1.0, 0.0, 1.0]))
        )
        np.testing.assert_array_equal(
            pose.terminal_rotation_projector, _f32(np.diag([1.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(
            pose.path_position_projector, _f32(np.diag([1.0, 0.0, 1.0]))
        )
        np.testing.assert_array_equal(
            pose.path_rotation_projector, _f32(np.diag([1.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(
            pose.terminal_position_axis_scale, _f32([2.0, 1.0, 3.0])
        )
        np.testing.assert_array_equal(
            pose.terminal_rotation_axis_scale, _f32([1.0, 2.0, 1.0])
        )
        np.testing.assert_array_equal(
            pose.path_position_axis_scale, _f32([1.0, 1.0, 1.5])
        )
        np.testing.assert_array_equal(
            pose.path_rotation_axis_scale, _f32([0.5, 1.0, 1.0])
        )
        self.assertEqual(int(pose.error_frame), int(PoseErrorFrame.WORLD))
        alias = ToolPoseCriteria.track_position_and_orientation(
            xyz=(2.0, 0.0, 3.0), rpy=(1.0, 2.0, 0.0), non_terminal_scale=0.5
        )
        for name in pose.tensor_field_names():
            np.testing.assert_array_equal(getattr(alias, name), getattr(pose, name))

        position = ToolPoseCriteria.track_position(xyz=(1.0, 1.0, 0.0))
        np.testing.assert_array_equal(
            position.terminal_position_projector, _f32(np.diag([1.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(position.terminal_rotation_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(position.path_position_projector, _f32(np.diag([1.0, 1.0, 0.0])))
        np.testing.assert_array_equal(position.path_rotation_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(position.terminal_position_axis_scale, _f32([1.0, 1.0, 1.0]))
        self.assertEqual(int(position.error_frame), int(PoseErrorFrame.WORLD))

        orientation = ToolPoseCriteria.track_orientation(
            rpy=(0.001, 0.001, 0.001), non_terminal_scale=2.0
        )
        np.testing.assert_array_equal(orientation.terminal_position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(orientation.terminal_rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(orientation.path_position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(orientation.path_rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(
            orientation.terminal_rotation_axis_scale, _f32([0.001, 0.001, 0.001])
        )
        np.testing.assert_array_equal(
            orientation.path_rotation_axis_scale, _f32([0.002, 0.002, 0.002])
        )
        self.assertEqual(int(orientation.error_frame), int(PoseErrorFrame.WORLD))

        default_line = ToolPoseCriteria.linear_motion()
        np.testing.assert_array_equal(default_line.terminal_position_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(default_line.terminal_rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(
            default_line.path_position_projector, _f32(np.diag([1.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(default_line.path_rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(
            default_line.path_position_axis_scale, _f32([1.0, 1.0, 1.0])
        )
        self.assertEqual(int(default_line.error_frame), int(PoseErrorFrame.GOAL))

        x_line = ToolPoseCriteria.linear_motion(axis="x", project_distance_to_goal=True)
        np.testing.assert_array_equal(
            x_line.path_position_projector, _f32(np.diag([0.0, 1.0, 1.0]))
        )
        self.assertEqual(int(x_line.error_frame), int(PoseErrorFrame.GOAL))

        free = ToolPoseCriteria.linear_motion(
            direction=(1.0, 0.0, 0.0),
            rotation_axis="z",
            non_terminal_scale=0.0,
            error_frame=PoseErrorFrame.WORLD,
        )
        np.testing.assert_array_equal(free.path_position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(free.path_rotation_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(free.path_position_axis_scale, _f32([1.0, 1.0, 1.0]))
        self.assertEqual(int(free.error_frame), int(PoseErrorFrame.WORLD))

        limited_free = ToolPoseCriteria.linear_motion(
            direction=(1.0, 0.0, 0.0),
            rotation_axis="z",
            non_terminal_scale=0.5,
            error_frame=PoseErrorFrame.WORLD,
        )
        np.testing.assert_array_equal(
            limited_free.path_position_projector, _f32(np.diag([0.0, 1.0, 1.0]))
        )
        np.testing.assert_array_equal(
            limited_free.path_rotation_projector, _f32(np.diag([1.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(
            limited_free.path_position_axis_scale, _f32([0.5, 0.5, 0.5])
        )

        disabled = ToolPoseCriteria.disabled()
        for name in (
            "terminal_position_projector",
            "terminal_rotation_projector",
            "path_position_projector",
            "path_rotation_projector",
        ):
            np.testing.assert_array_equal(getattr(disabled, name), _f32(np.zeros((3, 3))))
        self.assertEqual(int(disabled.error_frame), int(PoseErrorFrame.WORLD))

    def test_legacy_init_vars(self) -> None:
        legacy = ToolPoseCriteria(
            terminal_pose_axes_weight_factor=(1.0, 0.0, 2.0, 0.0, 3.0, 0.0),
            non_terminal_pose_axes_weight_factor=(0.0, 4.0, 0.0, 5.0, 0.0, 0.0),
            terminal_pose_convergence_tolerance=(0.01, 0.02),
            non_terminal_pose_convergence_tolerance=(0.03, 0.04),
            project_distance_to_goal=True,
        )
        np.testing.assert_array_equal(
            legacy.terminal_position_projector, _f32(np.diag([1.0, 0.0, 1.0]))
        )
        np.testing.assert_array_equal(
            legacy.terminal_rotation_projector, _f32(np.diag([0.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(
            legacy.terminal_position_axis_scale, _f32([1.0, 1.0, 2.0])
        )
        np.testing.assert_array_equal(
            legacy.terminal_rotation_axis_scale, _f32([1.0, 3.0, 1.0])
        )
        np.testing.assert_array_equal(
            legacy.path_position_projector, _f32(np.diag([0.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(
            legacy.path_rotation_projector, _f32(np.diag([1.0, 0.0, 0.0]))
        )
        np.testing.assert_array_equal(
            legacy.path_position_axis_scale, _f32([1.0, 4.0, 1.0])
        )
        np.testing.assert_array_equal(
            legacy.path_rotation_axis_scale, _f32([5.0, 1.0, 1.0])
        )
        np.testing.assert_array_equal(legacy.terminal_tolerance, _f32([0.01, 0.02]))
        np.testing.assert_array_equal(legacy.path_tolerance, _f32([0.03, 0.04]))
        self.assertEqual(int(legacy.error_frame), int(PoseErrorFrame.GOAL))

        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                terminal_position_projector=np.eye(3, dtype=np.float32),
                terminal_pose_axes_weight_factor=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            ),
            "cannot be combined",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                path_rotation_projector=np.eye(3, dtype=np.float32),
                non_terminal_pose_axes_weight_factor=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            ),
            "cannot be combined",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                terminal_tolerance=(0.1, 0.2),
                terminal_pose_convergence_tolerance=(0.1, 0.2),
            ),
            "cannot be combined",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                path_tolerance=(0.1, 0.2),
                non_terminal_pose_convergence_tolerance=(0.1, 0.2),
            ),
            "cannot be combined",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                error_frame=PoseErrorFrame.WORLD, project_distance_to_goal=True
            ),
            "cannot be combined",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(project_distance_to_goal=2),
            "must be boolean",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(terminal_pose_axes_weight_factor=(1.0, -1.0, 1.0, 1.0, 1.0, 1.0)),
            "nonnegative",
        )

    def test_copy_clone_path_constraint_and_to(self) -> None:
        source = ToolPoseCriteria(
            path_position_projector=np.eye(3, dtype=np.float32),
            path_rotation_projector=np.diag(_f32([1.0, 1.0, 0.0])),
            path_position_axis_scale=_f32([2.0, 2.0, 2.0]),
            path_rotation_axis_scale=_f32([3.0, 3.0, 3.0]),
            path_tolerance=_f32([0.1, 0.2]),
            enforce_path_tolerance=True,
            error_frame=PoseErrorFrame.GOAL,
        )
        cloned = source.clone()
        self.assertIsNot(cloned, source)
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(cloned, name), getattr(source, name))
        self.assertFalse(
            np.shares_memory(cloned.terminal_position_projector, source.terminal_position_projector)
        )
        cloned.path_position_projector[0, 0] = 0.0
        np.testing.assert_array_equal(source.path_position_projector, _f32(np.eye(3)))

        target = ToolPoseCriteria()
        addresses = {
            name: getattr(target, name) for name in target.tensor_field_names()
        }
        returned = target.copy_(source)
        self.assertIs(returned, target)
        for name in target.tensor_field_names():
            self.assertIs(getattr(target, name), addresses[name])
            np.testing.assert_array_equal(getattr(target, name), getattr(source, name))

        as_path = source.as_path_constraint()
        for terminal_name, path_name in (
            ("terminal_position_projector", "path_position_projector"),
            ("terminal_rotation_projector", "path_rotation_projector"),
            ("terminal_position_axis_scale", "path_position_axis_scale"),
            ("terminal_rotation_axis_scale", "path_rotation_axis_scale"),
            ("terminal_tolerance", "path_tolerance"),
        ):
            np.testing.assert_array_equal(
                getattr(as_path, terminal_name), getattr(source, path_name)
            )
            np.testing.assert_array_equal(
                getattr(as_path, path_name), getattr(source, path_name)
            )
        self.assertEqual(float(as_path.enforce_terminal_tolerance), 1.0)
        self.assertEqual(float(as_path.enforce_path_tolerance), 1.0)
        self.assertEqual(int(as_path.error_frame), int(PoseErrorFrame.GOAL))

        path_target = ToolPoseCriteria(
            terminal_position_projector=_f32(np.zeros((3, 3))),
            terminal_tolerance=_f32([0.5, 0.5]),
            enforce_terminal_tolerance=False,
        )
        terminal_address = path_target.terminal_position_projector
        path_address = path_target.path_position_projector
        returned_path = path_target.copy_path_constraint_(source)
        self.assertIs(returned_path, path_target)
        self.assertIs(path_target.terminal_position_projector, terminal_address)
        self.assertIs(path_target.path_position_projector, path_address)
        np.testing.assert_array_equal(
            path_target.terminal_position_projector, source.path_position_projector
        )
        np.testing.assert_array_equal(
            path_target.path_position_projector, source.path_position_projector
        )
        np.testing.assert_array_equal(path_target.terminal_tolerance, source.path_tolerance)
        np.testing.assert_array_equal(path_target.path_tolerance, source.path_tolerance)
        self.assertEqual(float(path_target.enforce_terminal_tolerance), 1.0)
        self.assertEqual(float(path_target.enforce_path_tolerance), 1.0)
        self.assertEqual(int(path_target.error_frame), int(PoseErrorFrame.GOAL))

        self.assertIs(source.to(DeviceCfg()), source)
        moved = source.to(DeviceCfg(device="metal"))
        self.assertEqual(moved.device_cfg.device, "metal")
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(moved, name), getattr(source, name))
        _assert_raises_value(self, lambda: source.to("cpu"))

        _assert_raises_value(
            self,
            lambda: source.copy_(ToolPoseCriteria(device_cfg=DeviceCfg(device="metal"))),
            "device_cfg mismatch",
        )
        _assert_raises_value(
            self,
            lambda: source.copy_path_constraint_(
                ToolPoseCriteria(device_cfg=DeviceCfg(device="metal"))
            ),
            "device_cfg mismatch",
        )

    def test_malformed_inputs_raise_value_error(self) -> None:
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(terminal_position_projector=np.zeros((3, 4), dtype=np.float32)),
            "must have shape",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                terminal_position_projector=_f32([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            ),
            "must be symmetric",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                terminal_position_projector=_f32([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
            ),
            "must be idempotent",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(
                terminal_position_projector=_f32(
                    [[1.0, 0.0, 0.0], [0.0, float("nan"), 0.0], [0.0, 0.0, 1.0]]
                )
            ),
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(terminal_position_axis_scale=_f32([1.0, 0.0, 1.0])),
            "strictly positive",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(terminal_tolerance=_f32([0.0, -1.0])),
            "nonnegative",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(enforce_path_tolerance=2),
            "zero/one",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(enforce_terminal_tolerance=[1.0, 1.0]),
            "zero/one",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(error_frame=2),
            "WORLD or GOAL",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(error_frame=True),
            "PoseErrorFrame or int",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(error_frame="WORLD"),
            "PoseErrorFrame or int",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria(device_cfg="cpu"),
            "DeviceCfg",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.track_pose(xyz=(1.0, -1.0, 1.0)),
            "nonnegative",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.track_pose(non_terminal_scale=-0.1),
            "nonnegative",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.track_pose(non_terminal_scale=float("nan")),
            "finite",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(axis="x", direction=(1.0, 0.0, 0.0)),
            "both be provided",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(axis="w"),
            "Invalid axis",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(direction=(0.0, 0.0, 0.0)),
            "nonzero",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(rotation_axis="w"),
            "Invalid rotation_axis",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(
                project_distance_to_goal=True, error_frame=PoseErrorFrame.WORLD
            ),
            "cannot both be provided",
        )
        _assert_raises_value(
            self,
            lambda: ToolPoseCriteria.linear_motion(non_terminal_scale=-1.0),
            "nonnegative",
        )

    def test_to_numpy_to_torch_and_backend(self) -> None:
        numpy_crit = ToolPoseCriteria()
        converted = numpy_crit.to_numpy()
        self.assertIsNot(converted, numpy_crit)
        for name in numpy_crit.tensor_field_names():
            np.testing.assert_array_equal(getattr(converted, name), getattr(numpy_crit, name))
        with _without_torch():
            with self.assertRaises(ImportError) as ctx:
                numpy_crit.to_torch()
            self.assertIs(type(ctx.exception), ImportError)
            self.assertIn("PyTorch", str(ctx.exception))
        with _with_fake_torch():
            torch_crit = ToolPoseCriteria(device_cfg=DeviceCfg(tensor_backend="torch"))
            self.assertEqual(torch_crit.device_cfg.tensor_backend, "torch")
            for name in torch_crit.tensor_field_names():
                self.assertIsInstance(getattr(torch_crit, name), _FakeTensor)
            roundtrip = torch_crit.to_numpy()
            self.assertEqual(roundtrip.device_cfg.tensor_backend, "numpy")
            for name in roundtrip.tensor_field_names():
                self.assertIsInstance(getattr(roundtrip, name), np.ndarray)
            for name in numpy_crit.tensor_field_names():
                np.testing.assert_array_equal(
                    getattr(roundtrip, name), getattr(numpy_crit, name)
                )
            cloned = torch_crit.clone()
            for name in cloned.tensor_field_names():
                self.assertIsInstance(getattr(cloned, name), _FakeTensor)
            target = torch_crit.clone()
            source = ToolPoseCriteria(device_cfg=DeviceCfg(tensor_backend="torch"))
            source.path_tolerance.copy_(_FakeTensor(_f32([0.25, 0.5])))
            target.copy_(source)
            np.testing.assert_array_equal(target.path_tolerance.numpy(), _f32([0.25, 0.5]))
            converted_again = numpy_crit.to_torch()
            self.assertEqual(converted_again.device_cfg.tensor_backend, "torch")
            for name in converted_again.tensor_field_names():
                if name == "error_frame":
                    self.assertEqual(converted_again.error_frame.dtype.name, "int32")
                else:
                    self.assertEqual(
                        getattr(converted_again, name).dtype.name, "float32"
                    )


class ToolRelativeTransformTargetTests(unittest.TestCase):
    @staticmethod
    def _target() -> ToolRelativeTransformTarget:
        position = _f32([[[1.0, 2.0, 3.0], [0.5, -0.5, 0.0]]])
        quaternion = _f32([[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]])
        return ToolRelativeTransformTarget(
            "base", ["base", "tool"], position, quaternion
        )

    def test_properties_values_and_operations(self) -> None:
        target = self._target()
        self.assertEqual(target.reference_tool_frame, "base")
        self.assertEqual(target.tool_frames, ["base", "tool"])
        self.assertEqual(target.shape, (1, 2, 3))
        self.assertEqual(target.num_target_groups, 1)
        self.assertEqual(target.num_tool_frames, 2)
        self.assertEqual(target.ndim, 3)
        self.assertEqual(target.device, "cpu")
        self.assertEqual(target.dtype, np.float32)
        np.testing.assert_array_equal(
            target.position, _f32([[[1.0, 2.0, 3.0], [0.5, -0.5, 0.0]]])
        )
        np.testing.assert_array_equal(
            target.quaternion, _f32([[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]])
        )

        cloned = target.clone()
        self.assertIsNot(cloned, target)
        np.testing.assert_array_equal(cloned.position, target.position)
        self.assertFalse(np.shares_memory(cloned.position, target.position))
        cloned.position[0, 0, 0] = 99.0
        self.assertEqual(float(target.position[0, 0, 0]), 1.0)

        detached = target.detach()
        self.assertIsNot(detached, target)
        np.testing.assert_array_equal(detached.position, target.position)
        np.testing.assert_array_equal(detached.quaternion, target.quaternion)

        contiguous = target.contiguous()
        self.assertIsNot(contiguous, target)
        np.testing.assert_array_equal(contiguous.position, target.position)
        self.assertTrue(contiguous.position.flags.c_contiguous)

        source = ToolRelativeTransformTarget(
            "base",
            ["base", "tool"],
            _f32([[[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]),
            _f32([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        )
        position_address = target.position
        quaternion_address = target.quaternion
        self.assertIsNone(target.copy_(source))
        self.assertIs(target.position, position_address)
        self.assertIs(target.quaternion, quaternion_address)
        np.testing.assert_array_equal(target.position, source.position)
        np.testing.assert_array_equal(target.quaternion, source.quaternion)

        numpy_target = source.to_numpy()
        self.assertIsInstance(numpy_target.position, np.ndarray)
        np.testing.assert_array_equal(numpy_target.position, source.position)
        with _without_torch():
            with self.assertRaises(ImportError):
                source.to_torch()
        with _with_fake_torch():
            torch_target = source.to_torch()
            self.assertIsInstance(torch_target.position, _FakeTensor)
            self.assertIsInstance(torch_target.quaternion, _FakeTensor)
            roundtrip = torch_target.to_numpy()
            np.testing.assert_array_equal(roundtrip.position, source.position)
            np.testing.assert_array_equal(roundtrip.quaternion, source.quaternion)
            torch_source = source.to_torch()
            torch_target = target.to_torch()
            self.assertIsInstance(torch_source.position, _FakeTensor)
            self.assertIsInstance(torch_target.position, _FakeTensor)
            torch_target.copy_(torch_source)
            np.testing.assert_array_equal(
                torch_target.position.numpy(), source.position
            )

    def test_requires_grad_raises_not_implemented(self) -> None:
        target = self._target()
        for flag in (True, False):
            with self.assertRaises(NotImplementedError):
                target.requires_grad_(flag)

    def test_from_tool_pose_and_rotation_canonicalization(self) -> None:
        position = _f32(
            [
                [
                    [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                ]
            ]
        )
        quaternion = np.zeros((1, 2, 2, 4), dtype=np.float32)
        quaternion[..., 0] = 1.0
        tool_pose = ToolPose(["base", "tool"], position, quaternion)
        horizon0 = ToolRelativeTransformTarget.from_tool_pose(
            tool_pose, "base", horizon_index=0
        )
        np.testing.assert_array_equal(
            horizon0.position, _f32([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        )
        np.testing.assert_array_equal(
            horizon0.quaternion,
            _f32([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        )
        horizon1 = ToolRelativeTransformTarget.from_tool_pose(
            tool_pose, "base", horizon_index=1
        )
        np.testing.assert_array_equal(
            horizon1.position, _f32([[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
        )

        rotated_position = _f32([[[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]])
        rotated_quaternion = _f32(
            [[[_clock_q(math.radians(30.0)), _clock_q(math.radians(100.0))]]]
        )
        rotated_pose = ToolPose(
            ["base", "tool"], rotated_position, rotated_quaternion
        )
        relative = ToolRelativeTransformTarget.from_tool_pose(rotated_pose, "base")
        expected_position = _f32([[[0.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]]])
        np.testing.assert_allclose(relative.position, expected_position, atol=1e-5, rtol=0)
        expected_quaternion = _f32(
            [[[1.0, 0.0, 0.0, 0.0], _clock_q(math.radians(70.0))]]
        )
        np.testing.assert_allclose(
            relative.quaternion,
            expected_quaternion,
            atol=1e-5,
            rtol=0,
        )

        canonical_position = _f32([[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]])
        canonical_quaternion = _f32(
            [[[[1.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]]]]
        )
        canonical_pose = ToolPose(
            ["base", "tool"], canonical_position, canonical_quaternion
        )
        canonical = ToolRelativeTransformTarget.from_tool_pose(canonical_pose, "base")
        np.testing.assert_array_equal(
            canonical.quaternion,
            _f32([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        )
        half_turn_pose = ToolPose(
            ["base", "tool"],
            canonical_position,
            _f32([[[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]]]),
        )
        half_turn = ToolRelativeTransformTarget.from_tool_pose(half_turn_pose, "base")
        np.testing.assert_array_equal(
            half_turn.quaternion,
            _f32([[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]),
        )

        _assert_raises_value(
            self, lambda: ToolRelativeTransformTarget.from_tool_pose(None, "base")
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget.from_tool_pose(
                tool_pose, "base", horizon_index=True
            ),
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget.from_tool_pose(
                tool_pose, "missing", horizon_index=0
            ),
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget.from_tool_pose(
                tool_pose, "base", horizon_index=2
            ),
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget.from_tool_pose(
                tool_pose, "base", horizon_index=-1
            ),
        )
        zero_quaternion_pose = ToolPose(
            ["base", "tool"],
            position,
            np.zeros((1, 2, 2, 4), dtype=np.float32),
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget.from_tool_pose(
                zero_quaternion_pose, "base"
            ),
            "nonzero",
        )

    def test_validation_errors(self) -> None:
        good_position = _f32([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        good_quaternion = _f32([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base", ["base", "tool"], good_position[0], good_quaternion
            ),
            "position must be 3D",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base", ["base", "tool"], good_position, good_quaternion[0]
            ),
            "quaternion must be 3D",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base", ["base", "tool"], _f32([[[0.0, 0.0], [0.0, 0.0]]]), good_quaternion
            ),
            "last dimension must be 3",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base", ["base", "tool"], good_position, _f32([[[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]])
            ),
            "last dimension must be 4",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base",
                ["base", "tool"],
                good_position,
                _f32([[[1.0, 0.0, 0.0, 0.0]]]),
            ),
            "leading dimensions",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base",
                ["base", "tool"],
                np.zeros((0, 2, 3), dtype=np.float32),
                np.zeros((0, 2, 4), dtype=np.float32),
            ),
            "at least one target group",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget("base", ["base"], good_position, good_quaternion),
            "does not match",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base", ["base", "base"], good_position, good_quaternion
            ),
            "duplicate",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "other", ["base", "tool"], good_position, good_quaternion
            ),
            "not in tool_frames",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base",
                ["base", "tool"],
                good_position,
                _f32([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
            ),
            "norm must be nonzero",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base",
                ["base", "tool"],
                _f32([[[0.0, float("inf"), 0.0], [0.0, 0.0, 0.0]]]),
                good_quaternion,
            ),
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformTarget(
                "base",
                ["base", "tool"],
                np.array([[[0.0 + 0.0j, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
                good_quaternion,
            ),
        )
        target = ToolRelativeTransformTarget("base", ["base", "tool"], good_position, good_quaternion)
        _assert_raises_value(
            self,
            lambda: target.copy_(
                ToolRelativeTransformTarget(
                    "other", ["base", "tool"], good_position, good_quaternion
                )
            ),
            "reference_tool_frame",
        )
        _assert_raises_value(
            self,
            lambda: target.copy_(
                ToolRelativeTransformTarget(
                    "base",
                    ["base", "other"],
                    good_position,
                    _f32([[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]),
                )
            ),
            "tool_frames",
        )
        _assert_raises_value(self, lambda: target.copy_(None))


class ToolRelativeTransformCriteriaTests(unittest.TestCase):
    def test_defaults_and_static_constructors(self) -> None:
        rigid = ToolRelativeTransformCriteria.rigid()
        np.testing.assert_array_equal(rigid.position_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(rigid.rotation_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(rigid.position_axis_scale, _f32([1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(rigid.rotation_axis_scale, _f32([1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(rigid.tolerance, _f32([0.0, 0.0]))
        self.assertTrue(rigid.enabled)
        self.assertEqual(
            ToolRelativeTransformCriteria.tensor_field_names(),
            (
                "position_projector",
                "rotation_projector",
                "position_axis_scale",
                "rotation_axis_scale",
                "tolerance",
            ),
        )

        position = ToolRelativeTransformCriteria.track_position()
        np.testing.assert_array_equal(position.position_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(position.rotation_projector, _f32(np.zeros((3, 3))))
        self.assertTrue(position.enabled)

        orientation = ToolRelativeTransformCriteria.track_orientation()
        np.testing.assert_array_equal(orientation.position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(orientation.rotation_projector, _f32(np.eye(3)))
        self.assertTrue(orientation.enabled)

        disabled = ToolRelativeTransformCriteria.disabled()
        np.testing.assert_array_equal(disabled.position_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(disabled.rotation_projector, _f32(np.zeros((3, 3))))
        self.assertFalse(disabled.enabled)

        zero_only = ToolRelativeTransformCriteria(
            position_projector=np.zeros((3, 3), dtype=np.float32),
            rotation_projector=np.zeros((3, 3), dtype=np.float32),
        )
        self.assertFalse(zero_only.enabled)

    def test_copy_clone_to_and_errors(self) -> None:
        source = ToolRelativeTransformCriteria(
            position_projector=np.diag(_f32([1.0, 0.0, 1.0])),
            rotation_projector=np.zeros((3, 3), dtype=np.float32),
            position_axis_scale=_f32([2.0, 2.0, 2.0]),
            tolerance=_f32([0.01, 0.02]),
        )
        cloned = source.clone()
        self.assertIsNot(cloned, source)
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(cloned, name), getattr(source, name))
        self.assertFalse(
            np.shares_memory(cloned.position_projector, source.position_projector)
        )
        target = ToolRelativeTransformCriteria()
        addresses = {name: getattr(target, name) for name in target.tensor_field_names()}
        returned = target.copy_(source)
        self.assertIs(returned, target)
        for name in target.tensor_field_names():
            self.assertIs(getattr(target, name), addresses[name])
            np.testing.assert_array_equal(getattr(target, name), getattr(source, name))
        self.assertIs(source.to(DeviceCfg()), source)
        moved = source.to(DeviceCfg(device="metal"))
        self.assertEqual(moved.device_cfg.device, "metal")
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(moved, name), getattr(source, name))

        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformCriteria(position_projector=np.zeros((3, 4), dtype=np.float32)),
            "must have shape",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformCriteria(
                position_projector=_f32([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
            ),
            "idempotent",
        )
        _assert_raises_value(
            self,
            lambda: ToolRelativeTransformCriteria(tolerance=_f32([0.0, -1.0])),
            "nonnegative",
        )
        _assert_raises_value(
            self, lambda: source.to("cpu"), "DeviceCfg"
        )
        _assert_raises_value(
            self,
            lambda: source.copy_(ToolRelativeTransformCriteria(device_cfg=DeviceCfg(device="metal"))),
            "device_cfg mismatch",
        )
        _assert_raises_value(self, lambda: source.copy_(None))

        with _without_torch():
            with self.assertRaises(ImportError):
                source.to_torch()
        with _with_fake_torch():
            torch_crit = ToolRelativeTransformCriteria(
                device_cfg=DeviceCfg(tensor_backend="torch")
            )
            for name in torch_crit.tensor_field_names():
                self.assertIsInstance(getattr(torch_crit, name), _FakeTensor)
            roundtrip = torch_crit.to_numpy()
            baseline = ToolRelativeTransformCriteria.rigid()
            self.assertEqual(roundtrip.device_cfg.tensor_backend, "numpy")
            for name in roundtrip.tensor_field_names():
                self.assertIsInstance(getattr(roundtrip, name), np.ndarray)
                np.testing.assert_array_equal(
                    getattr(roundtrip, name), getattr(baseline, name)
                )
            converted = ToolRelativeTransformCriteria.rigid().to_torch()
            self.assertEqual(converted.device_cfg.tensor_backend, "torch")
            for name in converted.tensor_field_names():
                self.assertIsInstance(getattr(converted, name), _FakeTensor)


class ToolVelocityLimitCriteriaTests(unittest.TestCase):
    def test_defaults_limit_disabled(self) -> None:
        default = ToolVelocityLimitCriteria()
        np.testing.assert_array_equal(default.linear_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(default.angular_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(default.linear_axis_scale, _f32([1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(default.angular_axis_scale, _f32([1.0, 1.0, 1.0]))
        self.assertEqual(float(default.max_linear_speed), 0.0)
        self.assertEqual(float(default.max_angular_speed), 0.0)
        self.assertEqual(
            ToolVelocityLimitCriteria.tensor_field_names(),
            (
                "linear_projector",
                "angular_projector",
                "linear_axis_scale",
                "angular_axis_scale",
                "max_linear_speed",
                "max_angular_speed",
            ),
        )

        limited = ToolVelocityLimitCriteria.limit(1.5, 0.5)
        np.testing.assert_array_equal(limited.linear_projector, _f32(np.eye(3)))
        np.testing.assert_array_equal(limited.angular_projector, _f32(np.eye(3)))
        self.assertEqual(float(limited.max_linear_speed), 1.5)
        self.assertEqual(float(limited.max_angular_speed), 0.5)

        custom = ToolVelocityLimitCriteria.limit(
            2.0,
            1.0,
            linear_projector=np.diag(_f32([1.0, 0.0, 1.0])),
            angular_projector=np.diag(_f32([0.0, 1.0, 0.0])),
            linear_axis_scale=_f32([2.0, 1.0, 3.0]),
            angular_axis_scale=_f32([0.5, 0.5, 0.5]),
        )
        np.testing.assert_array_equal(
            custom.linear_projector, _f32(np.diag([1.0, 0.0, 1.0]))
        )
        np.testing.assert_array_equal(
            custom.angular_projector, _f32(np.diag([0.0, 1.0, 0.0]))
        )
        np.testing.assert_array_equal(custom.linear_axis_scale, _f32([2.0, 1.0, 3.0]))
        np.testing.assert_array_equal(custom.angular_axis_scale, _f32([0.5, 0.5, 0.5]))

        disabled = ToolVelocityLimitCriteria.disabled()
        np.testing.assert_array_equal(disabled.linear_projector, _f32(np.zeros((3, 3))))
        np.testing.assert_array_equal(disabled.angular_projector, _f32(np.zeros((3, 3))))
        self.assertEqual(float(disabled.max_linear_speed), 0.0)
        self.assertEqual(float(disabled.max_angular_speed), 0.0)
        metal_disabled = ToolVelocityLimitCriteria.disabled(DeviceCfg(device="metal"))
        self.assertEqual(metal_disabled.device_cfg.device, "metal")

    def test_copy_clone_to_and_errors(self) -> None:
        source = ToolVelocityLimitCriteria.limit(1.5, 0.5)
        cloned = source.clone()
        self.assertIsNot(cloned, source)
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(cloned, name), getattr(source, name))
        target = ToolVelocityLimitCriteria()
        addresses = {name: getattr(target, name) for name in target.tensor_field_names()}
        returned = target.copy_(source)
        self.assertIs(returned, target)
        for name in target.tensor_field_names():
            self.assertIs(getattr(target, name), addresses[name])
            np.testing.assert_array_equal(getattr(target, name), getattr(source, name))
        self.assertIs(source.to(DeviceCfg()), source)
        moved = source.to(DeviceCfg(device="metal"))
        self.assertEqual(moved.device_cfg.device, "metal")
        for name in source.tensor_field_names():
            np.testing.assert_array_equal(getattr(moved, name), getattr(source, name))

        _assert_raises_value(
            self, lambda: ToolVelocityLimitCriteria.limit(-1.0, 0.5), "nonnegative"
        )
        _assert_raises_value(
            self,
            lambda: ToolVelocityLimitCriteria.limit(float("nan"), 0.5),
        )
        _assert_raises_value(
            self,
            lambda: ToolVelocityLimitCriteria.limit([1.0, 2.0], 0.5),
            "scalar",
        )
        _assert_raises_value(
            self,
            lambda: ToolVelocityLimitCriteria(
                linear_projector=_f32([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            ),
            "symmetric",
        )
        _assert_raises_value(
            self,
            lambda: ToolVelocityLimitCriteria(linear_axis_scale=_f32([1.0, 0.0, 1.0])),
            "strictly positive",
        )
        _assert_raises_value(self, lambda: source.to("cpu"), "DeviceCfg")
        _assert_raises_value(
            self,
            lambda: source.copy_(ToolVelocityLimitCriteria(device_cfg=DeviceCfg(device="metal"))),
            "device_cfg mismatch",
        )

        with _without_torch():
            with self.assertRaises(ImportError):
                source.to_torch()
        with _with_fake_torch():
            torch_crit = ToolVelocityLimitCriteria.limit(
                1.5, 0.5, device_cfg=DeviceCfg(tensor_backend="torch")
            )
            for name in torch_crit.tensor_field_names():
                self.assertIsInstance(getattr(torch_crit, name), _FakeTensor)
            roundtrip = torch_crit.to_numpy()
            self.assertEqual(float(roundtrip.max_linear_speed), 1.5)
            converted = ToolVelocityLimitCriteria.limit(1.5, 0.5).to_torch()
            self.assertEqual(converted.device_cfg.tensor_backend, "torch")
            for name in converted.tensor_field_names():
                self.assertIsInstance(getattr(converted, name), _FakeTensor)


class CameraObservationTests(unittest.TestCase):
    @staticmethod
    def _pose() -> Pose:
        return Pose.from_list([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])

    def _observation(self) -> CameraObservation:
        return CameraObservation(
            name="test_camera",
            rgb_image=np.zeros((2, 2, 3), dtype=np.uint8),
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            image_segmentation=np.zeros((2, 2), dtype=np.uint8),
            projection_matrix=_f32(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
            ),
            resolution=[2, 2],
            pose=self._pose(),
            intrinsics=_f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            timestamp=_f32([1.0]),
            depth_to_meter=1.0,
            feature_grid=_f32(np.zeros((1, 2, 2, 4))),
            instance_image=np.zeros((2, 2), dtype=np.uint8),
        )

    def test_defaults_and_validation(self) -> None:
        empty = CameraObservation()
        self.assertEqual(empty.name, "camera_image")
        self.assertIsNone(empty.rgb_image)
        self.assertIsNone(empty.depth_image)
        self.assertIsNone(empty.pose)
        self.assertEqual(empty.depth_to_meter, 0.001)
        _assert_raises_value(self, lambda: empty.shape, "rgb_image is None")
        _assert_raises_value(self, lambda: empty.filter_depth(), "depth_image is None")
        _assert_raises_value(
            self, lambda: empty.update_projection_rays(), "depth_image is None"
        )
        _assert_raises_value(
            self, lambda: empty.get_pointcloud(), "depth_image is None"
        )

        obs = self._observation()
        self.assertEqual(obs.rgb_image.dtype, np.uint8)
        self.assertEqual(obs.depth_image.dtype, np.float32)
        self.assertEqual(obs.instance_image.dtype, np.uint8)
        self.assertEqual(obs.shape, (2, 2, 3))
        self.assertEqual(obs.resolution, [2, 2])
        self.assertEqual(obs.depth_to_meter, 1.0)

        _assert_raises_value(
            self, lambda: CameraObservation(depth_image=_f32([1.0, 2.0])), "rank"
        )
        _assert_raises_value(
            self,
            lambda: CameraObservation(depth_image=np.zeros((1, 1, 1, 1), dtype=np.float32)),
            "rank",
        )
        _assert_raises_value(
            self,
            lambda: CameraObservation(intrinsics=_f32([[1.0, 0.0], [0.0, 1.0]])),
            "3,3",
        )
        _assert_raises_value(
            self,
            lambda: CameraObservation(projection_rays=_f32([[1.0, 2.0], [3.0, 4.0]])),
            "shape",
        )
        _assert_raises_value(
            self,
            lambda: CameraObservation(feature_grid=_f32(np.zeros((2, 2, 4)))),
            "feature_grid",
        )
        _assert_raises_value(
            self, lambda: CameraObservation(resolution=[0, 2]), "positive integer"
        )
        _assert_raises_value(
            self, lambda: CameraObservation(depth_to_meter=float("nan")), "finite positive"
        )
        _assert_raises_value(
            self,
            lambda: CameraObservation(rgb_image=np.array([[1 + 1j, 2 + 0j]], dtype=np.complex64)),
        )
        _assert_raises_value(
            self, lambda: CameraObservation(pose="not-a-pose"), "Pose"
        )
        _assert_raises_value(self, lambda: CameraObservation(name=7), "string")

    def test_filter_depth_and_pointcloud(self) -> None:
        obs = CameraObservation(
            depth_image=_f32([[0.005, 0.02], [0.01, 0.03]]),
            intrinsics=_f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            depth_to_meter=1.0,
        )
        obs.filter_depth()
        np.testing.assert_array_equal(
            obs.depth_image, _f32([[0.0, 0.02], [0.01, 0.03]])
        )
        obs.filter_depth(distance=0.025)
        np.testing.assert_array_equal(
            obs.depth_image, _f32([[0.0, 0.0], [0.0, 0.03]])
        )
        _assert_raises_value(self, lambda: obs.filter_depth(True), "finite number")
        _assert_raises_value(
            self, lambda: obs.filter_depth(float("nan")), "finite number"
        )

        cloud_obs = CameraObservation(
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            intrinsics=_f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            depth_to_meter=1.0,
        )
        cloud = cloud_obs.get_pointcloud()
        expected = _f32(
            [[[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 3.0, 3.0], [4.0, 4.0, 4.0]]]
        )
        np.testing.assert_allclose(cloud, expected, atol=1e-6, rtol=0)
        self.assertEqual(cloud.shape, (1, 4, 3))
        self.assertEqual(cloud_obs.projection_rays.shape, (1, 4, 3))

        pose_obs = CameraObservation(
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            projection_rays=cloud_obs.projection_rays,
            pose=self._pose(),
        )
        posed = pose_obs.get_pointcloud(project_to_pose=True)
        expected_pose = expected + _f32([[[1.0, 2.0, 3.0]]])
        np.testing.assert_allclose(posed, expected_pose, atol=1e-6, rtol=0)

        mismatch_obs = CameraObservation(
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            projection_rays=_f32(np.zeros((1, 3, 3))),
        )
        _assert_raises_value(self, lambda: mismatch_obs.get_pointcloud(), "does not match")

    def test_update_projection_rays_and_extract_depth(self) -> None:
        obs = CameraObservation(
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            intrinsics=_f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            depth_to_meter=1.0,
        )
        obs.update_projection_rays()
        self.assertEqual(obs.projection_rays.shape, (1, 4, 3))
        expected_rays = _f32(
            [[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
        )
        np.testing.assert_allclose(obs.projection_rays, expected_rays, atol=1e-6, rtol=0)
        existing = np.zeros((1, 4, 3), dtype=np.float32)
        buffered = CameraObservation(
            depth_image=_f32([[1.0, 2.0], [3.0, 4.0]]),
            intrinsics=_f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            projection_rays=existing,
            depth_to_meter=1.0,
        )
        buffered.update_projection_rays()
        self.assertIs(buffered.projection_rays, existing)
        np.testing.assert_allclose(existing, expected_rays, atol=1e-6, rtol=0)
        _assert_raises_value(
            self,
            lambda: CameraObservation(depth_image=_f32([[1.0]])).update_projection_rays(),
            "intrinsics is None",
        )

        pointcloud = _f32([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]])
        depth = obs.extract_depth_from_structured_pointcloud(pointcloud)
        np.testing.assert_array_equal(
            depth, _f32([[[3.0, 6.0], [9.0, 12.0]]])
        )
        output = np.zeros((2, 2), dtype=np.float32)
        returned = obs.extract_depth_from_structured_pointcloud(pointcloud, output)
        self.assertEqual(returned.shape, (1, 2, 2))
        np.testing.assert_array_equal(output, _f32([[3.0, 6.0], [9.0, 12.0]]))
        batched = obs.extract_depth_from_structured_pointcloud(
            np.stack((pointcloud, pointcloud))
        )
        self.assertEqual(batched.shape, (2, 2, 2))
        _assert_raises_value(
            self,
            lambda: obs.extract_depth_from_structured_pointcloud(_f32([[1.0, 2.0, 3.0]])),
            "pointcloud must have shape",
        )
        _assert_raises_value(
            self,
            lambda: obs.extract_depth_from_structured_pointcloud(
                pointcloud, np.zeros((3, 3), dtype=np.float32)
            ),
            "does not match",
        )

    def test_copy_clone_stack_to_and_conversions(self) -> None:
        obs = self._observation()
        new_rgb = np.full((2, 2, 3), 7, dtype=np.uint8)
        new_depth = _f32([[5.0, 6.0], [7.0, 8.0]])
        new_intrinsics = _f32([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        new_data = CameraObservation(
            name="ignored",
            rgb_image=new_rgb,
            depth_image=new_depth,
            image_segmentation=np.ones((2, 2), dtype=np.uint8),
            projection_matrix=_f32(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
            ),
            projection_rays=_f32(np.zeros((1, 4, 3))),
            resolution=[4, 5],
            pose=Pose.from_list([9.0, 9.0, 9.0, 1.0, 0.0, 0.0, 0.0]),
            intrinsics=new_intrinsics,
            timestamp=_f32([2.0]),
            depth_to_meter=0.5,
            feature_grid=_f32(np.ones((1, 2, 2, 4))),
            instance_image=np.ones((2, 2), dtype=np.uint8),
        )
        rgb_address = obs.rgb_image
        depth_address = obs.depth_image
        original_intrinsics = obs.intrinsics.copy()
        self.assertIsNone(obs.copy_(new_data))
        self.assertIs(obs.rgb_image, rgb_address)
        self.assertIs(obs.depth_image, depth_address)
        np.testing.assert_array_equal(obs.rgb_image, new_rgb)
        np.testing.assert_array_equal(obs.depth_image, new_depth)
        np.testing.assert_array_equal(obs.intrinsics, original_intrinsics)
        self.assertEqual(obs.name, "test_camera")
        self.assertEqual(obs.depth_to_meter, 0.5)
        self.assertEqual(obs.resolution, [4, 5])
        np.testing.assert_array_equal(obs.pose.position, new_data.pose.position)
        np.testing.assert_array_equal(obs.timestamp, _f32([2.0]))
        np.testing.assert_array_equal(obs.feature_grid, _f32(np.ones((1, 2, 2, 4))))
        np.testing.assert_array_equal(obs.instance_image, np.ones((2, 2), dtype=np.uint8))
        _assert_raises_value(self, lambda: obs.copy_(None))

        cloned = obs.clone()
        self.assertIsNot(cloned, obs)
        np.testing.assert_array_equal(cloned.depth_image, obs.depth_image)
        self.assertFalse(np.shares_memory(cloned.depth_image, obs.depth_image))
        cloned.depth_image[0, 0] = -1.0
        self.assertNotEqual(float(obs.depth_image[0, 0]), -1.0)

        second = self._observation()
        second.pose = Pose.from_list([2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        stacked = obs.stack(second, dim=0)
        self.assertEqual(stacked.name, "test_camera")
        self.assertEqual(stacked.rgb_image.shape, (2, 2, 2, 3))
        self.assertEqual(stacked.depth_image.shape, (2, 2, 2))
        self.assertEqual(stacked.intrinsics.shape, (2, 3, 3))
        self.assertEqual(stacked.timestamp.shape, (2, 1))
        self.assertEqual(stacked.instance_image.shape, (2, 2, 2))
        self.assertEqual(stacked.pose.position.shape, (2, 3))
        self.assertIsNone(stacked.feature_grid)
        np.testing.assert_array_equal(stacked.depth_image[0], obs.depth_image)
        np.testing.assert_array_equal(stacked.depth_image[1], second.depth_image)
        _assert_raises_value(self, lambda: obs.stack(None), "CameraObservation")

        self.assertIs(obs.to("cpu"), obs)
        with self.assertRaises(RuntimeError):
            obs.to("cuda:0")
        _assert_raises_value(self, lambda: obs.to("bogus"))

        numpy_obs = obs.to_numpy()
        self.assertIsInstance(numpy_obs.depth_image, np.ndarray)
        np.testing.assert_array_equal(numpy_obs.depth_image, obs.depth_image)
        with _without_torch():
            with self.assertRaises(ImportError):
                obs.to_torch()
            with self.assertRaises(ImportError):
                obs.save_to_file("/tmp/curobo_py_camera_test.pt")
        with _with_fake_torch():
            torch_obs = obs.to_torch()
            self.assertIsInstance(torch_obs.depth_image, _FakeTensor)
            self.assertIsInstance(torch_obs.rgb_image, _FakeTensor)
            self.assertEqual(torch_obs.rgb_image.dtype.name, "uint8")
            np.testing.assert_array_equal(torch_obs.depth_image.numpy(), obs.depth_image)
            roundtrip = torch_obs.to_numpy()
            self.assertIsInstance(roundtrip.depth_image, np.ndarray)
            np.testing.assert_array_equal(roundtrip.depth_image, obs.depth_image)
            self.assertEqual(roundtrip.rgb_image.dtype, np.uint8)
            torch_clone = torch_obs.clone()
            self.assertIsInstance(torch_clone.depth_image, _FakeTensor)
            torch_obs.filter_depth(0.0)
            np.testing.assert_array_equal(torch_obs.depth_image.numpy(), obs.depth_image)
            self.assertIsInstance(torch_obs.depth_image, _FakeTensor)
            self.assertIs(torch_obs.to("cpu"), torch_obs)


class LidarObservationTests(unittest.TestCase):
    def _observation(self) -> LidarObservation:
        return LidarObservation(
            name="lidar_0",
            range_image=np.ones((2, 2, 3), dtype=np.float32),
            rgb_image=np.zeros((2, 2, 3, 3), dtype=np.uint8),
            feature_grid=_f32(np.zeros((2, 2, 2, 4))),
            pose=Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            valid_range_m=_f32([[0.1, 10.0], [0.2, 20.0]]),
            elevation_range_rad=_f32([[-0.5, 0.5], [-0.4, 0.4]]),
            timestamp=_f32([1.0, 2.0]),
        )

    def test_defaults_validation_and_operations(self) -> None:
        empty = LidarObservation()
        self.assertEqual(empty.name, "lidar_range_image")
        self.assertIsNone(empty.range_image)
        _assert_raises_value(self, lambda: empty.shape, "range_image is None")

        lidar = self._observation()
        self.assertEqual(lidar.shape, (2, 2, 3))
        self.assertEqual(lidar.range_image.dtype, np.float32)
        self.assertEqual(lidar.rgb_image.dtype, np.uint8)
        self.assertEqual(lidar.valid_range_m.shape, (2, 2))
        self.assertEqual(lidar.elevation_range_rad.shape, (2, 2))

        _assert_raises_value(
            self, lambda: LidarObservation(range_image=_f32([1.0, 2.0])), "rank"
        )
        _assert_raises_value(
            self,
            lambda: LidarObservation(valid_range_m=_f32([[0.1, 10.0, 1.0]])),
            "shape",
        )
        _assert_raises_value(
            self,
            lambda: LidarObservation(elevation_range_rad=_f32(np.zeros((2, 3)))),
            "shape",
        )
        _assert_raises_value(
            self,
            lambda: LidarObservation(feature_grid=_f32(np.zeros((2, 2, 4)))),
            "feature_grid",
        )
        _assert_raises_value(
            self, lambda: LidarObservation(pose="pose"), "Pose"
        )
        _assert_raises_value(
            self, lambda: LidarObservation(range_image=np.array([[1j]], dtype=np.complex64))
        )

        new_data = LidarObservation(
            range_image=np.full((2, 2, 3), 5.0, dtype=np.float32),
            rgb_image=np.full((2, 2, 3, 3), 3, dtype=np.uint8),
            feature_grid=_f32(np.ones((2, 2, 2, 4))),
            pose=Pose.from_list([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            valid_range_m=_f32([[1.0, 11.0], [2.0, 22.0]]),
            elevation_range_rad=_f32([[-0.2, 0.2], [-0.3, 0.3]]),
            timestamp=_f32([3.0, 4.0]),
        )
        range_address = lidar.range_image
        returned = lidar.copy_(new_data)
        self.assertIs(returned, lidar)
        self.assertIs(lidar.range_image, range_address)
        np.testing.assert_array_equal(lidar.range_image, new_data.range_image)
        np.testing.assert_array_equal(lidar.rgb_image, new_data.rgb_image)
        np.testing.assert_array_equal(lidar.feature_grid, new_data.feature_grid)
        np.testing.assert_array_equal(lidar.pose.position, new_data.pose.position)
        np.testing.assert_array_equal(lidar.valid_range_m, new_data.valid_range_m)
        np.testing.assert_array_equal(
            lidar.elevation_range_rad, new_data.elevation_range_rad
        )
        np.testing.assert_array_equal(lidar.timestamp, new_data.timestamp)
        _assert_raises_value(self, lambda: lidar.copy_(None))

        cloned = lidar.clone()
        self.assertIsNot(cloned, lidar)
        np.testing.assert_array_equal(cloned.range_image, lidar.range_image)
        self.assertFalse(np.shares_memory(cloned.range_image, lidar.range_image))
        cloned.range_image[...] = 0.0
        self.assertEqual(float(lidar.range_image[0, 0, 0]), 5.0)

        self.assertIs(lidar.to("cpu"), lidar)
        with self.assertRaises(RuntimeError):
            lidar.to("cuda:0")
        _assert_raises_value(self, lambda: lidar.to("bogus"))

        numpy_lidar = lidar.to_numpy()
        self.assertIsInstance(numpy_lidar.range_image, np.ndarray)
        np.testing.assert_array_equal(numpy_lidar.range_image, lidar.range_image)
        with _without_torch():
            with self.assertRaises(ImportError):
                lidar.to_torch()
        with _with_fake_torch():
            torch_lidar = lidar.to_torch()
            self.assertIsInstance(torch_lidar.range_image, _FakeTensor)
            self.assertIsInstance(torch_lidar.rgb_image, _FakeTensor)
            self.assertEqual(torch_lidar.rgb_image.dtype.name, "uint8")
            roundtrip = torch_lidar.to_numpy()
            np.testing.assert_array_equal(roundtrip.range_image, lidar.range_image)
            self.assertEqual(roundtrip.rgb_image.dtype, np.uint8)
            torch_clone = torch_lidar.clone()
            self.assertIsInstance(torch_clone.range_image, _FakeTensor)


class SplineLayoutTests(unittest.TestCase):
    def test_horizon_and_waypoint_math(self) -> None:
        layout = SplineLayout(num_knots=10)
        self.assertEqual(layout.control_space, ControlSpace.BSPLINE_3)
        self.assertEqual(layout.interpolation_steps, 4)
        self.assertEqual(layout.degree, 3)
        self.assertEqual(layout.native_horizon, 57)
        self.assertEqual(layout.padding, 4)
        self.assertEqual(layout.reference_intervals, 48)
        self.assertEqual(layout.dense_horizon(1.0, 0.1), 575)
        self.assertEqual(layout.waypoint_indices(4), [16, 28, 40, 52])

        bspline4 = SplineLayout(
            num_knots=12, control_space=ControlSpace.BSPLINE_4, interpolation_steps=2
        )
        self.assertEqual(bspline4.degree, 4)
        self.assertEqual(bspline4.native_horizon, 35)
        self.assertEqual(bspline4.padding, 2)
        self.assertEqual(bspline4.reference_intervals, 30)
        self.assertEqual(
            SplineLayout(
                num_knots=12, control_space=ControlSpace.BSPLINE_5, interpolation_steps=1
            ).degree,
            5,
        )

        position = SplineLayout(
            num_knots=5, control_space=ControlSpace.POSITION, interpolation_steps=3
        )
        self.assertEqual(position.degree, 0)
        self.assertEqual(position.native_horizon, 16)
        self.assertEqual(position.padding, 3)
        self.assertEqual(position.reference_intervals, 9)
        self.assertEqual(position.waypoint_indices(3), [6, 9, 12])

        _assert_raises_value(
            self, lambda: layout.dense_horizon(0.0, 0.1), "finite and positive"
        )
        _assert_raises_value(
            self, lambda: layout.dense_horizon(1.0, -0.1), "finite and positive"
        )
        _assert_raises_value(
            self, lambda: layout.dense_horizon(float("nan"), 0.1), "finite and positive"
        )
        _assert_raises_value(
            self, lambda: layout.waypoint_indices(0), "cannot preserve"
        )
        _assert_raises_value(
            self, lambda: layout.waypoint_indices(49), "cannot preserve"
        )
        _assert_raises_value(self, lambda: layout.waypoint_indices(True), "integer")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            layout.num_knots = 11
        with self.assertRaises(TypeError):
            SplineLayout()


class SplineTrajectoryTests(unittest.TestCase):
    def _uniform_trajectory(self) -> SplineTrajectory:
        control_points = _f32(np.zeros((2, 4, 3)))
        control_points[0, :, 0] = _f32([0.0, 1.0, 2.0, 3.0])
        return SplineTrajectory(
            control_points=control_points,
            joint_names=["a", "b", "c"],
            timing=UniformTiming(_f32([0.1, 0.2])),
        )

    def _time_opt_trajectory(self) -> SplineTrajectory:
        controls = _f32(np.ones((2, 32)))
        time = _f32(
            [
                [0.0, 0.25, 0.5, 1.0],
                [0.0, 0.5, 1.0, 2.0],
            ]
        )
        return SplineTrajectory(
            control_points=_f32(np.zeros((2, 4, 3))),
            joint_names=["a", "b", "c"],
            timing=TimeOptTiming(controls, time),
        )

    def test_timing_objects_and_validation(self) -> None:
        uniform = UniformTiming(_f32([0.1, 0.2]))
        np.testing.assert_array_equal(uniform.knot_dt, _f32([0.1, 0.2]))
        _assert_raises_value(self, lambda: UniformTiming(_f32(0.1)), "shape")
        _assert_raises_value(self, lambda: UniformTiming(_f32([[0.1]])), "shape")
        _assert_raises_value(self, lambda: UniformTiming(_f32([])), "B >= 1")
        _assert_raises_value(
            self, lambda: UniformTiming(_f32([0.1, float("nan")]))
        )
        _assert_raises_value(
            self, lambda: UniformTiming(np.array([0.1 + 0.0j], dtype=np.complex64))
        )

        controls = _f32(np.zeros((2, 32)))
        time = _f32(np.zeros((2, 5)))
        time_opt = TimeOptTiming(controls, time)
        np.testing.assert_array_equal(time_opt.controls, controls)
        np.testing.assert_array_equal(time_opt.time, time)
        _assert_raises_value(
            self, lambda: TimeOptTiming(_f32(np.zeros((2, 31))), time), "B,32"
        )
        _assert_raises_value(
            self, lambda: TimeOptTiming(controls, _f32(np.zeros((2, 1)))), "G >= 2"
        )
        _assert_raises_value(
            self, lambda: TimeOptTiming(controls, _f32(np.zeros((3, 5)))), "G >= 2"
        )
        _assert_raises_value(
            self, lambda: TimeOptTiming(_f32(np.zeros((32,))), time), "B,32"
        )

        with _without_torch():
            with self.assertRaises(ImportError):
                uniform.to_torch()
            with self.assertRaises(ImportError):
                time_opt.to_torch()
        uniform_roundtrip = uniform.to_numpy()
        self.assertIsNot(uniform_roundtrip, uniform)
        np.testing.assert_array_equal(uniform_roundtrip.knot_dt, uniform.knot_dt)
        time_opt_roundtrip = time_opt.to_numpy()
        np.testing.assert_array_equal(time_opt_roundtrip.controls, controls)
        np.testing.assert_array_equal(time_opt_roundtrip.time, time)
        with _with_fake_torch():
            torch_uniform = uniform.to_torch()
            self.assertIsInstance(torch_uniform.knot_dt, _FakeTensor)
            np.testing.assert_array_equal(torch_uniform.to_numpy().knot_dt, uniform.knot_dt)
            torch_time_opt = time_opt.to_torch()
            self.assertIsInstance(torch_time_opt.controls, _FakeTensor)
            self.assertIsInstance(torch_time_opt.time, _FakeTensor)
            np.testing.assert_array_equal(
                torch_time_opt.to_numpy().controls, controls
            )

    def test_trajectory_construction_conversion_and_operations(self) -> None:
        trajectory = self._uniform_trajectory()
        self.assertEqual(trajectory.degree, 3)
        self.assertEqual(trajectory.joint_names, ["a", "b", "c"])
        np.testing.assert_allclose(trajectory.duration, _f32([0.1, 0.2]), atol=1e-6, rtol=0)
        self.assertEqual(trajectory.duration.dtype, np.float32)

        time_trajectory = self._time_opt_trajectory()
        np.testing.assert_array_equal(time_trajectory.duration, _f32([1.0, 2.0]))

        cloned = trajectory.clone()
        self.assertIsNot(cloned, trajectory)
        np.testing.assert_array_equal(cloned.control_points, trajectory.control_points)
        self.assertFalse(
            np.shares_memory(cloned.control_points, trajectory.control_points)
        )
        np.testing.assert_array_equal(cloned.timing.knot_dt, trajectory.timing.knot_dt)
        cloned.control_points[0, 0, 0] = 9.0
        self.assertEqual(float(trajectory.control_points[0, 0, 0]), 0.0)
        cloned.joint_names[0] = "changed"
        self.assertEqual(trajectory.joint_names[0], "a")

        self.assertIs(trajectory.to("cpu"), trajectory)
        with self.assertRaises(RuntimeError):
            trajectory.to("cuda:0")
        _assert_raises_value(self, lambda: trajectory.to("bogus"))

        with self.assertRaises(NotImplementedError) as ctx:
            trajectory.interpolate(0.01)
        self.assertIn("CUDA", str(ctx.exception))
        _assert_raises_value(self, lambda: trajectory.interpolate(0.0), "positive")
        _assert_raises_value(self, lambda: trajectory.interpolate(-0.1), "positive")
        _assert_raises_value(self, lambda: trajectory.interpolate(float("nan")), "positive")
        _assert_raises_value(self, lambda: trajectory.interpolate(True), "positive")

        numpy_trajectory = trajectory.to_numpy()
        np.testing.assert_array_equal(
            numpy_trajectory.control_points, trajectory.control_points
        )
        self.assertIsInstance(numpy_trajectory.timing, UniformTiming)
        with _without_torch():
            with self.assertRaises(ImportError):
                trajectory.to_torch()
        with _with_fake_torch():
            torch_trajectory = trajectory.to_torch()
            self.assertIsInstance(torch_trajectory.control_points, _FakeTensor)
            self.assertIsInstance(torch_trajectory.timing.knot_dt, _FakeTensor)
            self.assertIsInstance(torch_trajectory.duration, _FakeTensor)
            np.testing.assert_allclose(
                torch_trajectory.duration.numpy(), _f32([0.1, 0.2]), atol=1e-6, rtol=0
            )
            roundtrip = torch_trajectory.to_numpy()
            self.assertIsInstance(roundtrip.control_points, np.ndarray)
            np.testing.assert_array_equal(
                roundtrip.control_points, trajectory.control_points
            )
            torch_time_opt = time_trajectory.to_torch()
            self.assertIsInstance(torch_time_opt.timing.controls, _FakeTensor)
            np.testing.assert_array_equal(
                torch_time_opt.duration.numpy(), _f32([1.0, 2.0])
            )

    def test_trajectory_validation_errors(self) -> None:
        control_points = _f32(np.zeros((2, 4, 3)))
        uniform = UniformTiming(_f32([0.1, 0.2]))
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(_f32(np.zeros((4, 3))), ["a", "b", "c"], uniform),
            "B,C,D",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(_f32(np.zeros((2, 3, 3))), ["a", "b", "c"], uniform),
            "four controls",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b", "c"], uniform, degree=4),
            "degree=3",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b", "c"], uniform, degree=True),
            "degree=3",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b"], uniform),
            "joint names",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "a", "c"], uniform),
            "duplicate",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "", "c"], uniform),
            "non-empty",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b", "c"], None),
            "UniformTiming or TimeOptTiming",
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(
                control_points, ["a", "b", "c"], UniformTiming(_f32([0.1]))
            ),
            "knot_dt must have shape [B]",
        )
        time_opt = TimeOptTiming(
            _f32(np.zeros((1, 32))), _f32(np.zeros((1, 3)))
        )
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b", "c"], time_opt),
            "TimeOpt controls must have shape [B,32]",
        )
        bad_time = TimeOptTiming(_f32(np.zeros((2, 32))), _f32(np.zeros((2, 3))))
        bad_time.time = _f32(np.zeros((2, 1)))
        _assert_raises_value(
            self,
            lambda: SplineTrajectory(control_points, ["a", "b", "c"], bad_time),
            "G >= 2",
        )


class ContentPathTests(unittest.TestCase):
    def test_defaults_resolve_at_call_time(self) -> None:
        with _patched_content_path_helpers("/tmp/robot_a", "/tmp/assets_a", "/tmp/scene_a"):
            first = ContentPath()
        self.assertEqual(first.robot_config_root_path, "/tmp/robot_a")
        self.assertEqual(first.robot_xrdf_root_path, "/tmp/robot_a")
        self.assertEqual(first.robot_urdf_root_path, "/tmp/assets_a")
        self.assertEqual(first.robot_asset_root_path, "/tmp/assets_a")
        self.assertEqual(first.scene_config_root_path, "/tmp/scene_a")
        self.assertEqual(first.world_asset_root_path, "/tmp/assets_a")

        with _patched_content_path_helpers("/tmp/robot_b", "/tmp/assets_b", "/tmp/scene_b"):
            second = ContentPath()
        self.assertEqual(second.robot_config_root_path, "/tmp/robot_b")
        self.assertEqual(second.robot_urdf_root_path, "/tmp/assets_b")
        self.assertEqual(second.scene_config_root_path, "/tmp/scene_b")
        self.assertEqual(first.robot_config_root_path, "/tmp/robot_a")
        self.assertEqual(first.robot_urdf_root_path, "/tmp/assets_a")

        content = __import__("curobo_py.content", fromlist=["_"])
        names = ("get_robot_configs_path", "get_assets_path", "get_scene_configs_path")
        saved = {name: getattr(content, name) for name in names}

        def _raise_unexpected() -> Any:
            raise AssertionError("ContentPath defaults must not be evaluated when roots are explicit")

        try:
            content.get_robot_configs_path = _raise_unexpected
            content.get_assets_path = _raise_unexpected
            content.get_scene_configs_path = _raise_unexpected
            explicit = ContentPath(
                robot_config_root_path="/r1",
                robot_xrdf_root_path="/r2",
                robot_urdf_root_path="/r3",
                robot_asset_root_path="/r4",
                scene_config_root_path="/r5",
                world_asset_root_path="/r6",
            )
        finally:
            for name, value in saved.items():
                setattr(content, name, value)
        self.assertEqual(explicit.robot_config_root_path, "/r1")
        self.assertEqual(explicit.world_asset_root_path, "/r6")

    def test_resolution_conflicts_and_configuration_path(self) -> None:
        roots = {
            "robot_config_root_path": "/root/cfg",
            "robot_xrdf_root_path": "/root/xrdf",
            "robot_urdf_root_path": "/root/urdf",
            "robot_asset_root_path": "/root/assets",
            "scene_config_root_path": "/root/scene",
            "world_asset_root_path": "/root/world",
        }
        path = ContentPath(
            **roots,
            robot_config_file="franka.yml",
            robot_xrdf_file="robot.xrdf",
            robot_urdf_file="robot.urdf",
            robot_asset_subroot_path="franka",
            scene_config_file="table.yml",
        )
        self.assertEqual(path.robot_config_absolute_path, os.path.join("/root/cfg", "franka.yml"))
        self.assertEqual(path.robot_xrdf_absolute_path, os.path.join("/root/xrdf", "robot.xrdf"))
        self.assertEqual(path.robot_urdf_absolute_path, os.path.join("/root/urdf", "robot.urdf"))
        self.assertEqual(path.robot_asset_absolute_path, os.path.join("/root/assets", "franka"))
        self.assertEqual(path.scene_config_absolute_path, os.path.join("/root/scene", "table.yml"))
        self.assertEqual(path.get_robot_configuration_path(), path.robot_config_absolute_path)

        xrdf_only = ContentPath(**roots, robot_xrdf_absolute_path="/abs/robot.xrdf")
        self.assertEqual(xrdf_only.get_robot_configuration_path(), "/abs/robot.xrdf")

        explicit = ContentPath(**roots, robot_config_absolute_path="/abs/franka.yml")
        self.assertEqual(explicit.robot_config_absolute_path, "/abs/franka.yml")

        path_objects = ContentPath(
            robot_config_root_path=Path("/root/cfg"),
            robot_xrdf_root_path=Path("/root/xrdf"),
            robot_urdf_root_path=Path("/root/urdf"),
            robot_asset_root_path=Path("/root/assets"),
            scene_config_root_path=Path("/root/scene"),
            world_asset_root_path=Path("/root/world"),
            robot_config_file=Path("franka.yml"),
        )
        self.assertEqual(path_objects.robot_config_absolute_path, "/root/cfg/franka.yml")

        none_configured = ContentPath(**roots)
        _assert_raises_value(
            self,
            lambda: none_configured.get_robot_configuration_path(),
            "No Robot configuration file found",
        )
        for key in (
            "robot_config",
            "robot_xrdf",
            "robot_urdf",
            "robot_asset",
            "scene_config",
        ):
            file_key = (
                "robot_asset_subroot_path" if key == "robot_asset" else f"{key}_file"
            )
            absolute_key = f"{key}_absolute_path"
            _assert_raises_value(
                self,
                lambda file_key=file_key, absolute_key=absolute_key: ContentPath(
                    **roots, **{file_key: "x", absolute_key: "/abs/x"}
                ),
                "cannot be provided together",
            )
        _assert_raises_value(
            self, lambda: ContentPath(**roots, robot_config_file=3), "path string"
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            explicit.robot_config_root_path = "/other"


class _SurfaceComparator(unittest.TestCase):
    def test_t8_types_match_t1_surface(self) -> None:
        surface_path = Path(__file__).resolve().parent / "api_surface.json"
        surface = json.loads(surface_path.read_text(encoding="utf-8"))
        expected_all = list(surface["modules"]["curobo.types"]["all"])
        self.assertEqual(list(curobo_types.__all__), expected_all)
        for name in _T8_CLASS_NAMES:
            self.assertIn(name, curobo_types.__all__)
        targets = {
            f"curobo.types.{name}": getattr(curobo_types, name)
            for name in _T8_CLASS_NAMES
        }
        total_mismatches = 0
        for qualified_name, cls in targets.items():
            record = surface["symbols"][qualified_name]
            errors = self._compare_class(cls, record)
            print(f"T1 surface {qualified_name}: mismatches={len(errors)}")
            if errors:
                total_mismatches += len(errors)
                self.fail(f"{qualified_name}: T1 surface mismatches: {errors[:20]}")
        print(f"T1 surface total mismatches for 12 classes: {total_mismatches}")
        self.assertEqual(total_mismatches, 0)

    @staticmethod
    def _literal_matches(value: Any, python_type: str, expected: Any) -> bool:
        if python_type == "NoneType":
            return value is None
        if python_type == "bool":
            return type(value) is bool and value == expected
        if python_type == "int":
            return type(value) is int and value == expected
        if python_type == "float":
            return type(value) is float and value == expected
        if python_type == "str":
            return type(value) is str and value == expected
        if python_type == "tuple":
            return type(value) is tuple and list(value) == list(expected)
        if python_type == "list":
            return type(value) is list and list(value) == list(expected)
        if python_type == "dict":
            return type(value) is dict and dict(value) == dict(expected)
        return True

    @classmethod
    def _check_default(
        cls,
        desc: Any,
        has_default: bool,
        actual_default: Any,
        actual_factory: Any,
        is_field: bool,
        errors: list[str],
        context: str,
    ) -> None:
        if desc is None:
            if has_default:
                errors.append(f"{context}: expected required, actual has default")
            return
        if not has_default:
            errors.append(
                f"{context}: expected default {desc.get('descriptor')}, actual missing"
            )
            return
        kind = desc.get("kind")
        actual_is_factory = (
            actual_factory is not dataclasses.MISSING and actual_factory is not None
        ) or actual_default is _HAS_FACTORY
        if kind == "literal":
            if actual_is_factory:
                errors.append(f"{context}: literal expected, actual factory")
            elif not cls._literal_matches(
                actual_default,
                desc.get("python_type", ""),
                desc.get("value"),
            ):
                errors.append(
                    f"{context}: literal expected {desc.get('value')!r}/"
                    f"{desc.get('python_type')}, actual {actual_default!r}"
                )
        elif kind == "factory":
            if is_field:
                if not callable(actual_factory):
                    errors.append(
                        f"{context}: expected default_factory, actual {actual_factory!r}"
                    )
            elif actual_default is not _HAS_FACTORY and not callable(actual_default):
                errors.append(f"{context}: expected factory default, actual {actual_default!r}")
        elif kind == "opaque":
            if is_field and actual_factory is dataclasses.MISSING and actual_default is dataclasses.MISSING:
                errors.append(f"{context}: opaque default expected present")
        else:
            errors.append(f"{context}: unknown default descriptor kind {kind}")

    @classmethod
    def _check_params(
        cls,
        expected: list[dict[str, Any]],
        actual: list[inspect.Parameter],
        errors: list[str],
        context: str,
    ) -> None:
        expected_names = [param["name"] for param in expected]
        actual_names = [param.name for param in actual]
        if expected_names != actual_names:
            errors.append(
                f"{context}: parameters expected {expected_names}, actual {actual_names}"
            )
            return
        for expected_param, actual_param in zip(expected, actual):
            if actual_param.kind.name != expected_param["kind"]:
                errors.append(
                    f"{context}.{expected_param['name']}: kind expected "
                    f"{expected_param['kind']}, actual {actual_param.kind.name}"
                )
            expected_default = expected_param.get("default")
            expected_required = bool(expected_param.get("required", False))
            if (actual_param.default is _EMPTY) != expected_required:
                errors.append(
                    f"{context}.{expected_param['name']}: required expected "
                    f"{expected_required}, actual "
                    f"{actual_param.default is _EMPTY}"
                )
            cls._check_default(
                expected_default,
                actual_param.default is not _EMPTY,
                actual_param.default,
                dataclasses.MISSING,
                False,
                errors,
                f"{context}.{expected_param['name']}",
            )

    @classmethod
    def _compare_class(cls, target_cls: type, record: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        is_dataclass = bool(record.get("is_dataclass"))
        if is_dataclass:
            if not dataclasses.is_dataclass(target_cls):
                return [f"expected dataclass {record.get('class_name')}"]
            dc_record = record.get("dataclass") or {}
            params = getattr(target_cls, "__dataclass_params__", None)
            if params is not None:
                if bool(getattr(params, "frozen", False)) != bool(dc_record.get("frozen")):
                    errors.append(
                        f"frozen expected {dc_record.get('frozen')}, actual "
                        f"{getattr(params, 'frozen', None)}"
                    )
                if bool(getattr(params, "kw_only", False)) != bool(dc_record.get("kw_only")):
                    errors.append(
                        f"kw_only expected {dc_record.get('kw_only')}, actual "
                        f"{getattr(params, 'kw_only', None)}"
                    )
            fields = list(dataclasses.fields(target_cls))
            field_map = {field.name: field for field in fields}
            expected_fields = list(dc_record.get("fields", []))
            if [field.name for field in fields] != [field["name"] for field in expected_fields]:
                errors.append(
                    f"fields expected {[f['name'] for f in expected_fields]}, "
                    f"actual {[f.name for f in fields]}"
                )
            for expected_field in expected_fields:
                actual_field = field_map.get(expected_field["name"])
                if actual_field is None:
                    continue
                if bool(getattr(actual_field, "kw_only", False)) != bool(
                    expected_field.get("kw_only", False)
                ):
                    errors.append(f"field {expected_field['name']}: kw_only mismatch")
                if bool(getattr(actual_field, "init", True)) != bool(
                    expected_field.get("init", True)
                ):
                    errors.append(f"field {expected_field['name']}: init mismatch")
                has_default = (
                    actual_field.default is not dataclasses.MISSING
                    or actual_field.default_factory is not dataclasses.MISSING
                )
                if has_default == bool(expected_field.get("required", False)):
                    errors.append(f"field {expected_field['name']}: required mismatch")
                cls._check_default(
                    expected_field.get("default"),
                    has_default,
                    actual_field.default,
                    actual_field.default_factory,
                    True,
                    errors,
                    f"field {expected_field['name']}",
                )
        elif dataclasses.is_dataclass(target_cls):
            errors.append("expected non-dataclass")
        constructor = record.get("constructor") or {}
        if constructor.get("source") != "not_defined":
            try:
                signature = inspect.signature(target_cls)
            except (TypeError, ValueError) as exc:
                errors.append(f"constructor signature not inspectable: {exc}")
            else:
                cls._check_params(
                    list(constructor.get("parameters", [])),
                    list(signature.parameters.values()),
                    errors,
                    "__init__",
                )
        for member_name, member in (record.get("members") or {}).items():
            member_kind = member["kind"]
            if member.get("is_dataclass_field") and member_kind == "attribute":
                if is_dataclass and member_name not in {
                    field.name for field in dataclasses.fields(target_cls)
                }:
                    errors.append(f"member {member_name}: dataclass field missing")
                continue
            try:
                raw = inspect.getattr_static(target_cls, member_name)
                has_static = True
            except AttributeError:
                raw = None
                has_static = False
            if not has_static:
                if member_kind == "attribute" and member.get("scope") == "instance":
                    continue
                errors.append(f"member {member_name}: missing (expected {member_kind})")
                continue
            if isinstance(raw, property):
                actual_kind = "property"
            elif isinstance(raw, staticmethod):
                actual_kind = "staticmethod"
            elif isinstance(raw, classmethod):
                actual_kind = "classmethod"
            elif inspect.isfunction(raw) or inspect.isroutine(raw):
                actual_kind = "method"
            else:
                actual_kind = "attribute"
            if actual_kind != member_kind:
                errors.append(
                    f"member {member_name}: kind expected {member_kind}, actual {actual_kind}"
                )
                continue
            if member_kind in ("method", "staticmethod", "classmethod"):
                function = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
                params = list(inspect.signature(function).parameters.values())
                implicit = member.get("implicit_parameter")
                if implicit is not None:
                    if not params:
                        errors.append(
                            f"member {member_name}: missing implicit parameter {implicit}"
                        )
                        continue
                    params = params[1:]
                cls._check_params(
                    member.get("parameters", []),
                    params,
                    errors,
                    f"member {member_name}",
                )
            elif member_kind == "property":
                assert raw.fget is not None
                params = list(inspect.signature(raw.fget).parameters.values())[1:]
                cls._check_params(
                    member.get("parameters", []),
                    params,
                    errors,
                    f"member {member_name}",
                )
                if bool(raw.fset is not None) != bool(member.get("has_setter")):
                    errors.append(f"member {member_name}: setter presence mismatch")
            elif member_kind == "attribute" and member.get("enum_member"):
                if not isinstance(raw, enum.Enum):
                    errors.append(
                        f"member {member_name}: expected enum member, actual {type(raw).__name__}"
                    )
                else:
                    default = member.get("default") or {}
                    if default.get("kind") == "literal":
                        expected = default.get("value")
                        if type(raw.value) is not int or raw.value != expected:
                            errors.append(
                                f"member {member_name}: enum value expected {expected!r}, "
                                f"actual {raw.value!r}"
                            )
            elif member_kind == "attribute":
                default = member.get("default")
                if (
                    member.get("has_default")
                    and isinstance(default, dict)
                    and default.get("kind") == "literal"
                ):
                    if not cls._literal_matches(
                        raw, default.get("python_type", ""), default.get("value")
                    ):
                        errors.append(
                            f"member {member_name}: attribute value expected "
                            f"{default.get('value')!r}, actual {raw!r}"
                        )
        return errors


class NoTorchImportTests(unittest.TestCase):
    def test_import_and_use_do_not_import_torch_or_yaml(self) -> None:
        script = """
import sys
import numpy as np
from curobo_py.types import (
    CameraObservation, ContentPath, DeviceCfg, LidarObservation, Pose,
    SplineLayout, SplineTrajectory, TimeOptTiming, ToolPose,
    ToolPoseCriteria, ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget, ToolVelocityLimitCriteria, UniformTiming,
)
criteria = ToolPoseCriteria.track_pose()
assert criteria.terminal_position_projector.shape == (3, 3)
relative = ToolRelativeTransformCriteria.rigid()
assert relative.enabled
velocity = ToolVelocityLimitCriteria.limit(1.0, 0.5)
assert float(velocity.max_linear_speed) == 1.0
target_pose = ToolPose(["base"], np.zeros((1, 1, 1, 3), dtype=np.float32), np.array([[[[1.0, 0.0, 0.0, 0.0]]]], dtype=np.float32))
target = ToolRelativeTransformTarget.from_tool_pose(target_pose, "base")
assert target.position.shape == (1, 1, 3)
camera = CameraObservation(depth_image=np.ones((2, 2), dtype=np.float32))
camera.filter_depth()
assert camera.depth_image.shape == (2, 2)
lidar = LidarObservation(range_image=np.ones((1, 2, 2), dtype=np.float32))
assert lidar.shape == (1, 2, 2)
layout = SplineLayout(num_knots=10)
assert layout.native_horizon == 57
uniform = UniformTiming([0.1])
trajectory = SplineTrajectory(np.zeros((1, 4, 1), dtype=np.float32), ["a"], uniform)
assert trajectory.duration.shape == (1,)
timeopt = TimeOptTiming(np.zeros((1, 32), dtype=np.float32), np.zeros((1, 2), dtype=np.float32))
assert timeopt.time.shape == (1, 2)
path = ContentPath(
    robot_config_root_path="/r1", robot_xrdf_root_path="/r2",
    robot_urdf_root_path="/r3", robot_asset_root_path="/r4",
    scene_config_root_path="/r5", world_asset_root_path="/r6",
)
assert path.robot_config_root_path == "/r1"
try:
    criteria.to_torch()
except ImportError:
    pass
else:
    raise AssertionError("expected ImportError for missing torch")
assert "torch" not in sys.modules
assert "yaml" not in sys.modules
print("NO_TORCH_YAML_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("NO_TORCH_YAML_OK", proc.stdout)
        self.assertNotIn("torch", proc.stderr)
        self.assertNotIn("yaml", proc.stderr)


if __name__ == "__main__":
    unittest.main()
