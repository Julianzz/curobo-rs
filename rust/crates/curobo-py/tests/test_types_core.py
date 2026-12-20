# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import math
import sys
import types as pytypes
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from curobo_py import types as curobo_types
from curobo_py.types import (
    DeviceCfg,
    GoalToolPose,
    JointState,
    KinematicsState,
    Pose,
    RobotState,
    ToolPose,
)

_MISSING = object()
_HAS_FACTORY = getattr(dataclasses, "_HAS_DEFAULT_FACTORY", object())
_EMPTY = inspect.Parameter.empty


@contextlib.contextmanager
def _without_torch():
    saved = sys.modules.pop("torch", _MISSING)
    try:
        yield
    finally:
        if saved is not _MISSING:
            sys.modules["torch"] = saved


@contextlib.contextmanager
def _sys_modules_entry(name: str, value: object):
    saved = sys.modules.get(name, _MISSING)
    sys.modules[name] = value
    try:
        yield
    finally:
        if saved is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __str__(self) -> str:
        return f"torch.{self.name}"


class _FakeTensor:
    def __init__(
        self,
        array: object,
        *,
        device: str = "cpu",
        dtype: str = "float32",
        requires_grad: bool = False,
    ):
        self._array = np.asarray(array)
        self.device = device
        self.dtype = _FakeDType(dtype)
        self.requires_grad = requires_grad

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(
            self._array,
            device=self.device,
            dtype=self.dtype.name,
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
            dtype=self.dtype.name,
            requires_grad=self.requires_grad,
        )

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(
            self._array.copy(),
            device=self.device,
            dtype=self.dtype.name,
            requires_grad=self.requires_grad,
        )

    def to(self, *, device: Any = None, dtype: Any = None) -> "_FakeTensor":
        array = self._array
        name = self.dtype.name
        if dtype is not None:
            name = dtype.name if isinstance(dtype, _FakeDType) else str(dtype).replace("torch.", "")
            if name == "float32":
                array = array.astype(np.float32, copy=False)
            elif name == "int8":
                array = array.astype(np.int8, copy=False)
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
    module.int8 = _FakeDType("int8")
    module.from_numpy = lambda array: _FakeTensor(np.array(array, copy=False))
    module.is_tensor = lambda value: isinstance(value, _FakeTensor)
    return module


def _f32(values: Any) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _assert_raises_value(test: unittest.TestCase, call: Any, fragment: str | None = None) -> None:
    with test.assertRaises(ValueError) as ctx:
        call()
    test.assertIs(type(ctx.exception), ValueError)
    if fragment is not None:
        test.assertIn(fragment, str(ctx.exception))


class PoseTests(unittest.TestCase):
    def test_from_list_wxyz_and_q_xyzw_roundtrip(self) -> None:
        pose = Pose.from_list([0.5, 0.25, 0.75, 0.7071068, 0.0, 0.0, 0.7071068])
        self.assertEqual(pose.position.shape, (1, 3))
        self.assertEqual(pose.quaternion.shape, (1, 4))
        self.assertEqual(pose.position.dtype, np.float32)
        self.assertEqual(pose.quaternion.dtype, np.float32)
        np.testing.assert_allclose(
            pose.position, _f32([[0.5, 0.25, 0.75]]), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            pose.quaternion, _f32([[0.7071068, 0.0, 0.0, 0.7071068]]), atol=1e-6, rtol=0
        )
        self.assertEqual(pose.batch_size, 1)
        self.assertEqual(pose.name, "ee_link")
        self.assertFalse(pose.normalize_rotation)
        np.testing.assert_allclose(
            pose.tolist(),
            [0.5, 0.25, 0.75, 0.7071068, 0.0, 0.0, 0.7071068],
            atol=1e-6,
            rtol=0,
        )

        xyzw = Pose.from_list(
            [0.5, 0.25, 0.75, 0.0, 0.0, 0.7071068, 0.7071068], q_xyzw=True
        )
        np.testing.assert_allclose(
            xyzw.quaternion, _f32([[0.7071068, 0.0, 0.0, 0.7071068]]), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            xyzw.to_list(q_xyzw=True),
            [0.5, 0.25, 0.75, 0.0, 0.0, 0.7071068, 0.7071068],
            atol=1e-6,
            rtol=0,
        )

    def test_from_batch_list_and_q_xyzw_swap(self) -> None:
        batch = Pose.from_batch_list(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.assertEqual(batch.position.shape, (2, 3))
        self.assertEqual(batch.quaternion.shape, (2, 4))
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(len(batch), 2)
        np.testing.assert_allclose(
            batch.quaternion[1], _f32([0.0, 0.0, 0.0, 1.0]), atol=1e-6, rtol=0
        )
        swapped = Pose.from_batch_list(
            [[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]], q_xyzw=True
        )
        np.testing.assert_allclose(
            swapped.quaternion[0], _f32([1.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=0
        )

    def test_from_numpy_and_numpy_storage(self) -> None:
        source_pos = _f32([[1.0, 2.0, 3.0]])
        source_quat = _f32([[1.0, 0.0, 0.0, 0.0]])
        pose = Pose.from_numpy(source_pos, source_quat)
        self.assertIsInstance(pose.position, np.ndarray)
        self.assertIsInstance(pose.quaternion, np.ndarray)
        np.testing.assert_array_equal(pose.position, source_pos)
        np.testing.assert_array_equal(pose.quaternion, source_quat)
        casted = Pose.from_numpy([[1, 2, 3]], [[1, 0, 0, 0]])
        self.assertEqual(casted.position.dtype, np.float32)
        self.assertEqual(casted.quaternion.dtype, np.float32)

        direct = Pose(position=_f32([[0.0, 0.0, 0.0]]), quaternion=_f32([[1.0, 0.0, 0.0, 0.0]]))
        self.assertIsInstance(direct.position, np.ndarray)
        self.assertIsInstance(direct.rotation, type(None))

    def test_normalize_rotation_policy_matches_python(self) -> None:
        unnormalized = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[2.0, 0.0, 0.0, 0.0]]),
            normalize_rotation=False,
        )
        np.testing.assert_array_equal(unnormalized.quaternion, _f32([[2.0, 0.0, 0.0, 0.0]]))

        normalized = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[2.0, 0.0, 0.0, 0.0]]),
            normalize_rotation=True,
        )
        np.testing.assert_allclose(
            normalized.quaternion, _f32([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6, rtol=0
        )

        negative_w = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[-1.0, 0.0, 0.0, 0.0]]),
            normalize_rotation=True,
        )
        np.testing.assert_allclose(
            negative_w.quaternion, _f32([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6, rtol=0
        )

        scaled = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[2.0, 2.0, 0.0, 0.0]]),
            normalize_rotation=True,
        )
        np.testing.assert_allclose(
            scaled.quaternion,
            _f32([[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]]),
            atol=1e-6,
            rtol=0,
        )

        zero_w = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[0.0, 0.0, 2.0, 0.0]]),
            normalize_rotation=True,
        )
        np.testing.assert_allclose(
            zero_w.quaternion, _f32([[0.0, 0.0, 1.0, 0.0]]), atol=1e-6, rtol=0
        )

        zero_norm = Pose(
            position=_f32([[0.0, 0.0, 0.0]]),
            quaternion=_f32([[0.0, 0.0, 0.0, 0.0]]),
            normalize_rotation=True,
        )
        np.testing.assert_array_equal(zero_norm.quaternion, _f32([[0.0, 0.0, 0.0, 0.0]]))

    def test_from_matrix_and_matrix_roundtrip(self) -> None:
        quarter = Pose.from_list(
            [1.0, 2.0, 3.0, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
        )
        matrix = quarter.get_matrix()
        self.assertEqual(matrix.shape, (1, 4, 4))
        np.testing.assert_allclose(
            matrix[0, :3, :3],
            _f32([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(matrix[0, :3, 3], _f32([1.0, 2.0, 3.0]), atol=1e-6, rtol=0)

        roundtrip = Pose.from_matrix(matrix)
        self.assertEqual(roundtrip.position.shape, (1, 3))
        self.assertEqual(roundtrip.quaternion.shape, (1, 4))
        self.assertEqual(roundtrip.rotation.shape, (1, 3, 3))
        self.assertTrue(roundtrip.normalize_rotation)
        self.assertGreaterEqual(float(roundtrip.quaternion[0, 0]), 0.0)
        np.testing.assert_allclose(roundtrip.position, quarter.position, atol=1e-6, rtol=0)
        np.testing.assert_allclose(roundtrip.quaternion, quarter.quaternion, atol=1e-6, rtol=0)
        self.assertTrue(quarter == roundtrip)

        two_d = Pose.from_matrix(
            _f32(
                [
                    [1.0, 0.0, 0.0, 4.0],
                    [0.0, 1.0, 0.0, 5.0],
                    [0.0, 0.0, 1.0, 6.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
        )
        self.assertEqual(two_d.position.shape, (1, 3))
        np.testing.assert_allclose(two_d.position, _f32([[4.0, 5.0, 6.0]]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            two_d.quaternion, _f32([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6, rtol=0
        )

        bad_shape = _assert_raises_value
        bad_shape(self, lambda: Pose.from_matrix(_f32([1.0, 2.0, 3.0])), "from_matrix")
        bad_shape(self, lambda: Pose.from_matrix(_f32([[1.0, 0.0], [0.0, 1.0]])), "from_matrix")

    def test_get_pose_vector_matrix_affine_and_out_buffers(self) -> None:
        pose = Pose.from_list([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(
            pose.get_pose_vector(), _f32([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]]), atol=1e-6, rtol=0
        )
        affine = pose.get_affine_matrix()
        self.assertEqual(affine.shape, (1, 3, 4))
        np.testing.assert_allclose(
            pose.get_numpy_affine_matrix(), affine, atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            pose.get_numpy_matrix(), pose.get_matrix(), atol=1e-6, rtol=0
        )
        buffer = np.zeros((1, 4, 4), dtype=np.float32)
        returned = pose.get_matrix(buffer)
        self.assertIs(returned, buffer)
        np.testing.assert_allclose(buffer, pose.get_matrix(), atol=1e-6, rtol=0)
        with self.assertRaises(ValueError):
            pose.get_matrix(np.zeros((1, 3, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            pose.get_affine_matrix(np.zeros((1, 4, 4), dtype=np.float32))

    def test_inverse_multiply_and_distance(self) -> None:
        pose = Pose.from_list(
            [1.0, 2.0, 3.0, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
        )
        inverse = pose.inverse()
        np.testing.assert_allclose(
            inverse.position, _f32([[-2.0, 1.0, -3.0]]), atol=1e-5, rtol=0
        )
        identity = pose.multiply(inverse)
        np.testing.assert_allclose(identity.position, _f32([[0.0, 0.0, 0.0]]), atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            np.abs(identity.quaternion), _f32([[1.0, 0.0, 0.0, 0.0]]), atol=1e-5, rtol=0
        )

        rotation = Pose.from_list(
            [0.0, 0.0, 0.0, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
        )
        translation = Pose.from_list([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        composed = rotation.multiply(translation)
        np.testing.assert_allclose(
            composed.position, _f32([[0.0, 1.0, 0.0]]), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            composed.quaternion,
            _f32([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]),
            atol=1e-6,
            rtol=0,
        )
        self.assertEqual(
            rotation.compute_offset_pose(translation).position.shape,
            composed.position.shape,
        )

        broadcast_left = Pose.from_list([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        broadcast_right = Pose.from_batch_list(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]]
        )
        broadcasted = broadcast_left.multiply(broadcast_right)
        self.assertEqual(broadcasted.position.shape, (2, 3))
        np.testing.assert_allclose(
            broadcasted.position,
            _f32([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
            atol=1e-6,
            rtol=0,
        )

        same = rotation.distance(rotation)
        np.testing.assert_allclose(same[0], _f32([0.0]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(same[1], _f32([[0.0]]), atol=1e-6, rtol=0)

        other = Pose.from_list([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        linear, angular = rotation.distance(other)
        np.testing.assert_allclose(linear, _f32([1.0]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            angular, _f32([[math.pi * 0.5]]), atol=1e-5, rtol=0
        )
        linear_phi, angular_phi = rotation.distance(other, use_phi3=True)
        np.testing.assert_allclose(linear_phi, _f32([1.0]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(angular_phi, _f32([0.5]), atol=1e-5, rtol=0)
        self.assertEqual(angular.shape, (1, 1))
        self.assertEqual(angular_phi.shape, (1,))
        self.assertFalse(rotation == other)

        local = pose.compute_local_pose(pose.multiply(translation))
        np.testing.assert_allclose(local.position, translation.position, atol=1e-5, rtol=0)

    def test_transform_points_and_batch_transforms(self) -> None:
        pose = Pose.from_list(
            [1.0, 2.0, 3.0, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
        )
        points = _f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        transformed = pose.transform_points(points)
        self.assertEqual(transformed.shape, (2, 3))
        np.testing.assert_allclose(
            transformed, _f32([[1.0, 3.0, 3.0], [0.0, 2.0, 3.0]]), atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(
            pose.transform_point(points), transformed, atol=1e-5, rtol=0
        )
        flat_points = _f32([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]).reshape(1, 2, 3)
        np.testing.assert_allclose(
            pose.transform_points(flat_points), transformed, atol=1e-5, rtol=0
        )
        buffer = np.zeros((2, 3), dtype=np.float32)
        self.assertIs(pose.transform_points(points, buffer), buffer)
        np.testing.assert_allclose(buffer, transformed, atol=1e-5, rtol=0)
        with self.assertRaises(NotImplementedError):
            pose.transform_points(points, gp_out=np.zeros((1, 3), dtype=np.float32))
        _assert_raises_value(self, lambda: pose.transform_points(_f32([1.0, 2.0, 3.0])))

        batch_points = points.reshape(1, 2, 3)
        batch_out = pose.batch_transform_points(batch_points)
        self.assertEqual(batch_out.shape, (1, 2, 3))
        np.testing.assert_allclose(batch_out[0], transformed, atol=1e-5, rtol=0)
        recovered = pose.batch_transform_points_inverse(batch_out)
        np.testing.assert_allclose(recovered, batch_points, atol=1e-5, rtol=0)
        with self.assertRaises(ValueError):
            pose.batch_transform_points(transformed)
        batch_pose = Pose.from_batch_list(
            [
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ]
        )
        two_batch_points = _f32([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]])
        out = batch_pose.batch_transform_points(two_batch_points)
        np.testing.assert_allclose(
            out.reshape(-1, 3), _f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), atol=1e-6, rtol=0
        )
        single_pose_points = Pose.from_list([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        broadcast_out = single_pose_points.batch_transform_points(two_batch_points)
        np.testing.assert_allclose(
            broadcast_out.reshape(-1, 3),
            _f32([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            atol=1e-6,
            rtol=0,
        )

    def test_euler_conversions(self) -> None:
        extrinsic = Pose.from_euler_xyz(_f32([0.0, 0.0, math.pi * 0.5]))
        np.testing.assert_allclose(
            extrinsic.quaternion,
            _f32([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(extrinsic.position, _f32([[0.0, 0.0, 0.0]]), atol=1e-6, rtol=0)
        intrinsic = Pose.from_euler_xyz_intrinsic(
            _f32([[0.0, 0.0, math.pi * 0.5]]), position=_f32([[1.0, 2.0, 3.0]])
        )
        np.testing.assert_allclose(
            intrinsic.quaternion,
            _f32([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(intrinsic.position, _f32([[1.0, 2.0, 3.0]]), atol=1e-6, rtol=0)
        _assert_raises_value(self, lambda: Pose.from_euler_xyz(_f32([0.0, 0.0])))

    def test_copy_clone_stack_cat_repeat_and_indexing(self) -> None:
        first = Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        second = Pose.from_list([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
        stacked = first.stack(second)
        self.assertEqual(stacked.position.shape, (2, 3))
        np.testing.assert_allclose(
            stacked.position, _f32([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]), atol=1e-6, rtol=0
        )
        catted = Pose.cat([first, second])
        np.testing.assert_allclose(catted.position, stacked.position, atol=1e-6, rtol=0)
        repeated = first.repeat(2)
        self.assertEqual(repeated.position.shape, (2, 3))
        np.testing.assert_allclose(repeated.position[1], _f32([0.0, 0.0, 0.0]), atol=1e-6, rtol=0)
        self.assertIs(first.repeat(1), first)

        repeated_seeds = stacked.repeat_seeds(2)
        self.assertEqual(repeated_seeds.position.shape, (4, 3))
        np.testing.assert_allclose(
            repeated_seeds.position[0], repeated_seeds.position[1], atol=0, rtol=0
        )
        np.testing.assert_allclose(
            repeated_seeds.position[2], repeated_seeds.position[3], atol=0, rtol=0
        )
        np.testing.assert_allclose(
            repeated_seeds.position[2], _f32([1.0, 2.0, 3.0]), atol=1e-6, rtol=0
        )

        clone = stacked.clone()
        self.assertEqual(clone.position.shape, (2, 3))
        clone.position[0, 0] = 42.0
        self.assertEqual(float(stacked.position[0, 0]), 0.0)
        np.testing.assert_allclose(
            stacked[1].position, _f32([[1.0, 2.0, 3.0]]), atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            stacked.get_index(1).position, _f32([[1.0, 2.0, 3.0]]), atol=1e-6, rtol=0
        )
        stacked[0] = second
        np.testing.assert_allclose(
            stacked.position[0], _f32([1.0, 2.0, 3.0]), atol=1e-6, rtol=0
        )

        target = Pose.from_batch_list(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]
        )
        target.copy_(stacked)
        np.testing.assert_allclose(target.position, stacked.position, atol=1e-6, rtol=0)
        _assert_raises_value(self, lambda: first.copy_(Pose()))

        unsqueezed = Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertIs(unsqueezed.unsqueeze(0), unsqueezed)
        self.assertEqual(unsqueezed.position.shape, (1, 1, 3))
        self.assertIs(unsqueezed.squeeze(0), unsqueezed)
        self.assertEqual(unsqueezed.position.shape, (1, 3))

        detach = first.detach()
        self.assertEqual(detach.position.shape, (1, 3))
        contiguous = first.contiguous()
        self.assertTrue(contiguous.position.flags.c_contiguous)
        self.assertEqual(first.get_rotation().shape, (1, 3, 3))
        self.assertEqual(first.get_rotation_matrix().shape, (1, 3, 3))

        kernel_pose = Pose.from_list([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
        _assert_raises_value(
            self,
            lambda: kernel_pose.apply_kernel(
                _f32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            ),
        )

    def test_to_device_cfg_and_torch_semantics(self) -> None:
        pose = Pose.from_list([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
        _assert_raises_value(self, lambda: pose.to())
        converted = pose.to(DeviceCfg())
        self.assertIsInstance(converted, Pose)
        np.testing.assert_array_equal(converted.position, pose.position)
        with self.assertRaises(RuntimeError):
            pose.to(device="cuda:0")
        self.assertIsInstance(pose.to(device="cpu"), Pose)

        with _without_torch():
            self.assertNotIn("torch", sys.modules)
            with self.assertRaises(ImportError) as ctx:
                pose.to_torch()
            self.assertIs(type(ctx.exception), ImportError)
            self.assertIn("PyTorch", str(ctx.exception))
            self.assertNotIn("torch", sys.modules)
            with self.assertRaises(ImportError):
                Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device_cfg=DeviceCfg(tensor_backend="torch"))

        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_pose = pose.to_torch()
            self.assertIsInstance(torch_pose.position, _FakeTensor)
            self.assertIsInstance(torch_pose.quaternion, _FakeTensor)
            np.testing.assert_allclose(torch_pose.position.numpy(), pose.position, atol=1e-6, rtol=0)
            np.testing.assert_allclose(
                torch_pose.quaternion.numpy(), pose.quaternion, atol=1e-6, rtol=0
            )
            roundtrip = torch_pose.to_numpy()
            self.assertIsInstance(roundtrip.position, np.ndarray)
            np.testing.assert_allclose(roundtrip.position, pose.position, atol=1e-6, rtol=0)
            np.testing.assert_allclose(roundtrip.quaternion, pose.quaternion, atol=1e-6, rtol=0)
            torch_built = Pose.from_numpy(
                _f32([[1.0, 2.0, 3.0]]),
                _f32([[1.0, 0.0, 0.0, 0.0]]),
                device_cfg=DeviceCfg(tensor_backend="torch"),
            )
            self.assertIsInstance(torch_built.position, _FakeTensor)

    def test_malformed_inputs_raise_value_error(self) -> None:
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, float("nan")]))
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, float("inf")]))
        _assert_raises_value(self, lambda: Pose.from_list(["a", 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
        _assert_raises_value(self, lambda: Pose.from_numpy(_f32([1.0, 2.0]), _f32([[1.0, 0.0, 0.0, 0.0]])))
        _assert_raises_value(self, lambda: Pose.from_numpy(_f32([[1.0, 2.0, 3.0]]), _f32([[1.0, 0.0, 0.0]])))
        _assert_raises_value(self, lambda: Pose.from_numpy(_f32([[1.0, 2.0, 3.0]]), _f32([[1.0, 0.0, float("nan"), 0.0]])))
        _assert_raises_value(self, lambda: Pose(position=_f32(1.0), quaternion=_f32([[1.0, 0.0, 0.0, 0.0]])))
        _assert_raises_value(self, lambda: Pose.from_batch_list(_f32([[0.0, 0.0, 0.0]])))
        _assert_raises_value(
            self,
            lambda: Pose(
                position=_f32([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
                quaternion=_f32([[1.0, 0.0, 0.0, 0.0]]),
            ),
        )
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).distance(3))
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).multiply(3))
        _assert_raises_value(self, lambda: Pose.from_list([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).inverse())

        with _sys_modules_entry("torch", _fake_torch_module()):
            grad_tensor = _FakeTensor(_f32([[1.0, 0.0, 0.0, 0.0]]), requires_grad=True)
            with self.assertRaises(NotImplementedError):
                Pose(
                    position=_f32([[0.0, 0.0, 0.0]]),
                    quaternion=grad_tensor,
                )
            cuda_tensor = _FakeTensor(_f32([[1.0, 0.0, 0.0, 0.0]]), device="cuda:0")
            with self.assertRaises(RuntimeError):
                Pose(position=_f32([[0.0, 0.0, 0.0]]), quaternion=cuda_tensor)

    def test_requires_grad_raises_not_implemented(self) -> None:
        pose = Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        for flag in (True, False):
            with self.assertRaises(NotImplementedError):
                pose.requires_grad_(flag)


class ToolPoseTests(unittest.TestCase):
    def _tool_pose(self) -> ToolPose:
        position = np.zeros((2, 3, 2, 3), dtype=np.float32)
        position[..., 0] = 1.0
        position[:, :, 1, :] = 2.0
        quaternion = np.zeros((2, 3, 2, 4), dtype=np.float32)
        quaternion[..., 0] = 1.0
        quaternion[:, :, 1, :] = _f32([0.0, 0.0, 0.0, 1.0])
        return ToolPose(tool_frames=["frame_a", "frame_b"], position=position, quaternion=quaternion)

    def test_4d_shapes_properties_and_link_extraction(self) -> None:
        tool_pose = self._tool_pose()
        self.assertEqual(tool_pose.position.shape, (2, 3, 2, 3))
        self.assertEqual(tool_pose.quaternion.shape, (2, 3, 2, 4))
        self.assertEqual(tool_pose.batch_size, 2)
        self.assertEqual(tool_pose.horizon, 3)
        self.assertEqual(tool_pose.num_links, 2)
        self.assertEqual(tool_pose.shape, (2, 3, 2, 3))
        self.assertEqual(tool_pose.ndim, 4)
        self.assertEqual(tool_pose.device, "cpu")
        self.assertEqual(len(tool_pose), 2)

        link_pose = tool_pose.get_link_pose("frame_b")
        self.assertEqual(link_pose.position.shape, (6, 3))
        self.assertEqual(link_pose.quaternion.shape, (6, 4))
        self.assertEqual(link_pose.name, "frame_b")
        np.testing.assert_allclose(link_pose.position, _f32([[2.0, 2.0, 2.0]] * 6), atol=1e-6, rtol=0)
        contiguous = tool_pose.get_link_pose("frame_a", make_contiguous=True)
        self.assertTrue(contiguous.position.flags.c_contiguous)
        np.testing.assert_allclose(contiguous.position, _f32([[1.0, 0.0, 0.0]] * 6), atol=1e-6, rtol=0)
        _assert_raises_value(self, lambda: tool_pose.get_link_pose("missing"))
        dictionary = tool_pose.to_dict()
        self.assertEqual(set(dictionary.keys()), {"frame_a", "frame_b"})

        self.assertEqual(tool_pose[0].position.shape, (1, 3, 2, 3))
        self.assertIsInstance(tool_pose["frame_a"], Pose)

    def test_reorder_links_and_as_goal(self) -> None:
        tool_pose = self._tool_pose()
        reordered = tool_pose.reorder_links(["frame_b", "frame_a"])
        self.assertEqual(reordered.tool_frames, ["frame_b", "frame_a"])
        np.testing.assert_allclose(
            reordered.position[:, :, 0, :], tool_pose.position[:, :, 1, :], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            reordered.quaternion[:, :, 0, :], tool_pose.quaternion[:, :, 1, :], atol=1e-6, rtol=0
        )
        self.assertIs(tool_pose.reorder_links(["frame_a", "frame_b"]), tool_pose)
        _assert_raises_value(self, lambda: tool_pose.reorder_links(["missing"]))
        _assert_raises_value(self, lambda: tool_pose.reorder_links(["frame_a", "frame_a"]))

        goal = tool_pose.as_goal()
        self.assertIsInstance(goal, GoalToolPose)
        self.assertEqual(goal.position.shape, (2, 3, 2, 1, 3))
        self.assertEqual(goal.quaternion.shape, (2, 3, 2, 1, 4))
        np.testing.assert_allclose(goal.position[:, :, :, 0, :], tool_pose.position, atol=1e-6, rtol=0)
        goal_reordered = tool_pose.as_goal(["frame_b"])
        self.assertEqual(goal_reordered.tool_frames, ["frame_b"])
        self.assertEqual(goal_reordered.position.shape, (2, 3, 1, 1, 3))

    def test_copy_clone_detach_and_torch(self) -> None:
        tool_pose = self._tool_pose()
        clone = tool_pose.clone()
        clone.position[0, 0, 0, 0] = 99.0
        self.assertEqual(float(tool_pose.position[0, 0, 0, 0]), 1.0)
        copied = self._tool_pose()
        other = self._tool_pose()
        other.position[...] = 7.0
        copied.copy_(other)
        np.testing.assert_allclose(copied.position, other.position, atol=0, rtol=0)
        self.assertEqual(copied.tool_frames, other.tool_frames)
        _assert_raises_value(self, lambda: tool_pose.copy_(3))

        detached = tool_pose.detach()
        self.assertEqual(detached.position.shape, tool_pose.position.shape)
        self.assertEqual(tool_pose.contiguous().position.flags.c_contiguous, True)

        with _without_torch():
            with self.assertRaises(ImportError):
                tool_pose.to_torch()
        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_pose = tool_pose.to_torch()
            self.assertIsInstance(torch_pose.position, _FakeTensor)
            npy = torch_pose.to_numpy()
            np.testing.assert_allclose(npy.position, tool_pose.position, atol=0, rtol=0)
            np.testing.assert_allclose(npy.quaternion, tool_pose.quaternion, atol=0, rtol=0)

    def test_validation_and_requires_grad(self) -> None:
        position = np.zeros((2, 3, 2, 3), dtype=np.float32)
        quaternion = np.zeros((2, 3, 2, 4), dtype=np.float32)
        quaternion[..., 0] = 1.0
        _assert_raises_value(self, lambda: ToolPose(["a"], position[0], quaternion[0]))
        _assert_raises_value(
            self, lambda: ToolPose(["a", "b"], np.zeros((2, 3, 2, 2), dtype=np.float32), quaternion)
        )
        _assert_raises_value(
            self,
            lambda: ToolPose(
                ["a", "b"], position, np.zeros((2, 3, 2, 3), dtype=np.float32)
            ),
        )
        _assert_raises_value(self, lambda: ToolPose(["a"], position, quaternion))
        _assert_raises_value(self, lambda: ToolPose(["a", "a"], position, quaternion))
        _assert_raises_value(self, lambda: ToolPose(["a", ""], position, quaternion))
        bad = position.copy()
        bad[0, 0, 0, 0] = np.nan
        _assert_raises_value(self, lambda: ToolPose(["a", "b"], bad, quaternion))
        tool_pose = ToolPose(["a", "b"], position, quaternion)
        for flag in (True, False):
            with self.assertRaises(NotImplementedError):
                tool_pose.requires_grad_(flag)

    def test_goal_tool_pose_5d_from_poses_and_operations(self) -> None:
        pose_a = Pose.from_batch_list(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            ]
        )
        pose_b = Pose.from_batch_list(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ]
        )
        goal = GoalToolPose.from_poses({"a": pose_a, "b": pose_b}, num_goalset=2)
        self.assertEqual(goal.position.shape, (2, 1, 2, 2, 3))
        self.assertEqual(goal.quaternion.shape, (2, 1, 2, 2, 4))
        self.assertEqual(goal.batch_size, 2)
        self.assertEqual(goal.horizon, 1)
        self.assertEqual(goal.num_links, 2)
        self.assertEqual(goal.num_goalset, 2)
        self.assertEqual(goal.ndim, 5)
        self.assertEqual(goal.device, "cpu")
        self.assertEqual(len(goal), 2)
        link_a = goal.get_link_pose("a")
        self.assertEqual(link_a.position.shape, (4, 3))
        np.testing.assert_allclose(
            link_a.position,
            _f32([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]),
            atol=1e-6,
            rtol=0,
        )
        _assert_raises_value(self, lambda: goal.get_link_pose("missing"))
        ordered = GoalToolPose.from_poses(
            {"a": pose_a, "b": pose_b}, ordered_tool_frames=["b"], num_goalset=2
        )
        self.assertEqual(ordered.tool_frames, ["b"])
        self.assertEqual(ordered.position.shape, (2, 1, 1, 2, 3))
        reordered = goal.reorder_links(["b", "a"])
        np.testing.assert_allclose(
            reordered.position[:, :, 0, :, :], goal.position[:, :, 1, :, :], atol=1e-6, rtol=0
        )
        self.assertEqual(goal[0].position.shape, (1, 1, 2, 2, 3))
        self.assertIsInstance(goal["b"], Pose)
        self.assertEqual(set(goal.to_dict().keys()), {"a", "b"})

        _assert_raises_value(self, lambda: GoalToolPose.from_poses({}))
        _assert_raises_value(
            self, lambda: GoalToolPose.from_poses({"a": pose_a}, ordered_tool_frames=["b"])
        )
        _assert_raises_value(
            self, lambda: GoalToolPose.from_poses({"a": pose_a}, num_goalset=0)
        )
        _assert_raises_value(
            self, lambda: GoalToolPose.from_poses({"a": pose_a}, num_goalset=3)
        )
        _assert_raises_value(self, lambda: GoalToolPose.from_poses({"a": 3}))

        position = goal.position
        quaternion = goal.quaternion
        _assert_raises_value(
            self,
            lambda: GoalToolPose(
                ["a", "b"],
                position.reshape(2, 1, 2, 2, 3)[:, 0],
                quaternion.reshape(2, 1, 2, 2, 4)[:, 0],
            ),
        )
        _assert_raises_value(
            self,
            lambda: GoalToolPose(["a"], position, quaternion),
        )
        _assert_raises_value(
            self,
            lambda: GoalToolPose(["a", "b"], position, np.zeros((2, 1, 2, 2, 3), dtype=np.float32)),
        )
        bad = position.copy()
        bad[0, 0, 0, 0, 0] = np.inf
        _assert_raises_value(self, lambda: GoalToolPose(["a", "b"], bad, quaternion))
        for flag in (True, False):
            with self.assertRaises(NotImplementedError):
                goal.requires_grad_(flag)

        clone = goal.clone()
        clone.position[0, 0, 0, 0, 0] = 55.0
        self.assertEqual(float(goal.position[0, 0, 0, 0, 0]), 0.0)
        copied = GoalToolPose(
            ["a", "b"], np.zeros_like(position), np.tile(_f32([1.0, 0.0, 0.0, 0.0]), (2, 1, 2, 2, 1)).astype(np.float32)
        )
        copied.copy_(goal)
        np.testing.assert_allclose(copied.position, goal.position, atol=0, rtol=0)
        detached = goal.detach()
        self.assertEqual(detached.position.shape, goal.position.shape)
        with _without_torch():
            with self.assertRaises(ImportError):
                goal.to_torch()
        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_goal = goal.to_torch()
            self.assertIsInstance(torch_goal.position, _FakeTensor)
            np.testing.assert_allclose(
                torch_goal.to_numpy().position, goal.position, atol=0, rtol=0
            )


class JointStateTests(unittest.TestCase):
    def _state(self) -> JointState:
        return JointState.from_position(
            _f32([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
            joint_names=["joint_a", "joint_b", "joint_c"],
        )

    def test_from_position_from_numpy_from_list_zeros_and_state_tensor(self) -> None:
        state = self._state()
        self.assertEqual(state.position.shape, (2, 3))
        self.assertEqual(state.position.dtype, np.float32)
        self.assertEqual(state.velocity.shape, (2, 3))
        self.assertEqual(state.acceleration.shape, (2, 3))
        self.assertEqual(state.jerk.shape, (2, 3))
        np.testing.assert_array_equal(state.velocity, np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(state.jerk, np.zeros((2, 3), dtype=np.float32))
        self.assertEqual(state.joint_names, ["joint_a", "joint_b", "joint_c"])
        self.assertEqual(state.device, "cpu")
        self.assertEqual(state.shape, (2, 3))
        self.assertEqual(state.ndim, 2)
        self.assertEqual(state.dtype, np.float32)
        self.assertGreater(state.data_ptr(), 0)
        self.assertEqual(len(state), 2)
        self.assertEqual(state.aux_data, {})

        arr = _f32([[1.0, 2.0], [3.0, 4.0]])
        velocity = _f32([[0.5, 0.5], [1.0, 1.0]])
        acceleration = _f32([[0.1, 0.1], [0.2, 0.2]])
        jerk = _f32([[0.01, 0.01], [0.02, 0.02]])
        state_np = JointState.from_numpy(
            ["j0", "j1"], arr, velocity, acceleration, jerk
        )
        np.testing.assert_array_equal(state_np.position, arr)
        np.testing.assert_array_equal(state_np.velocity, velocity)
        np.testing.assert_array_equal(state_np.acceleration, acceleration)
        np.testing.assert_array_equal(state_np.jerk, jerk)
        zeros_filled = JointState.from_numpy(["j0", "j1"], arr)
        np.testing.assert_array_equal(zeros_filled.velocity, np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(zeros_filled.acceleration, np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(zeros_filled.jerk, np.zeros((2, 2), dtype=np.float32))

        listed = JointState.from_list(arr.tolist(), velocity.tolist(), acceleration.tolist(), DeviceCfg())
        np.testing.assert_allclose(listed.position, arr, atol=1e-6, rtol=0)
        np.testing.assert_allclose(listed.velocity, velocity, atol=1e-6, rtol=0)
        with _without_torch():
            with self.assertRaises(ImportError):
                JointState.from_list(arr.tolist(), velocity.tolist(), acceleration.tolist(), DeviceCfg(tensor_backend="torch"))

        zeros = JointState.zeros((2, 3), DeviceCfg(), joint_names=["a", "b", "c"])
        np.testing.assert_array_equal(zeros.position, np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(zeros.velocity, np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(zeros.acceleration, np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(zeros.jerk, np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(zeros.dt, np.ones((2,), dtype=np.float32))
        self.assertEqual(zeros.joint_names, ["a", "b", "c"])
        _assert_raises_value(self, lambda: JointState.zeros((), DeviceCfg()))
        _assert_raises_value(self, lambda: JointState.zeros((2, 0), DeviceCfg()))
        _assert_raises_value(self, lambda: JointState.zeros((2, -1), DeviceCfg()))

        packed = np.concatenate([arr, velocity, acceleration, jerk], axis=-1)
        unpacked = JointState.from_state_tensor(packed, joint_names=["j0", "j1"], dof=2)
        np.testing.assert_array_equal(unpacked.position, arr)
        np.testing.assert_array_equal(unpacked.velocity, velocity)
        np.testing.assert_array_equal(unpacked.acceleration, acceleration)
        np.testing.assert_array_equal(unpacked.jerk, jerk)
        _assert_raises_value(self, lambda: JointState.from_state_tensor(packed, dof=0))
        _assert_raises_value(self, lambda: JointState.from_state_tensor(packed[..., :-1], dof=2))

    def test_reorder_and_reindex(self) -> None:
        state = self._state()
        reordered = state.reorder(["joint_c", "joint_a"])
        self.assertEqual(reordered.joint_names, ["joint_c", "joint_a"])
        self.assertEqual(reordered.position.shape, (2, 2))
        np.testing.assert_array_equal(
            reordered.position, _f32([[2.0, 0.0], [5.0, 3.0]])
        )
        np.testing.assert_array_equal(
            reordered.velocity, np.zeros((2, 2), dtype=np.float32)
        )
        np.testing.assert_array_equal(state.position, _f32([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))
        self.assertEqual(state.joint_names, ["joint_a", "joint_b", "joint_c"])

        _assert_raises_value(self, lambda: state.reorder(["joint_c", "missing"]), "unknown")
        _assert_raises_value(self, lambda: state.reorder(["joint_c", "joint_c"]), "duplicate")
        _assert_raises_value(self, lambda: state.reorder([]))
        _assert_raises_value(self, lambda: state.reorder(["joint_c", ""]))
        _assert_raises_value(self, lambda: state.reorder(None))
        no_names = JointState.from_position(_f32([[0.0, 1.0, 2.0]]))
        _assert_raises_value(self, lambda: no_names.reorder(["a"]))

        in_place = self._state()
        in_place.reindex(["joint_b", "joint_a"])
        self.assertEqual(in_place.joint_names, ["joint_b", "joint_a"])
        np.testing.assert_array_equal(in_place.position, _f32([[1.0, 0.0], [4.0, 3.0]]))
        _assert_raises_value(self, lambda: in_place.reindex(["joint_b", "joint_b"]))
        _assert_raises_value(self, lambda: in_place.reindex(["nope"]))

    def test_clone_copy_and_field_preservation(self) -> None:
        state = self._state()
        state.aux_data["note"] = "value"
        clone = state.clone()
        self.assertEqual(clone.joint_names, state.joint_names)
        np.testing.assert_array_equal(clone.position, state.position)
        clone.position[0, 0] = 42.0
        clone.joint_names[0] = "changed"
        self.assertEqual(float(state.position[0, 0]), 0.0)
        self.assertEqual(state.joint_names[0], "joint_a")
        self.assertEqual(clone.aux_data, {})

        target = self._state()
        other = JointState.from_position(_f32([[9.0, 8.0, 7.0]]), joint_names=["x", "y", "z"])
        target.copy_(other, allow_clone=True)
        self.assertEqual(target.joint_names, ["x", "y", "z"])
        np.testing.assert_array_equal(target.position, _f32([[9.0, 8.0, 7.0]]))
        self.assertIsNot(target.velocity, other.velocity)
        np.testing.assert_array_equal(target.velocity, other.velocity)

        same_shape_target = self._state()
        same_shape_source = self._state()
        same_shape_source.position[...] = 6.0
        same_shape_target.copy_(same_shape_source, allow_clone=False)
        np.testing.assert_array_equal(same_shape_target.position, _f32([[6.0, 6.0, 6.0], [6.0, 6.0, 6.0]]))
        _assert_raises_value(
            self,
            lambda: self._state().copy_(
                JointState.from_position(_f32([[9.0, 8.0, 7.0]])),
                allow_clone=False,
            ),
        )

        data_target = self._state()
        data_source = self._state()
        data_source.position[...] = 5.0
        data_target.copy_data(data_source)
        np.testing.assert_array_equal(data_target.position, data_source.position)

        reference = self._state()
        reference_source = self._state()
        reference.copy_reference(reference_source)
        self.assertIs(reference.position, reference_source.position)
        self.assertIs(reference.joint_names, reference_source.joint_names)

        detached = self._state().detach()
        self.assertEqual(detached.position.shape, (2, 3))

    def test_indexing_setitem_unsqueeze_squeeze_and_view(self) -> None:
        state = self._state()
        first = state[0]
        self.assertEqual(first.position.shape, (3,))
        np.testing.assert_array_equal(first.position, _f32([0.0, 1.0, 2.0]))
        self.assertEqual(first.joint_names, state.joint_names)
        selected = state[[1, 0]]
        np.testing.assert_array_equal(
            selected.position, _f32([[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]])
        )
        sliced = state[0:1]
        self.assertEqual(sliced.position.shape, (1, 3))
        _assert_raises_value(self, lambda: state[2])
        _assert_raises_value(self, lambda: state[[0, 5]])

        assigned = self._state()
        replacement = JointState.from_position(
            _f32([9.0, 8.0, 7.0]), joint_names=["joint_a", "joint_b", "joint_c"]
        )
        assigned[1] = replacement
        np.testing.assert_array_equal(
            assigned.position[1], _f32([9.0, 8.0, 7.0])
        )
        _assert_raises_value(self, lambda: assigned.__setitem__(1, 3))

        unsqueezed = state.unsqueeze(0)
        self.assertEqual(unsqueezed.position.shape, (1, 2, 3))
        self.assertEqual(unsqueezed.velocity.shape, (1, 2, 3))
        self.assertEqual(unsqueezed.jerk.shape, (1, 2, 3))
        squeezed = unsqueezed.squeeze(0)
        self.assertEqual(squeezed.position.shape, (2, 3))
        flat = JointState.from_position(_f32([1.0, 2.0, 3.0]), joint_names=["a", "b", "c"])
        viewed = flat.view(1, 3)
        self.assertEqual(viewed.position.shape, (1, 3))
        _assert_raises_value(self, lambda: state.view(-1, 4))
        _assert_raises_value(self, lambda: state.view())

        zeros = JointState.zeros((4, 3), DeviceCfg(), joint_names=["a", "b", "c"])
        horizon_state = zeros.view(2, 2, 3)
        self.assertEqual(horizon_state.position.shape, (2, 2, 3))
        self.assertEqual(horizon_state.dt.shape, (2, 2))

    def test_to_numpy_and_to_torch(self) -> None:
        state = self._state()
        numpy_copy = state.to_numpy()
        self.assertIsInstance(numpy_copy.position, np.ndarray)
        np.testing.assert_array_equal(numpy_copy.position, state.position)
        np.testing.assert_array_equal(numpy_copy.velocity, state.velocity)
        self.assertEqual(numpy_copy.device_cfg.tensor_backend, "numpy")

        with _without_torch():
            self.assertNotIn("torch", sys.modules)
            with self.assertRaises(ImportError) as ctx:
                state.to_torch()
            self.assertIs(type(ctx.exception), ImportError)
            self.assertIn("PyTorch", str(ctx.exception))
            self.assertNotIn("torch", sys.modules)

        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_state = state.to_torch()
            self.assertEqual(torch_state.device_cfg.tensor_backend, "torch")
            self.assertIsInstance(torch_state.position, _FakeTensor)
            self.assertIsInstance(torch_state.velocity, _FakeTensor)
            np.testing.assert_allclose(torch_state.position.numpy(), state.position, atol=0, rtol=0)
            roundtrip = torch_state.to_numpy()
            self.assertIsInstance(roundtrip.position, np.ndarray)
            np.testing.assert_allclose(roundtrip.position, state.position, atol=0, rtol=0)
            self.assertEqual(roundtrip.device_cfg.tensor_backend, "numpy")
            cloned = torch_state.clone()
            self.assertIsInstance(cloned.position, _FakeTensor)

    def test_validation_errors_and_stubs(self) -> None:
        _assert_raises_value(self, lambda: JointState.from_position(_f32(1.0)))
        _assert_raises_value(self, lambda: JointState.from_position([1.0, float("nan"), 2.0]))
        _assert_raises_value(
            self,
            lambda: JointState(position=_f32([[0.0, 1.0]]), velocity=_f32([[0.0]])),
        )
        _assert_raises_value(
            self,
            lambda: JointState(position=_f32([[0.0, 1.0]]), acceleration=_f32([0.0, 1.0])),
        )
        _assert_raises_value(
            self,
            lambda: JointState.from_position(_f32([0.0, 1.0]), joint_names=["a"]),
        )
        _assert_raises_value(
            self,
            lambda: JointState.from_position(_f32([0.0, 1.0]), joint_names=["a", "a"]),
        )
        _assert_raises_value(
            self,
            lambda: JointState.from_position(_f32([0.0, 1.0]), joint_names=["a", ""]),
        )
        _assert_raises_value(
            self,
            lambda: JointState(position=_f32([0.0, 1.0]), aux_data=3),
        )
        _assert_raises_value(
            self,
            lambda: JointState(position=_f32([0.0, 1.0]), device_cfg="cpu"),
        )
        _assert_raises_value(
            self,
            lambda: JointState(position=_f32([0.0, 1.0]), dt=np.zeros((1, 1, 1), dtype=np.float32)),
        )
        with self.assertRaises(RuntimeError):
            JointState.zeros((2, 3), DeviceCfg(device="cuda:0"))

        state = self._state()
        stub_calls = (
            lambda: state.blend(None, state),
            lambda: state.get_state_tensor(),
            lambda: state.stack(state),
            lambda: state.cat(state, 0),
            lambda: state.repeat([2, 1]),
            lambda: state.repeat_seeds(2),
            lambda: state.apply_kernel(None),
            lambda: state.scale(0.1),
            lambda: state.scale_by_dt(0.1, 0.2),
            lambda: state.scale_time(0.2),
            lambda: state.calculate_fd_from_position(),
            lambda: state.get_augmented_joint_state(["joint_a"]),
            lambda: state.append_joints(state),
            lambda: state.gather_by_seed_index(0),
            lambda: state.copy_only_index(state, 0),
            lambda: state.copy_at_index(state, 0),
            lambda: state.copy_at_batch_seed_indices(state, 0, 0),
            lambda: state.get_trajectory_at_horizon_index(0),
            lambda: state.trim_trajectory(0),
            lambda: state.index_dof(0),
        )
        for index, call in enumerate(stub_calls):
            with self.subTest(index=index):
                with self.assertRaises(NotImplementedError):
                    call()


class RobotKinematicsStateTests(unittest.TestCase):
    def _tool_pose(self, batch: int = 1, horizon: int = 2) -> ToolPose:
        position = np.zeros((batch, horizon, 1, 3), dtype=np.float32)
        position[..., 0] = 1.0
        quaternion = np.zeros((batch, horizon, 1, 4), dtype=np.float32)
        quaternion[..., 0] = 1.0
        return ToolPose(["link"], position, quaternion)

    def _kinematics(self, batch: int = 1, horizon: int = 2) -> KinematicsState:
        return KinematicsState(
            tool_poses=self._tool_pose(batch, horizon),
            tool_jacobians=np.zeros((batch, horizon, 1, 6, 3), dtype=np.float32),
            robot_spheres=np.ones((batch, horizon, 4, 4), dtype=np.float32),
            robot_com=np.ones((batch, horizon, 4), dtype=np.float32),
        )

    def test_kinematics_state_defaults_and_operations(self) -> None:
        empty = KinematicsState()
        self.assertIsNone(empty.tool_poses)
        self.assertIsNone(empty.get_link_spheres())
        self.assertEqual(empty.tool_frames, [])
        self.assertEqual(len(empty), 0)

        state = self._kinematics()
        self.assertEqual(len(state), 1)
        self.assertEqual(state.tool_frames, ["link"])
        self.assertEqual(state.robot_spheres.shape, (1, 2, 4, 4))
        self.assertEqual(state.robot_com.shape, (1, 2, 4))
        self.assertEqual(state.tool_jacobians.shape, (1, 2, 1, 6, 3))
        self.assertIsInstance(state.get_link_spheres(), np.ndarray)

        clone = state.clone()
        clone.robot_spheres[0, 0, 0, 0] = 99.0
        self.assertEqual(float(state.robot_spheres[0, 0, 0, 0]), 1.0)

        detached = state.detach()
        self.assertEqual(detached.robot_spheres.shape, state.robot_spheres.shape)

        target = self._kinematics()
        source = self._kinematics()
        source.robot_spheres[...] = 5.0
        source.tool_poses.position[...] = 3.0
        target.copy_(source)
        np.testing.assert_allclose(target.robot_spheres, source.robot_spheres, atol=0, rtol=0)
        np.testing.assert_allclose(target.tool_poses.position, source.tool_poses.position, atol=0, rtol=0)

        sliced = state[0]
        self.assertEqual(sliced.robot_spheres.shape, (2, 4, 4))
        self.assertEqual(sliced.tool_jacobians.shape, (2, 1, 6, 3))
        self.assertIsInstance(sliced.tool_poses, ToolPose)
        self.assertEqual(sliced.tool_poses.position.shape, (1, 2, 1, 3))

        with _without_torch():
            with self.assertRaises(ImportError):
                state.to_torch()
        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_state = state.to_torch()
            self.assertIsInstance(torch_state.robot_spheres, _FakeTensor)
            self.assertIsInstance(torch_state.tool_poses.position, _FakeTensor)
            roundtrip = torch_state.to_numpy()
            np.testing.assert_allclose(roundtrip.robot_spheres, state.robot_spheres, atol=0, rtol=0)

    def test_kinematics_validation(self) -> None:
        _assert_raises_value(self, lambda: KinematicsState(tool_poses=3))
        _assert_raises_value(
            self, lambda: KinematicsState(robot_spheres=np.zeros((2, 3), dtype=np.float32))
        )
        _assert_raises_value(
            self, lambda: KinematicsState(robot_com=np.zeros((2, 3), dtype=np.float32))
        )
        _assert_raises_value(
            self, lambda: KinematicsState(tool_jacobians=np.zeros((), dtype=np.float32))
        )
        bad = np.zeros((2, 4, 4), dtype=np.float32)
        bad[0, 0, 0] = np.nan
        _assert_raises_value(self, lambda: KinematicsState(robot_spheres=bad))

        geometry = pytypes.SimpleNamespace(
            cloned=False,
            detached=False,
            copied=False,
            clone=lambda: "cloned",
            detach=lambda: "detached",
        )
        state = KinematicsState(robot_collision_geometry=geometry)
        self.assertEqual(state.clone().robot_collision_geometry, "cloned")
        self.assertEqual(state.detach().robot_collision_geometry, "detached")
        assigned = KinematicsState()
        assigned.copy_(KinematicsState(robot_collision_geometry=geometry))
        self.assertIs(assigned.robot_collision_geometry, geometry)
        bad_geometry = KinematicsState(robot_collision_geometry=object())
        with self.assertRaises(NotImplementedError):
            bad_geometry.clone()
        with self.assertRaises(NotImplementedError):
            bad_geometry.detach()

    def test_robot_state_operations_and_validation(self) -> None:
        joint = JointState.from_position(
            _f32([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]),
            joint_names=["j0", "j1", "j2"],
        )
        state = RobotState(joint_state=joint)
        self.assertIsNone(state.robot_spheres)
        self.assertIsNone(state.link_poses)
        self.assertIsNone(state.tool_poses)
        self.assertIsNone(state.tool_jacobians)
        self.assertEqual(state.tool_frames, [])
        self.assertEqual(len(state), 1)
        self.assertGreater(state.data_ptr(), 0)
        _assert_raises_value(self, lambda: state.get_link_pose("link"))
        _assert_raises_value(self, lambda: RobotState(joint_state=3))
        _assert_raises_value(
            self,
            lambda: RobotState(
                joint_state=joint, joint_torque=np.zeros((1, 2, 2), dtype=np.float32)
            ),
        )
        bad_torque = np.zeros((1, 2, 3), dtype=np.float32)
        bad_torque[0, 0, 0] = np.nan
        _assert_raises_value(self, lambda: RobotState(joint_state=joint, joint_torque=bad_torque))
        _assert_raises_value(
            self,
            lambda: RobotState(joint_state=joint, cuda_robot_model_state=3),
        )

        kinematics = self._kinematics(batch=1, horizon=2)
        torque = np.zeros((1, 2, 3), dtype=np.float32)
        full = RobotState(
            joint_state=joint, joint_torque=torque, cuda_robot_model_state=kinematics
        )
        self.assertEqual(full.tool_frames, ["link"])
        self.assertIs(full.tool_poses, kinematics.tool_poses)
        self.assertIs(full.link_poses, kinematics.tool_poses)
        self.assertIs(full.tool_jacobians, kinematics.tool_jacobians)
        self.assertIs(full.robot_spheres, kinematics.robot_spheres)
        link_pose = full.get_link_pose("link")
        self.assertEqual(link_pose.position.shape, (2, 3))
        _assert_raises_value(self, lambda: full.get_link_pose("missing"))

        clone = full.clone()
        clone.joint_torque[...] = 9.0
        clone.joint_state.position[...] = 7.0
        self.assertEqual(float(full.joint_torque[0, 0, 0]), 0.0)
        self.assertEqual(float(full.joint_state.position[0, 0, 0]), 0.0)
        detached = full.detach()
        self.assertEqual(detached.joint_state.position.shape, (1, 2, 3))

        indexed = full[0]
        self.assertEqual(indexed.joint_state.position.shape, (2, 3))
        self.assertEqual(indexed.joint_torque.shape, (2, 3))
        self.assertIsInstance(indexed.tool_poses, ToolPose)
        self.assertEqual(indexed.tool_poses.position.shape, (1, 2, 1, 3))

        other = RobotState(
            joint_state=JointState.from_position(
                _f32([[[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]]]),
                joint_names=["j0", "j1", "j2"],
            ),
            joint_torque=np.ones((1, 2, 3), dtype=np.float32),
            cuda_robot_model_state=self._kinematics(batch=1, horizon=2),
        )
        other.cuda_robot_model_state.robot_spheres[...] = 4.0
        other.cuda_robot_model_state.tool_poses.position[...] = 2.0
        other.cuda_robot_model_state.tool_jacobians[...] = 3.0
        target = RobotState(
            joint_state=JointState.from_position(
                _f32([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
                joint_names=["j0", "j1", "j2"],
            ),
            joint_torque=np.zeros((1, 2, 3), dtype=np.float32),
            cuda_robot_model_state=self._kinematics(batch=1, horizon=2),
        )
        target.copy_(other)
        np.testing.assert_allclose(target.joint_state.position, other.joint_state.position, atol=0, rtol=0)
        np.testing.assert_allclose(target.joint_torque, other.joint_torque, atol=0, rtol=0)
        np.testing.assert_allclose(target.robot_spheres, other.robot_spheres, atol=0, rtol=0)
        np.testing.assert_allclose(target.tool_poses.position, other.tool_poses.position, atol=0, rtol=0)

        copied = target.copy_only_index(other, 0)
        self.assertIs(copied, target)
        np.testing.assert_allclose(target.joint_state.position, other.joint_state.position, atol=0, rtol=0)
        np.testing.assert_allclose(target.robot_spheres, other.robot_spheres, atol=0, rtol=0)
        np.testing.assert_allclose(target.joint_torque, other.joint_torque, atol=0, rtol=0)

        seeded_target = RobotState(
            joint_state=JointState.from_position(
                _f32([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
                joint_names=["j0", "j1", "j2"],
            ),
            joint_torque=np.zeros((1, 2, 3), dtype=np.float32),
            cuda_robot_model_state=self._kinematics(batch=1, horizon=2),
        )
        seeded_source = RobotState(
            joint_state=JointState.from_position(
                _f32([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]]),
                joint_names=["j0", "j1", "j2"],
            ),
            joint_torque=_f32([[[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]]]),
            cuda_robot_model_state=self._kinematics(batch=1, horizon=2),
        )
        seeded_source.cuda_robot_model_state.robot_spheres[...] = 4.0
        seeded_source.cuda_robot_model_state.tool_poses.position[...] = 2.0
        seeded_source.cuda_robot_model_state.tool_jacobians[...] = 3.0
        seeded_target.copy_at_batch_seed_indices(
            seeded_source, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
        )
        np.testing.assert_allclose(
            seeded_target.joint_state.position[0, 1], _f32([2.0, 2.0, 2.0]), atol=0, rtol=0
        )
        np.testing.assert_allclose(
            seeded_target.joint_state.position[0, 0], _f32([0.0, 0.0, 0.0]), atol=0, rtol=0
        )
        np.testing.assert_allclose(seeded_target.robot_spheres[0, 1], np.full((4, 4), 4.0, dtype=np.float32), atol=0, rtol=0)
        np.testing.assert_allclose(seeded_target.robot_spheres[0, 0], np.full((4, 4), 1.0, dtype=np.float32), atol=0, rtol=0)
        np.testing.assert_allclose(seeded_target.joint_torque[0, 1], _f32([6.0, 6.0, 6.0]), atol=0, rtol=0)

        with _without_torch():
            with self.assertRaises(ImportError):
                full.to_torch()
        with _sys_modules_entry("torch", _fake_torch_module()):
            torch_robot = full.to_torch()
            self.assertIsInstance(torch_robot.joint_state.position, _FakeTensor)
            self.assertIsInstance(torch_robot.cuda_robot_model_state.robot_spheres, _FakeTensor)
            roundtrip = torch_robot.to_numpy()
            np.testing.assert_allclose(
                roundtrip.joint_state.position, full.joint_state.position, atol=0, rtol=0
            )
            np.testing.assert_allclose(roundtrip.robot_spheres, full.robot_spheres, atol=0, rtol=0)


class _SurfaceComparator(unittest.TestCase):
    def test_implemented_types_match_t1_surface(self) -> None:
        surface_path = Path(__file__).resolve().parent / "api_surface.json"
        surface = json.loads(surface_path.read_text(encoding="utf-8"))
        targets = {
            "curobo.types.Pose": Pose,
            "curobo.types.ToolPose": ToolPose,
            "curobo.types.GoalToolPose": GoalToolPose,
            "curobo.types.JointState": JointState,
            "curobo.types.RobotState": RobotState,
            "curobo.kinematics.KinematicsState": KinematicsState,
        }
        total_mismatches = 0
        for qualified_name, cls in targets.items():
            record = surface["symbols"][qualified_name]
            errors = self._compare_class(cls, record)
            print(f"T1 surface {qualified_name}: mismatches={len(errors)}")
            if errors:
                total_mismatches += len(errors)
                self.fail(
                    f"{qualified_name}: T1 surface mismatches: {errors[:10]}"
                )
        print(f"T1 surface total mismatches for 6 classes: {total_mismatches}")
        self.assertEqual(total_mismatches, 0)
        for name in ("Pose", "ToolPose", "GoalToolPose", "JointState", "RobotState", "DeviceCfg"):
            self.assertIn(name, curobo_types.__all__)
        self.assertEqual(len(curobo_types.__all__), len(set(curobo_types.__all__)))

    @staticmethod
    def _literal_matches(value: Any, python_type: str) -> bool:
        if python_type == "NoneType":
            return value is None
        if python_type == "bool":
            return isinstance(value, bool)
        if python_type == "int":
            return isinstance(value, int) and not isinstance(value, bool)
        if python_type == "float":
            return isinstance(value, float)
        if python_type == "str":
            return isinstance(value, str)
        if python_type == "list":
            return isinstance(value, list)
        if python_type == "dict":
            return isinstance(value, dict)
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
                actual_default, desc.get("python_type", "")
            ) or actual_default != desc.get("value"):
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
            if not has_default:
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
            cls._check_default(
                expected_param.get("default"),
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
        if not dataclasses.is_dataclass(target_cls):
            errors.append("expected dataclass")
            return errors
        dc_record = record.get("dataclass") or {}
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
        constructor = record.get("constructor") or {}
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
                if member_name not in field_map:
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
        return errors


if __name__ == "__main__":
    unittest.main()
