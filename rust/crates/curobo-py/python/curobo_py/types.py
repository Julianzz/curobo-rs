# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public value and configuration types for curobo_py."""

from __future__ import annotations

import math
import os
from dataclasses import InitVar, dataclass, field
from enum import Enum, IntEnum
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._compat import (
    SUPPORTED_DTYPE,
    as_numpy,
    as_torch,
    as_torch_int8,
    is_torch_tensor,
    normalize_device,
    normalize_dtype,
    normalize_tensor_backend,
    require_torch,
    same_device,
)
from ._errors import not_implemented_error, runtime_error, value_error

__all__ = [
    "JointState",
    "RobotState",
    "Pose",
    "ToolPose",
    "GoalToolPose",
    "ToolRelativeTransformTarget",
    "ToolRelativeTransformCriteria",
    "ToolVelocityLimitCriteria",
    "ToolPoseCriteria",
    "PoseErrorFrame",
    "CameraObservation",
    "LidarObservation",
    "ContentPath",
    "DeviceCfg",
    "SplineLayout",
    "SplineTrajectory",
    "UniformTiming",
    "TimeOptTiming",
]


@dataclass(frozen=True)
class DeviceCfg:
    """Device and dtype configuration for tensor operations."""

    device: str = "cpu"
    dtype: str = SUPPORTED_DTYPE
    collision_geometry_dtype: str = SUPPORTED_DTYPE
    collision_gradient_dtype: str = SUPPORTED_DTYPE
    collision_distance_dtype: str = SUPPORTED_DTYPE
    tensor_backend: str = "numpy"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "device", normalize_device(self.device, context="DeviceCfg.device")
        )
        object.__setattr__(
            self, "dtype", normalize_dtype(self.dtype, context="DeviceCfg.dtype")
        )
        object.__setattr__(
            self,
            "collision_geometry_dtype",
            normalize_dtype(
                self.collision_geometry_dtype,
                context="DeviceCfg.collision_geometry_dtype",
            ),
        )
        object.__setattr__(
            self,
            "collision_gradient_dtype",
            normalize_dtype(
                self.collision_gradient_dtype,
                context="DeviceCfg.collision_gradient_dtype",
            ),
        )
        object.__setattr__(
            self,
            "collision_distance_dtype",
            normalize_dtype(
                self.collision_distance_dtype,
                context="DeviceCfg.collision_distance_dtype",
            ),
        )
        object.__setattr__(
            self,
            "tensor_backend",
            normalize_tensor_backend(
                self.tensor_backend, context="DeviceCfg.tensor_backend"
            ),
        )

    @staticmethod
    def from_basic(device: str, dev_id: int) -> "DeviceCfg":
        """Build a configuration from a device kind and numeric index."""
        if isinstance(dev_id, bool) or not isinstance(dev_id, int) or dev_id < 0:
            raise value_error(
                "DeviceCfg.from_basic",
                f"device index must be a non-negative integer, got {dev_id!r}",
            )
        if not isinstance(device, str) or not device:
            raise value_error(
                "DeviceCfg.from_basic",
                f"device must be a device-kind string, got {device!r}",
            )
        return DeviceCfg(device=f"{device}:{dev_id}")

    def to_device(self, data_tensor: Any) -> Any:
        """Convert input to a float32 torch tensor on the stage-1 CPU reference path."""
        return as_torch(
            data_tensor,
            device=self.device,
            dtype=self.dtype,
            name="DeviceCfg.to_device",
        )

    def to_int8_device(self, data_tensor: Any) -> Any:
        """Convert input to an int8 torch tensor on the stage-1 CPU reference path."""
        return as_torch_int8(
            data_tensor,
            device=self.device,
            name="DeviceCfg.to_int8_device",
        )

    def cpu(self) -> "DeviceCfg":
        """Return a copy with only the device replaced by ``cpu``."""
        return DeviceCfg(
            device="cpu",
            dtype=self.dtype,
            collision_geometry_dtype=self.collision_geometry_dtype,
            collision_gradient_dtype=self.collision_gradient_dtype,
            collision_distance_dtype=self.collision_distance_dtype,
            tensor_backend=self.tensor_backend,
        )

    def as_torch_dict(self) -> dict[str, Any]:
        """Return the torch ``device``/``dtype`` dictionary used by torch call sites."""
        torch = require_torch("DeviceCfg.as_torch_dict")
        device_factory = getattr(torch, "device", None)
        torch_device = device_factory("cpu") if callable(device_factory) else "cpu"
        return {
            "device": torch_device,
            "dtype": getattr(torch, "float32", SUPPORTED_DTYPE),
        }

    def is_same_torch_device(self, other: Any) -> bool:
        """Compare against a device label or torch.device, treating a missing index as 0."""
        return same_device(self.device, other)


def _np_array(value: object, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return as_numpy(value, name=name)


def _is_torch_array(value: object) -> bool:
    if value is None or isinstance(value, np.ndarray):
        return False
    if is_torch_tensor(value):
        return True
    return hasattr(value, "detach") or hasattr(value, "numpy")


def _storage_array(
    value: object,
    name: str,
    *,
    backend: str = "numpy",
    device: object = "cpu",
) -> Any:
    if backend == "numpy":
        return as_numpy(value, name=name)
    if backend == "torch":
        return as_torch(value, device=device, name=name)
    raise value_error(name, f"unknown tensor backend {backend!r}")


def _optional_storage(
    value: object,
    name: str,
    *,
    backend: str = "numpy",
    device: object = "cpu",
) -> Any:
    if value is None:
        return None
    return _storage_array(value, name=name, backend=backend, device=device)


def _array_device(value: object) -> Any:
    if value is None or isinstance(value, np.ndarray):
        return "cpu"
    device = getattr(value, "device", None)
    return device if device is not None else "cpu"


def _detach_array(value: object) -> Any:
    if value is None or isinstance(value, np.ndarray):
        return value
    detach = getattr(value, "detach", None)
    if callable(detach):
        return detach()
    return value


def _clone_array(value: object) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    detach = getattr(value, "detach", None)
    if callable(detach):
        return detach()
    return np.array(value, dtype=np.float32, copy=True)


def _copy_into(target: Any, source: Any, name: str) -> Any:
    if target is None or source is None:
        raise value_error(name, "cannot copy a missing tensor")
    if isinstance(target, np.ndarray):
        src = _np_array(source, name)
        if target.shape != src.shape:
            raise value_error(
                name,
                f"copy shape mismatch: target {target.shape} != source {src.shape}",
            )
        target[...] = src
        return target
    copy_method = getattr(target, "copy_", None)
    if callable(copy_method):
        try:
            copy_method(source)
        except (TypeError, RuntimeError) as exc:
            raise value_error(name, f"could not copy tensor: {exc}") from exc
        return target
    tgt = _np_array(target, name)
    src = _np_array(source, name)
    if tgt.shape != src.shape:
        raise value_error(
            name, f"copy shape mismatch: target {tgt.shape} != source {src.shape}"
        )
    tgt[...] = src
    return target


def _write_buffer(buffer: Any, values: np.ndarray, name: str) -> Any:
    if buffer is None:
        return values
    if isinstance(buffer, np.ndarray):
        if buffer.shape != values.shape:
            raise value_error(
                name,
                f"output buffer shape {buffer.shape} != result shape {values.shape}",
            )
        buffer[...] = values
        return buffer
    copy_method = getattr(buffer, "copy_", None)
    if callable(copy_method):
        try:
            copy_method(as_torch(values, name=name))
            return buffer
        except (TypeError, RuntimeError) as exc:
            raise value_error(name, f"could not write output buffer: {exc}") from exc
    try:
        buffer[...] = values
    except (TypeError, ValueError) as exc:
        raise value_error(name, f"could not write output buffer: {exc}") from exc
    return buffer


def _object_torch_backed(obj: object) -> bool:
    for name in (
        "position",
        "quaternion",
        "rotation",
        "tool_jacobians",
        "robot_spheres",
        "robot_com",
    ):
        if _is_torch_array(getattr(obj, name, None)):
            return True
    joint_state = getattr(obj, "joint_state", None)
    if joint_state is not None and _is_torch_array(
        getattr(joint_state, "position", None)
    ):
        return True
    tool_poses = getattr(obj, "tool_poses", None)
    if tool_poses is not None and _is_torch_array(
        getattr(tool_poses, "position", None)
    ):
        return True
    return False


def _restore_backend(original: object, result: Any) -> Any:
    if _object_torch_backed(original):
        return result.to_torch()
    return result


def _match_array_backend(original: object, values: np.ndarray, name: str) -> Any:
    if _object_torch_backed(original):
        return as_torch(values, name=name)
    return np.asarray(values, dtype=np.float32)


def _replace_fields(obj: Any, **updates: Any) -> Any:
    clone = object.__new__(type(obj))
    clone.__dict__.update(obj.__dict__)
    for key, value in updates.items():
        setattr(clone, key, value)
    return clone


def _require_device_cfg(device_cfg: object, context: str) -> DeviceCfg:
    if not isinstance(device_cfg, DeviceCfg):
        raise value_error(
            context,
            f"expected a DeviceCfg instance, got {type(device_cfg).__name__}",
        )
    return device_cfg


def _device_cfg_with_backend(device_cfg: DeviceCfg, backend: str) -> DeviceCfg:
    return DeviceCfg(
        device=device_cfg.device,
        dtype=device_cfg.dtype,
        collision_geometry_dtype=device_cfg.collision_geometry_dtype,
        collision_gradient_dtype=device_cfg.collision_gradient_dtype,
        collision_distance_dtype=device_cfg.collision_distance_dtype,
        tensor_backend=backend,
    )


def _torch_index_to_numpy(idx: object, name: str) -> np.ndarray:
    value = _detach_array(idx)
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if not callable(numpy_method):
        raise value_error(name, f"could not convert tensor index of type {type(idx).__name__}")
    arr = np.asarray(numpy_method())
    if arr.dtype.kind not in ("i", "u"):
        raise value_error(name, f"indices must be integers, got dtype {arr.dtype}")
    return arr.astype(np.int64, copy=False)


def _index_value(idx: object, name: str) -> Any:
    if isinstance(idx, np.ndarray):
        if idx.dtype.kind not in ("i", "u"):
            raise value_error(name, f"indices must be integers, got dtype {idx.dtype}")
        return idx.astype(np.int64, copy=False)
    if isinstance(idx, (list, tuple)):
        arr = np.asarray(idx)
        if arr.dtype.kind not in ("i", "u"):
            raise value_error(name, f"indices must be integers, got dtype {arr.dtype}")
        return arr.astype(np.int64, copy=False)
    if _is_torch_array(idx):
        return _torch_index_to_numpy(idx, name)
    return idx


def _validate_tool_frames(frames: object, context: str) -> List[str]:
    if not isinstance(frames, (list, tuple)):
        raise value_error(context, f"expected a list of frame names, got {frames!r}")
    names: List[str] = []
    seen: set[str] = set()
    for index, name in enumerate(frames):
        if not isinstance(name, str) or not name:
            raise value_error(
                context,
                f"frame name at index {index} must be a non-empty string, got {name!r}",
            )
        if name in seen:
            raise value_error(context, f"duplicate frame name '{name}'")
        seen.add(name)
        names.append(name)
    return names


def _validate_joint_names(names: object, dof: int, context: str) -> Optional[List[str]]:
    if names is None:
        return None
    if not isinstance(names, (list, tuple)):
        raise value_error(context, f"expected a list of joint names, got {names!r}")
    seen: set[str] = set()
    result: List[str] = []
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise value_error(
                context,
                f"joint name at index {index} must be a non-empty string, got {name!r}",
            )
        if name in seen:
            raise value_error(context, f"duplicate joint name '{name}'")
        seen.add(name)
        result.append(name)
    if len(result) != dof:
        raise value_error(
            context,
            f"expected {dof} joint names to match the joint dimension, got {len(result)}",
        )
    return result


def _validate_state_array(array: object, context: str) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise value_error(context, f"expected a numeric tensor, got {type(array).__name__}")
    if array.ndim < 1:
        raise value_error(context, f"expected rank >= 1, got scalar shape {array.shape}")
    if any(dim == 0 for dim in array.shape):
        raise value_error(context, f"dimensions must be non-zero, got shape {array.shape}")
    return array


def _reject_scalar_tensor(value: object, context: str) -> None:
    if value is None:
        return
    if isinstance(value, (bool, int, float, complex, np.number)):
        raise value_error(
            context, f"expected a tensor with rank >= 1, got scalar value {value!r}"
        )
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            rank = len(shape)
        except TypeError:
            return
        if rank == 0:
            raise value_error(
                context, f"expected a tensor with rank >= 1, got scalar shape {shape}"
            )


def _numpy_squeeze(array: np.ndarray, dim: Optional[int]) -> np.ndarray:
    if dim is None:
        return np.squeeze(array)
    if array.ndim == 0:
        return array
    axis = int(dim)
    if axis < 0:
        axis += array.ndim
    if 0 <= axis < array.ndim and array.shape[axis] == 1:
        return np.squeeze(array, axis=axis)
    return array


def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """Mirror curobo._src.geom.quaternion.normalize_quaternion exactly."""
    q = np.asarray(quaternion, dtype=np.float32)
    norm = np.sqrt(np.sum(q * q, axis=-1, keepdims=True)).astype(np.float32)
    norm = np.where(norm > np.float32(1e-7), norm, np.float32(1.0)).astype(np.float32)
    normalized = (q / norm).astype(np.float32)
    w_sign = np.sign(normalized[..., 0:1]).astype(np.float32)
    w_sign = np.where(w_sign == 0.0, np.float32(1.0), w_sign).astype(np.float32)
    return (normalized * w_sign).astype(np.float32)


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    a = np.asarray(q1, dtype=np.float32)
    b = np.asarray(q2, dtype=np.float32)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + bw * ax + ay * bz - by * az
    y = aw * by + bw * ay + az * bx - bz * ax
    z = aw * bz + bw * az + ax * by - bx * ay
    return np.stack([w, x, y, z], axis=-1).astype(np.float32)


def _quaternion_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    w = q_arr[..., 0:1]
    qv = q_arr[..., 1:4]
    t = np.cross(qv, v_arr).astype(np.float32) * np.float32(2.0)
    return (v_arr + w * t + np.cross(qv, t)).astype(np.float32)


def _quaternion_inverse(q: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float32)
    norm2 = np.sum(q_arr * q_arr, axis=-1, keepdims=True).astype(np.float32)
    if np.any(norm2 <= np.float32(0.0)):
        raise value_error("quaternion", "zero-norm quaternion cannot be inverted")
    conj = q_arr * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    return (conj / norm2).astype(np.float32)


def _quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float32)
    denom = np.sum(q * q, axis=-1).astype(np.float32)
    if np.any(denom <= np.float32(0.0)):
        raise value_error(
            "quaternion", "zero-norm quaternion cannot be converted to a rotation matrix"
        )
    two_s = np.float32(2.0) / denom
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = np.float32(1.0) - two_s * (j * j + k * k)
    r01 = two_s * (i * j - k * r)
    r02 = two_s * (i * k + j * r)
    r10 = two_s * (i * j + k * r)
    r11 = np.float32(1.0) - two_s * (i * i + k * k)
    r12 = two_s * (j * k - i * r)
    r20 = two_s * (i * k - j * r)
    r21 = two_s * (j * k + i * r)
    r22 = np.float32(1.0) - two_s * (i * i + j * j)
    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2).astype(np.float32)


def _matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim < 2 or m.shape[-2:] != (3, 3):
        raise value_error(
            "matrix", f"expected rotation matrices with trailing shape (3, 3), got {m.shape}"
        )
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    trace = (m00 + m11 + m22).astype(np.float32)

    def _scale(value: np.ndarray) -> np.ndarray:
        s = (np.sqrt(np.maximum(value, np.float32(0.0))).astype(np.float32) * np.float32(2.0))
        return np.where(s > 0.0, s, np.float32(1.0)).astype(np.float32)

    s0 = _scale(np.float32(1.0) + trace)
    q_trace = np.stack(
        [
            np.float32(0.25) * s0,
            (m21 - m12) / s0,
            (m02 - m20) / s0,
            (m10 - m01) / s0,
        ],
        axis=-1,
    )
    s1 = _scale(np.float32(1.0) + m00 - m11 - m22)
    q_x = np.stack(
        [
            (m21 - m12) / s1,
            np.float32(0.25) * s1,
            (m01 + m10) / s1,
            (m02 + m20) / s1,
        ],
        axis=-1,
    )
    s2 = _scale(np.float32(1.0) + m11 - m00 - m22)
    q_y = np.stack(
        [
            (m02 - m20) / s2,
            (m01 + m10) / s2,
            np.float32(0.25) * s2,
            (m12 + m21) / s2,
        ],
        axis=-1,
    )
    s3 = _scale(np.float32(1.0) + m22 - m00 - m11)
    q_z = np.stack(
        [
            (m10 - m01) / s3,
            (m02 + m20) / s3,
            (m12 + m21) / s3,
            np.float32(0.25) * s3,
        ],
        axis=-1,
    )
    use_trace = trace > 0.0
    choose_x = (~use_trace) & (m00 >= m11) & (m00 >= m22)
    choose_y = (~use_trace) & (~choose_x) & (m11 >= m22)
    choose_z = (~use_trace) & (~choose_x) & (~choose_y)
    result = np.where(
        use_trace[..., None],
        q_trace,
        np.where(choose_x[..., None], q_x, np.where(choose_y[..., None], q_y, q_z)),
    )
    return result.astype(np.float32)


def _angular_distance_phi3(goal_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    goal = _normalize_quaternion(goal_quat)
    current = _normalize_quaternion(current_quat)
    dot_product = np.sum(goal * current, axis=-1).astype(np.float32)
    dot_product = np.clip(np.abs(dot_product), np.float32(0.0), np.float32(1.0)).astype(
        np.float32
    )
    angle = np.arccos(dot_product).astype(np.float32)
    return (angle / np.float32(np.pi * 0.5)).astype(np.float32)


def _angular_distance_axis_angle(goal_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    goal = _normalize_quaternion(goal_quat)
    current = _normalize_quaternion(current_quat)
    current_conj = current * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    quat_rel = _quaternion_multiply(goal, current_conj)
    w = quat_rel[..., 0]
    vec_part = quat_rel[..., 1:]
    vec_norm = np.linalg.norm(vec_part, axis=-1, keepdims=True).astype(np.float32)
    angle = np.float32(2.0) * np.arctan2(vec_norm, np.abs(w))
    return np.asarray(angle, dtype=np.float32)


@dataclass
class Pose:
    """Rigid pose batch: position ``[..., 3]`` and ``wxyz`` quaternion ``[..., 4]``."""

    position: Optional[Any] = None
    quaternion: Optional[Any] = None
    rotation: Optional[Any] = None
    batch_size: int = 1
    name: str = "ee_link"
    normalize_rotation: bool = False

    def __post_init__(self) -> None:
        batch_size = int(self.batch_size)
        position = None if self.position is None else as_numpy(
            self.position, name="Pose.position"
        )
        quaternion = None if self.quaternion is None else as_numpy(
            self.quaternion, name="Pose.quaternion"
        )
        rotation = None if self.rotation is None else as_numpy(
            self.rotation, name="Pose.rotation"
        )
        if position is not None:
            if position.ndim < 1 or position.shape[-1] != 3:
                raise value_error(
                    "Pose.position",
                    f"expected trailing dimension 3, got shape {position.shape}",
                )
        if quaternion is not None:
            if quaternion.ndim < 1 or quaternion.shape[-1] != 4:
                raise value_error(
                    "Pose.quaternion",
                    f"expected trailing dimension 4, got shape {quaternion.shape}",
                )
        if rotation is not None:
            if rotation.ndim < 2 or rotation.shape[-2:] != (3, 3):
                raise value_error(
                    "Pose.rotation",
                    f"expected trailing shape (3, 3), got shape {rotation.shape}",
                )
        if rotation is not None and quaternion is None:
            quaternion = _matrix_to_quaternion(rotation)
        if position is not None and position.ndim == 1:
            position = position[np.newaxis, :]
            if quaternion is not None and quaternion.ndim == 1:
                quaternion = quaternion[np.newaxis, :]
            if rotation is not None and rotation.ndim == 2:
                rotation = rotation[np.newaxis, :, :]
        elif position is not None and position.ndim > 1:
            batch_size = int(position.shape[0])
        if quaternion is not None and quaternion.ndim == 1 and position is not None:
            quaternion = quaternion[np.newaxis, :]
        if quaternion is None and position is not None:
            q_shape = list(position.shape)
            q_shape[-1] = 4
            quaternion = np.zeros(q_shape, dtype=np.float32)
            quaternion[..., 0] = np.float32(1.0)
        if quaternion is not None and quaternion.ndim > 1 and position is None:
            batch_size = int(quaternion.shape[0])
        if quaternion is not None and self.normalize_rotation:
            quaternion = _normalize_quaternion(quaternion)
        if quaternion is not None and position is not None:
            if position.shape[:-1] != quaternion.shape[:-1]:
                raise value_error(
                    "Pose.shape",
                    f"position batch shape {position.shape[:-1]} != quaternion batch shape "
                    f"{quaternion.shape[:-1]}",
                )
        if rotation is not None and quaternion is not None:
            if rotation.shape[:-2] != quaternion.shape[:-1]:
                raise value_error(
                    "Pose.shape",
                    f"rotation batch shape {rotation.shape[:-2]} != quaternion batch shape "
                    f"{quaternion.shape[:-1]}",
                )
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", quaternion)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "batch_size", batch_size)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pose):
            return False
        if self.position is None or other.position is None:
            return self.position is other.position
        if self.quaternion is None or other.quaternion is None:
            return self.quaternion is other.quaternion
        if self.position.shape != other.position.shape:
            return False
        if self.quaternion.shape != other.quaternion.shape:
            return False
        p_distance, q_distance = self.distance(other)
        if p_distance.size and float(np.max(p_distance)) > 1e-6:
            return False
        if q_distance.size and float(np.max(q_distance)) > 1e-6:
            return False
        return True

    def detach(self) -> "Pose":
        result = Pose(
            position=_detach_array(self.position),
            quaternion=_detach_array(self.quaternion),
            rotation=_detach_array(self.rotation),
            normalize_rotation=False,
        )
        return _restore_backend(self, result)

    def requires_grad_(self, requires_grad: bool) -> None:
        raise not_implemented_error(
            "Pose.requires_grad_",
            "requires_grad is not supported in stage 1; autograd is not implemented",
        )

    def _update_shape_params(self) -> None:
        if self.position is not None and self.position.ndim > 1:
            self.batch_size = int(self.position.shape[0])

    @property
    def batch(self) -> int:
        return self.batch_size

    @property
    def device(self) -> Any:
        return _array_device(self.position)

    @property
    def ndim(self) -> int:
        return int(self.position.ndim) if self.position is not None else 0

    @staticmethod
    def from_matrix(matrix: Any) -> "Pose":
        mat = _np_array(matrix, "Pose.from_matrix")
        if mat.ndim == 2:
            if mat.shape != (4, 4):
                raise value_error(
                    "Pose.from_matrix", f"expected shape (4, 4), got {mat.shape}"
                )
            mat = mat.reshape(1, 4, 4)
        elif mat.ndim != 3 or mat.shape[-2:] != (4, 4):
            raise value_error(
                "Pose.from_matrix",
                f"expected shape (4, 4) or (B, 4, 4), got {mat.shape}",
            )
        position = np.ascontiguousarray(mat[..., :3, 3], dtype=np.float32)
        rotation = np.ascontiguousarray(mat[..., :3, :3], dtype=np.float32)
        return Pose(position=position, rotation=rotation, normalize_rotation=True)

    @staticmethod
    def _euler_xyz_to_quaternion(euler_xyz: np.ndarray) -> np.ndarray:
        rx = euler_xyz[..., 0:1] * np.float32(0.5)
        ry = euler_xyz[..., 1:2] * np.float32(0.5)
        rz = euler_xyz[..., 2:3] * np.float32(0.5)
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        w = cx * cy * cz + sx * sy * sz
        x = sx * cy * cz - cx * sy * sz
        y = cx * sy * cz + sx * cy * sz
        z = cx * cy * sz - sx * sy * cz
        return np.concatenate([w, x, y, z], axis=-1).astype(np.float32)

    @classmethod
    def from_euler_xyz(
        cls, euler_xyz: Any, position: Optional[Any] = None
    ) -> "Pose":
        euler = as_numpy(euler_xyz, name="Pose.from_euler_xyz.euler_xyz")
        if euler.ndim < 1 or euler.shape[-1] != 3:
            raise value_error(
                "Pose.from_euler_xyz",
                f"expected trailing dimension 3, got shape {euler.shape}",
            )
        quaternion = cls._euler_xyz_to_quaternion(euler)
        if quaternion.ndim == 1:
            quaternion = quaternion[np.newaxis, :]
        if position is None:
            pos = np.zeros(quaternion.shape[:-1] + (3,), dtype=np.float32)
        else:
            pos = as_numpy(position, name="Pose.from_euler_xyz.position")
            if pos.ndim == 1:
                pos = pos[np.newaxis, :]
        return cls(position=pos, quaternion=quaternion, normalize_rotation=False)

    @staticmethod
    def _euler_xyz_intrinsic_to_quaternion(euler_xyz: np.ndarray) -> np.ndarray:
        rx = euler_xyz[..., 0:1] * np.float32(0.5)
        ry = euler_xyz[..., 1:2] * np.float32(0.5)
        rz = euler_xyz[..., 2:3] * np.float32(0.5)
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        w = cx * cy * cz - sx * sy * sz
        x = sx * cy * cz + cx * sy * sz
        y = cx * sy * cz - sx * cy * sz
        z = cx * cy * sz + sx * sy * cz
        return np.concatenate([w, x, y, z], axis=-1).astype(np.float32)

    @classmethod
    def from_euler_xyz_intrinsic(
        cls, euler_xyz: Any, position: Optional[Any] = None
    ) -> "Pose":
        euler = as_numpy(euler_xyz, name="Pose.from_euler_xyz_intrinsic.euler_xyz")
        if euler.ndim < 1 or euler.shape[-1] != 3:
            raise value_error(
                "Pose.from_euler_xyz_intrinsic",
                f"expected trailing dimension 3, got shape {euler.shape}",
            )
        quaternion = cls._euler_xyz_intrinsic_to_quaternion(euler)
        if quaternion.ndim == 1:
            quaternion = quaternion[np.newaxis, :]
        if position is None:
            pos = np.zeros(quaternion.shape[:-1] + (3,), dtype=np.float32)
        else:
            pos = as_numpy(position, name="Pose.from_euler_xyz_intrinsic.position")
            if pos.ndim == 1:
                pos = pos[np.newaxis, :]
        return cls(position=pos, quaternion=quaternion, normalize_rotation=False)

    def get_rotation_matrix(self) -> Optional[Any]:
        return self.get_rotation()

    def get_rotation(self) -> Optional[Any]:
        if self.rotation is not None:
            return self.rotation
        if self.quaternion is not None:
            matrix = _quaternion_to_matrix(_np_array(self.quaternion, "Pose.quaternion"))
            return _match_array_backend(self, matrix, "Pose.get_rotation")
        return None

    def stack(self, other_pose: "Pose") -> "Pose":
        if not isinstance(other_pose, Pose):
            raise value_error("Pose.stack", "other_pose must be a Pose")
        if self.position is None or other_pose.position is None:
            raise value_error("Pose.stack", "position is required on both poses")
        try:
            position = np.vstack(
                [
                    _np_array(self.position, "Pose.position"),
                    _np_array(other_pose.position, "Pose.position"),
                ]
            )
        except ValueError as exc:
            raise value_error("Pose.stack", f"incompatible position shapes: {exc}") from exc
        quaternion = None
        if self.quaternion is not None and other_pose.quaternion is not None:
            try:
                quaternion = np.vstack(
                    [
                        _np_array(self.quaternion, "Pose.quaternion"),
                        _np_array(other_pose.quaternion, "Pose.quaternion"),
                    ]
                )
            except ValueError as exc:
                raise value_error("Pose.stack", f"incompatible quaternion shapes: {exc}") from exc
        result = Pose(position=position, quaternion=quaternion, rotation=None)
        return _restore_backend(self, result)

    def repeat(self, n: int) -> "Pose":
        if n <= 1:
            return self
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        try:
            position = np.tile(position, (int(n), 1))
            quaternion = np.tile(quaternion, (int(n), 1))
        except ValueError as exc:
            raise value_error("Pose.repeat", f"could not repeat pose: {exc}") from exc
        result = Pose(
            position=position,
            quaternion=quaternion,
            batch_size=int(position.shape[0]),
        )
        return _restore_backend(self, result)

    def unsqueeze(self, dim: int = -1) -> "Pose":
        for name in ("position", "quaternion", "rotation"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                updated = np.expand_dims(value, int(dim))
            else:
                method = getattr(value, "unsqueeze", None)
                if callable(method):
                    updated = method(int(dim))
                else:
                    updated = np.expand_dims(_np_array(value, f"Pose.{name}"), int(dim))
            setattr(self, name, updated)
        self._update_shape_params()
        return self

    def squeeze(self, dim: Optional[int] = -1) -> "Pose":
        for name in ("position", "quaternion", "rotation"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                updated = _numpy_squeeze(value, dim)
            else:
                method = getattr(value, "squeeze", None)
                if callable(method):
                    updated = method(dim) if dim is not None else method()
                else:
                    updated = _numpy_squeeze(_np_array(value, f"Pose.{name}"), dim)
            setattr(self, name, updated)
        return self

    def repeat_seeds(self, num_seeds: int) -> "Pose":
        if (self.position is None and self.quaternion is None) or num_seeds <= 1:
            return Pose(self.position, self.quaternion)
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        batch = self.batch_size
        try:
            p = np.repeat(position.reshape(batch, 1, 3), int(num_seeds), axis=1).reshape(
                batch * int(num_seeds), 3
            )
            q = np.repeat(quaternion.reshape(batch, 1, 4), int(num_seeds), axis=1).reshape(
                batch * int(num_seeds), 4
            )
        except ValueError as exc:
            raise value_error("Pose.repeat_seeds", f"could not repeat seeds: {exc}") from exc
        result = Pose(position=p, quaternion=q)
        return _restore_backend(self, result)

    def __getitem__(self, idx: Any) -> "Pose":
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.__getitem__", "position and quaternion are required")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        index = _index_value(idx, "Pose.__getitem__")
        try:
            p = position[index]
            q = quaternion[index]
        except (IndexError, TypeError) as exc:
            raise value_error("Pose.__getitem__", str(exc)) from exc
        result = Pose(position=p, quaternion=q, normalize_rotation=False)
        return _restore_backend(self, result)

    def __setitem__(self, idx: Any, value: "Pose") -> None:
        if not isinstance(value, Pose):
            raise value_error("Pose.__setitem__", "value must be a Pose")
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.__setitem__", "target pose is missing tensors")
        if value.position is None or value.quaternion is None:
            raise value_error("Pose.__setitem__", "value pose is missing tensors")
        index = _index_value(idx, "Pose.__setitem__")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        try:
            position[index] = _np_array(value.position, "Pose.position")
            quaternion[index] = _np_array(value.quaternion, "Pose.quaternion")
        except (IndexError, TypeError, ValueError) as exc:
            raise value_error("Pose.__setitem__", str(exc)) from exc

    def __len__(self) -> int:
        return int(self.batch_size)

    def get_index(self, b: int, n: Optional[int] = None) -> "Pose":
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.get_index", "position and quaternion are required")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        try:
            if n is None:
                p = position[b, :]
                q = quaternion[b, :]
            else:
                p = position[b, n, :]
                q = quaternion[b, n, :]
        except IndexError as exc:
            raise value_error("Pose.get_index", str(exc)) from exc
        result = Pose(position=p, quaternion=q, normalize_rotation=False)
        return _restore_backend(self, result)

    def apply_kernel(self, kernel_mat: Any) -> "Pose":
        if self.position is None:
            return self
        if self.quaternion is None:
            raise value_error("Pose.apply_kernel", "quaternion is required")
        kernel = as_numpy(kernel_mat, name="Pose.apply_kernel.kernel_mat")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        try:
            p = np.matmul(kernel, position)
            q = np.matmul(kernel, quaternion)
        except ValueError as exc:
            raise value_error("Pose.apply_kernel", str(exc)) from exc
        result = Pose(position=p, quaternion=q)
        return _restore_backend(self, result)

    @classmethod
    def from_numpy(
        cls,
        position: Any,
        quaternion: Any,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "Pose":
        cfg = _require_device_cfg(device_cfg, "Pose.from_numpy")
        pose = cls(position=position, quaternion=quaternion)
        if cfg.tensor_backend == "torch":
            return pose.to_torch()
        return pose

    @classmethod
    def from_list(
        cls,
        pose: List[float],
        device_cfg: DeviceCfg = DeviceCfg(),
        q_xyzw: bool = False,
    ) -> "Pose":
        cfg = _require_device_cfg(device_cfg, "Pose.from_list")
        if isinstance(pose, (str, bytes)) or not isinstance(pose, Sequence):
            raise value_error("Pose.from_list", f"expected a sequence of 7 numbers, got {pose!r}")
        values = list(pose)
        if len(values) != 7:
            raise value_error("Pose.from_list", f"expected 7 values, got {len(values)}")
        position = as_numpy(values[:3], name="Pose.from_list.position")
        if q_xyzw:
            quaternion = as_numpy(
                [values[6], values[3], values[4], values[5]], name="Pose.from_list.quaternion"
            )
        else:
            quaternion = as_numpy(values[3:7], name="Pose.from_list.quaternion")
        result = cls(
            position=position[np.newaxis, :], quaternion=quaternion[np.newaxis, :]
        )
        if cfg.tensor_backend == "torch":
            return result.to_torch()
        return result

    @classmethod
    def from_batch_list(
        cls,
        pose: List[List[float]],
        device_cfg: DeviceCfg = DeviceCfg(),
        q_xyzw: bool = False,
    ) -> "Pose":
        cfg = _require_device_cfg(device_cfg, "Pose.from_batch_list")
        pose_mat = as_numpy(pose, name="Pose.from_batch_list.pose")
        if pose_mat.ndim != 2 or pose_mat.shape[-1] != 7:
            raise value_error(
                "Pose.from_batch_list",
                f"expected shape (B, 7), got {pose_mat.shape}",
            )
        position = np.ascontiguousarray(pose_mat[..., :3], dtype=np.float32)
        quaternion = np.ascontiguousarray(pose_mat[..., 3:], dtype=np.float32)
        if q_xyzw:
            quaternion = np.ascontiguousarray(
                quaternion[..., [3, 0, 1, 2]], dtype=np.float32
            )
        result = cls(position=position, quaternion=quaternion)
        if cfg.tensor_backend == "torch":
            return result.to_torch()
        return result

    def to_list(self, q_xyzw: bool = False) -> List[Any]:
        return self.tolist(q_xyzw)

    def tolist(self, q_xyzw: bool = False) -> List[Any]:
        position = _np_array(self.position, "Pose.position") if self.position is not None else None
        quaternion = (
            _np_array(self.quaternion, "Pose.quaternion")
            if self.quaternion is not None
            else None
        )
        if position is None or quaternion is None:
            raise value_error("Pose.tolist", "position and quaternion are required")
        if q_xyzw:
            quaternion = quaternion[..., [1, 2, 3, 0]]
        pos_squeezed = np.squeeze(position)
        quat_squeezed = np.squeeze(quaternion)
        if pos_squeezed.ndim == 1 and quat_squeezed.ndim == 1:
            return pos_squeezed.tolist() + quat_squeezed.tolist()
        if pos_squeezed.shape[:-1] == quat_squeezed.shape[:-1]:
            return np.concatenate([pos_squeezed, quat_squeezed], axis=-1).tolist()
        return pos_squeezed.tolist() + quat_squeezed.tolist()

    def clone(self) -> "Pose":
        result = Pose(
            position=_clone_array(self.position),
            quaternion=_clone_array(self.quaternion),
            normalize_rotation=False,
        )
        return _restore_backend(self, result)

    def to(
        self,
        device_cfg: Optional[DeviceCfg] = None,
        device: Optional[Any] = None,
    ) -> "Pose":
        if device_cfg is None and device is None:
            raise value_error("Pose.to", "requires device_cfg or device")
        if device_cfg is not None:
            cfg = _require_device_cfg(device_cfg, "Pose.to")
            if cfg.tensor_backend == "torch":
                return self.to_torch()
            return self.to_numpy()
        normalize_device(device, context="Pose.to.device")
        return self

    def get_matrix(self, out_matrix: Optional[Any] = None) -> Any:
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        if position.shape[:-1] != quaternion.shape[:-1]:
            raise value_error(
                "Pose.get_matrix",
                f"batch shape mismatch: {position.shape[:-1]} != {quaternion.shape[:-1]}",
            )
        matrix = np.zeros(position.shape[:-1] + (4, 4), dtype=np.float32)
        matrix[..., :3, :3] = _quaternion_to_matrix(quaternion)
        matrix[..., :3, 3] = position
        matrix[..., 3, 3] = np.float32(1.0)
        matrix = matrix.astype(np.float32)
        if out_matrix is not None:
            return _write_buffer(out_matrix, matrix, "Pose.get_matrix")
        return _match_array_backend(self, matrix, "Pose.get_matrix")

    def get_affine_matrix(self, out_matrix: Optional[Any] = None) -> Any:
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        if position.shape[:-1] != quaternion.shape[:-1]:
            raise value_error(
                "Pose.get_affine_matrix",
                f"batch shape mismatch: {position.shape[:-1]} != {quaternion.shape[:-1]}",
            )
        matrix = np.zeros(position.shape[:-1] + (3, 4), dtype=np.float32)
        matrix[..., :3, :3] = _quaternion_to_matrix(quaternion)
        matrix[..., :3, 3] = position
        matrix = matrix.astype(np.float32)
        if out_matrix is not None:
            return _write_buffer(out_matrix, matrix, "Pose.get_affine_matrix")
        return _match_array_backend(self, matrix, "Pose.get_affine_matrix")

    def get_numpy_affine_matrix(self) -> np.ndarray:
        return np.ascontiguousarray(
            _np_array(self.get_affine_matrix(), "Pose.get_numpy_affine_matrix"),
            dtype=np.float32,
        )

    def get_numpy_matrix(self) -> np.ndarray:
        return np.ascontiguousarray(
            _np_array(self.get_matrix(), "Pose.get_numpy_matrix"), dtype=np.float32
        )

    def inverse(self) -> "Pose":
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.inverse", "position and quaternion are required")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        quat_inv = _quaternion_inverse(quaternion)
        pos_inv = -_quaternion_rotate(quat_inv, position)
        result = Pose(position=pos_inv, quaternion=quat_inv)
        return _restore_backend(self, result)

    def get_pose_vector(self) -> Any:
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.get_pose_vector", "position and quaternion are required")
        position = _np_array(self.position, "Pose.position")
        quaternion = _np_array(self.quaternion, "Pose.quaternion")
        if position.shape[:-1] != quaternion.shape[:-1]:
            raise value_error(
                "Pose.get_pose_vector",
                f"batch shape mismatch: {position.shape[:-1]} != {quaternion.shape[:-1]}",
            )
        vector = np.concatenate((position, quaternion), axis=-1).astype(np.float32)
        return _match_array_backend(self, vector, "Pose.get_pose_vector")

    def copy_(self, pose: "Pose") -> None:
        if not isinstance(pose, Pose):
            raise value_error("Pose.copy_", "pose must be a Pose")
        if pose.position is None or pose.quaternion is None:
            raise value_error(
                "Pose.copy_", "pose.position and pose.quaternion are required"
            )
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.copy_", "target pose is missing tensors")
        _copy_into(self.position, pose.position, "Pose.position")
        _copy_into(self.quaternion, pose.quaternion, "Pose.quaternion")

    @staticmethod
    def cat(pose_list: List["Pose"]) -> "Pose":
        if not isinstance(pose_list, (list, tuple)) or not pose_list:
            raise value_error("Pose.cat", "pose_list must be a non-empty sequence of Pose")
        positions = []
        quaternions = []
        for index, pose in enumerate(pose_list):
            if not isinstance(pose, Pose):
                raise value_error("Pose.cat", f"item {index} is not a Pose")
            if pose.position is None or pose.quaternion is None:
                raise value_error("Pose.cat", f"item {index} is missing position or quaternion")
            positions.append(_np_array(pose.position, "Pose.position"))
            quaternions.append(_np_array(pose.quaternion, "Pose.quaternion"))
        try:
            position_cat = np.concatenate(positions, axis=0)
            quaternion_cat = np.concatenate(quaternions, axis=0)
        except ValueError as exc:
            raise value_error("Pose.cat", f"incompatible pose shapes: {exc}") from exc
        result = Pose(position=position_cat, quaternion=quaternion_cat, normalize_rotation=False)
        return _restore_backend(pose_list[0], result)

    def distance(self, other_pose: "Pose", use_phi3: bool = False) -> Tuple[Any, Any]:
        if not isinstance(other_pose, Pose):
            raise value_error("Pose.distance", "other_pose must be a Pose")
        p_distance = self.linear_distance(other_pose)
        q_distance = self.angular_distance(other_pose, use_phi3)
        return p_distance, q_distance

    def angular_distance(self, other_pose: "Pose", use_phi3: bool = False) -> Any:
        if not isinstance(other_pose, Pose):
            raise value_error("Pose.angular_distance", "other_pose must be a Pose")
        if self.quaternion is None or other_pose.quaternion is None:
            raise value_error("Pose.angular_distance", "quaternion is required")
        current = _np_array(self.quaternion, "Pose.quaternion")
        other = _np_array(other_pose.quaternion, "Pose.quaternion")
        try:
            if use_phi3:
                distance = _angular_distance_phi3(current, other)
            else:
                distance = _angular_distance_axis_angle(current, other)
        except ValueError as exc:
            raise value_error("Pose.angular_distance", str(exc)) from exc
        return _match_array_backend(self, distance, "Pose.angular_distance")

    def linear_distance(self, other_pose: "Pose") -> Any:
        if not isinstance(other_pose, Pose):
            raise value_error("Pose.linear_distance", "other_pose must be a Pose")
        if self.position is None or other_pose.position is None:
            raise value_error("Pose.linear_distance", "position is required")
        current = _np_array(self.position, "Pose.position")
        other = _np_array(other_pose.position, "Pose.position")
        try:
            distance = np.linalg.norm(current - other, axis=-1).astype(np.float32)
        except ValueError as exc:
            raise value_error("Pose.linear_distance", str(exc)) from exc
        return _match_array_backend(self, distance, "Pose.linear_distance")

    def multiply(
        self,
        other_pose: "Pose",
        out_position: Optional[Any] = None,
        out_quaternion: Optional[Any] = None,
    ) -> "Pose":
        if not isinstance(other_pose, Pose):
            raise value_error("Pose.multiply", "other_pose must be a Pose")
        if (
            self.position is None
            or self.quaternion is None
            or other_pose.position is None
            or other_pose.quaternion is None
        ):
            raise value_error("Pose.multiply", "position and quaternion are required")
        p1 = _np_array(self.position, "Pose.position")
        q1 = _np_array(self.quaternion, "Pose.quaternion")
        p2 = _np_array(other_pose.position, "Pose.position")
        q2 = _np_array(other_pose.quaternion, "Pose.quaternion")
        same_shape = p1.shape == p2.shape and q1.shape == q2.shape
        broadcast_single = (
            p1.ndim == 2
            and p2.ndim == 2
            and p1.shape[0] == 1
            and p2.shape[0] > 1
        )
        if same_shape or broadcast_single:
            try:
                rotated = _quaternion_rotate(q1, p2)
                position = (p1 + rotated).astype(np.float32)
                quaternion = _quaternion_multiply(q1, q2)
            except ValueError as exc:
                raise value_error("Pose.multiply", str(exc)) from exc
            if out_position is not None:
                position = _write_buffer(out_position, position, "Pose.multiply")
            if out_quaternion is not None:
                quaternion = _write_buffer(out_quaternion, quaternion, "Pose.multiply")
            result = Pose(position=position, quaternion=quaternion)
            return _restore_backend(self, result)
        try:
            matrix = np.matmul(
                _np_array(self.get_matrix(), "Pose.get_matrix"),
                _np_array(other_pose.get_matrix(), "Pose.get_matrix"),
            )
        except ValueError as exc:
            raise value_error("Pose.multiply", f"unsupported pose shapes: {exc}") from exc
        result = Pose.from_matrix(matrix)
        return _restore_backend(self, result)

    def transform_point(
        self,
        points: Any,
        out_buffer: Optional[Any] = None,
        gp_out: Optional[Any] = None,
        gq_out: Optional[Any] = None,
        gpt_out: Optional[Any] = None,
    ) -> Any:
        return self.transform_points(points, out_buffer, gp_out, gq_out, gpt_out)

    def transform_points(
        self,
        points: Any,
        out_buffer: Optional[Any] = None,
        gp_out: Optional[Any] = None,
        gq_out: Optional[Any] = None,
        gpt_out: Optional[Any] = None,
    ) -> Any:
        if gp_out is not None or gq_out is not None or gpt_out is not None:
            raise not_implemented_error(
                "Pose.transform_points",
                "gradient buffers are not supported in stage 1; autograd is not implemented",
            )
        if self.position is None or self.quaternion is None:
            raise value_error("Pose.transform_points", "position and quaternion are required")
        pts = _np_array(points, "Pose.transform_points.points")
        if pts.ndim > 2:
            pts = pts.reshape(-1, 3)
        if pts.ndim != 2 or pts.shape[-1] != 3:
            raise value_error(
                "Pose.transform_points",
                f"points must have shape (N, 3) or (..., N, 3), got {pts.shape}",
            )
        position = _np_array(self.position, "Pose.position").reshape(-1, 3)[0]
        quaternion = _np_array(self.quaternion, "Pose.quaternion").reshape(-1, 4)[0]
        output = (_quaternion_rotate(quaternion, pts) + position).astype(np.float32)
        output = _write_buffer(out_buffer, output, "Pose.transform_points")
        return _match_array_backend(self, _np_array(output, "Pose.transform_points"), "Pose.transform_points")

    def batch_transform_points(
        self,
        points: Any,
        out_buffer: Optional[Any] = None,
        gp_out: Optional[Any] = None,
        gq_out: Optional[Any] = None,
        gpt_out: Optional[Any] = None,
    ) -> Any:
        if gp_out is not None or gq_out is not None or gpt_out is not None:
            raise not_implemented_error(
                "Pose.batch_transform_points",
                "gradient buffers are not supported in stage 1; autograd is not implemented",
            )
        if self.position is None or self.quaternion is None:
            raise value_error(
                "Pose.batch_transform_points", "position and quaternion are required"
            )
        pts = _np_array(points, "Pose.batch_transform_points.points")
        if pts.ndim <= 2:
            raise value_error(
                "Pose.batch_transform_points",
                "batch_transform requires points to be b,n,3 shape",
            )
        if pts.ndim != 3 or pts.shape[-1] != 3:
            raise value_error(
                "Pose.batch_transform_points",
                f"expected points shape (b, n, 3), got {pts.shape}",
            )
        batch, count = int(pts.shape[0]), int(pts.shape[1])
        position = _np_array(self.position, "Pose.position").reshape(-1, 3)
        quaternion = _np_array(self.quaternion, "Pose.quaternion").reshape(-1, 4)
        if position.shape[0] == 1 and batch > 1:
            position = np.repeat(position, batch, axis=0)
            quaternion = np.repeat(quaternion, batch, axis=0)
        if position.shape[0] != batch or quaternion.shape[0] != batch:
            raise value_error(
                "Pose.batch_transform_points",
                f"pose batch {position.shape[0]} does not match point batch {batch}",
            )
        q = quaternion[:, np.newaxis, :]
        output = (_quaternion_rotate(q, pts) + position[:, np.newaxis, :]).astype(
            np.float32
        )
        output = _write_buffer(out_buffer, output, "Pose.batch_transform_points")
        return _match_array_backend(
            self, _np_array(output, "Pose.batch_transform_points"), "Pose.batch_transform_points"
        )

    def batch_transform_points_inverse(
        self,
        points: Any,
        out_buffer: Optional[Any] = None,
        gp_out: Optional[Any] = None,
        gq_out: Optional[Any] = None,
        gpt_out: Optional[Any] = None,
    ) -> Any:
        if gp_out is not None or gq_out is not None or gpt_out is not None:
            raise not_implemented_error(
                "Pose.batch_transform_points_inverse",
                "gradient buffers are not supported in stage 1; autograd is not implemented",
            )
        if self.position is None or self.quaternion is None:
            raise value_error(
                "Pose.batch_transform_points_inverse", "position and quaternion are required"
            )
        pts = _np_array(points, "Pose.batch_transform_points_inverse.points")
        if pts.ndim != 3 or pts.shape[-1] != 3:
            raise value_error(
                "Pose.batch_transform_points_inverse",
                f"expected points shape (b, n, 3), got {pts.shape}",
            )
        batch = int(pts.shape[0])
        position = _np_array(self.position, "Pose.position").reshape(-1, 3)
        quaternion = _np_array(self.quaternion, "Pose.quaternion").reshape(-1, 4)
        if position.shape[0] == 1 and batch > 1:
            position = np.repeat(position, batch, axis=0)
            quaternion = np.repeat(quaternion, batch, axis=0)
        if position.shape[0] != batch or quaternion.shape[0] != batch:
            raise value_error(
                "Pose.batch_transform_points_inverse",
                f"pose batch {position.shape[0]} does not match point batch {batch}",
            )
        quat_inv = _quaternion_inverse(quaternion)[:, np.newaxis, :]
        shifted = (pts - position[:, np.newaxis, :]).astype(np.float32)
        output = _quaternion_rotate(quat_inv, shifted).astype(np.float32)
        output = _write_buffer(
            out_buffer, output, "Pose.batch_transform_points_inverse"
        )
        return _match_array_backend(
            self,
            _np_array(output, "Pose.batch_transform_points_inverse"),
            "Pose.batch_transform_points_inverse",
        )

    @property
    def shape(self) -> Tuple[int, ...]:
        if self.position is None:
            return ()
        return tuple(int(dim) for dim in self.position.shape)

    def compute_offset_pose(self, offset: "Pose") -> "Pose":
        return self.multiply(offset)

    def compute_local_pose(self, world_pose: "Pose") -> "Pose":
        return self.inverse().multiply(world_pose)

    def contiguous(self) -> "Pose":
        position = None if self.position is None else np.ascontiguousarray(
            _np_array(self.position, "Pose.position"), dtype=np.float32
        )
        quaternion = None if self.quaternion is None else np.ascontiguousarray(
            _np_array(self.quaternion, "Pose.quaternion"), dtype=np.float32
        )
        result = Pose(position=position, quaternion=quaternion, normalize_rotation=False)
        return _restore_backend(self, result)

    def to_numpy(self) -> "Pose":
        position = None if self.position is None else as_numpy(
            self.position, name="Pose.position"
        )
        quaternion = None if self.quaternion is None else as_numpy(
            self.quaternion, name="Pose.quaternion"
        )
        rotation = None if self.rotation is None else as_numpy(
            self.rotation, name="Pose.rotation"
        )
        return _replace_fields(
            self, position=position, quaternion=quaternion, rotation=rotation
        )

    def to_torch(self) -> "Pose":
        position = None if self.position is None else as_torch(
            self.position, name="Pose.position"
        )
        quaternion = None if self.quaternion is None else as_torch(
            self.quaternion, name="Pose.quaternion"
        )
        rotation = None if self.rotation is None else as_torch(
            self.rotation, name="Pose.rotation"
        )
        return _replace_fields(
            self, position=position, quaternion=quaternion, rotation=rotation
        )


@dataclass
class ToolPose:
    """4D FK output: position ``[B, H, L, 3]``, quaternion ``[B, H, L, 4]`` (wxyz)."""

    tool_frames: List[str]
    position: Any
    quaternion: Any

    def __post_init__(self) -> None:
        frames = _validate_tool_frames(self.tool_frames, "ToolPose.tool_frames")
        position = as_numpy(self.position, name="ToolPose.position")
        quaternion = as_numpy(self.quaternion, name="ToolPose.quaternion")
        if position.ndim != 4:
            raise value_error(
                "ToolPose.position",
                f"ToolPose position must be 4D [B,H,L,3], got {position.shape}",
            )
        if quaternion.ndim != 4:
            raise value_error(
                "ToolPose.quaternion",
                f"ToolPose quaternion must be 4D [B,H,L,4], got {quaternion.shape}",
            )
        if position.shape[-1] != 3:
            raise value_error(
                "ToolPose.position",
                f"ToolPose position trailing dimension must be 3, got {position.shape}",
            )
        if quaternion.shape[-1] != 4:
            raise value_error(
                "ToolPose.quaternion",
                f"ToolPose quaternion trailing dimension must be 4, got {quaternion.shape}",
            )
        if position.shape[2] != len(frames):
            raise value_error(
                "ToolPose.tool_frames",
                f"num_links dim ({position.shape[2]}) != len(tool_frames) ({len(frames)})",
            )
        if position.shape[:3] != quaternion.shape[:3]:
            raise value_error(
                "ToolPose.shape",
                f"position batch shape {position.shape[:3]} != quaternion batch shape "
                f"{quaternion.shape[:3]}",
            )
        object.__setattr__(self, "tool_frames", frames)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", quaternion)

    @property
    def batch_size(self) -> int:
        return int(self.position.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.position.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.position.shape[2])

    @property
    def shape(self) -> Any:
        return self.position.shape

    @property
    def ndim(self) -> int:
        return int(self.position.ndim)

    @property
    def device(self) -> Any:
        return _array_device(self.position)

    def get_link_pose(self, link_name: str, make_contiguous: bool = False) -> Pose:
        if link_name not in self.tool_frames:
            raise value_error(
                "ToolPose.get_link_pose",
                f"Link {link_name} not found in {self.tool_frames}",
            )
        link_index = self.tool_frames.index(link_name)
        position = _np_array(self.position, "ToolPose.position")
        quaternion = _np_array(self.quaternion, "ToolPose.quaternion")
        pos = position[:, :, link_index, :].reshape(-1, 3)
        quat = quaternion[:, :, link_index, :].reshape(-1, 4)
        if make_contiguous:
            pos = np.ascontiguousarray(pos, dtype=np.float32)
            quat = np.ascontiguousarray(quat, dtype=np.float32)
        result = Pose(
            position=pos,
            quaternion=quat,
            name=link_name,
            normalize_rotation=False,
        )
        return _restore_backend(self, result)

    def to_dict(self, make_contiguous: bool = True) -> Dict[str, Pose]:
        return {
            name: self.get_link_pose(name, make_contiguous) for name in self.tool_frames
        }

    def copy_(self, other: "ToolPose") -> None:
        if not isinstance(other, ToolPose):
            raise value_error("ToolPose.copy_", "other must be a ToolPose")
        self.tool_frames = list(other.tool_frames)
        _copy_into(self.position, other.position, "ToolPose.position")
        _copy_into(self.quaternion, other.quaternion, "ToolPose.quaternion")

    def requires_grad_(self, requires_grad: bool) -> None:
        raise not_implemented_error(
            "ToolPose.requires_grad_",
            "requires_grad is not supported in stage 1; autograd is not implemented",
        )

    def clone(self) -> "ToolPose":
        result = ToolPose(
            tool_frames=list(self.tool_frames),
            position=_clone_array(self.position),
            quaternion=_clone_array(self.quaternion),
        )
        return _restore_backend(self, result)

    def detach(self) -> "ToolPose":
        result = ToolPose(
            tool_frames=list(self.tool_frames),
            position=_detach_array(self.position),
            quaternion=_detach_array(self.quaternion),
        )
        return _restore_backend(self, result)

    def contiguous(self) -> "ToolPose":
        result = ToolPose(
            tool_frames=list(self.tool_frames),
            position=np.ascontiguousarray(
                _np_array(self.position, "ToolPose.position"), dtype=np.float32
            ),
            quaternion=np.ascontiguousarray(
                _np_array(self.quaternion, "ToolPose.quaternion"), dtype=np.float32
            ),
        )
        return _restore_backend(self, result)

    def __len__(self) -> int:
        return len(self.tool_frames)

    def __getitem__(self, idx: Union[int, str, Any]) -> Union[Pose, "ToolPose"]:
        if isinstance(idx, str):
            return self.get_link_pose(idx)
        position = _np_array(self.position, "ToolPose.position")
        quaternion = _np_array(self.quaternion, "ToolPose.quaternion")
        index = _index_value(idx, "ToolPose.__getitem__")
        try:
            if isinstance(index, (int, np.integer)):
                p = np.expand_dims(position[int(index)], 0)
                q = np.expand_dims(quaternion[int(index)], 0)
            else:
                p = position[index]
                q = quaternion[index]
        except (IndexError, TypeError) as exc:
            raise value_error("ToolPose.__getitem__", str(exc)) from exc
        result = ToolPose(tool_frames=list(self.tool_frames), position=p, quaternion=q)
        return _restore_backend(self, result)

    def reorder_links(self, ordered_tool_frames: List[str]) -> "ToolPose":
        ordered = _validate_tool_frames(
            ordered_tool_frames, "ToolPose.reorder_links.ordered_tool_frames"
        )
        if not set(ordered).issubset(self.tool_frames):
            raise value_error(
                "ToolPose.reorder_links",
                f"Ordered link names {ordered} not a subset of {self.tool_frames}",
            )
        if self.tool_frames == ordered:
            return self
        indices = [self.tool_frames.index(name) for name in ordered]
        position = _np_array(self.position, "ToolPose.position")[:, :, indices, :]
        quaternion = _np_array(self.quaternion, "ToolPose.quaternion")[:, :, indices, :]
        result = ToolPose(
            tool_frames=ordered,
            position=np.ascontiguousarray(position, dtype=np.float32),
            quaternion=np.ascontiguousarray(quaternion, dtype=np.float32),
        )
        return _restore_backend(self, result)

    def as_goal(self, ordered_tool_frames: Optional[List[str]] = None) -> "GoalToolPose":
        tp = self.reorder_links(ordered_tool_frames) if ordered_tool_frames else self
        position = np.expand_dims(
            _np_array(tp.position, "ToolPose.position"), axis=3
        ).astype(np.float32)
        quaternion = np.expand_dims(
            _np_array(tp.quaternion, "ToolPose.quaternion"), axis=3
        ).astype(np.float32)
        result = GoalToolPose(
            tool_frames=list(tp.tool_frames), position=position, quaternion=quaternion
        )
        return _restore_backend(self, result)

    def to_numpy(self) -> "ToolPose":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_numpy(self.position, name="ToolPose.position"),
            quaternion=as_numpy(self.quaternion, name="ToolPose.quaternion"),
        )

    def to_torch(self) -> "ToolPose":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_torch(self.position, name="ToolPose.position"),
            quaternion=as_torch(self.quaternion, name="ToolPose.quaternion"),
        )


@dataclass
class GoalToolPose:
    """5D goal pose: position ``[B,H,L,G,3]``, quaternion ``[B,H,L,G,4]`` (wxyz)."""

    tool_frames: List[str]
    position: Any
    quaternion: Any

    def __post_init__(self) -> None:
        frames = _validate_tool_frames(self.tool_frames, "GoalToolPose.tool_frames")
        position = as_numpy(self.position, name="GoalToolPose.position")
        quaternion = as_numpy(self.quaternion, name="GoalToolPose.quaternion")
        if position.ndim != 5:
            raise value_error(
                "GoalToolPose.position",
                f"GoalToolPose position must be 5D [B,H,L,G,3], got {position.shape}",
            )
        if quaternion.ndim != 5:
            raise value_error(
                "GoalToolPose.quaternion",
                f"GoalToolPose quaternion must be 5D [B,H,L,G,4], got {quaternion.shape}",
            )
        if position.shape[-1] != 3:
            raise value_error(
                "GoalToolPose.position",
                f"GoalToolPose position trailing dimension must be 3, got {position.shape}",
            )
        if quaternion.shape[-1] != 4:
            raise value_error(
                "GoalToolPose.quaternion",
                f"GoalToolPose quaternion trailing dimension must be 4, got {quaternion.shape}",
            )
        if position.shape[2] != len(frames):
            raise value_error(
                "GoalToolPose.tool_frames",
                f"num_links dim ({position.shape[2]}) != len(tool_frames) ({len(frames)})",
            )
        if position.shape[:4] != quaternion.shape[:4]:
            raise value_error(
                "GoalToolPose.shape",
                f"position batch shape {position.shape[:4]} != quaternion batch shape "
                f"{quaternion.shape[:4]}",
            )
        object.__setattr__(self, "tool_frames", frames)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", quaternion)

    @property
    def batch_size(self) -> int:
        return int(self.position.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.position.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.position.shape[2])

    @property
    def num_goalset(self) -> int:
        return int(self.position.shape[3])

    @property
    def shape(self) -> Any:
        return self.position.shape

    @property
    def ndim(self) -> int:
        return int(self.position.ndim)

    @property
    def device(self) -> Any:
        return _array_device(self.position)

    @classmethod
    def from_poses(
        cls,
        pose_dict: Dict[str, Pose],
        ordered_tool_frames: Optional[List[str]] = None,
        num_goalset: int = 1,
    ) -> "GoalToolPose":
        if not isinstance(pose_dict, dict):
            raise value_error(
                "GoalToolPose.from_poses",
                f"pose_dict must be a dict, got {type(pose_dict).__name__}",
            )
        if not pose_dict:
            raise value_error("GoalToolPose.from_poses", "pose_dict cannot be empty")
        if isinstance(num_goalset, bool) or not isinstance(num_goalset, int) or num_goalset <= 0:
            raise value_error(
                "GoalToolPose.from_poses",
                f"num_goalset must be a positive integer, got {num_goalset!r}",
            )
        for name, pose in pose_dict.items():
            if not isinstance(name, str) or not name:
                raise value_error(
                    "GoalToolPose.from_poses",
                    f"frame name must be a non-empty string, got {name!r}",
                )
            if not isinstance(pose, Pose):
                raise value_error(
                    "GoalToolPose.from_poses",
                    f"pose for link '{name}' must be a Pose, got {type(pose).__name__}",
                )
        frames = (
            list(ordered_tool_frames)
            if ordered_tool_frames
            else list(pose_dict.keys())
        )
        frames = _validate_tool_frames(frames, "GoalToolPose.from_poses.ordered_tool_frames")
        missing = set(frames) - set(pose_dict.keys())
        if missing:
            raise value_error(
                "GoalToolPose.from_poses", f"Missing poses for links: {missing}"
            )
        first = pose_dict[frames[0]]
        if first.position is None or first.quaternion is None:
            raise value_error(
                "GoalToolPose.from_poses", "poses must provide position and quaternion"
            )
        first_position = _np_array(first.position, "GoalToolPose.position")
        if first_position.ndim != 2 or first_position.shape[-1] != 3:
            raise value_error(
                "GoalToolPose.from_poses",
                f"pose position must have shape (B*G, 3), got {first_position.shape}",
            )
        total_batch = int(first_position.shape[0])
        if total_batch <= 0 or total_batch % int(num_goalset) != 0:
            raise value_error(
                "GoalToolPose.from_poses",
                f"{total_batch} pose rows are not divisible by {num_goalset} goal sets",
            )
        batch = total_batch // int(num_goalset)
        positions = []
        quaternions = []
        for frame in frames:
            pose = pose_dict[frame]
            if pose.position is None or pose.quaternion is None:
                raise value_error(
                    "GoalToolPose.from_poses",
                    f"pose for link '{frame}' is missing position or quaternion",
                )
            position = _np_array(pose.position, "GoalToolPose.position")
            quaternion = _np_array(pose.quaternion, "GoalToolPose.quaternion")
            if (
                position.ndim != 2
                or position.shape[-1] != 3
                or position.shape[0] != total_batch
                or quaternion.ndim != 2
                or quaternion.shape[-1] != 4
                or quaternion.shape[0] != total_batch
            ):
                raise value_error(
                    "GoalToolPose.from_poses",
                    f"pose for link '{frame}' has shape {position.shape}/{quaternion.shape}; "
                    f"expected ({total_batch}, 3)/({total_batch}, 4)",
                )
            positions.append(position.reshape(batch, int(num_goalset), 3))
            quaternions.append(quaternion.reshape(batch, int(num_goalset), 4))
        position_stack = np.stack(positions, axis=1)
        quaternion_stack = np.stack(quaternions, axis=1)
        position_out = np.expand_dims(position_stack, axis=1).astype(np.float32)
        quaternion_out = np.expand_dims(quaternion_stack, axis=1).astype(np.float32)
        result = cls(
            tool_frames=frames,
            position=position_out,
            quaternion=quaternion_out,
        )
        return _restore_backend(first, result)

    def get_link_pose(self, link_name: str, make_contiguous: bool = False) -> Pose:
        if link_name not in self.tool_frames:
            raise value_error(
                "GoalToolPose.get_link_pose",
                f"Link {link_name} not found in {self.tool_frames}",
            )
        link_index = self.tool_frames.index(link_name)
        position = _np_array(self.position, "GoalToolPose.position")
        quaternion = _np_array(self.quaternion, "GoalToolPose.quaternion")
        pos = position[:, :, link_index, :, :].reshape(-1, 3)
        quat = quaternion[:, :, link_index, :, :].reshape(-1, 4)
        if make_contiguous:
            pos = np.ascontiguousarray(pos, dtype=np.float32)
            quat = np.ascontiguousarray(quat, dtype=np.float32)
        result = Pose(
            position=pos,
            quaternion=quat,
            name=link_name,
            normalize_rotation=False,
        )
        return _restore_backend(self, result)

    def to_dict(self, make_contiguous: bool = True) -> Dict[str, Pose]:
        return {
            name: self.get_link_pose(name, make_contiguous) for name in self.tool_frames
        }

    def copy_(self, other: "GoalToolPose") -> None:
        if not isinstance(other, GoalToolPose):
            raise value_error("GoalToolPose.copy_", "other must be a GoalToolPose")
        self.tool_frames = list(other.tool_frames)
        _copy_into(self.position, other.position, "GoalToolPose.position")
        _copy_into(self.quaternion, other.quaternion, "GoalToolPose.quaternion")

    def requires_grad_(self, requires_grad: bool) -> None:
        raise not_implemented_error(
            "GoalToolPose.requires_grad_",
            "requires_grad is not supported in stage 1; autograd is not implemented",
        )

    def clone(self) -> "GoalToolPose":
        result = GoalToolPose(
            tool_frames=list(self.tool_frames),
            position=_clone_array(self.position),
            quaternion=_clone_array(self.quaternion),
        )
        return _restore_backend(self, result)

    def detach(self) -> "GoalToolPose":
        result = GoalToolPose(
            tool_frames=list(self.tool_frames),
            position=_detach_array(self.position),
            quaternion=_detach_array(self.quaternion),
        )
        return _restore_backend(self, result)

    def __len__(self) -> int:
        return len(self.tool_frames)

    def __getitem__(self, idx: Union[int, str, Any]) -> Union[Pose, "GoalToolPose"]:
        if isinstance(idx, str):
            return self.get_link_pose(idx)
        position = _np_array(self.position, "GoalToolPose.position")
        quaternion = _np_array(self.quaternion, "GoalToolPose.quaternion")
        index = _index_value(idx, "GoalToolPose.__getitem__")
        try:
            if isinstance(index, (int, np.integer)):
                p = np.expand_dims(position[int(index)], 0)
                q = np.expand_dims(quaternion[int(index)], 0)
            else:
                p = position[index]
                q = quaternion[index]
        except (IndexError, TypeError) as exc:
            raise value_error("GoalToolPose.__getitem__", str(exc)) from exc
        result = GoalToolPose(tool_frames=list(self.tool_frames), position=p, quaternion=q)
        return _restore_backend(self, result)

    def reorder_links(self, ordered_tool_frames: List[str]) -> "GoalToolPose":
        ordered = _validate_tool_frames(
            ordered_tool_frames, "GoalToolPose.reorder_links.ordered_tool_frames"
        )
        if not set(ordered).issubset(self.tool_frames):
            raise value_error(
                "GoalToolPose.reorder_links",
                f"Ordered link names {ordered} not a subset of {self.tool_frames}",
            )
        if self.tool_frames == ordered:
            return self
        indices = [self.tool_frames.index(name) for name in ordered]
        position = _np_array(self.position, "GoalToolPose.position")[
            :, :, indices, :, :
        ]
        quaternion = _np_array(self.quaternion, "GoalToolPose.quaternion")[
            :, :, indices, :, :
        ]
        result = GoalToolPose(
            tool_frames=ordered,
            position=np.ascontiguousarray(position, dtype=np.float32),
            quaternion=np.ascontiguousarray(quaternion, dtype=np.float32),
        )
        return _restore_backend(self, result)

    def to_numpy(self) -> "GoalToolPose":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_numpy(self.position, name="GoalToolPose.position"),
            quaternion=as_numpy(self.quaternion, name="GoalToolPose.quaternion"),
        )

    def to_torch(self) -> "GoalToolPose":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_torch(self.position, name="GoalToolPose.position"),
            quaternion=as_torch(self.quaternion, name="GoalToolPose.quaternion"),
        )


@dataclass
class KinematicsState:
    """Kinematic state of a robot (numpy storage by default)."""

    tool_poses: Optional[ToolPose] = None
    tool_jacobians: Optional[Any] = None
    robot_spheres: Optional[Any] = None
    robot_com: Optional[Any] = None
    robot_collision_geometry: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.tool_poses is not None and not isinstance(self.tool_poses, ToolPose):
            raise value_error(
                "KinematicsState.tool_poses",
                f"expected a ToolPose, got {type(self.tool_poses).__name__}",
            )
        _reject_scalar_tensor(
            self.tool_jacobians, "KinematicsState.tool_jacobians"
        )
        _reject_scalar_tensor(
            self.robot_spheres, "KinematicsState.robot_spheres"
        )
        _reject_scalar_tensor(self.robot_com, "KinematicsState.robot_com")
        tool_jacobians = _optional_storage(
            self.tool_jacobians, "KinematicsState.tool_jacobians"
        )
        if tool_jacobians is not None:
            if tool_jacobians.ndim < 1 or any(dim == 0 for dim in tool_jacobians.shape):
                raise value_error(
                    "KinematicsState.tool_jacobians",
                    f"expected rank >= 1 with non-zero dims, got shape {tool_jacobians.shape}",
                )
        robot_spheres = _optional_storage(
            self.robot_spheres, "KinematicsState.robot_spheres"
        )
        if robot_spheres is not None:
            if robot_spheres.ndim < 1 or robot_spheres.shape[-1] != 4:
                raise value_error(
                    "KinematicsState.robot_spheres",
                    f"expected trailing dimension 4 (x, y, z, r), got shape {robot_spheres.shape}",
                )
        robot_com = _optional_storage(self.robot_com, "KinematicsState.robot_com")
        if robot_com is not None:
            if robot_com.ndim < 1 or robot_com.shape[-1] != 4:
                raise value_error(
                    "KinematicsState.robot_com",
                    f"expected trailing dimension 4 (xyz, mass), got shape {robot_com.shape}",
                )
        object.__setattr__(self, "tool_jacobians", tool_jacobians)
        object.__setattr__(self, "robot_spheres", robot_spheres)
        object.__setattr__(self, "robot_com", robot_com)

    @property
    def tool_frames(self) -> List[str]:
        if self.tool_poses is not None:
            return self.tool_poses.tool_frames
        return []

    def get_link_spheres(self) -> Any:
        return self.robot_spheres

    def clone(self) -> "KinematicsState":
        geometry = self.robot_collision_geometry
        if geometry is not None:
            method = getattr(geometry, "clone", None)
            if not callable(method):
                raise not_implemented_error(
                    "KinematicsState.clone",
                    "robot_collision_geometry must provide clone()",
                )
            geometry = method()
        result = KinematicsState(
            robot_spheres=_clone_array(self.robot_spheres),
            tool_jacobians=_clone_array(self.tool_jacobians),
            tool_poses=self.tool_poses.clone() if self.tool_poses is not None else None,
            robot_com=_clone_array(self.robot_com),
            robot_collision_geometry=geometry,
        )
        return _restore_backend(self, result)

    def detach(self) -> "KinematicsState":
        geometry = self.robot_collision_geometry
        if geometry is not None:
            method = getattr(geometry, "detach", None)
            if not callable(method):
                raise not_implemented_error(
                    "KinematicsState.detach",
                    "robot_collision_geometry must provide detach()",
                )
            geometry = method()
        result = KinematicsState(
            robot_spheres=_detach_array(self.robot_spheres),
            tool_jacobians=_detach_array(self.tool_jacobians),
            tool_poses=self.tool_poses.detach() if self.tool_poses is not None else None,
            robot_com=_detach_array(self.robot_com),
            robot_collision_geometry=geometry,
        )
        return _restore_backend(self, result)

    def copy_(self, other: "KinematicsState") -> "KinematicsState":
        if not isinstance(other, KinematicsState):
            raise value_error("KinematicsState.copy_", "other must be a KinematicsState")
        if self.robot_collision_geometry is not None:
            if other.robot_collision_geometry is None:
                raise value_error(
                    "KinematicsState.copy_",
                    "other.robot_collision_geometry is None",
                )
            method = getattr(self.robot_collision_geometry, "copy_", None)
            if not callable(method):
                raise not_implemented_error(
                    "KinematicsState.copy_",
                    "robot_collision_geometry must provide copy_()",
                )
            method(other.robot_collision_geometry)
        else:
            self.robot_collision_geometry = other.robot_collision_geometry
        if self.robot_spheres is not None:
            _copy_into(self.robot_spheres, other.robot_spheres, "KinematicsState.robot_spheres")
        if self.tool_jacobians is not None:
            _copy_into(
                self.tool_jacobians, other.tool_jacobians, "KinematicsState.tool_jacobians"
            )
        if self.tool_poses is not None:
            if other.tool_poses is None:
                raise value_error("KinematicsState.copy_", "other.tool_poses is None")
            self.tool_poses.copy_(other.tool_poses)
        if self.robot_com is not None:
            _copy_into(self.robot_com, other.robot_com, "KinematicsState.robot_com")
        return self

    def __len__(self) -> int:
        if self.robot_spheres is not None:
            return int(self.robot_spheres.shape[0])
        if self.tool_poses is not None:
            return int(self.tool_poses.batch_size)
        if self.tool_jacobians is not None:
            return int(self.tool_jacobians.shape[0])
        return 0

    def __getitem__(self, idx: Any) -> "KinematicsState":
        index = _index_value(idx, "KinematicsState.__getitem__")

        def _index(value: Any, name: str) -> Any:
            if value is None:
                return None
            array = _np_array(value, name)
            try:
                return array[index]
            except (IndexError, TypeError) as exc:
                raise value_error("KinematicsState.__getitem__", str(exc)) from exc

        result = KinematicsState(
            robot_spheres=_index(self.robot_spheres, "KinematicsState.robot_spheres"),
            tool_jacobians=_index(
                self.tool_jacobians, "KinematicsState.tool_jacobians"
            ),
            tool_poses=(
                self.tool_poses[index] if self.tool_poses is not None else None
            ),
            robot_com=_index(self.robot_com, "KinematicsState.robot_com"),
            robot_collision_geometry=self.robot_collision_geometry,
        )
        return result

    def to_numpy(self) -> "KinematicsState":
        return _replace_fields(
            self,
            tool_poses=(
                self.tool_poses.to_numpy() if self.tool_poses is not None else None
            ),
            tool_jacobians=(
                None
                if self.tool_jacobians is None
                else as_numpy(self.tool_jacobians, name="KinematicsState.tool_jacobians")
            ),
            robot_spheres=(
                None
                if self.robot_spheres is None
                else as_numpy(self.robot_spheres, name="KinematicsState.robot_spheres")
            ),
            robot_com=(
                None
                if self.robot_com is None
                else as_numpy(self.robot_com, name="KinematicsState.robot_com")
            ),
        )

    def to_torch(self) -> "KinematicsState":
        return _replace_fields(
            self,
            tool_poses=(self.tool_poses.to_torch() if self.tool_poses is not None else None),
            tool_jacobians=(
                None
                if self.tool_jacobians is None
                else as_torch(self.tool_jacobians, name="KinematicsState.tool_jacobians")
            ),
            robot_spheres=(
                None
                if self.robot_spheres is None
                else as_torch(self.robot_spheres, name="KinematicsState.robot_spheres")
            ),
            robot_com=(
                None
                if self.robot_com is None
                else as_torch(self.robot_com, name="KinematicsState.robot_com")
            ),
        )


def _kinematics_uses_merged_batch_seed_dim(
    joint_position: np.ndarray,
    robot_spheres: Optional[Any],
    tool_position: Optional[Any] = None,
) -> bool:
    ref = robot_spheres if robot_spheres is not None else tool_position
    if ref is None or ref.ndim != 4:
        return False
    if joint_position.ndim == 3:
        return int(ref.shape[0]) == int(joint_position.shape[0]) * int(
            joint_position.shape[1]
        )
    if joint_position.ndim == 4:
        return int(ref.shape[0]) == int(joint_position.shape[0]) * int(
            joint_position.shape[1]
        )
    return False


@dataclass
class RobotState:
    """Joint state together with optional kinematics products."""

    joint_state: "JointState"
    joint_torque: Optional[Any] = None
    cuda_robot_model_state: Optional[KinematicsState] = None

    def __post_init__(self) -> None:
        if not isinstance(self.joint_state, JointState):
            raise value_error(
                "RobotState.joint_state",
                f"expected a JointState, got {type(self.joint_state).__name__}",
            )
        if (
            self.cuda_robot_model_state is not None
            and not isinstance(self.cuda_robot_model_state, KinematicsState)
        ):
            raise value_error(
                "RobotState.cuda_robot_model_state",
                "expected a KinematicsState or None, got "
                f"{type(self.cuda_robot_model_state).__name__}",
            )
        torque = None
        if self.joint_torque is not None:
            backend = self.joint_state.device_cfg.tensor_backend
            device = self.joint_state.device_cfg.device
            torque = _storage_array(
                self.joint_torque,
                "RobotState.joint_torque",
                backend=backend,
                device=device,
            )
            position = _np_array(self.joint_state.position, "JointState.position")
            torque_shape = tuple(torque.shape)
            if torque_shape != tuple(position.shape):
                raise value_error(
                    "RobotState.joint_torque",
                    f"shape {torque_shape} does not match joint_state.position shape "
                    f"{position.shape}",
                )
        object.__setattr__(self, "joint_torque", torque)

    def data_ptr(self) -> int:
        return int(self.joint_state.data_ptr())

    def __getitem__(self, idx: Any) -> "RobotState":
        index = _index_value(idx, "RobotState.__getitem__")
        torque = None
        if self.joint_torque is not None:
            torque_array = _np_array(self.joint_torque, "RobotState.joint_torque")
            try:
                torque = torque_array[index]
            except (IndexError, TypeError) as exc:
                raise value_error("RobotState.__getitem__", str(exc)) from exc
        state = self.cuda_robot_model_state
        kinematics = state[index] if state is not None else None
        return RobotState(
            joint_state=self.joint_state[index],
            joint_torque=torque,
            cuda_robot_model_state=kinematics,
        )

    def detach(self) -> "RobotState":
        torque = _detach_array(self.joint_torque)
        kinematics = (
            self.cuda_robot_model_state.detach()
            if self.cuda_robot_model_state is not None
            else None
        )
        return RobotState(
            joint_state=self.joint_state.detach(),
            joint_torque=torque,
            cuda_robot_model_state=kinematics,
        )

    @property
    def robot_spheres(self) -> Optional[Any]:
        if self.cuda_robot_model_state is None:
            return None
        return self.cuda_robot_model_state.robot_spheres

    @property
    def link_poses(self) -> Optional[ToolPose]:
        if self.cuda_robot_model_state is None:
            return None
        return self.cuda_robot_model_state.tool_poses

    @property
    def tool_poses(self) -> Optional[ToolPose]:
        if self.cuda_robot_model_state is None:
            return None
        return self.cuda_robot_model_state.tool_poses

    @property
    def tool_jacobians(self) -> Optional[Any]:
        if self.cuda_robot_model_state is None:
            return None
        return self.cuda_robot_model_state.tool_jacobians

    @property
    def tool_frames(self) -> List[str]:
        if self.tool_poses is not None:
            return self.tool_poses.tool_frames
        return []

    def __len__(self) -> int:
        return len(self.joint_state)

    def copy_at_batch_seed_indices(
        self, other: "RobotState", batch_idx: Any, seed_idx: Any
    ) -> "RobotState":
        if not isinstance(other, RobotState):
            raise value_error(
                "RobotState.copy_at_batch_seed_indices", "other must be a RobotState"
            )
        batch_index = _index_value(batch_idx, "RobotState.copy_at_batch_seed_indices.batch_idx")
        seed_index = _index_value(seed_idx, "RobotState.copy_at_batch_seed_indices.seed_idx")

        def _copy_batch_seed(target: Any, source: Any, name: str) -> None:
            if target is None:
                return
            if source is None:
                raise value_error(name, "source tensor is missing")
            tgt = _np_array(target, name)
            src = _np_array(source, name)
            if tgt.shape != src.shape:
                raise value_error(
                    name, f"shape mismatch: target {tgt.shape} != source {src.shape}"
                )
            try:
                tgt[batch_index, seed_index] = src[batch_index, seed_index]
            except (IndexError, TypeError) as exc:
                raise value_error(name, str(exc)) from exc

        js_target = self.joint_state
        js_source = other.joint_state
        for field_name in (
            "position",
            "velocity",
            "acceleration",
            "jerk",
            "dt",
            "knot_dt",
            "knot",
        ):
            target_value = getattr(js_target, field_name)
            source_value = getattr(js_source, field_name)
            if target_value is None:
                continue
            if source_value is None:
                if field_name in ("dt", "knot_dt"):
                    continue
                raise value_error(
                    f"JointState.{field_name}", "source tensor is missing"
                )
            target_array = _np_array(target_value, f"JointState.{field_name}")
            source_array = _np_array(source_value, f"JointState.{field_name}")
            if target_array.shape != source_array.shape:
                raise value_error(
                    f"JointState.{field_name}",
                    f"shape mismatch: target {target_array.shape} != source {source_array.shape}",
                )
            try:
                target_array[batch_index, seed_index] = source_array[
                    batch_index, seed_index
                ]
            except (IndexError, TypeError) as exc:
                raise value_error(f"JointState.{field_name}", str(exc)) from exc
        q = _np_array(self.joint_state.position, "JointState.position")
        tp_pos = (
            _np_array(self.tool_poses.position, "ToolPose.position")
            if self.tool_poses is not None
            else None
        )
        use_linear = _kinematics_uses_merged_batch_seed_dim(
            q, self.robot_spheres, tp_pos
        )
        if use_linear:
            num_seeds = int(q.shape[1])
            lin = batch_index * num_seeds + seed_index
            if self.robot_spheres is not None and other.robot_spheres is not None:
                target = _np_array(self.robot_spheres, "KinematicsState.robot_spheres")
                source = _np_array(other.robot_spheres, "KinematicsState.robot_spheres")
                target[lin] = source[lin]
            if self.tool_poses is not None and other.tool_poses is not None:
                target_pos = _np_array(self.tool_poses.position, "ToolPose.position")
                source_pos = _np_array(other.tool_poses.position, "ToolPose.position")
                target_pos[lin] = source_pos[lin]
                target_quat = _np_array(self.tool_poses.quaternion, "ToolPose.quaternion")
                source_quat = _np_array(other.tool_poses.quaternion, "ToolPose.quaternion")
                target_quat[lin] = source_quat[lin]
            if self.tool_jacobians is not None and other.tool_jacobians is not None:
                target = _np_array(self.tool_jacobians, "KinematicsState.tool_jacobians")
                source = _np_array(other.tool_jacobians, "KinematicsState.tool_jacobians")
                target[lin] = source[lin]
        else:
            if self.robot_spheres is not None and other.robot_spheres is not None:
                target = _np_array(self.robot_spheres, "KinematicsState.robot_spheres")
                source = _np_array(other.robot_spheres, "KinematicsState.robot_spheres")
                target[batch_index, seed_index] = source[batch_index, seed_index]
            if self.tool_poses is not None and other.tool_poses is not None:
                target_pos = _np_array(self.tool_poses.position, "ToolPose.position")
                source_pos = _np_array(other.tool_poses.position, "ToolPose.position")
                target_pos[batch_index, seed_index] = source_pos[batch_index, seed_index]
                target_quat = _np_array(self.tool_poses.quaternion, "ToolPose.quaternion")
                source_quat = _np_array(other.tool_poses.quaternion, "ToolPose.quaternion")
                target_quat[batch_index, seed_index] = source_quat[
                    batch_index, seed_index
                ]
            if self.tool_jacobians is not None and other.tool_jacobians is not None:
                target = _np_array(self.tool_jacobians, "KinematicsState.tool_jacobians")
                source = _np_array(other.tool_jacobians, "KinematicsState.tool_jacobians")
                target[batch_index, seed_index] = source[batch_index, seed_index]
        if self.joint_torque is not None:
            if other.joint_torque is None:
                raise value_error("RobotState.joint_torque", "source tensor is missing")
            target = _np_array(self.joint_torque, "RobotState.joint_torque")
            source = _np_array(other.joint_torque, "RobotState.joint_torque")
            target[batch_index, seed_index] = source[batch_index, seed_index]
        return self

    def copy_only_index(self, other: "RobotState", index: Any) -> "RobotState":
        if not isinstance(other, RobotState):
            raise value_error("RobotState.copy_only_index", "other must be a RobotState")
        idx = _index_value(index, "RobotState.copy_only_index.index")

        def _copy_at(target: Any, source: Any, name: str) -> None:
            if target is None:
                return
            if source is None:
                raise value_error(name, "source tensor is missing")
            tgt = _np_array(target, name)
            src = _np_array(source, name)
            if tgt.shape != src.shape:
                raise value_error(
                    name, f"shape mismatch: target {tgt.shape} != source {src.shape}"
                )
            try:
                tgt[idx] = src[idx]
            except (IndexError, TypeError) as exc:
                raise value_error(name, str(exc)) from exc

        js_target = self.joint_state
        js_source = other.joint_state
        for field_name in (
            "position",
            "velocity",
            "acceleration",
            "jerk",
        ):
            target_value = getattr(js_target, field_name)
            source_value = getattr(js_source, field_name)
            if target_value is None:
                continue
            if source_value is None:
                raise value_error(
                    f"JointState.{field_name}", "source tensor is missing"
                )
            target_array = _np_array(target_value, f"JointState.{field_name}")
            source_array = _np_array(source_value, f"JointState.{field_name}")
            try:
                target_array[idx] = source_array[idx]
            except (IndexError, TypeError) as exc:
                raise value_error(f"JointState.{field_name}", str(exc)) from exc
        if js_target.dt is not None:
            if js_source.dt is None:
                raise value_error("JointState.dt", "source tensor is missing")
            target_dt = _np_array(js_target.dt, "JointState.dt")
            source_dt = _np_array(js_source.dt, "JointState.dt")
            try:
                if target_dt.ndim > 0:
                    target_dt[idx] = source_dt[idx]
            except (IndexError, TypeError) as exc:
                raise value_error("JointState.dt", str(exc)) from exc
        _copy_at(
            self.robot_spheres,
            other.robot_spheres,
            "KinematicsState.robot_spheres",
        )
        if self.tool_poses is not None:
            if other.tool_poses is None:
                raise value_error("ToolPose.position", "source tool_poses is missing")
            _copy_at(
                self.tool_poses.position,
                other.tool_poses.position,
                "ToolPose.position",
            )
            _copy_at(
                self.tool_poses.quaternion,
                other.tool_poses.quaternion,
                "ToolPose.quaternion",
            )
        _copy_at(
            self.tool_jacobians,
            other.tool_jacobians,
            "KinematicsState.tool_jacobians",
        )
        if self.joint_torque is not None:
            if other.joint_torque is None:
                raise value_error("RobotState.joint_torque", "source tensor is missing")
            target_torque = _np_array(self.joint_torque, "RobotState.joint_torque")
            source_torque = _np_array(other.joint_torque, "RobotState.joint_torque")
            try:
                target_torque[idx] = source_torque[idx]
            except (IndexError, TypeError) as exc:
                raise value_error("RobotState.joint_torque", str(exc)) from exc
        return self

    def get_link_pose(self, link_name: str) -> Pose:
        if self.tool_poses is None:
            raise value_error("RobotState.get_link_pose", "Link poses are not set")
        return self.tool_poses.get_link_pose(link_name)

    def clone(self) -> "RobotState":
        return RobotState(
            joint_state=(
                self.joint_state.clone() if self.joint_state is not None else None
            ),
            joint_torque=_clone_array(self.joint_torque),
            cuda_robot_model_state=(
                self.cuda_robot_model_state.clone()
                if self.cuda_robot_model_state is not None
                else None
            ),
        )

    def copy_(self, other: "RobotState") -> None:
        if not isinstance(other, RobotState):
            raise value_error("RobotState.copy_", "other must be a RobotState")
        self.joint_state.copy_(other.joint_state)
        if self.joint_torque is not None:
            if other.joint_torque is None:
                raise value_error("RobotState.joint_torque", "other.joint_torque is None")
            _copy_into(self.joint_torque, other.joint_torque, "RobotState.joint_torque")
        if self.cuda_robot_model_state is not None:
            if other.cuda_robot_model_state is None:
                raise value_error(
                    "RobotState.cuda_robot_model_state",
                    "other.cuda_robot_model_state is None",
                )
            self.cuda_robot_model_state.copy_(other.cuda_robot_model_state)

    def to_numpy(self) -> "RobotState":
        return _replace_fields(
            self,
            joint_state=self.joint_state.to_numpy(),
            joint_torque=(
                None
                if self.joint_torque is None
                else as_numpy(self.joint_torque, name="RobotState.joint_torque")
            ),
            cuda_robot_model_state=(
                self.cuda_robot_model_state.to_numpy()
                if self.cuda_robot_model_state is not None
                else None
            ),
        )

    def to_torch(self) -> "RobotState":
        return _replace_fields(
            self,
            joint_state=self.joint_state.to_torch(),
            joint_torque=(
                None
                if self.joint_torque is None
                else as_torch(self.joint_torque, name="RobotState.joint_torque")
            ),
            cuda_robot_model_state=(
                self.cuda_robot_model_state.to_torch()
                if self.cuda_robot_model_state is not None
                else None
            ),
        )


@dataclass
class JointState:
    """Joint-space state: position, optional derivatives, joint names and time step."""

    position: Any
    velocity: Optional[Any] = None
    acceleration: Optional[Any] = None
    joint_names: Optional[List[str]] = None
    jerk: Optional[Any] = None
    device_cfg: DeviceCfg = DeviceCfg()
    dt: Optional[Any] = None
    aux_data: dict = field(default_factory=lambda: {})
    knot: Optional[Any] = None
    knot_dt: Optional[Any] = None
    control_space: Optional[Any] = None

    def __post_init__(self) -> None:
        cfg = _require_device_cfg(self.device_cfg, "JointState.device_cfg")
        backend = cfg.tensor_backend
        device = cfg.device
        _reject_scalar_tensor(self.position, "JointState.position")
        _reject_scalar_tensor(self.velocity, "JointState.velocity")
        _reject_scalar_tensor(self.acceleration, "JointState.acceleration")
        _reject_scalar_tensor(self.jerk, "JointState.jerk")
        position = _storage_array(
            self.position, "JointState.position", backend=backend, device=device
        )
        if isinstance(position, np.ndarray):
            position = _validate_state_array(position, "JointState.position")
        else:
            if len(position.shape) < 1 or any(dim == 0 for dim in position.shape):
                raise value_error(
                    "JointState.position",
                    f"expected rank >= 1 with non-zero dims, got shape {tuple(position.shape)}",
                )
        dof = int(position.shape[-1])
        velocity = _optional_storage(
            self.velocity, "JointState.velocity", backend=backend, device=device
        )
        acceleration = _optional_storage(
            self.acceleration, "JointState.acceleration", backend=backend, device=device
        )
        jerk = _optional_storage(
            self.jerk, "JointState.jerk", backend=backend, device=device
        )
        for name, value in (
            ("velocity", velocity),
            ("acceleration", acceleration),
            ("jerk", jerk),
        ):
            if value is None:
                continue
            if tuple(value.shape) != tuple(position.shape):
                raise value_error(
                    f"JointState.{name}",
                    f"shape {tuple(value.shape)} does not match position shape "
                    f"{tuple(position.shape)}",
                )
        dt = _optional_storage(self.dt, "JointState.dt", backend=backend, device=device)
        if dt is not None and len(dt.shape) > 2:
            raise value_error(
                "JointState.dt", f"expected rank <= 2, got shape {tuple(dt.shape)}"
            )
        knot = _optional_storage(
            self.knot, "JointState.knot", backend=backend, device=device
        )
        knot_dt = _optional_storage(
            self.knot_dt, "JointState.knot_dt", backend=backend, device=device
        )
        joint_names = _validate_joint_names(
            self.joint_names, dof, "JointState.joint_names"
        )
        if not isinstance(self.aux_data, dict):
            raise value_error(
                "JointState.aux_data",
                f"expected a dict, got {type(self.aux_data).__name__}",
            )
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "velocity", velocity)
        object.__setattr__(self, "acceleration", acceleration)
        object.__setattr__(self, "joint_names", joint_names)
        object.__setattr__(self, "jerk", jerk)
        object.__setattr__(self, "device_cfg", cfg)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "knot", knot)
        object.__setattr__(self, "knot_dt", knot_dt)

    def data_ptr(self) -> int:
        if isinstance(self.position, np.ndarray):
            return int(self.position.ctypes.data)
        method = getattr(self.position, "data_ptr", None)
        if callable(method):
            return int(method())
        raise value_error("JointState.data_ptr", "position does not expose a data pointer")

    @property
    def device(self) -> Any:
        return _array_device(self.position)

    @property
    def dtype(self) -> Any:
        return self.position.dtype

    @property
    def shape(self) -> Any:
        return self.position.shape

    @property
    def ndim(self) -> int:
        return int(self.position.ndim)

    @staticmethod
    def from_numpy(
        joint_names: List[str],
        position: Any,
        velocity: Optional[Any] = None,
        acceleration: Optional[Any] = None,
        jerk: Optional[Any] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "JointState":
        cfg = _require_device_cfg(device_cfg, "JointState.from_numpy")
        backend = cfg.tensor_backend
        device = cfg.device
        _reject_scalar_tensor(position, "JointState.position")
        _reject_scalar_tensor(velocity, "JointState.velocity")
        _reject_scalar_tensor(acceleration, "JointState.acceleration")
        _reject_scalar_tensor(jerk, "JointState.jerk")
        pos = _storage_array(
            position, "JointState.position", backend=backend, device=device
        )
        if len(pos.shape) < 1 or any(dim == 0 for dim in pos.shape):
            raise value_error(
                "JointState.position",
                f"expected rank >= 1 with non-zero dims, got shape {tuple(pos.shape)}",
            )
        zero = _storage_array(
            np.zeros(tuple(pos.shape), dtype=np.float32),
            "JointState.zeros",
            backend=backend,
            device=device,
        )
        vel = (
            _storage_array(velocity, "JointState.velocity", backend=backend, device=device)
            if velocity is not None
            else _clone_array(zero)
        )
        acc = (
            _storage_array(
                acceleration, "JointState.acceleration", backend=backend, device=device
            )
            if acceleration is not None
            else _clone_array(zero)
        )
        je = (
            _storage_array(jerk, "JointState.jerk", backend=backend, device=device)
            if jerk is not None
            else _clone_array(zero)
        )
        return JointState(
            position=pos,
            velocity=vel,
            acceleration=acc,
            joint_names=joint_names,
            jerk=je,
            device_cfg=cfg,
        )

    @staticmethod
    def from_position(
        position: Any, joint_names: Optional[List[str]] = None
    ) -> "JointState":
        _reject_scalar_tensor(position, "JointState.position")
        pos = _storage_array(position, "JointState.position", backend="numpy")
        if pos.ndim < 1 or any(dim == 0 for dim in pos.shape):
            raise value_error(
                "JointState.position",
                f"expected rank >= 1 with non-zero dims, got shape {pos.shape}",
            )
        zeros = np.zeros(pos.shape, dtype=np.float32)
        return JointState(
            position=pos,
            velocity=zeros.copy(),
            acceleration=zeros.copy(),
            joint_names=joint_names,
            jerk=zeros.copy(),
        )

    @staticmethod
    def from_state_tensor(
        state_tensor: Any, joint_names: Optional[List[str]] = None, dof: int = 7
    ) -> "JointState":
        if isinstance(dof, bool) or not isinstance(dof, int) or dof <= 0:
            raise value_error("JointState.from_state_tensor", f"dof must be a positive integer, got {dof!r}")
        state = _storage_array(state_tensor, "JointState.state_tensor", backend="numpy")
        if state.ndim < 1 or state.shape[-1] != 4 * dof:
            raise value_error(
                "JointState.from_state_tensor",
                f"expected trailing dimension {4 * dof}, got shape {state.shape}",
            )
        position = np.ascontiguousarray(state[..., :dof], dtype=np.float32)
        velocity = np.ascontiguousarray(state[..., dof : 2 * dof], dtype=np.float32)
        acceleration = np.ascontiguousarray(
            state[..., 2 * dof : 3 * dof], dtype=np.float32
        )
        jerk = np.ascontiguousarray(state[..., 3 * dof : 4 * dof], dtype=np.float32)
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=joint_names,
            jerk=jerk,
        )

    @staticmethod
    def from_list(
        position: Any,
        velocity: Any,
        acceleration: Any,
        device_cfg: DeviceCfg,
    ) -> "JointState":
        cfg = _require_device_cfg(device_cfg, "JointState.from_list")
        state = JointState(
            position=position, velocity=velocity, acceleration=acceleration
        )
        return state.to(cfg)

    @staticmethod
    def zeros(
        size: Tuple[int, ...],
        device_cfg: DeviceCfg,
        joint_names: Optional[List[str]] = None,
    ) -> "JointState":
        cfg = _require_device_cfg(device_cfg, "JointState.zeros")
        if isinstance(size, (str, bytes)) or not isinstance(size, (list, tuple)):
            raise value_error(
                "JointState.zeros",
                f"size must be a tuple or list of positive integers, got {size!r}",
            )
        if not size:
            raise value_error("JointState.zeros", "size must contain at least one dimension")
        dims: List[int] = []
        for index, dim in enumerate(size):
            if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
                raise value_error(
                    "JointState.zeros",
                    f"size[{index}] must be a positive integer, got {dim!r}",
                )
            dims.append(int(dim))
        shape = tuple(dims)
        backend = cfg.tensor_backend
        device = cfg.device
        position = _storage_array(
            np.zeros(shape, dtype=np.float32),
            "JointState.position",
            backend=backend,
            device=device,
        )
        velocity = _storage_array(
            np.zeros(shape, dtype=np.float32),
            "JointState.velocity",
            backend=backend,
            device=device,
        )
        acceleration = _storage_array(
            np.zeros(shape, dtype=np.float32),
            "JointState.acceleration",
            backend=backend,
            device=device,
        )
        jerk = _storage_array(
            np.zeros(shape, dtype=np.float32),
            "JointState.jerk",
            backend=backend,
            device=device,
        )
        dt = _storage_array(
            np.ones((dims[0],), dtype=np.float32),
            "JointState.dt",
            backend=backend,
            device=device,
        )
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=joint_names,
            jerk=jerk,
            device_cfg=cfg,
            dt=dt,
        )

    def to(self, device_cfg: DeviceCfg) -> "JointState":
        cfg = _require_device_cfg(device_cfg, "JointState.to")
        backend = cfg.tensor_backend
        device = cfg.device
        position = _storage_array(
            self.position, "JointState.position", backend=backend, device=device
        )
        velocity = _optional_storage(
            self.velocity, "JointState.velocity", backend=backend, device=device
        )
        acceleration = _optional_storage(
            self.acceleration, "JointState.acceleration", backend=backend, device=device
        )
        jerk = _optional_storage(
            self.jerk, "JointState.jerk", backend=backend, device=device
        )
        dt = _optional_storage(
            self.dt, "JointState.dt", backend=backend, device=device
        )
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=self.joint_names,
            jerk=jerk,
            device_cfg=cfg,
            dt=dt,
        )

    def clone(self) -> "JointState":
        joint_names = self.joint_names.copy() if self.joint_names is not None else None
        return JointState(
            position=_clone_array(self.position),
            velocity=_clone_array(self.velocity),
            acceleration=_clone_array(self.acceleration),
            joint_names=joint_names,
            jerk=_clone_array(self.jerk),
            device_cfg=self.device_cfg,
            dt=_clone_array(self.dt),
            knot=_clone_array(self.knot),
            knot_dt=_clone_array(self.knot_dt),
            control_space=self.control_space,
        )

    def detach(self) -> "JointState":
        self.position = _detach_array(self.position)
        if self.velocity is not None:
            self.velocity = _detach_array(self.velocity)
        if self.acceleration is not None:
            self.acceleration = _detach_array(self.acceleration)
        if self.jerk is not None:
            self.jerk = _detach_array(self.jerk)
        if self.dt is not None:
            self.dt = _detach_array(self.dt)
        return self

    def copy_reference(self, in_joint_state: "JointState") -> "JointState":
        if not isinstance(in_joint_state, JointState):
            raise value_error("JointState.copy_reference", "in_joint_state must be a JointState")
        self.position = in_joint_state.position
        self.velocity = in_joint_state.velocity
        self.acceleration = in_joint_state.acceleration
        self.jerk = in_joint_state.jerk
        self.dt = in_joint_state.dt
        self.joint_names = in_joint_state.joint_names
        self.knot = in_joint_state.knot
        self.knot_dt = in_joint_state.knot_dt
        return self

    def _same_shape(self, new_js: "JointState") -> bool:
        if tuple(_np_array(new_js.position, "JointState.position").shape) != tuple(
            _np_array(self.position, "JointState.position").shape
        ):
            return False
        if new_js.velocity is not None:
            if self.velocity is None:
                return False
            if tuple(_np_array(new_js.velocity, "JointState.velocity").shape) != tuple(
                _np_array(self.velocity, "JointState.velocity").shape
            ):
                return False
        if new_js.acceleration is not None:
            if self.acceleration is None:
                return False
            if tuple(
                _np_array(new_js.acceleration, "JointState.acceleration").shape
            ) != tuple(_np_array(self.acceleration, "JointState.acceleration").shape):
                return False
        return True

    def copy_(self, in_joint_state: "JointState", allow_clone: bool = True) -> "JointState":
        if not isinstance(in_joint_state, JointState):
            raise value_error("JointState.copy_", "in_joint_state must be a JointState")
        if in_joint_state.joint_names is not None:
            self.joint_names = list(in_joint_state.joint_names)
        if self._same_shape(in_joint_state):
            _copy_into(self.position, in_joint_state.position, "JointState.position")
            for field_name in ("velocity", "acceleration", "jerk", "dt"):
                target = getattr(self, field_name)
                source = getattr(in_joint_state, field_name)
                if target is not None and source is not None:
                    _copy_into(target, source, f"JointState.{field_name}")
            return self
        if not allow_clone:
            raise value_error(
                "JointState.copy_",
                f"current state has shape: {tuple(_np_array(self.position, 'JointState.position').shape)} "
                f"while new shape is {tuple(_np_array(in_joint_state.position, 'JointState.position').shape)}",
            )
        new_state = in_joint_state.clone()
        self.copy_reference(new_state)
        return self

    def copy_data(self, in_joint_state: "JointState") -> "JointState":
        if not isinstance(in_joint_state, JointState):
            raise value_error("JointState.copy_data", "in_joint_state must be a JointState")
        for field_name in (
            "position",
            "velocity",
            "acceleration",
            "jerk",
            "dt",
        ):
            target = getattr(self, field_name)
            source = getattr(in_joint_state, field_name)
            if target is not None and source is not None and tuple(
                _np_array(target, f"JointState.{field_name}").shape
            ) == tuple(_np_array(source, f"JointState.{field_name}").shape):
                _copy_into(target, source, f"JointState.{field_name}")
            else:
                setattr(self, field_name, source)
        return self

    def unsqueeze(self, idx: int) -> "JointState":
        def _expand(value: Any, name: str) -> Any:
            if value is None:
                return None
            if isinstance(value, np.ndarray):
                return np.expand_dims(value, int(idx))
            method = getattr(value, "unsqueeze", None)
            if callable(method):
                return method(int(idx))
            return np.expand_dims(_np_array(value, name), int(idx))

        position = _expand(self.position, "JointState.position")
        velocity = _expand(self.velocity, "JointState.velocity")
        acceleration = _expand(self.acceleration, "JointState.acceleration")
        jerk = _expand(self.jerk, "JointState.jerk")
        knot = _expand(self.knot, "JointState.knot")
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=self.joint_names,
            jerk=jerk,
            device_cfg=self.device_cfg,
            dt=self.dt,
            knot=knot,
            knot_dt=self.knot_dt,
            control_space=self.control_space,
        )

    def squeeze(self, dim: Optional[int] = 0) -> "JointState":
        def _squeeze(value: Any, name: str) -> Any:
            if value is None:
                return None
            if isinstance(value, np.ndarray):
                return _numpy_squeeze(value, dim)
            method = getattr(value, "squeeze", None)
            if callable(method):
                return method(dim) if dim is not None else method()
            return _numpy_squeeze(_np_array(value, name), dim)

        position = _squeeze(self.position, "JointState.position")
        velocity = _squeeze(self.velocity, "JointState.velocity")
        acceleration = _squeeze(self.acceleration, "JointState.acceleration")
        jerk = _squeeze(self.jerk, "JointState.jerk")
        knot = _squeeze(self.knot, "JointState.knot")
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=self.joint_names,
            jerk=jerk,
            device_cfg=self.device_cfg,
            dt=self.dt,
            knot=knot,
            knot_dt=self.knot_dt,
            control_space=self.control_space,
        )

    def view(self, *shape: int) -> "JointState":
        def _reshape(value: Any, name: str, target_shape: Tuple[int, ...]) -> Any:
            if value is None:
                return None
            if isinstance(value, np.ndarray):
                try:
                    return value.reshape(*target_shape)
                except (TypeError, ValueError) as exc:
                    raise value_error(
                        name, f"cannot view shape {value.shape} as {target_shape}: {exc}"
                    ) from exc
            method = getattr(value, "view", None)
            if callable(method):
                try:
                    return method(*target_shape)
                except (TypeError, RuntimeError) as exc:
                    raise value_error(
                        name,
                        f"cannot view tensor of shape {tuple(value.shape)} as {target_shape}: {exc}",
                    ) from exc
            return _reshape(_np_array(value, name), name, target_shape)

        if not shape:
            raise value_error("JointState.view", "view requires at least one dimension")
        position = _reshape(self.position, "JointState.position", shape)
        velocity = _reshape(self.velocity, "JointState.velocity", shape)
        acceleration = _reshape(self.acceleration, "JointState.acceleration", shape)
        jerk = _reshape(self.jerk, "JointState.jerk", shape)
        if self.dt is not None and len(shape) > 2:
            dt = _reshape(self.dt, "JointState.dt", tuple(shape[:2]))
        else:
            dt = self.dt
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            joint_names=self.joint_names,
            jerk=jerk,
            dt=dt,
            device_cfg=self.device_cfg,
            knot=_clone_array(self.knot),
            knot_dt=_clone_array(self.knot_dt),
            control_space=self.control_space,
        )

    def __getitem__(self, idx: Any) -> "JointState":
        position = _np_array(self.position, "JointState.position")
        velocity = (
            _np_array(self.velocity, "JointState.velocity")
            if self.velocity is not None
            else None
        )
        acceleration = (
            _np_array(self.acceleration, "JointState.acceleration")
            if self.acceleration is not None
            else None
        )
        jerk = _np_array(self.jerk, "JointState.jerk") if self.jerk is not None else None
        dt = _np_array(self.dt, "JointState.dt") if self.dt is not None else None
        knot = (
            _np_array(self.knot, "JointState.knot") if self.knot is not None else None
        )
        knot_dt = (
            _np_array(self.knot_dt, "JointState.knot_dt")
            if self.knot_dt is not None
            else None
        )
        if isinstance(idx, list):
            index: Any = np.asarray(idx)
            if index.dtype.kind not in ("i", "u"):
                raise value_error(
                    "JointState.__getitem__", f"indices must be integers, got {index.dtype}"
                )
        elif isinstance(idx, np.ndarray):
            if idx.dtype.kind not in ("i", "u"):
                raise value_error(
                    "JointState.__getitem__", f"indices must be integers, got {idx.dtype}"
                )
            index = idx
        elif _is_torch_array(idx):
            index = _torch_index_to_numpy(idx, "JointState.__getitem__")
        else:
            index = idx
        if isinstance(index, (int, np.integer)):
            max_idx = int(index)
            if max_idx >= position.shape[0]:
                raise value_error(
                    "JointState.__getitem__",
                    f"{max_idx} index out of range, current state is of length {position.shape[0]}",
                )
            try:
                p_new = position[index]
                v_new = velocity[index] if velocity is not None else None
                a_new = acceleration[index] if acceleration is not None else None
                j_new = jerk[index] if jerk is not None else None
                dt_new = (
                    dt[int(index) : int(index) + 1]
                    if dt is not None and dt.ndim >= 1 and dt.shape[0] > 1
                    else dt
                )
                knot_new = knot[index] if knot is not None else None
                knot_dt_new = (
                    knot_dt[index]
                    if knot_dt is not None and knot_dt.ndim > 0
                    else knot_dt
                )
            except (IndexError, TypeError) as exc:
                raise value_error("JointState.__getitem__", str(exc)) from exc
        elif isinstance(index, slice):
            try:
                p_new = position[index]
                v_new = velocity[index] if velocity is not None else None
                a_new = acceleration[index] if acceleration is not None else None
                j_new = jerk[index] if jerk is not None else None
                dt_new = (
                    dt[index]
                    if dt is not None and dt.ndim >= 1 and dt.shape[0] > 1
                    else dt
                )
                knot_new = knot[index] if knot is not None else None
                knot_dt_new = (
                    knot_dt[index]
                    if knot_dt is not None and knot_dt.ndim > 0
                    else knot_dt
                )
            except (IndexError, TypeError) as exc:
                raise value_error("JointState.__getitem__", str(exc)) from exc
        else:
            index_array = np.asarray(index)
            if index_array.ndim == 0:
                return self[int(index_array)]
            max_idx = int(np.max(index_array)) if index_array.size else 0
            if index_array.size and max_idx >= position.shape[0]:
                raise value_error(
                    "JointState.__getitem__",
                    f"{max_idx} index out of range, current state is of length {position.shape[0]}",
                )
            try:
                p_new = position[index_array]
                v_new = velocity[index_array] if velocity is not None else None
                a_new = acceleration[index_array] if acceleration is not None else None
                j_new = jerk[index_array] if jerk is not None else None
                if dt is not None and dt.ndim >= 1 and dt.shape[0] > 1:
                    squeezed = np.squeeze(index_array)
                    if squeezed.ndim == 0:
                        dt_new = dt[int(squeezed) : int(squeezed) + 1]
                    elif squeezed.ndim == 1 and squeezed.shape[0] == 1:
                        dt_new = dt[int(squeezed[0]) : int(squeezed[0]) + 1]
                    else:
                        dt_new = dt[index_array]
                else:
                    dt_new = dt
                knot_new = knot[index_array] if knot is not None else None
                knot_dt_new = (
                    knot_dt[index_array]
                    if knot_dt is not None and knot_dt.ndim > 0
                    else knot_dt
                )
            except (IndexError, TypeError) as exc:
                raise value_error("JointState.__getitem__", str(exc)) from exc
        return JointState(
            position=p_new,
            velocity=v_new,
            acceleration=a_new,
            joint_names=self.joint_names,
            jerk=j_new,
            device_cfg=self.device_cfg,
            dt=dt_new,
            knot=knot_new,
            knot_dt=knot_dt_new,
            control_space=self.control_space,
        )

    def __setitem__(self, idx: Any, value: "JointState") -> None:
        if not isinstance(value, JointState):
            raise value_error("JointState.__setitem__", "value must be a JointState")
        if isinstance(idx, list):
            index: Any = np.asarray(idx)
        elif _is_torch_array(idx):
            index = _torch_index_to_numpy(idx, "JointState.__setitem__")
        else:
            index = idx
        if isinstance(index, np.ndarray) and index.dtype.kind not in ("i", "u"):
            raise value_error(
                "JointState.__setitem__", f"indices must be integers, got {index.dtype}"
            )
        if not isinstance(index, (int, np.integer, np.ndarray, slice)):
            raise value_error(
                "JointState.__setitem__",
                f"unsupported index type {type(index).__name__}",
            )
        for field_name in ("position", "velocity", "acceleration", "jerk"):
            target = getattr(self, field_name)
            source = getattr(value, field_name)
            if target is None or source is None:
                raise value_error(
                    f"JointState.{field_name}",
                    "both target and value fields must be present for assignment",
                )
            target_array = _np_array(target, f"JointState.{field_name}")
            source_array = _np_array(source, f"JointState.{field_name}")
            try:
                target_array[index] = source_array
            except (IndexError, TypeError, ValueError) as exc:
                raise value_error(f"JointState.{field_name}", str(exc)) from exc
        if self.dt is not None:
            if value.dt is None:
                raise value_error("JointState.dt", "value.dt is None")
            target_dt = _np_array(self.dt, "JointState.dt")
            source_dt = _np_array(value.dt, "JointState.dt")
            try:
                if target_dt.ndim > 0:
                    target_dt[index] = source_dt
            except (IndexError, TypeError, ValueError) as exc:
                raise value_error("JointState.dt", str(exc)) from exc

    def __len__(self) -> int:
        return int(self.position.shape[0])

    def blend(self, coeff: Any, new_state: "JointState") -> "JointState":
        raise not_implemented_error(
            "JointState.blend",
            "deprecated torch-kernel blend is not mapped in stage 1; use blend_joint_states",
        )

    def get_state_tensor(self) -> Any:
        raise not_implemented_error(
            "JointState.get_state_tensor",
            "deprecated joint_state_to_tensor is not mapped in stage 1",
        )

    def stack(self, new_state: "JointState") -> "JointState":
        raise not_implemented_error(
            "JointState.stack",
            "deprecated torch-kernel stack is not mapped in stage 1; use stack_joint_states",
        )

    def cat(self, other_js: "JointState", dim: int) -> "JointState":
        raise not_implemented_error(
            "JointState.cat",
            "deprecated torch-kernel cat is not mapped in stage 1; use cat_joint_states",
        )

    def repeat(self, repeat_input: List[int]) -> "JointState":
        raise not_implemented_error(
            "JointState.repeat",
            "deprecated torch-kernel repeat is not mapped in stage 1; use repeat_joint_state",
        )

    def repeat_seeds(self, num_seeds: int) -> "JointState":
        raise not_implemented_error(
            "JointState.repeat_seeds",
            "deprecated torch-kernel repeat_seeds is not mapped in stage 1; use repeat_joint_state_seeds",
        )

    def apply_kernel(self, kernel_mat: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.apply_kernel",
            "deprecated apply_kernel_to_joint_state is not mapped in stage 1",
        )

    def scale(self, dt: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.scale",
            "deprecated torch-kernel scale is not mapped in stage 1; use scale_joint_state",
        )

    def scale_by_dt(self, dt: Any, new_dt: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.scale_by_dt",
            "deprecated torch-kernel scale_by_dt is not mapped in stage 1; use scale_joint_state_by_dt",
        )

    def scale_time(self, new_dt: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.scale_time",
            "deprecated torch-kernel scale_time is not mapped in stage 1; use scale_joint_state_time",
        )

    def calculate_fd_from_position(self, dt: Optional[Any] = None) -> "JointState":
        raise not_implemented_error(
            "JointState.calculate_fd_from_position",
            "finite-difference calculation is not mapped in stage 1",
        )

    def reorder(self, joint_names: List[str]) -> "JointState":
        new_state = self.clone()
        new_state.reindex(joint_names)
        return new_state

    def reindex(self, joint_names: List[str]) -> None:
        if self.joint_names is None:
            raise value_error("JointState.reindex", "joint names are not specified in JointState")
        if not isinstance(joint_names, (list, tuple)):
            raise value_error(
                "JointState.reindex", f"expected a list of joint names, got {joint_names!r}"
            )
        if not joint_names:
            raise value_error("JointState.reindex", "ordered joint names must not be empty")
        seen: set[str] = set()
        new_indices: List[int] = []
        for name in joint_names:
            if not isinstance(name, str) or not name:
                raise value_error(
                    "JointState.reindex", f"joint names must be non-empty strings, got {name!r}"
                )
            if name in seen:
                raise value_error("JointState.reindex", f"duplicate joint name '{name}'")
            seen.add(name)
            if name not in self.joint_names:
                raise value_error(
                    "JointState.reindex",
                    f"unknown joint name '{name}'; available: {self.joint_names}",
                )
            new_indices.append(self.joint_names.index(name))
        index_array = np.asarray(new_indices, dtype=np.int64)
        new_names = [self.joint_names[i] for i in new_indices]
        new_position = _np_array(self.position, "JointState.position")[..., index_array]
        new_velocity = (
            _np_array(self.velocity, "JointState.velocity")[..., index_array]
            if self.velocity is not None
            else None
        )
        new_acceleration = (
            _np_array(self.acceleration, "JointState.acceleration")[..., index_array]
            if self.acceleration is not None
            else None
        )
        new_jerk = (
            _np_array(self.jerk, "JointState.jerk")[..., index_array]
            if self.jerk is not None
            else None
        )
        new_knot = (
            _np_array(self.knot, "JointState.knot")[..., index_array]
            if self.knot is not None
            else None
        )
        self.joint_names = new_names
        self.position = np.ascontiguousarray(new_position, dtype=np.float32)
        self.velocity = (
            np.ascontiguousarray(new_velocity, dtype=np.float32)
            if new_velocity is not None
            else None
        )
        self.acceleration = (
            np.ascontiguousarray(new_acceleration, dtype=np.float32)
            if new_acceleration is not None
            else None
        )
        self.jerk = (
            np.ascontiguousarray(new_jerk, dtype=np.float32) if new_jerk is not None else None
        )
        self.knot = (
            np.ascontiguousarray(new_knot, dtype=np.float32) if new_knot is not None else None
        )

    def get_augmented_joint_state(
        self, joint_names: List[str], lock_joints: Optional["JointState"] = None
    ) -> "JointState":
        raise not_implemented_error(
            "JointState.get_augmented_joint_state",
            "deprecated augment_joint_state is not mapped in stage 1",
        )

    def append_joints(self, joint_state: "JointState") -> "JointState":
        raise not_implemented_error(
            "JointState.append_joints",
            "deprecated append_joints_to_state is not mapped in stage 1",
        )

    def gather_by_seed_index(self, idx: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.gather_by_seed_index",
            "deprecated gather_joint_state_by_seed is not mapped in stage 1",
        )

    def copy_only_index(self, in_joint_state: "JointState", idx: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.copy_only_index",
            "deprecated copy_joint_state_only_index is not mapped in stage 1",
        )

    def copy_at_index(self, in_joint_state: "JointState", idx: Any) -> "JointState":
        raise not_implemented_error(
            "JointState.copy_at_index",
            "deprecated copy_joint_state_at_index is not mapped in stage 1",
        )

    def copy_at_batch_seed_indices(
        self, in_joint_state: "JointState", batch_idx: Any, seed_idx: Any
    ) -> "JointState":
        raise not_implemented_error(
            "JointState.copy_at_batch_seed_indices",
            "deprecated copy_joint_state_at_batch_seed_indices is not mapped in stage 1",
        )

    def get_trajectory_at_horizon_index(self, horizon_index: int) -> "JointState":
        raise not_implemented_error(
            "JointState.get_trajectory_at_horizon_index",
            "deprecated get_joint_state_at_horizon_index is not mapped in stage 1",
        )

    def trim_trajectory(self, start_idx: int, end_idx: Optional[int] = None) -> "JointState":
        raise not_implemented_error(
            "JointState.trim_trajectory",
            "deprecated trim_joint_state_trajectory is not mapped in stage 1",
        )

    def index_dof(self, idx: int) -> "JointState":
        raise not_implemented_error(
            "JointState.index_dof",
            "deprecated index_joint_state_dof is not mapped in stage 1",
        )

    def to_numpy(self) -> "JointState":
        target_cfg = _device_cfg_with_backend(self.device_cfg, "numpy")
        return JointState(
            position=as_numpy(self.position, name="JointState.position"),
            velocity=(
                None
                if self.velocity is None
                else as_numpy(self.velocity, name="JointState.velocity")
            ),
            acceleration=(
                None
                if self.acceleration is None
                else as_numpy(self.acceleration, name="JointState.acceleration")
            ),
            joint_names=self.joint_names,
            jerk=(
                None
                if self.jerk is None
                else as_numpy(self.jerk, name="JointState.jerk")
            ),
            device_cfg=target_cfg,
            dt=(
                None if self.dt is None else as_numpy(self.dt, name="JointState.dt")
            ),
            aux_data=dict(self.aux_data),
            knot=(
                None
                if self.knot is None
                else as_numpy(self.knot, name="JointState.knot")
            ),
            knot_dt=(
                None
                if self.knot_dt is None
                else as_numpy(self.knot_dt, name="JointState.knot_dt")
            ),
            control_space=self.control_space,
        )

    def to_torch(self) -> "JointState":
        target_cfg = _device_cfg_with_backend(self.device_cfg, "torch")
        device = target_cfg.device
        return JointState(
            position=as_torch(self.position, device=device, name="JointState.position"),
            velocity=(
                None
                if self.velocity is None
                else as_torch(self.velocity, device=device, name="JointState.velocity")
            ),
            acceleration=(
                None
                if self.acceleration is None
                else as_torch(
                    self.acceleration, device=device, name="JointState.acceleration"
                )
            ),
            joint_names=self.joint_names,
            jerk=(
                None
                if self.jerk is None
                else as_torch(self.jerk, device=device, name="JointState.jerk")
            ),
            device_cfg=target_cfg,
            dt=(
                None
                if self.dt is None
                else as_torch(self.dt, device=device, name="JointState.dt")
            ),
            aux_data=dict(self.aux_data),
            knot=(
                None
                if self.knot is None
                else as_torch(self.knot, device=device, name="JointState.knot")
            ),
            knot_dt=(
                None
                if self.knot_dt is None
                else as_torch(self.knot_dt, device=device, name="JointState.knot_dt")
            ),
            control_space=self.control_space,
        )


# ---------------------------------------------------------------------------
# Criteria, observation, spline and content types (T8)
# ---------------------------------------------------------------------------

_PROJECTOR_ATOL = 1.0e-5
_AXIS_DIRECTIONS: Dict[str, Tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}


def _torch_array_to_numpy(value: Any, name: str) -> np.ndarray:
    """Read a loaded torch tensor as a numpy array after stage-1 policy checks."""
    if bool(getattr(value, "requires_grad", False)):
        raise not_implemented_error(
            name,
            "torch tensors with requires_grad=True are not supported; autograd is not "
            "implemented and gradients are never silently detached",
        )
    device = getattr(value, "device", None)
    if device is not None:
        label = device if isinstance(device, str) else getattr(device, "type", device)
        kind = str(label).strip().lower().partition(":")[0]
        if kind != "cpu":
            raise runtime_error(
                name,
                f"torch tensor is on device '{label}', but stage 1 only supports CPU torch "
                "tensors; refusing any implicit transfer or CPU fallback",
            )
    detached = _detach_array(value)
    numpy_method = getattr(detached, "numpy", None)
    if callable(numpy_method):
        try:
            array = np.asarray(numpy_method())
        except (TypeError, RuntimeError) as exc:
            raise value_error(name, f"could not read torch tensor data: {exc}") from exc
    else:
        array = np.asarray(detached)
    dtype = getattr(value, "dtype", None)
    dtype_name = getattr(dtype, "name", None)
    if array.dtype.kind == "f" and isinstance(dtype_name, str):
        normalize_dtype(dtype_name, context=name)
    return array


def _cfg_array(
    values: Any, name: str, cfg: DeviceCfg, *, int32: bool = False
) -> Any:
    """Store a validated numpy value on the configured stage-1 backend."""
    if cfg.tensor_backend == "numpy":
        if int32:
            return np.asarray(values, dtype=np.int32)
        return np.array(values, dtype=np.float32, order="C", copy=True)
    if int32:
        torch = require_torch(name)
        from_numpy = getattr(torch, "from_numpy", None)
        array = np.ascontiguousarray(values, dtype=np.int32)
        if callable(from_numpy):
            try:
                return from_numpy(array)
            except (TypeError, RuntimeError) as exc:
                raise value_error(name, f"could not build torch tensor: {exc}") from exc
        as_tensor = getattr(torch, "as_tensor", None)
        if callable(as_tensor):
            return as_tensor(array)
        raise value_error(name, "loaded torch module does not expose from_numpy")
    return as_torch(
        np.array(values, dtype=np.float32, order="C", copy=True),
        device=cfg.device,
        dtype=cfg.dtype,
        name=name,
    )


def _as_float_array(value: Any, shape: Tuple[int, ...], name: str) -> np.ndarray:
    array = as_numpy(value, name=name)
    if array.shape != shape:
        raise value_error(name, f"{name} must have shape {shape}, got {array.shape}")
    return np.array(array, dtype=np.float32, order="C", copy=True)


def _as_projector_array(value: Any, name: str) -> np.ndarray:
    array = _as_float_array(value, (3, 3), name)
    if not np.allclose(array, array.T, atol=_PROJECTOR_ATOL, rtol=0.0):
        raise value_error(name, f"{name} must be symmetric")
    if not np.allclose(array @ array, array, atol=_PROJECTOR_ATOL, rtol=0.0):
        raise value_error(name, f"{name} must be idempotent")
    return array


def _as_axis_scale_array(value: Any, name: str) -> np.ndarray:
    array = _as_float_array(value, (3,), name)
    if not bool(np.all(array > 0.0)):
        raise value_error(name, f"{name} must contain strictly positive values")
    return array


def _as_tolerance_array(value: Any, name: str) -> np.ndarray:
    array = _as_float_array(value, (2,), name)
    if not bool(np.all(array >= 0.0)):
        raise value_error(name, f"{name} must contain nonnegative values")
    return array


def _as_flag_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        array = np.asarray(1.0 if bool(value) else 0.0, dtype=np.float32)
    else:
        raw = (
            _torch_array_to_numpy(value, name)
            if _is_torch_array(value)
            else np.asarray(value)
        )
        if raw.dtype.kind == "b":
            raw = raw.astype(np.float32)
        array = as_numpy(raw, name=name)
    if array.size != 1:
        raise value_error(name, f"{name} must be a boolean or a zero/one scalar")
    array = np.asarray(array, dtype=np.float32).reshape(())
    if not bool((array == 0.0) | (array == 1.0)):
        raise value_error(name, f"{name} must be a boolean or a zero/one scalar")
    return array


def _as_nonnegative_scalar_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        array = np.asarray(1.0 if bool(value) else 0.0, dtype=np.float32)
    else:
        if _is_torch_array(value):
            raw = _torch_array_to_numpy(value, name)
        else:
            try:
                raw = np.asarray(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise value_error(
                    name, f"could not convert {name} to a scalar: {exc}"
                ) from exc
        if raw.dtype.kind not in ("i", "u", "f", "b"):
            raise value_error(
                name, f"{name} must be a real numeric scalar, got dtype {raw.dtype}"
            )
        array = as_numpy(raw, name=name)
    if array.size != 1:
        raise value_error(name, f"{name} must be a scalar, got shape {array.shape}")
    array = np.asarray(array, dtype=np.float32).reshape(())
    if not bool(np.isfinite(array)):
        raise value_error(name, f"{name} must be finite")
    if float(array) < 0.0:
        raise value_error(name, f"{name} must be nonnegative")
    return array


def _tensor_scalar_item(value: Any, name: str) -> Any:
    if _is_torch_array(value):
        raw = _torch_array_to_numpy(value, name)
        if raw.size != 1:
            raise value_error(name, f"{name} must be a scalar, got shape {raw.shape}")
        return raw.reshape(()).item()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise value_error(name, f"{name} must be a scalar, got shape {value.shape}")
        return value.reshape(()).item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_error_frame_value(value: Any, name: str = "error_frame") -> "PoseErrorFrame":
    if _is_torch_array(value) or isinstance(value, np.ndarray):
        value = _tensor_scalar_item(value, name)
    if isinstance(value, PoseErrorFrame):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        try:
            return PoseErrorFrame(int(value))
        except ValueError as exc:
            raise value_error(
                name, f"error_frame must be WORLD or GOAL, got {value}"
            ) from exc
    raise value_error(name, f"error_frame must be a PoseErrorFrame or int, got {value}")


def _legacy_bool_to_error_frame(value: Any) -> "PoseErrorFrame":
    if _is_torch_array(value) or isinstance(value, np.ndarray):
        raw = (
            _torch_array_to_numpy(value, "project_distance_to_goal")
            if _is_torch_array(value)
            else value
        )
        if raw.size != 1:
            raise value_error(
                "project_distance_to_goal",
                "project_distance_to_goal must be a bool or a scalar tensor, "
                f"got shape {raw.shape}",
            )
        value = raw.reshape(()).item()
    if isinstance(value, (bool, np.bool_)):
        return PoseErrorFrame.GOAL if bool(value) else PoseErrorFrame.WORLD
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if numeric in (0.0, 1.0):
            return PoseErrorFrame.GOAL if int(numeric) == 1 else PoseErrorFrame.WORLD
    raise value_error(
        "project_distance_to_goal",
        f"project_distance_to_goal must be boolean, got {value}",
    )


def _direction_to_projector_array(direction: Any, name: str) -> np.ndarray:
    if isinstance(direction, str):
        if direction not in _AXIS_DIRECTIONS:
            raise value_error(
                name,
                f"Invalid {name}: {direction}, must be one of {tuple(_AXIS_DIRECTIONS)}",
            )
        direction = _AXIS_DIRECTIONS[direction]
    direction_tensor = _as_float_array(direction, (3,), name)
    norm = float(np.sqrt(np.sum(direction_tensor * direction_tensor)))
    if not norm > 1.0e-8:
        raise value_error(name, f"{name} must be nonzero")
    unit = (direction_tensor / np.float32(norm)).astype(np.float32)
    identity = np.eye(3, dtype=np.float32)
    return (identity - np.outer(unit, unit)).astype(np.float32)


def _axis_factor_to_projector_and_scale(
    factor: Any, name: str
) -> Tuple[np.ndarray, np.ndarray]:
    factor_tensor = _as_float_array(factor, (3,), name)
    if not bool(np.all(factor_tensor >= 0.0)):
        raise value_error(name, f"{name} must contain nonnegative values")
    enabled = factor_tensor != 0.0
    projector = np.diag(enabled.astype(np.float32))
    scale = np.where(
        enabled, np.abs(factor_tensor), np.float32(1.0)
    ).astype(np.float32)
    return projector, scale


def _legacy_factor_to_projectors_and_scales(
    factor: Any, name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    factor_tensor = _as_float_array(factor, (6,), name)
    if not bool(np.all(factor_tensor >= 0.0)):
        raise value_error(name, f"{name} must contain nonnegative values")
    position_projector, position_scale = _axis_factor_to_projector_and_scale(
        factor_tensor[:3], name
    )
    rotation_projector, rotation_scale = _axis_factor_to_projector_and_scale(
        factor_tensor[3:], name
    )
    return position_projector, rotation_projector, position_scale, rotation_scale


def _scaled_factor_array(factor: Any, scale: Any, name: str) -> np.ndarray:
    if isinstance(scale, (bool, np.bool_)) or not isinstance(
        scale, (int, float, np.integer, np.floating)
    ):
        raise value_error(name, f"{name} must be finite and nonnegative, got {scale}")
    if not math.isfinite(float(scale)) or float(scale) < 0.0:
        raise value_error(name, f"{name} must be finite and nonnegative, got {scale}")
    factor_tensor = _as_float_array(factor, (3,), name)
    return (factor_tensor * np.float32(scale)).astype(np.float32)


def _criteria_store(
    value: Any,
    name: str,
    default: np.ndarray,
    validator: Any,
    cfg: DeviceCfg,
) -> Any:
    array = default if value is None else validator(value, name)
    return _cfg_array(array, name, cfg)


class PoseErrorFrame(IntEnum):
    """Coordinate frame in which pose errors and their projectors are expressed."""

    WORLD = 0
    GOAL = 1


@dataclass
class ToolPoseCriteria:
    """Projectors, scales, and tolerances for one tool-pose residual."""

    terminal_position_projector: Optional[Any] = None
    terminal_rotation_projector: Optional[Any] = None
    path_position_projector: Optional[Any] = None
    path_rotation_projector: Optional[Any] = None

    terminal_position_axis_scale: Optional[Any] = None
    terminal_rotation_axis_scale: Optional[Any] = None
    path_position_axis_scale: Optional[Any] = None
    path_rotation_axis_scale: Optional[Any] = None

    terminal_tolerance: Optional[Any] = None
    path_tolerance: Optional[Any] = None
    enforce_path_tolerance: Any = field(default=False, kw_only=True)
    enforce_terminal_tolerance: Any = field(default=False, kw_only=True)
    error_frame: Optional[Any] = None

    device_cfg: DeviceCfg = DeviceCfg()

    terminal_pose_axes_weight_factor: InitVar[Optional[Any]] = None
    non_terminal_pose_axes_weight_factor: InitVar[Optional[Any]] = None
    terminal_pose_convergence_tolerance: InitVar[Optional[Any]] = None
    non_terminal_pose_convergence_tolerance: InitVar[Optional[Any]] = None
    project_distance_to_goal: InitVar[Optional[Any]] = None

    _TENSOR_FIELD_NAMES: ClassVar[Tuple[str, ...]] = (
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
    )

    def __post_init__(
        self,
        terminal_pose_axes_weight_factor: Optional[Any],
        non_terminal_pose_axes_weight_factor: Optional[Any],
        terminal_pose_convergence_tolerance: Optional[Any],
        non_terminal_pose_convergence_tolerance: Optional[Any],
        project_distance_to_goal: Optional[Any],
    ) -> None:
        cfg = _require_device_cfg(self.device_cfg, "ToolPoseCriteria.device_cfg")

        terminal_fields = (
            self.terminal_position_projector,
            self.terminal_rotation_projector,
            self.terminal_position_axis_scale,
            self.terminal_rotation_axis_scale,
        )
        if terminal_pose_axes_weight_factor is not None:
            if any(value is not None for value in terminal_fields):
                raise value_error(
                    "ToolPoseCriteria",
                    "terminal_pose_axes_weight_factor cannot be combined with canonical "
                    "terminal projector or axis-scale fields",
                )
            (
                self.terminal_position_projector,
                self.terminal_rotation_projector,
                self.terminal_position_axis_scale,
                self.terminal_rotation_axis_scale,
            ) = _legacy_factor_to_projectors_and_scales(
                terminal_pose_axes_weight_factor, "terminal_pose_axes_weight_factor"
            )

        path_fields = (
            self.path_position_projector,
            self.path_rotation_projector,
            self.path_position_axis_scale,
            self.path_rotation_axis_scale,
        )
        if non_terminal_pose_axes_weight_factor is not None:
            if any(value is not None for value in path_fields):
                raise value_error(
                    "ToolPoseCriteria",
                    "non_terminal_pose_axes_weight_factor cannot be combined with canonical "
                    "path projector or axis-scale fields",
                )
            (
                self.path_position_projector,
                self.path_rotation_projector,
                self.path_position_axis_scale,
                self.path_rotation_axis_scale,
            ) = _legacy_factor_to_projectors_and_scales(
                non_terminal_pose_axes_weight_factor,
                "non_terminal_pose_axes_weight_factor",
            )

        if terminal_pose_convergence_tolerance is not None:
            if self.terminal_tolerance is not None:
                raise value_error(
                    "ToolPoseCriteria",
                    "terminal_pose_convergence_tolerance cannot be combined with "
                    "terminal_tolerance",
                )
            self.terminal_tolerance = terminal_pose_convergence_tolerance
        if non_terminal_pose_convergence_tolerance is not None:
            if self.path_tolerance is not None:
                raise value_error(
                    "ToolPoseCriteria",
                    "non_terminal_pose_convergence_tolerance cannot be combined with "
                    "path_tolerance",
                )
            self.path_tolerance = non_terminal_pose_convergence_tolerance
        if project_distance_to_goal is not None:
            if self.error_frame is not None:
                raise value_error(
                    "ToolPoseCriteria",
                    "project_distance_to_goal cannot be combined with error_frame",
                )
            self.error_frame = _legacy_bool_to_error_frame(project_distance_to_goal)

        self.terminal_position_projector = _criteria_store(
            self.terminal_position_projector,
            "terminal_position_projector",
            np.eye(3, dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.terminal_rotation_projector = _criteria_store(
            self.terminal_rotation_projector,
            "terminal_rotation_projector",
            np.eye(3, dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.path_position_projector = _criteria_store(
            self.path_position_projector,
            "path_position_projector",
            np.zeros((3, 3), dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.path_rotation_projector = _criteria_store(
            self.path_rotation_projector,
            "path_rotation_projector",
            np.zeros((3, 3), dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.terminal_position_axis_scale = _criteria_store(
            self.terminal_position_axis_scale,
            "terminal_position_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.terminal_rotation_axis_scale = _criteria_store(
            self.terminal_rotation_axis_scale,
            "terminal_rotation_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.path_position_axis_scale = _criteria_store(
            self.path_position_axis_scale,
            "path_position_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.path_rotation_axis_scale = _criteria_store(
            self.path_rotation_axis_scale,
            "path_rotation_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.terminal_tolerance = _criteria_store(
            self.terminal_tolerance,
            "terminal_tolerance",
            np.zeros(2, dtype=np.float32),
            _as_tolerance_array,
            cfg,
        )
        self.path_tolerance = _criteria_store(
            self.path_tolerance,
            "path_tolerance",
            np.zeros(2, dtype=np.float32),
            _as_tolerance_array,
            cfg,
        )
        self.enforce_path_tolerance = _cfg_array(
            _as_flag_array(self.enforce_path_tolerance, "enforce_path_tolerance"),
            "enforce_path_tolerance",
            cfg,
        )
        self.enforce_terminal_tolerance = _cfg_array(
            _as_flag_array(self.enforce_terminal_tolerance, "enforce_terminal_tolerance"),
            "enforce_terminal_tolerance",
            cfg,
        )
        frame = _as_error_frame_value(
            PoseErrorFrame.WORLD if self.error_frame is None else self.error_frame,
            "error_frame",
        )
        self.error_frame = _cfg_array(
            np.asarray(int(frame), dtype=np.int32), "error_frame", cfg, int32=True
        )

    @classmethod
    def tensor_field_names(cls) -> Tuple[str, ...]:
        """Return canonical tensor fields in their stable copy order."""
        return cls._TENSOR_FIELD_NAMES

    def clone(self) -> "ToolPoseCriteria":
        """Return an independent criteria value with the same canonical tensors."""
        values = {
            name: _clone_array(getattr(self, name)) for name in self.tensor_field_names()
        }
        return ToolPoseCriteria(device_cfg=self.device_cfg, **values)

    def to(self, device_cfg: DeviceCfg) -> "ToolPoseCriteria":
        """Return criteria on ``device_cfg``, preserving this object when already aligned."""
        cfg = _require_device_cfg(device_cfg, "ToolPoseCriteria.to")
        if self.device_cfg == cfg:
            return self
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolPoseCriteria(device_cfg=cfg, **values)

    def to_numpy(self) -> "ToolPoseCriteria":
        """Return criteria with every canonical tensor stored as numpy."""
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolPoseCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "numpy"),
            **values,
        )

    def to_torch(self) -> "ToolPoseCriteria":
        """Return criteria with every canonical tensor stored as torch."""
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolPoseCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "torch"),
            **values,
        )

    def copy_(self, other: "ToolPoseCriteria") -> "ToolPoseCriteria":
        """Copy canonical values without changing any tensor address."""
        if not isinstance(other, ToolPoseCriteria):
            raise value_error("ToolPoseCriteria.copy_", "other must be a ToolPoseCriteria")
        if self.device_cfg != other.device_cfg:
            raise value_error(
                "ToolPoseCriteria.copy_",
                f"device_cfg mismatch: {self.device_cfg} != {other.device_cfg}",
            )
        for name in self.tensor_field_names():
            _copy_into(
                getattr(self, name),
                getattr(other, name),
                f"ToolPoseCriteria.{name}",
            )
        return self

    def copy_path_constraint_(self, other: "ToolPoseCriteria") -> "ToolPoseCriteria":
        """Copy ``other`` path fields into both fixed-address evaluation slots."""
        if not isinstance(other, ToolPoseCriteria):
            raise value_error(
                "ToolPoseCriteria.copy_path_constraint_",
                "other must be a ToolPoseCriteria",
            )
        if self.device_cfg != other.device_cfg:
            raise value_error(
                "ToolPoseCriteria.copy_path_constraint_",
                f"device_cfg mismatch: {self.device_cfg} != {other.device_cfg}",
            )
        for terminal_name, path_name in (
            ("terminal_position_projector", "path_position_projector"),
            ("terminal_rotation_projector", "path_rotation_projector"),
            ("terminal_position_axis_scale", "path_position_axis_scale"),
            ("terminal_rotation_axis_scale", "path_rotation_axis_scale"),
            ("terminal_tolerance", "path_tolerance"),
            ("enforce_terminal_tolerance", "enforce_path_tolerance"),
        ):
            source = getattr(other, path_name)
            _copy_into(
                getattr(self, terminal_name),
                source,
                f"ToolPoseCriteria.{terminal_name}",
            )
            _copy_into(getattr(self, path_name), source, f"ToolPoseCriteria.{path_name}")
        _copy_into(
            self.error_frame, other.error_frame, "ToolPoseCriteria.error_frame"
        )
        return self

    def as_path_constraint(self) -> "ToolPoseCriteria":
        """Copy path criteria into terminal fields for horizon-one evaluation."""
        return ToolPoseCriteria(
            terminal_position_projector=self.path_position_projector,
            terminal_rotation_projector=self.path_rotation_projector,
            path_position_projector=self.path_position_projector,
            path_rotation_projector=self.path_rotation_projector,
            terminal_position_axis_scale=self.path_position_axis_scale,
            terminal_rotation_axis_scale=self.path_rotation_axis_scale,
            path_position_axis_scale=self.path_position_axis_scale,
            path_rotation_axis_scale=self.path_rotation_axis_scale,
            terminal_tolerance=self.path_tolerance,
            path_tolerance=self.path_tolerance,
            enforce_path_tolerance=self.enforce_path_tolerance,
            enforce_terminal_tolerance=self.enforce_path_tolerance,
            error_frame=self.error_frame,
            device_cfg=self.device_cfg,
        )

    @staticmethod
    def track_position(
        xyz: Any = (1.0, 1.0, 1.0),
        *,
        error_frame: Any = PoseErrorFrame.WORLD,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolPoseCriteria":
        """Track position at every state while leaving orientation unconstrained."""
        position_projector, position_scale = _axis_factor_to_projector_and_scale(
            xyz, "xyz"
        )
        zero = np.zeros((3, 3), dtype=np.float32)
        return ToolPoseCriteria(
            terminal_position_projector=position_projector,
            terminal_rotation_projector=zero,
            path_position_projector=position_projector,
            path_rotation_projector=zero,
            terminal_position_axis_scale=position_scale,
            path_position_axis_scale=position_scale,
            error_frame=error_frame,
            device_cfg=device_cfg,
        )

    @staticmethod
    def track_orientation(
        rpy: Any = (0.001, 0.001, 0.001),
        non_terminal_scale: float = 1.0,
        *,
        error_frame: Any = PoseErrorFrame.WORLD,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolPoseCriteria":
        """Track orientation at every state while leaving position unconstrained."""
        terminal_projector, terminal_scale = _axis_factor_to_projector_and_scale(
            rpy, "rpy"
        )
        path_projector, path_scale = _axis_factor_to_projector_and_scale(
            _scaled_factor_array(rpy, non_terminal_scale, "non_terminal_scale"),
            "rpy",
        )
        zero = np.zeros((3, 3), dtype=np.float32)
        return ToolPoseCriteria(
            terminal_position_projector=zero,
            terminal_rotation_projector=terminal_projector,
            path_position_projector=zero,
            path_rotation_projector=path_projector,
            terminal_rotation_axis_scale=terminal_scale,
            path_rotation_axis_scale=path_scale,
            error_frame=error_frame,
            device_cfg=device_cfg,
        )

    @staticmethod
    def track_pose(
        xyz: Any = (1.0, 1.0, 1.0),
        rpy: Any = (1.0, 1.0, 1.0),
        non_terminal_scale: float = 0.1,
        *,
        error_frame: Any = PoseErrorFrame.WORLD,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolPoseCriteria":
        """Track position and orientation with independently scaled residual axes."""
        terminal_position_projector, terminal_position_scale = (
            _axis_factor_to_projector_and_scale(xyz, "xyz")
        )
        terminal_rotation_projector, terminal_rotation_scale = (
            _axis_factor_to_projector_and_scale(rpy, "rpy")
        )
        path_position_projector, path_position_scale = (
            _axis_factor_to_projector_and_scale(
                _scaled_factor_array(xyz, non_terminal_scale, "non_terminal_scale"),
                "xyz",
            )
        )
        path_rotation_projector, path_rotation_scale = (
            _axis_factor_to_projector_and_scale(
                _scaled_factor_array(rpy, non_terminal_scale, "non_terminal_scale"),
                "rpy",
            )
        )
        return ToolPoseCriteria(
            terminal_position_projector=terminal_position_projector,
            terminal_rotation_projector=terminal_rotation_projector,
            path_position_projector=path_position_projector,
            path_rotation_projector=path_rotation_projector,
            terminal_position_axis_scale=terminal_position_scale,
            terminal_rotation_axis_scale=terminal_rotation_scale,
            path_position_axis_scale=path_position_scale,
            path_rotation_axis_scale=path_rotation_scale,
            error_frame=error_frame,
            device_cfg=device_cfg,
        )

    @staticmethod
    def track_position_and_orientation(
        xyz: Any = (1.0, 1.0, 1.0),
        rpy: Any = (1.0, 1.0, 1.0),
        non_terminal_scale: float = 0.1,
        *,
        error_frame: Any = PoseErrorFrame.WORLD,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolPoseCriteria":
        """Compatibility alias for :meth:`track_pose`."""
        return ToolPoseCriteria.track_pose(
            xyz=xyz,
            rpy=rpy,
            non_terminal_scale=non_terminal_scale,
            error_frame=error_frame,
            device_cfg=device_cfg,
        )

    @staticmethod
    def linear_motion(
        axis: Optional[Any] = None,
        non_terminal_scale: float = 1.0,
        project_distance_to_goal: Optional[Any] = None,
        *,
        direction: Optional[Any] = None,
        rotation_axis: Optional[Any] = None,
        error_frame: Optional[Any] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolPoseCriteria":
        """Constrain path position to a line with optional free axial rotation."""
        if axis is not None and direction is not None:
            raise value_error(
                "ToolPoseCriteria.linear_motion",
                "axis and direction cannot both be provided",
            )
        uses_axis_compatibility = direction is None and (
            axis is None or isinstance(axis, str)
        )
        if direction is None:
            if axis is None:
                direction = (0.0, 0.0, 1.0)
            elif isinstance(axis, str):
                if axis not in _AXIS_DIRECTIONS:
                    raise value_error(
                        "ToolPoseCriteria.linear_motion",
                        f"Invalid axis: {axis}, must be 'x', 'y', or 'z'",
                    )
                direction = _AXIS_DIRECTIONS[axis]
            else:
                direction = axis
        if project_distance_to_goal is not None and error_frame is not None:
            raise value_error(
                "ToolPoseCriteria.linear_motion",
                "project_distance_to_goal and error_frame cannot both be provided",
            )
        if project_distance_to_goal is not None:
            selected_error_frame: Any = _legacy_bool_to_error_frame(
                project_distance_to_goal
            )
        elif error_frame is not None:
            selected_error_frame = error_frame
        elif uses_axis_compatibility:
            selected_error_frame = PoseErrorFrame.GOAL
        else:
            selected_error_frame = PoseErrorFrame.WORLD
        identity = np.eye(3, dtype=np.float32)
        path_position_projector = _direction_to_projector_array(direction, "direction")
        path_rotation_projector = (
            identity
            if rotation_axis is None
            else _direction_to_projector_array(rotation_axis, "rotation_axis")
        )
        if isinstance(non_terminal_scale, (bool, np.bool_)) or not isinstance(
            non_terminal_scale, (int, float, np.integer, np.floating)
        ):
            raise value_error(
                "ToolPoseCriteria.linear_motion",
                "non_terminal_scale must be finite and nonnegative, "
                f"got {non_terminal_scale}",
            )
        if not math.isfinite(float(non_terminal_scale)) or float(non_terminal_scale) < 0.0:
            raise value_error(
                "ToolPoseCriteria.linear_motion",
                "non_terminal_scale must be finite and nonnegative, "
                f"got {non_terminal_scale}",
            )
        if float(non_terminal_scale) == 0.0:
            path_position_projector = np.zeros_like(identity)
            path_rotation_projector = np.zeros_like(identity)
            path_scale = np.ones(3, dtype=np.float32)
        else:
            path_scale = np.full((3,), non_terminal_scale, dtype=np.float32)
        return ToolPoseCriteria(
            terminal_position_projector=identity,
            terminal_rotation_projector=identity,
            path_position_projector=path_position_projector,
            path_rotation_projector=path_rotation_projector,
            path_position_axis_scale=path_scale,
            path_rotation_axis_scale=path_scale,
            error_frame=selected_error_frame,
            device_cfg=device_cfg,
        )

    @staticmethod
    def disabled(*, device_cfg: DeviceCfg = DeviceCfg()) -> "ToolPoseCriteria":
        """Disable terminal and path pose residuals while retaining valid scales."""
        zero = np.zeros((3, 3), dtype=np.float32)
        return ToolPoseCriteria(
            terminal_position_projector=zero,
            terminal_rotation_projector=zero,
            path_position_projector=zero,
            path_rotation_projector=zero,
            device_cfg=device_cfg,
        )


@dataclass
class ToolRelativeTransformTarget:
    """Target transforms from one moving reference tool frame to each tool."""

    reference_tool_frame: str
    tool_frames: List[str]
    position: Any
    quaternion: Any

    def __post_init__(self) -> None:
        if not isinstance(self.reference_tool_frame, str) or not self.reference_tool_frame:
            raise value_error(
                "ToolRelativeTransformTarget.reference_tool_frame",
                f"expected a non-empty string, got {self.reference_tool_frame!r}",
            )
        tool_frames = _validate_tool_frames(
            self.tool_frames, "ToolRelativeTransformTarget.tool_frames"
        )
        position = as_numpy(
            self.position, name="ToolRelativeTransformTarget.position"
        )
        quaternion = as_numpy(
            self.quaternion, name="ToolRelativeTransformTarget.quaternion"
        )
        if position.ndim != 3:
            raise value_error(
                "ToolRelativeTransformTarget.position",
                "ToolRelativeTransformTarget position must be 3D "
                "[num_target_groups, num_tool_frames, 3], "
                f"got {position.shape}",
            )
        if quaternion.ndim != 3:
            raise value_error(
                "ToolRelativeTransformTarget.quaternion",
                "ToolRelativeTransformTarget quaternion must be 3D "
                "[num_target_groups, num_tool_frames, 4], "
                f"got {quaternion.shape}",
            )
        if position.shape[-1] != 3:
            raise value_error(
                "ToolRelativeTransformTarget.position",
                "ToolRelativeTransformTarget position last dimension must be 3, "
                f"got {position.shape[-1]}",
            )
        if quaternion.shape[-1] != 4:
            raise value_error(
                "ToolRelativeTransformTarget.quaternion",
                "ToolRelativeTransformTarget quaternion last dimension must be 4, "
                f"got {quaternion.shape[-1]}",
            )
        if position.shape[:2] != quaternion.shape[:2]:
            raise value_error(
                "ToolRelativeTransformTarget",
                "ToolRelativeTransformTarget position and quaternion leading dimensions "
                f"must match, got {position.shape[:2]} and {quaternion.shape[:2]}",
            )
        if position.shape[0] < 1:
            raise value_error(
                "ToolRelativeTransformTarget",
                "ToolRelativeTransformTarget requires at least one target group",
            )
        if position.shape[1] != len(tool_frames):
            raise value_error(
                "ToolRelativeTransformTarget",
                f"num_tool_frames dimension ({position.shape[1]}) does not match "
                f"len(tool_frames) ({len(tool_frames)})",
            )
        if self.reference_tool_frame not in tool_frames:
            raise value_error(
                "ToolRelativeTransformTarget",
                "ToolRelativeTransformTarget reference_tool_frame "
                f"'{self.reference_tool_frame}' is not in tool_frames {tool_frames}",
            )
        quaternion_norm = np.sqrt(np.sum(quaternion * quaternion, axis=-1)).astype(
            np.float32
        )
        eps = np.finfo(np.float32).eps
        if bool(np.any(quaternion_norm <= eps)):
            raise value_error(
                "ToolRelativeTransformTarget.quaternion",
                "ToolRelativeTransformTarget quaternion norm must be nonzero",
            )
        object.__setattr__(self, "tool_frames", tool_frames)
        object.__setattr__(
            self,
            "position",
            np.array(position, dtype=np.float32, order="C", copy=True),
        )
        object.__setattr__(
            self,
            "quaternion",
            np.array(quaternion, dtype=np.float32, order="C", copy=True),
        )

    @classmethod
    def from_tool_pose(
        cls,
        tool_pose: ToolPose,
        reference_tool_frame: str,
        horizon_index: int = 0,
    ) -> "ToolRelativeTransformTarget":
        """Create reference-relative targets from one FK horizon index."""
        if not isinstance(tool_pose, ToolPose):
            raise value_error(
                "ToolRelativeTransformTarget.from_tool_pose",
                "ToolRelativeTransformTarget.from_tool_pose requires a ToolPose input",
            )
        if isinstance(horizon_index, (bool, np.bool_)) or not isinstance(
            horizon_index, (int, np.integer)
        ):
            raise value_error(
                "ToolRelativeTransformTarget.from_tool_pose",
                "horizon_index must be an integer",
            )
        horizon_index = int(horizon_index)
        if reference_tool_frame not in tool_pose.tool_frames:
            raise value_error(
                "ToolRelativeTransformTarget.from_tool_pose",
                "reference_tool_frame "
                f"'{reference_tool_frame}' is not in tool_frames {tool_pose.tool_frames}",
            )
        position = _np_array(tool_pose.position, "ToolPose.position")
        quaternion = _np_array(tool_pose.quaternion, "ToolPose.quaternion")
        if position.shape[-1] != 3:
            raise value_error(
                "ToolPose.position",
                f"ToolPose position last dimension must be 3, got {position.shape[-1]}",
            )
        if quaternion.shape[-1] != 4:
            raise value_error(
                "ToolPose.quaternion",
                "ToolPose quaternion last dimension must be 4, "
                f"got {quaternion.shape[-1]}",
            )
        if position.shape[:3] != quaternion.shape[:3]:
            raise value_error(
                "ToolPose",
                "ToolPose position and quaternion leading dimensions must match, "
                f"got {position.shape[:3]} and {quaternion.shape[:3]}",
            )
        if position.shape[2] != len(tool_pose.tool_frames):
            raise value_error(
                "ToolPose.tool_frames",
                f"ToolPose num_links dimension ({position.shape[2]}) does not match "
                f"len(tool_frames) ({len(tool_pose.tool_frames)})",
            )
        if position.shape[0] < 1:
            raise value_error(
                "ToolPose", "ToolPose requires at least one batch element"
            )
        if position.shape[1] < 1:
            raise value_error(
                "ToolPose", "ToolPose requires at least one horizon element"
            )
        if horizon_index < 0 or horizon_index >= position.shape[1]:
            raise value_error(
                "ToolRelativeTransformTarget.from_tool_pose",
                f"horizon_index {horizon_index} is out of range for horizon {position.shape[1]}",
            )
        world_position = position[:, horizon_index]
        world_quaternion_input = quaternion[:, horizon_index]
        quaternion_norm = np.sqrt(
            np.sum(world_quaternion_input * world_quaternion_input, axis=-1)
        ).astype(np.float32)
        if bool(np.any(quaternion_norm <= np.finfo(np.float32).eps)):
            raise value_error(
                "ToolPose.quaternion", "ToolPose quaternion norm must be nonzero"
            )
        world_quaternion = _normalize_wxyz(world_quaternion_input)
        reference_index = tool_pose.tool_frames.index(reference_tool_frame)
        reference_position = world_position[:, reference_index : reference_index + 1]
        reference_quaternion = world_quaternion[:, reference_index : reference_index + 1]
        reference_rotation = _quaternion_to_matrix(reference_quaternion[:, 0])
        inverse_reference_rotation = np.transpose(reference_rotation, (0, 2, 1))
        relative_position = np.einsum(
            "bij,blj->bli",
            inverse_reference_rotation,
            world_position - reference_position,
        ).astype(np.float32)
        inverse_reference_quaternion = np.concatenate(
            (reference_quaternion[..., :1], -reference_quaternion[..., 1:]), axis=-1
        )
        relative_quaternion = _quaternion_multiply(
            np.broadcast_to(
                inverse_reference_quaternion,
                world_quaternion.shape,
            ),
            world_quaternion,
        )
        relative_quaternion = _normalize_wxyz(relative_quaternion)
        return cls(
            reference_tool_frame=reference_tool_frame,
            tool_frames=list(tool_pose.tool_frames),
            position=np.ascontiguousarray(relative_position, dtype=np.float32),
            quaternion=np.ascontiguousarray(relative_quaternion, dtype=np.float32),
        )

    @property
    def num_target_groups(self) -> int:
        return int(self.position.shape[0])

    @property
    def num_tool_frames(self) -> int:
        return int(self.position.shape[1])

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(int(dim) for dim in self.position.shape)

    @property
    def ndim(self) -> int:
        return int(self.position.ndim)

    @property
    def device(self) -> Any:
        return _array_device(self.position)

    @property
    def dtype(self) -> Any:
        return self.position.dtype

    def copy_(self, other: "ToolRelativeTransformTarget") -> None:
        if not isinstance(other, ToolRelativeTransformTarget):
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "other must be a ToolRelativeTransformTarget",
            )
        if self.reference_tool_frame != other.reference_tool_frame:
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "Cannot copy ToolRelativeTransformTarget with a different "
                f"reference_tool_frame: {self.reference_tool_frame} != "
                f"{other.reference_tool_frame}",
            )
        if self.tool_frames != other.tool_frames:
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "Cannot copy ToolRelativeTransformTarget with different tool_frames: "
                f"{self.tool_frames} != {other.tool_frames}",
            )
        if self.position.shape != other.position.shape:
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "Cannot copy ToolRelativeTransformTarget with a different shape: "
                f"{self.position.shape} != {other.position.shape}",
            )
        if _array_device(self.position) != _array_device(other.position):
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "Cannot copy ToolRelativeTransformTarget from a different device: "
                f"{_array_device(self.position)} != {_array_device(other.position)}",
            )
        if self.dtype != other.dtype:
            raise value_error(
                "ToolRelativeTransformTarget.copy_",
                "Cannot copy ToolRelativeTransformTarget with a different dtype: "
                f"{self.dtype} != {other.dtype}",
            )
        _copy_into(self.position, other.position, "ToolRelativeTransformTarget.position")
        _copy_into(
            self.quaternion, other.quaternion, "ToolRelativeTransformTarget.quaternion"
        )

    def clone(self) -> "ToolRelativeTransformTarget":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=_clone_array(self.position),
            quaternion=_clone_array(self.quaternion),
        )

    def detach(self) -> "ToolRelativeTransformTarget":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=_detach_array(self.position),
            quaternion=_detach_array(self.quaternion),
        )

    def contiguous(self) -> "ToolRelativeTransformTarget":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=_contiguous_storage(
                self.position, "ToolRelativeTransformTarget.position"
            ),
            quaternion=_contiguous_storage(
                self.quaternion, "ToolRelativeTransformTarget.quaternion"
            ),
        )

    def requires_grad_(self, requires_grad: bool = True) -> "ToolRelativeTransformTarget":
        raise not_implemented_error(
            "ToolRelativeTransformTarget.requires_grad_",
            "requires_grad is not supported in stage 1; autograd is not implemented",
        )

    def to_numpy(self) -> "ToolRelativeTransformTarget":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_numpy(
                self.position, name="ToolRelativeTransformTarget.position"
            ),
            quaternion=as_numpy(
                self.quaternion, name="ToolRelativeTransformTarget.quaternion"
            ),
        )

    def to_torch(self) -> "ToolRelativeTransformTarget":
        return _replace_fields(
            self,
            tool_frames=list(self.tool_frames),
            position=as_torch(
                self.position, name="ToolRelativeTransformTarget.position"
            ),
            quaternion=as_torch(
                self.quaternion, name="ToolRelativeTransformTarget.quaternion"
            ),
        )


def _normalize_wxyz(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float32)
    norm = np.sqrt(np.sum(q * q, axis=-1, keepdims=True)).astype(np.float32)
    if bool(np.any(norm <= np.finfo(np.float32).eps)):
        raise value_error("quaternion", "quaternion norm must be nonzero")
    normalized = (q / norm).astype(np.float32)
    return np.where(normalized[..., :1] < 0.0, -normalized, normalized).astype(
        np.float32
    )


def _contiguous_storage(value: Any, name: str) -> Any:
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value, dtype=np.float32)
    contiguous = getattr(value, "contiguous", None)
    if callable(contiguous):
        return contiguous()
    return np.ascontiguousarray(_np_array(value, name), dtype=np.float32)


@dataclass
class ToolRelativeTransformCriteria:
    """Projected residual policy for one reference-relative tool transform."""

    position_projector: Optional[Any] = None
    rotation_projector: Optional[Any] = None
    position_axis_scale: Optional[Any] = None
    rotation_axis_scale: Optional[Any] = None
    tolerance: Optional[Any] = None
    device_cfg: DeviceCfg = DeviceCfg()

    _TENSOR_FIELD_NAMES: ClassVar[Tuple[str, ...]] = (
        "position_projector",
        "rotation_projector",
        "position_axis_scale",
        "rotation_axis_scale",
        "tolerance",
    )

    def __post_init__(self) -> None:
        cfg = _require_device_cfg(
            self.device_cfg, "ToolRelativeTransformCriteria.device_cfg"
        )
        self.position_projector = _criteria_store(
            self.position_projector,
            "position_projector",
            np.eye(3, dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.rotation_projector = _criteria_store(
            self.rotation_projector,
            "rotation_projector",
            np.eye(3, dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.position_axis_scale = _criteria_store(
            self.position_axis_scale,
            "position_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.rotation_axis_scale = _criteria_store(
            self.rotation_axis_scale,
            "rotation_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.tolerance = _criteria_store(
            self.tolerance,
            "tolerance",
            np.zeros(2, dtype=np.float32),
            _as_tolerance_array,
            cfg,
        )

    @classmethod
    def tensor_field_names(cls) -> Tuple[str, ...]:
        return cls._TENSOR_FIELD_NAMES

    @property
    def enabled(self) -> bool:
        position = _np_array(self.position_projector, "ToolRelativeTransformCriteria.position_projector")
        rotation = _np_array(self.rotation_projector, "ToolRelativeTransformCriteria.rotation_projector")
        return bool(np.any(position != 0.0)) or bool(np.any(rotation != 0.0))

    def clone(self) -> "ToolRelativeTransformCriteria":
        values = {
            name: _clone_array(getattr(self, name)) for name in self.tensor_field_names()
        }
        return ToolRelativeTransformCriteria(device_cfg=self.device_cfg, **values)

    def to(self, device_cfg: DeviceCfg) -> "ToolRelativeTransformCriteria":
        cfg = _require_device_cfg(device_cfg, "ToolRelativeTransformCriteria.to")
        if self.device_cfg == cfg:
            return self
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolRelativeTransformCriteria(device_cfg=cfg, **values)

    def to_numpy(self) -> "ToolRelativeTransformCriteria":
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolRelativeTransformCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "numpy"),
            **values,
        )

    def to_torch(self) -> "ToolRelativeTransformCriteria":
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolRelativeTransformCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "torch"),
            **values,
        )

    def copy_(self, other: "ToolRelativeTransformCriteria") -> "ToolRelativeTransformCriteria":
        if not isinstance(other, ToolRelativeTransformCriteria):
            raise value_error(
                "ToolRelativeTransformCriteria.copy_",
                "other must be a ToolRelativeTransformCriteria",
            )
        if self.device_cfg != other.device_cfg:
            raise value_error(
                "ToolRelativeTransformCriteria.copy_",
                f"device_cfg mismatch: {self.device_cfg} != {other.device_cfg}",
            )
        for name in self.tensor_field_names():
            _copy_into(
                getattr(self, name),
                getattr(other, name),
                f"ToolRelativeTransformCriteria.{name}",
            )
        return self

    @staticmethod
    def rigid(
        *, device_cfg: DeviceCfg = DeviceCfg()
    ) -> "ToolRelativeTransformCriteria":
        return ToolRelativeTransformCriteria(device_cfg=device_cfg)

    @staticmethod
    def track_position(
        *, device_cfg: DeviceCfg = DeviceCfg()
    ) -> "ToolRelativeTransformCriteria":
        return ToolRelativeTransformCriteria(
            rotation_projector=np.zeros((3, 3), dtype=np.float32),
            device_cfg=device_cfg,
        )

    @staticmethod
    def track_orientation(
        *, device_cfg: DeviceCfg = DeviceCfg()
    ) -> "ToolRelativeTransformCriteria":
        return ToolRelativeTransformCriteria(
            position_projector=np.zeros((3, 3), dtype=np.float32),
            device_cfg=device_cfg,
        )

    @staticmethod
    def disabled(
        *, device_cfg: DeviceCfg = DeviceCfg()
    ) -> "ToolRelativeTransformCriteria":
        zero = np.zeros((3, 3), dtype=np.float32)
        return ToolRelativeTransformCriteria(
            position_projector=zero,
            rotation_projector=zero,
            device_cfg=device_cfg,
        )


@dataclass
class ToolVelocityLimitCriteria:
    """Projected linear and angular speed limits for one tool frame."""

    linear_projector: Optional[Any] = None
    angular_projector: Optional[Any] = None
    linear_axis_scale: Optional[Any] = None
    angular_axis_scale: Optional[Any] = None
    max_linear_speed: Any = 0.0
    max_angular_speed: Any = 0.0
    device_cfg: DeviceCfg = DeviceCfg()

    _TENSOR_FIELD_NAMES: ClassVar[Tuple[str, ...]] = (
        "linear_projector",
        "angular_projector",
        "linear_axis_scale",
        "angular_axis_scale",
        "max_linear_speed",
        "max_angular_speed",
    )

    def __post_init__(self) -> None:
        cfg = _require_device_cfg(
            self.device_cfg, "ToolVelocityLimitCriteria.device_cfg"
        )
        self.linear_projector = _criteria_store(
            self.linear_projector,
            "linear_projector",
            np.zeros((3, 3), dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.angular_projector = _criteria_store(
            self.angular_projector,
            "angular_projector",
            np.zeros((3, 3), dtype=np.float32),
            _as_projector_array,
            cfg,
        )
        self.linear_axis_scale = _criteria_store(
            self.linear_axis_scale,
            "linear_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.angular_axis_scale = _criteria_store(
            self.angular_axis_scale,
            "angular_axis_scale",
            np.ones(3, dtype=np.float32),
            _as_axis_scale_array,
            cfg,
        )
        self.max_linear_speed = _cfg_array(
            _as_nonnegative_scalar_array(self.max_linear_speed, "max_linear_speed"),
            "max_linear_speed",
            cfg,
        )
        self.max_angular_speed = _cfg_array(
            _as_nonnegative_scalar_array(self.max_angular_speed, "max_angular_speed"),
            "max_angular_speed",
            cfg,
        )

    @classmethod
    def tensor_field_names(cls) -> Tuple[str, ...]:
        return cls._TENSOR_FIELD_NAMES

    @staticmethod
    def limit(
        max_linear_speed: Any,
        max_angular_speed: Any,
        *,
        linear_projector: Optional[Any] = None,
        angular_projector: Optional[Any] = None,
        linear_axis_scale: Optional[Any] = None,
        angular_axis_scale: Optional[Any] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolVelocityLimitCriteria":
        identity = np.eye(3, dtype=np.float32)
        return ToolVelocityLimitCriteria(
            linear_projector=identity if linear_projector is None else linear_projector,
            angular_projector=(
                identity if angular_projector is None else angular_projector
            ),
            linear_axis_scale=linear_axis_scale,
            angular_axis_scale=angular_axis_scale,
            max_linear_speed=max_linear_speed,
            max_angular_speed=max_angular_speed,
            device_cfg=device_cfg,
        )

    @staticmethod
    def disabled(
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "ToolVelocityLimitCriteria":
        return ToolVelocityLimitCriteria(device_cfg=device_cfg)

    def clone(self) -> "ToolVelocityLimitCriteria":
        values = {
            name: _clone_array(getattr(self, name)) for name in self.tensor_field_names()
        }
        return ToolVelocityLimitCriteria(device_cfg=self.device_cfg, **values)

    def to(self, device_cfg: DeviceCfg) -> "ToolVelocityLimitCriteria":
        cfg = _require_device_cfg(device_cfg, "ToolVelocityLimitCriteria.to")
        if self.device_cfg == cfg:
            return self
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolVelocityLimitCriteria(device_cfg=cfg, **values)

    def to_numpy(self) -> "ToolVelocityLimitCriteria":
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolVelocityLimitCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "numpy"),
            **values,
        )

    def to_torch(self) -> "ToolVelocityLimitCriteria":
        values = {name: getattr(self, name) for name in self.tensor_field_names()}
        return ToolVelocityLimitCriteria(
            device_cfg=_device_cfg_with_backend(self.device_cfg, "torch"),
            **values,
        )

    def copy_(self, other: "ToolVelocityLimitCriteria") -> "ToolVelocityLimitCriteria":
        if not isinstance(other, ToolVelocityLimitCriteria):
            raise value_error(
                "ToolVelocityLimitCriteria.copy_",
                "other must be a ToolVelocityLimitCriteria",
            )
        if self.device_cfg != other.device_cfg:
            raise value_error(
                "ToolVelocityLimitCriteria.copy_",
                f"device_cfg mismatch: {self.device_cfg} != {other.device_cfg}",
            )
        for name in self.tensor_field_names():
            _copy_into(
                getattr(self, name),
                getattr(other, name),
                f"ToolVelocityLimitCriteria.{name}",
            )
        return self


_CAMERA_TENSOR_FIELDS: Tuple[str, ...] = (
    "rgb_image",
    "depth_image",
    "image_segmentation",
    "projection_matrix",
    "projection_rays",
    "intrinsics",
    "timestamp",
    "feature_grid",
    "instance_image",
)
_LIDAR_TENSOR_FIELDS: Tuple[str, ...] = (
    "range_image",
    "rgb_image",
    "feature_grid",
    "valid_range_m",
    "elevation_range_rad",
    "timestamp",
)


def _to_observation_array(value: Any, name: str) -> Optional[np.ndarray]:
    if value is None:
        return None
    if _is_torch_array(value):
        raw = _torch_array_to_numpy(value, name)
    elif isinstance(value, np.ndarray):
        raw = value
    else:
        try:
            raw = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise value_error(
                name, f"could not convert input to a numeric array: {exc}"
            ) from exc
    if raw.dtype.kind in ("i", "u"):
        return np.ascontiguousarray(raw)
    if raw.dtype.kind == "f":
        return as_numpy(raw, name=name)
    raise value_error(name, f"expected a real numeric array, got dtype {raw.dtype}")


def _observation_raw_numpy(value: Any, name: str) -> np.ndarray:
    if _is_torch_array(value):
        return _torch_array_to_numpy(value, name)
    if isinstance(value, np.ndarray):
        return value
    try:
        return np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise value_error(name, f"could not convert input to a numeric array: {exc}") from exc


def _torch_from_numpy_raw(array: np.ndarray, name: str) -> Any:
    torch = require_torch(name)
    contiguous = np.ascontiguousarray(array)
    from_numpy = getattr(torch, "from_numpy", None)
    if callable(from_numpy):
        try:
            return from_numpy(contiguous)
        except (TypeError, RuntimeError) as exc:
            raise value_error(name, f"could not build torch tensor: {exc}") from exc
    as_tensor = getattr(torch, "as_tensor", None)
    if callable(as_tensor):
        try:
            return as_tensor(contiguous)
        except (TypeError, RuntimeError) as exc:
            raise value_error(name, f"could not build torch tensor: {exc}") from exc
    raise value_error(name, "loaded torch module does not expose from_numpy or as_tensor")


def _to_torch_preserving(value: Any, name: str) -> Any:
    if value is None:
        return None
    if _is_torch_array(value):
        return value
    array = np.asarray(value)
    if array.dtype.kind == "f":
        return as_torch(array, name=name)
    return _torch_from_numpy_raw(np.ascontiguousarray(array), name)


def _observation_match_backend(original: Any, array: np.ndarray, name: str) -> Any:
    if _is_torch_array(original):
        return _to_torch_preserving(np.ascontiguousarray(array), name)
    return np.asarray(array)


def _object_has_torch_array(obj: object, names: Tuple[str, ...]) -> bool:
    return any(_is_torch_array(getattr(obj, name, None)) for name in names)


def _validate_observation_shape(
    array: Optional[np.ndarray], name: str, allowed: Tuple[int, ...]
) -> None:
    if array is not None and array.ndim not in allowed:
        raise value_error(
            name, f"expected rank in {allowed}, got shape {array.shape}"
        )


def _projection_rays(
    height: int,
    width: int,
    intrinsics: np.ndarray,
    depth_to_meter: float,
) -> np.ndarray:
    fx = intrinsics[:, 0:1, 0:1]
    fy = intrinsics[:, 1:2, 1:2]
    cx = intrinsics[:, 0:1, 2:3]
    cy = intrinsics[:, 1:2, 2:3]
    batch = int(intrinsics.shape[0])
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    input_x = np.broadcast_to(
        grid_x.T.astype(np.float32)[np.newaxis, :, :], (batch, height, width)
    )
    input_y = np.broadcast_to(
        grid_y.T.astype(np.float32)[np.newaxis, :, :], (batch, height, width)
    )
    input_z = np.ones((batch, height, width), dtype=np.float32)
    output_x = (input_x - cx) / fx
    output_y = (input_y - cy) / fy
    rays = np.stack([output_x, output_y, input_z], axis=-1).astype(np.float32)
    rays = rays.reshape(batch, width * height, 3)
    return (rays * np.float32(depth_to_meter)).astype(np.float32)


@dataclass
class CameraObservation:
    """Camera observation with optional RGB, depth and projection buffers."""

    name: str = "camera_image"
    rgb_image: Optional[Any] = None
    depth_image: Optional[Any] = None
    image_segmentation: Optional[Any] = None
    projection_matrix: Optional[Any] = None
    projection_rays: Optional[Any] = None
    resolution: Optional[List[int]] = None
    pose: Optional[Pose] = None
    intrinsics: Optional[Any] = None
    timestamp: Optional[Any] = None
    depth_to_meter: float = 0.001
    feature_grid: Optional[Any] = None
    instance_image: Optional[Any] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise value_error(
                "CameraObservation.name", f"expected a string, got {self.name!r}"
            )
        if isinstance(self.depth_to_meter, (bool, np.bool_)) or not isinstance(
            self.depth_to_meter, (int, float, np.integer, np.floating)
        ):
            raise value_error(
                "CameraObservation.depth_to_meter",
                f"expected a finite positive float, got {self.depth_to_meter!r}",
            )
        depth_to_meter = float(self.depth_to_meter)
        if not math.isfinite(depth_to_meter) or depth_to_meter <= 0.0:
            raise value_error(
                "CameraObservation.depth_to_meter",
                f"expected a finite positive float, got {self.depth_to_meter!r}",
            )
        resolution = self.resolution
        if resolution is not None:
            if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
                raise value_error(
                    "CameraObservation.resolution",
                    f"expected a list of two positive integers, got {resolution!r}",
                )
            parsed: List[int] = []
            for index, dim in enumerate(resolution):
                if (
                    isinstance(dim, (bool, np.bool_))
                    or not isinstance(dim, (int, np.integer))
                    or int(dim) <= 0
                ):
                    raise value_error(
                        "CameraObservation.resolution",
                        f"resolution[{index}] must be a positive integer, got {dim!r}",
                    )
                parsed.append(int(dim))
            resolution = parsed
        if self.pose is not None and not isinstance(self.pose, Pose):
            raise value_error(
                "CameraObservation.pose",
                f"expected a Pose, got {type(self.pose).__name__}",
            )
        values = {
            name: _to_observation_array(
                getattr(self, name), f"CameraObservation.{name}"
            )
            for name in _CAMERA_TENSOR_FIELDS
        }
        _validate_observation_shape(
            values["rgb_image"], "CameraObservation.rgb_image", (2, 3, 4)
        )
        _validate_observation_shape(
            values["depth_image"], "CameraObservation.depth_image", (2, 3)
        )
        _validate_observation_shape(
            values["image_segmentation"],
            "CameraObservation.image_segmentation",
            (2, 3),
        )
        matrix = values["projection_matrix"]
        if matrix is not None and (
            matrix.ndim < 2 or matrix.shape[-2:] not in ((3, 3), (3, 4), (4, 4))
        ):
            raise value_error(
                "CameraObservation.projection_matrix",
                "projection_matrix must have trailing shape (3, 3), (3, 4) or (4, 4), "
                f"got {matrix.shape}",
            )
        rays = values["projection_rays"]
        if rays is not None and (rays.ndim != 3 or rays.shape[-1] != 3):
            raise value_error(
                "CameraObservation.projection_rays",
                f"projection_rays must have shape [B,H*W,3], got {rays.shape}",
            )
        intrinsics = values["intrinsics"]
        if intrinsics is not None and (
            intrinsics.ndim not in (2, 3) or intrinsics.shape[-2:] != (3, 3)
        ):
            raise value_error(
                "CameraObservation.intrinsics",
                "intrinsics must have shape [B,3,3] or [3,3], "
                f"got {intrinsics.shape}",
            )
        feature_grid = values["feature_grid"]
        if feature_grid is not None and feature_grid.ndim != 4:
            raise value_error(
                "CameraObservation.feature_grid",
                f"feature_grid must have shape [B,fH,fW,C], got {feature_grid.shape}",
            )
        _validate_observation_shape(
            values["instance_image"], "CameraObservation.instance_image", (2, 3)
        )
        for name in _CAMERA_TENSOR_FIELDS:
            object.__setattr__(self, name, values[name])
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "depth_to_meter", depth_to_meter)

    def filter_depth(self, distance: float = 0.01) -> None:
        if self.depth_image is None:
            raise value_error(
                "CameraObservation.filter_depth", "depth_image is None, cannot filter depth"
            )
        if isinstance(distance, (bool, np.bool_)) or not isinstance(
            distance, (int, float, np.integer, np.floating)
        ):
            raise value_error(
                "CameraObservation.filter_depth",
                f"distance must be a finite number, got {distance!r}",
            )
        threshold = float(distance)
        if not math.isfinite(threshold):
            raise value_error(
                "CameraObservation.filter_depth",
                f"distance must be a finite number, got {distance!r}",
            )
        depth = _np_array(self.depth_image, "CameraObservation.depth_image")
        filtered = np.where(depth < threshold, np.float32(0.0), depth).astype(
            depth.dtype
        )
        self.depth_image = _observation_match_backend(
            self.depth_image, filtered, "CameraObservation.filter_depth"
        )

    @property
    def shape(self) -> Any:
        if self.rgb_image is None:
            raise value_error(
                "CameraObservation.shape", "rgb_image is None, cannot get shape"
            )
        return self.rgb_image.shape

    def copy_(self, new_data: "CameraObservation") -> None:
        if not isinstance(new_data, CameraObservation):
            raise value_error(
                "CameraObservation.copy_", "new_data must be a CameraObservation"
            )
        for name in (
            "rgb_image",
            "depth_image",
            "image_segmentation",
            "projection_matrix",
            "projection_rays",
        ):
            target = getattr(self, name)
            if target is not None:
                _copy_into(
                    target, getattr(new_data, name), f"CameraObservation.{name}"
                )
        if self.pose is not None:
            if new_data.pose is None:
                raise value_error("CameraObservation.pose", "new_data.pose is None")
            self.pose.copy_(new_data.pose)
        if self.timestamp is not None:
            _copy_into(
                self.timestamp, new_data.timestamp, "CameraObservation.timestamp"
            )
        if self.feature_grid is not None and new_data.feature_grid is not None:
            _copy_into(
                self.feature_grid,
                new_data.feature_grid,
                "CameraObservation.feature_grid",
            )
        if self.instance_image is not None and new_data.instance_image is not None:
            _copy_into(
                self.instance_image,
                new_data.instance_image,
                "CameraObservation.instance_image",
            )
        self.depth_to_meter = new_data.depth_to_meter
        self.resolution = new_data.resolution

    def clone(self) -> "CameraObservation":
        result = CameraObservation(
            name=self.name,
            rgb_image=_clone_array(self.rgb_image),
            depth_image=_clone_array(self.depth_image),
            image_segmentation=_clone_array(self.image_segmentation),
            projection_matrix=_clone_array(self.projection_matrix),
            projection_rays=_clone_array(self.projection_rays),
            resolution=self.resolution,
            pose=self.pose.clone() if self.pose is not None else None,
            intrinsics=_clone_array(self.intrinsics),
            timestamp=_clone_array(self.timestamp),
            depth_to_meter=self.depth_to_meter,
            feature_grid=_clone_array(self.feature_grid),
            instance_image=_clone_array(self.instance_image),
        )
        if _object_has_torch_array(self, _CAMERA_TENSOR_FIELDS):
            return result.to_torch()
        return result

    def to(self, device: Any) -> "CameraObservation":
        normalize_device(device, context="CameraObservation.to")
        for name in _CAMERA_TENSOR_FIELDS:
            value = getattr(self, name)
            if _is_torch_array(value):
                to_method = getattr(value, "to", None)
                if callable(to_method):
                    setattr(self, name, to_method(device=device))
        if self.pose is not None:
            self.pose = self.pose.to(device=device)
        return self

    def get_pointcloud(self, project_to_pose: bool = False) -> Any:
        if self.depth_image is None:
            raise value_error(
                "CameraObservation.get_pointcloud",
                "depth_image is None, cannot generate pointcloud",
            )
        if self.projection_rays is None:
            self.update_projection_rays()
        depth = _np_array(self.depth_image, "CameraObservation.depth_image")
        if depth.ndim == 2:
            depth = depth[np.newaxis, :, :]
        if depth.ndim != 3:
            raise value_error(
                "CameraObservation.get_pointcloud",
                f"depth_image must have shape [B,H,W] or [H,W], got {depth.shape}",
            )
        rays = _np_array(self.projection_rays, "CameraObservation.projection_rays")
        if rays.ndim != 3 or rays.shape[-1] != 3:
            raise value_error(
                "CameraObservation.get_pointcloud",
                f"projection_rays must have shape [B,H*W,3], got {rays.shape}",
            )
        batch, height, width = int(depth.shape[0]), int(depth.shape[1]), int(depth.shape[2])
        if rays.shape[0] != batch or rays.shape[1] != height * width:
            raise value_error(
                "CameraObservation.get_pointcloud",
                f"projection_rays shape {rays.shape} does not match depth image shape "
                f"{depth.shape}",
            )
        point_cloud = (
            depth.reshape(batch, height * width, 1) * rays
        ).astype(np.float32)
        if project_to_pose and self.pose is not None:
            transformed = self.pose.batch_transform_points(point_cloud)
            point_cloud = _np_array(transformed, "CameraObservation.get_pointcloud")
        return _observation_match_backend(
            self.depth_image, point_cloud, "CameraObservation.get_pointcloud"
        )

    def extract_depth_from_structured_pointcloud(
        self, pointcloud: Any, output_image: Optional[Any] = None
    ) -> Any:
        points = _np_array(
            pointcloud,
            "CameraObservation.extract_depth_from_structured_pointcloud.pointcloud",
        )
        if points.ndim == 3:
            points = points[np.newaxis, :, :, :]
        if points.ndim != 4 or points.shape[-1] != 3:
            raise value_error(
                "CameraObservation.extract_depth_from_structured_pointcloud",
                "pointcloud must have shape [H,W,3] or [B,H,W,3], "
                f"got {points.shape}",
            )
        batch, height, width = (
            int(points.shape[0]),
            int(points.shape[1]),
            int(points.shape[2]),
        )
        if output_image is None:
            output = np.zeros((batch, height, width), dtype=points.dtype)
        else:
            raw_output = _observation_raw_numpy(
                output_image,
                "CameraObservation.extract_depth_from_structured_pointcloud.output_image",
            )
            if raw_output.ndim == 2:
                output = raw_output[np.newaxis, :, :]
            elif raw_output.ndim == 3:
                output = raw_output
            else:
                raise value_error(
                    "CameraObservation.extract_depth_from_structured_pointcloud.output_image",
                    "output_image must have shape [H,W] or [B,H,W], "
                    f"got {raw_output.shape}",
                )
            if output.shape != (batch, height, width):
                raise value_error(
                    "CameraObservation.extract_depth_from_structured_pointcloud.output_image",
                    f"output_image shape {output.shape} does not match pointcloud layout "
                    f"{(batch, height, width)}",
                )
        output[...] = points[..., 2]
        if output_image is not None:
            return _observation_match_backend(
                output_image,
                output,
                "CameraObservation.extract_depth_from_structured_pointcloud",
            )
        return _observation_match_backend(
            pointcloud,
            output,
            "CameraObservation.extract_depth_from_structured_pointcloud",
        )

    def update_projection_rays(self) -> None:
        if self.depth_image is None:
            raise value_error(
                "CameraObservation.update_projection_rays",
                "depth_image is None, cannot update projection rays",
            )
        if self.intrinsics is None:
            raise value_error(
                "CameraObservation.update_projection_rays",
                "intrinsics is None, cannot update projection rays",
            )
        intrinsics = _np_array(
            self.intrinsics, "CameraObservation.intrinsics"
        )
        if intrinsics.ndim == 2:
            intrinsics = intrinsics[np.newaxis, :, :]
        if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
            raise value_error(
                "CameraObservation.update_projection_rays",
                f"intrinsics must have shape [B,3,3] or [3,3], got {intrinsics.shape}",
            )
        depth = _np_array(self.depth_image, "CameraObservation.depth_image")
        height = int(depth.shape[-2])
        width = int(depth.shape[-1])
        project_rays = _projection_rays(
            height, width, intrinsics, float(self.depth_to_meter)
        )
        if self.projection_rays is None:
            self.projection_rays = _observation_match_backend(
                self.intrinsics,
                project_rays,
                "CameraObservation.projection_rays",
            )
        else:
            _copy_into(
                self.projection_rays,
                project_rays,
                "CameraObservation.projection_rays",
            )

    def stack(
        self, new_observation: "CameraObservation", dim: int = 0
    ) -> "CameraObservation":
        if not isinstance(new_observation, CameraObservation):
            raise value_error(
                "CameraObservation.stack",
                "new_observation must be a CameraObservation",
            )
        if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
            raise value_error(
                "CameraObservation.stack", f"dim must be an integer, got {dim!r}"
            )
        dim = int(dim)
        stacked: Dict[str, Optional[np.ndarray]] = {}
        for name in (
            "rgb_image",
            "depth_image",
            "image_segmentation",
            "projection_matrix",
            "projection_rays",
            "intrinsics",
            "timestamp",
            "instance_image",
        ):
            left = getattr(self, name)
            if left is None:
                stacked[name] = None
                continue
            right = getattr(new_observation, name)
            if right is None:
                raise value_error(
                    f"CameraObservation.{name}",
                    f"cannot stack missing {name}",
                )
            left_array = _observation_raw_numpy(left, f"CameraObservation.{name}")
            right_array = _observation_raw_numpy(right, f"CameraObservation.{name}")
            try:
                stacked[name] = np.stack((left_array, right_array), axis=dim)
            except (IndexError, ValueError) as exc:
                raise value_error("CameraObservation.stack", str(exc)) from exc
        pose = (
            self.pose.stack(new_observation.pose) if self.pose is not None else None
        )
        result = CameraObservation(
            name=self.name,
            rgb_image=stacked["rgb_image"],
            depth_image=stacked["depth_image"],
            image_segmentation=stacked["image_segmentation"],
            projection_matrix=stacked["projection_matrix"],
            projection_rays=stacked["projection_rays"],
            resolution=self.resolution,
            pose=pose,
            intrinsics=stacked["intrinsics"],
            timestamp=stacked["timestamp"],
            instance_image=stacked["instance_image"],
        )
        if _object_has_torch_array(self, _CAMERA_TENSOR_FIELDS):
            return result.to_torch()
        return result

    def save_to_file(self, file_path: str) -> None:
        torch = require_torch("CameraObservation.save_to_file")
        if self.pose is None:
            raise value_error(
                "CameraObservation.save_to_file",
                "pose is None, cannot save observation",
            )
        data = {
            "rgb_image": self.rgb_image,
            "depth_image": self.depth_image,
            "intrinsics": self.intrinsics,
            "pose": self.pose.tolist(),
            "timestamp": self.timestamp,
            "depth_to_meter": self.depth_to_meter,
        }
        save = getattr(torch, "save", None)
        if not callable(save):
            raise value_error(
                "CameraObservation.save_to_file",
                "loaded torch module does not expose save",
            )
        save(data, file_path)

    def to_numpy(self) -> "CameraObservation":
        values = {
            name: _to_observation_array(
                getattr(self, name), f"CameraObservation.{name}"
            )
            for name in _CAMERA_TENSOR_FIELDS
        }
        return CameraObservation(
            name=self.name,
            rgb_image=values["rgb_image"],
            depth_image=values["depth_image"],
            image_segmentation=values["image_segmentation"],
            projection_matrix=values["projection_matrix"],
            projection_rays=values["projection_rays"],
            resolution=self.resolution,
            pose=self.pose,
            intrinsics=values["intrinsics"],
            timestamp=values["timestamp"],
            depth_to_meter=self.depth_to_meter,
            feature_grid=values["feature_grid"],
            instance_image=values["instance_image"],
        )

    def to_torch(self) -> "CameraObservation":
        require_torch("CameraObservation.to_torch")
        updates = {}
        for name in _CAMERA_TENSOR_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            updates[name] = _to_torch_preserving(value, f"CameraObservation.{name}")
        return _replace_fields(self, **updates)


@dataclass
class LidarObservation:
    """Structured LiDAR range-image observation."""

    name: str = "lidar_range_image"
    range_image: Optional[Any] = None
    rgb_image: Optional[Any] = None
    feature_grid: Optional[Any] = None
    pose: Optional[Pose] = None
    valid_range_m: Optional[Any] = None
    elevation_range_rad: Optional[Any] = None
    timestamp: Optional[Any] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise value_error(
                "LidarObservation.name", f"expected a string, got {self.name!r}"
            )
        if self.pose is not None and not isinstance(self.pose, Pose):
            raise value_error(
                "LidarObservation.pose",
                f"expected a Pose, got {type(self.pose).__name__}",
            )
        values = {
            name: _to_observation_array(
                getattr(self, name), f"LidarObservation.{name}"
            )
            for name in _LIDAR_TENSOR_FIELDS
        }
        _validate_observation_shape(
            values["range_image"], "LidarObservation.range_image", (2, 3)
        )
        _validate_observation_shape(
            values["rgb_image"], "LidarObservation.rgb_image", (2, 3, 4)
        )
        feature_grid = values["feature_grid"]
        if feature_grid is not None and feature_grid.ndim != 4:
            raise value_error(
                "LidarObservation.feature_grid",
                f"feature_grid must have shape [B,fH,fW,C], got {feature_grid.shape}",
            )
        for name in ("valid_range_m", "elevation_range_rad"):
            bounds = values[name]
            if bounds is not None and (
                bounds.ndim not in (1, 2) or bounds.shape[-1] != 2
            ):
                raise value_error(
                    f"LidarObservation.{name}",
                    f"{name} must have shape [B,2] or [2], got {bounds.shape}",
                )
        for name in _LIDAR_TENSOR_FIELDS:
            object.__setattr__(self, name, values[name])

    @property
    def shape(self) -> Any:
        if self.range_image is None:
            raise value_error(
                "LidarObservation.shape", "range_image is None, cannot get shape"
            )
        return self.range_image.shape

    def copy_(self, new_data: "LidarObservation") -> "LidarObservation":
        if not isinstance(new_data, LidarObservation):
            raise value_error(
                "LidarObservation.copy_", "new_data must be a LidarObservation"
            )
        if self.range_image is not None:
            _copy_into(
                self.range_image,
                new_data.range_image,
                "LidarObservation.range_image",
            )
        if self.rgb_image is not None and new_data.rgb_image is not None:
            _copy_into(
                self.rgb_image, new_data.rgb_image, "LidarObservation.rgb_image"
            )
        if self.feature_grid is not None and new_data.feature_grid is not None:
            _copy_into(
                self.feature_grid,
                new_data.feature_grid,
                "LidarObservation.feature_grid",
            )
        if self.pose is not None:
            if new_data.pose is None:
                raise value_error("LidarObservation.pose", "new_data.pose is None")
            self.pose.copy_(new_data.pose)
        if self.valid_range_m is not None:
            _copy_into(
                self.valid_range_m,
                new_data.valid_range_m,
                "LidarObservation.valid_range_m",
            )
        if self.elevation_range_rad is not None:
            _copy_into(
                self.elevation_range_rad,
                new_data.elevation_range_rad,
                "LidarObservation.elevation_range_rad",
            )
        if self.timestamp is not None and new_data.timestamp is not None:
            _copy_into(
                self.timestamp, new_data.timestamp, "LidarObservation.timestamp"
            )
        return self

    def clone(self) -> "LidarObservation":
        result = LidarObservation(
            name=self.name,
            range_image=_clone_array(self.range_image),
            rgb_image=_clone_array(self.rgb_image),
            feature_grid=_clone_array(self.feature_grid),
            pose=self.pose.clone() if self.pose is not None else None,
            valid_range_m=_clone_array(self.valid_range_m),
            elevation_range_rad=_clone_array(self.elevation_range_rad),
            timestamp=_clone_array(self.timestamp),
        )
        if _object_has_torch_array(self, _LIDAR_TENSOR_FIELDS):
            return result.to_torch()
        return result

    def to(self, device: Any) -> "LidarObservation":
        normalize_device(device, context="LidarObservation.to")
        for name in _LIDAR_TENSOR_FIELDS:
            value = getattr(self, name)
            if _is_torch_array(value):
                to_method = getattr(value, "to", None)
                if callable(to_method):
                    setattr(self, name, to_method(device=device))
        if self.pose is not None:
            self.pose = self.pose.to(device=device)
        return self

    def to_numpy(self) -> "LidarObservation":
        values = {
            name: _to_observation_array(getattr(self, name), f"LidarObservation.{name}")
            for name in _LIDAR_TENSOR_FIELDS
        }
        return LidarObservation(
            name=self.name,
            range_image=values["range_image"],
            rgb_image=values["rgb_image"],
            feature_grid=values["feature_grid"],
            pose=self.pose,
            valid_range_m=values["valid_range_m"],
            elevation_range_rad=values["elevation_range_rad"],
            timestamp=values["timestamp"],
        )

    def to_torch(self) -> "LidarObservation":
        require_torch("LidarObservation.to_torch")
        updates = {}
        for name in _LIDAR_TENSOR_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            updates[name] = _to_torch_preserving(value, f"LidarObservation.{name}")
        return _replace_fields(self, **updates)


class ControlSpace(Enum):
    """Control space used by the fixed B-spline optimization grid."""

    POSITION = 0
    VELOCITY = 1
    ACCELERATION = 2
    BSPLINE_3 = 3
    BSPLINE_4 = 4
    BSPLINE_5 = 5

    @staticmethod
    def bspline_types() -> List["ControlSpace"]:
        return [
            ControlSpace.BSPLINE_3,
            ControlSpace.BSPLINE_4,
            ControlSpace.BSPLINE_5,
        ]

    @staticmethod
    def position_types() -> List["ControlSpace"]:
        return [ControlSpace.POSITION] + ControlSpace.bspline_types()

    @staticmethod
    def spline_degree(control_space: "ControlSpace") -> int:
        if control_space in ControlSpace.bspline_types():
            if control_space == ControlSpace.BSPLINE_3:
                return 3
            if control_space == ControlSpace.BSPLINE_4:
                return 4
            if control_space == ControlSpace.BSPLINE_5:
                return 5
        return 0

    @staticmethod
    def spline_total_knots(control_space: "ControlSpace", action_knots: int) -> int:
        if control_space not in ControlSpace.bspline_types():
            return action_knots
        return action_knots + ControlSpace.spline_degree(control_space) + 1

    @staticmethod
    def spline_total_interpolation_steps(
        control_space: "ControlSpace", action_knots: int, interpolation_steps: int
    ) -> int:
        return (
            ControlSpace.spline_total_knots(control_space, action_knots)
            * interpolation_steps
            + 1
        )


def _reference_sample_indices(
    native_horizon: int, padding: int, num_waypoints: int
) -> List[int]:
    intervals = native_horizon - 2 * padding - 1
    if padding < 1 or not 1 <= num_waypoints <= intervals:
        raise value_error(
            "SplineLayout.waypoint_indices",
            f"reference grid cannot preserve {num_waypoints} targets; "
            f"it supports 1 to {intervals} with the configured native horizon and padding",
        )
    return [
        padding + round(intervals * index / num_waypoints)
        for index in range(1, num_waypoints + 1)
    ]


@dataclass(frozen=True)
class SplineLayout:
    """Geometry shared by spline optimization, reference construction, and dense output."""

    num_knots: int
    control_space: ControlSpace = ControlSpace.BSPLINE_3
    interpolation_steps: int = 4

    @property
    def degree(self) -> int:
        return ControlSpace.spline_degree(self.control_space)

    @property
    def native_horizon(self) -> int:
        return ControlSpace.spline_total_interpolation_steps(
            self.control_space, self.num_knots, self.interpolation_steps
        )

    @property
    def padding(self) -> int:
        return self.interpolation_steps

    @property
    def reference_intervals(self) -> int:
        return self.native_horizon - 2 * self.padding - 1

    def dense_horizon(self, maximum_dt: float, interpolation_dt: float) -> int:
        if (
            isinstance(maximum_dt, (bool, np.bool_))
            or not isinstance(maximum_dt, (int, float, np.integer, np.floating))
            or not math.isfinite(float(maximum_dt))
            or float(maximum_dt) <= 0.0
            or isinstance(interpolation_dt, (bool, np.bool_))
            or not isinstance(
                interpolation_dt, (int, float, np.integer, np.floating)
            )
            or not math.isfinite(float(interpolation_dt))
            or float(interpolation_dt) <= 0.0
        ):
            raise value_error(
                "SplineLayout.dense_horizon",
                "dense sampling timesteps must be finite and positive",
            )
        steps = (
            math.ceil(float(maximum_dt) * self.interpolation_steps / float(interpolation_dt))
            + 1
        )
        return ControlSpace.spline_total_interpolation_steps(
            self.control_space, self.num_knots, steps
        )

    def waypoint_indices(self, num_waypoints: int) -> List[int]:
        if isinstance(num_waypoints, (bool, np.bool_)) or not isinstance(
            num_waypoints, (int, np.integer)
        ):
            raise value_error(
                "SplineLayout.waypoint_indices",
                f"num_waypoints must be an integer, got {num_waypoints!r}",
            )
        return _reference_sample_indices(
            self.native_horizon, self.padding, int(num_waypoints)
        )


@dataclass
class UniformTiming:
    """Physical seconds per cardinal spatial span."""

    knot_dt: Any

    def __post_init__(self) -> None:
        _reject_scalar_tensor(self.knot_dt, "UniformTiming.knot_dt")
        knot_dt = as_numpy(self.knot_dt, name="UniformTiming.knot_dt")
        if knot_dt.ndim != 1 or knot_dt.shape[0] < 1:
            raise value_error(
                "UniformTiming.knot_dt",
                f"knot_dt must have shape [B] with B >= 1, got {knot_dt.shape}",
            )
        object.__setattr__(self, "knot_dt", knot_dt)

    def to_numpy(self) -> "UniformTiming":
        return _replace_fields(
            self,
            knot_dt=np.array(
                as_numpy(self.knot_dt, name="UniformTiming.knot_dt"),
                dtype=np.float32,
                order="C",
                copy=True,
            ),
        )

    def to_torch(self) -> "UniformTiming":
        require_torch("UniformTiming.to_torch")
        return _replace_fields(
            self,
            knot_dt=as_torch(self.knot_dt, name="UniformTiming.knot_dt"),
        )


@dataclass
class TimeOptTiming:
    """Clamped cubic squared speed x(s)=(ds/dt)^2 on normalized progress."""

    controls: Any
    time: Any

    def __post_init__(self) -> None:
        _reject_scalar_tensor(self.controls, "TimeOptTiming.controls")
        _reject_scalar_tensor(self.time, "TimeOptTiming.time")
        controls = as_numpy(self.controls, name="TimeOptTiming.controls")
        time = as_numpy(self.time, name="TimeOptTiming.time")
        if controls.ndim != 2 or controls.shape[1] != 32 or controls.shape[0] < 1:
            raise value_error(
                "TimeOptTiming.controls",
                f"controls must have shape [B,32] with B >= 1, got {controls.shape}",
            )
        if (
            time.ndim != 2
            or time.shape[0] != controls.shape[0]
            or time.shape[1] < 2
        ):
            raise value_error(
                "TimeOptTiming.time",
                f"time must have shape [B,G] with G >= 2, got {time.shape}",
            )
        object.__setattr__(self, "controls", controls)
        object.__setattr__(self, "time", time)

    def to_numpy(self) -> "TimeOptTiming":
        return _replace_fields(
            self,
            controls=np.array(
                as_numpy(self.controls, name="TimeOptTiming.controls"),
                dtype=np.float32,
                order="C",
                copy=True,
            ),
            time=np.array(
                as_numpy(self.time, name="TimeOptTiming.time"),
                dtype=np.float32,
                order="C",
                copy=True,
            ),
        )

    def to_torch(self) -> "TimeOptTiming":
        require_torch("TimeOptTiming.to_torch")
        return _replace_fields(
            self,
            controls=as_torch(self.controls, name="TimeOptTiming.controls"),
            time=as_torch(self.time, name="TimeOptTiming.time"),
        )


def _timing_torch_backed(timing: Any) -> bool:
    if isinstance(timing, UniformTiming):
        return _is_torch_array(timing.knot_dt)
    if isinstance(timing, TimeOptTiming):
        return _is_torch_array(timing.controls) or _is_torch_array(timing.time)
    return False


def _clone_timing(timing: Any) -> Any:
    if isinstance(timing, UniformTiming):
        return _replace_fields(timing, knot_dt=_clone_array(timing.knot_dt))
    return _replace_fields(
        timing,
        controls=_clone_array(timing.controls),
        time=_clone_array(timing.time),
    )


@dataclass
class SplineTrajectory:
    """Complete cubic trajectory with physical timing."""

    control_points: Any
    joint_names: Any
    timing: Any
    degree: int = 3

    def __post_init__(self) -> None:
        points = as_numpy(
            self.control_points, name="SplineTrajectory.control_points"
        )
        if points.ndim != 3:
            raise value_error(
                "SplineTrajectory.control_points",
                f"control_points must have shape [B,C,D], got {points.shape}",
            )
        degree = self.degree
        if (
            type(degree) is not int
            or degree != 3
            or min(points.shape) < 1
            or points.shape[1] < 4
        ):
            raise value_error(
                "SplineTrajectory",
                "SplineTrajectory requires degree=3 and at least four controls",
            )
        joint_names = _validate_joint_names(
            self.joint_names,
            int(points.shape[-1]),
            "SplineTrajectory.joint_names",
        )
        if joint_names is None:
            raise value_error(
                "SplineTrajectory.joint_names", "joint_names must contain nonempty strings"
            )
        if not isinstance(self.timing, (UniformTiming, TimeOptTiming)):
            raise value_error(
                "SplineTrajectory.timing",
                "timing must be UniformTiming or TimeOptTiming",
            )
        batch = int(points.shape[0])
        tensors: List[np.ndarray] = [points]
        if isinstance(self.timing, UniformTiming):
            knot_dt = _np_array(
                self.timing.knot_dt, "SplineTrajectory.timing.knot_dt"
            )
            if knot_dt.shape != (batch,):
                raise value_error(
                    "SplineTrajectory.timing",
                    "knot_dt must have shape [B]",
                )
            tensors.append(knot_dt)
        else:
            controls = _np_array(
                self.timing.controls, "SplineTrajectory.timing.controls"
            )
            time = _np_array(self.timing.time, "SplineTrajectory.timing.time")
            if controls.shape != (batch, 32):
                raise value_error(
                    "SplineTrajectory.timing",
                    "TimeOpt controls must have shape [B,32]",
                )
            if time.ndim != 2 or time.shape[0] != batch or time.shape[1] < 2:
                raise value_error(
                    "SplineTrajectory.timing",
                    "TimeOpt time must have shape [B,G] with G >= 2",
                )
            tensors.extend((controls, time))
        if any(
            tensor.dtype != np.float32 or not tensor.flags.c_contiguous
            for tensor in tensors
        ):
            raise value_error(
                "SplineTrajectory",
                "All spline buffers must be contiguous float32 on the same device",
            )
        object.__setattr__(self, "control_points", points)
        object.__setattr__(self, "joint_names", joint_names)

    @property
    def duration(self) -> Any:
        points = _np_array(
            self.control_points, "SplineTrajectory.control_points"
        )
        if isinstance(self.timing, UniformTiming):
            knot_dt = _np_array(
                self.timing.knot_dt, "SplineTrajectory.timing.knot_dt"
            )
            result = (
                knot_dt * np.float32(points.shape[1] - self.degree)
            ).astype(np.float32)
        else:
            time = _np_array(self.timing.time, "SplineTrajectory.timing.time")
            result = np.ascontiguousarray(time[:, -1], dtype=np.float32)
        if _is_torch_array(self.control_points) or _timing_torch_backed(self.timing):
            return as_torch(result, name="SplineTrajectory.duration")
        return result

    def clone(self) -> "SplineTrajectory":
        return _replace_fields(
            self,
            control_points=_clone_array(self.control_points),
            joint_names=list(self.joint_names),
            timing=_clone_timing(self.timing),
            degree=self.degree,
        )

    def to(self, device: Any) -> "SplineTrajectory":
        normalize_device(device, context="SplineTrajectory.to")
        return self

    def interpolate(self, dt: float) -> JointState:
        if (
            isinstance(dt, (bool, np.bool_))
            or not isinstance(dt, (int, float, np.integer, np.floating))
            or not math.isfinite(float(dt))
            or float(dt) <= 0.0
        ):
            raise value_error(
                "SplineTrajectory.interpolate", "dt must be finite and positive"
            )
        raise not_implemented_error(
            "SplineTrajectory.interpolate",
            "interpolation requires the CUDA backend; CPU spline values support "
            "controller handoff only",
        )

    def to_numpy(self) -> "SplineTrajectory":
        timing = self.timing
        if isinstance(timing, UniformTiming):
            numpy_timing: Any = UniformTiming(
                as_numpy(timing.knot_dt, name="UniformTiming.knot_dt")
            )
        else:
            numpy_timing = TimeOptTiming(
                as_numpy(timing.controls, name="TimeOptTiming.controls"),
                as_numpy(timing.time, name="TimeOptTiming.time"),
            )
        return SplineTrajectory(
            control_points=as_numpy(
                self.control_points, name="SplineTrajectory.control_points"
            ),
            joint_names=list(self.joint_names),
            timing=numpy_timing,
            degree=self.degree,
        )

    def to_torch(self) -> "SplineTrajectory":
        require_torch("SplineTrajectory.to_torch")
        timing = self.timing
        if isinstance(timing, UniformTiming):
            torch_timing: Any = _replace_fields(
                timing,
                knot_dt=as_torch(timing.knot_dt, name="UniformTiming.knot_dt"),
            )
        else:
            torch_timing = _replace_fields(
                timing,
                controls=as_torch(timing.controls, name="TimeOptTiming.controls"),
                time=as_torch(timing.time, name="TimeOptTiming.time"),
            )
        return _replace_fields(
            self,
            control_points=as_torch(
                self.control_points, name="SplineTrajectory.control_points"
            ),
            joint_names=list(self.joint_names),
            timing=torch_timing,
            degree=self.degree,
        )



def _join_path(path1: Any, path2: Any) -> str:
    first = os.fspath(path1) if isinstance(path1, os.PathLike) else str(path1)
    second = os.fspath(path2) if isinstance(path2, os.PathLike) else str(path2)
    return os.path.join(first, second)


def _contentpath_robot_config_root_path() -> Any:
    from .content import get_robot_configs_path

    return get_robot_configs_path()


def _contentpath_assets_path() -> Any:
    from .content import get_assets_path

    return get_assets_path()


def _contentpath_scene_configs_path() -> Any:
    from .content import get_scene_configs_path

    return get_scene_configs_path()


@dataclass(frozen=True)
class ContentPath:
    """Dataclass to store root path of configuration and assets."""

    robot_config_root_path: str = field(
        default_factory=_contentpath_robot_config_root_path
    )
    robot_xrdf_root_path: str = field(
        default_factory=_contentpath_robot_config_root_path
    )
    robot_urdf_root_path: str = field(default_factory=_contentpath_assets_path)
    robot_asset_root_path: str = field(default_factory=_contentpath_assets_path)
    scene_config_root_path: str = field(
        default_factory=_contentpath_scene_configs_path
    )
    world_asset_root_path: str = field(default_factory=_contentpath_assets_path)
    robot_config_absolute_path: Optional[str] = None
    robot_xrdf_absolute_path: Optional[str] = None
    robot_urdf_absolute_path: Optional[str] = None
    robot_asset_absolute_path: Optional[str] = None
    scene_config_absolute_path: Optional[str] = None
    robot_config_file: Optional[str] = None
    robot_xrdf_file: Optional[str] = None
    robot_urdf_file: Optional[str] = None
    robot_asset_subroot_path: Optional[str] = None
    scene_config_file: Optional[str] = None

    def __post_init__(self) -> None:
        for field_name in (
            "robot_config_root_path",
            "robot_xrdf_root_path",
            "robot_urdf_root_path",
            "robot_asset_root_path",
            "scene_config_root_path",
            "world_asset_root_path",
            "robot_config_absolute_path",
            "robot_xrdf_absolute_path",
            "robot_urdf_absolute_path",
            "robot_asset_absolute_path",
            "scene_config_absolute_path",
            "robot_config_file",
            "robot_xrdf_file",
            "robot_urdf_file",
            "robot_asset_subroot_path",
            "scene_config_file",
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, (str, os.PathLike)):
                raise value_error(
                    "ContentPath",
                    f"{field_name} must be a path string, got {value!r}",
                )
        if self.robot_config_file is not None:
            if self.robot_config_absolute_path is not None:
                raise value_error(
                    "ContentPath",
                    "robot_config_file and robot_config_absolute_path cannot be "
                    "provided together.",
                )
            object.__setattr__(
                self,
                "robot_config_absolute_path",
                _join_path(self.robot_config_root_path, self.robot_config_file),
            )
        if self.robot_xrdf_file is not None:
            if self.robot_xrdf_absolute_path is not None:
                raise value_error(
                    "ContentPath",
                    "robot_xrdf_file and robot_xrdf_absolute_path cannot be "
                    "provided together.",
                )
            object.__setattr__(
                self,
                "robot_xrdf_absolute_path",
                _join_path(self.robot_xrdf_root_path, self.robot_xrdf_file),
            )
        if self.robot_urdf_file is not None:
            if self.robot_urdf_absolute_path is not None:
                raise value_error(
                    "ContentPath",
                    "robot_urdf_file and robot_urdf_absolute_path cannot be "
                    "provided together.",
                )
            object.__setattr__(
                self,
                "robot_urdf_absolute_path",
                _join_path(self.robot_urdf_root_path, self.robot_urdf_file),
            )
        if self.robot_asset_subroot_path is not None:
            if self.robot_asset_absolute_path is not None:
                raise value_error(
                    "ContentPath",
                    "robot_asset_subroot_path and robot_asset_absolute_path cannot be "
                    "provided together.",
                )
            object.__setattr__(
                self,
                "robot_asset_absolute_path",
                _join_path(
                    self.robot_asset_root_path, self.robot_asset_subroot_path
                ),
            )
        if self.scene_config_file is not None:
            if self.scene_config_absolute_path is not None:
                raise value_error(
                    "ContentPath",
                    "scene_config_file and scene_config_absolute_path cannot be "
                    "provided together.",
                )
            object.__setattr__(
                self,
                "scene_config_absolute_path",
                _join_path(self.scene_config_root_path, self.scene_config_file),
            )

    def get_robot_configuration_path(self) -> Any:
        """Get the robot configuration path."""
        if self.robot_config_absolute_path is None:
            if self.robot_xrdf_absolute_path is None:
                raise value_error(
                    "ContentPath.get_robot_configuration_path",
                    "No Robot configuration file found",
                )
            return self.robot_xrdf_absolute_path
        return self.robot_config_absolute_path
