# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public value and configuration types for curobo_py."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
from ._errors import not_implemented_error, value_error

__all__ = [
    "JointState",
    "RobotState",
    "Pose",
    "ToolPose",
    "GoalToolPose",
    "DeviceCfg",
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
