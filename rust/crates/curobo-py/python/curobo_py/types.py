# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public value and configuration types for curobo_py."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._compat import (
    SUPPORTED_DTYPE,
    as_torch,
    as_torch_int8,
    normalize_device,
    normalize_dtype,
    normalize_tensor_backend,
    require_torch,
    same_device,
)
from ._errors import value_error

__all__ = ["DeviceCfg"]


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
