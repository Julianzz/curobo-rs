# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numpy-first tensor and device boundary for curobo_py.

This module never imports torch. Torch is detected only from sys.modules entries
that are already loaded in the process; callers that need torch import it first.
Stage-1 device labels ``cpu``, ``metal``, and ``wgpu`` run on the CPU reference
path, while any ``cuda*`` request raises RuntimeError without falling back.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from ._errors import (
    import_error,
    not_implemented_error,
    runtime_error,
    value_error,
)

__all__ = [
    "SUPPORTED_DEVICE_LABELS",
    "SUPPORTED_DTYPE",
    "SUPPORTED_TENSOR_BACKENDS",
    "as_numpy",
    "as_torch",
    "as_torch_int8",
    "is_torch_tensor",
    "loaded_torch",
    "normalize_device",
    "normalize_dtype",
    "normalize_tensor_backend",
    "require_torch",
    "same_device",
    "to_backend",
    "to_numpy",
    "to_torch",
    "torch_loaded",
]

SUPPORTED_DEVICE_LABELS = ("cpu", "metal", "wgpu")
SUPPORTED_TENSOR_BACKENDS = ("numpy", "torch")
SUPPORTED_DTYPE = "float32"

_KNOWN_DEVICE_KINDS = frozenset({"cpu", "cuda", "metal", "vulkan", "wgpu"})
_ACCEPTED_DTYPES = frozenset({"float32", "f32"})
_UNSUPPORTED_FLOAT_DTYPES = {
    "float16": "float16",
    "f16": "float16",
    "half": "float16",
    "bfloat16": "bfloat16",
    "float64": "float64",
    "double": "float64",
}


def _dtype_name(value: object) -> str | None:
    if isinstance(value, str):
        text = value.strip().lower()
        for prefix in ("torch.", "np.", "numpy."):
            if text.startswith(prefix):
                text = text[len(prefix) :]
                break
        return text or None
    if isinstance(value, np.dtype):
        return value.name.lower()
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name.lower()
    text = str(value).strip().lower()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    if text and not text.startswith("<"):
        return text
    return None


def normalize_dtype(dtype: object, *, context: str = "dtype") -> str:
    """Validate a stage-1 dtype label and return its canonical name."""
    name = _dtype_name(dtype)
    if name is None:
        raise value_error(context, f"expected a dtype name, got {dtype!r}")
    if name in _ACCEPTED_DTYPES:
        return SUPPORTED_DTYPE
    canonical = _UNSUPPORTED_FLOAT_DTYPES.get(name)
    if canonical is not None:
        raise not_implemented_error(
            context,
            f"dtype '{canonical}' is recognized but not supported in stage 1; "
            f"only '{SUPPORTED_DTYPE}' is supported",
        )
    raise value_error(
        context,
        f"unknown dtype '{name}'; only '{SUPPORTED_DTYPE}' is supported in stage 1",
    )


def _device_label(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip()
    kind = getattr(value, "type", None)
    if isinstance(kind, str):
        index = getattr(value, "index", None)
        if index is None:
            return kind
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            return f"{kind}:{index}"
        return None
    return None


def normalize_device(device: object, *, context: str = "device") -> str:
    """Validate a stage-1 device label, rejecting ``cuda*`` without fallback."""
    label = _device_label(device)
    if not label:
        raise value_error(context, f"expected a device label or torch.device, got {device!r}")
    normalized = label.lower()
    if normalized.startswith("cuda"):
        raise runtime_error(
            context,
            f"device '{label}' requires a CUDA backend, which is not available in stage 1; "
            "refusing to fall back to the CPU reference path",
        )
    kind, separator, index_text = normalized.partition(":")
    if kind not in SUPPORTED_DEVICE_LABELS:
        supported = ", ".join(f"'{item}'" for item in SUPPORTED_DEVICE_LABELS)
        raise value_error(
            context,
            f"unknown device kind '{kind}' in '{label}'; supported stage-1 labels are {supported}",
        )
    if separator:
        if not index_text.isdigit():
            raise value_error(context, f"invalid device index in '{label}'")
        return f"{kind}:{int(index_text)}"
    return kind


def normalize_tensor_backend(backend: object, *, context: str = "tensor_backend") -> str:
    """Validate the tensor backend label, accepting only ``numpy`` or ``torch``."""
    if not isinstance(backend, str) or backend not in SUPPORTED_TENSOR_BACKENDS:
        raise value_error(
            context,
            f"unknown tensor backend {backend!r}; expected 'numpy' or 'torch'",
        )
    return backend


def loaded_torch() -> Any | None:
    """Return the already-loaded ``torch`` module from sys.modules, if any."""
    return sys.modules.get("torch")


def torch_loaded() -> bool:
    """Report whether ``torch`` is loaded in sys.modules without importing it."""
    return loaded_torch() is not None


def require_torch(feature: str) -> Any:
    """Return loaded torch or raise ImportError; torch is never auto-imported."""
    torch = loaded_torch()
    if torch is None:
        raise import_error(
            feature,
            "PyTorch is not imported in this process; import torch before using torch "
            "tensors (curobo_py never auto-imports torch)",
        )
    return torch


def is_torch_tensor(value: object) -> bool:
    """Detect a torch tensor only when torch is loaded in sys.modules."""
    torch = loaded_torch()
    if torch is None:
        return False
    tensor_type = getattr(torch, "Tensor", None)
    if isinstance(tensor_type, type):
        try:
            if isinstance(value, tensor_type):
                return True
        except TypeError:
            pass
    is_tensor = getattr(torch, "is_tensor", None)
    if callable(is_tensor):
        try:
            if is_tensor(value) is True:
                return True
        except Exception:
            pass
    module_name = type(value).__module__
    if module_name == "torch" or module_name.startswith("torch."):
        return True
    if isinstance(value, (np.ndarray, np.generic, str, bytes, list, tuple, dict)) or value is None:
        return False
    return hasattr(value, "requires_grad") and (
        hasattr(value, "detach") or hasattr(value, "device") or hasattr(value, "dtype")
    )


def _torch_dtype_label(value: object) -> str | None:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return None
    return _dtype_name(dtype)


def _validate_torch_dtype(value: object, *, name: str) -> None:
    label = _torch_dtype_label(value)
    if label is None or label in _ACCEPTED_DTYPES:
        return
    canonical = _UNSUPPORTED_FLOAT_DTYPES.get(label)
    if canonical is not None:
        raise not_implemented_error(
            name,
            f"torch tensor dtype '{canonical}' is recognized but not supported in stage 1; "
            f"only '{SUPPORTED_DTYPE}' is supported",
        )
    raise value_error(
        name,
        f"torch tensor dtype '{label}' is not supported; stage 1 accepts '{SUPPORTED_DTYPE}' only",
    )


def _torch_device_label(value: object) -> str | None:
    device = getattr(value, "device", None)
    if device is None:
        return None
    if isinstance(device, str):
        return device
    kind = getattr(device, "type", None)
    if isinstance(kind, str):
        index = getattr(device, "index", None)
        if index is not None:
            return f"{kind}:{index}"
        return kind
    return str(device)


def _check_torch_input_policy(value: object, *, name: str) -> None:
    if bool(getattr(value, "requires_grad", False)):
        raise not_implemented_error(
            name,
            "torch tensors with requires_grad=True are not supported; autograd is not "
            "implemented and gradients are never silently detached",
        )
    device_label = _torch_device_label(value)
    if device_label is not None:
        kind = device_label.strip().lower().partition(":")[0]
        if kind != "cpu":
            raise runtime_error(
                name,
                f"torch tensor is on device '{device_label}', but stage 1 only supports CPU "
                "torch tensors; refusing any implicit transfer or CPU fallback",
            )


def _detach_torch_tensor(value: object, *, name: str) -> Any:
    detach = getattr(value, "detach", None)
    if not callable(detach):
        raise value_error(name, "torch tensor does not provide detach()")
    try:
        return detach()
    except (TypeError, RuntimeError) as error:
        raise value_error(name, f"could not detach torch tensor: {error}") from error


def _torch_contiguous(value: object) -> Any:
    contiguous = getattr(value, "contiguous", None)
    if callable(contiguous):
        return contiguous()
    return value


def _normalize_numpy_array(data: object, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(data)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(name, f"could not convert input to a numeric array: {error}") from error
    if array.dtype.kind not in ("i", "u", "f"):
        raise value_error(name, f"expected a real numeric array, got dtype {array.dtype}")
    try:
        array = np.ascontiguousarray(array, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(name, f"could not cast input to float32: {error}") from error
    if not bool(np.isfinite(array).all()):
        raise value_error(name, "contains a non-finite value")
    return array


def as_numpy(data: object, *, name: str = "tensor") -> np.ndarray:
    """Return a finite, contiguous float32 numpy array; torch stays opt-in."""
    if is_torch_tensor(data):
        _check_torch_input_policy(data, name=name)
        _validate_torch_dtype(data, name=name)
        detached = _detach_torch_tensor(data, name=name)
        numpy_method = getattr(detached, "numpy", None)
        if callable(numpy_method):
            try:
                array = numpy_method()
            except (TypeError, RuntimeError) as error:
                raise value_error(
                    name, f"could not convert torch tensor to numpy: {error}"
                ) from error
        else:
            array = detached
        return _normalize_numpy_array(array, name=name)
    return _normalize_numpy_array(data, name=name)


def to_numpy(data: object, *, name: str = "tensor") -> np.ndarray:
    """Alias of :func:`as_numpy` for type ``.to_numpy()`` methods."""
    return as_numpy(data, name=name)


def _torch_from_numpy(torch: Any, array: np.ndarray, *, name: str) -> Any:
    from_numpy = getattr(torch, "from_numpy", None)
    if callable(from_numpy):
        try:
            return from_numpy(array)
        except (TypeError, RuntimeError) as error:
            raise value_error(
                name, f"could not build torch tensor from numpy array: {error}"
            ) from error
    as_tensor = getattr(torch, "as_tensor", None)
    if callable(as_tensor):
        try:
            return as_tensor(array)
        except (TypeError, RuntimeError) as error:
            raise value_error(
                name, f"could not build torch tensor from numpy array: {error}"
            ) from error
    raise import_error(name, "the loaded torch module does not expose from_numpy or as_tensor")


def _torch_cast(torch: Any, tensor: Any, dtype_name: str, *, name: str) -> Any:
    target_dtype = getattr(torch, dtype_name, None)
    to_method = getattr(tensor, "to", None)
    if callable(to_method) and target_dtype is not None:
        try:
            return to_method(dtype=target_dtype)
        except (TypeError, RuntimeError) as error:
            raise value_error(name, f"could not cast torch tensor to {dtype_name}: {error}") from error
    return tensor


def as_torch(
    data: object,
    *,
    device: object = "cpu",
    dtype: object = SUPPORTED_DTYPE,
    name: str = "tensor",
) -> Any:
    """Return a CPU-reference float32 torch tensor; torch must already be loaded."""
    normalize_device(device, context="device")
    normalize_dtype(dtype, context="dtype")
    torch = require_torch(name)
    if is_torch_tensor(data):
        _check_torch_input_policy(data, name=name)
        _validate_torch_dtype(data, name=name)
        detached = _detach_torch_tensor(data, name=name)
        return _torch_contiguous(detached)
    array = as_numpy(data, name=name)
    return _torch_from_numpy(torch, array, name=name)


def to_torch(
    data: object,
    *,
    device: object = "cpu",
    dtype: object = SUPPORTED_DTYPE,
    name: str = "tensor",
) -> Any:
    """Alias of :func:`as_torch` for type ``.to_torch()`` methods."""
    return as_torch(data, device=device, dtype=dtype, name=name)


def as_torch_int8(data: object, *, device: object = "cpu", name: str = "tensor") -> Any:
    """Return an int8 CPU-reference torch tensor after stage-1 input checks."""
    normalize_device(device, context="device")
    torch = require_torch(name)
    if is_torch_tensor(data):
        _check_torch_input_policy(data, name=name)
        tensor = _torch_contiguous(_detach_torch_tensor(data, name=name))
    else:
        array = as_numpy(data, name=name)
        tensor = _torch_from_numpy(torch, array, name=name)
    return _torch_cast(torch, tensor, "int8", name=name)


def to_backend(
    data: object,
    *,
    backend: object = "numpy",
    device: object = "cpu",
    dtype: object = SUPPORTED_DTYPE,
    name: str = "tensor",
) -> Any:
    """Convert input to the requested ``numpy`` or ``torch`` tensor backend."""
    normalized = normalize_tensor_backend(backend)
    normalize_device(device, context="device")
    normalize_dtype(dtype, context="dtype")
    if normalized == "numpy":
        return as_numpy(data, name=name)
    return as_torch(data, device=device, dtype=dtype, name=name)


def _device_identity(value: object) -> tuple[str, int]:
    if isinstance(value, str):
        text = value.strip().lower()
        kind, separator, index_text = text.partition(":")
        if kind not in _KNOWN_DEVICE_KINDS:
            raise value_error("device", f"unknown device kind '{kind}' in '{value}'")
        if separator:
            if not index_text.isdigit():
                raise value_error("device", f"invalid device index in '{value}'")
            return kind, int(index_text)
        return kind, 0
    kind = getattr(value, "type", None)
    if isinstance(kind, str):
        index = getattr(value, "index", None)
        if index is None:
            index = 0
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise value_error("device", f"invalid device index {index!r} on {value!r}")
        kind_text = kind.strip().lower()
        if kind_text not in _KNOWN_DEVICE_KINDS:
            raise value_error("device", f"unknown device kind '{kind}'")
        return kind_text, index
    raise value_error("device", f"expected a device label or torch.device, got {value!r}")


def same_device(left: object, right: object) -> bool:
    """Compare device labels or torch.device-like objects; missing index is 0."""
    return _device_identity(left) == _device_identity(right)
