# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration flags for curobo_py.

The 16 public flags mirror ``curobo.runtime`` as writable module attributes.
Each native call reads the current values into a fresh Rust ``RuntimeFlags``
snapshot; CUDA-named flags are recorded as no-effect in stage 1.
"""

from __future__ import annotations

import sys as _sys
import types as _types
from pathlib import Path as _Path
from typing import Any as _Any

from ._errors import value_error as _value_error

__all__ = [
    "cache_dir",
    "cuda_event_timers",
    "cuda_graph_reset",
    "cuda_graphs",
    "cuda_streams",
    "debug",
    "debug_cuda_compile",
    "debug_cuda_graphs",
    "debug_nan",
    "debug_timers",
    "debug_trajopt",
    "profiler",
    "skip_checks",
    "torch_compile",
    "torch_compile_slow",
    "torch_jit",
]

_FLAG_DEFAULTS = {
    "cache_dir": str(_Path.home() / ".cache" / "curobo"),
    "cuda_event_timers": True,
    "cuda_graph_reset": False,
    "cuda_graphs": True,
    "cuda_streams": True,
    "debug": False,
    "debug_cuda_compile": False,
    "debug_cuda_graphs": False,
    "debug_nan": False,
    "debug_timers": False,
    "debug_trajopt": False,
    "profiler": False,
    "skip_checks": True,
    "torch_compile": True,
    "torch_compile_slow": False,
    "torch_jit": True,
}

_FLAG_NAMES = tuple(__all__)


def _validated(name: str, value: _Any) -> _Any:
    if name == "cache_dir":
        if not isinstance(value, str):
            raise _value_error(
                "runtime.cache_dir",
                f"expected str, got {type(value).__name__}",
            )
        return value
    if not isinstance(value, bool):
        raise _value_error(
            f"runtime.{name}",
            f"expected bool, got {type(value).__name__}",
        )
    return value


class _RuntimeModule(_types.ModuleType):
    def __getattr__(self, name: str) -> _Any:
        values = self.__dict__.get("_flag_values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: _Any) -> None:
        values = self.__dict__.get("_flag_values")
        if values is not None and name in values:
            values[name] = _validated(name, value)
            return
        if name.startswith("_") or values is None:
            super().__setattr__(name, value)
            return
        raise AttributeError(
            f"curobo_py.runtime has no flag {name!r}; assignable flags are "
            + ", ".join(_FLAG_NAMES)
        )

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(_FLAG_NAMES))


_flag_values = dict(_FLAG_DEFAULTS)
_sys.modules[__name__].__class__ = _RuntimeModule
