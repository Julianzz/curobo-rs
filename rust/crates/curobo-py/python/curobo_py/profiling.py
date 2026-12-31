# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-clock profiling utilities for curobo_py.

``CudaEventTimer`` measures host time through the Rust ``curobo_core`` timer and
never imports torch. CUDA streams are unavailable in stage 1 and are rejected
explicitly; CUDA runtime flags do not disable the host timer.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from . import _native
from ._errors import runtime_error

__all__ = ["CudaEventTimer"]


class CudaEventTimer:
    """Lightweight host-clock timer mirroring ``curobo.profiling.CudaEventTimer``."""

    def __init__(self) -> None:
        self._timer = _native.HostClockTimer()

    @staticmethod
    def _reject_stream(stream: Any) -> None:
        if stream is not None:
            raise runtime_error(
                "CudaEventTimer",
                "CUDA streams are not available in stage 1",
            )

    def start(self, stream: Optional[Any] = None) -> "CudaEventTimer":
        """Start a timing window and return ``self``."""
        self._reject_stream(stream)
        self._timer.start()
        return self

    def checkpoint(self, name: str, stream: Optional[Any] = None) -> "CudaEventTimer":
        """Record a named interval boundary and return ``self``."""
        self._reject_stream(stream)
        if not isinstance(name, str) or not name:
            raise ValueError("checkpoint name must be non-empty")
        self._timer.checkpoint(name)
        return self

    def stop(self, final_interval: Optional[str] = None, stream: Optional[Any] = None) -> float:
        """Stop the timer and return the total elapsed time in seconds."""
        self._reject_stream(stream)
        if final_interval is not None and (
            not isinstance(final_interval, str) or not final_interval
        ):
            raise ValueError("final interval name must be non-empty")
        return float(self._timer.stop(final_interval))

    @property
    def intervals(self) -> Dict[str, float]:
        """Named interval durations in seconds after :meth:`stop`."""
        return dict(self._timer.intervals)
