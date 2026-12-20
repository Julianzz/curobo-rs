# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Logging helpers for curobo_py backed by the Rust ``curobo_core::Logger``.

Records are rendered by Rust and written to ``sys.stderr``. The module keeps
the Python package's writable logger thresholds; traceback extras accepted by
``logging.Logger`` are not rendered in stage 1.
"""

from __future__ import annotations

import sys
from typing import NoReturn, Type

from . import _native

__all__ = [
    "log_and_raise",
    "log_debug",
    "log_info",
    "log_warn",
    "setup_logger",
]

_LEVELS = {
    "debug": "debug",
    "info": "info",
    "warn": "warn",
    "warning": "warn",
    "error": "error",
}
_ALLOWED_KWARGS = frozenset({"exc_info", "stack_info", "stacklevel", "extra"})
_default_level = "warn"
_root_configured = False
_logger_levels: dict[str, str] = {}


def setup_logger(level="warning", logger_name: str = "curobo"):
    """Set the log level for ``logger_name`` and the default level for loggers."""
    normalized = _LEVELS.get(level) if isinstance(level, str) else None
    if normalized is None:
        raise ValueError("Log level should be one of [info,debug, warn, error]")
    global _default_level, _root_configured
    if not _root_configured:
        _default_level = normalized
        _root_configured = True
    _logger_levels[logger_name] = normalized


def _emit(level: str, txt: str, logger_name: str, args: tuple, kwargs: dict) -> None:
    for key in kwargs:
        if key not in _ALLOWED_KWARGS:
            raise TypeError(f"log helper got an unexpected keyword argument '{key}'")
    message = str(txt)
    if args:
        message = message % args
    lines = _native.log_message(
        level,
        _logger_levels.get(logger_name, _default_level),
        str(logger_name),
        message,
    )
    for line in lines:
        print(line, file=sys.stderr)


def log_warn(txt: str, logger_name: str = "curobo", *args, **kwargs):
    """Log a warning message."""
    _emit("warn", txt, logger_name, args, kwargs)


def log_debug(txt: str, logger_name: str = "curobo", *args, **kwargs):
    """Log a debug message."""
    _emit("debug", txt, logger_name, args, kwargs)


def log_info(txt: str, logger_name: str = "curobo", *args, **kwargs):
    """Log an info message."""
    _emit("info", txt, logger_name, args, kwargs)


def log_and_raise(
    txt: str,
    logger_name: str = "curobo",
    exc_info=True,
    stack_info=False,
    stacklevel: int = 2,
    *args,
    exception_type: Type[Exception] = ValueError,
    **kwargs,
) -> NoReturn:
    """Log an error and raise ``exception_type`` with ``txt``."""
    _emit("error", txt, logger_name, args, kwargs)
    raise exception_type(txt)
