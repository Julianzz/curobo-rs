# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Error constructors for the curobo_py Python boundary.

The Python facade uses four built-in exception types: ``ValueError`` for
malformed values, ``ImportError`` for missing optional dependencies,
``NotImplementedError`` for unsupported stage-1 behavior such as autograd, and
``RuntimeError`` for unavailable devices. Legacy ``Robot`` calls keep
``TypeError`` for non-numeric input. Engine/Rust error text is interpolated
verbatim so existing diagnostics survive translation.
"""

from __future__ import annotations

__all__ = [
    "import_error",
    "message",
    "not_implemented_error",
    "runtime_error",
    "type_error",
    "value_error",
    "wrap_rust_error",
]


def message(context: str, detail: object) -> str:
    """Format a ``curobo_py`` error message, preserving ``detail`` verbatim."""
    return f"curobo_py: {context}: {detail}"


def value_error(context: str, detail: object) -> ValueError:
    """Build a :class:`ValueError` with the shared curobo_py context prefix."""
    return ValueError(message(context, detail))


def type_error(context: str, detail: object) -> TypeError:
    """Build a :class:`TypeError` for legacy numeric-string compatibility paths."""
    return TypeError(message(context, detail))


def import_error(context: str, detail: object) -> ImportError:
    """Build an :class:`ImportError` for a missing optional dependency or API."""
    return ImportError(message(context, detail))


def not_implemented_error(context: str, detail: object) -> NotImplementedError:
    """Build a :class:`NotImplementedError` for behavior outside stage 1."""
    return NotImplementedError(message(context, detail))


def runtime_error(context: str, detail: object) -> RuntimeError:
    """Build a :class:`RuntimeError` for an unavailable runtime capability."""
    return RuntimeError(message(context, detail))


def wrap_rust_error(
    error: BaseException,
    *,
    context: str | None = None,
    error_type: type[Exception] | None = None,
) -> Exception:
    """Return an exception that keeps the Rust error text unchanged."""
    detail = str(error)
    text = detail if context is None else message(context, detail)
    exception_type = type(error) if error_type is None else error_type
    if not isinstance(exception_type, type) or not issubclass(exception_type, Exception):
        raise TypeError("error_type must be an Exception subclass")
    return exception_type(text)
