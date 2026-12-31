# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional ``curobo`` import shim forwarding to the ``curobo_py`` package.

This pure-Python distribution forwards the 23 public ``curobo.*`` modules plus
``curobo.content`` to their ``curobo_py.*`` counterparts and mirrors
``__version__`` from ``curobo_py``. It occupies the ``curobo`` package name and
is therefore mutually exclusive with the ``nvidia-curobo`` distribution: if
``nvidia-curobo`` metadata is installed, importing ``curobo`` raises ImportError.
"""

from __future__ import annotations

import importlib.metadata
import types

_CONFLICTING_DISTRIBUTION = "nvidia-curobo"


def _metadata_error(exc: Exception) -> ImportError:
    """Build the ImportError raised when conflicting metadata cannot be read."""
    return ImportError(
        "The optional 'curobo' compatibility shim could not verify that the "
        f"'{_CONFLICTING_DISTRIBUTION}' distribution is absent because its metadata "
        f"could not be read ({exc}). Both distributions provide the 'curobo' package; "
        f"remove or repair the '{_CONFLICTING_DISTRIBUTION}' installation before "
        "importing 'curobo'."
    )


def _installed_nvidia_curobo_version() -> str | None:
    """Return the installed nvidia-curobo version, or None when it is absent."""
    try:
        distribution = importlib.metadata.distribution(_CONFLICTING_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        raise _metadata_error(exc) from exc
    try:
        version = distribution.version
    except Exception as exc:
        raise _metadata_error(exc) from exc
    return version if isinstance(version, str) else "unknown"


def _check_distribution_conflict() -> None:
    """Raise a clear ImportError when nvidia-curobo is also installed."""
    version = _installed_nvidia_curobo_version()
    if version is None:
        return
    raise ImportError(
        "The optional 'curobo' compatibility shim cannot be used while the "
        f"'{_CONFLICTING_DISTRIBUTION}' distribution is installed (version {version}). "
        "Both distributions provide the 'curobo' package, so they are mutually exclusive. "
        f"Uninstall one of them (for example 'pip uninstall {_CONFLICTING_DISTRIBUTION}' "
        "or 'pip uninstall curobo') or use separate Python environments."
    )


def _import_core() -> types.ModuleType:
    """Import curobo_py or raise a clear ImportError naming the required distribution."""
    try:
        import curobo_py
    except ImportError as exc:
        raise ImportError(
            "The 'curobo' compatibility shim requires the 'curobo-py' distribution, "
            "which is not importable. Install it with 'pip install curobo-py' (or "
            "'pip install curobo') so the shim can forward to curobo_py."
        ) from exc
    return curobo_py


_check_distribution_conflict()
_curobo_py = _import_core()

__version__: str = _curobo_py.__version__
__all__ = ["__version__"]
