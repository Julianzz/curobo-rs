# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundled configuration helpers and external asset resolution for cuRobo.

Configuration YAML files are bundled inside this package under ``configs/`` and
synced from ``curobo/content/configs`` by
``rust/crates/curobo-py/scripts/sync_content_configs.py``.
``configs_manifest.sha256`` next to this file records the SHA-256 digest of
every bundled config file for drift checks.

Large assets (URDFs, meshes, and world assets; about 83 MB) are NOT bundled in
the wheel. Asset resolution is external and follows this priority order in
``_resolve_assets_path(assets_root)``:

1. an explicit ``assets_root`` path, when provided by the caller;
2. an installed ``nvidia-curobo`` distribution, located through
   ``importlib.metadata`` without importing ``curobo`` (so the optional
   ``curobo`` compatibility shim is never mistaken for the real distribution);
3. the ``CUROBO_CONTENT_ROOT`` environment variable, which must point to a
   directory that contains an ``assets/`` directory.

If none of those yields an assets directory, a clear ``FileNotFoundError``
names both remedies: install ``nvidia-curobo`` or set ``CUROBO_CONTENT_ROOT``
to a content directory containing ``assets/``.

Invariant: ``get_content_root()`` returns this package's content directory,
while ``get_assets_path()`` resolves external assets and therefore is never
``get_content_root() / "assets"``; this package ships no ``assets/`` directory.
"""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import List

__all__ = [
    "get_content_root",
    "get_assets_path",
    "get_configs_path",
    "get_robot_configs_path",
    "get_task_configs_path",
    "get_scene_configs_path",
    "list_available_robots",
    "get_robot_path",
]

_ASSETS_DIRNAME = "assets"
_DISTRIBUTION_NAME = "nvidia-curobo"
_CONTENT_ROOT_ENV = "CUROBO_CONTENT_ROOT"
_ROBOT_CONFIG_SUFFIXES = (".yml", ".yaml")

_CONTENT_ROOT = Path(__file__).parent
_CONFIGS_PATH = _CONTENT_ROOT / "configs"
_ROBOT_CONFIGS_PATH = _CONFIGS_PATH / "robot"
_TASK_CONFIGS_PATH = _CONFIGS_PATH / "task"
_SCENE_CONFIGS_PATH = _CONFIGS_PATH / "scene"


def get_content_root() -> Path:
    """Get the root directory of the bundled content package.

    Returns:
        Path: Absolute path to this package's content directory.
    """
    return _CONTENT_ROOT


def _find_distribution_assets() -> Path | None:
    """Locate assets inside an installed nvidia-curobo distribution via metadata."""
    try:
        distribution = importlib.metadata.distribution(_DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None
    candidate = Path(distribution.locate_file("curobo/content/assets"))
    if candidate.is_dir():
        return candidate.resolve()
    return None


def _resolve_assets_path(assets_root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve external assets in priority order.

    Priority is explicit ``assets_root``, then an installed ``nvidia-curobo``
    distribution found via ``importlib.metadata`` (never importing ``curobo``),
    then ``CUROBO_CONTENT_ROOT`` (which must contain ``assets/``).

    Args:
        assets_root: Optional explicit path to the external assets directory.

    Returns:
        Path: Resolved absolute path to an existing assets directory.

    Raises:
        FileNotFoundError: If the explicit path is invalid or no assets source
            resolves; the final error names both CUROBO_CONTENT_ROOT and
            nvidia-curobo.
    """
    if assets_root is not None:
        explicit = Path(assets_root).expanduser()
        if not explicit.is_dir():
            raise FileNotFoundError(
                "Explicit cuRobo assets_root path does not exist or is not a directory: "
                f"{explicit}"
            )
        return explicit.resolve()

    distribution_assets = _find_distribution_assets()
    if distribution_assets is not None:
        return distribution_assets

    env_root = os.environ.get(_CONTENT_ROOT_ENV)
    if env_root:
        candidate = Path(env_root).expanduser() / _ASSETS_DIRNAME
        if candidate.is_dir():
            return candidate.resolve()
        raise FileNotFoundError(
            f"{_CONTENT_ROOT_ENV}={env_root!r} does not contain an 'assets/' directory "
            f"(expected {candidate}). Set {_CONTENT_ROOT_ENV} to a directory that contains "
            f"'assets/' or install the '{_DISTRIBUTION_NAME}' distribution."
        )

    raise FileNotFoundError(
        "Could not locate cuRobo assets (expected an 'assets' directory). "
        f"Set {_CONTENT_ROOT_ENV} to a directory that contains 'assets/' or install the "
        f"'{_DISTRIBUTION_NAME}' distribution; the bundled curobo_py package does not ship assets."
    )


def get_assets_path() -> Path:
    """Get the path to external robot and scene assets (URDFs, meshes, etc.).

    Assets are not bundled with the package. This resolves, in order, an
    installed ``nvidia-curobo`` distribution located via ``importlib.metadata``,
    then ``CUROBO_CONTENT_ROOT`` (which must contain ``assets/``).

    Returns:
        Path: Resolved path to the external assets directory.

    Raises:
        FileNotFoundError: If no assets source resolves; the message names both
            CUROBO_CONTENT_ROOT and nvidia-curobo.
    """
    return _resolve_assets_path()


def get_configs_path() -> Path:
    """Get path to bundled configuration files.

    Returns:
        Path: Path to the bundled configs/ directory.
    """
    return _CONFIGS_PATH


def get_robot_configs_path() -> Path:
    """Get path to bundled robot configuration files.

    Returns:
        Path: Path to the bundled configs/robot/ directory.
    """
    return _ROBOT_CONFIGS_PATH


def get_task_configs_path() -> Path:
    """Get path to bundled task configuration files.

    Returns:
        Path: Path to the bundled configs/task/ directory.
    """
    return _TASK_CONFIGS_PATH


def get_scene_configs_path() -> Path:
    """Get path to bundled scene configuration files.

    Returns:
        Path: Path to the bundled configs/scene/ directory.
    """
    return _SCENE_CONFIGS_PATH


def list_available_robots() -> List[str]:
    """List all bundled robot configuration names without file extensions.

    Returns:
        List[str]: Sorted stems of bundled robot config YAML files.
    """
    robot_configs = get_robot_configs_path()
    if not robot_configs.exists():
        return []

    configs = []
    for path in robot_configs.glob("*.y*ml"):
        configs.append(path.stem)
    return sorted(configs)


def get_robot_path(robot_name: str) -> Path:
    """Resolve a robot configuration name or relative YAML path to its bundled path.

    Both stems (``"franka"``) and YAML filenames (``"franka.yml"``) resolve
    against the bundled robot configs directory. Absolute paths are returned
    unchanged when the file exists.

    Args:
        robot_name: Robot configuration stem or relative YAML filename.

    Returns:
        Path: Path to the robot configuration file.

    Raises:
        ValueError: If ``robot_name`` is empty.
        FileNotFoundError: If no matching configuration exists; the message
            lists available bundled robot names.
    """
    if not isinstance(robot_name, str) or not robot_name.strip():
        raise ValueError("robot_name must be a non-empty string")

    candidate = Path(robot_name)
    if not candidate.is_absolute():
        if candidate.suffix not in _ROBOT_CONFIG_SUFFIXES:
            candidate = candidate.with_name(candidate.name + ".yml")
        candidate = get_robot_configs_path() / candidate
    if candidate.is_file():
        return candidate

    available = list_available_robots()
    raise FileNotFoundError(f"Robot '{robot_name}' not found. Available robots: {available}")
