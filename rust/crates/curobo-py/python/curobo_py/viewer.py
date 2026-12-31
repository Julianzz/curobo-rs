# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""USD scene export and lazy viser visualization wrapper for curobo_py.

``UsdWriter`` serializes ``ViewerScene`` data to USDA text through
``curobo-viewer`` and never imports usd-core. The cuRobo usd-core
stage/animation methods raise ``NotImplementedError``. ``ViserVisualizer``
imports viser lazily and raises ``ImportError`` naming viser only when viser
is missing.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar, Tuple

from . import _native
from ._errors import import_error, not_implemented_error, value_error

__all__ = ["ViserVisualizer", "UsdWriter"]

ViewerPose = _native.ViewerPose
ViewerScene = _native.ViewerScene
ViewerSceneBuilder = _native.ViewerSceneBuilder

_USD_CORE_ONLY_REASON = (
    "requires usd-core stage/animation behavior; curobo_py.viewer.UsdWriter only "
    "serializes ViewerScene data to USDA text via curobo-viewer and never imports usd-core"
)

_USD_CORE_ONLY_METHODS: Tuple[str, ...] = (
    "create_stage",
    "add_subroot",
    "load_stage_from_file",
    "load_stage",
    "get_pose",
    "get_obstacles_from_stage",
    "add_world_to_stage",
    "get_prim_from_obstacle",
    "add_cuboid_to_stage",
    "add_cylinder_to_stage",
    "add_sphere_to_stage",
    "add_mesh_to_stage",
    "get_obstacle_from_prim",
    "write_stage_to_file",
    "create_animation",
    "create_obstacle_animation",
    "create_linkpose_robot_animation",
    "add_material",
    "save",
    "write_trajectory_animation",
    "load_robot",
    "write_trajectory_animation_with_robot_usd",
    "create_grid_usd",
    "load_robot_usd",
    "get_robot_prims",
    "update_robot_joint_state",
)


class _UsdWriter:
    """USDA-text writer over ``curobo-viewer::UsdWriter``."""

    _usd_core_only_methods: ClassVar[Tuple[str, ...]] = _USD_CORE_ONLY_METHODS

    def __init__(self, use_float: bool = True) -> None:
        if not isinstance(use_float, bool):
            raise value_error(
                "UsdWriter", f"use_float must be a bool, got {use_float!r}"
            )
        self._writer = _native.UsdWriter()
        self.use_float = use_float

    @classmethod
    def new(cls, use_float: bool = True) -> "_UsdWriter":
        """Create a writer with the default USDA schema."""
        return cls(use_float=use_float)

    def to_usda(self, scene: ViewerScene) -> str:
        """Serialize a ``ViewerScene`` to USDA text."""
        if not isinstance(scene, ViewerScene):
            raise value_error(
                "UsdWriter.to_usda",
                f"scene must be a ViewerScene, got {type(scene).__name__}",
            )
        return self._writer.to_usda(scene)

    def write_file(self, scene: ViewerScene, path: Any) -> None:
        """Write USDA text for a ``ViewerScene`` to ``path``."""
        if not isinstance(scene, ViewerScene):
            raise value_error(
                "UsdWriter.write_file",
                f"scene must be a ViewerScene, got {type(scene).__name__}",
            )
        try:
            location = os.fspath(path)
        except TypeError as exc:
            raise value_error(
                "UsdWriter.write_file",
                f"path must be path-like, got {type(path).__name__}",
            ) from exc
        self._writer.write_file(scene, location)

    def create_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.create_stage", _USD_CORE_ONLY_REASON)

    def add_subroot(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.add_subroot", _USD_CORE_ONLY_REASON)

    def load_stage_from_file(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.load_stage_from_file", _USD_CORE_ONLY_REASON
        )

    def load_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.load_stage", _USD_CORE_ONLY_REASON)

    def get_pose(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.get_pose", _USD_CORE_ONLY_REASON)

    def get_obstacles_from_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.get_obstacles_from_stage", _USD_CORE_ONLY_REASON
        )

    def add_world_to_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.add_world_to_stage", _USD_CORE_ONLY_REASON
        )

    def get_prim_from_obstacle(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.get_prim_from_obstacle", _USD_CORE_ONLY_REASON
        )

    def add_cuboid_to_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.add_cuboid_to_stage", _USD_CORE_ONLY_REASON
        )

    def add_cylinder_to_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.add_cylinder_to_stage", _USD_CORE_ONLY_REASON
        )

    def add_sphere_to_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.add_sphere_to_stage", _USD_CORE_ONLY_REASON
        )

    def add_mesh_to_stage(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.add_mesh_to_stage", _USD_CORE_ONLY_REASON)

    def get_obstacle_from_prim(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.get_obstacle_from_prim", _USD_CORE_ONLY_REASON
        )

    def write_stage_to_file(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.write_stage_to_file", _USD_CORE_ONLY_REASON
        )

    def create_animation(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.create_animation", _USD_CORE_ONLY_REASON
        )

    def create_obstacle_animation(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.create_obstacle_animation", _USD_CORE_ONLY_REASON
        )

    def create_linkpose_robot_animation(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.create_linkpose_robot_animation", _USD_CORE_ONLY_REASON
        )

    def add_material(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.add_material", _USD_CORE_ONLY_REASON)

    def save(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.save", _USD_CORE_ONLY_REASON)

    def write_trajectory_animation(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.write_trajectory_animation", _USD_CORE_ONLY_REASON
        )

    def load_robot(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.load_robot", _USD_CORE_ONLY_REASON)

    def write_trajectory_animation_with_robot_usd(
        self, *args: Any, **kwargs: Any
    ) -> Any:
        raise not_implemented_error(
            "UsdWriter.write_trajectory_animation_with_robot_usd",
            _USD_CORE_ONLY_REASON,
        )

    def create_grid_usd(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.create_grid_usd", _USD_CORE_ONLY_REASON)

    def load_robot_usd(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.load_robot_usd", _USD_CORE_ONLY_REASON)

    def get_robot_prims(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error("UsdWriter.get_robot_prims", _USD_CORE_ONLY_REASON)

    def update_robot_joint_state(self, *args: Any, **kwargs: Any) -> Any:
        raise not_implemented_error(
            "UsdWriter.update_robot_joint_state", _USD_CORE_ONLY_REASON
        )


def UsdWriter(*args: Any, **kwargs: Any) -> _UsdWriter:
    """Create a USDA-text writer backed by ``curobo-viewer``.

    Accepts the cuRobo wrapper's ``use_float`` option; usd-core is never
    imported and usd-core-only methods raise ``NotImplementedError``.
    """
    return _UsdWriter(*args, **kwargs)


def ViserVisualizer(*args: Any, **kwargs: Any) -> Any:
    """Create a Viser visualizer when the optional ``viser`` package is installed.

    Imports viser lazily and raises ``ImportError`` naming viser only when viser
    is missing. Interactive viser visualization is not implemented in curobo_py.
    """
    try:
        import viser  # noqa: F401
    except ImportError as exc:
        raise import_error(
            "ViserVisualizer",
            "Viser not installed. Install with: pip install viser",
        ) from exc
    _ = (args, kwargs)
    raise not_implemented_error(
        "ViserVisualizer",
        "interactive viser visualization is not implemented in curobo_py; "
        "curobo_py.viewer only supports USDA export through UsdWriter",
    )
