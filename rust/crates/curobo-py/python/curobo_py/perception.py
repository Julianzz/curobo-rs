# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Perception configuration, depth filter, segmenter, semantic filter and robot mesh."""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as _SimpleNamespace
from typing import Any, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy, normalize_device, normalize_dtype
from ._errors import (
    import_error,
    not_implemented_error,
    type_error,
    value_error,
)
from .config_io import write_yaml
from .content import get_assets_path, get_robot_path
from .types import (
    CameraObservation,
    DeviceCfg,
    JointState,
    KinematicsState,
    LidarObservation,
    Pose,
    ToolPose,
)

__all__ = [
    "DetectorCfg",
    "FilterDepth",
    "Mapper",
    "MapperCfg",
    "MatchedVoxels",
    "OccupiedPoints",
    "OccupiedVoxels",
    "PoseDetector",
    "RenderedFeatures",
    "RobotMesh",
    "RobotSegmenter",
    "SDFDetectorCfg",
    "SDFPoseDetector",
    "SemanticFilter",
]

_REFERENCE_BLOCK_SIZE = 8
_MIN_VOXEL_FLOOR = 10_000 * _REFERENCE_BLOCK_SIZE**3
_MAX_POOL_IDX = 33_554_430
_BLOCK_SIZE_MAX = 32
_SUPPORTED_BLOCK_SIZES = (1, 2, 4, 8, 16, 32)
_FEATURE_INTEGRATION_KERNEL_MODES = ("auto", "grouped", "tiled")
_SEEDING_METHODS = ("scatter", "gather")
_EDT_SOLVERS = ("jfa", "pba")

_MAPPER_CFG_FIELD_MAP: dict[str, str] = {
    "extent_meters_xyz": "StorageConfig.grid_shape (ceil(extent / voxel_size), nz-ny-nx)",
    "voxel_size": "StorageConfig.voxel_size",
    "esdf_voxel_size": "EsdfConfig.voxel_size",
    "extent_esdf_meters_xyz": "EsdfConfig.grid_shape/origin (derived from extent)",
    "grid_center": "StorageConfig.grid_center + EsdfConfig.origin",
    "truncation_distance": "StorageConfig.truncation_distance",
    "minimum_tsdf_weight": "StorageConfig.minimum_tsdf_weight",
    "depth_minimum_distance": "IntegratorConfig.depth_min",
    "depth_maximum_distance": "IntegratorConfig.depth_max",
    "decay_factor": "MapperConfig.time_decay",
    "frustum_decay_factor": "MapperConfig.frustum_decay",
    "block_size": "StorageConfig.block_size",
    "hash_load_factor": "StorageConfig.hash_load_factor",
    "roughness": "MeshExtractionConfig / TSDF max-block heuristic (T28)",
    "seeding_method": "EsdfConfig seeding policy (gather ported; scatter divergent, T28)",
    "edt_solver": "EsdfConfig EDT solver (Rust 1+JFA+2; pba divergent, T28)",
    "enable_static": "StorageConfig.enable_static",
    "num_cameras": "CameraObservation capacity hint (per-call observations)",
    "image_height": "CameraObservation height hint (validated at construction)",
    "image_width": "CameraObservation width hint (validated at construction)",
    "lidar_num_sensors": "LidarObservation capacity hint (per-call observations)",
    "lidar_image_height": "LidarObservation height hint (validated at construction)",
    "lidar_image_width": "LidarObservation width hint (validated at construction)",
    "lidar_linear_interpolation_max_allowable_difference_vox": (
        "IntegratorConfig.lidar_linear_interpolation_max_difference_vox"
    ),
    "lidar_nearest_interpolation_max_allowable_dist_to_ray_vox": (
        "IntegratorConfig.lidar_nearest_max_distance_to_ray_vox"
    ),
    "max_visible_blocks_per_integration": "IntegratorConfig.max_visible_blocks",
    "device": "Device selection (T6 CPU/Metal policy; T3 approved default cpu)",
    "max_blocks_override": "StorageConfig.max_blocks",
}

_FILTER_DEPTH_CONFIG_FIELD_MAP: dict[str, str] = {
    "depth_minimum_distance": "curobo-perception FilterDepthConfig.depth_minimum_distance",
    "depth_maximum_distance": "curobo-perception FilterDepthConfig.depth_maximum_distance",
    "flying_pixel_threshold": "curobo-perception FilterDepthConfig.flying_pixel_threshold",
    "bilateral_kernel_size": "curobo-perception FilterDepthConfig.bilateral_kernel_size",
    "bilateral_sigma_spatial": "curobo-perception FilterDepthConfig.bilateral_sigma_spatial",
    "bilateral_sigma_depth": "curobo-perception FilterDepthConfig.bilateral_sigma_depth",
}


def _raise_unsupported(field: str, reason: str) -> None:
    raise not_implemented_error(
        f"MapperCfg.{field}",
        f"{reason}; the stage-1 Rust mapper configuration does not map this "
        "field (see api_contract_registry.json / T28 gap record)",
    )


def _plain_int(value: Any, name: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise value_error(
            f"MapperCfg.{name}",
            f"must be a plain int >= {minimum}, got {type(value).__name__} ({value!r})",
        )
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"in [{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise value_error(
            f"MapperCfg.{name}", f"must be {bound}, got {value!r}"
        )
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise value_error(
            f"MapperCfg.{name}", f"must be positive and finite, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise value_error(
            f"MapperCfg.{name}", f"must be positive and finite, got {value!r}"
        )
    return number


def _validate_extent(value: Any, label: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise value_error(
            label,
            f"{label} must be positive: {value!r}",
        )
    try:
        items = tuple(value)
    except TypeError as exc:
        raise value_error(label, f"{label} must be positive: {value!r}") from exc
    if len(items) != 3:
        raise value_error(
            label,
            f"{label} must be a 3-tuple of positive finite floats, got {value!r}",
        )
    coordinates: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise value_error(label, f"{label} must be positive: {value!r}")
        number = float(item)
        if not math.isfinite(number) or number <= 0.0:
            raise value_error(label, f"{label} must be positive: {value!r}")
        coordinates.append(number)
    return (coordinates[0], coordinates[1], coordinates[2])


def _calculate_tsdf_max_blocks(
    grid_shape: Tuple[int, int, int],
    voxel_size: float,
    block_size: int,
    truncation_dist: float,
    roughness: float,
) -> int:
    block_size_meters = voxel_size * block_size
    nz, ny, nx = grid_shape
    bx = nx / block_size
    by = ny / block_size
    bz = nz / block_size
    surface_area_blocks = 2.0 * (bx * by + bx * bz + by * bz)
    thickness_factor = math.ceil((2.0 * truncation_dist) / block_size_meters) + 1
    max_blocks = int(surface_area_blocks * thickness_factor * roughness)
    voxels_per_block = block_size**3
    min_blocks = max(1, _MIN_VOXEL_FLOOR // voxels_per_block)
    max_blocks = max(min_blocks, max_blocks)
    if max_blocks > _MAX_POOL_IDX:
        max_blocks = _MAX_POOL_IDX
    return max_blocks


@dataclass
class MapperCfg:
    """Configuration for volumetric mapping."""

    #: Physical extent (x, y, z) of voxel bounds in meters.
    extent_meters_xyz: Tuple[float, float, float]
    #: Voxel edge length in meters.
    voxel_size: float = 0.005
    #: ESDF voxel edge length in meters.
    esdf_voxel_size: float = 0.05
    #: Optional explicit ESDF extent in meters.
    extent_esdf_meters_xyz: Optional[Tuple[float, float, float]] = None
    #: World coordinate at the grid center; defaults to the origin.
    grid_center: Optional[Any] = None
    #: TSDF truncation distance in meters.
    truncation_distance: float = 0.04
    #: Minimum weight to consider a voxel as observed.
    minimum_tsdf_weight: float = 0.1
    #: Minimum valid depth in meters.
    depth_minimum_distance: float = 0.1
    #: Maximum valid depth in meters.
    depth_maximum_distance: float = 10.0
    #: Weight decay applied to every voxel each frame.
    decay_factor: float = 1.0
    #: Additional decay for in-view voxels.
    frustum_decay_factor: float = 1.0
    #: Voxels per block edge: 1 or a power of 2 in [2, 32].
    block_size: int = 8
    #: Target hash table load factor.
    hash_load_factor: float = 0.5
    #: Surface-area heuristic roughness multiplier.
    roughness: float = 3.0
    #: Number of RGBW control points per block edge.
    color_grid_size: int = 1
    #: ESDF surface seeding strategy.
    seeding_method: str = "gather"
    #: ESDF distance transform solver.
    edt_solver: str = "pba"
    #: Allocate and track the static obstacle channel.
    enable_static: bool = False
    #: Static obstacle RGB color.
    static_obstacle_color: Tuple[int, int, int] = (20, 20, 20)
    #: Number of cameras expected by the mapper.
    num_cameras: int = 1
    #: Camera image height in pixels.
    image_height: Optional[int] = None
    #: Camera image width in pixels.
    image_width: Optional[int] = None
    #: Number of RGB cameras used by projective texture export.
    texture_num_cameras: Optional[int] = None
    #: RGB texture camera image height in pixels.
    texture_camera_image_height: Optional[int] = None
    #: RGB texture camera image width in pixels.
    texture_camera_image_width: Optional[int] = None
    #: Number of batched LiDAR range images.
    lidar_num_sensors: int = 0
    #: LiDAR range-image height.
    lidar_image_height: Optional[int] = None
    #: LiDAR range-image width.
    lidar_image_width: Optional[int] = None
    #: Compile-time LiDAR feature-grid height.
    lidar_feature_grid_height: Optional[int] = None
    #: Compile-time LiDAR feature-grid width.
    lidar_feature_grid_width: Optional[int] = None
    #: LiDAR bilinear range interpolation discontinuity guard in voxels.
    lidar_linear_interpolation_max_allowable_difference_vox: float = 2.0
    #: LiDAR nearest fallback max distance-to-ray guard in voxels.
    lidar_nearest_interpolation_max_allowable_dist_to_ray_vox: float = 0.5
    #: Maximum visible blocks one LiDAR integration frame may process.
    max_visible_blocks_per_lidar_integration: Optional[int] = None
    #: Maximum LiDAR support pixels stored per visible block.
    max_support_pixels_per_block_lidar: int = 8
    #: Per-block feature channel dimensionality.
    feature_dim: int = 0
    #: Number of feature control points per block edge.
    feature_block_grid_size: int = 1
    #: Number of categorical instance cells per block edge.
    instance_grid_size: int = 0
    #: Compile-time feature-grid height.
    feature_grid_height: Optional[int] = None
    #: Compile-time feature-grid width.
    feature_grid_width: Optional[int] = None
    #: Maximum visible blocks one integration frame may process.
    max_visible_blocks_per_integration: Optional[int] = None
    #: Maximum camera support pixels stored per visible block.
    max_support_pixels_per_block_camera: int = 8
    #: Adjacent feature channels accumulated by one kernel thread.
    feature_channels_per_thread: int = 8
    #: Compile-time cap for feature channels per tiled CTA.
    max_feature_tile_channels: int = 4096
    #: Feature integration launch policy.
    feature_integration_kernel: str = "auto"
    #: Record per-kernel integration timings.
    profile_integration_kernel_timings: bool = False
    #: Upper bound on each RGB or feature-grid accumulator weight.
    accumulator_w_max: float = 1000.0
    #: Device label (T3 approved override: CPU reference default).
    device: str = "cpu"
    #: Explicit block-pool capacity; None keeps the heuristic.
    max_blocks_override: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate configuration values at call time."""
        if isinstance(self.color_grid_size, bool) or not isinstance(
            self.color_grid_size, int
        ) or self.color_grid_size != 1:
            _raise_unsupported(
                "color_grid_size",
                "no Rust StorageConfig color control-point grid field",
            )
        if not isinstance(self.static_obstacle_color, (tuple, list)) or tuple(
            self.static_obstacle_color
        ) != (20, 20, 20):
            _raise_unsupported(
                "static_obstacle_color",
                "no Rust StorageConfig static-obstacle color field",
            )
        if self.texture_num_cameras is not None:
            _raise_unsupported(
                "texture_num_cameras",
                "no Rust MapperConfig texture-camera capacity field",
            )
        if self.texture_camera_image_height is not None:
            _raise_unsupported(
                "texture_camera_image_height",
                "no Rust MapperConfig texture image height field",
            )
        if self.texture_camera_image_width is not None:
            _raise_unsupported(
                "texture_camera_image_width",
                "no Rust MapperConfig texture image width field",
            )
        if self.lidar_feature_grid_height is not None:
            _raise_unsupported(
                "lidar_feature_grid_height",
                "compile-time LiDAR feature grid belongs to the disabled feature channel",
            )
        if self.lidar_feature_grid_width is not None:
            _raise_unsupported(
                "lidar_feature_grid_width",
                "compile-time LiDAR feature grid belongs to the disabled feature channel",
            )
        if self.max_visible_blocks_per_lidar_integration is not None:
            _raise_unsupported(
                "max_visible_blocks_per_lidar_integration",
                "no separate Rust LiDAR visible-block cap in IntegratorConfig",
            )
        if isinstance(self.max_support_pixels_per_block_lidar, bool) or not isinstance(
            self.max_support_pixels_per_block_lidar, int
        ) or self.max_support_pixels_per_block_lidar != 8:
            _raise_unsupported(
                "max_support_pixels_per_block_lidar",
                "no Rust per-block LiDAR support-pixel cap",
            )
        if isinstance(self.feature_dim, bool) or not isinstance(self.feature_dim, int) or self.feature_dim != 0:
            _raise_unsupported(
                "feature_dim",
                "per-block feature channels are pinned disabled in Rust",
            )
        if isinstance(self.feature_block_grid_size, bool) or not isinstance(
            self.feature_block_grid_size, int
        ) or self.feature_block_grid_size != 1:
            _raise_unsupported(
                "feature_block_grid_size",
                "feature block grid belongs to the disabled feature channel",
            )
        if isinstance(self.instance_grid_size, bool) or not isinstance(
            self.instance_grid_size, int
        ) or self.instance_grid_size != 0:
            _raise_unsupported(
                "instance_grid_size",
                "packed instance ownership grid is not in Rust",
            )
        if self.feature_grid_height is not None:
            _raise_unsupported(
                "feature_grid_height",
                "compile-time feature grid height belongs to the disabled feature channel",
            )
        if self.feature_grid_width is not None:
            _raise_unsupported(
                "feature_grid_width",
                "compile-time feature grid width belongs to the disabled feature channel",
            )
        if isinstance(self.max_support_pixels_per_block_camera, bool) or not isinstance(
            self.max_support_pixels_per_block_camera, int
        ) or self.max_support_pixels_per_block_camera != 8:
            _raise_unsupported(
                "max_support_pixels_per_block_camera",
                "no Rust per-block camera support-pixel cap",
            )
        if isinstance(self.feature_channels_per_thread, bool) or not isinstance(
            self.feature_channels_per_thread, int
        ) or self.feature_channels_per_thread != 8:
            _raise_unsupported(
                "feature_channels_per_thread",
                "feature kernel thread grouping belongs to the disabled feature channel",
            )
        if isinstance(self.max_feature_tile_channels, bool) or not isinstance(
            self.max_feature_tile_channels, int
        ) or self.max_feature_tile_channels != 4096:
            _raise_unsupported(
                "max_feature_tile_channels",
                "feature tile channel cap belongs to the disabled feature channel",
            )
        if self.feature_integration_kernel != "auto":
            _raise_unsupported(
                "feature_integration_kernel",
                "feature integration launch policy belongs to the disabled feature channel",
            )
        if self.profile_integration_kernel_timings is not False:
            _raise_unsupported(
                "profile_integration_kernel_timings",
                "per-kernel integration timing profiling is CUDA/Warp-only",
            )
        if isinstance(self.accumulator_w_max, bool) or not isinstance(
            self.accumulator_w_max, (int, float)
        ) or float(self.accumulator_w_max) != 1000.0:
            _raise_unsupported(
                "accumulator_w_max",
                "no Rust StorageConfig accumulator-weight cap field",
            )

        if self.max_blocks_override is not None:
            if (
                isinstance(self.max_blocks_override, bool)
                or not isinstance(self.max_blocks_override, int)
                or not 0 < self.max_blocks_override <= _MAX_POOL_IDX
            ):
                raise value_error(
                    "MapperCfg.max_blocks_override",
                    "max_blocks_override must be a positive integer within the hash pool limit",
                )

        _validate_extent(self.extent_meters_xyz, "extent_meters_xyz")
        _positive_float(self.voxel_size, "voxel_size")
        _positive_float(self.esdf_voxel_size, "esdf_voxel_size")
        if self.extent_esdf_meters_xyz is not None:
            _validate_extent(self.extent_esdf_meters_xyz, "extent_esdf_meters_xyz")
        _positive_float(self.truncation_distance, "truncation_distance")
        _positive_float(self.minimum_tsdf_weight, "minimum_tsdf_weight")
        depth_min = _positive_float(
            self.depth_minimum_distance, "depth_minimum_distance"
        )
        depth_max = _positive_float(
            self.depth_maximum_distance, "depth_maximum_distance"
        )
        if depth_min >= depth_max:
            raise value_error(
                "MapperCfg.depth_minimum_distance",
                f"depth_minimum_distance ({self.depth_minimum_distance}) must be < "
                f"depth_maximum_distance ({self.depth_maximum_distance})",
            )
        for name in ("decay_factor", "frustum_decay_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise value_error(
                    f"MapperCfg.{name}", f"must be in (0, 1]: {value!r}"
                )
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise value_error(
                    f"MapperCfg.{name}", f"must be in (0, 1]: {value!r}"
                )
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
            raise value_error(
                "MapperCfg.block_size",
                f"block_size must be a plain int, got {type(self.block_size).__name__} ({self.block_size!r}).",
            )
        if self.block_size not in _SUPPORTED_BLOCK_SIZES:
            raise value_error(
                "MapperCfg.block_size",
                f"block_size must be 1 or a power of 2 (2, 4, 8, 16, 32), got {self.block_size}.",
            )
        if isinstance(self.hash_load_factor, bool) or not isinstance(
            self.hash_load_factor, (int, float)
        ):
            raise value_error(
                "MapperCfg.hash_load_factor",
                f"hash_load_factor must be in (0, 1]: {self.hash_load_factor!r}",
            )
        load_factor = float(self.hash_load_factor)
        if not math.isfinite(load_factor) or not 0.0 < load_factor <= 1.0:
            raise value_error(
                "MapperCfg.hash_load_factor",
                f"hash_load_factor must be in (0, 1]: {self.hash_load_factor!r}",
            )
        _positive_float(self.roughness, "roughness")
        if self.seeding_method not in _SEEDING_METHODS:
            raise value_error(
                "MapperCfg.seeding_method",
                f"seeding_method must be one of {_SEEDING_METHODS}, got {self.seeding_method!r}",
            )
        if self.edt_solver not in _EDT_SOLVERS:
            raise value_error(
                "MapperCfg.edt_solver",
                f"edt_solver must be one of {_EDT_SOLVERS}, got {self.edt_solver!r}",
            )
        if not isinstance(self.enable_static, bool):
            raise value_error(
                "MapperCfg.enable_static",
                f"expected bool, got {type(self.enable_static).__name__}",
            )
        _plain_int(self.num_cameras, "num_cameras", minimum=1)
        if self.image_height is None or self.image_width is None:
            raise value_error(
                "MapperCfg",
                "MapperCfg requires image_height and image_width to pre-allocate "
                "the camera projective scratch buffer. Got image_height="
                f"{self.image_height}, image_width={self.image_width}.",
            )
        if (
            isinstance(self.image_height, bool)
            or not isinstance(self.image_height, int)
            or isinstance(self.image_width, bool)
            or not isinstance(self.image_width, int)
            or self.image_height <= 0
            or self.image_width <= 0
        ):
            raise value_error(
                "MapperCfg",
                "image_height and image_width must be positive, got "
                f"image_height={self.image_height}, image_width={self.image_width}.",
            )

        _plain_int(self.lidar_num_sensors, "lidar_num_sensors", minimum=0)
        _positive_float(
            self.lidar_linear_interpolation_max_allowable_difference_vox,
            "lidar_linear_interpolation_max_allowable_difference_vox",
        )
        _positive_float(
            self.lidar_nearest_interpolation_max_allowable_dist_to_ray_vox,
            "lidar_nearest_interpolation_max_allowable_dist_to_ray_vox",
        )
        has_lidar_height = self.lidar_image_height is not None
        has_lidar_width = self.lidar_image_width is not None
        if self.lidar_num_sensors == 0:
            if has_lidar_height or has_lidar_width:
                raise value_error(
                    "MapperCfg.lidar_image_height",
                    "lidar_image_height/lidar_image_width require lidar_num_sensors > 0.",
                )
        else:
            if has_lidar_height != has_lidar_width:
                raise value_error(
                    "MapperCfg.lidar_image_height",
                    "lidar_image_height and lidar_image_width must be specified together.",
                )
            if not has_lidar_height:
                raise value_error(
                    "MapperCfg.lidar_image_height",
                    "lidar_num_sensors > 0 requires lidar_image_height and lidar_image_width.",
                )
            _plain_int(self.lidar_image_height, "lidar_image_height", minimum=1)
            _plain_int(self.lidar_image_width, "lidar_image_width", minimum=1)

        if self.grid_center is None:
            self.grid_center = np.zeros(3, dtype=np.float32)
        else:
            center = as_numpy(self.grid_center, name="MapperCfg.grid_center")
            if center.shape != (3,):
                raise value_error(
                    "MapperCfg.grid_center",
                    f"grid_center must have shape (3,), got {tuple(center.shape)}",
                )
            self.grid_center = center
        self.device = normalize_device(self.device, context="MapperCfg.device")
        max_blocks = self.max_blocks
        if self.max_visible_blocks_per_integration is None:
            self.max_visible_blocks_per_integration = max_blocks
        else:
            _plain_int(
                self.max_visible_blocks_per_integration,
                "max_visible_blocks_per_integration",
                minimum=1,
                maximum=max_blocks,
            )

    @property
    def grid_shape(self) -> Tuple[int, int, int]:
        """Return ``(nz, ny, nx)`` voxel counts."""
        x, y, z = self.extent_meters_xyz
        nx = math.ceil(x / self.voxel_size)
        ny = math.ceil(y / self.voxel_size)
        nz = math.ceil(z / self.voxel_size)
        return (nz, ny, nx)

    @property
    def max_blocks(self) -> int:
        """Return explicit capacity or the surface-area heuristic."""
        if self.max_blocks_override is not None:
            return int(self.max_blocks_override)
        return _calculate_tsdf_max_blocks(
            grid_shape=self.grid_shape,
            voxel_size=self.voxel_size,
            block_size=self.block_size,
            truncation_dist=self.truncation_distance,
            roughness=self.roughness,
        )

    @property
    def hash_capacity(self) -> int:
        """Return the hash table capacity for the target load factor."""
        return int(math.ceil(self.max_blocks / self.hash_load_factor))

    def get_actual_extent(self) -> Tuple[float, float, float]:
        """Return actual physical extent ``(x, y, z)`` after ceil rounding."""
        nz, ny, nx = self.grid_shape
        return (nx * self.voxel_size, ny * self.voxel_size, nz * self.voxel_size)

    def voxel_to_world(self, iz: int, iy: int, ix: int) -> Tuple[float, float, float]:
        """Convert voxel index ``(iz, iy, ix)`` to a world coordinate."""
        nz, ny, nx = self.grid_shape
        scale = self.voxel_size
        cx, cy, cz = self.grid_center
        world_x = cx + (ix - (nx - 1) / 2.0) * scale
        world_y = cy + (iy - (ny - 1) / 2.0) * scale
        world_z = cz + (iz - (nz - 1) / 2.0) * scale
        return (float(world_x), float(world_y), float(world_z))

    def world_to_voxel(
        self, world_x: float, world_y: float, world_z: float
    ) -> Tuple[int, int, int]:
        """Convert a world coordinate to voxel indices or ``(-1, -1, -1)``."""
        nz, ny, nx = self.grid_shape
        scale = self.voxel_size
        cx, cy, cz = self.grid_center
        fx = (world_x - cx) / scale + (nx - 1) / 2.0
        fy = (world_y - cy) / scale + (ny - 1) / 2.0
        fz = (world_z - cz) / scale + (nz - 1) / 2.0
        ix = int(round(fx))
        iy = int(round(fy))
        iz = int(round(fz))
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            return (iz, iy, ix)
        return (-1, -1, -1)

    def get_grid_bounds(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Return world coordinates of the grid corners."""
        nz, ny, nx = self.grid_shape
        scale = self.voxel_size
        cx, cy, cz = self.grid_center
        half_extent_x = (nx - 1) / 2.0 * scale + scale / 2.0
        half_extent_y = (ny - 1) / 2.0 * scale + scale / 2.0
        half_extent_z = (nz - 1) / 2.0 * scale + scale / 2.0
        min_corner = (cx - half_extent_x, cy - half_extent_y, cz - half_extent_z)
        max_corner = (cx + half_extent_x, cy + half_extent_y, cz + half_extent_z)
        return (min_corner, max_corner)


@dataclass
class FilterDepthConfig:
    """Configuration for depth filtering (non-public internal type)."""

    #: Minimum valid depth in meters.
    depth_minimum_distance: float = 0.1
    #: Maximum valid depth in meters.
    depth_maximum_distance: float = 10.0
    #: Flying pixel filter aggressiveness in [0, 1]; None disables.
    flying_pixel_threshold: Optional[float] = 0.5
    #: Odd bilateral kernel size; None disables bilateral filtering.
    bilateral_kernel_size: Optional[int] = 5
    #: Spatial sigma in pixels.
    bilateral_sigma_spatial: float = 2.0
    #: Depth sigma in meters.
    bilateral_sigma_depth: float = 0.05

    def __post_init__(self) -> None:
        """Validate depth-filter parameters at call time."""
        depth_min = _positive_float(
            self.depth_minimum_distance, "depth_minimum_distance"
        )
        depth_max = _positive_float(
            self.depth_maximum_distance, "depth_maximum_distance"
        )
        if depth_max <= depth_min:
            raise value_error(
                "FilterDepthConfig.depth_maximum_distance",
                f"depth_minimum_distance ({self.depth_minimum_distance}) must be < "
                f"depth_maximum_distance ({self.depth_maximum_distance})",
            )
        if self.flying_pixel_threshold is not None:
            threshold = self.flying_pixel_threshold
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise value_error(
                    "FilterDepthConfig.flying_pixel_threshold",
                    f"must be in [0, 1] or None, got {threshold!r}",
                )
            number = float(threshold)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise value_error(
                    "FilterDepthConfig.flying_pixel_threshold",
                    f"must be in [0, 1] or None, got {threshold!r}",
                )
        if self.bilateral_kernel_size is not None:
            kernel = self.bilateral_kernel_size
            if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel <= 0:
                raise value_error(
                    "FilterDepthConfig.bilateral_kernel_size",
                    f"bilateral_kernel_size must be an odd positive integer, got {kernel!r}",
                )
            if kernel % 2 == 0:
                raise value_error(
                    "FilterDepthConfig.bilateral_kernel_size",
                    f"bilateral_kernel_size must be odd, got {kernel}",
                )
        _positive_float(
            self.bilateral_sigma_spatial, "bilateral_sigma_spatial"
        )
        _positive_float(self.bilateral_sigma_depth, "bilateral_sigma_depth")



def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"expected an integer >= {minimum}, got {value!r}")
    number = int(value)
    if number < minimum:
        raise value_error(name, f"must be >= {minimum}, got {value!r}")
    return number


def _require_finite_float(
    value: Any, name: str, *, nonnegative: bool = False
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise value_error(name, f"expected a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(name, f"expected a finite number, got {value!r}")
    if nonnegative and number < 0.0:
        raise value_error(name, f"must be non-negative, got {value!r}")
    return number


def _filter_depth_native(
    config: FilterDepthConfig,
    shape: Tuple[int, int],
    num_batch: int,
) -> Any:
    return _native.PerceptionDepthFilter(
        int(shape[0]),
        int(shape[1]),
        int(num_batch),
        float(config.depth_minimum_distance),
        float(config.depth_maximum_distance),
        None
        if config.flying_pixel_threshold is None
        else float(config.flying_pixel_threshold),
        None
        if config.bilateral_kernel_size is None
        else int(config.bilateral_kernel_size),
        float(config.bilateral_sigma_spatial),
        float(config.bilateral_sigma_depth),
    )


class FilterDepth:
    """Depth range, flying-pixel, and bilateral filter over `curobo-perception`.

    Operates on batched `(B, H, W)` float32 arrays. Calls whose shape matches
    the preallocated `(num_batch, *image_shape)` reuse the native buffers;
    other shapes build a temporary Rust filter with the same configuration,
    matching the Python facade's fresh-buffer fallback. Invalid samples are
    zeroed in the filtered depth and marked `False` in the valid mask.
    """

    def __init__(
        self,
        image_shape: Tuple[int, int],
        depth_minimum_distance: float = 0.1,
        depth_maximum_distance: float = 10.0,
        flying_pixel_threshold: Optional[float] = 0.5,
        bilateral_kernel_size: Optional[int] = 5,
        bilateral_sigma_spatial: float = 10.0,
        bilateral_sigma_depth: float = 0.1,
        device: str = "cuda",
        num_batch: int = 1,
    ) -> None:
        if not isinstance(image_shape, (tuple, list)) or len(image_shape) != 2:
            raise value_error(
                "FilterDepth.image_shape",
                f"image_shape must be a (height, width) tuple, got {image_shape!r}",
            )
        height = _require_int(image_shape[0], "FilterDepth.image_shape[0]", minimum=1)
        width = _require_int(image_shape[1], "FilterDepth.image_shape[1]", minimum=1)
        batch = _require_int(num_batch, "FilterDepth.num_batch", minimum=0)
        self.image_shape = (height, width)
        self.num_batch = max(batch, 1)
        self.config = FilterDepthConfig(
            depth_minimum_distance=depth_minimum_distance,
            depth_maximum_distance=depth_maximum_distance,
            flying_pixel_threshold=flying_pixel_threshold,
            bilateral_kernel_size=bilateral_kernel_size,
            bilateral_sigma_spatial=bilateral_sigma_spatial,
            bilateral_sigma_depth=bilateral_sigma_depth,
        )
        self.device = normalize_device(device, context="FilterDepth.device")
        self._native_filter = _filter_depth_native(
            self.config, self.image_shape, self.num_batch
        )

    def _filter_for_shape(self, batch: int, height: int, width: int) -> Any:
        if (batch, height, width) == (
            self.num_batch,
            self.image_shape[0],
            self.image_shape[1],
        ):
            return self._native_filter
        return _filter_depth_native(self.config, (height, width), batch)

    def __call__(
        self,
        depth_image: Any,
        depth_out: Optional[Any] = None,
        valid_mask_out: Optional[Any] = None,
    ) -> Tuple[Any, Any]:
        depth = as_numpy(depth_image, name="FilterDepth.depth_image")
        if depth.ndim != 3:
            raise value_error(
                "FilterDepth.depth_image",
                "FilterDepth expects a batched depth tensor of shape (B, H, W); "
                f"got {tuple(depth.shape)}. For a single image, pass depth[None].",
            )
        batch, height, width = (int(dim) for dim in depth.shape)
        if batch == 0 or height == 0 or width == 0:
            raise value_error(
                "FilterDepth.depth_image",
                f"depth image dimensions must be non-zero, got {tuple(depth.shape)}",
            )
        for buffer, name in (
            (depth_out, "depth_out"),
            (valid_mask_out, "valid_mask_out"),
        ):
            if buffer is None:
                continue
            shape = getattr(buffer, "shape", None)
            if shape is None or tuple(int(dim) for dim in shape) != (batch, height, width):
                raise value_error(
                    f"FilterDepth.{name}",
                    f"{name} must have shape (B, H, W)=({batch}, {height}, {width}); "
                    f"got {shape!r}",
                )
        filtered, mask = self._filter_for_shape(batch, height, width).filter(depth)
        if depth_out is not None:
            try:
                depth_out[...] = filtered
            except Exception as error:  # noqa: BLE001
                raise value_error(
                    "FilterDepth.depth_out",
                    f"could not write into depth_out: {error}",
                ) from error
            filtered = depth_out
        if valid_mask_out is not None:
            try:
                valid_mask_out[...] = mask
            except Exception as error:  # noqa: BLE001
                raise value_error(
                    "FilterDepth.valid_mask_out",
                    f"could not write into valid_mask_out: {error}",
                ) from error
            mask = valid_mask_out
        return filtered, mask

    def update_config(
        self,
        depth_minimum_distance: Optional[float] = None,
        depth_maximum_distance: Optional[float] = None,
        flying_pixel_threshold: Optional[float] = None,
        bilateral_sigma_depth: Optional[float] = None,
    ) -> None:
        current = self.config
        threshold = current.flying_pixel_threshold
        if flying_pixel_threshold is not None:
            threshold = None if flying_pixel_threshold == 0 else flying_pixel_threshold
        updated = FilterDepthConfig(
            depth_minimum_distance=current.depth_minimum_distance
            if depth_minimum_distance is None
            else depth_minimum_distance,
            depth_maximum_distance=current.depth_maximum_distance
            if depth_maximum_distance is None
            else depth_maximum_distance,
            flying_pixel_threshold=threshold,
            bilateral_kernel_size=current.bilateral_kernel_size,
            bilateral_sigma_spatial=current.bilateral_sigma_spatial,
            bilateral_sigma_depth=current.bilateral_sigma_depth
            if bilateral_sigma_depth is None
            else bilateral_sigma_depth,
        )
        self.config = updated
        self._native_filter = _filter_depth_native(
            self.config, self.image_shape, self.num_batch
        )

    @classmethod
    def from_config(
        cls,
        config: FilterDepthConfig,
        image_shape: Tuple[int, int],
        device: str = "cuda",
        num_batch: int = 1,
    ) -> "FilterDepth":
        if not isinstance(config, FilterDepthConfig):
            raise value_error(
                "FilterDepth.from_config",
                f"config must be a FilterDepthConfig, got {type(config).__name__}",
            )
        return cls(
            image_shape=image_shape,
            depth_minimum_distance=config.depth_minimum_distance,
            depth_maximum_distance=config.depth_maximum_distance,
            flying_pixel_threshold=config.flying_pixel_threshold,
            bilateral_kernel_size=config.bilateral_kernel_size,
            bilateral_sigma_spatial=config.bilateral_sigma_spatial,
            bilateral_sigma_depth=config.bilateral_sigma_depth,
            device=device,
            num_batch=num_batch,
        )


# ---------------------------------------------------------------------------
# Kinematics bridge used by RobotSegmenter/RobotMesh robot-file construction
# ---------------------------------------------------------------------------


class _PerceptionLinkMesh:
    """Link-frame mesh returned by the robot-file kinematics bridge."""

    def __init__(self, name: str, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.name = name
        self.vertices = vertices
        self.faces = faces
        self.pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


class _PerceptionKinematics:
    """Minimal cuRobo Kinematics-compatible view over a robot file.

    Built by `RobotSegmenter.from_robot_file` from a cuRobo robot YAML and its
    URDF. It exposes the same forward-kinematics and link-mesh methods the
    Python facade uses (`joint_names`, `base_link`, `compute_kinematics`,
    `get_link_poses`, `get_robot_link_meshes`, `get_active_js`), so
    `RobotSegmenter` and `RobotMesh.from_kinematics` work with either this
    bridge or a full `curobo_py.kinematics.Kinematics`.
    """

    def __init__(self, model: Any, device_cfg: DeviceCfg) -> None:
        self._model = model
        self.device_cfg = device_cfg
        self._joint_names = list(model.joint_names())
        self._base_link = str(model.base_link())
        self._link_names = list(model.link_names())
        self._mesh_link_names = list(model.mesh_link_names())
        self._meshes: Optional[List[_PerceptionLinkMesh]] = None
        kinematics_config = _SimpleNamespace(
            mesh_link_names=list(self._mesh_link_names),
            joint_names=list(self._joint_names),
            non_fixed_joint_names=list(self._joint_names),
        )
        self.config = _SimpleNamespace(
            kinematics_config=kinematics_config,
            tool_frames=list(self._link_names),
        )

    @property
    def joint_names(self) -> List[str]:
        return list(self._joint_names)

    @property
    def tool_frames(self) -> List[str]:
        return list(self._link_names)

    @property
    def base_link(self) -> str:
        return self._base_link

    @property
    def dof(self) -> int:
        return len(self._joint_names)

    def get_dof(self) -> int:
        return len(self._joint_names)

    def _forward(
        self, positions: Any
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        array = as_numpy(positions, name="Kinematics.joint_positions")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != len(self._joint_names):
            raise value_error(
                "Kinematics.forward",
                f"joint positions must have shape (B, {len(self._joint_names)}), "
                f"got {tuple(array.shape)}",
            )
        spheres, link_positions, link_quaternions = self._model.forward(
            np.ascontiguousarray(array, dtype=np.float32)
        )
        return int(array.shape[0]), spheres, link_positions, link_quaternions

    def compute_kinematics(self, joint_state: JointState, idxs_env: Any = None) -> KinematicsState:
        if idxs_env is not None:
            raise not_implemented_error(
                "Kinematics.compute_kinematics",
                "idxs_env is not supported by the robot-file kinematics bridge",
            )
        if not isinstance(joint_state, JointState):
            raise value_error(
                "Kinematics.compute_kinematics",
                f"joint_state must be a JointState, got {type(joint_state).__name__}",
            )
        if joint_state.joint_names is not None and list(joint_state.joint_names) != self._joint_names:
            raise value_error(
                "Kinematics.compute_kinematics",
                "Joint names do not match, reorder joints before forward kinematics",
            )
        position = as_numpy(joint_state.position, name="JointState.position")
        if position.ndim == 1:
            position = position.reshape(1, -1)
        batch, spheres, link_positions, link_quaternions = self._forward(position)
        tool_poses = ToolPose(
            tool_frames=list(self._link_names),
            position=link_positions[:, None, :, :],
            quaternion=link_quaternions[:, None, :, :],
        )
        return KinematicsState(
            tool_poses=tool_poses,
            robot_spheres=spheres[:, None, :, :],
        )

    def get_link_poses(
        self, joint_position: Any, query_link_names: List[str]
    ) -> Pose:
        if not isinstance(query_link_names, (list, tuple)) or any(
            not isinstance(name, str) for name in query_link_names
        ):
            raise value_error(
                "Kinematics.get_link_poses",
                "query_link_names must be a list of strings",
            )
        indices: List[int] = []
        for name in query_link_names:
            if name not in self._link_names:
                raise value_error(
                    "Kinematics.get_link_poses",
                    f"link {name!r} is not a known link",
                )
            indices.append(self._link_names.index(name))
        array = as_numpy(joint_position, name="Kinematics.get_link_poses.joint_position")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        _, _, link_positions, link_quaternions = self._forward(array)
        return Pose(
            position=np.ascontiguousarray(link_positions[:, indices, :], dtype=np.float32),
            quaternion=np.ascontiguousarray(link_quaternions[:, indices, :], dtype=np.float32),
        )

    def get_active_js(self, full_js: JointState) -> JointState:
        if not isinstance(full_js, JointState):
            raise value_error(
                "Kinematics.get_active_js",
                f"full_js must be a JointState, got {type(full_js).__name__}",
            )
        position = as_numpy(full_js.position, name="JointState.position")
        names = (
            None if full_js.joint_names is None else list(full_js.joint_names)
        )
        if names is not None and names != self._joint_names:
            if all(name in names for name in self._joint_names):
                indices = [names.index(name) for name in self._joint_names]
                position = np.ascontiguousarray(position[..., indices], dtype=np.float32)
                names = list(self._joint_names)
            else:
                raise value_error(
                    "Kinematics.get_active_js",
                    f"joint names must contain the active joints {self._joint_names}",
                )
        if position.shape[-1] != len(self._joint_names):
            raise value_error(
                "Kinematics.get_active_js",
                f"expected {len(self._joint_names)} active joints, got {position.shape[-1]}",
            )
        return JointState.from_position(
            np.ascontiguousarray(position, dtype=np.float32),
            joint_names=list(self._joint_names),
        )

    def get_robot_link_meshes(self) -> List[_PerceptionLinkMesh]:
        if self._meshes is None:
            meshes = []
            for name, vertices, faces in self._model.link_meshes():
                meshes.append(
                    _PerceptionLinkMesh(
                        str(name),
                        np.ascontiguousarray(vertices, dtype=np.float32),
                        np.ascontiguousarray(faces, dtype=np.int32),
                    )
                )
            self._meshes = meshes
        return list(self._meshes)



def _camera_intrinsics(
    observation: Any, batch: int, context: str
) -> np.ndarray:
    raw = getattr(observation, "intrinsics", None)
    if raw is None:
        raise value_error(context, "camera observation requires intrinsics")
    intrinsics = as_numpy(raw, name=f"{context}.intrinsics")
    if intrinsics.shape == (3, 3):
        intrinsics = intrinsics[None, :, :]
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise value_error(
            context,
            f"intrinsics must have shape (3, 3) or (B, 3, 3), got {tuple(intrinsics.shape)}",
        )
    if intrinsics.shape[0] not in (1, batch):
        raise value_error(
            context,
            f"intrinsics batch must be 1 or match depth batch {batch}, "
            f"got {intrinsics.shape[0]}",
        )
    if intrinsics.shape[0] == 1 and batch > 1:
        intrinsics = np.repeat(intrinsics, batch, axis=0)
    for matrix in intrinsics:
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            raise value_error(
                context,
                "intrinsics focal lengths fx and fy must be positive",
            )
    return np.ascontiguousarray(intrinsics, dtype=np.float32)


def _camera_poses(observation: Any, batch: int, context: str) -> np.ndarray:
    pose = getattr(observation, "pose", None)
    if pose is None:
        raise value_error(context, "camera observation requires a pose")
    position = as_numpy(getattr(pose, "position", None), name=f"{context}.pose.position")
    quaternion = as_numpy(getattr(pose, "quaternion", None), name=f"{context}.pose.quaternion")
    position = position.reshape(-1, 3)
    quaternion = quaternion.reshape(-1, 4)
    if position.shape[0] not in (1, batch) or quaternion.shape[0] not in (1, batch):
        raise value_error(
            context,
            f"camera pose batch must be 1 or match depth batch {batch}, got "
            f"{position.shape[0]} positions and {quaternion.shape[0]} quaternions",
        )
    if position.shape[0] == 1 and batch > 1:
        position = np.repeat(position, batch, axis=0)
    if quaternion.shape[0] == 1 and batch > 1:
        quaternion = np.repeat(quaternion, batch, axis=0)
    return np.ascontiguousarray(np.concatenate([position, quaternion], axis=1), dtype=np.float32)


class RobotSegmenter:
    """Segment robot pixels from camera depth images using FK collision spheres.

    Binds the `curobo-perception` camera segmenter: back-projects a `(B, H, W)`
    depth frame with the camera intrinsics and pose, and marks samples inside
    (or within `distance_threshold` of) the robot's forward-kinematics collision
    spheres. `from_robot_file` loads a cuRobo robot YAML/URDF and evaluates
    forward kinematics over `curobo-kinematics`.
    """

    def __init__(
        self,
        kinematics: Any,
        distance_threshold: float = 0.05,
        use_cuda_graph: bool = True,
        ops_dtype: Any = None,
    ) -> None:
        if not hasattr(kinematics, "joint_names") or not hasattr(kinematics, "base_link"):
            raise value_error(
                "RobotSegmenter.kinematics",
                "kinematics must expose joint_names and base_link",
            )
        if not isinstance(use_cuda_graph, (bool, np.bool_)):
            raise value_error(
                "RobotSegmenter.use_cuda_graph",
                f"use_cuda_graph must be a bool, got {use_cuda_graph!r}",
            )
        self._kinematics = kinematics
        self._projection_rays: Optional[np.ndarray] = None
        self.ready = False
        self.device_cfg = getattr(kinematics, "device_cfg", None)
        if self.device_cfg is None:
            self.device_cfg = DeviceCfg()
        self.distance_threshold = _require_finite_float(
            distance_threshold, "RobotSegmenter.distance_threshold", nonnegative=True
        )
        if ops_dtype is not None:
            normalize_dtype(ops_dtype, context="RobotSegmenter.ops_dtype")
        self._ops_dtype = "float32"
        self._native_segmenter: Any = None
        self._native_key: Optional[Tuple[int, int, Tuple[float, ...]]] = None

    @staticmethod
    def from_robot_file(
        robot_file: Any,
        collision_sphere_buffer: Optional[float] = None,
        distance_threshold: float = 0.05,
        use_cuda_graph: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
    ) -> "RobotSegmenter":
        if device_cfg is None:
            resolved_cfg = DeviceCfg()
        else:
            if not isinstance(device_cfg, DeviceCfg):
                raise value_error(
                    "RobotSegmenter.from_robot_file",
                    f"device_cfg must be a DeviceCfg, got {type(device_cfg).__name__}",
                )
            resolved_cfg = device_cfg
        normalize_device(resolved_cfg.device, context="RobotSegmenter.device_cfg.device")
        buffer = None
        if collision_sphere_buffer is not None:
            buffer = _require_finite_float(
                collision_sphere_buffer,
                "RobotSegmenter.collision_sphere_buffer",
                nonnegative=True,
            )
        assets_root = str(get_assets_path())
        if isinstance(robot_file, str):
            robot_path = _resolve_robot_config_path(robot_file)
            model = _native.PerceptionRobotModel(str(robot_path), assets_root, buffer)
        elif isinstance(robot_file, dict):
            with tempfile.TemporaryDirectory(prefix="curobo_robot_") as temp_dir:
                yaml_path = Path(temp_dir) / "robot.yml"
                write_yaml(robot_file, str(yaml_path))
                model = _native.PerceptionRobotModel(str(yaml_path), assets_root, buffer)
        else:
            raise value_error(
                "RobotSegmenter.from_robot_file",
                f"robot_file must be a string path or dict, got {type(robot_file).__name__}",
            )
        bridge = _PerceptionKinematics(model, resolved_cfg)
        return RobotSegmenter(
            bridge,
            distance_threshold=distance_threshold,
            use_cuda_graph=use_cuda_graph,
        )

    @property
    def kinematics(self) -> Any:
        return self._kinematics

    @property
    def base_link(self) -> str:
        return str(self._kinematics.base_link)

    def update_camera_projection(self, camera_obs: Any) -> None:
        depth = as_numpy(
            getattr(camera_obs, "depth_image", None),
            name="RobotSegmenter.camera_obs.depth_image",
        )
        if depth.ndim == 2:
            depth = depth[None, :, :]
        if depth.ndim != 3 or depth.shape[1] == 0 or depth.shape[2] == 0:
            raise value_error(
                "RobotSegmenter.update_camera_projection",
                f"depth_image must have shape (B, H, W) or (H, W), got {tuple(depth.shape)}",
            )
        _, height, width = depth.shape
        intrinsics = _camera_intrinsics(
            camera_obs, 1, "RobotSegmenter.update_camera_projection"
        )
        depth_to_meter = _require_finite_float(
            getattr(camera_obs, "depth_to_meter", None),
            "RobotSegmenter.camera_obs.depth_to_meter",
            nonnegative=True,
        )
        if depth_to_meter <= 0.0:
            raise value_error(
                "RobotSegmenter.camera_obs.depth_to_meter",
                "depth_to_meter must be positive",
            )
        matrix = intrinsics[0]
        fx, fy = matrix[0, 0], matrix[1, 1]
        cx, cy = matrix[0, 2], matrix[1, 2]
        xs = np.arange(width, dtype=np.float32)
        ys = np.arange(height, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        input_x = grid_x.T
        input_y = grid_y.T
        rays = np.stack(
            [
                (input_x - cx) / fx,
                (input_y - cy) / fy,
                np.ones((height, width), dtype=np.float32),
            ],
            axis=-1,
        ).reshape(1, height * width, 3)
        rays = (rays * depth_to_meter).astype(np.float32)
        self._projection_rays = np.ascontiguousarray(rays)
        self.ready = True

    def get_pointcloud_from_depth(self, camera_obs: Any) -> np.ndarray:
        if self._projection_rays is None:
            self.update_camera_projection(camera_obs)
        depth = as_numpy(
            getattr(camera_obs, "depth_image", None),
            name="RobotSegmenter.camera_obs.depth_image",
        )
        if depth.ndim == 2:
            depth = depth[None, :, :]
        if depth.ndim != 3:
            raise value_error(
                "RobotSegmenter.get_pointcloud_from_depth",
                f"depth_image must have shape (B, H, W) or (H, W), got {tuple(depth.shape)}",
            )
        batch, height, width = depth.shape
        rays = self._projection_rays
        if rays.shape[1:] != (height * width, 3):
            raise value_error(
                "RobotSegmenter.get_pointcloud_from_depth",
                f"projection rays cover ({rays.shape[1]}, 3) but depth image is "
                f"({height}, {width}); call update_camera_projection for the new camera",
            )
        if rays.shape[0] not in (1, batch):
            raise value_error(
                "RobotSegmenter.get_pointcloud_from_depth",
                f"projection ray batch {rays.shape[0]} does not match depth batch {batch}",
            )
        points = depth.reshape(batch, height * width, 1) * rays
        return np.ascontiguousarray(points, dtype=np.float32)

    def _robot_spheres(self, active_joint_state: JointState) -> np.ndarray:
        if not isinstance(active_joint_state, JointState):
            raise value_error(
                "RobotSegmenter",
                "joint_state must be a JointState",
            )
        position = as_numpy(
            active_joint_state.position, name="RobotSegmenter.joint_state.position"
        )
        if position.ndim == 1:
            position = position.reshape(1, -1)
        if position.ndim != 2:
            raise value_error(
                "RobotSegmenter",
                f"joint position must have shape (B, D) or (D,), got {tuple(position.shape)}",
            )
        joint_names = list(self._kinematics.joint_names)
        if position.shape[1] != len(joint_names):
            raise value_error(
                "RobotSegmenter",
                f"joint position must have {len(joint_names)} joints, got {position.shape[1]}",
            )
        compute = getattr(self._kinematics, "compute_kinematics", None)
        if not callable(compute):
            raise value_error(
                "RobotSegmenter.kinematics",
                "kinematics must provide compute_kinematics(JointState)",
            )
        state = compute(
            JointState.from_position(position, joint_names=joint_names)
        )
        spheres = getattr(state, "robot_spheres", None)
        if spheres is None:
            raise value_error(
                "RobotSegmenter",
                "KinematicsState.robot_spheres is None; construct Kinematics with compute_spheres=True",
            )
        sphere_array = as_numpy(spheres, name="KinematicsState.robot_spheres")
        if sphere_array.ndim == 4:
            if sphere_array.shape[1] != 1:
                raise value_error(
                    "RobotSegmenter",
                    f"robot_spheres horizon must be 1, got {sphere_array.shape[1]}",
                )
            sphere_array = sphere_array[:, 0, :, :]
        if sphere_array.ndim != 3 or sphere_array.shape[2] != 4:
            raise value_error(
                "RobotSegmenter",
                f"robot_spheres must have shape (B, S, 4) or (B, 1, S, 4), "
                f"got {tuple(sphere_array.shape)}",
            )
        return np.ascontiguousarray(sphere_array, dtype=np.float32)

    def get_robot_mask(
        self, camera_obs: Any, joint_state: JointState
    ) -> Tuple[np.ndarray, np.ndarray]:
        depth = as_numpy(
            getattr(camera_obs, "depth_image", None),
            name="RobotSegmenter.camera_obs.depth_image",
        )
        if depth.ndim != 3:
            raise value_error(
                "RobotSegmenter.get_robot_mask",
                "Send depth image as (batch, height, width)",
            )
        active_js = joint_state
        get_active = getattr(self._kinematics, "get_active_js", None)
        if callable(get_active):
            active_js = get_active(joint_state)
        return self.get_robot_mask_from_active_js(camera_obs, active_js)

    def get_robot_mask_from_active_js(
        self, camera_obs: Any, active_joint_state: JointState
    ) -> Tuple[np.ndarray, np.ndarray]:
        depth = as_numpy(
            getattr(camera_obs, "depth_image", None),
            name="RobotSegmenter.camera_obs.depth_image",
        )
        if depth.ndim != 3:
            raise value_error(
                "RobotSegmenter.get_robot_mask_from_active_js",
                "Send depth image as (batch, height, width)",
            )
        batch, height, width = depth.shape
        if batch == 0 or height == 0 or width == 0:
            raise value_error(
                "RobotSegmenter",
                f"depth image dimensions must be non-zero, got {tuple(depth.shape)}",
            )
        spheres = self._robot_spheres(active_joint_state)
        sphere_batch = spheres.shape[0]
        if sphere_batch not in (1, batch):
            raise value_error(
                "RobotSegmenter",
                "robot_spheres batch must be 1 or match points batch: "
                f"got {sphere_batch} vs {batch}",
            )
        intrinsics = _camera_intrinsics(camera_obs, batch, "RobotSegmenter")
        poses = _camera_poses(camera_obs, batch, "RobotSegmenter")
        depth_to_meter = _require_finite_float(
            getattr(camera_obs, "depth_to_meter", None),
            "RobotSegmenter.camera_obs.depth_to_meter",
            nonnegative=True,
        )
        if depth_to_meter <= 0.0:
            raise value_error(
                "RobotSegmenter.camera_obs.depth_to_meter",
                "depth_to_meter must be positive",
            )
        mask = np.zeros((batch, height, width), dtype=bool)
        filtered = np.zeros((batch, height, width), dtype=np.float32)
        for index in range(batch):
            matrix = intrinsics[index]
            key = (height, width, tuple(float(value) for value in matrix.reshape(-1)))
            if key != self._native_key:
                self._native_segmenter = _native.PerceptionRobotSegmenter(
                    height,
                    width,
                    [float(value) for value in matrix.reshape(-1)],
                    float(self.distance_threshold),
                )
                self._native_key = key
            sphere_row = spheres[0] if sphere_batch == 1 else spheres[index]
            # Placeholder spheres for unattached extra links carry a negative
            # radius; the Python facade keeps them inert, while the Rust mask
            # requires non-negative radii, so drop them before segmenting.
            sphere_row = sphere_row[sphere_row[:, 3] >= 0.0]
            if sphere_row.shape[0] == 0:
                mask[index] = False
                filtered[index] = depth[index]
                continue
            frame_mask, frame_filtered = self._native_segmenter.segment(
                np.ascontiguousarray(depth[index], dtype=np.float32),
                [float(value) for value in matrix.reshape(-1)],
                [float(value) for value in poses[index]],
                depth_to_meter,
                np.ascontiguousarray(sphere_row, dtype=np.float32),
            )
            mask[index] = frame_mask
            filtered[index] = frame_filtered
        self.ready = True
        return mask, filtered


# ---------------------------------------------------------------------------
# Semantic filter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticFilter:
    """Select TSDF geometry using one fused feature target.

    The target is stored as a contiguous float32 numpy array. Matching mirrors
    the Rust mapper: optional inclusive cosine threshold in `[-1, 1]` and/or
    an argmax-category requirement, with `mode="only"` keeping matches and
    `mode="exclude"` removing them.
    """

    #: Target feature vector with shape `(feature_dim,)`.
    target: Any
    #: `"only"` retains matching geometry; `"exclude"` removes it.
    mode: str = "only"
    #: Optional inclusive cosine-similarity threshold in `[-1, 1]`.
    min_similarity: Optional[float] = None
    #: Also require the feature and target argmax channels to match.
    require_argmax: bool = False

    def __post_init__(self) -> None:
        target = as_numpy(self.target, name="SemanticFilter.target")
        if target.ndim != 1:
            raise value_error(
                "SemanticFilter.target",
                f"target must have shape (feature_dim,), got {tuple(target.shape)}.",
            )
        if target.size == 0:
            raise value_error("SemanticFilter.target", "target must be non-empty.")
        if self.mode not in ("only", "exclude"):
            raise value_error(
                "SemanticFilter.mode",
                f"mode must be 'only' or 'exclude', got {self.mode!r}.",
            )
        if not isinstance(self.require_argmax, (bool, np.bool_)):
            raise type_error(
                "SemanticFilter.require_argmax",
                f"require_argmax must be bool, got {type(self.require_argmax).__name__}.",
            )
        require_argmax = bool(self.require_argmax)
        if self.min_similarity is None and not require_argmax:
            raise value_error(
                "SemanticFilter",
                "SemanticFilter requires at least one matching criterion: "
                "min_similarity or require_argmax=True.",
            )
        if self.min_similarity is not None:
            threshold = _require_finite_float(
                self.min_similarity, "SemanticFilter.min_similarity"
            )
            if threshold < -1.0 or threshold > 1.0:
                raise value_error(
                    "SemanticFilter.min_similarity",
                    f"min_similarity must be finite and in [-1, 1], got {self.min_similarity}.",
                )
            if float(np.linalg.norm(target)) == 0.0:
                raise value_error(
                    "SemanticFilter.target",
                    "Cosine matching requires a target with nonzero norm.",
                )
            object.__setattr__(self, "min_similarity", threshold)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "require_argmax", require_argmax)


def _semantic_select(semantic_filter: SemanticFilter, features: Any) -> np.ndarray:
    """Return the per-row keep mask of `semantic_filter` over `(N, D)` features."""
    if not isinstance(semantic_filter, SemanticFilter):
        raise value_error(
            "_semantic_select",
            f"semantic_filter must be a SemanticFilter, got {type(semantic_filter).__name__}",
        )
    array = as_numpy(features, name="SemanticFilter.features")
    if array.ndim != 2:
        raise value_error(
            "SemanticFilter.features",
            f"features must have shape (N, feature_dim), got {tuple(array.shape)}",
        )
    return _native.semantic_filter_select(
        semantic_filter.target,
        np.ascontiguousarray(array, dtype=np.float32),
        semantic_filter.mode,
        semantic_filter.min_similarity,
        bool(semantic_filter.require_argmax),
    )


# ---------------------------------------------------------------------------
# Robot mesh
# ---------------------------------------------------------------------------


_MESH_ID_COUNTER = itertools.count(1)


class _HostMesh:
    """Warp-free host mesh view exposed by `RobotMesh.mesh`."""

    def __init__(self, owner: "RobotMesh", mesh_id: int) -> None:
        self._owner = owner
        self._id = int(mesh_id)

    @property
    def id(self) -> int:
        return self._id

    @property
    def points(self) -> np.ndarray:
        return self._owner.vertices

    @property
    def indices(self) -> np.ndarray:
        return np.ascontiguousarray(self._owner.faces.reshape(-1), dtype=np.int32)

    def refit(self) -> None:
        """No-op: the host mesh reads the current vertices directly."""


def _face_array(faces: Any, vertex_count: int, context: str) -> np.ndarray:
    raw = np.asarray(faces)
    if raw.dtype.kind not in ("i", "u"):
        raise value_error(
            context,
            f"faces must be an integer array, got dtype {raw.dtype}",
        )
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise value_error(
            context,
            f"faces must have shape (F, 3), got {tuple(raw.shape)}",
        )
    if raw.size and (int(raw.min()) < 0 or int(raw.max()) >= vertex_count):
        raise value_error(
            context,
            f"face indices must be within 0..{vertex_count - 1}, got range "
            f"{int(raw.min())}..{int(raw.max())}",
        )
    return np.ascontiguousarray(raw, dtype=np.int32)


def _link_mesh_arrays(mesh: Any, link_name: str) -> Tuple[np.ndarray, np.ndarray]:
    vertices = getattr(mesh, "vertices", None)
    faces = getattr(mesh, "faces", None)
    if vertices is None or faces is None:
        get_trimesh_mesh = getattr(mesh, "get_trimesh_mesh", None)
        if callable(get_trimesh_mesh):
            trimesh_mesh = get_trimesh_mesh()
            vertices = getattr(trimesh_mesh, "vertices", None)
            faces = getattr(trimesh_mesh, "faces", None)
    if vertices is None or faces is None:
        raise value_error(
            "RobotMesh.from_kinematics",
            f"link mesh {link_name} must expose vertices and faces or get_trimesh_mesh()",
        )
    local = as_numpy(
        vertices, name=f"RobotMesh.from_kinematics[{link_name}].vertices"
    )
    if local.ndim != 2 or local.shape[1] != 3:
        raise value_error(
            "RobotMesh.from_kinematics",
            f"link {link_name} vertices must have shape (V, 3), got {tuple(local.shape)}",
        )
    face_array = _face_array(
        faces, int(local.shape[0]), f"RobotMesh.from_kinematics[{link_name}]"
    )
    pose = getattr(mesh, "pose", None)
    if pose is not None:
        pose_values = np.asarray(pose, dtype=np.float32).reshape(-1)
        if pose_values.size != 7:
            raise value_error(
                "RobotMesh.from_kinematics",
                f"link {link_name} mesh pose must have 7 values, got {pose_values.size}",
            )
        if not np.allclose(pose_values, np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)):
            local = Pose.from_list(pose_values.tolist()).transform_points(local)
            local = np.ascontiguousarray(local, dtype=np.float32)
    return local, face_array


def _link_poses_for(
    kinematics: Any, joint_names: List[str], link_names: List[str], angles: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    get_link_poses = getattr(kinematics, "get_link_poses", None)
    if callable(get_link_poses):
        poses = get_link_poses(angles, list(link_names))
        position = as_numpy(
            getattr(poses, "position", None),
            name="RobotMesh.update.link_pose.position",
        )
        quaternion = as_numpy(
            getattr(poses, "quaternion", None),
            name="RobotMesh.update.link_pose.quaternion",
        )
        if position.ndim == 2:
            position = position[None, :, :]
            quaternion = quaternion[None, :, :]
        if (
            position.shape[:2] != (1, len(link_names))
            or quaternion.shape[:2] != (1, len(link_names))
        ):
            raise value_error(
                "RobotMesh.update",
                f"link poses must have shape (1, {len(link_names)}, 3/4), got "
                f"{tuple(position.shape)} and {tuple(quaternion.shape)}",
            )
        return (
            np.ascontiguousarray(position[0], dtype=np.float32),
            np.ascontiguousarray(quaternion[0], dtype=np.float32),
        )
    compute = getattr(kinematics, "compute_kinematics", None)
    if not callable(compute):
        raise value_error(
            "RobotMesh.update",
            "kinematics must provide get_link_poses or compute_kinematics",
        )
    state = compute(
        JointState.from_position(np.ascontiguousarray(angles, dtype=np.float32), joint_names=joint_names)
    )
    tool_poses = getattr(state, "tool_poses", None)
    if tool_poses is None:
        raise value_error("RobotMesh.update", "KinematicsState.tool_poses is None")
    positions: List[np.ndarray] = []
    quaternions: List[np.ndarray] = []
    for link_name in link_names:
        try:
            link_pose = tool_poses[link_name]
        except (KeyError, TypeError, ValueError, AttributeError):
            getter = getattr(tool_poses, "get_link_pose", None)
            if getattr(tool_poses, "tool_frames", None) is not None and link_name in tool_poses.tool_frames:
                link_pose = tool_poses.get_link_pose(link_name)
            elif callable(getter):
                link_pose = getter(link_name)
            else:
                raise value_error(
                    "RobotMesh.update",
                    f"link {link_name} is not present in KinematicsState.tool_poses",
                ) from None
        p = as_numpy(getattr(link_pose, "position", None), name="RobotMesh.update.link_pose.position")
        q = as_numpy(getattr(link_pose, "quaternion", None), name="RobotMesh.update.link_pose.quaternion")
        positions.append(p.reshape(-1, 3)[0])
        quaternions.append(q.reshape(-1, 4)[0])
    return (
        np.ascontiguousarray(np.stack(positions, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.stack(quaternions, axis=0), dtype=np.float32),
    )


class RobotMesh:
    """Unified rigid or articulated triangle mesh for pose estimation.

    Vertices and faces are contiguous float32/int32 numpy arrays. Surface
    sampling and in-place vertex transforms run over `curobo-perception`'s
    `RigidObject`; `mesh` and `mesh_id` are a warp-free host mesh view.
    """

    def __init__(
        self,
        vertices: Any,
        faces: Any,
        device: str = "cuda:0",
        kinematics: Any = None,
        link_vertex_ranges: Optional[List[Tuple[int, int]]] = None,
        link_names: Optional[List[str]] = None,
        link_vertices_local: Optional[List[Any]] = None,
    ) -> None:
        self.device = normalize_device(device, context="RobotMesh.device")
        mesh_vertices = as_numpy(vertices, name="RobotMesh.vertices")
        if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
            raise value_error(
                "RobotMesh.vertices",
                f"vertices must have shape (V, 3), got {tuple(mesh_vertices.shape)}",
            )
        vertex_count = int(mesh_vertices.shape[0])
        mesh_faces = _face_array(faces, vertex_count, "RobotMesh")
        ranges: List[Tuple[int, int]] = []
        if link_vertex_ranges is not None:
            if not isinstance(link_vertex_ranges, (list, tuple)):
                raise value_error(
                    "RobotMesh.link_vertex_ranges",
                    "link_vertex_ranges must be a list of (start, end) pairs",
                )
            for entry in link_vertex_ranges:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise value_error(
                        "RobotMesh.link_vertex_ranges",
                        f"each range must be a (start, end) pair, got {entry!r}",
                    )
                start = _require_int(entry[0], "RobotMesh.link_vertex_ranges.start", minimum=0)
                end = _require_int(entry[1], "RobotMesh.link_vertex_ranges.end", minimum=0)
                if start > end or end > vertex_count:
                    raise value_error(
                        "RobotMesh.link_vertex_ranges",
                        f"range ({start}, {end}) is outside the vertex count {vertex_count}",
                    )
                ranges.append((start, end))
        names: Optional[List[str]] = None
        if link_names is not None:
            if not isinstance(link_names, (list, tuple)) or any(
                not isinstance(name, str) or not name for name in link_names
            ):
                raise value_error(
                    "RobotMesh.link_names",
                    "link_names must be a list of non-empty strings",
                )
            names = list(link_names)
            if ranges and len(names) != len(ranges):
                raise value_error(
                    "RobotMesh.link_names",
                    f"link_names has {len(names)} entries but link_vertex_ranges has {len(ranges)}",
                )
        local_flat: Optional[np.ndarray] = None
        local_arrays: Optional[List[np.ndarray]] = None
        if link_vertices_local is not None:
            if not ranges:
                raise value_error(
                    "RobotMesh.link_vertices_local",
                    "link_vertices_local requires link_vertex_ranges",
                )
            if not isinstance(link_vertices_local, (list, tuple)) or len(link_vertices_local) != len(ranges):
                raise value_error(
                    "RobotMesh.link_vertices_local",
                    f"link_vertices_local must have {len(ranges)} entries matching link_vertex_ranges",
                )
            local_flat = np.array(mesh_vertices, dtype=np.float32, copy=True)
            local_arrays = []
            for index, (start, end) in enumerate(ranges):
                block = as_numpy(
                    link_vertices_local[index],
                    name=f"RobotMesh.link_vertices_local[{index}]",
                )
                if block.shape != (end - start, 3):
                    raise value_error(
                        "RobotMesh.link_vertices_local",
                        f"entry {index} must have shape ({end - start}, 3), got {tuple(block.shape)}",
                    )
                local_flat[start:end] = block
                local_arrays.append(block)
        self._is_articulated = kinematics is not None
        self._kinematics = kinematics
        self._link_vertex_ranges = ranges or None
        self._link_names = names
        self._link_vertices_local = local_arrays
        if self._is_articulated:
            joint_names = getattr(kinematics, "joint_names", None)
            if joint_names is None:
                raise value_error(
                    "RobotMesh.kinematics",
                    "kinematics must expose joint_names",
                )
            self._joint_names = list(joint_names)
            self._current_joints: Optional[np.ndarray] = np.zeros(
                len(self._joint_names), dtype=np.float32
            )
        else:
            self._joint_names = []
            self._current_joints = None
        self._native_mesh = _native.PerceptionRobotMesh(
            mesh_vertices,
            mesh_faces,
            ranges if ranges else None,
            local_flat,
            len(self._joint_names),
        )
        self._host_mesh = _HostMesh(self, next(_MESH_ID_COUNTER))
        self._sample_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._sample_seed = 0

    @classmethod
    def from_trimesh(cls, mesh: Any, device: str = "cuda:0") -> "RobotMesh":
        vertices = getattr(mesh, "vertices", None)
        faces = getattr(mesh, "faces", None)
        if vertices is None or faces is None:
            raise value_error(
                "RobotMesh.from_trimesh",
                f"mesh must expose .vertices and .faces, got {type(mesh).__name__}",
            )
        return cls(vertices=vertices, faces=faces, device=device)

    @classmethod
    def from_kinematics(
        cls,
        kinematics: Any,
        device: str = "cuda:0",
        initial_joint_angles: Any = None,
    ) -> "RobotMesh":
        normalized_device = normalize_device(device, context="RobotMesh.device")
        joint_names = getattr(kinematics, "joint_names", None)
        if joint_names is None:
            raise value_error(
                "RobotMesh.from_kinematics",
                "kinematics must expose joint_names",
            )
        joint_names = list(joint_names)
        config = getattr(kinematics, "config", None)
        kinematics_config = getattr(config, "kinematics_config", None)
        mesh_link_names = getattr(kinematics_config, "mesh_link_names", None)
        get_meshes = getattr(kinematics, "get_robot_link_meshes", None)
        if not callable(get_meshes):
            raise value_error(
                "RobotMesh.from_kinematics",
                "kinematics must provide get_robot_link_meshes()",
            )
        link_meshes = list(get_meshes())
        if mesh_link_names is None or len(mesh_link_names) == 0:
            mesh_link_names = [
                str(getattr(mesh, "name", f"link_{index}"))
                for index, mesh in enumerate(link_meshes)
            ]
        mesh_link_names = list(mesh_link_names)
        if len(mesh_link_names) != len(link_meshes):
            raise value_error(
                "RobotMesh.from_kinematics",
                f"kinematics reports {len(mesh_link_names)} mesh link names but "
                f"get_robot_link_meshes() returned {len(link_meshes)} meshes",
            )
        all_vertices: List[np.ndarray] = []
        all_faces: List[np.ndarray] = []
        ranges: List[Tuple[int, int]] = []
        local_vertices: List[np.ndarray] = []
        vertex_offset = 0
        for mesh, link_name in zip(link_meshes, mesh_link_names):
            if mesh is None:
                raise value_error(
                    "RobotMesh.from_kinematics",
                    f"link {link_name} has no mesh",
                )
            local, face_array = _link_mesh_arrays(mesh, link_name)
            local_vertices.append(local)
            ranges.append((vertex_offset, vertex_offset + int(local.shape[0])))
            all_vertices.append(local)
            all_faces.append(face_array + np.int32(vertex_offset))
            vertex_offset += int(local.shape[0])
        if all_vertices:
            combined_vertices = np.ascontiguousarray(
                np.concatenate(all_vertices, axis=0), dtype=np.float32
            )
            combined_faces = (
                np.ascontiguousarray(np.concatenate(all_faces, axis=0), dtype=np.int32)
                if all_faces
                else np.zeros((0, 3), dtype=np.int32)
            )
        else:
            combined_vertices = np.zeros((0, 3), dtype=np.float32)
            combined_faces = np.zeros((0, 3), dtype=np.int32)
        robot_mesh = cls(
            vertices=combined_vertices,
            faces=combined_faces,
            device=normalized_device,
            kinematics=kinematics,
            link_vertex_ranges=ranges,
            link_names=mesh_link_names,
            link_vertices_local=local_vertices,
        )
        if initial_joint_angles is not None:
            robot_mesh.update(initial_joint_angles)
        else:
            robot_mesh.update(np.zeros(len(joint_names), dtype=np.float32))
        return robot_mesh

    @property
    def mesh(self) -> _HostMesh:
        return self._host_mesh

    @property
    def mesh_id(self) -> int:
        return self._host_mesh.id

    @property
    def vertices(self) -> np.ndarray:
        return self._native_mesh.vertices()

    @property
    def faces(self) -> np.ndarray:
        return self._native_mesh.faces()

    @property
    def n_vertices(self) -> int:
        return int(self._native_mesh.n_vertices())

    @property
    def n_faces(self) -> int:
        return int(self._native_mesh.n_faces())

    @property
    def is_articulated(self) -> bool:
        return self._is_articulated

    @property
    def current_joint_angles(self) -> Optional[np.ndarray]:
        return self._current_joints

    def update(self, joint_angles: Any) -> None:
        if not self._is_articulated:
            return None
        angles = as_numpy(joint_angles, name="RobotMesh.update.joint_angles")
        if angles.ndim == 1:
            angles = angles.reshape(1, -1)
        if angles.ndim != 2 or angles.shape[0] != 1:
            raise value_error(
                "RobotMesh.update",
                f"joint_angles must have shape ({len(self._joint_names)},) or "
                f"(1, {len(self._joint_names)}), got {tuple(angles.shape)}",
            )
        if angles.shape[1] != len(self._joint_names):
            raise value_error(
                "RobotMesh.update",
                f"joint_angles must have {len(self._joint_names)} joints, got {angles.shape[1]}",
            )
        link_names = self._link_names
        if not link_names or self._link_vertex_ranges is None:
            raise value_error(
                "RobotMesh.update",
                "articulated RobotMesh requires link_names and link_vertex_ranges",
            )
        positions, quaternions = _link_poses_for(
            self._kinematics,
            self._joint_names,
            list(link_names),
            np.ascontiguousarray(angles, dtype=np.float32),
        )
        self._native_mesh.update_from_link_poses(positions, quaternions)
        self._current_joints = np.ascontiguousarray(angles[0], dtype=np.float32).copy()
        self._sample_cache = None
        return None

    def sample_surface_points(
        self,
        n_points: int,
        resample: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        count = _require_int(n_points, "RobotMesh.sample_surface_points.n_points", minimum=0)
        if not isinstance(resample, (bool, np.bool_)):
            raise value_error(
                "RobotMesh.sample_surface_points.resample",
                f"resample must be a bool, got {resample!r}",
            )
        if (
            self._sample_cache is not None
            and self._sample_cache[0].shape[0] == count
            and not resample
        ):
            return self._sample_cache[0].copy(), self._sample_cache[1].copy()
        self._sample_seed += 1
        points, normals = self._native_mesh.sample_surface_points(count, self._sample_seed)
        self._sample_cache = (
            np.ascontiguousarray(points, dtype=np.float32),
            np.ascontiguousarray(normals, dtype=np.float32),
        )
        return self._sample_cache[0].copy(), self._sample_cache[1].copy()

    def get_dof(self) -> int:
        return 0 if not self._is_articulated else len(self._joint_names)

    def get_trimesh(self) -> Any:
        try:
            import trimesh
        except ImportError as error:
            raise import_error(
                "RobotMesh.get_trimesh",
                "trimesh is required to return a trimesh.Trimesh; install the optional "
                "'trimesh' package",
            ) from error
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces)


def _resolve_robot_config_path(robot_file: str) -> Path:
    candidate = Path(robot_file)
    if candidate.is_absolute():
        if not candidate.is_file():
            raise FileNotFoundError(
                f"curobo_py: RobotSegmenter.from_robot_file: robot configuration not found: "
                f"{robot_file}"
            )
        return candidate
    try:
        return get_robot_path(robot_file)
    except FileNotFoundError:
        if candidate.is_file():
            return candidate.resolve()
        raise


# ---------------------------------------------------------------------------
# Volumetric mapper and per-voxel result types
# ---------------------------------------------------------------------------

_DEFAULT_EXTRACTION_CAPACITY = 1 << 16


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise value_error(name, f"expected a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


def _vector3(value: Any, name: str) -> np.ndarray:
    array = as_numpy(value, name=name)
    if array.shape != (3,):
        raise value_error(name, f"must have shape (3,), got {tuple(array.shape)}")
    return np.ascontiguousarray(array.reshape(3), dtype=np.float32)


def _reject_semantic_filter(semantic_filter: Any, context: str) -> None:
    if semantic_filter is None:
        return
    if not isinstance(semantic_filter, SemanticFilter):
        raise value_error(
            f"{context}.semantic_filter",
            f"semantic_filter must be a SemanticFilter, got {type(semantic_filter).__name__}",
        )
    raise not_implemented_error(
        f"{context}.semantic_filter",
        "fused semantic filtering requires the per-block feature channel, which is "
        "pinned disabled in the Rust perception mapper",
    )


def _mapper_esdf_grid_shape(config: MapperCfg) -> Tuple[int, int, int]:
    if config.extent_esdf_meters_xyz is not None:
        extent_x, extent_y, extent_z = config.extent_esdf_meters_xyz
        return (
            math.ceil(extent_x / config.esdf_voxel_size),
            math.ceil(extent_y / config.esdf_voxel_size),
            math.ceil(extent_z / config.esdf_voxel_size),
        )
    nz, ny, nx = config.grid_shape
    extent = (
        float(nx) * config.voxel_size,
        float(ny) * config.voxel_size,
        float(nz) * config.voxel_size,
    )
    return (
        math.ceil(extent[0] / config.esdf_voxel_size),
        math.ceil(extent[1] / config.esdf_voxel_size),
        math.ceil(extent[2] / config.esdf_voxel_size),
    )


def _pose_camera_arrays(
    pose: Any, frames: int, context: str
) -> np.ndarray:
    if not isinstance(pose, Pose):
        raise value_error(
            f"{context}.pose", f"pose must be a Pose, got {type(pose).__name__}"
        )
    position = as_numpy(getattr(pose, "position", None), name=f"{context}.pose.position")
    quaternion = as_numpy(
        getattr(pose, "quaternion", None), name=f"{context}.pose.quaternion"
    )
    position = position.reshape(-1, 3)
    quaternion = quaternion.reshape(-1, 4)
    if position.shape[0] != frames or quaternion.shape[0] != frames:
        raise value_error(
            f"{context}.pose",
            f"pose position and quaternion must each have {frames} rows, got "
            f"{position.shape[0]} and {quaternion.shape[0]}",
        )
    return np.ascontiguousarray(
        np.concatenate([position, quaternion], axis=1), dtype=np.float32
    )


def _prepare_camera_integration(
    observation: Any, config: MapperCfg
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if not isinstance(observation, CameraObservation):
        raise value_error(
            "Mapper.integrate.camera_observation",
            f"expected a CameraObservation, got {type(observation).__name__}",
        )
    if observation.depth_image is None:
        raise value_error(
            "Mapper.integrate.camera_observation.depth_image",
            "CameraObservation.depth_image is required",
        )
    depth = as_numpy(
        observation.depth_image, name="Mapper.integrate.camera_observation.depth_image"
    )
    if depth.ndim != 3:
        raise value_error(
            "Mapper.integrate.camera_observation.depth_image",
            f"depth_image must be (num_cameras, H, W), got shape {tuple(depth.shape)}",
        )
    frames, height, width = (int(dim) for dim in depth.shape)
    if frames <= 0 or height <= 0 or width <= 0:
        raise value_error(
            "Mapper.integrate.camera_observation.depth_image",
            f"depth_image dimensions must be non-zero, got {tuple(depth.shape)}",
        )
    expected_cameras = int(config.num_cameras)
    if frames != expected_cameras:
        raise value_error(
            "Mapper.integrate.camera_observation.depth_image",
            f"Expected num_cameras={expected_cameras}, got depth_image batch dim {frames}",
        )
    if observation.feature_grid is not None:
        raise not_implemented_error(
            "Mapper.integrate.camera_observation.feature_grid",
            "per-block feature channels are pinned disabled in the Rust perception mapper",
        )
    if observation.instance_image is not None:
        raise not_implemented_error(
            "Mapper.integrate.camera_observation.instance_image",
            "instance storage is not implemented in the Rust perception mapper",
        )
    if observation.rgb_image is not None:
        rgb = as_numpy(
            observation.rgb_image, name="Mapper.integrate.camera_observation.rgb_image"
        )
        expected_rgb = (frames, height, width, 3)
        if tuple(rgb.shape) != expected_rgb:
            raise value_error(
                "Mapper.integrate.camera_observation.rgb_image",
                f"rgb_image must have shape {expected_rgb}, got {tuple(rgb.shape)}",
            )
        if bool(np.any(rgb != 0.0)):
            raise not_implemented_error(
                "Mapper.integrate.camera_observation.rgb_image",
                "RGB color integration is not supported: Rust perception storage has no "
                "color channel; pass None or an all-zero rgb_image for geometry-only mapping",
            )
    if observation.intrinsics is None:
        raise value_error(
            "Mapper.integrate.camera_observation.intrinsics",
            "CameraObservation.intrinsics is required",
        )
    intrinsics = as_numpy(
        observation.intrinsics, name="Mapper.integrate.camera_observation.intrinsics"
    )
    if intrinsics.shape == (3, 3):
        intrinsics = intrinsics[None, :, :]
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise value_error(
            "Mapper.integrate.camera_observation.intrinsics",
            f"intrinsics must have shape (3, 3) or (B, 3, 3), got {tuple(intrinsics.shape)}",
        )
    if intrinsics.shape[0] not in (1, frames):
        raise value_error(
            "Mapper.integrate.camera_observation.intrinsics",
            f"intrinsics batch must be 1 or match depth batch {frames}, got "
            f"{intrinsics.shape[0]}",
        )
    if intrinsics.shape[0] == 1 and frames > 1:
        intrinsics = np.repeat(intrinsics, frames, axis=0)
    for matrix in intrinsics:
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            raise value_error(
                "Mapper.integrate.camera_observation.intrinsics",
                "intrinsics focal lengths fx and fy must be positive",
            )
    poses = _pose_camera_arrays(
        observation.pose, frames, "Mapper.integrate.camera_observation"
    )
    depth_to_meter = float(observation.depth_to_meter)
    return (
        np.ascontiguousarray(depth, dtype=np.float32),
        np.ascontiguousarray(intrinsics.reshape(frames, 9), dtype=np.float32),
        poses,
        depth_to_meter,
    )


def _two_column_values(values: Any, frames: int, name: str) -> np.ndarray:
    array = as_numpy(values, name=name)
    if array.shape == (2,):
        array = array[None, :]
    if array.shape == (1, 2) and frames > 1:
        array = np.repeat(array, frames, axis=0)
    if array.shape != (frames, 2):
        raise value_error(
            name, f"must have shape ({frames}, 2) or (2,), got {tuple(array.shape)}"
        )
    return np.ascontiguousarray(array, dtype=np.float32)


def _prepare_lidar_integration(
    observation: Any, config: MapperCfg
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(observation, LidarObservation):
        raise value_error(
            "Mapper.integrate.lidar_observation",
            f"expected a LidarObservation, got {type(observation).__name__}",
        )
    if int(config.lidar_num_sensors) <= 0:
        raise value_error(
            "Mapper.integrate.lidar_observation",
            "LidarObservation was provided but lidar_num_sensors == 0; enable "
            "LiDAR integration in the mapper config",
        )
    if observation.range_image is None:
        raise value_error(
            "Mapper.integrate.lidar_observation.range_image",
            "LidarObservation.range_image is required",
        )
    ranges = as_numpy(
        observation.range_image, name="Mapper.integrate.lidar_observation.range_image"
    )
    if ranges.ndim != 3:
        raise value_error(
            "Mapper.integrate.lidar_observation.range_image",
            f"range_image must be (num_lidars, H, W), got shape {tuple(ranges.shape)}",
        )
    frames, height, width = (int(dim) for dim in ranges.shape)
    if frames != int(config.lidar_num_sensors):
        raise value_error(
            "Mapper.integrate.lidar_observation.range_image",
            f"Expected lidar_num_sensors={config.lidar_num_sensors}, got range_image "
            f"batch dim {frames}",
        )
    expected_shape = (
        frames,
        int(config.lidar_image_height) if config.lidar_image_height is not None else height,
        int(config.lidar_image_width) if config.lidar_image_width is not None else width,
    )
    if tuple(ranges.shape) != expected_shape:
        raise value_error(
            "Mapper.integrate.lidar_observation.range_image",
            f"range_image shape mismatch: expected {expected_shape}, got {tuple(ranges.shape)}",
        )
    if observation.feature_grid is not None:
        raise not_implemented_error(
            "Mapper.integrate.lidar_observation.feature_grid",
            "per-block feature channels are pinned disabled in the Rust perception mapper",
        )
    if observation.rgb_image is not None:
        rgb = as_numpy(
            observation.rgb_image, name="Mapper.integrate.lidar_observation.rgb_image"
        )
        expected_rgb = expected_shape + (3,)
        if tuple(rgb.shape) != expected_rgb:
            raise value_error(
                "Mapper.integrate.lidar_observation.rgb_image",
                f"rgb_image must have shape {expected_rgb}, got {tuple(rgb.shape)}",
            )
        if bool(np.any(rgb != 0.0)):
            raise not_implemented_error(
                "Mapper.integrate.lidar_observation.rgb_image",
                "RGB color integration is not supported: Rust perception storage has no "
                "color channel; pass None or an all-zero rgb_image for geometry-only mapping",
            )
    poses = _pose_camera_arrays(
        observation.pose, frames, "Mapper.integrate.lidar_observation"
    )
    if observation.valid_range_m is None:
        raise value_error(
            "Mapper.integrate.lidar_observation.valid_range_m",
            "LidarObservation.valid_range_m is required",
        )
    valid_range = _two_column_values(
        observation.valid_range_m,
        frames,
        "Mapper.integrate.lidar_observation.valid_range_m",
    )
    if observation.elevation_range_rad is None:
        raise value_error(
            "Mapper.integrate.lidar_observation.elevation_range_rad",
            "LidarObservation.elevation_range_rad is required",
        )
    elevation = _two_column_values(
        observation.elevation_range_rad,
        frames,
        "Mapper.integrate.lidar_observation.elevation_range_rad",
    )
    return (
        np.ascontiguousarray(ranges, dtype=np.float32),
        poses,
        valid_range,
        elevation,
    )


def _prepare_render_inputs(
    intrinsics: Any,
    pose: Any,
    image_shape: Any,
    context: str,
) -> Tuple[np.ndarray, np.ndarray, int, int, bool]:
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) != 2:
        raise value_error(
            f"{context}.image_shape",
            f"image_shape must be a (height, width) pair, got {image_shape!r}",
        )
    height = _require_int(image_shape[0], f"{context}.image_shape[0]", minimum=1)
    width = _require_int(image_shape[1], f"{context}.image_shape[1]", minimum=1)
    raw = as_numpy(intrinsics, name=f"{context}.intrinsics")
    batched = False
    if raw.ndim == 1 and raw.shape[0] == 4:
        matrices = np.array(
            [
                [raw[0], 0.0, raw[2]],
                [0.0, raw[1], raw[3]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )[None, :, :]
    elif raw.ndim == 2 and raw.shape == (3, 3):
        matrices = raw[None, :, :]
    elif raw.ndim == 2 and raw.shape[1] == 4:
        batched = True
        matrices = np.zeros((raw.shape[0], 3, 3), dtype=np.float32)
        matrices[:, 0, 0] = raw[:, 0]
        matrices[:, 1, 1] = raw[:, 1]
        matrices[:, 0, 2] = raw[:, 2]
        matrices[:, 1, 2] = raw[:, 3]
        matrices[:, 2, 2] = 1.0
    elif raw.ndim == 3 and raw.shape[1:] == (3, 3):
        batched = True
        matrices = raw
    else:
        raise value_error(
            f"{context}.intrinsics",
            "intrinsics must have shape (3, 3), (4,), (N, 3, 3), or (N, 4).",
        )
    if matrices.shape[0] <= 0:
        raise value_error(f"{context}.intrinsics", "render camera count must be positive")
    for matrix in matrices:
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            raise value_error(
                f"{context}.intrinsics", "intrinsics focal lengths fx and fy must be positive"
            )
    if not isinstance(pose, Pose):
        raise value_error(f"{context}.pose", f"pose must be a Pose, got {type(pose).__name__}")
    position = as_numpy(getattr(pose, "position", None), name=f"{context}.pose.position")
    quaternion = as_numpy(
        getattr(pose, "quaternion", None), name=f"{context}.pose.quaternion"
    )
    if position.ndim != 2 or position.shape[1] != 3:
        raise value_error(
            f"{context}.pose.position",
            f"pose.position must have shape (N, 3), got {tuple(position.shape)}.",
        )
    if quaternion.ndim != 2 or quaternion.shape[1] != 4:
        raise value_error(
            f"{context}.pose.quaternion",
            f"pose.quaternion must have shape (N, 4), got {tuple(quaternion.shape)}.",
        )
    if position.shape[0] != quaternion.shape[0]:
        raise value_error(
            f"{context}.pose",
            "pose.position and pose.quaternion must have the same camera count, got "
            f"{position.shape[0]} and {quaternion.shape[0]}.",
        )
    camera_count = int(position.shape[0])
    if matrices.shape[0] != camera_count:
        raise value_error(
            f"{context}.intrinsics",
            "intrinsics and pose must have the same camera count; got "
            f"{matrices.shape[0]} and {camera_count}.",
        )
    single_camera = camera_count == 1 and not batched
    intrinsics_matrix = np.ascontiguousarray(
        matrices.reshape(camera_count, 9), dtype=np.float32
    )
    poses = np.ascontiguousarray(
        np.concatenate([position, quaternion], axis=1), dtype=np.float32
    )
    return intrinsics_matrix, poses, height, width, single_camera


def _checkpoint_path(file_path: Any, context: str) -> str:
    try:
        path = os.fspath(file_path)
    except TypeError as error:
        raise value_error(
            context, f"file_path must be path-like, got {type(file_path).__name__}"
        ) from error
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str) or not path:
        raise value_error(context, "file_path must be a non-empty path")
    return path


class _BlockDataView:
    """Read-only view over a mapper's block storage for voxel result types."""

    def __init__(self, mapper: "Mapper") -> None:
        self._mapper = mapper

    @property
    def num_allocated(self) -> int:
        return int(self._mapper.get_stats(scan_pool=True, scan_hash=False)["num_allocated"])

    @property
    def max_blocks(self) -> int:
        return int(self._mapper.config.max_blocks)

    @property
    def block_size(self) -> int:
        return int(self._mapper.config.block_size)

    @property
    def voxel_size(self) -> float:
        return float(self._mapper.config.voxel_size)

    @property
    def truncation_distance(self) -> float:
        return float(self._mapper.config.truncation_distance)

    @property
    def grid_center(self) -> np.ndarray:
        return np.ascontiguousarray(self._mapper.config.grid_center, dtype=np.float32)

    @property
    def feature_dim(self) -> int:
        return 0

    @property
    def has_dynamic(self) -> bool:
        return True

    @property
    def has_static(self) -> bool:
        return bool(self._mapper.config.enable_static)

    @property
    def has_features(self) -> bool:
        return False

    @property
    def has_instances(self) -> bool:
        return False


class _TsdfView:
    """Read-only TSDF storage view exposed by `Mapper.tsdf`."""

    def __init__(self, mapper: "Mapper") -> None:
        self._mapper = mapper

    @property
    def grid_shape(self) -> Tuple[int, int, int]:
        return self._mapper.config.grid_shape

    @property
    def max_blocks(self) -> int:
        return int(self._mapper.config.max_blocks)

    @property
    def block_size(self) -> int:
        return int(self._mapper.config.block_size)

    @property
    def voxel_size(self) -> float:
        return float(self._mapper.config.voxel_size)

    @property
    def truncation_distance(self) -> float:
        return float(self._mapper.config.truncation_distance)

    @property
    def num_allocated(self) -> int:
        return int(self._mapper.get_stats(scan_pool=True, scan_hash=False)["num_allocated"])

    @property
    def active_blocks(self) -> int:
        return int(self._mapper.get_stats(scan_pool=True, scan_hash=False)["active_blocks"])

    def stats(self) -> dict:
        return self._mapper.get_stats(scan_pool=True, scan_hash=False)

    def memory_usage_mb(self) -> float:
        return self._mapper.memory_usage_mb()


class _IntegratorView:
    """Read-only integrator view exposed by `Mapper.integrator`."""

    def __init__(self, mapper: "Mapper") -> None:
        self._mapper = mapper

    @property
    def tsdf(self) -> _TsdfView:
        return self._mapper.tsdf

    @property
    def integrated_frames(self) -> int:
        return int(self._mapper._native_mapper.integrated_frames)

    @property
    def config(self) -> MapperCfg:
        return self._mapper.config

    def memory_usage_mb(self) -> float:
        return self._mapper.memory_usage_mb()


@dataclass
class OccupiedVoxels:
    """Extracted voxel centers and per-voxel block pool indices."""

    centers: Any
    block_idx_per_voxel: Any
    block_data: Any
    texture_colors: Optional[Any] = None
    texture_valid: Optional[Any] = None
    subvoxel_factor: int = 1

    def __len__(self) -> int:
        return int(np.asarray(self.centers).shape[0])

    def instance_state_uint16(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedVoxels.instance_state_uint16",
            "instance storage is not implemented in the Rust perception mapper",
        )

    def instance_slots_uint8(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedVoxels.instance_slots_uint8",
            "instance storage is not implemented in the Rust perception mapper",
        )

    def instance_confidence_uint8(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedVoxels.instance_confidence_uint8",
            "instance storage is not implemented in the Rust perception mapper",
        )

    def colors_uint8(self, eps: float = 1e-6, prefer_texture: bool = True) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedVoxels.colors_uint8",
            "Rust perception storage does not carry an RGB color channel",
        )

    def features(self, eps: float = 1e-6) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedVoxels.features",
            "per-block feature channels are pinned disabled in the Rust perception mapper",
        )


@dataclass
class OccupiedPoints:
    """Sampled surface points with source voxel indices."""

    positions: Any
    count: Any
    source_voxels: Any
    _block_data: Any

    def colors_uint8(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedPoints.colors_uint8",
            "Rust perception storage does not carry an RGB color channel",
        )

    def features(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedPoints.features",
            "per-block feature channels are pinned disabled in the Rust perception mapper",
        )

    def instance_state_uint16(self) -> np.ndarray:
        raise not_implemented_error(
            "OccupiedPoints.instance_state_uint16",
            "instance storage is not implemented in the Rust perception mapper",
        )


@dataclass
class MatchedVoxels:
    """Feature-matched voxels and their per-block cosine scores."""

    voxels: OccupiedVoxels
    block_pool_idx: Any
    block_scores: Any

    def __len__(self) -> int:
        if not isinstance(self.voxels, OccupiedVoxels):
            raise value_error(
                "MatchedVoxels.voxels",
                f"voxels must be an OccupiedVoxels, got {type(self.voxels).__name__}",
            )
        return len(self.voxels)

    def scores_per_voxel(self, fill_value: float = float("nan")) -> np.ndarray:
        if not isinstance(self.voxels, OccupiedVoxels):
            raise value_error(
                "MatchedVoxels.voxels",
                f"voxels must be an OccupiedVoxels, got {type(self.voxels).__name__}",
            )
        if isinstance(fill_value, (bool, np.bool_)) or not isinstance(
            fill_value, (int, float, np.integer, np.floating)
        ):
            raise value_error(
                "MatchedVoxels.scores_per_voxel.fill_value",
                f"fill_value must be a float, got {fill_value!r}",
            )
        fill = np.float32(float(fill_value))
        pool_raw = np.asarray(self.block_pool_idx)
        if pool_raw.dtype.kind not in ("i", "u") or pool_raw.ndim != 1:
            raise value_error(
                "MatchedVoxels.block_pool_idx",
                f"block_pool_idx must be a 1-D integer array, got shape {tuple(pool_raw.shape)} dtype {pool_raw.dtype}",
            )
        scores = as_numpy(self.block_scores, name="MatchedVoxels.block_scores")
        if scores.ndim != 1 or scores.shape[0] != pool_raw.shape[0]:
            raise value_error(
                "MatchedVoxels.block_scores",
                f"block_scores must have shape ({pool_raw.shape[0]},), got {tuple(scores.shape)}",
            )
        raw_num_allocated = getattr(self.voxels.block_data, "num_allocated", None)
        try:
            allocation = np.asarray(raw_num_allocated)
        except (TypeError, ValueError) as error:
            raise value_error(
                "MatchedVoxels.voxels.block_data",
                f"block_data.num_allocated is not numeric: {error}",
            ) from error
        if allocation.size != 1 or allocation.dtype.kind not in ("i", "u"):
            raise value_error(
                "MatchedVoxels.voxels.block_data",
                f"block_data.num_allocated must be an integer, got {raw_num_allocated!r}",
            )
        num_allocated = int(allocation.reshape(-1)[0])
        if num_allocated < 0:
            raise value_error(
                "MatchedVoxels.voxels.block_data",
                f"block_data.num_allocated must be non-negative, got {num_allocated}",
            )
        pool = pool_raw.astype(np.int64, copy=False)
        if pool.size and (int(pool.min()) < 0 or int(pool.max()) >= num_allocated):
            raise value_error(
                "MatchedVoxels.block_pool_idx",
                f"block_pool_idx entries must be in [0, {num_allocated})",
            )
        lookup = np.full((num_allocated,), fill, dtype=np.float32)
        if pool.size:
            lookup[pool] = scores
        voxel_pool_raw = np.asarray(self.voxels.block_idx_per_voxel)
        if voxel_pool_raw.dtype.kind not in ("i", "u") or voxel_pool_raw.ndim != 1:
            raise value_error(
                "OccupiedVoxels.block_idx_per_voxel",
                "block_idx_per_voxel must be a 1-D integer array, got shape "
                f"{tuple(voxel_pool_raw.shape)} dtype {voxel_pool_raw.dtype}",
            )
        voxel_pool = voxel_pool_raw.astype(np.int64, copy=False)
        if voxel_pool.size and (
            int(voxel_pool.min()) < 0 or int(voxel_pool.max()) >= num_allocated
        ):
            raise value_error(
                "OccupiedVoxels.block_idx_per_voxel",
                f"block_idx_per_voxel entries must be in [0, {num_allocated})",
            )
        return np.ascontiguousarray(lookup[voxel_pool], dtype=np.float32)


@dataclass
class RenderedFeatures:
    """Compact feature-grid references from a TSDF surface raycast."""

    depth: Any
    normals: Any
    valid: Any
    feature_valid: Any
    feature_block_idx: Any
    feature_node_idx: Any
    image_origin: Tuple[int, int]
    full_image_shape: Tuple[int, int]
    _warp_data: Any
    _feature_valid_storage: Any
    _feature_dim: int
    _feature_revision: int
    _feature_revision_getter: Any
    _render_generation: int
    _render_generation_getter: Any
    _gather_fp32_kernel: Any
    _gather_fp16_kernel: Any
    _single_camera: bool
    _camera_count: int

    def __post_init__(self) -> None:
        raise not_implemented_error(
            "RenderedFeatures",
            "feature rendering is disabled in the Rust perception mapper (per-block "
            "feature channel pinned off); RenderedFeatures results are not produced or faked",
        )

    def features(
        self,
        image_patch: Optional[Tuple[int, int, int, int]] = None,
        channels: Any = slice(None),
        dtype: Any = "float32",
    ) -> np.ndarray:
        raise not_implemented_error(
            "RenderedFeatures.features",
            "feature rendering is disabled in the Rust perception mapper (per-block "
            "feature channel pinned off)",
        )


class Mapper:
    """Volumetric block-sparse TSDF/ESDF mapper over `curobo-perception`.

    Construction maps `MapperCfg` onto one reusable Rust mapper and TSDF
    renderer. Feature, instance, and RGB color channels are not carried by the
    Rust reference path, so their APIs raise `NotImplementedError` instead of
    fabricating results.
    """

    def __init__(self, config: MapperCfg) -> None:
        if isinstance(config, Mapping):
            try:
                config = MapperCfg(**dict(config))
            except TypeError as error:
                raise value_error("Mapper.config", f"invalid MapperCfg fields: {error}") from error
        if not isinstance(config, MapperCfg):
            raise value_error(
                "Mapper.config", f"config must be a MapperCfg, got {type(config).__name__}"
            )
        normalize_device(config.device, context="Mapper.config.device")
        if config.seeding_method != "gather":
            raise not_implemented_error(
                "Mapper.config.seeding_method",
                f"seeding_method {config.seeding_method!r} is not implemented in the Rust "
                "mapper; only 'gather' is ported",
            )
        grid_shape = config.grid_shape
        if any(int(axis) <= 0 for axis in grid_shape):
            raise value_error("Mapper.config", f"grid_shape must be positive, got {grid_shape}")
        esdf_shape = _mapper_esdf_grid_shape(config)
        if any(int(axis) <= 0 for axis in esdf_shape):
            raise value_error("Mapper.config", f"ESDF grid shape must be positive, got {esdf_shape}")
        center = np.ascontiguousarray(config.grid_center, dtype=np.float32).reshape(3)
        native = _native.PerceptionMapper(
            [int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])],
            [int(esdf_shape[0]), int(esdf_shape[1]), int(esdf_shape[2])],
            [float(center[0]), float(center[1]), float(center[2])],
            float(config.voxel_size),
            float(config.truncation_distance),
            float(config.minimum_tsdf_weight),
            int(config.block_size),
            int(config.max_blocks),
            float(config.hash_load_factor),
            bool(config.enable_static),
            float(config.esdf_voxel_size),
            float(config.depth_minimum_distance),
            float(config.depth_maximum_distance),
            None
            if config.max_visible_blocks_per_integration is None
            else int(config.max_visible_blocks_per_integration),
            float(config.lidar_linear_interpolation_max_allowable_difference_vox),
            float(config.lidar_nearest_interpolation_max_allowable_dist_to_ray_vox),
            float(config.decay_factor),
            float(config.frustum_decay_factor),
            _DEFAULT_EXTRACTION_CAPACITY,
        )
        self.config = config
        self._native_mapper = native
        self._esdf_grid_shape = (
            int(esdf_shape[0]),
            int(esdf_shape[1]),
            int(esdf_shape[2]),
        )
        self._esdf_voxel_size = float(config.esdf_voxel_size)
        self._last_esdf_origin = np.ascontiguousarray(center, dtype=np.float32)
        self._block_data_view = _BlockDataView(self)
        self._tsdf_view = _TsdfView(self)
        self._integrator_view = _IntegratorView(self)

    @property
    def integrator(self) -> Any:
        return self._integrator_view

    @property
    def tsdf(self) -> Any:
        return self._tsdf_view

    def integrate(
        self,
        *args: Any,
        observation: Any = None,
        camera_observation: Any = None,
        lidar_observation: Any = None,
    ) -> None:
        if len(args) > 1:
            raise type_error(
                "Mapper.integrate",
                f"integrate() takes at most one positional observation, got {len(args)}.",
            )
        if args:
            if (
                observation is not None
                or camera_observation is not None
                or lidar_observation is not None
            ):
                raise type_error(
                    "Mapper.integrate",
                    "Positional observation cannot be combined with observation=, "
                    "camera_observation=, or lidar_observation=.",
                )
            observation = args[0]
        elif observation is not None:
            if camera_observation is not None or lidar_observation is not None:
                raise type_error(
                    "Mapper.integrate",
                    "observation= cannot be combined with camera_observation= or "
                    "lidar_observation=.",
                )
        if observation is not None:
            if isinstance(observation, CameraObservation):
                camera_observation = observation
            elif isinstance(observation, LidarObservation):
                lidar_observation = observation
            else:
                raise type_error(
                    "Mapper.integrate",
                    "observation must be CameraObservation or LidarObservation, got "
                    f"{type(observation).__name__}.",
                )
        if camera_observation is None and lidar_observation is None:
            raise type_error(
                "Mapper.integrate",
                "integrate() requires a camera_observation, lidar_observation, or one "
                "positional observation.",
            )
        camera_depths = camera_intrinsics = camera_poses = None
        depth_to_meter = 1.0
        if camera_observation is not None:
            (
                camera_depths,
                camera_intrinsics,
                camera_poses,
                depth_to_meter,
            ) = _prepare_camera_integration(camera_observation, self.config)
        lidar_ranges = lidar_poses = lidar_valid = lidar_elevation = None
        if lidar_observation is not None:
            (
                lidar_ranges,
                lidar_poses,
                lidar_valid,
                lidar_elevation,
            ) = _prepare_lidar_integration(lidar_observation, self.config)
        self._native_mapper.integrate(
            camera_depths,
            camera_intrinsics,
            camera_poses,
            depth_to_meter,
            lidar_ranges,
            lidar_poses,
            lidar_valid,
            lidar_elevation,
        )
        return None

    def clear_region(self, bounds_min: Any, bounds_max: Any) -> int:
        lower = _vector3(bounds_min, "Mapper.clear_region.bounds_min")
        upper = _vector3(bounds_max, "Mapper.clear_region.bounds_max")
        return int(
            self._native_mapper.clear_region(lower.tolist(), upper.tolist())
        )

    def clear_blocks(self, pool_indices: Any) -> int:
        raw = np.asarray(pool_indices)
        if raw.size == 0:
            return 0
        if raw.dtype.kind not in ("i", "u"):
            raise value_error(
                "Mapper.clear_blocks.pool_indices",
                f"pool_indices must be integers, got dtype {raw.dtype}",
            )
        flat = raw.reshape(-1).astype(np.int64, copy=False)
        if int(flat.min()) < 0 or int(flat.max()) > 0xFFFFFFFF:
            raise value_error(
                "Mapper.clear_blocks.pool_indices",
                "pool_indices must be non-negative uint32 values",
            )
        if flat.size > int(self.config.max_blocks):
            flat = flat[: int(self.config.max_blocks)]
        return int(self._native_mapper.clear_blocks(flat.tolist()))

    def clear_instance_slot(self, instance_slot: int) -> None:
        raise not_implemented_error(
            "Mapper.clear_instance_slot",
            "instance storage is not implemented in the Rust perception mapper",
        )

    def compute_esdf(
        self,
        esdf_origin: Optional[Any] = None,
        esdf_voxel_size: Optional[float] = None,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> Any:
        _reject_semantic_filter(semantic_filter, "Mapper.compute_esdf")
        origin_values = None
        if esdf_origin is not None:
            origin_values = _vector3(esdf_origin, "Mapper.compute_esdf.esdf_origin").tolist()
        voxel_size_value = None
        if esdf_voxel_size is not None:
            voxel_size_value = _positive_float(
                esdf_voxel_size, "Mapper.compute_esdf.esdf_voxel_size"
            )
        values = self._native_mapper.compute_esdf(origin_values, voxel_size_value)
        if voxel_size_value is not None:
            self._esdf_voxel_size = float(voxel_size_value)
        origin_used = (
            np.asarray(origin_values, dtype=np.float32).reshape(3)
            if origin_values is not None
            else np.ascontiguousarray(self.config.grid_center, dtype=np.float32).reshape(3)
        )
        self._last_esdf_origin = np.ascontiguousarray(origin_used, dtype=np.float32)
        nx, ny, nz = self._esdf_grid_shape
        field = np.ascontiguousarray(values, dtype=np.float32).reshape(nx, ny, nz)
        pose = [
            float(origin_used[0]),
            float(origin_used[1]),
            float(origin_used[2]),
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        dims = [
            float(nx) * self._esdf_voxel_size,
            float(ny) * self._esdf_voxel_size,
            float(nz) * self._esdf_voxel_size,
        ]
        from .scene import VoxelGrid

        return VoxelGrid(
            name="block_sparse_esdf_grid",
            pose=pose,
            dims=dims,
            voxel_size=self._esdf_voxel_size,
            feature_tensor=field,
            feature_dtype="float32",
        )

    def extract_mesh(
        self,
        refine_iterations: int = 0,
        surface_only: bool = True,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> Any:
        refine = _require_int(
            refine_iterations, "Mapper.extract_mesh.refine_iterations", minimum=0
        )
        if refine > 64:
            raise value_error(
                "Mapper.extract_mesh.refine_iterations",
                f"refine_iterations must be <= 64, got {refine}",
            )
        surface = _require_bool(surface_only, "Mapper.extract_mesh.surface_only")
        _reject_semantic_filter(semantic_filter, "Mapper.extract_mesh")
        vertices_flat, normals_flat, colors_flat = self._native_mapper.extract_mesh(
            refine, surface
        )
        vertices = np.ascontiguousarray(vertices_flat, dtype=np.float32).reshape(-1, 3)
        normals = np.ascontiguousarray(normals_flat, dtype=np.float32).reshape(-1, 3)
        colors = (
            np.ascontiguousarray(colors_flat, dtype=np.uint8).reshape(-1, 3).astype(
                np.float32
            )
            / np.float32(255.0)
        )
        if vertices.shape[0] == 0:
            raise value_error(
                "Mapper.extract_mesh",
                "mesh extraction produced no triangles for the current TSDF",
            )
        faces = np.arange(vertices.shape[0], dtype=np.int32).reshape(-1, 3)
        from .scene import Mesh

        return Mesh(
            name="block_sparse_tsdf_mesh",
            vertices=vertices,
            faces=faces,
            vertex_colors=colors,
            vertex_normals=normals,
        )

    def extract_textured_mesh(
        self,
        texture_observations: Any,
        refine_iterations: int = 0,
        surface_only: bool = True,
        camera_min_distance: Optional[float] = None,
        camera_max_distance: Optional[float] = None,
        texture_depth_tolerance_m: Optional[float] = None,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> Any:
        raise not_implemented_error(
            "Mapper.extract_textured_mesh",
            "textured mesh assembly is not implemented in the Rust perception mapper; "
            "extract_mesh returns untextured geometry",
        )

    def extract_occupied_points(
        self,
        sample_budget: int = 2000,
        *,
        instance_slot: Optional[int] = None,
        semantic_filter: Optional[SemanticFilter] = None,
        voxel_selection: Optional[Any] = None,
        seed: int = 0,
    ) -> OccupiedPoints:
        budget = _require_int(
            sample_budget, "Mapper.extract_occupied_points.sample_budget", minimum=1
        )
        if budget >= 2**31 - 1:
            raise value_error(
                "Mapper.extract_occupied_points.sample_budget",
                "sample_budget must be a positive int32 capacity",
            )
        if instance_slot is not None:
            slot = _require_int(
                instance_slot, "Mapper.extract_occupied_points.instance_slot", minimum=0
            )
            if slot > 255:
                raise value_error(
                    "Mapper.extract_occupied_points.instance_slot",
                    "instance_slot must be an integer in [0, 255]",
                )
            raise not_implemented_error(
                "Mapper.extract_occupied_points.instance_slot",
                "instance_slot requires instance storage, which is not implemented in "
                "the Rust perception mapper",
            )
        _reject_semantic_filter(semantic_filter, "Mapper.extract_occupied_points")
        seed_value = _require_int(
            seed, "Mapper.extract_occupied_points.seed", minimum=0
        )
        if seed_value >= 2**31:
            raise value_error(
                "Mapper.extract_occupied_points.seed", "seed must be a nonnegative int32"
            )
        selection_values = None
        if voxel_selection is not None:
            selection = np.asarray(voxel_selection)
            if selection.dtype.kind not in ("b", "i", "u"):
                raise value_error(
                    "Mapper.extract_occupied_points.voxel_selection",
                    f"voxel_selection must be a boolean or integer mask, got dtype {selection.dtype}",
                )
            expected_shape = (
                int(self.config.max_blocks),
                int(self.config.block_size) ** 3,
            )
            if tuple(selection.shape) != expected_shape:
                raise value_error(
                    "Mapper.extract_occupied_points.voxel_selection",
                    f"voxel_selection must have shape {expected_shape}, got "
                    f"{tuple(selection.shape)}",
                )
            selection_values = np.ascontiguousarray(
                selection.reshape(-1) != 0, dtype=np.uint8
            )
        positions_flat, sources_flat, count = self._native_mapper.extract_occupied_points(
            budget, seed_value, selection_values
        )
        accepted = int(count)
        if accepted < 0 or accepted > budget:
            raise value_error(
                "Mapper.extract_occupied_points",
                f"native accepted point count {accepted} is outside [0, {budget}]",
            )
        positions = np.zeros((budget, 3), dtype=np.float32)
        sources = np.zeros((budget, 2), dtype=np.int32)
        if accepted:
            positions[:accepted] = np.ascontiguousarray(
                positions_flat, dtype=np.float32
            ).reshape(-1, 3)
            sources[:accepted] = np.ascontiguousarray(
                sources_flat, dtype=np.int32
            ).reshape(-1, 2)
        counts = np.array([accepted], dtype=np.int32)
        return OccupiedPoints(
            positions=positions,
            count=counts,
            source_voxels=sources,
            _block_data=self._block_data_view,
        )

    def extract_occupied_voxels(
        self,
        surface_only: bool = True,
        sdf_threshold: Optional[float] = None,
        *,
        subvoxel_factor: int = 1,
        max_points: Optional[int] = None,
        texture_observations: Optional[Any] = None,
        camera_min_distance: Optional[float] = None,
        camera_max_distance: Optional[float] = None,
        texture_depth_tolerance_m: Optional[float] = None,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> OccupiedVoxels:
        surface = _require_bool(surface_only, "Mapper.extract_occupied_voxels.surface_only")
        factor = _require_int(
            subvoxel_factor,
            "Mapper.extract_occupied_voxels.subvoxel_factor",
            minimum=1,
        )
        if factor != 1:
            raise not_implemented_error(
                "Mapper.extract_occupied_voxels.subvoxel_factor",
                "subvoxel_factor > 1 requires subvoxel expansion, which is not "
                "implemented in the Rust mapper",
            )
        if max_points is not None:
            _require_int(
                max_points, "Mapper.extract_occupied_voxels.max_points", minimum=1
            )
            raise not_implemented_error(
                "Mapper.extract_occupied_voxels.max_points",
                "max_points downsampling is not implemented in the Rust mapper",
            )
        if texture_observations is not None:
            raise not_implemented_error(
                "Mapper.extract_occupied_voxels.texture_observations",
                "texture projection into occupied voxels is not implemented in the Rust "
                "mapper",
            )
        for name, value in (
            ("camera_min_distance", camera_min_distance),
            ("camera_max_distance", camera_max_distance),
            ("texture_depth_tolerance_m", texture_depth_tolerance_m),
        ):
            if value is not None:
                raise value_error(
                    f"Mapper.extract_occupied_voxels.{name}",
                    f"{name} requires texture_observations",
                )
        _reject_semantic_filter(semantic_filter, "Mapper.extract_occupied_voxels")
        if sdf_threshold is None:
            threshold = float(self.config.voxel_size)
        else:
            threshold = _require_finite_float(
                sdf_threshold,
                "Mapper.extract_occupied_voxels.sdf_threshold",
                nonnegative=True,
            )
        centers_flat, pools = self._native_mapper.extract_occupied_voxels(
            surface, threshold
        )
        centers = np.ascontiguousarray(centers_flat, dtype=np.float32).reshape(-1, 3)
        block_idx = np.ascontiguousarray(pools, dtype=np.int32).reshape(-1)
        if centers.shape[0] != block_idx.shape[0]:
            raise value_error(
                "Mapper.extract_occupied_voxels",
                "centers and block_idx_per_voxel lengths disagree",
            )
        return OccupiedVoxels(
            centers=centers,
            block_idx_per_voxel=block_idx,
            block_data=self._block_data_view,
            subvoxel_factor=1,
        )

    def extract_matching_feature_voxels(
        self,
        feature_vector: Any,
        top_k: int,
        surface_only: bool = False,
        sdf_threshold: Optional[float] = None,
        minimum_score: Optional[float] = None,
        feature_projector: Optional[Any] = None,
    ) -> MatchedVoxels:
        raise not_implemented_error(
            "Mapper.extract_matching_feature_voxels",
            "feature matching requires the per-block feature channel, which is pinned "
            "disabled in the Rust perception mapper",
        )

    def get_matching_feature_voxels(
        self,
        feature_vector: Any,
        top_k: int,
        surface_only: bool = False,
        sdf_threshold: Optional[float] = None,
        minimum_score: Optional[float] = None,
        feature_projector: Optional[Any] = None,
    ) -> MatchedVoxels:
        raise not_implemented_error(
            "Mapper.get_matching_feature_voxels",
            "feature matching requires the per-block feature channel, which is pinned "
            "disabled in the Rust perception mapper",
        )

    def reset(self) -> None:
        self._native_mapper.reset()
        self._last_esdf_origin = np.ascontiguousarray(
            self.config.grid_center, dtype=np.float32
        ).reshape(3)
        return None

    def save_blocks(self, file_path: Any) -> None:
        path = _checkpoint_path(file_path, "Mapper.save_blocks")
        data = self._native_mapper.checkpoint_bytes()
        with open(path, "wb") as handle:
            handle.write(data)
        return None

    @classmethod
    def load_blocks(
        cls,
        file_path: Any,
        target_cfg: MapperCfg,
        import_weight: Optional[float] = None,
    ) -> "Mapper":
        mapper = cls(target_cfg)
        mapper.import_blocks(file_path, import_weight=import_weight)
        return mapper

    def import_blocks(
        self,
        file_path: Any,
        import_weight: Optional[float] = None,
    ) -> int:
        path = _checkpoint_path(file_path, "Mapper.import_blocks")
        weight = None
        if import_weight is not None:
            weight = _require_finite_float(
                import_weight, "Mapper.import_blocks.import_weight", nonnegative=True
            )
            if weight <= 0.0:
                raise value_error(
                    "Mapper.import_blocks.import_weight",
                    f"import_weight must be positive, got {import_weight!r}",
                )
            if weight < float(self.config.minimum_tsdf_weight):
                raise value_error(
                    "Mapper.import_blocks.import_weight",
                    f"import_weight ({weight}) must be >= minimum_tsdf_weight "
                    f"({self.config.minimum_tsdf_weight})",
                )
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"curobo_py: Mapper.import_blocks: checkpoint file not found: {path}"
            ) from None
        return int(self._native_mapper.import_checkpoint_bytes(data, weight))

    def get_stats(self, scan_pool: bool = True, scan_hash: bool = False) -> dict:
        scan_pool_value = _require_bool(scan_pool, "Mapper.get_stats.scan_pool")
        scan_hash_value = _require_bool(scan_hash, "Mapper.get_stats.scan_hash")
        return dict(self._native_mapper.stats(scan_pool_value, scan_hash_value))

    def memory_usage_mb(self) -> float:
        return float(self._native_mapper.memory_usage_bytes()) / (1024.0 * 1024.0)

    def update_static_obstacles(self, scene: Any, env_idx: int = 0) -> None:
        raise not_implemented_error(
            "Mapper.update_static_obstacles",
            "the Rust perception mapper has no SceneData static-obstacle rasterizer",
        )

    def render(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _reject_semantic_filter(semantic_filter, "Mapper.render")
        intrinsics_matrix, poses, height, width, single = _prepare_render_inputs(
            intrinsics, pose, image_shape, "Mapper.render"
        )
        frames = int(intrinsics_matrix.shape[0])
        depth_flat, normals_flat, mask_flat = self._native_mapper.render(
            intrinsics_matrix, poses, height, width
        )
        depth = np.ascontiguousarray(depth_flat, dtype=np.float32).reshape(
            frames, height, width
        )
        normals = np.ascontiguousarray(normals_flat, dtype=np.float32).reshape(
            frames, height, width, 3
        )
        valid = np.ascontiguousarray(mask_flat, dtype=np.uint8).reshape(
            frames, height, width
        ).astype(bool)
        if single:
            return depth[0], normals[0], valid[0]
        return depth, normals, valid

    def render_features(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        image_patch: Optional[Tuple[int, int, int, int]] = None,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> RenderedFeatures:
        raise not_implemented_error(
            "Mapper.render_features",
            "feature rendering requires the per-block feature channel, which is pinned "
            "disabled in the Rust perception mapper; RenderedFeatures results are not "
            "produced or faked",
        )

    def render_color(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raise not_implemented_error(
            "Mapper.render_color",
            "RGB rendering requires the TSDF color grid, which the Rust perception "
            "storage does not carry",
        )

    def render_depth(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> np.ndarray:
        _reject_semantic_filter(semantic_filter, "Mapper.render_depth")
        depth, _, _ = self.render(intrinsics, pose, image_shape)
        return depth

    def render_color_only(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> np.ndarray:
        raise not_implemented_error(
            "Mapper.render_color_only",
            "RGB rendering requires the TSDF color grid, which the Rust perception "
            "storage does not carry",
        )

    def render_shaded(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        light_direction: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        ambient: float = 1.0,
        use_color: bool = True,
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> np.ndarray:
        use_color_flag = _require_bool(use_color, "Mapper.render_shaded.use_color")
        if use_color_flag:
            raise not_implemented_error(
                "Mapper.render_shaded",
                "use_color=True requires the TSDF RGB color grid, which the Rust "
                "perception storage does not carry; pass use_color=False for normal "
                "shading",
            )
        _reject_semantic_filter(semantic_filter, "Mapper.render_shaded")
        light = _vector3(light_direction, "Mapper.render_shaded.light_direction")
        ambient_value = _require_finite_float(ambient, "Mapper.render_shaded.ambient")
        if ambient_value < 0.0 or ambient_value > 1.0:
            raise value_error(
                "Mapper.render_shaded.ambient",
                f"ambient must be in [0, 1], got {ambient!r}",
            )
        _, normals, valid = self.render(intrinsics, pose, image_shape)
        if not isinstance(pose, Pose):
            raise value_error(
                "Mapper.render_shaded.pose", f"pose must be a Pose, got {type(pose).__name__}"
            )
        rotation = pose.get_rotation_matrix()
        if rotation is None:
            raise value_error("Mapper.render_shaded.pose", "pose has no rotation")
        rotation_array = np.ascontiguousarray(rotation, dtype=np.float32)
        if rotation_array.ndim == 2:
            rotation_array = rotation_array[None, :, :]
        camera_count = int(normals.shape[0]) if normals.ndim == 4 else 1
        if rotation_array.shape != (camera_count, 3, 3):
            raise value_error(
                "Mapper.render_shaded.pose",
                "pose rotation must have shape (cameras, 3, 3), got "
                f"{tuple(rotation_array.shape)} for {camera_count} cameras",
            )
        light_cam = light.reshape(3, 1)
        world = np.matmul(rotation_array, light_cam).reshape(camera_count, 3)
        world = world / np.maximum(
            np.linalg.norm(world, axis=1, keepdims=True), np.float32(1e-6)
        )
        if normals.ndim == 4:
            light_view = world[:, None, None, :]
        else:
            light_view = world[0][None, None, :]
        shading = np.clip(np.sum(normals * light_view, axis=-1), 0.0, 1.0)
        intensity = ambient_value + (1.0 - ambient_value) * shading
        channel = np.clip(
            intensity[..., None] * np.float32(255.0), 0.0, 255.0
        ).astype(np.uint8)
        shaded = np.repeat(channel, 3, axis=-1)
        shaded[~valid] = 0
        return shaded

    def render_depth_colormap(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> np.ndarray:
        _reject_semantic_filter(semantic_filter, "Mapper.render_depth_colormap")
        intrinsics_matrix, poses, height, width, single = _prepare_render_inputs(
            intrinsics, pose, image_shape, "Mapper.render_depth_colormap"
        )
        frames = int(intrinsics_matrix.shape[0])
        flat = self._native_mapper.render_depth_colormap(
            intrinsics_matrix, poses, height, width
        )
        colors = np.ascontiguousarray(flat, dtype=np.uint8).reshape(
            frames, height, width, 3
        )
        if single:
            return colors[0]
        return colors

    def render_normal_colormap(
        self,
        intrinsics: Any,
        pose: Pose,
        image_shape: Tuple[int, int],
        semantic_filter: Optional[SemanticFilter] = None,
    ) -> np.ndarray:
        _reject_semantic_filter(semantic_filter, "Mapper.render_normal_colormap")
        intrinsics_matrix, poses, height, width, single = _prepare_render_inputs(
            intrinsics, pose, image_shape, "Mapper.render_normal_colormap"
        )
        frames = int(intrinsics_matrix.shape[0])
        flat = self._native_mapper.render_normal_colormap(
            intrinsics_matrix, poses, height, width
        )
        colors = np.ascontiguousarray(flat, dtype=np.uint8).reshape(
            frames, height, width, 3
        )
        if single:
            return colors[0]
        return colors


# ---------------------------------------------------------------------------
# Pose detection and explicitly unsupported SDF pose detector
# ---------------------------------------------------------------------------

_DETECTOR_CFG_FIELD_MAP: dict[str, str] = {
    "n_mesh_points_coarse": "coarse stage: geometry.sample_surface_points count",
    "n_observed_points_coarse": "coarse stage: observed point resample count",
    "n_rotation_samples": (
        "coarse stage: rotation hypothesis count (identity + uniform SO(3) samples)"
    ),
    "n_iterations_coarse": "coarse native PoseDetectorConfig.max_iterations",
    "distance_threshold_coarse": (
        "coarse native PoseDetectorConfig.max_correspondence_distance"
    ),
    "n_mesh_points_fine": "fine stage: geometry.sample_surface_points count",
    "n_observed_points_fine": "fine stage: observed point resample count",
    "n_iterations_fine": "fine native PoseDetectorConfig.max_iterations",
    "distance_threshold_fine": (
        "fine native PoseDetectorConfig.max_correspondence_distance"
    ),
    "use_svd": (
        "validated API-compatibility flag; the shared Rust LM refinement uses one "
        "normal-equation solver (no SVD/Cholesky switch; documented divergence)"
    ),
    "use_huber_loss": (
        "True passes huber_delta; False maps to an effectively unbounded Huber threshold"
    ),
    "huber_delta": "native PoseDetectorConfig.huber_delta when use_huber_loss is True",
    "save_iterations": (
        "rejected when True: per-iteration transform history is not exposed by the "
        "Rust refinement (registered unsupported)"
    ),
    "device_cfg": "validated DeviceCfg label stored on PoseDetector.device_cfg (T6 policy)",
}

_DETECTOR_POSITION_TOLERANCE = 0.01
_DETECTOR_ROTATION_TOLERANCE = 0.05
_DETECTOR_MESH_HUBER_DELTA = 0.1
_DETECTOR_MINIMUM_VALID_RATIO = 0.1
_DETECTOR_NO_HUBER_DELTA = 1.0e30
_DETECTOR_CONFIDENCE_SCALE = 0.1
_DETECTOR_MIN_VALID_POINTS = 10
_DETECTOR_MIN_OBSERVED_DEPTH = 0.1


def _detector_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise value_error(
            f"DetectorCfg.{name}",
            f"expected an integer >= {minimum}, got {value!r}",
        )
    number = int(value)
    if number < minimum:
        raise value_error(f"DetectorCfg.{name}", f"must be >= {minimum}, got {value!r}")
    return number


def _detector_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise value_error(
            f"DetectorCfg.{name}", f"must be positive and finite, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise value_error(
            f"DetectorCfg.{name}", f"must be positive and finite, got {value!r}"
        )
    return number


def _detector_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise value_error(
            f"DetectorCfg.{name}",
            f"expected a bool, got {type(value).__name__} ({value!r})",
        )
    return bool(value)


@dataclass
class DetectorCfg:
    """Configuration for point-cloud pose detection."""

    #: Number of mesh surface samples used by the coarse stage.
    n_mesh_points_coarse: int = 500
    #: Number of observed points resampled for the coarse stage.
    n_observed_points_coarse: int = 2000
    #: Number of coarse-stage rotation hypotheses.
    n_rotation_samples: int = 64
    #: Iteration budget for each coarse-stage hypothesis.
    n_iterations_coarse: int = 50
    #: Maximum correspondence distance for the coarse stage in meters.
    distance_threshold_coarse: float = 0.5
    #: Number of mesh surface samples used by the fine stage.
    n_mesh_points_fine: int = 2000
    #: Number of observed points resampled for the fine stage.
    n_observed_points_fine: int = 10000
    #: Iteration budget for the fine stage.
    n_iterations_fine: int = 50
    #: Maximum correspondence distance for the fine stage in meters.
    distance_threshold_fine: float = 0.01
    #: Retained for API compatibility; the Rust refinement has one solver path.
    use_svd: bool = False
    #: Whether the shared Rust refinement uses the configured Huber threshold.
    use_huber_loss: bool = True
    #: Huber threshold in meters.
    huber_delta: float = 0.02
    #: Per-iteration debug history; True is rejected (registered unsupported).
    save_iterations: bool = False
    #: Device label configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self) -> None:
        """Validate configuration values at call time."""
        for name in (
            "n_mesh_points_coarse",
            "n_observed_points_coarse",
            "n_rotation_samples",
            "n_iterations_coarse",
            "n_mesh_points_fine",
            "n_observed_points_fine",
            "n_iterations_fine",
        ):
            _detector_int(getattr(self, name), name)
        for name in (
            "distance_threshold_coarse",
            "distance_threshold_fine",
            "huber_delta",
        ):
            _detector_positive_float(getattr(self, name), name)
        for name in ("use_svd", "use_huber_loss", "save_iterations"):
            _detector_bool(getattr(self, name), name)
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "DetectorCfg.device_cfg",
                f"expected a DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        normalize_device(
            self.device_cfg.device, context="DetectorCfg.device_cfg.device"
        )
        if self.save_iterations:
            raise not_implemented_error(
                "DetectorCfg.save_iterations",
                "per-iteration transform history is not exposed by the shared Rust "
                "pose refinement; leave save_iterations=False (registered unsupported field)",
            )


@dataclass
class DetectionResult:
    """Result from pose detection."""

    #: Refined object pose in the observed frame.
    pose: Pose
    #: Object configuration passed to the detector (joint angles or None).
    config: Optional[Any]
    #: Confidence in [0, 1] derived from the alignment error.
    confidence: float
    #: Alignment error reported by the refinement in meters.
    alignment_error: float
    #: Refinement iterations completed.
    n_iterations: int
    #: Wall-clock detection time in seconds.
    compute_time: float = 0.0


def _detector_native(
    config: DetectorCfg, *, iterations: int, distance_threshold: float
) -> Any:
    huber_delta = (
        float(config.huber_delta)
        if config.use_huber_loss
        else _DETECTOR_NO_HUBER_DELTA
    )
    return _native.PerceptionPoseDetector(
        int(iterations),
        float(_DETECTOR_POSITION_TOLERANCE),
        float(_DETECTOR_ROTATION_TOLERANCE),
        float(huber_delta),
        float(_DETECTOR_MESH_HUBER_DELTA),
        float(distance_threshold),
        float(_DETECTOR_MINIMUM_VALID_RATIO),
    )


def _detector_vector_to_pose(values: Any, context: str) -> Pose:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.shape[0] != 7:
        raise value_error(
            context, f"pose must contain 7 values (xyz, wxyz), got {array.shape[0]}"
        )
    if not np.isfinite(array).all():
        raise value_error(context, "pose must contain only finite values")
    quaternion_norm = float(np.linalg.norm(array[3:7]))
    if not math.isfinite(quaternion_norm) or quaternion_norm <= 1e-8:
        raise value_error(context, "pose quaternion must have non-zero length")
    normalized = array.copy()
    normalized[3:7] /= np.float32(quaternion_norm)
    return Pose.from_list([float(value) for value in normalized])


def _detector_pose_to_vector(pose: Pose, context: str) -> np.ndarray:
    if not isinstance(pose, Pose):
        raise value_error(context, f"expected a Pose, got {type(pose).__name__}")
    if pose.position is None or pose.quaternion is None:
        raise value_error(context, "pose.position and pose.quaternion are required")
    position = np.asarray(pose.position, dtype=np.float32)
    quaternion = np.asarray(pose.quaternion, dtype=np.float32)
    if position.size != 3 or quaternion.size != 4:
        raise value_error(
            context,
            "expected a single pose, got position shape "
            f"{position.shape} and quaternion shape {quaternion.shape}",
        )
    vector = np.concatenate([position.reshape(3), quaternion.reshape(4)]).astype(
        np.float32
    )
    if not np.isfinite(vector).all():
        raise value_error(context, "pose must contain only finite values")
    if float(np.linalg.norm(vector[3:7])) <= 1e-8:
        raise value_error(context, "pose quaternion must have non-zero length")
    return vector


def _detector_sample_quaternions(count: int) -> np.ndarray:
    quaternions = np.empty((count, 4), dtype=np.float32)
    quaternions[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if count > 1:
        rng = np.random.default_rng(0)
        u = rng.random((count - 1, 3)).astype(np.float32)
        two_pi = np.float32(2.0 * math.pi)
        r0 = np.sqrt(np.float32(1.0) - u[:, 0])
        r1 = np.sqrt(u[:, 0])
        w = r1 * np.cos(two_pi * u[:, 2])
        x = r0 * np.sin(two_pi * u[:, 1])
        y = r0 * np.cos(two_pi * u[:, 1])
        z = r1 * np.sin(two_pi * u[:, 2])
        quaternions[1:] = np.stack([w, x, y, z], axis=-1).astype(np.float32)
    return quaternions


def _detector_resample_points(
    points: np.ndarray, target_count: int, seed: int = 0
) -> np.ndarray:
    count = int(points.shape[0])
    target = int(target_count)
    if count == target:
        return np.ascontiguousarray(points, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if count > target:
        indices = rng.choice(count, size=target, replace=False)
        return np.ascontiguousarray(points[indices], dtype=np.float32)
    repeats = target // count + 1
    repeated = np.tile(points, (repeats, 1))
    indices = rng.choice(repeated.shape[0], size=target, replace=False)
    return np.ascontiguousarray(repeated[indices], dtype=np.float32)


def _detector_refine_point_cloud(
    native: Any,
    mesh_points: np.ndarray,
    mesh_normals: np.ndarray,
    observed: np.ndarray,
    seed_python: np.ndarray,
    context: str,
) -> Tuple[np.ndarray, bool, str, int, float]:
    seed_pose = _detector_vector_to_pose(seed_python, f"{context}.seed")
    seed_rust = seed_pose.inverse()
    seed_rust_vector = np.asarray(seed_rust.get_pose_vector(), dtype=np.float32).reshape(
        7
    )
    pose_rust, success, status, iterations, error = native.refine_point_cloud(
        np.ascontiguousarray(mesh_points, dtype=np.float32),
        np.ascontiguousarray(mesh_normals, dtype=np.float32),
        np.ascontiguousarray(observed, dtype=np.float32),
        np.ascontiguousarray(seed_rust_vector[:3], dtype=np.float32),
        np.ascontiguousarray(seed_rust_vector[3:], dtype=np.float32),
    )
    pose_python = _detector_vector_to_pose(pose_rust, f"{context}.pose").inverse()
    pose_python_vector = np.asarray(
        pose_python.get_pose_vector(), dtype=np.float32
    ).reshape(7)
    return pose_python_vector, bool(success), str(status), int(iterations), float(error)


def _detector_subsample(
    points: np.ndarray, normals: np.ndarray, target_count: int
) -> Tuple[np.ndarray, np.ndarray]:
    count = int(points.shape[0])
    target = min(int(target_count), count)
    if target == count:
        return points, normals
    indices = np.linspace(0, count - 1, target, dtype=np.int64)
    return (
        np.ascontiguousarray(points[indices], dtype=np.float32),
        np.ascontiguousarray(normals[indices], dtype=np.float32),
    )


def _detector_observed_points(observed_points: Any) -> np.ndarray:
    try:
        array = np.asarray(observed_points)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(
            "PoseDetector.detect_from_points.observed_points",
            f"could not convert observed points: {error}",
        ) from error
    if array.dtype.kind not in ("i", "u", "f"):
        raise value_error(
            "PoseDetector.detect_from_points.observed_points",
            f"expected a real numeric array, got dtype {array.dtype}",
        )
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3:
        raise value_error(
            "PoseDetector.detect_from_points.observed_points",
            f"observed points must have shape (N, 3), got {tuple(array.shape)}",
        )
    finite = np.isfinite(array).all(axis=1)
    return np.ascontiguousarray(array[finite], dtype=np.float32)


def _detector_extract_observed_points(camera_obs: CameraObservation) -> np.ndarray:
    pointcloud = camera_obs.get_pointcloud(project_to_pose=True)
    points = np.asarray(pointcloud, dtype=np.float32)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise value_error(
            "PoseDetector.detect.camera_obs",
            f"pointcloud must end with 3 coordinates, got shape {points.shape}",
        )
    points_flat = np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float32)
    segmentation = camera_obs.image_segmentation
    if segmentation is not None:
        mask = np.asarray(segmentation) > 0
        mask_flat = mask.reshape(-1)
        if mask_flat.shape[0] != points_flat.shape[0]:
            raise value_error(
                "PoseDetector.detect.camera_obs",
                f"image_segmentation has {mask_flat.shape[0]} entries but pointcloud "
                f"has {points_flat.shape[0]} points",
            )
        points_flat = points_flat[mask_flat]
    valid = np.isfinite(points_flat).all(axis=1)
    valid &= np.abs(points_flat[:, 2]) > np.float32(_DETECTOR_MIN_OBSERVED_DEPTH)
    return np.ascontiguousarray(points_flat[valid], dtype=np.float32)


class PoseDetector:
    """Point-cloud pose detector over the shared `curobo-perception` refinement."""

    def __init__(self, geometry: Any, config: DetectorCfg) -> None:
        if not isinstance(config, DetectorCfg):
            raise value_error(
                "PoseDetector.config",
                f"config must be a DetectorCfg, got {type(config).__name__}",
            )
        if not callable(getattr(geometry, "sample_surface_points", None)) or not callable(
            getattr(geometry, "get_dof", None)
        ):
            raise value_error(
                "PoseDetector.geometry",
                "geometry must provide sample_surface_points(n) and get_dof(); "
                f"got {type(geometry).__name__}",
            )
        self.geometry = geometry
        self.config = config
        self.device_cfg = config.device_cfg
        self._native_fine = _detector_native(
            config,
            iterations=config.n_iterations_fine,
            distance_threshold=config.distance_threshold_fine,
        )
        self._native_coarse = _detector_native(
            config,
            iterations=config.n_iterations_coarse,
            distance_threshold=config.distance_threshold_coarse,
        )

    def detect(self, camera_obs: CameraObservation, config: Any) -> DetectionResult:
        """Detect an object pose from a camera observation."""
        if not isinstance(camera_obs, CameraObservation):
            raise value_error(
                "PoseDetector.detect.camera_obs",
                f"camera_obs must be a CameraObservation, got {type(camera_obs).__name__}",
            )
        observed_points = _detector_extract_observed_points(camera_obs)
        return self.detect_from_points(observed_points, config)

    def detect_from_points(
        self,
        observed_points: Any,
        config: Any,
        initial_pose: Optional[Pose] = None,
    ) -> DetectionResult:
        """Detect an object pose from observed 3D points."""
        started = time.perf_counter()
        points = _detector_observed_points(observed_points)
        if points.shape[0] < _DETECTOR_MIN_VALID_POINTS:
            raise value_error(
                "PoseDetector.detect_from_points.observed_points",
                f"Not enough valid points: {points.shape[0]}",
            )
        seed: Optional[np.ndarray] = None
        if initial_pose is not None:
            seed = _detector_pose_to_vector(
                initial_pose, "PoseDetector.detect_from_points.initial_pose"
            )
        dof = int(self.geometry.get_dof())
        if dof > 0:
            update = getattr(self.geometry, "update", None)
            if not callable(update):
                raise value_error(
                    "PoseDetector.geometry.update",
                    "articulated geometry must provide update(config)",
                )
            update(config)
        mesh_count = max(
            int(self.config.n_mesh_points_coarse), int(self.config.n_mesh_points_fine)
        )
        mesh_points, mesh_normals = self._sample_geometry(mesh_count)
        best_hypothesis = 0
        if seed is None:
            coarse_points, coarse_normals = _detector_subsample(
                mesh_points, mesh_normals, int(self.config.n_mesh_points_coarse)
            )
            seed, best_hypothesis = self._detect_coarse(
                points, coarse_points, coarse_normals
            )
        observed = _detector_resample_points(
            points, int(self.config.n_observed_points_fine)
        )
        fine_points, fine_normals = _detector_subsample(
            mesh_points, mesh_normals, int(self.config.n_mesh_points_fine)
        )
        pose_vector, _success, _status, iterations, error = (
            _detector_refine_point_cloud(
                self._native_fine,
                fine_points,
                fine_normals,
                observed,
                seed,
                "PoseDetector.detect_from_points",
            )
        )
        alignment_error = float(error)
        if math.isnan(alignment_error):
            alignment_error = float("inf")
        confidence = (
            0.0
            if not math.isfinite(alignment_error)
            else 1.0 - min(alignment_error / _DETECTOR_CONFIDENCE_SCALE, 1.0)
        )
        confidence = float(min(max(confidence, 0.0), 1.0))
        result = DetectionResult(
            pose=_detector_vector_to_pose(
                pose_vector, "PoseDetector.detect_from_points.pose"
            ),
            config=config,
            confidence=confidence,
            alignment_error=alignment_error,
            n_iterations=int(iterations),
            compute_time=float(time.perf_counter() - started),
        )
        result.coarse_iterations = None
        result.fine_iterations = None
        result.best_hypothesis = int(best_hypothesis)
        return result

    def _detect_coarse(
        self,
        points: np.ndarray,
        mesh_points: np.ndarray,
        mesh_normals: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        observed = _detector_resample_points(
            points, int(self.config.n_observed_points_coarse)
        )
        quaternions = _detector_sample_quaternions(
            int(self.config.n_rotation_samples)
        )
        mean = observed.mean(axis=0).astype(np.float32)
        best_pose = np.concatenate(
            [mean, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]
        ).astype(np.float32)
        best_error = float("inf")
        best_index = 0
        for index in range(quaternions.shape[0]):
            seed = np.concatenate([mean, quaternions[index]]).astype(np.float32)
            pose_vector, _success, _status, _iterations, error = (
                _detector_refine_point_cloud(
                    self._native_coarse,
                    mesh_points,
                    mesh_normals,
                    observed,
                    seed,
                    "PoseDetector.detect_from_points.coarse",
                )
            )
            value = float(error)
            if value < best_error:
                best_error = value
                best_pose = pose_vector
                best_index = index
        return best_pose, best_index

    def _sample_geometry(self, count: int) -> Tuple[np.ndarray, np.ndarray]:
        sampled = self.geometry.sample_surface_points(count)
        if not isinstance(sampled, (tuple, list)) or len(sampled) != 2:
            raise value_error(
                "PoseDetector.geometry",
                "sample_surface_points must return (points, normals)",
            )
        try:
            points = np.ascontiguousarray(np.asarray(sampled[0], dtype=np.float32))
            normals = np.ascontiguousarray(np.asarray(sampled[1], dtype=np.float32))
        except (TypeError, ValueError, OverflowError) as error:
            raise value_error(
                "PoseDetector.geometry",
                f"could not convert sampled surface points: {error}",
            ) from error
        if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
            raise value_error(
                "PoseDetector.geometry",
                "sample_surface_points must return matching (N, 3) points and normals, "
                f"got {points.shape} and {normals.shape}",
            )
        if points.shape[0] < 3:
            raise value_error(
                "PoseDetector.geometry",
                f"sample_surface_points returned {points.shape[0]} points; "
                "at least 3 are required",
            )
        if not (np.isfinite(points).all() and np.isfinite(normals).all()):
            raise value_error(
                "PoseDetector.geometry",
                "sampled points and normals must contain only finite values",
            )
        return points, normals


def _sdf_pose_detector_error(operation: str) -> NotImplementedError:
    return not_implemented_error(
        operation,
        "SDF/Langevin pose detection is not implemented in the Rust perception crate; "
        "only point-cloud ICP refinement is ported, and curobo_perception raycast TSDF "
        "refinement is not SDF object pose detection",
    )


@dataclass
class SDFDetectorCfg:
    """Configuration for the unported SDF-based pose detector."""

    #: Maximum Levenberg-Marquardt iterations.
    max_iterations: int = 100
    #: Iterations per inner pass.
    inner_iterations: int = 25
    #: Translation convergence threshold in meters.
    convergence_threshold: float = 1e-5
    #: Rotation convergence threshold in radians.
    rotation_convergence_threshold: float = 1e-5
    #: Whether CUDA graph capture would be used.
    use_cuda_graph: bool = True
    #: Maximum correspondence distance in meters.
    distance_threshold: float = 0.2
    #: Minimum ratio of valid correspondences.
    min_valid_ratio: float = 0.1
    #: Whether Huber loss is enabled.
    use_huber: bool = True
    #: Huber threshold in meters.
    huber_delta: float = 0.1
    #: Initial Levenberg-Marquardt damping.
    lambda_initial: float = 1e-3
    #: Damping multiplier and divisor per step.
    lambda_factor: float = 10.0
    #: Smallest damping.
    lambda_min: float = 1e-7
    #: Largest damping.
    lambda_max: float = 1e7
    #: Minimum trust ratio for step acceptance.
    rho_min: float = 0.25
    #: Number of observed points to use.
    n_points: int = 5000
    #: Device label configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self) -> None:
        raise _sdf_pose_detector_error("SDFDetectorCfg")

    @property
    def max_distance(self) -> float:
        return self.distance_threshold


class SDFPoseDetector:
    """SDF-based pose detector, explicitly unsupported in the Rust port."""

    def __init__(self, robot_mesh: RobotMesh, config: Optional[SDFDetectorCfg] = None) -> None:
        self.robot_mesh = robot_mesh
        self.config = config
        self.device = getattr(robot_mesh, "device", None)
        raise _sdf_pose_detector_error("SDFPoseDetector")

    def detect(
        self,
        camera_obs: CameraObservation,
        config: Optional[Any] = None,
        initial_pose: Optional[Pose] = None,
    ) -> DetectionResult:
        raise _sdf_pose_detector_error("SDFPoseDetector.detect")

    def detect_from_points(
        self,
        observed_points: Any,
        config: Optional[Any] = None,
        initial_pose: Optional[Pose] = None,
    ) -> DetectionResult:
        raise _sdf_pose_detector_error("SDFPoseDetector.detect_from_points")

