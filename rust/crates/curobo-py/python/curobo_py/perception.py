# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Perception configuration, depth filter, segmenter, semantic filter and robot mesh."""

from __future__ import annotations

import itertools
import math
import tempfile
from dataclasses import dataclass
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
from .types import DeviceCfg, JointState, KinematicsState, Pose, ToolPose

__all__ = [
    "FilterDepth",
    "MapperCfg",
    "RobotMesh",
    "RobotSegmenter",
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
