# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Perception configuration types for volumetric mapping and depth filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ._compat import as_numpy, normalize_device
from ._errors import not_implemented_error, value_error

__all__ = ["MapperCfg"]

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
