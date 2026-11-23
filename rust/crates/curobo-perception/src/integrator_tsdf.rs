// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block-sparse TSDF integration, frustum-aware decay, and recycling.
//!
//! Rust counterpart of
//! `curobo/_src/perception/mapper/integrator_tsdf.py` together with the launch
//! wrappers in `kernel/wp_integrate_camera_project.py`,
//! `kernel/wp_integrate_lidar_project.py`, and `kernel/wp_decay.py`.
//!
//! One integrator owns the per-frame scratch (a visible-block set with an epoch
//! mark per pool index), so a frame performs no heap allocation once the block
//! pool exists. Both sensor paths write only the dynamic channel
//! (`[sum(sdf * weight), sum(weight)]`); the optional static channel is never
//! written by integration, decay scales only dynamic weights, and recycling
//! keeps every block that still holds static data.
//!
//! # Weighting
//!
//! Python's `compute_tsdf_weight` keeps the inverse-square depth term commented
//! out (`depth_weight = 1.0`) and clamps to `[0.001, 1000.0]`, so the live
//! observation weight is the constant [`tsdf_observation_weight`]. Camera
//! integration multiplies it by the pixel-coverage factor
//! `max((fx * voxel / z) * (fy * voxel / z), 1)`; LiDAR integration uses the
//! constant alone. The commented-out term is mirrored rather than re-enabled:
//! behaviour is the contract, and the clamp keeps the hook for the documented
//! `1 / depth**2` weighting.
//!
//! # Sensor count
//!
//! Python launches one kernel over all cameras (or LiDARs) of a frame. The
//! crate's observations are per sensor, so a multi-sensor frame is one
//! [`TsdfIntegrator::integrate_camera`] / [`TsdfIntegrator::integrate_lidar`]
//! call per sensor: accumulation into the same voxel pair is additive, which is
//! what the Python per-voxel sensor loop computes.
//!
//! # Units
//!
//! Camera depth is `stored value * depth_to_meter` metres, the crate's camera
//! observation convention; range images carry metres. All distances, tolerances,
//! and decay factors are metres and dimensionless ratios respectively.

use std::f32::consts::PI;

use crate::error::{MapperError, MapperResult};
use crate::mapper_capacity::{DEFAULT_DEPTH_MAXIMUM_M, DEFAULT_DEPTH_MINIMUM_M};
use crate::observation::{CameraObservationView, LidarRangeImage};
use crate::storage::{BlockSparseStorage, StorageConfig};
use crate::tsdf_geometry::{RigidTransform, VoxelGeometry};
use crate::{project_camera, project_lidar};

/// Lower clamp of one observation's fusion weight (`compute_tsdf_weight`).
pub const TSDF_WEIGHT_MIN: f32 = 0.001;
/// Upper clamp of one observation's fusion weight (`compute_tsdf_weight`).
pub const TSDF_WEIGHT_MAX: f32 = 1000.0;

/// Step divisor that keeps a ray march from skipping a block corner
/// (`safe_step = block_extent / 1.42` in the Python kernels).
const SAFE_STEP_DIVISOR: f32 = 1.42;

/// Weight of one valid depth or range sample.
///
/// Python's live kernel returns `clamp(1.0, 0.001, 1000.0)`; the inverse-square
/// depth term is commented out in `compute_tsdf_weight` and is not re-enabled
/// here, so every observation counts once before the camera coverage factor.
#[must_use]
pub fn tsdf_observation_weight() -> f32 {
    1.0_f32.clamp(TSDF_WEIGHT_MIN, TSDF_WEIGHT_MAX)
}

/// Depth range, truncation, and ray-march sampling shared by both sensor paths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FusionParams {
    pub(crate) depth_min: f32,
    pub(crate) depth_max: f32,
    pub(crate) truncation: f32,
    pub(crate) voxel_size: f32,
    pub(crate) step: f32,
    pub(crate) num_samples: u32,
}

impl FusionParams {
    /// Derives the march step and sample count for `config`, mirroring
    /// `builder_block_sparse_kernel._resolve_num_samples`.
    pub(crate) fn new(config: &StorageConfig, depth_min: f32, depth_max: f32) -> Self {
        let step = (config.block_size as f32 * config.voxel_size) / SAFE_STEP_DIVISOR;
        let num_samples = if step <= 0.0 {
            1
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let samples = (2.0 * config.truncation_distance / step).ceil() as u32 + 1;
            samples
        };
        Self {
            depth_min,
            depth_max,
            truncation: config.truncation_distance,
            voxel_size: config.voxel_size,
            step,
            num_samples,
        }
    }
}

/// LiDAR range-lookup tolerances in metres, converted from voxel counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LidarTolerances {
    pub(crate) linear_max_difference: f32,
    pub(crate) nearest_max_distance_to_ray: f32,
}

impl LidarTolerances {
    fn new(voxel_size: f32, linear_vox: f32, nearest_vox: f32) -> Self {
        Self {
            linear_max_difference: linear_vox * voxel_size,
            nearest_max_distance_to_ray: nearest_vox * voxel_size,
        }
    }
}

/// Per-frame visible-block set with one epoch mark per pool index.
#[derive(Debug)]
pub(crate) struct VisibleScratch {
    epoch: u32,
    marks: Vec<u32>,
    visible: Vec<u32>,
    allocated: u32,
    allocation_failures: u32,
    updated: u32,
}

impl VisibleScratch {
    pub(crate) fn new(max_blocks: u32, capacity: u32) -> Self {
        Self {
            epoch: 0,
            marks: vec![0; max_blocks as usize],
            visible: Vec::with_capacity(capacity as usize),
            allocated: 0,
            allocation_failures: 0,
            updated: 0,
        }
    }

    pub(crate) fn begin_frame(&mut self) {
        self.epoch += 1;
        if self.epoch >= i32::MAX as u32 {
            self.marks.fill(0);
            self.epoch = 1;
        }
        self.visible.clear();
        self.allocated = 0;
        self.allocation_failures = 0;
        self.updated = 0;
    }

    /// Allocates the block holding `key` and records it once for this frame.
    ///
    /// A pool or hash-table failure is counted instead of aborting the frame,
    /// matching Python's allocation-failure counter; any other storage error
    /// propagates.
    pub(crate) fn allocate(
        &mut self,
        storage: &mut BlockSparseStorage,
        key: [i32; 3],
    ) -> MapperResult<()> {
        let existed = storage.find_block(key).is_some();
        match storage.allocate_block(key) {
            Ok(pool_idx) => {
                if !existed {
                    self.allocated += 1;
                }
                self.record(pool_idx)
            }
            Err(
                MapperError::Capacity | MapperError::HashTableFull | MapperError::InvalidBlockCoord,
            ) => {
                self.allocation_failures += 1;
                Ok(())
            }
            Err(other) => Err(other),
        }
    }

    fn record(&mut self, pool_idx: u32) -> MapperResult<()> {
        let index = pool_idx as usize;
        if self.marks[index] == self.epoch {
            return Ok(());
        }
        if self.visible.len() == self.visible.capacity() {
            return Err(MapperError::VisibleCapacity);
        }
        self.marks[index] = self.epoch;
        self.visible.push(pool_idx);
        Ok(())
    }

    pub(crate) fn visible(&self) -> &[u32] {
        &self.visible
    }

    pub(crate) fn visible_len(&self) -> u32 {
        #[allow(clippy::cast_possible_truncation)]
        let len = self.visible.len() as u32;
        len
    }

    pub(crate) fn set_updated(&mut self, updated: u32) {
        self.updated = updated;
    }

    fn stats(&self) -> IntegrationStats {
        IntegrationStats {
            visible_blocks: self.visible_len(),
            allocated_blocks: self.allocated,
            updated_voxels: self.updated,
            allocation_failures: self.allocation_failures,
        }
    }
}

/// User-facing integration settings.
///
/// Defaults match `BlockSparseTSDFIntegratorCfg`: a 0.1 m minimum and 10 m
/// maximum depth, a visible-block cap equal to the storage pool size, and the
/// 2.0-voxel / 0.5-voxel LiDAR interpolation tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegratorConfig {
    /// Minimum accepted depth or range in metres.
    pub depth_min: f32,
    /// Maximum accepted depth or range in metres.
    pub depth_max: f32,
    /// Cap on blocks touched by one sensor pass; `None` uses the pool size.
    pub max_visible_blocks: Option<u32>,
    /// Bilinear-versus-nearest LiDAR tolerance in voxels.
    pub lidar_linear_interpolation_max_difference_vox: f32,
    /// Nearest-ray LiDAR tolerance in voxels.
    pub lidar_nearest_max_distance_to_ray_vox: f32,
}

impl Default for IntegratorConfig {
    fn default() -> Self {
        Self {
            depth_min: DEFAULT_DEPTH_MINIMUM_M,
            depth_max: DEFAULT_DEPTH_MAXIMUM_M,
            max_visible_blocks: None,
            lidar_linear_interpolation_max_difference_vox: 2.0,
            lidar_nearest_max_distance_to_ray_vox: 0.5,
        }
    }
}

impl IntegratorConfig {
    /// Builds the default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self, storage_config: &StorageConfig) -> MapperResult<u32> {
        let finite_positive = |value: f32| value.is_finite() && value > 0.0;
        if !finite_positive(self.depth_min)
            || !finite_positive(self.depth_max)
            || self.depth_max <= self.depth_min
        {
            return Err(MapperError::InvalidConfig);
        }
        if !finite_positive(self.lidar_linear_interpolation_max_difference_vox)
            || !finite_positive(self.lidar_nearest_max_distance_to_ray_vox)
        {
            return Err(MapperError::InvalidConfig);
        }
        let max_visible = self.max_visible_blocks.unwrap_or(storage_config.max_blocks);
        if max_visible == 0 || max_visible > storage_config.max_blocks {
            return Err(MapperError::InvalidConfig);
        }
        Ok(max_visible)
    }
}

/// Outcome of one camera or LiDAR integration pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IntegrationStats {
    /// Distinct blocks visible to the sensor in this pass.
    pub visible_blocks: u32,
    /// Blocks newly allocated by this pass.
    pub allocated_blocks: u32,
    /// Voxels that received non-zero weight.
    pub updated_voxels: u32,
    /// Ray-march samples whose block could not be allocated.
    pub allocation_failures: u32,
}

/// Outcome of one decay and recycle pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecayStats {
    /// Blocks returned to the free list by this pass.
    pub recycled: u32,
    /// Blocks still active after recycling.
    pub active_blocks: u32,
}

/// Camera and LiDAR TSDF integrator over one [`BlockSparseStorage`].
///
/// Construct once per storage geometry, then reuse for every frame; the
/// per-frame scratch is allocated here, never inside a pass.
#[derive(Debug)]
pub struct TsdfIntegrator {
    config: IntegratorConfig,
    storage_config: StorageConfig,
    geometry: VoxelGeometry,
    params: FusionParams,
    tolerances: LidarTolerances,
    max_visible_blocks: u32,
    scratch: VisibleScratch,
}

impl TsdfIntegrator {
    /// Validates `config` against `storage_config` and allocates the frame scratch.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the depth range is not
    /// `0 < depth_min < depth_max`, a LiDAR tolerance is not positive, or the
    /// visible cap is outside `(0, storage max_blocks]`.
    pub fn new(storage_config: &StorageConfig, config: IntegratorConfig) -> MapperResult<Self> {
        let max_visible_blocks = config.validate(storage_config)?;
        let params = FusionParams::new(storage_config, config.depth_min, config.depth_max);
        let tolerances = LidarTolerances::new(
            storage_config.voxel_size,
            config.lidar_linear_interpolation_max_difference_vox,
            config.lidar_nearest_max_distance_to_ray_vox,
        );
        Ok(Self {
            config,
            storage_config: *storage_config,
            geometry: VoxelGeometry::from_config(storage_config),
            params,
            tolerances,
            max_visible_blocks,
            scratch: VisibleScratch::new(storage_config.max_blocks, max_visible_blocks),
        })
    }

    /// Returns the integration settings.
    #[must_use]
    pub fn config(&self) -> &IntegratorConfig {
        &self.config
    }

    /// Returns the coordinate frame derived from the storage configuration.
    #[must_use]
    pub fn geometry(&self) -> &VoxelGeometry {
        &self.geometry
    }

    /// Returns the resolved per-pass visible-block cap.
    #[must_use]
    pub fn max_visible_blocks(&self) -> u32 {
        self.max_visible_blocks
    }

    /// Returns the ray-march step in metres (`block_extent / 1.42`).
    #[must_use]
    pub fn march_step(&self) -> f32 {
        self.params.step
    }

    /// Returns the ray-march sample count per pixel.
    #[must_use]
    pub fn march_samples(&self) -> u32 {
        self.params.num_samples
    }

    /// Integrates one camera frame and refreshes the block weight sums.
    ///
    /// A frame with no valid depth sample (all zeros, all outside the depth
    /// range) is a successful no-op: it allocates nothing and reports
    /// `visible_blocks == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when `storage` was built from a
    /// different geometry, [`MapperError::VisibleCapacity`] when the frame
    /// touches more than [`Self::max_visible_blocks`] blocks, and propagates
    /// storage errors.
    pub fn integrate_camera(
        &mut self,
        storage: &mut BlockSparseStorage,
        view: &CameraObservationView<'_>,
    ) -> MapperResult<IntegrationStats> {
        self.check_geometry(storage)?;
        let frame = project_camera::CameraFrame::from_view(view);
        self.scratch.begin_frame();
        project_camera::allocate_visible_blocks(
            &self.geometry,
            storage,
            &mut self.scratch,
            &frame,
            &self.params,
        )?;
        if self.scratch.visible_len() == 0 {
            return Ok(self.scratch.stats());
        }
        let mut updated = 0;
        project_camera::fuse_visible_blocks(
            &self.geometry,
            storage,
            self.scratch.visible(),
            &frame,
            &self.params,
            &mut updated,
        )?;
        self.scratch.set_updated(updated);
        storage.refresh_weight_sums();
        Ok(self.scratch.stats())
    }

    /// Integrates one LiDAR range image and refreshes the block weight sums.
    ///
    /// A range image with no valid sample (all zeros, all outside the sensor's
    /// valid range) is a successful no-op with `visible_blocks == 0`.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::integrate_camera`].
    pub fn integrate_lidar(
        &mut self,
        storage: &mut BlockSparseStorage,
        image: &LidarRangeImage<'_>,
    ) -> MapperResult<IntegrationStats> {
        self.check_geometry(storage)?;
        self.scratch.begin_frame();
        project_lidar::allocate_visible_blocks(
            &self.geometry,
            storage,
            &mut self.scratch,
            image,
            &self.params,
        )?;
        if self.scratch.visible_len() == 0 {
            return Ok(self.scratch.stats());
        }
        let mut updated = 0;
        project_lidar::fuse_visible_blocks(
            &self.geometry,
            storage,
            self.scratch.visible(),
            image,
            &self.tolerances,
            &self.params,
            &mut updated,
        )?;
        self.scratch.set_updated(updated);
        storage.refresh_weight_sums();
        Ok(self.scratch.stats())
    }

    /// Marks the blocks whose circumscribed sphere intersects a camera frustum.
    ///
    /// Returns the number of blocks marked. Mirrors
    /// `mark_blocks_in_frustum_kernel`: the depth test uses the block sphere,
    /// a block whose center is at or behind the camera plane (`z < 0.01`) is
    /// marked unconditionally, and the image test widens the projection by the
    /// block's pixel radius.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] on a geometry mismatch.
    pub fn mark_camera_frustum(
        &self,
        storage: &mut BlockSparseStorage,
        view: &CameraObservationView<'_>,
    ) -> MapperResult<u32> {
        self.check_geometry(storage)?;
        let frustum = CameraFrustum {
            transform: RigidTransform::from_pose(view.pose()),
            intrinsics: view.intrinsics(),
            width: view.width() as f32,
            height: view.height() as f32,
            depth_min: self.params.depth_min,
            depth_max: self.params.depth_max,
            radius: self.geometry.block_radius(),
        };
        let geometry = &self.geometry;
        Ok(storage.mark_frustum_where(|key| frustum.marks(geometry, key)))
    }

    /// Marks the blocks whose circumscribed sphere intersects a LiDAR frustum.
    ///
    /// Returns the number of blocks marked. Mirrors
    /// `mark_lidar_blocks_in_frustum_kernel`: the range test uses the block
    /// sphere, the elevation test widens by the block's angular radius, and a
    /// single-row image compares only against the mid elevation.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] on a geometry mismatch.
    pub fn mark_lidar_frustum(
        &self,
        storage: &mut BlockSparseStorage,
        image: &LidarRangeImage<'_>,
    ) -> MapperResult<u32> {
        self.check_geometry(storage)?;
        let [min_range, max_range] = image.valid_range();
        let [min_elevation, max_elevation] = image.elevation_range();
        let frustum = LidarFrustum {
            transform: RigidTransform::from_pose(image.pose()),
            min_range,
            max_range,
            min_elevation,
            max_elevation,
            image_height: image.height(),
            radius: self.geometry.block_radius(),
        };
        let geometry = &self.geometry;
        Ok(storage.mark_frustum_where(|key| frustum.marks(geometry, key)))
    }

    /// Scales every dynamic weight by `decay_factor` and recycles empty blocks.
    ///
    /// Mirrors `decay_and_recycle`: weights decay, block weight sums are
    /// recomputed, and blocks below the empty threshold are recycled. Static
    /// voxels are untouched and keep their block alive.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when `decay_factor` is not finite
    /// and in `[0, 1]`, or on a geometry mismatch.
    pub fn decay_uniform(
        &mut self,
        storage: &mut BlockSparseStorage,
        decay_factor: f32,
    ) -> MapperResult<DecayStats> {
        self.check_geometry(storage)?;
        storage.apply_decay(decay_factor, 1.0)?;
        Ok(self.recycle(storage))
    }

    /// Marks the supplied sensor frusta, then decays in-frustum blocks by
    /// `time_decay * frustum_decay` and every other block by `time_decay`.
    ///
    /// Mirrors `decay_frustum_aware_multi_sensor`: frustum flags are cleared
    /// first, sensors are marked only when `frustum_decay < 1.0` (any value at
    /// or above 1.0 disables the extra in-view decay, as the Python kernel's
    /// flag does), static data is not decayed, and empty blocks are recycled.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when either factor is not finite
    /// and in `[0, 1]`, or on a geometry mismatch.
    pub fn decay_frustum_aware(
        &mut self,
        storage: &mut BlockSparseStorage,
        cameras: &[CameraObservationView<'_>],
        lidars: &[LidarRangeImage<'_>],
        time_decay: f32,
        frustum_decay: f32,
    ) -> MapperResult<DecayStats> {
        self.check_geometry(storage)?;
        storage.begin_frame();
        if frustum_decay < 1.0 {
            for view in cameras {
                self.mark_camera_frustum(storage, view)?;
            }
            for image in lidars {
                self.mark_lidar_frustum(storage, image)?;
            }
        }
        storage.apply_decay(time_decay, frustum_decay.min(1.0))?;
        Ok(self.recycle(storage))
    }

    fn recycle(&self, storage: &mut BlockSparseStorage) -> DecayStats {
        DecayStats {
            recycled: storage.recycle_empty_blocks(),
            active_blocks: storage.active_blocks(),
        }
    }

    fn check_geometry(&self, storage: &BlockSparseStorage) -> MapperResult<()> {
        if storage.config() != &self.storage_config {
            return Err(MapperError::InvalidConfig);
        }
        Ok(())
    }
}

/// Geometric frustum test behind [`TsdfIntegrator::mark_camera_frustum`].
#[derive(Debug, Clone, Copy)]
struct CameraFrustum {
    transform: RigidTransform,
    intrinsics: [f32; 9],
    width: f32,
    height: f32,
    depth_min: f32,
    depth_max: f32,
    radius: f32,
}

impl CameraFrustum {
    fn marks(&self, geometry: &VoxelGeometry, key: [i32; 3]) -> bool {
        let block = self.transform.to_local(geometry.block_center(key));
        let z_cam = block[2];
        if z_cam + self.radius < self.depth_min {
            return false;
        }
        if z_cam - self.radius > self.depth_max {
            return false;
        }
        if z_cam < 0.01 {
            return true;
        }
        let [fx, _, cx, _, fy, cy, _, _, _] = self.intrinsics;
        let u = fx * block[0] / z_cam + cx;
        let v = fy * block[1] / z_cam + cy;
        let radius_x = fx * self.radius / z_cam;
        let radius_y = fy * self.radius / z_cam;
        if u + radius_x < 0.0 {
            return false;
        }
        if u - radius_x > self.width {
            return false;
        }
        if v + radius_y < 0.0 {
            return false;
        }
        if v - radius_y > self.height {
            return false;
        }
        true
    }
}

/// Geometric frustum test behind [`TsdfIntegrator::mark_lidar_frustum`].
#[derive(Debug, Clone, Copy)]
struct LidarFrustum {
    transform: RigidTransform,
    min_range: f32,
    max_range: f32,
    min_elevation: f32,
    max_elevation: f32,
    image_height: usize,
    radius: f32,
}

impl LidarFrustum {
    fn marks(&self, geometry: &VoxelGeometry, key: [i32; 3]) -> bool {
        let block = self.transform.to_local(geometry.block_center(key));
        let range_center = (block[0] * block[0] + block[1] * block[1] + block[2] * block[2]).sqrt();
        if range_center + self.radius < self.min_range {
            return false;
        }
        if range_center - self.radius > self.max_range {
            return false;
        }
        let horizontal = (block[0] * block[0] + block[1] * block[1]).sqrt();
        let elevation = block[2].atan2(horizontal);
        let angular_radius = if range_center > self.radius {
            (self.radius / range_center).clamp(0.0, 1.0).asin()
        } else {
            PI
        };
        if self.image_height == 1 {
            let fixed_elevation = (self.min_elevation + self.max_elevation) * 0.5;
            return (elevation - fixed_elevation).abs() <= angular_radius;
        }
        if elevation + angular_radius < self.min_elevation {
            return false;
        }
        if elevation - angular_radius > self.max_elevation {
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapper_capacity::{DEFAULT_TRUNCATION_DISTANCE_M, DEFAULT_VOXEL_SIZE_M};

    fn storage_config() -> StorageConfig {
        let mut config = StorageConfig::new([16, 16, 16]);
        config.voxel_size = 0.1;
        config.block_size = 4;
        config.truncation_distance = 0.2;
        config.max_blocks = 64;
        config
    }

    #[test]
    fn march_geometry_matches_the_python_sample_count() {
        let config = storage_config();
        let integrator =
            TsdfIntegrator::new(&config, IntegratorConfig::new()).expect("valid integrator");
        let step = 4.0 * 0.1 / 1.42;
        assert!((integrator.march_step() - step).abs() < 1e-6);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let expected = (2.0 * 0.2 / step).ceil() as u32 + 1;
        assert_eq!(integrator.march_samples(), expected);
        assert_eq!(integrator.march_samples(), 3);
    }

    #[test]
    fn visible_cap_must_fit_the_pool() {
        let config = storage_config();
        let mut settings = IntegratorConfig::new();
        settings.max_visible_blocks = Some(config.max_blocks + 1);
        assert_eq!(
            TsdfIntegrator::new(&config, settings).expect_err("cap above pool"),
            MapperError::InvalidConfig
        );
        settings.max_visible_blocks = Some(0);
        assert_eq!(
            TsdfIntegrator::new(&config, settings).expect_err("zero cap"),
            MapperError::InvalidConfig
        );
    }

    #[test]
    fn observation_weight_is_the_live_python_constant() {
        assert!((tsdf_observation_weight() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn default_depth_range_matches_the_mapper_defaults() {
        let settings = IntegratorConfig::new();
        assert_eq!(settings.depth_min, DEFAULT_DEPTH_MINIMUM_M);
        assert_eq!(settings.depth_max, DEFAULT_DEPTH_MAXIMUM_M);
        let defaults = StorageConfig::new([16, 16, 16]);
        assert_eq!(
            FusionParams::new(&defaults, settings.depth_min, settings.depth_max).truncation,
            DEFAULT_TRUNCATION_DISTANCE_M
        );
        assert_eq!(defaults.voxel_size, DEFAULT_VOXEL_SIZE_M);
    }
}
