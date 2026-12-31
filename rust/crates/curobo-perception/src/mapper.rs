// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mapper lifecycle over the block-sparse perception stages.
//!
//! This is the Rust counterpart of the `Mapper` facade in
//! `curobo/_src/perception/mapper/mapper.py`: construction, camera/LiDAR frame
//! integration, decay, voxel/mesh extraction, ESDF access, and block-checkpoint
//! import/export. It only orchestrates the existing stages — block-sparse storage
//! (T35), TSDF integration (T36), ESDF (T37), voxel extraction (T38), and mesh
//! extraction (T39) — and reimplements no voxel math.
//!
//! There is no global singleton and no Python-specific object: one [`Mapper`]
//! owns one storage geometry, and concurrent maps are separate instances. The
//! per-frame path (`integrate_camera`, `integrate_lidar`, `decay`, extraction)
//! reuses preallocated buffers, so a steady-state frame allocates nothing while
//! the configured capacities hold; growing a capacity is an explicit
//! [`Mapper::reserve_extraction_capacity`] / [`Mapper::reserve_mesh_triangles`]
//! call.
//!
//! Artifact compatibility is the C++ migration path: [`Mapper::checkpoint_bytes`]
//! and [`Mapper::import_checkpoint_bytes`] use the T35 block-checkpoint codec
//! (magic, version, exact length, FNV-1a checksum, grid/channel compatibility),
//! so a damaged or mismatched file is rejected with a typed error instead of
//! corrupting state. This crate promises no C ABI.
//!
//! Python-oracle parity for the mapper suite needs torch, warp, and a CUDA host.
//! It is G3-blocked in this workspace and is never claimed here; the mapper
//! lifecycle tests use analytic synthetic frames only.

use crate::extractor_mesh::{
    MeshExtractionConfig, MeshExtractionWorkspace, MeshView, extract_mesh,
};
use crate::extractor_voxels::{
    ExtractionWorkspace, OccupiedVoxels, PointQuery, SurfacePoints, SurfaceVoxels, VoxelQuery,
};
use crate::integrator_esdf::{EsdfConfig, EsdfIntegrator, MAX_ESDF_GRID_AXIS};
use crate::integrator_tsdf::{DecayStats, IntegrationStats, IntegratorConfig, TsdfIntegrator};
use crate::mapper_capacity::{DEFAULT_ESDF_VOXEL_SIZE_M, block_empty_threshold};
use crate::observation::{CameraObservationView, LidarRangeImage};
use crate::storage::{BlockSparseStorage, HashStats, StorageConfig, StorageStats};
use crate::{MapperError, MapperResult};

/// Default capacity of the reusable voxel-extraction output buffers.
///
/// A map that holds more surface voxels than this returns
/// [`MapperError::Capacity`] from extraction; call
/// [`Mapper::reserve_extraction_capacity`] with a larger value instead of
/// retrying blindly.
pub const DEFAULT_EXTRACTION_CAPACITY: usize = 1 << 16;

/// Settings for one [`Mapper`] instance.
///
/// Every sub-configuration is the same type its owning stage consumes
/// ([`StorageConfig`], [`IntegratorConfig`], [`EsdfConfig`],
/// [`MeshExtractionConfig`]), so the mapper adds no second source of defaults.
/// [`Self::new`] derives all of them from one grid shape; [`Self::from_storage`]
/// derives them from a caller-supplied storage configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapperConfig {
    /// Block-sparse storage geometry and capacity.
    pub storage: StorageConfig,
    /// Camera/LiDAR integration limits.
    pub integrator: IntegratorConfig,
    /// ESDF grid geometry.
    pub esdf: EsdfConfig,
    /// Mesh extraction settings used by [`Mapper::extract_mesh`].
    pub mesh: MeshExtractionConfig,
    /// Weight decay applied to every dynamic voxel after each integration or
    /// frame (`1.0` disables time decay).
    pub time_decay: f32,
    /// Extra decay for blocks inside a sensor frustum (`1.0` disables it).
    pub frustum_decay: f32,
    /// Capacity of the reusable voxel-extraction output buffers.
    pub extraction_capacity: usize,
}

impl MapperConfig {
    /// Builds mapper settings with the capacity defaults for `grid_shape`.
    ///
    /// `grid_shape` is the TSDF grid in `(nz, ny, nx)` voxels, like
    /// [`StorageConfig::new`]. The ESDF grid is derived from that physical extent
    /// at [`DEFAULT_ESDF_VOXEL_SIZE_M`], centered on the storage grid center.
    #[must_use]
    pub fn new(grid_shape: [u32; 3]) -> Self {
        Self::from_storage(StorageConfig::new(grid_shape))
    }

    /// Builds mapper settings around an existing storage configuration.
    ///
    /// The integrator, ESDF, and mesh settings inherit the storage grid center,
    /// minimum TSDF weight, and physical extent where those values exist, so a
    /// custom storage geometry needs only one description.
    #[must_use]
    pub fn from_storage(storage: StorageConfig) -> Self {
        let mut esdf = EsdfConfig::new(esdf_shape_for_storage(&storage));
        esdf.origin = storage.grid_center;
        esdf.minimum_tsdf_weight = storage.minimum_tsdf_weight;
        let mesh = MeshExtractionConfig {
            minimum_tsdf_weight: storage.minimum_tsdf_weight,
            ..MeshExtractionConfig::default()
        };
        Self {
            storage,
            integrator: IntegratorConfig::default(),
            esdf,
            mesh,
            time_decay: 1.0,
            frustum_decay: 1.0,
            extraction_capacity: DEFAULT_EXTRACTION_CAPACITY,
        }
    }

    fn validate(&self) -> MapperResult<()> {
        let in_unit_interval = |value: f32| value.is_finite() && (0.0..=1.0).contains(&value);
        if !in_unit_interval(self.time_decay) || !in_unit_interval(self.frustum_decay) {
            return Err(MapperError::InvalidConfig);
        }
        if self.extraction_capacity == 0 {
            return Err(MapperError::InvalidConfig);
        }
        Ok(())
    }
}

/// ESDF grid dimensions `(nx, ny, nz)` covering the storage extent.
fn esdf_shape_for_storage(storage: &StorageConfig) -> [u32; 3] {
    let [nz, ny, nx] = storage.grid_shape;
    let extent = [
        nx as f32 * storage.voxel_size,
        ny as f32 * storage.voxel_size,
        nz as f32 * storage.voxel_size,
    ];
    extent.map(|meters| {
        let cells = (meters / DEFAULT_ESDF_VOXEL_SIZE_M).ceil();
        let bounded = cells.max(1.0).min(MAX_ESDF_GRID_AXIS as f32);
        bounded as u32
    })
}

/// Outcome of one [`Mapper::integrate_frame`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameStats {
    /// Camera passes integrated in this frame.
    pub camera_passes: u32,
    /// LiDAR passes integrated in this frame.
    pub lidar_passes: u32,
    /// Summed TSDF integration counters over every pass.
    pub integration: IntegrationStats,
    /// Outcome of the configured decay pass.
    pub decay: DecayStats,
}

impl FrameStats {
    fn add_pass(&mut self, stats: IntegrationStats) {
        self.integration.visible_blocks = self
            .integration
            .visible_blocks
            .saturating_add(stats.visible_blocks);
        self.integration.allocated_blocks = self
            .integration
            .allocated_blocks
            .saturating_add(stats.allocated_blocks);
        self.integration.updated_voxels = self
            .integration
            .updated_voxels
            .saturating_add(stats.updated_voxels);
        self.integration.allocation_failures = self
            .integration
            .allocation_failures
            .saturating_add(stats.allocation_failures);
    }
}

/// One reusable block-sparse mapper: storage, TSDF, ESDF, and extraction stages.
///
/// Construct once per mapping session and reuse it for every frame; the storage
/// pool, integrator scratch, extraction buffers, and mesh workspace are all
/// allocated in [`Self::new`]. Returned views ([`MeshView`], [`SurfaceVoxels`],
/// [`OccupiedVoxels`], and the ESDF slice) borrow the mapper and stay valid until
/// the next mutable call.
#[derive(Debug)]
pub struct Mapper {
    config: MapperConfig,
    storage: BlockSparseStorage,
    integrator: TsdfIntegrator,
    esdf: EsdfIntegrator,
    extraction: ExtractionWorkspace,
    mesh_workspace: MeshExtractionWorkspace,
    integrated_frames: u32,
}

impl Mapper {
    /// Validates `config` and allocates every reusable buffer of the lifecycle.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when a decay factor is outside
    /// `[0, 1]`, the extraction capacity is zero, or an owning stage rejects its
    /// configuration; [`MapperError::Capacity`] when the extraction buffers
    /// cannot be allocated.
    pub fn new(config: MapperConfig) -> MapperResult<Self> {
        config.validate()?;
        let storage = BlockSparseStorage::new(config.storage)?;
        let integrator = TsdfIntegrator::new(&config.storage, config.integrator)?;
        let esdf = EsdfIntegrator::new(config.esdf)?;
        let extraction = ExtractionWorkspace::new(&config.storage, config.extraction_capacity)?;
        Ok(Self {
            config,
            storage,
            integrator,
            esdf,
            extraction,
            mesh_workspace: MeshExtractionWorkspace::new(),
            integrated_frames: 0,
        })
    }

    /// Settings this mapper was constructed with.
    #[must_use]
    pub fn config(&self) -> &MapperConfig {
        &self.config
    }

    /// Read-only access to the block-sparse storage (blocks, stats, hash stats).
    #[must_use]
    pub fn storage(&self) -> &BlockSparseStorage {
        &self.storage
    }

    /// Number of top-level integration calls this instance has completed.
    ///
    /// Each successful [`Self::integrate_camera`], [`Self::integrate_lidar`], or
    /// [`Self::integrate_frame`] call counts once; decaying or extracting does
    /// not change it. [`Self::reset`] and [`Self::destroy`] clear it, while
    /// importing a checkpoint leaves it unchanged.
    #[must_use]
    pub fn integrated_frames(&self) -> u32 {
        self.integrated_frames
    }

    /// Integrates one camera observation and applies the configured decay.
    ///
    /// The observation view is borrowed for the duration of the call; recurring
    /// frames should update an owned [`crate::CameraObservation`] in place and
    /// pass [`crate::CameraObservation::view`].
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the observation geometry does
    /// not match this mapper's storage, or when the configured decay is rejected.
    pub fn integrate_camera(
        &mut self,
        view: &CameraObservationView<'_>,
    ) -> MapperResult<IntegrationStats> {
        let stats = self.integrator.integrate_camera(&mut self.storage, view)?;
        self.apply_decay(std::slice::from_ref(view), &[])?;
        self.integrated_frames = self.integrated_frames.saturating_add(1);
        Ok(stats)
    }

    /// Integrates one LiDAR range image and applies the configured decay.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::integrate_camera`].
    pub fn integrate_lidar(
        &mut self,
        image: &LidarRangeImage<'_>,
    ) -> MapperResult<IntegrationStats> {
        let stats = self.integrator.integrate_lidar(&mut self.storage, image)?;
        self.apply_decay(&[], std::slice::from_ref(image))?;
        self.integrated_frames = self.integrated_frames.saturating_add(1);
        Ok(stats)
    }

    /// Integrates one multi-sensor frame, then decays once for the whole frame.
    ///
    /// Sensors are fused in the supplied order. An empty frame is a successful
    /// no-op that does not advance [`Self::integrated_frames`].
    ///
    /// # Errors
    ///
    /// Returns the first integration or decay error; earlier passes of the same
    /// frame stay integrated, exactly like the underlying stage.
    pub fn integrate_frame(
        &mut self,
        cameras: &[CameraObservationView<'_>],
        lidars: &[LidarRangeImage<'_>],
    ) -> MapperResult<FrameStats> {
        if cameras.is_empty() && lidars.is_empty() {
            return Ok(FrameStats::default());
        }
        let mut stats = FrameStats::default();
        for view in cameras {
            stats.add_pass(self.integrator.integrate_camera(&mut self.storage, view)?);
            stats.camera_passes = stats.camera_passes.saturating_add(1);
        }
        for image in lidars {
            stats.add_pass(self.integrator.integrate_lidar(&mut self.storage, image)?);
            stats.lidar_passes = stats.lidar_passes.saturating_add(1);
        }
        stats.decay = self.apply_decay(cameras, lidars)?;
        self.integrated_frames = self.integrated_frames.saturating_add(1);
        Ok(stats)
    }

    /// Applies the configured time/frustum decay to the whole map once.
    ///
    /// Mirrors `MapperCfg.decay_factor` / `frustum_decay_factor`: a factor of
    /// `1.0` disables that decay. With both factors at `1.0` this is a no-op that
    /// reports the current active-block count.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when a factor is outside `[0, 1]`
    /// or the storage geometry changed.
    pub fn decay(
        &mut self,
        cameras: &[CameraObservationView<'_>],
        lidars: &[LidarRangeImage<'_>],
        time_decay: f32,
        frustum_decay: f32,
    ) -> MapperResult<DecayStats> {
        self.integrator.decay_frustum_aware(
            &mut self.storage,
            cameras,
            lidars,
            time_decay,
            frustum_decay,
        )
    }

    fn apply_decay(
        &mut self,
        cameras: &[CameraObservationView<'_>],
        lidars: &[LidarRangeImage<'_>],
    ) -> MapperResult<DecayStats> {
        let (time_decay, frustum_decay) = (self.config.time_decay, self.config.frustum_decay);
        if time_decay >= 1.0 && frustum_decay >= 1.0 {
            return Ok(DecayStats {
                recycled: 0,
                active_blocks: self.storage.active_blocks(),
            });
        }
        self.decay(cameras, lidars, time_decay, frustum_decay)
    }

    /// Extracts voxels with `|sdf| <= sdf_threshold` and an observed weight.
    ///
    /// The returned view borrows the mapper's extraction buffers; copy anything
    /// that must outlive the next mutable call.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a negative or non-finite
    /// threshold and [`MapperError::Capacity`] when the map holds more surface
    /// voxels than [`MapperConfig::extraction_capacity`].
    pub fn extract_surface_voxels(
        &mut self,
        sdf_threshold: f32,
    ) -> MapperResult<SurfaceVoxels<'_>> {
        self.extraction.extract_surface_voxels(
            &self.storage,
            sdf_threshold,
            self.config.storage.minimum_tsdf_weight,
        )
    }

    /// Extracts voxels selected by `query` into the reusable buffers.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::extract_surface_voxels`].
    pub fn extract_occupied_voxels(
        &mut self,
        query: VoxelQuery,
    ) -> MapperResult<OccupiedVoxels<'_>> {
        self.extraction
            .extract_occupied_voxels(&self.storage, query)
    }

    /// Extracts the isosurface into the reusable mesh workspace.
    ///
    /// The view is valid until the next mutable call; triangle counts and
    /// vertices are read from it directly.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for invalid mesh settings and
    /// [`MapperError::Capacity`] when the indexed vertex space or the allocator
    /// cannot hold the result.
    pub fn extract_mesh(&mut self) -> MapperResult<MeshView<'_>> {
        extract_mesh(&self.storage, &self.config.mesh, &mut self.mesh_workspace)
    }

    /// Extracts the isosurface with caller-supplied settings.
    ///
    /// Use this for a one-off level/surface band without rebuilding the mapper;
    /// the mapper's own [`MapperConfig::mesh`] is unchanged.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::extract_mesh`].
    pub fn extract_mesh_with(
        &mut self,
        config: &MeshExtractionConfig,
    ) -> MapperResult<MeshView<'_>> {
        extract_mesh(&self.storage, config, &mut self.mesh_workspace)
    }

    /// Computes the ESDF from the current TSDF and returns its distance field.
    ///
    /// The slice is `EsdfConfig::n_voxels()` long and borrows the mapper until the
    /// next mutable call.
    #[must_use]
    pub fn compute_esdf(&mut self) -> &[f32] {
        self.esdf.compute(&self.storage)
    }

    /// Read-only access to the ESDF integrator (nearest sites, weights, shape).
    #[must_use]
    pub fn esdf_integrator(&self) -> &EsdfIntegrator {
        &self.esdf
    }

    /// Grows the voxel-extraction output buffers to at least `capacity` voxels.
    pub fn reserve_extraction_capacity(&mut self, capacity: usize) {
        self.config.extraction_capacity = self.config.extraction_capacity.max(capacity);
        self.extraction.reserve(capacity);
    }

    /// Grows the mesh workspace to at least `triangles` triangles.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::Capacity`] when the vertex index space or the
    /// allocator cannot hold the reservation.
    pub fn reserve_mesh_triangles(&mut self, triangles: usize) -> MapperResult<()> {
        self.mesh_workspace.reserve_triangles(triangles)
    }

    /// Serializes every active block into the T35 block-checkpoint format.
    ///
    /// The bytes are the C++ migration artifact; this crate does not promise a
    /// C ABI and does not depend on the Python checkpoint archive. Callers own
    /// persistence (write the returned buffer wherever the artifact belongs).
    #[must_use]
    pub fn checkpoint_bytes(&self) -> Vec<u8> {
        self.storage.to_checkpoint_bytes()
    }

    /// Imports a block checkpoint into this mapper.
    ///
    /// The target must be empty: an import is an exact state replacement, not a
    /// merge. Validated magic, version, length, checksum, grid geometry, and
    /// channel flags are checked before any state change.
    ///
    /// # Errors
    ///
    /// - [`MapperError::CorruptCheckpoint`] for damaged or truncated bytes.
    /// - [`MapperError::CheckpointMismatch`] for a valid checkpoint of another
    ///   grid, voxel size, block size, truncation distance, or channel set.
    /// - [`MapperError::TargetNotEmpty`] when this mapper already holds blocks.
    /// - [`MapperError::Capacity`] when the checkpoint's block count exceeds the
    ///   configured pool.
    pub fn import_checkpoint_bytes(&mut self, bytes: &[u8]) -> MapperResult<()> {
        self.storage.restore_checkpoint_bytes(bytes)?;
        self.mesh_workspace.clear();
        Ok(())
    }

    /// Clears the map, the mesh workspace, and the frame counter.
    ///
    /// The configuration and every preallocated buffer are kept, so the mapper is
    /// ready for a new scene without reallocating.
    pub fn reset(&mut self) {
        self.storage.reset();
        self.mesh_workspace.clear();
        self.integrated_frames = 0;
    }

    /// Returns the mapper to its constructed-but-empty state.
    ///
    /// Rust releases the mapper's memory through `Drop`; `destroy` clears the
    /// mapping state (blocks, hash entries, frustum flags, mesh workspace, frame
    /// counter) and keeps the allocated capacity reusable. Destroying a mapper
    /// that never integrated or imported anything is a documented no-op, and
    /// calling it again after the first call changes nothing.
    pub fn destroy(&mut self) {
        if self.storage.is_empty() && self.integrated_frames == 0 {
            return;
        }
        self.reset();
    }

    /// Pool and hash-load statistics of the underlying block storage.
    #[must_use]
    pub fn stats(&self) -> StorageStats {
        self.storage.stats()
    }

    /// Hash-table occupancy of the underlying block storage.
    #[must_use]
    pub fn hash_stats(&self) -> HashStats {
        self.storage.hash_stats()
    }

    /// Bytes held by the storage pool, hash table, and bookkeeping buffers.
    #[must_use]
    pub fn memory_usage_bytes(&self) -> usize {
        self.storage.memory_usage_bytes()
    }

    /// Clears dynamic TSDF voxels for explicit active pool indices.
    ///
    /// Blocks stay allocated in the hash table; only their dynamic voxels and
    /// block weight sums are reset, so a later integration refills them in
    /// place. Duplicate indices are cleared once per occurrence.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidIndex`] when an index names no live block
    /// of this storage.
    pub fn clear_blocks(&mut self, pool_indices: &[u32]) -> MapperResult<u32> {
        let mut cleared = 0_u32;
        for &pool_idx in pool_indices {
            let voxels = self
                .storage
                .voxels_mut(pool_idx)
                .map_err(|_| MapperError::InvalidIndex)?;
            for voxel in voxels.iter_mut() {
                *voxel = [0.0, 0.0];
            }
            cleared = cleared.saturating_add(1);
        }
        if cleared > 0 {
            self.storage.refresh_weight_sums();
            self.mesh_workspace.clear();
        }
        Ok(cleared)
    }

    /// Clears dynamic TSDF voxels for active blocks intersecting a world AABB.
    ///
    /// The conversion mirrors the Python `_world_aabb_to_block_bounds`: block
    /// coordinates are centered on the grid midpoint, the bounds are reordered
    /// so either corner order is accepted, and an epsilon keeps boundary-aligned
    /// regions conservative. Cleared blocks stay allocated.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for non-finite bounds or a
    /// non-finite storage geometry.
    pub fn clear_region(
        &mut self,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> MapperResult<u32> {
        if bounds_min
            .iter()
            .chain(bounds_max.iter())
            .any(|value| !value.is_finite())
        {
            return Err(MapperError::InvalidConfig);
        }
        let config = self.config.storage;
        let [nz, ny, nx] = config.grid_shape;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(MapperError::InvalidConfig);
        }
        let block_size = config.block_size;
        if block_size == 0 {
            return Err(MapperError::InvalidConfig);
        }
        let max_grid = [
            nx.div_ceil(block_size) as i32 - 1,
            ny.div_ceil(block_size) as i32 - 1,
            nz.div_ceil(block_size) as i32 - 1,
        ];
        if max_grid.iter().any(|&value| value < 0) {
            return Ok(0);
        }
        let block_size_f = block_size as f32;
        let origin = config.grid_center;
        let voxel_size = config.voxel_size;
        let half = [nx as f32 * 0.5, ny as f32 * 0.5, nz as f32 * 0.5];
        let eps = 1.0e-6_f32;
        let mut lo_key = [0_i32; 3];
        let mut hi_key = [0_i32; 3];
        for axis in 0..3 {
            let lo = bounds_min[axis].min(bounds_max[axis]);
            let hi = bounds_min[axis].max(bounds_max[axis]);
            let v_lo = (lo - origin[axis]) / voxel_size + half[axis];
            let v_hi = (hi - origin[axis]) / voxel_size + half[axis];
            lo_key[axis] = ((v_lo - eps) / block_size_f).floor() as i32;
            hi_key[axis] = ((v_hi + eps) / block_size_f).floor() as i32;
        }
        if (0..3).any(|axis| hi_key[axis] < 0 || lo_key[axis] > max_grid[axis]) {
            return Ok(0);
        }
        let offsets = [
            (max_grid[0] + 1) / 2,
            (max_grid[1] + 1) / 2,
            (max_grid[2] + 1) / 2,
        ];
        for axis in 0..3 {
            let lo = lo_key[axis].max(0) - offsets[axis];
            let hi = hi_key[axis].min(max_grid[axis]) - offsets[axis];
            if lo > hi {
                return Ok(0);
            }
            lo_key[axis] = lo;
            hi_key[axis] = hi;
        }
        let active: Vec<u32> = self.storage.active_pool_indices().collect();
        let mut cleared = 0_u32;
        for pool_idx in active {
            let coords = self.storage.active_coords(pool_idx);
            let inside =
                (0..3).all(|axis| coords[axis] >= lo_key[axis] && coords[axis] <= hi_key[axis]);
            if !inside {
                continue;
            }
            let voxels = self.storage.voxels_mut(pool_idx)?;
            for voxel in voxels.iter_mut() {
                *voxel = [0.0, 0.0];
            }
            cleared = cleared.saturating_add(1);
        }
        if cleared > 0 {
            self.storage.refresh_weight_sums();
            self.mesh_workspace.clear();
        }
        Ok(cleared)
    }

    /// Imports a checkpoint while optionally rescaling dynamic voxel weights.
    ///
    /// `import_weight` follows the Python checkpoint import policy: a finite
    /// positive value at least the configured `minimum_tsdf_weight` rescales
    /// every observed dynamic voxel to that confidence while preserving its
    /// normalized SDF. Unobserved voxels stay zero. Imports whose blocks would
    /// be immediately recyclable are rejected and leave the target empty.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for an invalid `import_weight`
    /// or an immediately recyclable block, plus the errors of
    /// [`Self::import_checkpoint_bytes`].
    pub fn import_checkpoint_bytes_with_weight(
        &mut self,
        bytes: &[u8],
        import_weight: Option<f32>,
    ) -> MapperResult<()> {
        if let Some(weight) = import_weight
            && (!weight.is_finite()
                || weight <= 0.0
                || weight < self.config.storage.minimum_tsdf_weight)
        {
            return Err(MapperError::InvalidConfig);
        }
        self.import_checkpoint_bytes(bytes)?;
        let Some(weight) = import_weight else {
            return Ok(());
        };
        let threshold = block_empty_threshold(self.config.storage.block_size);
        let active: Vec<u32> = self.storage.active_pool_indices().collect();
        let mut recyclable = false;
        for pool_idx in active {
            let voxels = self.storage.voxels_mut(pool_idx)?;
            let mut weight_sum = 0.0_f32;
            for voxel in voxels.iter_mut() {
                if voxel[1] > 0.0 {
                    let sdf = voxel[0] / voxel[1];
                    voxel[0] = sdf * weight;
                    voxel[1] = weight;
                    weight_sum += weight;
                } else {
                    voxel[0] = 0.0;
                    voxel[1] = 0.0;
                }
            }
            if weight_sum > 0.0 && weight_sum < threshold {
                let static_count = self.storage.static_block_count(pool_idx).unwrap_or(0);
                if static_count == 0 {
                    recyclable = true;
                }
            }
        }
        if recyclable {
            self.reset();
            return Err(MapperError::InvalidConfig);
        }
        self.storage.refresh_weight_sums();
        Ok(())
    }

    /// Computes the ESDF with optional origin and voxel-size overrides.
    ///
    /// An `origin` override applies to this call only (like the Python
    /// integrator's sliding-window origin); a `voxel_size` override is kept for
    /// later calls and replaces the ESDF integrator, matching the Python
    /// integrator's persistent `esdf_voxel_size` write. A call without overrides
    /// reuses the allocated ESDF buffers through [`Self::compute_esdf`].
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a non-finite origin, a
    /// non-positive or non-finite voxel size, or an override the ESDF stage
    /// rejects.
    #[must_use = "the returned distance field is the result of the call"]
    pub fn compute_esdf_with(
        &mut self,
        origin: Option<[f32; 3]>,
        voxel_size: Option<f32>,
    ) -> MapperResult<Vec<f32>> {
        if let Some(origin) = origin
            && origin.iter().any(|value| !value.is_finite())
        {
            return Err(MapperError::InvalidConfig);
        }
        if let Some(voxel_size) = voxel_size
            && (!voxel_size.is_finite() || voxel_size <= 0.0)
        {
            return Err(MapperError::InvalidConfig);
        }
        if let Some(voxel_size) = voxel_size
            && voxel_size != self.config.esdf.voxel_size
        {
            let config = EsdfConfig {
                voxel_size,
                ..self.config.esdf
            };
            self.esdf = EsdfIntegrator::new(config)?;
            self.config.esdf = config;
        }
        if let Some(origin) = origin
            && origin != self.config.esdf.origin
        {
            let config = EsdfConfig {
                origin,
                ..self.config.esdf
            };
            let mut integrator = EsdfIntegrator::new(config)?;
            return Ok(integrator.compute(&self.storage).to_vec());
        }
        Ok(self.compute_esdf().to_vec())
    }

    /// Samples surface points from TSDF zero-crossing faces.
    ///
    /// Wraps [`ExtractionWorkspace::extract_surface_points`] with this mapper's
    /// storage and reusable extraction buffers, so repeated calls with a fixed
    /// budget allocate nothing once the workspace capacity holds the budget.
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`ExtractionWorkspace::extract_surface_points`]:
    /// [`MapperError::InvalidConfig`] for an invalid query, geometry mismatch,
    /// or selection mask length, and [`MapperError::Capacity`] when the budget
    /// exceeds the extraction workspace capacity.
    pub fn extract_occupied_points<'a>(
        &'a mut self,
        query: &PointQuery<'_>,
    ) -> MapperResult<SurfacePoints<'a>> {
        self.extraction.extract_surface_points(&self.storage, query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tsdf_geometry::VoxelGeometry;

    fn small_mapper() -> Mapper {
        let mut storage = StorageConfig::new([16, 8, 8]);
        storage.voxel_size = 0.1;
        storage.block_size = 4;
        storage.max_blocks = 8;
        storage.truncation_distance = 0.2;
        let mut config = MapperConfig::from_storage(storage);
        config.esdf = EsdfConfig::new([4, 2, 2]);
        config.extraction_capacity = 64;
        Mapper::new(config).unwrap()
    }

    #[test]
    fn clear_blocks_zeroes_active_block_and_rejects_unknown_index() {
        let mut mapper = small_mapper();
        let pool_idx = mapper.storage.allocate_block([0, 0, 0]).unwrap();
        mapper.storage.voxels_mut(pool_idx).unwrap()[0] = [1.5, 3.0];
        mapper.storage.refresh_weight_sums();
        assert_eq!(mapper.storage.block_weight_sum(pool_idx).unwrap(), 3.0);

        assert_eq!(mapper.clear_blocks(&[pool_idx]).unwrap(), 1);
        assert_eq!(mapper.storage.voxels(pool_idx).unwrap()[0], [0.0, 0.0]);
        assert_eq!(mapper.storage.block_weight_sum(pool_idx).unwrap(), 0.0);
        assert_eq!(mapper.clear_blocks(&[7]), Err(MapperError::InvalidIndex));
    }

    #[test]
    fn clear_region_clears_only_intersecting_blocks() {
        let mut mapper = small_mapper();
        let inside = mapper.storage.allocate_block([0, 0, 0]).unwrap();
        let outside = mapper.storage.allocate_block([-1, 0, 0]).unwrap();
        mapper.storage.voxels_mut(inside).unwrap()[0] = [1.0, 2.0];
        mapper.storage.voxels_mut(outside).unwrap()[0] = [1.0, 2.0];
        mapper.storage.refresh_weight_sums();

        let geometry = VoxelGeometry::from_config(mapper.storage.config());
        let center = geometry.block_center([0, 0, 0]);
        let bounds_min = [center[0] - 0.01, center[1] - 0.01, center[2] - 0.01];
        let bounds_max = [center[0] + 0.01, center[1] + 0.01, center[2] + 0.01];
        assert_eq!(mapper.clear_region(bounds_min, bounds_max).unwrap(), 1);
        assert_eq!(mapper.storage.voxels(inside).unwrap()[0], [0.0, 0.0]);
        assert_eq!(mapper.storage.voxels(outside).unwrap()[0], [1.0, 2.0]);
        assert_eq!(
            mapper.clear_region([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
            Err(MapperError::InvalidConfig)
        );
    }

    #[test]
    fn import_with_weight_rescales_dynamic_voxels() {
        let mut source = small_mapper();
        let pool_idx = source.storage.allocate_block([0, 0, 0]).unwrap();
        source.storage.voxels_mut(pool_idx).unwrap()[0] = [0.5, 2.0];
        source.storage.voxels_mut(pool_idx).unwrap()[1] = [1.5, 3.0];
        source.storage.refresh_weight_sums();
        let bytes = source.checkpoint_bytes();

        let mut target = small_mapper();
        assert_eq!(
            target.import_checkpoint_bytes_with_weight(&bytes, Some(0.01)),
            Err(MapperError::InvalidConfig)
        );
        assert!(target.storage.is_empty());

        target
            .import_checkpoint_bytes_with_weight(&bytes, Some(1.5))
            .unwrap();
        let voxels = target.storage.voxels(pool_idx).unwrap();
        assert!((voxels[0][0] - 0.375).abs() < 1e-6);
        assert!((voxels[0][1] - 1.5).abs() < 1e-6);
        assert!((voxels[1][0] - 0.75).abs() < 1e-6);
        assert!((voxels[1][1] - 1.5).abs() < 1e-6);
        assert_eq!(target.storage.block_weight_sum(pool_idx).unwrap(), 3.0);
    }
}
