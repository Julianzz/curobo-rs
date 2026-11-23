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
use crate::extractor_voxels::{ExtractionWorkspace, OccupiedVoxels, SurfaceVoxels, VoxelQuery};
use crate::integrator_esdf::{EsdfConfig, EsdfIntegrator, MAX_ESDF_GRID_AXIS};
use crate::integrator_tsdf::{DecayStats, IntegrationStats, IntegratorConfig, TsdfIntegrator};
use crate::mapper_capacity::DEFAULT_ESDF_VOXEL_SIZE_M;
use crate::observation::{CameraObservationView, LidarRangeImage};
use crate::storage::{BlockSparseStorage, StorageConfig};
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
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let axis = bounded as u32;
        axis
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
}
