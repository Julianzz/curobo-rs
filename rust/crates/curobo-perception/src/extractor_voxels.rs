// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Surface, occupied, and feature-matched voxel extraction plus surface-point
//! sampling.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/kernel/wp_voxel_extraction.py`
//! (`extract_surface_voxels_block_sparse`, `extract_occupied_voxels_block_sparse`,
//! `extract_matching_voxels_block_sparse`) and `extractor_points.py`
//! (`SurfacePointWorkspace`).
//!
//! Every extraction is a two-phase count-then-fill over the same buffers:
//! [`ExtractionWorkspace::reserve`] fixes the output capacity, the count phase
//! proves the result fits, and only then does the fill phase write. A result
//! that would exceed the capacity returns [`MapperError::Capacity`] with nothing
//! written, so a partially filled buffer is never reported as success — the
//! returned views are always sliced to their count and expose it via `len()`.
//!
//! Ordering differs from the Python atomics in one way: results follow pool
//! order then local voxel order, making them reproducible for a fixed map. The
//! point sampler counts and scans edges in flat `POINT_SCAN_GROUP` windows of the
//! flat voxel index, exactly like `builder_points.py` (`index // GROUP`), for
//! every supported `block_size`; its random stream is this port's own, so a seed
//! reproduces points here but not Python's Warp Philox coordinates.
//!
//! Channels this crate does not carry are declared absent rather than faked:
//! there is no RGB channel (the surfel extractor returns no colors) and no
//! instance channel (the point query takes no instance slot).

use crate::error::{MapperError, MapperResult};
use crate::filter_semantic::{BlockFeatureField, SemanticMasks};
use crate::raycast_tsdf::{SdfSample, TsdfSampler};
use crate::storage::{BlockSparseStorage, StorageConfig};
use crate::tsdf_geometry::VoxelGeometry;

/// Voxels per rank-search group in the surface-point scan (`POINT_SCAN_GROUP`).
const POINT_SCAN_GROUP: usize = 64;

/// Weight clamp used by the matching query (`normalize(..., eps=1e-6)`).
const NORMALIZE_EPSILON: f32 = 1.0e-6;

/// Which voxels one occupied-voxel query keeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoxelQuery {
    /// `true` keeps `|sdf| < sdf_threshold`; `false` keeps `sdf <= 0`.
    pub surface_only: bool,
    /// Absolute SDF gate for `surface_only`.
    pub sdf_threshold: f32,
    /// Minimum dynamic weight that counts as observed.
    pub minimum_tsdf_weight: f32,
}

impl VoxelQuery {
    /// Query for surface voxels only.
    #[must_use]
    pub fn surface(sdf_threshold: f32, minimum_tsdf_weight: f32) -> Self {
        Self {
            surface_only: true,
            sdf_threshold,
            minimum_tsdf_weight,
        }
    }

    /// Query for surface plus interior voxels (`sdf <= 0`).
    #[must_use]
    pub fn occupied(sdf_threshold: f32, minimum_tsdf_weight: f32) -> Self {
        Self {
            surface_only: false,
            sdf_threshold,
            minimum_tsdf_weight,
        }
    }

    fn validate(&self) -> MapperResult<()> {
        if !self.sdf_threshold.is_finite() || self.sdf_threshold < 0.0 {
            return Err(MapperError::InvalidConfig);
        }
        validate_minimum_weight(self.minimum_tsdf_weight)
    }

    fn keeps(&self, sample: SdfSample) -> bool {
        if !sample.is_valid() {
            return false;
        }
        if self.surface_only {
            sample.sdf.abs() < self.sdf_threshold
        } else {
            sample.sdf <= 0.0
        }
    }
}

/// Surface voxel centers and their combined SDF values.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceVoxels<'a> {
    centers: &'a [[f32; 3]],
    sdf_values: &'a [f32],
}

impl<'a> SurfaceVoxels<'a> {
    /// Number of extracted voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// Returns true when nothing was extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.centers.is_empty()
    }

    /// World voxel centers, `[count, 3]`.
    #[must_use]
    pub fn centers(&self) -> &'a [[f32; 3]] {
        self.centers
    }

    /// Combined SDF value of each voxel, `[count]`.
    #[must_use]
    pub fn sdf_values(&self) -> &'a [f32] {
        self.sdf_values
    }
}

/// Occupied voxel centers and the pool index each one came from.
#[derive(Debug, Clone, Copy)]
pub struct OccupiedVoxels<'a> {
    centers: &'a [[f32; 3]],
    pool_idx_per_voxel: &'a [u32],
}

impl<'a> OccupiedVoxels<'a> {
    /// Number of extracted voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// Returns true when nothing was extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.centers.is_empty()
    }

    /// World voxel centers, `[count, 3]`.
    #[must_use]
    pub fn centers(&self) -> &'a [[f32; 3]] {
        self.centers
    }

    /// Block pool index of each voxel, `[count]` (`block_idx_per_voxel`).
    #[must_use]
    pub fn pool_idx_per_voxel(&self) -> &'a [u32] {
        self.pool_idx_per_voxel
    }
}

/// Voxels extracted from the top-k feature-matched blocks.
#[derive(Debug, Clone, Copy)]
pub struct MatchedVoxels<'a> {
    voxels: OccupiedVoxels<'a>,
    block_pool: &'a [u32],
    block_scores: &'a [f32],
}

impl<'a> MatchedVoxels<'a> {
    /// Voxels of the matched blocks.
    #[must_use]
    pub fn voxels(&self) -> OccupiedVoxels<'a> {
        self.voxels
    }

    /// Matching block pool indices, sorted by descending score.
    #[must_use]
    pub fn block_pool(&self) -> &'a [u32] {
        self.block_pool
    }

    /// Cosine score of each matching block, parallel to [`Self::block_pool`].
    #[must_use]
    pub fn block_scores(&self) -> &'a [f32] {
        self.block_scores
    }
}

/// Sampled surface points and the voxel each one belongs to.
#[derive(Debug, Clone, Copy)]
pub struct SurfacePoints<'a> {
    positions: &'a [[f32; 3]],
    sources: &'a [[u32; 2]],
}

impl<'a> SurfacePoints<'a> {
    /// Number of accepted samples, at most the requested budget.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns true when no proposal was accepted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// World sample positions `[count, 3]`; these are not voxel centers.
    #[must_use]
    pub fn positions(&self) -> &'a [[f32; 3]] {
        self.positions
    }

    /// `[block pool index, local voxel index]` of each sample, `[count, 2]`.
    #[must_use]
    pub fn sources(&self) -> &'a [[u32; 2]] {
        self.sources
    }
}

/// Settings for one surface-point query.
#[derive(Debug, Clone, Copy)]
pub struct PointQuery<'a> {
    /// Maximum accepted samples; must not exceed the workspace capacity.
    pub budget: usize,
    /// Minimum dynamic weight that counts as observed.
    pub minimum_tsdf_weight: f32,
    /// Deterministic sampling seed.
    pub seed: u32,
    /// Optional `[max_blocks * block_voxels]` voxel selection (`voxel_selection`).
    pub selection: Option<&'a [u8]>,
    /// Optional prepared semantic masks restricting which voxels own a sample.
    pub semantic: Option<&'a SemanticMasks>,
}

/// Reusable extraction buffers for one storage geometry.
///
/// Construction and [`Self::reserve`] are the only allocation points; every
/// extraction reuses the same buffers, matching the crate's no-per-frame-
/// allocation contract.
#[derive(Debug)]
pub struct ExtractionWorkspace {
    grid_shape: [u32; 3],
    block_size: usize,
    block_voxels: usize,
    max_blocks: usize,
    groups: usize,
    flags: Vec<u8>,
    counts: Vec<u32>,
    offsets: Vec<u32>,
    block_mask: Vec<u8>,
    match_pool: Vec<u32>,
    match_scores: Vec<f32>,
    scratch_vector: Vec<f32>,
    capacity: usize,
    centers: Vec<[f32; 3]>,
    sdf_values: Vec<f32>,
    pool_idx_per_voxel: Vec<u32>,
    positions: Vec<[f32; 3]>,
    sources: Vec<[u32; 2]>,
}

impl ExtractionWorkspace {
    /// Allocates scratch and output buffers for `config` with `capacity`
    /// extracted voxels or points.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the block-voxel count or the
    /// pool size overflows `usize`.
    pub fn new(config: &StorageConfig, capacity: usize) -> MapperResult<Self> {
        let block_voxels = config
            .block_size
            .checked_pow(3)
            .map(|value| value as usize)
            .ok_or(MapperError::InvalidConfig)?;
        let max_blocks = config.max_blocks as usize;
        let voxels = max_blocks
            .checked_mul(block_voxels)
            .ok_or(MapperError::InvalidConfig)?;
        let groups = voxels.div_ceil(POINT_SCAN_GROUP);
        Ok(Self {
            grid_shape: config.grid_shape,
            block_size: config.block_size as usize,
            block_voxels,
            max_blocks,
            groups,
            flags: vec![0; voxels],
            counts: vec![0; groups],
            offsets: vec![0; groups + 1],
            block_mask: vec![0; max_blocks],
            match_pool: vec![0; max_blocks],
            match_scores: vec![0.0; max_blocks],
            scratch_vector: Vec::new(),
            capacity,
            centers: vec![[0.0; 3]; capacity],
            sdf_values: vec![0.0; capacity],
            pool_idx_per_voxel: vec![0; capacity],
            positions: vec![[0.0; 3]; capacity],
            sources: vec![[0; 2]; capacity],
        })
    }

    /// Extracted-voxel (and point) capacity of the output buffers.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Grows the output buffers to `capacity`; a no-op when already large enough.
    pub fn reserve(&mut self, capacity: usize) {
        if capacity <= self.capacity {
            return;
        }
        self.capacity = capacity;
        self.centers.resize(capacity, [0.0; 3]);
        self.sdf_values.resize(capacity, 0.0);
        self.pool_idx_per_voxel.resize(capacity, 0);
        self.positions.resize(capacity, [0.0; 3]);
        self.sources.resize(capacity, [0; 2]);
    }

    /// Extracts voxels with `|sdf| <= sdf_threshold` and an observed weight.
    ///
    /// Mirrors `extract_surface_voxels_block_sparse` without the RGB channel.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a negative or non-finite
    /// threshold, a non-positive minimum weight, or a storage whose geometry
    /// differs from the workspace, and [`MapperError::Capacity`] when the map
    /// holds more surface voxels than the workspace capacity.
    pub fn extract_surface_voxels(
        &mut self,
        storage: &BlockSparseStorage,
        sdf_threshold: f32,
        minimum_tsdf_weight: f32,
    ) -> MapperResult<SurfaceVoxels<'_>> {
        validate_sdf_threshold(sdf_threshold)?;
        validate_minimum_weight(minimum_tsdf_weight)?;
        self.check_storage(storage)?;
        let sampler = TsdfSampler::new(storage, minimum_tsdf_weight);
        let geometry = VoxelGeometry::from_config(storage.config());
        let keep = |sample: SdfSample| sample.is_valid() && sample.sdf.abs() <= sdf_threshold;
        let count = count_voxels(storage, &sampler, keep);
        if count > self.capacity {
            return Err(MapperError::Capacity);
        }
        let (centers, sdf_values) = (&mut self.centers[..], &mut self.sdf_values[..]);
        let written = fill_voxels(storage, &sampler, &geometry, keep, centers, sdf_values);
        debug_assert_eq!(written, count);
        Ok(SurfaceVoxels {
            centers: &self.centers[..count],
            sdf_values: &self.sdf_values[..count],
        })
    }

    /// Extracts voxels selected by `query` (`extract_occupied_voxels_block_sparse`).
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for an invalid query or a storage
    /// whose geometry differs from the workspace, and [`MapperError::Capacity`]
    /// when the result does not fit.
    pub fn extract_occupied_voxels(
        &mut self,
        storage: &BlockSparseStorage,
        query: VoxelQuery,
    ) -> MapperResult<OccupiedVoxels<'_>> {
        self.extract_occupancy(storage, query, None)
    }

    /// Extracts voxels selected by `query` from blocks flagged in `block_mask`.
    ///
    /// `block_mask` has one entry per pool index, like the Python
    /// `extract_occupied_voxels_masked_kernel`.
    ///
    /// # Errors
    ///
    /// Adds [`MapperError::InvalidConfig`] when `block_mask` is shorter than the
    /// pool to the errors of [`Self::extract_occupied_voxels`].
    pub fn extract_occupied_voxels_masked(
        &mut self,
        storage: &BlockSparseStorage,
        block_mask: &[u8],
        query: VoxelQuery,
    ) -> MapperResult<OccupiedVoxels<'_>> {
        if block_mask.len() < self.max_blocks {
            return Err(MapperError::InvalidConfig);
        }
        self.extract_occupancy(storage, query, Some(block_mask))
    }

    /// Extracts voxels from the `top_k` blocks most similar to `query_vector`.
    ///
    /// Per-block vectors are node-summed features over the summed node weight,
    /// scored by cosine like `extract_matching_feature_voxels`. `minimum_score`
    /// is applied after the top-k cut (`score >= minimum_score` keeps a block).
    /// Ties keep the lower pool index first so the result is reproducible.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for `top_k == 0`, a query vector
    /// that does not match the field's dimension, a field narrower than the
    /// storage pool, or a storage whose geometry differs from the workspace, and
    /// [`MapperError::Capacity`] when the voxels do not fit.
    pub fn extract_matching_feature_voxels(
        &mut self,
        storage: &BlockSparseStorage,
        features: &BlockFeatureField,
        query_vector: &[f32],
        top_k: usize,
        minimum_score: Option<f32>,
        query: VoxelQuery,
    ) -> MapperResult<MatchedVoxels<'_>> {
        query.validate()?;
        self.check_storage(storage)?;
        if top_k == 0 || query_vector.len() != features.feature_dim() {
            return Err(MapperError::InvalidConfig);
        }
        if features.max_blocks() < self.max_blocks {
            return Err(MapperError::InvalidConfig);
        }
        if minimum_score.is_some_and(|score| !score.is_finite()) {
            return Err(MapperError::InvalidConfig);
        }
        if self.scratch_vector.len() < features.feature_dim() {
            self.scratch_vector.resize(features.feature_dim(), 0.0);
        }
        let query_norm = vector_norm(query_vector);
        let kept = self.rank_matching_blocks(storage, features, query_vector, query_norm, top_k);
        let kept = match minimum_score {
            Some(threshold) => self.match_scores[..kept]
                .iter()
                .position(|&score| score < threshold)
                .unwrap_or(kept),
            None => kept,
        };

        self.block_mask.fill(0);
        for &pool_idx in &self.match_pool[..kept] {
            self.block_mask[pool_idx as usize] = 1;
        }
        let mask = &self.block_mask;
        let sampler = TsdfSampler::new(storage, query.minimum_tsdf_weight);
        let geometry = VoxelGeometry::from_config(storage.config());
        let keep = |sample: SdfSample| query.keeps(sample);
        let count = count_voxels_masked(storage, &sampler, keep, Some(mask));
        if count > self.capacity {
            return Err(MapperError::Capacity);
        }
        let (centers, pools) = (&mut self.centers[..], &mut self.pool_idx_per_voxel[..]);
        let written = fill_voxels_masked(
            storage,
            &sampler,
            &geometry,
            keep,
            Some(mask),
            centers,
            pools,
        );
        debug_assert_eq!(written, count);
        Ok(MatchedVoxels {
            voxels: OccupiedVoxels {
                centers: &self.centers[..count],
                pool_idx_per_voxel: &self.pool_idx_per_voxel[..count],
            },
            block_pool: &self.match_pool[..kept],
            block_scores: &self.match_scores[..kept],
        })
    }

    /// Samples up to `budget` points on TSDF zero-crossing faces.
    ///
    /// Counterpart of `SurfacePointWorkspace.extract`: the scan marks every voxel
    /// with a sign-changing neighbour, draws proposals uniformly from those
    /// edges with `seed`, jitters each point within its face, and accepts it only
    /// when the observed trilinear SDF stays under half a voxel. Edges are counted
    /// and scanned in the same flat `POINT_SCAN_GROUP`-sized groups of
    /// `pool_idx * block_voxels + local_index`, like the Python
    /// `index // GROUP` kernels, for every supported block size. The random
    /// stream is this port's own, so a seed reproduces points here but not
    /// Python's Warp Philox coordinates.
    ///
    /// The returned count is the number of accepted proposals and can be below
    /// `budget` only when proposals fail the observed-SDF test, never because the
    /// rank search cannot see the counted edges.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a zero budget, a non-positive
    /// minimum weight, a mis-sized selection mask, or a storage whose geometry
    /// differs from the workspace, and [`MapperError::Capacity`] when `budget`
    /// exceeds the workspace capacity.
    pub fn extract_surface_points(
        &mut self,
        storage: &BlockSparseStorage,
        query: &PointQuery<'_>,
    ) -> MapperResult<SurfacePoints<'_>> {
        if query.budget == 0 || query.budget > self.capacity {
            return Err(if query.budget == 0 {
                MapperError::InvalidConfig
            } else {
                MapperError::Capacity
            });
        }
        validate_minimum_weight(query.minimum_tsdf_weight)?;
        self.check_storage(storage)?;
        if query
            .selection
            .is_some_and(|mask| mask.len() < self.max_blocks * self.block_voxels)
        {
            return Err(MapperError::InvalidConfig);
        }
        if storage.is_empty() {
            return Ok(SurfacePoints {
                positions: &self.positions[..0],
                sources: &self.sources[..0],
            });
        }
        let sampler = TsdfSampler::new(storage, query.minimum_tsdf_weight);
        let geometry = VoxelGeometry::from_config(storage.config());
        let scan = EdgeScan {
            storage,
            sampler: &sampler,
            geometry: &geometry,
            block_size: self.block_size,
            block_voxels: self.block_voxels,
            grid_shape: self.grid_shape,
            counted: storage.num_allocated() as usize * self.block_voxels,
        };
        let block_voxels = self.block_voxels;
        let selection = query.selection;
        let semantic = query.semantic;
        let keep = |pool_idx: u32, local_index: usize| {
            if selection
                .is_some_and(|mask| mask[pool_idx as usize * block_voxels + local_index] == 0)
            {
                return false;
            }
            semantic.is_none_or(|masks| masks.keeps_voxel(pool_idx, local_index))
        };
        self.counts.fill(0);
        if scan.counted > 0 {
            self.flags[..scan.counted].fill(0);
        }
        let total = scan.count_edges(&mut self.flags, &mut self.counts, &keep);
        let mut running = 0_u32;
        self.offsets[0] = 0;
        for group in 0..self.groups {
            running = running.saturating_add(self.counts[group]);
            self.offsets[group + 1] = running;
        }
        let accepted = scan.sample(
            &EdgeIndex {
                flags: &self.flags,
                offsets: &self.offsets,
                total,
            },
            query.seed,
            query.budget,
            &mut self.positions[..query.budget],
            &mut self.sources[..query.budget],
        );
        Ok(SurfacePoints {
            positions: &self.positions[..accepted],
            sources: &self.sources[..accepted],
        })
    }

    fn extract_occupancy(
        &mut self,
        storage: &BlockSparseStorage,
        query: VoxelQuery,
        block_mask: Option<&[u8]>,
    ) -> MapperResult<OccupiedVoxels<'_>> {
        query.validate()?;
        self.check_storage(storage)?;
        let sampler = TsdfSampler::new(storage, query.minimum_tsdf_weight);
        let geometry = VoxelGeometry::from_config(storage.config());
        let keep = |sample: SdfSample| query.keeps(sample);
        let count = count_voxels_masked(storage, &sampler, keep, block_mask);
        if count > self.capacity {
            return Err(MapperError::Capacity);
        }
        let (centers, pools) = (&mut self.centers[..], &mut self.pool_idx_per_voxel[..]);
        let written = fill_voxels_masked(
            storage, &sampler, &geometry, keep, block_mask, centers, pools,
        );
        debug_assert_eq!(written, count);
        Ok(OccupiedVoxels {
            centers: &self.centers[..count],
            pool_idx_per_voxel: &self.pool_idx_per_voxel[..count],
        })
    }

    fn rank_matching_blocks(
        &mut self,
        storage: &BlockSparseStorage,
        features: &BlockFeatureField,
        query_vector: &[f32],
        query_norm: f32,
        top_k: usize,
    ) -> usize {
        let mut kept = 0_usize;
        for pool_idx in storage.active_pool_indices() {
            let Ok(weight_sum) = features.block_vector(pool_idx, &mut self.scratch_vector) else {
                continue;
            };
            let score = if weight_sum > 0.0 {
                let block_norm = vector_norm(&self.scratch_vector);
                let dot: f32 = self
                    .scratch_vector
                    .iter()
                    .zip(query_vector)
                    .map(|(block, wanted)| block * wanted)
                    .sum();
                let score =
                    dot / (block_norm.max(NORMALIZE_EPSILON) * query_norm.max(NORMALIZE_EPSILON));
                if score.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    score
                }
            } else {
                // An unobserved block has a zero vector; its cosine is zero.
                0.0
            };
            let mut position = kept.min(top_k);
            while position > 0 && self.match_scores[position - 1] < score {
                position -= 1;
            }
            if position >= top_k {
                continue;
            }
            let last = kept.min(top_k - 1);
            for slot in (position..last).rev() {
                self.match_scores[slot + 1] = self.match_scores[slot];
                self.match_pool[slot + 1] = self.match_pool[slot];
            }
            self.match_scores[position] = score;
            self.match_pool[position] = pool_idx;
            if kept < top_k {
                kept += 1;
            }
        }
        kept
    }

    fn check_storage(&self, storage: &BlockSparseStorage) -> MapperResult<()> {
        let config = storage.config();
        let same = config.grid_shape == self.grid_shape
            && config.block_size as usize == self.block_size
            && config.max_blocks as usize == self.max_blocks;
        if same {
            Ok(())
        } else {
            Err(MapperError::InvalidConfig)
        }
    }
}

fn validate_sdf_threshold(sdf_threshold: f32) -> MapperResult<()> {
    if sdf_threshold.is_finite() && sdf_threshold >= 0.0 {
        Ok(())
    } else {
        Err(MapperError::InvalidConfig)
    }
}

fn validate_minimum_weight(minimum_tsdf_weight: f32) -> MapperResult<()> {
    if minimum_tsdf_weight.is_finite() && minimum_tsdf_weight > 0.0 {
        Ok(())
    } else {
        Err(MapperError::InvalidConfig)
    }
}

fn vector_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0_f32, |sum, &value| sum + value * value)
        .sqrt()
}

fn for_each_selected_block(
    storage: &BlockSparseStorage,
    block_mask: Option<&[u8]>,
    mut visit: impl FnMut(u32),
) {
    for pool_idx in storage.active_pool_indices() {
        let selected = block_mask.is_none_or(|mask| mask[pool_idx as usize] != 0);
        if selected {
            visit(pool_idx);
        }
    }
}

fn count_voxels(
    storage: &BlockSparseStorage,
    sampler: &TsdfSampler<'_>,
    keep: impl Fn(SdfSample) -> bool,
) -> usize {
    count_voxels_masked(storage, sampler, keep, None)
}

fn count_voxels_masked(
    storage: &BlockSparseStorage,
    sampler: &TsdfSampler<'_>,
    keep: impl Fn(SdfSample) -> bool,
    block_mask: Option<&[u8]>,
) -> usize {
    let mut count = 0_usize;
    for_each_selected_block(storage, block_mask, |pool_idx| {
        let Ok(voxels) = storage.voxels(pool_idx) else {
            return;
        };
        for local_index in 0..voxels.len() {
            if keep(sampler.sample_pool_voxel(pool_idx, local_index)) {
                count += 1;
            }
        }
    });
    count
}

fn fill_voxels(
    storage: &BlockSparseStorage,
    sampler: &TsdfSampler<'_>,
    geometry: &VoxelGeometry,
    keep: impl Fn(SdfSample) -> bool,
    centers: &mut [[f32; 3]],
    sdf_values: &mut [f32],
) -> usize {
    let mut written = 0_usize;
    for_each_selected_block(storage, None, |pool_idx| {
        let Ok(key) = storage.block_coords(pool_idx) else {
            return;
        };
        let Ok(voxels) = storage.voxels(pool_idx) else {
            return;
        };
        for local_index in 0..voxels.len() {
            let sample = sampler.sample_pool_voxel(pool_idx, local_index);
            if keep(sample) {
                centers[written] = geometry.block_local_to_world(key, local_index);
                sdf_values[written] = sample.sdf;
                written += 1;
            }
        }
    });
    written
}

fn fill_voxels_masked(
    storage: &BlockSparseStorage,
    sampler: &TsdfSampler<'_>,
    geometry: &VoxelGeometry,
    keep: impl Fn(SdfSample) -> bool,
    block_mask: Option<&[u8]>,
    centers: &mut [[f32; 3]],
    pool_idx_per_voxel: &mut [u32],
) -> usize {
    let mut written = 0_usize;
    for_each_selected_block(storage, block_mask, |pool_idx| {
        let Ok(key) = storage.block_coords(pool_idx) else {
            return;
        };
        let Ok(voxels) = storage.voxels(pool_idx) else {
            return;
        };
        for local_index in 0..voxels.len() {
            if keep(sampler.sample_pool_voxel(pool_idx, local_index)) {
                centers[written] = geometry.block_local_to_world(key, local_index);
                pool_idx_per_voxel[written] = pool_idx;
                written += 1;
            }
        }
    });
    written
}

struct EdgeIndex<'a> {
    flags: &'a [u8],
    offsets: &'a [u32],
    total: u32,
}

struct EdgeScan<'a> {
    storage: &'a BlockSparseStorage,
    sampler: &'a TsdfSampler<'a>,
    geometry: &'a VoxelGeometry,
    block_size: usize,
    block_voxels: usize,
    grid_shape: [u32; 3],
    counted: usize,
}

impl EdgeScan<'_> {
    fn count_edges(
        &self,
        flags: &mut [u8],
        counts: &mut [u32],
        keep: &dyn Fn(u32, usize) -> bool,
    ) -> u32 {
        let mut total = 0_u32;
        for pool_idx in self.storage.active_pool_indices() {
            let base = pool_idx as usize * self.block_voxels;
            for local_index in 0..self.block_voxels {
                let bits = self.crossing_bits(pool_idx, local_index, keep);
                let index = base + local_index;
                flags[index] = bits;
                if bits != 0 {
                    let count = bits.count_ones();
                    // Group on the flat voxel index, not the block: a block with
                    // more than `POINT_SCAN_GROUP` voxels spans several groups and
                    // the sampler scans one flat 64-slot window per rank.
                    let group = index / POINT_SCAN_GROUP;
                    counts[group] = counts[group].saturating_add(count);
                    total = total.saturating_add(count);
                }
            }
        }
        total
    }

    fn crossing_bits(
        &self,
        pool_idx: u32,
        local_index: usize,
        keep: &dyn Fn(u32, usize) -> bool,
    ) -> u8 {
        let sample = self.sampler.sample_pool_voxel(pool_idx, local_index);
        if !sample.is_observed() || !sample.sdf.is_finite() {
            return 0;
        }
        let Ok(key) = self.storage.block_coords(pool_idx) else {
            return 0;
        };
        let local = [
            local_index % self.block_size,
            (local_index / self.block_size) % self.block_size,
            local_index / (self.block_size * self.block_size),
        ];
        let offset = self.geometry.block_offset();
        let mut grid = [0_i32; 3];
        for axis in 0..3 {
            grid[axis] = (key[axis] + offset[axis]) * self.block_size as i32 + local[axis] as i32;
        }
        let extents = [self.grid_shape[2], self.grid_shape[1], self.grid_shape[0]];
        if (0..3).any(|axis| grid[axis] < 0 || grid[axis] >= extents[axis] as i32) {
            return 0;
        }
        let mut bits = 0_u8;
        for axis in 0..3 {
            if grid[axis] + 1 >= extents[axis] as i32 {
                continue;
            }
            let Some((neighbor_pool, neighbor_local)) = self.neighbor(pool_idx, &local, axis)
            else {
                continue;
            };
            let neighbor = self
                .sampler
                .sample_pool_voxel(neighbor_pool, neighbor_local);
            if !neighbor.is_observed()
                || !neighbor.sdf.is_finite()
                || (sample.sdf <= 0.0) == (neighbor.sdf <= 0.0)
            {
                continue;
            }
            let t = sample.sdf / (sample.sdf - neighbor.sdf);
            let owner = if t > 0.5 {
                (neighbor_pool, neighbor_local)
            } else {
                (pool_idx, local_index)
            };
            if !keep(owner.0, owner.1) {
                continue;
            }
            bits |= 1 << axis;
        }
        bits
    }

    fn neighbor(&self, pool_idx: u32, local: &[usize; 3], axis: usize) -> Option<(u32, usize)> {
        let mut coordinate = local[axis] + 1;
        let neighbor_pool = if coordinate == self.block_size {
            coordinate = 0;
            let mut key = self.storage.block_coords(pool_idx).ok()?;
            key[axis] += 1;
            self.storage.find_block(key)?
        } else {
            pool_idx
        };
        let mut neighbor_local = [local[0], local[1], local[2]];
        neighbor_local[axis] = coordinate;
        let block_size = self.block_size;
        let index = neighbor_local[2] * block_size * block_size
            + neighbor_local[1] * block_size
            + neighbor_local[0];
        Some((neighbor_pool, index))
    }

    fn sample(
        &self,
        index: &EdgeIndex<'_>,
        seed: u32,
        budget: usize,
        positions: &mut [[f32; 3]],
        sources: &mut [[u32; 2]],
    ) -> usize {
        let (flags, offsets, total) = (index.flags, index.offsets, index.total);
        if total == 0 {
            return 0;
        }
        let voxel_size = self.geometry.voxel_size();
        let mut accepted = 0_usize;
        for proposal in 0..budget {
            let mut rng = PointRng::new(seed, proposal as u64);
            let mut rank = rng.below(total);
            let mut lo = 0_usize;
            let mut hi = offsets.len() - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if offsets[mid] <= rank {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            rank -= offsets[lo];
            let mut picked = None;
            for slot in 0..POINT_SCAN_GROUP {
                let index = lo * POINT_SCAN_GROUP + slot;
                if index >= self.counted {
                    break;
                }
                let bits = flags[index];
                let edges = bits.count_ones();
                if rank >= edges {
                    rank -= edges;
                    continue;
                }
                let mut axis = usize::MAX;
                for candidate in 0..3 {
                    if bits & (1 << candidate) != 0 {
                        if rank == 0 {
                            axis = candidate;
                            break;
                        }
                        rank -= 1;
                    }
                }
                picked = Some((index, axis));
                break;
            }
            let Some((voxel, axis)) = picked else {
                continue;
            };
            if axis == usize::MAX {
                continue;
            }
            let pool_idx = (voxel / self.block_voxels) as u32;
            let local_index = voxel % self.block_voxels;
            let local = [
                local_index % self.block_size,
                (local_index / self.block_size) % self.block_size,
                local_index / (self.block_size * self.block_size),
            ];
            let Some((neighbor_pool, neighbor_local)) = self.neighbor(pool_idx, &local, axis)
            else {
                continue;
            };
            let Ok(key) = self.storage.block_coords(pool_idx) else {
                continue;
            };
            let sample = self.sampler.sample_pool_voxel(pool_idx, local_index);
            let neighbor = self
                .sampler
                .sample_pool_voxel(neighbor_pool, neighbor_local);
            if !sample.is_valid() || !neighbor.is_valid() {
                continue;
            }
            let t = sample.sdf / (sample.sdf - neighbor.sdf);
            let mut point = self.geometry.block_local_to_world(key, local_index);
            for (axis_index, value) in point.iter_mut().enumerate() {
                if axis_index == axis {
                    *value += t * voxel_size;
                } else {
                    *value += (rng.uniform() - 0.5) * voxel_size;
                }
            }
            let observed = self.sampler.sample_observed(point);
            if !observed.is_observed()
                || !observed.sdf.is_finite()
                || observed.sdf.abs() >= 0.5 * voxel_size
                || point[0].is_nan()
                || point[1].is_nan()
                || point[2].is_nan()
            {
                continue;
            }
            positions[accepted] = point;
            sources[accepted] = if t > 0.5 {
                [neighbor_pool, neighbor_local as u32]
            } else {
                [pool_idx, local_index as u32]
            };
            accepted += 1;
        }
        accepted
    }
}

/// Deterministic per-proposal generator; the stream is this port's own, not
/// Warp's Philox, so a seed reproduces the same points here but not in Python.
struct PointRng {
    state: u64,
}

impl PointRng {
    fn new(seed: u32, proposal: u64) -> Self {
        let mut state = (u64::from(seed) << 32) ^ proposal.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        state ^= state >> 30;
        state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        state ^= state >> 27;
        Self { state: state | 1 }
    }

    fn next_u32(&mut self) -> u32 {
        let mut value = self.state;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.state = value;
        let mixed = value.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (mixed >> 32) as u32
    }

    fn below(&mut self, bound: u32) -> u32 {
        if bound <= 1 {
            return 0;
        }
        ((u64::from(self.next_u32()) * u64::from(bound)) >> 32) as u32
    }

    fn uniform(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
}
