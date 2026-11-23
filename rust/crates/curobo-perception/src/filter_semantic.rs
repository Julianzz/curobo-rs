// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block feature field, feature sampling, and semantic voxel filtering.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/filter_semantic.py`, the
//! feature side of `storage.py` (`sample_features_at_centers`,
//! `features_normalized`), and the node/summary kernels of
//! `kernel/builder/builder_semantic.py`.
//!
//! This crate has no feature integration kernel yet and
//! [`crate::checkpoint::CheckpointMeta`] pins the feature channel disabled, so a
//! [`BlockFeatureField`] is caller-populated: [`BlockFeatureField::accumulate_node`]
//! adds `feature * weight` samples and the matching node weight, exactly like the
//! Python `block_features`/`block_feature_weight` tensors. Every read divides by
//! the stored weight, so a node with zero weight samples back as zeros.
//!
//! Feature nodes are a per-block control grid of `feature_grid ** 3` nodes,
//! `1 <= feature_grid <= block_size`, mapped from block-local voxel coordinates
//! by [`feature_node_from_local`]. A voxel's feature node is
//! [`feature_node_from_local_index`], matching the Python extraction kernels.

use crate::error::{MapperError, MapperResult};
use crate::storage::{BlockSparseStorage, StorageConfig};
use crate::tsdf_geometry::VoxelGeometry;

/// Minimum per-node weight that counts as an observed feature
/// (`feature_weight_epsilon`).
pub const FEATURE_WEIGHT_EPSILON: f32 = 1.0e-6;

/// Weight clamp used when normalizing a feature vector (`eps` in the Python
/// `normalize` calls).
const NORMALIZE_EPSILON: f32 = 1.0e-6;

/// Which side of the similarity test is retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticMode {
    /// Keep geometry whose feature node matches.
    Only,
    /// Remove geometry whose feature node matches.
    Exclude,
}

/// One fused-feature query applied to a [`BlockFeatureField`].
///
/// The target is copied into the prepared masks by
/// [`SemanticMasks::prepare`], so later changes to the slice need a new
/// `prepare` call.
#[derive(Debug, Clone, Copy)]
pub struct SemanticFilter<'a> {
    /// Target feature vector of `feature_dim` finite values.
    pub target: &'a [f32],
    /// Keep or remove matching geometry.
    pub mode: SemanticMode,
    /// Inclusive cosine-similarity threshold in `[-1, 1]`; `None` disables it.
    pub min_similarity: Option<f32>,
    /// Also require the node and target argmax channels to agree.
    pub require_argmax: bool,
}

impl<'a> SemanticFilter<'a> {
    /// Cosine filter that keeps geometry similar to `target`.
    #[must_use]
    pub fn from_similarity(target: &'a [f32], min_similarity: f32) -> Self {
        Self {
            target,
            mode: SemanticMode::Only,
            min_similarity: Some(min_similarity),
            require_argmax: false,
        }
    }

    /// Argmax-category filter that keeps geometry in the target's category.
    #[must_use]
    pub fn from_argmax(target: &'a [f32]) -> Self {
        Self {
            target,
            mode: SemanticMode::Only,
            min_similarity: None,
            require_argmax: true,
        }
    }

    /// Returns the filter with another keep/remove mode.
    #[must_use]
    pub fn with_mode(mut self, mode: SemanticMode) -> Self {
        self.mode = mode;
        self
    }

    /// Validates the Python `SemanticFilter.__post_init__` contract against
    /// `feature_dim`.
    fn validate(&self, feature_dim: usize) -> MapperResult<()> {
        if self.target.is_empty() || self.target.iter().any(|value| !value.is_finite()) {
            return Err(MapperError::InvalidConfig);
        }
        if self.min_similarity.is_none() && !self.require_argmax {
            return Err(MapperError::InvalidConfig);
        }
        if self
            .min_similarity
            .is_some_and(|threshold| !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold))
        {
            return Err(MapperError::InvalidConfig);
        }
        if self.target.len() != feature_dim {
            return Err(MapperError::InvalidConfig);
        }
        Ok(())
    }
}

/// Per-block control-grid node holding `local` along one block axis.
///
/// `local` is in `[0, block_size)` voxel units; the mapping clamps to the
/// control grid, so boundary voxels share the edge nodes.
#[must_use]
pub fn feature_axis_from_local(local: f32, block_size: usize, feature_grid: usize) -> usize {
    if feature_grid <= 1 || block_size <= 1 {
        return 0;
    }
    #[allow(clippy::cast_precision_loss)]
    let grid_max = (feature_grid - 1) as f32;
    #[allow(clippy::cast_precision_loss)]
    let scale = grid_max / (block_size - 1) as f32;
    let coordinate = ((local - 0.5) * scale).clamp(0.0, grid_max);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let axis = (coordinate + 0.5).floor() as usize;
    axis.min(feature_grid - 1)
}

/// Control-grid node index holding block-local position `local`.
#[must_use]
pub fn feature_node_from_local(local: [f32; 3], block_size: usize, feature_grid: usize) -> usize {
    let gx = feature_axis_from_local(local[0], block_size, feature_grid);
    let gy = feature_axis_from_local(local[1], block_size, feature_grid);
    let gz = feature_axis_from_local(local[2], block_size, feature_grid);
    gz * feature_grid * feature_grid + gy * feature_grid + gx
}

/// Control-grid node index holding the voxel at `local_index`
/// (`lz * block_size ** 2 + ly * block_size + lx`).
#[must_use]
pub fn feature_node_from_local_index(
    local_index: usize,
    block_size: usize,
    feature_grid: usize,
) -> usize {
    let lx = local_index % block_size;
    let ly = (local_index / block_size) % block_size;
    let lz = local_index / (block_size * block_size);
    #[allow(clippy::cast_precision_loss)]
    let local = [lx as f32 + 0.5, ly as f32 + 0.5, lz as f32 + 0.5];
    feature_node_from_local(local, block_size, feature_grid)
}

/// Weight-accumulated per-block features, the Rust home of the Python
/// `block_features`/`block_feature_weight` tensors.
///
/// The buffers are allocated once for `max_blocks * nodes * feature_dim` values
/// and reused for every frame; [`Self::accumulate_node`] adds samples and
/// [`Self::clear`] reuses the same storage.
#[derive(Debug)]
pub struct BlockFeatureField {
    block_size: usize,
    feature_grid: usize,
    feature_dim: usize,
    nodes: usize,
    max_blocks: usize,
    features: Vec<f32>,
    weights: Vec<f32>,
}

impl BlockFeatureField {
    /// Allocates an empty field for `config`'s block pool.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when `feature_dim` is zero (the
    /// Python `feature_dim > 0` requirement), when `feature_grid` is outside
    /// `1..=block_size`, or when the buffer size overflows.
    pub fn new(
        config: &StorageConfig,
        feature_grid: usize,
        feature_dim: usize,
    ) -> MapperResult<Self> {
        let block_size = config.block_size as usize;
        if feature_dim == 0 || feature_grid == 0 || feature_grid > block_size {
            return Err(MapperError::InvalidConfig);
        }
        let nodes = feature_grid
            .checked_pow(3)
            .ok_or(MapperError::InvalidConfig)?;
        let max_blocks = config.max_blocks as usize;
        let values = max_blocks
            .checked_mul(nodes)
            .and_then(|count| count.checked_mul(feature_dim))
            .ok_or(MapperError::InvalidConfig)?;
        Ok(Self {
            block_size,
            feature_grid,
            feature_dim,
            nodes,
            max_blocks,
            features: vec![0.0; values],
            weights: vec![0.0; max_blocks * nodes],
        })
    }

    /// Per-block feature dimensionality.
    #[must_use]
    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    /// Control-grid resolution per block axis.
    #[must_use]
    pub fn feature_grid(&self) -> usize {
        self.feature_grid
    }

    /// Control-grid nodes per block (`feature_grid ** 3`).
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Block-pool capacity this field covers.
    #[must_use]
    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Returns the weight-accumulated features and weight of one node.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the block or node index is
    /// outside the field.
    pub fn node(&self, pool_idx: u32, node: usize) -> MapperResult<(&[f32], f32)> {
        let offset = self.node_offset(pool_idx, node)?;
        let end = offset + self.feature_dim;
        Ok((
            &self.features[offset..end],
            self.weights[pool_idx as usize * self.nodes + node],
        ))
    }

    /// Adds `weight * features` and `weight` to one node.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for an out-of-range block or node,
    /// a `features` length other than [`Self::feature_dim`], or non-finite or
    /// negative values.
    pub fn accumulate_node(
        &mut self,
        pool_idx: u32,
        node: usize,
        features: &[f32],
        weight: f32,
    ) -> MapperResult<()> {
        let offset = self.node_offset(pool_idx, node)?;
        if features.len() != self.feature_dim
            || !weight.is_finite()
            || weight < 0.0
            || features.iter().any(|value| !value.is_finite())
        {
            return Err(MapperError::InvalidConfig);
        }
        let end = offset + self.feature_dim;
        for (slot, &value) in self.features[offset..end].iter_mut().zip(features) {
            *slot += value * weight;
        }
        self.weights[pool_idx as usize * self.nodes + node] += weight;
        Ok(())
    }

    /// Clears every sample while keeping the buffers allocated.
    pub fn clear(&mut self) {
        self.features.fill(0.0);
        self.weights.fill(0.0);
    }

    /// Clears one block's nodes, for a recycled pool index.
    pub fn clear_block(&mut self, pool_idx: u32) {
        if pool_idx as usize >= self.max_blocks {
            return;
        }
        let start = pool_idx as usize * self.nodes * self.feature_dim;
        self.features[start..start + self.nodes * self.feature_dim].fill(0.0);
        let weights = pool_idx as usize * self.nodes;
        self.weights[weights..weights + self.nodes].fill(0.0);
    }

    /// Node index holding `world` inside the block addressed by `block_key`.
    #[must_use]
    pub fn node_index_at_world(
        &self,
        geometry: &VoxelGeometry,
        block_key: [i32; 3],
        world: [f32; 3],
    ) -> usize {
        feature_node_from_local(
            block_local(geometry, block_key, world),
            self.block_size,
            self.feature_grid,
        )
    }

    /// Samples the nearest node's normalized feature vector at `world`.
    ///
    /// Writes [`Self::feature_dim`] values to `out` and returns that count; the
    /// divisor is the node weight clamped to [`NORMALIZE_EPSILON`], so an
    /// unsampled node reads back as zeros like the Python
    /// `sample_features_at_centers`.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for an out-of-range block or a
    /// short `out` buffer.
    pub fn sample_node(
        &self,
        geometry: &VoxelGeometry,
        pool_idx: u32,
        block_key: [i32; 3],
        world: [f32; 3],
        out: &mut [f32],
    ) -> MapperResult<usize> {
        if out.len() < self.feature_dim {
            return Err(MapperError::InvalidConfig);
        }
        let node = self.node_index_at_world(geometry, block_key, world);
        let (features, weight) = self.node(pool_idx, node)?;
        let divisor = weight.max(NORMALIZE_EPSILON);
        for (slot, &value) in out[..self.feature_dim].iter_mut().zip(features) {
            *slot = value / divisor;
        }
        Ok(self.feature_dim)
    }

    /// Returns the block's cosine-query vector: node-summed features divided by
    /// the node-summed weight.
    ///
    /// Writes [`Self::feature_dim`] values to `out` and returns the raw weight
    /// sum (zero for an unobserved block, whose vector is therefore zeros).
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for an out-of-range block or a
    /// short `out` buffer.
    pub fn block_vector(&self, pool_idx: u32, out: &mut [f32]) -> MapperResult<f32> {
        if out.len() < self.feature_dim || pool_idx as usize >= self.max_blocks {
            return Err(MapperError::InvalidConfig);
        }
        let vector = &mut out[..self.feature_dim];
        vector.fill(0.0);
        let base = pool_idx as usize * self.nodes;
        let mut weight_sum = 0.0_f32;
        for node in 0..self.nodes {
            let offset = (base + node) * self.feature_dim;
            for (slot, &value) in vector
                .iter_mut()
                .zip(&self.features[offset..offset + self.feature_dim])
            {
                *slot += value;
            }
            weight_sum += self.weights[base + node];
        }
        let divisor = weight_sum.max(NORMALIZE_EPSILON);
        for slot in vector.iter_mut() {
            *slot /= divisor;
        }
        Ok(weight_sum)
    }

    fn node_offset(&self, pool_idx: u32, node: usize) -> MapperResult<usize> {
        if pool_idx as usize >= self.max_blocks || node >= self.nodes {
            return Err(MapperError::InvalidConfig);
        }
        Ok((pool_idx as usize * self.nodes + node) * self.feature_dim)
    }
}

/// Prepared per-node and per-block keep masks for one [`SemanticFilter`].
///
/// Mirrors the Python `_SemanticFilterWorkspace`: `node_match` marks every node
/// that satisfies the filter, `block_has_keep` marks blocks holding at least one
/// retained node (mode-aware), and [`Self::keeps_voxel`] combines them with the
/// filter's mode exactly like `semantic_local_idx_keep`.
#[derive(Debug)]
pub struct SemanticMasks {
    block_size: usize,
    feature_grid: usize,
    nodes: usize,
    max_blocks: usize,
    node_match: Vec<u8>,
    block_has_keep: Vec<u8>,
    exclude: bool,
    prepared: bool,
}

impl SemanticMasks {
    /// Allocates masks covering the same blocks and nodes as `field`.
    #[must_use]
    pub fn new(field: &BlockFeatureField) -> Self {
        Self {
            block_size: field.block_size,
            feature_grid: field.feature_grid,
            nodes: field.nodes,
            max_blocks: field.max_blocks,
            node_match: vec![0; field.max_blocks * field.nodes],
            block_has_keep: vec![0; field.max_blocks],
            exclude: false,
            prepared: false,
        }
    }

    /// Evaluates `filter` against every active block of `storage`.
    ///
    /// The target is unit-normalized when `min_similarity` is set, so the stored
    /// dot product is the cosine the Python prepare kernel compares. Recycle or
    /// feature changes invalidate the masks; call this again before extracting.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a filter outside the Python
    /// contract, masks sized for another field, or a storage whose block pool is
    /// larger than the field.
    pub fn prepare(
        &mut self,
        filter: &SemanticFilter<'_>,
        field: &BlockFeatureField,
        storage: &BlockSparseStorage,
    ) -> MapperResult<()> {
        self.check_shape(field)?;
        filter.validate(field.feature_dim)?;
        if storage.num_allocated() as usize > self.max_blocks {
            return Err(MapperError::InvalidConfig);
        }
        let target_is_unit = filter.min_similarity.is_some();
        let target_scale = if target_is_unit {
            let norm_sq = filter
                .target
                .iter()
                .fold(0.0_f32, |sum, &value| sum + value * value);
            if norm_sq <= 0.0 {
                return Err(MapperError::InvalidConfig);
            }
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        let target_argmax = if filter.require_argmax {
            Some(argmax_channel(filter.target))
        } else {
            None
        };
        let use_cosine = filter.min_similarity.is_some();
        let threshold = filter.min_similarity.unwrap_or(-1.0);
        let exclude = filter.mode == SemanticMode::Exclude;

        self.node_match.fill(0);
        self.block_has_keep.fill(0);
        self.exclude = exclude;
        self.prepared = true;

        for pool_idx in storage.active_pool_indices() {
            if pool_idx as usize >= self.max_blocks {
                continue;
            }
            let block = pool_idx as usize;
            let mut has_keep = false;
            for node in 0..self.nodes {
                let (features, weight) = field.node(pool_idx, node)?;
                let matches = if weight <= FEATURE_WEIGHT_EPSILON {
                    false
                } else {
                    node_matches(
                        features,
                        filter.target,
                        target_scale,
                        use_cosine,
                        threshold,
                        target_argmax,
                    )
                };
                self.node_match[block * self.nodes + node] = u8::from(matches);
                has_keep |= if exclude { !matches } else { matches };
            }
            self.block_has_keep[block] = u8::from(has_keep);
        }
        Ok(())
    }

    /// Returns true when the masks were prepared for the current map.
    #[must_use]
    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    /// Drops the prepared masks.
    pub fn clear(&mut self) {
        self.node_match.fill(0);
        self.block_has_keep.fill(0);
        self.prepared = false;
    }

    /// Returns true when the voxel at `local_index` of `pool_idx` is retained.
    #[must_use]
    pub fn keeps_voxel(&self, pool_idx: u32, local_index: usize) -> bool {
        if local_index >= self.block_size * self.block_size * self.block_size {
            return false;
        }
        let node = feature_node_from_local_index(local_index, self.block_size, self.feature_grid);
        self.keeps_node(pool_idx, node)
    }

    /// Returns true when the feature `node` of `pool_idx` is retained.
    #[must_use]
    pub fn keeps_node(&self, pool_idx: u32, node: usize) -> bool {
        if !self.prepared || pool_idx as usize >= self.max_blocks || node >= self.nodes {
            return false;
        }
        let block = pool_idx as usize;
        if self.block_has_keep[block] == 0 {
            return false;
        }
        let matches = self.node_match[block * self.nodes + node] != 0;
        if self.exclude { !matches } else { matches }
    }

    fn check_shape(&self, field: &BlockFeatureField) -> MapperResult<()> {
        let same = self.max_blocks == field.max_blocks
            && self.nodes == field.nodes
            && self.block_size == field.block_size
            && self.feature_grid == field.feature_grid;
        if same {
            Ok(())
        } else {
            Err(MapperError::InvalidConfig)
        }
    }
}

fn node_matches(
    features: &[f32],
    target: &[f32],
    target_scale: f32,
    use_cosine: bool,
    threshold: f32,
    target_argmax: Option<usize>,
) -> bool {
    let mut matches = true;
    if use_cosine {
        let mut dot = 0.0_f32;
        let mut norm_sq = 0.0_f32;
        for (&value, &wanted) in features.iter().zip(target) {
            dot += value * wanted * target_scale;
            norm_sq += value * value;
        }
        let cosine = if norm_sq > 0.0 {
            dot / norm_sq.sqrt()
        } else {
            0.0
        };
        matches = cosine >= threshold;
    }
    if let Some(wanted) = target_argmax {
        matches = matches && argmax_channel(features) == wanted;
    }
    matches
}

fn argmax_channel(values: &[f32]) -> usize {
    let mut best = 0;
    let mut maximum = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > maximum {
            maximum = value;
            best = index;
        }
    }
    best
}

fn block_local(geometry: &VoxelGeometry, block_key: [i32; 3], world: [f32; 3]) -> [f32; 3] {
    let continuous = geometry.world_to_continuous_voxel(world);
    let offset = geometry.block_offset();
    #[allow(clippy::cast_precision_loss)]
    let block_size = geometry.block_size() as f32;
    let mut local = [0.0_f32; 3];
    for (axis, value) in local.iter_mut().enumerate() {
        let base = (block_key[axis] + offset[axis]) as f32 * block_size;
        *value = continuous[axis] - base;
    }
    local
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> BlockFeatureField {
        let mut config = StorageConfig::new([8, 8, 8]);
        config.block_size = 4;
        config.max_blocks = 4;
        BlockFeatureField::new(&config, 2, 3).expect("valid feature field")
    }

    #[test]
    fn filter_semantic_node_mapping_matches_the_control_grid() {
        // feature_grid = 2 over block_size = 4: local 0.5 -> node 0, local 3.5 -> node 1.
        assert_eq!(feature_axis_from_local(0.5, 4, 2), 0);
        assert_eq!(feature_axis_from_local(2.5, 4, 2), 1);
        assert_eq!(feature_node_from_local([0.5, 0.5, 0.5], 4, 2), 0);
        assert_eq!(feature_node_from_local([3.5, 3.5, 3.5], 4, 2), 7);
        assert_eq!(feature_node_from_local_index(0, 4, 2), 0);
        assert_eq!(feature_node_from_local_index(63, 4, 2), 7);
        // A one-node grid collapses every voxel onto node 0.
        assert_eq!(feature_node_from_local_index(37, 4, 1), 0);
    }

    #[test]
    fn filter_semantic_accumulation_normalizes_by_node_weight() {
        let mut field = field();
        field
            .accumulate_node(0, 0, &[1.0, 2.0, 3.0], 2.0)
            .expect("accumulates");
        let (features, weight) = field.node(0, 0).expect("node exists");
        assert_eq!(weight, 2.0);
        assert_eq!(features, &[2.0, 4.0, 6.0]);
        field
            .accumulate_node(0, 0, &[1.0, 0.0, 0.0], 2.0)
            .expect("accumulates");
        let (features, weight) = field.node(0, 0).expect("node exists");
        assert_eq!(weight, 4.0);
        assert_eq!(features, &[4.0, 4.0, 6.0]);
        let mut vector = [0.0_f32; 3];
        let weight_sum = field.block_vector(0, &mut vector).expect("vector");
        assert_eq!(weight_sum, 4.0);
        assert_eq!(vector, [1.0, 1.0, 1.5]);
        assert_eq!(
            field.accumulate_node(9, 0, &[0.0; 3], 1.0),
            Err(MapperError::InvalidConfig)
        );
    }
}
