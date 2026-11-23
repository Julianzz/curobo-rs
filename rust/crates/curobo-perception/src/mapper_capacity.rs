// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mapper capacity defaults shared by the block-sparse storage, TSDF, and ESDF stages.
//!
//! Every value here mirrors `MapperCfg` in
//! `curobo/_src/perception/mapper/mapper_cfg.py` (and the block-pool sizing in
//! `block_allocation.py`). [`crate::storage`] uses them for its defaults, and the
//! block-sparse mapper stages must not introduce independent copies: changing a
//! default is a configuration change, not a code change.
//!
//! The Python-oracle suite that would compare these values against a live
//! `MapperCfg()` dump is G3-blocked in this workspace (no CUDA host, and the
//! Python mapper package needs torch/warp). The `storage_golden_capacity_defaults`
//! test pins the documented table instead.

use crate::block_hash::MAX_POOL_IDX;

/// Voxel edge length in metres (`MapperCfg.voxel_size`).
pub const DEFAULT_VOXEL_SIZE_M: f32 = 0.005;
/// ESDF voxel edge length in metres (`MapperCfg.esdf_voxel_size`).
pub const DEFAULT_ESDF_VOXEL_SIZE_M: f32 = 0.05;
/// Voxels per block edge (`MapperCfg.block_size`); 1 or a power of two up to 32.
pub const DEFAULT_BLOCK_SIZE: u32 = 8;
/// Target hash-table load factor (`MapperCfg.hash_load_factor`).
pub const DEFAULT_HASH_LOAD_FACTOR: f32 = 0.5;
/// TSDF truncation distance in metres (`MapperCfg.truncation_distance`).
pub const DEFAULT_TRUNCATION_DISTANCE_M: f32 = 0.04;
/// Minimum TSDF weight that counts as observed (`MapperCfg.minimum_tsdf_weight`).
pub const DEFAULT_MINIMUM_TSDF_WEIGHT: f32 = 0.1;
/// Minimum accepted depth in metres (`MapperCfg.depth_minimum_distance`).
pub const DEFAULT_DEPTH_MINIMUM_M: f32 = 0.1;
/// Maximum accepted depth in metres (`MapperCfg.depth_maximum_distance`).
pub const DEFAULT_DEPTH_MAXIMUM_M: f32 = 10.0;

/// Historical anchor block size used by the voxel-budget and recycle scaling
/// (`constants.REFERENCE_BLOCK_SIZE`).
pub const REFERENCE_BLOCK_SIZE: u32 = 8;
/// Voxels in one reference block, the unit of the default pool budget.
pub const REFERENCE_BLOCK_VOXELS: u64 = (REFERENCE_BLOCK_SIZE as u64).pow(3);
/// Default pool budget in voxels (`block_allocation._DEFAULT_VOXEL_BUDGET`):
/// 100,000 blocks at [`REFERENCE_BLOCK_SIZE`].
pub const DEFAULT_POOL_VOXEL_BUDGET: u64 = 100_000 * REFERENCE_BLOCK_VOXELS;
/// Recycle threshold for a reference block (`builder_decay._REFERENCE_BLOCK_EMPTY_THRESHOLD`).
pub const REFERENCE_BLOCK_EMPTY_THRESHOLD: f32 = 0.01;

/// Largest supported block edge, in voxels (`_BLOCK_SIZE_MAX`).
pub const MAX_BLOCK_SIZE: u32 = 32;

/// Returns true when `block_size` is 1 or a power of two no larger than
/// [`MAX_BLOCK_SIZE`], the specialization set the Python storage accepts.
#[must_use]
pub fn is_supported_block_size(block_size: u32) -> bool {
    block_size == 1 || (block_size.is_power_of_two() && block_size <= MAX_BLOCK_SIZE)
}

/// Fallback block-pool capacity that keeps the total voxel budget invariant to
/// `block_size` (`block_allocation.default_max_blocks`).
///
/// Clamped to [`MAX_POOL_IDX`] so a packed hash entry can still name every pool
/// index.
#[must_use]
pub fn default_max_blocks(block_size: u32) -> u32 {
    if block_size == 0 {
        return 1;
    }
    let voxels_per_block = (block_size as u64).pow(3);
    let scaled = DEFAULT_POOL_VOXEL_BUDGET / voxels_per_block;
    let clamped = scaled.max(1).min(u64::from(MAX_POOL_IDX));
    // The clamp bounds the value by MAX_POOL_IDX, so the cast is exact.
    u32::try_from(clamped).unwrap_or(MAX_POOL_IDX)
}

/// Hash-table capacity for a pool of `max_blocks` at `hash_load_factor`
/// (`MapperCfg.hash_capacity = ceil(max_blocks / hash_load_factor)`).
///
/// The computation is float32 like the Python property. It is a sizing hint:
/// a capacity rounded by one slot either way cannot change hash correctness,
/// only how full the table runs.
///
/// # Panics
///
/// Panics when `hash_load_factor` is zero or negative. Callers validate the
/// factor through [`crate::storage::StorageConfig`] before constructing storage.
#[must_use]
pub fn hash_capacity(max_blocks: u32, hash_load_factor: f32) -> u32 {
    let raw = (max_blocks as f32 / hash_load_factor).ceil();
    if !raw.is_finite() || raw <= 0.0 {
        return max_blocks.max(1);
    }
    let bounded = raw.min(i32::MAX as f32);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let capacity = bounded as u32;
    capacity.max(max_blocks.max(1))
}

/// Per-block recycle threshold: a block whose summed dynamic weight is below
/// this value and whose static voxel count is zero is recyclable
/// (`builder_decay.block_empty_threshold`).
///
/// Scales with `block_size ** 3` so the time to recycle an actively observed
/// surface block is invariant across supported block sizes.
#[must_use]
pub fn block_empty_threshold(block_size: u32) -> f32 {
    REFERENCE_BLOCK_EMPTY_THRESHOLD * (block_size as f32).powi(3)
        / (REFERENCE_BLOCK_SIZE as f32).powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_golden_capacity_defaults_match_python_table() {
        assert_eq!(DEFAULT_VOXEL_SIZE_M, 0.005);
        assert_eq!(DEFAULT_ESDF_VOXEL_SIZE_M, 0.05);
        assert_eq!(DEFAULT_BLOCK_SIZE, 8);
        assert_eq!(DEFAULT_HASH_LOAD_FACTOR, 0.5);
        assert_eq!(DEFAULT_TRUNCATION_DISTANCE_M, 0.04);
        assert_eq!(DEFAULT_MINIMUM_TSDF_WEIGHT, 0.1);
        assert_eq!(DEFAULT_DEPTH_MINIMUM_M, 0.1);
        assert_eq!(DEFAULT_DEPTH_MAXIMUM_M, 10.0);
        assert_eq!(crate::block_hash::HASH_BITS_PER_AXIS, 13);

        assert_eq!(default_max_blocks(8), 100_000);
        assert_eq!(default_max_blocks(4), 800_000);
        assert_eq!(default_max_blocks(1), MAX_POOL_IDX);
        assert_eq!(hash_capacity(100_000, 0.5), 200_000);
        assert_eq!(hash_capacity(4, 0.5), 8);
        assert!((block_empty_threshold(8) - 0.01).abs() < f32::EPSILON);
        assert!((block_empty_threshold(4) - 0.001_25).abs() < 1e-9);
        assert!(is_supported_block_size(1));
        assert!(is_supported_block_size(32));
        assert!(!is_supported_block_size(3));
        assert!(!is_supported_block_size(64));
    }
}
