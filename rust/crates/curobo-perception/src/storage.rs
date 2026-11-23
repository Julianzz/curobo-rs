// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block-sparse TSDF storage: spatial hashing, a block pool, decay, and recycling.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/storage.py`
//! (`BlockSparseTSDFCfg`, `BlockSparseTSDFData`) together with the block-pool and
//! recycle behaviour of `kernel/builder/builder_hash.py` and
//! `kernel/builder/builder_decay.py`.
//!
//! The pool is one flat, pre-allocated buffer per channel, indexed by block. A
//! frame never allocates: allocation hands out a pool index, recycling returns
//! it to a LIFO free list, and decay rewrites blocks in place. Blocks are
//! addressed by centred block coordinates; the packed key/pool-index word lives
//! in [`crate::block_hash`].
//!
//! Channels: the dynamic channel stores `[sdf_weight, weight]` per voxel in
//! float32 (the Python kernels keep the same pair in float16). The optional
//! static channel stores one primitive SDF per voxel, with `+inf` meaning "no
//! obstacle", and only participates in recycling (a block with static data is
//! never recycled).

use core::mem::size_of;

use crate::block_hash::{self, BlockHashTable, InsertSlot, MAX_POOL_IDX, is_valid_block_coord};
use crate::error::{MapperError, MapperResult};
use crate::mapper_capacity::{
    DEFAULT_BLOCK_SIZE, DEFAULT_HASH_LOAD_FACTOR, DEFAULT_MINIMUM_TSDF_WEIGHT,
    DEFAULT_TRUNCATION_DISTANCE_M, DEFAULT_VOXEL_SIZE_M, block_empty_threshold, default_max_blocks,
    hash_capacity, is_supported_block_size,
};

/// Configuration for one block-sparse storage instance.
///
/// The defaults in [`Self::new`] are the mapper capacity defaults; `grid_shape`
/// is the only required value because the Python storage rejects an unbounded
/// grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageConfig {
    /// Virtual grid dimensions as `(nz, ny, nx)` voxels, Z slowest.
    pub grid_shape: [u32; 3],
    /// World coordinate of the grid center in metres.
    pub grid_center: [f32; 3],
    /// Voxel edge length in metres.
    pub voxel_size: f32,
    /// TSDF truncation distance in metres.
    pub truncation_distance: f32,
    /// Minimum TSDF weight that counts as observed.
    pub minimum_tsdf_weight: f32,
    /// Voxels per block edge: 1 or a power of two up to 32.
    pub block_size: u32,
    /// Maximum number of pool blocks; memory scales with this value.
    pub max_blocks: u32,
    /// Target hash-table load factor in `(0, 1]`.
    pub hash_load_factor: f32,
    /// Allocate and track the static (primitive SDF) channel.
    pub enable_static: bool,
}

impl StorageConfig {
    /// Builds a configuration with the mapper capacity defaults for `grid_shape`.
    #[must_use]
    pub fn new(grid_shape: [u32; 3]) -> Self {
        Self {
            grid_shape,
            grid_center: [0.0; 3],
            voxel_size: DEFAULT_VOXEL_SIZE_M,
            truncation_distance: DEFAULT_TRUNCATION_DISTANCE_M,
            minimum_tsdf_weight: DEFAULT_MINIMUM_TSDF_WEIGHT,
            block_size: DEFAULT_BLOCK_SIZE,
            max_blocks: default_max_blocks(DEFAULT_BLOCK_SIZE),
            hash_load_factor: DEFAULT_HASH_LOAD_FACTOR,
            enable_static: false,
        }
    }

    /// Voxels in one block (`block_size ** 3`).
    #[must_use]
    pub fn block_voxels(&self) -> usize {
        (self.block_size as usize).pow(3)
    }

    /// Hash-table slots for this pool (`ceil(max_blocks / hash_load_factor)`).
    #[must_use]
    pub fn hash_capacity(&self) -> u32 {
        hash_capacity(self.max_blocks, self.hash_load_factor)
    }

    fn validate(&self) -> MapperResult<()> {
        if !is_supported_block_size(self.block_size) {
            return Err(MapperError::InvalidConfig);
        }
        if self.max_blocks == 0 || self.max_blocks > MAX_POOL_IDX {
            return Err(MapperError::InvalidConfig);
        }
        if !(self.hash_load_factor > 0.0 && self.hash_load_factor <= 1.0) {
            return Err(MapperError::InvalidConfig);
        }
        let positive = |value: f32| value > 0.0 && value.is_finite();
        if !positive(self.voxel_size)
            || !positive(self.truncation_distance)
            || !positive(self.minimum_tsdf_weight)
        {
            return Err(MapperError::InvalidConfig);
        }
        if self.grid_shape.contains(&0) || self.grid_center.iter().any(|value| !value.is_finite()) {
            return Err(MapperError::InvalidConfig);
        }
        let block_limit = 1_u32 << block_hash::HASH_BITS_PER_AXIS;
        let axis_extents = [self.grid_shape[2], self.grid_shape[1], self.grid_shape[0]];
        if axis_extents
            .iter()
            .any(|&extent| extent.div_ceil(self.block_size) > block_limit)
        {
            return Err(MapperError::InvalidConfig);
        }
        if self.hash_capacity() > i32::MAX as u32 {
            return Err(MapperError::InvalidConfig);
        }
        Ok(())
    }
}

/// Pool and hash-load statistics for one storage instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageStats {
    /// Pool high-water mark: the number of pool indices ever handed out.
    pub num_allocated: u32,
    /// Pool indices currently on the free list.
    pub free_count: u32,
    /// Blocks reachable through the hash table.
    pub active_blocks: u32,
    /// `num_allocated - active_blocks - free_count`; non-zero means a leaked index.
    pub holes: u32,
    /// Lifetime allocation failures (invalid coordinates, capacity, hash slots).
    pub allocation_failures: u32,
    /// Blocks recycled by the most recent recycle pass.
    pub recycled_last: u32,
    /// Pool high-water mark as a percentage of `max_blocks`.
    pub pool_usage_pct: f32,
    /// Free indices as a percentage of the high-water mark.
    pub fragmentation_pct: f32,
    /// Active blocks as a percentage of hash-table capacity.
    pub hash_load_pct: f32,
}

/// Hash-table occupancy for one storage instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashStats {
    /// Slots naming a live block.
    pub occupied: u32,
    /// Slots holding a deletion tombstone.
    pub tombstones: u32,
    /// Slots never written.
    pub empty: u32,
}

/// Block-sparse TSDF storage with a pre-allocated block pool.
#[derive(Debug)]
pub struct BlockSparseStorage {
    config: StorageConfig,
    block_voxels: usize,
    hash: BlockHashTable,
    block_to_hash_slot: Vec<i32>,
    block_coords: Vec<[i32; 3]>,
    dynamic: Vec<[f32; 2]>,
    static_sdf: Vec<f32>,
    static_sums: Vec<u32>,
    block_sums: Vec<f32>,
    frustum_flags: Vec<u8>,
    free_list: Vec<u32>,
    free_count: u32,
    num_allocated: u32,
    allocation_failures: u32,
    recycle_count: u32,
}

impl BlockSparseStorage {
    /// Allocates the pool and hash table described by `config`.
    ///
    /// Memory use is `max_blocks * block_voxels * 8` bytes for the dynamic
    /// channel, plus the same in float32 when `enable_static` is set; see
    /// [`Self::memory_usage_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the configuration is outside
    /// the supported block sizes, grid extents, or hash layout.
    pub fn new(config: StorageConfig) -> MapperResult<Self> {
        config.validate()?;
        let block_voxels = config.block_voxels();
        let max_blocks = config.max_blocks as usize;
        let payload_len = max_blocks * block_voxels;
        let hash = BlockHashTable::new(config.hash_capacity());
        let (static_sdf, static_sums) = if config.enable_static {
            (vec![f32::INFINITY; payload_len], vec![0_u32; max_blocks])
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            config,
            block_voxels,
            hash,
            block_to_hash_slot: vec![-1; max_blocks],
            block_coords: vec![[0; 3]; max_blocks],
            dynamic: vec![[0.0; 2]; payload_len],
            static_sdf,
            static_sums,
            block_sums: vec![0.0; max_blocks],
            frustum_flags: vec![0; max_blocks],
            free_list: vec![0; max_blocks],
            free_count: 0,
            num_allocated: 0,
            allocation_failures: 0,
            recycle_count: 0,
        })
    }

    /// Returns the configuration this instance was built from.
    #[must_use]
    pub fn config(&self) -> &StorageConfig {
        &self.config
    }

    /// Returns the number of hash-table slots.
    #[must_use]
    pub fn hash_capacity(&self) -> u32 {
        self.hash.capacity()
    }

    /// Returns the pool index of `coords`, or `None` when the block is not allocated.
    #[must_use]
    pub fn find_block(&self, coords: [i32; 3]) -> Option<u32> {
        self.hash.find(coords)
    }

    /// Returns an existing block or allocates a new one, reusing a recycled slot.
    ///
    /// The newly allocated block starts empty: dynamic weights zero, static SDF
    /// `+inf`.
    ///
    /// # Errors
    ///
    /// - [`MapperError::InvalidBlockCoord`] when `coords` is outside the packed range.
    /// - [`MapperError::Capacity`] when the pool is exhausted. This takes
    ///   precedence over [`MapperError::HashTableFull`] when both apply.
    /// - [`MapperError::HashTableFull`] when the pool can still supply an index but
    ///   the probe chain has no empty or tombstone slot.
    ///
    /// Every failure increments the storage's allocation-failure counter.
    pub fn allocate_block(&mut self, coords: [i32; 3]) -> MapperResult<u32> {
        if !is_valid_block_coord(coords) {
            self.allocation_failures += 1;
            return Err(MapperError::InvalidBlockCoord);
        }
        if let Some(pool_idx) = self.hash.find(coords) {
            return Ok(pool_idx);
        }
        if !self.has_pool_index() {
            self.allocation_failures += 1;
            return Err(MapperError::Capacity);
        }
        let slot = match self.hash.probe(coords) {
            InsertSlot::Existing(pool_idx) => return Ok(pool_idx),
            InsertSlot::Vacant(slot) => slot,
            InsertSlot::Full => {
                self.allocation_failures += 1;
                return Err(MapperError::HashTableFull);
            }
        };
        let pool_idx = if self.free_count > 0 {
            self.free_count -= 1;
            self.free_list[self.free_count as usize]
        } else {
            let fresh = self.num_allocated;
            self.num_allocated += 1;
            fresh
        };
        self.hash.write(slot, coords, pool_idx);
        #[allow(clippy::cast_possible_wrap)]
        let slot_i32 = slot as i32;
        let index = pool_idx as usize;
        self.block_to_hash_slot[index] = slot_i32;
        self.block_coords[index] = coords;
        let start = index * self.block_voxels;
        let end = start + self.block_voxels;
        self.dynamic[start..end].fill([0.0; 2]);
        self.block_sums[index] = 0.0;
        self.frustum_flags[index] = 0;
        if !self.static_sdf.is_empty() {
            self.static_sdf[start..end].fill(f32::INFINITY);
            self.static_sums[index] = 0;
        }
        Ok(pool_idx)
    }

    /// Returns an active block to the free list, leaving a hash tombstone.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn release_block(&mut self, pool_idx: u32) -> MapperResult<()> {
        let index = self.active_index(pool_idx)?;
        let coords = self.block_coords[index];
        let removed = self.hash.remove(coords);
        debug_assert!(
            removed.is_some(),
            "active block is missing from the hash table"
        );
        self.block_to_hash_slot[index] = -1;
        self.block_coords[index] = [0; 3];
        self.block_sums[index] = 0.0;
        self.frustum_flags[index] = 0;
        if !self.static_sums.is_empty() {
            self.static_sums[index] = 0;
        }
        self.free_list[self.free_count as usize] = pool_idx;
        self.free_count += 1;
        Ok(())
    }

    /// Returns the centred coordinates of an active block.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn block_coords(&self, pool_idx: u32) -> MapperResult<[i32; 3]> {
        let index = self.active_index(pool_idx)?;
        Ok(self.block_coords[index])
    }

    /// Borrows the `block_size ** 3` live TSDF voxels of an active block.
    ///
    /// Each entry is `[sdf_weight, weight]`.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn voxels(&self, pool_idx: u32) -> MapperResult<&[[f32; 2]]> {
        let range = self.active_range(pool_idx)?;
        Ok(&self.dynamic[range])
    }

    /// Mutable counterpart of [`Self::voxels`] for an integration pass.
    ///
    /// The per-block weight sums are refreshed by [`Self::refresh_weight_sums`],
    /// [`Self::apply_decay`], and checkpoint restore.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn voxels_mut(&mut self, pool_idx: u32) -> MapperResult<&mut [[f32; 2]]> {
        let range = self.active_range(pool_idx)?;
        Ok(&mut self.dynamic[range])
    }

    /// Borrows the static SDF voxels of an active block (`+inf` = no obstacle).
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::ChannelDisabled`] when the static channel is off and
    /// [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn static_voxels(&self, pool_idx: u32) -> MapperResult<&[f32]> {
        if self.static_sdf.is_empty() {
            return Err(MapperError::ChannelDisabled);
        }
        let range = self.active_range(pool_idx)?;
        Ok(&self.static_sdf[range])
    }

    /// Writes one static SDF sample, maintaining the block's finite-voxel count.
    ///
    /// A non-finite `sdf` clears the voxel back to `+inf`.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::ChannelDisabled`], [`MapperError::UnknownBlock`], or
    /// [`MapperError::InvalidVoxelIndex`].
    pub fn set_static_voxel(
        &mut self,
        pool_idx: u32,
        local_idx: usize,
        sdf: f32,
    ) -> MapperResult<()> {
        if self.static_sdf.is_empty() {
            return Err(MapperError::ChannelDisabled);
        }
        let range = self.active_range(pool_idx)?;
        if local_idx >= self.block_voxels {
            return Err(MapperError::InvalidVoxelIndex);
        }
        let index = pool_idx as usize;
        let cell = range.start + local_idx;
        let was_finite = self.static_sdf[cell].is_finite();
        if sdf.is_finite() {
            self.static_sdf[cell] = sdf;
            if !was_finite {
                self.static_sums[index] = self.static_sums[index].saturating_add(1);
            }
        } else {
            self.static_sdf[cell] = f32::INFINITY;
            if was_finite {
                self.static_sums[index] = self.static_sums[index].saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Returns how many static voxels of an active block hold a finite SDF.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::ChannelDisabled`] or [`MapperError::UnknownBlock`].
    pub fn static_block_count(&self, pool_idx: u32) -> MapperResult<u32> {
        if self.static_sums.is_empty() {
            return Err(MapperError::ChannelDisabled);
        }
        let index = self.active_index(pool_idx)?;
        Ok(self.static_sums[index])
    }

    /// Recomputes every active block's summed dynamic weight.
    pub fn refresh_weight_sums(&mut self) {
        for pool_idx in 0..self.num_allocated {
            let index = pool_idx as usize;
            self.block_sums[index] = if self.block_to_hash_slot[index] >= 0 {
                self.weight_sum_of(index)
            } else {
                0.0
            };
        }
    }

    /// Returns the summed dynamic weight recorded by the last sum refresh, decay,
    /// or checkpoint restore.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn block_weight_sum(&self, pool_idx: u32) -> MapperResult<f32> {
        let index = self.active_index(pool_idx)?;
        Ok(self.block_sums[index])
    }

    /// Clears the per-frame frustum flags.
    pub fn begin_frame(&mut self) {
        self.frustum_flags.fill(0);
    }

    /// Marks an active block as visible in the current frame's sensors.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active.
    pub fn mark_frustum(&mut self, pool_idx: u32) -> MapperResult<()> {
        let index = self.active_index(pool_idx)?;
        self.frustum_flags[index] = 1;
        Ok(())
    }

    /// Marks every active block whose key satisfies `mark`, returning the count.
    ///
    /// Batch form of [`Self::mark_frustum`] used by the frustum-aware decay
    /// pass: the predicate sees only the block key, so it never borrows the
    /// storage it marks and the pass needs no per-frame allocation.
    pub(crate) fn mark_frustum_where(&mut self, mut mark: impl FnMut([i32; 3]) -> bool) -> u32 {
        let mut marked = 0;
        for pool_idx in 0..self.num_allocated {
            let index = pool_idx as usize;
            if self.block_to_hash_slot[index] < 0 {
                continue;
            }
            if mark(self.block_coords[index]) {
                self.frustum_flags[index] = 1;
                marked += 1;
            }
        }
        marked
    }

    /// Applies one decay step and refreshes the block weight sums.
    ///
    /// In-frustum blocks decay by `time_decay * frustum_decay`; every other block
    /// decays by `time_decay`. Static data is not decayed.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] unless both factors are finite and
    /// in `[0, 1]`.
    pub fn apply_decay(&mut self, time_decay: f32, frustum_decay: f32) -> MapperResult<()> {
        let valid = |factor: f32| factor.is_finite() && (0.0..=1.0).contains(&factor);
        if !valid(time_decay) || !valid(frustum_decay) {
            return Err(MapperError::InvalidConfig);
        }
        for pool_idx in 0..self.num_allocated {
            let index = pool_idx as usize;
            if self.block_to_hash_slot[index] < 0 {
                self.block_sums[index] = 0.0;
                continue;
            }
            let factor = if self.frustum_flags[index] != 0 {
                time_decay * frustum_decay
            } else {
                time_decay
            };
            let start = index * self.block_voxels;
            let end = start + self.block_voxels;
            for voxel in &mut self.dynamic[start..end] {
                voxel[0] *= factor;
                voxel[1] *= factor;
            }
            self.block_sums[index] = self.weight_sum_of(index);
        }
        Ok(())
    }

    /// Recycles every block whose dynamic weight sum is below the block threshold
    /// and which holds no static data, returning how many were recycled.
    ///
    /// Recycled pool indices go back to the LIFO free list and their hash entries
    /// become tombstones. The pool high-water mark does not shrink, matching the
    /// Python recycler.
    pub fn recycle_empty_blocks(&mut self) -> u32 {
        let threshold = block_empty_threshold(self.config.block_size);
        let mut recycled = 0_u32;
        for pool_idx in 0..self.num_allocated {
            let index = pool_idx as usize;
            if self.block_to_hash_slot[index] < 0 {
                continue;
            }
            if self.block_sums[index] >= threshold {
                continue;
            }
            if !self.static_sums.is_empty() && self.static_sums[index] > 0 {
                continue;
            }
            let coords = self.block_coords[index];
            let removed = self.hash.remove(coords);
            debug_assert!(
                removed.is_some(),
                "active block is missing from the hash table"
            );
            self.block_to_hash_slot[index] = -1;
            self.block_coords[index] = [0; 3];
            self.frustum_flags[index] = 0;
            self.free_list[self.free_count as usize] = pool_idx;
            self.free_count += 1;
            recycled += 1;
        }
        self.recycle_count = recycled;
        recycled
    }

    /// Returns the number of pool indices handed out so far.
    #[must_use]
    pub fn num_allocated(&self) -> u32 {
        self.num_allocated
    }

    /// Returns the number of pool indices currently free.
    #[must_use]
    pub fn free_count(&self) -> u32 {
        self.free_count
    }

    /// Returns the number of blocks reachable through the hash table.
    #[must_use]
    pub fn active_blocks(&self) -> u32 {
        #[allow(clippy::cast_possible_truncation)]
        let active = self.block_to_hash_slot[..self.num_allocated as usize]
            .iter()
            .filter(|&&slot| slot >= 0)
            .count() as u32;
        active
    }

    /// Returns the lifetime allocation-failure count.
    #[must_use]
    pub fn allocation_failures(&self) -> u32 {
        self.allocation_failures
    }

    /// Returns the block-pool and load statistics.
    #[must_use]
    pub fn stats(&self) -> StorageStats {
        let active_blocks = self.active_blocks();
        let holes = self
            .num_allocated
            .saturating_sub(active_blocks)
            .saturating_sub(self.free_count);
        let max_blocks = self.config.max_blocks as f32;
        let num_allocated = self.num_allocated as f32;
        let capacity = self.hash.capacity() as f32;
        StorageStats {
            num_allocated: self.num_allocated,
            free_count: self.free_count,
            active_blocks,
            holes,
            allocation_failures: self.allocation_failures,
            recycled_last: self.recycle_count,
            pool_usage_pct: num_allocated / max_blocks * 100.0,
            fragmentation_pct: self.free_count as f32 / num_allocated.max(1.0) * 100.0,
            hash_load_pct: active_blocks as f32 / capacity * 100.0,
        }
    }

    /// Scans the hash table and returns its occupancy.
    #[must_use]
    pub fn hash_stats(&self) -> HashStats {
        let (occupied, tombstones, empty) = self.hash.counts();
        HashStats {
            occupied,
            tombstones,
            empty,
        }
    }

    /// Returns true when no block is allocated and the hash table has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.num_allocated == 0 && self.free_count == 0 && self.hash.is_clear()
    }

    /// Bytes held by the pool, hash table, and bookkeeping buffers.
    #[must_use]
    pub fn memory_usage_bytes(&self) -> usize {
        self.hash.capacity() as usize * size_of::<i64>()
            + self.dynamic.len() * size_of::<[f32; 2]>()
            + self.static_sdf.len() * size_of::<f32>()
            + self.static_sums.len() * size_of::<u32>()
            + self.block_coords.len() * size_of::<[i32; 3]>()
            + self.block_to_hash_slot.len() * size_of::<i32>()
            + self.free_list.len() * size_of::<u32>()
            + self.block_sums.len() * size_of::<f32>()
            + self.frustum_flags.len() * size_of::<u8>()
    }

    /// Clears every block and counter while keeping the buffers allocated.
    ///
    /// Payload bytes stay in place and are zeroed when their slot is allocated
    /// again, matching the lazy clear of the Python storage.
    pub fn reset(&mut self) {
        self.hash.clear();
        self.block_to_hash_slot.fill(-1);
        self.free_count = 0;
        self.num_allocated = 0;
        self.allocation_failures = 0;
        self.recycle_count = 0;
        self.block_sums.fill(0.0);
        self.frustum_flags.fill(0);
        self.static_sdf.fill(f32::INFINITY);
        self.static_sums.fill(0);
    }

    /// Returns true when `coords` lies inside the configured bounded grid.
    #[must_use]
    pub fn coord_in_grid(&self, coords: [i32; 3]) -> bool {
        let block_size = self.config.block_size;
        let blocks = [
            self.config.grid_shape[2].div_ceil(block_size),
            self.config.grid_shape[1].div_ceil(block_size),
            self.config.grid_shape[0].div_ceil(block_size),
        ];
        [0, 1, 2].into_iter().all(|axis| {
            let offset = (blocks[axis] / 2) as i32;
            let grid_coord = coords[axis] + offset;
            grid_coord >= 0 && grid_coord < blocks[axis] as i32
        })
    }

    fn weight_sum_of(&self, index: usize) -> f32 {
        let start = index * self.block_voxels;
        let end = start + self.block_voxels;
        self.dynamic[start..end].iter().map(|voxel| voxel[1]).sum()
    }

    fn has_pool_index(&self) -> bool {
        self.free_count > 0 || self.num_allocated < self.config.max_blocks
    }

    fn active_index(&self, pool_idx: u32) -> MapperResult<usize> {
        let index = pool_idx as usize;
        let known = index < self.num_allocated as usize && self.block_to_hash_slot[index] >= 0;
        if known {
            Ok(index)
        } else {
            Err(MapperError::UnknownBlock)
        }
    }

    fn active_range(&self, pool_idx: u32) -> MapperResult<core::ops::Range<usize>> {
        let index = self.active_index(pool_idx)?;
        let start = index * self.block_voxels;
        Ok(start..start + self.block_voxels)
    }

    /// Pool indices of the blocks that are active right now, in pool order.
    pub(crate) fn active_pool_indices(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.num_allocated)
            .filter(move |&pool_idx| self.block_to_hash_slot[pool_idx as usize] >= 0)
    }

    pub(crate) fn active_coords(&self, pool_idx: u32) -> [i32; 3] {
        self.block_coords[pool_idx as usize]
    }

    pub(crate) fn dynamic_block(&self, pool_idx: u32) -> &[[f32; 2]] {
        let start = pool_idx as usize * self.block_voxels;
        &self.dynamic[start..start + self.block_voxels]
    }

    pub(crate) fn static_block(&self, pool_idx: u32) -> &[f32] {
        if self.static_sdf.is_empty() {
            return &[];
        }
        let start = pool_idx as usize * self.block_voxels;
        &self.static_sdf[start..start + self.block_voxels]
    }

    /// Installs a compact checkpoint payload into this empty storage instance.
    ///
    /// The keys are staged into a scratch table first, so a checkpoint with
    /// duplicate or out-of-grid coordinates leaves this instance untouched.
    pub(crate) fn install_blocks(
        &mut self,
        coords: &[[i32; 3]],
        dynamic: &[[f32; 2]],
        static_sdf: &[f32],
    ) -> MapperResult<()> {
        if !self.is_empty() {
            return Err(MapperError::TargetNotEmpty);
        }
        let n_blocks = coords.len();
        if n_blocks > self.config.max_blocks as usize {
            return Err(MapperError::CheckpointMismatch);
        }
        let payload_len = n_blocks * self.block_voxels;
        if dynamic.len() != payload_len {
            return Err(MapperError::CorruptCheckpoint);
        }
        let expects_static = !self.static_sdf.is_empty();
        if expects_static {
            if static_sdf.len() != payload_len {
                return Err(MapperError::CheckpointMismatch);
            }
        } else if !static_sdf.is_empty() {
            return Err(MapperError::CheckpointMismatch);
        }

        let mut staged = BlockHashTable::new(self.hash.capacity());
        let mut slots = Vec::with_capacity(n_blocks);
        for (pool_idx, &coord) in coords.iter().enumerate() {
            if !is_valid_block_coord(coord) || !self.coord_in_grid(coord) {
                return Err(MapperError::CorruptCheckpoint);
            }
            #[allow(clippy::cast_possible_truncation)]
            let pool_idx = pool_idx as u32;
            slots.push(staged.insert_checked(coord, pool_idx)?);
        }

        self.reset();
        self.hash = staged;
        for (index, (&coord, &slot)) in coords.iter().zip(&slots).enumerate() {
            #[allow(clippy::cast_possible_wrap)]
            let slot_i32 = slot as i32;
            self.block_to_hash_slot[index] = slot_i32;
            self.block_coords[index] = coord;
        }
        #[allow(clippy::cast_possible_truncation)]
        let installed = n_blocks as u32;
        self.num_allocated = installed;
        self.dynamic[..payload_len].copy_from_slice(dynamic);
        if expects_static {
            self.static_sdf[..payload_len].copy_from_slice(static_sdf);
            for index in 0..n_blocks {
                let start = index * self.block_voxels;
                let end = start + self.block_voxels;
                #[allow(clippy::cast_possible_truncation)]
                let finite = self.static_sdf[start..end]
                    .iter()
                    .filter(|value| value.is_finite())
                    .count() as u32;
                self.static_sums[index] = finite;
            }
        }
        self.refresh_weight_sums();
        Ok(())
    }
}
