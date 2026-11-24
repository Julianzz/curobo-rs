// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for block-sparse TSDF storage: allocation, recycling, hashing,
//! decay, and checkpoints.
//!
//! Oracle status: the Python mapper suite (`storage.py`, `builder_hash.py`,
//! `builder_decay.py`, `checkpoint_blocks.py`) needs torch and warp, and this
//! workspace has no CUDA host, so Python-oracle parity is G3-blocked. The pinned
//! numbers below are literal transcriptions of the documented Python formulas:
//! the packed entry layout from `constants.HashLayout`, the `spatial_hash` primes,
//! the pool sizing from `block_allocation.default_max_blocks`, the recycle
//! threshold from `builder_decay`, and the checkpoint metadata keys from
//! `checkpoint_blocks.build_block_metadata`.
//!
//! `tests/allocation_stability.rs` owns the crate's counting allocator; this file
//! defines its own because one binary can hold one `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    BlockSparseStorage, DEFAULT_BLOCK_SIZE, DEFAULT_DEPTH_MAXIMUM_M, DEFAULT_DEPTH_MINIMUM_M,
    DEFAULT_ESDF_VOXEL_SIZE_M, DEFAULT_HASH_LOAD_FACTOR, DEFAULT_MINIMUM_TSDF_WEIGHT,
    DEFAULT_TRUNCATION_DISTANCE_M, DEFAULT_VOXEL_SIZE_M, HASH_BITS_PER_AXIS, MapperError,
    StorageConfig, default_max_blocks, hash_capacity, pack_hash_entry, spatial_hash,
};

const CHECKPOINT_OVERHEAD: usize = 76;
const PAYLOAD_VOXEL_BYTES: usize = size_of::<[f32; 2]>();
const COORD_BYTES: usize = size_of::<[i32; 3]>();

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

impl CountingAllocator {
    fn record() {
        let _ = COUNTING.try_with(|counting| {
            if counting.get() {
                let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
            }
        });
    }
}

// SAFETY: UB category 13 (library contract). Every method below delegates allocation
// to `System`, which upholds `GlobalAlloc`'s alignment, lifetime and thread-safety
// contract; the extra counters are thread-local and cannot race with other threads.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: UB category 13. `GlobalAlloc` callers guarantee a valid, nonzero `Layout`;
    // `System::alloc` returns an aligned block or null and this call never dereferences
    // the pointer. `record` only mutates thread-local counters.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: UB category 13. `layout` is the nonzero layout guaranteed by the
        // `GlobalAlloc::alloc` caller; forwarding it to `System` preserves alignment
        // and allocation ownership, and the result is returned without dereference.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: UB category 13. `GlobalAlloc` callers guarantee a valid, nonzero `Layout`;
    // `System::alloc_zeroed` returns an aligned block whose requested bytes are zeroed,
    // or null. `record` only mutates thread-local counters.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: UB category 13. `layout` is the nonzero layout guaranteed by the
        // `GlobalAlloc::alloc_zeroed` caller; `System` zero-initializes the requested
        // bytes and returns an aligned block or null, without any dereference here.
        unsafe { System.alloc_zeroed(layout) }
    }

    // SAFETY: UB categories 3 and 12. The `GlobalAlloc` caller guarantees `ptr` came
    // from this allocator and `layout` describes that live block with nonzero `new_size`;
    // `System::realloc` preserves the overlap and frees the old block. `record` is thread-local.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        // SAFETY: UB categories 3 and 12. `ptr` and `layout` describe a live block from
        // this allocator and `new_size` is nonzero, as required by `GlobalAlloc::realloc`;
        // `System::realloc` owns the move/copy and frees the old block.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    // SAFETY: UB category 12. The `GlobalAlloc` caller guarantees `ptr` came from this
    // allocator with the same `layout`; `System::dealloc` frees exactly that live block
    // and the pointer is never used again by the counting wrapper.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: UB category 12. `ptr` and `layout` are the original pair from a live
        // allocation made by this allocator, as required by `GlobalAlloc::dealloc`;
        // `System::dealloc` frees that block exactly once.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocations(body: impl FnOnce()) -> usize {
    let _ = ALLOCATIONS.try_with(|count| count.set(0));
    let _ = COUNTING.try_with(|counting| counting.set(true));
    body();
    let _ = COUNTING.try_with(|counting| counting.set(false));
    ALLOCATIONS.try_with(|count| count.get()).unwrap_or(0)
}

fn config(max_blocks: u32, block_size: u32) -> StorageConfig {
    let mut config = StorageConfig::new([512, 512, 512]);
    config.max_blocks = max_blocks;
    config.block_size = block_size;
    config
}

#[test]
fn storage_golden_capacity_defaults_match_python_table() {
    let defaults = StorageConfig::new([512, 512, 512]);
    assert_eq!(defaults.voxel_size, 0.005);
    assert_eq!(defaults.truncation_distance, 0.04);
    assert_eq!(defaults.minimum_tsdf_weight, 0.1);
    assert_eq!(defaults.block_size, 8);
    assert_eq!(defaults.hash_load_factor, 0.5);
    assert_eq!(defaults.max_blocks, 100_000);
    assert_eq!(defaults.hash_capacity(), 200_000);
    assert_eq!(defaults.grid_center, [0.0; 3]);
    assert!(!defaults.enable_static);

    assert_eq!(DEFAULT_VOXEL_SIZE_M, 0.005);
    assert_eq!(DEFAULT_ESDF_VOXEL_SIZE_M, 0.05);
    assert_eq!(DEFAULT_BLOCK_SIZE, 8);
    assert_eq!(DEFAULT_HASH_LOAD_FACTOR, 0.5);
    assert_eq!(DEFAULT_TRUNCATION_DISTANCE_M, 0.04);
    assert_eq!(DEFAULT_MINIMUM_TSDF_WEIGHT, 0.1);
    assert_eq!(DEFAULT_DEPTH_MINIMUM_M, 0.1);
    assert_eq!(DEFAULT_DEPTH_MAXIMUM_M, 10.0);
    assert_eq!(HASH_BITS_PER_AXIS, 13);
    assert_eq!(default_max_blocks(8), 100_000);
    assert_eq!(hash_capacity(100_000, 0.5), 200_000);
}

#[test]
fn storage_golden_hash_slots_match_python_formula() {
    assert_eq!(pack_hash_entry([0, 0, 0], 7), -9_222_245_999_508_979_705);
    assert_eq!(pack_hash_entry([-1, 2, -3], 0), 9_222_246_824_042_037_248);
    assert_eq!(spatial_hash([1, 0, 0], 200_000), 56_093);
    assert_eq!(spatial_hash([37, -91, 123], 200_000), 192_615);
    assert_eq!(spatial_hash([-4096, 4095, 0], 64), 33);
}

#[test]
fn storage_golden_allocate_find_and_recycle_pool() {
    let mut storage = BlockSparseStorage::new(config(4, 8)).unwrap();

    assert_eq!(storage.allocate_block([0, 0, 0]).unwrap(), 0);
    assert_eq!(storage.allocate_block([1, 0, 0]).unwrap(), 1);
    assert_eq!(
        storage.allocate_block([0, 0, 0]).unwrap(),
        0,
        "an allocated block must be returned, not duplicated"
    );
    assert_eq!(storage.find_block([1, 0, 0]), Some(1));
    assert_eq!(storage.num_allocated(), 2);
    assert_eq!(storage.free_count(), 0);
    assert_eq!(storage.stats().holes, 0);

    storage.release_block(1).unwrap();
    assert_eq!(storage.find_block([1, 0, 0]), None);
    assert_eq!(storage.free_count(), 1);
    assert_eq!(storage.active_blocks(), 1);
    assert_eq!(
        storage.allocate_block([2, 0, 0]).unwrap(),
        1,
        "the free list reuses the released pool index"
    );
    assert_eq!(storage.num_allocated(), 2);
    assert_eq!(storage.stats().holes, 0);
    assert_eq!(storage.release_block(7), Err(MapperError::UnknownBlock));
    assert_eq!(storage.voxels(7), Err(MapperError::UnknownBlock));

    storage.reset();
    assert!(storage.is_empty());
    assert_eq!(storage.num_allocated(), 0);
    assert_eq!(storage.find_block([0, 0, 0]), None);
}

#[test]
fn storage_golden_capacity_exhaustion_is_typed() {
    let mut storage = BlockSparseStorage::new(config(2, 1)).unwrap();
    assert_eq!(storage.allocate_block([0, 0, 0]).unwrap(), 0);
    assert_eq!(storage.allocate_block([1, 0, 0]).unwrap(), 1);
    assert_eq!(
        storage.allocate_block([2, 0, 0]),
        Err(MapperError::Capacity)
    );
    assert_eq!(storage.allocation_failures(), 1);
    assert_eq!(storage.find_block([2, 0, 0]), None);
    assert_eq!(storage.stats().active_blocks, 2);
    assert_eq!(storage.stats().holes, 0);

    storage.release_block(0).unwrap();
    assert_eq!(storage.allocate_block([2, 0, 0]).unwrap(), 0);
    assert_eq!(storage.allocation_failures(), 1);

    assert_eq!(
        storage.allocate_block([-4097, 0, 0]),
        Err(MapperError::InvalidBlockCoord)
    );
    assert_eq!(storage.allocation_failures(), 2);
}

#[test]
fn storage_golden_capacity_at_unit_load_factor_is_capacity() {
    let mut cfg = config(4, 1);
    cfg.hash_load_factor = 1.0;
    assert_eq!(cfg.hash_capacity(), 4);
    let mut storage = BlockSparseStorage::new(cfg).unwrap();
    for i in 0..4_u32 {
        assert_eq!(storage.allocate_block([i as i32, 0, 0]).unwrap(), i);
    }
    assert_eq!(
        storage.hash_stats().empty,
        0,
        "the table is saturated at load factor 1.0"
    );
    assert_eq!(
        storage.allocate_block([4, 0, 0]),
        Err(MapperError::Capacity),
        "pool exhaustion wins over hash saturation"
    );
    assert_eq!(storage.allocation_failures(), 1);
    assert_eq!(
        storage.allocate_block([0, 0, 0]),
        Ok(0),
        "an existing block is still returned when the pool is full"
    );
    storage.release_block(1).unwrap();
    assert_eq!(storage.allocate_block([4, 0, 0]), Ok(1));
    assert_eq!(storage.stats().holes, 0);
}

#[test]
fn storage_golden_allocate_recycle_ten_thousand_blocks() {
    let mut storage = BlockSparseStorage::new(config(10_000, 8)).unwrap();
    let block_coord = |i: u32| {
        [
            (i % 64) as i32 - 32,
            ((i / 64) % 64) as i32 - 32,
            (i / 4096) as i32 - 32,
        ]
    };

    for i in 0..10_000_u32 {
        let pool = storage.allocate_block(block_coord(i)).unwrap();
        assert_eq!(pool, i, "an empty free list allocates in order");
    }
    let stats = storage.stats();
    assert_eq!(stats.num_allocated, 10_000);
    assert_eq!(stats.active_blocks, 10_000);
    assert_eq!(stats.free_count, 0);
    assert_eq!(stats.holes, 0);

    for pool in (0..10_000_u32).step_by(2) {
        storage.release_block(pool).unwrap();
    }
    let stats = storage.stats();
    assert_eq!(stats.free_count, 5_000);
    assert_eq!(stats.active_blocks, 5_000);
    assert_eq!(stats.holes, 0);

    for k in 0..5_000_u32 {
        let coord = [
            (k % 64) as i32 - 32,
            ((k / 64) % 64) as i32 - 32,
            31 - (k / 4096) as i32,
        ];
        let pool = storage.allocate_block(coord).unwrap();
        assert!(pool < 10_000, "recycled indices are reused");
    }
    let stats = storage.stats();
    assert_eq!(
        stats.num_allocated, 10_000,
        "the high-water mark does not grow"
    );
    assert_eq!(stats.active_blocks, 10_000);
    assert_eq!(stats.free_count, 0);
    assert_eq!(stats.holes, 0);
    assert_eq!(stats.allocation_failures, 0);
}

#[test]
fn storage_golden_decay_and_recycle_use_block_threshold() {
    let mut storage = BlockSparseStorage::new(config(4, 2)).unwrap();
    let kept = storage.allocate_block([0, 0, 0]).unwrap();
    let faded = storage.allocate_block([1, 0, 0]).unwrap();
    for voxel in storage.voxels_mut(kept).unwrap() {
        *voxel = [0.5, 1.0];
    }
    for voxel in storage.voxels_mut(faded).unwrap() {
        *voxel = [0.0, 0.001];
    }
    storage.refresh_weight_sums();
    assert!((storage.block_weight_sum(kept).unwrap() - 8.0).abs() < 1e-6);

    storage.mark_frustum(kept).unwrap();
    storage.apply_decay(0.5, 0.1).expect("valid decay factors");
    assert!((storage.block_weight_sum(kept).unwrap() - 0.4).abs() < 1e-6);
    assert!((storage.block_weight_sum(faded).unwrap() - 0.004).abs() < 1e-9);
    assert_eq!(storage.recycle_empty_blocks(), 0);

    storage.apply_decay(0.01, 1.0).expect("valid decay factors");
    assert!((storage.block_weight_sum(faded).unwrap() - 0.000_04).abs() < 1e-9);
    assert_eq!(storage.recycle_empty_blocks(), 1);
    assert_eq!(storage.find_block([1, 0, 0]), None);
    assert_eq!(storage.find_block([0, 0, 0]), Some(kept));
    assert_eq!(storage.stats().recycled_last, 1);
    assert_eq!(storage.free_count(), 1);
    assert_eq!(storage.stats().holes, 0);

    storage.begin_frame();
    storage.apply_decay(1.0, 0.0).unwrap();
    assert!((storage.block_weight_sum(kept).unwrap() - 0.004).abs() < 1e-7);

    assert_eq!(
        storage.apply_decay(1.5, 1.0),
        Err(MapperError::InvalidConfig)
    );
    assert_eq!(
        storage.apply_decay(f32::NAN, 1.0),
        Err(MapperError::InvalidConfig)
    );
}

#[test]
fn storage_golden_static_channel_blocks_recycling() {
    let mut cfg = config(4, 1);
    cfg.enable_static = true;
    let mut storage = BlockSparseStorage::new(cfg).unwrap();
    let block = storage.allocate_block([0, 0, 0]).unwrap();

    assert_eq!(storage.static_voxels(block).unwrap(), &[f32::INFINITY]);
    storage.set_static_voxel(block, 0, 0.02).unwrap();
    assert_eq!(storage.static_block_count(block).unwrap(), 1);
    assert_eq!(storage.static_voxels(block).unwrap(), &[0.02]);
    storage.voxels_mut(block).unwrap()[0] = [0.0, 0.0];
    storage.refresh_weight_sums();
    assert_eq!(storage.recycle_empty_blocks(), 0);

    storage
        .set_static_voxel(block, 0, f32::NEG_INFINITY)
        .unwrap();
    assert_eq!(storage.static_block_count(block).unwrap(), 0);
    assert_eq!(storage.recycle_empty_blocks(), 1);
    assert_eq!(storage.find_block([0, 0, 0]), None);

    let next = storage.allocate_block([1, 0, 0]).unwrap();
    assert_eq!(
        storage.set_static_voxel(next, 1, 0.0),
        Err(MapperError::InvalidVoxelIndex)
    );
    assert_eq!(storage.set_static_voxel(next, 0, f32::INFINITY), Ok(()));

    let plain = BlockSparseStorage::new(config(4, 1)).unwrap();
    assert_eq!(
        plain.static_block_count(0),
        Err(MapperError::ChannelDisabled)
    );
}

#[test]
fn storage_golden_checkpoint_round_trip_preserves_blocks() {
    let mut cfg = config(16, 8);
    cfg.enable_static = true;
    let block_voxels = cfg.block_voxels();
    let mut storage = BlockSparseStorage::new(cfg).unwrap();

    let mut expected = Vec::new();
    for (block_index, coords) in [[0, 0, 0], [1, 0, 0], [0, 2, 0], [-3, 1, 2]]
        .into_iter()
        .enumerate()
    {
        let pool = storage.allocate_block(coords).unwrap();
        for (local, voxel) in storage.voxels_mut(pool).unwrap().iter_mut().enumerate() {
            *voxel = [0.25 * local as f32, 0.5 + block_index as f32];
        }
        storage
            .set_static_voxel(pool, block_index, -0.01 * block_index as f32)
            .unwrap();
        expected.push((pool, coords, 0.5 + block_index as f32));
    }
    storage.refresh_weight_sums();

    let bytes = storage.to_checkpoint_bytes();
    assert_eq!(
        bytes.len(),
        CHECKPOINT_OVERHEAD
            + 4 * (COORD_BYTES + block_voxels * PAYLOAD_VOXEL_BYTES + block_voxels * 4)
    );
    assert_eq!(&bytes[..8], b"CUROBOBL");

    let mut restored = BlockSparseStorage::new(cfg).unwrap();
    restored.restore_checkpoint_bytes(&bytes).unwrap();
    assert_eq!(restored.num_allocated(), 4);
    assert_eq!(restored.stats().holes, 0);
    for (pool, coords, weight) in &expected {
        let restored_pool = restored.find_block(*coords).expect("block restored");
        assert_eq!(restored_pool, *pool);
        assert_eq!(restored.block_coords(restored_pool).unwrap(), *coords);
        assert_eq!(
            restored.voxels(restored_pool).unwrap(),
            storage.voxels(*pool).unwrap()
        );
        assert_eq!(
            restored.static_voxels(restored_pool).unwrap(),
            storage.static_voxels(*pool).unwrap(),
            "static payload is preserved bit-exactly for every block"
        );
        assert_eq!(restored.static_block_count(restored_pool).unwrap(), 1);
        let expected_sum = block_voxels as f32 * weight;
        assert!((restored.block_weight_sum(restored_pool).unwrap() - expected_sum).abs() < 1e-3);
    }
}

#[test]
fn storage_golden_empty_static_checkpoint_round_trip() {
    let mut cfg = config(8, 8);
    cfg.enable_static = true;
    let source = BlockSparseStorage::new(cfg).unwrap();
    let bytes = source.to_checkpoint_bytes();
    assert_eq!(
        bytes.len(),
        CHECKPOINT_OVERHEAD,
        "empty storage has no payload"
    );
    assert!(source.checkpoint_meta().has_static);

    let mut target = BlockSparseStorage::new(cfg).unwrap();
    assert_eq!(target.restore_checkpoint_bytes(&bytes), Ok(()));
    assert!(target.is_empty());
    assert!(target.checkpoint_meta().has_static);
    assert_eq!(target.stats().active_blocks, 0);
    assert_eq!(
        target.to_checkpoint_bytes(),
        bytes,
        "a restored empty storage re-exports byte-identically"
    );

    let mut plain_cfg = cfg;
    plain_cfg.enable_static = false;
    let plain = BlockSparseStorage::new(plain_cfg).unwrap();
    let mut static_target = BlockSparseStorage::new(cfg).unwrap();
    assert_eq!(
        static_target.restore_checkpoint_bytes(&plain.to_checkpoint_bytes()),
        Err(MapperError::CheckpointMismatch),
        "a static-disabled checkpoint must not restore into a static-enabled target"
    );
    assert!(static_target.is_empty());

    let mut plain_target = BlockSparseStorage::new(plain_cfg).unwrap();
    assert_eq!(
        plain_target.restore_checkpoint_bytes(&bytes),
        Err(MapperError::CheckpointMismatch),
        "a static-enabled checkpoint must not restore into a static-disabled target"
    );
    assert!(plain_target.is_empty());
}

#[test]
fn storage_golden_checkpoint_rejects_corruption_and_bad_targets() {
    let mut cfg = config(16, 4);
    cfg.enable_static = false;
    let mut storage = BlockSparseStorage::new(cfg).unwrap();
    for coords in [[0, 0, 0], [1, 0, 0], [0, 1, 1]] {
        let pool = storage.allocate_block(coords).unwrap();
        storage.voxels_mut(pool).unwrap()[0] = [0.3, 0.7];
    }
    let bytes = storage.to_checkpoint_bytes();

    let mut truncated = BlockSparseStorage::new(cfg).unwrap();
    assert_eq!(
        truncated.restore_checkpoint_bytes(&bytes[..bytes.len() - 1]),
        Err(MapperError::CorruptCheckpoint)
    );

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    let mut target = BlockSparseStorage::new(cfg).unwrap();
    assert_eq!(
        target.restore_checkpoint_bytes(&bad_magic),
        Err(MapperError::CorruptCheckpoint)
    );

    let mut bad_payload = bytes.clone();
    let last_payload_byte = bad_payload.len() - 9;
    bad_payload[last_payload_byte] ^= 0x01;
    assert_eq!(
        target.restore_checkpoint_bytes(&bad_payload),
        Err(MapperError::CorruptCheckpoint)
    );

    let mut wrong_geometry = StorageConfig::new(cfg.grid_shape);
    wrong_geometry.max_blocks = 16;
    wrong_geometry.block_size = 4;
    wrong_geometry.truncation_distance = 0.08;
    let mut mismatched = BlockSparseStorage::new(wrong_geometry).unwrap();
    assert_eq!(
        mismatched.restore_checkpoint_bytes(&bytes),
        Err(MapperError::CheckpointMismatch)
    );

    let mut occupied = BlockSparseStorage::new(cfg).unwrap();
    occupied.allocate_block([2, 2, 2]).unwrap();
    assert_eq!(
        occupied.restore_checkpoint_bytes(&bytes),
        Err(MapperError::TargetNotEmpty)
    );
    assert_eq!(
        occupied.num_allocated(),
        1,
        "a failed restore changes nothing"
    );
}

#[test]
fn storage_golden_checkpoint_bytes_are_stable_across_block_counts() {
    let config = config(64, 2);
    let mut storage = BlockSparseStorage::new(config).unwrap();
    for i in 0..8_u32 {
        storage.allocate_block([i as i32, 0, 0]).unwrap();
    }
    let small = storage.to_checkpoint_bytes();
    for i in 8..16_u32 {
        storage.allocate_block([i as i32, 0, 0]).unwrap();
    }
    let large = storage.to_checkpoint_bytes();
    let per_block = COORD_BYTES + config.block_voxels() * PAYLOAD_VOXEL_BYTES;
    assert_eq!(small.len(), CHECKPOINT_OVERHEAD + 8 * per_block);
    assert_eq!(large.len(), CHECKPOINT_OVERHEAD + 16 * per_block);

    let mut removed = BlockSparseStorage::new(config).unwrap();
    removed.restore_checkpoint_bytes(&large).unwrap();
    removed.release_block(3).unwrap();
    let compact = removed.to_checkpoint_bytes();
    assert_eq!(
        compact.len(),
        CHECKPOINT_OVERHEAD + 15 * per_block,
        "inactive blocks are not exported"
    );
    assert_eq!(removed.num_allocated(), 16);
    assert_eq!(removed.active_blocks(), 15);
}

#[test]
fn storage_golden_frame_path_allocates_nothing() {
    let mut storage = BlockSparseStorage::new(config(64, 1)).unwrap();
    let coords: Vec<[i32; 3]> = (0..64).map(|i| [i, 0, 0]).collect();
    let mut touched = 0_u32;

    let allocations = measure_allocations(|| {
        for _round in 0..50 {
            for &coord in &coords {
                if let Ok(pool) = storage.allocate_block(coord) {
                    touched = touched.wrapping_add(pool);
                }
            }
            storage.refresh_weight_sums();
            storage.begin_frame();
            if let Some(pool) = storage.find_block([0, 0, 0]) {
                let _ = storage.mark_frustum(pool);
            }
            let _ = storage.apply_decay(0.9, 0.5);
            let recycled = storage.recycle_empty_blocks();
            touched = touched.wrapping_add(recycled);
            for pool in 0..storage.num_allocated() {
                let _ = storage.release_block(pool);
            }
            let _ = storage.stats();
        }
    });

    assert_eq!(
        allocations, 0,
        "allocation/recycle/decay allocated {allocations} times over 50 frames"
    );
    assert!(touched > 0);
}
