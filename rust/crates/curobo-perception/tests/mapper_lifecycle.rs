// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 lifecycle tests for the reusable block-sparse mapper.
//!
//! Oracle status: the Python mapper suite (`mapper.py`, `test_mapper.py`,
//! `checkpoint_blocks.py`) needs torch, warp, and a CUDA host, so Python-oracle
//! parity is G3-blocked and is never claimed here. The frames below are analytic:
//! a pinhole camera at `z = -1.5 m` looking along `+z` with a constant `1.5 m`
//! depth image, so the observed surface is the plane `z = 0` inside a
//! `16^3`-voxel, `0.1 m` grid centered on the origin; the LiDAR case is a single
//! horizontal ring of radius `0.5 m` in the same grid.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    CameraObservation, EsdfConfig, Mapper, MapperConfig, MapperError, StorageConfig,
};

const IMAGE: usize = 16;
const FOCAL: f32 = 40.0;
const DEPTH_M: f32 = 1.5;

fn mapper_config(grid_shape: [u32; 3]) -> MapperConfig {
    let mut storage = StorageConfig::new(grid_shape);
    storage.voxel_size = 0.1;
    storage.truncation_distance = 0.2;
    storage.block_size = 4;
    storage.max_blocks = 256;
    let mut config = MapperConfig::from_storage(storage);
    config.integrator.depth_min = 0.1;
    config.integrator.depth_max = 10.0;
    config.esdf = EsdfConfig::new([grid_shape[2], grid_shape[1], grid_shape[0]]);
    config.mesh.surface_only = true;
    config.extraction_capacity = 4096;
    config
}

fn intrinsics() -> [f32; 9] {
    let center = (IMAGE as f32 - 1.0) * 0.5;
    [FOCAL, 0.0, center, 0.0, FOCAL, center, 0.0, 0.0, 1.0]
}

fn camera_pose(x: f32) -> [f32; 7] {
    [x, 0.0, -DEPTH_M, 1.0, 0.0, 0.0, 0.0]
}

fn camera(depth: &mut [f32]) -> CameraObservation {
    depth.fill(DEPTH_M);
    CameraObservation::new(depth, IMAGE, IMAGE, intrinsics(), camera_pose(0.0), 1.0).unwrap()
}

fn mapped_mapper() -> Mapper {
    let mut mapper = Mapper::new(mapper_config([16, 16, 16])).unwrap();
    let mut depth = vec![DEPTH_M; IMAGE * IMAGE];
    let mut observation = camera(&mut depth);
    for frame in 0..10 {
        observation
            .update_pose(camera_pose(0.005 * frame as f32))
            .unwrap();
        if frame % 2 == 0 {
            let stats = mapper.integrate_camera(&observation.view()).unwrap();
            assert!(stats.visible_blocks > 0, "frame {frame} saw no blocks");
            assert!(stats.updated_voxels > 0, "frame {frame} updated no voxels");
        } else {
            let frame_stats = mapper
                .integrate_frame(std::slice::from_ref(&observation.view()), &[])
                .unwrap();
            assert_eq!(frame_stats.camera_passes, 1);
            assert!(frame_stats.integration.updated_voxels > 0);
        }
    }
    mapper
}

#[test]
fn mapper_lifecycle_ten_frames_checkpoint_round_trip() {
    let mut mapper = mapped_mapper();
    assert_eq!(mapper.integrated_frames(), 10);
    let active_blocks = mapper.storage().active_blocks();
    assert!(active_blocks > 0, "the plane must allocate blocks");

    let esdf_voxels = mapper.config().esdf.n_voxels().unwrap();
    let field = mapper.compute_esdf();
    assert_eq!(field.len(), esdf_voxels);
    assert!(field.iter().all(|value| value.is_finite()));

    let surface_voxels = mapper.extract_surface_voxels(0.1).unwrap().len();
    assert!(surface_voxels > 0, "the plane must produce surface voxels");
    let triangles = mapper.extract_mesh().unwrap().len();
    assert!(triangles > 0, "the plane must produce a mesh");

    let bytes = mapper.checkpoint_bytes();
    let mut restored = Mapper::new(mapper_config([16, 16, 16])).unwrap();
    assert_eq!(restored.storage().active_blocks(), 0);
    restored.import_checkpoint_bytes(&bytes).unwrap();
    assert_eq!(restored.storage().active_blocks(), active_blocks);
    assert_eq!(restored.integrated_frames(), 0);
    assert_eq!(restored.checkpoint_bytes(), bytes);

    assert_eq!(
        restored.extract_surface_voxels(0.1).unwrap().len(),
        surface_voxels
    );
    assert_eq!(restored.extract_mesh().unwrap().len(), triangles);
}

#[test]
fn mapper_lifecycle_corrupt_and_mismatched_checkpoints_are_typed() {
    let mapper = mapped_mapper();
    let bytes = mapper.checkpoint_bytes();

    let mut corrupt = bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    let mut target = Mapper::new(mapper_config([16, 16, 16])).unwrap();
    assert_eq!(
        target.import_checkpoint_bytes(&corrupt),
        Err(MapperError::CorruptCheckpoint)
    );
    assert_eq!(target.storage().active_blocks(), 0);

    let mut truncated = bytes.clone();
    truncated.truncate(bytes.len() / 2);
    assert_eq!(
        target.import_checkpoint_bytes(&truncated),
        Err(MapperError::CorruptCheckpoint)
    );

    let mut wrong_grid = Mapper::new(mapper_config([16, 16, 24])).unwrap();
    assert_eq!(
        wrong_grid.import_checkpoint_bytes(&bytes),
        Err(MapperError::CheckpointMismatch)
    );
    assert_eq!(wrong_grid.storage().active_blocks(), 0);
}

#[test]
fn mapper_lifecycle_destroy_uninitialized_is_noop() {
    let mut mapper = Mapper::new(mapper_config([16, 16, 16])).unwrap();
    assert!(mapper.storage().is_empty());
    let before = mapper.storage().stats();
    mapper.destroy();
    mapper.destroy();
    assert_eq!(mapper.storage().stats(), before);
    assert_eq!(mapper.integrated_frames(), 0);

    let mut depth = vec![DEPTH_M; IMAGE * IMAGE];
    let observation = camera(&mut depth);
    mapper.integrate_camera(&observation.view()).unwrap();
    assert!(mapper.storage().active_blocks() > 0);
    mapper.destroy();
    assert!(mapper.storage().is_empty());
    assert_eq!(mapper.integrated_frames(), 0);

    mapper.integrate_camera(&observation.view()).unwrap();
    assert_eq!(mapper.integrated_frames(), 1);
}

#[test]
fn mapper_lifecycle_lidar_ring_integrates() {
    let mut mapper = Mapper::new(mapper_config([16, 16, 16])).unwrap();
    let ranges = vec![0.5_f32; 64];
    let image = curobo_perception::LidarRangeImage::new(
        &ranges,
        1,
        64,
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.1, 10.0],
        [0.0, 0.0],
    )
    .unwrap();
    let stats = mapper.integrate_lidar(&image).unwrap();
    assert!(stats.visible_blocks > 0);
    assert!(stats.updated_voxels > 0);
    assert_eq!(mapper.integrated_frames(), 1);
}

#[test]
fn mapper_lifecycle_steady_state_frame_allocates_nothing() {
    let mut mapper = mapped_mapper();
    mapper.reserve_mesh_triangles(1 << 16).unwrap();
    let _ = mapper.extract_surface_voxels(0.1).unwrap().len();
    let _ = mapper.extract_mesh().unwrap().len();

    let mut depth = vec![DEPTH_M; IMAGE * IMAGE];
    let observation = camera(&mut depth);

    ALLOCATIONS.with(|count| count.set(0));
    COUNTING.with(|counting| counting.set(true));
    let stats = mapper.integrate_camera(&observation.view()).unwrap();
    assert!(stats.updated_voxels > 0);
    let voxels = mapper.extract_surface_voxels(0.1).unwrap().len();
    let triangles = mapper.extract_mesh().unwrap().len();
    let allocations = COUNTING.with(|counting| {
        counting.set(false);
        ALLOCATIONS.with(|count| count.get())
    });
    assert!(voxels > 0 && triangles > 0);
    assert_eq!(allocations, 0, "one frame allocated {allocations} times");
}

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
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        // SAFETY: UB categories 3 and 12. `ptr` and `layout` describe a live block from
        // this allocator and `new_size` is nonzero, as required by `GlobalAlloc::realloc`;
        // `System::realloc` owns the move/copy and frees the old block.
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    // SAFETY: UB category 12. The `GlobalAlloc` caller guarantees `ptr` came from this
    // allocator with the same `layout`; `System::dealloc` frees exactly that live block
    // and the pointer is never used again by the counting wrapper.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: UB category 12. `ptr` and `layout` are the original pair from a live
        // allocation made by this allocator, as required by `GlobalAlloc::dealloc`;
        // `System::dealloc` frees that block exactly once.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;
