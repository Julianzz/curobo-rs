// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for camera and LiDAR TSDF integration, weighting, truncation,
//! decay, and static-channel preservation.
//!
//! Oracle status: the Python mapper suite (`integrator_tsdf.py`,
//! `builder_camera_integrate.py`, `builder_lidar_integrate.py`,
//! `builder_decay.py`) needs torch and warp and this workspace has no CUDA host,
//! so Python-oracle parity is G3-blocked and is never claimed here. Every pinned
//! number is a literal transcription of the Python kernel formulas, hand-computed
//! for the geometry below:
//!
//! - weight `w = clamp(1.0, 0.001, 1000.0) * max((fx*V/z)*(fy*V/z), 1)` for a
//!   camera sample and `w = clamp(1.0, ...)` for a LiDAR sample;
//! - truncation `sdf = clamp(surface - range, -truncation, +truncation)` with the
//!   sample dropped below `-truncation`;
//! - voxel store `[sum(sdf * w), sum(w)]`, unnormalized;
//! - frustum decay factor `time_decay * frustum_decay` in view, `time_decay`
//!   otherwise, recycle threshold `0.01 * block_size^3 / 8^3`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    BlockSparseStorage, CameraObservationView, IntegratorConfig, LidarRangeImage, MapperError,
    PerceptionError, StorageConfig, TsdfIntegrator,
};

const INTRINSICS: [f32; 9] = [10.0, 0.0, 8.0, 0.0, 10.0, 8.0, 0.0, 0.0, 1.0];
const NARROW_INTRINSICS: [f32; 9] = [2.0, 0.0, 8.0, 0.0, 2.0, 8.0, 0.0, 0.0, 1.0];
const IDENTITY: [f32; 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
const IMAGE_SIZE: usize = 16;
const CENTER_PIXEL: usize = 8 * IMAGE_SIZE + 8;
const TOLERANCE: f32 = 1e-4;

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

fn storage_config() -> StorageConfig {
    let mut config = StorageConfig::new([16, 16, 16]);
    config.voxel_size = 0.1;
    config.block_size = 4;
    config.truncation_distance = 0.2;
    config.max_blocks = 64;
    config
}

fn storage_with(config: StorageConfig) -> BlockSparseStorage {
    BlockSparseStorage::new(config).expect("valid storage config")
}

fn integrator_for(storage: &BlockSparseStorage, settings: IntegratorConfig) -> TsdfIntegrator {
    TsdfIntegrator::new(storage.config(), settings).expect("valid integrator config")
}

fn depth_image(depth: f32) -> [f32; IMAGE_SIZE * IMAGE_SIZE] {
    let mut image = [0.0_f32; IMAGE_SIZE * IMAGE_SIZE];
    image[CENTER_PIXEL] = depth;
    image
}

fn assert_near(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < TOLERANCE,
        "{what}: expected {expected}, got {actual}"
    );
}

fn camera_view<'a>(depth: &'a [f32], intrinsics: [f32; 9]) -> CameraObservationView<'a> {
    CameraObservationView::new(depth, IMAGE_SIZE, IMAGE_SIZE, intrinsics, IDENTITY, 1.0)
        .expect("valid camera view")
}

fn lidar_view(ranges: &[f32], height: usize, width: usize) -> LidarRangeImage<'_> {
    LidarRangeImage::new(ranges, height, width, IDENTITY, [0.1, 2.0], [-0.5, 0.5])
        .expect("valid range image")
}

#[test]
fn tsdf_golden_camera_fuses_one_block_from_one_pixel() {
    // Depth 0.6 at pixel (8, 8); fx = fy = 10, cx = cy = 8, V = 0.1, trunc = 0.2.
    // Only voxel centers (0.05, 0.05, z) with 0.5 < z < 0.8 project into that pixel,
    // so block (0, 0, 1) receives locals 16 (z = 0.55), 32 (z = 0.65), 48 (z = 0.75).
    let depth = depth_image(0.6);
    let view = camera_view(&depth, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());

    let stats = integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");

    assert_eq!(
        stats.visible_blocks, 1,
        "only the in-grid ray samples count"
    );
    assert_eq!(stats.allocated_blocks, 1);
    assert_eq!(stats.updated_voxels, 3);
    assert_eq!(stats.allocation_failures, 0);
    assert_eq!(storage.active_blocks(), 1);

    let pool = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    let voxels = storage.voxels(pool).expect("active block");
    // z = 0.55: sdf = +0.05, w = (1.0/0.55)^2 = 3.3057851.
    assert_near(voxels[16][1], 3.305_785_1, "voxel 16 weight");
    assert_near(voxels[16][0], 0.165_289_26, "voxel 16 weighted sdf");
    // z = 0.65: sdf = -0.05, w = (1.0/0.65)^2 = 2.3668639.
    assert_near(voxels[32][1], 2.366_864, "voxel 32 weight");
    assert_near(voxels[32][0], -0.118_343_19, "voxel 32 weighted sdf");
    // z = 0.75: sdf = -0.15, w = (1.0/0.75)^2 = 1.7777778.
    assert_near(voxels[48][1], 1.777_777_8, "voxel 48 weight");
    assert_near(voxels[48][0], -0.266_666_67, "voxel 48 weighted sdf");
    assert_near(
        voxels[16][1] + voxels[32][1] + voxels[48][1],
        7.450_427,
        "block weight sum",
    );
    assert_near(
        storage.block_weight_sum(pool).expect("active block"),
        7.450_427,
        "refreshed block sum",
    );

    for (local, voxel) in voxels.iter().enumerate() {
        if !matches!(local, 16 | 32 | 48) {
            assert_eq!(voxel[1], 0.0, "voxel {local} must stay unweighted");
        }
    }
}

#[test]
fn tsdf_golden_camera_truncates_signed_distance() {
    let depth = depth_image(0.9);
    let view = camera_view(&depth, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    let stats = integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");
    assert_eq!(stats.visible_blocks, 1);

    let pool = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    let voxels = storage.voxels(pool).expect("active block");
    // Positive sdf clamps to +0.2: 0.2 * 3.3057851, 0.2 * 2.3668639.
    assert_near(voxels[16][0], 0.661_157, "forward-clamped sdf");
    assert_near(voxels[32][0], 0.473_372_8, "forward-clamped sdf");
    // 0.15 stays below the truncation band.
    assert_near(voxels[48][0], 0.266_666_67, "unclamped sdf");

    // Depth 0.3 puts every reachable voxel behind the surface by more than the
    // truncation distance, so the frame is a no-op.
    let behind = depth_image(0.3);
    let behind_view = camera_view(&behind, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let stats = integrator
        .integrate_camera(&mut storage, &behind_view)
        .expect("frame integrates");
    assert!(
        stats.visible_blocks > 0,
        "the ray march still allocates blocks"
    );
    assert_eq!(stats.updated_voxels, 0);
    let total_weight: f32 = (0..storage.num_allocated())
        .filter_map(|pool| storage.voxels(pool).ok())
        .flat_map(|voxels| voxels.iter())
        .map(|voxel| voxel[1])
        .sum();
    assert_eq!(total_weight, 0.0, "a fully occluded frame stores no weight");
}

#[test]
fn tsdf_golden_camera_all_zero_depth_is_noop() {
    let depth = [0.0_f32; IMAGE_SIZE * IMAGE_SIZE];
    let view = camera_view(&depth, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    let stats = integrator
        .integrate_camera(&mut storage, &view)
        .expect("all-zero depth is a no-op");
    assert_eq!(stats.visible_blocks, 0);
    assert_eq!(stats.updated_voxels, 0);
    assert_eq!(storage.active_blocks(), 0);
    assert_eq!(storage.allocation_failures(), 0);
}

#[test]
fn tsdf_golden_camera_weight_floor() {
    // fx = fy = 2 gives coverage (0.2/z)^2 < 1 at these voxels, so the
    // observation weight becomes 1.0 and the stored values are the raw sdfs.
    let depth = depth_image(0.6);
    let view = camera_view(&depth, NARROW_INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");
    let pool = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    let voxels = storage.voxels(pool).expect("active block");
    assert_near(voxels[16][1], 1.0, "floored weight");
    assert_near(voxels[32][1], 1.0, "floored weight");
    assert_near(voxels[48][1], 1.0, "floored weight");
    assert_near(voxels[16][0], 0.05, "raw sdf");
    assert_near(voxels[32][0], -0.05, "raw sdf");
    assert_near(voxels[48][0], -0.15, "raw sdf");
}

#[test]
fn tsdf_golden_lidar_bilinear_sample() {
    // 2 rows x 8 columns, constant 0.8 m, elevation [-0.5, 0.5].
    // Voxel (13, 8, 8) center (0.55, 0.05, 0.05) has range 0.5545269 and sits at
    // u = 4.1154, v = 0.4097, where the constant grid is exact, so
    // sdf = 0.8 - 0.5545269 = 0.2454731 clamps to the 0.2 truncation with w = 1.
    let ranges = [0.8_f32; 16];
    let image = lidar_view(&ranges, 2, 8);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    let stats = integrator
        .integrate_lidar(&mut storage, &image)
        .expect("frame integrates");
    assert!(stats.visible_blocks > 0);
    assert!(stats.updated_voxels > 0);

    let pool = storage.find_block([1, 0, 0]).expect("block (1,0,0)");
    let voxels = storage.voxels(pool).expect("active block");
    assert_near(voxels[1][1], 1.0, "lidar observation weight");
    assert_near(voxels[1][0], 0.2, "truncated lidar sdf");
}

#[test]
fn tsdf_golden_lidar_bilinear_beats_nearest() {
    // Same voxel as the previous test, but the four corners around (u, v) = (4.1154,
    // 0.4097) are 0.60/0.65 (row 0) and 0.55/0.60 (row 1). Bilinear gives 0.5852896
    // and sdf = 0.5852896 - 0.5545268 = 0.0307599. The nearest pixel would be
    // (4, 0), whose ray (elevation +0.5) is 0.22 m from the voxel, so a nearest-only
    // implementation stores no weight instead of this value.
    let mut ranges = [0.8_f32; 16];
    ranges[4] = 0.60;
    ranges[5] = 0.65;
    ranges[8 + 4] = 0.55;
    ranges[8 + 5] = 0.60;
    let image = lidar_view(&ranges, 2, 8);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    integrator
        .integrate_lidar(&mut storage, &image)
        .expect("frame integrates");
    let pool = storage.find_block([1, 0, 0]).expect("block (1,0,0)");
    let voxels = storage.voxels(pool).expect("active block");
    assert_near(voxels[1][1], 1.0, "bilinear sample accepted");
    assert_near(voxels[1][0], 0.030_760, "bilinear range fused");
}

#[test]
fn tsdf_golden_lidar_noop_without_valid_returns() {
    let ranges = [0.0_f32; 16];
    let image = lidar_view(&ranges, 2, 8);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    let stats = integrator
        .integrate_lidar(&mut storage, &image)
        .expect("all-zero ranges are a no-op");
    assert_eq!(stats.visible_blocks, 0);
    assert_eq!(stats.updated_voxels, 0);
    assert_eq!(storage.active_blocks(), 0);
}

#[test]
fn tsdf_golden_uniform_decay_and_recycle() {
    let depth = depth_image(0.6);
    let view = camera_view(&depth, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");

    let decayed = integrator
        .decay_uniform(&mut storage, 0.5)
        .expect("valid decay");
    assert_eq!(decayed.recycled, 0);
    assert_eq!(decayed.active_blocks, 1);
    let pool = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    let voxels = storage.voxels(pool).expect("active block");
    assert_near(voxels[16][1], 1.652_892_6, "halved weight");
    assert_near(voxels[16][0], 0.082_644_63, "halved weighted sdf");

    let cleared = integrator
        .decay_uniform(&mut storage, 0.0)
        .expect("zero decay");
    assert_eq!(cleared.recycled, 1);
    assert_eq!(cleared.active_blocks, 0);
    assert_eq!(storage.free_count(), 1);
}

#[test]
fn tsdf_golden_frustum_decay_spares_blocks_behind_camera() {
    let depth = depth_image(0.6);
    let view = camera_view(&depth, INTRINSICS);
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");

    // Block (0, 0, -2) holds voxels at z ~ -0.45, outside the camera frustum.
    let behind = storage.allocate_block([0, 0, -2]).expect("free slot");
    let voxels = storage.voxels_mut(behind).expect("active block");
    voxels[0] = [1.0, 1.0];
    storage.refresh_weight_sums();

    let stats = integrator
        .decay_frustum_aware(&mut storage, &[view], &[], 1.0, 0.5)
        .expect("valid decay");
    assert_eq!(stats.recycled, 0);

    let seen = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    assert_near(
        storage.voxels(seen).expect("active block")[16][1],
        1.652_892_6,
        "in-frustum block decays by time * frustum",
    );
    let unseen = storage.find_block([0, 0, -2]).expect("behind block");
    assert_near(
        storage.voxels(unseen).expect("active block")[0][1],
        1.0,
        "out-of-frustum block decays by time only",
    );

    // frustum_decay >= 1.0 skips marking, so every block decays by time_decay.
    integrator
        .decay_frustum_aware(&mut storage, &[view], &[], 0.5, 1.0)
        .expect("valid decay");
    assert_near(
        storage.voxels(seen).expect("active block")[16][1],
        0.826_446_3,
        "time-only decay reaches in-frustum blocks",
    );
    assert_near(
        storage.voxels(unseen).expect("active block")[0][1],
        0.5,
        "time-only decay reaches out-of-frustum blocks",
    );
}

#[test]
fn tsdf_golden_static_channel_preserved() {
    let mut config = storage_config();
    config.enable_static = true;
    let mut storage = storage_with(config);
    let depth = depth_image(0.6);
    let view = camera_view(&depth, INTRINSICS);
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");

    let pool = storage.find_block([0, 0, 1]).expect("block (0,0,1)");
    storage
        .set_static_voxel(pool, 0, 0.05)
        .expect("static channel enabled");
    assert_eq!(storage.static_block_count(pool).expect("static"), 1);

    // A second block with dynamic weight but no static data is the one that goes.
    let plain = storage.allocate_block([0, 0, -2]).expect("free slot");
    storage.voxels_mut(plain).expect("active block")[0] = [1.0, 1.0];
    storage.refresh_weight_sums();

    let stats = integrator
        .decay_uniform(&mut storage, 0.0)
        .expect("zero decay");
    assert_eq!(stats.recycled, 1, "only the block without static data goes");
    assert_eq!(stats.active_blocks, 1);
    assert!(storage.find_block([0, 0, -2]).is_none());

    let kept = storage
        .find_block([0, 0, 1])
        .expect("static block survives");
    assert_eq!(storage.static_voxels(kept).expect("static")[0], 0.05);
    assert_eq!(storage.static_block_count(kept).expect("static"), 1);
    let voxels = storage.voxels(kept).expect("active block");
    assert_eq!(voxels[16][1], 0.0, "dynamic weights decayed to zero");
    assert_eq!(voxels[16][0], 0.0);
}

#[test]
fn tsdf_golden_no_allocation() {
    let mut storage = storage_with(storage_config());
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    let depth = depth_image(0.6);
    let view = camera_view(&depth, INTRINSICS);
    let ranges = [0.8_f32; 16];
    let image = lidar_view(&ranges, 2, 8);

    integrator
        .integrate_camera(&mut storage, &view)
        .expect("frame integrates");
    integrator
        .integrate_lidar(&mut storage, &image)
        .expect("frame integrates");
    integrator
        .decay_frustum_aware(&mut storage, &[view], &[image], 1.0, 0.5)
        .expect("valid decay");

    let start = ALLOCATIONS.with(Cell::get);
    COUNTING.with(|counting| counting.set(true));
    for _ in 0..3 {
        integrator
            .integrate_camera(&mut storage, &view)
            .expect("frame integrates");
        integrator
            .integrate_lidar(&mut storage, &image)
            .expect("frame integrates");
        integrator
            .decay_frustum_aware(&mut storage, &[view], &[image], 1.0, 0.5)
            .expect("valid decay");
    }
    COUNTING.with(|counting| counting.set(false));
    let allocations = ALLOCATIONS.with(Cell::get) - start;
    assert_eq!(allocations, 0, "recurring frames must reuse the scratch");
}

#[test]
fn tsdf_golden_typed_errors() {
    let depth = depth_image(0.6);
    assert_eq!(
        CameraObservationView::new(&depth, IMAGE_SIZE, IMAGE_SIZE, INTRINSICS, [0.0; 7], 1.0)
            .expect_err("zero quaternion"),
        PerceptionError::InvalidPose
    );
    assert_eq!(
        CameraObservationView::new(
            &depth,
            IMAGE_SIZE,
            IMAGE_SIZE,
            [0.0, 0.0, 8.0, 0.0, 10.0, 8.0, 0.0, 0.0, 1.0],
            IDENTITY,
            1.0,
        )
        .expect_err("zero focal length"),
        PerceptionError::InvalidIntrinsics
    );
    assert_eq!(
        LidarRangeImage::new(&[], 0, 0, IDENTITY, [0.1, 2.0], [0.0, 0.0])
            .expect_err("empty range image"),
        PerceptionError::InvalidImageSize
    );
    assert_eq!(
        LidarRangeImage::new(&[0.0; 3], 2, 8, IDENTITY, [0.1, 2.0], [0.0, 0.0])
            .expect_err("length mismatch"),
        PerceptionError::InvalidShape
    );

    let storage = storage_with(storage_config());
    let mut other_config = storage_config();
    other_config.voxel_size = 0.05;
    let mut other = storage_with(other_config);
    let view = camera_view(&depth, INTRINSICS);
    let mut integrator = integrator_for(&storage, IntegratorConfig::new());
    assert_eq!(
        integrator
            .integrate_camera(&mut other, &view)
            .expect_err("geometry mismatch"),
        MapperError::InvalidConfig
    );

    // Depth 0.35 ray-marches through blocks z=0 and z=1, so a cap of one fails.
    let two_block_depth = depth_image(0.35);
    let two_block_view = camera_view(&two_block_depth, INTRINSICS);
    let mut capped_storage = storage_with(storage_config());
    let mut narrow = IntegratorConfig::new();
    narrow.max_visible_blocks = Some(1);
    let mut integrator = integrator_for(&capped_storage, narrow);
    assert_eq!(
        integrator
            .integrate_camera(&mut capped_storage, &two_block_view)
            .expect_err("two visible blocks exceed the cap of one"),
        MapperError::VisibleCapacity
    );

    assert_eq!(
        integrator
            .decay_uniform(&mut capped_storage, 1.5)
            .expect_err("a decay factor above one would grow weights"),
        MapperError::InvalidConfig
    );
    assert_eq!(
        integrator
            .decay_frustum_aware(&mut capped_storage, &[], &[], -0.1, 0.5)
            .expect_err("negative time decay"),
        MapperError::InvalidConfig
    );
}
