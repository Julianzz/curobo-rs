// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation stability at the public observation frame boundary.
//!
//! The counter is thread-local, so the test harness's own allocations never enter
//! the measured window.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    CameraObservation, CameraObservationView, DepthFilter, FilterDepthConfig, LidarObservation,
    LidarObservationView, RobotSegmenter,
};

const HEIGHT: usize = 48;
const WIDTH: usize = 64;
const PIXELS: usize = HEIGHT * WIDTH;
const INTRINSICS: [f32; 9] = [60.0, 0.0, 32.0, 0.0, 60.0, 24.0, 0.0, 0.0, 1.0];
const POSE: [f32; 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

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

#[test]
fn camera_and_lidar_frames_reuse_buffers_without_allocating() {
    let depth = vec![1.0_f32; PIXELS];
    let lidar_points = vec![0.5_f32; 3 * PIXELS];
    let spheres = [0.0_f32, 0.0, 0.0, 0.01];

    let mut filter = DepthFilter::new(HEIGHT, WIDTH, 1, FilterDepthConfig::default()).unwrap();
    let mut segmenter =
        RobotSegmenter::with_lidar_capacity(HEIGHT, WIDTH, INTRINSICS, 0.01, PIXELS).unwrap();
    let mut camera = CameraObservation::new(&depth, HEIGHT, WIDTH, INTRINSICS, POSE, 1.0).unwrap();
    let mut lidar = LidarObservation::new(&lidar_points, POSE).unwrap();
    let mut projected = vec![0.0_f32; 3 * PIXELS];

    filter.filter(&depth).unwrap();
    camera.project_depth_to_robot(&mut projected).unwrap();
    segmenter.segment_camera(&camera, &spheres).unwrap();
    segmenter.segment_lidar(&lidar, &spheres).unwrap();

    let allocations = measure_allocations(|| {
        for _ in 0..100 {
            let view =
                CameraObservationView::new(&depth, HEIGHT, WIDTH, INTRINSICS, POSE, 1.0).unwrap();
            view.project_depth_to_robot(&mut projected).unwrap();
            segmenter.segment_camera_view(&view, &spheres).unwrap();

            let lidar_view = LidarObservationView::new(&lidar_points, POSE).unwrap();
            segmenter.segment_lidar_view(&lidar_view, &spheres).unwrap();

            camera.update_depth(&depth).unwrap();
            camera.update_pose(POSE).unwrap();
            lidar.update_points(&lidar_points).unwrap();
            lidar.update_pose(POSE).unwrap();
            filter.filter(&depth).unwrap();
        }
    });

    assert_eq!(
        allocations, 0,
        "per-frame processing allocated {allocations} times over 100 frames"
    );
}
