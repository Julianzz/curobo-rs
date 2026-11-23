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

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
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
