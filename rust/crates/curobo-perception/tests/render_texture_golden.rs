// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for block-sparse TSDF rendering, its colormaps, and projective
//! texture projection.
//!
//! Oracle status: the Python renderer and texture projector (`renderer.py`,
//! `projector_texture.py`, `project_mesh_uvs_kernel`) need torch, warp, and a
//! CUDA host, so Python-oracle parity is G3-blocked and is never claimed here.
//! Every pinned number is hand-computed for the synthetic maps below (grid
//! `8^3`, voxel `0.1 m`, block `4`, `sdf = world_z`, so the surface is the plane
//! `z = 0` with normals along `+z`):
//!
//! - a camera at `[0, 0, 1]` rotated `180` degrees about `x` looks down `-z`, so
//!   the plane sits at camera-frame depth `1.0 m`; pixels whose ray leaves the
//!   `0.8 m` wide grid miss and keep a zero depth and mask;
//! - the adaptive texture tolerance is `max(2 * voxel_size, 0.01 * depth)`:
//!   `0.2 m` at this voxel size, so a visibility depth error of `0.15 m` is
//!   accepted and `0.25 m` is rejected;
//! - `intrinsics = [32, 0, 16, 0, 32, 16, 0, 0, 1]` over `32 x 32` pixels maps a
//!   plane point `(x, y)` at depth `1` to pixel
//!   `(floor(32 x + 16), floor(-32 y + 16))` — the `180` degree `x` rotation flips
//!   the camera's `y` axis — which is what the RGB image lookup must return;
//! - a texture view only covers a triangle when all three of its vertices pass
//!   the frame, range, and depth-agreement tests, so occluding one image column
//!   keeps whole triangles untextured.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    BlockSparseStorage, MeshExtractionConfig, MeshExtractionWorkspace, PerceptionError,
    RenderConfig, StorageConfig, TextureProjectionConfig, TextureProjector, TextureView,
    TsdfRenderer, VoxelGeometry, depth_to_colormap, extract_mesh, normals_to_colormap,
};

const HEIGHT: usize = 32;
const WIDTH: usize = 32;
const PIXELS: usize = HEIGHT * WIDTH;
const INTRINSICS: [f32; 9] = [32.0, 0.0, 16.0, 0.0, 32.0, 16.0, 0.0, 0.0, 1.0];
const LOOK_DOWN: [f32; 7] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];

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

fn measure_allocations(body: impl FnOnce()) -> usize {
    let _ = ALLOCATIONS.try_with(|count| count.set(0));
    let _ = COUNTING.try_with(|counting| counting.set(true));
    body();
    let _ = COUNTING.try_with(|counting| counting.set(false));
    ALLOCATIONS.try_with(|count| count.get()).unwrap_or(0)
}

fn storage_config() -> StorageConfig {
    let mut config = StorageConfig::new([8, 8, 8]);
    config.voxel_size = 0.1;
    config.block_size = 4;
    config.truncation_distance = 0.2;
    config.max_blocks = 8;
    config
}

fn plane_z() -> BlockSparseStorage {
    let mut storage = BlockSparseStorage::new(storage_config()).expect("valid storage config");
    let geometry = VoxelGeometry::from_config(storage.config());
    for key_x in -1..=0 {
        for key_y in -1..=0 {
            for key_z in -1..=0 {
                let key = [key_x, key_y, key_z];
                let pool = storage.allocate_block(key).expect("allocates block");
                let voxels = storage.voxels_mut(pool).expect("active block");
                for (local, voxel) in voxels.iter_mut().enumerate() {
                    let world = geometry.block_local_to_world(key, local);
                    *voxel = [world[2], 1.0];
                }
            }
        }
    }
    storage.refresh_weight_sums();
    storage
}

fn pixel_image() -> Vec<[u8; 3]> {
    let mut colors = vec![[0_u8; 3]; PIXELS];
    for py in 0..HEIGHT {
        for px in 0..WIDTH {
            let color = [px as u8, py as u8, 7];
            colors[py * WIDTH + px] = color;
        }
    }
    colors
}

fn pixel_of(point: [f32; 3]) -> (usize, usize) {
    let px = (32.0 * point[0] + 16.0).floor() as usize;
    let py = (-32.0 * point[1] + 16.0).floor() as usize;
    (px, py)
}

fn texture_config() -> TextureProjectionConfig {
    TextureProjectionConfig {
        voxel_size: 0.1,
        ..TextureProjectionConfig::new()
    }
}

#[test]
fn render_texture_golden_empty_map_renders_no_hits() {
    let storage = BlockSparseStorage::new(storage_config()).expect("valid storage config");
    let mut renderer = TsdfRenderer::new(RenderConfig::new()).expect("valid render config");
    let hits = renderer
        .render(&storage, INTRINSICS, LOOK_DOWN, (HEIGHT, WIDTH))
        .expect("renders empty map");
    assert_eq!(hits.hit_count(), 0);
    assert_eq!(hits.mask().len(), PIXELS);
    assert!(hits.mask().iter().all(|&flag| flag == 0));
    assert!(hits.depths().iter().all(|&depth| depth == 0.0));
    assert_eq!(renderer.pixel_capacity(), PIXELS);
}

#[test]
fn render_texture_golden_plane_render_pins_depth_normal_and_mask() {
    let storage = plane_z();
    let mut renderer = TsdfRenderer::new(RenderConfig::new()).expect("valid render config");
    let hits = renderer
        .render(&storage, INTRINSICS, LOOK_DOWN, (HEIGHT, WIDTH))
        .expect("renders plane");

    assert!(
        hits.hit_count() > 100,
        "only {} pixels hit",
        hits.hit_count()
    );
    assert!(
        hits.hit_count() < PIXELS as u32,
        "every pixel hit; the grid is finite"
    );

    let center = 16 * WIDTH + 16;
    assert_eq!(hits.mask()[center], 1, "the centre ray must hit the plane");
    assert!(
        (hits.depths()[center] - 1.0).abs() < 0.05,
        "centre depth {} is not 1 m",
        hits.depths()[center]
    );
    let normal = hits.normals()[center];
    assert!(
        normal[2].abs() > 0.99,
        "centre normal {normal:?} is not along z"
    );
    let position = hits.positions()[center];
    assert!(
        position[2].abs() < 0.05,
        "hit position {position:?} left the plane"
    );

    assert_eq!(hits.mask()[0], 0, "the corner ray leaves the grid");
    assert_eq!(hits.depths()[0], 0.0);
}

#[test]
fn render_texture_golden_renderer_rejects_bad_cameras() {
    let storage = plane_z();
    let mut renderer = TsdfRenderer::new(RenderConfig::new()).expect("valid render config");
    assert_eq!(
        renderer
            .render(&storage, INTRINSICS, LOOK_DOWN, (0, WIDTH))
            .expect_err("zero height"),
        PerceptionError::InvalidImageSize
    );
    let mut intrinsics = INTRINSICS;
    intrinsics[0] = 0.0;
    assert_eq!(
        renderer
            .render(&storage, intrinsics, LOOK_DOWN, (HEIGHT, WIDTH))
            .expect_err("zero focal length"),
        PerceptionError::InvalidIntrinsics
    );
    assert_eq!(
        renderer
            .render(&storage, INTRINSICS, [0.0; 7], (HEIGHT, WIDTH))
            .expect_err("zero quaternion"),
        PerceptionError::InvalidPose
    );
    assert_eq!(
        TsdfRenderer::new(RenderConfig {
            depth_minimum_distance: 2.0,
            depth_maximum_distance: 1.0,
            ..RenderConfig::new()
        })
        .expect_err("reversed depth range"),
        PerceptionError::InvalidDepthRange
    );
}

#[test]
fn render_texture_golden_repeated_renders_reuse_buffers() {
    let storage = plane_z();
    let mut renderer = TsdfRenderer::new(RenderConfig::new()).expect("valid render config");
    renderer.reserve(PIXELS);
    let first = renderer
        .render(&storage, INTRINSICS, LOOK_DOWN, (HEIGHT, WIDTH))
        .expect("renders plane");
    let expected = (first.hit_count(), first.depths().to_vec());
    let allocations = measure_allocations(|| {
        for _ in 0..4 {
            let hits = renderer
                .render(&storage, INTRINSICS, LOOK_DOWN, (HEIGHT, WIDTH))
                .expect("renders plane");
            assert_eq!(hits.hit_count(), expected.0);
        }
    });
    assert_eq!(
        allocations, 0,
        "repeated rendering allocated {allocations} times"
    );
    assert_eq!(renderer.pixel_capacity(), PIXELS);
}

#[test]
fn render_texture_golden_depth_colormap_ramps() {
    let depths = [0.1_f32, 5.0, 2.0, 2.0];
    let mask = [1_u8, 1, 1, 0];
    let mut out = vec![[9_u8; 3]; 4];
    depth_to_colormap(&depths, &mask, 0.1, 5.0, &mut out).expect("colormap");
    assert_ne!(out[0], out[1], "the ramp must differ between its limits");
    assert!(out[1][0] > out[0][0], "the far end of the ramp is warmer");
    assert_eq!(out[3], [0, 0, 0], "invalid pixels are blanked");

    assert_eq!(
        depth_to_colormap(&depths, &mask, 5.0, 0.1, &mut out).expect_err("reversed range"),
        PerceptionError::InvalidDepthRange
    );
    assert_eq!(
        depth_to_colormap(&depths, &mask[..3], 0.1, 5.0, &mut out).expect_err("short mask"),
        PerceptionError::InvalidShape
    );
}

#[test]
fn render_texture_golden_normal_colormap_maps_axes() {
    let normals = [
        [0.0_f32, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0; 3],
    ];
    let mask = [1_u8, 1, 1, 0];
    let mut out = vec![[0_u8; 3]; 4];
    normals_to_colormap(&normals, &mask, &mut out).expect("colormap");
    assert_eq!(out[0], [127, 127, 255]);
    assert_eq!(out[1], [127, 127, 0]);
    assert_eq!(out[2], [255, 127, 127]);
    assert_eq!(out[3], [128, 128, 128]);
    assert_eq!(
        normals_to_colormap(&normals, &mask[..2], &mut out).expect_err("short mask"),
        PerceptionError::InvalidShape
    );
}

fn visibility_depth(depth: f32) -> Vec<f32> {
    vec![depth; PIXELS]
}

#[test]
fn render_texture_golden_points_take_the_nearest_view() {
    let far = visibility_depth(1.5);
    let near = visibility_depth(1.0);
    let far_colors = vec![[9_u8; 3]; PIXELS];
    let near_colors = vec![[5_u8; 3]; PIXELS];
    let far_pose = [0.0, 0.0, 1.5, 0.0, 1.0, 0.0, 0.0];
    let near_pose = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let far_view =
        TextureView::new(&far_colors, &far, HEIGHT, WIDTH, INTRINSICS, far_pose).expect("far view");
    let near_view = TextureView::new(&near_colors, &near, HEIGHT, WIDTH, INTRINSICS, near_pose)
        .expect("near view");

    let mut projector = TextureProjector::new(texture_config()).expect("projector");
    let projected = projector
        .project_points(&[[0.0, 0.0, 0.0]], &[far_view, near_view])
        .expect("projects points");
    assert_eq!(projected.visible_count(), 1);
    assert_eq!(projected.colors()[0], [5, 5, 5], "the nearest view wins");

    let projected = projector
        .project_points(&[[0.0, 0.0, 0.0]], &[far_view])
        .expect("projects points");
    assert_eq!(projected.colors()[0], [9, 9, 9]);
}

#[test]
fn render_texture_golden_view_rejects_occluded_samples() {
    let image = pixel_image();
    let mut depth = visibility_depth(1.0);
    let pose = LOOK_DOWN;
    let mut projector = TextureProjector::new(texture_config()).expect("projector");

    let view = TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, pose).expect("view");
    let visible = projector
        .project_points(&[[0.0, 0.0, 0.0]], &[view])
        .expect("projects");
    assert_eq!(visible.valid()[0], 1);
    assert_eq!(visible.colors()[0], [16, 16, 7]);

    depth[16 * WIDTH + 16] = 1.15;
    let view = TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, pose).expect("view");
    let within = projector
        .project_points(&[[0.0, 0.0, 0.0]], &[view])
        .expect("projects");
    assert_eq!(
        within.valid()[0],
        1,
        "0.15 m is inside the adaptive tolerance"
    );

    depth[16 * WIDTH + 16] = 1.25;
    let view = TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, pose).expect("view");
    let occluded = projector
        .project_points(&[[0.0, 0.0, 0.0]], &[view])
        .expect("projects");
    assert_eq!(
        occluded.valid()[0],
        0,
        "0.25 m exceeds the adaptive tolerance"
    );

    let fixed = TextureProjectionConfig {
        depth_tolerance_m: Some(0.05),
        ..texture_config()
    };
    let mut fixed_projector = TextureProjector::new(fixed).expect("projector");
    depth[16 * WIDTH + 16] = 1.1;
    let view = TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, pose).expect("view");
    let rejected = fixed_projector
        .project_points(&[[0.0, 0.0, 0.0]], &[view])
        .expect("projects");
    assert_eq!(
        rejected.valid()[0],
        0,
        "0.1 m exceeds a fixed 0.05 m tolerance"
    );

    depth[16 * WIDTH + 16] = 1.0;
    let view = TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, pose).expect("view");
    let behind = projector
        .project_points(
            &[[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, -20.0]],
            &[view],
        )
        .expect("projects");
    assert_eq!(behind.valid(), &[0, 0, 0]);
}

#[test]
fn render_texture_golden_view_validates_its_inputs() {
    let image = vec![[0_u8; 3]; PIXELS];
    let depth = visibility_depth(1.0);
    assert_eq!(
        TextureView::new(&image, &depth, 0, WIDTH, INTRINSICS, LOOK_DOWN).expect_err("zero height"),
        PerceptionError::InvalidImageSize
    );
    assert_eq!(
        TextureView::new(&image[..2], &depth, HEIGHT, WIDTH, INTRINSICS, LOOK_DOWN)
            .expect_err("short image"),
        PerceptionError::InvalidShape
    );
    let mut intrinsics = INTRINSICS;
    intrinsics[4] = -1.0;
    assert_eq!(
        TextureView::new(&image, &depth, HEIGHT, WIDTH, intrinsics, LOOK_DOWN)
            .expect_err("negative focal length"),
        PerceptionError::InvalidIntrinsics
    );
    assert_eq!(
        TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, [0.0; 7])
            .expect_err("zero quaternion"),
        PerceptionError::InvalidPose
    );
    assert_eq!(
        TextureProjector::new(TextureProjectionConfig {
            depth_maximum_distance: 0.1,
            ..TextureProjectionConfig::new()
        })
        .expect_err("reversed range"),
        PerceptionError::InvalidDepthRange
    );
}

#[test]
fn render_texture_golden_mesh_vertices_sample_projection() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace).expect("mesh");
    assert_eq!(mesh.len(), 98);

    let image = pixel_image();
    let depth = visibility_depth(1.0);
    let view =
        TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, LOOK_DOWN).expect("view");
    let mut projector = TextureProjector::new(texture_config()).expect("projector");
    let projected = projector
        .project_mesh_vertices(&mesh, &[view])
        .expect("projects mesh");

    assert_eq!(projected.len(), mesh.vertices().len());
    assert_eq!(
        projected.visible_count(),
        mesh.vertices().len(),
        "every plane vertex is inside the camera frame"
    );
    for (vertex, color) in mesh.vertices().iter().zip(projected.colors()) {
        let (px, py) = pixel_of(*vertex);
        let expected = [px as u8, py as u8, 7];
        assert_eq!(
            *color, expected,
            "vertex {vertex:?} sampled the wrong pixel"
        );
    }
}

#[test]
fn render_texture_golden_occluded_columns_leave_triangles_untextured() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace).expect("mesh");

    let image = pixel_image();
    let mut depth = visibility_depth(1.0);
    for py in 0..HEIGHT {
        for px in 0..16 {
            depth[py * WIDTH + px] = 0.5;
        }
    }
    let view =
        TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, LOOK_DOWN).expect("view");
    let mut projector = TextureProjector::new(texture_config()).expect("projector");
    let projected = projector
        .project_mesh_vertices(&mesh, &[view])
        .expect("projects mesh");

    assert!(projected.visible_count() > 0);
    assert!(projected.visible_count() < mesh.vertices().len());
    for triangle in mesh.triangles() {
        let slots = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let pixels: Vec<(usize, usize)> = slots
            .iter()
            .map(|&slot| pixel_of(mesh.vertices()[slot]))
            .collect();
        let covered = pixels.iter().all(|&(px, _)| px >= 16);
        let valid = slots.iter().all(|&slot| projected.valid()[slot] == 1);
        assert_eq!(
            valid, covered,
            "triangle {slots:?} at pixels {pixels:?} disagreed with its coverage"
        );
        if covered {
            for (&slot, &(px, py)) in slots.iter().zip(&pixels) {
                let expected = [px as u8, py as u8, 7];
                assert_eq!(projected.colors()[slot], expected);
            }
        } else {
            for &slot in &slots {
                assert_eq!(
                    projected.colors()[slot],
                    [0, 0, 0],
                    "untextured vertices keep their mesh color"
                );
            }
        }
    }
}

#[test]
fn render_texture_golden_repeated_projection_reuses_buffers() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace).expect("mesh");
    let image = pixel_image();
    let depth = visibility_depth(1.0);
    let view =
        TextureView::new(&image, &depth, HEIGHT, WIDTH, INTRINSICS, LOOK_DOWN).expect("view");
    let mut projector = TextureProjector::new(texture_config()).expect("projector");
    let points = [[0.0_f32, 0.0, 0.0], [0.1, 0.1, 0.0]];
    projector
        .project_mesh_vertices(&mesh, &[view])
        .expect("projects mesh");
    projector
        .project_points(&points, &[view])
        .expect("projects points");

    let allocations = measure_allocations(|| {
        for _ in 0..4 {
            let projected = projector
                .project_mesh_vertices(&mesh, &[view])
                .expect("projects mesh");
            assert_eq!(projected.len(), mesh.vertices().len());
            let points_projected = projector.project_points(&points, &[view]).expect("points");
            assert_eq!(points_projected.visible_count(), 2);
        }
    });
    assert_eq!(
        allocations, 0,
        "repeated projection allocated {allocations} times"
    );
}

#[test]
fn render_texture_golden_projection_tolerance_policy() {
    assert!((texture_config().tolerance(1.0) - 0.2).abs() < 1.0e-6);
    assert!((TextureProjectionConfig::new().tolerance(1.0) - 0.01).abs() < 1.0e-6);
    let mut custom = TextureProjectionConfig::new();
    custom.voxel_size = 0.5;
    assert!((custom.tolerance(1.0) - 1.0).abs() < 1.0e-6);
    custom.voxel_size = 0.001;
    assert!((custom.tolerance(2.0) - 0.02).abs() < 1.0e-6);
    custom.depth_tolerance_m = Some(0.03);
    assert!((custom.tolerance(2.0) - 0.03).abs() < 1.0e-6);
}
