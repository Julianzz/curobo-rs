// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for marching-cubes mesh extraction and triangle compaction.
//!
//! Oracle status: the Python mapper suite (`mesh_extractor.py`,
//! `wp_mc_common.py`, `builder_mesh.py`, `wp_mc_filter.py`) needs torch, warp,
//! and a CUDA host, so Python-oracle parity is G3-blocked and is never claimed
//! here. Every pinned number is hand-computed for the synthetic maps below (grid
//! `8^3`, voxel `0.1 m`, block `4`, grid center at the origin, so block key
//! `[0, 0, 0]` holds grid voxels `4..=7` and voxel `g` sits at
//! `(g + 0.5 - 4) * 0.1 m`):
//!
//! - `sdf = world_z` crosses zero between grid `gz = 3` (`-0.05`) and `gz = 4`
//!   (`+0.05`), so only the `64` cubes with local `cz = 3` in the four blocks at
//!   key `z = -1` contain the crossing. The grid's `+x` and `+y` faces have no
//!   next voxel, and a cube whose far corner leaves the grid is unobserved, so
//!   the four blocks contribute `16 + 12 + 12 + 9 = 49` surface cubes, each with
//!   corner mask `0b1111` and two lookup-table triangles: `98` triangles and
//!   `294` vertices;
//! - `sdf = world_x` crosses between `gx = 3` and `gx = 4`, so its surface cubes
//!   sample their far corners out of the neighbouring block;
//! - `sdf = world_z ** 2 - 0.01` crosses at `z = -0.1` and `z = +0.1` between
//!   centres `0.05 m` apart, where linear interpolation lands on `0.0875 m`; the
//!   trilinear sample there is already zero, so Newton refinement is a fixed
//!   point, for `98 + 98` triangles;
//! - a crossing corner further than the truncation distance from the surface is
//!   rejected only by `surface_only`, and a corner whose weight is below the
//!   minimum is treated as unobserved.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    BlockSparseStorage, MapperError, MeshExtractionConfig, MeshExtractionWorkspace,
    PerceptionError, StorageConfig, VoxelGeometry, extract_mesh, extract_mesh_block,
    filter_triangles,
};

const TOLERANCE: f32 = 1.0e-5;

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

fn geometry() -> VoxelGeometry {
    VoxelGeometry::from_config(&storage_config())
}

fn storage_with(config: StorageConfig) -> BlockSparseStorage {
    BlockSparseStorage::new(config).expect("valid storage config")
}

fn fill_field(storage: &mut BlockSparseStorage, weight: f32, sdf: impl Fn([f32; 3]) -> f32) {
    let geometry = VoxelGeometry::from_config(storage.config());
    for key_x in -1..=0 {
        for key_y in -1..=0 {
            for key_z in -1..=0 {
                let key = [key_x, key_y, key_z];
                let pool = storage.allocate_block(key).expect("allocates block");
                let voxels = storage.voxels_mut(pool).expect("active block");
                for (local, voxel) in voxels.iter_mut().enumerate() {
                    let value = sdf(geometry.block_local_to_world(key, local));
                    *voxel = [value * weight, weight];
                }
            }
        }
    }
    storage.refresh_weight_sums();
}

fn plane_z() -> BlockSparseStorage {
    let mut storage = storage_with(storage_config());
    fill_field(&mut storage, 1.0, |world| world[2]);
    storage
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < TOLERANCE,
        "{what}: expected {expected}, got {actual}"
    );
}

#[test]
fn mesh_golden_plane_pins_triangle_count_vertices_and_orientation() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts plane");

    let stats = mesh.stats();
    assert_eq!(stats.blocks_scanned, 8);
    assert_eq!(stats.blocks_skipped, 0);
    assert_eq!(stats.surface_cubes, 49);
    assert_eq!(mesh.len(), 98);
    assert_eq!(mesh.vertices().len(), 294);
    assert_eq!(mesh.colors().len(), 294);
    assert!(mesh.indices_in_range());
    assert!(mesh.colors().iter().all(|color| *color == [0, 0, 0]));

    let geometry = geometry();
    let min_center = geometry.voxel_center([0, 0, 3])[0];
    for vertex in mesh.vertices() {
        assert_close(vertex[2], 0.0, "plane height");
        let x_steps = (vertex[0] - min_center) / 0.1;
        let y_steps = (vertex[1] - min_center) / 0.1;
        assert!(
            (x_steps - x_steps.round()).abs() < 1.0e-3 && (0.0..=7.0).contains(&x_steps.round()),
            "vertex x {} is not a grid centre",
            vertex[0]
        );
        assert!(
            (y_steps - y_steps.round()).abs() < 1.0e-3 && (0.0..=7.0).contains(&y_steps.round()),
            "vertex y {} is not a grid centre",
            vertex[1]
        );
    }

    for normal in mesh.normals() {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert_close(length, 1.0, "normal length");
        assert!(normal[2].abs() > 0.99, "normal {normal:?} is not along z");
    }

    // Corner mask 0b1111 emits edges (9, 10, 8); their geometric normal points at
    // increasing SDF, i.e. away from the negative interior.
    for (index, triangle) in mesh.triangles().iter().enumerate() {
        assert_eq!(
            *triangle,
            [3 * index as u32, 3 * index as u32 + 1, 3 * index as u32 + 2]
        );
        let p0 = mesh.vertices()[triangle[0] as usize];
        let p1 = mesh.vertices()[triangle[1] as usize];
        let p2 = mesh.vertices()[triangle[2] as usize];
        let edge1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let edge2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            edge1[1] * edge2[2] - edge1[2] * edge2[1],
            edge1[2] * edge2[0] - edge1[0] * edge2[2],
            edge1[0] * edge2[1] - edge1[1] * edge2[0],
        ];
        assert!(cross[2] > 0.0, "triangle {index} is not oriented along +z");
    }
}

#[test]
fn mesh_golden_plane_across_a_block_boundary_samples_neighbour_block() {
    let mut storage = storage_with(storage_config());
    fill_field(&mut storage, 1.0, |world| world[0]);
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts boundary plane");

    assert_eq!(mesh.stats().surface_cubes, 49);
    assert_eq!(mesh.len(), 98);
    for vertex in mesh.vertices() {
        assert_close(vertex[0], 0.0, "boundary plane position");
    }
}

#[test]
fn mesh_golden_extraction_is_deterministic_and_reuses_buffers() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let first = {
        let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
            .expect("extracts plane");
        (
            mesh.vertices().to_vec(),
            mesh.normals().to_vec(),
            mesh.stats(),
        )
    };
    let capacity = workspace.triangle_capacity();
    let allocations = measure_allocations(|| {
        for _ in 0..4 {
            let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
                .expect("extracts plane");
            assert_eq!(mesh.len(), 98);
        }
    });
    let mesh = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts plane");
    assert_eq!(mesh.vertices(), first.0.as_slice());
    assert_eq!(mesh.normals(), first.1.as_slice());
    assert_eq!(mesh.stats(), first.2);
    assert_eq!(capacity, workspace.triangle_capacity());
    assert_eq!(
        allocations, 0,
        "repeated extraction allocated {allocations} times"
    );
}

#[test]
fn mesh_golden_empty_and_unobserved_maps_extract_nothing() {
    let mut workspace = MeshExtractionWorkspace::new();
    let empty = storage_with(storage_config());
    let mesh = extract_mesh(&empty, &MeshExtractionConfig::new(), &mut workspace)
        .expect("empty map extracts");
    assert!(mesh.is_empty());
    assert!(mesh.vertices().is_empty());
    assert_eq!(mesh.stats().blocks_scanned, 0);

    let mut unobserved = storage_with(storage_config());
    unobserved
        .allocate_block([0, 0, 0])
        .expect("allocates block");
    let mesh = extract_mesh(&unobserved, &MeshExtractionConfig::new(), &mut workspace)
        .expect("unobserved block extracts");
    assert!(mesh.is_empty());
    assert_eq!(mesh.stats().blocks_scanned, 1);
    assert_eq!(mesh.stats().surface_cubes, 0);
}

#[test]
fn mesh_golden_released_block_slots_are_counted_not_dropped() {
    let mut released = storage_with(storage_config());
    let kept = released.allocate_block([0, 0, 0]).expect("allocates block");
    let dropped = released.allocate_block([0, 0, 1]).expect("allocates block");
    released.release_block(dropped).expect("releases block");
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh = extract_mesh(&released, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts with a hole");
    assert!(mesh.is_empty());
    assert_eq!(mesh.stats().blocks_scanned, 1);
    assert_eq!(mesh.stats().blocks_skipped, 1);
    assert_eq!(released.num_allocated(), 2);
    assert!(released.block_coords(kept).is_ok());
}

#[test]
fn mesh_golden_corrupt_block_index_is_rejected() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let error = extract_mesh_block(&storage, 8, &MeshExtractionConfig::new(), &mut workspace)
        .expect_err("pool index 8 is past the high-water mark");
    assert_eq!(error, MapperError::InvalidIndex);
    assert_eq!(storage.block_coords(8), Err(MapperError::UnknownBlock));

    let mut recycled = storage_with(storage_config());
    let first = recycled.allocate_block([0, 0, 0]).expect("allocates block");
    let second = recycled.allocate_block([0, 0, 1]).expect("allocates block");
    recycled.release_block(second).expect("releases block");
    let error = extract_mesh_block(
        &recycled,
        second,
        &MeshExtractionConfig::new(),
        &mut workspace,
    )
    .expect_err("released pool index is stale");
    assert_eq!(error, MapperError::InvalidIndex);
    assert_eq!(
        recycled.block_coords(second),
        Err(MapperError::UnknownBlock)
    );
    assert_eq!(recycled.voxels(second), Err(MapperError::UnknownBlock));
    assert!(recycled.block_coords(first).is_ok());

    let mesh = extract_mesh(&recycled, &MeshExtractionConfig::new(), &mut workspace)
        .expect("a whole-map scan skips the released slot instead of failing");
    assert!(mesh.is_empty());
    assert_eq!(mesh.stats().blocks_skipped, 1);
}

#[test]
fn mesh_golden_weight_gate_excludes_unobserved_corners() {
    let mut storage = plane_z();
    let geometry = geometry();
    for pool in 0..storage.num_allocated() {
        let Ok(key) = storage.block_coords(pool) else {
            continue;
        };
        let voxels = storage.voxels_mut(pool).expect("active block");
        for (local, voxel) in voxels.iter_mut().enumerate() {
            let world = geometry.block_local_to_world(key, local);
            let clears_upper_corner = key[0] == -1 && (world[2] - 0.05).abs() < 1.0e-6;
            if clears_upper_corner {
                *voxel = [0.0, 0.05];
            }
        }
    }
    storage.refresh_weight_sums();
    let mut workspace = MeshExtractionWorkspace::new();
    let mesh =
        extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace).expect("extracts");

    assert_eq!(mesh.stats().surface_cubes, 21);
    assert_eq!(mesh.len(), 42);
    for vertex in mesh.vertices() {
        assert_close(vertex[2], 0.0, "plane height");
        assert!(
            vertex[0] > 0.0,
            "zeroed block column still produced x={}",
            vertex[0]
        );
    }
}

#[test]
fn mesh_golden_surface_only_rejects_distant_cubes() {
    let mut config = storage_config();
    config.truncation_distance = 0.04;
    let mut storage = storage_with(config);
    fill_field(&mut storage, 1.0, |world| world[2]);
    let mut workspace = MeshExtractionWorkspace::new();

    let full = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts plane");
    assert_eq!(full.len(), 98);

    let mut banded = MeshExtractionConfig::new();
    banded.surface_only = true;
    let mesh = extract_mesh(&storage, &banded, &mut workspace).expect("extracts band");
    assert!(
        mesh.is_empty(),
        "surface band 0.04 must reject |sdf| = 0.05 corners"
    );
    assert_eq!(mesh.stats().surface_cubes, 0);
    assert_eq!(mesh.stats().blocks_scanned, 8);
}

#[test]
fn mesh_golden_refinement_is_a_fixed_point() {
    let mut storage = storage_with(storage_config());
    fill_field(&mut storage, 1.0, |world| world[2] * world[2] - 0.01);
    let mut workspace = MeshExtractionWorkspace::new();

    let linear = extract_mesh(&storage, &MeshExtractionConfig::new(), &mut workspace)
        .expect("extracts quadratic surface");
    assert_eq!(linear.len(), 196);
    for vertex in linear.vertices() {
        assert!(
            (vertex[2].abs() - 0.0875).abs() < 1.0e-4,
            "linear crossing at {} is not the 0.0875 m midpoint",
            vertex[2]
        );
    }
    let linear_vertices = linear.vertices().to_vec();
    let linear_normals = linear.normals().to_vec();

    let mut refined_config = MeshExtractionConfig::new();
    refined_config.refine_iterations = 4;
    let refined =
        extract_mesh(&storage, &refined_config, &mut workspace).expect("extracts refined surface");
    assert_eq!(refined.len(), 196);
    for (refined_vertex, linear_vertex) in refined.vertices().iter().zip(&linear_vertices) {
        for axis in 0..3 {
            assert_close(
                refined_vertex[axis],
                linear_vertex[axis],
                "refinement displacement",
            );
        }
    }
    for (refined_normal, linear_normal) in refined.normals().iter().zip(&linear_normals) {
        for axis in 0..3 {
            assert_close(refined_normal[axis], linear_normal[axis], "refined normal");
        }
    }
    for vertex in refined.vertices() {
        assert!((vertex[2].abs() - 0.0875).abs() < 1.0e-4);
    }
}

#[test]
fn mesh_golden_config_outside_the_contract_is_rejected() {
    let storage = plane_z();
    let mut workspace = MeshExtractionWorkspace::new();
    let mut config = MeshExtractionConfig::new();
    config.minimum_tsdf_weight = 0.0;
    assert_eq!(
        extract_mesh(&storage, &config, &mut workspace).expect_err("zero weight"),
        MapperError::InvalidConfig
    );
    let mut config = MeshExtractionConfig::new();
    config.level = f32::NAN;
    assert_eq!(
        extract_mesh(&storage, &config, &mut workspace).expect_err("nan level"),
        MapperError::InvalidConfig
    );
    let mut config = MeshExtractionConfig::new();
    config.refine_iterations = curobo_perception::MAX_MESH_REFINE_ITERATIONS + 1;
    assert_eq!(
        extract_mesh(&storage, &config, &mut workspace).expect_err("refine budget"),
        MapperError::InvalidConfig
    );
}

#[test]
fn mesh_golden_triangle_filter_drops_degenerate_triangles() {
    let vertices = [
        [0.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let triangles = [[0_u32, 1, 2], [0, 0, 1], [0, 1, 3], [1, 2, 2]];
    let mut out = Vec::new();
    let kept = filter_triangles(&vertices, &triangles, 0.1, false, &mut out).expect("filters");
    assert_eq!(kept, 1);
    assert_eq!(out, vec![[0, 1, 2]]);

    let kept = filter_triangles(&vertices, &triangles, 0.1, true, &mut out).expect("filters");
    assert_eq!(kept, 1);
    assert_eq!(out, vec![[0, 2, 1]]);

    let tiny = [[0.0_f32, 0.0, 0.0], [1.0e-8, 0.0, 0.0], [0.0, 1.0e-8, 0.0]];
    let kept = filter_triangles(&tiny, &[[0_u32, 1, 2]], 0.1, false, &mut out).expect("filters");
    assert_eq!(kept, 0);
    assert!(out.is_empty());

    let capacity = out.capacity();
    let kept = filter_triangles(&vertices, &triangles, 0.1, false, &mut out).expect("filters");
    assert_eq!(kept, 1);
    assert!(out.capacity() >= capacity);
}

#[test]
fn mesh_golden_triangle_filter_rejects_bad_inputs() {
    let vertices = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut out = vec![[7_u32, 8, 9]];
    assert_eq!(
        filter_triangles(&vertices, &[[0_u32, 1, 3]], 0.1, false, &mut out)
            .expect_err("index 3 is out of range"),
        PerceptionError::InvalidShape
    );
    assert_eq!(out, vec![[7, 8, 9]]);
    assert_eq!(
        filter_triangles(&vertices, &[[0_u32, 1, 2]], 0.0, false, &mut out)
            .expect_err("zero voxel size"),
        PerceptionError::InvalidConfig
    );
    assert!(filter_triangles(&vertices, &[], 0.1, false, &mut out).expect("empty") == 0);
}
