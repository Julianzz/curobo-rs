// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavioural tests for [`ClusterSphereFitter`] and [`cluster_fit_mesh`].
//!
//! Every test states why the behaviour matters: a sphere that does not enclose
//! its cells under-reports the collision model's reach, a fabricated group
//! wastes a sphere slot that the planner budgets, and a pitch that coarsens with
//! more spheres would make a higher sphere count worse, not better.

use curobo_collision::{
    ClusterFitError, ClusterFitResult, ClusterMeshFitConfig, ClusterSphereFitConfig,
    ClusterSphereFitter, TriangleMesh, cluster_fit_mesh,
};
use curobo_types::Vec3;

/// Half the box extent of the mesh fixture, in meters.
const BOX_HALF: f32 = 0.1;

/// Build a watertight box of side `2 * BOX_HALF` with outward winding.
fn box_mesh() -> TriangleMesh {
    let corner =
        |x: f32, y: f32, z: f32| Vec3::from_array([x, y, z]).expect("a box corner is finite");
    let vertices = vec![
        corner(-BOX_HALF, -BOX_HALF, -BOX_HALF),
        corner(BOX_HALF, -BOX_HALF, -BOX_HALF),
        corner(BOX_HALF, BOX_HALF, -BOX_HALF),
        corner(-BOX_HALF, BOX_HALF, -BOX_HALF),
        corner(-BOX_HALF, -BOX_HALF, BOX_HALF),
        corner(BOX_HALF, -BOX_HALF, BOX_HALF),
        corner(BOX_HALF, BOX_HALF, BOX_HALF),
        corner(-BOX_HALF, BOX_HALF, BOX_HALF),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    TriangleMesh::from_triangles(vertices, triangles).expect("the box fixture is a valid mesh")
}

/// All eight corners of a cell cube, rebuilt independently of the fitter.
fn cell_corners(cell: [f32; 3], rotation: &[[f32; 3]; 3], half: f32) -> [[f32; 3]; 8] {
    let axes = [
        [rotation[0][0], rotation[1][0], rotation[2][0]],
        [rotation[0][1], rotation[1][1], rotation[2][1]],
        [rotation[0][2], rotation[1][2], rotation[2][2]],
    ];
    let mut corners = [[0.0f32; 3]; 8];
    for (bits, corner) in corners.iter_mut().enumerate() {
        *corner = cell;
        for (axis, column) in axes.iter().enumerate() {
            let sign = if bits & (1 << axis) == 0 { -1.0 } else { 1.0 };
            for (value, &component) in corner.iter_mut().zip(column.iter()) {
                *value += sign * half * component;
            }
        }
    }
    corners
}

fn distance(first: [f32; 3], second: [f32; 3]) -> f32 {
    let delta = [
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    ];
    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
}

/// Assert that every cell's assigned sphere contains all eight of its corners.
///
/// This is the contract callers plan against: a corner outside the reported
/// radius is geometry the planner believes is collision-free.
fn assert_cells_contained(
    result: &ClusterFitResult,
    cells: &[[f32; 3]],
    rotation: &[[f32; 3]; 3],
    half: f32,
) {
    for (cell, &group) in cells.iter().zip(result.cell_groups.iter()) {
        assert_cell_contained_in_slot(result, *cell, group, rotation, half);
    }
}

fn assert_cell_contained_in_slot(
    result: &ClusterFitResult,
    cell: [f32; 3],
    group: usize,
    rotation: &[[f32; 3]; 3],
    half: f32,
) {
    let sphere = result.spheres[group];
    assert!(
        sphere[3] >= 0.0,
        "cell {cell:?} was assigned to disabled slot {group}"
    );
    let center = [sphere[0], sphere[1], sphere[2]];
    for corner in cell_corners(cell, rotation, half) {
        assert!(
            distance(center, corner) <= sphere[3],
            "corner {corner:?} of cell {cell:?} lies outside sphere {sphere:?}"
        );
    }
}

/// Assert that every cell is assigned exactly once, so no cell is dropped and
/// none is counted twice.
fn assert_partition(result: &ClusterFitResult, cell_count: usize) {
    assert_eq!(result.cell_groups.len(), cell_count);
    let mut counts = vec![0usize; result.spheres.len()];
    for &group in &result.cell_groups {
        counts[group] += 1;
    }
    assert_eq!(counts, result.group_cell_counts);
    assert_eq!(result.group_cell_counts.iter().sum::<usize>(), cell_count);
    let active = result
        .group_cell_counts
        .iter()
        .filter(|count| **count > 0)
        .count();
    assert_eq!(active, result.active_count);
}

fn grid_cells(rows: usize, columns: usize, layers: usize, spacing: f32) -> Vec<[f32; 3]> {
    let mut cells = Vec::with_capacity(rows * columns * layers);
    for row in 0..rows {
        for column in 0..columns {
            for layer in 0..layers {
                cells.push([
                    row as f32 * spacing,
                    column as f32 * spacing,
                    layer as f32 * spacing,
                ]);
            }
        }
    }
    cells
}

#[test]
fn axis_aligned_cells_are_enclosed_by_their_group_sphere() {
    let cells = grid_cells(4, 3, 2, 0.05);
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 5, 10).expect("a valid configuration"),
    )
    .expect("workspace for a small capacity");
    let result = fitter
        .fit(&cells, 0.05, None, None, 0.01)
        .expect("a valid axis-aligned fit");

    assert_eq!(result.spheres.len(), 5);
    assert!(result.active_count >= 1 && result.active_count <= 5);
    assert_partition(&result, cells.len());
    assert_cells_contained(&result, &cells, &IDENTITY, 0.025);
}

/// Rotation whose columns are the cell cube axes, 45 degrees about `z`.
const ROTATED: [[f32; 3]; 3] = [
    [0.707_106_77, -0.707_106_77, 0.0],
    [0.707_106_77, 0.707_106_77, 0.0],
    [0.0, 0.0, 1.0],
];

const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn rotated_cells_are_enclosed_with_the_projected_cube_radius() {
    // A rotated cube reaches farther from its center than an axis-aligned one
    // of the same size, so an axis-aligned radius formula would under-enclose
    // every cell the moment the caller rotates the voxel frame.
    let cells = grid_cells(3, 3, 2, 0.04);
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 3, 6).expect("a valid configuration"),
    )
    .expect("workspace for a small capacity");
    let result = fitter
        .fit(&cells, 0.04, None, Some(ROTATED), 0.0)
        .expect("a valid rotated fit");
    assert_partition(&result, cells.len());
    assert_cells_contained(&result, &cells, &ROTATED, 0.02);
}

#[test]
fn duplicate_cells_disable_a_slot_instead_of_fabricating_a_sphere() {
    // Duplicate occupancy is common when two voxel sources are merged. A
    // duplicate must not create a zero-radius or concentric second sphere,
    // because the planner budgets one sphere slot per real cluster.
    let cells = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.1, 0.1, 0.0],
    ];
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 4, 8).expect("a valid configuration"),
    )
    .expect("workspace for a small capacity");
    let result = fitter
        .fit(&cells, 0.05, None, None, 0.0)
        .expect("a valid fit with duplicates");

    assert_eq!(result.spheres.len(), 4);
    assert_eq!(result.active_count, 3);
    let disabled = result
        .spheres
        .iter()
        .filter(|sphere| sphere[3] < 0.0)
        .count();
    assert_eq!(disabled, 1);
    assert_eq!(result.group_cell_counts.iter().sum::<usize>(), cells.len());

    // Every unique cell stays inside the sphere its own assignment names.
    for (index, cell) in cells.iter().enumerate() {
        assert_cell_contained_in_slot(&result, *cell, result.cell_groups[index], &IDENTITY, 0.025);
    }
}

#[test]
fn every_cell_is_covered_once_and_only_once() {
    let cells = grid_cells(5, 5, 1, 0.03);
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 6, 8).expect("a valid configuration"),
    )
    .expect("workspace for a small capacity");
    let result = fitter
        .fit(&cells, 0.03, Some(6), None, 0.0)
        .expect("a valid fit");
    assert_partition(&result, cells.len());
}

#[test]
fn identical_input_produces_identical_output() {
    let cells = grid_cells(3, 3, 3, 0.07);
    let config = ClusterSphereFitConfig::new(cells.len(), 4, 5).expect("a valid configuration");
    let mut first = ClusterSphereFitter::new(config).expect("workspace");
    let mut second = ClusterSphereFitter::new(config).expect("workspace");
    let first_result = first
        .fit(&cells, 0.07, None, None, 0.001)
        .expect("a valid fit");
    let second_result = second
        .fit(&cells, 0.07, None, None, 0.001)
        .expect("a valid fit");
    assert_eq!(first_result, second_result);
}

#[test]
fn reuse_does_not_grow_workspace_or_change_results() {
    // Reuse is the documented deployment pattern; a second call that reallocates
    // or drifts would show up as latency growth in a controller.
    let cells = grid_cells(4, 4, 4, 0.02);
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 8, 8).expect("a valid configuration"),
    )
    .expect("workspace");
    let capacity = fitter.workspace_capacity();
    let first = fitter
        .fit(&cells, 0.02, None, None, 0.0)
        .expect("a valid first fit");
    assert_eq!(fitter.workspace_capacity(), capacity);
    let second = fitter
        .fit(&cells, 0.02, None, None, 0.0)
        .expect("a valid second fit");
    assert_eq!(first, second);
    assert_eq!(fitter.workspace_capacity(), capacity);

    // A smaller call must not shrink the preallocated workspace either, so the
    // next full-size call still fits without reallocating.
    fitter
        .fit(&cells[..4], 0.02, Some(2), None, 0.0)
        .expect("a valid small fit");
    assert_eq!(fitter.workspace_capacity(), capacity);
}

#[test]
fn invalid_configuration_capacities_are_typed_errors() {
    assert!(matches!(
        ClusterSphereFitConfig::new(0, 4, 8),
        Err(ClusterFitError::Capacity {
            field: "max_points",
            value: 0,
            ..
        })
    ));
    assert!(matches!(
        ClusterSphereFitConfig::new(4, 0, 8),
        Err(ClusterFitError::Capacity {
            field: "max_spheres",
            value: 0,
            ..
        })
    ));
    // Above the int32 bound the Python contract rejects the capacity before any
    // workspace is allocated; the Rust constructor must do the same rather than
    // attempt a huge allocation.
    assert!(matches!(
        ClusterSphereFitConfig::new(usize::MAX, 4, 8),
        Err(ClusterFitError::Capacity { value, .. }) if value == usize::MAX
    ));
    assert!(matches!(
        ClusterSphereFitConfig::new(4, i32::MAX as usize + 1, 8),
        Err(ClusterFitError::Capacity { value, .. }) if value == i32::MAX as usize + 1
    ));
    assert!(ClusterSphereFitConfig::new(4, 4, 0).is_ok());
}

#[test]
fn invalid_fit_arguments_are_typed_errors() {
    let cells = [[0.0f32, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let mut fitter = ClusterSphereFitter::new(
        ClusterSphereFitConfig::new(cells.len(), 2, 4).expect("a valid configuration"),
    )
    .expect("workspace");

    let too_many = [[0.0f32; 3]; 4];
    assert!(matches!(
        fitter.fit(&too_many, 0.1, None, None, 0.0),
        Err(ClusterFitError::PointCapacity {
            count: 4,
            capacity: 3
        })
    ));
    assert!(matches!(
        fitter.fit(&cells, 0.1, Some(0), None, 0.0),
        Err(ClusterFitError::SphereCount { value: 0, .. })
    ));
    assert!(matches!(
        fitter.fit(&cells, 0.1, Some(3), None, 0.0),
        Err(ClusterFitError::SphereCount { value: 3, .. })
    ));

    let mut non_finite = cells;
    non_finite[1][0] = f32::NAN;
    assert!(matches!(
        fitter.fit(&non_finite, 0.1, None, None, 0.0),
        Err(ClusterFitError::NonFiniteCell { index: 1, value }) if value.is_nan()
    ));

    // A coordinate whose squared length overflows float32 cannot produce a
    // representable radius, so it is rejected rather than producing infinity.
    let mut overflow = cells;
    overflow[2][1] = f32::MAX;
    assert!(matches!(
        fitter.fit(&overflow, 0.1, None, None, 0.0),
        Err(ClusterFitError::NonFiniteCell { index: 2, .. })
    ));

    for voxel_size in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            fitter.fit(&cells, voxel_size, None, None, 0.0),
            Err(ClusterFitError::VoxelSize { value })
                if value == voxel_size || (value.is_nan() && voxel_size.is_nan())
        ));
    }
    for padding in [-0.001, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            fitter.fit(&cells, 0.1, None, None, padding),
            Err(ClusterFitError::Padding { value })
                if value == padding || (value.is_nan() && padding.is_nan())
        ));
    }
    let scaled = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
    assert!(matches!(
        fitter.fit(&cells, 0.1, None, Some(scaled), 0.0),
        Err(ClusterFitError::Rotation {
            row: 2,
            column: 2,
            ..
        })
    ));
    let nan_rotation = [[0.0f32; 3]; 3];
    assert!(matches!(
        fitter.fit(&cells, 0.1, None, Some(nan_rotation), 0.0),
        Err(ClusterFitError::Rotation { .. })
    ));
    let mut non_finite_rotation = IDENTITY;
    non_finite_rotation[0][1] = f32::NAN;
    assert!(matches!(
        fitter.fit(&cells, 0.1, None, Some(non_finite_rotation), 0.0),
        Err(ClusterFitError::NonFinite {
            field: "voxel_rotation",
            ..
        })
    ));
}

#[test]
fn mesh_cells_fill_the_enclosed_volume_without_interior_gaps() {
    // A box that fills its own bounding box must produce a completely occupied
    // grid: a flood-fill bug would leave an interior hole that the sphere fit
    // silently ignores, under-covering the object's volume.
    let mesh = box_mesh();
    assert!(mesh.is_watertight(), "the box fixture must be closed");
    let result = cluster_fit_mesh(
        &mesh,
        ClusterMeshFitConfig::new(8).expect("a valid mesh configuration"),
    )
    .expect("a valid box fit");

    assert!(result.voxel_size > 0.0);
    let cells: usize = result.grid.iter().product();
    assert_eq!(
        result.cells.len(),
        cells,
        "every cell of the box is occupied"
    );
    assert!(cells >= 4096, "the automatic pitch targets 4096 cells");
    assert!(
        *result.grid.iter().max().expect("three axes") <= 128,
        "the longest axis stays at approximately 128 cells, found {:?}",
        result.grid
    );
    for cell in &result.cells {
        for value in cell {
            assert!(
                value.abs() <= BOX_HALF + result.voxel_size,
                "cell {cell:?} escaped the box bounds"
            );
        }
    }
    assert_eq!(result.fit.spheres.len(), 8);
    assert!(
        result
            .fit
            .cells_are_contained(&result.cells, result.voxel_size, None)
    );
    // The audit helper must agree with an independent corner reconstruction.
    assert_cells_contained(
        &result.fit,
        &result.cells,
        &IDENTITY,
        result.voxel_size * 0.5,
    );
}

#[test]
fn more_spheres_never_coarsen_the_mesh_pitch() {
    // A higher sphere count must buy finer cells, never fewer: the pitch rule
    // raises the target cell count with the sphere count.
    let mesh = box_mesh();
    let coarse = cluster_fit_mesh(
        &mesh,
        ClusterMeshFitConfig {
            num_spheres: 8,
            iterations: 0,
            voxel_size: None,
        },
    )
    .expect("a valid box fit");
    let fine = cluster_fit_mesh(
        &mesh,
        ClusterMeshFitConfig {
            num_spheres: 1000,
            iterations: 0,
            voxel_size: None,
        },
    )
    .expect("a valid box fit");
    assert!(
        fine.voxel_size <= coarse.voxel_size,
        "pitch {} for 1000 spheres is coarser than {} for 8",
        fine.voxel_size,
        coarse.voxel_size
    );
    assert!(
        fine.cells.len() >= coarse.cells.len(),
        "1000 spheres must not voxelize fewer cells"
    );
    assert!(*fine.grid.iter().max().expect("three axes") <= 128);
}

#[test]
fn explicit_mesh_pitch_and_bad_mesh_inputs_are_validated() {
    let mesh = box_mesh();
    let mut config = ClusterMeshFitConfig::new(4).expect("a valid mesh configuration");
    config.voxel_size = Some(0.01);
    let fine = cluster_fit_mesh(&mesh, config).expect("a valid explicit pitch");
    assert!(fine.voxel_size > 0.0);

    config.voxel_size = Some(0.0);
    assert!(matches!(
        cluster_fit_mesh(&mesh, config),
        Err(ClusterFitError::MeshPitch { value: 0.0 })
    ));
    config.voxel_size = Some(f32::NAN);
    assert!(matches!(
        cluster_fit_mesh(&mesh, config),
        Err(ClusterFitError::MeshPitch { value }) if value.is_nan()
    ));
    assert!(matches!(
        ClusterMeshFitConfig::new(0),
        Err(ClusterFitError::SphereCount { value: 0, .. })
    ));
}

#[test]
fn degenerate_mesh_bounds_are_typed_errors() {
    // A flat sheet has no volume to size a grid from; returning an error keeps
    // the automatic pitch policy from dividing by zero.
    let vertices = vec![
        Vec3::from_array([0.0, 0.0, 0.0]).expect("finite"),
        Vec3::from_array([1.0, 0.0, 0.0]).expect("finite"),
        Vec3::from_array([0.0, 1.0, 0.0]).expect("finite"),
    ];
    let mesh = TriangleMesh::from_triangles(vertices, vec![[0, 1, 2]]).expect("a valid triangle");
    assert!(matches!(
        cluster_fit_mesh(
            &mesh,
            ClusterMeshFitConfig::new(4).expect("a valid mesh configuration")
        ),
        Err(ClusterFitError::MeshVolume { volume: 0.0 })
    ));
}

#[test]
fn oversized_mesh_grid_is_rejected_before_any_allocation() {
    // A pitch that implies billions of cells must be refused by the declared
    // grid limit, not attempted: the check runs on the computed cell count, so
    // an oversized request never reaches the workspace allocations.
    let mesh = box_mesh();
    let mut config = ClusterMeshFitConfig::new(4).expect("a valid mesh configuration");
    config.voxel_size = Some(1.0e-4);
    match cluster_fit_mesh(&mesh, config) {
        Err(ClusterFitError::MeshGridTooLarge { cells }) => {
            assert!(
                cells > 50_000_000,
                "the rejected grid exceeds MAX_GRID_POINTS, found {cells}"
            );
        }
        other => panic!("expected a grid-too-large error, found {other:?}"),
    }
}
