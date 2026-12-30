// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public voxel access, name lookup, and obstacle-pose validation.
//!
//! Every test states the contract it protects: unit conversion for a grid's
//! world bounds, the flat ESDF index the sampler and the in-place writer share,
//! all-or-nothing rejection of a cell write, per-environment isolation, name
//! resolution inside one category, and the `1e-6` obstacle-pose quaternion
//! threshold.

use curobo_collision::{
    Cuboid, MeshObstacle, MultiEnvScene, ObstacleHandle, ObstacleType, Scene, SceneCapacity,
    SceneError, TriangleMesh, VoxelGrid,
};
use curobo_types::{Quat, Se3, Vec3};

const VOLUME_DIMENSIONS: [usize; 3] = [4, 5, 6];
const VOLUME_VOXEL_SIZE: f32 = 0.05;

fn capacity(voxel_grids: usize, voxels_per_grid: usize) -> SceneCapacity {
    SceneCapacity {
        voxel_grid: voxel_grids,
        voxels_per_grid,
        ..SceneCapacity::default()
    }
}

fn filled_grid(name: &str, dimensions: [usize; 3], voxel_size: f32, value: f32) -> VoxelGrid {
    let count = dimensions.iter().product::<usize>();
    VoxelGrid::with_voxel_size(
        name,
        Se3::IDENTITY,
        dimensions,
        voxel_size,
        vec![value; count],
    )
    .expect("a grid with positive dimensions and a positive voxel size")
}

/// World center of one cell, using the sampler's own convention: voxel `i` of
/// `n` along an axis is centered at `(i - n / 2 + 0.5) * voxel_size` in the
/// grid frame, which for an identity pose is also the world point.
fn cell_center(coordinate: [u32; 3], dimensions: [usize; 3], voxel_size: f32) -> Vec3 {
    let mut center = [0.0f32; 3];
    for ((value, count), index) in center.iter_mut().zip(dimensions).zip(coordinate) {
        *value = (index as f32 - count as f32 * 0.5 + 0.5) * voxel_size;
    }
    Vec3::from_array(center).expect("a cell center is finite")
}

/// Sampled ESDF bits at every cell center, the grid's observable state.
fn all_samples(
    scene: &Scene,
    handle: ObstacleHandle,
    dimensions: [usize; 3],
    voxel_size: f32,
) -> Vec<u32> {
    let mut samples = Vec::with_capacity(dimensions.iter().product());
    for x in 0..dimensions[0] as u32 {
        for y in 0..dimensions[1] as u32 {
            for z in 0..dimensions[2] as u32 {
                let point = cell_center([x, y, z], dimensions, voxel_size);
                samples.push(
                    scene
                        .signed_distance(handle, point)
                        .expect("a live grid handle answers")
                        .to_bits(),
                );
            }
        }
    }
    samples
}

fn unit_triangle() -> TriangleMesh {
    TriangleMesh::from_triangles(
        vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0).expect("finite"),
            Vec3::new(0.0, 1.0, 0.0).expect("finite"),
        ],
        vec![[0, 1, 2]],
    )
    .expect("a single triangle is a mesh")
}

#[test]
fn bounds_report_meters_not_voxel_counts() {
    let grid = filled_grid("obstacle_volume", VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE, 1.0);
    let bounds = grid.bounds();

    assert_eq!(bounds.name, "obstacle_volume", "bounds keep the grid name");
    assert_eq!(
        bounds.pose,
        Se3::IDENTITY,
        "the box frame is the grid center, as in the Python get_voxel_grid"
    );

    // 4 * 0.05 = 0.20 m, 5 * 0.05 = 0.25 m, 6 * 0.05 = 0.30 m.
    let expected_meters = [0.20f32, 0.25, 0.30];
    let half_extents = [0.10f32, 0.125, 0.15];
    for (axis, (&reported, expected)) in bounds.dimensions.iter().zip(expected_meters).enumerate() {
        assert!(
            (reported - expected).abs() <= 1e-6,
            "axis {axis} reported {reported} m, not the {expected} m the voxel counts span; \
             reporting voxel counts (4, 5, 6) would be the upstream #812 defect"
        );
    }

    // Every cell center must sit inside the oriented box, one half voxel clear
    // of each face: the conversion is right, not merely the right magnitude.
    for x in 0..VOLUME_DIMENSIONS[0] as u32 {
        for y in 0..VOLUME_DIMENSIONS[1] as u32 {
            for z in 0..VOLUME_DIMENSIONS[2] as u32 {
                let center = cell_center([x, y, z], VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
                let center = bounds.pose.transform_point(center).to_array();
                for (axis, (&coordinate, half_extent)) in
                    center.iter().zip(half_extents).enumerate()
                {
                    assert!(
                        coordinate.abs() <= half_extent - 0.5 * VOLUME_VOXEL_SIZE + 1e-6,
                        "cell [{x}, {y}, {z}] at {coordinate} on axis {axis} is outside the \
                         {} m half extent",
                        half_extents[axis]
                    );
                }
            }
        }
    }

    let mut scene = Scene::new(capacity(1, 256));
    let handle = scene
        .add_voxel_grid(grid)
        .expect("the grid fits the capacity");
    let scene_bounds = scene
        .voxel_bounds(handle)
        .expect("the handle is a live voxel grid");
    assert_eq!(scene_bounds.name, bounds.name);
    assert_eq!(scene_bounds.pose, bounds.pose);
    assert_eq!(scene_bounds.dimensions, bounds.dimensions);

    let cuboid = scene
        .add_cuboid(Cuboid::new("box", Se3::IDENTITY, [0.1, 0.1, 0.1]).expect("a valid cuboid"))
        .expect("the cuboid fits the capacity");
    assert!(
        matches!(
            scene.voxel_bounds(cuboid),
            Err(SceneError::UnknownObstacle { .. })
        ),
        "a cuboid handle is not a voxel grid handle"
    );
}

#[test]
fn cell_write_is_observable_through_the_sampler() {
    let mut scene = Scene::new(capacity(1, 256));
    let handle = scene
        .add_voxel_grid(filled_grid(
            "grid",
            VOLUME_DIMENSIONS,
            VOLUME_VOXEL_SIZE,
            2.0,
        ))
        .expect("the grid fits the capacity");

    let target = [1u32, 2, 3];
    let neighbour = [1u32, 2, 4];
    let target_center = cell_center(target, VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    let neighbour_center = cell_center(neighbour, VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    assert_eq!(scene.signed_distance(handle, target_center).unwrap(), 2.0);
    assert_eq!(
        scene.signed_distance(handle, neighbour_center).unwrap(),
        2.0
    );

    let written = scene
        .update_voxel_cells(handle, &[target], &[0.25])
        .expect("one in-range cell with one finite value");
    assert_eq!(written, 1, "the return value counts written cells");

    // The value is visible at that cell's center, so the writer and the
    // trilinear sampler address the same flat index `x * ny * nz + y * nz + z`.
    // The tolerance covers the sampler's float rounding of the corner weights.
    let written_value = scene.signed_distance(handle, target_center).unwrap();
    assert!(
        (written_value - 0.25).abs() <= 1e-5,
        "the written cell reads {written_value}, not 0.25"
    );
    assert!(
        (scene.signed_distance(handle, neighbour_center).unwrap() - 2.0).abs() <= 1e-5,
        "a neighbouring cell must keep its own value"
    );

    let more = scene
        .update_voxel_cells(handle, &[[0, 0, 0], [3, 4, 5]], &[1.5, 0.5])
        .expect("two in-range cells");
    assert_eq!(more, 2);
    let first = cell_center([0, 0, 0], VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    let last = cell_center([3, 4, 5], VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    assert!((scene.signed_distance(handle, first).unwrap() - 1.5).abs() <= 1e-5);
    assert!((scene.signed_distance(handle, last).unwrap() - 0.5).abs() <= 1e-5);
}

#[test]
fn rejected_cell_writes_leave_the_grid_intact() {
    let mut scene = Scene::new(capacity(1, 256));
    let handle = scene
        .add_voxel_grid(filled_grid(
            "grid",
            VOLUME_DIMENSIONS,
            VOLUME_VOXEL_SIZE,
            1.5,
        ))
        .expect("the grid fits the capacity");
    let before = all_samples(&scene, handle, VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    let unchanged = |scene: &Scene| {
        assert_eq!(
            all_samples(scene, handle, VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE),
            before,
            "a rejected write must not change a single sampled ESDF value"
        );
    };

    assert_eq!(
        scene.update_voxel_cells(handle, &[], &[]).unwrap(),
        0,
        "an empty write is allowed and writes nothing"
    );
    unchanged(&scene);

    match scene.update_voxel_cells(handle, &[[1, 2, 3], [1, 2, 3]], &[0.1, 0.2]) {
        Err(SceneError::DuplicateVoxelCoordinate {
            obstacle,
            coordinate,
        }) => {
            assert_eq!(obstacle, "grid");
            assert_eq!(coordinate, [1, 2, 3]);
        }
        other => panic!("expected a duplicate-coordinate error, found {other:?}"),
    }
    unchanged(&scene);

    // One out-of-range coordinate per axis, each naming its axis and dimension.
    for (coordinate, axis, voxels) in [
        ([4u32, 0, 0], "x", VOLUME_DIMENSIONS[0]),
        ([0, 5, 0], "y", VOLUME_DIMENSIONS[1]),
        ([0, 0, 6], "z", VOLUME_DIMENSIONS[2]),
    ] {
        match scene.update_voxel_cells(handle, &[coordinate], &[0.5]) {
            Err(SceneError::VoxelCoordinate {
                obstacle,
                coordinate: reported,
                axis: reported_axis,
                voxels: reported_voxels,
            }) => {
                assert_eq!(obstacle, "grid");
                assert_eq!(reported, coordinate);
                assert_eq!(reported_axis, axis);
                assert_eq!(reported_voxels, voxels);
            }
            other => panic!("expected an out-of-range coordinate error, found {other:?}"),
        }
        unchanged(&scene);
    }

    match scene.update_voxel_cells(handle, &[[0, 0, 0], [1, 1, 1]], &[0.5]) {
        Err(SceneError::VoxelShape {
            field,
            expected: 2,
            found: 1,
        }) => assert_eq!(field, "cell value count"),
        other => panic!("expected a length-mismatch error, found {other:?}"),
    }
    unchanged(&scene);

    match scene.update_voxel_cells(handle, &[[0, 0, 0]], &[f32::NAN]) {
        Err(SceneError::NonFinite { field, value }) => {
            assert_eq!(field, "voxel esdf value");
            assert!(value.is_nan());
        }
        other => panic!("expected a non-finite value error, found {other:?}"),
    }
    unchanged(&scene);
}

#[test]
fn cell_writes_stay_inside_one_environment() {
    let mut scenes =
        MultiEnvScene::new(capacity(2, 256), 2).expect("two environments are allocated");
    let first = scenes
        .add_voxel_grid(
            0,
            filled_grid("grid", VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE, 1.0),
        )
        .expect("env 0 accepts the grid");
    let second = scenes
        .add_voxel_grid(
            1,
            filled_grid("grid", VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE, 1.0),
        )
        .expect("env 1 accepts the grid");

    let cell = [2u32, 3, 4];
    let center = cell_center(cell, VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE);
    assert_eq!(scenes.signed_distance(0, first, center).unwrap(), 1.0);
    assert_eq!(scenes.signed_distance(1, second, center).unwrap(), 1.0);

    assert_eq!(
        scenes
            .update_voxel_cells(1, second, &[cell], &[0.125])
            .expect("env 1 accepts the write"),
        1
    );

    let second_value = scenes.signed_distance(1, second, center).unwrap();
    assert!(
        (second_value - 0.125).abs() <= 1e-5,
        "env 1 reads {second_value} after its own write"
    );
    assert_eq!(
        scenes.signed_distance(0, first, center).unwrap(),
        1.0,
        "env 0 keeps its value when env 1 is written"
    );

    assert!(matches!(
        scenes.update_voxel_cells(2, first, &[], &[]),
        Err(SceneError::EnvIndex { env: 2, .. })
    ));
}

#[test]
fn names_resolve_to_handles_within_their_category() {
    let mut scene = Scene::new(capacity(1, 256));
    let cuboid = scene
        .add_cuboid(Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid"))
        .expect("the cuboid fits the capacity");
    // The same name in another category is allowed: names are unique per
    // category, not globally, exactly like Python's per-type `names` lists.
    let grid = scene
        .add_voxel_grid(filled_grid(
            "table",
            VOLUME_DIMENSIONS,
            VOLUME_VOXEL_SIZE,
            1.0,
        ))
        .expect("the grid fits the capacity");

    assert_eq!(
        scene.find_by_name(ObstacleType::Cuboid, "table"),
        Some(cuboid)
    );
    assert_eq!(
        scene.find_by_name(ObstacleType::VoxelGrid, "table"),
        Some(grid)
    );
    assert_eq!(scene.find_by_name(ObstacleType::Cuboid, "missing"), None);
    assert_eq!(
        scene.find_by_name(ObstacleType::Mesh, "table"),
        None,
        "a name only resolves inside the category that holds it"
    );

    // Python checks capacity before the duplicate name (`data_cuboid.add`), so a
    // full category reports Capacity even when the name repeats as well.
    let mut full = Scene::new(SceneCapacity {
        cuboid: 1,
        ..SceneCapacity::default()
    });
    full.add_cuboid(Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid"))
        .expect("the first cuboid fills the category");
    assert!(
        matches!(
            full.add_cuboid(
                Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid")
            ),
            Err(SceneError::Capacity {
                kind: ObstacleType::Cuboid,
                ..
            })
        ),
        "capacity is checked before the duplicate name"
    );

    // With a free slot, a same-category duplicate is the error, and a disabled
    // obstacle keeps its name reserved because Python's name lists ignore the
    // enable mask.
    let mut roomy = Scene::new(SceneCapacity {
        cuboid: 2,
        ..SceneCapacity::default()
    });
    let reserved = roomy
        .add_cuboid(Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid"))
        .expect("the first cuboid fits");
    assert!(
        matches!(
            roomy.add_cuboid(
                Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid")
            ),
            Err(SceneError::DuplicateName {
                kind: ObstacleType::Cuboid,
                ..
            })
        ),
        "a same-category duplicate name is rejected"
    );
    roomy
        .set_obstacle_enabled(reserved, false)
        .expect("the cuboid is live");
    assert!(
        matches!(
            roomy.add_cuboid(
                Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid")
            ),
            Err(SceneError::DuplicateName { .. })
        ),
        "a disabled obstacle keeps its name reserved"
    );

    // A replacement carries its own name, so a rename cannot introduce the
    // duplicate that adds reject; keeping the current name stays allowed.
    let other = roomy
        .add_cuboid(Cuboid::new("other", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid"))
        .expect("the second cuboid fills the category");
    assert!(
        matches!(
            roomy.update_cuboid(
                other,
                Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 0.1]).expect("a valid cuboid")
            ),
            Err(SceneError::DuplicateName {
                kind: ObstacleType::Cuboid,
                ..
            })
        ),
        "renaming a live obstacle to another live name is rejected"
    );
    roomy
        .update_cuboid(
            other,
            Cuboid::new("other", Se3::IDENTITY, [2.0, 1.0, 0.1]).expect("a valid cuboid"),
        )
        .expect("keeping the same name on a replacement is allowed");

    // Python's `names` lists are independent of the enable mask, so a disabled
    // obstacle still resolves by name even though the collision queries skip it.
    scene
        .set_obstacle_enabled(cuboid, false)
        .expect("the cuboid is live");
    assert_eq!(
        scene.find_by_name(ObstacleType::Cuboid, "table"),
        Some(cuboid),
        "a disabled obstacle's name still resolves"
    );
    scene
        .set_obstacle_enabled(cuboid, true)
        .expect("the cuboid is live");

    scene.remove(cuboid).expect("the cuboid is live");
    assert_eq!(
        scene.find_by_name(ObstacleType::Cuboid, "table"),
        None,
        "a removed obstacle's name stops resolving"
    );
    assert_eq!(
        scene.find_by_name(ObstacleType::VoxelGrid, "table"),
        Some(grid),
        "removing the cuboid leaves the grid's own name intact"
    );

    let mut scenes =
        MultiEnvScene::new(capacity(1, 256), 2).expect("two environments are allocated");
    let in_env_one = scenes
        .add_voxel_grid(
            1,
            filled_grid("only_env_one", VOLUME_DIMENSIONS, VOLUME_VOXEL_SIZE, 1.0),
        )
        .expect("env 1 accepts the grid");
    assert_eq!(
        scenes
            .find_by_name(1, ObstacleType::VoxelGrid, "only_env_one")
            .expect("env 1 is in range"),
        Some(in_env_one)
    );
    assert_eq!(
        scenes
            .find_by_name(0, ObstacleType::VoxelGrid, "only_env_one")
            .expect("env 0 is in range"),
        None,
        "a name registered in env 1 does not resolve in env 0"
    );
    assert!(matches!(
        scenes.find_by_name(9, ObstacleType::VoxelGrid, "only_env_one"),
        Err(SceneError::EnvIndex { env: 9, .. })
    ));
}

#[test]
fn pose_quaternion_threshold_is_the_upstream_boundary() {
    // 1e-5 is well above upstream's 1e-6 boundary: accepted by the check and by
    // every mutation path that takes an existing pose.
    let accepted_pose = [0.1f32, 0.2, 0.3, 1.0e-5, 0.0, 0.0, 0.0];
    Scene::validate_obstacle_pose("accepted", accepted_pose)
        .expect("a quaternion norm of 1e-5 is above the 1e-6 threshold");

    let frame = Se3::from_position_quaternion(
        Vec3::from_array([0.1, 0.2, 0.3]).expect("finite"),
        Quat::from_array([1.0e-5, 0.0, 0.0, 0.0]).expect("finite"),
    )
    .expect("a finite quaternion above 1e-7 builds a frame");

    let mut scene = Scene::new(capacity(1, 64));
    scene
        .add_cuboid(Cuboid::new("cuboid", frame, [0.1, 0.1, 0.1]).expect("a valid cuboid"))
        .expect("the cuboid is accepted");
    scene
        .add_mesh(MeshObstacle::new("mesh", frame, unit_triangle()))
        .expect("the mesh is accepted");
    let grid = scene
        .add_voxel_grid(
            VoxelGrid::with_voxel_size("voxel", frame, [2, 2, 2], 0.05, vec![1.0; 8])
                .expect("a valid small grid"),
        )
        .expect("the grid is accepted");
    scene
        .update_pose(grid, frame)
        .expect("an accepted pose may also move an obstacle");

    // 1e-8 is below the boundary and must be rejected as a degenerate pose.
    match Scene::validate_obstacle_pose("degenerate", [0.0, 0.0, 0.0, 1.0e-8, 0.0, 0.0, 0.0]) {
        Err(SceneError::DegeneratePose { obstacle, norm }) => {
            assert_eq!(obstacle, "degenerate", "the error names its obstacle");
            assert!(
                norm > 0.0 && norm <= 1.0e-6,
                "the reported norm {norm} must be at or below the 1e-6 threshold"
            );
        }
        other => panic!("expected a degenerate-pose error, found {other:?}"),
    }

    // The band between curobo-core's 1e-7 rotation floor and upstream's 1e-6
    // pose floor: Se3 renormalizes 5e-7 into a usable frame, so only the explicit
    // pose check can reject it. That band is why the check exists.
    let band_quaternion = Quat::from_array([5.0e-7, 0.0, 0.0, 0.0]).expect("finite");
    assert!(
        Se3::from_position_quaternion(Vec3::ZERO, band_quaternion).is_ok(),
        "Se3 accepts and renormalizes a 5e-7 quaternion"
    );
    assert!(matches!(
        Scene::validate_obstacle_pose("band", [0.0, 0.0, 0.0, 5.0e-7, 0.0, 0.0, 0.0]),
        Err(SceneError::DegeneratePose { ref obstacle, .. }) if obstacle == "band"
    ));

    // A non-finite value is a typed error rather than a degenerate pose.
    assert!(matches!(
        Scene::validate_obstacle_pose("nan", [f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        Err(SceneError::NonFinite { .. })
    ));
}
