// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the collision scene with the committed golden fixtures.
//!
//! Cuboid, capsule, cylinder, and sphere distances come from the analytical
//! `primitive_sdf` safetensors fixture, which cuRobo's exporter evaluates in
//! float64 from the same closed-form SDFs. Voxel-grid distances come from
//! `tests/expected/voxel_sdf.json`, an independent NumPy evaluation of the
//! `sample_voxel_sdf_with_grad` convention, because the fixture has no grid
//! case. `tests/expected/scene_defaults.json` dumps the capacity defaults the
//! scene must match.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use curobo_collision::{
    Capsule, Cuboid, Cylinder, MultiEnvScene, ObstacleHandle, ObstacleType, Scene, SceneCapacity,
    SceneError, Sphere, VoxelGrid,
};
use curobo_types::{Quat, Se3, Vec3};
use serde_json::Value;

const ATOL: f32 = 1e-5;
const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn primitive_fixture_path() -> PathBuf {
    root().join("rust/fixtures/golden/analytical/primitive_sdf.safetensors")
}

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

struct Fixture {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    fn load() -> Self {
        let bytes = std::fs::read(primitive_fixture_path())
            .expect("the committed primitive_sdf fixture is readable");
        let parsed = safetensors::tensor::SafeTensors::deserialize(&bytes)
            .expect("the fixture is a valid safetensors file");
        let mut tensors = BTreeMap::new();
        for (name, view) in parsed.tensors() {
            assert_eq!(
                view.dtype(),
                safetensors::Dtype::F32,
                "fixture tensor `{name}` is float32"
            );
            let data = view
                .data()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect::<Vec<f32>>();
            tensors.insert(name, (view.shape().to_vec(), data));
        }
        Self { tensors }
    }

    fn shape(&self, name: &str) -> &[usize] {
        &self.tensors.get(name).expect("fixture tensor exists").0
    }

    fn values(&self, name: &str) -> &[f32] {
        &self.tensors.get(name).expect("fixture tensor exists").1
    }

    fn row(&self, name: &str, row: usize) -> &[f32] {
        let shape = self.shape(name);
        assert_eq!(shape.len(), 2, "`{name}` is a matrix");
        let width = shape[1];
        &self.values(name)[row * width..(row + 1) * width]
    }
}

fn vec3(values: &[f32]) -> Vec3 {
    Vec3::from_array([values[0], values[1], values[2]]).expect("fixture point is finite")
}

fn pose(values: &[f32]) -> Se3 {
    let quaternion = Quat::from_array([values[3], values[4], values[5], values[6]])
        .expect("fixture quaternion is finite")
        .normalize()
        .expect("fixture quaternion is non-zero");
    Se3::from_position_quaternion(vec3(values), quaternion).expect("fixture pose is a rotation")
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= ATOL,
        "{what}: actual {actual}, expected {expected}, error {error} above {ATOL}"
    );
}

/// Reads a JSON number (integer or decimal) as a float32 without a float64 round trip.
fn number(value: &Value, what: &str) -> f32 {
    assert!(value.is_number(), "{what} is a JSON number, found {value}");
    value
        .to_string()
        .parse::<f32>()
        .unwrap_or_else(|error| panic!("{what} {value} parses as float32: {error}"))
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("expected JSON array")
        .iter()
        .map(|entry| number(entry, "expected JSON number"))
        .collect()
}

struct Handles {
    cuboids: Vec<ObstacleHandle>,
    capsules: Vec<ObstacleHandle>,
    cylinders: Vec<ObstacleHandle>,
    spheres: Vec<ObstacleHandle>,
    scene: Scene,
}

fn primitive_scene(fixture: &Fixture) -> Handles {
    let capacity = SceneCapacity {
        cuboid: 4,
        capsule: 4,
        cylinder: 4,
        sphere: 4,
        ..SceneCapacity::default()
    };
    let mut scene = Scene::new(capacity);
    let mut cuboids = Vec::new();
    for index in 0..4 {
        let dims = fixture.row("cuboid_dims", index);
        let cuboid = Cuboid::new(
            format!("cuboid_{index}"),
            pose(fixture.row("cuboid_poses", index)),
            [dims[0], dims[1], dims[2]],
        )
        .expect("fixture cuboid is valid");
        cuboids.push(
            scene
                .add_cuboid(cuboid)
                .expect("cuboid slots are allocated"),
        );
    }
    let mut capsules = Vec::new();
    for index in 0..4 {
        let base = fixture.row("capsule_base", index);
        let tip = fixture.row("capsule_tip", index);
        let capsule = Capsule::new(
            format!("capsule_{index}"),
            pose(fixture.row("capsule_poses", index)),
            [base[0], base[1], base[2]],
            [tip[0], tip[1], tip[2]],
            fixture.values("capsule_radii")[index],
        )
        .expect("fixture capsule is valid");
        capsules.push(
            scene
                .add_capsule(capsule)
                .expect("capsule slots are allocated"),
        );
    }
    let mut cylinders = Vec::new();
    for index in 0..4 {
        let cylinder = Cylinder::new(
            format!("cylinder_{index}"),
            pose(fixture.row("cylinder_poses", index)),
            fixture.values("cylinder_radii")[index],
            fixture.values("cylinder_heights")[index],
        )
        .expect("fixture cylinder is valid");
        cylinders.push(
            scene
                .add_cylinder(cylinder)
                .expect("cylinder slots are allocated"),
        );
    }
    let mut spheres = Vec::new();
    for index in 0..4 {
        let center = fixture.row("sphere_centers", index);
        let sphere = Sphere::new(
            format!("sphere_{index}"),
            Se3::from_position_quaternion(vec3(center), Quat::IDENTITY)
                .expect("fixture sphere center builds a translation"),
            fixture.values("sphere_radii")[index],
        )
        .expect("fixture sphere is valid");
        spheres.push(
            scene
                .add_sphere(sphere)
                .expect("sphere slots are allocated"),
        );
    }
    Handles {
        cuboids,
        capsules,
        cylinders,
        spheres,
        scene,
    }
}

#[test]
fn scene_golden_primitive_distances_match_the_fixture() {
    let fixture = Fixture::load();
    assert_eq!(fixture.shape("cuboid_sdf"), &[32]);
    assert_eq!(fixture.shape("capsule_sdf"), &[24]);
    assert_eq!(fixture.shape("cylinder_sdf"), &[24]);
    assert_eq!(fixture.shape("sphere_sdf"), &[6]);
    let handles = primitive_scene(&fixture);

    for index in 0..32 {
        let actual = handles
            .scene
            .signed_distance(
                handles.cuboids[index % 4],
                vec3(fixture.row("cuboid_points", index)),
            )
            .expect("live cuboid handle");
        assert_close(
            actual,
            fixture.values("cuboid_sdf")[index],
            &format!("cuboid point {index}"),
        );
    }
    for index in 0..24 {
        let actual = handles
            .scene
            .signed_distance(
                handles.cylinders[index % 4],
                vec3(fixture.row("cylinder_points", index)),
            )
            .expect("live cylinder handle");
        assert_close(
            actual,
            fixture.values("cylinder_sdf")[index],
            &format!("cylinder point {index}"),
        );
    }
    for index in 0..6 {
        let actual = handles
            .scene
            .signed_distance(
                handles.spheres[index % 4],
                vec3(fixture.row("sphere_points", index)),
            )
            .expect("live sphere handle");
        assert_close(
            actual,
            fixture.values("sphere_sdf")[index],
            &format!("sphere point {index}"),
        );
    }
    for index in 0..24 {
        let point = vec3(fixture.row("capsule_points", index));
        let actual = handles
            .scene
            .signed_distance(handles.capsules[index % 4], point)
            .expect("live capsule handle");
        assert_close(
            actual,
            fixture.values("capsule_sdf")[index],
            &format!("capsule point {index}"),
        );
        let clearance = handles
            .scene
            .clearance(
                handles.capsules[index % 4],
                point,
                fixture.values("query_radius")[index],
            )
            .expect("live capsule handle");
        assert_close(
            clearance,
            fixture.values("capsule_query_clearance")[index],
            &format!("capsule clearance {index}"),
        );
    }
}

#[test]
fn scene_golden_scene_query_aggregates_live_obstacles() {
    let fixture = Fixture::load();
    let handles = primitive_scene(&fixture);
    let probe = Vec3::new(0.35, -0.15, 0.22).expect("probe is finite");
    let best = handles
        .cuboids
        .iter()
        .chain(handles.capsules.iter())
        .chain(handles.cylinders.iter())
        .chain(handles.spheres.iter())
        .map(|&handle| {
            (
                handle,
                handles
                    .scene
                    .signed_distance(handle, probe)
                    .expect("live handle"),
            )
        })
        .fold(
            None::<(ObstacleHandle, f32)>,
            |best, candidate| match best {
                Some((_, distance)) if distance <= candidate.1 => best,
                _ => Some(candidate),
            },
        )
        .expect("the fixture scene holds obstacles");
    let (nearest, distance) = handles.scene.nearest(probe).expect("non-empty scene");
    assert_eq!(nearest, best.0, "nearest obstacle");
    assert_close(distance, best.1, "nearest distance");
    assert_close(handles.scene.min_distance(probe), best.1, "min distance");
    assert_close(
        handles.scene.min_distance(probe),
        distance,
        "min distance agrees with nearest",
    );
    assert_eq!(
        handles.scene.count(ObstacleType::VoxelGrid),
        0,
        "the primitive fixture has no voxel grids"
    );
}

#[test]
fn scene_golden_voxel_distances_match_the_numpy_dump() {
    let text = std::fs::read_to_string(expected_dir().join("voxel_sdf.json"))
        .expect("the committed voxel dump is readable");
    let dump: Value = serde_json::from_str(&text).expect("the voxel dump is json");
    let cases = dump["cases"].as_array().expect("the dump lists cases");
    assert!(!cases.is_empty(), "the dump is not empty");
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let dimensions = case["dimensions"]
            .as_array()
            .expect("case dimensions")
            .iter()
            .map(|entry| entry.as_u64().expect("dimension is an integer") as usize)
            .collect::<Vec<usize>>();
        let voxel_size = number(&case["voxel_size"], "voxel size");
        let esdf = floats(&case["esdf"]);
        let max_distance = number(&case["max_distance"], "max distance");
        let capacity = SceneCapacity {
            voxel_grid: 1,
            voxels_per_grid: esdf.len(),
            ..SceneCapacity::default()
        };
        let mut scene = Scene::new(capacity);
        let grid = VoxelGrid::with_voxel_size(
            name,
            pose(&floats(&case["pose"])),
            [dimensions[0], dimensions[1], dimensions[2]],
            voxel_size,
            esdf,
        )
        .expect("dump grid is valid");
        assert_close(grid.max_distance, max_distance, "grid max distance");
        let handle = scene
            .add_voxel_grid(grid)
            .expect("grid slots are allocated");
        let queries = case["queries"].as_array().expect("case queries");
        let expected = case["expected"].as_array().expect("case expectations");
        assert_eq!(queries.len(), expected.len(), "query/expectation count");
        for (index, (query, expected)) in queries.iter().zip(expected.iter()).enumerate() {
            let actual = scene
                .signed_distance(handle, vec3(&floats(query)))
                .expect("live grid handle");
            assert_close(
                actual,
                number(expected, "expected number"),
                &format!("voxel case `{name}` query {index}"),
            );
        }
    }
}

#[test]
fn scene_golden_capacity_overflow_and_stale_handles_are_typed() {
    let capacity = SceneCapacity {
        cuboid: 1,
        ..SceneCapacity::default()
    };
    let mut scene = Scene::new(capacity);
    let handle = scene
        .add_cuboid(Cuboid::new("table", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("valid cuboid"))
        .expect("one cuboid slot");
    let failure = scene
        .add_cuboid(Cuboid::new("box", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("valid cuboid"))
        .expect_err("the second cuboid exceeds capacity");
    assert!(
        matches!(
            failure,
            SceneError::Capacity {
                kind: ObstacleType::Cuboid,
                capacity: 1
            }
        ),
        "unexpected failure: {failure:?}"
    );
    let failure = scene
        .add_capsule(
            Capsule::new(
                "finger",
                Se3::IDENTITY,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                0.1,
            )
            .expect("valid capsule"),
        )
        .expect_err("capsule storage defaults to zero capacity");
    assert!(
        matches!(
            failure,
            SceneError::Capacity {
                kind: ObstacleType::Capsule,
                capacity: 0
            }
        ),
        "unexpected failure: {failure:?}"
    );

    scene.remove(handle).expect("the cuboid is live");
    let failure = scene
        .signed_distance(handle, Vec3::ZERO)
        .expect_err("a removed handle no longer resolves");
    assert!(
        matches!(failure, SceneError::UnknownObstacle { handle: stale } if stale == handle),
        "unexpected failure: {failure:?}"
    );
    let replacement = scene
        .add_cuboid(Cuboid::new("box", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("valid cuboid"))
        .expect("the removed slot is reusable");
    let failure = scene
        .signed_distance(handle, Vec3::ZERO)
        .expect_err("the reused slot keeps the old handle stale");
    assert!(
        matches!(failure, SceneError::UnknownObstacle { .. }),
        "unexpected failure: {failure:?}"
    );
    assert_close(
        scene
            .signed_distance(replacement, Vec3::ZERO)
            .expect("live replacement"),
        -0.5,
        "replacement distance",
    );
    assert_eq!(scene.count(ObstacleType::Cuboid), 1);
    scene.clear();
    assert_eq!(scene.count(ObstacleType::Cuboid), 0);
    assert!(scene.min_distance(Vec3::ZERO).is_infinite());
    assert!(scene.nearest(Vec3::ZERO).is_none());

    let mut restricted = Scene::new(SceneCapacity {
        voxel_grid: 1,
        voxels_per_grid: 2,
        ..SceneCapacity::default()
    });
    let grid = VoxelGrid::new("grid", Se3::IDENTITY, [2, 2, 1], vec![0.0; 4])
        .expect("valid grid geometry");
    let failure = restricted
        .add_voxel_grid(grid)
        .expect_err("the grid exceeds its voxel capacity");
    assert!(
        matches!(
            failure,
            SceneError::Capacity {
                kind: ObstacleType::VoxelGrid,
                capacity: 2
            }
        ),
        "unexpected failure: {failure:?}"
    );
    let too_short = VoxelGrid::new("grid", Se3::IDENTITY, [2, 2, 1], vec![0.0; 3])
        .expect_err("the feature count must match the declared shape");
    assert!(
        matches!(
            too_short,
            SceneError::VoxelShape {
                field: "feature count",
                expected: 4,
                found: 3
            }
        ),
        "unexpected failure: {too_short:?}"
    );
}

#[test]
fn scene_golden_pose_updates_affect_subsequent_queries() {
    let mut scene = Scene::new(SceneCapacity {
        cuboid: 1,
        voxel_grid: 1,
        voxels_per_grid: 8,
        ..SceneCapacity::default()
    });
    let long_box = Cuboid::new("long", Se3::IDENTITY, [2.0, 0.2, 0.2]).expect("valid cuboid");
    let handle = scene.add_cuboid(long_box).expect("one cuboid slot");
    let probe = Vec3::new(0.0, 0.7, 0.0).expect("probe is finite");
    assert_close(
        scene.signed_distance(handle, probe).expect("live cuboid"),
        0.6,
        "before the pose update",
    );

    let quarter_turn = Se3::from_position_quaternion(
        Vec3::ZERO,
        Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2).expect("unit quaternion"),
    )
    .expect("quarter turn is a rotation");
    scene
        .update_pose(handle, quarter_turn)
        .expect("the cuboid is live");
    assert_close(
        scene.signed_distance(handle, probe).expect("live cuboid"),
        -0.1,
        "after the pose update",
    );

    scene
        .update_cuboid(
            handle,
            Cuboid::new("short", Se3::IDENTITY, [0.2, 1.0, 0.2]).expect("valid cuboid"),
        )
        .expect("the cuboid is live");
    assert_close(
        scene.signed_distance(handle, probe).expect("live cuboid"),
        0.2,
        "after the geometry update",
    );
    assert_eq!(
        scene.nearest(probe).expect("non-empty scene").0,
        handle,
        "nearest obstacle is the updated cuboid"
    );

    let grid = VoxelGrid::new("grid", Se3::IDENTITY, [2, 2, 2], vec![0.0; 8])
        .expect("valid grid geometry");
    let grid_handle = scene.add_voxel_grid(grid).expect("one grid slot");
    let origin = Vec3::ZERO;
    assert_close(
        scene
            .signed_distance(grid_handle, origin)
            .expect("live grid"),
        0.0,
        "initial voxel value",
    );
    scene
        .update_voxel_esdf(grid_handle, &[0.5; 8])
        .expect("the grid is live");
    assert_close(
        scene
            .signed_distance(grid_handle, origin)
            .expect("live grid"),
        0.5,
        "updated voxel value",
    );
    let wrong_shape = scene
        .update_voxel_esdf(grid_handle, &[0.5; 7])
        .expect_err("the feature count must match the grid shape");
    assert!(
        matches!(wrong_shape, SceneError::VoxelShape { .. }),
        "unexpected failure: {wrong_shape:?}"
    );
    scene
        .update_pose(
            grid_handle,
            Se3::from_position_quaternion(
                Vec3::new(0.04, 0.0, 0.0).expect("finite translation"),
                Quat::IDENTITY,
            )
            .expect("translation is a transform"),
        )
        .expect("the grid is live");
    assert_close(
        scene
            .signed_distance(grid_handle, origin)
            .expect("live grid"),
        100.0,
        "the moved grid leaves the sampled region",
    );
}

#[test]
fn scene_golden_capacity_defaults_match_the_python_dump() {
    let text = std::fs::read_to_string(expected_dir().join("scene_defaults.json"))
        .expect("the committed defaults dump is readable");
    let dump: Value = serde_json::from_str(&text).expect("the defaults dump is json");
    let capacity = SceneCapacity::default();
    let dumped = &dump["scene_capacity"];
    assert_eq!(
        Some(capacity.cuboid),
        dumped["cuboid"].as_u64().map(|value| value as usize),
        "default cuboid capacity"
    );
    assert_eq!(
        Some(capacity.capsule),
        dumped["capsule"].as_u64().map(|value| value as usize),
        "default capsule capacity"
    );
    assert_eq!(
        Some(capacity.cylinder),
        dumped["cylinder"].as_u64().map(|value| value as usize),
        "default cylinder capacity"
    );
    assert_eq!(
        Some(capacity.sphere),
        dumped["sphere"].as_u64().map(|value| value as usize),
        "default sphere capacity"
    );
    assert_eq!(
        Some(capacity.voxel_grid),
        dumped["voxel_grid"].as_u64().map(|value| value as usize),
        "default voxel grid capacity"
    );
    assert_eq!(
        Some(capacity.voxels_per_grid),
        dumped["voxels_per_grid"]
            .as_u64()
            .map(|value| value as usize),
        "default voxels per grid"
    );
    assert_eq!(
        dump["collision_cache"]["cuboid"].as_u64(),
        Some(8),
        "the AGENTS.md collision cache the plan table cites"
    );
    assert_eq!(
        dump["collision_cache"]["mesh"].as_u64(),
        Some(2),
        "mesh capacity is owned by the T14 mesh BVH"
    );
    for key in [
        "cuboid_cache",
        "mesh_cache",
        "voxel_cache",
        "capsule_cache",
        "cylinder_cache",
    ] {
        assert!(
            dump["scene_data_create_cache_defaults"][key].is_null(),
            "Python SceneData.create_cache defaults `{key}` to None"
        );
    }
    let voxel_size = number(&dump["voxel_grid_voxel_size"], "dumped voxel size");
    assert!(
        (VoxelGrid::DEFAULT_VOXEL_SIZE - voxel_size).abs() <= 1e-9,
        "voxel grid default size {} against {voxel_size}",
        VoxelGrid::DEFAULT_VOXEL_SIZE
    );
    let max_distance = number(&dump["max_esdf_distance"], "dumped max esdf distance");
    assert!(
        (VoxelGrid::DEFAULT_MAX_ESDF_DISTANCE - max_distance).abs() <= 1e-9,
        "default max esdf distance {} against {max_distance}",
        VoxelGrid::DEFAULT_MAX_ESDF_DISTANCE
    );
}

#[test]
fn scene_capacity_beyond_the_handle_range_is_rejected() {
    // A handle stores its slot index in a `u32`, so a category with more slots
    // could not name its last obstacle. Construction rejects the request
    // instead of truncating the index on insert.
    let over_limit = SceneCapacity {
        cuboid: (u32::MAX as usize) + 1,
        ..SceneCapacity::default()
    };
    match Scene::try_new(over_limit) {
        Err(SceneError::CapacityTooLarge {
            field,
            value,
            maximum,
        }) => {
            assert_eq!(field, "cuboid", "the error names the failing dimension");
            assert_eq!(value, (u32::MAX as usize) + 1);
            assert_eq!(maximum, u32::MAX as usize);
        }
        other => panic!(
            "expected a capacity-too-large error, found {}",
            other.err().map_or_else(
                || "a successfully allocated scene".to_string(),
                |error| format!("{error:?}")
            )
        ),
    }

    // The multi-environment constructor uses the fallible path, so an
    // over-limit request never reaches the slot allocation either.
    assert!(matches!(
        MultiEnvScene::new(over_limit, 2),
        Err(SceneError::CapacityTooLarge {
            field: "cuboid",
            ..
        })
    ));

    // A modest capacity is accepted and reported unchanged, so the check only
    // rejects what a handle could not address. No test allocates slots at the
    // u32 limit: that would reserve hundreds of gigabytes.
    let requested = SceneCapacity {
        cuboid: 3,
        mesh: 1,
        ..SceneCapacity::default()
    };
    let mut scene = Scene::try_new(requested).expect("a modest capacity is addressable");
    assert_eq!(
        scene.capacity(),
        requested,
        "capacity is reported as requested"
    );
    let handle = scene
        .add_cuboid(
            Cuboid::new(
                "first",
                Se3::from_position_quaternion(Vec3::ZERO, Quat::IDENTITY)
                    .expect("the identity pose is rigid"),
                [0.1, 0.1, 0.1],
            )
            .expect("a valid cuboid"),
        )
        .expect("the first slot accepts the cuboid");
    assert_eq!(handle.index(), 0, "the handle addresses the inserted slot");
}
