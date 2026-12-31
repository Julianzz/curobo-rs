// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the sphere collision queries with the committed analytical
//! fixtures and with independent recomputations from the robot model.
//!
//! The Python-oracle Franka collision suite is `blocked` under plan gate G3: it
//! needs a CUDA host to run cuRobo's own collision kernels. What is proven here
//! is the Tier 1 set the plan allows without one:
//!
//! * scene cost and gradient against `primitive_sdf`, whose signed distances and
//!   world-frame gradients are a float64 central difference from the exporter,
//! * self collision against a recomputation that walks
//!   `KinematicsModel::self_collision_pairs` and the model's sphere padding
//!   directly, at the configurations of the committed Franka FK fixture,
//! * the ignore-pair contract: a pair the model ignores is reported as disabled
//!   and, once re-enabled, surfaces the collision it was hiding,
//! * analytic voxel, mesh, and swept-bound cases.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use curobo_collision::{
    Capsule, Cuboid, Cylinder, MAX_QUERY_ELEMENTS, MAX_QUERY_STATES, MeshObstacle, ObstacleType,
    PairState, Scene, SceneCapacity, SceneCollision, SceneCollisionCfg, SceneError, SelfCollision,
    SelfCollisionCfg, SelfCollisionReduction, SelfCollisionTable, Sphere, TriangleMesh, VoxelGrid,
    validate_query_buffers,
};
use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_types::{JointState, Quat, Se3, Tensor, Vec3};
use serde_json::Value;

/// Absolute tolerance of the fixture contract.
const ATOL: f32 = 1e-5;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

fn golden_dir() -> PathBuf {
    root().join("rust/fixtures/golden")
}

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

struct Fixture {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    fn load() -> Self {
        let bytes = std::fs::read(golden_dir().join("analytical/primitive_sdf.safetensors"))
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

fn sphere_tensor(rows: &[[f32; 4]]) -> Tensor {
    let mut data = Vec::with_capacity(rows.len() * 4);
    for row in rows {
        data.extend_from_slice(row);
    }
    Tensor::new(&[1, 1, rows.len(), 4], data).expect("the sphere tensor is well formed")
}

fn scene_capacity() -> SceneCapacity {
    SceneCapacity {
        cuboid: 4,
        capsule: 4,
        cylinder: 4,
        sphere: 4,
        ..SceneCapacity::default()
    }
}

/// Run one query sphere against a scene and return its cost and world gradient.
fn query_scene(scene: &Scene, center: Vec3, radius: f32, eta: f32) -> (f32, [f32; 3]) {
    let [x, y, z] = center.to_array();
    let spheres = sphere_tensor(&[[x, y, z, radius]]);
    let mut query = SceneCollision::new(SceneCollisionCfg {
        weight: 1.0,
        activation_distance: eta,
        sum_distance: false,
        overwrite_output: true,
    })
    .expect("the collision configuration is valid");
    query
        .forward(scene, &spheres)
        .expect("the query sphere matches the buffer shape");
    (
        query.distance().get(&[0, 0, 0]).expect("one sphere"),
        [
            query.gradient().get(&[0, 0, 0, 0]).expect("one sphere"),
            query.gradient().get(&[0, 0, 0, 1]).expect("one sphere"),
            query.gradient().get(&[0, 0, 0, 2]).expect("one sphere"),
        ],
    )
}

/// cuRobo's activation, restated here from `wp_collision_common.py`.
fn activate(penetration: f32, eta: f32) -> (f32, f32) {
    if penetration <= 0.0 {
        (0.0, 0.0)
    } else if penetration > eta {
        (penetration - 0.5 * eta, 1.0)
    } else {
        (0.5 * penetration * penetration / eta, penetration / eta)
    }
}

/// Expected cost and world gradient of one query sphere, from a fixture signed
/// distance and its world-frame `d(sdf)/d(point)`.
fn expected_collision(
    sdf: f32,
    gradient: &[f32],
    radius: f32,
    eta: f32,
    weight: f32,
) -> (f32, [f32; 3], bool) {
    let penetration = -sdf + radius + eta;
    let (cost, scale) = activate(penetration, eta);
    let quadratic = penetration > 0.0 && penetration <= eta;
    (
        weight * cost,
        [
            weight * scale * -gradient[0],
            weight * scale * -gradient[1],
            weight * scale * -gradient[2],
        ],
        quadratic,
    )
}

#[test]
fn collision_golden_scene_cost_and_gradient_match_the_primitive_fixture() {
    let fixture = Fixture::load();
    assert_eq!(fixture.shape("cuboid_gradient"), &[32, 3]);
    assert_eq!(fixture.shape("capsule_gradient"), &[24, 3]);
    assert_eq!(fixture.shape("cylinder_gradient"), &[24, 3]);
    assert_eq!(fixture.shape("sphere_gradient"), &[6, 3]);
    let mut quadratic = 0;
    let mut linear = 0;

    for index in 0..32 {
        let obstacle = index % 4;
        let dims = fixture.row("cuboid_dims", obstacle);
        let mut scene = Scene::new(scene_capacity());
        scene
            .add_cuboid(
                Cuboid::new(
                    format!("cuboid_{obstacle}"),
                    pose(fixture.row("cuboid_poses", obstacle)),
                    [dims[0], dims[1], dims[2]],
                )
                .expect("fixture cuboid is valid"),
            )
            .expect("cuboid slots are allocated");
        let point = vec3(fixture.row("cuboid_points", index));
        let (distance, gradient) = query_scene(&scene, point, 0.12, 0.2);
        let (expected_distance, expected_gradient, is_quadratic) = expected_collision(
            fixture.values("cuboid_sdf")[index],
            fixture.row("cuboid_gradient", index),
            0.12,
            0.2,
            1.0,
        );
        if is_quadratic {
            quadratic += 1;
        } else if expected_distance > 0.0 {
            linear += 1;
        }
        assert_close(distance, expected_distance, &format!("cuboid {index} cost"));
        for axis in 0..3 {
            assert_close(
                gradient[axis],
                expected_gradient[axis],
                &format!("cuboid {index} gradient component {axis}"),
            );
        }
    }

    for index in 0..24 {
        let obstacle = index % 4;
        let base = fixture.row("capsule_base", obstacle);
        let tip = fixture.row("capsule_tip", obstacle);
        let radius = fixture.values("capsule_radii")[obstacle];
        let mut scene = Scene::new(scene_capacity());
        scene
            .add_capsule(
                Capsule::new(
                    format!("capsule_{obstacle}"),
                    pose(fixture.row("capsule_poses", obstacle)),
                    [base[0], base[1], base[2]],
                    [tip[0], tip[1], tip[2]],
                    radius,
                )
                .expect("fixture capsule is valid"),
            )
            .expect("capsule slots are allocated");
        let point = vec3(fixture.row("capsule_points", index));
        let query_radius = fixture.values("query_radius")[index];
        let (distance, gradient) = query_scene(&scene, point, query_radius, 0.2);
        let (expected_distance, expected_gradient, is_quadratic) = expected_collision(
            fixture.values("capsule_sdf")[index],
            fixture.row("capsule_gradient", index),
            query_radius,
            0.2,
            1.0,
        );
        if is_quadratic {
            quadratic += 1;
        } else if expected_distance > 0.0 {
            linear += 1;
        }
        assert_close(
            distance,
            expected_distance,
            &format!("capsule {index} cost"),
        );
        for axis in 0..3 {
            assert_close(
                gradient[axis],
                expected_gradient[axis],
                &format!("capsule {index} gradient component {axis}"),
            );
        }
    }

    for index in 0..24 {
        let obstacle = index % 4;
        let mut scene = Scene::new(scene_capacity());
        scene
            .add_cylinder(
                Cylinder::new(
                    format!("cylinder_{obstacle}"),
                    pose(fixture.row("cylinder_poses", obstacle)),
                    fixture.values("cylinder_radii")[obstacle],
                    fixture.values("cylinder_heights")[obstacle],
                )
                .expect("fixture cylinder is valid"),
            )
            .expect("cylinder slots are allocated");
        let point = vec3(fixture.row("cylinder_points", index));
        let (distance, gradient) = query_scene(&scene, point, 0.05, 0.2);
        let (expected_distance, expected_gradient, is_quadratic) = expected_collision(
            fixture.values("cylinder_sdf")[index],
            fixture.row("cylinder_gradient", index),
            0.05,
            0.2,
            1.0,
        );
        if is_quadratic {
            quadratic += 1;
        } else if expected_distance > 0.0 {
            linear += 1;
        }
        assert_close(
            distance,
            expected_distance,
            &format!("cylinder {index} cost"),
        );
        for axis in 0..3 {
            assert_close(
                gradient[axis],
                expected_gradient[axis],
                &format!("cylinder {index} gradient component {axis}"),
            );
        }
    }

    for index in 0..6 {
        let obstacle = index % 4;
        let center = fixture.row("sphere_centers", obstacle);
        let mut scene = Scene::new(scene_capacity());
        scene
            .add_sphere(
                Sphere::new(
                    format!("sphere_{obstacle}"),
                    Se3::from_position_quaternion(vec3(center), Quat::IDENTITY)
                        .expect("fixture sphere center builds a translation"),
                    fixture.values("sphere_radii")[obstacle],
                )
                .expect("fixture sphere is valid"),
            )
            .expect("sphere slots are allocated");
        let point = vec3(fixture.row("sphere_points", index));
        let (distance, gradient) = query_scene(&scene, point, 0.1, 0.2);
        let (expected_distance, expected_gradient, is_quadratic) = expected_collision(
            fixture.values("sphere_sdf")[index],
            fixture.row("sphere_gradient", index),
            0.1,
            0.2,
            1.0,
        );
        if is_quadratic {
            quadratic += 1;
        } else if expected_distance > 0.0 {
            linear += 1;
        }
        assert_close(distance, expected_distance, &format!("sphere {index} cost"));
        for axis in 0..3 {
            assert_close(
                gradient[axis],
                expected_gradient[axis],
                &format!("sphere {index} gradient component {axis}"),
            );
        }
    }

    assert!(
        quadratic > 0,
        "the fixture set exercises the quadratic band"
    );
    assert!(linear > 0, "the fixture set exercises the linear band");
}

#[test]
fn collision_golden_voxel_gradient_is_exact_for_a_linear_field() {
    let voxel_size = 0.1f32;
    let mut esdf = Vec::new();
    for ix in 0..3 {
        for _ in 0..3 {
            for _ in 0..3 {
                esdf.push(voxel_size * ix as f32);
            }
        }
    }
    let mut scene = Scene::new(SceneCapacity {
        voxel_grid: 1,
        voxels_per_grid: 27,
        ..SceneCapacity::default()
    });
    scene
        .add_voxel_grid(
            VoxelGrid::with_voxel_size("grid", Se3::IDENTITY, [3, 3, 3], voxel_size, esdf)
                .expect("the linear field grid is valid"),
        )
        .expect("grid slots are allocated");

    // The trilinear value of this field is `x + voxel_size`, so d(sdf)/dx is 1.
    let point = Vec3::new(0.02, 0.0, 0.0).expect("point is finite");
    assert_close(
        scene
            .signed_distance(scene.nearest(point).expect("one grid").0, point)
            .expect("the grid is live"),
        0.12,
        "linear field value",
    );

    let (distance, gradient) = query_scene(&scene, point, 0.05, 0.1);
    let penetration = 0.03f32;
    let (expected_distance, scale) = activate(penetration, 0.1);
    assert_close(distance, expected_distance, "voxel cost");
    assert_close(gradient[0], -scale, "voxel gradient x");
    assert_close(gradient[1], 0.0, "voxel gradient y");
    assert_close(gradient[2], 0.0, "voxel gradient z");
}

fn kinematic_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(robots_dir().join("franka.yml"), assets_dir())
        .expect("the Franka model builds")
}

fn franka_spheres() -> (KinematicsModel, Tensor) {
    let bytes = std::fs::read(golden_dir().join("franka/fk_jacobian.safetensors"))
        .expect("the committed Franka FK fixture is readable");
    let parsed = safetensors::tensor::SafeTensors::deserialize(&bytes)
        .expect("the FK fixture is a valid safetensors file");
    let view = parsed.tensor("q").expect("the fixture holds q");
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "q is float32");
    let shape = view.shape().to_vec();
    let data = view
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect::<Vec<f32>>();
    let dof = shape[1];
    let position = Tensor::new(&[1, 1, dof], data[..dof].to_vec()).expect("one row of q");
    let model = kinematic_model();
    let kinematics = Kinematics::new(model.clone());
    let state = JointState::from_position(position, Some(kinematics.joint_names().to_vec()))
        .expect("the fixture configuration names the model joints");
    let spheres = kinematics
        .forward(&state)
        .expect("the fixture configuration evaluates")
        .robot_spheres()
        .clone();
    (model, spheres)
}

/// Independent self-collision expectation from the model pair table.
fn expected_self_collision(
    model: &KinematicsModel,
    spheres: &Tensor,
    reduction: SelfCollisionReduction,
    weight: f32,
) -> (f32, Vec<f32>) {
    let count = model.spheres().len();
    let data = spheres.data();
    assert_eq!(data.len(), count * 4);
    let center = |sphere: usize| [data[sphere * 4], data[sphere * 4 + 1], data[sphere * 4 + 2]];
    let radius =
        |sphere: usize| data[sphere * 4 + 3] + model.spheres()[sphere].self_collision_padding;
    let metric = |first: usize, second: usize| {
        // The kernel masks a pair whose padded radius is negative, which is how
        // the model's attachment placeholder spheres stay inactive.
        if radius(first) < 0.0 || radius(second) < 0.0 {
            return 0.0;
        }
        let sum = radius(first) + radius(second);
        let (a, b) = (center(first), center(second));
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        sum * sum - (dx * dx + dy * dy + dz * dz)
    };
    let pairs = model.self_collision_pairs();
    let mut gradient = vec![0.0f32; count * 4];
    let mut distance = 0.0f32;
    match reduction {
        SelfCollisionReduction::Max => {
            let mut best = (0.0f32, [0u32; 2]);
            for pair in pairs {
                let value = metric(pair[0] as usize, pair[1] as usize);
                if value > best.0 {
                    best = (value, *pair);
                }
            }
            if best.0 > 0.0 {
                distance = 0.5 * weight * best.0;
                write_pair(&mut gradient, &center, best.1, weight);
            }
        }
        SelfCollisionReduction::Sum => {
            for pair in pairs {
                if metric(pair[0] as usize, pair[1] as usize) <= 0.0 {
                    continue;
                }
                distance += 0.5 * weight * metric(pair[0] as usize, pair[1] as usize);
                accumulate_pair(&mut gradient, &center, *pair, weight);
            }
        }
        SelfCollisionReduction::PerSphereMax => {
            let mut maxima = vec![(0.0f32, 0u32); count];
            for pair in pairs {
                let value = metric(pair[0] as usize, pair[1] as usize);
                if value <= 0.0 {
                    continue;
                }
                for (sphere, partner) in [(pair[0], pair[1]), (pair[1], pair[0])] {
                    let candidate = (value, partner);
                    let current = maxima[sphere as usize];
                    if (candidate.0.to_bits(), candidate.1) > (current.0.to_bits(), current.1) {
                        maxima[sphere as usize] = candidate;
                    }
                }
            }
            for (sphere, (value, partner)) in maxima.iter().enumerate() {
                if *value <= 0.0 {
                    continue;
                }
                distance += 0.5 * weight * value;
                accumulate_pair(&mut gradient, &center, [sphere as u32, *partner], weight);
            }
        }
    }
    (distance, gradient)
}

fn write_pair(
    gradient: &mut [f32],
    center: &impl Fn(usize) -> [f32; 3],
    pair: [u32; 2],
    weight: f32,
) {
    let first = center(pair[0] as usize);
    let second = center(pair[1] as usize);
    let delta = [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ];
    for (sphere, sign) in [(pair[0] as usize, 1.0f32), (pair[1] as usize, -1.0)] {
        for axis in 0..3 {
            gradient[sphere * 4 + axis] = sign * weight * delta[axis];
        }
        gradient[sphere * 4 + 3] = -weight;
    }
}

fn accumulate_pair(
    gradient: &mut [f32],
    center: &impl Fn(usize) -> [f32; 3],
    pair: [u32; 2],
    weight: f32,
) {
    let first = center(pair[0] as usize);
    let second = center(pair[1] as usize);
    let delta = [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ];
    for (sphere, sign) in [(pair[0] as usize, 1.0f32), (pair[1] as usize, -1.0)] {
        let base = sphere * 4;
        for axis in 0..3 {
            gradient[base + axis] += sign * weight * delta[axis];
        }
        gradient[base + 3] = -weight;
    }
}

/// Compares one sphere state against the independent pair-table recomputation.
fn assert_self_collision(model: &KinematicsModel, spheres: &Tensor, label: &str) -> f32 {
    let count = model.spheres().len();
    let mut maximum = f32::NEG_INFINITY;
    for reduction in [
        SelfCollisionReduction::Max,
        SelfCollisionReduction::Sum,
        SelfCollisionReduction::PerSphereMax,
    ] {
        let weight = 1.0f32;
        let mut query = SelfCollision::new(model, SelfCollisionCfg { weight, reduction })
            .expect("the self-collision query builds");
        query.forward(spheres).expect("the sphere shapes match");
        let (expected_distance, expected_gradient) =
            expected_self_collision(model, spheres, reduction, weight);
        assert_close(
            query.distance().get(&[0, 0]).expect("one state"),
            expected_distance,
            &format!("{label} {reduction:?} distance"),
        );
        for sphere in 0..count {
            for axis in 0..4 {
                assert_close(
                    query
                        .gradient()
                        .get(&[0, 0, sphere, axis])
                        .expect("one state"),
                    expected_gradient[sphere * 4 + axis],
                    &format!("{label} {reduction:?} gradient sphere {sphere} component {axis}"),
                );
            }
        }
        if reduction == SelfCollisionReduction::Max {
            maximum = expected_distance;
        }
    }
    maximum
}

#[test]
fn collision_golden_self_collision_matches_the_model_pair_table() {
    let (model, spheres) = franka_spheres();
    let table = SelfCollisionTable::from_model(&model);
    let count = model.spheres().len();

    assert_eq!(table.num_spheres(), count);
    assert_eq!(table.link_count(), model.links().len());
    assert_eq!(
        table.pairs().len(),
        count * count.saturating_sub(1) / 2,
        "every sphere pair is classified"
    );
    assert_eq!(
        table.enabled_pair_count(),
        model.self_collision_pairs().len(),
        "the enabled set is the model's pair table"
    );

    let mut same_link = 0;
    let mut ignored = 0;
    for pair in table.pairs() {
        let shares_link = model.spheres()[pair.first].link == model.spheres()[pair.second].link;
        assert_eq!(
            pair.state == PairState::DisabledSameLink,
            shares_link,
            "pair ({}, {}) same-link state",
            pair.first,
            pair.second
        );
        match pair.state {
            PairState::DisabledSameLink => same_link += 1,
            PairState::DisabledIgnoredLinkPair => ignored += 1,
            PairState::Enabled => assert!(
                model
                    .self_collision_pairs()
                    .binary_search(&[pair.first as u32, pair.second as u32])
                    .is_ok(),
                "enabled pair ({}, {}) is in the model table",
                pair.first,
                pair.second
            ),
        }
    }
    assert!(same_link > 0, "a robot link carries several spheres");
    assert!(
        ignored > 0,
        "the Franka configuration ignores link pairs, which stay classified"
    );

    let mut sphere_counts = vec![0usize; model.links().len()];
    for sphere in model.spheres() {
        sphere_counts[sphere.link] += 1;
    }
    let compact: Vec<usize> = (0..model.links().len())
        .filter(|link| sphere_counts[*link] > 0)
        .collect();
    assert_eq!(table.link_sphere_offsets().len(), compact.len() + 1);
    for (position, link) in compact.iter().enumerate() {
        let start = table.link_sphere_offsets()[position] as usize;
        let end = table.link_sphere_offsets()[position + 1] as usize;
        let indices = &table.link_sphere_indices()[start..end];
        assert_eq!(
            indices.len(),
            sphere_counts[*link],
            "link {link} sphere count"
        );
        for index in indices {
            assert_eq!(model.spheres()[*index as usize].link, *link);
        }
    }
    let grouped: usize = table
        .link_pair_offsets()
        .last()
        .copied()
        .unwrap_or_default() as usize;
    assert_eq!(
        grouped,
        table.enabled_pair_count(),
        "the link-pair CSR covers every enabled pair"
    );

    assert_self_collision(&model, &spheres, "franka fixture state");

    // A state in which one enabled pair overlaps, so every reduction and the
    // gradient path run with a non-zero cost.
    let pair = model.self_collision_pairs()[0];
    let mut rows = vec![[0.0f32, 0.0, 0.0, -1.0]; count];
    rows[pair[0] as usize] = [0.0, 0.0, 0.0, 0.03];
    rows[pair[1] as usize] = [0.02, 0.0, 0.0, 0.03];
    let crafted = sphere_tensor(&rows);
    let maximum = assert_self_collision(&model, &crafted, "crafted overlapping pair");
    assert!(maximum > 0.0, "the crafted state collides");
}

#[test]
fn collision_golden_ignore_pair_removal_surfaces_the_hidden_collision() {
    let model = kinematic_model();
    let table = SelfCollisionTable::from_model(&model);
    let ignored = *table
        .pairs()
        .iter()
        .find(|pair| pair.state == PairState::DisabledIgnoredLinkPair)
        .expect("the Franka configuration has ignored link pairs");
    let first_link = model.links()[ignored.first_link].name.clone();
    let second_link = model.links()[ignored.second_link].name.clone();
    assert_eq!(
        table
            .link_pair(&first_link, &second_link)
            .expect("both links exist")
            .state,
        Some(PairState::DisabledIgnoredLinkPair)
    );

    let padding_first = model.spheres()[ignored.first].self_collision_padding;
    let padding_second = model.spheres()[ignored.second].self_collision_padding;
    let mut rows = vec![[0.0f32, 0.0, 0.0, -1.0]; model.spheres().len()];
    rows[ignored.first] = [0.0, 0.0, 0.0, 0.05];
    rows[ignored.second] = [0.01, 0.0, 0.0, 0.05];
    let spheres = sphere_tensor(&rows);

    let weight = 2.0f32;
    let mut query = SelfCollision::new(
        &model,
        SelfCollisionCfg {
            weight,
            reduction: SelfCollisionReduction::Max,
        },
    )
    .expect("the self-collision query builds");
    query.forward(&spheres).expect("the sphere shapes match");
    assert_close(
        query.distance().get(&[0, 0]).expect("one state"),
        0.0,
        "the model's ignore list hides the pair",
    );

    let changed = query
        .table_mut()
        .set_link_pair_enabled(&first_link, &second_link, true)
        .expect("both links exist");
    assert!(changed >= 1, "removing the ignore pair re-enables a pair");
    query.forward(&spheres).expect("the sphere shapes match");

    let radius_sum = 0.05 + padding_first + 0.05 + padding_second;
    let metric = radius_sum * radius_sum - 0.01 * 0.01;
    assert_close(
        query.distance().get(&[0, 0]).expect("one state"),
        0.5 * weight * metric,
        "the previously ignored collision is reported",
    );
    assert_close(
        query
            .gradient()
            .get(&[0, 0, ignored.first, 0])
            .expect("one state"),
        weight * 0.01,
        "gradient of the first sphere",
    );
    assert_close(
        query
            .gradient()
            .get(&[0, 0, ignored.second, 0])
            .expect("one state"),
        -weight * 0.01,
        "gradient of the second sphere",
    );
    assert_close(
        query
            .gradient()
            .get(&[0, 0, ignored.first, 3])
            .expect("one state"),
        -weight,
        "sparse marker",
    );
    assert_eq!(query.sparse_index()[ignored.first], 1);
    assert_eq!(query.sparse_index()[ignored.second], 1);

    query
        .table_mut()
        .set_link_pair_enabled(&first_link, &second_link, false)
        .expect("both links exist");
    query.forward(&spheres).expect("the sphere shapes match");
    assert_close(
        query.distance().get(&[0, 0]).expect("one state"),
        0.0,
        "disabling the pair hides the collision again",
    );
    assert_eq!(query.sparse_index()[ignored.first], 0);

    let error = query
        .table()
        .link_pair("not_a_link", &first_link)
        .expect_err("an unknown link name is an error");
    assert!(
        matches!(error, SceneError::UnknownLink { ref link } if link == "not_a_link"),
        "unknown link reports the name: {error:?}"
    );
    assert_eq!(
        query
            .table()
            .link_pair(&first_link, &first_link)
            .expect("both links exist")
            .state,
        Some(PairState::DisabledSameLink)
    );
    assert!(matches!(
        query
            .table_mut()
            .set_link_pair_enabled(&first_link, &first_link, true)
            .expect_err("same-link pairs are never checked"),
        SceneError::SameLinkPair { .. }
    ));
}

#[test]
fn collision_golden_mesh_obstacle_joins_the_scene() {
    let mesh =
        TriangleMesh::from_obj_file(fixtures_dir().join("unit_cube.obj")).expect("the cube loads");
    let mut scene = Scene::default();
    assert_eq!(
        SceneCapacity::default().mesh,
        2,
        "the deployment collision cache reserves two meshes"
    );
    let dump: Value = serde_json::from_str(
        &std::fs::read_to_string(expected_dir().join("scene_defaults.json"))
            .expect("the committed defaults dump is readable"),
    )
    .expect("the defaults dump is json");
    assert_eq!(
        Some(SceneCapacity::default().mesh),
        dump["collision_cache"]["mesh"]
            .as_u64()
            .map(|value| value as usize),
        "the mesh capacity is the dumped collision-cache value"
    );

    let handle = scene
        .add_mesh(MeshObstacle::new(
            "cube",
            Se3::from_position_quaternion(
                Vec3::new(0.0, 0.0, 0.1).expect("center is finite"),
                Quat::IDENTITY,
            )
            .expect("the cube pose is a translation"),
            mesh.clone(),
        ))
        .expect("mesh slots are allocated");
    assert_eq!(scene.count(ObstacleType::Mesh), 1);
    let probe = Vec3::new(0.0, 0.0, 0.62).expect("probe is finite");
    assert_close(
        scene
            .signed_distance(handle, probe)
            .expect("the mesh is live"),
        0.02,
        "distance to the cube face",
    );
    assert_eq!(
        scene.nearest(probe).map(|(nearest, _)| nearest),
        Some(handle),
        "the mesh takes part in scene aggregation"
    );

    let (distance, gradient) = query_scene(&scene, probe, 0.05, 0.2);
    let penetration = 0.23f32;
    let (expected_distance, scale) = activate(penetration, 0.2);
    assert_close(distance, expected_distance, "mesh cost");
    assert_close(gradient[0], 0.0, "mesh gradient x");
    assert_close(gradient[1], 0.0, "mesh gradient y");
    assert_close(gradient[2], -scale, "mesh gradient z points into the cube");

    scene
        .add_mesh(MeshObstacle::new(
            "cube_b",
            Se3::from_position_quaternion(
                Vec3::new(0.0, 0.0, -5.0).expect("center is finite"),
                Quat::IDENTITY,
            )
            .expect("the cube pose is a translation"),
            mesh.clone(),
        ))
        .expect("the second mesh slot is allocated");
    let error = scene
        .add_mesh(MeshObstacle::new("cube_c", Se3::IDENTITY, mesh))
        .expect_err("mesh capacity is two");
    assert!(matches!(
        error,
        SceneError::Capacity {
            kind: ObstacleType::Mesh,
            capacity: 2
        }
    ));

    scene
        .update_pose(
            handle,
            Se3::from_position_quaternion(
                Vec3::new(0.0, 0.0, -1.0).expect("center is finite"),
                Quat::IDENTITY,
            )
            .expect("the cube pose is a translation"),
        )
        .expect("the mesh is live");
    let (distance, _) = query_scene(&scene, probe, 0.05, 0.2);
    assert_close(distance, 0.0, "a moved mesh no longer collides");

    scene.remove(handle).expect("the mesh is live");
    assert!(matches!(
        scene
            .signed_distance(handle, probe)
            .expect_err("the mesh is gone"),
        SceneError::UnknownObstacle { .. }
    ));
}

#[test]
fn collision_golden_swept_bounds_reject_only_provable_clearance() {
    let mut scene = Scene::new(SceneCapacity {
        voxel_grid: 1,
        voxels_per_grid: 8,
        ..SceneCapacity::default()
    });
    let handle = scene
        .add_cuboid(Cuboid::new("box", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("the box is valid"))
        .expect("cuboid slots are allocated");
    let axis = |x: f32| Vec3::new(x, 0.0, 0.0).expect("sweep sample is finite");

    assert!(
        scene
            .swept_sphere_outside(handle, axis(1.8), axis(2.0), axis(2.2), 0.05)
            .expect("the box is live"),
        "a sweep clear of the box is rejected"
    );
    assert!(
        !scene
            .swept_sphere_outside(handle, axis(-0.2), axis(0.0), axis(0.2), 0.05)
            .expect("the box is live"),
        "a sweep through the box is kept"
    );
    let current = axis(0.6);
    assert!(
        current.x() - 0.5 > 0.05,
        "the current sample alone is outside the inflated box"
    );
    assert!(
        !scene
            .swept_sphere_outside(handle, axis(-0.6), current, axis(0.6), 0.05)
            .expect("the box is live"),
        "a high-speed step that crosses the box is kept"
    );

    let removed = scene
        .add_cuboid(Cuboid::new("gone", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("the box is valid"))
        .expect("cuboid slots are allocated");
    scene.remove(removed).expect("the box is live");
    assert!(matches!(
        scene
            .swept_sphere_outside(removed, axis(2.0), axis(2.0), axis(2.0), 0.05)
            .expect_err("the handle is stale"),
        SceneError::UnknownObstacle { .. }
    ));
    assert!(matches!(
        scene
            .swept_sphere_outside(handle, axis(2.0), axis(2.0), axis(2.0), -0.1)
            .expect_err("a negative radius is invalid"),
        SceneError::OutOfRange { .. }
    ));

    let mesh =
        TriangleMesh::from_obj_file(fixtures_dir().join("unit_cube.obj")).expect("the cube loads");
    let mesh_handle = scene
        .add_mesh(MeshObstacle::new("cube", Se3::IDENTITY, mesh))
        .expect("mesh slots are allocated");
    assert!(
        scene
            .swept_sphere_outside(mesh_handle, axis(2.0), axis(2.2), axis(2.4), 0.05)
            .expect("the mesh is live"),
        "a sweep clear of the mesh is rejected"
    );
    assert!(
        !scene
            .swept_sphere_outside(mesh_handle, axis(-0.1), axis(0.0), axis(0.1), 0.05)
            .expect("the mesh is live"),
        "a sweep through the mesh is kept"
    );

    let grid = scene
        .add_voxel_grid(
            VoxelGrid::new("grid", Se3::IDENTITY, [2, 2, 2], vec![100.0; 8])
                .expect("the sentinel grid is valid"),
        )
        .expect("grid slots are allocated");
    assert!(
        !scene
            .swept_sphere_outside(grid, axis(50.0), axis(50.0), axis(50.0), 100.0)
            .expect("the grid is live"),
        "a radius that reaches the sentinel is never rejected"
    );
    assert!(
        scene
            .swept_sphere_outside(grid, axis(50.0), axis(50.0), axis(50.0), 0.1)
            .expect("the grid is live"),
        "a small sphere far outside the grid is rejected"
    );
}

#[test]
fn collision_golden_summed_query_keeps_the_per_sphere_gradient() {
    let mut scene = Scene::new(scene_capacity());
    scene
        .add_sphere(Sphere::new("ball", Se3::IDENTITY, 0.3).expect("the sphere is valid"))
        .expect("sphere slots are allocated");
    let spheres = sphere_tensor(&[[0.0, 0.0, 0.32, 0.05]]);

    let mut per_sphere = SceneCollision::new(SceneCollisionCfg {
        weight: 1.0,
        activation_distance: 0.0,
        sum_distance: false,
        overwrite_output: true,
    })
    .expect("the collision configuration is valid");
    per_sphere
        .forward(&scene, &spheres)
        .expect("the query sphere matches the buffer shape");
    let expected_cost = per_sphere.distance().get(&[0, 0, 0]).expect("one sphere");
    assert_close(expected_cost, 0.03000002, "the penetration cost");
    let mut expected_gradient = [0.0f32; 4];
    for (index, value) in expected_gradient.iter_mut().enumerate() {
        *value = per_sphere
            .gradient()
            .get(&[0, 0, 0, index])
            .expect("one sphere");
    }
    assert_close(expected_gradient[0], 0.0, "the x gradient");
    assert_close(expected_gradient[1], 0.0, "the y gradient");
    assert_close(expected_gradient[2], -1.0, "the z gradient");
    assert_close(expected_gradient[3], 0.0, "the padding component");

    let mut summed = SceneCollision::new(SceneCollisionCfg {
        weight: 1.0,
        activation_distance: 0.0,
        sum_distance: true,
        overwrite_output: true,
    })
    .expect("the collision configuration is valid");
    summed
        .forward(&scene, &spheres)
        .expect("the query sphere matches the buffer shape");
    assert_eq!(summed.distance().shape(), &[1, 1]);
    assert_close(
        summed.distance().get(&[0, 0]).expect("one state"),
        0.03000002,
        "the summed cost keeps its value",
    );
    assert_eq!(summed.gradient().shape(), &[1, 1, 1, 4]);
    for (index, expected) in expected_gradient.iter().enumerate() {
        assert_close(
            summed
                .gradient()
                .get(&[0, 0, 0, index])
                .expect("one sphere"),
            *expected,
            "the summed gradient equals the per-sphere gradient",
        );
    }
}

#[test]
fn collision_golden_buffers_reuse_and_reject_wrong_shapes() {
    let mut scene = Scene::new(scene_capacity());
    scene
        .add_sphere(Sphere::new("ball", Se3::IDENTITY, 0.3).expect("the sphere is valid"))
        .expect("sphere slots are allocated");
    let spheres = sphere_tensor(&[[0.0, 0.0, 0.32, 0.05], [0.0, 0.0, 1.0, 0.05]]);
    let mut query = SceneCollision::new(SceneCollisionCfg {
        weight: 1.0,
        activation_distance: 0.0,
        sum_distance: false,
        overwrite_output: true,
    })
    .expect("the collision configuration is valid");
    query.forward(&scene, &spheres).expect("the shapes match");
    let first = query.distance().data().to_vec();
    assert!(first[0] > 0.0, "the first sphere penetrates the ball");
    assert_close(first[1], 0.0, "the second sphere is clear");
    query
        .forward(&scene, &spheres)
        .expect("the reuse path keeps the shape");
    assert_eq!(
        query.distance().data(),
        first,
        "a repeated query overwrites"
    );

    let wrong_rank = Tensor::new(&[1, 1, 2], vec![0.0; 2]).expect("a rank-three tensor");
    assert!(matches!(
        query
            .forward(&scene, &wrong_rank)
            .expect_err("rank is checked"),
        SceneError::TensorShape { .. }
    ));
    let non_finite = Tensor::new(
        &[1, 1, 2, 4],
        vec![f32::NAN, 0.0, 0.0, 0.05, 0.0, 0.0, 1.0, 0.05],
    )
    .expect("a tensor holds any float32");
    assert!(matches!(
        query
            .forward(&scene, &non_finite)
            .expect_err("values are checked"),
        SceneError::NonFinite { .. }
    ));

    let summed = SceneCollisionCfg {
        sum_distance: true,
        ..SceneCollisionCfg::default()
    };
    let mut summed_query = SceneCollision::new(summed).expect("the configuration is valid");
    summed_query
        .forward(&scene, &spheres)
        .expect("the shapes match");
    assert_eq!(summed_query.distance().shape(), &[1, 1]);
    assert_close(
        summed_query.distance().get(&[0, 0]).expect("one state"),
        first[0],
        "the summed cost equals the per-sphere cost",
    );

    let model = kinematic_model();
    let mut self_query =
        SelfCollision::new(&model, SelfCollisionCfg::default()).expect("the query builds");
    let short = Tensor::new(
        &[1, 1, model.spheres().len() - 1, 4],
        vec![0.0; (model.spheres().len() - 1) * 4],
    )
    .expect("a smaller tensor");
    assert!(matches!(
        self_query
            .forward(&short)
            .expect_err("the sphere count is checked"),
        SceneError::TensorShape { .. }
    ));
    assert!(matches!(
        self_query
            .table()
            .pair_state(model.spheres().len(), 0)
            .expect_err("an out-of-range sphere is checked"),
        SceneError::UnknownSphere { .. }
    ));
}

#[test]
fn query_buffers_over_capacity_are_typed() {
    // A deployment-sized query validates and reports its element count.
    assert_eq!(validate_query_buffers(2, 32, 100), Ok(6_400));

    // One state past the state cap is rejected instead of allocated.
    let over_states = MAX_QUERY_STATES + 1;
    match validate_query_buffers(over_states, 1, 1).expect_err("the state cap rejects") {
        SceneError::QueryCapacity {
            field,
            value,
            maximum,
        } => {
            assert_eq!(field, "batch * horizon");
            assert_eq!(value, over_states);
            assert_eq!(maximum, MAX_QUERY_STATES);
        }
        other => panic!("expected a query-capacity error, found {other:?}"),
    }

    // A shape under the state cap can still exceed the element cap.
    let count = MAX_QUERY_ELEMENTS / MAX_QUERY_STATES + 1;
    let elements = MAX_QUERY_STATES * count;
    match validate_query_buffers(MAX_QUERY_STATES, 1, count).expect_err("the element cap rejects") {
        SceneError::QueryCapacity {
            field,
            value,
            maximum,
        } => {
            assert_eq!(field, "batch * horizon * num_spheres");
            assert_eq!(value, elements);
            assert_eq!(maximum, MAX_QUERY_ELEMENTS);
        }
        other => panic!("expected a query-capacity error, found {other:?}"),
    }

    // A product that would wrap `usize` is rejected, not truncated.
    match validate_query_buffers(usize::MAX, 2, 1).expect_err("the product overflows") {
        SceneError::QueryCapacity {
            field,
            value,
            maximum,
        } => {
            assert_eq!(field, "batch * horizon");
            assert_eq!(value, usize::MAX);
            assert_eq!(maximum, MAX_QUERY_STATES);
        }
        other => panic!("expected a query-capacity error, found {other:?}"),
    }
}
