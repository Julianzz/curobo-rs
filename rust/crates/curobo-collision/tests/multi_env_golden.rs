// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares multi-environment scene state and the MorphIt fitter with the
//! committed NumPy expectations.
//!
//! `tests/expected/multi_env.json` is produced by `generate_expected.py`: two
//! environments with independent cuboids and one shared sphere set, whose
//! per-sphere collision cost and gradient are evaluated analytically in NumPy
//! from the box SDF and the activation band. The test updates env 0 alone and
//! checks that only the batch row naming env 0 moves.
//!
//! `tests/expected/morphit.json` is the same generator's independent
//! implementation of the MorphIt objective (checked there against a central
//! difference), the Adam training loop, the deterministic sample sets, and the
//! metric evaluation. The Rust fit is compared on its sphere set, its loss
//! trace, and its reported coverage/protrusion metrics.

use std::path::{Path, PathBuf};

use curobo_collision::{
    AttachmentManager, Cuboid, MeshError, MorphItConfig, MorphItError, MorphItLossWeights,
    MorphItWarning, MultiEnvScene, ObstacleType, SceneCapacity, SceneCollision, SceneCollisionCfg,
    SceneError, SphereFitConfig, SphereFitMetricCfg, TriangleMesh, estimate_sphere_count,
    morphit_loss_and_gradient, morphit_sphere_fit,
};
use curobo_types::{Quat, Se3, Tensor, Vec3};
use serde_json::Value;

/// Distance and gradient tolerance of the analytic collision comparison.
const SCENE_ATOL: f32 = 1e-5;

/// Absolute tolerance of a loss term, whose scale is `O(1e-2)`.
const LOSS_ATOL: f32 = 1e-5;

/// Relative tolerance of a gradient component, whose scale is `O(10)`.
const GRADIENT_RTOL: f32 = 2e-3;

/// Absolute tolerance of a fitted centre or radius, in meters.
const SPHERE_ATOL: f32 = 1e-3;

/// Absolute tolerance of a coverage or protrusion fraction.
const FRACTION_ATOL: f32 = 0.05;

/// Absolute tolerance of a gap or protrusion distance, in meters.
const DISTANCE_ATOL: f32 = 5e-3;

/// Absolute tolerance of the volume ratio.
const RATIO_ATOL: f32 = 0.02;

/// Relative error the generator's own finite-difference check must stay under.
const ORACLE_SELF_CHECK: f32 = 1e-6;

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn dump(name: &str) -> Value {
    let text = std::fs::read_to_string(expected_dir().join(name))
        .unwrap_or_else(|error| panic!("the committed {name} dump is readable: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{name} is json: {error}"))
}

/// Reads a JSON number as float32 without a float64 round trip.
fn number(value: &Value, what: &str) -> f32 {
    assert!(value.is_number(), "{what} is a JSON number, found {value}");
    value
        .to_string()
        .parse::<f32>()
        .unwrap_or_else(|error| panic!("{what} {value} parses as float32: {error}"))
}

fn count(value: &Value, what: &str) -> usize {
    let parsed = number(value, what);
    assert!(
        parsed >= 0.0 && parsed.fract() == 0.0,
        "{what} is a non-negative integer, found {value}"
    );
    parsed as usize
}

fn floats(value: &Value, what: &str) -> Vec<f32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what} is a JSON array"))
        .iter()
        .map(|entry| number(entry, what))
        .collect()
}

fn flat_rows(value: &Value, what: &str) -> Vec<f32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what} is a JSON array"))
        .iter()
        .flat_map(|row| floats(row, what))
        .collect()
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value
        .get(name)
        .unwrap_or_else(|| panic!("the dump has a `{name}` field"))
}

fn assert_close(actual: f32, expected: f32, atol: f32, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= atol,
        "{what}: actual {actual}, expected {expected}, error {error} above {atol}"
    );
}

fn assert_relative(actual: f32, expected: f32, rtol: f32, what: &str) {
    let error = (actual - expected).abs();
    let tolerance = rtol * expected.abs().max(1.0);
    assert!(
        error <= tolerance,
        "{what}: actual {actual}, expected {expected}, error {error} above {tolerance}"
    );
}

fn mesh(fixture: &str) -> TriangleMesh {
    TriangleMesh::from_obj_file(fixtures_dir().join(fixture))
        .unwrap_or_else(|error: MeshError| panic!("the {fixture} fixture loads: {error}"))
}

fn pose(values: &[f32]) -> Se3 {
    let quaternion = Quat::from_array([values[3], values[4], values[5], values[6]])
        .expect("the dump quaternion is finite")
        .normalize()
        .expect("the dump quaternion is non-zero");
    Se3::from_position_quaternion(
        Vec3::from_array([values[0], values[1], values[2]]).expect("the dump pose is finite"),
        quaternion,
    )
    .expect("the dump pose is a rotation")
}

fn sphere_tensor(spheres: &[f32], batch: usize) -> Tensor {
    let per_row = spheres.len();
    let mut data = Vec::with_capacity(per_row * batch);
    for _ in 0..batch {
        data.extend_from_slice(spheres);
    }
    Tensor::new(&[batch, 1, per_row / 4, 4], data).expect("the sphere tensor is well shaped")
}

fn assert_row(actual: &SceneCollision, expected: &Value, row: usize, what: &str) {
    let count = expected
        .get("distance")
        .and_then(Value::as_array)
        .expect("the dump row has distances")
        .len();
    for sphere in 0..count {
        let expected_distance = number(
            &field(expected, "distance").as_array().unwrap()[sphere],
            what,
        );
        let actual_distance = actual.distance().data()[row * count + sphere];
        assert_close(
            actual_distance,
            expected_distance,
            SCENE_ATOL,
            &format!("{what} distance row {row} sphere {sphere}"),
        );
        let gradient = field(expected, "gradient").as_array().unwrap()[sphere]
            .as_array()
            .expect("the dump gradient is a matrix");
        for (axis, entry) in gradient.iter().enumerate() {
            let expected_value = number(entry, what);
            let actual_value = actual.gradient().data()[(row * count + sphere) * 4 + axis];
            assert_close(
                actual_value,
                expected_value,
                SCENE_ATOL,
                &format!("{what} gradient row {row} sphere {sphere} axis {axis}"),
            );
        }
    }
}

fn morphit_config(config: &Value) -> MorphItConfig {
    let weights = field(config, "loss_weights");
    MorphItConfig {
        num_spheres: count(field(config, "num_spheres"), "num_spheres"),
        iterations: count(field(config, "iterations"), "iterations"),
        center_lr: number(field(config, "center_lr"), "center_lr"),
        radius_lr: number(field(config, "radius_lr"), "radius_lr"),
        grad_clip_norm: number(field(config, "grad_clip_norm"), "grad_clip_norm"),
        loss_weights: MorphItLossWeights {
            coverage: number(field(weights, "coverage"), "coverage weight"),
            protrusion: number(field(weights, "protrusion"), "protrusion weight"),
            tangency: number(field(weights, "tangency"), "tangency weight"),
            overlap: number(field(weights, "overlap"), "overlap weight"),
            protrusion_samples: count(field(weights, "protrusion_samples"), "protrusion_samples"),
        },
        density_control_interval: count(
            field(config, "density_control_interval"),
            "density_control_interval",
        ),
        radius_threshold_ratio: number(
            field(config, "radius_threshold_ratio"),
            "radius_threshold_ratio",
        ),
        coverage_threshold_ratio: number(
            field(config, "coverage_threshold_ratio"),
            "coverage_threshold_ratio",
        ),
        max_spheres: count(field(config, "max_spheres"), "max_spheres"),
        interior_samples: count(field(config, "interior_samples"), "interior_samples"),
        metrics: SphereFitMetricCfg {
            interior_samples: count(
                field(field(config, "metrics"), "interior_samples"),
                "metric interior_samples",
            ),
            surface_samples: count(
                field(field(config, "metrics"), "surface_samples"),
                "metric surface_samples",
            ),
            sphere_surface_samples: count(
                field(field(config, "metrics"), "sphere_surface_samples"),
                "metric sphere_surface_samples",
            ),
        },
    }
}

fn spheres_from(case: &Value) -> (Vec<[f32; 3]>, Vec<f32>) {
    let entries = field(case, "spheres").as_array().expect("spheres are rows");
    let mut centers = Vec::with_capacity(entries.len());
    let mut radii = Vec::with_capacity(entries.len());
    for entry in entries {
        let values = floats(entry, "sphere");
        centers.push([values[0], values[1], values[2]]);
        radii.push(values[3]);
    }
    (centers, radii)
}

#[test]
fn multi_env_golden_independent_updates_change_only_their_environment() {
    let text = dump("multi_env.json");
    let capacity = SceneCapacity {
        cuboid: 2,
        ..SceneCapacity::default()
    };
    let mut scene = MultiEnvScene::new(capacity, 2).expect("two environments allocate");
    assert_eq!(scene.num_envs(), 2);

    let env0 = field(&text, "env0");
    let env1 = field(&text, "env1");
    for (env, name) in [(env0, "env0"), (env1, "env1")] {
        let dims = floats(field(env, "dims"), name);
        let cuboid = Cuboid::new(
            name,
            pose(&floats(field(env, "pose"), name)),
            [dims[0], dims[1], dims[2]],
        )
        .expect("the dump cuboid is valid");
        scene
            .add_cuboid(if name == "env0" { 0 } else { 1 }, cuboid)
            .expect("the environment has cuboid capacity");
    }
    assert_eq!(scene.count(0, ObstacleType::Cuboid).unwrap(), 1);
    assert_eq!(scene.count(1, ObstacleType::Cuboid).unwrap(), 1);

    let spheres = sphere_tensor(&flat_rows(field(&text, "spheres"), "spheres"), 2);
    let cfg = field(&text, "cfg");
    let mut query = SceneCollision::new(SceneCollisionCfg {
        weight: number(field(cfg, "weight"), "weight"),
        activation_distance: number(field(cfg, "activation_distance"), "activation_distance"),
        sum_distance: false,
        overwrite_output: true,
    })
    .expect("the collision configuration is valid");

    query
        .forward_multi_env(&scene, &spheres, &[0, 1])
        .expect("both environments are in range");
    assert_row(&query, field(env0, "rows"), 0, "env0");
    assert_row(&query, field(env1, "rows"), 1, "env1");

    let before_env0 = query.distance().data()[..5].to_vec();
    let before_env1 = query.distance().data()[5..10].to_vec();
    let differ = before_env0
        .iter()
        .zip(&before_env1)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    assert!(
        differ > 0.01,
        "the two environments hold different obstacles, so their rows differ by {differ}"
    );

    let moved = pose(&floats(field(&text, "moved_env0_pose"), "moved_env0_pose"));
    let env0_handle = scene
        .nearest(0, Vec3::ZERO)
        .unwrap()
        .expect("env0 holds an obstacle")
        .0;
    scene
        .update_pose(0, env0_handle, moved)
        .expect("env0 owns the handle");
    query
        .forward_multi_env(&scene, &spheres, &[0, 1])
        .expect("both environments are still in range");
    assert_row(&query, field(&text, "moved_env0_rows"), 0, "moved env0");
    assert_row(&query, field(env1, "rows"), 1, "unchanged env1");
    assert_eq!(
        &query.distance().data()[5..10],
        before_env1.as_slice(),
        "moving env0's obstacle leaves env1's row bit-identical"
    );
    assert_ne!(
        &query.distance().data()[..5],
        before_env0.as_slice(),
        "moving env0's obstacle changes env0's row"
    );
}

#[test]
fn multi_env_golden_out_of_range_environment_is_a_typed_error() {
    let text = dump("multi_env.json");
    let capacity = SceneCapacity {
        cuboid: 1,
        ..SceneCapacity::default()
    };
    let mut scene = MultiEnvScene::new(capacity, 2).expect("two environments allocate");
    let dimensions = floats(field(field(&text, "env0"), "dims"), "dims");
    let cuboid = Cuboid::new(
        "table",
        Se3::IDENTITY,
        [dimensions[0], dimensions[1], dimensions[2]],
    )
    .expect("the dump cuboid is valid");
    let handle = scene.add_cuboid(0, cuboid).expect("env0 has capacity");

    let error = match scene.env(2) {
        Ok(_) => panic!("env 2 is out of range"),
        Err(error) => error,
    };
    assert!(
        matches!(
            error,
            SceneError::EnvIndex {
                env: 2,
                num_envs: 2
            }
        ),
        "expected EnvIndex {{ env: 2, num_envs: 2 }}, found {error:?}"
    );
    let error = scene
        .add_cuboid(
            2,
            Cuboid::new("late", Se3::IDENTITY, [0.1, 0.1, 0.1]).unwrap(),
        )
        .expect_err("env 2 is out of range");
    assert!(matches!(
        error,
        SceneError::EnvIndex {
            env: 2,
            num_envs: 2
        }
    ));
    let error = scene
        .signed_distance(2, handle, Vec3::ZERO)
        .expect_err("env 2 is out of range");
    assert!(matches!(
        error,
        SceneError::EnvIndex {
            env: 2,
            num_envs: 2
        }
    ));

    let spheres = sphere_tensor(&flat_rows(field(&text, "spheres"), "spheres"), 2);
    let mut query = SceneCollision::new(SceneCollisionCfg::default()).expect("default config");
    let error = query
        .forward_multi_env(&scene, &spheres, &[0, 2])
        .expect_err("env 2 is out of range");
    assert!(
        matches!(
            error,
            SceneError::EnvIndex {
                env: 2,
                num_envs: 2
            }
        ),
        "expected EnvIndex from the batch query, found {error:?}"
    );
    assert!(
        query.distance().shape() == [1, 1, 1],
        "an invalid environment index leaves the initial empty buffers in place"
    );

    let error = query
        .forward_multi_env(&scene, &spheres, &[0])
        .expect_err("the index list must cover the batch");
    assert!(
        matches!(
            error,
            SceneError::TensorShape {
                what: "env_query_idx",
                ..
            }
        ),
        "expected a TensorShape error for the index list, found {error:?}"
    );

    let error = match MultiEnvScene::new(capacity, 0) {
        Ok(_) => panic!("an empty scene is rejected"),
        Err(error) => error,
    };
    assert!(matches!(error, SceneError::EnvCount { num_envs: 0 }));

    let error = scene
        .is_obstacle_enabled(1, handle)
        .expect_err("env 0's handle is not env 1's");
    assert!(
        matches!(error, SceneError::UnknownObstacle { .. }),
        "a foreign environment's handle is unknown, found {error:?}"
    );
}

#[test]
fn multi_env_golden_morphit_objective_matches_the_numpy_dump() {
    let text = dump("morphit.json");
    let self_check = field(&text, "gradient_self_check");
    for (name, value) in self_check.as_object().expect("self-check is an object") {
        for key in ["center_max_relative_error", "radius_max_relative_error"] {
            let error = number(field(value, key), key);
            assert!(
                error < ORACLE_SELF_CHECK,
                "the NumPy oracle's own finite-difference check for {name}.{key} is {error}"
            );
        }
    }

    for case in field(&text, "objective_cases")
        .as_array()
        .expect("objective cases are rows")
    {
        let name = case
            .get("name")
            .and_then(Value::as_str)
            .expect("a case name");
        let mesh = mesh(
            case.get("fixture")
                .and_then(Value::as_str)
                .expect("a fixture"),
        );
        let centers = field(case, "centers")
            .as_array()
            .expect("centers are rows")
            .iter()
            .map(|row| {
                let values = floats(row, "center");
                [values[0], values[1], values[2]]
            })
            .collect::<Vec<_>>();
        let radii = floats(field(case, "radii"), "radii");
        let cfg = MorphItConfig {
            loss_weights: MorphItLossWeights {
                protrusion_samples: count(field(case, "protrusion_samples"), "protrusion_samples"),
                ..MorphItLossWeights::default()
            },
            interior_samples: count(field(case, "interior_samples"), "interior_samples"),
            ..MorphItConfig::default()
        };
        let objective = morphit_loss_and_gradient(&mesh, &centers, &radii, &cfg)
            .unwrap_or_else(|error| panic!("the {name} objective evaluates: {error}"));

        let expected_losses = field(case, "losses");
        for (term, actual, expected) in [
            (
                "coverage",
                objective.losses.coverage,
                number(field(expected_losses, "coverage"), "coverage"),
            ),
            (
                "protrusion",
                objective.losses.protrusion,
                number(field(expected_losses, "protrusion"), "protrusion"),
            ),
            (
                "tangency",
                objective.losses.tangency,
                number(field(expected_losses, "tangency"), "tangency"),
            ),
            (
                "overlap",
                objective.losses.overlap,
                number(field(expected_losses, "overlap"), "overlap"),
            ),
        ] {
            assert_close(actual, expected, LOSS_ATOL, &format!("{name} {term} loss"));
        }

        let expected_centers = field(case, "center_gradient")
            .as_array()
            .expect("center gradients are rows");
        for (sphere, expected_row) in expected_centers.iter().enumerate() {
            let expected_values = floats(expected_row, "center gradient");
            for (axis, expected) in expected_values.iter().enumerate() {
                assert_relative(
                    objective.center_gradient[sphere][axis],
                    *expected,
                    GRADIENT_RTOL,
                    &format!("{name} center gradient {sphere} axis {axis}"),
                );
            }
        }
        let expected_radii = floats(field(case, "radius_gradient"), "radius gradient");
        for (sphere, expected) in expected_radii.iter().enumerate() {
            assert_relative(
                objective.radius_gradient[sphere],
                *expected,
                GRADIENT_RTOL,
                &format!("{name} radius gradient {sphere}"),
            );
        }
    }
}

#[test]
fn multi_env_golden_morphit_fit_matches_the_dump() {
    let text = dump("morphit.json");
    for case in field(&text, "fit_cases")
        .as_array()
        .expect("fit cases are rows")
    {
        let name = case
            .get("name")
            .and_then(Value::as_str)
            .expect("a case name");
        let mesh = mesh(
            case.get("fixture")
                .and_then(Value::as_str)
                .expect("a fixture"),
        );
        let cfg = morphit_config(field(case, "config"));
        let result = morphit_sphere_fit(&mesh, &cfg)
            .unwrap_or_else(|error| panic!("the {name} fit runs: {error}"));

        let (expected_centers, expected_radii) = spheres_from(case);
        assert_eq!(
            result.spheres.len(),
            expected_centers.len(),
            "{name} keeps the oracle's sphere count"
        );
        for (sphere_index, sphere) in result.spheres.iter().enumerate() {
            let center = expected_centers[sphere_index];
            let radius = expected_radii[sphere_index];
            for (axis, expected) in center.iter().enumerate() {
                assert_close(
                    sphere.center[axis],
                    *expected,
                    SPHERE_ATOL,
                    &format!("{name} sphere {sphere_index} center axis {axis}"),
                );
            }
            assert_close(
                sphere.radius,
                radius,
                SPHERE_ATOL,
                &format!("{name} sphere {sphere_index} radius"),
            );
        }

        let expected_losses = field(case, "losses")
            .as_array()
            .expect("the oracle records a loss trace");
        assert_eq!(
            result.losses.len(),
            expected_losses.len(),
            "{name} records one loss entry per iteration"
        );
        for (iteration, expected) in expected_losses.iter().enumerate() {
            let actual = result.losses[iteration];
            assert_close(
                actual.coverage,
                number(field(expected, "coverage"), "coverage"),
                LOSS_ATOL.max(1e-3 * number(field(expected, "coverage"), "coverage").abs()),
                &format!("{name} iteration {iteration} coverage"),
            );
            assert_close(
                actual.protrusion,
                number(field(expected, "protrusion"), "protrusion"),
                LOSS_ATOL,
                &format!("{name} iteration {iteration} protrusion"),
            );
            assert_close(
                actual.overlap,
                number(field(expected, "overlap"), "overlap"),
                LOSS_ATOL,
                &format!("{name} iteration {iteration} overlap"),
            );
        }

        let expected_metrics = field(case, "metrics");
        assert_eq!(
            result.metrics.num_spheres,
            count(field(expected_metrics, "num_spheres"), "num_spheres")
        );
        assert_close(
            result.metrics.coverage,
            number(field(expected_metrics, "coverage"), "coverage"),
            FRACTION_ATOL,
            &format!("{name} coverage metric"),
        );
        assert_close(
            result.metrics.protrusion,
            number(field(expected_metrics, "protrusion"), "protrusion"),
            FRACTION_ATOL,
            &format!("{name} protrusion metric"),
        );
        assert_close(
            result.metrics.surface_gap_mean,
            number(
                field(expected_metrics, "surface_gap_mean"),
                "surface_gap_mean",
            ),
            DISTANCE_ATOL,
            &format!("{name} surface gap mean"),
        );
        assert_close(
            result.metrics.protrusion_dist_mean,
            number(
                field(expected_metrics, "protrusion_dist_mean"),
                "protrusion_dist_mean",
            ),
            DISTANCE_ATOL,
            &format!("{name} protrusion distance mean"),
        );
        assert_close(
            result.metrics.volume_ratio,
            number(field(expected_metrics, "volume_ratio"), "volume_ratio"),
            RATIO_ATOL,
            &format!("{name} volume ratio"),
        );

        let watertight = case
            .get("watertight")
            .and_then(Value::as_bool)
            .expect("the dump records watertight");
        if watertight {
            assert!(
                result.warnings.is_empty(),
                "{name} is watertight and reports no warning"
            );
        } else {
            assert_eq!(
                result.warnings,
                vec![MorphItWarning::NotWatertight],
                "{name} is a triangle soup and reports the documented warning"
            );
        }
    }
}

#[test]
fn multi_env_golden_non_watertight_mesh_warns_and_falls_back_to_bounding_volume() {
    let finger = mesh("franka_finger.obj");
    assert!(
        !finger.is_watertight(),
        "the Franka finger fixture is an open collision shell"
    );
    let cfg = MorphItConfig {
        num_spheres: 4,
        iterations: 3,
        interior_samples: 32,
        loss_weights: MorphItLossWeights {
            protrusion_samples: 8,
            ..MorphItLossWeights::default()
        },
        metrics: SphereFitMetricCfg {
            interior_samples: 64,
            surface_samples: 32,
            sphere_surface_samples: 16,
        },
        ..MorphItConfig::default()
    };
    let result = morphit_sphere_fit(&finger, &cfg).expect("a triangle soup is still fitted");
    assert_eq!(result.warnings, vec![MorphItWarning::NotWatertight]);

    let [lower, upper] = finger.bounds();
    let bounding_volume = (upper[0] - lower[0]) * (upper[1] - lower[1]) * (upper[2] - lower[2]);
    assert!(
        bounding_volume > 0.0,
        "the fixture has a positive bounding volume"
    );
    let mut sphere_volume = 0.0f32;
    for sphere in &result.spheres {
        sphere_volume += sphere.radius * sphere.radius * sphere.radius;
    }
    sphere_volume *= 4.0 / 3.0 * std::f32::consts::PI;
    assert_close(
        result.metrics.volume_ratio,
        sphere_volume / bounding_volume,
        1e-4,
        "an open mesh's volume ratio uses the bounding-box volume",
    );
}

#[test]
fn multi_env_golden_estimate_sphere_count_matches_the_dump() {
    let text = dump("morphit.json");
    let expected = field(&text, "estimate_sphere_count");
    let cube = mesh("unit_cube.obj");
    let finger = mesh("franka_finger.obj");
    assert_eq!(
        estimate_sphere_count(&cube, 1.0),
        count(field(expected, "unit_cube"), "unit_cube count")
    );
    assert_eq!(
        estimate_sphere_count(&finger, 1.0),
        count(field(expected, "franka_finger"), "franka_finger count")
    );
    assert_eq!(
        estimate_sphere_count(&finger, 2.0),
        count(
            field(expected, "franka_finger_density_2"),
            "franka_finger density 2 count"
        )
    );
}

#[test]
fn multi_env_golden_morphit_rejects_invalid_configuration() {
    let cube = mesh("unit_cube.obj");
    let origin = [[0.0, 0.0, 0.0]];
    let radius = [0.1];

    let no_spheres = MorphItConfig {
        num_spheres: 0,
        ..MorphItConfig::default()
    };
    assert!(
        matches!(
            morphit_sphere_fit(&cube, &no_spheres),
            Err(MorphItError::NumSpheres)
        ),
        "a zero sphere count is rejected"
    );

    let negative_rate = MorphItConfig {
        center_lr: -0.1,
        ..MorphItConfig::default()
    };
    assert!(
        matches!(
            morphit_sphere_fit(&cube, &negative_rate),
            Err(MorphItError::NonNegative {
                field: "center_lr",
                ..
            })
        ),
        "a negative learning rate is rejected"
    );

    assert!(
        matches!(
            morphit_loss_and_gradient(
                &cube,
                &[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
                &radius,
                &MorphItConfig::default()
            ),
            Err(MorphItError::Length {
                centers: 2,
                radii: 1
            })
        ),
        "mismatched centre and radius counts are rejected"
    );

    assert!(
        matches!(
            morphit_loss_and_gradient(
                &cube,
                &[[f32::NAN, 0.0, 0.0]],
                &radius,
                &MorphItConfig::default()
            ),
            Err(MorphItError::NonFiniteSphere { index: 0 })
        ),
        "a non-finite sphere is rejected"
    );

    let objective = morphit_loss_and_gradient(&cube, &origin, &radius, &MorphItConfig::default())
        .expect("a valid sphere evaluates");
    assert_eq!(objective.center_gradient.len(), 1);
    assert_eq!(objective.radius_gradient.len(), 1);
}

#[test]
fn multi_env_golden_morphit_is_deterministic() {
    let cube = mesh("unit_cube.obj");
    let cfg = MorphItConfig {
        num_spheres: 6,
        iterations: 8,
        interior_samples: 48,
        density_control_interval: 4,
        max_spheres: 8,
        loss_weights: MorphItLossWeights {
            protrusion_samples: 12,
            ..MorphItLossWeights::default()
        },
        ..MorphItConfig::default()
    };
    let first = morphit_sphere_fit(&cube, &cfg).expect("the first fit runs");
    let second = morphit_sphere_fit(&cube, &cfg).expect("the second fit runs");
    assert_eq!(first.spheres, second.spheres, "the fit is deterministic");
    assert_eq!(
        first.losses, second.losses,
        "the loss trace is deterministic"
    );
}

fn franka_model() -> curobo_model::KinematicsModel {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    curobo_model::KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model builds")
}

fn attachment_translation(values: [f32; 3]) -> Se3 {
    Se3::from_position_quaternion(
        Vec3::from_array(values).expect("a translation is finite"),
        Quat::IDENTITY,
    )
    .expect("a translation is rigid")
}

/// Live (non-padding) installed spheres of one environment's attachment set.
fn live_spheres(manager: &AttachmentManager, env: usize) -> Vec<[f32; 3]> {
    manager
        .link_spheres_multi("attached_object", env)
        .expect("the attachment link and environment resolve")
        .iter()
        .filter(|sphere| sphere.radius > 0.0)
        .map(|sphere| sphere.center)
        .collect()
}

#[test]
fn multi_env_attachment_places_spheres_at_each_environment_pose() {
    // The same named obstacle sits at pose A in env 0 and pose B in env 1. One
    // fit in env 0's frame must still land at A in env 0 and at B in env 1, and
    // an explicit per-environment offset must override both.
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let capacity = SceneCapacity {
        cuboid: 2,
        ..SceneCapacity::default()
    };
    let mut scenes = MultiEnvScene::new(capacity, 2).expect("two environments exist");
    let dims = [0.2f32, 0.2f32, 0.2f32];
    let pose_a = attachment_translation([0.4, 0.0, 0.2]);
    let pose_b = attachment_translation([-0.2, 0.3, 0.6]);
    let handle_a = scenes
        .add_cuboid(
            0,
            Cuboid::new("grasp_box", pose_a, dims).expect("the box is valid"),
        )
        .expect("env 0 accepts the box");
    let handle_b = scenes
        .add_cuboid(
            1,
            Cuboid::new("grasp_box", pose_b, dims).expect("the box is valid"),
        )
        .expect("env 1 accepts the same name");
    assert_eq!(
        scenes
            .obstacle_pose(0, handle_a)
            .expect("env 0 obstacle pose"),
        pose_a
    );
    assert_eq!(
        scenes
            .obstacle_pose(1, handle_b)
            .expect("env 1 obstacle pose"),
        pose_b
    );

    let config = SphereFitConfig {
        num_spheres: 4,
        minimum_radius: 0.0,
    };
    let fitted = manager
        .attach_from_scene_multi(
            &mut scenes,
            "attached_object",
            &[&[handle_a], &[handle_b]],
            config,
            Se3::IDENTITY,
            None,
        )
        .expect("the group attaches in both environments");
    assert!(!fitted.spheres.is_empty(), "the fit finds interior spheres");

    // Both world copies are disabled in their own environment only.
    assert!(
        !scenes
            .is_obstacle_enabled(0, handle_a)
            .expect("env 0 handle")
    );
    assert!(
        !scenes
            .is_obstacle_enabled(1, handle_b)
            .expect("env 1 handle")
    );

    // The installed sets follow each environment's own obstacle pose, while the
    // fit frame itself is env 0's.
    let env0 = live_spheres(&manager, 0);
    let env1 = live_spheres(&manager, 1);
    assert_eq!(env0.len(), fitted.spheres.len());
    assert_eq!(env1.len(), fitted.spheres.len());
    assert_eq!(
        env0,
        manager
            .link_spheres("attached_object")
            .expect("the link resolves")
            .iter()
            .filter(|sphere| sphere.radius > 0.0)
            .map(|sphere| sphere.center)
            .collect::<Vec<_>>(),
        "the single-set accessor reports env 0 after a multi attachment"
    );
    for (index, sphere) in fitted.spheres.iter().enumerate() {
        let local = Vec3::from_array(sphere.center).expect("the fitted center is finite");
        let expected0 = pose_a.transform_point(local).to_array();
        let expected1 = pose_b.transform_point(local).to_array();
        for axis in 0..3 {
            assert!(
                (env0[index][axis] - expected0[axis]).abs() <= 1e-5,
                "env 0 sphere {index} axis {axis} at {:?}, expected {expected0:?}",
                env0[index]
            );
            assert!(
                (env1[index][axis] - expected1[axis]).abs() <= 1e-5,
                "env 1 sphere {index} axis {axis} at {:?}, expected {expected1:?}",
                env1[index]
            );
        }
    }

    // Explicit offsets win over both obstacle poses, one per environment.
    let offset_a = attachment_translation([0.1, -0.4, 0.7]);
    let offset_b = attachment_translation([0.5, 0.2, -0.3]);
    let refitted = manager
        .attach_from_scene_multi(
            &mut scenes,
            "attached_object",
            &[&[handle_a], &[handle_b]],
            config,
            Se3::IDENTITY,
            Some(&[offset_a, offset_b]),
        )
        .expect("explicit offsets attach in both environments");
    let env0 = live_spheres(&manager, 0);
    let env1 = live_spheres(&manager, 1);
    for (index, sphere) in refitted.spheres.iter().enumerate() {
        let local = Vec3::from_array(sphere.center).expect("the fitted center is finite");
        let expected0 = offset_a.transform_point(local).to_array();
        let expected1 = offset_b.transform_point(local).to_array();
        for axis in 0..3 {
            assert!(
                (env0[index][axis] - expected0[axis]).abs() <= 1e-5,
                "offset env 0 sphere {index} axis {axis} at {:?}, expected {expected0:?}",
                env0[index]
            );
            assert!(
                (env1[index][axis] - expected1[axis]).abs() <= 1e-5,
                "offset env 1 sphere {index} axis {axis} at {:?}, expected {expected1:?}",
                env1[index]
            );
        }
    }

    // A multi attachment is released in every environment at once.
    let outcome = manager
        .detach_multi(&mut scenes, Some("attached_object"))
        .expect("the multi attachment releases");
    assert_eq!(outcome.restored_objects, vec![handle_a, handle_b]);
    assert!(
        scenes
            .is_obstacle_enabled(0, handle_a)
            .expect("env 0 handle")
    );
    assert!(
        scenes
            .is_obstacle_enabled(1, handle_b)
            .expect("env 1 handle")
    );
}
