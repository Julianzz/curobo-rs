// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the swept collision query and the speed metric with the committed
//! golden dump.
//!
//! `tests/expected/swept_collision.json` is produced by an independent NumPy
//! evaluation of `wp_sweep_collision_kernel.py` and `wp_speed_metric.py`
//! (`generate_expected.py`) with both broadphase rejections disabled. The Rust
//! query runs with its bounds enabled, so a sweep the bounds wrongly reject
//! shows up as a lost cost; the dump also records the bound decisions and
//! refuses to be written when a contributing sweep would have been rejected.
//!
//! The Python-oracle Franka swept suite is `blocked` under plan gate G3 because
//! it needs a CUDA host; this is the Tier 1 set the plan allows without one.

use std::path::{Path, PathBuf};

use curobo_collision::{
    Cuboid, ObstacleHandle, Scene, SceneCapacity, SceneCollision, SceneCollisionCfg, SceneError,
    Sphere, SweptCollision, SweptCollisionCfg, apply_speed_metric,
};
use curobo_types::{Quat, Se3, Tensor, Vec3};
use serde_json::Value;

/// Absolute tolerance of the fixture contract, matching the other goldens.
const ATOL: f32 = 1e-5;

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

fn dump() -> Value {
    let text = std::fs::read_to_string(expected_dir().join("swept_collision.json"))
        .expect("the committed swept dump is readable");
    serde_json::from_str(&text).expect("the swept dump is json")
}

/// Reads a JSON number as a float32 without a float64 round trip.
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

/// Flattens a JSON array of fixed-width rows, such as a gradient buffer.
fn rows(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("expected JSON rows")
        .iter()
        .flat_map(floats)
        .collect()
}

fn pose(values: &[f32]) -> Se3 {
    assert_eq!(values.len(), 7, "a pose has position and wxyz quaternion");
    let position = Vec3::from_array([values[0], values[1], values[2]])
        .expect("golden position components are finite");
    let quaternion = Quat::from_array([values[3], values[4], values[5], values[6]])
        .expect("golden quaternion components are finite")
        .normalize()
        .expect("golden quaternion is non-zero");
    Se3::from_position_quaternion(position, quaternion).expect("golden pose is a rotation")
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= ATOL,
        "{what}: actual {actual}, expected {expected}, error {error} above {ATOL}"
    );
}

struct GoldenScene {
    scene: Scene,
    handles: Vec<ObstacleHandle>,
}

fn golden_scene(case: &Value) -> GoldenScene {
    let mut scene = Scene::new(SceneCapacity {
        cuboid: 8,
        sphere: 8,
        ..SceneCapacity::default()
    });
    let mut handles = Vec::new();
    for obstacle in case["obstacles"].as_array().expect("case obstacles") {
        let placement = pose(&floats(&obstacle["pose"]));
        let name = obstacle["kind"].as_str().expect("obstacle kind");
        let handle = match name {
            "cuboid" => {
                let dims = floats(&obstacle["dims"]);
                scene
                    .add_cuboid(
                        Cuboid::new("golden", placement, [dims[0], dims[1], dims[2]])
                            .expect("golden cuboid is valid"),
                    )
                    .expect("cuboid slots are allocated")
            }
            "sphere" => scene
                .add_sphere(
                    Sphere::new(
                        "golden",
                        placement,
                        number(&obstacle["radius"], "sphere radius"),
                    )
                    .expect("golden sphere is valid"),
                )
                .expect("sphere slots are allocated"),
            other => panic!("the golden dump has an unsupported obstacle kind {other}"),
        };
        handles.push(handle);
    }
    GoldenScene { scene, handles }
}

/// `[batch, horizon, num_spheres, 4]` spheres from the nested dump.
fn spheres(case: &Value) -> (Tensor, [usize; 3]) {
    let batches = case["spheres"].as_array().expect("case spheres");
    let batch = batches.len();
    let horizon = batches[0].as_array().expect("batch").len();
    let count = batches[0][0].as_array().expect("horizon").len();
    let mut data = Vec::with_capacity(batch * horizon * count * 4);
    for b in batches {
        for h in b.as_array().expect("batch") {
            for sphere in h.as_array().expect("horizon") {
                let values = floats(sphere);
                assert_eq!(values.len(), 4, "a sphere has a center and a radius");
                data.extend_from_slice(&values);
            }
        }
    }
    let tensor = Tensor::new(&[batch, horizon, count, 4], data).expect("the spheres are a tensor");
    (tensor, [batch, horizon, count])
}

fn config(case: &Value, enable_speed_metric: bool) -> SweptCollisionCfg {
    SweptCollisionCfg {
        weight: number(&case["weight"], "weight"),
        activation_distance: number(&case["activation_distance"], "activation distance"),
        sum_distance: case["sum_distance"].as_bool().expect("sum_distance"),
        overwrite_output: true,
        enable_speed_metric,
    }
}

fn run(case: &Value, enable_speed_metric: bool) -> (SweptCollision, [usize; 3]) {
    let golden = golden_scene(case);
    let (spheres, shape) = spheres(case);
    let mut query = SweptCollision::new(config(case, enable_speed_metric))
        .expect("the swept configuration is valid");
    query
        .forward(&golden.scene, &spheres, number(&case["dt"], "dt"))
        .expect("the golden spheres match the buffer shape");
    (query, shape)
}

fn expected_cost(case: &Value, state: usize, sphere: usize, shape: [usize; 3]) -> f32 {
    let [_, _, count] = shape;
    let values = floats(&case["distance"]);
    if case["sum_distance"].as_bool().expect("sum_distance") {
        values[state]
    } else {
        values[state * count + sphere]
    }
}

#[test]
fn swept_golden_cases_match_the_unfiltered_dump() {
    let dump = dump();
    assert_eq!(
        dump["sweep_steps"].as_u64().expect("sweep steps") as usize,
        curobo_collision::SWEEP_STEPS
    );
    let cases = dump["cases"].as_array().expect("golden cases");
    assert!(!cases.is_empty(), "the golden dump has cases");
    let mut compared = 0usize;
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let speed_metric = case["enable_speed_metric"]
            .as_bool()
            .expect("enable_speed_metric");
        let (query, shape) = run(case, speed_metric);
        let [batch, horizon, count] = shape;
        let expected_gradient = rows(&case["gradient"]);
        assert_eq!(
            expected_gradient.len(),
            batch * horizon * count * 4,
            "{name}: gradient row count"
        );
        for state in 0..batch * horizon {
            for sphere in 0..count {
                let actual = if case["sum_distance"].as_bool().expect("sum_distance") {
                    query
                        .distance()
                        .get(&[state / horizon, state % horizon])
                        .expect("summed state")
                } else {
                    query
                        .distance()
                        .get(&[state / horizon, state % horizon, sphere])
                        .expect("per-sphere state")
                };
                let expected = expected_cost(case, state, sphere, shape);
                assert_close(
                    actual,
                    expected,
                    &format!("{name} state {state} sphere {sphere}"),
                );
                for axis in 0..4 {
                    let actual = query
                        .gradient()
                        .get(&[state / horizon, state % horizon, sphere, axis])
                        .expect("gradient component");
                    let expected = expected_gradient[(state * count + sphere) * 4 + axis];
                    assert_close(
                        actual,
                        expected,
                        &format!("{name} state {state} sphere {sphere} gradient {axis}"),
                    );
                }
                compared += 1;
            }
        }
    }
    assert!(
        compared >= 61,
        "only {compared} swept sphere states were compared"
    );
}

#[test]
fn swept_golden_bounds_never_hide_a_contributing_sweep() {
    let dump = dump();
    let cases = dump["cases"].as_array().expect("golden cases");
    let mut checked = 0usize;
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        assert_eq!(
            case["bound_rejected_colliding_pairs"]
                .as_u64()
                .expect("bound_rejected_colliding_pairs"),
            0,
            "{name}: the dump records a contributing sweep the bounds reject"
        );
        let golden = golden_scene(case);
        let (spheres, [batch, horizon, count]) = spheres(case);
        let data = spheres.data();
        let dt = number(&case["dt"], "dt");
        let mut per_sphere = config(case, false);
        per_sphere.sum_distance = false;
        let mut query = SweptCollision::new(per_sphere).expect("the swept configuration is valid");
        query
            .forward(&golden.scene, &spheres, dt)
            .expect("the golden spheres match the buffer shape");
        let eta = number(&case["activation_distance"], "activation distance");
        for b in 0..batch {
            for h in 0..horizon {
                let state = b * horizon + h;
                let index = |state: usize, sphere: usize| (state * count + sphere) * 4;
                let center = |offset: usize| {
                    Vec3::from_array([data[offset], data[offset + 1], data[offset + 2]])
                        .expect("golden center is finite")
                };
                for sphere in 0..count {
                    let cost = query
                        .distance()
                        .get(&[b, h, sphere])
                        .expect("per-sphere cost");
                    if cost <= 0.0 {
                        continue;
                    }
                    let current = center(index(state, sphere));
                    let previous = if h > 0 {
                        center(index(state, sphere) - count * 4)
                    } else {
                        current
                    };
                    let following = if h + 1 < horizon {
                        center(index(state, sphere) + count * 4)
                    } else {
                        current
                    };
                    let radius = data[index(state, sphere) + 3] + eta;
                    let kept = golden.handles.iter().any(|&handle| {
                        !golden
                            .scene
                            .swept_sphere_outside(handle, previous, current, following, radius)
                            .expect("the golden obstacle is live")
                    });
                    assert!(
                        kept,
                        "{name} state {state} sphere {sphere}: every obstacle bound rejects a \
                         sweep that contributes cost"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "no contributing sweep exercised a bound");
}

#[test]
fn swept_golden_high_speed_step_escapes_a_single_sample_aabb() {
    let dump = dump();
    let case = dump["cases"]
        .as_array()
        .expect("golden cases")
        .iter()
        .find(|case| case["name"].as_str() == Some("high_speed_step"))
        .expect("the high-speed case is committed");
    let golden = golden_scene(case);
    let (spheres, [_, horizon, count]) = spheres(case);
    let mut query =
        SweptCollision::new(config(case, false)).expect("the swept configuration is valid");
    query
        .forward(&golden.scene, &spheres, number(&case["dt"], "dt"))
        .expect("the golden spheres match the buffer shape");
    let data = spheres.data();
    let middle = 1usize;
    let offset = (middle * count) * 4;
    let current = Vec3::from_array([data[offset], data[offset + 1], data[offset + 2]])
        .expect("the middle center is finite");
    let radius = data[offset + 3];
    assert_eq!(horizon, 3, "the case has one interior state");

    let swept_cost = query
        .distance()
        .get(&[0, middle, 0])
        .expect("the middle swept cost");
    assert!(
        swept_cost > 0.0,
        "a step that crosses the box reports {swept_cost}"
    );

    let half = 0.5f32;
    let outside_naive = (current.x().abs() - half) > radius
        || (current.y().abs() - half) > radius
        || (current.z().abs() - half) > radius;
    assert!(
        outside_naive,
        "the current sample's own AABB overlaps the box, so the case proves nothing"
    );

    let mut discrete = SceneCollision::new(SceneCollisionCfg {
        weight: 1.0,
        activation_distance: number(&case["activation_distance"], "activation distance"),
        sum_distance: false,
        overwrite_output: true,
    })
    .expect("the discrete configuration is valid");
    let middle_only = {
        let mut rows = Vec::with_capacity(4);
        rows.extend_from_slice(&data[offset..offset + 4]);
        Tensor::new(&[1, 1, 1, 4], rows).expect("one sphere is a tensor")
    };
    discrete
        .forward(&golden.scene, &middle_only)
        .expect("one sphere matches the discrete shape");
    assert_close(
        discrete
            .distance()
            .get(&[0, 0, 0])
            .expect("the pointwise cost"),
        0.0,
        "the discrete query misses the crossing sample",
    );
    assert!(
        !golden
            .scene
            .swept_sphere_outside(
                golden.handles[0],
                Vec3::new(-0.3, 0.0, 0.0).expect("the previous center is finite"),
                current,
                Vec3::new(2.7, 0.0, 0.0).expect("the following center is finite"),
                radius,
            )
            .expect("the box is live"),
        "the swept bound keeps the crossing step"
    );
}

#[test]
fn swept_golden_speed_metric_post_pass_matches_the_fused_query() {
    let dump = dump();
    let cases = dump["cases"].as_array().expect("golden cases");
    let mut compared = 0usize;
    for case in cases {
        if !case["enable_speed_metric"]
            .as_bool()
            .expect("enable_speed_metric")
        {
            continue;
        }
        let name = case["name"].as_str().expect("case name");
        let golden = golden_scene(case);
        let (spheres, [batch, horizon, count]) = spheres(case);
        let dt = number(&case["dt"], "dt");
        let mut per_sphere = config(case, true);
        per_sphere.sum_distance = false;
        let mut fused = SweptCollision::new(per_sphere).expect("the fused configuration is valid");
        fused
            .forward(&golden.scene, &spheres, dt)
            .expect("the golden spheres match the buffer shape");
        let mut post_cfg = config(case, false);
        post_cfg.sum_distance = false;
        let mut post = SweptCollision::new(post_cfg).expect("the swept configuration is valid");
        post.forward(&golden.scene, &spheres, dt)
            .expect("the golden spheres match the buffer shape");
        let without_metric = floats(&case["distance_without_metric"]);
        for state in 0..batch * horizon {
            let (b, h) = (state / horizon, state % horizon);
            for sphere in 0..count {
                assert_close(
                    post.distance()
                        .get(&[b, h, sphere])
                        .expect("per-sphere cost"),
                    without_metric[state * count + sphere],
                    &format!("{name} state {state} sphere {sphere} unfiltered swept cost"),
                );
            }
        }
        let mut distance = post.distance().clone();
        let mut gradient = post.gradient().clone();
        apply_speed_metric(&spheres, dt, &mut distance, &mut gradient)
            .expect("the accumulated buffers match the sphere shape");
        for state in 0..batch * horizon {
            let (b, h) = (state / horizon, state % horizon);
            for sphere in 0..count {
                assert_close(
                    distance.get(&[b, h, sphere]).expect("per-sphere cost"),
                    fused
                        .distance()
                        .get(&[b, h, sphere])
                        .expect("per-sphere cost"),
                    &format!("{name} state {state} sphere {sphere} post-pass cost"),
                );
                for axis in 0..4 {
                    assert_close(
                        gradient.get(&[b, h, sphere, axis]).expect("gradient"),
                        fused
                            .gradient()
                            .get(&[b, h, sphere, axis])
                            .expect("gradient"),
                        &format!("{name} state {state} sphere {sphere} post-pass gradient"),
                    );
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "no speed-metric case was compared");
}

#[test]
fn swept_golden_reports_typed_errors() {
    let mut scene = Scene::new(SceneCapacity::default());
    scene
        .add_cuboid(Cuboid::new("box", Se3::IDENTITY, [1.0, 1.0, 1.0]).expect("the box is valid"))
        .expect("cuboid slots are allocated");
    let mut query = SweptCollision::new(SweptCollisionCfg::default())
        .expect("the default swept configuration is valid");

    let flat = Tensor::new(&[2, 4], vec![0.0; 8]).expect("a flat tensor");
    let error = query
        .forward(&scene, &flat, 0.1)
        .expect_err("a rank-2 tensor is not a sphere trajectory");
    assert!(matches!(error, SceneError::TensorShape { .. }));

    let mut values = vec![0.0f32; 4];
    values[3] = f32::NAN;
    let non_finite = Tensor::new(&[1, 1, 1, 4], values).expect("the shape is a sphere tensor");
    let error = query
        .forward(&scene, &non_finite, 0.1)
        .expect_err("a NaN sphere is rejected");
    assert!(matches!(error, SceneError::NonFinite { .. }));

    let ok = Tensor::new(&[1, 1, 1, 4], vec![2.0, 0.0, 0.0, 0.05]).expect("one sphere");
    let error = query
        .forward(&scene, &ok, f32::INFINITY)
        .expect_err("an infinite timestep is rejected");
    assert!(matches!(error, SceneError::NonFinite { .. }));

    assert!(matches!(
        SweptCollision::new(SweptCollisionCfg {
            weight: f32::NAN,
            ..SweptCollisionCfg::default()
        })
        .expect_err("a NaN weight is rejected"),
        SceneError::NonFinite { .. }
    ));
    assert!(matches!(
        SweptCollision::new(SweptCollisionCfg {
            activation_distance: -0.1,
            ..SweptCollisionCfg::default()
        })
        .expect_err("a negative activation distance is rejected"),
        SceneError::OutOfRange { .. }
    ));

    query
        .forward(&scene, &ok, 0.1)
        .expect("one sphere matches the buffer shape");
    let mut distance = Tensor::zeros(&[1, 1, 2]).expect("a mismatched distance buffer");
    let mut gradient = Tensor::zeros(&[1, 1, 1, 4]).expect("one gradient row");
    let error = apply_speed_metric(&ok, 0.1, &mut distance, &mut gradient)
        .expect_err("two costs for one sphere are rejected");
    assert!(matches!(error, SceneError::TensorShape { .. }));

    let negative = query_middle(&scene, &ok, -1.0);
    let epsilon = query_middle(&scene, &ok, 1e-6);
    assert_eq!(
        negative, epsilon,
        "a negative timestep clamps to the 1e-6 metric floor"
    );
}

#[test]
fn swept_golden_accumulating_query_adds_to_the_buffer() {
    let dump = dump();
    let case = dump["cases"]
        .as_array()
        .expect("golden cases")
        .first()
        .expect("the golden dump has cases");
    let golden = golden_scene(case);
    let (spheres, [_, _, count]) = spheres(case);
    let dt = number(&case["dt"], "dt");
    let mut config = config(case, false);
    config.overwrite_output = false;
    let mut query = SweptCollision::new(config).expect("the swept configuration is valid");
    let mut replacement = SweptCollision::new({
        let mut config = config;
        config.overwrite_output = true;
        config
    })
    .expect("the swept configuration is valid");
    replacement
        .forward(&golden.scene, &spheres, dt)
        .expect("the golden spheres match the buffer shape");
    query
        .forward(&golden.scene, &spheres, dt)
        .expect("the golden spheres match the buffer shape");
    for sphere in 0..count {
        assert_close(
            query.distance().get(&[0, 3, sphere]).expect("one cost"),
            replacement
                .distance()
                .get(&[0, 3, sphere])
                .expect("one cost"),
            &format!("sphere {sphere} first accumulation"),
        );
    }
    query
        .forward(&golden.scene, &spheres, dt)
        .expect("the golden spheres match the buffer shape");
    for sphere in 0..count {
        let once = replacement
            .distance()
            .get(&[0, 3, sphere])
            .expect("one cost");
        assert_close(
            query.distance().get(&[0, 3, sphere]).expect("one cost"),
            2.0 * once,
            &format!("sphere {sphere} second accumulation"),
        );
    }
}

fn query_middle(scene: &Scene, spheres: &Tensor, dt: f32) -> f32 {
    let mut query =
        SweptCollision::new(SweptCollisionCfg::default()).expect("the default configuration");
    query
        .forward(scene, spheres, dt)
        .expect("one sphere matches the buffer shape");
    query.distance().get(&[0, 0, 0]).expect("one cost")
}
