// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Component-level parity against the upstream Python cuRobo CUDA runtime.
//!
//! The fixture `rust/fixtures/golden/oracle/franka_kinematics.json` is exported
//! by `rust/tools/export_oracle_components.py` on an authorized CUDA host with
//! the real `curobo` package: for five fixed Franka configurations it records
//! the tool pose, tool Jacobian, and collision spheres the CUDA kernel
//! produced. This test feeds the same configurations to the Rust CPU pass and
//! asserts every component lands within the fixture's contract tolerance.
//!
//! Unlike end-to-end trajectories (whose optimizers legitimately differ), these
//! quantities share the model and the kernel layout, so a tight bound is
//! meaningful.

use std::path::{Path, PathBuf};

use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_types::{JointState, Tensor};
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fixture_path() -> PathBuf {
    root().join("rust/fixtures/golden/oracle/franka_kinematics.json")
}

fn kinematic_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(
        root().join("curobo/content/configs/robot/franka.yml"),
        root().join("curobo/content/assets"),
    )
    .expect("the Franka model builds")
}

struct Fixture {
    document: Value,
}

impl Fixture {
    fn load() -> Self {
        let text = std::fs::read_to_string(fixture_path())
            .expect("the oracle component fixture is readable");
        let document: Value = serde_json::from_str(&text).expect("the fixture is json");
        assert_eq!(
            document["schema"].as_str(),
            Some("curobo-oracle-components/1"),
            "fixture schema"
        );
        Self { document }
    }

    fn provenance(&self) -> &Value {
        &self.document["provenance"]
    }

    fn tolerance(&self, key: &str) -> f32 {
        self.document["tolerance"][key]
            .as_f64()
            .unwrap_or_else(|| panic!("fixture declares tolerance `{key}`")) as f32
    }

    fn strings(&self, key: &str) -> Vec<String> {
        self.provenance()[key]
            .as_array()
            .unwrap_or_else(|| panic!("provenance.{key} is a list"))
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .expect("provenance entry is a string")
                    .to_owned()
            })
            .collect()
    }

    fn samples(&self) -> &[Value] {
        self.document["samples"]
            .as_array()
            .expect("fixture lists samples")
    }
}

/// Reads a rectangular nested JSON array into a dense `Tensor` and its shape.
fn tensor(value: &Value) -> (Vec<usize>, Tensor) {
    fn walk(value: &Value, depth: usize, shape: &mut Vec<usize>, out: &mut Vec<f32>) {
        if let Some(items) = value.as_array() {
            if depth == shape.len() {
                shape.push(items.len());
            } else {
                assert_eq!(
                    shape[depth],
                    items.len(),
                    "fixture tensor is rectangular at depth {depth}"
                );
            }
            for item in items {
                walk(item, depth + 1, shape, out);
            }
        } else {
            assert_eq!(depth, shape.len(), "fixture tensor has uniform depth");
            out.push(value.as_f64().expect("fixture tensor entries are numbers") as f32);
        }
    }

    let mut shape = Vec::new();
    let mut values = Vec::new();
    walk(value, 0, &mut shape, &mut values);
    let tensor = Tensor::new(&shape, values).expect("fixture tensor is dense");
    (shape, tensor)
}

fn max_abs_error(tensor: &Tensor, expected: &Tensor, what: &str) -> f32 {
    assert_eq!(
        tensor.shape(),
        expected.shape(),
        "{what}: shape must match the oracle export"
    );
    let actual = tensor.data();
    let expected_values = expected.data();
    actual
        .iter()
        .zip(expected_values)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

/// Quaternions compare up to sign; returns the worst component error.
fn max_quaternion_error(actual: &Tensor, expected: &Tensor, what: &str) -> f32 {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{what}: quaternion shape must match"
    );
    assert_eq!(actual.shape().last(), Some(&4), "{what}: quaternion width");
    let width = 4usize;
    let mut worst = 0.0f32;
    for (index, (a, e)) in actual
        .data()
        .chunks_exact(width)
        .zip(expected.data().chunks_exact(width))
        .enumerate()
    {
        let direct = a
            .iter()
            .zip(e)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let flipped = a
            .iter()
            .zip(e)
            .map(|(x, y)| (x + y).abs())
            .fold(0.0f32, f32::max);
        let error = direct.min(flipped);
        assert!(
            error.is_finite(),
            "{what}: quaternion {index} is finite ({a:?} vs {e:?})"
        );
        worst = worst.max(error);
    }
    worst
}

#[test]
fn oracle_fixture_model_identity_matches_the_robot() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());

    assert_eq!(
        fixture.strings("joint_names"),
        kinematics.joint_names().to_vec(),
        "the exported joint order must match the Rust model"
    );
    assert_eq!(
        fixture.strings("tool_frames"),
        kinematics.tool_frames().to_vec(),
        "the exported tool frames must match the Rust model"
    );
    let dof = kinematics.joint_names().len();
    assert_eq!(
        fixture.provenance()["dof"].as_u64(),
        Some(dof as u64),
        "exported dof"
    );
    assert_eq!(dof, 7, "Franka has seven joints");
    assert_eq!(
        kinematics.num_spheres(),
        65,
        "Franka collision sphere count"
    );
}

#[test]
fn oracle_components_match_the_python_cuda_forward_pass() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let samples = fixture.samples();
    assert_eq!(samples.len(), 5, "fixture carries five configurations");

    let position_tol = fixture.tolerance("position_abs");
    let quaternion_tol = fixture.tolerance("quaternion_abs");
    let jacobian_tol = fixture.tolerance("jacobian_abs");
    let sphere_tol = fixture.tolerance("sphere_abs");

    let mut worst_position = 0.0f32;
    let mut worst_quaternion = 0.0f32;
    let mut worst_jacobian = 0.0f32;
    let mut worst_sphere = 0.0f32;

    for sample in samples {
        let name = sample["name"].as_str().expect("sample name");
        let q: Vec<f32> = sample["q"]
            .as_array()
            .unwrap_or_else(|| panic!("sample {name} carries q"))
            .iter()
            .map(|value| value.as_f64().expect("q entry is a number") as f32)
            .collect();
        let dof = kinematics.joint_names().len();
        assert_eq!(q.len(), dof, "sample {name} configuration length");

        let position = Tensor::new(&[1, 1, dof], q).expect("configuration tensor");
        let state = JointState::from_position(position, Some(kinematics.joint_names().to_vec()))
            .expect("sample names the model joints");
        let forward = kinematics.forward(&state).expect("forward kinematics");

        let (position_shape, expected_position) = tensor(&sample["tool_position"]);
        assert_eq!(
            position_shape,
            [1, 1, 1, 3],
            "sample {name} tool position shape"
        );
        let position_error = max_abs_error(
            forward.tool_poses().position(),
            &expected_position,
            &format!("{name} tool position"),
        );
        worst_position = worst_position.max(position_error);
        assert!(
            position_error <= position_tol,
            "sample {name} tool position error {position_error} above {position_tol}"
        );

        let (quaternion_shape, expected_quaternion) = tensor(&sample["tool_quaternion"]);
        assert_eq!(
            quaternion_shape,
            [1, 1, 1, 4],
            "sample {name} tool quaternion shape"
        );
        let quaternion_error = max_quaternion_error(
            forward.tool_poses().quaternion(),
            &expected_quaternion,
            &format!("{name} tool quaternion"),
        );
        worst_quaternion = worst_quaternion.max(quaternion_error);
        assert!(
            quaternion_error <= quaternion_tol,
            "sample {name} tool quaternion error {quaternion_error} above {quaternion_tol}"
        );

        let (jacobian_shape, expected_jacobian) = tensor(&sample["tool_jacobian"]);
        assert_eq!(
            jacobian_shape,
            [1, 1, 1, 6, dof],
            "sample {name} tool jacobian shape"
        );
        let jacobian_error = max_abs_error(
            forward.tool_jacobians(),
            &expected_jacobian,
            &format!("{name} tool jacobian"),
        );
        worst_jacobian = worst_jacobian.max(jacobian_error);
        assert!(
            jacobian_error <= jacobian_tol,
            "sample {name} tool jacobian error {jacobian_error} above {jacobian_tol}"
        );

        let spheres = kinematics.num_spheres();
        let (sphere_shape, expected_spheres) = tensor(&sample["robot_spheres"]);
        assert_eq!(
            sphere_shape,
            [1, 1, spheres, 4],
            "sample {name} robot sphere shape"
        );
        let sphere_error = max_abs_error(
            forward.robot_spheres(),
            &expected_spheres,
            &format!("{name} robot spheres"),
        );
        worst_sphere = worst_sphere.max(sphere_error);
        assert!(
            sphere_error <= sphere_tol,
            "sample {name} robot sphere error {sphere_error} above {sphere_tol}"
        );
    }

    println!(
        "oracle components worst errors: position {worst_position:e}, quaternion \
         {worst_quaternion:e}, jacobian {worst_jacobian:e}, sphere {worst_sphere:e}"
    );
}
