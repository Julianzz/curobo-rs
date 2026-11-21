// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the CPU forward kinematics and geometric Jacobians with the
//! committed `fk_jacobian_franka` golden fixture.
//!
//! The fixture (`rust/fixtures/golden/franka/fk_jacobian.safetensors` plus its
//! manifest entry) is a yourdfpy float64 evaluation of the Franka URDF at five
//! configurations, so it checks the Rust `f32` pass against an implementation
//! that shares no code with it. Its `link_poses` tensor names the ten links it
//! evaluates in `meta.link_names`, which keeps the comparison independent of
//! the model's own link order.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use curobo_kinematics::{Kinematics, TypeError};
use curobo_model::KinematicsModel;
use curobo_types::{JointState, ShapeError, Tensor};
use serde_json::Value;

/// Absolute tolerance of the fixture contract.
const ATOL: f32 = 1e-5;
/// Relative tolerance of the fixture contract.
const RTOL: f32 = 1e-5;
/// Tolerance against the fixture's finite-difference Jacobian, which is a
/// float64 central difference of the same URDF.
const FD_ATOL: f32 = 1e-4;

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

struct Fixture {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    meta: Value,
}

impl Fixture {
    fn load() -> Self {
        let bytes = std::fs::read(golden_dir().join("franka/fk_jacobian.safetensors"))
            .expect("the committed Franka FK/Jacobian fixture is readable");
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
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(golden_dir().join("manifest.json"))
                .expect("the golden manifest is readable"),
        )
        .expect("the golden manifest is json");
        let meta = manifest["fixtures"]
            .as_array()
            .expect("the manifest lists fixtures")
            .iter()
            .find(|fixture| fixture["name"] == "fk_jacobian_franka")
            .expect("the manifest describes fk_jacobian_franka")["meta"]
            .clone();
        Self { tensors, meta }
    }

    fn shape(&self, name: &str) -> &[usize] {
        &self.tensors.get(name).expect("fixture tensor exists").0
    }

    fn values(&self, name: &str) -> &[f32] {
        &self.tensors.get(name).expect("fixture tensor exists").1
    }

    fn element(&self, name: &str, index: &[usize]) -> f32 {
        let (shape, values) = self.tensors.get(name).expect("fixture tensor exists");
        assert_eq!(index.len(), shape.len(), "rank of `{name}`");
        let mut offset = 0;
        for (axis, &size) in shape.iter().enumerate() {
            assert!(index[axis] < size, "index {index:?} inside `{name}`");
            offset = offset * size + index[axis];
        }
        values[offset]
    }

    fn strings(&self, key: &str) -> Vec<String> {
        self.meta[key]
            .as_array()
            .unwrap_or_else(|| panic!("meta.{key} is a list"))
            .iter()
            .map(|value| value.as_str().expect("meta entry is a string").to_owned())
            .collect()
    }
}

fn kinematic_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(robots_dir().join("franka.yml"), assets_dir())
        .expect("the Franka model builds")
}

fn state_at(kinematics: &Kinematics, fixture: &Fixture) -> JointState {
    let shape = fixture.shape("q").to_vec();
    let rows = shape[0];
    let dof = shape[1];
    let position = Tensor::new(&[rows, 1, dof], fixture.values("q").to_vec())
        .expect("the fixture configuration tensor is dense");
    JointState::from_position(position, Some(kinematics.joint_names().to_vec()))
        .expect("the fixture configuration names the model joints")
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let tolerance = ATOL + RTOL * expected.abs();
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: actual {actual}, expected {expected}, error {error} above {tolerance}"
    );
}

fn assert_quaternion_close(actual: [f32; 4], expected: [f32; 4], what: &str) {
    let direct = (0..4)
        .map(|index| (actual[index] - expected[index]).abs())
        .fold(0.0f32, f32::max);
    let flipped = (0..4)
        .map(|index| (actual[index] + expected[index]).abs())
        .fold(0.0f32, f32::max);
    let error = direct.min(flipped);
    assert!(
        error <= ATOL,
        "{what}: quaternion error {error} above {ATOL}"
    );
}

#[test]
fn fk_golden_tool_order_and_shapes_match_the_fixture() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let state = kinematics
        .forward(&state_at(&kinematics, &fixture))
        .unwrap();

    assert_eq!(kinematics.model().base_link(), "panda_link0");
    assert_eq!(
        fixture.strings("joint_names"),
        kinematics.joint_names().to_vec()
    );
    assert_eq!(
        fixture.meta["tool_frame"].as_str(),
        Some(kinematics.tool_frames()[0].as_str())
    );
    assert_eq!(
        state.tool_poses().tool_frames().to_vec(),
        vec!["panda_hand".to_owned()]
    );

    assert_eq!(fixture.shape("q"), [5, 7]);
    assert_eq!(state.link_poses().position().shape(), [5, 1, 13, 3]);
    assert_eq!(state.link_poses().quaternion().shape(), [5, 1, 13, 4]);
    assert_eq!(state.tool_poses().position().shape(), [5, 1, 1, 3]);
    assert_eq!(state.tool_poses().quaternion().shape(), [5, 1, 1, 4]);
    assert_eq!(state.tool_jacobians().shape(), [5, 1, 1, 6, 7]);
    assert_eq!(
        state.robot_spheres().shape(),
        [5, 1, kinematics.num_spheres(), 4]
    );
    assert_eq!(state.batch_size(), 5);
    assert_eq!(state.horizon(), 1);
    assert_eq!(kinematics.num_links(), 13);
}

#[test]
fn fk_golden_link_poses_match_urdf_forward_kinematics() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let state = kinematics
        .forward(&state_at(&kinematics, &fixture))
        .unwrap();
    let link_names = fixture.strings("link_names");
    let link_poses = state.link_poses();

    assert_eq!(fixture.shape("link_poses"), [5, link_names.len(), 7]);
    for (column, name) in link_names.iter().enumerate() {
        let link = kinematics
            .model()
            .link_index(name)
            .unwrap_or_else(|| panic!("model has link `{name}`"));
        for row in 0..5 {
            let mut position = [0.0f32; 3];
            let mut quaternion = [0.0f32; 4];
            for (axis, value) in position.iter_mut().enumerate() {
                let expected = fixture.element("link_poses", &[row, column, axis]);
                *value = link_poses.position().get(&[row, 0, link, axis]).unwrap();
                assert_close(
                    *value,
                    expected,
                    &format!("{name} position {axis} row {row}"),
                );
            }
            for (axis, value) in quaternion.iter_mut().enumerate() {
                *value = link_poses.quaternion().get(&[row, 0, link, axis]).unwrap();
            }
            let mut expected = [0.0f32; 4];
            for (axis, value) in expected.iter_mut().enumerate() {
                *value = fixture.element("link_poses", &[row, column, axis + 3]);
            }
            assert_quaternion_close(quaternion, expected, &format!("{name} row {row}"));
        }
    }

    // The fixture's tool pose is the `panda_hand` link pose; the model must
    // return the same pose under the tool-frame dimension.
    for row in 0..5 {
        for axis in 0..3 {
            let expected = fixture.element("tool_pose", &[row, axis]);
            let actual = state
                .tool_poses()
                .position()
                .get(&[row, 0, 0, axis])
                .unwrap();
            assert_close(actual, expected, &format!("tool position {axis} row {row}"));
        }
        let mut expected = [0.0f32; 4];
        for (axis, value) in expected.iter_mut().enumerate() {
            *value = fixture.element("tool_pose", &[row, axis + 3]);
        }
        let mut actual = [0.0f32; 4];
        for (axis, value) in actual.iter_mut().enumerate() {
            *value = state
                .tool_poses()
                .quaternion()
                .get(&[row, 0, 0, axis])
                .unwrap();
        }
        assert_quaternion_close(actual, expected, &format!("tool quaternion row {row}"));
    }
}

#[test]
fn fk_golden_jacobian_matches_urdf_geometric_jacobian() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let state = kinematics
        .forward(&state_at(&kinematics, &fixture))
        .unwrap();
    let jacobian = state.tool_jacobians();

    assert_eq!(fixture.shape("jacobian"), [5, 6, 7]);
    assert_eq!(fixture.shape("jacobian_fd"), [5, 6, 7]);
    for row in 0..5 {
        for axis in 0..6 {
            for joint in 0..7 {
                let actual = jacobian.get(&[row, 0, 0, axis, joint]).unwrap();
                let expected = fixture.element("jacobian", &[row, axis, joint]);
                assert_close(
                    actual,
                    expected,
                    &format!("jacobian row {row} axis {axis} joint {joint}"),
                );
                let finite_difference = fixture.element("jacobian_fd", &[row, axis, joint]);
                assert!(
                    (actual - finite_difference).abs() <= FD_ATOL,
                    "jacobian row {row} axis {axis} joint {joint}: analytic {actual} and \
                     finite difference {finite_difference} differ above {FD_ATOL}"
                );
            }
        }
    }
}

#[test]
fn fk_golden_joint_limits_and_locked_joints_match_the_model() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let model = kinematics.model();

    assert_eq!(fixture.shape("joint_lower"), [7]);
    assert_eq!(fixture.shape("joint_upper"), [7]);
    for (joint, limits) in model.joint_limits().iter().enumerate() {
        assert_close(
            limits.lower,
            fixture.element("joint_lower", &[joint]),
            "joint lower",
        );
        assert_close(
            limits.upper,
            fixture.element("joint_upper", &[joint]),
            "joint upper",
        );
    }

    let locked = fixture.meta["locked_joints"]
        .as_object()
        .expect("meta.locked_joints is a map");
    assert_eq!(model.locked_joints().len(), locked.len());
    for joint in model.locked_joints() {
        let expected = locked
            .get(&joint.name)
            .unwrap_or_else(|| panic!("fixture locks `{}`", joint.name))
            .to_string()
            .parse::<f32>()
            .expect("the locked value is float32");
        assert_close(
            joint.value,
            expected,
            &format!("locked value of {}", joint.name),
        );
    }
}

#[test]
fn fk_golden_spheres_follow_the_urdf_link_poses() {
    let fixture = Fixture::load();
    let kinematics = Kinematics::new(kinematic_model());
    let state = kinematics
        .forward(&state_at(&kinematics, &fixture))
        .unwrap();
    let link_names = fixture.strings("link_names");
    let model = kinematics.model();

    assert!(kinematics.num_spheres() > 0);
    let mut checked = 0;
    for (index, sphere) in model.spheres().iter().enumerate() {
        let name = &model.links()[sphere.link].name;
        let Some(column) = link_names.iter().position(|candidate| candidate == name) else {
            continue;
        };
        for row in 0..5 {
            let mut link_position = [0.0f32; 3];
            let mut link_quaternion = [0.0f32; 4];
            for (axis, value) in link_position.iter_mut().enumerate() {
                *value = fixture.element("link_poses", &[row, column, axis]);
            }
            for (axis, value) in link_quaternion.iter_mut().enumerate() {
                *value = fixture.element("link_poses", &[row, column, axis + 3]);
            }
            let center = rotate(link_quaternion, sphere.center);
            for axis in 0..3 {
                let expected = center[axis] + link_position[axis];
                let actual = state.robot_spheres().get(&[row, 0, index, axis]).unwrap();
                assert_close(
                    actual,
                    expected,
                    &format!("sphere {index} on {name} row {row} axis {axis}"),
                );
            }
            let radius = state.robot_spheres().get(&[row, 0, index, 3]).unwrap();
            assert_eq!(radius, sphere.radius, "sphere {index} radius");
        }
        checked += 1;
    }
    assert!(
        checked > 0,
        "at least one sphere rides a link the fixture evaluates"
    );
}

#[test]
fn fk_golden_wrong_joint_count_is_a_shape_error() {
    let kinematics = Kinematics::new(kinematic_model());
    let position = Tensor::new(&[2, 6], vec![0.1; 12]).unwrap();
    let state = JointState::from_position(position, None).unwrap();
    let error = kinematics.forward(&state).unwrap_err();
    assert_eq!(
        error,
        TypeError::Shape(ShapeError::LastDimension {
            what: "joint position",
            expected: 7,
            got: 6,
        })
    );
}

#[test]
fn fk_golden_non_finite_position_is_a_value_error() {
    let kinematics = Kinematics::new(kinematic_model());
    let mut values = vec![0.0f32; 7];
    values[3] = f32::NAN;
    let position = Tensor::new(&[1, 1, 7], values).unwrap();
    let state = JointState::from_position(position, None).unwrap();
    match kinematics.forward(&state).unwrap_err() {
        TypeError::Value { what, .. } => assert_eq!(what, "joint position"),
        other => panic!("expected a value error, got {other:?}"),
    }
}

#[test]
fn fk_golden_rank_and_joint_names_are_checked() {
    let kinematics = Kinematics::new(kinematic_model());

    let position = Tensor::new(&[1, 1, 1, 7], vec![0.0; 7]).unwrap();
    let state = JointState::from_position(position, None).unwrap();
    assert!(matches!(
        kinematics.forward(&state).unwrap_err(),
        TypeError::Shape(ShapeError::Rank { expected: 3, .. })
    ));

    let position = Tensor::new(&[1, 7], vec![0.0; 7]).unwrap();
    let mut names = kinematics.joint_names().to_vec();
    names.swap(0, 1);
    let state = JointState::from_position(position, Some(names)).unwrap();
    match kinematics.forward(&state).unwrap_err() {
        TypeError::Value { what, .. } => assert_eq!(what, "joint names"),
        other => panic!("expected a value error, got {other:?}"),
    }
}

/// Rotate a vector by a `wxyz` quaternion.
fn rotate(quaternion: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    let [w, x, y, z] = quaternion;
    let [vx, vy, vz] = vector;
    let tx = 2.0 * (y * vz - z * vy);
    let ty = 2.0 * (z * vx - x * vz);
    let tz = 2.0 * (x * vy - y * vx);
    [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]
}
