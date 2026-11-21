// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the CPU kinematics pass with the independent URDF dump for UR10e and
//! the G1 29dof humanoid.
//!
//! `tests/expected/fk_dump.json` is written by
//! `tests/python_fk.py` from yourdfpy link transforms (never from this crate):
//! three deterministic configurations per robot, every link pose, every
//! tool-frame pose, and the analytic Jacobian, each cross-checked there against a
//! 1e-6 central difference. The G1 dump also exercises the six floating-base
//! joints that cuRobo models as extra links, including three prismatic ones.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use curobo_kinematics::{Kinematics, KinematicsState};
use curobo_model::KinematicsModel;
use curobo_types::{JointState, Tensor};
use serde_json::Value;

const ATOL: f32 = 1e-5;
const RTOL: f32 = 1e-5;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

/// A tensor in the dump: explicit shape plus a row-major `f32` buffer.
struct DumpTensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl DumpTensor {
    fn new(value: &Value) -> Self {
        let shape: Vec<usize> = value["shape"]
            .as_array()
            .expect("tensor shape is a list")
            .iter()
            .map(|dimension| dimension.as_u64().expect("dimension is an integer") as usize)
            .collect();
        // JSON numbers are narrowed from their decimal text, so the dump is
        // read without a float64 round trip.
        let data: Vec<f32> = value["data"]
            .as_array()
            .expect("tensor data is a list")
            .iter()
            .map(|entry| {
                entry
                    .to_string()
                    .parse::<f32>()
                    .unwrap_or_else(|error| panic!("tensor entry {entry} is float32: {error}"))
            })
            .collect();
        let elements: usize = shape.iter().product();
        assert_eq!(elements, data.len(), "tensor `{}` is dense", shape.len());
        Self { shape, data }
    }

    fn get(&self, index: &[usize]) -> f32 {
        assert_eq!(index.len(), self.shape.len(), "tensor rank");
        let mut offset = 0;
        for (axis, &size) in self.shape.iter().enumerate() {
            assert!(
                index[axis] < size,
                "index {index:?} inside {:?}",
                self.shape
            );
            offset = offset * size + index[axis];
        }
        self.data[offset]
    }
}

struct Dump {
    robots: BTreeMap<String, Value>,
}

impl Dump {
    fn load() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected/fk_dump.json");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "{} is required; regenerate it with `python \
                 rust/crates/curobo-kinematics/tests/python_fk.py \
                 rust/crates/curobo-kinematics/tests/expected/fk_dump.json`: {error}",
                path.display()
            )
        });
        let value: Value = serde_json::from_str(&text).expect("the FK dump is json");
        let robots = value["robots"]
            .as_object()
            .expect("the dump lists robots")
            .iter()
            .map(|(name, entry)| (name.clone(), entry.clone()))
            .collect();
        Self { robots }
    }

    fn robot(&self, name: &str) -> &Value {
        self.robots
            .get(name)
            .unwrap_or_else(|| panic!("the dump covers {name}"))
    }
}

fn strings(value: &Value, key: &str) -> Vec<String> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("`{key}` is a list"))
        .iter()
        .map(|entry| entry.as_str().expect("entry is a string").to_owned())
        .collect()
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

fn quaternion(state: &KinematicsState, row: usize, tool: usize) -> [f32; 4] {
    let mut values = [0.0f32; 4];
    for (axis, value) in values.iter_mut().enumerate() {
        *value = state
            .tool_poses()
            .quaternion()
            .get(&[0, row, tool, axis])
            .unwrap();
    }
    values
}

fn check_robot(dump: &Dump, name: &str, config: &str) {
    let entry = dump.robot(name);
    let model = KinematicsModel::from_robot_file(robots_dir().join(config), assets_dir())
        .unwrap_or_else(|error| panic!("{name} model builds: {error}"));
    let kinematics = Kinematics::new(model);

    assert_eq!(strings(entry, "joint_names"), kinematics.joint_names());
    assert_eq!(strings(entry, "tool_frames"), kinematics.tool_frames());
    let model_links: Vec<String> = kinematics
        .model()
        .links()
        .iter()
        .map(|link| link.name.clone())
        .collect();
    assert_eq!(strings(entry, "link_names"), model_links);

    let q = DumpTensor::new(&entry["q"]);
    let link_position = DumpTensor::new(&entry["link_position"]);
    let link_quaternion = DumpTensor::new(&entry["link_quaternion"]);
    let tool_position = DumpTensor::new(&entry["tool_position"]);
    let tool_quaternion = DumpTensor::new(&entry["tool_quaternion"]);
    let jacobian = DumpTensor::new(&entry["jacobian"]);

    let dof = kinematics.dof();
    let links = kinematics.num_links();
    let tools = kinematics.tool_frames().len();
    assert_eq!(q.shape, [3, dof]);
    assert_eq!(link_position.shape, [3, links, 3]);
    assert_eq!(link_quaternion.shape, [3, links, 4]);
    assert_eq!(tool_position.shape, [3, tools, 3]);
    assert_eq!(tool_quaternion.shape, [3, tools, 4]);
    assert_eq!(jacobian.shape, [3, tools, 6, dof]);

    // One batch element with the three configurations as the horizon also
    // exercises the horizon dimension of the output layout.
    let position = Tensor::new(&[1, 3, dof], q.data.clone()).expect("the dump q is dense");
    let joint_state = JointState::from_position(position, Some(kinematics.joint_names().to_vec()))
        .expect("the dump joint names are the model joints");
    let state = kinematics.forward(&joint_state).unwrap();

    assert_eq!(state.link_poses().position().shape(), [1, 3, links, 3]);
    assert_eq!(state.tool_poses().position().shape(), [1, 3, tools, 3]);
    assert_eq!(state.tool_jacobians().shape(), [1, 3, tools, 6, dof]);

    for row in 0..3 {
        for link in 0..links {
            for axis in 0..3 {
                assert_close(
                    state
                        .link_poses()
                        .position()
                        .get(&[0, row, link, axis])
                        .unwrap(),
                    link_position.get(&[row, link, axis]),
                    &format!("{name} link {link} position {axis} row {row}"),
                );
            }
            let mut actual = [0.0f32; 4];
            let mut expected = [0.0f32; 4];
            for axis in 0..4 {
                actual[axis] = state
                    .link_poses()
                    .quaternion()
                    .get(&[0, row, link, axis])
                    .unwrap();
                expected[axis] = link_quaternion.get(&[row, link, axis]);
            }
            assert_quaternion_close(
                actual,
                expected,
                &format!("{name} link {link} quaternion row {row}"),
            );
        }
        for tool in 0..tools {
            for axis in 0..3 {
                assert_close(
                    state
                        .tool_poses()
                        .position()
                        .get(&[0, row, tool, axis])
                        .unwrap(),
                    tool_position.get(&[row, tool, axis]),
                    &format!("{name} tool {tool} position {axis} row {row}"),
                );
            }
            assert_quaternion_close(
                quaternion(&state, row, tool),
                [
                    tool_quaternion.get(&[row, tool, 0]),
                    tool_quaternion.get(&[row, tool, 1]),
                    tool_quaternion.get(&[row, tool, 2]),
                    tool_quaternion.get(&[row, tool, 3]),
                ],
                &format!("{name} tool {tool} quaternion row {row}"),
            );
            for axis in 0..6 {
                for joint in 0..dof {
                    assert_close(
                        state
                            .tool_jacobians()
                            .get(&[0, row, tool, axis, joint])
                            .unwrap(),
                        jacobian.get(&[row, tool, axis, joint]),
                        &format!("{name} tool {tool} jacobian row {row} axis {axis} joint {joint}"),
                    );
                }
            }
        }
    }
}

#[test]
fn fk_independent_ur10e_matches_the_urdf_dump() {
    check_robot(&Dump::load(), "ur10e", "ur10e.yml");
}

#[test]
fn fk_independent_g1_29dof_matches_the_urdf_dump() {
    check_robot(&Dump::load(), "unitree_g1_29dof", "unitree_g1_29dof.yml");
}

#[test]
fn fk_independent_tool_order_follows_the_model_configuration() {
    let entry_holder = Dump::load();
    let entry = entry_holder.robot("unitree_g1_29dof");
    let kinematics = Kinematics::new(
        KinematicsModel::from_robot_file(robots_dir().join("unitree_g1_29dof.yml"), assets_dir())
            .expect("the G1 model builds"),
    );
    let tool_frames = strings(entry, "tool_frames");
    assert_eq!(tool_frames, kinematics.tool_frames());
    assert_eq!(
        tool_frames,
        vec![
            "left_wrist_yaw_link".to_owned(),
            "right_wrist_yaw_link".to_owned(),
            "left_ankle_roll_link".to_owned(),
            "right_ankle_roll_link".to_owned(),
        ]
    );

    let q = DumpTensor::new(&entry["q"]);
    let position = Tensor::new(&[1, 1, q.shape[1]], q.data[..q.shape[1]].to_vec()).unwrap();
    let joint_state =
        JointState::from_position(position, Some(kinematics.joint_names().to_vec())).unwrap();
    let state = kinematics.forward(&joint_state).unwrap();

    let mut reversed = tool_frames.clone();
    reversed.reverse();
    let reordered = state.tool_poses().reorder_links(&reversed).unwrap();
    assert_eq!(reordered.tool_frames(), reversed.as_slice());
    for (column, name) in reversed.iter().enumerate() {
        let direct = state.tool_poses().get_link_pose(name).unwrap();
        for axis in 0..3 {
            assert_close(
                reordered.position().get(&[0, 0, column, axis]).unwrap(),
                direct.position().get(&[0, axis]).unwrap(),
                &format!("reordered tool {column} ({name}) position {axis}"),
            );
        }
        let pose = state.tool_poses().get_link_pose(name).unwrap();
        assert_eq!(pose.batch_shape(), [1]);
    }
}
