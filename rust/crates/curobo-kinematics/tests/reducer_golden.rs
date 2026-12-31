// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the reducer and joint-state operations with the NumPy dump.
//!
//! `tests/expected/reducer_dump.json` is written by `tests/python_reducer.py`
//! from the model topology of `curobo-model` and the cspace defaults of the
//! robot YAML: it fixes the kept links and joints of two reductions (the Franka
//! arm, whose whole active set is needed, and the G1 humanoid reduced to one
//! wrist, which locks 19 joints at their defaults), the reconstructed full joint
//! state, the filter blend, and the trajectory gather/trim/index outputs. The
//! Python side never imports this crate, so a shared mistake cannot hide.

use std::path::{Path, PathBuf};

use curobo_kinematics::{
    FilterCoeff, ReducerError, append_joints_to_state, blend_joint_states,
    copy_joint_state_at_index, gather_joint_state_by_seed, get_joint_state_at_horizon_index,
    index_joint_state_dof, reduce_dof, trim_joint_state_trajectory,
};
use curobo_model::{CSpaceCfg, KinematicsModel, RobotCfg, UrdfModel};
use curobo_types::{JointState, NameError, Tensor, TypeError};
use serde_json::Value;

/// Tolerance of the dump contract.
const ATOL: f32 = 1e-6;
/// Relative tolerance of the dump contract.
const RTOL: f32 = 1e-6;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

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
        assert_eq!(elements, data.len(), "tensor is dense");
        Self { shape, data }
    }

    fn tensor(&self) -> Tensor {
        Tensor::new(&self.shape, self.data.clone()).expect("the dump tensor is dense")
    }
}

struct Dump {
    robots: Value,
}

impl Dump {
    fn load() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected/reducer_dump.json");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "{} is required; regenerate it with `python \
                 rust/crates/curobo-kinematics/tests/python_reducer.py \
                 rust/crates/curobo-kinematics/tests/expected/reducer_dump.json`: {error}",
                path.display()
            )
        });
        let value: Value = serde_json::from_str(&text).expect("the reducer dump is json");
        Self {
            robots: value["robots"].clone(),
        }
    }

    fn robot(&self, name: &str) -> &Value {
        &self.robots[name]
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

fn indices(value: &Value, key: &str) -> Vec<usize> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("`{key}` is a list"))
        .iter()
        .map(|entry| entry.as_u64().expect("entry is an integer") as usize)
        .collect()
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("value is a list")
        .iter()
        .map(|entry| {
            entry
                .to_string()
                .parse::<f32>()
                .unwrap_or_else(|error| panic!("entry {entry} is float32: {error}"))
        })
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

fn assert_tensor_close(actual: &Tensor, expected: &DumpTensor, what: &str) {
    assert_eq!(actual.shape(), expected.shape.as_slice(), "{what} shape");
    for (index, (actual, expected)) in actual.data().iter().zip(&expected.data).enumerate() {
        assert_close(*actual, *expected, &format!("{what}[{index}]"));
    }
}

fn model_and_defaults(config: &str) -> (KinematicsModel, Vec<f32>) {
    let path = robots_dir().join(config);
    let cfg = RobotCfg::from_file(&path).expect("the robot configuration parses");
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_ref()
        .expect("the configuration names a URDF");
    let urdf = UrdfModel::from_file(assets_dir().join(urdf_path)).expect("the URDF parses");
    let model = KinematicsModel::from_config(&cfg.kinematics, &urdf).expect("the model builds");
    let cspace = cfg
        .kinematics
        .cspace
        .as_ref()
        .expect("the configuration has a cspace");
    (model.clone(), resolve_defaults(&model, cspace))
}

fn resolve_defaults(model: &KinematicsModel, cspace: &CSpaceCfg) -> Vec<f32> {
    let positions = cspace.default_position();
    model
        .joint_names()
        .iter()
        .map(|name| {
            let index = cspace
                .joint_names
                .iter()
                .position(|candidate| candidate == name)
                .unwrap_or_else(|| panic!("`{name}` is a cspace joint"));
            positions[index]
        })
        .collect()
}

fn state_from_dump(value: &Value, names: &[String]) -> JointState {
    let field = |key: &str| DumpTensor::new(&value[key]).tensor();
    JointState::new(
        field("position"),
        Some(field("velocity")),
        Some(field("acceleration")),
        Some(field("jerk")),
        None,
        Some(names.to_vec()),
    )
    .expect("the dump state names its joints")
}

fn check_mapping(dump: &Dump, name: &str, config: &str) {
    let entry = dump.robot(name);
    let reduction_entry = &entry["reduction"];
    let (model, defaults) = model_and_defaults(config);
    let reduction = reduce_dof(
        &model,
        &strings(reduction_entry, "desired_links"),
        &defaults,
    )
    .unwrap_or_else(|error| panic!("{name} reduces: {error}"));

    assert_eq!(
        reduction.needed_links(),
        indices(reduction_entry, "needed_links")
    );
    assert_eq!(
        reduction.needed_joints(),
        indices(reduction_entry, "needed_joints")
    );
    assert_eq!(
        reduction.stored_indices(),
        indices(reduction_entry, "stored_indices")
    );
    assert_eq!(
        reduction.joint_names(),
        strings(reduction_entry, "joint_names")
    );
    assert_eq!(
        reduction.locked_joint_names(),
        strings(reduction_entry, "locked_joint_names")
    );
    let locked_positions = floats(&reduction_entry["locked_joint_positions"]);
    assert_eq!(
        reduction.locked_joint_positions().len(),
        locked_positions.len()
    );
    for (index, (actual, expected)) in reduction
        .locked_joint_positions()
        .iter()
        .zip(&locked_positions)
        .enumerate()
    {
        assert_close(
            *actual,
            *expected,
            &format!("{name} locked position {index}"),
        );
    }
    assert_eq!(reduction.dof(), reduction.joint_names().len());
    assert_eq!(
        model.locked_joints().len() + model.dof() - reduction.dof(),
        reduction.locked_joint_names().len()
    );

    let reduced_position = DumpTensor::new(&entry["reduced_position"]);
    assert_eq!(reduced_position.shape, [reduction.dof()]);
    let reduced = JointState::from_position(
        reduced_position.tensor(),
        Some(reduction.joint_names().to_vec()),
    )
    .expect("the dump reduced state names the reduced joints");

    let active = reduction
        .reconstruct(&reduced, Some(model.joint_names()))
        .expect("the active-joint state reconstructs");
    assert_eq!(active.joint_names().unwrap(), model.joint_names());
    assert_tensor_close(
        active.position(),
        &DumpTensor::new(&entry["reconstructed_position"]),
        &format!("{name} reconstructed position"),
    );
    for (field, values) in [
        ("velocity", active.velocity()),
        ("acceleration", active.acceleration()),
        ("jerk", active.jerk()),
    ] {
        assert!(
            values
                .expect("a reconstructed state keeps its derivatives")
                .data()
                .iter()
                .all(|value| *value == 0.0),
            "{name} reconstructed {field} is zero for locked joints"
        );
    }

    let non_fixed = reduction
        .reconstruct(&reduced, Some(model.non_fixed_joint_names()))
        .expect("the active-plus-locked state reconstructs");
    assert_eq!(
        non_fixed.joint_names().unwrap(),
        model.non_fixed_joint_names()
    );
    assert_tensor_close(
        non_fixed.position(),
        &DumpTensor::new(&entry["reconstructed_non_fixed_position"]),
        &format!("{name} reconstructed non-fixed position"),
    );

    let round_trip = active
        .reorder(reduction.joint_names())
        .expect("selecting the reduced joints is a name reorder");
    assert_tensor_close(
        round_trip.position(),
        &reduced_position,
        &format!("{name} reduced round trip"),
    );
}

fn check_filter(entry: &Value, model: &KinematicsModel) {
    let filter = &entry["filter"];
    let names = model.joint_names().to_vec();
    let target = state_from_dump(&filter["target"], &names);
    let new_state = state_from_dump(&filter["new"], &names);
    let weights = floats(&filter["coeff"]);
    let coeff = FilterCoeff::new(weights[0], weights[1], weights[2], weights[3]);
    let blended = blend_joint_states(&target, &new_state, &coeff).expect("the blend runs");
    assert_eq!(blended.joint_names().unwrap(), names);
    assert_tensor_close(
        blended.position(),
        &DumpTensor::new(&filter["blended"]["position"]),
        "blended position",
    );
    assert_tensor_close(
        blended.velocity().unwrap(),
        &DumpTensor::new(&filter["blended"]["velocity"]),
        "blended velocity",
    );
    assert_tensor_close(
        blended.acceleration().unwrap(),
        &DumpTensor::new(&filter["blended"]["acceleration"]),
        "blended acceleration",
    );
    assert_tensor_close(
        blended.jerk().unwrap(),
        &DumpTensor::new(&filter["blended"]["jerk"]),
        "blended jerk",
    );
}

fn check_trajectory(entry: &Value, model: &KinematicsModel) {
    let trajectory = &entry["trajectory"];
    let names = model.joint_names().to_vec();
    let state = state_from_dump(&trajectory["state"], &names);
    assert_eq!(state.position().shape(), [2, 2, 3, names.len()]);

    let trim = &trajectory["trim"];
    let trimmed = trim_joint_state_trajectory(
        &state,
        trim["start"].as_u64().expect("start is an integer") as usize,
        trim["end"].as_u64().expect("end is an integer") as usize,
    )
    .expect("the trajectory trims");
    assert_tensor_close(
        trimmed.position(),
        &DumpTensor::new(&trim["position"]),
        "trimmed position",
    );
    assert_tensor_close(
        trimmed.jerk().unwrap(),
        &DumpTensor::new(&trim["jerk"]),
        "trimmed jerk",
    );

    let horizon = &trajectory["horizon"];
    let step = get_joint_state_at_horizon_index(
        &state,
        horizon["index"].as_u64().expect("index is an integer") as usize,
    )
    .expect("the horizon step is selected");
    assert_eq!(step.position().shape(), [2, 2, names.len()]);
    assert_tensor_close(
        step.position(),
        &DumpTensor::new(&horizon["position"]),
        "horizon position",
    );

    let dof_index = &trajectory["dof_index"];
    let indices_of_dof = indices(dof_index, "indices");
    let selected = index_joint_state_dof(&state, &indices_of_dof).expect("the dof selection runs");
    assert_eq!(
        selected.joint_names().unwrap(),
        indices_of_dof
            .iter()
            .map(|index| names[*index].clone())
            .collect::<Vec<String>>()
    );
    assert_tensor_close(
        selected.acceleration().unwrap(),
        &DumpTensor::new(&dof_index["acceleration"]),
        "dof-selected acceleration",
    );

    let gather = &trajectory["gather"];
    let seed_indices: Vec<Vec<usize>> = gather["indices"]
        .as_array()
        .expect("indices are a list")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("a row is a list")
                .iter()
                .map(|entry| entry.as_u64().expect("entry is an integer") as usize)
                .collect()
        })
        .collect();
    let gathered = gather_joint_state_by_seed(&state, &seed_indices).expect("the seed gather runs");
    assert_eq!(gathered.position().shape(), [2, 2, 3, names.len()]);
    assert_tensor_close(
        gathered.position(),
        &DumpTensor::new(&gather["position"]),
        "gathered position",
    );
    assert_tensor_close(
        gathered.velocity().unwrap(),
        &DumpTensor::new(&gather["velocity"]),
        "gathered velocity",
    );

    let mut source = state.clone();
    let row = state.position().len() / state.position().shape()[0];
    for value in source.position_mut().data_mut() {
        *value += 100.0;
    }
    let replaced = copy_joint_state_at_index(&state, &source, 1).expect("the index copy runs");
    assert_eq!(
        replaced.position().data()[row..2 * row],
        source.position().data()[row..2 * row],
        "the copy replaces the second batch row"
    );
    assert_eq!(
        replaced.position().data()[..row],
        state.position().data()[..row],
        "the copy keeps the first batch row"
    );
}

#[test]
fn reducer_golden_active_locked_mapping_matches_the_dump() {
    let dump = Dump::load();
    check_mapping(&dump, "franka", "franka.yml");
    check_mapping(&dump, "unitree_g1_29dof", "unitree_g1_29dof.yml");
}

#[test]
fn reducer_reconstruct_interleaves_batched_rank_three_states() {
    let (model, defaults) = model_and_defaults("franka.yml");
    let reduction =
        reduce_dof(&model, &["panda_hand".to_owned()], &defaults).expect("the Franka hand reduces");
    assert_eq!(reduction.dof(), 7);
    let locked = reduction.locked_joint_names().len();
    assert_eq!(locked, 2);

    let dof = reduction.dof();
    let shape = [1, 2, dof];
    let rows = 2;
    let position =
        Tensor::new(&shape, (0..rows * dof).map(|value| value as f32).collect()).unwrap();
    let velocity = Tensor::new(
        &shape,
        (0..rows * dof).map(|value| 100.0 + value as f32).collect(),
    )
    .unwrap();
    let reduced = JointState::new(
        position.clone(),
        Some(velocity.clone()),
        Some(Tensor::zeros(&shape).unwrap()),
        Some(Tensor::zeros(&shape).unwrap()),
        None,
        Some(reduction.joint_names().to_vec()),
    )
    .expect("the batched reduced state names its joints");

    let full = reduction
        .reconstruct(&reduced, None)
        .expect("the batched state reconstructs");
    let expected_names: Vec<String> = reduction
        .joint_names()
        .iter()
        .chain(reduction.locked_joint_names())
        .cloned()
        .collect();
    let mut expected_position = Vec::new();
    let mut expected_velocity = Vec::new();
    for row in 0..rows {
        expected_position.extend_from_slice(&position.data()[row * dof..(row + 1) * dof]);
        expected_velocity.extend_from_slice(&velocity.data()[row * dof..(row + 1) * dof]);
        expected_position.extend_from_slice(reduction.locked_joint_positions());
        expected_velocity.extend(std::iter::repeat_n(0.0, locked));
    }
    assert_eq!(full.position().shape(), [1, 2, dof + locked]);
    assert_eq!(full.position().data(), expected_position.as_slice());
    assert_eq!(full.velocity().unwrap().shape(), [1, 2, dof + locked]);
    assert_eq!(
        full.velocity().unwrap().data(),
        expected_velocity.as_slice()
    );
    assert_eq!(full.joint_names().unwrap(), expected_names.as_slice());
    assert_eq!(full.acceleration().unwrap().shape(), [1, 2, dof + locked]);
    assert_eq!(full.jerk().unwrap().shape(), [1, 2, dof + locked]);

    let target = model.joint_names();
    let reordered = reduction
        .reconstruct(&reduced, Some(target))
        .expect("the batched state reorders to the model joints");
    let mut reordered_position = Vec::new();
    let mut reordered_velocity = Vec::new();
    for row in 0..rows {
        for name in target {
            if let Some(index) = reduction
                .joint_names()
                .iter()
                .position(|candidate| candidate == name)
            {
                reordered_position.push(position.data()[row * dof + index]);
                reordered_velocity.push(velocity.data()[row * dof + index]);
            } else {
                let index = reduction
                    .locked_joint_names()
                    .iter()
                    .position(|candidate| candidate == name)
                    .expect("every model joint is reduced or locked");
                reordered_position.push(reduction.locked_joint_positions()[index]);
                reordered_velocity.push(0.0);
            }
        }
    }
    assert_eq!(reordered.position().shape(), [1, 2, target.len()]);
    assert_eq!(reordered.position().data(), reordered_position.as_slice());
    assert_eq!(
        reordered.velocity().unwrap().data(),
        reordered_velocity.as_slice()
    );
    assert_eq!(reordered.joint_names().unwrap(), target);
}

#[test]
fn reducer_golden_filter_and_trajectory_match_the_dump() {
    let dump = Dump::load();
    let entry = dump.robot("franka");
    let (model, _) = model_and_defaults("franka.yml");
    check_filter(entry, &model);
    check_trajectory(entry, &model);
}

#[test]
fn reducer_golden_failure_modes_are_typed() {
    let (model, defaults) = model_and_defaults("franka.yml");
    let error = reduce_dof(&model, &["not_a_link".to_owned()], &defaults)
        .expect_err("an unknown desired link is rejected");
    assert!(matches!(error, ReducerError::NoDesiredLinks { .. }));

    let error = reduce_dof(&model, &["panda_hand".to_owned()], &defaults[..2])
        .expect_err("a short default slice is rejected");
    assert!(matches!(
        error,
        ReducerError::DefaultPositionCount {
            expected: 7,
            got: 2
        }
    ));

    let reduction =
        reduce_dof(&model, &["panda_hand".to_owned()], &defaults).expect("the Franka hand reduces");
    let reduced = JointState::from_position(
        Tensor::new(&[reduction.dof()], vec![0.1; reduction.dof()]).expect("the state is dense"),
        Some(reduction.joint_names().to_vec()),
    )
    .expect("the reduced state names its joints");
    let mut target = model.joint_names().to_vec();
    target[1] = target[0].clone();
    let error = reduction
        .reconstruct(&reduced, Some(&target))
        .expect_err("a repeated target joint is rejected");
    assert!(matches!(
        error,
        ReducerError::State(TypeError::Name(NameError::DuplicateJoint { .. }))
    ));
    assert!(
        matches!(
            reduced.reorder(&target[..2]),
            Err(TypeError::Name(NameError::DuplicateJoint { .. }))
        ),
        "the reorder of curobo-types is the typed name error"
    );

    let anonymous = JointState::from_position(
        Tensor::new(&[reduction.dof()], vec![0.0; reduction.dof()]).expect("the state is dense"),
        None,
    )
    .expect("an anonymous state is valid");
    assert!(matches!(
        append_joints_to_state(&anonymous, &anonymous),
        Err(curobo_kinematics::StateOpsError::State(TypeError::Name(
            NameError::MissingJointNames { .. }
        )))
    ));

    let state = JointState::from_position(
        Tensor::new(&[2, 2, 3, 7], vec![0.0; 84]).expect("the trajectory is dense"),
        Some(model.joint_names().to_vec()),
    )
    .expect("the trajectory names the model joints");
    assert!(trim_joint_state_trajectory(&state, 2, 3).is_ok());
    assert!(trim_joint_state_trajectory(&state, 3, 4).is_err());
    assert!(get_joint_state_at_horizon_index(&state, 3).is_err());
    assert!(index_joint_state_dof(&state, &[7]).is_err());
    assert!(gather_joint_state_by_seed(&state, &[vec![2, 0], vec![0, 1]]).is_err());
    let mut source = state.clone();
    source.position_mut().data_mut()[0] = 1.0;
    assert!(copy_joint_state_at_index(&state, &source, 2).is_err());
}
