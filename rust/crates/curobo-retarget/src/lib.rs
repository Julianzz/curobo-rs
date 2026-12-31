// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Motion retargeting between human and robot embodiments.
//!
//! The public surface follows `curobo/motion_retargeter.py`:
//! [`SequenceGoalToolPose`] holds time-first tool-pose goals and
//! [`MotionRetargeter::solve_sequence`] returns one [`RetargetResult`] with
//! joint positions stacked as `[num_envs, num_frames, num_dof]`.
//! Python-oracle parity remains G3-blocked (no CUDA host in this workspace).

use curobo_types::{GoalToolPose, JointState, ShapeError, Tensor, TypeError};
use std::fmt;

/// Typed failures for retargeting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetargetError {
    /// The sequence or one of its tensor dimensions is empty.
    EmptySequence,
    /// An input contains NaN or infinity.
    NonFiniteInput,
    /// A named tool frame is not present in the goal batch.
    UnknownFrame(String),
    /// Two mappings target the same robot joint.
    DuplicateJoint(String),
    /// A mapped joint is not in the configured joint order.
    MissingJoint(String),
    /// A required dimension is zero or inconsistent.
    ShapeMismatch {
        /// Name of the dimension that failed validation.
        what: &'static str,
        /// Required size of that dimension.
        expected: usize,
        /// Observed size of that dimension.
        got: usize,
    },
    /// The goal batch environment count differs from the configured count.
    EnvironmentMismatch {
        /// Environment count required by the retarget configuration.
        expected: usize,
        /// Environment count found in the goal batch.
        got: usize,
    },
    /// A frame index is outside the sequence.
    FrameOutOfRange {
        /// Zero-based frame index that was requested.
        frame: usize,
        /// Number of frames available in the sequence.
        num_frames: usize,
    },
    /// A config value is invalid.
    InvalidConfig(String),
    /// Wrapped shape/type error from `curobo-types`.
    Type(String),
}

impl fmt::Display for RetargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySequence => f.write_str("empty retarget sequence"),
            Self::NonFiniteInput => f.write_str("non-finite retarget input"),
            Self::UnknownFrame(name) => write!(f, "unknown tool frame: {name}"),
            Self::DuplicateJoint(name) => write!(f, "duplicate target joint: {name}"),
            Self::MissingJoint(name) => write!(f, "mapped joint is not configured: {name}"),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected}, got {got}"),
            Self::EnvironmentMismatch { expected, got } => {
                write!(f, "environment count: expected {expected}, got {got}")
            }
            Self::FrameOutOfRange { frame, num_frames } => {
                write!(f, "frame {frame} outside sequence of {num_frames} frames")
            }
            Self::InvalidConfig(message) => write!(f, "invalid retarget config: {message}"),
            Self::Type(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for RetargetError {}

impl From<ShapeError> for RetargetError {
    fn from(error: ShapeError) -> Self {
        Self::Type(error.to_string())
    }
}

impl From<TypeError> for RetargetError {
    fn from(error: TypeError) -> Self {
        Self::Type(error.to_string())
    }
}

/// One human link rotation mapped to one robot revolute joint.
#[derive(Debug, Clone, PartialEq)]
pub struct RetargetLinkMapping {
    /// Source tool frame in the goal batch.
    pub source_frame: String,
    /// Target robot joint name.
    pub joint_name: String,
    /// Rotation axis in the source frame; normalized on use.
    pub axis: [f32; 3],
    /// Radians of target joint motion per radian about `axis`.
    pub scale: f32,
    /// Target joint value at the reference pose.
    pub offset: f32,
    /// Reference orientation (`wxyz`) of the source frame.
    pub reference_quaternion: [f32; 4],
}

/// Retargeting policy for a fixed robot embodiment.
#[derive(Debug, Clone, PartialEq)]
pub struct RetargetConfig {
    /// Number of environments processed by every solve.
    pub num_envs: usize,
    /// Robot joint order; output uses this order.
    pub joint_names: Vec<String>,
    /// Joint positions used for joints without an explicit mapping.
    pub default_positions: Vec<f32>,
    /// Source-link to target-joint mappings.
    pub mappings: Vec<RetargetLinkMapping>,
    /// Goal position tolerance in meters (`motion_retargeter_cfg.py:63`).
    pub position_tolerance: f32,
    /// Goal orientation tolerance in radians (`motion_retargeter_cfg.py:67`).
    pub orientation_tolerance: f32,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            num_envs: 1,
            joint_names: Vec::new(),
            default_positions: Vec::new(),
            mappings: Vec::new(),
            position_tolerance: 0.005,
            orientation_tolerance: 0.05,
        }
    }
}

fn validate_frames(frames: &[String]) -> Result<(), RetargetError> {
    for (index, frame) in frames.iter().enumerate() {
        if frame.is_empty() {
            return Err(RetargetError::InvalidConfig(
                "tool frame name must not be empty".to_owned(),
            ));
        }
        if frames[..index].contains(frame) {
            return Err(RetargetError::InvalidConfig(format!(
                "duplicate tool frame: {frame}"
            )));
        }
    }
    Ok(())
}

fn normalize_vec3(vector: [f32; 3]) -> Result<[f32; 3], RetargetError> {
    if !vector.iter().all(|v| v.is_finite()) {
        return Err(RetargetError::NonFiniteInput);
    }
    let norm = (vector.iter().map(|v| v * v).sum::<f32>()).sqrt();
    if norm <= 1e-8 {
        return Err(RetargetError::InvalidConfig(
            "axis must have non-zero length".to_owned(),
        ));
    }
    Ok([vector[0] / norm, vector[1] / norm, vector[2] / norm])
}

fn normalize_quat(quaternion: [f32; 4]) -> Result<[f32; 4], RetargetError> {
    if !quaternion.iter().all(|v| v.is_finite()) {
        return Err(RetargetError::NonFiniteInput);
    }
    let norm = (quaternion.iter().map(|v| v * v).sum::<f32>()).sqrt();
    if norm <= 1e-8 {
        return Err(RetargetError::NonFiniteInput);
    }
    Ok([
        quaternion[0] / norm,
        quaternion[1] / norm,
        quaternion[2] / norm,
        quaternion[3] / norm,
    ])
}

fn quaternion_conjugate(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn quaternion_product(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quaternion_axis_angle(q: [f32; 4]) -> ([f32; 3], f32) {
    let mut q = q;
    if q[0] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    let vector = [q[1], q[2], q[3]];
    let norm = (vector.iter().map(|v| v * v).sum::<f32>()).sqrt();
    if norm < 1e-8 {
        return ([0.0, 0.0, 1.0], 0.0);
    }
    let angle = 2.0 * norm.atan2(q[0]);
    (
        [vector[0] / norm, vector[1] / norm, vector[2] / norm],
        angle,
    )
}

/// Time-first sequence of tool-pose goals.
///
/// Layout matches Python `SequenceGoalToolPose`: `[num_frames, num_envs,
/// num_links, num_goalset, 3|4]`, with `wxyz` quaternions.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceGoalToolPose {
    tool_frames: Vec<String>,
    position: Tensor,
    quaternion: Tensor,
}

impl SequenceGoalToolPose {
    /// Build and validate a time-first tool-pose sequence.
    pub fn new(
        tool_frames: Vec<String>,
        position: Tensor,
        quaternion: Tensor,
    ) -> Result<Self, RetargetError> {
        if position.rank() != 5 || quaternion.rank() != 5 {
            return Err(RetargetError::InvalidConfig(
                "sequence tensors must be rank 5".to_owned(),
            ));
        }
        if position.shape().contains(&0) || quaternion.shape().contains(&0) {
            return Err(RetargetError::EmptySequence);
        }
        if position.shape()[..4] != quaternion.shape()[..4] {
            let axis = position.shape()[..4]
                .iter()
                .zip(quaternion.shape()[..4].iter())
                .position(|(p, q)| p != q)
                .unwrap_or(0);
            return Err(RetargetError::ShapeMismatch {
                what: "sequence position/quaternion leading shape",
                expected: position.shape()[axis],
                got: quaternion.shape()[axis],
            });
        }
        if position.shape()[4] != 3 || quaternion.shape()[4] != 4 {
            return Err(RetargetError::InvalidConfig(format!(
                "sequence trailing dims must be 3 and 4, got {} and {}",
                position.shape()[4],
                quaternion.shape()[4]
            )));
        }
        if tool_frames.len() != position.shape()[2] {
            return Err(RetargetError::ShapeMismatch {
                what: "sequence tool frame count",
                expected: position.shape()[2],
                got: tool_frames.len(),
            });
        }
        validate_frames(&tool_frames)?;
        if !position.is_finite() || !quaternion.is_finite() {
            return Err(RetargetError::NonFiniteInput);
        }
        Ok(Self {
            tool_frames,
            position,
            quaternion,
        })
    }

    /// Tool frame names in link-dimension order.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Sequence positions `[F, E, L, G, 3]`.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Sequence `wxyz` quaternions `[F, E, L, G, 4]`.
    pub fn quaternion(&self) -> &Tensor {
        &self.quaternion
    }

    /// Full sequence shape `[F, E, L, G, 3]`.
    pub fn shape(&self) -> &[usize] {
        self.position.shape()
    }

    /// Number of frames.
    pub fn num_frames(&self) -> usize {
        self.shape()[0]
    }

    /// Number of environments.
    pub fn num_envs(&self) -> usize {
        self.shape()[1]
    }

    /// Number of tool links.
    pub fn num_links(&self) -> usize {
        self.shape()[2]
    }

    /// Number of goalset poses per link.
    pub fn num_goalset(&self) -> usize {
        self.shape()[3]
    }

    /// Extract one frame as a `GoalToolPose` shaped `[E, 1, L, G, 3|4]`.
    pub fn get_frame(&self, frame: usize) -> Result<GoalToolPose, RetargetError> {
        if frame >= self.num_frames() {
            return Err(RetargetError::FrameOutOfRange {
                frame,
                num_frames: self.num_frames(),
            });
        }
        let shape = self.shape();
        let mut positions = Vec::with_capacity(shape[1] * shape[2] * shape[3] * 3);
        let mut quaternions = Vec::with_capacity(shape[1] * shape[2] * shape[3] * 4);
        for env in 0..shape[1] {
            for link in 0..shape[2] {
                for goal in 0..shape[3] {
                    for component in 0..3 {
                        positions.push(self.position.get(&[frame, env, link, goal, component])?);
                    }
                    for component in 0..4 {
                        quaternions
                            .push(self.quaternion.get(&[frame, env, link, goal, component])?);
                    }
                }
            }
        }
        let position = Tensor::new(&[shape[1], 1, shape[2], shape[3], 3], positions)?;
        let quaternion = Tensor::new(&[shape[1], 1, shape[2], shape[3], 4], quaternions)?;
        Ok(GoalToolPose::new(
            self.tool_frames.clone(),
            position,
            quaternion,
        )?)
    }
}

/// Output of `MotionRetargeter`, matching Python `RetargetResult`.
#[derive(Debug, Clone)]
pub struct RetargetResult {
    /// `[B, D]` for one frame, `[num_envs, num_frames, num_dof]` for a sequence.
    pub joint_state: JointState,
    /// Reserved for trajectory-based retargeting; `None` for joint mapping.
    pub trajectory: Option<JointState>,
}

#[derive(Debug, Clone)]
struct CompiledMapping {
    source_frame: String,
    joint_index: usize,
    axis: [f32; 3],
    reference_quaternion: [f32; 4],
    scale: f32,
    offset: f32,
}

/// Deterministic human-to-robot retargeter for configured joint channels.
#[derive(Debug, Clone)]
pub struct MotionRetargeter {
    config: RetargetConfig,
    mappings: Vec<CompiledMapping>,
}

impl MotionRetargeter {
    /// Validate `config` and compile normalized mapping vectors.
    pub fn new(config: RetargetConfig) -> Result<Self, RetargetError> {
        if config.num_envs == 0 {
            return Err(RetargetError::InvalidConfig(
                "num_envs must be positive".to_owned(),
            ));
        }
        if config.joint_names.is_empty() {
            return Err(RetargetError::InvalidConfig(
                "joint_names must not be empty".to_owned(),
            ));
        }
        if config.default_positions.len() != config.joint_names.len() {
            return Err(RetargetError::ShapeMismatch {
                what: "default_positions length",
                expected: config.joint_names.len(),
                got: config.default_positions.len(),
            });
        }
        if !config.default_positions.iter().all(|v| v.is_finite()) {
            return Err(RetargetError::NonFiniteInput);
        }
        for tolerance in [config.position_tolerance, config.orientation_tolerance] {
            if !tolerance.is_finite() || tolerance <= 0.0 {
                return Err(RetargetError::InvalidConfig(
                    "tolerances must be positive and finite".to_owned(),
                ));
            }
        }
        validate_frames(&config.joint_names)?;
        let mut mappings = Vec::with_capacity(config.mappings.len());
        let mut targets: Vec<&str> = Vec::new();
        for mapping in &config.mappings {
            if mapping.source_frame.is_empty() {
                return Err(RetargetError::InvalidConfig(
                    "mapping source_frame must not be empty".to_owned(),
                ));
            }
            if !config.joint_names.contains(&mapping.joint_name) {
                return Err(RetargetError::MissingJoint(mapping.joint_name.clone()));
            }
            if targets.contains(&mapping.joint_name.as_str()) {
                return Err(RetargetError::DuplicateJoint(mapping.joint_name.clone()));
            }
            if !mapping.scale.is_finite() || !mapping.offset.is_finite() {
                return Err(RetargetError::NonFiniteInput);
            }
            targets.push(&mapping.joint_name);
            let joint_index = config
                .joint_names
                .iter()
                .position(|name| name == &mapping.joint_name)
                .ok_or_else(|| RetargetError::MissingJoint(mapping.joint_name.clone()))?;
            mappings.push(CompiledMapping {
                source_frame: mapping.source_frame.clone(),
                joint_index,
                axis: normalize_vec3(mapping.axis)?,
                reference_quaternion: normalize_quat(mapping.reference_quaternion)?,
                scale: mapping.scale,
                offset: mapping.offset,
            });
        }
        Ok(Self { config, mappings })
    }

    /// Config used to build this retargeter.
    pub fn config(&self) -> &RetargetConfig {
        &self.config
    }

    /// Clear warm-start or previous-solution state.
    ///
    /// The single-axis mapping implementation is stateless, so this is an
    /// explicit no-op that matches the Python `MotionRetargeter.reset` contract.
    pub fn reset(&mut self) {}

    /// Robot joint names in output order.
    pub fn joint_names(&self) -> &[String] {
        &self.config.joint_names
    }

    /// Retarget one `[B, 1, L, G, 3|4]` goal batch to `[B, num_dof]`.
    pub fn solve_frame(&self, goal: &GoalToolPose) -> Result<RetargetResult, RetargetError> {
        let shape = goal.position().shape();
        if shape[1] != 1 {
            return Err(RetargetError::ShapeMismatch {
                what: "goal_tool_pose.horizon",
                expected: 1,
                got: shape[1],
            });
        }
        if shape[0] != self.config.num_envs {
            return Err(RetargetError::EnvironmentMismatch {
                expected: self.config.num_envs,
                got: shape[0],
            });
        }
        let dof = self.config.joint_names.len();
        let mut data = vec![0.0_f32; shape[0] * dof];
        for env in 0..shape[0] {
            for joint in 0..dof {
                data[env * dof + joint] = self.config.default_positions[joint];
            }
            self.fill_mappings(
                goal.tool_frames(),
                goal.quaternion(),
                &[env, 0],
                &[0],
                |joint, value| data[env * dof + joint] = value,
            )?;
        }
        let position = Tensor::new(&[shape[0], dof], data)?;
        Ok(RetargetResult {
            joint_state: JointState::from_position(
                position,
                Some(self.config.joint_names.clone()),
            )?,
            trajectory: None,
        })
    }

    /// Retarget a time-first sequence to `[num_envs, num_frames, num_dof]`.
    pub fn solve_sequence(
        &self,
        sequence: &SequenceGoalToolPose,
    ) -> Result<RetargetResult, RetargetError> {
        if sequence.num_envs() != self.config.num_envs {
            return Err(RetargetError::EnvironmentMismatch {
                expected: self.config.num_envs,
                got: sequence.num_envs(),
            });
        }
        let shape = sequence.shape();
        let dof = self.config.joint_names.len();
        let mut data = vec![0.0_f32; shape[1] * shape[0] * dof];
        for frame in 0..shape[0] {
            for env in 0..shape[1] {
                let base = (env * shape[0] + frame) * dof;
                data[base..base + dof].copy_from_slice(&self.config.default_positions);
                self.fill_mappings(
                    sequence.tool_frames(),
                    sequence.quaternion(),
                    &[frame, env],
                    &[0],
                    |joint, value| data[base + joint] = value,
                )?;
            }
        }
        let position = Tensor::new(&[shape[1], shape[0], dof], data)?;
        Ok(RetargetResult {
            joint_state: JointState::from_position(
                position,
                Some(self.config.joint_names.clone()),
            )?,
            trajectory: None,
        })
    }

    fn fill_mappings<F>(
        &self,
        frames: &[String],
        quaternions: &Tensor,
        prefix: &[usize],
        trailing: &[usize],
        mut write: F,
    ) -> Result<(), RetargetError>
    where
        F: FnMut(usize, f32),
    {
        for mapping in &self.mappings {
            let link = frames
                .iter()
                .position(|name| name == &mapping.source_frame)
                .ok_or_else(|| RetargetError::UnknownFrame(mapping.source_frame.clone()))?;
            let mut index = prefix.to_vec();
            index.push(link);
            index.extend_from_slice(trailing);
            let quaternion = read_quaternion(quaternions, &index)?;
            let value = joint_target(quaternion, mapping)?;
            write(mapping.joint_index, value);
        }
        Ok(())
    }
}

fn read_quaternion(tensor: &Tensor, link_prefix: &[usize]) -> Result<[f32; 4], RetargetError> {
    let mut quaternion = [0.0_f32; 4];
    for (component, value) in quaternion.iter_mut().enumerate() {
        let mut index = link_prefix.to_vec();
        index.push(component);
        *value = tensor.get(&index)?;
    }
    Ok(quaternion)
}

fn joint_target(quaternion: [f32; 4], mapping: &CompiledMapping) -> Result<f32, RetargetError> {
    let quaternion = normalize_quat(quaternion)?;
    let relative = quaternion_product(
        quaternion_conjugate(mapping.reference_quaternion),
        quaternion,
    );
    let (axis, angle) = quaternion_axis_angle(relative);
    let projection =
        axis[0] * mapping.axis[0] + axis[1] * mapping.axis[1] + axis[2] * mapping.axis[2];
    Ok(mapping.scale * angle * projection + mapping.offset)
}

#[cfg(test)]
mod retarget_golden {
    use super::*;

    // position_tolerance: curobo/_src/motion/motion_retargeter_cfg.py:63.
    const POSITION_TOLERANCE: f32 = 0.005;
    // orientation_tolerance: curobo/_src/motion/motion_retargeter_cfg.py:67.
    const ORIENTATION_TOLERANCE: f32 = 0.05;
    const JOINT_TOLERANCE: f32 = 1e-5;

    fn quaternion_from_axis_angle(axis: [f32; 3], angle: f32) -> [f32; 4] {
        let unit = normalize_vec3(axis).expect("test axis");
        let half = angle * 0.5;
        let sine = half.sin();
        [half.cos(), unit[0] * sine, unit[1] * sine, unit[2] * sine]
    }

    fn config() -> RetargetConfig {
        RetargetConfig {
            num_envs: 2,
            joint_names: vec!["j0".into(), "j1".into(), "j2".into(), "unused".into()],
            default_positions: vec![0.0, 0.0, 0.0, 0.42],
            mappings: vec![
                RetargetLinkMapping {
                    source_frame: "left_wrist".into(),
                    joint_name: "j0".into(),
                    axis: [0.0, 0.0, 1.0],
                    scale: 1.0,
                    offset: 0.0,
                    reference_quaternion: [1.0, 0.0, 0.0, 0.0],
                },
                RetargetLinkMapping {
                    source_frame: "right_wrist".into(),
                    joint_name: "j1".into(),
                    axis: [0.0, 1.0, 0.0],
                    scale: 0.5,
                    offset: 0.1,
                    reference_quaternion: [1.0, 0.0, 0.0, 0.0],
                },
                RetargetLinkMapping {
                    source_frame: "head".into(),
                    joint_name: "j2".into(),
                    axis: [1.0, 0.0, 0.0],
                    scale: 1.0,
                    offset: 0.0,
                    reference_quaternion: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            position_tolerance: POSITION_TOLERANCE,
            orientation_tolerance: ORIENTATION_TOLERANCE,
        }
    }

    fn build_sequence(expected: &[[[f32; 3]; 2]]) -> SequenceGoalToolPose {
        let frames = vec![
            "left_wrist".to_owned(),
            "right_wrist".to_owned(),
            "head".to_owned(),
        ];
        let num_frames = expected.len();
        let position = vec![0.0_f32; num_frames * 2 * 3 * 3];
        let mut quaternion = vec![0.0_f32; num_frames * 2 * 3 * 4];
        for (frame, envs) in expected.iter().enumerate() {
            for (env, joints) in envs.iter().enumerate() {
                let rotations = [
                    quaternion_from_axis_angle([0.0, 0.0, 1.0], joints[0]),
                    quaternion_from_axis_angle([0.0, 1.0, 0.0], (joints[1] - 0.1) / 0.5),
                    quaternion_from_axis_angle([1.0, 0.0, 0.0], joints[2]),
                ];
                for (link, q) in rotations.iter().enumerate() {
                    let q_offset = ((frame * 2 + env) * 3 + link) * 4;
                    quaternion[q_offset..q_offset + 4].copy_from_slice(q);
                }
            }
        }
        SequenceGoalToolPose::new(
            frames,
            Tensor::new(&[num_frames, 2, 3, 1, 3], position).expect("position tensor"),
            Tensor::new(&[num_frames, 2, 3, 1, 4], quaternion).expect("quaternion tensor"),
        )
        .expect("sequence")
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn retarget_golden_sequence_and_frame_roundtrip() {
        let expected = [
            [[0.30, 0.25, -0.10], [-0.20, 0.45, 0.15]],
            [[0.55, -0.05, 0.20], [0.10, 0.35, -0.25]],
            [[-0.15, 0.50, 0.05], [0.40, -0.15, 0.30]],
        ];
        let retargeter = MotionRetargeter::new(config()).expect("retargeter");
        let sequence = build_sequence(&expected);
        let result = retargeter
            .solve_sequence(&sequence)
            .expect("solve_sequence");
        assert_eq!(result.joint_state.position().shape(), &[2, 3, 4]);
        assert!(result.trajectory.is_none());
        assert_eq!(
            result.joint_state.joint_names().map(|names| names.len()),
            Some(4)
        );
        for (frame, envs) in expected.iter().enumerate() {
            for (env, joints) in envs.iter().enumerate() {
                for (joint, value) in joints.iter().enumerate() {
                    let actual = result
                        .joint_state
                        .position()
                        .get(&[env, frame, joint])
                        .expect("joint value");
                    assert_close(actual, *value, JOINT_TOLERANCE, "sequence joint");
                }
            }
        }
        let unused = result
            .joint_state
            .position()
            .get(&[0, 0, 3])
            .expect("unmapped joint");
        assert_close(unused, 0.42, JOINT_TOLERANCE, "unmapped default joint");

        let goal = sequence.get_frame(1).expect("frame goal");
        let frame_result = retargeter.solve_frame(&goal).expect("solve_frame");
        assert_eq!(frame_result.joint_state.position().shape(), &[2, 4]);
        for env in 0..2 {
            for joint in 0..3 {
                let from_frame = frame_result
                    .joint_state
                    .position()
                    .get(&[env, joint])
                    .expect("frame joint");
                let from_sequence = result
                    .joint_state
                    .position()
                    .get(&[env, 1, joint])
                    .expect("sequence joint");
                assert_close(
                    from_frame,
                    from_sequence,
                    JOINT_TOLERANCE,
                    "frame consistency",
                );
            }
        }
    }

    #[test]
    fn retarget_golden_documents_tolerances_and_rejects_bad_inputs() {
        let configuration = config();
        assert_close(
            configuration.position_tolerance,
            0.005,
            1e-9,
            "position tolerance",
        );
        assert_close(
            configuration.orientation_tolerance,
            0.05,
            1e-9,
            "orientation tolerance",
        );
        let retargeter = MotionRetargeter::new(configuration.clone()).expect("retargeter");

        let empty = SequenceGoalToolPose::new(
            vec!["left_wrist".into()],
            Tensor::new(&[0, 2, 1, 1, 3], Vec::new()).expect("empty position"),
            Tensor::new(&[0, 2, 1, 1, 4], Vec::new()).expect("empty quaternion"),
        );
        assert_eq!(empty.err(), Some(RetargetError::EmptySequence));

        let leading_mismatch = SequenceGoalToolPose::new(
            vec!["left_wrist".into(), "right_wrist".into(), "head".into()],
            Tensor::new(&[1, 2, 3, 1, 3], vec![0.0; 18]).expect("position batch"),
            Tensor::new(&[1, 3, 2, 1, 4], vec![1.0; 24]).expect("quaternion batch"),
        );
        assert_eq!(
            leading_mismatch.err(),
            Some(RetargetError::ShapeMismatch {
                what: "sequence position/quaternion leading shape",
                expected: 2,
                got: 3,
            })
        );

        let wrong_envs = build_sequence(&[[[0.0, 0.1, 0.0], [0.0, 0.1, 0.0]]]);
        let bad = SequenceGoalToolPose::new(
            wrong_envs.tool_frames().to_vec(),
            Tensor::new(&[1, 3, 3, 1, 3], vec![0.0; 27]).expect("batch"),
            Tensor::new(&[1, 3, 3, 1, 4], vec![1.0; 36]).expect("quaternion"),
        )
        .expect("three-env sequence");
        assert_eq!(
            retargeter.solve_sequence(&bad).err(),
            Some(RetargetError::EnvironmentMismatch {
                expected: 2,
                got: 3
            })
        );

        let mut missing_frame = configuration.clone();
        missing_frame.mappings[0].source_frame = "missing".into();
        let bad_mapping = MotionRetargeter::new(missing_frame).expect("retargeter");
        assert_eq!(
            bad_mapping.solve_sequence(&wrong_envs).err(),
            Some(RetargetError::UnknownFrame("missing".into()))
        );
    }

    #[test]
    fn retarget_reset_is_callable_and_preserves_axis_mapping() {
        let mut retargeter = MotionRetargeter::new(config()).expect("retargeter");
        let sequence = build_sequence(&[[[0.30, 0.25, -0.10], [-0.20, 0.45, 0.15]]]);
        let before = retargeter
            .solve_sequence(&sequence)
            .expect("solve before reset");
        retargeter.reset();
        let after = retargeter
            .solve_sequence(&sequence)
            .expect("solve after reset");
        assert_eq!(
            before.joint_state.position().shape(),
            after.joint_state.position().shape()
        );
        assert_eq!(
            before.joint_state.position().data(),
            after.joint_state.position().data()
        );
    }
}
