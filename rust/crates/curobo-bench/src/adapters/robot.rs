// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared Franka artifact state for the arm adapters.

use std::path::Path;

use curobo_io::{ArtifactBundle, ManifestKind};
use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

use crate::{config::repo_root, corpus::BenchProblem, error::BenchmarkError};

/// Artifact-derived model, joint ordering, and reusable goal construction.
pub struct RobotEnv {
    model: KinematicsModel,
    joint_names: Vec<String>,
    defaults: Vec<f32>,
    tool_frame: String,
}

impl RobotEnv {
    /// Opens the Franka artifact and validates its model contract.
    pub fn open(path: &Path) -> Result<Self, BenchmarkError> {
        let bundle = ArtifactBundle::open(path)
            .map_err(|error| BenchmarkError::adapter("setup", "artifact", error))?;
        if bundle.index().robot != "franka" {
            return Err(BenchmarkError::Corpus {
                reason: format!(
                    "artifact declares robot `{}`, expected franka",
                    bundle.index().robot
                ),
            });
        }
        let model = KinematicsModel::from_robot_file(
            repo_root().join("curobo/content/configs/robot/franka.yml"),
            repo_root().join("curobo/content/assets"),
        )
        .map_err(|error| BenchmarkError::adapter("setup", "model", error))?;
        let joint_names = model.joint_names().to_vec();
        if bundle.manifests().kinematics.joint_names != joint_names {
            return Err(BenchmarkError::Corpus {
                reason: "artifact joint order differs from the checked-in model".to_owned(),
            });
        }
        let defaults = bundle
            .load_tensor(ManifestKind::Ik, "default_joint_position")
            .map_err(|error| BenchmarkError::adapter("setup", "default_joint_position", error))?
            .values::<f32>()
            .map_err(|error| BenchmarkError::adapter("setup", "default_joint_position", error))?;
        if defaults.len() != joint_names.len() {
            return Err(BenchmarkError::Corpus {
                reason: format!(
                    "default_joint_position has {} values, expected {}",
                    defaults.len(),
                    joint_names.len()
                ),
            });
        }
        let tool_frame = Kinematics::new(model.clone())
            .tool_frames()
            .first()
            .cloned()
            .ok_or_else(|| BenchmarkError::Corpus {
                reason: "the Franka model declares no tool frame".to_owned(),
            })?;
        Ok(Self {
            model,
            joint_names,
            defaults,
            tool_frame,
        })
    }

    /// Model shared by the arm solvers.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// Joint names in model order.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Tool frame used for tool-pose goals.
    pub fn tool_frame(&self) -> &str {
        &self.tool_frame
    }

    /// Builds the start state for one problem.
    pub fn start_state(&self, problem: &BenchProblem) -> Result<JointState, BenchmarkError> {
        self.state_from_values(&self.defaults, problem)
    }

    /// Builds a perturbed goal state for one problem.
    pub fn goal_state(&self, problem: &BenchProblem) -> Result<JointState, BenchmarkError> {
        let mut values = Vec::with_capacity(self.defaults.len());
        for (index, value) in self.defaults.iter().enumerate() {
            let limit =
                self.model
                    .joint_limits()
                    .get(index)
                    .ok_or_else(|| BenchmarkError::Corpus {
                        reason: format!("joint limit {index} is missing"),
                    })?;
            let delta = problem.delta.get(index).copied().unwrap_or_default();
            values.push((*value + delta).clamp(limit.lower, limit.upper));
        }
        self.state_from_values(&values, problem)
    }

    /// Builds a tool-pose goal from a joint configuration.
    pub fn tool_goal(
        &self,
        kinematics: &Kinematics,
        values: &[f32],
        problem: &BenchProblem,
    ) -> Result<GoalToolPose, BenchmarkError> {
        let state = self.state_from_values(values, problem)?;
        let state = kinematics
            .forward(&state)
            .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))?;
        let tools = state.tool_poses();
        let position = Tensor::new(&[1, 3], tools.position().data().to_vec())
            .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))?;
        let quaternion = Tensor::new(&[1, 4], tools.quaternion().data().to_vec())
            .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))?;
        let pose = Pose::new(position, quaternion)
            .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))?;
        GoalToolPose::from_poses(&[(self.tool_frame.clone(), pose)], 1)
            .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))
    }

    fn state_from_values(
        &self,
        values: &[f32],
        problem: &BenchProblem,
    ) -> Result<JointState, BenchmarkError> {
        let tensor = Tensor::new(&[1, self.joint_names.len()], values.to_vec())
            .map_err(|error| BenchmarkError::adapter("state", &problem.id, error))?;
        JointState::from_position(tensor, Some(self.joint_names.clone()))
            .map_err(|error| BenchmarkError::adapter("state", &problem.id, error))
    }
}
