// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_solver::{IkSolver, IkSolverCfg};
use curobo_types::{GoalToolPose, JointState, Tensor};
use pyo3::prelude::*;

use crate::error::{require_finite, value_error};
use crate::scene::Scene;

pub(crate) fn joint_state(joint_names: &[String], positions: Vec<f32>) -> PyResult<JointState> {
    require_finite("joint_positions", &positions)?;
    let shape = [1, positions.len()];
    let position = Tensor::new(&shape, positions)
        .map_err(|error| value_error("joint position tensor", error))?;
    JointState::from_position(position, Some(joint_names.to_vec()))
        .map_err(|error| value_error("invalid joint state", error))
}

#[pyclass(module = "curobo_py._native", frozen)]
pub(crate) struct IkSolution {
    #[pyo3(get)]
    pub success: bool,
    #[pyo3(get)]
    pub positions: Vec<f32>,
    #[pyo3(get)]
    pub joint_names: Vec<String>,
    #[pyo3(get)]
    pub position_error: f32,
    #[pyo3(get)]
    pub rotation_error: f32,
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct Robot {
    model: KinematicsModel,
    kinematics: Kinematics,
    ik: IkSolver,
}

#[pymethods]
impl Robot {
    #[new]
    fn new(robot_yaml: &str, assets_root: &str) -> PyResult<Self> {
        let model = KinematicsModel::from_robot_file(robot_yaml, assets_root)
            .map_err(|error| value_error("load robot model", error))?;
        let kinematics = Kinematics::new(model.clone());
        let ik = IkSolver::new(kinematics.clone(), IkSolverCfg::default())
            .map_err(|error| value_error("construct IK solver", error))?;
        Ok(Self {
            model,
            kinematics,
            ik,
        })
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.model.joint_names().to_vec()
    }

    #[getter]
    fn tool_frames(&self) -> Vec<String> {
        self.kinematics.tool_frames().to_vec()
    }

    fn forward(&self, positions: Vec<f32>) -> PyResult<BTreeMap<String, Vec<f32>>> {
        let state = joint_state(self.model.joint_names(), positions)?;
        let result = self
            .kinematics
            .forward(&state)
            .map_err(|error| value_error("forward kinematics", error))?;
        let mut poses = BTreeMap::new();
        for frame in self.kinematics.tool_frames() {
            let pose = result
                .tool_poses()
                .get_link_pose(frame)
                .map_err(|error| value_error("tool pose", error))?;
            let mut values = pose.position().data().to_vec();
            values.extend_from_slice(pose.quaternion().data());
            require_finite(frame, &values)?;
            poses.insert(frame.clone(), values);
        }
        Ok(poses)
    }

    #[pyo3(signature = (frame, pose, seed=None))]
    fn solve_ik(
        &mut self,
        frame: &str,
        pose: [f32; 7],
        seed: Option<Vec<f32>>,
    ) -> PyResult<IkSolution> {
        require_finite("target_pose", &pose)?;
        let position = Tensor::new(&[1, 1, 1, 1, 3], vec![pose[0], pose[1], pose[2]])
            .map_err(|error| value_error("target position", error))?;
        let quaternion = Tensor::new(&[1, 1, 1, 1, 4], vec![pose[3], pose[4], pose[5], pose[6]])
            .map_err(|error| value_error("target quaternion", error))?;
        let goal = GoalToolPose::new(vec![frame.to_owned()], position, quaternion)
            .map_err(|error| value_error("IK goal", error))?;
        let current = seed
            .map(|values| joint_state(self.model.joint_names(), values))
            .transpose()?;
        let result = self
            .ik
            .solve_pose(&goal, current.as_ref(), None, 1)
            .map_err(|error| value_error("IK solve", error))?;
        let success = *result
            .success()
            .first()
            .ok_or_else(|| value_error("IK result", "solver returned no rows"))?;
        let dof = result.dof();
        let positions = result
            .solution()
            .data()
            .get(..dof)
            .ok_or_else(|| value_error("IK result", "solution is shorter than the joint count"))?
            .to_vec();
        require_finite("IK solution", &positions)?;
        let position_error = *result
            .position_error()
            .data()
            .first()
            .ok_or_else(|| value_error("IK result", "position error is missing"))?;
        let rotation_error = *result
            .rotation_error()
            .data()
            .first()
            .ok_or_else(|| value_error("IK result", "rotation error is missing"))?;
        Ok(IkSolution {
            success,
            positions,
            joint_names: self.model.joint_names().to_vec(),
            position_error,
            rotation_error,
        })
    }

    fn update_scene(&mut self, scene: PyRef<'_, Scene>) -> PyResult<()> {
        self.ik.update_world(scene.build()?);
        self.ik.reset_seed();
        Ok(())
    }
}

impl Robot {
    pub(crate) fn model(&self) -> &KinematicsModel {
        &self.model
    }
}
