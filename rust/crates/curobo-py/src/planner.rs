// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_kinematics::Kinematics;
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_solver::TrajOptConfig;
use pyo3::prelude::*;

use crate::error::{planner_error, require_finite, value_error};
use crate::robot::{Robot, joint_state};
use crate::scene::Scene;

#[pyclass(module = "curobo_py._native", frozen)]
pub(crate) struct PlannerSolution {
    #[pyo3(get)]
    pub success: bool,
    #[pyo3(get)]
    pub status: String,
    #[pyo3(get)]
    pub positions: Vec<f32>,
    #[pyo3(get)]
    pub joint_names: Vec<String>,
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct Planner {
    planner: MotionPlanner,
    joint_names: Vec<String>,
    max_attempts: usize,
}

#[pymethods]
impl Planner {
    #[new]
    #[pyo3(signature = (robot, scene=None))]
    fn new(robot: PyRef<'_, Robot>, scene: Option<PyRef<'_, Scene>>) -> PyResult<Self> {
        let built_scene = scene.map(|scene| scene.build()).transpose()?;
        let config = MotionPlannerConfig {
            trajopt: TrajOptConfig {
                scene_capacity: built_scene
                    .as_ref()
                    .map(|scene| scene.capacity())
                    .unwrap_or_default(),
                ..TrajOptConfig::default()
            },
            ..MotionPlannerConfig::default()
        };
        let max_attempts = config.max_attempts;
        let mut planner = MotionPlanner::new(Kinematics::new(robot.model().clone()), config)
            .map_err(|error| value_error("construct motion planner", error))?;
        if let Some(scene) = built_scene {
            planner
                .update_world(scene)
                .map_err(|error| planner_error("construct motion planner", error))?;
        }
        let joint_names = planner.joint_names().to_vec();
        Ok(Self {
            planner,
            joint_names,
            max_attempts,
        })
    }

    fn update_scene(&mut self, scene: PyRef<'_, Scene>) -> PyResult<()> {
        self.planner
            .update_world(scene.build()?)
            .map_err(|error| planner_error("update scene", error))?;
        self.planner.reset_seed();
        Ok(())
    }

    fn plan_cspace(&mut self, start: Vec<f32>, goal: Vec<f32>) -> PyResult<PlannerSolution> {
        let start = joint_state(&self.joint_names, start)?;
        let goal = joint_state(&self.joint_names, goal)?;
        let result = self
            .planner
            .plan_cspace(&start, &goal, self.max_attempts)
            .map_err(|error| value_error("joint-space planning", error))?;
        let positions = result.positions().data().to_vec();
        require_finite("planner positions", &positions)?;
        let success = *result
            .success()
            .first()
            .ok_or_else(|| value_error("planner result", "solver returned no rows"))?;
        Ok(PlannerSolution {
            success,
            status: format!("{:?}", result.status()),
            positions,
            joint_names: result.joint_names().to_vec(),
        })
    }
}
