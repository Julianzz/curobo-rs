// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the fixed-target model-predictive controller.
//!
//! [`NativeMpcController`] wraps [`curobo_solver::MpcController`] behind the
//! reusable native handle so control steps release the GIL and return
//! contiguous float32 NumPy arrays. Robot geometry arrives as a parsed robot
//! configuration JSON string and solver fields as explicit scalars. No CPU
//! claim is made for CUDA graph capture or graph-seed warmup.

use std::path::Path;

use curobo_kinematics::Kinematics;
use curobo_model::{ConfigError, KinematicsModel, ModelError, RobotCfg, UrdfModel};
use curobo_solver::{
    MpcConfig, MpcController, MpcError, MpcFailure, MpcRelativeTransformTarget, MpcReuseCounters,
    MpcStatus,
};
use curobo_types::{GoalToolPose, JointState, Tensor};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyFileNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{require_finite, value_error};
use crate::handle::{NativeHandle, destroy_on_del};

type PyArrayObject = Py<PyAny>;

fn model_error(context: &str, error: ModelError) -> PyErr {
    match error {
        ModelError::Config(ConfigError::Io { path, message }) => PyFileNotFoundError::new_err(
            format!("curobo_py: {context}: failed to read {path}: {message}"),
        ),
        other => value_error(context, other),
    }
}

fn build_kinematics(config_json: &str) -> PyResult<Kinematics> {
    let cfg = RobotCfg::parse(config_json, "<curobo_py.model_predictive_control>")
        .map_err(|error| model_error("ModelPredictiveControl", ModelError::Config(error)))?;
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_deref()
        .ok_or(ModelError::MissingUrdfPath)
        .map_err(|error| model_error("ModelPredictiveControl", error))?;
    let urdf = UrdfModel::from_file(Path::new(urdf_path))
        .map_err(|error| model_error("ModelPredictiveControl", ModelError::Config(error)))?;
    let model = KinematicsModel::from_config(&cfg.kinematics, &urdf)
        .map_err(|error| model_error("ModelPredictiveControl", error))?;
    Ok(Kinematics::new(model))
}

fn mpc_error(context: &str, error: MpcError) -> PyErr {
    match error {
        MpcError::GraphSeedUnsupported(_) => PyNotImplementedError::new_err(format!(
            "curobo_py: {context}: [RUST_BLOCKED_ALGORITHM] {error}"
        )),
        other => crate::error::mpc_error(context, other),
    }
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("model_predictive_control output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn tensor_array(py: Python<'_>, tensor: &Tensor) -> PyResult<PyArrayObject> {
    f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
}

fn joint_state_from_array(
    position: PyReadonlyArrayDyn<'_, f32>,
    context: &str,
) -> PyResult<JointState> {
    let view = position.as_array();
    let shape = view.shape().to_vec();
    let values: Vec<f32> = view.iter().copied().collect();
    if values.is_empty() {
        return Err(value_error(context, "joint state is empty"));
    }
    require_finite(context, &values)?;
    let tensor = Tensor::new(&shape, values).map_err(|error| value_error(context, error))?;
    JointState::from_position(tensor, None).map_err(|error| value_error(context, error))
}

fn joint_state_with_velocity(
    position: PyReadonlyArrayDyn<'_, f32>,
    velocity: Option<PyReadonlyArrayDyn<'_, f32>>,
    context: &str,
) -> PyResult<JointState> {
    let position_view = position.as_array();
    let position_shape = position_view.shape().to_vec();
    let position_values: Vec<f32> = position_view.iter().copied().collect();
    if position_values.is_empty() {
        return Err(value_error(context, "joint state is empty"));
    }
    require_finite(context, &position_values)?;
    let position_tensor = Tensor::new(&position_shape, position_values)
        .map_err(|error| value_error(context, error))?;
    let velocity_tensor = match velocity {
        Some(velocity) => {
            let view = velocity.as_array();
            let shape = view.shape().to_vec();
            let values: Vec<f32> = view.iter().copied().collect();
            require_finite(context, &values)?;
            Some(Tensor::new(&shape, values).map_err(|error| value_error(context, error))?)
        }
        None => None,
    };
    JointState::new(position_tensor, velocity_tensor, None, None, None, None)
        .map_err(|error| value_error(context, error))
}

fn goal_from_arrays(
    tool_frames: Vec<String>,
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<GoalToolPose> {
    let position_view = position.as_array();
    let quaternion_view = quaternion.as_array();
    let position_shape = position_view.shape().to_vec();
    let quaternion_shape = quaternion_view.shape().to_vec();
    let position_values: Vec<f32> = position_view.iter().copied().collect();
    let quaternion_values: Vec<f32> = quaternion_view.iter().copied().collect();
    require_finite(
        "ModelPredictiveControl.goal_tool_poses.position",
        &position_values,
    )?;
    require_finite(
        "ModelPredictiveControl.goal_tool_poses.quaternion",
        &quaternion_values,
    )?;
    let position_tensor = Tensor::new(&position_shape, position_values)
        .map_err(|error| value_error("ModelPredictiveControl.goal_tool_poses.position", error))?;
    let quaternion_tensor = Tensor::new(&quaternion_shape, quaternion_values)
        .map_err(|error| value_error("ModelPredictiveControl.goal_tool_poses.quaternion", error))?;
    GoalToolPose::new(tool_frames, position_tensor, quaternion_tensor)
        .map_err(|error| value_error("ModelPredictiveControl.goal_tool_poses", error))
}

fn relative_target_from_arrays(
    reference_tool_frame: String,
    tool_frames: Vec<String>,
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<MpcRelativeTransformTarget> {
    let position_view = position.as_array();
    let quaternion_view = quaternion.as_array();
    let position_shape = position_view.shape().to_vec();
    let quaternion_shape = quaternion_view.shape().to_vec();
    let position_values: Vec<f32> = position_view.iter().copied().collect();
    let quaternion_values: Vec<f32> = quaternion_view.iter().copied().collect();
    require_finite(
        "ModelPredictiveControl.tool_relative_transform_target.position",
        &position_values,
    )?;
    require_finite(
        "ModelPredictiveControl.tool_relative_transform_target.quaternion",
        &quaternion_values,
    )?;
    let position_tensor = Tensor::new(&position_shape, position_values).map_err(|error| {
        value_error(
            "ModelPredictiveControl.tool_relative_transform_target.position",
            error,
        )
    })?;
    let quaternion_tensor = Tensor::new(&quaternion_shape, quaternion_values).map_err(|error| {
        value_error(
            "ModelPredictiveControl.tool_relative_transform_target.quaternion",
            error,
        )
    })?;
    MpcRelativeTransformTarget::new(
        reference_tool_frame,
        tool_frames,
        position_tensor,
        quaternion_tensor,
    )
    .map_err(|error| {
        mpc_error(
            "ModelPredictiveControl.tool_relative_transform_target",
            error,
        )
    })
}

struct MpcSolveOutput {
    status: &'static str,
    success: bool,
    failure: Option<&'static str>,
    cost: Option<f32>,
    iterations: usize,
    accepted_candidate: Option<usize>,
    candidate_costs: Vec<f32>,
    candidate_dts: Vec<f32>,
    plan: Option<Vec<f32>>,
    plan_shape: Option<Vec<usize>>,
    next_action: Option<Vec<f32>>,
    current: Option<Vec<f32>>,
    dof: usize,
    counters: MpcReuseCounters,
    graph_seed_warmup_requests: u64,
    graph_seed_update_requests: u64,
}

fn controller_snapshot(controller: &MpcController) -> MpcSolveOutput {
    let status = controller.status();
    let (status_name, failure, iterations) = match status {
        MpcStatus::Solved { iterations, .. } => ("solved", None, iterations),
        MpcStatus::Failed {
            failure,
            iterations,
            ..
        } => (
            "failed",
            Some(match failure {
                MpcFailure::Diverged => "diverged",
                MpcFailure::Infeasible => "infeasible",
            }),
            iterations,
        ),
        MpcStatus::Uninitialized => ("uninitialized", Some("uninitialized"), 0),
    };
    let dof = controller.dof();
    let plan = controller.action_sequence().map(|values| values.to_vec());
    let plan_shape = plan.as_ref().map(|_| vec![controller.horizon() + 1, dof]);
    MpcSolveOutput {
        status: status_name,
        success: status.is_success(),
        failure,
        cost: status.cost(),
        iterations,
        accepted_candidate: controller.accepted_candidate(),
        candidate_costs: controller.candidate_costs().to_vec(),
        candidate_dts: controller.candidate_dts().to_vec(),
        plan,
        plan_shape,
        next_action: controller.next_action().map(|values| values.to_vec()),
        current: controller.current_state().map(|values| values.to_vec()),
        dof,
        counters: controller.reuse_counters(),
        graph_seed_warmup_requests: controller.graph_seed_warmup_requests(),
        graph_seed_update_requests: controller.graph_seed_update_requests(),
    }
}

fn solve_output_to_dict<'py>(
    py: Python<'py>,
    output: MpcSolveOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("status", output.status)?;
    dictionary.set_item("success", output.success)?;
    dictionary.set_item("failure", output.failure)?;
    dictionary.set_item("cost", output.cost)?;
    dictionary.set_item("iterations", output.iterations)?;
    dictionary.set_item("accepted_candidate", output.accepted_candidate)?;
    dictionary.set_item("candidate_costs", output.candidate_costs)?;
    dictionary.set_item("candidate_dts", output.candidate_dts)?;
    dictionary.set_item("dof", output.dof)?;
    match (&output.plan_shape, &output.plan) {
        (Some(shape), Some(values)) => {
            dictionary.set_item("plan_shape", shape.clone())?;
            dictionary.set_item("plan", f32_array_dyn(py, shape, values.clone())?)?;
        }
        _ => {
            dictionary.set_item("plan_shape", py.None().into_bound(py))?;
            dictionary.set_item("plan", py.None().into_bound(py))?;
        }
    }
    match &output.next_action {
        Some(values) => {
            dictionary.set_item(
                "next_action",
                f32_array_dyn(py, &[1, output.dof], values.clone())?,
            )?;
        }
        None => {
            dictionary.set_item("next_action", py.None().into_bound(py))?;
        }
    }
    match &output.current {
        Some(values) => {
            dictionary.set_item(
                "current_state",
                f32_array_dyn(py, &[1, output.dof], values.clone())?,
            )?;
        }
        None => {
            dictionary.set_item("current_state", py.None().into_bound(py))?;
        }
    }
    let counters = PyDict::new(py);
    counters.set_item("buffer_allocations", output.counters.buffer_allocations)?;
    counters.set_item("hot_path_allocations", output.counters.hot_path_allocations)?;
    counters.set_item("cold_solves", output.counters.cold_solves)?;
    counters.set_item("warm_solves", output.counters.warm_solves)?;
    counters.set_item("shifts", output.counters.shifts)?;
    counters.set_item("accepted_candidates", output.counters.accepted_candidates)?;
    dictionary.set_item("reuse_counters", counters)?;
    dictionary.set_item(
        "graph_seed_warmup_requests",
        output.graph_seed_warmup_requests,
    )?;
    dictionary.set_item(
        "graph_seed_update_requests",
        output.graph_seed_update_requests,
    )?;
    Ok(dictionary)
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeMpcController {
    handle: NativeHandle<MpcController>,
}

impl Drop for NativeMpcController {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

#[allow(clippy::too_many_arguments)]
#[pymethods]
impl NativeMpcController {
    #[new]
    #[pyo3(signature = (config_json, horizon, iterations, dt, scene_collision_weight, self_collision_weight))]
    fn new(
        config_json: String,
        horizon: usize,
        iterations: usize,
        dt: f32,
        scene_collision_weight: f32,
        self_collision_weight: f32,
    ) -> PyResult<Self> {
        let kinematics = build_kinematics(&config_json)?;
        let candidate_dts = vec![dt * 0.5, dt, dt * 2.0];
        let cfg = MpcConfig {
            horizon,
            iterations,
            dt,
            candidate_dts,
            scene_collision_weight,
            self_collision_weight,
            ..MpcConfig::default()
        };
        let controller = MpcController::setup(kinematics, cfg)
            .map_err(|error| mpc_error("ModelPredictiveControl", error))?;
        Ok(Self {
            handle: NativeHandle::new(controller),
        })
    }

    #[getter]
    fn joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "model_predictive_control joint_names", |controller| {
                controller.joint_names().to_vec()
            })
    }

    #[getter]
    fn tool_frames(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "model_predictive_control tool_frames", |controller| {
                controller.tool_frames().to_vec()
            })
    }

    #[getter]
    fn dof(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle
            .with(py, "model_predictive_control dof", |controller| {
                controller.dof()
            })
    }

    #[getter]
    fn horizon(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle
            .with(py, "model_predictive_control horizon", |controller| {
                controller.horizon()
            })
    }

    #[getter]
    fn scene_collision_weight(&self, py: Python<'_>) -> PyResult<f32> {
        self.handle.with(
            py,
            "model_predictive_control scene_collision_weight",
            |controller| controller.scene_collision_weight(),
        )
    }

    #[getter]
    fn self_collision_weight(&self, py: Python<'_>) -> PyResult<f32> {
        self.handle.with(
            py,
            "model_predictive_control self_collision_weight",
            |controller| controller.self_collision_weight(),
        )
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = self
            .handle
            .with(py, "model_predictive_control stats", |controller| {
                controller_snapshot(controller)
            })?;
        solve_output_to_dict(py, snapshot)
    }

    fn current_state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let state =
            self.handle
                .with(py, "model_predictive_control current_state", |controller| {
                    controller.current_state().map(|values| values.to_vec())
                })?;
        match state {
            Some(values) => {
                let dof =
                    self.handle
                        .with(py, "model_predictive_control current_state dof", |c| {
                            c.dof()
                        })?;
                Ok(f32_array_dyn(py, &[1, dof], values)?)
            }
            None => Ok(py.None()),
        }
    }

    fn update_current_state(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let state =
            joint_state_from_array(position, "ModelPredictiveControl.update_current_state")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_current_state",
            move |controller| controller.update_current_state(&state),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.update_current_state", error))
    }

    fn update_dt(&self, py: Python<'_>, dt: f32) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_dt",
            move |controller| controller.update_dt(dt),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.update_dt", error))
    }

    fn update_goal_joint_state(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.update_goal_state")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_goal_state",
            move |controller| controller.update_goal_joint_state(&state),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.update_goal_state", error))
    }

    fn update_goal_tool_poses(
        &self,
        py: Python<'_>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'_, f32>,
        quaternion: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<bool> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_goal_tool_poses",
            move |controller| controller.update_goal_tool_poses(&goal),
        )?;
        match outcome {
            Ok(()) => Ok(true),
            Err(MpcError::CartesianGoal(_)) => Ok(false),
            Err(error) => Err(mpc_error(
                "ModelPredictiveControl.update_goal_tool_poses",
                error,
            )),
        }
    }

    fn update_tool_relative_transform_target(
        &self,
        py: Python<'_>,
        reference_tool_frame: String,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'_, f32>,
        quaternion: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let target =
            relative_target_from_arrays(reference_tool_frame, tool_frames, position, quaternion)?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_tool_relative_transform_target",
            move |controller| controller.update_tool_relative_transform_target(&target),
        )?;
        outcome.map_err(|error| {
            mpc_error(
                "ModelPredictiveControl.update_tool_relative_transform_target",
                error,
            )
        })
    }

    fn update_seed_trajectory(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let state =
            joint_state_from_array(position, "ModelPredictiveControl.update_seed_trajectory")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_seed_trajectory",
            move |controller| controller.update_seed_trajectory(&state),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.update_seed_trajectory", error))
    }

    fn update_seed_trajectory_from_goal_state(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let state = joint_state_from_array(
            position,
            "ModelPredictiveControl.update_seed_trajectory_from_goal_state",
        )?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_seed_trajectory_from_goal_state",
            move |controller| controller.update_seed_trajectory_from_goal_state(&state),
        )?;
        outcome.map_err(|error| {
            mpc_error(
                "ModelPredictiveControl.update_seed_trajectory_from_goal_state",
                error,
            )
        })
    }

    fn set_default_goal_from_current_state(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.set_default_goal")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control set_default_goal_from_current_state",
            move |controller| controller.set_default_goal_from_current_state(&state),
        )?;
        outcome.map_err(|error| {
            mpc_error(
                "ModelPredictiveControl.set_default_goal_from_current_state",
                error,
            )
        })
    }

    fn prepare_safe_deceleration_trajectory<'py>(
        &self,
        py: Python<'py>,
        position: PyReadonlyArrayDyn<'py, f32>,
        velocity: Option<PyReadonlyArrayDyn<'py, f32>>,
        failed_mask: Vec<bool>,
        deceleration_time: Option<f32>,
        deceleration_profile: Option<String>,
        max_deceleration_time: f32,
    ) -> PyResult<PyArrayObject> {
        let state = joint_state_with_velocity(
            position,
            velocity,
            "ModelPredictiveControl.prepare_safe_deceleration_trajectory",
        )?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control prepare_safe_deceleration_trajectory",
            move |controller| {
                controller.prepare_safe_deceleration_trajectory(
                    &state,
                    &failed_mask,
                    deceleration_time,
                    deceleration_profile.as_deref(),
                    max_deceleration_time,
                )
            },
        )?;
        let tensor = outcome.map_err(|error| {
            mpc_error(
                "ModelPredictiveControl.prepare_safe_deceleration_trajectory",
                error,
            )
        })?;
        tensor_array(py, &tensor)
    }

    fn warmup_graph_seed(&self, py: Python<'_>, num_warmup_iterations: usize) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "model_predictive_control warmup_graph_seed",
            move |controller| controller.warmup_graph_seed(num_warmup_iterations),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.warmup_graph_seed", error))
    }

    fn update_goal_tool_poses_with_graph_seed(
        &self,
        py: Python<'_>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'_, f32>,
        quaternion: PyReadonlyArrayDyn<'_, f32>,
        current_position: Option<PyReadonlyArrayDyn<'_, f32>>,
        use_joint_goal: bool,
    ) -> PyResult<bool> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let current = match current_position {
            Some(position) => Some(joint_state_from_array(
                position,
                "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed",
            )?),
            None => None,
        };
        let outcome = self.handle.with(
            py,
            "model_predictive_control update_goal_tool_poses_with_graph_seed",
            move |controller| {
                controller.update_goal_tool_poses_with_graph_seed(
                    &goal,
                    current.as_ref(),
                    use_joint_goal,
                )
            },
        )?;
        outcome.map_err(|error| {
            mpc_error(
                "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed",
                error,
            )
        })
    }

    fn cold_start_solve<'py>(
        &self,
        py: Python<'py>,
        position: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.cold_start_solve")?;
        let snapshot = self.handle.with(
            py,
            "model_predictive_control cold_start_solve",
            move |controller| -> Result<MpcSolveOutput, MpcError> {
                controller.cold_start_solve(&state)?;
                Ok(controller_snapshot(controller))
            },
        )?;
        let snapshot = snapshot
            .map_err(|error| mpc_error("ModelPredictiveControl.cold_start_solve", error))?;
        solve_output_to_dict(py, snapshot)
    }

    fn warm_start_solve<'py>(
        &self,
        py: Python<'py>,
        position: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.warm_start_solve")?;
        let snapshot = self.handle.with(
            py,
            "model_predictive_control warm_start_solve",
            move |controller| -> Result<MpcSolveOutput, MpcError> {
                controller.warm_start_solve(&state)?;
                Ok(controller_snapshot(controller))
            },
        )?;
        let snapshot = snapshot
            .map_err(|error| mpc_error("ModelPredictiveControl.warm_start_solve", error))?;
        solve_output_to_dict(py, snapshot)
    }

    fn optimize_action_sequence<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = self.handle.with(
            py,
            "model_predictive_control optimize_action_sequence",
            |controller| -> Result<MpcSolveOutput, MpcError> {
                controller.optimize_action_sequence()?;
                Ok(controller_snapshot(controller))
            },
        )?;
        let snapshot = snapshot
            .map_err(|error| mpc_error("ModelPredictiveControl.optimize_action_sequence", error))?;
        solve_output_to_dict(py, snapshot)
    }

    fn optimize_next_action<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = self.handle.with(
            py,
            "model_predictive_control optimize_next_action",
            |controller| -> Result<MpcSolveOutput, MpcError> {
                controller.optimize_next_action()?;
                Ok(controller_snapshot(controller))
            },
        )?;
        let snapshot = snapshot
            .map_err(|error| mpc_error("ModelPredictiveControl.optimize_next_action", error))?;
        solve_output_to_dict(py, snapshot)
    }

    fn reset_robot(&self, py: Python<'_>, position: PyReadonlyArrayDyn<'_, f32>) -> PyResult<()> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.reset_robot")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control reset_robot",
            move |controller| controller.reset_robot(&state),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.reset_robot", error))
    }

    fn reset_robot_id(
        &self,
        py: Python<'_>,
        position: PyReadonlyArrayDyn<'_, f32>,
        robot_ids: Vec<usize>,
    ) -> PyResult<()> {
        let state = joint_state_from_array(position, "ModelPredictiveControl.reset_robot_id")?;
        let outcome = self.handle.with(
            py,
            "model_predictive_control reset_robot_id",
            move |controller| controller.reset_robot_id(&state, &robot_ids),
        )?;
        outcome.map_err(|error| mpc_error("ModelPredictiveControl.reset_robot_id", error))
    }

    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "model_predictive_control reset", |controller| {
                controller.reset();
            })
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }
}

#[allow(dead_code)]
fn assert_native_mpc_controller_send() {
    fn assert_send<T: Send>() {}
    assert_send::<NativeMpcController>();
}
