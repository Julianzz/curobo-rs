// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exception categories for the Python boundary.
//!
//! The Rust crates report typed errors; this module splits them into the three
//! Python categories the facade documents:
//!
//! * `ValueError` ([`value_error`]) for a caller-supplied value, a
//!   configuration, or an argument that fails a documented contract.
//! * `RuntimeError` ([`runtime_error`]) for solver, handle, or live-state
//!   failures that a corrected argument cannot fix: a destroyed handle, a stale
//!   obstacle handle, a non-converged solve, an infeasible path.
//! * `TypeError` ([`type_error`]) for a Python argument of the wrong type or a
//!   request whose dimensions do not match the configured layout.
//!
//! Every message keeps the `curobo_py: <context>: <error>` shape. The typed
//! mappers ([`scene_error`], [`cluster_fit_error`], [`planner_error`],
//! [`ik_error`], [`mpc_error`], [`trajopt_error`], [`trajectory_error`])
//! classify the Rust enum by that split — recursively, so a solver failure that
//! wraps a rejected argument stays a `ValueError` — instead of rendering every
//! variant as `ValueError`. Graph requests dispatch per variant: a wrong joint
//! count is `TypeError`, an out-of-range environment index, non-finite sample,
//! lane limit, or config is `ValueError`, and a state or path rejected by the
//! planner's exact validation is `RuntimeError`.

use std::fmt::Display;

use curobo_collision::{ClusterFitError, SceneError};
use curobo_core::{Quat, Se3, Vec3};
use curobo_graph::GraphError;
use curobo_motion::MotionPlannerError;
use curobo_optim::OptimError;
use curobo_solver::{IkError, MpcError, TrajOptError};
use curobo_trajectory::TrajectoryError;
use pyo3::{
    PyErr, PyResult,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
};

/// The Python exception a typed Rust error maps onto.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Category {
    /// Caller-supplied value, configuration, or request: `ValueError`.
    Config,
    /// Request dimension mismatch: `TypeError`.
    Dimension,
    /// Solver, handle, or live-state failure: `RuntimeError`.
    State,
}

fn categorized(context: &str, error: impl Display, category: Category) -> PyErr {
    match category {
        Category::Config => value_error(context, error),
        Category::State => runtime_error(context, error),
        Category::Dimension => type_error(context, error),
    }
}

/// A caller-supplied value or configuration is invalid (`ValueError`).
pub(crate) fn value_error(context: &str, error: impl Display) -> PyErr {
    PyValueError::new_err(format!("curobo_py: {context}: {error}"))
}

/// A solver, handle, or live-state failure (`RuntimeError`).
pub(crate) fn runtime_error(context: &str, error: impl Display) -> PyErr {
    PyRuntimeError::new_err(format!("curobo_py: {context}: {error}"))
}

/// A Python argument has the wrong type (`TypeError`).
pub(crate) fn type_error(context: &str, error: impl Display) -> PyErr {
    PyTypeError::new_err(format!("curobo_py: {context}: {error}"))
}

fn scene_category(error: &SceneError) -> Category {
    match error {
        // A handle that is no longer (or never was) in a live scene is state.
        SceneError::UnknownObstacle { .. } => Category::State,
        _ => Category::Config,
    }
}

fn optim_category(error: &OptimError) -> Category {
    match error {
        OptimError::Numerical { .. }
        | OptimError::LineSearch { .. }
        | OptimError::Budget { .. } => Category::State,
        _ => Category::Config,
    }
}

fn trajectory_category(error: &TrajectoryError) -> Category {
    match error {
        TrajectoryError::InfeasibleDt { .. }
        | TrajectoryError::Infeasible { .. }
        | TrajectoryError::TorqueInfeasible { .. }
        | TrajectoryError::Dynamics(_) => Category::State,
        _ => Category::Config,
    }
}

fn graph_category(error: &GraphError) -> Category {
    match error {
        // A malformed state has the wrong joint count: a Python argument shape.
        GraphError::InvalidDimension { .. } => Category::Dimension,
        // Caller-shaped request fields the caller can correct.
        GraphError::InvalidConfig(_)
        | GraphError::NonFinite(_)
        | GraphError::LaneLimit { .. }
        | GraphError::EnvIndexOutOfRange { .. } => Category::Config,
        // A state or path that failed the planner's own exact validation.
        GraphError::InvalidPath(_) | GraphError::PathTooLong { .. } => Category::State,
    }
}

fn trajopt_category(error: &TrajOptError) -> Category {
    match error {
        // The endpoint seeder reports request-shaped failures (an unknown tool
        // frame, an unreachable goal) as a string, so a caller can correct it.
        TrajOptError::Ik(_) => Category::Config,
        TrajOptError::Kinematics(_) | TrajOptError::Trajectory(_) | TrajOptError::Internal(_) => {
            Category::State
        }
        TrajOptError::TimeOpt(inner) => trajectory_category(inner),
        TrajOptError::UnsuccessfulResult { .. } | TrajOptError::PaddedResult { .. } => {
            Category::State
        }
        _ => Category::Config,
    }
}

/// Map a [`SceneError`] onto its Python category.
///
/// A stale handle is live-state (`RuntimeError`); a rejected pose, count, voxel
/// coordinate, or capacity request is a caller value (`ValueError`).
pub(crate) fn scene_error(context: &str, error: SceneError) -> PyErr {
    let category = scene_category(&error);
    categorized(context, error, category)
}

/// Map a [`ClusterFitError`] onto its Python category.
///
/// Workspace reservation is a runtime resource failure; a rejected capacity,
/// iteration count, sphere count, pose, rotation, padding, or mesh grid is a
/// caller value.
pub(crate) fn cluster_fit_error(context: &str, error: ClusterFitError) -> PyErr {
    let category = match error {
        ClusterFitError::Allocation { .. } => Category::State,
        _ => Category::Config,
    };
    categorized(context, error, category)
}

/// Map a [`MotionPlannerError`] onto its Python category.
///
/// A destroyed planner or graph failure is runtime state; a solver failure is
/// classified by the error it wraps, so a rejected request stays a
/// `ValueError`; an invalid configuration, request, or batch capacity is a
/// caller value.
pub(crate) fn planner_error(context: &str, error: MotionPlannerError) -> PyErr {
    let category = match &error {
        MotionPlannerError::Destroyed => Category::State,
        MotionPlannerError::Graph(inner) => graph_category(inner),
        MotionPlannerError::Solver(inner) => trajopt_category(inner),
        _ => Category::Config,
    };
    categorized(context, error, category)
}

/// Map an [`IkError`] onto its Python category.
pub(crate) fn ik_error(context: &str, error: IkError) -> PyErr {
    let category = match &error {
        IkError::Scene(inner) => scene_category(inner),
        IkError::Optim(inner) => optim_category(inner),
        _ => Category::Config,
    };
    categorized(context, error, category)
}

/// Map an [`MpcError`] onto its Python category.
pub(crate) fn mpc_error(context: &str, error: MpcError) -> PyErr {
    let category = match &error {
        // A control step before a goal and a measured state were set is state.
        MpcError::Uninitialized => Category::State,
        _ => Category::Config,
    };
    categorized(context, error, category)
}

/// Map a [`TrajOptError`] onto its Python category.
pub(crate) fn trajopt_error(context: &str, error: TrajOptError) -> PyErr {
    let category = trajopt_category(&error);
    categorized(context, error, category)
}

/// Map a [`TrajectoryError`] onto its Python category.
pub(crate) fn trajectory_error(context: &str, error: TrajectoryError) -> PyErr {
    let category = trajectory_category(&error);
    categorized(context, error, category)
}

pub(crate) fn require_finite(name: &str, values: &[f32]) -> PyResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "curobo_py: {name} contains a non-finite value"
        )));
    }
    Ok(())
}

pub(crate) fn pose_to_se3(name: &str, pose: [f32; 7]) -> PyResult<Se3> {
    require_finite(name, &pose)?;
    // Parity with Python `validate_obstacle_pose`: a raw seven-value pose whose
    // quaternion norm is at or below 1e-6 is a caller error. `Se3` construction
    // renormalizes above 1e-7, so only this raw front door can reject the
    // 1e-7..=1e-6 band that upstream rejects.
    curobo_collision::Scene::validate_obstacle_pose(name, pose)
        .map_err(|error| scene_error("pose quaternion", error))?;
    let translation = Vec3::from_array([pose[0], pose[1], pose[2]])
        .map_err(|error| value_error("pose translation", error))?;
    let rotation = Quat::from_array([pose[3], pose[4], pose[5], pose[6]])
        .map_err(|error| value_error("pose wxyz quaternion", error))?;
    Se3::from_position_quaternion(translation, rotation)
        .map_err(|error| value_error("pose frame", error))
}
