// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Solver orchestration across optimizers, cost terms, and trajectories.
//!
//! [`IkSolver`] is the inverse-kinematics solver of the cuRobo port. One call
//! solves `B` tool-pose problems with `G` goal sets each, evaluates `S` seeds per
//! problem, refines them, and returns the `K` best configurations per problem.
//! It mirrors `curobo/_src/solver/solver_ik.py`:
//!
//! * Seeds come from the deterministic [`SeedManager`](curobo_optim::SeedManager)
//!   window sequence, optionally preceded by caller-provided seeds or the
//!   current joint state.
//! * A pose-only Levenberg-Marquardt stage (`seed_ik/seed_ik_solver.py`) refines
//!   every seed against the tool-pose goal, the nearest goal set of each link,
//!   and the joint-limit penalty.
//! * `exit_early` returns that stage when enough problems already have a
//!   feasible, converged seed; otherwise an L-BFGS stage
//!   (`ik/lbfgs_ik.yml`) minimizes the pose cost plus the scene and self
//!   collision costs of [`curobo_cost`]/[`curobo_collision`].
//! * Results are ranked per problem by pose error and distance from the current
//!   configuration, with `return_seeds` rows per problem, the selected goal-set
//!   index per link, and the full optimized seed batch.
//!
//! An unreachable target is a result with `success == false`, never an error.
//! `update_world` replaces the collision scene of a live solver while keeping its
//! buffers, and the solver is constructed once and reused: the motion planner
//! owns one and reuses it, it never builds a solver per request.
//!
//! [`BatchMpcController`] is the multi-environment face of [`MpcController`]:
//! one complete controller per environment plus a batch step, mirroring the
//! isolated-slot design of `BatchMotionPlanner`. It is not a batched optimizer.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod batch_mpc;
mod config;
mod error;
mod geometry;
mod mpc;
mod objective;
mod residual;
mod result;
mod solver;
mod trajectory_objective;
mod trajopt;

#[cfg(test)]
mod test_support;

pub use batch_mpc::{BATCH_MPC_CAPACITY_LIMIT, BatchMpcController};
pub use config::IkSolverCfg;
pub use error::IkError;
pub use mpc::{
    MpcConfig, MpcController, MpcError, MpcFailure, MpcGoalSource, MpcRelativeTransformTarget,
    MpcReuseCounters, MpcStatus,
};
pub use result::IkResult;
pub use solver::{IkSolver, LinkInertialUpdate};
pub use trajectory_objective::{TrajectoryObjective, TrajectoryObjectiveValue};
pub use trajopt::{
    DEFAULT_SCENE_CAPACITY, MAX_TRAJECTORY_STEPS, MIN_MAX_DT, NoSolutionFailure, SeedEvaluation,
    TrajOptConfig, TrajOptError, TrajOptResult, TrajOptScratch, TrajOptSeed, TrajOptSolver,
    TrajectoryGoal, state_l2_weights,
};

pub use curobo_optim::{SeedInput, SeedWindow};
