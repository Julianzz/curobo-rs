// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Motion planning facade over solvers, graphs, and kinematics.
//!
//! [`MotionPlanner`] is the single construction point for one problem: it owns
//! one trajectory optimizer, which in turn owns the only IK solver used by the
//! planner. Build it once, warm it, and reuse it; never construct a planner
//! inside a request loop or cache one by locked-joint values.
//!
//! [`BatchMotionPlanner`] owns one fully isolated [`MotionPlanner`] per fixed
//! capacity slot. It constructs all slots up front, never inside a request.

pub mod batch;
pub mod planner;

pub use batch::{
    BATCH_CAPACITY_LIMIT, BatchMotionPlanner, BatchPlanResult, BatchProblem, BatchProblemOutcome,
};
pub use planner::{
    AttemptKind, GoalsetSelection, GraphCallTelemetry, MotionPlanner, MotionPlannerConfig,
    MotionPlannerError, MotionPlannerResult, MotionPlannerStatus, PlannerError, PlannerTelemetry,
    WaypointPlanOptions,
};
