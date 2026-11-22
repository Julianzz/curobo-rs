// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Motion planning facade over solvers, graphs, and kinematics.
//!
//! [`MotionPlanner`] is the single construction point: it owns one trajectory
//! optimizer, which in turn owns the only IK solver used by the planner. Build
//! it once, warm it, and reuse it; never construct a planner inside a request
//! loop or cache one by locked-joint values.

pub mod planner;

pub use planner::{
    AttemptKind, MotionPlanner, MotionPlannerConfig, MotionPlannerError, MotionPlannerResult,
    MotionPlannerStatus, PlannerTelemetry,
};
