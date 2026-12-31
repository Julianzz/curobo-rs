// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cubic B-spline trajectories: cardinal bases, explicit boundary support,
//! fixed spline geometry, and uniform or time-optimal physical timing.
//!
//! A complete trajectory is a `[B, C, D]` control polygon that already contains
//! its boundary support, so it describes `C - 3` cubic spans. [`SplinePath`]
//! borrows that polygon and evaluates it into caller-owned buffers, allocating
//! nothing per sample; [`complete_cubic_controls`] materializes the polygon from
//! optimized action controls and endpoint states. [`SplineLayout`] carries the
//! native grid geometry (`native_horizon`, padding, reference intervals) that
//! optimization and reference construction share.
//!
//! Timing is either [`UniformTiming`] (seconds per span) or [`TimeOptTiming`]
//! (a clamped cubic squared-speed profile with its integrated time table).
//! [`TimingBasis`] evaluates that profile and inverts its time table to physical
//! progress. [`SeedFitter`] turns a dense graph path into the action knots and
//! required timestep that seed trajectory optimization, and
//! [`resample_by_arc_length`] exposes its arc-length reparameterization.
//!
//! [`TimeOptSolver`] retimes a fixed path under velocity, acceleration, effort,
//! and jerk limits: it samples the path on [`TimeOptTables`], builds exact linear
//! rows from [`curobo_kinematics::Dynamics`], solves the strictly convex timing
//! program with a primal-dual interior point, and returns states, torques, and the
//! integrated time table. Every returned trajectory is checked against all four
//! families and globally slowed if needed, so an infeasible path surfaces as a
//! typed [`TrajectoryError`] instead of an unusable trajectory. Values are `f32`
//! in meters, radians, and seconds throughout.
//!
//! [`interpolate_into`] samples a complete spline onto a uniform physical grid
//! (position, velocity, acceleration, and jerk) into caller-owned buffers, and
//! [`TrajectoryExecutionManager`] indexes that dense trajectory one command at a
//! time. Both take an explicit capture context and never allocate on the sampling
//! path or synchronize a device.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod basis;
mod boundary;
mod error;
mod execution;
mod interpolation;
mod layout;
mod seed_fitter;
mod spline;
mod state_buffer;
mod timeopt;
mod timeopt_facade;
mod timeopt_tables;
mod timing;

pub use basis::{CUBIC_DEGREE, CUBIC_SUPPORT, CubicBasis, cubic_basis};
pub use boundary::{
    BOUNDARY_SUPPORT, BoundaryState, complete_cubic_controls, goal_support, start_support,
};
pub use curobo_types::{SplineTrajectory, TimeOptTiming, TrajectoryTiming, UniformTiming};
pub use error::{Capability, TrajectoryError};
pub use execution::TrajectoryExecutionManager;
pub use interpolation::{
    ExecutionContext, InterpolationPlan, InterpolationRequest, InterpolationWorkspace, interpolate,
    interpolate_into,
};
pub use layout::{
    ControlSpace, DEFAULT_INTERPOLATION_STEPS, MAX_CONTROLS, MAX_SPLINE_KNOTS, MIN_CONTROLS,
    MIN_TRAJOPT_KNOTS, SplineLayout, reference_sample_indices, validate_control_count,
    validate_trajopt_knots,
};
pub use seed_fitter::{
    MIN_SEED_KNOTS, SeedFitConfig, SeedFitLimits, SeedFitOutput, SeedFitRequest, SeedFitter,
    required_timestep, resample_by_arc_length,
};
pub use spline::{SpanCoordinate, SplinePath, span_coordinate};
pub use state_buffer::JointStateBuffer;
pub use timeopt::{
    DEFAULT_TIMEOPT_INTERVALS, DEFAULT_TIMEOPT_ITERATIONS, TimeOptConfig, TimeOptLimits,
    TimeOptOutput, TimeOptRequest, TimeOptSolver,
};
pub use timeopt_facade::{
    STATUS_FEASIBLE, STATUS_NO_FEASIBLE_INITIALIZER, STATUS_OUTPUT_VALIDATION_FAILED,
    TimeOptResult, TimeOptSamples, TrajectoryTimeOpt,
};
pub use timeopt_tables::{
    CONSTRAINTS_PER_RECORD, MAX_TIMEOPT_INTERVALS, MIN_TIMEOPT_KNOTS, QUADRATURE_NODES,
    RECORDS_PER_TILE, RecordKind, TimeOptTables,
};
pub use timing::{
    SPEED_CONTROLS, SPEED_SPANS, TimingBasis, TimingRate, TimingState, physical_derivatives,
};
