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
//! [`resample_by_arc_length`] exposes its arc-length reparameterization. Values
//! are `f32` in meters, radians, and seconds throughout.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod basis;
mod boundary;
mod error;
mod layout;
mod seed_fitter;
mod spline;
mod timing;

pub use basis::{CUBIC_DEGREE, CUBIC_SUPPORT, CubicBasis, cubic_basis};
pub use boundary::{
    BOUNDARY_SUPPORT, BoundaryState, complete_cubic_controls, goal_support, start_support,
};
pub use curobo_types::{SplineTrajectory, TimeOptTiming, TrajectoryTiming, UniformTiming};
pub use error::TrajectoryError;
pub use layout::{
    ControlSpace, DEFAULT_INTERPOLATION_STEPS, MAX_CONTROLS, MAX_SPLINE_KNOTS, MIN_CONTROLS,
    MIN_TRAJOPT_KNOTS, SplineLayout, reference_sample_indices, validate_control_count,
    validate_trajopt_knots,
};
pub use seed_fitter::{
    MIN_SEED_KNOTS, SeedFitConfig, SeedFitLimits, SeedFitOutput, SeedFitRequest, SeedFitter,
    resample_by_arc_length,
};
pub use spline::{SpanCoordinate, SplinePath, span_coordinate};
pub use timing::{
    SPEED_CONTROLS, SPEED_SPANS, TimingBasis, TimingRate, TimingState, physical_derivatives,
};
