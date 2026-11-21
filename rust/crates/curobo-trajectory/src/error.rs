// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while building or sampling a spline trajectory.

use curobo_types::{ShapeError, TypeError};

/// Failure while validating spline geometry, timing, or a sampling request.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum TrajectoryError {
    /// A complete control polygon or an optimized action count is unsupported.
    #[error("control count must be in [{min}, {max}], got {count}")]
    InvalidControlCount {
        /// Smallest accepted count.
        min: usize,
        /// Largest accepted count.
        max: usize,
        /// Rejected count.
        count: usize,
    },
    /// A timing tensor does not describe the control batch or the basis layout.
    #[error("{what} has length {got}, expected {expected}")]
    TimingLength {
        /// Name of the offending tensor.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        got: usize,
    },
    /// A scalar argument is outside its documented domain.
    #[error("{what}: {detail}")]
    InvalidValue {
        /// Name of the offending argument.
        what: &'static str,
        /// Why the argument was rejected.
        detail: String,
    },
    /// The accepted seed fit needs a larger uniform timestep than configured.
    #[error("seed fit requires dt {required_dt}, but the fitter is configured for {requested_dt}")]
    InfeasibleDt {
        /// Smallest uniform timestep the accepted knots satisfy every limit with.
        required_dt: f32,
        /// Reference timestep the fitter was configured with.
        requested_dt: f32,
    },
    /// A fixed path cannot satisfy one of the time-opt limits at any scale.
    #[error("time-opt lane {lane} cannot satisfy its {what} limit at any speed")]
    Infeasible {
        /// Lane that failed.
        lane: usize,
        /// Limit family that failed.
        what: &'static str,
    },
    /// The robot cannot realize the path inside its effort limits at any speed.
    #[error("time-opt lane {lane} joint {joint} needs torque {torque}, outside [{lower}, {upper}]")]
    TorqueInfeasible {
        /// Lane that failed.
        lane: usize,
        /// Joint that failed, in model order.
        joint: usize,
        /// Torque the path requires even as it slows to rest.
        torque: f32,
        /// Lower effort limit of the joint.
        lower: f32,
        /// Upper effort limit of the joint.
        upper: f32,
    },
    /// The rigid-body model rejected a torque evaluation.
    #[error(transparent)]
    Dynamics(#[from] curobo_kinematics::DynamicsError),
    /// A container rejected the layout of a spline input.
    #[error(transparent)]
    Type(#[from] TypeError),
}

impl TrajectoryError {
    /// Wrap a shape violation in the container error it belongs to.
    pub(crate) fn shape(error: ShapeError) -> Self {
        Self::Type(TypeError::Shape(error))
    }
}
