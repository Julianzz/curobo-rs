// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_collision::SceneError;
use curobo_cost::CostError;
use curobo_kinematics::StateOpsError;
use curobo_model::ModelError;
use curobo_optim::OptimError;
use curobo_types::{NameError, ShapeError, TypeError};

/// Failure raised while configuring or running inverse kinematics.
#[derive(Debug, thiserror::Error)]
pub enum IkError {
    /// The goal names a tool frame the robot model does not expose.
    #[error("tool frame `{name}` is not present in the robot model")]
    UnknownToolFrame {
        /// Frame name the goal referenced.
        name: String,
    },
    /// The goal batch exceeds the configured capacity.
    #[error("goal batch {batch} exceeds the configured max_batch_size {max}")]
    BatchTooLarge {
        /// Requested batch size.
        batch: usize,
        /// Configured capacity.
        max: usize,
    },
    /// The goal-set count exceeds the configured capacity.
    #[error("goal set {goalset} exceeds the configured max_goalset {max}")]
    GoalsetTooLarge {
        /// Requested goal-set count.
        goalset: usize,
        /// Configured capacity.
        max: usize,
    },
    /// A configuration field is outside its documented range.
    #[error("{field} must be {requirement}, found {value}")]
    InvalidConfig {
        /// Configuration field name.
        field: &'static str,
        /// Requirement the value failed.
        requirement: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A request argument violates the documented contract.
    #[error("{what}: {detail}")]
    InvalidInput {
        /// Argument name.
        what: &'static str,
        /// What the value violated.
        detail: String,
    },
    /// A shared curobo type rejected the request.
    #[error(transparent)]
    Type(#[from] TypeError),
    /// A tensor layout was rejected.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// An optimizer rejected its configuration or iterate.
    #[error(transparent)]
    Optim(#[from] OptimError),
    /// A cost term rejected its configuration or inputs.
    #[error(transparent)]
    Cost(#[from] CostError),
    /// A collision query rejected its configuration or inputs.
    #[error(transparent)]
    Scene(#[from] SceneError),
    /// The robot model could not be loaded.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// A joint-state operation failed.
    #[error(transparent)]
    StateOps(#[from] StateOpsError),
}

impl IkError {
    pub(crate) fn from_frames(error: TypeError) -> Self {
        match error {
            TypeError::Name(NameError::UnknownToolFrame { name }) => {
                Self::UnknownToolFrame { name }
            }
            other => Self::Type(other),
        }
    }

    pub(crate) fn input(what: &'static str, detail: impl Into<String>) -> Self {
        Self::InvalidInput {
            what,
            detail: detail.into(),
        }
    }
}
