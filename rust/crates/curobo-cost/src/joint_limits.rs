// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joint limits for the c-space bound costs.

use crate::bounds::Bounds;
use crate::error::CostError;

/// Position, velocity, acceleration, jerk, and effort limits of one robot.
#[derive(Clone, Debug, PartialEq)]
pub struct JointLimits {
    /// Joint position bounds in radians or meters.
    pub position: Bounds,
    /// Joint velocity bounds.
    pub velocity: Bounds,
    /// Joint acceleration bounds.
    pub acceleration: Bounds,
    /// Joint jerk bounds.
    pub jerk: Bounds,
    /// Joint effort bounds.
    pub effort: Bounds,
}

impl JointLimits {
    /// Build the limits, requiring every quantity to cover the same joints.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when the five vectors disagree on length.
    pub fn new(
        position: Bounds,
        velocity: Bounds,
        acceleration: Bounds,
        jerk: Bounds,
        effort: Bounds,
    ) -> Result<Self, CostError> {
        let dof = position.len();
        for (what, bounds) in [
            ("velocity", &velocity),
            ("acceleration", &acceleration),
            ("jerk", &jerk),
            ("effort", &effort),
        ] {
            if bounds.len() != dof {
                return Err(CostError::Invalid {
                    what: "joint limits",
                    detail: format!(
                        "{what} covers {} joints, position covers {dof}",
                        bounds.len()
                    ),
                });
            }
        }
        Ok(Self {
            position,
            velocity,
            acceleration,
            jerk,
            effort,
        })
    }

    /// Number of joints the limits cover.
    pub fn dof(&self) -> usize {
        self.position.len()
    }
}
