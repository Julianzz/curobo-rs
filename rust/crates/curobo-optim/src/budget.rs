// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Documented solver iteration budgets.
//!
//! `docs/reference/api_overview.rst` fixes two independent budgets:
//!
//! * A planner solve/check budget: `outer_iterations` pose/check passes (2 for
//!   [`SolveKind::Pose`], 4 for [`SolveKind::PoseWaypoints`], 2 for
//!   [`SolveKind::Cspace`]), each pass running [`INITIAL_CHECK_INTERVAL`] = 50
//!   optimizer steps inside an initial cap of [`POSE_MAX_ITERS`] = 100 steps
//!   ([`WAYPOINT_MAX_ITERS`] = 200 for waypoints). Success stops continuation;
//!   failure continues the same optimizer state. Refinement keeps its separate
//!   [`FINETUNE_ITERS`] = 25-step budget.
//! * An optimizer stage budget: `num_iters` total gradient steps split into
//!   `inner_iters`-step blocks, so `ceil(num_iters / inner_iters)` outer rounds
//!   run. The Python defaults are 100 and 25
//!   (`curobo/_src/optim/gradient/lbfgs.py:57,65`).
//!
//! `outer_iterations` is a positive integer at every call site; zero is an
//! invalid configuration and returns [`OptimError::Budget`] rather than
//! silently substituting a default. Callers that want the default ask for the
//! solve kind, or use [`OuterIterations::default`].

use crate::error::OptimError;

/// Optimizer steps between feasibility checks inside one solve pass.
pub const INITIAL_CHECK_INTERVAL: usize = 50;

/// Optimizer steps of one refinement pass after a successful solve.
pub const FINETUNE_ITERS: usize = 25;

/// Default total optimizer steps of a pose or joint-space solve.
pub const POSE_MAX_ITERS: usize = 100;

/// Default total optimizer steps of a Cartesian-waypoint solve.
pub const WAYPOINT_MAX_ITERS: usize = 200;

/// Default optimizer steps of one inner block.
pub const DEFAULT_INNER_ITERS: usize = 25;

/// Which solve the budget belongs to.
///
/// The three documented planner entry points differ only in their defaults; the
/// validation rules are identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveKind {
    /// `plan_pose`: 2 passes, 100 steps.
    Pose,
    /// `plan_pose_waypoints`: 4 passes, 200 steps.
    PoseWaypoints,
    /// `plan_cspace`: 2 passes, 100 steps.
    Cspace,
}

impl SolveKind {
    /// Documented default `outer_iterations` of this solve kind.
    pub const fn default_outer_iterations(self) -> usize {
        match self {
            Self::Pose | Self::Cspace => 2,
            Self::PoseWaypoints => 4,
        }
    }

    /// Documented maximum optimizer steps of one solve of this kind.
    pub const fn default_max_iters(self) -> usize {
        match self {
            Self::Pose | Self::Cspace => POSE_MAX_ITERS,
            Self::PoseWaypoints => WAYPOINT_MAX_ITERS,
        }
    }
}

/// A validated positive `outer_iterations` value.
///
/// The newtype exists so a zero pass count cannot reach the solve loop: it is
/// rejected when the value enters the optimizer rather than read as "use the
/// default", which would hide a caller mistake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OuterIterations(usize);

impl OuterIterations {
    /// Validates `value` as a positive pass count.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when `value` is zero.
    pub fn new(value: usize) -> Result<Self, OptimError> {
        if value == 0 {
            return Err(OptimError::Budget {
                field: "outer_iterations",
                requirement: "positive",
                value,
            });
        }
        Ok(Self(value))
    }

    /// Documented default for `kind`.
    pub const fn default_for(kind: SolveKind) -> Self {
        Self(kind.default_outer_iterations())
    }

    /// Number of solve/check passes.
    pub const fn get(self) -> usize {
        self.0
    }
}

impl Default for OuterIterations {
    /// The `plan_pose` default of 2 passes.
    fn default() -> Self {
        Self::default_for(SolveKind::Pose)
    }
}

/// Validated planner-level iteration budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveBudget {
    outer_iterations: OuterIterations,
    max_iters: usize,
    check_interval: usize,
    finetune_iters: usize,
}

impl SolveBudget {
    /// The documented budget of `kind`.
    pub fn for_kind(kind: SolveKind) -> Self {
        Self {
            outer_iterations: OuterIterations::default_for(kind),
            max_iters: kind.default_max_iters(),
            check_interval: INITIAL_CHECK_INTERVAL,
            finetune_iters: FINETUNE_ITERS,
        }
    }

    /// Builds and validates an explicit budget.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when `max_iters`, `check_interval`, or
    /// `finetune_iters` is zero, or when `check_interval` exceeds `max_iters`.
    pub fn new(
        outer_iterations: OuterIterations,
        max_iters: usize,
        check_interval: usize,
        finetune_iters: usize,
    ) -> Result<Self, OptimError> {
        let budget = Self {
            outer_iterations,
            max_iters,
            check_interval,
            finetune_iters,
        };
        budget.validate()?;
        Ok(budget)
    }

    /// Re-checks every bound.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] for a zero or inconsistent field.
    pub fn validate(&self) -> Result<(), OptimError> {
        for (field, value) in [
            ("max_iters", self.max_iters),
            ("check_interval", self.check_interval),
            ("finetune_iters", self.finetune_iters),
        ] {
            if value == 0 {
                return Err(OptimError::Budget {
                    field,
                    requirement: "positive",
                    value,
                });
            }
        }
        if self.check_interval > self.max_iters {
            return Err(OptimError::Budget {
                field: "check_interval",
                requirement: "at most max_iters",
                value: self.check_interval,
            });
        }
        Ok(())
    }

    /// Solve/check passes the caller requested.
    pub const fn outer_iterations(&self) -> OuterIterations {
        self.outer_iterations
    }

    /// Total optimizer steps available to one solve.
    pub const fn max_iters(&self) -> usize {
        self.max_iters
    }

    /// Steps between feasibility checks.
    pub const fn check_interval(&self) -> usize {
        self.check_interval
    }

    /// Steps of one refinement pass.
    pub const fn finetune_iters(&self) -> usize {
        self.finetune_iters
    }

    /// Steps the first pass runs, capped by the total budget.
    pub const fn steps_per_pass(&self) -> usize {
        if self.check_interval < self.max_iters {
            self.check_interval
        } else {
            self.max_iters
        }
    }
}

/// Validated steps of one optimizer stage.
///
/// Mirrors the Python `num_iters` / `inner_iters` pair
/// (`curobo/_src/optim/gradient/lbfgs.py:57,65`). The fields are public so a
/// stage can report its configuration for a registration dump; every consumer
/// calls [`StageBudget::validate`] before running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageBudget {
    /// Total gradient steps of the stage.
    pub num_iters: usize,
    /// Steps of one inner block.
    pub inner_iters: usize,
}

impl StageBudget {
    /// Builds and validates a stage budget.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when either field is zero.
    pub fn new(num_iters: usize, inner_iters: usize) -> Result<Self, OptimError> {
        let budget = Self {
            num_iters,
            inner_iters,
        };
        budget.validate()?;
        Ok(budget)
    }

    /// Re-checks every bound.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when either field is zero.
    pub fn validate(&self) -> Result<(), OptimError> {
        for (field, value) in [
            ("stage num_iters", self.num_iters),
            ("stage inner_iters", self.inner_iters),
        ] {
            if value == 0 {
                return Err(OptimError::Budget {
                    field,
                    requirement: "positive",
                    value,
                });
            }
        }
        Ok(())
    }

    /// Outer rounds the stage runs: `ceil(num_iters / inner_iters)`.
    ///
    /// A validated budget always returns at least one round, matching the
    /// Python `outer_iters` property, which raises on a non-positive result.
    pub fn outer_iters(&self) -> usize {
        self.num_iters.div_ceil(self.inner_iters)
    }
}

impl Default for StageBudget {
    /// The Python L-BFGS defaults of 100 steps in 25-step blocks.
    fn default() -> Self {
        Self {
            num_iters: POSE_MAX_ITERS,
            inner_iters: DEFAULT_INNER_ITERS,
        }
    }
}
