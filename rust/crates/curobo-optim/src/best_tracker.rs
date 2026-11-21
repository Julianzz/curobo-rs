// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-problem best-solution tracking for gradient optimizers.
//!
//! [`BestTracker`] mirrors `curobo/_src/optim/components/best_tracker.py` and
//! `curobo/_src/optim/gradient/update_best_solution.py`. Each problem keeps the
//! lowest accepted cost, the action at that cost, the iteration that produced
//! it, the current iteration, and a convergence flag. A new cost is accepted
//! only when both `best_cost - cost > cost_delta_threshold` and
//! `(best_cost - cost) / (best_cost + 1e-8) > cost_relative_threshold`, so an
//! equal or vanishingly better cost leaves the stored action untouched.
//!
//! Convergence is per problem: `best_iteration + convergence_iteration <=
//! current_iteration`, evaluated after every update. [`BestTracker::check_convergence`]
//! reports whether strictly more than `converged_ratio` of the problems have
//! converged, matching the Python `count_nonzero(converged) > len * ratio`.
//!
//! Two sentinels are preserved from Python: [`BestTracker::new`] initializes
//! costs to [`INITIAL_BEST_COST`] (5e6) and [`BestTracker::clear`] to
//! [`CLEARED_BEST_COST`] (5e12), so the first evaluation is always accepted and
//! a cleared problem accepts any finite cost.

use crate::error::OptimError;

/// Cost assigned by [`BestTracker::new`] before any evaluation.
pub const INITIAL_BEST_COST: f32 = 5_000_000.0;

/// Cost assigned by [`BestTracker::clear`] and [`BestTracker::clear_masked`].
pub const CLEARED_BEST_COST: f32 = 5_000_000_000_000.0;

/// Denominator guard of the relative-improvement test.
pub const BEST_COST_EPSILON: f32 = 1e-8;

/// Acceptance thresholds of one best-solution update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BestThresholds {
    /// Absolute cost decrease required before an action replaces the best.
    pub cost_delta: f32,
    /// Relative cost decrease required before an action replaces the best.
    pub cost_relative: f32,
}

impl Default for BestThresholds {
    /// The Python `fixed_iters` defaults: zero for both thresholds.
    fn default() -> Self {
        Self {
            cost_delta: 0.0,
            cost_relative: 0.0,
        }
    }
}

impl BestThresholds {
    /// Validates the thresholds against the Python configuration rules.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] for a non-finite threshold or a relative
    /// threshold of 1.0 or more, which can never be satisfied.
    pub fn validate(&self) -> Result<(), OptimError> {
        for (field, value) in [
            ("cost_delta_threshold", self.cost_delta),
            ("cost_relative_threshold", self.cost_relative),
        ] {
            if !value.is_finite() {
                return Err(OptimError::Config {
                    field,
                    requirement: "finite",
                    value,
                });
            }
        }
        if self.cost_relative >= 1.0 {
            return Err(OptimError::Config {
                field: "cost_relative_threshold",
                requirement: "less than 1.0",
                value: self.cost_relative,
            });
        }
        Ok(())
    }
}

/// Best cost, action, iteration, and convergence state of `num_problems` rows.
#[derive(Debug, Clone)]
pub struct BestTracker {
    action_horizon: usize,
    action_dim: usize,
    cost: Vec<f32>,
    action: Vec<f32>,
    iteration: Vec<u32>,
    current_iteration: Vec<u32>,
    converged: Vec<bool>,
}

impl BestTracker {
    /// Allocates tracking buffers for `num_problems` rows.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a zero problem or action dimension.
    pub fn new(
        num_problems: usize,
        action_horizon: usize,
        action_dim: usize,
    ) -> Result<Self, OptimError> {
        if num_problems == 0 {
            return Err(OptimError::Shape {
                what: "best tracker num_problems",
                expected: 1,
                found: 0,
            });
        }
        if action_horizon == 0 || action_dim == 0 {
            return Err(OptimError::Shape {
                what: "best tracker action layout",
                expected: 1,
                found: action_horizon.min(action_dim),
            });
        }
        Ok(Self {
            action_horizon,
            action_dim,
            cost: vec![INITIAL_BEST_COST; num_problems],
            action: vec![0.0; num_problems * action_horizon * action_dim],
            iteration: vec![0; num_problems],
            current_iteration: vec![0; num_problems],
            converged: vec![false; num_problems],
        })
    }

    /// Number of tracked problems.
    pub fn len(&self) -> usize {
        self.cost.len()
    }

    /// Whether no problem is tracked, which [`BestTracker::new`] rejects.
    pub fn is_empty(&self) -> bool {
        self.cost.is_empty()
    }

    /// Action horizon of one tracked action.
    pub fn action_horizon(&self) -> usize {
        self.action_horizon
    }

    /// Action dimension of one tracked action.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Best cost of every problem.
    pub fn costs(&self) -> &[f32] {
        &self.cost
    }

    /// Best iteration of every problem.
    pub fn iterations(&self) -> &[u32] {
        &self.iteration
    }

    /// Current iteration of every problem.
    pub fn current_iterations(&self) -> &[u32] {
        &self.current_iteration
    }

    /// Convergence flag of every problem.
    pub fn converged(&self) -> &[bool] {
        &self.converged
    }

    /// Best action of one problem, flat in `(horizon, dim)` order.
    pub fn action(&self, problem: usize) -> &[f32] {
        let width = self.action_horizon * self.action_dim;
        &self.action[problem * width..(problem + 1) * width]
    }

    /// Clears every problem to [`CLEARED_BEST_COST`] and iteration zero.
    pub fn clear(&mut self) {
        self.cost.fill(CLEARED_BEST_COST);
        self.iteration.fill(0);
        self.current_iteration.fill(0);
        self.action.fill(0.0);
        self.converged.fill(false);
    }

    /// Clears the problems selected by `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `mask` is not one flag per problem.
    pub fn clear_masked(&mut self, mask: &[bool]) -> Result<(), OptimError> {
        if mask.len() != self.len() {
            return Err(OptimError::Shape {
                what: "best tracker clear mask",
                expected: self.len(),
                found: mask.len(),
            });
        }
        let width = self.action_horizon * self.action_dim;
        for (problem, selected) in mask.iter().enumerate() {
            if !selected {
                continue;
            }
            self.cost[problem] = CLEARED_BEST_COST;
            self.iteration[problem] = 0;
            self.current_iteration[problem] = 0;
            self.action[problem * width..(problem + 1) * width].fill(0.0);
            self.converged[problem] = false;
        }
        Ok(())
    }

    /// Records one evaluation of `problem` and advances its iteration.
    ///
    /// Returns whether the evaluation replaced the stored best action.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for an out-of-range problem or an action of
    /// the wrong length, [`OptimError::NonFinite`] for a NaN or infinite cost,
    /// and propagates [`BestThresholds::validate`].
    pub fn update(
        &mut self,
        problem: usize,
        cost: f32,
        action: &[f32],
        thresholds: &BestThresholds,
        convergence_iteration: u32,
    ) -> Result<bool, OptimError> {
        if problem >= self.len() {
            return Err(OptimError::Shape {
                what: "best tracker problem",
                expected: self.len(),
                found: problem + 1,
            });
        }
        let width = self.action_horizon * self.action_dim;
        if action.len() != width {
            return Err(OptimError::Shape {
                what: "best tracker action",
                expected: width,
                found: action.len(),
            });
        }
        if !cost.is_finite() {
            return Err(OptimError::NonFinite {
                field: "best tracker cost",
                value: cost,
            });
        }
        thresholds.validate()?;

        let best = self.cost[problem];
        let cost_delta = best - cost;
        let cost_relative = cost_delta / (best + BEST_COST_EPSILON);
        let improved =
            cost_delta > thresholds.cost_delta && cost_relative > thresholds.cost_relative;

        self.current_iteration[problem] = self.current_iteration[problem].saturating_add(1);
        if improved {
            self.cost[problem] = cost;
            self.action[problem * width..(problem + 1) * width].copy_from_slice(action);
            self.iteration[problem] = self.current_iteration[problem];
        }
        self.converged[problem] =
            self.iteration[problem] + convergence_iteration <= self.current_iteration[problem];
        Ok(improved)
    }

    /// Whether strictly more than `converged_ratio` of the problems converged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] when the ratio is outside `[0, 1]`.
    pub fn check_convergence(&self, converged_ratio: f32) -> Result<bool, OptimError> {
        if !converged_ratio.is_finite() || !(0.0..=1.0).contains(&converged_ratio) {
            return Err(OptimError::Config {
                field: "converged_ratio",
                requirement: "in [0, 1]",
                value: converged_ratio,
            });
        }
        let converged = self.converged.iter().filter(|flag| **flag).count();
        Ok(converged as f32 > self.len() as f32 * converged_ratio)
    }
}
