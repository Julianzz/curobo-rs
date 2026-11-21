// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rollout protocol consumed by the particle optimizers.
//!
//! [`Rollout`] is the pure-Rust counterpart of the Python `Rollout` protocol
//! (`curobo/_src/rollout/rollout_protocol.py`) restricted to what MPPI and
//! Evolution Strategies call: the action layout, the per-joint bounds the
//! sampled actions are squashed into, a deterministic initial action, and one
//! evaluation of a batch of action sequences.
//!
//! Python's protocol evaluates `(num_problems, action_horizon, action_dim)`
//! tensors into a `RolloutResult` carrying full cost collections,
//! constraints, and state. The particle optimizers only consume the discounted
//! sum of the per-step costs, so [`Rollout::evaluate`] returns
//! [`RolloutCosts`]: one row of per-step costs per action sequence, flat in
//! `(batch, step)` order. A rollout that needs state for other consumers keeps
//! it internally.
//!
//! [`Rollout::action_bound_lows`] and [`Rollout::action_bound_highs`] are
//! per-action-dimension vectors; the optimizer tiles them across the action
//! horizon through [`crate::ActionBounds`], exactly like
//! `ParticleOptCore` builds `ActionBounds` from the rollout's bounds.

use crate::error::OptimError;

/// Per-step costs of one evaluated action batch, flat in `(batch, step)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutCosts {
    batch: usize,
    horizon: usize,
    steps: Vec<f32>,
}

impl RolloutCosts {
    /// Wraps `batch * horizon` per-step costs in `(batch, step)` order.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `steps` is not exactly
    /// `batch * horizon` long or either dimension is zero.
    pub fn new(batch: usize, horizon: usize, steps: Vec<f32>) -> Result<Self, OptimError> {
        let expected = batch * horizon;
        if batch == 0 || horizon == 0 || steps.len() != expected {
            return Err(OptimError::Shape {
                what: "rollout costs",
                expected,
                found: steps.len(),
            });
        }
        Ok(Self {
            batch,
            horizon,
            steps,
        })
    }

    /// Number of action sequences the costs cover.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Number of cost steps per action sequence.
    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Flat `(batch, step)` costs.
    pub fn steps(&self) -> &[f32] {
        &self.steps
    }

    /// One cost step of one action sequence.
    ///
    /// # Panics
    ///
    /// Panics when `batch_index` or `step` is out of range.
    pub fn step(&self, batch_index: usize, step: usize) -> f32 {
        self.steps[batch_index * self.horizon + step]
    }

    /// The `horizon` costs of one action sequence.
    ///
    /// # Panics
    ///
    /// Panics when `batch_index` is out of range.
    pub fn row(&self, batch_index: usize) -> &[f32] {
        let start = batch_index * self.horizon;
        &self.steps[start..start + self.horizon]
    }

    /// Sum of the costs of one action sequence.
    ///
    /// # Panics
    ///
    /// Panics when `batch_index` is out of range.
    pub fn total(&self, batch_index: usize) -> f32 {
        self.row(batch_index).iter().sum()
    }

    /// Rejects a NaN or infinite cost.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::NonFinite`] naming `field` and the first offending
    /// value.
    pub fn validate_finite(&self, field: &'static str) -> Result<(), OptimError> {
        for value in &self.steps {
            if !value.is_finite() {
                return Err(OptimError::NonFinite {
                    field,
                    value: *value,
                });
            }
        }
        Ok(())
    }
}

/// The cost function and action layout a particle optimizer samples against.
///
/// Implementations must be deterministic: the optimizers call
/// [`Rollout::evaluate`] with the same action sequence more than once and
/// compare costs across iterations.
pub trait Rollout {
    /// Action dimension of one step.
    fn action_dim(&self) -> usize;

    /// Number of action steps in one action sequence.
    fn action_horizon(&self) -> usize;

    /// Number of cost steps [`Rollout::evaluate`] returns per action sequence.
    fn horizon(&self) -> usize;

    /// Per-action-dimension lower limits of a sampled action.
    fn action_bound_lows(&self) -> &[f32];

    /// Per-action-dimension upper limits of a sampled action.
    fn action_bound_highs(&self) -> &[f32];

    /// Deterministic initial action for `batch` problems, flat `(batch, horizon, dim)`.
    ///
    /// # Errors
    ///
    /// Returns a typed error when `batch` is zero or the layout cannot be built.
    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError>;

    /// Evaluates `batch` action sequences flat in `(batch, action_horizon, dim)` order.
    ///
    /// # Errors
    ///
    /// Returns a typed error when `actions` does not hold a whole number of
    /// action sequences.
    fn evaluate(&self, actions: &[f32]) -> Result<RolloutCosts, OptimError>;
}
