// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rosenbrock rollout: the analytic optimization problem the particle goldens use.
//!
//! [`RosenbrockRollout`] mirrors `curobo/_src/rollout/rollout_rosenbrock.py`.
//! For an action of `dimensions` values the cost is
//! `sum_{i=0}^{d-2} (a - x_i)^2 + b (x_{i+1} - x_i^2)^2`, evaluated once per
//! action step; the global minimum is `0` at `x_i = a` with `x_{i+1} = x_i^2`
//! (for the defaults, `(1, 1)` in two dimensions). [`RosenbrockRollout::gradient`]
//! is the analytic gradient:
//! `df/dx_i = -2 (a - x_i) - 4 b x_i (x_{i+1} - x_i^2)` and
//! `df/dx_{i+1} = 2 b (x_{i+1} - x_i^2)`.
//!
//! The action bounds are the Python values, `[-1.5, 2.0]` per dimension, and the
//! state bounds are `[-2.048, 2.048]`. Python advertises a length-`action_horizon`
//! bound vector, which only broadcasts onto `(batch, horizon, dim)` actions when
//! the action horizon is one; the port advertises one bound per action dimension
//! and the optimizer tiles it, which is the same clamp for the single-step case
//! and well defined for longer horizons.
//!
//! The initial action is drawn from a uniform `[low, high)` hash stream seeded by
//! `sampler_seed`, so it is deterministic and inside the bounds. Python draws it
//! from the Halton sample buffer; the seed values differ (G3 keeps
//! Python-oracle parity `blocked`), the bounds and determinism do not.

use crate::error::OptimError;
use crate::particle::GaussianSampler;
use crate::rollout::{Rollout, RolloutCosts};

/// Lower action bound of the Python Rosenbrock rollout.
pub const ROSENBROCK_ACTION_LOW: f32 = -1.5;

/// Upper action bound of the Python Rosenbrock rollout.
pub const ROSENBROCK_ACTION_HIGH: f32 = 2.0;

/// Lower state bound of the Python Rosenbrock rollout.
pub const ROSENBROCK_STATE_LOW: f32 = -2.048;

/// Upper state bound of the Python Rosenbrock rollout.
pub const ROSENBROCK_STATE_HIGH: f32 = 2.048;

/// Default sampler seed of `RosenbrockCfg`.
pub const DEFAULT_ROSENBROCK_SEED: u64 = 1312;

/// Uniform stream the initial action draws from.
const INIT_STREAM: u64 = 4;

/// Configuration of [`RosenbrockRollout`], mirroring `RosenbrockCfg`.
///
/// `sum_horizon` is a metrics-selection flag with no consumer in this crate and
/// is not part of the port.
#[derive(Debug, Clone, PartialEq)]
pub struct RosenbrockConfig {
    /// The `a` of `(a - x)^2 + b (y - x^2)^2`.
    pub a: f32,
    /// The `b` of `(a - x)^2 + b (y - x^2)^2`.
    pub b: f32,
    /// Number of dimensions of one action.
    pub dimensions: usize,
    /// Time horizon of the rollout, which is the number of cost steps.
    pub time_horizon: usize,
    /// Action horizon, which is the number of action steps.
    pub time_action_horizon: usize,
    /// Seed of the deterministic initial action.
    pub sampler_seed: u64,
}

impl Default for RosenbrockConfig {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 100.0,
            dimensions: 2,
            time_horizon: 1,
            time_action_horizon: 1,
            sampler_seed: DEFAULT_ROSENBROCK_SEED,
        }
    }
}

/// Rosenbrock cost with analytic value and gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct RosenbrockRollout {
    config: RosenbrockConfig,
    lows: Vec<f32>,
    highs: Vec<f32>,
}

impl RosenbrockRollout {
    /// Builds the rollout and its per-dimension action bounds.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] for a zero horizon, [`OptimError::Config`]
    /// for a non-finite `a` or `b`, and [`OptimError::Shape`] for fewer than two
    /// dimensions, where the Python form has no term to evaluate.
    pub fn new(config: RosenbrockConfig) -> Result<Self, OptimError> {
        if config.dimensions < 2 {
            return Err(OptimError::Shape {
                what: "rosenbrock dimensions",
                expected: 2,
                found: config.dimensions,
            });
        }
        if config.time_horizon == 0 {
            return Err(OptimError::Budget {
                field: "time_horizon",
                requirement: "positive",
                value: 0,
            });
        }
        if config.time_action_horizon == 0 {
            return Err(OptimError::Budget {
                field: "time_action_horizon",
                requirement: "positive",
                value: 0,
            });
        }
        if !config.a.is_finite() {
            return Err(OptimError::Config {
                field: "rosenbrock a",
                requirement: "finite",
                value: config.a,
            });
        }
        if !config.b.is_finite() {
            return Err(OptimError::Config {
                field: "rosenbrock b",
                requirement: "finite",
                value: config.b,
            });
        }
        Ok(Self {
            lows: vec![ROSENBROCK_ACTION_LOW; config.dimensions],
            highs: vec![ROSENBROCK_ACTION_HIGH; config.dimensions],
            config,
        })
    }

    /// Configuration the rollout was built with.
    pub fn config(&self) -> &RosenbrockConfig {
        &self.config
    }

    /// State bounds of the Python rollout, `[-2.048, 2.048]`.
    pub fn state_bounds(&self) -> [f32; 2] {
        [ROSENBROCK_STATE_LOW, ROSENBROCK_STATE_HIGH]
    }

    /// Cost of one action of [`RosenbrockConfig::dimensions`] values.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for an action of the wrong length and
    /// [`OptimError::NonFinite`] when the cost overflows.
    pub fn value(&self, x: &[f32]) -> Result<f32, OptimError> {
        self.check_action(x)?;
        let a = self.config.a;
        let b = self.config.b;
        let mut total = 0.0f32;
        for index in 0..x.len() - 1 {
            let term1 = a - x[index];
            let term2 = x[index + 1] - x[index] * x[index];
            total += term1 * term1 + b * term2 * term2;
        }
        if !total.is_finite() {
            return Err(OptimError::NonFinite {
                field: "rosenbrock cost",
                value: total,
            });
        }
        Ok(total)
    }

    /// Analytic gradient of [`RosenbrockRollout::value`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for an action of the wrong length and
    /// [`OptimError::NonFinite`] when a gradient entry overflows.
    pub fn gradient(&self, x: &[f32]) -> Result<Vec<f32>, OptimError> {
        let (_, gradient) = self.value_and_gradient(x)?;
        Ok(gradient)
    }

    /// Cost and analytic gradient of one action in one pass.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`RosenbrockRollout::value`].
    pub fn value_and_gradient(&self, x: &[f32]) -> Result<(f32, Vec<f32>), OptimError> {
        self.check_action(x)?;
        let a = self.config.a;
        let b = self.config.b;
        let mut total = 0.0f32;
        let mut gradient = vec![0.0f32; x.len()];
        for index in 0..x.len() - 1 {
            let xi = x[index];
            let term1 = a - xi;
            let term2 = x[index + 1] - xi * xi;
            total += term1 * term1 + b * term2 * term2;
            gradient[index] += -2.0 * term1 - 4.0 * b * xi * term2;
            gradient[index + 1] += 2.0 * b * term2;
        }
        if !total.is_finite() {
            return Err(OptimError::NonFinite {
                field: "rosenbrock cost",
                value: total,
            });
        }
        for value in &gradient {
            if !value.is_finite() {
                return Err(OptimError::NonFinite {
                    field: "rosenbrock gradient",
                    value: *value,
                });
            }
        }
        Ok((total, gradient))
    }

    fn check_action(&self, x: &[f32]) -> Result<(), OptimError> {
        if x.len() != self.config.dimensions {
            return Err(OptimError::Shape {
                what: "rosenbrock action",
                expected: self.config.dimensions,
                found: x.len(),
            });
        }
        Ok(())
    }
}

impl Rollout for RosenbrockRollout {
    fn action_dim(&self) -> usize {
        self.config.dimensions
    }

    fn action_horizon(&self) -> usize {
        self.config.time_action_horizon
    }

    fn horizon(&self) -> usize {
        self.config.time_horizon
    }

    fn action_bound_lows(&self) -> &[f32] {
        &self.lows
    }

    fn action_bound_highs(&self) -> &[f32] {
        &self.highs
    }

    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError> {
        if batch == 0 {
            return Err(OptimError::Shape {
                what: "rosenbrock initial action batch",
                expected: 1,
                found: 0,
            });
        }
        let dim = self.config.dimensions;
        let stride = self.config.time_action_horizon * dim;
        let sampler = GaussianSampler::new(self.config.sampler_seed);
        let mut actions = vec![0.0f32; batch * stride];
        for (index, value) in actions.iter_mut().enumerate() {
            let axis = index % dim;
            let unit = sampler.uniform(INIT_STREAM, index as u64);
            *value = self.lows[axis] + unit * (self.highs[axis] - self.lows[axis]);
        }
        Ok(actions)
    }

    fn evaluate(&self, actions: &[f32]) -> Result<RolloutCosts, OptimError> {
        if self.config.time_horizon != self.config.time_action_horizon {
            return Err(OptimError::Shape {
                what: "rosenbrock horizon",
                expected: self.config.time_action_horizon,
                found: self.config.time_horizon,
            });
        }
        let dim = self.config.dimensions;
        let stride = self.config.time_action_horizon * dim;
        if actions.is_empty() || !actions.len().is_multiple_of(stride) {
            return Err(OptimError::Shape {
                what: "rosenbrock actions",
                expected: stride,
                found: actions.len(),
            });
        }
        let batch = actions.len() / stride;
        let mut steps = vec![0.0f32; batch * self.config.time_horizon];
        for batch_index in 0..batch {
            for step in 0..self.config.time_action_horizon {
                let start = (batch_index * self.config.time_action_horizon + step) * dim;
                steps[batch_index * self.config.time_horizon + step] =
                    self.value(&actions[start..start + dim])?;
            }
        }
        RolloutCosts::new(batch, self.config.time_horizon, steps)
    }
}
