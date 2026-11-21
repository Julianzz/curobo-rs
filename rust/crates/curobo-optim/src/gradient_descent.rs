// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scaled gradient descent with a fixed learning rate and no line search.
//!
//! Each iteration applies `step = -gradient_descent_step_scale * gradient`,
//! matching `curobo/_src/optim/gradient/gradient_descent.py`. The iteration
//! budget is finite and every evaluation is checked for non-finite values.

use crate::error::OptimError;
use crate::line_search::Objective;

/// Configuration for [`GradientDescent`].
///
/// Defaults mirror the Python `GradientDescentOptCfg`: 100 iterations and
/// `gradient_descent_step_scale = 0.001`.
#[derive(Debug, Clone)]
pub struct GradientDescentConfig {
    /// Iteration budget.
    pub max_iters: usize,
    /// Multiplier applied to the negative gradient each iteration.
    pub step_scale: f32,
    /// Stop when the largest absolute gradient component is at most this.
    pub gradient_tolerance: f32,
    /// Stop when a step reduces the cost by at most this fraction of the
    /// previous cost. Zero disables the test.
    pub relative_cost_tolerance: f32,
}

impl Default for GradientDescentConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            step_scale: 0.001,
            gradient_tolerance: 1.0e-6,
            relative_cost_tolerance: 0.0,
        }
    }
}

impl GradientDescentConfig {
    /// Validates the budget, the learning rate, and the tolerances.
    pub fn validate(&self) -> Result<(), OptimError> {
        if self.max_iters == 0 {
            return Err(OptimError::Config {
                field: "gradient descent max_iters",
                requirement: "positive",
                value: 0.0,
            });
        }
        for (field, value) in [
            ("gradient descent step_scale", self.step_scale),
            (
                "gradient descent gradient_tolerance",
                self.gradient_tolerance,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "positive and finite",
                    value,
                });
            }
        }
        if !self.relative_cost_tolerance.is_finite() || self.relative_cost_tolerance < 0.0 {
            return Err(OptimError::Config {
                field: "gradient descent relative_cost_tolerance",
                requirement: "non-negative and finite",
                value: self.relative_cost_tolerance,
            });
        }
        Ok(())
    }
}

/// Outcome of [`GradientDescent::minimize`].
#[derive(Debug, Clone, Copy)]
pub struct GradientDescentResult {
    /// Iterations that advanced the iterate.
    pub iterations: usize,
    /// Cost at the final iterate.
    pub cost: f32,
    /// Largest absolute gradient component at the final iterate.
    pub gradient_norm: f32,
    /// Whether a convergence tolerance ended the solve.
    pub converged: bool,
}

/// Single-problem scaled gradient descent optimizer.
#[derive(Debug)]
pub struct GradientDescent {
    config: GradientDescentConfig,
    dim: usize,
}

impl GradientDescent {
    /// Builds an optimizer for `dim`-dimensional iterates.
    pub fn new(config: GradientDescentConfig, dim: usize) -> Result<Self, OptimError> {
        config.validate()?;
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "gradient descent dimension",
                expected: 1,
                found: 0,
            });
        }
        Ok(Self { config, dim })
    }

    /// The validated configuration.
    pub fn config(&self) -> &GradientDescentConfig {
        &self.config
    }

    /// Dimension of the iterates.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Step applied to `gradient`, which is `-step_scale * gradient`.
    pub fn direction(&self, gradient: &[f32]) -> Result<Vec<f32>, OptimError> {
        if gradient.len() != self.dim {
            return Err(OptimError::Shape {
                what: "gradient descent gradient",
                expected: self.dim,
                found: gradient.len(),
            });
        }
        if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "gradient",
                value,
            });
        }
        Ok(gradient
            .iter()
            .map(|value| -self.config.step_scale * value)
            .collect())
    }

    /// Minimizes `objective` from `position`, which is updated in place.
    pub fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        position: &mut [f32],
    ) -> Result<GradientDescentResult, OptimError> {
        if position.len() != self.dim {
            return Err(OptimError::Shape {
                what: "position",
                expected: self.dim,
                found: position.len(),
            });
        }

        let mut gradient = vec![0.0f32; self.dim];
        let mut cost = objective.value_and_gradient(position, &mut gradient)?;
        check_finite_cost(cost)?;
        check_finite_gradient(&gradient)?;

        let mut iterations = 0;
        let mut converged = false;
        while iterations < self.config.max_iters {
            if infinity_norm(&gradient) <= self.config.gradient_tolerance {
                converged = true;
                break;
            }
            let direction = self.direction(&gradient)?;
            for (value, direction_value) in position.iter_mut().zip(direction.iter()) {
                *value += direction_value;
            }
            let previous_cost = cost;
            cost = objective.value_and_gradient(position, &mut gradient)?;
            check_finite_cost(cost)?;
            check_finite_gradient(&gradient)?;
            iterations += 1;
            if self.config.relative_cost_tolerance > 0.0
                && previous_cost - cost <= self.config.relative_cost_tolerance * previous_cost.abs()
            {
                converged = true;
                break;
            }
        }

        Ok(GradientDescentResult {
            iterations,
            cost,
            gradient_norm: infinity_norm(&gradient),
            converged,
        })
    }
}

fn infinity_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |maximum, value| maximum.max(value.abs()))
}

fn check_finite_cost(cost: f32) -> Result<(), OptimError> {
    if cost.is_finite() {
        Ok(())
    } else {
        Err(OptimError::NonFinite {
            field: "cost",
            value: cost,
        })
    }
}

fn check_finite_gradient(gradient: &[f32]) -> Result<(), OptimError> {
    match gradient.iter().find(|value| !value.is_finite()) {
        Some(&value) => Err(OptimError::NonFinite {
            field: "gradient",
            value,
        }),
        None => Ok(()),
    }
}
