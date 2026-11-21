// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nonlinear conjugate gradient over the shared [`LineSearch`] interface.
//!
//! The search direction is `-g + beta * previous_direction` with `beta` from
//! the Fletcher-Reeves, Polak-Ribiere, or Dai-Yuan rule of
//! `curobo/_src/optim/gradient/conjugate_gradient.py`. `beta` is replaced by
//! zero when it is NaN and clamped to `0 ..= max_beta`; a non-descent direction
//! or a rejected line search restarts the recurrence from steepest descent.
//! The iteration budget and the consecutive-rejection budget are finite, so a
//! stalled problem stops instead of looping.

use crate::error::OptimError;
use crate::line_search::{LineSearch, LineSearchContext, LineSearchStatus, Objective};

/// Beta update rule of the conjugate direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CgMethod {
    /// `beta = g . g / g_previous . g_previous`.
    #[default]
    FletcherReeves,
    /// `beta = g . (g - g_previous) / g_previous . g_previous`.
    PolakRibiere,
    /// `beta = g . g / (-previous_direction . (g - g_previous))`.
    DaiYuan,
}

/// Configuration for [`ConjugateGradient`].
///
/// Defaults mirror the Python `ConjugateGradientOptCfg`: 100 iterations,
/// Fletcher-Reeves, `max_beta = 10`, and no relative-cost stopping test.
#[derive(Debug, Clone)]
pub struct ConjugateGradientConfig {
    /// Iteration budget.
    pub max_iters: usize,
    /// Beta update rule.
    pub method: CgMethod,
    /// Upper clamp applied to `beta`.
    pub max_beta: f32,
    /// Stop when the largest absolute gradient component is at most this.
    pub gradient_tolerance: f32,
    /// Stop when an accepted step reduces the cost by at most this fraction of
    /// the previous cost. Zero disables the test.
    pub relative_cost_tolerance: f32,
}

impl Default for ConjugateGradientConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            method: CgMethod::FletcherReeves,
            max_beta: 10.0,
            gradient_tolerance: 1.0e-6,
            relative_cost_tolerance: 0.0,
        }
    }
}

impl ConjugateGradientConfig {
    /// Validates the budget, the beta clamp, and the tolerances.
    pub fn validate(&self) -> Result<(), OptimError> {
        if self.max_iters == 0 {
            return Err(OptimError::Config {
                field: "conjugate gradient max_iters",
                requirement: "positive",
                value: 0.0,
            });
        }
        for (field, value) in [
            ("conjugate gradient max_beta", self.max_beta),
            (
                "conjugate gradient gradient_tolerance",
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
                field: "conjugate gradient relative_cost_tolerance",
                requirement: "non-negative and finite",
                value: self.relative_cost_tolerance,
            });
        }
        Ok(())
    }
}

/// Outcome of [`ConjugateGradient::minimize`].
#[derive(Debug, Clone, Copy)]
pub struct CgResult {
    /// Iterations that advanced the iterate.
    pub iterations: usize,
    /// Cost at the final iterate.
    pub cost: f32,
    /// Largest absolute gradient component at the final iterate.
    pub gradient_norm: f32,
    /// Whether a convergence tolerance ended the solve.
    pub converged: bool,
}

/// Single-problem nonlinear conjugate gradient optimizer.
#[derive(Debug)]
pub struct ConjugateGradient {
    config: ConjugateGradientConfig,
    dim: usize,
    previous_gradient: Vec<f32>,
    previous_direction: Vec<f32>,
    has_previous: bool,
}

impl ConjugateGradient {
    /// Builds an optimizer for `dim`-dimensional iterates.
    pub fn new(config: ConjugateGradientConfig, dim: usize) -> Result<Self, OptimError> {
        config.validate()?;
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "conjugate gradient dimension",
                expected: 1,
                found: 0,
            });
        }
        Ok(Self {
            config,
            dim,
            previous_gradient: vec![0.0f32; dim],
            previous_direction: vec![0.0f32; dim],
            has_previous: false,
        })
    }

    /// The validated configuration.
    pub fn config(&self) -> &ConjugateGradientConfig {
        &self.config
    }

    /// Dimension of the iterates.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Drops the previous gradient and direction, restarting from steepest
    /// descent on the next call.
    pub fn reset(&mut self) {
        self.has_previous = false;
    }

    /// Next conjugate search direction for `gradient`.
    pub fn direction(&mut self, gradient: &[f32]) -> Result<Vec<f32>, OptimError> {
        if gradient.len() != self.dim {
            return Err(OptimError::Shape {
                what: "conjugate gradient gradient",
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

        let mut direction = vec![0.0f32; self.dim];
        if self.has_previous {
            let numerator = dot(gradient, gradient);
            let denominator = dot(&self.previous_gradient, &self.previous_gradient);
            let beta = match self.config.method {
                CgMethod::FletcherReeves => numerator / denominator,
                CgMethod::PolakRibiere => {
                    let difference: Vec<f32> = gradient
                        .iter()
                        .zip(self.previous_gradient.iter())
                        .map(|(current, previous)| current - previous)
                        .collect();
                    dot(gradient, &difference) / denominator
                }
                CgMethod::DaiYuan => {
                    let difference: Vec<f32> = gradient
                        .iter()
                        .zip(self.previous_gradient.iter())
                        .map(|(current, previous)| current - previous)
                        .collect();
                    numerator / -dot(&self.previous_direction, &difference)
                }
            };
            let beta = if beta.is_nan() {
                0.0
            } else {
                beta.clamp(0.0, self.config.max_beta)
            };
            for (value, (gradient_value, previous)) in direction
                .iter_mut()
                .zip(gradient.iter().zip(self.previous_direction.iter()))
            {
                *value = -gradient_value + beta * previous;
            }
        } else {
            for (value, gradient_value) in direction.iter_mut().zip(gradient.iter()) {
                *value = -gradient_value;
            }
        }

        self.previous_gradient.copy_from_slice(gradient);
        self.previous_direction.copy_from_slice(&direction);
        self.has_previous = true;
        Ok(direction)
    }

    /// Minimizes `objective` from `position`, which is updated in place.
    pub fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        position: &mut [f32],
        line_search: &mut dyn LineSearch,
    ) -> Result<CgResult, OptimError> {
        if position.len() != self.dim {
            return Err(OptimError::Shape {
                what: "position",
                expected: self.dim,
                found: position.len(),
            });
        }
        self.reset();

        let mut gradient = vec![0.0f32; self.dim];
        let mut cost = objective.value_and_gradient(position, &mut gradient)?;
        check_finite_cost(cost)?;
        check_finite_gradient(&gradient)?;

        let mut iterations = 0;
        let mut converged = false;
        let mut rejected_steps = 0;
        while iterations < self.config.max_iters {
            let gradient_norm = infinity_norm(&gradient);
            if gradient_norm <= self.config.gradient_tolerance {
                converged = true;
                break;
            }
            let mut direction = self.direction(&gradient)?;
            let mut slope = dot(&gradient, &direction);
            if !slope.is_finite() || slope >= 0.0 {
                self.reset();
                direction = self.direction(&gradient)?;
                slope = dot(&gradient, &direction);
            }
            if !slope.is_finite() || slope >= 0.0 {
                return Err(OptimError::Numerical {
                    what: "conjugate gradient direction is not a descent direction",
                });
            }

            let step = line_search.search(
                objective,
                LineSearchContext {
                    position,
                    direction: &direction,
                    cost,
                    slope,
                },
            )?;
            if step.gradient.len() != self.dim {
                return Err(OptimError::Shape {
                    what: "line search gradient",
                    expected: self.dim,
                    found: step.gradient.len(),
                });
            }
            check_finite_cost(step.cost)?;
            check_finite_gradient(&step.gradient)?;

            if step.status == LineSearchStatus::Rejected
                || !step.alpha.is_finite()
                || step.alpha <= 0.0
                || !step.cost.is_finite()
                || step.cost >= cost
            {
                self.reset();
                rejected_steps += 1;
                if rejected_steps > 2 {
                    return Err(OptimError::LineSearch {
                        what: "no conjugate-gradient step improved the cost within the line search budget",
                    });
                }
                continue;
            }
            rejected_steps = 0;

            for (value, direction_value) in position.iter_mut().zip(direction.iter()) {
                *value += step.alpha * direction_value;
            }
            let previous_cost = cost;
            cost = step.cost;
            gradient.copy_from_slice(&step.gradient);
            iterations += 1;
            if self.config.relative_cost_tolerance > 0.0
                && previous_cost - cost <= self.config.relative_cost_tolerance * previous_cost.abs()
            {
                converged = true;
                break;
            }
        }

        Ok(CgResult {
            iterations,
            cost,
            gradient_norm: infinity_norm(&gradient),
            converged,
        })
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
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
