// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Line-search interface used by the gradient optimizers, plus the
//! deterministic test double the optimizer goldens run against.
//!
//! An optimizer owns one [`LineSearch`] instance and calls it once per
//! iteration with the current iterate, the search direction, the current cost,
//! and the directional derivative. The line search reports the accepted step
//! scale together with the cost and gradient at that point, so the optimizer
//! never re-evaluates the objective itself.
//!
//! [`BacktrackingTestDouble`] walks a fixed halving lattice from scale 1 and
//! accepts the first point that satisfies the Armijo decrease and the weak
//! Wolfe curvature condition. It holds no per-problem state and performs no
//! adaptive interpolation, so a golden run is reproducible from its inputs
//! alone.

use crate::error::OptimError;

/// A differentiable objective evaluated in `f32`.
pub trait Objective {
    /// Returns the cost at `position` and writes its gradient into `gradient`.
    ///
    /// `gradient` always has the length of `position`. Implementations report
    /// non-finite results as [`OptimError::NonFinite`] instead of returning
    /// them.
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError>;
}

/// The iterate a line search starts from.
#[derive(Debug, Clone, Copy)]
pub struct LineSearchContext<'a> {
    /// Current iterate, in the objective's ordering.
    pub position: &'a [f32],
    /// Search direction applied to `position`.
    pub direction: &'a [f32],
    /// Cost at `position`.
    pub cost: f32,
    /// Directional derivative `gradient . direction` at `position`; negative
    /// for a descent direction.
    pub slope: f32,
}

/// Whether a line search produced a usable point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineSearchStatus {
    /// The returned point improves the cost and can advance the iterate.
    Accepted,
    /// No point along the direction satisfied the acceptance test.
    Rejected,
}

/// The point a line search selected along the search direction.
#[derive(Debug, Clone)]
pub struct LineSearchStep {
    /// Step scale such that the point is `position + alpha * direction`.
    pub alpha: f32,
    /// Cost at the selected point.
    pub cost: f32,
    /// Gradient at the selected point.
    pub gradient: Vec<f32>,
    /// Whether the point can advance the iterate.
    pub status: LineSearchStatus,
}

/// Selects a step scale along an optimizer's search direction.
pub trait LineSearch {
    /// Evaluates candidate points along `context.direction` and returns the
    /// selected one.
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<LineSearchStep, OptimError>;
}

/// Deterministic backtracking line search for optimizer tests.
///
/// Candidate scales are `1, 1/2, 1/4, ...` up to `max_backtracks` halvings.
/// The first candidate satisfying the Armijo decrease
/// `c <= cost + c_1 * alpha * slope` and the weak Wolfe curvature condition
/// `gradient . direction >= c_2 * slope` is selected; if only an Armijo
/// candidate exists, the first of those is selected. When no candidate passes
/// the Armijo decrease the step is [`LineSearchStatus::Rejected`] with scale 0.
///
/// This is a test double, not the production strategy: it evaluates one scale
/// at a time on a fixed lattice and keeps no state.
#[derive(Debug, Clone, Copy)]
pub struct BacktrackingTestDouble {
    c_1: f32,
    c_2: f32,
    max_backtracks: u32,
}

impl Default for BacktrackingTestDouble {
    fn default() -> Self {
        Self {
            c_1: 1.0e-4,
            c_2: 0.9,
            max_backtracks: 24,
        }
    }
}

impl BacktrackingTestDouble {
    /// Builds a double with the supplied Armijo constant `c_1`, curvature
    /// constant `c_2`, and backtrack budget.
    pub fn new(c_1: f32, c_2: f32, max_backtracks: u32) -> Result<Self, OptimError> {
        for (field, value) in [("line search c_1", c_1), ("line search c_2", c_2)] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "in (0, 1)",
                    value,
                });
            }
        }
        if max_backtracks == 0 {
            return Err(OptimError::Config {
                field: "line search backtrack budget",
                requirement: "positive",
                value: 0.0,
            });
        }
        Ok(Self {
            c_1,
            c_2,
            max_backtracks,
        })
    }
}

impl LineSearch for BacktrackingTestDouble {
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<LineSearchStep, OptimError> {
        let dim = context.position.len();
        if context.direction.len() != dim {
            return Err(OptimError::Shape {
                what: "line search direction",
                expected: dim,
                found: context.direction.len(),
            });
        }
        if !context.cost.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search cost",
                value: context.cost,
            });
        }
        if !context.slope.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search slope",
                value: context.slope,
            });
        }
        if context.slope >= 0.0 {
            return Err(OptimError::Numerical {
                what: "line search requires a descent direction",
            });
        }

        let mut candidate = vec![0.0f32; dim];
        let mut scale = 1.0f32;
        let mut armijo_fallback: Option<LineSearchStep> = None;
        for _ in 0..=self.max_backtracks {
            for (value, (position, direction)) in candidate
                .iter_mut()
                .zip(context.position.iter().zip(context.direction.iter()))
            {
                *value = position + scale * direction;
            }
            let mut gradient = vec![0.0f32; dim];
            let cost = objective.value_and_gradient(&candidate, &mut gradient)?;
            let armijo = cost.is_finite()
                && cost <= context.cost + self.c_1 * scale * context.slope
                && gradient.iter().all(|value| value.is_finite());
            if armijo {
                let curvature = gradient
                    .iter()
                    .zip(context.direction.iter())
                    .map(|(g, d)| g * d)
                    .sum::<f32>();
                let step = LineSearchStep {
                    alpha: scale,
                    cost,
                    gradient,
                    status: LineSearchStatus::Accepted,
                };
                if curvature >= self.c_2 * context.slope {
                    return Ok(step);
                }
                if armijo_fallback.is_none() {
                    armijo_fallback = Some(step);
                }
            }
            scale *= 0.5;
        }
        if let Some(step) = armijo_fallback {
            return Ok(step);
        }

        let mut gradient = vec![0.0f32; dim];
        let cost = objective.value_and_gradient(context.position, &mut gradient)?;
        Ok(LineSearchStep {
            alpha: 0.0,
            cost,
            gradient,
            status: LineSearchStatus::Rejected,
        })
    }
}
