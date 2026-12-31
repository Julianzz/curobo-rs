// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, workspace-reusing L-BFGS for hot paths.
//!
//! [`LbfgsB`] is the box-constrained companion of [`crate::Lbfgs`]. It keeps
//! the same bounded curvature history and two-loop recursion but descends on
//! the projected gradient, clips every trial point into `[lower, upper]`, and
//! runs an Armijo backtracking line search whose candidate buffers live in
//! [`LbfgsBWorkspace`]. It therefore allocates nothing per solve after the
//! optimizer and its workspace are built, which is what a warmed motion-planner
//! request requires; the allocating SciPy adapter
//! ([`crate::ScipyOpt`]) is deliberately not used on that path.
//!
//! The algorithm follows `scipy.optimize.minimize(method="L-BFGS-B")` as it is
//! ported in `crate::scipy_quasi_newton`: project the gradient at active bounds,
//! take a history-preconditioned direction, allow no more than the box-limited
//! step, and accept the first Armijo-satisfying point. It is a single
//! unconstrained-box solve: no active-set working set is tracked, so it is
//! exact for the convex quadratic box problems a trajectory objective produces
//! locally and monotone in cost elsewhere.

use crate::adapter::{check_cost, dot, infinity_norm};
use crate::error::OptimError;
use crate::lbfgs::{LbfgsConfig, LbfgsHistory};
use crate::line_search::Objective;

/// Armijo decrease constant of the bounded line search.
pub const LBFGSB_ARMIJO: f32 = 1.0e-4;
/// Backtracking probes one bounded step may spend before it is rejected.
pub const LBFGSB_BACKTRACKS: usize = 20;

/// Cost, iteration count, and convergence flag of one bounded solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbfgsBResult {
    /// Iterations that advanced the iterate.
    pub iterations: usize,
    /// Cost at the final iterate.
    pub cost: f32,
    /// Largest absolute component of the projected gradient at the final
    /// iterate.
    pub gradient_norm: f32,
    /// Whether a convergence tolerance or the projected gradient ended the
    /// solve.
    pub converged: bool,
}

/// Single-problem bounded L-BFGS optimizer.
#[derive(Debug, Clone)]
pub struct LbfgsB {
    config: LbfgsConfig,
    dim: usize,
    history: LbfgsHistory,
}

/// Caller-owned buffers of one bounded solve.
#[derive(Debug, Clone)]
pub struct LbfgsBWorkspace {
    gradient: Vec<f32>,
    projected: Vec<f32>,
    direction: Vec<f32>,
    displacement: Vec<f32>,
    gradient_change: Vec<f32>,
    q: Vec<f32>,
    r: Vec<f32>,
    alpha: Vec<f32>,
    candidate: Vec<f32>,
    candidate_gradient: Vec<f32>,
}

impl LbfgsBWorkspace {
    /// Allocate scratch for `dim` variables and the configured history length.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a zero dimension and the
    /// [`LbfgsHistory`] configuration failures.
    pub fn new(dim: usize, history: usize) -> Result<Self, OptimError> {
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "lbfgs-b dimension",
                expected: 1,
                found: 0,
            });
        }
        Ok(Self {
            gradient: vec![0.0; dim],
            projected: vec![0.0; dim],
            direction: vec![0.0; dim],
            displacement: vec![0.0; dim],
            gradient_change: vec![0.0; dim],
            q: vec![0.0; dim],
            r: vec![0.0; dim],
            alpha: vec![0.0; history.max(1)],
            candidate: vec![0.0; dim],
            candidate_gradient: vec![0.0; dim],
        })
    }

    /// Number of variables this workspace was sized for.
    pub fn dim(&self) -> usize {
        self.gradient.len()
    }
}

impl LbfgsB {
    /// Build a bounded optimizer for `dim`-dimensional iterates.
    ///
    /// # Errors
    ///
    /// Returns the [`LbfgsConfig::validate`] failures for a zero dimension.
    pub fn new(config: LbfgsConfig, dim: usize) -> Result<Self, OptimError> {
        config.validate()?;
        let history = LbfgsHistory::with_scaling(
            dim,
            config.history,
            config.use_geometric_scaling,
            config.epsilon,
        )?;
        Ok(Self {
            config,
            dim,
            history,
        })
    }

    /// Number of variables this optimizer accepts.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configuration this optimizer was built with.
    pub const fn config(&self) -> &LbfgsConfig {
        &self.config
    }

    /// Minimize `objective` from `position` inside `[lower, upper]`.
    ///
    /// `position` is clipped into the box on entry and updated in place. Every
    /// evaluation the bounded line search performs is written back through the
    /// workspace, so no heap allocation happens inside this call.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a mis-sized vector,
    /// [`OptimError::Config`] for a non-finite or inverted box, and the
    /// objective, finiteness, and history failures of the descent.
    pub fn minimize_with_workspace(
        &mut self,
        objective: &mut dyn Objective,
        position: &mut [f32],
        lower: &[f32],
        upper: &[f32],
        workspace: &mut LbfgsBWorkspace,
    ) -> Result<LbfgsBResult, OptimError> {
        let dim = self.dim;
        if position.len() != dim
            || lower.len() != dim
            || upper.len() != dim
            || workspace.dim() != dim
        {
            return Err(OptimError::Shape {
                what: "lbfgs-b position and box",
                expected: dim,
                found: position.len().max(lower.len()).max(upper.len()),
            });
        }
        for index in 0..dim {
            if !lower[index].is_finite() || !upper[index].is_finite() {
                return Err(OptimError::Config {
                    field: "lbfgs-b bounds",
                    requirement: "finite",
                    value: lower[index].max(upper[index]),
                });
            }
            if lower[index] > upper[index] {
                return Err(OptimError::Config {
                    field: "lbfgs-b bounds",
                    requirement: "lower <= upper",
                    value: lower[index] - upper[index],
                });
            }
            position[index] = position[index].clamp(lower[index], upper[index]);
        }

        let LbfgsBWorkspace {
            gradient,
            projected,
            direction,
            displacement,
            gradient_change,
            q,
            r,
            alpha,
            candidate,
            candidate_gradient,
        } = workspace;
        self.history.clear();
        let mut cost = objective.value_and_gradient(position, gradient)?;
        check_cost(cost)?;
        check_finite_gradient(gradient)?;

        let mut iterations = 0usize;
        let mut converged = false;
        while iterations < self.config.max_iters {
            project_gradient(position, gradient, lower, upper, projected);
            if infinity_norm(projected) <= self.config.gradient_tolerance {
                converged = true;
                break;
            }
            if self.history.is_empty() {
                fill_negated(projected, direction);
            } else {
                self.history
                    .direction_two_loop_into(projected, direction, q, r, alpha)?;
            }
            let mut slope = dot(gradient, direction);
            if !slope.is_finite() || slope >= 0.0 {
                self.history.clear();
                fill_negated(projected, direction);
                slope = -dot(projected, projected);
            }
            if !slope.is_finite() || slope >= 0.0 {
                break;
            }
            let limit = max_step(position, direction, lower, upper);
            if !limit.is_finite() {
                return Err(OptimError::Numerical {
                    what: "lbfgs-b direction is not bounded by the box",
                });
            }
            if limit <= 0.0 {
                break;
            }
            let mut scale = limit.min(1.0);
            let mut accepted = false;
            let mut accepted_cost = cost;
            for _ in 0..LBFGSB_BACKTRACKS {
                if !scale.is_finite() || scale <= 0.0 {
                    break;
                }
                for index in 0..dim {
                    candidate[index] = (position[index] + scale * direction[index])
                        .clamp(lower[index], upper[index]);
                }
                let candidate_cost = objective.value_and_gradient(candidate, candidate_gradient)?;
                check_cost(candidate_cost)?;
                check_finite_gradient(candidate_gradient)?;
                if candidate_cost <= cost + LBFGSB_ARMIJO * scale * slope {
                    accepted = true;
                    accepted_cost = candidate_cost;
                    break;
                }
                scale *= 0.5;
            }
            if !accepted {
                self.history.clear();
                break;
            }
            for index in 0..dim {
                displacement[index] = candidate[index] - position[index];
                gradient_change[index] = candidate_gradient[index] - gradient[index];
            }
            self.history.push_pair(displacement, gradient_change)?;
            let previous = cost;
            position.copy_from_slice(candidate);
            gradient.copy_from_slice(candidate_gradient);
            cost = accepted_cost;
            iterations += 1;
            if self.config.relative_cost_tolerance > 0.0
                && previous - cost <= self.config.relative_cost_tolerance * previous.abs().max(1.0)
            {
                converged = true;
                break;
            }
        }
        project_gradient(position, gradient, lower, upper, projected);
        Ok(LbfgsBResult {
            iterations,
            cost,
            gradient_norm: infinity_norm(projected),
            converged,
        })
    }
}

/// Negated projected gradient into `out`.
fn fill_negated(gradient: &[f32], out: &mut [f32]) {
    for (slot, value) in out.iter_mut().zip(gradient) {
        *slot = -*value;
    }
}

/// Projected gradient: zero every component that pushes against an active bound.
fn project_gradient(
    position: &[f32],
    gradient: &[f32],
    lower: &[f32],
    upper: &[f32],
    out: &mut [f32],
) {
    for index in 0..position.len() {
        let at_low = position[index] <= lower[index] && gradient[index] > 0.0;
        let at_high = position[index] >= upper[index] && gradient[index] < 0.0;
        out[index] = if at_low || at_high {
            0.0
        } else {
            gradient[index]
        };
    }
}

/// Largest step along `direction` that keeps `position` inside the box.
fn max_step(position: &[f32], direction: &[f32], lower: &[f32], upper: &[f32]) -> f32 {
    let mut limit = f32::INFINITY;
    for index in 0..position.len() {
        let component = direction[index];
        let distance = if component > 0.0 {
            (upper[index] - position[index]) / component
        } else if component < 0.0 {
            (lower[index] - position[index]) / component
        } else {
            f32::INFINITY
        };
        limit = limit.min(distance);
    }
    limit.max(0.0)
}

/// Rejects a non-finite gradient component.
fn check_finite_gradient(gradient: &[f32]) -> Result<(), OptimError> {
    if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
        return Err(OptimError::NonFinite {
            field: "lbfgs-b gradient",
            value,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Quadratic {
        target: [f32; 2],
    }

    impl Objective for Quadratic {
        fn value_and_gradient(
            &mut self,
            position: &[f32],
            gradient: &mut [f32],
        ) -> Result<f32, OptimError> {
            for index in 0..position.len() {
                let error = position[index] - self.target[index];
                gradient[index] = 2.0 * error;
            }
            Ok(position
                .iter()
                .zip(self.target.iter())
                .map(|(value, target)| (value - target) * (value - target))
                .sum())
        }
    }

    #[test]
    fn bounded_solve_respects_the_box_and_reuses_its_workspace() {
        let mut optimizer = LbfgsB::new(LbfgsConfig::default(), 2).expect("the optimizer builds");
        let mut workspace = LbfgsBWorkspace::new(2, 7).expect("the workspace builds");
        let mut objective = Quadratic {
            target: [5.0, -5.0],
        };
        let lower = [-1.0f32, -2.0];
        let upper = [1.0f32, 2.0];
        let mut position = [0.5f32, 0.5];
        let result = optimizer
            .minimize_with_workspace(
                &mut objective,
                &mut position,
                &lower,
                &upper,
                &mut workspace,
            )
            .expect("the bounded solve runs");
        assert!(result.cost.is_finite());
        assert!(result.iterations > 0);
        assert_eq!(position, [1.0, -2.0], "the iterate must land on the box");
        assert!(result.gradient_norm <= 1.0e-3);
    }
}
