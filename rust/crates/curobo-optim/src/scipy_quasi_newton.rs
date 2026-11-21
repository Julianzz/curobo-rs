// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gradient-based SciPy methods: `CG`, `BFGS`, `L-BFGS-B`, and `Newton-CG`.
//!
//! `CG` reuses the crate [`ConjugateGradient`] driver over the production
//! [`LineSearchStrategy`]; `BFGS` maintains a dense inverse-Hessian
//! approximation with the Powell-damped update of `scipy.optimize._minimize_bfgs`;
//! `L-BFGS-B` runs the bounded two-loop recurrence over the crate
//! [`LbfgsHistory`] with the projected gradient and a box-limited step;
//! `Newton-CG` solves the Newton system with conjugate gradients on the
//! curvature from [`hessian_from_gradient`].
//!
//! Curvature for `Newton-CG` is the only place this module departs from SciPy's
//! exact-Hessian input, because the port's [`Objective`] supplies a gradient.

use crate::adapter::{
    AcceptedStep, MethodOutcome, armijo_search, check_cost, check_gradient, dense_matvec, dot,
    hessian_from_gradient, infinity_norm, norm2,
};
use crate::conjugate_gradient::{CgMethod, ConjugateGradient, ConjugateGradientConfig};
use crate::error::OptimError;
use crate::lbfgs::LbfgsHistory;
use crate::line_search::{LineSearchConfig, LineSearchStrategy, Objective};
use crate::scipy_opt::SolveParams;

const CURVATURE_SCALE: f32 = 1.0e-3;
const LBFGS_B_HISTORY: usize = 10;

/// `CG` over the crate's nonlinear conjugate-gradient driver.
pub(crate) fn conjugate_gradient(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let gtol = kwargs.gtol(1.0e-5);
    let ftol = kwargs.ftol(0.0);
    let dim = position.len();
    let mut solver = ConjugateGradient::new(
        ConjugateGradientConfig {
            max_iters,
            method: CgMethod::FletcherReeves,
            max_beta: 10.0,
            gradient_tolerance: gtol,
            relative_cost_tolerance: ftol,
        },
        dim,
    )?;
    let mut line_search = LineSearchStrategy::new(LineSearchConfig {
        backtrack_rounds: 4,
        ..LineSearchConfig::default()
    })?;
    let result = solver.minimize(objective, &mut position, &mut line_search)?;
    bounds.clip(&mut position);
    let (cost, gradient) = evaluate(objective, &position)?;
    Ok(MethodOutcome {
        position,
        cost,
        iterations: result.iterations,
        converged: result.converged || infinity_norm(&gradient) <= gtol,
    })
}

/// `BFGS` with a dense inverse-Hessian approximation.
pub(crate) fn bfgs(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let gtol = kwargs.gtol(1.0e-5);
    let ftol = kwargs.ftol(0.0);
    let dim = position.len();
    let mut inverse = identity(dim);
    let (mut cost, mut gradient) = evaluate(&mut *objective, &position)?;
    let mut iterations = 0;
    let mut converged = false;
    let mut direction = vec![0.0f32; dim];
    while iterations < max_iters {
        if infinity_norm(&gradient) <= gtol {
            converged = true;
            break;
        }
        dense_matvec(&inverse, &gradient, &mut direction);
        for value in &mut direction {
            *value = -*value;
        }
        let mut slope = dot(&gradient, &direction);
        if !slope.is_finite() || slope >= 0.0 {
            inverse = identity(dim);
            direction.clone_from(&gradient);
            for value in &mut direction {
                *value = -*value;
            }
            slope = -dot(&gradient, &gradient);
        }
        if slope >= 0.0 {
            break;
        }
        let max_alpha = bounds.max_step(&position, &direction);
        let Some(step) = armijo_search(
            &mut *objective,
            bounds,
            &position,
            &direction,
            cost,
            slope,
            max_alpha,
        )?
        else {
            break;
        };
        let displacement: Vec<f32> = step
            .position
            .iter()
            .zip(position.iter())
            .map(|(next, current)| next - current)
            .collect();
        let change: Vec<f32> = step
            .gradient
            .iter()
            .zip(gradient.iter())
            .map(|(next, current)| next - current)
            .collect();
        bfgs_update(&mut inverse, &displacement, &change);
        let relative = (cost - step.cost) / cost.abs().max(1.0);
        position = step.position;
        cost = step.cost;
        gradient = step.gradient;
        iterations += 1;
        if ftol > 0.0 && relative <= ftol {
            converged = true;
            break;
        }
    }
    Ok(MethodOutcome {
        position,
        cost,
        iterations,
        converged,
    })
}

/// `L-BFGS-B`: limited-memory BFGS with the projected gradient and box bounds.
pub(crate) fn lbfgs_b(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let gtol = kwargs.gtol(1.0e-5);
    let ftol = kwargs.ftol(1.0e-8);
    let dim = position.len();
    let mut history = LbfgsHistory::new(dim, LBFGS_B_HISTORY)?;
    let (mut cost, mut gradient) = evaluate(&mut *objective, &position)?;
    let mut projected = vec![0.0f32; dim];
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters {
        bounds.projected_gradient(&position, &gradient, &mut projected);
        if infinity_norm(&projected) <= gtol {
            converged = true;
            break;
        }
        let mut direction = if history.is_empty() {
            projected.iter().map(|value| -*value).collect::<Vec<f32>>()
        } else {
            history.direction(&projected)?
        };
        let mut slope = dot(&gradient, &direction);
        if !slope.is_finite() || slope >= 0.0 {
            history.clear();
            direction.clone_from(&projected);
            for value in &mut direction {
                *value = -*value;
            }
            slope = -dot(&projected, &projected);
        }
        if slope >= 0.0 {
            break;
        }
        let max_alpha = bounds.max_step(&position, &direction);
        let Some(step) = armijo_search(
            &mut *objective,
            bounds,
            &position,
            &direction,
            cost,
            slope,
            max_alpha,
        )?
        else {
            break;
        };
        let displacement: Vec<f32> = step
            .position
            .iter()
            .zip(position.iter())
            .map(|(next, current)| next - current)
            .collect();
        let change: Vec<f32> = step
            .gradient
            .iter()
            .zip(gradient.iter())
            .map(|(next, current)| next - current)
            .collect();
        history.push_pair(&displacement, &change)?;
        let relative = (cost - step.cost) / cost.abs().max(1.0);
        position = step.position;
        cost = step.cost;
        gradient = step.gradient;
        iterations += 1;
        if ftol > 0.0 && relative <= ftol {
            converged = true;
            break;
        }
    }
    Ok(MethodOutcome {
        position,
        cost,
        iterations,
        converged,
    })
}

/// `Newton-CG`: truncated Newton with a conjugate-gradient Newton step.
pub(crate) fn newton_cg(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let gtol = kwargs.gtol(1.0e-5);
    let ftol = kwargs.ftol(0.0);
    let (mut cost, mut gradient) = evaluate(&mut *objective, &position)?;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters {
        if infinity_norm(&gradient) <= gtol {
            converged = true;
            break;
        }
        let hessian = hessian_from_gradient(&mut *objective, &position, CURVATURE_SCALE)?;
        let mut direction = cg_newton_step(&hessian, &gradient);
        if direction.iter().all(|value| *value == 0.0) {
            direction.clone_from(&gradient);
            for value in &mut direction {
                *value = -*value;
            }
        }
        let mut slope = dot(&gradient, &direction);
        if !slope.is_finite() || slope >= 0.0 {
            direction.clone_from(&gradient);
            for value in &mut direction {
                *value = -*value;
            }
            slope = -dot(&gradient, &gradient);
        }
        let max_alpha = bounds.max_step(&position, &direction);
        let Some(step) = armijo_search(
            &mut *objective,
            bounds,
            &position,
            &direction,
            cost,
            slope,
            max_alpha,
        )?
        else {
            break;
        };
        let AcceptedStep {
            position: next,
            cost: next_cost,
            gradient: next_gradient,
            ..
        } = step;
        let relative = (cost - next_cost) / cost.abs().max(1.0);
        position = next;
        cost = next_cost;
        gradient = next_gradient;
        iterations += 1;
        if ftol > 0.0 && relative <= ftol {
            converged = true;
            break;
        }
    }
    Ok(MethodOutcome {
        position,
        cost,
        iterations,
        converged,
    })
}

fn evaluate(
    objective: &mut dyn Objective,
    position: &[f32],
) -> Result<(f32, Vec<f32>), OptimError> {
    let mut gradient = vec![0.0f32; position.len()];
    let cost = objective.value_and_gradient(position, &mut gradient)?;
    check_cost(cost)?;
    check_gradient(&gradient)?;
    Ok((cost, gradient))
}

fn identity(dim: usize) -> Vec<f32> {
    let mut matrix = vec![0.0f32; dim * dim];
    for index in 0..dim {
        matrix[index * dim + index] = 1.0;
    }
    matrix
}

fn bfgs_update(inverse: &mut [f32], displacement: &[f32], change: &[f32]) {
    let dim = displacement.len();
    let sy = dot(displacement, change);
    if sy <= 1.0e-12 * norm2(displacement) * norm2(change) {
        return;
    }
    let mut hy = vec![0.0f32; dim];
    dense_matvec(inverse, change, &mut hy);
    let yhy = dot(change, &hy);
    let coefficient = (sy + yhy) / (sy * sy);
    for row in 0..dim {
        for column in 0..dim {
            inverse[row * dim + column] += coefficient * displacement[row] * displacement[column]
                - (hy[row] * displacement[column] + displacement[row] * hy[column]) / sy;
        }
    }
}

fn cg_newton_step(hessian: &[f32], gradient: &[f32]) -> Vec<f32> {
    let dim = gradient.len();
    let mut step = vec![0.0f32; dim];
    let mut residual: Vec<f32> = gradient.iter().map(|value| -*value).collect();
    let mut direction = residual.clone();
    let mut residual_squared = dot(&residual, &residual);
    let target = 1.0e-6 * norm2(gradient);
    for _ in 0..dim.max(1) {
        let mut product = vec![0.0f32; dim];
        dense_matvec(hessian, &direction, &mut product);
        let curvature = dot(&direction, &product);
        if curvature <= 0.0 {
            break;
        }
        let alpha = residual_squared / curvature;
        for index in 0..dim {
            step[index] += alpha * direction[index];
            residual[index] -= alpha * product[index];
        }
        let next_squared = dot(&residual, &residual);
        if next_squared.sqrt() <= target {
            break;
        }
        let beta = next_squared / residual_squared;
        for index in 0..dim {
            direction[index] = residual[index] + beta * direction[index];
        }
        residual_squared = next_squared;
    }
    step
}
