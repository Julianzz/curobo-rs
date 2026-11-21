// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Quadratic-model trust-region methods: `dogleg`, `trust-ncg`, `trust-exact`,
//! and `trust-krylov`.
//!
//! All four run the same acceptance loop (`scipy.optimize._trustregion`): build
//! the quadratic model from the gradient and the central-difference Hessian,
//! solve the trust-region subproblem, and accept the step by its reduction
//! ratio with the `eta = 0.15` threshold and the 0.25/0.75 radius updates. They
//! differ only in the subproblem:
//!
//! - `dogleg` interpolates between the Cauchy point and the Newton point.
//! - `trust-ncg` uses Steihaug's truncated conjugate gradient.
//! - `trust-exact` solves the dense eigen-decomposition problem exactly.
//! - `trust-krylov` builds a Lanczos tridiagonal basis and solves the
//!   tridiagonal subproblem exactly, the same subspace SciPy's GLTR iteration
//!   works in.
//!
//! Bounds are enforced by clipping the accepted candidate into the action box.

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use crate::adapter::{
    MethodOutcome, check_cost, check_gradient, dense_matvec, dense_quadratic, dot,
    hessian_from_gradient, infinity_norm, norm2,
};
use crate::error::OptimError;
use crate::line_search::Objective;
use crate::scipy_opt::SolveParams;

const CURVATURE_SCALE: f32 = 1.0e-3;
const ETA: f32 = 0.15;
const MAX_REJECTIONS: usize = 50;
const KRYLOV_DIM: usize = 20;
const SHIFT_EPSILON: f32 = 1.0e-6;

/// Trust-region subproblem a [`minimize`] call solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrVariant {
    /// `dogleg`.
    Dogleg,
    /// `trust-ncg` (Steihaug truncated CG).
    Steihaug,
    /// `trust-exact` (dense eigendecomposition).
    Exact,
    /// `trust-krylov` (Lanczos basis).
    Krylov,
}

pub(crate) fn minimize(
    params: SolveParams<'_>,
    variant: TrVariant,
) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let gtol = kwargs.gtol(1.0e-5);
    let xtol = kwargs.xtol(1.0e-8).max(1.0e-7);
    let (mut cost, mut gradient) = evaluate(&mut *objective, &position)?;
    let mut radius = 1.0f32;
    let mut iterations = 0usize;
    let mut rejections = 0usize;
    let mut converged = false;
    while iterations < max_iters && rejections <= MAX_REJECTIONS {
        if infinity_norm(&gradient) <= gtol {
            converged = true;
            break;
        }
        let hessian = hessian_from_gradient(&mut *objective, &position, CURVATURE_SCALE)?;
        let step = subproblem(&hessian, &gradient, radius, variant);
        let mut step_norm = norm2(&step);
        if step_norm <= xtol * (norm2(&position) + xtol) {
            converged = infinity_norm(&gradient) <= gtol;
            break;
        }
        let predicted = -(dot(&gradient, &step) + 0.5 * dense_quadratic(&hessian, &step));
        let mut candidate: Vec<f32> = position
            .iter()
            .zip(step.iter())
            .map(|(current, delta)| current + delta)
            .collect();
        bounds.clip(&mut candidate);
        let (candidate_cost, candidate_gradient) = evaluate(&mut *objective, &candidate)?;
        step_norm = norm2(
            &candidate
                .iter()
                .zip(position.iter())
                .map(|(next, current)| next - current)
                .collect::<Vec<f32>>(),
        );
        let actual = cost - candidate_cost;
        let ratio = if predicted > 0.0 {
            actual / predicted
        } else {
            0.0
        };
        if ratio > ETA {
            position = candidate;
            cost = candidate_cost;
            gradient = candidate_gradient;
            iterations += 1;
            if ratio < 0.25 {
                radius = (0.25 * step_norm).max(xtol);
            } else if ratio > 0.75 && step_norm >= 0.99 * radius {
                radius = (2.0 * radius).min(1.0e8);
            }
        } else {
            radius = (0.25 * radius).max(xtol);
            rejections += 1;
            if radius <= xtol {
                break;
            }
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

fn subproblem(hessian: &[f32], gradient: &[f32], radius: f32, variant: TrVariant) -> Vec<f32> {
    match variant {
        TrVariant::Dogleg => dogleg(hessian, gradient, radius),
        TrVariant::Steihaug => steihaug(hessian, gradient, radius),
        TrVariant::Exact => exact(hessian, gradient, radius),
        TrVariant::Krylov => krylov(hessian, gradient, radius),
    }
}

fn boundary_step(gradient: &[f32], radius: f32) -> Vec<f32> {
    let norm = norm2(gradient);
    if norm == 0.0 {
        return vec![0.0f32; gradient.len()];
    }
    gradient
        .iter()
        .map(|value| -radius * value / norm)
        .collect()
}

fn dogleg(hessian: &[f32], gradient: &[f32], radius: f32) -> Vec<f32> {
    let Some(newton) = solve_linear(hessian, gradient) else {
        return boundary_step(gradient, radius);
    };
    if norm2(&newton) <= radius {
        return newton;
    }
    let curvature = dense_quadratic(hessian, gradient);
    if curvature <= 0.0 {
        return boundary_step(gradient, radius);
    }
    let scale = dot(gradient, gradient) / curvature;
    let cauchy: Vec<f32> = gradient.iter().map(|value| -scale * value).collect();
    let cauchy_norm = norm2(&cauchy);
    if cauchy_norm >= radius {
        return boundary_step(gradient, radius);
    }
    let difference: Vec<f32> = newton
        .iter()
        .zip(cauchy.iter())
        .map(|(target, start)| target - start)
        .collect();
    let quadratic = dot(&difference, &difference);
    let linear = 2.0 * dot(&cauchy, &difference);
    let constant = dot(&cauchy, &cauchy) - radius * radius;
    let discriminant = (linear * linear - 4.0 * quadratic * constant).max(0.0);
    let tau = if quadratic > 0.0 {
        (-linear + discriminant.sqrt()) / (2.0 * quadratic)
    } else {
        0.0
    };
    cauchy
        .iter()
        .zip(difference.iter())
        .map(|(start, delta)| start + tau * delta)
        .collect()
}

fn steihaug(hessian: &[f32], gradient: &[f32], radius: f32) -> Vec<f32> {
    let dim = gradient.len();
    let mut step = vec![0.0f32; dim];
    let mut residual = gradient.to_vec();
    let mut direction: Vec<f32> = gradient.iter().map(|value| -*value).collect();
    let mut residual_squared = dot(&residual, &residual);
    let target = 1.0e-6 * residual_squared.sqrt();
    for _ in 0..(2 * dim).max(2) {
        let mut product = vec![0.0f32; dim];
        dense_matvec(hessian, &direction, &mut product);
        let curvature = dot(&direction, &product);
        if curvature <= 0.0 {
            return extend_to_boundary(&step, &direction, radius);
        }
        let alpha = residual_squared / curvature;
        let next: Vec<f32> = step
            .iter()
            .zip(direction.iter())
            .map(|(current, delta)| current + alpha * delta)
            .collect();
        if norm2(&next) >= radius {
            return extend_to_boundary(&step, &direction, radius);
        }
        step = next;
        for index in 0..dim {
            residual[index] += alpha * product[index];
        }
        let next_squared = dot(&residual, &residual);
        if next_squared.sqrt() <= target {
            return step;
        }
        let beta = next_squared / residual_squared;
        for index in 0..dim {
            direction[index] = -residual[index] + beta * direction[index];
        }
        residual_squared = next_squared;
    }
    step
}

fn extend_to_boundary(step: &[f32], direction: &[f32], radius: f32) -> Vec<f32> {
    let a = dot(direction, direction);
    if a <= 0.0 {
        return step.to_vec();
    }
    let b = 2.0 * dot(step, direction);
    let c = dot(step, step) - radius * radius;
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let tau = (-b + discriminant.sqrt()) / (2.0 * a);
    step.iter()
        .zip(direction.iter())
        .map(|(start, delta)| start + tau * delta)
        .collect()
}

fn exact(hessian: &[f32], gradient: &[f32], radius: f32) -> Vec<f32> {
    let dim = gradient.len();
    let matrix = DMatrix::from_row_slice(dim, dim, hessian);
    let eigen = SymmetricEigen::new(matrix);
    let eigenvalues: Vec<f32> = (0..dim).map(|index| eigen.eigenvalues[index]).collect();
    let projections: Vec<f32> = (0..dim)
        .map(|column| {
            (0..dim)
                .map(|row| eigen.eigenvectors[(row, column)] * gradient[row])
                .sum()
        })
        .collect();
    let smallest = eigenvalues.iter().copied().fold(f32::INFINITY, f32::min);
    let norm_at = |shift: f32| -> f32 {
        projections
            .iter()
            .zip(eigenvalues.iter())
            .map(|(projection, value)| {
                let denominator = value + shift;
                if denominator.abs() < f32::MIN_POSITIVE {
                    0.0
                } else {
                    (projection / denominator) * (projection / denominator)
                }
            })
            .sum::<f32>()
            .sqrt()
    };
    if smallest > 0.0
        && norm_at(0.0) <= radius
        && let Some(unconstrained) = solve_linear(hessian, gradient)
    {
        return unconstrained;
    }
    let mut lower = (-smallest).max(0.0) + SHIFT_EPSILON;
    let mut upper = lower + 1.0;
    let mut guard = 0;
    while norm_at(upper) > radius && guard < 60 {
        upper = lower + 2.0 * (upper - lower);
        guard += 1;
    }
    let mut shift = upper;
    for _ in 0..80 {
        shift = 0.5 * (lower + upper);
        if norm_at(shift) > radius {
            lower = shift;
        } else {
            upper = shift;
        }
    }
    (0..dim)
        .map(|row| {
            let mut step = 0.0f32;
            for column in 0..dim {
                let denominator = eigenvalues[column] + shift;
                if denominator.abs() >= f32::MIN_POSITIVE {
                    step -= projections[column] / denominator * eigen.eigenvectors[(row, column)];
                }
            }
            step
        })
        .collect()
}

fn krylov(hessian: &[f32], gradient: &[f32], radius: f32) -> Vec<f32> {
    let dim = gradient.len();
    let gradient_norm = norm2(gradient);
    if gradient_norm == 0.0 {
        return vec![0.0f32; dim];
    }
    let max_basis = dim.min(KRYLOV_DIM);
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(max_basis);
    basis.push(gradient.iter().map(|value| value / gradient_norm).collect());
    let mut diagonal = Vec::with_capacity(max_basis);
    let mut off_diagonal = Vec::with_capacity(max_basis);
    let mut previous = vec![0.0f32; dim];
    let mut previous_beta = 0.0f32;
    let mut size = max_basis;
    for index in 0..max_basis {
        let current = basis[index].clone();
        let mut product = vec![0.0f32; dim];
        dense_matvec(hessian, &current, &mut product);
        if index > 0 {
            for (value, previous_value) in product.iter_mut().zip(previous.iter()) {
                *value -= previous_beta * previous_value;
            }
        }
        diagonal.push(dot(&product, &current));
        for vector in &basis {
            let overlap = dot(&product, vector);
            for (value, basis_value) in product.iter_mut().zip(vector.iter()) {
                *value -= overlap * basis_value;
            }
        }
        let beta = norm2(&product);
        if index + 1 == max_basis || beta <= 1.0e-7 * gradient_norm {
            size = index + 1;
            break;
        }
        off_diagonal.push(beta);
        previous = current;
        previous_beta = beta;
        basis.push(product.iter().map(|value| value / beta).collect());
    }
    let mut tridiagonal = vec![0.0f32; size * size];
    for index in 0..size {
        tridiagonal[index * size + index] = diagonal[index];
        if index + 1 < size {
            let off = off_diagonal.get(index).copied().unwrap_or(0.0);
            tridiagonal[index * size + index + 1] = off;
            tridiagonal[(index + 1) * size + index] = off;
        }
    }
    let reduced: Vec<f32> = (0..size)
        .map(|column| {
            basis[column]
                .iter()
                .zip(gradient.iter())
                .map(|(basis_value, gradient_value)| basis_value * gradient_value)
                .sum()
        })
        .collect();
    let reduced_step = exact(&tridiagonal, &reduced, radius);
    let mut step = vec![0.0f32; dim];
    for (coordinate, basis_vector) in reduced_step.iter().zip(basis.iter()) {
        for (value, basis_value) in step.iter_mut().zip(basis_vector.iter()) {
            *value += coordinate * basis_value;
        }
    }
    step
}

fn solve_linear(hessian: &[f32], gradient: &[f32]) -> Option<Vec<f32>> {
    let dim = gradient.len();
    let matrix = DMatrix::from_row_slice(dim, dim, hessian);
    let rhs = DVector::from_column_slice(gradient);
    let solved = matrix.lu().solve(&rhs)?;
    let step: Vec<f32> = solved.iter().map(|value| -*value).collect();
    step.iter().all(|value| value.is_finite()).then_some(step)
}
