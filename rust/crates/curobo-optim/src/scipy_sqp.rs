// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `SLSQP`: sequential quadratic programming with an active-set QP subproblem.
//!
//! Each iteration linearizes the box bounds and the caller's inequality
//! constraints into `a d + c >= 0` rows, minimizes the quadratic model
//! `0.5 d^T B d + g^T d` over them with an active-set loop (KKT systems solved
//! through an LU factorization, multipliers pruned when negative and violated
//! rows added), and steps along the solution with an `L1`-merit backtracking
//! line search. `B` is the BFGS approximation of the Lagrangian Hessian, updated
//! from the multiplier-weighted gradient difference, exactly the role of the
//! `slsqp` Fortran routine's Hessian approximation.
//!
//! This is the default `ScipyOpt` method and the one the Python adapter uses
//! when the rollout exposes constraints.

use nalgebra::{DMatrix, DVector};

use crate::adapter::{
    BoxBounds, Constraints, MethodOutcome, check_cost, check_gradient, dense_matvec, dot,
    infinity_norm,
};
use crate::error::OptimError;
use crate::line_search::Objective;
use crate::scipy_opt::SolveParams;

struct AcceptedCandidate {
    position: Vec<f32>,
    cost: f32,
    gradient: Vec<f32>,
    values: Vec<f32>,
}

pub(crate) fn slsqp(
    params: SolveParams<'_>,
    mut constraints: Constraints<'_>,
) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let ftol = kwargs.ftol(1.0e-6);
    let xtol = kwargs.xtol(1.0e-6).max(1.0e-7);
    let gtol = kwargs.gtol(1.0e-6).max(1.0e-6);
    let dim = position.len();
    let mut hessian = identity(dim);
    let (mut cost, mut gradient) = evaluate(&mut *objective, &position)?;
    let mut values = constraints.values(&position)?;
    let mut jacobian = constraints.jacobian(&position, dim)?;
    let mut penalty = 1.0f32;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters {
        let (rows, rhs) = constraint_rows(bounds, &position, &values, &jacobian, dim);
        if infinity_norm(&gradient) <= gtol {
            converged = true;
            break;
        }
        let solved = solve_qp(&hessian, &gradient, &rows, &rhs, dim);
        let (step, multipliers) = match solved {
            Some(result) => result,
            None => (
                gradient.iter().map(|value| -*value).collect(),
                vec![0.0f32; rows.len()],
            ),
        };
        let violation = rows
            .iter()
            .zip(rhs.iter())
            .map(|(row, constant)| (-(dot(row, &step) + constant)).max(0.0))
            .fold(0.0f32, f32::max);
        if infinity_norm(&step) <= xtol && violation <= xtol {
            converged = true;
            break;
        }
        let mut slope = dot(&gradient, &step);
        let mut step = step;
        if !slope.is_finite() || slope >= 0.0 {
            for (value, gradient_value) in step.iter_mut().zip(gradient.iter()) {
                *value = -*gradient_value;
            }
            slope = -dot(&gradient, &gradient);
        }
        let current_merit = cost + penalty * user_violation(&values);
        let mut alpha = 1.0f32;
        let mut accepted: Option<AcceptedCandidate> = None;
        for _ in 0..30 {
            let candidate = clipped(
                bounds,
                &position
                    .iter()
                    .zip(step.iter())
                    .map(|(current, delta)| current + alpha * delta)
                    .collect::<Vec<f32>>(),
            );
            let (candidate_cost, candidate_gradient) = evaluate(&mut *objective, &candidate)?;
            let candidate_values = constraints.values(&candidate)?;
            let candidate_merit = candidate_cost + penalty * user_violation(&candidate_values);
            if candidate_merit <= current_merit + 1.0e-4 * alpha * slope {
                accepted = Some(AcceptedCandidate {
                    position: candidate,
                    cost: candidate_cost,
                    gradient: candidate_gradient,
                    values: candidate_values,
                });
                break;
            }
            alpha *= 0.5;
        }
        let Some(next) = accepted else {
            break;
        };
        let AcceptedCandidate {
            position: next,
            cost: next_cost,
            gradient: next_gradient,
            values: next_values,
        } = next;
        let next_jacobian = constraints.jacobian(&next, dim)?;
        let next_rows = constraint_rows(bounds, &next, &next_values, &next_jacobian, dim).0;
        let previous_lagrangian = lagrangian_gradient(&gradient, &rows, &multipliers);
        let next_lagrangian = lagrangian_gradient(&next_gradient, &next_rows, &multipliers);
        let displacement: Vec<f32> = next
            .iter()
            .zip(position.iter())
            .map(|(value, previous)| value - previous)
            .collect();
        let change: Vec<f32> = next_lagrangian
            .iter()
            .zip(previous_lagrangian.iter())
            .map(|(value, previous)| value - previous)
            .collect();
        bfgs_update(&mut hessian, &displacement, &change);
        let improvement = (cost - next_cost) / cost.abs().max(1.0);
        let previous_violation = user_violation(&values);
        let next_violation = user_violation(&next_values);
        if next_violation > previous_violation {
            penalty = (penalty * 4.0).min(1.0e8);
        }
        position = next;
        cost = next_cost;
        gradient = next_gradient;
        values = next_values;
        jacobian = next_jacobian;
        iterations += 1;
        if improvement <= ftol && next_violation <= xtol {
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

fn constraint_rows(
    bounds: &BoxBounds,
    position: &[f32],
    values: &[f32],
    jacobian: &[f32],
    dim: usize,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut rows = Vec::with_capacity(2 * dim + values.len());
    let mut rhs = Vec::with_capacity(2 * dim + values.len());
    for index in 0..dim {
        let mut lower = vec![0.0f32; dim];
        lower[index] = 1.0;
        rows.push(lower);
        rhs.push(position[index] - bounds.lows()[index]);
        let mut upper = vec![0.0f32; dim];
        upper[index] = -1.0;
        rows.push(upper);
        rhs.push(bounds.highs()[index] - position[index]);
    }
    for (row, value) in values.iter().enumerate() {
        rows.push(jacobian[row * dim..(row + 1) * dim].to_vec());
        rhs.push(*value);
    }
    (rows, rhs)
}

fn user_violation(values: &[f32]) -> f32 {
    values.iter().map(|value| (-value).max(0.0)).sum()
}

fn lagrangian_gradient(gradient: &[f32], rows: &[Vec<f32>], multipliers: &[f32]) -> Vec<f32> {
    let mut result = gradient.to_vec();
    for (row, multiplier) in rows.iter().zip(multipliers.iter()) {
        if *multiplier == 0.0 {
            continue;
        }
        for (value, slope) in result.iter_mut().zip(row.iter()) {
            *value -= multiplier * slope;
        }
    }
    result
}

fn identity(dim: usize) -> Vec<f32> {
    let mut matrix = vec![0.0f32; dim * dim];
    for index in 0..dim {
        matrix[index * dim + index] = 1.0;
    }
    matrix
}

fn bfgs_update(hessian: &mut [f32], displacement: &[f32], change: &[f32]) {
    let dim = displacement.len();
    let product = dot(change, displacement);
    if product <= 1.0e-10 {
        return;
    }
    let mut hessian_step = vec![0.0f32; dim];
    dense_matvec(hessian, displacement, &mut hessian_step);
    let curvature = dot(displacement, &hessian_step);
    if curvature <= 1.0e-12 {
        return;
    }
    for row in 0..dim {
        for column in 0..dim {
            hessian[row * dim + column] += change[row] * change[column] / product
                - hessian_step[row] * hessian_step[column] / curvature;
        }
    }
}

fn clipped(bounds: &BoxBounds, values: &[f32]) -> Vec<f32> {
    let mut clipped = values.to_vec();
    bounds.clip(&mut clipped);
    clipped
}

fn solve_qp(
    hessian: &[f32],
    gradient: &[f32],
    rows: &[Vec<f32>],
    rhs: &[f32],
    dim: usize,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let mut regularized = hessian.to_vec();
    let mut active: Vec<usize> = Vec::new();
    let mut multipliers = vec![0.0f32; rows.len()];
    for _ in 0..4 * (rows.len() + dim) + 16 {
        let solved = solve_kkt(&regularized, gradient, rows, rhs, dim, &active).or_else(|| {
            for index in 0..dim {
                regularized[index * dim + index] += 1.0e-4;
            }
            solve_kkt(&regularized, gradient, rows, rhs, dim, &active)
        });
        let (step, lambda) = solved?;
        let mut dropped: Option<usize> = None;
        let mut worst = -1.0e-6f32;
        for (slot, _) in active.iter().enumerate() {
            if lambda[slot] < worst {
                worst = lambda[slot];
                dropped = Some(slot);
            }
        }
        if let Some(slot) = dropped {
            active.remove(slot);
            continue;
        }
        let mut added: Option<usize> = None;
        let mut largest = 1.0e-6f32;
        for (index, (row, constant)) in rows.iter().zip(rhs.iter()).enumerate() {
            if active.contains(&index) {
                continue;
            }
            let violation = -(dot(row, &step) + constant);
            if violation > largest {
                largest = violation;
                added = Some(index);
            }
        }
        if let Some(index) = added {
            active.push(index);
            continue;
        }
        for (slot, &index) in active.iter().enumerate() {
            multipliers[index] = lambda[slot].max(0.0);
        }
        return Some((step, multipliers));
    }
    None
}

fn solve_kkt(
    hessian: &[f32],
    gradient: &[f32],
    rows: &[Vec<f32>],
    rhs: &[f32],
    dim: usize,
    active: &[usize],
) -> Option<(Vec<f32>, Vec<f32>)> {
    let size = dim + active.len();
    let mut matrix = DMatrix::zeros(size, size);
    let mut vector = DVector::zeros(size);
    for row in 0..dim {
        for column in 0..dim {
            matrix[(row, column)] = hessian[row * dim + column];
        }
        vector[row] = -gradient[row];
    }
    for (slot, &index) in active.iter().enumerate() {
        for column in 0..dim {
            matrix[(dim + slot, column)] = rows[index][column];
            matrix[(column, dim + slot)] = -rows[index][column];
        }
        vector[dim + slot] = -rhs[index];
    }
    let solution = matrix.lu().solve(&vector)?;
    let mut step = Vec::with_capacity(dim);
    let mut lambda = Vec::with_capacity(active.len());
    for index in 0..dim {
        let value = solution[index];
        if !value.is_finite() {
            return None;
        }
        step.push(value);
    }
    for slot in 0..active.len() {
        let value = solution[dim + slot];
        if !value.is_finite() {
            return None;
        }
        lambda.push(value);
    }
    Some((step, lambda))
}
