// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Derivative-free SciPy methods: `Nelder-Mead`, `Powell`, and `COBYLA`.
//!
//! `Nelder-Mead` is SciPy's ordering/reflection/expansion/contraction/shrink
//! simplex with the `xatol`/`fatol` termination pair and bounds applied by
//! clipping every vertex. `Powell` runs the direction-set method: each
//! iteration minimizes along every stored direction with a bracketed golden
//! section, then replaces the direction with the largest decrease by the total
//! displacement when the extrapolated point improves. `COBYLA` builds linear
//! models of the objective and the constraints over the trust radius and steps
//! in the box vertex that lowers the penalized model; a caller-supplied
//! constraint set enters through an `L1` penalty, matching SciPy's `COBYLA`
//! treatment of inequality constraints.
//!
//! All three read the objective through [`Objective`] and use its cost only,
//! because the Python adapter always supplies `jac=True` and SciPy ignores the
//! gradient for these methods.

use crate::adapter::{BoxBounds, Constraints, MethodOutcome, check_cost, dot};
use crate::error::OptimError;
use crate::line_search::Objective;
use crate::scipy_opt::SolveParams;

pub(crate) fn nelder_mead(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        position,
        max_iters,
        kwargs,
    } = params;
    let xatol = kwargs.xatol.or(kwargs.tol).unwrap_or(1.0e-4);
    let fatol = kwargs.fatol.or(kwargs.tol).unwrap_or(1.0e-4);
    let dim = position.len();
    let mut simplex: Vec<Vec<f32>> = Vec::with_capacity(dim + 1);
    simplex.push(position.clone());
    for index in 0..dim {
        let mut vertex = position.clone();
        let offset = if position[index] != 0.0 {
            0.05 * position[index]
        } else {
            2.5e-4
        };
        vertex[index] += offset;
        bounds.clip(&mut vertex);
        simplex.push(vertex);
    }
    let mut values: Vec<f32> = simplex
        .iter()
        .map(|vertex| cost_only(&mut *objective, vertex))
        .collect::<Result<_, _>>()?;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters {
        sort_simplex(&mut simplex, &mut values);
        let spread = simplex[1..]
            .iter()
            .flat_map(|vertex| vertex.iter().zip(simplex[0].iter()))
            .map(|(value, best)| (value - best).abs())
            .fold(0.0f32, f32::max);
        let value_spread = values[1..]
            .iter()
            .map(|value| (value - values[0]).abs())
            .fold(0.0f32, f32::max);
        if spread <= xatol && value_spread <= fatol {
            converged = true;
            break;
        }
        let mut centroid = vec![0.0f32; dim];
        for vertex in &simplex[..dim] {
            for (slot, value) in centroid.iter_mut().zip(vertex.iter()) {
                *slot += value / dim as f32;
            }
        }
        let worst = dim;
        let reflected = clipped(
            bounds,
            &centroid
                .iter()
                .zip(simplex[worst].iter())
                .map(|(center, value)| 2.0 * center - value)
                .collect::<Vec<f32>>(),
        );
        let reflected_cost = cost_only(&mut *objective, &reflected)?;
        if reflected_cost < values[0] {
            let expanded = clipped(
                bounds,
                &centroid
                    .iter()
                    .zip(reflected.iter())
                    .map(|(center, value)| center + 2.0 * (value - center))
                    .collect::<Vec<f32>>(),
            );
            let expanded_cost = cost_only(&mut *objective, &expanded)?;
            if expanded_cost < reflected_cost {
                simplex[worst] = expanded;
                values[worst] = expanded_cost;
            } else {
                simplex[worst] = reflected;
                values[worst] = reflected_cost;
            }
        } else if reflected_cost < values[dim - 1] {
            simplex[worst] = reflected;
            values[worst] = reflected_cost;
        } else {
            let outside = reflected_cost < values[worst];
            let contracted = clipped(
                bounds,
                &centroid
                    .iter()
                    .zip(if outside {
                        reflected.iter()
                    } else {
                        simplex[worst].iter()
                    })
                    .map(|(center, value)| center + 0.5 * (value - center))
                    .collect::<Vec<f32>>(),
            );
            let contracted_cost = cost_only(&mut *objective, &contracted)?;
            let comparison = if outside {
                reflected_cost
            } else {
                values[worst]
            };
            if contracted_cost < comparison {
                simplex[worst] = contracted;
                values[worst] = contracted_cost;
            } else {
                let best = simplex[0].clone();
                for vertex in simplex.iter_mut().skip(1) {
                    for (value, center) in vertex.iter_mut().zip(best.iter()) {
                        *value = center + 0.5 * (*value - center);
                    }
                    bounds.clip(vertex);
                }
                for index in 1..=dim {
                    values[index] = cost_only(&mut *objective, &simplex[index])?;
                }
            }
        }
        iterations += 1;
    }
    sort_simplex(&mut simplex, &mut values);
    Ok(MethodOutcome {
        position: simplex[0].clone(),
        cost: values[0],
        iterations,
        converged,
    })
}

pub(crate) fn powell(params: SolveParams<'_>) -> Result<MethodOutcome, OptimError> {
    let SolveParams {
        objective,
        bounds,
        mut position,
        max_iters,
        kwargs,
    } = params;
    let ftol = kwargs.ftol(1.0e-4);
    let xtol = kwargs.xtol(1.0e-4);
    let dim = position.len();
    let mut directions: Vec<Vec<f32>> = (0..dim)
        .map(|index| {
            let mut direction = vec![0.0f32; dim];
            direction[index] = 1.0;
            direction
        })
        .collect();
    let mut cost = cost_only(&mut *objective, &position)?;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters {
        let start = position.clone();
        let start_cost = cost;
        let mut largest_decrease = 0.0f32;
        let mut largest_index = 0;
        for (index, direction) in directions.iter().cloned().enumerate() {
            let (next, next_cost) =
                line_minimize(&mut *objective, bounds, &position, cost, &direction)?;
            let decrease = cost - next_cost;
            if decrease > largest_decrease {
                largest_decrease = decrease;
                largest_index = index;
            }
            position = next;
            cost = next_cost;
        }
        iterations += 1;
        if 2.0 * (start_cost - cost) <= ftol * (start_cost.abs() + cost.abs()) + 1.0e-8 {
            converged = true;
            break;
        }
        let extrapolated = clipped(
            bounds,
            &position
                .iter()
                .zip(start.iter())
                .map(|(current, previous)| 2.0 * current - previous)
                .collect::<Vec<f32>>(),
        );
        if cost_only(&mut *objective, &extrapolated)? < start_cost {
            let displacement: Vec<f32> = position
                .iter()
                .zip(start.iter())
                .map(|(current, previous)| current - previous)
                .collect();
            let (next, next_cost) =
                line_minimize(&mut *objective, bounds, &position, cost, &displacement)?;
            if next_cost < cost {
                position = next;
                cost = next_cost;
                directions[largest_index] = displacement;
            }
        }
        if position
            .iter()
            .zip(start.iter())
            .all(|(current, previous)| (current - previous).abs() <= xtol)
        {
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

pub(crate) fn cobyla(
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
    let rhobeg = kwargs.rhobeg.or(kwargs.tol).unwrap_or(1.0);
    let rhoend = kwargs.rhoend.or(kwargs.ftol).unwrap_or(1.0e-4);
    let dim = position.len();
    let constraint_count = constraints.count();
    let mut radius = rhobeg;
    let mut penalty = 1.0f32;
    let mut values = constraints.values(&position)?;
    let mut cost = cost_only(&mut *objective, &position)?;
    let mut merit = penalized(cost, &values, penalty);
    let mut best_position = position.clone();
    let mut best_cost = cost;
    let mut best_merit = merit;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iters && radius > rhoend {
        let mut model_gradient = vec![0.0f32; dim];
        let mut model_jacobian = vec![0.0f32; constraint_count * dim];
        for index in 0..dim {
            let mut probe = position.clone();
            let forward = bounds.highs()[index] - position[index];
            let backward = position[index] - bounds.lows()[index];
            let step = if forward >= radius || forward >= backward {
                forward.min(radius)
            } else {
                -backward.min(radius)
            };
            if step == 0.0 {
                continue;
            }
            probe[index] += step;
            bounds.clip(&mut probe);
            let probe_cost = cost_only(&mut *objective, &probe)?;
            model_gradient[index] = (probe_cost - cost) / step;
            if constraint_count > 0 {
                let probe_values = constraints.values(&probe)?;
                for row in 0..constraint_count {
                    model_jacobian[row * dim + index] = (probe_values[row] - values[row]) / step;
                }
            }
        }
        let mut step = vec![0.0f32; dim];
        for _round in 0..6 {
            for index in 0..dim {
                let upper = radius.min(bounds.highs()[index] - position[index]).max(0.0);
                let lower = -(radius.min(position[index] - bounds.lows()[index]).max(0.0));
                let mut best_value = f32::INFINITY;
                let mut best_step = step[index];
                for candidate in [lower, 0.0, upper] {
                    step[index] = candidate;
                    let value = linear_merit(
                        &model_gradient,
                        &model_jacobian,
                        &values,
                        &step,
                        constraint_count,
                        penalty,
                    );
                    if value < best_value {
                        best_value = value;
                        best_step = candidate;
                    }
                }
                step[index] = best_step;
            }
        }
        let candidate = clipped(
            bounds,
            &position
                .iter()
                .zip(step.iter())
                .map(|(current, delta)| current + delta)
                .collect::<Vec<f32>>(),
        );
        let candidate_cost = cost_only(&mut *objective, &candidate)?;
        let candidate_values = constraints.values(&candidate)?;
        let candidate_merit = penalized(candidate_cost, &candidate_values, penalty);
        let predicted = -linear_merit(
            &model_gradient,
            &model_jacobian,
            &values,
            &step,
            constraint_count,
            penalty,
        );
        let improvement = merit - candidate_merit;
        if improvement > 0.0 {
            let ratio = if predicted > 0.0 {
                improvement / predicted
            } else {
                0.0
            };
            position = candidate;
            cost = candidate_cost;
            values = candidate_values;
            merit = candidate_merit;
            if ratio < 0.5 {
                radius *= 0.5;
            }
            if values.iter().any(|value| *value < 0.0) {
                penalty = (penalty * 2.0).min(1.0e8);
            }
            if merit < best_merit {
                best_position.clone_from(&position);
                best_cost = cost;
                best_merit = merit;
            }
        } else {
            radius *= 0.5;
        }
        iterations += 1;
        if radius <= rhoend {
            converged = true;
        }
    }
    Ok(MethodOutcome {
        position: best_position,
        cost: best_cost,
        iterations,
        converged,
    })
}

fn cost_only(objective: &mut dyn Objective, position: &[f32]) -> Result<f32, OptimError> {
    let mut gradient = vec![0.0f32; position.len()];
    let cost = objective.value_and_gradient(position, &mut gradient)?;
    check_cost(cost)?;
    Ok(cost)
}

fn penalized(cost: f32, constraints: &[f32], penalty: f32) -> f32 {
    let violation: f32 = constraints.iter().map(|value| (-value).max(0.0)).sum();
    cost + penalty * violation
}

fn linear_merit(
    gradient: &[f32],
    jacobian: &[f32],
    constraints: &[f32],
    step: &[f32],
    constraint_count: usize,
    penalty: f32,
) -> f32 {
    let dim = step.len();
    let mut value = dot(gradient, step);
    for row in 0..constraint_count {
        let linearized = constraints[row] + dot(&jacobian[row * dim..(row + 1) * dim], step);
        value += penalty * (-linearized).max(0.0);
    }
    value
}

fn clipped(bounds: &BoxBounds, values: &[f32]) -> Vec<f32> {
    let mut clipped = values.to_vec();
    bounds.clip(&mut clipped);
    clipped
}

fn sort_simplex(simplex: &mut [Vec<f32>], values: &mut [f32]) {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&left, &right| {
        values[left]
            .total_cmp(&values[right])
            .then(left.cmp(&right))
    });
    let sorted_simplex: Vec<Vec<f32>> = order.iter().map(|&index| simplex[index].clone()).collect();
    let sorted_values: Vec<f32> = order.iter().map(|&index| values[index]).collect();
    simplex.clone_from_slice(&sorted_simplex);
    values.clone_from_slice(&sorted_values);
}

fn line_minimize(
    objective: &mut dyn Objective,
    bounds: &BoxBounds,
    position: &[f32],
    base_cost: f32,
    direction: &[f32],
) -> Result<(Vec<f32>, f32), OptimError> {
    let positive = bounds.max_step(position, direction);
    let negative_direction: Vec<f32> = direction.iter().map(|value| -*value).collect();
    let negative = bounds.max_step(position, &negative_direction);
    let forward = if positive > 0.0 {
        evaluate_step(objective, bounds, position, direction, 1.0f32.min(positive))?
    } else {
        f32::INFINITY
    };
    let backward = if negative > 0.0 {
        evaluate_step(
            objective,
            bounds,
            position,
            direction,
            -1.0f32.min(negative),
        )?
    } else {
        f32::INFINITY
    };
    let (sign, limit) = if forward <= backward {
        (1.0f32, positive)
    } else {
        (-1.0f32, negative)
    };
    let mut lower = 0.0f32;
    let mut lower_cost = base_cost;
    let mut upper = sign * 1.0f32.min(limit);
    let mut upper_cost = if forward <= backward {
        forward
    } else {
        backward
    };
    let mut width = 1.0f32;
    let mut guard = 0;
    while upper_cost < lower_cost && upper.abs() < limit && guard < 40 {
        lower = upper;
        lower_cost = upper_cost;
        width *= 1.6;
        upper = sign * (upper.abs() + width).min(limit);
        upper_cost = evaluate_step(objective, bounds, position, direction, upper)?;
        guard += 1;
    }
    if upper.abs() >= limit && upper_cost < lower_cost {
        let best = sign * limit;
        let candidate = clipped(
            bounds,
            &position
                .iter()
                .zip(direction.iter())
                .map(|(value, delta)| value + best * delta)
                .collect::<Vec<f32>>(),
        );
        return Ok((
            candidate,
            evaluate_step(objective, bounds, position, direction, best)?,
        ));
    }
    let (mut low, mut high) = if lower < upper {
        (lower, upper)
    } else {
        (upper, lower)
    };
    let ratio = 0.618_034f32;
    let mut left = high - ratio * (high - low);
    let mut right = low + ratio * (high - low);
    let mut left_cost = evaluate_step(objective, bounds, position, direction, left)?;
    let mut right_cost = evaluate_step(objective, bounds, position, direction, right)?;
    for _ in 0..64 {
        if (high - low).abs() <= 1.0e-6 {
            break;
        }
        if left_cost <= right_cost {
            high = right;
            right = left;
            right_cost = left_cost;
            left = high - ratio * (high - low);
            left_cost = evaluate_step(objective, bounds, position, direction, left)?;
        } else {
            low = left;
            left = right;
            left_cost = right_cost;
            right = low + ratio * (high - low);
            right_cost = evaluate_step(objective, bounds, position, direction, right)?;
        }
    }
    let mut best_step = 0.5 * (low + high);
    let mut best_cost = evaluate_step(objective, bounds, position, direction, best_step)?;
    for candidate in [low, high, 0.0] {
        let candidate_cost = evaluate_step(objective, bounds, position, direction, candidate)?;
        if candidate_cost < best_cost {
            best_step = candidate;
            best_cost = candidate_cost;
        }
    }
    let candidate = clipped(
        bounds,
        &position
            .iter()
            .zip(direction.iter())
            .map(|(value, delta)| value + best_step * delta)
            .collect::<Vec<f32>>(),
    );
    Ok((candidate, best_cost))
}

fn evaluate_step(
    objective: &mut dyn Objective,
    bounds: &BoxBounds,
    position: &[f32],
    direction: &[f32],
    step: f32,
) -> Result<f32, OptimError> {
    let mut candidate: Vec<f32> = position
        .iter()
        .zip(direction.iter())
        .map(|(value, delta)| value + step * delta)
        .collect();
    bounds.clip(&mut candidate);
    cost_only(objective, &candidate)
}
