// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks for the Levenberg-Marquardt trust region, the production
//! line-search strategies, conjugate gradient, and gradient descent.
//!
//! The LM fixture is a coupled five-residual, three-variable least-squares
//! problem. Its accepted/rejected sequence and final state are compared against
//! an independent reference that assembles `JtJ` and solves with LU partial
//! pivoting, so the production Cholesky path cannot agree with it by
//! construction.

use curobo_optim::{
    CgMethod, ConjugateGradient, ConjugateGradientConfig, GradientDescent, GradientDescentConfig,
    LeastSquaresObjective, LevenbergMarquardt, LineSearch, LineSearchConfig, LineSearchContext,
    LineSearchStatus, LineSearchStrategy, LineSearchType, LmConfig, NormalEquations, Objective,
    OptimError,
};

const DIM: usize = 3;
const RESIDUAL_COUNT: usize = 5;

fn half_sum_squares(values: &[f32]) -> f32 {
    0.5 * values.iter().map(|value| value * value).sum::<f32>()
}

fn fixture_residual_and_jacobian(position: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (x0, x1, x2) = (position[0], position[1], position[2]);
    let residual = vec![
        x0 - 1.0,
        1.5 * (x1 - 0.5),
        2.0 * (x2 + 0.25),
        0.5 * (x0 * x1 - 0.8),
        0.25 * (x1 * x2 + 0.3),
    ];
    let mut jacobian = vec![0.0f32; RESIDUAL_COUNT * DIM];
    jacobian[0] = 1.0;
    jacobian[4] = 1.5;
    jacobian[8] = 2.0;
    jacobian[9] = 0.5 * x1;
    jacobian[10] = 0.5 * x0;
    jacobian[13] = 0.25 * x2;
    jacobian[14] = 0.25 * x1;
    (residual, jacobian)
}

struct CoupledResiduals;

impl LeastSquaresObjective for CoupledResiduals {
    fn residual_count(&self, dim: usize) -> usize {
        assert_eq!(dim, DIM);
        RESIDUAL_COUNT
    }

    fn residual_and_jacobian(
        &mut self,
        position: &[f32],
        residual: &mut [f32],
        jacobian: &mut [f32],
    ) -> Result<f32, OptimError> {
        let (values, entries) = fixture_residual_and_jacobian(position);
        residual.copy_from_slice(&values);
        jacobian.copy_from_slice(&entries);
        Ok(half_sum_squares(&values))
    }
}

fn reference_normal_equations(
    jacobian: &[f32],
    residual: &[f32],
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut jtj = vec![0.0f32; dim * dim];
    let mut gradient = vec![0.0f32; dim];
    for row in 0..residual.len() {
        for left in 0..dim {
            gradient[left] += jacobian[row * dim + left] * residual[row];
            for right in 0..dim {
                jtj[left * dim + right] += jacobian[row * dim + left] * jacobian[row * dim + right];
            }
        }
    }
    (jtj, gradient)
}

fn reference_lu_solve(matrix: &[f32], rhs: &[f32], dim: usize) -> Vec<f32> {
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    for column in 0..dim {
        let mut pivot = column;
        for row in (column + 1)..dim {
            if a[row * dim + column].abs() > a[pivot * dim + column].abs() {
                pivot = row;
            }
        }
        if pivot != column {
            for entry in 0..dim {
                a.swap(pivot * dim + entry, column * dim + entry);
            }
            b.swap(pivot, column);
        }
        let diagonal = a[column * dim + column];
        for row in (column + 1)..dim {
            let factor = a[row * dim + column] / diagonal;
            for entry in column..dim {
                a[row * dim + entry] -= factor * a[column * dim + entry];
            }
            b[row] -= factor * b[column];
        }
    }
    let mut solution = vec![0.0f32; dim];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for column in (row + 1)..dim {
            sum -= a[row * dim + column] * solution[column];
        }
        solution[row] = sum / a[row * dim + row];
    }
    solution
}

#[derive(Debug, Clone)]
struct LmStepRecord {
    delta: Vec<f32>,
    trust_ratio: f32,
    damping: f32,
    accepted: bool,
}

const LM_DAMPING_FACTOR: f32 = 2.0;
const LM_RHO_MIN: f32 = 1.0e-3;
const LM_LAMBDA_MIN: f32 = 1.0e-5;
const LM_LAMBDA_MAX: f32 = 1.0e10;

fn reference_lm_steps(start: &[f32], iterations: usize) -> Vec<LmStepRecord> {
    let mut position = start.to_vec();
    let (mut residual, mut jacobian) = fixture_residual_and_jacobian(&position);
    let mut cost = half_sum_squares(&residual);
    let mut damping = 1.0f32;
    let mut records = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let (jtj, gradient) = reference_normal_equations(&jacobian, &residual, DIM);
        let mut damped = jtj;
        for index in 0..DIM {
            damped[index * DIM + index] += damping;
        }
        let rhs: Vec<f32> = gradient.iter().map(|value| -value).collect();
        let delta = reference_lu_solve(&damped, &rhs, DIM);
        let mut reduction = 0.0f32;
        for (index, &delta_index) in delta.iter().enumerate() {
            reduction += delta_index * (damping * delta_index - gradient[index]);
        }
        let trial: Vec<f32> = position
            .iter()
            .zip(delta.iter())
            .map(|(value, step)| value + step)
            .collect();
        let (trial_residual, trial_jacobian) = fixture_residual_and_jacobian(&trial);
        let trial_cost = half_sum_squares(&trial_residual);
        let trust_ratio = (cost - trial_cost) / (0.5 * reduction + 1.0e-8);
        let accepted = trust_ratio >= LM_RHO_MIN;
        if accepted {
            position = trial;
            residual = trial_residual;
            jacobian = trial_jacobian;
            cost = trial_cost;
            damping = (damping / LM_DAMPING_FACTOR).max(LM_LAMBDA_MIN);
        } else {
            damping = (damping * LM_DAMPING_FACTOR).min(LM_LAMBDA_MAX);
        }
        records.push(LmStepRecord {
            delta,
            trust_ratio,
            damping,
            accepted,
        });
    }
    records
}

fn lm_config(max_iters: usize) -> LmConfig {
    LmConfig {
        rho_min: LM_RHO_MIN,
        max_iters,
        ..LmConfig::default()
    }
}

fn production_lm_steps(start: &[f32], iterations: usize) -> Vec<LmStepRecord> {
    let mut optimizer = LevenbergMarquardt::new(lm_config(iterations)).unwrap();
    let mut position = start.to_vec();
    let (mut residual, mut jacobian) = fixture_residual_and_jacobian(&position);
    let mut cost = half_sum_squares(&residual);
    let mut records = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let candidate = optimizer.candidate(&jacobian, &residual, DIM).unwrap();
        let trial: Vec<f32> = position
            .iter()
            .zip(candidate.delta.iter())
            .map(|(value, step)| value + step)
            .collect();
        let (trial_residual, trial_jacobian) = fixture_residual_and_jacobian(&trial);
        let trial_cost = half_sum_squares(&trial_residual);
        let decision = optimizer
            .decide(cost, trial_cost, candidate.predicted_reduction)
            .unwrap();
        records.push(LmStepRecord {
            delta: candidate.delta,
            trust_ratio: decision.trust_ratio,
            damping: decision.damping,
            accepted: decision.accepted,
        });
        if decision.accepted {
            position = trial;
            residual = trial_residual;
            jacobian = trial_jacobian;
            cost = trial_cost;
        }
    }
    records
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        let difference = (actual_value - expected_value).abs();
        assert!(
            difference <= tolerance,
            "{what} component {index}: {actual_value} vs {expected_value} differs by {difference}"
        );
    }
}

#[test]
fn lm_line_search_golden_trust_region_sequence_matches_reference() {
    let start = [2.5f32, -1.5, 1.5];
    let expected_accept = [true, true, true, true, true];
    let expected_damping = [0.5f32, 0.25, 0.125, 0.0625, 0.03125];
    let reference = reference_lm_steps(&start, expected_accept.len());
    let production = production_lm_steps(&start, expected_accept.len());
    assert_eq!(production.len(), expected_accept.len());

    for (index, ((expected, reference), production)) in expected_accept
        .iter()
        .zip(reference.iter())
        .zip(production.iter())
        .enumerate()
    {
        assert_eq!(
            production.accepted, *expected,
            "iteration {index} accept/reject differs from the golden sequence"
        );
        assert_eq!(
            production.accepted, reference.accepted,
            "iteration {index} accept/reject differs from the reference"
        );
        assert_close(&production.delta, &reference.delta, 1.0e-5, "lm delta");
        assert!(
            (production.trust_ratio - reference.trust_ratio).abs() <= 1.0e-5,
            "iteration {index} trust ratio {} vs {}",
            production.trust_ratio,
            reference.trust_ratio
        );
        assert!(
            (production.damping - expected_damping[index]).abs() <= 1.0e-6,
            "iteration {index} damping {} vs {}",
            production.damping,
            expected_damping[index]
        );
    }

    let mut optimizer = LevenbergMarquardt::new(lm_config(5)).unwrap();
    let mut position = start;
    let result = optimizer
        .minimize(&mut CoupledResiduals, &mut position)
        .unwrap();
    assert_eq!(result.iterations, 5);
    assert_eq!(result.accepted_steps, 5);
    assert_eq!(result.rejected_steps, 0);
    assert!(!result.converged);
    assert!((result.damping - 0.03125).abs() <= 1.0e-7);
    assert!((result.cost - 0.010399989).abs() <= 1.0e-6);
    assert!((result.residual_norm - 0.12601437).abs() <= 1.0e-6);
    assert_close(
        &position,
        &[1.0335624, 0.53017724, -0.2513791],
        1.0e-5,
        "lm final position",
    );
}

struct SquareResidual;

impl LeastSquaresObjective for SquareResidual {
    fn residual_count(&self, dim: usize) -> usize {
        assert_eq!(dim, 1);
        1
    }

    fn residual_and_jacobian(
        &mut self,
        position: &[f32],
        residual: &mut [f32],
        jacobian: &mut [f32],
    ) -> Result<f32, OptimError> {
        residual[0] = position[0] * position[0] - 1.0;
        jacobian[0] = 2.0 * position[0];
        Ok(half_sum_squares(&residual[..1]))
    }
}

#[test]
fn lm_line_search_golden_rejections_escalate_damping() {
    let mut optimizer = LevenbergMarquardt::new(LmConfig {
        lambda_initial: 1.0e-3,
        rho_min: LM_RHO_MIN,
        max_iters: 8,
        ..LmConfig::default()
    })
    .unwrap();
    let mut position = [0.1f32];
    let result = optimizer
        .minimize(&mut SquareResidual, &mut position)
        .unwrap();
    assert_eq!(result.iterations, 8);
    assert_eq!(result.accepted_steps, 1);
    assert_eq!(result.rejected_steps, 7);
    assert!((result.damping - 0.064).abs() <= 1.0e-7);
    assert!((result.cost - 0.20145054).abs() <= 1.0e-6);
    assert!((result.residual_norm - 0.6347449).abs() <= 1.0e-6);
    assert!((position[0] - 1.2785715).abs() <= 1.0e-6);
}

#[test]
fn lm_line_search_golden_normal_equations_match_reference() {
    let position = [0.4f32, -0.3, 0.9];
    let (residual, jacobian) = fixture_residual_and_jacobian(&position);
    let system = NormalEquations::new(&jacobian, &residual, DIM).unwrap();
    let (jtj, gradient) = reference_normal_equations(&jacobian, &residual, DIM);
    assert_eq!(system.dim(), DIM);
    assert_eq!(system.residual_count(), RESIDUAL_COUNT);
    assert_close(system.jtj(), &jtj, 1.0e-5, "jtj");
    assert_close(system.gradient(), &gradient, 1.0e-5, "gradient");

    for damping in [1.0f32, 0.1, 1.0e-3] {
        let delta = system.solve(damping).unwrap();
        let mut damped = jtj.clone();
        for index in 0..DIM {
            damped[index * DIM + index] += damping;
        }
        let rhs: Vec<f32> = gradient.iter().map(|value| -value).collect();
        let expected = reference_lu_solve(&damped, &rhs, DIM);
        assert_close(&delta, &expected, 1.0e-5, "damped solution");
    }
}

#[test]
fn lm_line_search_golden_zero_diagonal_jtj_returns_numerical_error() {
    let zero_jacobian = vec![0.0f32; 2 * DIM];
    let residual = vec![1.0f32, -1.0];
    let mut optimizer = LevenbergMarquardt::new(LmConfig {
        max_damping_retries: 4,
        ..LmConfig::default()
    })
    .unwrap();
    let error = optimizer
        .candidate(&zero_jacobian, &residual, DIM)
        .unwrap_err();
    assert!(
        matches!(error, OptimError::Numerical { .. }),
        "expected a typed numerical error, got {error:?}"
    );
    assert!((optimizer.damping() - 16.0).abs() <= 1.0e-6);

    let partial_jacobian = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
    let system = NormalEquations::new(&partial_jacobian, &residual, DIM).unwrap();
    let error = system.solve(1.0).unwrap_err();
    assert!(
        matches!(error, OptimError::Numerical { .. }),
        "expected a typed numerical error for the zero column, got {error:?}"
    );
}

#[test]
fn lm_line_search_golden_singular_system_errors_from_minimize_after_budget() {
    struct DegenerateResiduals;

    impl LeastSquaresObjective for DegenerateResiduals {
        fn residual_count(&self, _dim: usize) -> usize {
            2
        }

        fn residual_and_jacobian(
            &mut self,
            position: &[f32],
            residual: &mut [f32],
            jacobian: &mut [f32],
        ) -> Result<f32, OptimError> {
            residual[0] = position[0] - 1.0;
            residual[1] = position[1] - 2.0;
            jacobian.fill(0.0);
            Ok(half_sum_squares(&residual[..2]))
        }
    }

    let mut optimizer = LevenbergMarquardt::new(LmConfig {
        max_damping_retries: 3,
        ..LmConfig::default()
    })
    .unwrap();
    let mut position = [0.0f32, 0.0];
    let error = optimizer
        .minimize(&mut DegenerateResiduals, &mut position)
        .unwrap_err();
    assert!(matches!(error, OptimError::Numerical { .. }));
}

struct Quadratic {
    center: f32,
}

impl Objective for Quadratic {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let error = position[0] - self.center;
        gradient[0] = error;
        Ok(0.5 * error * error)
    }
}

struct IncreasingObjective {
    calls: usize,
}

impl Objective for IncreasingObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        self.calls += 1;
        gradient[0] = 2.0 * position[0];
        Ok(1.0 + position[0] * position[0])
    }
}

fn strategy(kind: LineSearchType, backtrack_rounds: u32) -> LineSearchStrategy {
    LineSearchStrategy::new(LineSearchConfig {
        strategy: kind,
        backtrack_rounds,
        ..LineSearchConfig::default()
    })
    .unwrap()
}

fn run_line_search(
    strategy: &mut LineSearchStrategy,
    objective: &mut dyn Objective,
    position: &[f32],
    direction: &[f32],
    cost: f32,
    slope: f32,
) -> Result<curobo_optim::LineSearchStep, OptimError> {
    strategy.search(
        objective,
        LineSearchContext {
            position,
            direction,
            cost,
            slope,
        },
    )
}

#[test]
fn lm_line_search_golden_strategy_selection_matches_reference() {
    let cases = [
        (1.0f32, 0.0f32, 1.5f32, -1.5f32),
        (0.0f32, -1.0f32, 1.95f32, -1.95f32),
    ];
    let expected = [
        [
            (LineSearchType::Greedy, 0.7f32),
            (LineSearchType::Armijo, 1.0),
            (LineSearchType::Wolfe, 1.0),
            (LineSearchType::StrongWolfe, 1.0),
            (LineSearchType::ApproxWolfe, 1.0),
            (LineSearchType::ApproxStrongWolfe, 1.0),
        ],
        [
            (LineSearchType::Greedy, 0.7),
            (LineSearchType::Armijo, 1.0),
            (LineSearchType::Wolfe, 1.0),
            (LineSearchType::StrongWolfe, 0.7),
            (LineSearchType::ApproxWolfe, 1.0),
            (LineSearchType::ApproxStrongWolfe, 0.7),
        ],
    ];

    for (case_index, &(center, start, direction, slope)) in cases.iter().enumerate() {
        let cost = 0.5 * (start - center) * (start - center);
        for &(kind, alpha) in &expected[case_index] {
            let mut objective = Quadratic { center };
            let mut search = strategy(kind, 0);
            let step = run_line_search(
                &mut search,
                &mut objective,
                &[start],
                &[direction],
                cost,
                slope,
            )
            .unwrap();
            assert_eq!(step.status, LineSearchStatus::Accepted);
            assert!(
                (step.alpha - alpha).abs() <= 1.0e-6,
                "{kind:?} on case {case_index} selected {} instead of {alpha}",
                step.alpha
            );
            let expected_cost = 0.5 * (start + alpha * direction - center).powi(2);
            assert!((step.cost - expected_cost).abs() <= 1.0e-6);
            assert!((step.gradient[0] - (start + alpha * direction - center)).abs() <= 1.0e-6);
            assert!(step.cost < cost);
        }
    }
}

#[test]
fn lm_line_search_golden_backtracking_reaches_smaller_probe() {
    let mut objective = Quadratic { center: 0.001 };
    let mut search = strategy(LineSearchType::Armijo, 2);
    assert_eq!(search.probe_budget(), 12);
    let cost = 0.5 * (0.0 - 0.001f32) * (0.0 - 0.001);
    let slope = (0.0 - 0.001) * 1.0;
    let step = run_line_search(&mut search, &mut objective, &[0.0], &[1.0], cost, slope).unwrap();
    assert_eq!(step.status, LineSearchStatus::Accepted);
    assert!((step.alpha - 0.001).abs() <= 1.0e-9, "alpha {}", step.alpha);
    assert!(step.cost < cost);
}

#[test]
fn lm_line_search_golden_budget_exhaustion_returns_typed_error() {
    for kind in [
        LineSearchType::Greedy,
        LineSearchType::Armijo,
        LineSearchType::Wolfe,
        LineSearchType::StrongWolfe,
        LineSearchType::ApproxWolfe,
        LineSearchType::ApproxStrongWolfe,
    ] {
        let mut objective = IncreasingObjective { calls: 0 };
        let mut search = strategy(kind, 2);
        let error =
            run_line_search(&mut search, &mut objective, &[0.0], &[1.0], 1.0, -1.0).unwrap_err();
        assert!(
            matches!(error, OptimError::LineSearch { .. }),
            "{kind:?} returned {error:?}"
        );
        assert_eq!(objective.calls, 12, "{kind:?} probe count");
    }
}

fn reference_cg_direction(
    method: CgMethod,
    gradient: &[f32],
    previous_gradient: &[f32],
    previous_direction: &[f32],
    max_beta: f32,
) -> Vec<f32> {
    let dot = |left: &[f32], right: &[f32]| -> f32 {
        left.iter()
            .zip(right.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
    };
    let numerator = dot(gradient, gradient);
    let denominator = dot(previous_gradient, previous_gradient);
    let beta = match method {
        CgMethod::FletcherReeves => numerator / denominator,
        CgMethod::PolakRibiere => {
            let difference: Vec<f32> = gradient
                .iter()
                .zip(previous_gradient.iter())
                .map(|(current, previous)| current - previous)
                .collect();
            dot(gradient, &difference) / denominator
        }
        CgMethod::DaiYuan => {
            let difference: Vec<f32> = gradient
                .iter()
                .zip(previous_gradient.iter())
                .map(|(current, previous)| current - previous)
                .collect();
            numerator / -dot(previous_direction, &difference)
        }
    };
    let beta = if beta.is_nan() {
        0.0
    } else {
        beta.clamp(0.0, max_beta)
    };
    gradient
        .iter()
        .zip(previous_direction.iter())
        .map(|(value, previous)| -value + beta * previous)
        .collect()
}

#[test]
fn lm_line_search_golden_cg_directions_match_reference() {
    let gradients = [
        [1.0f32, -2.0, 0.5],
        [0.3, 0.1, -0.8],
        [-0.5, 2.0, 1.5],
        [1.2, 0.4, -3.2],
    ];
    let expected = [
        (
            CgMethod::FletcherReeves,
            [
                [-1.0f32, 2.0, -0.5],
                [-0.4409524, 0.18190476, 0.72952384],
                [-3.3732305, -0.4021879, 4.9079795],
                [-7.344469, -1.1326008, 12.140073],
            ],
        ),
        (
            CgMethod::PolakRibiere,
            [
                [-1.0f32, 2.0, -0.5],
                [-0.49809524, 0.29619047, 0.7009524],
                [-4.4809523, 0.96190476, 5.509524],
                [-12.533362, 2.032879, 17.134857],
            ],
        ),
        (
            CgMethod::DaiYuan,
            [
                [-1.0f32, 2.0, -0.5],
                [-0.3, -0.1, 0.8],
                [0.5, -2.0, -1.5],
                [-1.2, -0.4, 3.2],
            ],
        ),
    ];

    for (method, goldens) in expected {
        let mut optimizer = ConjugateGradient::new(
            ConjugateGradientConfig {
                method,
                ..ConjugateGradientConfig::default()
            },
            DIM,
        )
        .unwrap();
        let mut previous_gradient: Option<[f32; DIM]> = None;
        let mut previous_direction: Option<Vec<f32>> = None;
        for (index, gradient) in gradients.iter().enumerate() {
            let direction = optimizer.direction(gradient).unwrap();
            assert_close(&direction, &goldens[index], 1.0e-5, "cg direction");
            if let (Some(previous_gradient), Some(previous_direction)) =
                (previous_gradient, previous_direction.as_ref())
            {
                let reference = reference_cg_direction(
                    method,
                    gradient,
                    &previous_gradient,
                    previous_direction,
                    10.0,
                );
                assert_close(&direction, &reference, 1.0e-5, "cg reference direction");
            }
            previous_gradient = Some(*gradient);
            previous_direction = Some(direction);
        }
    }
}

struct DiagonalQuadratic {
    diagonal: [f32; 4],
    target: [f32; 4],
}

impl Objective for DiagonalQuadratic {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let mut cost = 0.0f32;
        for index in 0..4 {
            let error = position[index] - self.target[index];
            cost += 0.5 * self.diagonal[index] * error * error;
            gradient[index] = self.diagonal[index] * error;
        }
        Ok(cost)
    }
}

fn diagonal_quadratic() -> DiagonalQuadratic {
    DiagonalQuadratic {
        diagonal: [1.0, 2.0, 4.0, 8.0],
        target: [1.0, -0.5, 0.25, 2.0],
    }
}

#[test]
fn lm_line_search_golden_cg_converges_with_production_line_search() {
    for method in [
        CgMethod::FletcherReeves,
        CgMethod::PolakRibiere,
        CgMethod::DaiYuan,
    ] {
        let mut objective = diagonal_quadratic();
        let target = objective.target;
        let mut optimizer = ConjugateGradient::new(
            ConjugateGradientConfig {
                max_iters: 200,
                method,
                gradient_tolerance: 1.0e-5,
                ..ConjugateGradientConfig::default()
            },
            4,
        )
        .unwrap();
        let mut position = [0.0f32; 4];
        let mut line_search = strategy(LineSearchType::Armijo, 8);
        let result = optimizer
            .minimize(&mut objective, &mut position, &mut line_search)
            .unwrap();
        assert!(result.converged, "{method:?} did not converge");
        assert!(result.cost <= 1.0e-8, "{method:?} cost {}", result.cost);
        for (value, expected) in position.iter().zip(target.iter()) {
            assert!(
                (value - expected).abs() <= 1.0e-3,
                "{method:?}: {value} vs {expected}"
            );
        }
    }
}

#[test]
fn lm_line_search_golden_gradient_descent_matches_reference_iterates() {
    let mut objective = diagonal_quadratic();
    let diagonal = objective.diagonal;
    let target = objective.target;
    let step_scale = 0.01f32;
    let iterations = 20;

    let mut reference = [0.0f32; 4];
    for _ in 0..iterations {
        for index in 0..4 {
            reference[index] -= step_scale * diagonal[index] * (reference[index] - target[index]);
        }
    }

    let mut optimizer = GradientDescent::new(
        GradientDescentConfig {
            max_iters: iterations,
            step_scale,
            gradient_tolerance: 1.0e-12,
            ..GradientDescentConfig::default()
        },
        4,
    )
    .unwrap();
    let mut position = [0.0f32; 4];
    let result = optimizer.minimize(&mut objective, &mut position).unwrap();
    assert_eq!(result.iterations, iterations);
    assert!(!result.converged);
    assert_close(&position, &reference, 1.0e-6, "gradient descent iterates");
}

#[test]
fn lm_line_search_golden_gradient_descent_rejects_invalid_step_scale() {
    let error = GradientDescent::new(
        GradientDescentConfig {
            step_scale: 0.0,
            ..GradientDescentConfig::default()
        },
        2,
    )
    .unwrap_err();
    assert!(matches!(error, OptimError::Config { .. }));
}
