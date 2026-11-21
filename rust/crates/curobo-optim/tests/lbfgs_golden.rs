// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks for the L-BFGS step forms, the bounded history, the
//! deterministic line-search double, and the typed failure paths.

use curobo_optim::{
    BacktrackingTestDouble, Lbfgs, LbfgsConfig, LbfgsHistory, LbfgsStep, Objective, OptimError,
};

struct Rosenbrock;

impl Objective for Rosenbrock {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let residual = 1.0f32 - position[0];
        let coupling = position[1] - position[0] * position[0];
        gradient[0] = -2.0 * residual - 400.0 * position[0] * coupling;
        gradient[1] = 200.0 * coupling;
        Ok(residual * residual + 100.0 * coupling * coupling)
    }
}

struct GoldenCost {
    diagonal: Vec<f32>,
    target: Vec<f32>,
}

impl GoldenCost {
    fn new(dim: usize) -> Self {
        let diagonal = (0..dim).map(|j| 1.0f32 + 0.25 * j as f32).collect();
        let target = (0..dim).map(|j| 0.5f32 - 0.1 * j as f32).collect();
        Self { diagonal, target }
    }
}

impl Objective for GoldenCost {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let mut cost = 0.0f32;
        for j in 0..position.len() {
            let error = position[j] - self.target[j];
            cost += 0.5 * self.diagonal[j] * error * error;
            gradient[j] = self.diagonal[j] * error;
        }
        Ok(cost)
    }
}

struct NanGradient;

impl Objective for NanGradient {
    fn value_and_gradient(
        &mut self,
        _position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        gradient.fill(f32::NAN);
        Ok(1.0)
    }
}

fn test_double() -> BacktrackingTestDouble {
    BacktrackingTestDouble::default()
}

fn synthetic_pairs(m: usize, dim: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..m)
        .map(|i| {
            let s: Vec<f32> = (0..dim)
                .map(|j| ((i * 7 + j * 11) % 13) as f32 * 0.1 - 0.6)
                .collect();
            let y: Vec<f32> = (0..dim)
                .map(|j| (1.5 + 0.2 * j as f32) * s[j] + 0.1 * (((i * 3 + j * 5) % 7) as f32 - 3.0))
                .collect();
            (s, y)
        })
        .collect()
}

fn synthetic_gradient(dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|j| ((j * 5 + 3) % 9) as f32 * 0.1 - 0.4)
        .collect()
}

fn reference_two_loop(
    pairs: &[(Vec<f32>, Vec<f32>)],
    gradient: &[f32],
    geometric: bool,
    epsilon: f32,
) -> Vec<f32> {
    let dim = gradient.len();
    let m = pairs.len();
    let curvature =
        |s: &[f32], y: &[f32]| -> f32 { s.iter().zip(y.iter()).map(|(a, b)| a * b).sum() };

    let mut q = gradient.to_vec();
    let mut alpha = vec![0.0f32; m];
    for i in (0..m).rev() {
        let (s, y) = &pairs[i];
        let value = s.iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f32>() / curvature(s, y);
        alpha[i] = value;
        for (value_q, value_y) in q.iter_mut().zip(y.iter()) {
            *value_q -= value * value_y;
        }
    }

    let (s_newest, y_newest) = &pairs[m - 1];
    let newest_ss: f32 = s_newest.iter().map(|value| value * value).sum();
    let newest_yy: f32 = y_newest.iter().map(|value| value * value).sum();
    let mut gamma = if geometric {
        (newest_ss / newest_yy).sqrt()
    } else {
        curvature(s_newest, y_newest) / newest_yy
    };
    if !gamma.is_finite() || gamma <= 0.0 {
        gamma = epsilon;
    }

    let mut r: Vec<f32> = q.iter().map(|value| gamma * value).collect();
    for i in 0..m {
        let (s, y) = &pairs[i];
        let beta = r.iter().zip(y.iter()).map(|(a, b)| a * b).sum::<f32>() / curvature(s, y);
        let coefficient = alpha[i] - beta;
        for (value_r, value_s) in r.iter_mut().zip(s.iter()) {
            *value_r += coefficient * value_s;
        }
    }
    debug_assert_eq!(r.len(), dim);
    r.iter().map(|value| -value).collect()
}

fn history_from(pairs: &[(Vec<f32>, Vec<f32>)], dim: usize) -> LbfgsHistory {
    let mut history = LbfgsHistory::with_scaling(dim, pairs.len(), true, 0.01).unwrap();
    for (s, y) in pairs {
        assert!(history.push_pair(s, y).unwrap());
    }
    history
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        let difference = (actual_value - expected_value).abs();
        assert!(
            difference <= tolerance,
            "component {index}: {actual_value} vs {expected_value} differs by {difference}"
        );
    }
}

#[test]
fn lbfgs_golden_rosenbrock_converges_from_fixed_start() {
    let mut configuration = LbfgsConfig {
        history: 7,
        max_iters: 400,
        ..LbfgsConfig::default()
    };
    configuration.gradient_tolerance = 1.0e-6;
    let mut optimizer = Lbfgs::new(configuration, 2).unwrap();
    let mut position = [-1.2f32, 1.0];
    let mut line_search = test_double();

    let result = optimizer
        .minimize(&mut Rosenbrock, &mut position, &mut line_search)
        .unwrap();

    assert!(result.converged, "gradient tolerance was not reached");
    assert!(
        result.cost <= 1.0e-10,
        "final cost {} is above the Rosenbrock golden",
        result.cost
    );
    assert!((position[0] - 1.0).abs() <= 1.0e-4, "x = {}", position[0]);
    assert!((position[1] - 1.0).abs() <= 1.0e-3, "y = {}", position[1]);
    assert!(
        (5..=80).contains(&result.iterations),
        "iteration count {} is outside the golden band",
        result.iterations
    );
    assert_eq!(result.iterations, 22);
    assert!(optimizer.history().len() <= 7);
}

#[test]
fn lbfgs_golden_golden_cost_convergence() {
    let mut objective = GoldenCost::new(6);
    let target = objective.target.clone();
    let mut optimizer = Lbfgs::new(
        LbfgsConfig {
            history: 7,
            max_iters: 30,
            ..LbfgsConfig::default()
        },
        6,
    )
    .unwrap();
    let mut position = vec![0.0f32; 6];
    let mut line_search = test_double();

    let result = optimizer
        .minimize(&mut objective, &mut position, &mut line_search)
        .unwrap();

    assert!(result.converged);
    assert!(result.cost <= 1.0e-10, "final cost {}", result.cost);
    assert!(result.gradient_norm <= 1.0e-5);
    for (value, expected) in position.iter().zip(target.iter()) {
        assert!((value - expected).abs() <= 1.0e-4, "{value} vs {expected}");
    }
}

#[test]
fn lbfgs_golden_step_matches_reference_implementation() {
    let (m, dim) = (5, 12);
    let pairs = synthetic_pairs(m, dim);
    let gradient = synthetic_gradient(dim);
    let history = history_from(&pairs, dim);

    let expected = reference_two_loop(&pairs, &gradient, true, 0.01);
    let two_loop = history.direction(&gradient).unwrap();
    assert_close(&two_loop, &expected, 1.0e-5);
}

#[test]
fn lbfgs_golden_vector_free_matches_two_loop() {
    let (m, dim) = (5, 12);
    let pairs = synthetic_pairs(m, dim);
    let gradient = synthetic_gradient(dim);
    let history = history_from(&pairs, dim);

    let two_loop = history
        .direction_with(LbfgsStep::TwoLoop, &gradient)
        .unwrap();
    let vector_free = history
        .direction_with(LbfgsStep::VectorFree, &gradient)
        .unwrap();
    assert_close(&vector_free, &two_loop, 1.0e-5);
}

#[test]
fn lbfgs_golden_compact_matches_two_loop() {
    let (m, dim) = (5, 12);
    let pairs = synthetic_pairs(m, dim);
    let gradient = synthetic_gradient(dim);
    let history = history_from(&pairs, dim);

    let two_loop = history
        .direction_with(LbfgsStep::TwoLoop, &gradient)
        .unwrap();
    let compact = history.direction_compact(&gradient).unwrap();
    assert_close(&compact, &two_loop, 1.0e-5);
}

#[test]
fn lbfgs_golden_all_step_forms_converge_on_rosenbrock() {
    for step in [
        LbfgsStep::TwoLoop,
        LbfgsStep::VectorFree,
        LbfgsStep::Compact,
    ] {
        let mut optimizer = Lbfgs::new(
            LbfgsConfig {
                history: 7,
                max_iters: 400,
                step,
                ..LbfgsConfig::default()
            },
            2,
        )
        .unwrap();
        let mut position = [-1.2f32, 1.0];
        let mut line_search = test_double();
        let result = optimizer
            .minimize(&mut Rosenbrock, &mut position, &mut line_search)
            .unwrap();
        assert!(result.converged, "{step:?} did not converge");
        assert!(
            result.cost <= 1.0e-8,
            "{step:?} stopped at cost {}",
            result.cost
        );
        assert!(
            (position[0] - 1.0).abs() <= 1.0e-3 && (position[1] - 1.0).abs() <= 1.0e-2,
            "{step:?} stopped at {position:?}"
        );
    }
}

#[test]
fn lbfgs_golden_compact_matches_two_loop_on_short_dimension() {
    let (m, dim) = (7, 2);
    let pairs = synthetic_pairs(m, dim);
    let gradient = synthetic_gradient(dim);
    let history = history_from(&pairs, dim);

    let two_loop = history.direction(&gradient).unwrap();
    let compact = history.direction_compact(&gradient).unwrap();
    assert_close(&compact, &two_loop, 1.0e-5);
}

#[test]
fn lbfgs_golden_wrapped_history_matches_reference() {
    let pairs = synthetic_pairs(6, 12);
    let gradient = synthetic_gradient(12);
    let mut history = LbfgsHistory::with_scaling(12, 3, true, 0.01).unwrap();
    for (s, y) in &pairs {
        assert!(history.push_pair(s, y).unwrap());
    }

    let expected = reference_two_loop(&pairs[3..], &gradient, true, 0.01);
    let two_loop = history.direction(&gradient).unwrap();
    assert_close(&two_loop, &expected, 1.0e-5);

    let vector_free = history
        .direction_with(LbfgsStep::VectorFree, &gradient)
        .unwrap();
    assert_close(&vector_free, &two_loop, 1.0e-5);
    let compact = history.direction_compact(&gradient).unwrap();
    assert_close(&compact, &two_loop, 1.0e-5);
}

#[test]
fn lbfgs_golden_empty_history_uses_epsilon_scale() {
    let history = LbfgsHistory::with_scaling(3, 2, true, 0.25).unwrap();
    let direction = history.direction(&[1.0f32, -2.0, 4.0]).unwrap();
    assert_close(&direction, &[-0.25f32, 0.5, -1.0], 1.0e-6);

    let optimizer = Lbfgs::new(LbfgsConfig::default(), 3).unwrap();
    let initial = optimizer
        .direction(&[0.0f32; 3], &[1.0f32, -2.0, 4.0])
        .unwrap();
    assert_close(&initial, &[-0.1f32, 0.2, -0.4], 1.0e-6);
}

#[test]
fn lbfgs_golden_history_length_is_enforced() {
    let pairs = synthetic_pairs(6, 2);
    let mut history = LbfgsHistory::new(2, 3).unwrap();
    for (s, y) in &pairs {
        assert!(history.push_pair(s, y).unwrap());
    }

    assert_eq!(history.capacity(), 3);
    assert_eq!(history.len(), 3);
    assert_eq!(history.pair(0).0, pairs[3].0.as_slice());
    assert_eq!(history.pair(1).0, pairs[4].0.as_slice());
    assert_eq!(history.pair(2).0, pairs[5].0.as_slice());

    let reversed: Vec<f32> = pairs[5].1.iter().map(|value| -value).collect();
    assert!(!history.push_pair(&pairs[5].0, &reversed).unwrap());
    assert_eq!(history.len(), 3);

    history.clear();
    assert!(history.is_empty());
    assert_eq!(history.gamma(), 0.01);
}

#[test]
fn lbfgs_golden_mismatched_lengths_are_shape_errors() {
    let history = LbfgsHistory::new(3, 2).unwrap();
    let error = history.direction(&[1.0f32, 2.0]).unwrap_err();
    assert!(matches!(
        error,
        OptimError::Shape {
            what: "gradient",
            expected: 3,
            found: 2
        }
    ));

    let mut history = LbfgsHistory::new(3, 2).unwrap();
    let error = history
        .push_pair(&[1.0f32, 2.0, 3.0], &[1.0f32, 2.0])
        .unwrap_err();
    assert!(matches!(
        error,
        OptimError::Shape {
            what: "history y",
            expected: 3,
            found: 2
        }
    ));

    let optimizer = Lbfgs::new(LbfgsConfig::default(), 3).unwrap();
    let error = optimizer
        .direction(&[1.0f32, 2.0, 3.0], &[1.0f32, 2.0])
        .unwrap_err();
    assert!(matches!(
        error,
        OptimError::Shape {
            what: "gradient",
            expected: 3,
            found: 2
        }
    ));

    let mut optimizer = Lbfgs::new(LbfgsConfig::default(), 3).unwrap();
    let mut position = [0.0f32; 2];
    let mut line_search = test_double();
    let error = optimizer
        .minimize(&mut GoldenCost::new(2), &mut position, &mut line_search)
        .unwrap_err();
    assert!(matches!(
        error,
        OptimError::Shape {
            what: "position",
            expected: 3,
            found: 2
        }
    ));
}

#[test]
fn lbfgs_golden_nan_gradient_is_typed_error() {
    let mut optimizer = Lbfgs::new(LbfgsConfig::default(), 2).unwrap();
    let mut position = [0.0f32; 2];
    let mut line_search = test_double();
    let error = optimizer
        .minimize(&mut NanGradient, &mut position, &mut line_search)
        .unwrap_err();
    assert!(matches!(
        error,
        OptimError::NonFinite {
            field: "gradient",
            ..
        }
    ));

    let history = LbfgsHistory::new(2, 2).unwrap();
    let error = history.direction(&[f32::NAN, 0.0]).unwrap_err();
    assert!(matches!(
        error,
        OptimError::NonFinite {
            field: "gradient",
            ..
        }
    ));

    let history = LbfgsHistory::new(2, 2).unwrap();
    let error = history.direction_compact(&[f32::NAN, 0.0]).unwrap_err();
    assert!(matches!(
        error,
        OptimError::NonFinite {
            field: "gradient",
            ..
        }
    ));

    let mut history = LbfgsHistory::new(2, 2).unwrap();
    let error = history
        .push_pair(&[f32::INFINITY, 0.0], &[1.0, 1.0])
        .unwrap_err();
    assert!(matches!(
        error,
        OptimError::NonFinite {
            field: "history pair",
            ..
        }
    ));
}
