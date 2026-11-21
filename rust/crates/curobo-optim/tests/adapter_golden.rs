// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks for the public `TorchOpt` and `ScipyOpt` adapters: every
//! supported adapter minimizes the same diagonal quadratic, the configurations
//! carry the Python field defaults, and the failure paths are typed.

use curobo_optim::{
    AdapterLayout, BLOCKED_SCIPY_METHODS, BLOCKED_TORCH_OPTIMIZERS, ConstraintSet, Objective,
    OptimError, SUPPORTED_SCIPY_METHODS, SUPPORTED_TORCH_OPTIMIZERS, ScipyMinimizeKwargs,
    ScipyMinimizeMethod, ScipyOpt, ScipyOptConfig, SolverType, TorchOpt, TorchOptConfig,
    TorchOptimKwargs, TorchOptimName,
};

const ACTION_HORIZON: usize = 2;
const ACTION_DIM: usize = 3;

struct GoldenQuadratic {
    diagonal: Vec<f32>,
    target: Vec<f32>,
}

impl GoldenQuadratic {
    fn new(dim: usize) -> Self {
        Self {
            diagonal: (0..dim).map(|index| 1.0f32 + 0.25 * index as f32).collect(),
            target: (0..dim).map(|index| 0.5f32 - 0.1 * index as f32).collect(),
        }
    }
}

impl Objective for GoldenQuadratic {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let mut cost = 0.0f32;
        for index in 0..position.len() {
            let error = position[index] - self.target[index];
            cost += 0.5 * self.diagonal[index] * error * error;
            gradient[index] = self.diagonal[index] * error;
        }
        Ok(cost)
    }
}

struct UpperBound {
    index: usize,
    limit: f32,
}

impl ConstraintSet for UpperBound {
    fn count(&self) -> usize {
        1
    }

    fn values(&mut self, position: &[f32], values: &mut [f32]) -> Result<(), OptimError> {
        values[0] = self.limit - position[self.index];
        Ok(())
    }

    fn jacobian(&mut self, _position: &[f32], jacobian: &mut [f32]) -> Result<(), OptimError> {
        for value in jacobian.iter_mut() {
            *value = 0.0;
        }
        jacobian[self.index] = -1.0;
        Ok(())
    }
}

fn layout() -> AdapterLayout {
    AdapterLayout::new(ACTION_HORIZON, ACTION_DIM)
}

fn action_bounds() -> (Vec<f32>, Vec<f32>) {
    (vec![-10.0f32; ACTION_DIM], vec![10.0f32; ACTION_DIM])
}

fn max_error(position: &[f32], target: &[f32]) -> f32 {
    position
        .iter()
        .zip(target.iter())
        .map(|(value, reference)| (value - reference).abs())
        .fold(0.0f32, f32::max)
}

fn torch_adapter(name: TorchOptimName, kwargs: TorchOptimKwargs, num_iters: usize) -> TorchOpt {
    let config = TorchOptConfig {
        num_iters,
        torch_optim_name: name,
        torch_optim_kwargs: kwargs,
        ..TorchOptConfig::default()
    };
    let (lows, highs) = action_bounds();
    TorchOpt::new(config, layout(), lows, highs).expect("torch adapter builds")
}

fn scipy_adapter(
    method: ScipyMinimizeMethod,
    kwargs: ScipyMinimizeKwargs,
    num_iters: usize,
) -> ScipyOpt {
    let config = ScipyOptConfig {
        num_iters,
        scipy_minimize_method: method,
        scipy_minimize_kwargs: kwargs,
        ..ScipyOptConfig::default()
    };
    let (lows, highs) = action_bounds();
    ScipyOpt::new(config, layout(), lows, highs).expect("scipy adapter builds")
}

#[test]
fn adapter_golden_torch_adapters_converge() {
    let cases: Vec<(TorchOptimName, TorchOptimKwargs, usize, f32)> = vec![
        (
            TorchOptimName::Adam,
            TorchOptimKwargs {
                lr: 0.1,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::AdamW,
            TorchOptimKwargs {
                lr: 0.1,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::Sgd,
            TorchOptimKwargs {
                lr: 0.5,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::Rmsprop,
            TorchOptimKwargs {
                lr: 0.01,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::Adagrad,
            TorchOptimKwargs {
                lr: 1.0,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::Adamax,
            TorchOptimKwargs {
                lr: 0.2,
                ..TorchOptimKwargs::default()
            },
            400,
            1.0e-3,
        ),
        (
            TorchOptimName::Adadelta,
            TorchOptimKwargs {
                lr: 1.0,
                ..TorchOptimKwargs::default()
            },
            3000,
            1.0e-3,
        ),
        (
            TorchOptimName::Rprop,
            TorchOptimKwargs::default(),
            400,
            1.0e-4,
        ),
        (
            TorchOptimName::Lbfgs,
            TorchOptimKwargs::default(),
            80,
            1.0e-4,
        ),
    ];
    let mut failures: Vec<String> = Vec::new();
    for (name, kwargs, num_iters, tolerance) in cases {
        let objective = GoldenQuadratic::new(layout().opt_dim());
        let target = objective.target.clone();
        let mut objective = objective;
        let mut adapter = torch_adapter(name, kwargs, num_iters);
        let seed = vec![0.0f32; layout().opt_dim()];
        match adapter.optimize(&mut objective, &seed) {
            Ok(outcome) => {
                let error = max_error(outcome.problem(0), &target);
                println!("torch {} final iterate error {error}", name.name());
                if error > tolerance {
                    failures.push(format!("{}: error {error} > {tolerance}", name.name()));
                }
                if outcome.cost[0] > 1.0e-2 {
                    failures.push(format!(
                        "{}: cost {} above 1e-2",
                        name.name(),
                        outcome.cost[0]
                    ));
                }
            }
            Err(error) => failures.push(format!("{}: {error}", name.name())),
        }
    }
    assert!(failures.is_empty(), "torch adapter failures: {failures:?}");
}

#[test]
fn adapter_golden_scipy_adapters_converge() {
    let cases: Vec<(ScipyMinimizeMethod, usize, f32)> = vec![
        (ScipyMinimizeMethod::NelderMead, 800, 1.0e-3),
        (ScipyMinimizeMethod::Powell, 200, 1.0e-3),
        (ScipyMinimizeMethod::Cg, 200, 1.0e-4),
        (ScipyMinimizeMethod::Bfgs, 100, 1.0e-4),
        (ScipyMinimizeMethod::NewtonCg, 60, 1.0e-4),
        (ScipyMinimizeMethod::LbfgsB, 100, 1.0e-4),
        (ScipyMinimizeMethod::Cobyla, 800, 5.0e-3),
        (ScipyMinimizeMethod::Slsqp, 100, 5.0e-4),
        (ScipyMinimizeMethod::Dogleg, 40, 1.0e-6),
        (ScipyMinimizeMethod::TrustNcg, 40, 1.0e-6),
        (ScipyMinimizeMethod::TrustExact, 40, 1.0e-6),
        (ScipyMinimizeMethod::TrustKrylov, 40, 1.0e-5),
    ];
    let mut failures: Vec<String> = Vec::new();
    for (method, num_iters, tolerance) in cases {
        let mut objective = GoldenQuadratic::new(layout().opt_dim());
        let target = objective.target.clone();
        let mut adapter = scipy_adapter(method, ScipyMinimizeKwargs::default(), num_iters);
        let seed = vec![0.0f32; layout().opt_dim()];
        match adapter.optimize(&mut objective, &seed) {
            Ok(outcome) => {
                let error = max_error(outcome.problem(0), &target);
                println!("scipy {} final iterate error {error}", method.name());
                if error > tolerance {
                    failures.push(format!("{}: error {error} > {tolerance}", method.name()));
                }
                if outcome.cost[0] > 1.0e-2 {
                    failures.push(format!(
                        "{}: cost {} above 1e-2",
                        method.name(),
                        outcome.cost[0]
                    ));
                }
            }
            Err(error) => failures.push(format!("{}: {error}", method.name())),
        }
    }
    assert!(failures.is_empty(), "scipy adapter failures: {failures:?}");
}

#[test]
fn adapter_golden_config_fields_match_python() {
    let torch = TorchOptConfig::default();
    assert_eq!(torch.num_iters, 100);
    assert_eq!(torch.solver_type, SolverType::Torch);
    assert_eq!(torch.solver_type.as_str(), "torch");
    assert_eq!(torch.solver_name, "torch");
    assert!(!torch.store_debug);
    assert_eq!(torch.num_problems, 1);
    assert_eq!(torch.num_particles, 1);
    assert!(torch.sync_cuda_time);
    assert!(torch.use_coo_sparse);
    assert_eq!(torch.step_scale, 1.0);
    assert_eq!(torch.inner_iters, 1);
    assert_eq!(torch.num_rollout_instances, 1);
    assert_eq!(torch.torch_optim_name, TorchOptimName::Adam);
    let kwargs = TorchOptimKwargs::default();
    assert_eq!(kwargs.lr, 1.0e-3);
    assert_eq!(kwargs.betas, [0.9, 0.999]);
    assert_eq!(kwargs.eps, 1.0e-8);
    assert_eq!(kwargs.weight_decay, 0.0);
    assert_eq!(kwargs.alpha, 0.99);
    assert_eq!(kwargs.rho, 0.9);
    assert_eq!(kwargs.etas, [0.5, 1.2]);
    assert_eq!(kwargs.step_sizes, [1.0e-6, 50.0]);
    assert_eq!(kwargs.history_size, 100);
    assert_eq!(torch.outer_iters(), 100);
    assert_eq!(
        TorchOptConfig {
            inner_iters: 3,
            ..TorchOptConfig::default()
        }
        .outer_iters(),
        34
    );

    let scipy = ScipyOptConfig::default();
    assert_eq!(scipy.num_iters, 100);
    assert_eq!(scipy.solver_type, SolverType::Scipy);
    assert_eq!(scipy.solver_type.as_str(), "scipy");
    assert_eq!(scipy.solver_name, "scipy");
    assert!(!scipy.store_debug);
    assert_eq!(scipy.num_problems, 1);
    assert_eq!(scipy.num_particles, 1);
    assert!(scipy.sync_cuda_time);
    assert!(scipy.use_coo_sparse);
    assert_eq!(scipy.step_scale, 1.0);
    assert_eq!(scipy.inner_iters, 1);
    assert_eq!(scipy.num_rollout_instances, 1);
    assert_eq!(scipy.scipy_minimize_method, ScipyMinimizeMethod::Slsqp);
    assert_eq!(scipy.scipy_minimize_method.name(), "SLSQP");
    assert_eq!(scipy.scipy_minimize_kwargs, ScipyMinimizeKwargs::default());
    assert!(!scipy.use_float64_on_cpu);
    assert_eq!(scipy.outer_iters(), 100);

    assert_eq!(ScipyMinimizeMethod::ALL.len(), 15);
    assert_eq!(
        TorchOptimName::ALL
            .iter()
            .map(|name| name.name())
            .collect::<Vec<&str>>()
            .join(", "),
        SUPPORTED_TORCH_OPTIMIZERS
    );
    for method in ScipyMinimizeMethod::ALL {
        if method.is_supported() {
            assert_eq!(
                ScipyMinimizeMethod::from_name(method.name()).unwrap(),
                method
            );
        } else {
            assert!(method.blocked_reason().is_some());
            assert!(ScipyMinimizeMethod::from_name(method.name()).is_err());
        }
    }
    for (name, reason) in BLOCKED_SCIPY_METHODS {
        assert!(!reason.is_empty());
        assert!(!SUPPORTED_SCIPY_METHODS.contains(name));
    }
    for (name, reason) in BLOCKED_TORCH_OPTIMIZERS {
        assert!(!reason.is_empty());
        assert!(TorchOptimName::from_name(name).is_err());
    }
}

#[test]
fn adapter_golden_unsupported_algorithm_is_typed() {
    let error = TorchOptimName::from_name("NAdam").expect_err("NAdam is blocked");
    match &error {
        OptimError::UnsupportedAlgorithm { name, supported } => {
            assert_eq!(name, "NAdam");
            assert_eq!(*supported, SUPPORTED_TORCH_OPTIMIZERS);
        }
        other => panic!("expected UnsupportedAlgorithm, got {other:?}"),
    }
    let message = error.to_string();
    assert!(message.contains("NAdam"), "{message}");
    assert!(message.contains("Adam"), "{message}");
    assert!(message.contains("SGD"), "{message}");

    let error = ScipyMinimizeMethod::from_name("TNC").expect_err("TNC is blocked");
    match &error {
        OptimError::UnsupportedAlgorithm { name, supported } => {
            assert_eq!(name, "TNC");
            assert_eq!(*supported, SUPPORTED_SCIPY_METHODS);
        }
        other => panic!("expected UnsupportedAlgorithm, got {other:?}"),
    }
    let message = error.to_string();
    assert!(message.contains("TNC"), "{message}");
    assert!(message.contains("SLSQP"), "{message}");
    assert!(message.contains("L-BFGS-B"), "{message}");

    assert!(ScipyMinimizeMethod::from_name("Bogus").is_err());
    assert!(TorchOptimName::from_name("Bogus").is_err());
    assert!(SolverType::from_name("bogus").is_err());

    let config = ScipyOptConfig {
        scipy_minimize_method: ScipyMinimizeMethod::Tnc,
        ..ScipyOptConfig::default()
    };
    let (lows, highs) = action_bounds();
    let mut adapter = ScipyOpt::new(config, layout(), lows, highs).expect("adapter builds");
    let mut objective = GoldenQuadratic::new(layout().opt_dim());
    let seed = vec![0.0f32; layout().opt_dim()];
    let error = adapter
        .optimize(&mut objective, &seed)
        .expect_err("blocked method must be refused");
    assert!(
        matches!(&error, OptimError::UnsupportedAlgorithm { name, .. } if name == "TNC"),
        "{error:?}"
    );
    assert!(error.to_string().contains("BFGS"), "{error}");
}

#[test]
fn adapter_golden_shape_mismatch_is_typed() {
    let mut objective = GoldenQuadratic::new(layout().opt_dim());
    let mut adapter = torch_adapter(TorchOptimName::Adam, TorchOptimKwargs::default(), 10);
    let error = adapter
        .optimize(&mut objective, &[0.0f32; 5])
        .expect_err("seed is too short");
    match error {
        OptimError::Shape {
            what,
            expected,
            found,
        } => {
            assert_eq!(what, "seed");
            assert_eq!(expected, layout().opt_dim());
            assert_eq!(found, 5);
        }
        other => panic!("expected Shape, got {other:?}"),
    }

    let mut adapter = scipy_adapter(
        ScipyMinimizeMethod::Slsqp,
        ScipyMinimizeKwargs::default(),
        10,
    );
    let error = adapter
        .optimize(&mut objective, &[0.0f32; 7])
        .expect_err("seed is too long");
    assert!(matches!(
        error,
        OptimError::Shape {
            what: "seed",
            expected: 6,
            found: 7
        }
    ));

    let (lows, highs) = action_bounds();
    assert!(matches!(
        ScipyOpt::new(
            ScipyOptConfig {
                num_problems: 2,
                ..ScipyOptConfig::default()
            },
            layout(),
            lows,
            highs
        ),
        Err(OptimError::Config {
            field: "num_problems",
            ..
        })
    ));
}

#[test]
fn adapter_golden_config_kwargs_are_honored() {
    let kwargs = ScipyMinimizeKwargs {
        maxiter: Some(3),
        ..ScipyMinimizeKwargs::default()
    };
    let mut adapter = scipy_adapter(ScipyMinimizeMethod::NelderMead, kwargs, 400);
    let mut objective = GoldenQuadratic::new(layout().opt_dim());
    let seed = vec![0.0f32; layout().opt_dim()];
    let outcome = adapter
        .optimize(&mut objective, &seed)
        .expect("iteration-capped solve");
    assert_eq!(outcome.iterations, 3);
    assert!(
        outcome.cost[0] > 1.0e-3,
        "three simplex iterations cannot reach the minimum, cost {}",
        outcome.cost[0]
    );
}

#[test]
fn adapter_golden_torch_batch_and_reinitialize() {
    let config = TorchOptConfig {
        num_problems: 2,
        num_iters: 400,
        torch_optim_name: TorchOptimName::Sgd,
        torch_optim_kwargs: TorchOptimKwargs {
            lr: 0.5,
            ..TorchOptimKwargs::default()
        },
        ..TorchOptConfig::default()
    };
    let (lows, highs) = action_bounds();
    let mut adapter = TorchOpt::new(config, layout(), lows, highs).expect("adapter builds");
    let objective = GoldenQuadratic::new(layout().opt_dim());
    let target = objective.target.clone();
    let mut objective = objective;
    let seed = vec![0.0f32; 2 * layout().opt_dim()];
    let outcome = adapter
        .optimize(&mut objective, &seed)
        .expect("batch solve");
    assert_eq!(outcome.num_problems(), 2);
    for problem in 0..2 {
        let error = max_error(outcome.problem(problem), &target);
        assert!(error <= 5.0e-2, "problem {problem} error {error}");
    }
    adapter.reinitialize();
    assert!(adapter.best_cost().iter().all(|cost| *cost == 5_000_000.0));
}

#[test]
fn adapter_golden_slsqp_inequality_constraint() {
    let mut objective = GoldenQuadratic::new(layout().opt_dim());
    let target = objective.target.clone();
    let mut adapter = scipy_adapter(
        ScipyMinimizeMethod::Slsqp,
        ScipyMinimizeKwargs::default(),
        200,
    );
    let seed = vec![0.0f32; layout().opt_dim()];
    let mut constraint = UpperBound {
        index: 0,
        limit: target[0] - 0.2,
    };
    let outcome = adapter
        .optimize_with_constraints(&mut objective, &seed, Some(&mut constraint))
        .expect("constrained solve");
    let position = outcome.problem(0);
    assert!(
        (position[0] - constraint.limit).abs() <= 5.0e-3,
        "x0 {} is not at the bound {}",
        position[0],
        constraint.limit
    );
    for index in 1..position.len() {
        assert!(
            (position[index] - target[index]).abs() <= 5.0e-2,
            "x{index} {} left the unconstrained optimum {}",
            position[index],
            target[index]
        );
    }
}
