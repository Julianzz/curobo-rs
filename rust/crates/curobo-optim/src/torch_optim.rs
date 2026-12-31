// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `torch.optim` adapter: the public `TorchOpt` equivalent without Python.
//!
//! [`TorchOptConfig`] carries the Python `TorchOptCfg` fields.
//! [`TorchOptimName`] names the `torch.optim` classes the port implements
//! natively: `Adam`, `AdamW`, `SGD`, `RMSprop`, `Adagrad`, `Adamax`,
//! `Adadelta`, and `Rprop`, plus `LBFGS`, which delegates to the crate's
//! [`Lbfgs`] driver over the configured `history_size`. The remaining
//! `torch.optim` classes are listed with a reason in
//! [`BLOCKED_TORCH_OPTIMIZERS`]; requesting one returns
//! [`OptimError::UnsupportedAlgorithm`] whose message lists the supported set.
//!
//! The update rules follow the `torch.optim` formulas, including the bias
//! corrections, `amsgrad`, Nesterov momentum, centred RMSprop, the decoupled
//! weight decay of `AdamW`, and Rprop's sign-flip step reset. Documented
//! differences:
//!
//! - The Python adapter never reads the tiled action bounds and neither does
//!   this adapter; the bounds are exposed for parity but not enforced.
//! - The returned iterate is the best one seen, including the seed evaluation;
//!   Python's `best_q` starts at zeros with `best_cost = 5e6`, so it returns the
//!   best step only.
//! - `LBFGS` uses the crate's probe-fan line search; `line_search` and
//!   `max_eval` are accepted for config parity and do not change that.

use crate::adapter::{
    AdapterLayout, AdapterOutcome, BoxBounds, SolverType, check_seed, infinity_norm,
};
use crate::error::OptimError;
use crate::lbfgs::{Lbfgs, LbfgsConfig};
use crate::line_search::{LineSearchConfig, LineSearchStrategy, Objective};

/// `torch.optim` classes the port implements natively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TorchOptimName {
    /// Adaptive moment estimation.
    Adam,
    /// Adam with decoupled weight decay.
    AdamW,
    /// Stochastic gradient descent with optional momentum.
    Sgd,
    /// Root mean square propagation.
    Rmsprop,
    /// Adaptive gradient.
    Adagrad,
    /// Adam with an infinity norm.
    Adamax,
    /// Adaptive delta.
    Adadelta,
    /// Resilient propagation.
    Rprop,
    /// Limited-memory BFGS over the crate driver.
    Lbfgs,
}

/// `torch.optim` classes the port does not implement, each with its reason.
pub const BLOCKED_TORCH_OPTIMIZERS: &[(&str, &str)] = &[
    (
        "NAdam",
        "the Nesterov-augmented moment schedule is not ported; Adam covers the same family",
    ),
    ("RAdam", "the rectified adaptive moment term is not ported"),
    (
        "ASGD",
        "the averaged stochastic gradient schedule is not ported",
    ),
    (
        "Adafactor",
        "the factored second-moment estimate is not ported",
    ),
    (
        "SparseAdam",
        "sparse parameter updates are out of scope; the port holds dense action tensors",
    ),
    (
        "Muon",
        "the orthogonalized-momentum optimizer is not ported",
    ),
];

/// Name the supported `torch.optim` set for error messages.
pub const SUPPORTED_TORCH_OPTIMIZERS: &str =
    "Adam, AdamW, SGD, RMSprop, Adagrad, Adamax, Adadelta, Rprop, LBFGS";

impl TorchOptimName {
    /// Every supported optimizer, in the order of [`SUPPORTED_TORCH_OPTIMIZERS`].
    pub const ALL: [Self; 9] = [
        Self::Adam,
        Self::AdamW,
        Self::Sgd,
        Self::Rmsprop,
        Self::Adagrad,
        Self::Adamax,
        Self::Adadelta,
        Self::Rprop,
        Self::Lbfgs,
    ];

    /// The `torch.optim` class name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Adam => "Adam",
            Self::AdamW => "AdamW",
            Self::Sgd => "SGD",
            Self::Rmsprop => "RMSprop",
            Self::Adagrad => "Adagrad",
            Self::Adamax => "Adamax",
            Self::Adadelta => "Adadelta",
            Self::Rprop => "Rprop",
            Self::Lbfgs => "LBFGS",
        }
    }

    /// Parses a `torch_optim_name` value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::UnsupportedAlgorithm`] naming the requested class
    /// and listing [`SUPPORTED_TORCH_OPTIMIZERS`] for an unknown or blocked
    /// one.
    pub fn from_name(name: &str) -> Result<Self, OptimError> {
        Self::ALL
            .iter()
            .copied()
            .find(|optimizer| optimizer.name() == name)
            .ok_or_else(|| OptimError::UnsupportedAlgorithm {
                name: name.to_string(),
                supported: SUPPORTED_TORCH_OPTIMIZERS,
            })
    }
}

/// The Python `torch_optim_kwargs` dictionary, typed.
///
/// Each field is the `torch.optim` constructor argument of the same name
/// (the `betas`, `etas`, and `step_sizes` tuples are fixed two-element
/// arrays). Defaults are `torch.optim.Adam`'s, so the default configuration is
/// runnable for every algorithm the port supports; Python requires an explicit
/// `lr` for `SGD`, which the port fills with `1e-3`.
#[derive(Debug, Clone, PartialEq)]
pub struct TorchOptimKwargs {
    /// Learning rate.
    pub lr: f32,
    /// Adam-family `betas = (beta1, beta2)`.
    pub betas: [f32; 2],
    /// Adam-family denominator epsilon.
    pub eps: f32,
    /// L2 penalty, or the decoupled penalty of `AdamW`.
    pub weight_decay: f32,
    /// SGD momentum factor.
    pub momentum: f32,
    /// SGD momentum dampening.
    pub dampening: f32,
    /// SGD Nesterov momentum.
    pub nesterov: bool,
    /// Adam-family maximum-second-moment tracking.
    pub amsgrad: bool,
    /// RMSprop smoothing constant.
    pub alpha: f32,
    /// RMSprop centred second moment.
    pub centered: bool,
    /// Adadelta and Adadelta-style decay rate.
    pub rho: f32,
    /// Adagrad learning-rate decay.
    pub lr_decay: f32,
    /// Adagrad initial accumulator value.
    pub initial_accumulator_value: f32,
    /// Rprop `etas = (eta_minus, eta_plus)`.
    pub etas: [f32; 2],
    /// Rprop `step_sizes = (min, max)`.
    pub step_sizes: [f32; 2],
    /// LBFGS history size; clamped to the crate's 128-pair capacity.
    pub history_size: usize,
    /// LBFGS evaluation budget; accepted for parity, not used.
    pub max_eval: Option<usize>,
    /// LBFGS line-search toggle; the port always line-searches.
    pub line_search: bool,
}

impl Default for TorchOptimKwargs {
    fn default() -> Self {
        Self {
            lr: 1.0e-3,
            betas: [0.9, 0.999],
            eps: 1.0e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            dampening: 0.0,
            nesterov: false,
            amsgrad: false,
            alpha: 0.99,
            centered: false,
            rho: 0.9,
            lr_decay: 0.0,
            initial_accumulator_value: 0.0,
            etas: [0.5, 1.2],
            step_sizes: [1.0e-6, 50.0],
            history_size: 100,
            max_eval: None,
            line_search: false,
        }
    }
}

/// Flat configuration for [`TorchOpt`], mirroring the Python `TorchOptCfg`
/// fields of the same names.
#[derive(Debug, Clone, PartialEq)]
pub struct TorchOptConfig {
    /// Number of optimizer steps per [`TorchOpt::optimize`] call.
    pub num_iters: usize,
    /// Registry value; always [`SolverType::Torch`] for this adapter.
    pub solver_type: SolverType,
    /// Name the optimizer is registered under, `"torch"` in Python.
    pub solver_name: String,
    /// Python toggles its debug recorder with this; the port has no recorder.
    pub store_debug: bool,
    /// Number of optimization problems, evaluated one after another.
    pub num_problems: usize,
    /// Particles per problem; forwarded to the rollout batch in Python.
    pub num_particles: usize,
    /// Python synchronizes CUDA timing with this; the port has no CUDA timing.
    pub sync_cuda_time: bool,
    /// Python selects COO sparse cost assembly with this; not used here.
    pub use_coo_sparse: bool,
    /// Scale applied to the tiled action bounds, exposed but not enforced.
    pub step_scale: f32,
    /// Inner iterations per outer iteration, used by [`TorchOpt::outer_iters`].
    pub inner_iters: usize,
    /// The Python `_num_rollout_instances`; one objective is attached here.
    pub num_rollout_instances: usize,
    /// `torch_optim_name`: the `torch.optim` class to emulate.
    pub torch_optim_name: TorchOptimName,
    /// `torch_optim_kwargs`: constructor arguments.
    pub torch_optim_kwargs: TorchOptimKwargs,
}

impl Default for TorchOptConfig {
    fn default() -> Self {
        Self {
            num_iters: 100,
            solver_type: SolverType::Torch,
            solver_name: String::from("torch"),
            store_debug: false,
            num_problems: 1,
            num_particles: 1,
            sync_cuda_time: true,
            use_coo_sparse: true,
            step_scale: 1.0,
            inner_iters: 1,
            num_rollout_instances: 1,
            torch_optim_name: TorchOptimName::Adam,
            torch_optim_kwargs: TorchOptimKwargs::default(),
        }
    }
}

impl TorchOptConfig {
    /// Outer iterations, `ceil(num_iters / inner_iters)`, like the Python
    /// `outer_iters` property.
    ///
    /// # Panics
    ///
    /// Panics when `inner_iters` is zero; [`TorchOpt::new`] rejects that first.
    pub fn outer_iters(&self) -> usize {
        self.num_iters.div_ceil(self.inner_iters)
    }
}

#[derive(Debug, Clone)]
enum OptimizerState {
    Sgd {
        momentum: Vec<f32>,
    },
    Adam {
        first: Vec<f32>,
        second: Vec<f32>,
        max_second: Vec<f32>,
        step: u32,
        decoupled: bool,
    },
    Rmsprop {
        square: Vec<f32>,
        gradient_average: Vec<f32>,
        momentum: Vec<f32>,
    },
    Adagrad {
        sum: Vec<f32>,
        step: u32,
    },
    Adamax {
        first: Vec<f32>,
        infinity: Vec<f32>,
        step: u32,
    },
    Adadelta {
        square: Vec<f32>,
        delta: Vec<f32>,
    },
    Rprop {
        previous: Vec<f32>,
        step_sizes: Vec<f32>,
    },
    Lbfgs,
}

impl OptimizerState {
    fn new(name: TorchOptimName, dim: usize, kwargs: &TorchOptimKwargs) -> Self {
        match name {
            TorchOptimName::Sgd => Self::Sgd {
                momentum: vec![0.0; dim],
            },
            TorchOptimName::Adam => Self::Adam {
                first: vec![0.0; dim],
                second: vec![0.0; dim],
                max_second: vec![0.0; dim],
                step: 0,
                decoupled: false,
            },
            TorchOptimName::AdamW => Self::Adam {
                first: vec![0.0; dim],
                second: vec![0.0; dim],
                max_second: vec![0.0; dim],
                step: 0,
                decoupled: true,
            },
            TorchOptimName::Rmsprop => Self::Rmsprop {
                square: vec![0.0; dim],
                gradient_average: vec![0.0; dim],
                momentum: vec![0.0; dim],
            },
            TorchOptimName::Adagrad => Self::Adagrad {
                sum: vec![kwargs.initial_accumulator_value; dim],
                step: 0,
            },
            TorchOptimName::Adamax => Self::Adamax {
                first: vec![0.0; dim],
                infinity: vec![0.0; dim],
                step: 0,
            },
            TorchOptimName::Adadelta => Self::Adadelta {
                square: vec![0.0; dim],
                delta: vec![0.0; dim],
            },
            TorchOptimName::Rprop => Self::Rprop {
                previous: vec![0.0; dim],
                step_sizes: vec![1.0; dim],
            },
            TorchOptimName::Lbfgs => Self::Lbfgs,
        }
    }
}

/// `torch.optim`-equivalent optimizer over an action tensor.
#[derive(Debug, Clone)]
pub struct TorchOpt {
    config: TorchOptConfig,
    layout: AdapterLayout,
    bounds: BoxBounds,
    states: Vec<OptimizerState>,
    best_action: Vec<f32>,
    best_cost: Vec<f32>,
    best_gradient_norm: Vec<f32>,
}

impl TorchOpt {
    /// Builds the adapter for one action layout and its per-action-dimension
    /// limits.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] for a non-positive budget, problem count,
    /// particle count, rollout count, or learning rate, and whatever the
    /// internal `BoxBounds` reports for invalid limits.
    pub fn new(
        config: TorchOptConfig,
        layout: AdapterLayout,
        action_bound_lows: Vec<f32>,
        action_bound_highs: Vec<f32>,
    ) -> Result<Self, OptimError> {
        layout.validate()?;
        for (field, value) in [
            ("num_problems", config.num_problems),
            ("num_particles", config.num_particles),
            ("num_iters", config.num_iters),
            ("inner_iters", config.inner_iters),
            ("num_rollout_instances", config.num_rollout_instances),
        ] {
            if value == 0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "positive",
                    value: 0.0,
                });
            }
        }
        if !config.torch_optim_kwargs.lr.is_finite() || config.torch_optim_kwargs.lr < 0.0 {
            return Err(OptimError::Config {
                field: "torch_optim_kwargs lr",
                requirement: "non-negative and finite",
                value: config.torch_optim_kwargs.lr,
            });
        }
        let bounds = BoxBounds::new(
            action_bound_lows,
            action_bound_highs,
            layout,
            config.step_scale,
        )?;
        let dim = layout.opt_dim();
        let states = (0..config.num_problems)
            .map(|_| OptimizerState::new(config.torch_optim_name, dim, &config.torch_optim_kwargs))
            .collect();
        let best_action = vec![0.0f32; config.num_problems * dim];
        let best_cost = vec![5_000_000.0f32; config.num_problems];
        let best_gradient_norm = vec![f32::INFINITY; config.num_problems];
        Ok(Self {
            config,
            layout,
            bounds,
            states,
            best_action,
            best_cost,
            best_gradient_norm,
        })
    }

    /// The validated configuration.
    pub fn config(&self) -> &TorchOptConfig {
        &self.config
    }

    /// The action layout the adapter was built for.
    pub fn layout(&self) -> AdapterLayout {
        self.layout
    }

    /// Tiled lower limits, `opt_dim` long.
    pub fn bounds_lows(&self) -> &[f32] {
        self.bounds.lows()
    }

    /// Tiled upper limits, `opt_dim` long.
    pub fn bounds_highs(&self) -> &[f32] {
        self.bounds.highs()
    }

    /// `solver_names` of the Python adapter: the configured solver name.
    pub fn solver_names(&self) -> [&str; 1] {
        [self.config.solver_name.as_str()]
    }

    /// Outer iterations of the configured budget.
    pub fn outer_iters(&self) -> usize {
        self.config.outer_iters()
    }

    /// Best cost accepted so far, per problem.
    pub fn best_cost(&self) -> &[f32] {
        &self.best_cost
    }

    /// Clears the optimizer state and the best-iterate tracking, like the
    /// Python `reinitialize`.
    pub fn reinitialize(&mut self) {
        let dim = self.layout.opt_dim();
        self.states = (0..self.config.num_problems)
            .map(|_| {
                OptimizerState::new(
                    self.config.torch_optim_name,
                    dim,
                    &self.config.torch_optim_kwargs,
                )
            })
            .collect();
        self.best_action = vec![0.0f32; self.config.num_problems * dim];
        self.best_cost = vec![5_000_000.0f32; self.config.num_problems];
        self.best_gradient_norm = vec![f32::INFINITY; self.config.num_problems];
    }

    /// Runs `num_iters` optimizer steps from `seed` per problem and returns the
    /// best iterate seen.
    ///
    /// The optimizer state persists across calls, matching the Python adapter;
    /// call [`TorchOpt::reinitialize`] to clear it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a seed of the wrong length and the
    /// objective's typed numerical failures.
    pub fn optimize(
        &mut self,
        objective: &mut dyn Objective,
        seed: &[f32],
    ) -> Result<AdapterOutcome, OptimError> {
        check_seed(seed, self.config.num_problems, self.layout)?;
        let dim = self.layout.opt_dim();
        let name = self.config.torch_optim_name;
        let num_iters = self.config.num_iters;
        let mut iterations = 0usize;
        let mut converged = true;
        for problem in 0..self.config.num_problems {
            let offset = problem * dim;
            let mut position = seed[offset..offset + dim].to_vec();
            let (mut cost, mut gradient) = evaluate(objective, &position)?;
            let mut best_position = position.clone();
            let mut best_cost = cost;
            let mut best_gradient = infinity_norm(&gradient);
            if name == TorchOptimName::Lbfgs {
                let mut solver = Lbfgs::new(lbfgs_config(&self.config, dim), dim)?;
                let mut line_search = LineSearchStrategy::new(LineSearchConfig {
                    backtrack_rounds: 4,
                    ..LineSearchConfig::default()
                })?;
                let result = solver.minimize(objective, &mut position, &mut line_search)?;
                let (final_cost, final_gradient) = evaluate(objective, &position)?;
                if final_cost < best_cost {
                    best_position = position;
                    best_cost = final_cost;
                    best_gradient = infinity_norm(&final_gradient);
                }
                iterations = iterations.max(result.iterations);
            } else {
                let kwargs = &self.config.torch_optim_kwargs;
                let state = &mut self.states[problem];
                for _ in 0..num_iters {
                    step(state, name, kwargs, &mut position, &gradient)?;
                    let (next_cost, next_gradient) = evaluate(objective, &position)?;
                    cost = next_cost;
                    gradient = next_gradient;
                    if cost < best_cost {
                        best_position.clone_from(&position);
                        best_cost = cost;
                        best_gradient = infinity_norm(&gradient);
                    }
                }
                iterations = iterations.max(num_iters);
            }
            self.best_action[offset..offset + dim].copy_from_slice(&best_position);
            self.best_cost[problem] = best_cost;
            self.best_gradient_norm[problem] = best_gradient;
            converged &= best_gradient <= 1.0e-5;
        }
        Ok(AdapterOutcome {
            position: self.best_action.clone(),
            cost: self.best_cost.clone(),
            iterations,
            converged,
        })
    }
}

fn lbfgs_config(config: &TorchOptConfig, dim: usize) -> LbfgsConfig {
    let _ = dim;
    LbfgsConfig {
        history: config.torch_optim_kwargs.history_size.clamp(1, 128),
        max_iters: config.num_iters,
        ..LbfgsConfig::default()
    }
}

fn evaluate(
    objective: &mut dyn Objective,
    position: &[f32],
) -> Result<(f32, Vec<f32>), OptimError> {
    let mut gradient = vec![0.0f32; position.len()];
    let cost = objective.value_and_gradient(position, &mut gradient)?;
    if !cost.is_finite() {
        return Err(OptimError::NonFinite {
            field: "cost",
            value: cost,
        });
    }
    if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
        return Err(OptimError::NonFinite {
            field: "gradient",
            value,
        });
    }
    Ok((cost, gradient))
}

fn step(
    state: &mut OptimizerState,
    name: TorchOptimName,
    kwargs: &TorchOptimKwargs,
    position: &mut [f32],
    gradient: &[f32],
) -> Result<(), OptimError> {
    match (state, name) {
        (OptimizerState::Sgd { momentum }, TorchOptimName::Sgd) => {
            sgd_step(position, gradient, momentum, kwargs);
        }
        (
            OptimizerState::Adam {
                first,
                second,
                max_second,
                step,
                decoupled,
            },
            TorchOptimName::Adam | TorchOptimName::AdamW,
        ) => {
            adam_step(
                &mut AdamMoments {
                    first,
                    second,
                    max_second,
                },
                position,
                gradient,
                step,
                kwargs,
                *decoupled,
            );
        }
        (
            OptimizerState::Rmsprop {
                square,
                gradient_average,
                momentum,
            },
            TorchOptimName::Rmsprop,
        ) => {
            rmsprop_step(
                position,
                gradient,
                square,
                gradient_average,
                momentum,
                kwargs,
            );
        }
        (OptimizerState::Adagrad { sum, step }, TorchOptimName::Adagrad) => {
            adagrad_step(position, gradient, sum, step, kwargs);
        }
        (
            OptimizerState::Adamax {
                first,
                infinity,
                step,
            },
            TorchOptimName::Adamax,
        ) => {
            adamax_step(position, gradient, first, infinity, step, kwargs);
        }
        (OptimizerState::Adadelta { square, delta }, TorchOptimName::Adadelta) => {
            adadelta_step(position, gradient, square, delta, kwargs);
        }
        (
            OptimizerState::Rprop {
                previous,
                step_sizes,
            },
            TorchOptimName::Rprop,
        ) => {
            rprop_step(position, gradient, previous, step_sizes, kwargs);
        }
        _ => {
            return Err(OptimError::UnsupportedAlgorithm {
                name: name.name().to_string(),
                supported: SUPPORTED_TORCH_OPTIMIZERS,
            });
        }
    }
    Ok(())
}

fn sgd_step(
    position: &mut [f32],
    gradient: &[f32],
    momentum: &mut [f32],
    kwargs: &TorchOptimKwargs,
) {
    for index in 0..position.len() {
        let mut value = gradient[index];
        if kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        let update = if kwargs.momentum != 0.0 {
            momentum[index] = kwargs.momentum * momentum[index] + (1.0 - kwargs.dampening) * value;
            if kwargs.nesterov {
                value + kwargs.momentum * momentum[index]
            } else {
                momentum[index]
            }
        } else {
            value
        };
        position[index] -= kwargs.lr * update;
    }
}

/// Mutable moment buffers advanced together by [`adam_step`].
struct AdamMoments<'a> {
    first: &'a mut [f32],
    second: &'a mut [f32],
    max_second: &'a mut [f32],
}

fn adam_step(
    moments: &mut AdamMoments<'_>,
    position: &mut [f32],
    gradient: &[f32],
    step: &mut u32,
    kwargs: &TorchOptimKwargs,
    decoupled: bool,
) {
    *step = step.saturating_add(1);
    let step_scale = *step as f32;
    let [beta1, beta2] = kwargs.betas;
    let bias1 = 1.0 - beta1.powf(step_scale);
    let bias2 = 1.0 - beta2.powf(step_scale);
    let denominator_bias = bias2.sqrt();
    for index in 0..position.len() {
        if decoupled && kwargs.weight_decay != 0.0 {
            position[index] *= 1.0 - kwargs.lr * kwargs.weight_decay;
        }
        let mut value = gradient[index];
        if !decoupled && kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        moments.first[index] = beta1 * moments.first[index] + (1.0 - beta1) * value;
        moments.second[index] = beta2 * moments.second[index] + (1.0 - beta2) * value * value;
        let moment = if kwargs.amsgrad {
            moments.max_second[index] = moments.max_second[index].max(moments.second[index]);
            moments.max_second[index]
        } else {
            moments.second[index]
        };
        let denominator = moment.sqrt() / denominator_bias + kwargs.eps;
        position[index] -= kwargs.lr / bias1 * moments.first[index] / denominator;
    }
}

fn rmsprop_step(
    position: &mut [f32],
    gradient: &[f32],
    square: &mut [f32],
    gradient_average: &mut [f32],
    momentum: &mut [f32],
    kwargs: &TorchOptimKwargs,
) {
    for index in 0..position.len() {
        let mut value = gradient[index];
        if kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        square[index] = kwargs.alpha * square[index] + (1.0 - kwargs.alpha) * value * value;
        let average = if kwargs.centered {
            gradient_average[index] =
                kwargs.alpha * gradient_average[index] + (1.0 - kwargs.alpha) * value;
            square[index] - gradient_average[index] * gradient_average[index]
        } else {
            square[index]
        };
        let denominator = average.sqrt() + kwargs.eps;
        if kwargs.momentum > 0.0 {
            momentum[index] = kwargs.momentum * momentum[index] + value / denominator;
            position[index] -= kwargs.lr * momentum[index];
        } else {
            position[index] -= kwargs.lr * value / denominator;
        }
    }
}

fn adagrad_step(
    position: &mut [f32],
    gradient: &[f32],
    sum: &mut [f32],
    step: &mut u32,
    kwargs: &TorchOptimKwargs,
) {
    *step = step.saturating_add(1);
    let step_scale = *step as f32;
    let learning_rate = kwargs.lr / (1.0 + (step_scale - 1.0) * kwargs.lr_decay);
    for index in 0..position.len() {
        let mut value = gradient[index];
        if kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        sum[index] += value * value;
        position[index] -= learning_rate * value / (sum[index].sqrt() + kwargs.eps);
    }
}

fn adamax_step(
    position: &mut [f32],
    gradient: &[f32],
    first: &mut [f32],
    infinity: &mut [f32],
    step: &mut u32,
    kwargs: &TorchOptimKwargs,
) {
    *step = step.saturating_add(1);
    let step_scale = *step as f32;
    let [beta1, beta2] = kwargs.betas;
    let bias1 = 1.0 - beta1.powf(step_scale);
    for index in 0..position.len() {
        let mut value = gradient[index];
        if kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        first[index] = beta1 * first[index] + (1.0 - beta1) * value;
        infinity[index] = (beta2 * infinity[index]).max(value.abs() + kwargs.eps);
        position[index] -= kwargs.lr / bias1 * first[index] / infinity[index];
    }
}

fn adadelta_step(
    position: &mut [f32],
    gradient: &[f32],
    square: &mut [f32],
    delta: &mut [f32],
    kwargs: &TorchOptimKwargs,
) {
    for index in 0..position.len() {
        let mut value = gradient[index];
        if kwargs.weight_decay != 0.0 {
            value += kwargs.weight_decay * position[index];
        }
        square[index] = kwargs.rho * square[index] + (1.0 - kwargs.rho) * value * value;
        let update =
            ((delta[index] + kwargs.eps).sqrt() / (square[index] + kwargs.eps).sqrt()) * value;
        delta[index] = kwargs.rho * delta[index] + (1.0 - kwargs.rho) * update * update;
        position[index] -= kwargs.lr * update;
    }
}

fn rprop_step(
    position: &mut [f32],
    gradient: &[f32],
    previous: &mut [f32],
    step_sizes: &mut [f32],
    kwargs: &TorchOptimKwargs,
) {
    let [eta_minus, eta_plus] = kwargs.etas;
    let [minimum, maximum] = kwargs.step_sizes;
    for index in 0..position.len() {
        let value = gradient[index];
        let product = value * previous[index];
        let mut size = step_sizes[index];
        if product > 0.0 {
            size = (size * eta_plus).min(maximum);
        } else if product < 0.0 {
            size = (size * eta_minus).max(minimum);
            previous[index] = 0.0;
        }
        let sign = if product < 0.0 {
            0.0
        } else {
            previous[index] = value;
            if value > 0.0 {
                1.0
            } else if value < 0.0 {
                -1.0
            } else {
                0.0
            }
        };
        step_sizes[index] = size;
        position[index] -= sign * size;
    }
}
