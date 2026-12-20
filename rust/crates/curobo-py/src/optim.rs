// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the optimizers over `curobo-optim`.
//!
//! `ParticleOptimizer` wraps [`curobo_optim::Mppi`] and
//! [`curobo_optim::EvolutionStrategies`], `LbfgsOptimizer` wraps
//! [`curobo_optim::Lbfgs`] with its production [`curobo_optim::LineSearchStrategy`],
//! and `MultiStageOptimizerHandle` wraps [`curobo_optim::MultiStageOptimizer`].
//!
//! Rollouts are either the native [`curobo_optim::RosenbrockRollout`] (template
//! rollouts) or a Python object implementing the numpy Rollout protocol. The
//! Python facade in `curobo_py.optim` validates the protocol and rejects custom
//! Python Rollout objects before they reach this module; here the bridge calls
//! the normalized `_native_*` methods on every population evaluation and maps
//! Python errors back to the caller through a shared error slot.

use std::sync::{Arc, Mutex};

use curobo_optim::{
    ActionLayout, CovType, EvolutionStrategies as CoreEvolutionStrategies,
    EvolutionStrategiesConfig, Lbfgs, LbfgsConfig, LbfgsStep, LineSearchConfig, LineSearchStrategy,
    LineSearchType, Mppi, MppiConfig, MultiStageOptimizer as CoreMultiStage, Objective, OptimError,
    OptimizeStage, ParticleOptResult, Rollout, RolloutCosts, RosenbrockConfig, RosenbrockRollout,
    SampleMode, SquashType, StageBudget, StageOutcome,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::value_error;
use crate::handle::f32_array;

type ErrorSlot = Arc<Mutex<Option<PyErr>>>;
type ParticleOptimizeOutput<'py> = (Bound<'py, PyArray1<f32>>, Vec<f32>, Vec<f32>, usize);
type LbfgsOptimizeOutput<'py> = (Bound<'py, PyArray1<f32>>, Vec<f32>, Vec<f32>, usize, bool);

fn optim_error(slot: &ErrorSlot, context: &str, error: OptimError) -> PyErr {
    if let Some(stored) = slot.lock().ok().and_then(|mut guard| guard.take()) {
        return stored;
    }
    let detail = format!("curobo_py: {context}: {error}");
    match error {
        OptimError::UnsupportedAlgorithm { .. } => PyNotImplementedError::new_err(detail),
        OptimError::Config { .. }
        | OptimError::Budget { .. }
        | OptimError::Shape { .. }
        | OptimError::SeedBatch { .. }
        | OptimError::InvalidPopulation { .. }
        | OptimError::NonFinite { .. } => PyValueError::new_err(detail),
        _ => PyRuntimeError::new_err(detail),
    }
}

fn record_python_error(slot: &ErrorSlot, error: PyErr) {
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(error);
    }
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn extract_f32_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(array) = value.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    if let Ok(values) = value.extract::<Vec<f32>>() {
        return Ok(values);
    }
    let tolist = value.call_method0("tolist").map_err(|error| {
        value_error(
            context,
            format!(
                "expected a numeric sequence, got {}: {error}",
                type_name(value)
            ),
        )
    })?;
    tolist
        .extract::<Vec<f32>>()
        .map_err(|error| value_error(context, format!("expected a numeric sequence: {error}")))
}

fn dict_value<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| value_error(context, format!("missing config key '{key}'")))
}

fn dict_usize(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<usize> {
    dict_value(dict, key, context)?
        .extract::<usize>()
        .map_err(|error| {
            value_error(
                context,
                format!("'{key}' must be a non-negative integer: {error}"),
            )
        })
}

fn dict_u64(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<u64> {
    dict_value(dict, key, context)?
        .extract::<u64>()
        .map_err(|error| {
            value_error(
                context,
                format!("'{key}' must be a non-negative integer: {error}"),
            )
        })
}

fn dict_f32(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<f32> {
    dict_value(dict, key, context)?
        .extract::<f32>()
        .map_err(|error| value_error(context, format!("'{key}' must be a number: {error}")))
}

fn dict_bool(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<bool> {
    dict_value(dict, key, context)?
        .extract::<bool>()
        .map_err(|error| value_error(context, format!("'{key}' must be a bool: {error}")))
}

fn dict_string(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<String> {
    dict_value(dict, key, context)?
        .extract::<String>()
        .map_err(|error| value_error(context, format!("'{key}' must be a string: {error}")))
}

fn dict_f32_vec(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<Vec<f32>> {
    let value = dict_value(dict, key, context)?;
    extract_f32_values(&value, context)
}

fn dict_optional_f32_vec(
    dict: &Bound<'_, PyDict>,
    key: &str,
    context: &str,
) -> PyResult<Option<Vec<f32>>> {
    let value = dict_value(dict, key, context)?;
    if value.is_none() {
        return Ok(None);
    }
    extract_f32_values(&value, context).map(Some)
}

fn parse_squash_fn(value: &str) -> PyResult<SquashType> {
    match value {
        "CLAMP" => Ok(SquashType::Clamp),
        "CLAMP_RESCALE" => Ok(SquashType::ClampRescale),
        "TANH" => Ok(SquashType::Tanh),
        "IDENTITY" => Ok(SquashType::Identity),
        other => Err(value_error(
            "squash_fn",
            format!("unknown squash function '{other}'"),
        )),
    }
}

fn parse_cov_type(value: &str) -> PyResult<CovType> {
    match value {
        "DIAG_A" => Ok(CovType::DiagA),
        "SIGMA_I" => Ok(CovType::SigmaI),
        other => Err(value_error(
            "cov_type",
            format!("unknown covariance type '{other}'"),
        )),
    }
}

fn parse_sample_mode(value: &str) -> PyResult<SampleMode> {
    match value {
        "MEAN" => Ok(SampleMode::Mean),
        "BEST" => Ok(SampleMode::Best),
        "SAMPLE" => Ok(SampleMode::Sample),
        other => Err(value_error(
            "sample_mode",
            format!("unknown sample mode '{other}'"),
        )),
    }
}

fn parse_line_search_type(value: &str) -> PyResult<LineSearchType> {
    match value {
        "greedy" => Ok(LineSearchType::Greedy),
        "armijo" => Ok(LineSearchType::Armijo),
        "wolfe" => Ok(LineSearchType::Wolfe),
        "strong_wolfe" => Ok(LineSearchType::StrongWolfe),
        "approx_wolfe" => Ok(LineSearchType::ApproxWolfe),
        "approx_strong_wolfe" => Ok(LineSearchType::ApproxStrongWolfe),
        other => Err(value_error(
            "line_search_type",
            format!("unknown line search type '{other}'"),
        )),
    }
}

fn parse_lbfgs_step(value: &str) -> PyResult<LbfgsStep> {
    match value {
        "two_loop" => Ok(LbfgsStep::TwoLoop),
        "vector_free" => Ok(LbfgsStep::VectorFree),
        "compact" => Ok(LbfgsStep::Compact),
        other => Err(value_error(
            "lbfgs step",
            format!("unknown L-BFGS step form '{other}'"),
        )),
    }
}

struct PyRolloutBridge {
    object: Py<PyAny>,
    error_slot: ErrorSlot,
    action_dim: usize,
    action_horizon: usize,
    horizon: usize,
    lows: Vec<f32>,
    highs: Vec<f32>,
}

impl PyRolloutBridge {
    fn from_python(py: Python<'_>, object: Py<PyAny>, error_slot: ErrorSlot) -> PyResult<Self> {
        let bound = object.bind(py);
        let dims = bound
            .call_method0("_native_dims")
            .map_err(|error| value_error("rollout", format!("_native_dims failed: {error}")))?
            .extract::<(usize, usize, usize)>()
            .map_err(|error| {
                value_error(
                    "rollout",
                    format!(
                        "_native_dims must return (action_dim, action_horizon, horizon): {error}"
                    ),
                )
            })?;
        let (action_dim, action_horizon, horizon) = dims;
        if action_dim == 0 || action_horizon == 0 || horizon == 0 {
            return Err(value_error(
                "rollout",
                format!(
                    "dimensions must be positive, got ({action_dim}, {action_horizon}, {horizon})"
                ),
            ));
        }
        let bounds = bound
            .call_method0("_native_bounds")
            .map_err(|error| value_error("rollout", format!("_native_bounds failed: {error}")))?;
        let (lows, highs) = bounds.extract::<(Vec<f32>, Vec<f32>)>().map_err(|error| {
            value_error(
                "rollout",
                format!("_native_bounds must return (lows, highs) float sequences: {error}"),
            )
        })?;
        if lows.len() != action_dim || highs.len() != action_dim {
            return Err(value_error(
                "rollout",
                format!(
                    "expected {action_dim} action bounds per side, got {} and {}",
                    lows.len(),
                    highs.len()
                ),
            ));
        }
        for (low, high) in lows.iter().zip(highs.iter()) {
            if !low.is_finite() || !high.is_finite() || low > high {
                return Err(value_error(
                    "rollout",
                    format!("invalid action bounds [{low}, {high}]"),
                ));
            }
        }
        Ok(Self {
            object,
            error_slot,
            action_dim,
            action_horizon,
            horizon,
            lows,
            highs,
        })
    }

    fn finish<T>(&self, outcome: PyResult<T>, what: &'static str) -> Result<T, OptimError> {
        match outcome {
            Ok(value) => Ok(value),
            Err(error) => {
                record_python_error(&self.error_slot, error);
                Err(OptimError::Numerical { what })
            }
        }
    }

    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError> {
        let outcome: PyResult<Vec<f32>> = Python::attach(|py| {
            let result = self
                .object
                .bind(py)
                .call_method1("_native_initial_action", (batch,))?;
            extract_f32_values(&result, "rollout initial action")
        });
        self.finish(outcome, "python rollout initial action failed")
    }

    fn evaluate(&self, actions: &[f32]) -> Result<Vec<f32>, OptimError> {
        let outcome: PyResult<Vec<f32>> = Python::attach(|py| {
            let array = f32_array(py, actions.to_vec());
            let result = self
                .object
                .bind(py)
                .call_method1("_native_evaluate", (array,))?;
            extract_f32_values(&result, "rollout evaluation")
        });
        self.finish(outcome, "python rollout evaluation failed")
    }

    fn value_and_gradient(&self, position: &[f32]) -> Result<(f32, Vec<f32>), OptimError> {
        let outcome: PyResult<(f32, Vec<f32>)> = Python::attach(|py| {
            let array = f32_array(py, position.to_vec());
            let result = self
                .object
                .bind(py)
                .call_method1("_native_value_and_gradient", (array,))?;
            let cost = result.get_item(0)?.extract::<f32>()?;
            let gradient = extract_f32_values(&result.get_item(1)?, "rollout gradient")?;
            Ok((cost, gradient))
        });
        self.finish(outcome, "python rollout value_and_gradient failed")
    }
}

enum OptimRollout {
    Rosenbrock(RosenbrockRollout),
    Python(PyRolloutBridge),
}

impl OptimRollout {
    fn action_dim(&self) -> usize {
        match self {
            Self::Rosenbrock(rollout) => Rollout::action_dim(rollout),
            Self::Python(bridge) => bridge.action_dim,
        }
    }

    fn action_horizon(&self) -> usize {
        match self {
            Self::Rosenbrock(rollout) => Rollout::action_horizon(rollout),
            Self::Python(bridge) => bridge.action_horizon,
        }
    }

    fn horizon(&self) -> usize {
        match self {
            Self::Rosenbrock(rollout) => Rollout::horizon(rollout),
            Self::Python(bridge) => bridge.horizon,
        }
    }

    fn action_bound_lows(&self) -> &[f32] {
        match self {
            Self::Rosenbrock(rollout) => Rollout::action_bound_lows(rollout),
            Self::Python(bridge) => &bridge.lows,
        }
    }

    fn action_bound_highs(&self) -> &[f32] {
        match self {
            Self::Rosenbrock(rollout) => Rollout::action_bound_highs(rollout),
            Self::Python(bridge) => &bridge.highs,
        }
    }

    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError> {
        match self {
            Self::Rosenbrock(rollout) => Rollout::initial_action(rollout, batch),
            Self::Python(bridge) => bridge.initial_action(batch),
        }
    }

    fn evaluate(&self, actions: &[f32]) -> Result<RolloutCosts, OptimError> {
        match self {
            Self::Rosenbrock(rollout) => Rollout::evaluate(rollout, actions),
            Self::Python(bridge) => {
                let plane = bridge.action_horizon * bridge.action_dim;
                if actions.is_empty() || !actions.len().is_multiple_of(plane) {
                    return Err(OptimError::Shape {
                        what: "rollout actions",
                        expected: plane,
                        found: actions.len(),
                    });
                }
                let batch = actions.len() / plane;
                let costs = bridge.evaluate(actions)?;
                RolloutCosts::new(batch, bridge.horizon, costs)
            }
        }
    }

    fn value_and_gradient(&self, position: &[f32]) -> Result<(f32, Vec<f32>), OptimError> {
        match self {
            Self::Rosenbrock(rollout) => {
                let config = rollout.config();
                let dim = config.dimensions;
                let steps = config.time_action_horizon;
                if position.len() != dim * steps {
                    return Err(OptimError::Shape {
                        what: "rosenbrock action",
                        expected: dim * steps,
                        found: position.len(),
                    });
                }
                let mut total = 0.0f32;
                let mut gradient = Vec::with_capacity(position.len());
                for step in 0..steps {
                    let start = step * dim;
                    let (cost, grad) = rollout.value_and_gradient(&position[start..start + dim])?;
                    total += cost;
                    gradient.extend_from_slice(&grad);
                }
                Ok((total, gradient))
            }
            Self::Python(bridge) => {
                let (cost, gradient) = bridge.value_and_gradient(position)?;
                if gradient.len() != position.len() {
                    return Err(OptimError::Shape {
                        what: "rollout gradient",
                        expected: position.len(),
                        found: gradient.len(),
                    });
                }
                if !cost.is_finite() {
                    return Err(OptimError::NonFinite {
                        field: "rollout cost",
                        value: cost,
                    });
                }
                if let Some(value) = gradient.iter().find(|value| !value.is_finite()) {
                    return Err(OptimError::NonFinite {
                        field: "rollout gradient",
                        value: *value,
                    });
                }
                Ok((cost, gradient))
            }
        }
    }
}

struct SharedRollout(Arc<OptimRollout>);

impl Rollout for SharedRollout {
    fn action_dim(&self) -> usize {
        self.0.action_dim()
    }

    fn action_horizon(&self) -> usize {
        self.0.action_horizon()
    }

    fn horizon(&self) -> usize {
        self.0.horizon()
    }

    fn action_bound_lows(&self) -> &[f32] {
        self.0.action_bound_lows()
    }

    fn action_bound_highs(&self) -> &[f32] {
        self.0.action_bound_highs()
    }

    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError> {
        self.0.initial_action(batch)
    }

    fn evaluate(&self, actions: &[f32]) -> Result<RolloutCosts, OptimError> {
        self.0.evaluate(actions)
    }
}

struct RolloutObjective {
    rollout: Arc<OptimRollout>,
}

impl Objective for RolloutObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let (cost, computed) = self.rollout.value_and_gradient(position)?;
        if computed.len() != position.len() {
            return Err(OptimError::Shape {
                what: "rollout gradient",
                expected: position.len(),
                found: computed.len(),
            });
        }
        gradient.copy_from_slice(&computed);
        Ok(cost)
    }
}

fn build_rollout(
    py: Python<'_>,
    rosenbrock: Option<(f32, f32, usize, usize, usize, u64)>,
    bridge: Option<Py<PyAny>>,
    error_slot: &ErrorSlot,
) -> PyResult<OptimRollout> {
    if let Some((a, b, dimensions, time_horizon, time_action_horizon, sampler_seed)) = rosenbrock {
        let config = RosenbrockConfig {
            a,
            b,
            dimensions,
            time_horizon,
            time_action_horizon,
            sampler_seed,
        };
        let rollout = RosenbrockRollout::new(config)
            .map_err(|error| optim_error(error_slot, "rosenbrock rollout", error))?;
        return Ok(OptimRollout::Rosenbrock(rollout));
    }
    match bridge {
        Some(object) => Ok(OptimRollout::Python(PyRolloutBridge::from_python(
            py,
            object,
            error_slot.clone(),
        )?)),
        None => Err(value_error(
            "optimizer rollout",
            "either a Rosenbrock template or a numpy Rollout bridge is required",
        )),
    }
}

enum ParticleInner {
    Mppi(Mppi),
    EvolutionStrategies(CoreEvolutionStrategies),
}

impl ParticleInner {
    fn optimize(&mut self, seed: &[f32]) -> Result<ParticleOptResult, OptimError> {
        match self {
            Self::Mppi(optimizer) => optimizer.optimize(seed),
            Self::EvolutionStrategies(optimizer) => optimizer.optimize(seed),
        }
    }

    fn sample_actions(&mut self) -> Result<Vec<f32>, OptimError> {
        match self {
            Self::Mppi(optimizer) => optimizer.sample_actions(),
            Self::EvolutionStrategies(optimizer) => optimizer.sample_actions(),
        }
    }

    fn update_seed(&mut self, seed: &[f32]) -> Result<(), OptimError> {
        match self {
            Self::Mppi(optimizer) => optimizer.update_seed(seed),
            Self::EvolutionStrategies(optimizer) => optimizer.update_seed(seed),
        }
    }

    fn reset_distribution(&mut self) -> Result<(), OptimError> {
        match self {
            Self::Mppi(optimizer) => optimizer.reset_distribution(),
            Self::EvolutionStrategies(optimizer) => optimizer.reset_distribution(),
        }
    }

    fn reset_seed(&mut self) {
        match self {
            Self::Mppi(optimizer) => optimizer.reset_seed(),
            Self::EvolutionStrategies(optimizer) => optimizer.reset_seed(),
        }
    }

    fn update_num_problems(&mut self, num_problems: usize) -> Result<(), OptimError> {
        match self {
            Self::Mppi(optimizer) => optimizer.update_num_problems(num_problems),
            Self::EvolutionStrategies(optimizer) => optimizer.update_num_problems(num_problems),
        }
    }

    fn reset_mean(&mut self) -> Result<(), OptimError> {
        match self {
            Self::Mppi(optimizer) => {
                let initial = initial_mean(
                    optimizer.config(),
                    optimizer.rollout(),
                    optimizer.num_problems(),
                    optimizer.action_horizon() * optimizer.action_dim(),
                )?;
                optimizer.update_seed(&initial)
            }
            Self::EvolutionStrategies(optimizer) => {
                let initial = initial_mean(
                    optimizer.config(),
                    optimizer.rollout(),
                    optimizer.num_problems(),
                    optimizer.action_horizon() * optimizer.action_dim(),
                )?;
                optimizer.update_seed(&initial)
            }
        }
    }

    fn mean_action(&self) -> &[f32] {
        match self {
            Self::Mppi(optimizer) => optimizer.mean_action(),
            Self::EvolutionStrategies(optimizer) => optimizer.mean_action(),
        }
    }

    fn best_traj(&self) -> &[f32] {
        match self {
            Self::Mppi(optimizer) => optimizer.best_traj(),
            Self::EvolutionStrategies(optimizer) => optimizer.best_traj(),
        }
    }

    fn cov_action(&self) -> &[f32] {
        match self {
            Self::Mppi(optimizer) => optimizer.cov_action(),
            Self::EvolutionStrategies(optimizer) => optimizer.cov_action(),
        }
    }

    fn scale_tril(&self) -> &[f32] {
        match self {
            Self::Mppi(optimizer) => optimizer.scale_tril(),
            Self::EvolutionStrategies(optimizer) => optimizer.scale_tril(),
        }
    }

    fn inv_cov_action(&self) -> &[f32] {
        match self {
            Self::Mppi(optimizer) => optimizer.inv_cov_action(),
            Self::EvolutionStrategies(optimizer) => optimizer.inv_cov_action(),
        }
    }

    fn particles_per_problem(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.particles_per_problem(),
            Self::EvolutionStrategies(optimizer) => optimizer.particles_per_problem(),
        }
    }

    fn sampled_particles_per_problem(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.sampled_particles_per_problem(),
            Self::EvolutionStrategies(optimizer) => optimizer.sampled_particles_per_problem(),
        }
    }

    fn null_particles_per_problem(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.null_particles_per_problem(),
            Self::EvolutionStrategies(optimizer) => optimizer.null_particles_per_problem(),
        }
    }

    fn negative_particles_per_problem(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.negative_particles_per_problem(),
            Self::EvolutionStrategies(optimizer) => optimizer.negative_particles_per_problem(),
        }
    }

    fn total_num_particles(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.total_num_particles(),
            Self::EvolutionStrategies(optimizer) => optimizer.total_num_particles(),
        }
    }

    fn action_dim(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.action_dim(),
            Self::EvolutionStrategies(optimizer) => optimizer.action_dim(),
        }
    }

    fn action_horizon(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.action_horizon(),
            Self::EvolutionStrategies(optimizer) => optimizer.action_horizon(),
        }
    }

    fn horizon(&self) -> usize {
        match self {
            Self::Mppi(optimizer) => optimizer.horizon(),
            Self::EvolutionStrategies(optimizer) => optimizer.horizon(),
        }
    }
}

fn initial_mean(
    config: &MppiConfig,
    rollout: &dyn Rollout,
    num_problems: usize,
    plane: usize,
) -> Result<Vec<f32>, OptimError> {
    match &config.init_mean {
        Some(values) if values.len() == num_problems * plane => Ok(values.clone()),
        Some(values) if values.len() == plane => {
            let mut expanded = Vec::with_capacity(num_problems * plane);
            for _ in 0..num_problems {
                expanded.extend_from_slice(values);
            }
            Ok(expanded)
        }
        Some(values) => Err(OptimError::Shape {
            what: "init_mean",
            expected: num_problems * plane,
            found: values.len(),
        }),
        None => rollout.initial_action(num_problems),
    }
}

#[pyclass(module = "curobo_py._native", unsendable)]
pub(crate) struct ParticleOptimizer {
    inner: ParticleInner,
    error_slot: ErrorSlot,
}

#[pymethods]
impl ParticleOptimizer {
    #[new]
    #[pyo3(signature = (config, rosenbrock=None, bridge=None))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyDict>,
        rosenbrock: Option<(f32, f32, usize, usize, usize, u64)>,
        bridge: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let context = "particle optimizer";
        let error_slot: ErrorSlot = Arc::new(Mutex::new(None));
        let rollout = Arc::new(build_rollout(py, rosenbrock, bridge, &error_slot)?);
        let algorithm = dict_string(config, "algorithm", context)?;
        let particle = MppiConfig {
            num_problems: dict_usize(config, "num_problems", context)?,
            num_particles: dict_usize(config, "num_particles", context)?,
            num_iters: dict_usize(config, "num_iters", context)?,
            inner_iters: dict_usize(config, "inner_iters", context)?,
            seed: dict_u64(config, "seed", context)?,
            null_act_frac: dict_f32(config, "null_act_frac", context)?,
            init_mean: dict_optional_f32_vec(config, "init_mean", context)?,
            init_cov: dict_f32(config, "init_cov", context)?,
            gamma: dict_f32(config, "gamma", context)?,
            beta: dict_f32(config, "beta", context)?,
            kappa: dict_f32(config, "kappa", context)?,
            step_size_mean: dict_f32(config, "step_size_mean", context)?,
            step_size_cov: dict_f32(config, "step_size_cov", context)?,
            update_cov: dict_bool(config, "update_cov", context)?,
            squash_fn: parse_squash_fn(&dict_string(config, "squash_fn", context)?)?,
            cov_type: parse_cov_type(&dict_string(config, "cov_type", context)?)?,
            sample_mode: parse_sample_mode(&dict_string(config, "sample_mode", context)?)?,
            fixed_samples: true,
        };
        let inner = match algorithm.as_str() {
            "mppi" => {
                let optimizer = Mppi::new(particle, Box::new(SharedRollout(rollout)))
                    .map_err(|error| optim_error(&error_slot, "mppi config", error))?;
                ParticleInner::Mppi(optimizer)
            }
            "evolution_strategies" => {
                let learning_rate = dict_f32(config, "learning_rate", context)?;
                let es_config = EvolutionStrategiesConfig::new(particle, learning_rate);
                let optimizer =
                    CoreEvolutionStrategies::new(es_config, Box::new(SharedRollout(rollout)))
                        .map_err(|error| {
                            optim_error(&error_slot, "evolution strategies config", error)
                        })?;
                ParticleInner::EvolutionStrategies(optimizer)
            }
            other => {
                return Err(value_error(
                    context,
                    format!(
                        "unknown algorithm '{other}'; expected 'mppi' or 'evolution_strategies'"
                    ),
                ));
            }
        };
        Ok(Self { inner, error_slot })
    }

    fn optimize<'py>(
        &mut self,
        py: Python<'py>,
        seed: Vec<f32>,
    ) -> PyResult<ParticleOptimizeOutput<'py>> {
        let outcome = self.inner.optimize(&seed);
        let result =
            outcome.map_err(|error| optim_error(&self.error_slot, "particle optimize", error))?;
        Ok((
            f32_array(py, result.action().to_vec()),
            result.costs().to_vec(),
            result.best_particle_costs().to_vec(),
            result.iterations(),
        ))
    }

    fn sample_actions<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let outcome = self.inner.sample_actions();
        let values = outcome
            .map_err(|error| optim_error(&self.error_slot, "particle sample_actions", error))?;
        Ok(f32_array(py, values))
    }

    fn update_seed(&mut self, seed: Vec<f32>) -> PyResult<()> {
        let outcome = self.inner.update_seed(&seed);
        outcome.map_err(|error| optim_error(&self.error_slot, "particle update_seed", error))
    }

    fn reset_distribution(&mut self) -> PyResult<()> {
        let outcome = self.inner.reset_distribution();
        outcome.map_err(|error| optim_error(&self.error_slot, "particle reset_distribution", error))
    }

    fn reset_seed(&mut self) {
        self.inner.reset_seed();
    }

    fn reset_mean(&mut self) -> PyResult<()> {
        let outcome = self.inner.reset_mean();
        outcome.map_err(|error| optim_error(&self.error_slot, "particle reset_mean", error))
    }

    fn update_num_problems(&mut self, num_problems: usize) -> PyResult<()> {
        let outcome = self.inner.update_num_problems(num_problems);
        outcome
            .map_err(|error| optim_error(&self.error_slot, "particle update_num_problems", error))
    }

    fn mean_action<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.inner.mean_action().to_vec())
    }

    fn best_traj<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.inner.best_traj().to_vec())
    }

    fn cov_action<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.inner.cov_action().to_vec())
    }

    fn scale_tril<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.inner.scale_tril().to_vec())
    }

    fn inv_cov_action<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.inner.inv_cov_action().to_vec())
    }

    fn particles_per_problem(&self) -> usize {
        self.inner.particles_per_problem()
    }

    fn sampled_particles_per_problem(&self) -> usize {
        self.inner.sampled_particles_per_problem()
    }

    fn null_particles_per_problem(&self) -> usize {
        self.inner.null_particles_per_problem()
    }

    fn negative_particles_per_problem(&self) -> usize {
        self.inner.negative_particles_per_problem()
    }

    fn total_num_particles(&self) -> usize {
        self.inner.total_num_particles()
    }

    fn action_dim(&self) -> usize {
        self.inner.action_dim()
    }

    fn action_horizon(&self) -> usize {
        self.inner.action_horizon()
    }

    fn horizon(&self) -> usize {
        self.inner.horizon()
    }
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct LbfgsOptimizer {
    rollout: Arc<OptimRollout>,
    error_slot: ErrorSlot,
    config: LbfgsConfig,
    line_search: LineSearchConfig,
    num_problems: usize,
    action_horizon: usize,
    action_dim: usize,
    last_positions: Option<Vec<f32>>,
}

impl LbfgsOptimizer {
    fn run_from<'py>(
        &mut self,
        py: Python<'py>,
        seed: &[f32],
    ) -> PyResult<LbfgsOptimizeOutput<'py>> {
        let dim = self.action_horizon * self.action_dim;
        let expected = self.num_problems * dim;
        if seed.len() != expected {
            return Err(value_error(
                "lbfgs seed",
                format!("expected {expected} values, got {}", seed.len()),
            ));
        }
        let mut actions = vec![0.0f32; expected];
        let mut costs = vec![0.0f32; self.num_problems];
        let mut gradient_norms = vec![0.0f32; self.num_problems];
        let mut iterations = 0usize;
        let mut converged = true;
        for problem in 0..self.num_problems {
            let offset = problem * dim;
            let mut position = seed[offset..offset + dim].to_vec();
            let mut optimizer = Lbfgs::new(self.config.clone(), dim)
                .map_err(|error| optim_error(&self.error_slot, "lbfgs setup", error))?;
            let mut line_search = LineSearchStrategy::new(self.line_search.clone())
                .map_err(|error| optim_error(&self.error_slot, "lbfgs line search", error))?;
            let mut objective = RolloutObjective {
                rollout: self.rollout.clone(),
            };
            let outcome = optimizer.minimize(&mut objective, &mut position, &mut line_search);
            let result =
                outcome.map_err(|error| optim_error(&self.error_slot, "lbfgs minimize", error))?;
            actions[offset..offset + dim].copy_from_slice(&position);
            costs[problem] = result.cost;
            gradient_norms[problem] = result.gradient_norm;
            iterations = iterations.max(result.iterations);
            converged &= result.converged;
        }
        self.last_positions = Some(actions.clone());
        Ok((
            f32_array(py, actions),
            costs,
            gradient_norms,
            iterations,
            converged,
        ))
    }
}

#[pymethods]
impl LbfgsOptimizer {
    #[new]
    #[pyo3(signature = (config, rosenbrock=None, bridge=None))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyDict>,
        rosenbrock: Option<(f32, f32, usize, usize, usize, u64)>,
        bridge: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let context = "lbfgs config";
        let error_slot: ErrorSlot = Arc::new(Mutex::new(None));
        let rollout = Arc::new(build_rollout(py, rosenbrock, bridge, &error_slot)?);
        let action_horizon = rollout.action_horizon();
        let action_dim = rollout.action_dim();
        let lbfgs_config = LbfgsConfig {
            history: dict_usize(config, "history", context)?,
            max_iters: dict_usize(config, "max_iters", context)?,
            epsilon: dict_f32(config, "epsilon", context)?,
            initial_step_scale: dict_f32(config, "initial_step_scale", context)?,
            gradient_tolerance: LbfgsConfig::default().gradient_tolerance,
            relative_cost_tolerance: dict_f32(config, "relative_cost_tolerance", context)?,
            use_geometric_scaling: dict_bool(config, "use_geometric_scaling", context)?,
            step: parse_lbfgs_step(&dict_string(config, "step", context)?)?,
        };
        lbfgs_config
            .validate()
            .map_err(|error| optim_error(&error_slot, "lbfgs config", error))?;
        let line_search = LineSearchConfig {
            strategy: parse_line_search_type(&dict_string(config, "line_search_type", context)?)?,
            scales: dict_f32_vec(config, "line_search_scales", context)?,
            c_1: dict_f32(config, "line_search_c_1", context)?,
            c_2: dict_f32(config, "line_search_c_2", context)?,
            backtrack_rounds: dict_usize(config, "backtrack_rounds", context)?
                .try_into()
                .map_err(|_| value_error(context, "backtrack_rounds is too large"))?,
            backtrack_factor: LineSearchConfig::default().backtrack_factor,
        };
        line_search
            .validate()
            .map_err(|error| optim_error(&error_slot, "lbfgs line search config", error))?;
        let num_problems = dict_usize(config, "num_problems", context)?;
        if num_problems == 0 {
            return Err(value_error(context, "num_problems must be positive"));
        }
        Ok(Self {
            rollout,
            error_slot,
            config: lbfgs_config,
            line_search,
            num_problems,
            action_horizon,
            action_dim,
            last_positions: None,
        })
    }

    fn optimize<'py>(
        &mut self,
        py: Python<'py>,
        seed: Vec<f32>,
    ) -> PyResult<LbfgsOptimizeOutput<'py>> {
        self.run_from(py, &seed)
    }

    fn continue_optimization<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<LbfgsOptimizeOutput<'py>> {
        let Some(positions) = self.last_positions.take() else {
            return Err(value_error(
                "lbfgs continue_optimization",
                "run optimize before continuing optimization",
            ));
        };
        self.run_from(py, &positions)
    }

    fn reset_state(&mut self) {
        self.last_positions = None;
    }
}

struct StageOptions {
    clear_optimizer_state: bool,
    reset_num_iters: bool,
}

struct PyStage {
    optimizer: Py<PyAny>,
    error_slot: ErrorSlot,
    options: Arc<Mutex<StageOptions>>,
    name: &'static str,
    layout: ActionLayout,
    budget: StageBudget,
}

impl PyStage {
    fn from_python(
        py: Python<'_>,
        optimizer: Py<PyAny>,
        error_slot: ErrorSlot,
        options: Arc<Mutex<StageOptions>>,
    ) -> PyResult<Self> {
        let bound = optimizer.bind(py);
        let kind = bound
            .call_method0("_stage_name")
            .map_err(|error| value_error("multi-stage", format!("_stage_name failed: {error}")))?
            .extract::<String>()
            .map_err(|error| {
                value_error(
                    "multi-stage",
                    format!("_stage_name must be a string: {error}"),
                )
            })?;
        let name = match kind.as_str() {
            "mppi" => "mppi",
            "evolution_strategies" => "evolution_strategies",
            "lbfgs" => "lbfgs",
            other => {
                return Err(value_error(
                    "multi-stage",
                    format!("unknown stage optimizer '{other}'"),
                ));
            }
        };
        let layout = bound
            .call_method0("_stage_layout")
            .map_err(|error| value_error("multi-stage", format!("_stage_layout failed: {error}")))?
            .extract::<(usize, usize)>()
            .map_err(|error| {
                value_error("multi-stage", format!("invalid stage layout: {error}"))
            })?;
        let layout = ActionLayout::new(layout.0, layout.1)
            .map_err(|error| optim_error(&error_slot, "multi-stage layout", error))?;
        let budget = bound
            .call_method0("_stage_budget")
            .map_err(|error| value_error("multi-stage", format!("_stage_budget failed: {error}")))?
            .extract::<(usize, usize)>()
            .map_err(|error| {
                value_error("multi-stage", format!("invalid stage budget: {error}"))
            })?;
        let budget = StageBudget::new(budget.0, budget.1)
            .map_err(|error| optim_error(&error_slot, "multi-stage budget", error))?;
        Ok(Self {
            optimizer,
            error_slot,
            options,
            name,
            layout,
            budget,
        })
    }

    fn finish<T>(&self, outcome: PyResult<T>, what: &'static str) -> Result<T, OptimError> {
        match outcome {
            Ok(value) => Ok(value),
            Err(error) => {
                record_python_error(&self.error_slot, error);
                Err(OptimError::Numerical { what })
            }
        }
    }
}

impl OptimizeStage for PyStage {
    fn name(&self) -> &'static str {
        self.name
    }

    fn layout(&self) -> ActionLayout {
        self.layout
    }

    fn budget(&self) -> StageBudget {
        self.budget
    }

    fn enabled(&self) -> bool {
        let outcome: PyResult<bool> = Python::attach(|py| {
            self.optimizer
                .bind(py)
                .call_method0("_stage_enabled")?
                .extract::<bool>()
        });
        outcome.unwrap_or(true)
    }

    fn reinitialize(&mut self, action: &[f32]) -> Result<(), OptimError> {
        let (clear, reset) = self.options.lock().map_or((true, false), |guard| {
            (guard.clear_optimizer_state, guard.reset_num_iters)
        });
        let outcome: PyResult<()> = Python::attach(|py| {
            let array = f32_array(py, action.to_vec());
            self.optimizer
                .bind(py)
                .call_method1("_stage_reinitialize", (array, clear, reset))?;
            Ok(())
        });
        self.finish(outcome, "multi-stage reinitialize failed")
    }

    fn optimize(&mut self, seed: &[f32]) -> Result<StageOutcome, OptimError> {
        let outcome: PyResult<(Vec<f32>, f32, usize, bool)> = Python::attach(|py| {
            let bound = self.optimizer.bind(py);
            let seed_array = f32_array(py, seed.to_vec());
            let action = bound.call_method1("_stage_optimize", (seed_array,))?;
            let action = extract_f32_values(&action, "stage action")?;
            let cost = bound.call_method0("_stage_last_cost")?.extract::<f32>()?;
            let iterations = bound
                .call_method0("_stage_last_iterations")?
                .extract::<usize>()?;
            let converged = bound
                .call_method0("_stage_last_converged")?
                .extract::<bool>()?;
            Ok((action, cost, iterations, converged))
        });
        let (action, cost, iterations, converged) =
            self.finish(outcome, "multi-stage stage optimize failed")?;
        Ok(StageOutcome {
            action,
            cost,
            iterations,
            converged,
            feasible: true,
        })
    }
}

#[pyclass(module = "curobo_py._native", unsendable)]
pub(crate) struct MultiStageOptimizerHandle {
    inner: CoreMultiStage,
    error_slot: ErrorSlot,
    options: Arc<Mutex<StageOptions>>,
}

#[pymethods]
impl MultiStageOptimizerHandle {
    #[new]
    fn new(py: Python<'_>, optimizers: Vec<Py<PyAny>>) -> PyResult<Self> {
        let error_slot: ErrorSlot = Arc::new(Mutex::new(None));
        let options: Arc<Mutex<StageOptions>> = Arc::new(Mutex::new(StageOptions {
            clear_optimizer_state: true,
            reset_num_iters: false,
        }));
        let mut stages: Vec<Box<dyn OptimizeStage>> = Vec::with_capacity(optimizers.len());
        for optimizer in optimizers {
            let stage = PyStage::from_python(py, optimizer, error_slot.clone(), options.clone())?;
            stages.push(Box::new(stage));
        }
        let inner = CoreMultiStage::new(stages)
            .map_err(|error| optim_error(&error_slot, "multi-stage config", error))?;
        Ok(Self {
            inner,
            error_slot,
            options,
        })
    }

    fn optimize<'py>(
        &mut self,
        py: Python<'py>,
        seed: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let outcome = self.inner.optimize(&seed);
        let result = outcome
            .map_err(|error| optim_error(&self.error_slot, "multi-stage optimize", error))?;
        Ok(f32_array(py, result.action))
    }

    fn set_reinitialize_options(&self, clear_optimizer_state: bool, reset_num_iters: bool) {
        if let Ok(mut guard) = self.options.lock() {
            guard.clear_optimizer_state = clear_optimizer_state;
            guard.reset_num_iters = reset_num_iters;
        }
    }
}
