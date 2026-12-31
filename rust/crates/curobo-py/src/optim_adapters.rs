// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the `SciPy` and `torch.optim` optimizer adapters over
//! `curobo-optim`.
//!
//! `ScipyOptimizer` wraps [`curobo_optim::ScipyOpt`] and `TorchOptimizer` wraps
//! [`curobo_optim::TorchOpt`]. Both receive a Python objective bridge (the
//! validated numpy Rollout protocol of `curobo_py.optim`) and call its
//! `_native_value_and_gradient` method on every objective evaluation. Blocked
//! method names and custom Python optimizer classes are rejected by the Python
//! config layer before they reach these handles; the parsers here repeat the
//! validation with the Rust-supported name lists so direct native construction
//! fails loudly as well.

use std::sync::{Arc, Mutex};

use curobo_optim::{
    AdapterLayout, BLOCKED_SCIPY_METHODS, BLOCKED_TORCH_OPTIMIZERS, Objective, OptimError,
    SUPPORTED_SCIPY_METHODS, SUPPORTED_TORCH_OPTIMIZERS, ScipyMinimizeKwargs, ScipyMinimizeMethod,
    ScipyOpt, ScipyOptConfig, SolverType, TorchOpt, TorchOptConfig, TorchOptimKwargs,
    TorchOptimName,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::value_error;
use crate::handle::f32_array;

type ErrorSlot = Arc<Mutex<Option<PyErr>>>;

const SCIPY_OPTIONS: [&str; 9] = [
    "maxiter", "ftol", "gtol", "xtol", "xatol", "fatol", "rhobeg", "rhoend", "tol",
];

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
                value.get_type().name().map_or_else(
                    |_| "unknown".to_owned(),
                    |name| name.to_string_lossy().into_owned()
                )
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

fn dict_string(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<String> {
    dict_value(dict, key, context)?
        .extract::<String>()
        .map_err(|error| value_error(context, format!("'{key}' must be a string: {error}")))
}

fn dict_bool(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<bool> {
    dict_value(dict, key, context)?
        .extract::<bool>()
        .map_err(|error| value_error(context, format!("'{key}' must be a bool: {error}")))
}

fn dict_f32(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<f32> {
    dict_value(dict, key, context)?
        .extract::<f32>()
        .map_err(|error| value_error(context, format!("'{key}' must be a number: {error}")))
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

fn validate_option_keys(dict: &Bound<'_, PyDict>, known: &[&str], context: &str) -> PyResult<()> {
    for (key, _) in dict.iter() {
        let name = key
            .extract::<String>()
            .map_err(|_| value_error(context, "option keys must be strings"))?;
        if !known.contains(&name.as_str()) {
            return Err(value_error(
                context,
                format!(
                    "unknown option '{name}'; supported options: {}",
                    known.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

fn optional_usize(
    dict: &Bound<'_, PyDict>,
    key: &str,
    context: &str,
    minimum: usize,
) -> PyResult<Option<usize>> {
    match dict.get_item(key)? {
        None => Ok(None),
        Some(value) if value.is_none() => Ok(None),
        Some(value) => {
            let number = value.extract::<usize>().map_err(|error| {
                value_error(
                    context,
                    format!("'{key}' must be a non-negative integer: {error}"),
                )
            })?;
            if number < minimum {
                return Err(value_error(
                    context,
                    format!("'{key}' must be at least {minimum}, got {number}"),
                ));
            }
            Ok(Some(number))
        }
    }
}

fn optional_f32(
    dict: &Bound<'_, PyDict>,
    key: &str,
    context: &str,
    minimum: Option<f32>,
) -> PyResult<Option<f32>> {
    match dict.get_item(key)? {
        None => Ok(None),
        Some(value) if value.is_none() => Ok(None),
        Some(value) => {
            let number = value.extract::<f32>().map_err(|error| {
                value_error(context, format!("'{key}' must be a number: {error}"))
            })?;
            if !number.is_finite() {
                return Err(value_error(
                    context,
                    format!("'{key}' must be finite, got {number}"),
                ));
            }
            if let Some(minimum) = minimum
                && number < minimum
            {
                return Err(value_error(
                    context,
                    format!("'{key}' must be at least {minimum}, got {number}"),
                ));
            }
            Ok(Some(number))
        }
    }
}

fn optional_bool(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<Option<bool>> {
    match dict.get_item(key)? {
        None => Ok(None),
        Some(value) => value
            .extract::<bool>()
            .map(Some)
            .map_err(|error| value_error(context, format!("'{key}' must be a bool: {error}"))),
    }
}

fn optional_f32_pair(
    dict: &Bound<'_, PyDict>,
    key: &str,
    context: &str,
    minimum: Option<f32>,
) -> PyResult<Option<[f32; 2]>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    if value.is_none() {
        return Err(value_error(
            context,
            format!("'{key}' must be a 2-element sequence of numbers"),
        ));
    }
    let values = extract_f32_values(&value, context)?;
    if values.len() != 2 {
        return Err(value_error(
            context,
            format!("'{key}' must have 2 numbers, got {}", values.len()),
        ));
    }
    for number in values.iter() {
        if !number.is_finite() {
            return Err(value_error(
                context,
                format!("'{key}' must be finite, got {number}"),
            ));
        }
        if let Some(minimum) = minimum
            && *number < minimum
        {
            return Err(value_error(
                context,
                format!("'{key}' must be at least {minimum}, got {number}"),
            ));
        }
    }
    Ok(Some([values[0], values[1]]))
}

fn parse_scipy_method(name: &str) -> PyResult<ScipyMinimizeMethod> {
    match name {
        "Nelder-Mead" => Ok(ScipyMinimizeMethod::NelderMead),
        "Powell" => Ok(ScipyMinimizeMethod::Powell),
        "CG" => Ok(ScipyMinimizeMethod::Cg),
        "BFGS" => Ok(ScipyMinimizeMethod::Bfgs),
        "Newton-CG" => Ok(ScipyMinimizeMethod::NewtonCg),
        "L-BFGS-B" => Ok(ScipyMinimizeMethod::LbfgsB),
        "COBYLA" => Ok(ScipyMinimizeMethod::Cobyla),
        "SLSQP" => Ok(ScipyMinimizeMethod::Slsqp),
        "dogleg" => Ok(ScipyMinimizeMethod::Dogleg),
        "trust-ncg" => Ok(ScipyMinimizeMethod::TrustNcg),
        "trust-exact" => Ok(ScipyMinimizeMethod::TrustExact),
        "trust-krylov" => Ok(ScipyMinimizeMethod::TrustKrylov),
        other => {
            if let Some((_, reason)) = BLOCKED_SCIPY_METHODS
                .iter()
                .find(|(blocked, _)| *blocked == other)
            {
                Err(PyNotImplementedError::new_err(format!(
                    "curobo_py: scipy_minimize_method '{other}' is blocked in curobo-optim: \
                     {reason}; supported methods: {SUPPORTED_SCIPY_METHODS}"
                )))
            } else {
                Err(value_error(
                    "scipy_minimize_method",
                    format!(
                        "unknown method '{other}'; supported methods: {SUPPORTED_SCIPY_METHODS}"
                    ),
                ))
            }
        }
    }
}

fn parse_torch_optimizer(name: &str) -> PyResult<TorchOptimName> {
    match name {
        "Adam" => Ok(TorchOptimName::Adam),
        "AdamW" => Ok(TorchOptimName::AdamW),
        "SGD" => Ok(TorchOptimName::Sgd),
        "RMSprop" => Ok(TorchOptimName::Rmsprop),
        "Adagrad" => Ok(TorchOptimName::Adagrad),
        "Adamax" => Ok(TorchOptimName::Adamax),
        "Adadelta" => Ok(TorchOptimName::Adadelta),
        "Rprop" => Ok(TorchOptimName::Rprop),
        "LBFGS" => Ok(TorchOptimName::Lbfgs),
        other => {
            if let Some((_, reason)) = BLOCKED_TORCH_OPTIMIZERS
                .iter()
                .find(|(blocked, _)| *blocked == other)
            {
                Err(PyNotImplementedError::new_err(format!(
                    "curobo_py: torch_optim_name '{other}' is blocked in curobo-optim: \
                     {reason}; supported optimizers: {SUPPORTED_TORCH_OPTIMIZERS}"
                )))
            } else {
                Err(value_error(
                    "torch_optim_name",
                    format!(
                        "unknown optimizer '{other}'; supported optimizers: \
                         {SUPPORTED_TORCH_OPTIMIZERS}"
                    ),
                ))
            }
        }
    }
}

fn parse_scipy_kwargs(dict: &Bound<'_, PyDict>, context: &str) -> PyResult<ScipyMinimizeKwargs> {
    validate_option_keys(dict, &SCIPY_OPTIONS, context)?;
    Ok(ScipyMinimizeKwargs {
        maxiter: optional_usize(dict, "maxiter", context, 1)?,
        ftol: optional_f32(dict, "ftol", context, Some(0.0))?,
        gtol: optional_f32(dict, "gtol", context, Some(0.0))?,
        xtol: optional_f32(dict, "xtol", context, Some(0.0))?,
        xatol: optional_f32(dict, "xatol", context, Some(0.0))?,
        fatol: optional_f32(dict, "fatol", context, Some(0.0))?,
        rhobeg: optional_f32(dict, "rhobeg", context, Some(0.0))?,
        rhoend: optional_f32(dict, "rhoend", context, Some(0.0))?,
        tol: optional_f32(dict, "tol", context, Some(0.0))?,
    })
}

fn parse_scipy_config(dict: &Bound<'_, PyDict>, context: &str) -> PyResult<ScipyOptConfig> {
    let solver_type = dict_string(dict, "solver_type", context)?;
    if solver_type != "scipy" {
        return Err(value_error(
            context,
            format!("solver_type must be 'scipy' for ScipyOpt, got '{solver_type}'"),
        ));
    }
    let method = dict_string(dict, "scipy_minimize_method", context)?;
    let scipy_minimize_method = parse_scipy_method(&method)?;
    let mut kwargs = ScipyMinimizeKwargs::default();
    if let Some(value) = dict.get_item("scipy_minimize_kwargs")?
        && !value.is_none()
    {
        let kwargs_dict = value
            .cast::<PyDict>()
            .map_err(|_| value_error(context, "scipy_minimize_kwargs must be a dict"))?;
        kwargs = parse_scipy_kwargs(kwargs_dict, "scipy_minimize_kwargs")?;
    }
    Ok(ScipyOptConfig {
        num_iters: dict_usize(dict, "num_iters", context)?,
        solver_type: SolverType::Scipy,
        solver_name: dict_string(dict, "solver_name", context)?,
        store_debug: dict_bool(dict, "store_debug", context)?,
        num_problems: dict_usize(dict, "num_problems", context)?,
        num_particles: dict_usize(dict, "num_particles", context)?,
        sync_cuda_time: dict_bool(dict, "sync_cuda_time", context)?,
        use_coo_sparse: dict_bool(dict, "use_coo_sparse", context)?,
        step_scale: dict_f32(dict, "step_scale", context)?,
        inner_iters: dict_usize(dict, "inner_iters", context)?,
        num_rollout_instances: dict_usize(dict, "num_rollout_instances", context)?,
        scipy_minimize_method,
        scipy_minimize_kwargs: kwargs,
        use_float64_on_cpu: dict_bool(dict, "use_float64_on_cpu", context)?,
    })
}

fn parse_torch_kwargs(dict: &Bound<'_, PyDict>, context: &str) -> PyResult<TorchOptimKwargs> {
    validate_option_keys(
        dict,
        &[
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "momentum",
            "dampening",
            "nesterov",
            "amsgrad",
            "alpha",
            "centered",
            "rho",
            "lr_decay",
            "initial_accumulator_value",
            "etas",
            "step_sizes",
            "history_size",
            "max_eval",
            "line_search",
        ],
        context,
    )?;
    let mut kwargs = TorchOptimKwargs::default();
    if let Some(value) = optional_f32(dict, "lr", context, Some(0.0))? {
        kwargs.lr = value;
    }
    if let Some(value) = optional_f32_pair(dict, "betas", context, Some(0.0))? {
        kwargs.betas = value;
    }
    if let Some(value) = optional_f32(dict, "eps", context, Some(0.0))? {
        kwargs.eps = value;
    }
    if let Some(value) = optional_f32(dict, "weight_decay", context, Some(0.0))? {
        kwargs.weight_decay = value;
    }
    if let Some(value) = optional_f32(dict, "momentum", context, Some(0.0))? {
        kwargs.momentum = value;
    }
    if let Some(value) = optional_f32(dict, "dampening", context, Some(0.0))? {
        kwargs.dampening = value;
    }
    if let Some(value) = optional_bool(dict, "nesterov", context)? {
        kwargs.nesterov = value;
    }
    if let Some(value) = optional_bool(dict, "amsgrad", context)? {
        kwargs.amsgrad = value;
    }
    if let Some(value) = optional_f32(dict, "alpha", context, Some(0.0))? {
        kwargs.alpha = value;
    }
    if let Some(value) = optional_bool(dict, "centered", context)? {
        kwargs.centered = value;
    }
    if let Some(value) = optional_f32(dict, "rho", context, Some(0.0))? {
        kwargs.rho = value;
    }
    if let Some(value) = optional_f32(dict, "lr_decay", context, Some(0.0))? {
        kwargs.lr_decay = value;
    }
    if let Some(value) = optional_f32(dict, "initial_accumulator_value", context, Some(0.0))? {
        kwargs.initial_accumulator_value = value;
    }
    if let Some(value) = optional_f32_pair(dict, "etas", context, Some(0.0))? {
        kwargs.etas = value;
    }
    if let Some(value) = optional_f32_pair(dict, "step_sizes", context, Some(0.0))? {
        kwargs.step_sizes = value;
    }
    if let Some(value) = optional_usize(dict, "history_size", context, 1)? {
        kwargs.history_size = value;
    }
    if dict.get_item("max_eval")?.is_some() {
        kwargs.max_eval = optional_usize(dict, "max_eval", context, 0)?;
    }
    if let Some(value) = optional_bool(dict, "line_search", context)? {
        kwargs.line_search = value;
    }
    Ok(kwargs)
}

fn parse_torch_config(dict: &Bound<'_, PyDict>, context: &str) -> PyResult<TorchOptConfig> {
    let solver_type = dict_string(dict, "solver_type", context)?;
    if solver_type != "torch" {
        return Err(value_error(
            context,
            format!("solver_type must be 'torch' for TorchOpt, got '{solver_type}'"),
        ));
    }
    let name = dict_string(dict, "torch_optim_name", context)?;
    let torch_optim_name = parse_torch_optimizer(&name)?;
    let mut kwargs = TorchOptimKwargs::default();
    if let Some(value) = dict.get_item("torch_optim_kwargs")?
        && !value.is_none()
    {
        let kwargs_dict = value
            .cast::<PyDict>()
            .map_err(|_| value_error(context, "torch_optim_kwargs must be a dict"))?;
        kwargs = parse_torch_kwargs(kwargs_dict, "torch_optim_kwargs")?;
    }
    Ok(TorchOptConfig {
        num_iters: dict_usize(dict, "num_iters", context)?,
        solver_type: SolverType::Torch,
        solver_name: dict_string(dict, "solver_name", context)?,
        store_debug: dict_bool(dict, "store_debug", context)?,
        num_problems: dict_usize(dict, "num_problems", context)?,
        num_particles: dict_usize(dict, "num_particles", context)?,
        sync_cuda_time: dict_bool(dict, "sync_cuda_time", context)?,
        use_coo_sparse: dict_bool(dict, "use_coo_sparse", context)?,
        step_scale: dict_f32(dict, "step_scale", context)?,
        inner_iters: dict_usize(dict, "inner_iters", context)?,
        num_rollout_instances: dict_usize(dict, "num_rollout_instances", context)?,
        torch_optim_name,
        torch_optim_kwargs: kwargs,
    })
}

fn bridge_layout(
    py: Python<'_>,
    bridge: &Py<PyAny>,
) -> PyResult<(AdapterLayout, Vec<f32>, Vec<f32>)> {
    let bound = bridge.bind(py);
    let dims = bound
        .call_method0("_native_dims")
        .map_err(|error| value_error("optimizer rollout", format!("_native_dims failed: {error}")))?
        .extract::<(usize, usize, usize)>()
        .map_err(|error| {
            value_error(
                "optimizer rollout",
                format!("_native_dims must return (action_dim, action_horizon, horizon): {error}"),
            )
        })?;
    let (action_dim, action_horizon, horizon) = dims;
    if action_dim == 0 || action_horizon == 0 || horizon == 0 {
        return Err(value_error(
            "optimizer rollout",
            format!("dimensions must be positive, got ({action_dim}, {action_horizon}, {horizon})"),
        ));
    }
    let bounds = bound.call_method0("_native_bounds").map_err(|error| {
        value_error(
            "optimizer rollout",
            format!("_native_bounds failed: {error}"),
        )
    })?;
    let (lows, highs) = bounds.extract::<(Vec<f32>, Vec<f32>)>().map_err(|error| {
        value_error(
            "optimizer rollout",
            format!("_native_bounds must return (lows, highs) float sequences: {error}"),
        )
    })?;
    if lows.len() != action_dim || highs.len() != action_dim {
        return Err(value_error(
            "optimizer rollout",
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
                "optimizer rollout",
                format!("invalid action bounds [{low}, {high}]"),
            ));
        }
    }
    Ok((AdapterLayout::new(action_horizon, action_dim), lows, highs))
}

struct PyObjective {
    bridge: Py<PyAny>,
    error_slot: ErrorSlot,
}

impl Objective for PyObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let outcome: PyResult<(f32, Vec<f32>)> = Python::attach(|py| {
            let array = f32_array(py, position.to_vec());
            let result = self
                .bridge
                .bind(py)
                .call_method1("_native_value_and_gradient", (array,))?;
            let cost = result.get_item(0)?.extract::<f32>()?;
            let values = extract_f32_values(&result.get_item(1)?, "adapter rollout gradient")?;
            Ok((cost, values))
        });
        match outcome {
            Ok((cost, values)) => {
                if values.len() != position.len() {
                    return Err(OptimError::Shape {
                        what: "adapter rollout gradient",
                        expected: position.len(),
                        found: values.len(),
                    });
                }
                if !cost.is_finite() {
                    return Err(OptimError::NonFinite {
                        field: "adapter rollout cost",
                        value: cost,
                    });
                }
                if let Some(value) = values.iter().find(|value| !value.is_finite()) {
                    return Err(OptimError::NonFinite {
                        field: "adapter rollout gradient",
                        value: *value,
                    });
                }
                gradient.copy_from_slice(&values);
                Ok(cost)
            }
            Err(error) => {
                record_python_error(&self.error_slot, error);
                Err(OptimError::Numerical {
                    what: "python optimizer objective failed",
                })
            }
        }
    }
}

/// Native `SciPy` adapter handle mirroring `curobo_py.optim.ScipyOpt`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ScipyOptimizer {
    solver: ScipyOpt,
    bridge: Py<PyAny>,
    error_slot: ErrorSlot,
}

#[pymethods]
impl ScipyOptimizer {
    #[new]
    fn new(py: Python<'_>, config: &Bound<'_, PyDict>, bridge: Py<PyAny>) -> PyResult<Self> {
        let error_slot: ErrorSlot = Arc::new(Mutex::new(None));
        let (layout, lows, highs) = bridge_layout(py, &bridge)?;
        let config = parse_scipy_config(config, "scipy optimizer config")?;
        let solver = ScipyOpt::new(config, layout, lows, highs)
            .map_err(|error| optim_error(&error_slot, "scipy optimizer config", error))?;
        Ok(Self {
            solver,
            bridge,
            error_slot,
        })
    }

    fn optimize<'py>(
        &mut self,
        py: Python<'py>,
        seed: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let mut objective = PyObjective {
            bridge: self.bridge.clone_ref(py),
            error_slot: self.error_slot.clone(),
        };
        let outcome = self
            .solver
            .optimize(&mut objective, &seed)
            .map_err(|error| optim_error(&self.error_slot, "scipy optimize", error))?;
        Ok(f32_array(py, outcome.position))
    }
}

/// Native `torch.optim` adapter handle mirroring `curobo_py.optim.TorchOpt`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct TorchOptimizer {
    solver: TorchOpt,
    bridge: Py<PyAny>,
    error_slot: ErrorSlot,
}

#[pymethods]
impl TorchOptimizer {
    #[new]
    fn new(py: Python<'_>, config: &Bound<'_, PyDict>, bridge: Py<PyAny>) -> PyResult<Self> {
        let error_slot: ErrorSlot = Arc::new(Mutex::new(None));
        let (layout, lows, highs) = bridge_layout(py, &bridge)?;
        let config = parse_torch_config(config, "torch optimizer config")?;
        let solver = TorchOpt::new(config, layout, lows, highs)
            .map_err(|error| optim_error(&error_slot, "torch optimizer config", error))?;
        Ok(Self {
            solver,
            bridge,
            error_slot,
        })
    }

    fn optimize<'py>(
        &mut self,
        py: Python<'py>,
        seed: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let mut objective = PyObjective {
            bridge: self.bridge.clone_ref(py),
            error_slot: self.error_slot.clone(),
        };
        let outcome = self
            .solver
            .optimize(&mut objective, &seed)
            .map_err(|error| optim_error(&self.error_slot, "torch optimize", error))?;
        Ok(f32_array(py, outcome.position))
    }

    fn reinitialize(&mut self) {
        self.solver.reinitialize();
    }

    fn best_cost_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        f32_array(py, self.solver.best_cost().to_vec())
    }
}
