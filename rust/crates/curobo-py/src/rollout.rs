// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the Rosenbrock rollout over `curobo-optim`.
//!
//! [`curobo_optim::RosenbrockRollout`] owns the analytic cost and gradient of
//! `sum_{i=0}^{d-2} (a - x_i)^2 + b (x_{i+1} - x_i^2)^2`. Vectors and action
//! batches cross the numpy boundary as contiguous float32 arrays; no torch is
//! imported. The binding also exposes the pure-Rust [`curobo_optim::Rollout`]
//! layout (action bounds, deterministic initial action, batch evaluation) so
//! `curobo_py.rollout.RosenbrockRollout` can serve as the numpy rollout the
//! optimizers consume. The initial action and random samples use the
//! deterministic hash stream of `curobo-optim` rather than Python's Halton
//! sampler (G3 keeps Python-oracle parity blocked); bounds and determinism
//! match.

use curobo_optim::{
    Rollout as CoreRollout, RosenbrockConfig, RosenbrockRollout as CoreRosenbrockRollout,
};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::error::value_error;

fn rosenbrock_error(context: &str, error: curobo_optim::OptimError) -> PyErr {
    value_error(context, error)
}

fn action_values(x: &PyReadonlyArray1<'_, f32>) -> Vec<f32> {
    x.as_array().iter().copied().collect()
}

/// Rosenbrock objective over `curobo-optim` with float32 numpy inputs and outputs.
#[pyclass(module = "curobo_py._native", frozen)]
pub(crate) struct RosenbrockRollout {
    inner: CoreRosenbrockRollout,
}

#[pymethods]
impl RosenbrockRollout {
    #[new]
    fn new(
        a: f32,
        b: f32,
        dimensions: usize,
        time_horizon: usize,
        time_action_horizon: usize,
        sampler_seed: u64,
    ) -> PyResult<Self> {
        let config = RosenbrockConfig {
            a,
            b,
            dimensions,
            time_horizon,
            time_action_horizon,
            sampler_seed,
        };
        let inner = CoreRosenbrockRollout::new(config)
            .map_err(|error| rosenbrock_error("rosenbrock config", error))?;
        Ok(Self { inner })
    }

    /// Cost of one action vector.
    fn value(&self, x: PyReadonlyArray1<'_, f32>) -> PyResult<f32> {
        self.inner
            .value(&action_values(&x))
            .map_err(|error| rosenbrock_error("rosenbrock action", error))
    }

    /// Analytic gradient of [`RosenbrockRollout::value`].
    fn gradient<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let gradient = self
            .inner
            .gradient(&action_values(&x))
            .map_err(|error| rosenbrock_error("rosenbrock action", error))?;
        Ok(PyArray1::from_vec(py, gradient))
    }

    /// Cost and analytic gradient of one action vector in one pass.
    fn value_and_gradient<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<(f32, Bound<'py, PyArray1<f32>>)> {
        let (value, gradient) = self
            .inner
            .value_and_gradient(&action_values(&x))
            .map_err(|error| rosenbrock_error("rosenbrock action", error))?;
        Ok((value, PyArray1::from_vec(py, gradient)))
    }

    /// State bounds `[-2.048, 2.048]` of the Python rollout.
    fn state_bounds(&self) -> (f32, f32) {
        let bounds = self.inner.state_bounds();
        (bounds[0], bounds[1])
    }

    /// Action dimension of one step.
    fn action_dim(&self) -> usize {
        CoreRollout::action_dim(&self.inner)
    }

    /// Number of action steps in one action sequence.
    fn action_horizon(&self) -> usize {
        CoreRollout::action_horizon(&self.inner)
    }

    /// Number of cost steps per action sequence.
    fn horizon(&self) -> usize {
        CoreRollout::horizon(&self.inner)
    }

    /// Per-dimension lower action bounds.
    fn action_bound_lows<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_vec(py, CoreRollout::action_bound_lows(&self.inner).to_vec())
    }

    /// Per-dimension upper action bounds.
    fn action_bound_highs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_vec(py, CoreRollout::action_bound_highs(&self.inner).to_vec())
    }

    /// Deterministic initial actions flat in `(batch, action_horizon, dim)` order.
    fn initial_action<'py>(
        &self,
        py: Python<'py>,
        batch: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let actions = CoreRollout::initial_action(&self.inner, batch)
            .map_err(|error| rosenbrock_error("rosenbrock initial_action", error))?;
        Ok(PyArray1::from_vec(py, actions))
    }

    /// Deterministic `(count, action_dim)` samples from the initial-action stream.
    fn sample_random<'py>(
        &self,
        py: Python<'py>,
        count: usize,
        bounded: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dim = CoreRollout::action_dim(&self.inner);
        if count == 0 {
            return Ok(PyArray2::<f32>::zeros(py, [0, dim], false));
        }
        let config = self.inner.config();
        let batches = count.div_ceil(config.time_action_horizon);
        let actions = CoreRollout::initial_action(&self.inner, batches)
            .map_err(|error| rosenbrock_error("rosenbrock sample_random", error))?;
        let lows = CoreRollout::action_bound_lows(&self.inner);
        let highs = CoreRollout::action_bound_highs(&self.inner);
        let mut rows = Vec::with_capacity(count);
        for row in 0..count {
            let start = row * dim;
            let mut values = Vec::with_capacity(dim);
            for axis in 0..dim {
                let bounded_value = actions[start + axis];
                let value = if bounded {
                    bounded_value
                } else {
                    (bounded_value - lows[axis]) / (highs[axis] - lows[axis])
                };
                values.push(value);
            }
            rows.push(values);
        }
        Ok(PyArray2::from_vec2(py, &rows)?)
    }

    /// Per-step costs `(batch, horizon)` for flat `(batch, action_horizon, dim)` actions.
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let costs = CoreRollout::evaluate(&self.inner, &action_values(&actions))
            .map_err(|error| rosenbrock_error("rosenbrock actions", error))?;
        let mut rows = Vec::with_capacity(costs.batch());
        for batch in 0..costs.batch() {
            rows.push(costs.row(batch).to_vec());
        }
        Ok(PyArray2::from_vec2(py, &rows)?)
    }
}
