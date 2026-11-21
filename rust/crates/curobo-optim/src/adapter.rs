// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared configuration, layout, bounds, and constraint types for the public
//! optimizer adapters.
//!
//! [`TorchOpt`](crate::TorchOpt) and [`ScipyOpt`](crate::ScipyOpt) mirror the
//! Python adapters in `curobo/_src/optim/external/`: they do not own a cost
//! model, they minimize a caller-supplied [`Objective`] over the flat
//! `(action_horizon, action_dim)` action tensor of one optimization problem.
//! The device, CUDA-graph, and debug-recorder fields of the Python
//! configurations are carried by [`TorchOptConfig`](crate::TorchOptConfig) and
//! [`ScipyOptConfig`](crate::ScipyOptConfig) for config compatibility and
//! documented where the port has no counterpart.
//!
//! Bounds follow the Python adapters: per-action-dimension limits are tiled
//! across the action horizon by [`ActionBounds`] with the configured
//! `step_scale`, and every method clips each iterate into that box.

use crate::action_bounds::ActionBounds;
use crate::error::OptimError;
use crate::line_search::Objective;

/// `solver_type` values of the Python optimizer registry
/// (`curobo/_src/optim/optim_factory.py::_SOLVER_REGISTRY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverType {
    /// Limited-memory BFGS.
    Lbfgs,
    /// Fixed-step gradient descent.
    GradientDescent,
    /// Gradient descent with a line search.
    LineSearchGradientDescent,
    /// Nonlinear conjugate gradient.
    ConjugateGradient,
    /// SciPy `minimize` adapter.
    Scipy,
    /// `torch.optim` adapter.
    Torch,
    /// Model-predictive path integral.
    Mppi,
    /// Evolution strategies.
    EvolutionStrategies,
}

impl SolverType {
    /// Every registry value, in registry order.
    pub const ALL: [Self; 8] = [
        Self::Lbfgs,
        Self::GradientDescent,
        Self::LineSearchGradientDescent,
        Self::ConjugateGradient,
        Self::Scipy,
        Self::Torch,
        Self::Mppi,
        Self::EvolutionStrategies,
    ];

    /// The registry spelling of this value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lbfgs => "lbfgs",
            Self::GradientDescent => "gradient_descent",
            Self::LineSearchGradientDescent => "line_search_gradient_descent",
            Self::ConjugateGradient => "conjugate_gradient",
            Self::Scipy => "scipy",
            Self::Torch => "torch",
            Self::Mppi => "mppi",
            Self::EvolutionStrategies => "es",
        }
    }

    /// Parses a registry spelling.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::UnsupportedAlgorithm`] naming the requested value
    /// and listing every registry spelling.
    pub fn from_name(name: &str) -> Result<Self, OptimError> {
        Self::ALL
            .iter()
            .copied()
            .find(|solver| solver.as_str() == name)
            .ok_or_else(|| OptimError::UnsupportedAlgorithm {
                name: name.to_string(),
                supported: "lbfgs, gradient_descent, line_search_gradient_descent, \
                            conjugate_gradient, scipy, torch, mppi, es",
            })
    }
}

/// Action-tensor shape the adapters optimize.
///
/// Python reads the same two values from its rollout (`action_horizon`,
/// `action_dim`); one problem's iterate is flat `action_horizon * action_dim`
/// long in row-major order, exactly like `seed.view(num_problems, opt_dim)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterLayout {
    /// Action steps in one action sequence.
    pub action_horizon: usize,
    /// Action dimensions per step.
    pub action_dim: usize,
}

impl AdapterLayout {
    /// Builds a layout from the rollout's action horizon and dimension.
    pub const fn new(action_horizon: usize, action_dim: usize) -> Self {
        Self {
            action_horizon,
            action_dim,
        }
    }

    /// Length of one problem's flat iterate, `action_horizon * action_dim`.
    pub const fn opt_dim(&self) -> usize {
        self.action_horizon * self.action_dim
    }

    /// Rejects an empty layout.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] for a zero action horizon and
    /// [`OptimError::Shape`] for a zero action dimension.
    pub fn validate(&self) -> Result<(), OptimError> {
        if self.action_horizon == 0 {
            return Err(OptimError::Budget {
                field: "action_horizon",
                requirement: "positive",
                value: 0,
            });
        }
        if self.action_dim == 0 {
            return Err(OptimError::Shape {
                what: "action_dim",
                expected: 1,
                found: 0,
            });
        }
        Ok(())
    }
}

/// Result of one adapter solve.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterOutcome {
    /// Returned iterate per problem, flat `(num_problems, opt_dim)`.
    ///
    /// [`ScipyOpt`](crate::ScipyOpt) returns the final iterate and
    /// [`TorchOpt`](crate::TorchOpt) the best iterate seen, matching the Python
    /// adapters.
    pub position: Vec<f32>,
    /// Cost of each returned iterate.
    pub cost: Vec<f32>,
    /// Iterations the returned problem ran, or the largest count for a batch.
    pub iterations: usize,
    /// Whether every problem met its adapter's convergence test.
    pub converged: bool,
}

impl AdapterOutcome {
    /// Returns one problem's flat iterate.
    ///
    /// # Panics
    ///
    /// Panics when `problem` is out of range.
    pub fn problem(&self, problem: usize) -> &[f32] {
        let dim = self.position.len() / self.cost.len();
        &self.position[problem * dim..(problem + 1) * dim]
    }

    /// Number of problems the outcome covers.
    pub fn num_problems(&self) -> usize {
        self.cost.len()
    }
}

/// Inequality constraints `c(position) >= 0` of the Python SciPy adapter.
///
/// Python builds the constraint function from the rollout's summed
/// constraints and negates it (`constraint = -1.0 * constraint` before it is
/// passed to `scipy.optimize.minimize` as an `ineq` constraint), so a rollout
/// constraint value of `-v` becomes `v >= 0` here. SLSQP consumes both
/// [`ConstraintSet::values`] and [`ConstraintSet::jacobian`]; COBYLA consumes
/// only the values.
pub trait ConstraintSet {
    /// Number of constraint rows.
    fn count(&self) -> usize;

    /// Writes the `count()` constraint values at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `values` is not `count()` long.
    fn values(&mut self, position: &[f32], values: &mut [f32]) -> Result<(), OptimError>;

    /// Writes the row-major `count() x position.len()` Jacobian at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a wrongly sized buffer and
    /// [`OptimError::Numerical`] when the constraint set cannot supply
    /// gradients, which SLSQP requires.
    fn jacobian(&mut self, position: &[f32], jacobian: &mut [f32]) -> Result<(), OptimError> {
        let _ = (position, jacobian);
        Err(OptimError::Numerical {
            what: "constraint jacobian is required by SLSQP",
        })
    }
}

/// Outcome of one SciPy method.
#[derive(Debug, Clone)]
pub(crate) struct MethodOutcome {
    pub(crate) position: Vec<f32>,
    pub(crate) cost: f32,
    pub(crate) iterations: usize,
    pub(crate) converged: bool,
}

/// Borrower wrapper over the optional constraint set of the constrained methods.
pub(crate) struct Constraints<'a> {
    set: Option<&'a mut dyn ConstraintSet>,
}

impl<'a> Constraints<'a> {
    pub(crate) fn new(set: Option<&'a mut dyn ConstraintSet>) -> Self {
        Self { set }
    }

    pub(crate) fn count(&self) -> usize {
        self.set
            .as_ref()
            .map_or(0, |constraints| constraints.count())
    }

    pub(crate) fn values(&mut self, position: &[f32]) -> Result<Vec<f32>, OptimError> {
        match self.set.as_mut() {
            Some(constraints) => {
                let mut values = vec![0.0f32; constraints.count()];
                constraints.values(position, &mut values)?;
                Ok(values)
            }
            None => Ok(Vec::new()),
        }
    }

    pub(crate) fn jacobian(
        &mut self,
        position: &[f32],
        dim: usize,
    ) -> Result<Vec<f32>, OptimError> {
        match self.set.as_mut() {
            Some(constraints) => {
                let mut jacobian = vec![0.0f32; constraints.count() * dim];
                constraints.jacobian(position, &mut jacobian)?;
                Ok(jacobian)
            }
            None => Ok(Vec::new()),
        }
    }
}

/// Tiled per-iterate box bounds.
#[derive(Debug, Clone)]
pub(crate) struct BoxBounds {
    lows: Vec<f32>,
    highs: Vec<f32>,
}

impl BoxBounds {
    /// Tiles the per-action-dimension limits across the layout's horizon.
    pub(crate) fn new(
        lows: Vec<f32>,
        highs: Vec<f32>,
        layout: AdapterLayout,
        step_scale: f32,
    ) -> Result<Self, OptimError> {
        layout.validate()?;
        let bounds = ActionBounds::new(lows, highs, layout.action_horizon, step_scale)?;
        Ok(Self {
            lows: bounds.horizon_lows().to_vec(),
            highs: bounds.horizon_highs().to_vec(),
        })
    }

    /// Tiled lower limits, `opt_dim` long.
    pub(crate) fn lows(&self) -> &[f32] {
        &self.lows
    }

    /// Tiled upper limits, `opt_dim` long.
    pub(crate) fn highs(&self) -> &[f32] {
        &self.highs
    }

    /// Clips `position` into the box in place.
    pub(crate) fn clip(&self, position: &mut [f32]) {
        for (index, value) in position.iter_mut().enumerate() {
            *value = value.clamp(self.lows[index], self.highs[index]);
        }
    }

    /// Largest step along `direction` that keeps `position` inside the box.
    ///
    /// Returns `f32::INFINITY` when no component of `direction` points at a
    /// bound.
    pub(crate) fn max_step(&self, position: &[f32], direction: &[f32]) -> f32 {
        let mut limit = f32::INFINITY;
        for index in 0..position.len() {
            let component = direction[index];
            let distance = if component > 0.0 {
                (self.highs[index] - position[index]) / component
            } else if component < 0.0 {
                (self.lows[index] - position[index]) / component
            } else {
                f32::INFINITY
            };
            limit = limit.min(distance);
        }
        limit.max(0.0)
    }

    /// Gradient with the components at an active bound projected out.
    pub(crate) fn projected_gradient(&self, position: &[f32], gradient: &[f32], out: &mut [f32]) {
        for index in 0..position.len() {
            let at_low = position[index] <= self.lows[index] && gradient[index] > 0.0;
            let at_high = position[index] >= self.highs[index] && gradient[index] < 0.0;
            out[index] = if at_low || at_high {
                0.0
            } else {
                gradient[index]
            };
        }
    }
}

/// Dot product of two equally long vectors.
pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// Euclidean norm.
pub(crate) fn norm2(values: &[f32]) -> f32 {
    dot(values, values).sqrt()
}

/// Largest absolute component.
pub(crate) fn infinity_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |maximum, value| maximum.max(value.abs()))
}

/// Rejects a NaN or infinite cost.
pub(crate) fn check_cost(cost: f32) -> Result<(), OptimError> {
    if cost.is_finite() {
        Ok(())
    } else {
        Err(OptimError::NonFinite {
            field: "cost",
            value: cost,
        })
    }
}

/// Rejects a NaN or infinite gradient component.
pub(crate) fn check_gradient(gradient: &[f32]) -> Result<(), OptimError> {
    if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
        return Err(OptimError::NonFinite {
            field: "gradient",
            value,
        });
    }
    Ok(())
}

/// Row-major dense matrix-vector product.
pub(crate) fn dense_matvec(matrix: &[f32], vector: &[f32], out: &mut [f32]) {
    let dim = vector.len();
    for row in 0..dim {
        out[row] = dot(&matrix[row * dim..(row + 1) * dim], vector);
    }
}

/// `vector . matrix * vector` for a row-major dense square matrix.
pub(crate) fn dense_quadratic(matrix: &[f32], vector: &[f32]) -> f32 {
    let dim = vector.len();
    (0..dim)
        .map(|row| vector[row] * dot(&matrix[row * dim..(row + 1) * dim], vector))
        .sum()
}

/// Applies the Python SciPy adapter's shape check to a seed tensor.
pub(crate) fn check_seed(
    seed: &[f32],
    num_problems: usize,
    layout: AdapterLayout,
) -> Result<(), OptimError> {
    let expected = num_problems * layout.opt_dim();
    if seed.len() != expected {
        return Err(OptimError::Shape {
            what: "seed",
            expected,
            found: seed.len(),
        });
    }
    Ok(())
}

/// Central-difference Hessian from gradient differences at `position`.
///
/// The quadratic-model methods (`dogleg`, `trust-*`, `Newton-CG`) obtain their
/// curvature this way, where SciPy receives an exact Hessian or Hessian-vector
/// product from the caller. The step is `scale * max(1, |x_j|)` per column and
/// the result is symmetrized.
pub(crate) fn hessian_from_gradient(
    objective: &mut dyn Objective,
    position: &[f32],
    scale: f32,
) -> Result<Vec<f32>, OptimError> {
    let dim = position.len();
    let mut hessian = vec![0.0f32; dim * dim];
    let mut probe = position.to_vec();
    let mut plus = vec![0.0f32; dim];
    let mut minus = vec![0.0f32; dim];
    for column in 0..dim {
        let step = scale * position[column].abs().max(1.0);
        probe[column] = position[column] + step;
        objective.value_and_gradient(&probe, &mut plus)?;
        probe[column] = position[column] - step;
        objective.value_and_gradient(&probe, &mut minus)?;
        probe[column] = position[column];
        let inverse = 1.0 / (2.0 * step);
        for row in 0..dim {
            hessian[row * dim + column] = (plus[row] - minus[row]) * inverse;
        }
    }
    for row in 0..dim {
        for column in (row + 1)..dim {
            let average = 0.5 * (hessian[row * dim + column] + hessian[column * dim + row]);
            hessian[row * dim + column] = average;
            hessian[column * dim + row] = average;
        }
    }
    check_gradient(&hessian)?;
    Ok(hessian)
}

/// One accepted point of a backtracking line search.
#[derive(Debug, Clone)]
pub(crate) struct AcceptedStep {
    pub(crate) position: Vec<f32>,
    pub(crate) cost: f32,
    pub(crate) gradient: Vec<f32>,
}

/// Backtracking Armijo search along `direction`, clipped to the box.
///
/// `max_alpha` bounds the trial step, typically [`BoxBounds::max_step`]. The
/// search returns `None` when no trial point satisfies the sufficient-decrease
/// test, matching SciPy's `warn`-and-return behaviour without the warning.
pub(crate) fn armijo_search(
    objective: &mut dyn Objective,
    bounds: &BoxBounds,
    position: &[f32],
    direction: &[f32],
    cost: f32,
    slope: f32,
    max_alpha: f32,
) -> Result<Option<AcceptedStep>, OptimError> {
    if !slope.is_finite() || slope >= 0.0 || max_alpha <= 0.0 {
        return Ok(None);
    }
    let dim = position.len();
    let mut alpha = max_alpha.min(1.0);
    let mut candidate = vec![0.0f32; dim];
    let mut gradient = vec![0.0f32; dim];
    for _ in 0..40 {
        for index in 0..dim {
            candidate[index] = position[index] + alpha * direction[index];
        }
        bounds.clip(&mut candidate);
        let candidate_cost = objective.value_and_gradient(&candidate, &mut gradient)?;
        check_cost(candidate_cost)?;
        check_gradient(&gradient)?;
        if candidate_cost < cost && candidate_cost <= cost + 1.0e-4 * alpha * slope {
            return Ok(Some(AcceptedStep {
                position: candidate,
                cost: candidate_cost,
                gradient,
            }));
        }
        alpha *= 0.5;
    }
    Ok(None)
}
