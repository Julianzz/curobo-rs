// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Levenberg-Marquardt trust-region steps for least-squares objectives.
//!
//! [`NormalEquations`] forms `JtJ` and `JtError = J^T r` from a row-major
//! Jacobian and its residual vector. [`NormalEquations::solve`] adds the
//! damping `lambda * I` and factors the damped normal matrix with a Cholesky
//! decomposition, matching the Python `LevenbergMarquardtStep` warp kernel and
//! the pose-refiner `solve_lm_cholesky_6` pivots.
//!
//! [`LevenbergMarquardt`] owns the per-problem damping and the accept/reject
//! bookkeeping. A candidate step decreases `lambda` by `lambda_factor` when it
//! is accepted and increases it by the same factor when it is rejected, clamped
//! to `lambda_min ..= lambda_max`, with the trust ratio
//! `(current_cost - candidate_cost) / predicted_reduction` compared against
//! `rho_min`. A singular or non-positive-definite damped system is retried with
//! a larger damping at most `max_damping_retries` times; after that budget the
//! step returns [`OptimError::Numerical`] instead of looping. A zero diagonal
//! entry in `JtJ` marks a variable with no curvature at all and is reported the
//! same way, because no damping value can restore rank to that column.

use crate::error::OptimError;

/// Half the smallest damping offset added to a trust-ratio denominator, as in
/// the pose-refiner kernel.
const TRUST_RATIO_EPSILON: f32 = 1.0e-8;

/// Smallest accepted Cholesky pivot, as in the pose-refiner kernel.
const MIN_CHOLESKY_PIVOT: f32 = 1.0e-12;

/// A least-squares objective for [`LevenbergMarquardt::minimize`].
pub trait LeastSquaresObjective {
    /// Number of residuals produced for a `dim`-variable iterate.
    fn residual_count(&self, dim: usize) -> usize;

    /// Writes the residual vector, its row-major `residual_count x dim`
    /// Jacobian, and returns the cost `0.5 * ||residual||^2`.
    ///
    /// Implementations report a non-finite residual, cost, or Jacobian as
    /// [`OptimError::NonFinite`].
    fn residual_and_jacobian(
        &mut self,
        position: &[f32],
        residual: &mut [f32],
        jacobian: &mut [f32],
    ) -> Result<f32, OptimError>;
}

/// Damped normal equations `JtJ` and `JtError` of a least-squares problem.
#[derive(Debug, Clone)]
pub struct NormalEquations {
    dim: usize,
    residual_count: usize,
    jtj: Vec<f32>,
    gradient: Vec<f32>,
}

impl NormalEquations {
    /// Forms `JtJ` and `J^T r` from a row-major `residual_count x dim`
    /// Jacobian and its residual vector.
    pub fn new(jacobian: &[f32], residual: &[f32], dim: usize) -> Result<Self, OptimError> {
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "lm dimension",
                expected: 1,
                found: 0,
            });
        }
        if residual.is_empty() {
            return Err(OptimError::Shape {
                what: "lm residual count",
                expected: 1,
                found: 0,
            });
        }
        let expected = residual.len() * dim;
        if jacobian.len() != expected {
            return Err(OptimError::Shape {
                what: "lm jacobian",
                expected,
                found: jacobian.len(),
            });
        }
        if let Some(&value) = residual.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "residual",
                value,
            });
        }
        if let Some(&value) = jacobian.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "jacobian",
                value,
            });
        }

        let mut system = Self {
            dim,
            residual_count: residual.len(),
            jtj: vec![0.0f32; dim * dim],
            gradient: vec![0.0f32; dim],
        };
        system.form_into(jacobian, residual, dim)?;
        Ok(system)
    }

    /// Form `JtJ` and `J^T r` into reusable buffers.
    pub fn form_into(
        &mut self,
        jacobian: &[f32],
        residual: &[f32],
        dim: usize,
    ) -> Result<(), OptimError> {
        if dim == 0 || residual.is_empty() || jacobian.len() != residual.len() * dim {
            return Err(OptimError::Shape {
                what: "lm normal equations",
                expected: residual.len() * dim,
                found: jacobian.len(),
            });
        }
        if residual
            .iter()
            .chain(jacobian)
            .any(|value| !value.is_finite())
        {
            return Err(OptimError::NonFinite {
                field: "lm linearization",
                value: f32::NAN,
            });
        }
        self.dim = dim;
        self.residual_count = residual.len();
        self.jtj.resize(dim * dim, 0.0);
        self.gradient.resize(dim, 0.0);
        let jtj = &mut self.jtj;
        let gradient = &mut self.gradient;
        jtj.fill(0.0);
        gradient.fill(0.0);
        for row in 0..residual.len() {
            let jacobian_row = &jacobian[row * dim..(row + 1) * dim];
            for column in 0..dim {
                gradient[column] += jacobian_row[column] * residual[row];
            }
            for left in 0..dim {
                let scaled = jacobian_row[left];
                for right in 0..=left {
                    jtj[left * dim + right] += scaled * jacobian_row[right];
                }
            }
        }
        for left in 0..dim {
            for right in 0..left {
                jtj[right * dim + left] = jtj[left * dim + right];
            }
        }
        Ok(())
    }

    /// Number of variables.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of residuals.
    pub fn residual_count(&self) -> usize {
        self.residual_count
    }

    /// Row-major `dim x dim` `JtJ`.
    pub fn jtj(&self) -> &[f32] {
        &self.jtj
    }

    /// `J^T r`.
    pub fn gradient(&self) -> &[f32] {
        &self.gradient
    }

    /// Solves `(JtJ + damping * I) delta = -J^T r`.
    ///
    /// # Errors
    ///
    /// [`OptimError::Config`] when `damping` is not positive and finite, and
    /// [`OptimError::Numerical`] when a diagonal entry of `JtJ` is not
    /// positive, a Cholesky pivot falls below `1e-12`, or the solution is not
    /// finite.
    pub fn solve(&self, damping: f32) -> Result<Vec<f32>, OptimError> {
        let dim = self.dim;
        let mut cholesky = vec![0.0f32; dim * dim];
        let mut intermediate = vec![0.0f32; dim];
        let mut delta = vec![0.0f32; dim];
        self.solve_into(damping, &mut cholesky, &mut intermediate, &mut delta)?;
        Ok(delta)
    }

    /// Solve the damped system into caller-owned scratch buffers.
    pub fn solve_into(
        &self,
        damping: f32,
        cholesky: &mut [f32],
        intermediate: &mut [f32],
        delta: &mut [f32],
    ) -> Result<(), OptimError> {
        if !damping.is_finite() || damping <= 0.0 {
            return Err(OptimError::Config {
                field: "lm damping",
                requirement: "positive and finite",
                value: damping,
            });
        }
        let dim = self.dim;
        if cholesky.len() != dim * dim || intermediate.len() != dim || delta.len() != dim {
            return Err(OptimError::Shape {
                what: "lm solve buffers",
                expected: dim * dim + 2 * dim,
                found: cholesky.len() + intermediate.len() + delta.len(),
            });
        }
        cholesky.fill(0.0);
        for index in 0..self.dim {
            let diagonal = self.jtj[index * self.dim + index];
            if !diagonal.is_finite() || diagonal <= 0.0 {
                return Err(OptimError::Numerical {
                    what: "levenberg-marquardt normal equations have a zero diagonal",
                });
            }
        }

        for row in 0..dim {
            for column in 0..=row {
                let mut sum = self.jtj[row * dim + column];
                if row == column {
                    sum += damping;
                }
                for index in 0..column {
                    sum -= cholesky[row * dim + index] * cholesky[column * dim + index];
                }
                if row == column {
                    if !sum.is_finite() || sum <= MIN_CHOLESKY_PIVOT {
                        return Err(OptimError::Numerical {
                            what: "levenberg-marquardt normal equations are not positive definite",
                        });
                    }
                    cholesky[row * dim + row] = sum.sqrt();
                } else {
                    let diagonal = cholesky[column * dim + column];
                    if !diagonal.is_finite() || diagonal.abs() <= MIN_CHOLESKY_PIVOT {
                        return Err(OptimError::Numerical {
                            what: "levenberg-marquardt normal equations are not positive definite",
                        });
                    }
                    cholesky[row * dim + column] = sum / diagonal;
                }
            }
        }

        for row in 0..dim {
            let mut sum = -self.gradient[row];
            for index in 0..row {
                sum -= cholesky[row * dim + index] * intermediate[index];
            }
            intermediate[row] = sum / cholesky[row * dim + row];
        }
        for row in (0..dim).rev() {
            let mut sum = intermediate[row];
            for index in (row + 1)..dim {
                sum -= cholesky[index * dim + row] * delta[index];
            }
            delta[row] = sum / cholesky[row * dim + row];
            if !delta[row].is_finite() {
                return Err(OptimError::Numerical {
                    what: "levenberg-marquardt step is not finite",
                });
            }
        }
        Ok(())
    }
}

/// Reusable buffers of one Levenberg-Marquardt solve.
#[derive(Debug)]
pub struct LmWorkspace {
    system: NormalEquations,
    cholesky: Vec<f32>,
    intermediate: Vec<f32>,
    delta: Vec<f32>,
    residual: Vec<f32>,
    jacobian: Vec<f32>,
    trial: Vec<f32>,
    trial_residual: Vec<f32>,
    trial_jacobian: Vec<f32>,
}

impl LmWorkspace {
    /// Allocate scratch for `dim` variables and `residual_count` residuals.
    pub fn new(dim: usize, residual_count: usize) -> Result<Self, OptimError> {
        if dim == 0 || residual_count == 0 {
            return Err(OptimError::Shape {
                what: "lm workspace",
                expected: 1,
                found: dim.min(residual_count),
            });
        }
        Ok(Self {
            system: NormalEquations {
                dim,
                residual_count,
                jtj: vec![0.0f32; dim * dim],
                gradient: vec![0.0f32; dim],
            },
            cholesky: vec![0.0f32; dim * dim],
            intermediate: vec![0.0f32; dim],
            delta: vec![0.0f32; dim],
            residual: vec![0.0f32; residual_count],
            jacobian: vec![0.0f32; residual_count * dim],
            trial: vec![0.0f32; dim],
            trial_residual: vec![0.0f32; residual_count],
            trial_jacobian: vec![0.0f32; residual_count * dim],
        })
    }

    fn resize(&mut self, dim: usize, residual_count: usize) {
        self.system.dim = dim;
        self.system.residual_count = residual_count;
        self.system.jtj.resize(dim * dim, 0.0);
        self.system.gradient.resize(dim, 0.0);
        self.cholesky.resize(dim * dim, 0.0);
        self.intermediate.resize(dim, 0.0);
        self.delta.resize(dim, 0.0);
        self.residual.resize(residual_count, 0.0);
        self.jacobian.resize(residual_count * dim, 0.0);
        self.trial.resize(dim, 0.0);
        self.trial_residual.resize(residual_count, 0.0);
        self.trial_jacobian.resize(residual_count * dim, 0.0);
    }
}

/// Configuration for [`LevenbergMarquardt`].
///
/// Defaults mirror the Python IK seed solver: `lambda_initial = 1`,
/// `lambda_factor = 2`, damping clamped to `1e-5 ..= 1e10`, `rho_min = 1e-5`,
/// 30 iterations, and a 32-attempt damping retry budget.
#[derive(Debug, Clone)]
pub struct LmConfig {
    /// Damping of a fresh problem, in `lambda_min ..= lambda_max`.
    pub lambda_initial: f32,
    /// Factor applied to the damping when a step is accepted (divide) or
    /// rejected (multiply); strictly above 1.
    pub lambda_factor: f32,
    /// Smallest damping ever applied.
    pub lambda_min: f32,
    /// Largest damping ever applied.
    pub lambda_max: f32,
    /// Smallest trust ratio that accepts a step, in `[0, 1)`.
    pub rho_min: f32,
    /// Attempts made to solve a singular damped system before reporting
    /// [`OptimError::Numerical`].
    pub max_damping_retries: u32,
    /// Iteration budget of [`LevenbergMarquardt::minimize`].
    pub max_iters: usize,
    /// Stop when the largest absolute residual is at most this value.
    pub residual_tolerance: f32,
}

impl Default for LmConfig {
    fn default() -> Self {
        Self {
            lambda_initial: 1.0,
            lambda_factor: 2.0,
            lambda_min: 1.0e-5,
            lambda_max: 1.0e10,
            rho_min: 1.0e-5,
            max_damping_retries: 32,
            max_iters: 30,
            residual_tolerance: 1.0e-6,
        }
    }
}

impl LmConfig {
    /// Validates the damping schedule, the trust threshold, and the budgets.
    pub fn validate(&self) -> Result<(), OptimError> {
        for (field, value) in [
            ("lm lambda_initial", self.lambda_initial),
            ("lm lambda_min", self.lambda_min),
            ("lm lambda_max", self.lambda_max),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "positive and finite",
                    value,
                });
            }
        }
        if self.lambda_max <= self.lambda_min {
            return Err(OptimError::Config {
                field: "lm lambda_max",
                requirement: "above lambda_min",
                value: self.lambda_max,
            });
        }
        if self.lambda_initial < self.lambda_min || self.lambda_initial > self.lambda_max {
            return Err(OptimError::Config {
                field: "lm lambda_initial",
                requirement: "in lambda_min..=lambda_max",
                value: self.lambda_initial,
            });
        }
        if !self.lambda_factor.is_finite() || self.lambda_factor <= 1.0 {
            return Err(OptimError::Config {
                field: "lm lambda_factor",
                requirement: "above 1",
                value: self.lambda_factor,
            });
        }
        if !self.rho_min.is_finite() || self.rho_min < 0.0 || self.rho_min >= 1.0 {
            return Err(OptimError::Config {
                field: "lm rho_min",
                requirement: "in [0, 1)",
                value: self.rho_min,
            });
        }
        if self.max_iters == 0 {
            return Err(OptimError::Config {
                field: "lm max_iters",
                requirement: "positive",
                value: 0.0,
            });
        }
        if !self.residual_tolerance.is_finite() || self.residual_tolerance <= 0.0 {
            return Err(OptimError::Config {
                field: "lm residual_tolerance",
                requirement: "positive and finite",
                value: self.residual_tolerance,
            });
        }
        Ok(())
    }
}

/// A linearized trust-region candidate.
#[derive(Debug, Clone)]
pub struct LmCandidate {
    /// Step `delta` solving the damped normal equations.
    pub delta: Vec<f32>,
    /// Predicted cost reduction `0.5 * delta^T (lambda * delta - J^T r)`.
    pub predicted_reduction: f32,
    /// Damping used for this candidate, after any retries.
    pub damping: f32,
}

/// Outcome of evaluating a candidate against the true cost.
#[derive(Debug, Clone, Copy)]
pub struct LmDecision {
    /// Whether the candidate improved the cost by at least `rho_min`.
    pub accepted: bool,
    /// `(current_cost - candidate_cost) / predicted_reduction`.
    pub trust_ratio: f32,
    /// Damping carried into the next iteration.
    pub damping: f32,
}

/// Outcome of [`LevenbergMarquardt::minimize`].
#[derive(Debug, Clone, Copy)]
pub struct LmResult {
    /// Attempted iterations, accepted and rejected together.
    pub iterations: usize,
    /// Accepted iterations since construction or reset.
    pub accepted_steps: usize,
    /// Rejected iterations since construction or reset.
    pub rejected_steps: usize,
    /// Cost at the final iterate.
    pub cost: f32,
    /// Largest absolute residual at the final iterate.
    pub residual_norm: f32,
    /// Whether `residual_tolerance` ended the solve.
    pub converged: bool,
    /// Damping at the final iterate.
    pub damping: f32,
}

/// Single-problem Levenberg-Marquardt trust-region optimizer.
#[derive(Debug)]
pub struct LevenbergMarquardt {
    config: LmConfig,
    damping: f32,
    accepted_steps: usize,
    rejected_steps: usize,
}

impl LevenbergMarquardt {
    /// Builds an optimizer with the configured damping schedule.
    pub fn new(config: LmConfig) -> Result<Self, OptimError> {
        config.validate()?;
        Ok(Self {
            damping: config.lambda_initial,
            config,
            accepted_steps: 0,
            rejected_steps: 0,
        })
    }

    /// The validated configuration.
    pub fn config(&self) -> &LmConfig {
        &self.config
    }

    /// Current damping.
    pub fn damping(&self) -> f32 {
        self.damping
    }

    /// Accepted iterations since construction or [`Self::reset`].
    pub fn accepted_steps(&self) -> usize {
        self.accepted_steps
    }

    /// Rejected iterations since construction or [`Self::reset`].
    pub fn rejected_steps(&self) -> usize {
        self.rejected_steps
    }

    /// Restores the initial damping and clears both step counters.
    pub fn reset(&mut self) {
        self.damping = self.config.lambda_initial;
        self.accepted_steps = 0;
        self.rejected_steps = 0;
    }

    /// Solves the damped normal equations for the current Jacobian and
    /// residual, escalating the damping when the system is singular.
    ///
    /// At most `max_damping_retries + 1` solves are attempted; a system that is
    /// still singular at the budget reports [`OptimError::Numerical`].
    pub fn candidate(
        &mut self,
        jacobian: &[f32],
        residual: &[f32],
        dim: usize,
    ) -> Result<LmCandidate, OptimError> {
        let system = NormalEquations::new(jacobian, residual, dim)?;
        let mut attempts = 0u32;
        loop {
            match system.solve(self.damping) {
                Ok(delta) => {
                    let mut reduction = 0.0f32;
                    for (index, &delta_index) in delta.iter().enumerate() {
                        reduction +=
                            delta_index * (self.damping * delta_index - system.gradient()[index]);
                    }
                    let predicted_reduction = 0.5 * reduction;
                    if !predicted_reduction.is_finite() {
                        return Err(OptimError::Numerical {
                            what: "levenberg-marquardt predicted reduction is not finite",
                        });
                    }
                    return Ok(LmCandidate {
                        delta,
                        predicted_reduction,
                        damping: self.damping,
                    });
                }
                Err(error @ OptimError::Numerical { .. }) => {
                    if attempts >= self.config.max_damping_retries {
                        return Err(error);
                    }
                    let escalated =
                        (self.damping * self.config.lambda_factor).min(self.config.lambda_max);
                    if escalated <= self.damping {
                        return Err(error);
                    }
                    self.damping = escalated;
                    attempts += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Applies the trust-region accept/reject rule and updates the damping.
    ///
    /// The candidate is accepted when its trust ratio is finite and at least
    /// `rho_min`. Accepted steps set `lambda = clamp(lambda / lambda_factor)`;
    /// rejected steps set `lambda = clamp(lambda * lambda_factor)`.
    pub fn decide(
        &mut self,
        current_cost: f32,
        candidate_cost: f32,
        predicted_reduction: f32,
    ) -> Result<LmDecision, OptimError> {
        for (field, value) in [
            ("lm current cost", current_cost),
            ("lm candidate cost", candidate_cost),
            ("lm predicted reduction", predicted_reduction),
        ] {
            if !value.is_finite() {
                return Err(OptimError::NonFinite { field, value });
            }
        }
        let actual_reduction = current_cost - candidate_cost;
        let trust_ratio = actual_reduction / (predicted_reduction + TRUST_RATIO_EPSILON);
        let accepted = trust_ratio.is_finite() && trust_ratio >= self.config.rho_min;
        if accepted {
            self.damping = (self.damping / self.config.lambda_factor).max(self.config.lambda_min);
            self.accepted_steps += 1;
        } else {
            self.damping = (self.damping * self.config.lambda_factor).min(self.config.lambda_max);
            self.rejected_steps += 1;
        }
        Ok(LmDecision {
            accepted,
            trust_ratio,
            damping: self.damping,
        })
    }

    /// Minimize with caller-owned buffers; no heap allocation after warmup.
    pub fn minimize_with_workspace(
        &mut self,
        objective: &mut dyn LeastSquaresObjective,
        position: &mut [f32],
        workspace: &mut LmWorkspace,
    ) -> Result<LmResult, OptimError> {
        let dim = position.len();
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "lm dimension",
                expected: 1,
                found: 0,
            });
        }
        let residual_count = objective.residual_count(dim);
        if residual_count == 0 {
            return Err(OptimError::Shape {
                what: "lm residual count",
                expected: 1,
                found: 0,
            });
        }
        workspace.resize(dim, residual_count);
        let LmWorkspace {
            system,
            cholesky,
            intermediate,
            delta,
            residual,
            jacobian,
            trial,
            trial_residual,
            trial_jacobian,
        } = &mut *workspace;
        let mut cost = objective.residual_and_jacobian(position, residual, jacobian)?;
        check_finite(cost, residual, jacobian)?;
        let mut converged = infinity_norm(residual) <= self.config.residual_tolerance;
        let mut iterations = 0;
        while iterations < self.config.max_iters && !converged {
            system.form_into(jacobian, residual, dim)?;
            let mut damping_attempts = 0u32;
            let predicted_reduction = loop {
                match system.solve_into(self.damping, cholesky, intermediate, delta) {
                    Ok(()) => {
                        let reduction = delta
                            .iter()
                            .zip(system.gradient())
                            .map(|(&step, &gradient)| step * (self.damping * step - gradient))
                            .sum::<f32>();
                        let predicted = 0.5 * reduction;
                        if !predicted.is_finite() {
                            return Err(OptimError::Numerical {
                                what: "levenberg-marquardt predicted reduction is not finite",
                            });
                        }
                        break predicted;
                    }
                    Err(error @ OptimError::Numerical { .. }) => {
                        if damping_attempts >= self.config.max_damping_retries {
                            return Err(error);
                        }
                        damping_attempts += 1;
                        let escalated =
                            (self.damping * self.config.lambda_factor).min(self.config.lambda_max);
                        if escalated <= self.damping {
                            return Err(error);
                        }
                        self.damping = escalated;
                    }
                    Err(error) => return Err(error),
                }
            };
            for (value, (position_value, step)) in
                trial.iter_mut().zip(position.iter().zip(delta.iter()))
            {
                *value = position_value + step;
            }
            let trial_cost =
                objective.residual_and_jacobian(trial, trial_residual, trial_jacobian)?;
            check_finite(trial_cost, trial_residual, trial_jacobian)?;
            let decision = self.decide(cost, trial_cost, predicted_reduction)?;
            iterations += 1;
            if decision.accepted {
                position.copy_from_slice(trial);
                residual.copy_from_slice(trial_residual);
                jacobian.copy_from_slice(trial_jacobian);
                cost = trial_cost;
                converged = infinity_norm(residual) <= self.config.residual_tolerance;
            } else if self.damping >= self.config.lambda_max {
                break;
            }
        }
        Ok(LmResult {
            iterations,
            accepted_steps: self.accepted_steps,
            rejected_steps: self.rejected_steps,
            cost,
            residual_norm: infinity_norm(residual),
            converged,
            damping: self.damping,
        })
    }

    /// Minimizes `objective` from `position`, which is updated in place.
    pub fn minimize(
        &mut self,
        objective: &mut dyn LeastSquaresObjective,
        position: &mut [f32],
    ) -> Result<LmResult, OptimError> {
        let dim = position.len();
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "lm dimension",
                expected: 1,
                found: 0,
            });
        }
        let residual_count = objective.residual_count(dim);
        if residual_count == 0 {
            return Err(OptimError::Shape {
                what: "lm residual count",
                expected: 1,
                found: 0,
            });
        }

        let mut residual = vec![0.0f32; residual_count];
        let mut jacobian = vec![0.0f32; residual_count * dim];
        let mut cost = objective.residual_and_jacobian(position, &mut residual, &mut jacobian)?;
        check_finite(cost, &residual, &jacobian)?;

        let mut converged = infinity_norm(&residual) <= self.config.residual_tolerance;
        let mut iterations = 0;
        let mut trial = position.to_vec();
        let mut trial_residual = vec![0.0f32; residual_count];
        let mut trial_jacobian = vec![0.0f32; residual_count * dim];
        while iterations < self.config.max_iters && !converged {
            let candidate = self.candidate(&jacobian, &residual, dim)?;
            for (value, (position_value, delta)) in trial
                .iter_mut()
                .zip(position.iter().zip(candidate.delta.iter()))
            {
                *value = position_value + delta;
            }
            let trial_cost = objective.residual_and_jacobian(
                &trial,
                &mut trial_residual,
                &mut trial_jacobian,
            )?;
            check_finite(trial_cost, &trial_residual, &trial_jacobian)?;
            let decision = self.decide(cost, trial_cost, candidate.predicted_reduction)?;
            iterations += 1;
            if decision.accepted {
                position.copy_from_slice(&trial);
                residual.copy_from_slice(&trial_residual);
                jacobian.copy_from_slice(&trial_jacobian);
                cost = trial_cost;
                converged = infinity_norm(&residual) <= self.config.residual_tolerance;
            } else if self.damping >= self.config.lambda_max {
                break;
            }
        }

        Ok(LmResult {
            iterations,
            accepted_steps: self.accepted_steps,
            rejected_steps: self.rejected_steps,
            cost,
            residual_norm: infinity_norm(&residual),
            converged,
            damping: self.damping,
        })
    }
}

fn infinity_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |maximum, value| maximum.max(value.abs()))
}

fn check_finite(cost: f32, residual: &[f32], jacobian: &[f32]) -> Result<(), OptimError> {
    if !cost.is_finite() {
        return Err(OptimError::NonFinite {
            field: "lm cost",
            value: cost,
        });
    }
    if let Some(&value) = residual.iter().find(|value| !value.is_finite()) {
        return Err(OptimError::NonFinite {
            field: "lm residual",
            value,
        });
    }
    match jacobian.iter().find(|value| !value.is_finite()) {
        Some(&value) => Err(OptimError::NonFinite {
            field: "lm jacobian",
            value,
        }),
        None => Ok(()),
    }
}
