// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! L-BFGS with bounded circular history and two limited-memory step forms.
//!
//! [`LbfgsHistory`] stores at most `capacity` curvature pairs `(s, y)` in a
//! circular ring, matching the Python `QuasiNewtonBuffers` and the fused CUDA
//! history: `head` is the next insertion slot, a pair is stored only when its
//! curvature `s . y` and reciprocal are finite and positive, and a full ring
//! overwrites its oldest pair.
//!
//! [`LbfgsHistory::direction`] applies the two-loop recursion,
//! [`LbfgsHistory::direction_with`] selects it or the vector-free recurrence,
//! and [`LbfgsHistory::direction_compact`] applies the compact
//! inverse-Hessian form built from the upper-triangular `R` matrix, its
//! inverse, and the history Gram matrix. The initial inverse-Hessian scale is
//! geometric by default, `sqrt(s^T s / y^T y)` of the newest pair, and falls
//! back to `epsilon` when no valid pair is stored; the direction is `-H g`.
//!
//! [`Lbfgs`] drives the iteration: it evaluates the objective, asks its
//! [`LineSearch`] for the next point, converts the accepted displacement into
//! a curvature pair, and stops on the gradient tolerance, an optional relative
//! cost tolerance, the iteration budget, or a line search that cannot improve
//! the cost.

use crate::error::OptimError;
use crate::line_search::{
    LineSearch, LineSearchContext, LineSearchOutcome, LineSearchStatus, LineSearchStrategy,
    LineSearchWorkspace, Objective,
};

/// Largest history the Python and CUDA L-BFGS configurations accept.
pub const MAX_HISTORY: usize = 128;

/// Limited-memory inverse-Hessian application used for the search direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LbfgsStep {
    /// Two-loop recursion over the stored pairs, newest to oldest then back.
    #[default]
    TwoLoop,
    /// Two-loop recurrence with the history inner products cached up front, so
    /// no per-pair vector reduction sits in the recurrence.
    VectorFree,
    /// Compact inverse-Hessian form from the triangular `R` factor and the
    /// history Gram matrix.
    Compact,
}

/// Configuration for [`Lbfgs`].
///
/// Defaults mirror the Python `LBFGSOptCfg`: history 7, `epsilon` 0.01,
/// geometric scaling, two-loop step, and 100 iterations.
#[derive(Debug, Clone)]
pub struct LbfgsConfig {
    /// Number of curvature pairs retained, in `1..=128`.
    pub history: usize,
    /// Iteration budget.
    pub max_iters: usize,
    /// Initial inverse-Hessian scale when no valid pair is stored.
    pub epsilon: f32,
    /// Scale applied to the steepest-descent direction when the history is
    /// empty.
    pub initial_step_scale: f32,
    /// Stop when the largest absolute gradient component is at most this.
    pub gradient_tolerance: f32,
    /// Stop when an accepted step reduces the cost by at most this fraction of
    /// the previous cost. Zero disables the test.
    pub relative_cost_tolerance: f32,
    /// Use `sqrt(s^T s / y^T y)` instead of `s^T y / y^T y` for the initial
    /// inverse-Hessian scale.
    pub use_geometric_scaling: bool,
    /// Step form applied to the stored history.
    pub step: LbfgsStep,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            history: 7,
            max_iters: 100,
            epsilon: 0.01,
            initial_step_scale: 0.1,
            gradient_tolerance: 1.0e-6,
            relative_cost_tolerance: 0.0,
            use_geometric_scaling: true,
            step: LbfgsStep::TwoLoop,
        }
    }
}

impl LbfgsConfig {
    /// Validates the numeric configuration and the history bound.
    pub fn validate(&self) -> Result<(), OptimError> {
        if !(1..=MAX_HISTORY).contains(&self.history) {
            return Err(OptimError::Config {
                field: "lbfgs history",
                requirement: "in 1..=128",
                value: self.history as f32,
            });
        }
        if self.max_iters == 0 {
            return Err(OptimError::Config {
                field: "lbfgs max_iters",
                requirement: "positive",
                value: 0.0,
            });
        }
        for (field, value, requirement) in [
            ("lbfgs epsilon", self.epsilon, "positive and finite"),
            (
                "lbfgs initial_step_scale",
                self.initial_step_scale,
                "positive and finite",
            ),
            (
                "lbfgs gradient_tolerance",
                self.gradient_tolerance,
                "positive and finite",
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(OptimError::Config {
                    field,
                    requirement,
                    value,
                });
            }
        }
        if !self.relative_cost_tolerance.is_finite() || self.relative_cost_tolerance < 0.0 {
            return Err(OptimError::Config {
                field: "lbfgs relative_cost_tolerance",
                requirement: "non-negative and finite",
                value: self.relative_cost_tolerance,
            });
        }
        Ok(())
    }
}

/// Bounded circular storage for the `(s, y)` curvature pairs of L-BFGS.
#[derive(Debug, Clone)]
pub struct LbfgsHistory {
    dim: usize,
    capacity: usize,
    geometric: bool,
    epsilon: f32,
    s: Vec<f32>,
    y: Vec<f32>,
    rho: Vec<f32>,
    head: usize,
    count: usize,
}

impl LbfgsHistory {
    /// Creates a history with geometric scaling and `epsilon = 0.01`.
    pub fn new(dim: usize, capacity: usize) -> Result<Self, OptimError> {
        Self::with_scaling(dim, capacity, true, 0.01)
    }

    /// Creates a history with the supplied scaling policy.
    pub fn with_scaling(
        dim: usize,
        capacity: usize,
        geometric: bool,
        epsilon: f32,
    ) -> Result<Self, OptimError> {
        if dim == 0 {
            return Err(OptimError::Shape {
                what: "lbfgs dimension",
                expected: 1,
                found: 0,
            });
        }
        if !(1..=MAX_HISTORY).contains(&capacity) {
            return Err(OptimError::Config {
                field: "lbfgs history",
                requirement: "in 1..=128",
                value: capacity as f32,
            });
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(OptimError::Config {
                field: "lbfgs epsilon",
                requirement: "positive and finite",
                value: epsilon,
            });
        }
        Ok(Self {
            dim,
            capacity,
            geometric,
            epsilon,
            s: vec![0.0; capacity * dim],
            y: vec![0.0; capacity * dim],
            rho: vec![0.0; capacity],
            head: 0,
            count: 0,
        })
    }

    /// Dimension of every stored vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum number of retained pairs.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of retained pairs.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether no pair is retained.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Drops every retained pair and resets the ring.
    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    /// Retained pair `index`, counted from the oldest active pair.
    ///
    /// # Panics
    ///
    /// Panics when `index` is not below [`Self::len`].
    pub fn pair(&self, index: usize) -> (&[f32], &[f32]) {
        assert!(
            index < self.count,
            "pair index {index} is outside the {} retained pairs",
            self.count
        );
        let slot = self.slot(index);
        let start = slot * self.dim;
        (
            &self.s[start..start + self.dim],
            &self.y[start..start + self.dim],
        )
    }

    /// Stores `(s, y)` as the newest pair when its curvature is finite and
    /// positive; returns whether the pair was stored.
    pub fn push_pair(&mut self, s: &[f32], y: &[f32]) -> Result<bool, OptimError> {
        self.check_pair_lengths(s, y)?;
        for &value in s.iter().chain(y.iter()) {
            if !value.is_finite() {
                return Err(OptimError::NonFinite {
                    field: "history pair",
                    value,
                });
            }
        }
        let curvature = dot(s, y);
        let rho = 1.0 / curvature;
        let valid = curvature > 0.0 && curvature.is_finite() && rho > 0.0 && rho.is_finite();
        if valid {
            let start = self.head * self.dim;
            self.s[start..start + self.dim].copy_from_slice(s);
            self.y[start..start + self.dim].copy_from_slice(y);
            self.rho[self.head] = rho;
            self.head = (self.head + 1) % self.capacity;
            self.count = (self.count + 1).min(self.capacity);
        }
        Ok(valid)
    }

    /// Initial inverse-Hessian scale from the newest pair, or `epsilon` when
    /// the history is empty or the scale is not finite and positive.
    pub fn gamma(&self) -> f32 {
        if self.count == 0 {
            return self.epsilon;
        }
        let (s, y) = self.pair(self.count - 1);
        let scale = if self.geometric {
            (dot(s, s) / dot(y, y)).sqrt()
        } else {
            dot(s, y) / dot(y, y)
        };
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            self.epsilon
        }
    }

    /// Two-loop inverse-Hessian direction `-H g` over the retained history.
    pub fn direction(&self, gradient: &[f32]) -> Result<Vec<f32>, OptimError> {
        self.direction_with(LbfgsStep::TwoLoop, gradient)
    }

    /// Inverse-Hessian direction `-H g` using the selected step form.
    pub fn direction_with(
        &self,
        step: LbfgsStep,
        gradient: &[f32],
    ) -> Result<Vec<f32>, OptimError> {
        if gradient.len() != self.dim {
            return Err(OptimError::Shape {
                what: "gradient",
                expected: self.dim,
                found: gradient.len(),
            });
        }
        if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "gradient",
                value,
            });
        }
        let direction = if self.count == 0 {
            gradient.iter().map(|value| -self.epsilon * value).collect()
        } else {
            match step {
                LbfgsStep::TwoLoop => self.direction_two_loop(gradient),
                LbfgsStep::VectorFree => self.direction_vector_free(gradient),
                LbfgsStep::Compact => self.direction_compact(gradient)?,
            }
        };
        if let Some(&value) = direction.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "direction",
                value,
            });
        }
        Ok(direction)
    }

    /// Compact inverse-Hessian direction built from the `R` factor.
    ///
    /// With pairs in chronological order, `R` is upper triangular with
    /// `R_ij = s_i . y_j` for `i <= j`, `D = diag(R)`, and `Ir = R^-1`, the
    /// two-loop coefficients are `alpha = Ir S^T g` and
    /// `c = Ir^T ((gamma Y^T Y + D) alpha - gamma Y^T g)`, giving
    /// `H g = gamma g - gamma Y alpha + S c`.
    pub fn direction_compact(&self, gradient: &[f32]) -> Result<Vec<f32>, OptimError> {
        if gradient.len() != self.dim {
            return Err(OptimError::Shape {
                what: "gradient",
                expected: self.dim,
                found: gradient.len(),
            });
        }
        if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "gradient",
                value,
            });
        }
        if self.count == 0 {
            return Ok(gradient.iter().map(|value| -self.epsilon * value).collect());
        }
        let m = self.count;
        let n = self.dim;
        let gamma = self.gamma();

        let mut r = vec![0.0f32; m * m];
        for i in 0..m {
            let (s_i, _) = self.pair(i);
            for j in i..m {
                let (_, y_j) = self.pair(j);
                r[i * m + j] = dot(s_i, y_j);
            }
        }
        let mut inverse_r = vec![0.0f32; m * m];
        for column in 0..m {
            for row in (0..=column).rev() {
                let mut value = if row == column { 1.0f32 } else { 0.0 };
                for k in (row + 1)..m {
                    value -= r[row * m + k] * inverse_r[k * m + column];
                }
                let diagonal = r[row * m + row];
                if !diagonal.is_finite() || diagonal <= 0.0 {
                    return Err(OptimError::Numerical {
                        what: "lbfgs compact step has a non-positive R diagonal",
                    });
                }
                inverse_r[row * m + column] = value / diagonal;
            }
        }

        let mut s_dot_g = vec![0.0f32; m];
        let mut y_dot_g = vec![0.0f32; m];
        for i in 0..m {
            let (s_i, y_i) = self.pair(i);
            s_dot_g[i] = dot(s_i, gradient);
            y_dot_g[i] = dot(y_i, gradient);
        }

        let mut alpha = vec![0.0f32; m];
        for (index, alpha_index) in alpha.iter_mut().enumerate() {
            let row = &inverse_r[index * m..index * m + m];
            *alpha_index = row.iter().zip(s_dot_g.iter()).map(|(a, b)| a * b).sum();
        }

        let mut middle_alpha = vec![0.0f32; m];
        for (index, ((middle_value, &alpha_index), &y_dot_g_index)) in middle_alpha
            .iter_mut()
            .zip(alpha.iter())
            .zip(y_dot_g.iter())
            .enumerate()
        {
            let y_i = self.pair(index).1;
            let mut value = 0.0f32;
            for (other, &alpha_other) in alpha.iter().enumerate() {
                value += gamma * dot(y_i, self.pair(other).1) * alpha_other;
            }
            let s_i = self.pair(index).0;
            *middle_value = value + dot(s_i, y_i) * alpha_index - gamma * y_dot_g_index;
        }

        let mut coefficient = vec![0.0f32; m];
        for (index, coefficient_index) in coefficient.iter_mut().enumerate() {
            let mut value = 0.0f32;
            for (row, &middle_value) in middle_alpha.iter().enumerate() {
                value += inverse_r[row * m + index] * middle_value;
            }
            *coefficient_index = value;
        }

        let mut direction: Vec<f32> = gradient.iter().map(|value| gamma * value).collect();
        for (index, (&coefficient_index, &alpha_index)) in
            coefficient.iter().zip(alpha.iter()).enumerate()
        {
            let (s_i, y_i) = self.pair(index);
            for j in 0..n {
                direction[j] += coefficient_index * s_i[j] - gamma * alpha_index * y_i[j];
            }
        }
        Ok(direction.iter().map(|value| -value).collect())
    }

    fn direction_two_loop(&self, gradient: &[f32]) -> Vec<f32> {
        let m = self.count;
        let n = self.dim;
        let mut q = gradient.to_vec();
        let mut alpha = vec![0.0f32; m];
        for k in 0..m {
            let logical = m - 1 - k;
            let (s, y) = self.pair(logical);
            let value = self.rho[self.slot(logical)] * dot(&q, s);
            alpha[logical] = value;
            for j in 0..n {
                q[j] -= value * y[j];
            }
        }
        let gamma = self.gamma();
        let mut r: Vec<f32> = q.iter().map(|value| gamma * value).collect();
        for (index, &alpha_index) in alpha.iter().enumerate() {
            let (s, y) = self.pair(index);
            let beta = self.rho[self.slot(index)] * dot(&r, y);
            let coefficient = alpha_index - beta;
            for j in 0..n {
                r[j] += coefficient * s[j];
            }
        }
        r.iter().map(|value| -value).collect()
    }

    fn direction_vector_free(&self, gradient: &[f32]) -> Vec<f32> {
        let m = self.count;
        let n = self.dim;
        let mut s_dot_g = vec![0.0f32; m];
        let mut y_dot_g = vec![0.0f32; m];
        let mut s_dot_y = vec![0.0f32; m * m];
        let mut y_dot_y = vec![0.0f32; m * m];
        for i in 0..m {
            let (s_i, y_i) = self.pair(i);
            s_dot_g[i] = dot(s_i, gradient);
            y_dot_g[i] = dot(y_i, gradient);
            for j in 0..m {
                let (_, y_j) = self.pair(j);
                s_dot_y[i * m + j] = dot(s_i, y_j);
                y_dot_y[i * m + j] = dot(y_i, y_j);
            }
        }

        let mut alpha = vec![0.0f32; m];
        for i in (0..m).rev() {
            let mut value = s_dot_g[i];
            for j in (i + 1)..m {
                value -= s_dot_y[i * m + j] * alpha[j];
            }
            alpha[i] = self.rho[self.slot(i)] * value;
        }

        let gamma = self.gamma();
        let mut y_dot_q = vec![0.0f32; m];
        for (index, y_dot_q_index) in y_dot_q.iter_mut().enumerate() {
            let mut value = y_dot_g[index];
            for (other, &alpha_other) in alpha.iter().enumerate() {
                value -= y_dot_y[index * m + other] * alpha_other;
            }
            *y_dot_q_index = value;
        }
        let mut q = gradient.to_vec();
        for (index, &alpha_index) in alpha.iter().enumerate() {
            let (_, y_i) = self.pair(index);
            for j in 0..n {
                q[j] -= alpha_index * y_i[j];
            }
        }

        let mut coefficient = vec![0.0f32; m];
        for (index, &alpha_index) in alpha.iter().enumerate() {
            let mut value = 0.0f32;
            for (other, &coefficient_other) in coefficient.iter().enumerate().take(index) {
                value += s_dot_y[other * m + index] * coefficient_other;
            }
            coefficient[index] =
                alpha_index - self.rho[self.slot(index)] * (gamma * y_dot_q[index] + value);
        }

        let mut r: Vec<f32> = q.iter().map(|value| gamma * value).collect();
        for (index, &coefficient_index) in coefficient.iter().enumerate() {
            let (s_i, _) = self.pair(index);
            for j in 0..n {
                r[j] += coefficient_index * s_i[j];
            }
        }
        r.iter().map(|value| -value).collect()
    }

    /// Two-loop direction written into caller-owned buffers.
    pub fn direction_two_loop_into(
        &self,
        gradient: &[f32],
        out: &mut [f32],
        q: &mut [f32],
        r: &mut [f32],
        alpha: &mut [f32],
    ) -> Result<(), OptimError> {
        if gradient.len() != self.dim
            || out.len() != self.dim
            || q.len() != self.dim
            || r.len() != self.dim
        {
            return Err(OptimError::Shape {
                what: "lbfgs direction buffers",
                expected: self.dim,
                found: gradient.len().max(out.len()).max(q.len()).max(r.len()),
            });
        }
        let m = self.count.min(alpha.len());
        q.copy_from_slice(gradient);
        alpha[..m].fill(0.0);
        for k in 0..m {
            let logical = m - 1 - k;
            let (s, y) = self.pair(logical);
            let value = self.rho[self.slot(logical)] * dot(q, s);
            alpha[logical] = value;
            for j in 0..self.dim {
                q[j] -= value * y[j];
            }
        }
        let gamma = self.gamma();
        for j in 0..self.dim {
            r[j] = gamma * q[j];
        }
        for (index, &value) in alpha.iter().enumerate().take(m) {
            let (s, y) = self.pair(index);
            let beta = self.rho[self.slot(index)] * dot(r, y);
            let coefficient = value - beta;
            for j in 0..self.dim {
                r[j] += coefficient * s[j];
            }
        }
        for j in 0..self.dim {
            out[j] = -r[j];
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "direction",
                value: f32::NAN,
            });
        }
        Ok(())
    }

    fn slot(&self, logical: usize) -> usize {
        let oldest = (self.head + self.capacity - self.count) % self.capacity;
        (oldest + logical) % self.capacity
    }

    fn check_pair_lengths(&self, s: &[f32], y: &[f32]) -> Result<(), OptimError> {
        for (what, vector) in [("history s", s), ("history y", y)] {
            if vector.len() != self.dim {
                return Err(OptimError::Shape {
                    what,
                    expected: self.dim,
                    found: vector.len(),
                });
            }
        }
        Ok(())
    }
}

/// Outcome of [`Lbfgs::minimize`].
#[derive(Debug, Clone, Copy)]
pub struct LbfgsResult {
    /// Iterations that advanced the iterate.
    pub iterations: usize,
    /// Cost at the final iterate.
    pub cost: f32,
    /// Largest absolute gradient component at the final iterate.
    pub gradient_norm: f32,
    /// Whether a convergence tolerance ended the solve.
    pub converged: bool,
}

/// Single-problem L-BFGS optimizer.
pub struct Lbfgs {
    config: LbfgsConfig,
    history: LbfgsHistory,
}

/// Reusable buffers of one L-BFGS minimization.
#[derive(Debug)]
pub struct LbfgsWorkspace {
    gradient: Vec<f32>,
    direction: Vec<f32>,
    displacement: Vec<f32>,
    gradient_change: Vec<f32>,
    q: Vec<f32>,
    r: Vec<f32>,
    alpha: Vec<f32>,
    line_search: LineSearchWorkspace,
}

impl LbfgsWorkspace {
    /// Allocate scratch for `dim` variables and the configured probe budget.
    pub fn new(
        dim: usize,
        history: usize,
        probe_dim: usize,
        probe_budget: usize,
    ) -> Result<Self, OptimError> {
        Ok(Self {
            gradient: vec![0.0; dim],
            direction: vec![0.0; dim],
            displacement: vec![0.0; dim],
            gradient_change: vec![0.0; dim],
            q: vec![0.0; dim],
            r: vec![0.0; dim],
            alpha: vec![0.0; history.max(1)],
            line_search: LineSearchWorkspace::new(probe_dim, probe_budget)?,
        })
    }
}

impl Lbfgs {
    /// Builds an optimizer for `dim`-dimensional iterates.
    pub fn new(config: LbfgsConfig, dim: usize) -> Result<Self, OptimError> {
        config.validate()?;
        let history = LbfgsHistory::with_scaling(
            dim,
            config.history,
            config.use_geometric_scaling,
            config.epsilon,
        )?;
        Ok(Self { config, history })
    }

    /// The validated configuration.
    pub fn config(&self) -> &LbfgsConfig {
        &self.config
    }

    /// The retained history.
    pub fn history(&self) -> &LbfgsHistory {
        &self.history
    }

    /// Dimension of the iterates.
    pub fn dim(&self) -> usize {
        self.history.dim()
    }

    /// Clears the curvature history.
    pub fn reset(&mut self) {
        self.history.clear();
    }

    /// Next search direction for `gradient` at `position`.
    ///
    /// With an empty history this is the steepest-descent direction scaled by
    /// `initial_step_scale`, matching the prepared initial state of the fused
    /// CUDA step; otherwise it is `-H g` from the configured step form.
    pub fn direction(&self, position: &[f32], gradient: &[f32]) -> Result<Vec<f32>, OptimError> {
        let dim = self.dim();
        if position.len() != dim {
            return Err(OptimError::Shape {
                what: "position",
                expected: dim,
                found: position.len(),
            });
        }
        if gradient.len() != dim {
            return Err(OptimError::Shape {
                what: "gradient",
                expected: dim,
                found: gradient.len(),
            });
        }
        if self.history.is_empty() {
            if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
                return Err(OptimError::NonFinite {
                    field: "gradient",
                    value,
                });
            }
            return Ok(gradient
                .iter()
                .map(|value| -self.config.initial_step_scale * value)
                .collect());
        }
        self.history.direction_with(self.config.step, gradient)
    }

    /// Compute a search direction into a caller-owned buffer.
    pub fn direction_into(
        &self,
        position: &[f32],
        gradient: &[f32],
        out: &mut [f32],
        q: &mut [f32],
        r: &mut [f32],
        alpha: &mut [f32],
    ) -> Result<(), OptimError> {
        let dim = self.dim();
        if position.len() != dim
            || gradient.len() != dim
            || out.len() != dim
            || q.len() != dim
            || r.len() != dim
        {
            return Err(OptimError::Shape {
                what: "lbfgs direction buffers",
                expected: dim,
                found: gradient.len().max(out.len()),
            });
        }
        if self.history.is_empty() {
            if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
                return Err(OptimError::NonFinite {
                    field: "gradient",
                    value,
                });
            }
            for (slot, &value) in out.iter_mut().zip(gradient) {
                *slot = -self.config.initial_step_scale * value;
            }
            return Ok(());
        }
        match self.config.step {
            LbfgsStep::TwoLoop => self
                .history
                .direction_two_loop_into(gradient, out, q, r, alpha),
            _ => {
                let direction = self.history.direction_with(self.config.step, gradient)?;
                out.copy_from_slice(&direction);
                Ok(())
            }
        }
    }

    /// Minimize with caller-owned buffers; no heap allocation after warmup.
    pub fn minimize_with_workspace(
        &mut self,
        objective: &mut dyn Objective,
        position: &mut [f32],
        line_search: &mut LineSearchStrategy,
        workspace: &mut LbfgsWorkspace,
    ) -> Result<LbfgsResult, OptimError> {
        let dim = self.dim();
        if position.len() != dim {
            return Err(OptimError::Shape {
                what: "position",
                expected: dim,
                found: position.len(),
            });
        }
        self.history.clear();
        let LbfgsWorkspace {
            gradient,
            direction,
            displacement,
            gradient_change,
            q,
            r,
            alpha,
            line_search: search_workspace,
        } = &mut *workspace;
        let mut cost = objective.value_and_gradient(position, gradient)?;
        check_finite_cost(cost)?;
        check_finite_gradient(gradient)?;
        let mut iterations = 0;
        let mut converged = false;
        let mut rejected_steps = 0;
        while iterations < self.config.max_iters {
            if infinity_norm(gradient) <= self.config.gradient_tolerance {
                converged = true;
                break;
            }
            self.direction_into(position, gradient, direction, q, r, alpha)?;
            let mut slope = dot(gradient, direction);
            if !slope.is_finite() || slope >= 0.0 {
                self.history.clear();
                self.direction_into(position, gradient, direction, q, r, alpha)?;
                slope = dot(gradient, direction);
            }
            if !slope.is_finite() || slope >= 0.0 {
                return Err(OptimError::Numerical {
                    what: "lbfgs search direction is not a descent direction",
                });
            }
            q.copy_from_slice(gradient);
            let step: LineSearchOutcome = line_search.search_into(
                objective,
                LineSearchContext {
                    position,
                    direction,
                    cost,
                    slope,
                },
                search_workspace,
                gradient,
            )?;
            check_finite_cost(step.cost)?;
            check_finite_gradient(gradient)?;
            if !step.alpha.is_finite() || step.alpha <= 0.0 || step.cost >= cost {
                self.history.clear();
                rejected_steps += 1;
                if rejected_steps > 2 {
                    return Err(OptimError::LineSearch {
                        what: "no step improved the cost within the line search budget",
                    });
                }
                continue;
            }
            rejected_steps = 0;
            for (value, direction_value) in displacement.iter_mut().zip(direction.iter()) {
                *value = step.alpha * direction_value;
            }
            for (value, displacement_value) in position.iter_mut().zip(displacement.iter()) {
                *value += displacement_value;
            }
            for index in 0..dim {
                gradient_change[index] = gradient[index] - q[index];
            }
            self.history.push_pair(displacement, gradient_change)?;
            let previous_cost = cost;
            cost = step.cost;
            iterations += 1;
            if self.config.relative_cost_tolerance > 0.0
                && previous_cost - cost <= self.config.relative_cost_tolerance * previous_cost.abs()
            {
                converged = true;
                break;
            }
        }
        Ok(LbfgsResult {
            iterations,
            cost,
            gradient_norm: infinity_norm(gradient),
            converged,
        })
    }

    /// Minimizes `objective` from `position`, which is updated in place.
    pub fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        position: &mut [f32],
        line_search: &mut dyn LineSearch,
    ) -> Result<LbfgsResult, OptimError> {
        let dim = self.dim();
        if position.len() != dim {
            return Err(OptimError::Shape {
                what: "position",
                expected: dim,
                found: position.len(),
            });
        }
        self.history.clear();

        let mut gradient = vec![0.0f32; dim];
        let mut cost = objective.value_and_gradient(position, &mut gradient)?;
        check_finite_cost(cost)?;
        check_finite_gradient(&gradient)?;

        let mut iterations = 0;
        let mut converged = false;
        let mut rejected_steps = 0;
        while iterations < self.config.max_iters {
            let gradient_norm = infinity_norm(&gradient);
            if gradient_norm <= self.config.gradient_tolerance {
                converged = true;
                break;
            }
            let mut direction = self.direction(position, &gradient)?;
            let mut slope = dot(&gradient, &direction);
            if !slope.is_finite() || slope >= 0.0 {
                self.history.clear();
                direction = self.direction(position, &gradient)?;
                slope = dot(&gradient, &direction);
            }
            if !slope.is_finite() || slope >= 0.0 {
                return Err(OptimError::Numerical {
                    what: "lbfgs search direction is not a descent direction",
                });
            }

            let step = line_search.search(
                objective,
                LineSearchContext {
                    position,
                    direction: &direction,
                    cost,
                    slope,
                },
            )?;
            if step.gradient.len() != dim {
                return Err(OptimError::Shape {
                    what: "line search gradient",
                    expected: dim,
                    found: step.gradient.len(),
                });
            }
            check_finite_cost(step.cost)?;
            check_finite_gradient(&step.gradient)?;

            if step.status == LineSearchStatus::Rejected
                || !step.alpha.is_finite()
                || step.alpha <= 0.0
                || !step.cost.is_finite()
                || step.cost >= cost
            {
                self.history.clear();
                rejected_steps += 1;
                if rejected_steps > 2 {
                    return Err(OptimError::LineSearch {
                        what: "no step improved the cost within the line search budget",
                    });
                }
                continue;
            }
            rejected_steps = 0;

            let mut displacement = vec![0.0f32; dim];
            for (value, direction_value) in displacement.iter_mut().zip(direction.iter()) {
                *value = step.alpha * direction_value;
            }
            for (value, displacement_value) in position.iter_mut().zip(displacement.iter()) {
                *value += displacement_value;
            }
            let mut gradient_change = vec![0.0f32; dim];
            for i in 0..dim {
                gradient_change[i] = step.gradient[i] - gradient[i];
            }
            self.history.push_pair(&displacement, &gradient_change)?;

            let previous_cost = cost;
            cost = step.cost;
            gradient.copy_from_slice(&step.gradient);
            iterations += 1;

            if self.config.relative_cost_tolerance > 0.0
                && previous_cost - cost <= self.config.relative_cost_tolerance * previous_cost.abs()
            {
                converged = true;
                break;
            }
        }

        Ok(LbfgsResult {
            iterations,
            cost,
            gradient_norm: infinity_norm(&gradient),
            converged,
        })
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn infinity_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |maximum, value| maximum.max(value.abs()))
}

fn check_finite_cost(cost: f32) -> Result<(), OptimError> {
    if cost.is_finite() {
        Ok(())
    } else {
        Err(OptimError::NonFinite {
            field: "cost",
            value: cost,
        })
    }
}

fn check_finite_gradient(gradient: &[f32]) -> Result<(), OptimError> {
    match gradient.iter().find(|value| !value.is_finite()) {
        Some(&value) => Err(OptimError::NonFinite {
            field: "gradient",
            value,
        }),
        None => Ok(()),
    }
}
