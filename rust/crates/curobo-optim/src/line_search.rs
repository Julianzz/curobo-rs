// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Line-search interface used by the gradient optimizers, the production
//! probe-fan strategies, and the deterministic test double the optimizer
//! goldens run against.
//!
//! An optimizer owns one [`LineSearch`] instance and calls it once per
//! iteration with the current iterate, the search direction, the current cost,
//! and the directional derivative. The line search reports the accepted step
//! scale together with the cost and gradient at that point, so the optimizer
//! never re-evaluates the objective itself.
//!
//! [`LineSearchStrategy`] is the production strategy: it evaluates the
//! configured positive probe fan, one backtracking round at a time, and applies
//! the greedy, Armijo, Wolfe, strong Wolfe, approximate Wolfe, or approximate
//! strong Wolfe rule of the Python `LineSearchStrategy` family. Its work is
//! bounded by `scales.len() * (backtrack_rounds + 1)` objective evaluations,
//! and a fan that finds no acceptable probe reports
//! [`OptimError::LineSearch`] instead of looping or advancing a
//! non-improving point.
//!
//! [`BacktrackingTestDouble`] walks a fixed halving lattice from scale 1 and
//! accepts the first point that satisfies the Armijo decrease and the weak
//! Wolfe curvature condition. It holds no per-problem state and performs no
//! adaptive interpolation, so a golden run is reproducible from its inputs
//! alone.

use crate::error::OptimError;

/// A differentiable objective evaluated in `f32`.
pub trait Objective {
    /// Returns the cost at `position` and writes its gradient into `gradient`.
    ///
    /// `gradient` always has the length of `position`. Implementations report
    /// non-finite results as [`OptimError::NonFinite`] instead of returning
    /// them.
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError>;
}

/// The iterate a line search starts from.
#[derive(Debug, Clone, Copy)]
pub struct LineSearchContext<'a> {
    /// Current iterate, in the objective's ordering.
    pub position: &'a [f32],
    /// Search direction applied to `position`.
    pub direction: &'a [f32],
    /// Cost at `position`.
    pub cost: f32,
    /// Directional derivative `gradient . direction` at `position`; negative
    /// for a descent direction.
    pub slope: f32,
}

/// Whether a line search produced a usable point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineSearchStatus {
    /// The returned point improves the cost and can advance the iterate.
    Accepted,
    /// No point along the direction satisfied the acceptance test.
    Rejected,
}

/// The point a line search selected along the search direction.
#[derive(Debug, Clone)]
pub struct LineSearchStep {
    /// Step scale such that the point is `position + alpha * direction`.
    pub alpha: f32,
    /// Cost at the selected point.
    pub cost: f32,
    /// Gradient at the selected point.
    pub gradient: Vec<f32>,
    /// Whether the point can advance the iterate.
    pub status: LineSearchStatus,
}

/// Selects a step scale along an optimizer's search direction.
pub trait LineSearch {
    /// Evaluates candidate points along `context.direction` and returns the
    /// selected one.
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<LineSearchStep, OptimError>;
}

/// Deterministic backtracking line search for optimizer tests.
///
/// Candidate scales are `1, 1/2, 1/4, ...` up to `max_backtracks` halvings.
/// The first candidate satisfying the Armijo decrease
/// `c <= cost + c_1 * alpha * slope` and the weak Wolfe curvature condition
/// `gradient . direction >= c_2 * slope` is selected; if only an Armijo
/// candidate exists, the first of those is selected. When no candidate passes
/// the Armijo decrease the step is [`LineSearchStatus::Rejected`] with scale 0.
///
/// This is a test double, not the production strategy: it evaluates one scale
/// at a time on a fixed lattice and keeps no state.
#[derive(Debug, Clone, Copy)]
pub struct BacktrackingTestDouble {
    c_1: f32,
    c_2: f32,
    max_backtracks: u32,
}

impl Default for BacktrackingTestDouble {
    fn default() -> Self {
        Self {
            c_1: 1.0e-4,
            c_2: 0.9,
            max_backtracks: 24,
        }
    }
}

impl BacktrackingTestDouble {
    /// Builds a double with the supplied Armijo constant `c_1`, curvature
    /// constant `c_2`, and backtrack budget.
    pub fn new(c_1: f32, c_2: f32, max_backtracks: u32) -> Result<Self, OptimError> {
        for (field, value) in [("line search c_1", c_1), ("line search c_2", c_2)] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "in (0, 1)",
                    value,
                });
            }
        }
        if max_backtracks == 0 {
            return Err(OptimError::Config {
                field: "line search backtrack budget",
                requirement: "positive",
                value: 0.0,
            });
        }
        Ok(Self {
            c_1,
            c_2,
            max_backtracks,
        })
    }
}

impl LineSearch for BacktrackingTestDouble {
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<LineSearchStep, OptimError> {
        let dim = context.position.len();
        if context.direction.len() != dim {
            return Err(OptimError::Shape {
                what: "line search direction",
                expected: dim,
                found: context.direction.len(),
            });
        }
        if !context.cost.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search cost",
                value: context.cost,
            });
        }
        if !context.slope.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search slope",
                value: context.slope,
            });
        }
        if context.slope >= 0.0 {
            return Err(OptimError::Numerical {
                what: "line search requires a descent direction",
            });
        }

        let mut candidate = vec![0.0f32; dim];
        let mut scale = 1.0f32;
        let mut armijo_fallback: Option<LineSearchStep> = None;
        for _ in 0..=self.max_backtracks {
            for (value, (position, direction)) in candidate
                .iter_mut()
                .zip(context.position.iter().zip(context.direction.iter()))
            {
                *value = position + scale * direction;
            }
            let mut gradient = vec![0.0f32; dim];
            let cost = objective.value_and_gradient(&candidate, &mut gradient)?;
            let armijo = cost.is_finite()
                && cost <= context.cost + self.c_1 * scale * context.slope
                && gradient.iter().all(|value| value.is_finite());
            if armijo {
                let curvature = gradient
                    .iter()
                    .zip(context.direction.iter())
                    .map(|(g, d)| g * d)
                    .sum::<f32>();
                let step = LineSearchStep {
                    alpha: scale,
                    cost,
                    gradient,
                    status: LineSearchStatus::Accepted,
                };
                if curvature >= self.c_2 * context.slope {
                    return Ok(step);
                }
                if armijo_fallback.is_none() {
                    armijo_fallback = Some(step);
                }
            }
            scale *= 0.5;
        }
        if let Some(step) = armijo_fallback {
            return Ok(step);
        }

        let mut gradient = vec![0.0f32; dim];
        let cost = objective.value_and_gradient(context.position, &mut gradient)?;
        Ok(LineSearchStep {
            alpha: 0.0,
            cost,
            gradient,
            status: LineSearchStatus::Rejected,
        })
    }
}

/// Acceptance rule a production [`LineSearchStrategy`] applies to its probe
/// fan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineSearchType {
    /// Select the lowest-cost probe that improves on the current cost.
    Greedy,
    /// Select the largest probe satisfying the Armijo decrease.
    Armijo,
    /// Select the largest probe satisfying Armijo and weak Wolfe curvature,
    /// falling back to the largest Armijo probe.
    Wolfe,
    /// Select the largest probe satisfying Armijo and strong Wolfe curvature;
    /// no fallback.
    StrongWolfe,
    /// Weak Wolfe with the Python `approx_wolfe` fallbacks: largest Wolfe
    /// probe, then largest Armijo probe, then the second configured scale when
    /// it still improves the cost.
    #[default]
    ApproxWolfe,
    /// Strong Wolfe with the same fallbacks as [`LineSearchType::ApproxWolfe`].
    ApproxStrongWolfe,
}

/// Configuration for the production [`LineSearchStrategy`].
///
/// Defaults mirror the Python `LineSearchContext` and the conjugate-gradient
/// configuration: probe fan `[0.1, 0.3, 0.7, 1.0]`, `c_1 = 1e-5`,
/// `c_2 = 0.9`, and no backtracking rounds.
#[derive(Debug, Clone)]
pub struct LineSearchConfig {
    /// Acceptance rule applied to the evaluated probes.
    pub strategy: LineSearchType,
    /// Positive, strictly ascending probe scales.
    pub scales: Vec<f32>,
    /// Armijo sufficient-decrease constant, in `(0, 1)`.
    pub c_1: f32,
    /// Curvature constant, in `(c_1, 1)`.
    pub c_2: f32,
    /// Extra fans, each one [`Self::backtrack_factor`] smaller than the last,
    /// evaluated when the base fan finds no acceptable probe.
    pub backtrack_rounds: u32,
    /// Multiplier applied to the fan between backtracking rounds.
    pub backtrack_factor: f32,
}

/// Largest number of backtracking rounds a strategy accepts.
pub const MAX_BACKTRACK_ROUNDS: u32 = 64;

impl Default for LineSearchConfig {
    fn default() -> Self {
        Self {
            strategy: LineSearchType::ApproxWolfe,
            scales: vec![0.1, 0.3, 0.7, 1.0],
            c_1: 1.0e-5,
            c_2: 0.9,
            backtrack_rounds: 0,
            backtrack_factor: 0.1,
        }
    }
}

impl LineSearchConfig {
    /// Validates the constants, the probe fan, and the backtrack budget.
    pub fn validate(&self) -> Result<(), OptimError> {
        if self.scales.is_empty() {
            return Err(OptimError::Config {
                field: "line search scales",
                requirement: "non-empty",
                value: 0.0,
            });
        }
        for (index, &scale) in self.scales.iter().enumerate() {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(OptimError::Config {
                    field: "line search scale",
                    requirement: "positive and finite",
                    value: scale,
                });
            }
            if index > 0 && scale <= self.scales[index - 1] {
                return Err(OptimError::Config {
                    field: "line search scale",
                    requirement: "strictly ascending",
                    value: scale,
                });
            }
        }
        for (field, value) in [("line search c_1", self.c_1), ("line search c_2", self.c_2)] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(OptimError::Config {
                    field,
                    requirement: "in (0, 1)",
                    value,
                });
            }
        }
        if self.c_1 >= self.c_2 {
            return Err(OptimError::Config {
                field: "line search c_1",
                requirement: "below c_2",
                value: self.c_1,
            });
        }
        if !self.backtrack_factor.is_finite()
            || self.backtrack_factor <= 0.0
            || self.backtrack_factor >= 1.0
        {
            return Err(OptimError::Config {
                field: "line search backtrack factor",
                requirement: "in (0, 1)",
                value: self.backtrack_factor,
            });
        }
        if self.backtrack_rounds > MAX_BACKTRACK_ROUNDS {
            return Err(OptimError::Config {
                field: "line search backtrack rounds",
                requirement: "at most 64",
                value: self.backtrack_rounds as f32,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Probe {
    alpha: f32,
    cost: f32,
    gradient: Vec<f32>,
    armijo: bool,
    weak_wolfe: bool,
    strong_wolfe: bool,
}

/// Reusable probe storage of one line search.
#[derive(Debug)]
pub struct LineSearchWorkspace {
    probes: Vec<Probe>,
    candidate: Vec<f32>,
}

impl LineSearchWorkspace {
    /// Allocate scratch for `dim`-dimensional probes.
    pub fn new(dim: usize, budget: usize) -> Result<Self, OptimError> {
        if dim == 0 || budget == 0 {
            return Err(OptimError::Shape {
                what: "line search workspace",
                expected: 1,
                found: dim.min(budget),
            });
        }
        Ok(Self {
            probes: (0..budget)
                .map(|_| Probe {
                    alpha: 0.0,
                    cost: 0.0,
                    gradient: vec![0.0; dim],
                    armijo: false,
                    weak_wolfe: false,
                    strong_wolfe: false,
                })
                .collect(),
            candidate: vec![0.0; dim],
        })
    }

    fn ensure(&mut self, dim: usize, budget: usize) {
        if self.candidate.len() != dim {
            self.candidate.resize(dim, 0.0);
        }
        if self.probes.len() < budget {
            self.probes.resize_with(budget, || Probe {
                alpha: 0.0,
                cost: 0.0,
                gradient: vec![0.0; dim],
                armijo: false,
                weak_wolfe: false,
                strong_wolfe: false,
            });
        }
        for probe in &mut self.probes {
            probe.gradient.resize(dim, 0.0);
        }
    }
}

/// Result of a line search that writes its gradient into caller storage.
#[derive(Debug, Clone, Copy)]
pub struct LineSearchOutcome {
    /// Accepted step length.
    pub alpha: f32,
    /// Cost at the accepted step.
    pub cost: f32,
    /// Acceptance status.
    pub status: LineSearchStatus,
}

/// Production line-search strategy over a bounded positive probe fan.
///
/// Probes are evaluated round by round: the configured scales in the first
/// round, then each scale multiplied by `backtrack_factor`, up to
/// `backtrack_rounds` extra rounds. Every selected probe strictly improves the
/// cost, satisfying the [`LineSearch`] contract; when no probe does, the search
/// returns [`OptimError::LineSearch`] rather than advancing a non-improving
/// point (the Python strategies return the cached baseline in that case).
#[derive(Debug, Clone)]
pub struct LineSearchStrategy {
    config: LineSearchConfig,
}

impl LineSearchStrategy {
    /// Builds a strategy from a validated configuration.
    pub fn new(config: LineSearchConfig) -> Result<Self, OptimError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The validated configuration.
    pub fn config(&self) -> &LineSearchConfig {
        &self.config
    }

    /// Number of objective evaluations one search can perform.
    pub fn probe_budget(&self) -> usize {
        self.config.scales.len() * (self.config.backtrack_rounds as usize + 1)
    }

    fn evaluate_probes(
        &self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<Vec<Probe>, OptimError> {
        let dim = context.position.len();
        let mut probes = Vec::with_capacity(self.probe_budget());
        let mut candidate = vec![0.0f32; dim];
        let mut round_scale = 1.0f32;
        for _round in 0..=self.config.backtrack_rounds {
            for &scale in &self.config.scales {
                let alpha = scale * round_scale;
                for (value, (position, direction)) in candidate
                    .iter_mut()
                    .zip(context.position.iter().zip(context.direction.iter()))
                {
                    *value = position + alpha * direction;
                }
                let mut gradient = vec![0.0f32; dim];
                let cost = objective.value_and_gradient(&candidate, &mut gradient)?;
                if !cost.is_finite() {
                    return Err(OptimError::NonFinite {
                        field: "line search candidate cost",
                        value: cost,
                    });
                }
                if let Some(&value) = gradient.iter().find(|value| !value.is_finite()) {
                    return Err(OptimError::NonFinite {
                        field: "line search candidate gradient",
                        value,
                    });
                }
                let directional = gradient
                    .iter()
                    .zip(context.direction.iter())
                    .map(|(value, direction)| value * direction)
                    .sum::<f32>();
                let armijo = cost < context.cost
                    && cost <= context.cost + self.config.c_1 * alpha * context.slope;
                probes.push(Probe {
                    alpha,
                    cost,
                    gradient,
                    armijo,
                    weak_wolfe: directional >= self.config.c_2 * context.slope,
                    strong_wolfe: directional.abs() <= self.config.c_2 * context.slope.abs(),
                });
            }
            round_scale *= self.config.backtrack_factor;
        }
        Ok(probes)
    }

    fn evaluate_probes_into(
        &self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
        workspace: &mut LineSearchWorkspace,
    ) -> Result<usize, OptimError> {
        let dim = context.position.len();
        let budget = self.probe_budget();
        workspace.ensure(dim, budget);
        let LineSearchWorkspace { probes, candidate } = &mut *workspace;
        let mut used = 0;
        let mut round_scale = 1.0f32;
        for _round in 0..=self.config.backtrack_rounds {
            for &scale in &self.config.scales {
                let alpha = scale * round_scale;
                for (value, (position, direction)) in candidate
                    .iter_mut()
                    .zip(context.position.iter().zip(context.direction.iter()))
                {
                    *value = position + alpha * direction;
                }
                let probe = &mut probes[used];
                let cost = objective.value_and_gradient(candidate, &mut probe.gradient)?;
                if !cost.is_finite() {
                    return Err(OptimError::NonFinite {
                        field: "line search candidate cost",
                        value: cost,
                    });
                }
                if let Some(&value) = probe.gradient.iter().find(|value| !value.is_finite()) {
                    return Err(OptimError::NonFinite {
                        field: "line search candidate gradient",
                        value,
                    });
                }
                let directional = probe
                    .gradient
                    .iter()
                    .zip(context.direction.iter())
                    .map(|(value, direction)| value * direction)
                    .sum::<f32>();
                probe.alpha = alpha;
                probe.cost = cost;
                probe.armijo = cost < context.cost
                    && cost <= context.cost + self.config.c_1 * alpha * context.slope;
                probe.weak_wolfe = directional >= self.config.c_2 * context.slope;
                probe.strong_wolfe = directional.abs() <= self.config.c_2 * context.slope.abs();
                used += 1;
            }
            round_scale *= self.config.backtrack_factor;
        }
        Ok(used)
    }

    fn largest_index_where(probes: &[Probe], predicate: impl Fn(&Probe) -> bool) -> Option<usize> {
        probes
            .iter()
            .enumerate()
            .filter(|(_, probe)| predicate(probe))
            .max_by(|left, right| left.1.alpha.total_cmp(&right.1.alpha))
            .map(|(index, _)| index)
    }

    fn cheapest_index(probes: &[Probe], baseline_cost: f32) -> Option<usize> {
        probes
            .iter()
            .enumerate()
            .filter(|(_, probe)| probe.cost < baseline_cost)
            .min_by(|left, right| left.1.cost.total_cmp(&right.1.cost))
            .map(|(index, _)| index)
    }

    fn select_index(&self, probes: &[Probe], context: LineSearchContext<'_>) -> Option<usize> {
        let wolfe = |probe: &Probe| probe.armijo && probe.weak_wolfe;
        let strong_wolfe = |probe: &Probe| probe.armijo && probe.strong_wolfe;
        let armijo = |probe: &Probe| probe.armijo;
        let approximate = || {
            Self::largest_index_where(probes, wolfe)
                .or_else(|| Self::largest_index_where(probes, armijo))
        };
        match self.config.strategy {
            LineSearchType::Greedy => Self::cheapest_index(probes, context.cost),
            LineSearchType::Armijo => Self::largest_index_where(probes, armijo),
            LineSearchType::Wolfe => approximate(),
            LineSearchType::StrongWolfe => Self::largest_index_where(probes, strong_wolfe),
            LineSearchType::ApproxWolfe => approximate(),
            LineSearchType::ApproxStrongWolfe => Self::largest_index_where(probes, strong_wolfe)
                .or_else(|| Self::largest_index_where(probes, armijo)),
        }
    }

    fn fallback_index(&self, probes: &[Probe], baseline_cost: f32) -> Option<usize> {
        let index = self.config.scales.len().min(2).saturating_sub(1);
        probes
            .get(index)
            .filter(|probe| probe.cost < baseline_cost)
            .map(|_| index)
    }

    fn largest_where(probes: &[Probe], predicate: impl Fn(&Probe) -> bool) -> Option<Probe> {
        probes
            .iter()
            .filter(|probe| predicate(probe))
            .max_by(|left, right| left.alpha.total_cmp(&right.alpha))
            .cloned()
    }

    fn cheapest(probes: &[Probe], baseline_cost: f32) -> Option<Probe> {
        probes
            .iter()
            .filter(|probe| probe.cost < baseline_cost)
            .min_by(|left, right| left.cost.total_cmp(&right.cost))
            .cloned()
    }

    fn select(&self, probes: &[Probe], context: LineSearchContext<'_>) -> Option<Probe> {
        let wolfe = |probe: &Probe| probe.armijo && probe.weak_wolfe;
        let strong_wolfe = |probe: &Probe| probe.armijo && probe.strong_wolfe;
        let armijo = |probe: &Probe| probe.armijo;
        let approximate =
            || Self::largest_where(probes, wolfe).or_else(|| Self::largest_where(probes, armijo));
        match self.config.strategy {
            LineSearchType::Greedy => Self::cheapest(probes, context.cost),
            LineSearchType::Armijo => Self::largest_where(probes, armijo),
            LineSearchType::Wolfe => approximate(),
            LineSearchType::StrongWolfe => Self::largest_where(probes, strong_wolfe),
            LineSearchType::ApproxWolfe => approximate(),
            LineSearchType::ApproxStrongWolfe => Self::largest_where(probes, strong_wolfe)
                .or_else(|| Self::largest_where(probes, armijo)),
        }
    }

    fn approximate_fallback(&self, probes: &[Probe], baseline_cost: f32) -> Option<Probe> {
        let index = self.config.scales.len().min(2).saturating_sub(1);
        probes
            .get(index)
            .filter(|probe| probe.cost < baseline_cost)
            .cloned()
    }

    /// Search into reusable probe storage and write the selected gradient out.
    pub fn search_into(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
        workspace: &mut LineSearchWorkspace,
        out_gradient: &mut [f32],
    ) -> Result<LineSearchOutcome, OptimError> {
        let dim = context.position.len();
        if context.direction.len() != dim || out_gradient.len() != dim {
            return Err(OptimError::Shape {
                what: "line search buffers",
                expected: dim,
                found: context.direction.len().max(out_gradient.len()),
            });
        }
        if !context.cost.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search cost",
                value: context.cost,
            });
        }
        if !context.slope.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search slope",
                value: context.slope,
            });
        }
        if context.slope >= 0.0 {
            return Err(OptimError::Numerical {
                what: "line search requires a descent direction",
            });
        }
        let used = self.evaluate_probes_into(objective, context, workspace)?;
        let probes = &workspace.probes[..used];
        let selected = self
            .select_index(probes, context)
            .or_else(|| match self.config.strategy {
                LineSearchType::ApproxWolfe | LineSearchType::ApproxStrongWolfe => {
                    self.fallback_index(probes, context.cost)
                }
                _ => None,
            });
        match selected {
            Some(index) => {
                let probe = &probes[index];
                out_gradient.copy_from_slice(&probe.gradient);
                Ok(LineSearchOutcome {
                    alpha: probe.alpha,
                    cost: probe.cost,
                    status: LineSearchStatus::Accepted,
                })
            }
            None => Err(OptimError::LineSearch {
                what: "line search exhausted its probe budget without an acceptable step",
            }),
        }
    }
}

impl LineSearch for LineSearchStrategy {
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        context: LineSearchContext<'_>,
    ) -> Result<LineSearchStep, OptimError> {
        let dim = context.position.len();
        if context.direction.len() != dim {
            return Err(OptimError::Shape {
                what: "line search direction",
                expected: dim,
                found: context.direction.len(),
            });
        }
        if !context.cost.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search cost",
                value: context.cost,
            });
        }
        if !context.slope.is_finite() {
            return Err(OptimError::NonFinite {
                field: "line search slope",
                value: context.slope,
            });
        }
        if context.slope >= 0.0 {
            return Err(OptimError::Numerical {
                what: "line search requires a descent direction",
            });
        }

        let probes = self.evaluate_probes(objective, context)?;
        let selected = self
            .select(&probes, context)
            .or_else(|| match self.config.strategy {
                LineSearchType::ApproxWolfe | LineSearchType::ApproxStrongWolfe => {
                    self.approximate_fallback(&probes, context.cost)
                }
                _ => None,
            });
        match selected {
            Some(probe) => Ok(LineSearchStep {
                alpha: probe.alpha,
                cost: probe.cost,
                gradient: probe.gradient,
                status: LineSearchStatus::Accepted,
            }),
            None => Err(OptimError::LineSearch {
                what: "line search exhausted its probe budget without an acceptable step",
            }),
        }
    }
}
