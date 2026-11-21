// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-stage optimization and multi-seed selection.
//!
//! [`MultiStageOptimizer`] mirrors `curobo/_src/optim/multi_stage_optimizer.py`:
//! an ordered list of [`OptimizeStage`]s runs in sequence, each receiving the
//! previous stage's best action as its seed. A disabled stage is skipped without
//! touching its state; every enabled stage after the first is reinitialized with
//! the incoming action, matching the Python `_stage_reinitialize_args` default of
//! `(mask=None, clear_optimizer_state=True, reset_num_iters=False)`.
//!
//! Each stage reports its [`StageBudget`]; the optimizer validates every budget
//! at construction and rejects a run whose iteration count exceeds that budget,
//! so the documented `num_iters` / `inner_iters` split cannot be quietly
//! overrun. Invalid budgets are [`OptimError::Budget`].
//!
//! [`MultiStageOptimizer::optimize_seeds`] runs the pipeline for each seed in
//! the order the caller supplied and selects the lowest-cost feasible result,
//! keeping the earliest seed on a tie. A seed that errors or reports an
//! infeasible result is recorded and skipped; when no seed is left the solve
//! returns [`OptimError::NoSolution`] instead of panicking or returning an
//! arbitrary iterate.

use crate::budget::StageBudget;
use crate::error::OptimError;

/// Action shape one stage optimizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionLayout {
    /// Number of steps in one action.
    pub horizon: usize,
    /// Joint dimension of one step.
    pub dim: usize,
}

impl ActionLayout {
    /// Validates an action layout.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when either dimension is zero.
    pub fn new(horizon: usize, dim: usize) -> Result<Self, OptimError> {
        if horizon == 0 || dim == 0 {
            return Err(OptimError::Shape {
                what: "action layout",
                expected: 1,
                found: horizon.min(dim),
            });
        }
        Ok(Self { horizon, dim })
    }

    /// Flat optimization dimension, `horizon * dim`.
    pub const fn opt_dim(&self) -> usize {
        self.horizon * self.dim
    }
}

/// Result of one stage's optimization.
#[derive(Debug, Clone, PartialEq)]
pub struct StageOutcome {
    /// Best action of the stage, flat in `(horizon, dim)` order.
    pub action: Vec<f32>,
    /// Cost of `action`.
    pub cost: f32,
    /// Optimizer iterations the stage used.
    pub iterations: usize,
    /// Whether the stage reached its own convergence test.
    pub converged: bool,
    /// Whether `action` satisfies the stage's constraints.
    pub feasible: bool,
}

/// One optimizer stage in a multi-stage solve.
///
/// A stage owns its optimizer state, repeatedly reused across seeds. Solvers
/// implement this trait around [`crate::Lbfgs`], [`crate::LevenbergMarquardt`],
/// or a particle optimizer; the orchestrator only sequences them.
pub trait OptimizeStage {
    /// Stage name used in the report.
    fn name(&self) -> &'static str;

    /// Action shape this stage optimizes.
    fn layout(&self) -> ActionLayout;

    /// Iteration budget this stage promises to respect.
    fn budget(&self) -> StageBudget;

    /// Whether the stage runs; a disabled stage passes its input through.
    fn enabled(&self) -> bool {
        true
    }

    /// Resets the stage to start from `action`.
    ///
    /// # Errors
    ///
    /// Implementations reject an action of the wrong length or a state they
    /// cannot seed.
    fn reinitialize(&mut self, action: &[f32]) -> Result<(), OptimError> {
        let _ = action;
        Ok(())
    }

    /// Optimizes from `seed` and returns the best action of this stage.
    ///
    /// # Errors
    ///
    /// Implementations report numerical or configuration failures as
    /// [`OptimError`]; the orchestrator records the failure per seed.
    fn optimize(&mut self, seed: &[f32]) -> Result<StageOutcome, OptimError>;
}

/// What one stage did in a run.
#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    /// Stage name.
    pub name: &'static str,
    /// Whether the stage was disabled and passed its input through.
    pub skipped: bool,
    /// Iterations the stage used.
    pub iterations: usize,
    /// Cost of the stage's output, absent when the stage was skipped.
    pub cost: Option<f32>,
    /// Stage convergence, absent when the stage was skipped.
    pub converged: Option<bool>,
    /// Stage feasibility, absent when the stage was skipped.
    pub feasible: Option<bool>,
}

/// Result of one pipeline run.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStageOutcome {
    /// Final action, flat in `(horizon, dim)` order.
    pub action: Vec<f32>,
    /// Cost of the final action, absent when every stage was skipped.
    pub cost: Option<f32>,
    /// Report of every stage, in run order.
    pub stages: Vec<StageReport>,
    /// Feasibility of the final action; true when no stage evaluated it.
    pub feasible: bool,
}

/// Per-seed record of a multi-seed run.
#[derive(Debug, Clone, PartialEq)]
pub struct SeedAttempt {
    /// Index of the seed in the caller's order.
    pub seed_index: usize,
    /// Cost of the seed's result, when the pipeline returned one.
    pub cost: Option<f32>,
    /// Feasibility of the seed's result.
    pub feasible: bool,
    /// Iterations the pipeline used across its stages.
    pub iterations: usize,
    /// Failure that removed the seed from selection.
    pub error: Option<String>,
}

/// Selected result of a multi-seed run.
#[derive(Debug, Clone, PartialEq)]
pub struct SeededOutcome {
    /// Index of the selected seed.
    pub best_seed: usize,
    /// Result of the selected seed.
    pub outcome: MultiStageOutcome,
    /// Record of every seed, in the caller's order.
    pub attempts: Vec<SeedAttempt>,
    /// Seeds that errored or reported an infeasible result.
    pub failed: usize,
}

/// Ordered optimizer stages and the multi-seed selector over them.
pub struct MultiStageOptimizer {
    stages: Vec<Box<dyn OptimizeStage>>,
}

impl std::fmt::Debug for MultiStageOptimizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MultiStageOptimizer")
            .field("stages", &self.stage_names())
            .finish()
    }
}

impl MultiStageOptimizer {
    /// Builds an optimizer from an ordered stage list.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] for an empty list, a zero-dimension stage
    /// layout, or a stage name that is empty, and propagates
    /// [`StageBudget::validate`] for an invalid stage budget.
    pub fn new(stages: Vec<Box<dyn OptimizeStage>>) -> Result<Self, OptimError> {
        if stages.is_empty() {
            return Err(OptimError::Config {
                field: "multi-stage stages",
                requirement: "at least one",
                value: 0.0,
            });
        }
        for stage in &stages {
            if stage.name().is_empty() {
                return Err(OptimError::Config {
                    field: "multi-stage stage name",
                    requirement: "non-empty",
                    value: 0.0,
                });
            }
            if stage.layout().opt_dim() == 0 {
                return Err(OptimError::Shape {
                    what: "stage action layout",
                    expected: 1,
                    found: 0,
                });
            }
            stage.budget().validate()?;
        }
        Ok(Self { stages })
    }

    /// Stage names in run order.
    pub fn stage_names(&self) -> Vec<&'static str> {
        self.stages.iter().map(|stage| stage.name()).collect()
    }

    /// Number of enabled stages.
    pub fn enabled_stage_count(&self) -> usize {
        self.stages.iter().filter(|stage| stage.enabled()).count()
    }

    /// Runs every enabled stage in order from `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `seed` does not match a stage layout,
    /// [`OptimError::NonFinite`] for a non-finite cost,
    /// [`OptimError::Budget`] when a stage reports more iterations than its
    /// budget, and propagates a stage's own failure.
    pub fn optimize(&mut self, seed: &[f32]) -> Result<MultiStageOutcome, OptimError> {
        self.run_stages(seed, false)
    }

    /// Runs the pipeline for every seed and returns the lowest-cost feasible one.
    ///
    /// Stages are reinitialized for each seed, so a seed cannot inherit another
    /// seed's optimizer history. Seeds are attempted in the caller's order, and
    /// a tie keeps the earliest seed.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::NoSolution`] when every seed errored or reported an
    /// infeasible result, and propagates the structural errors of
    /// [`MultiStageOptimizer::optimize`] that are independent of the seed value.
    pub fn optimize_seeds<S: AsRef<[f32]>>(
        &mut self,
        seeds: &[S],
    ) -> Result<SeededOutcome, OptimError> {
        let mut attempts = Vec::with_capacity(seeds.len());
        let mut best: Option<(usize, MultiStageOutcome)> = None;
        for (seed_index, seed) in seeds.iter().enumerate() {
            let seed = seed.as_ref();
            let result = self.run_stages(seed, true);
            match result {
                Ok(outcome) => {
                    let feasible = outcome.feasible;
                    let cost = outcome.cost;
                    attempts.push(SeedAttempt {
                        seed_index,
                        cost,
                        feasible,
                        iterations: outcome.stages.iter().map(|stage| stage.iterations).sum(),
                        error: None,
                    });
                    if !feasible {
                        continue;
                    }
                    let Some(cost) = cost else {
                        continue;
                    };
                    let replace = match &best {
                        None => true,
                        Some((_, current)) => match current.cost {
                            Some(current_cost) => cost < current_cost,
                            None => true,
                        },
                    };
                    if replace {
                        best = Some((seed_index, outcome));
                    }
                }
                Err(error) => {
                    attempts.push(SeedAttempt {
                        seed_index,
                        cost: None,
                        feasible: false,
                        iterations: 0,
                        error: Some(error.to_string()),
                    });
                }
            }
        }
        let failed = attempts
            .iter()
            .filter(|attempt| attempt.error.is_some() || !attempt.feasible)
            .count();
        let (best_seed, outcome) = best.ok_or(OptimError::NoSolution {
            attempted: seeds.len(),
        })?;
        Ok(SeededOutcome {
            best_seed,
            outcome,
            attempts,
            failed,
        })
    }

    fn run_stages(
        &mut self,
        seed: &[f32],
        reset_first: bool,
    ) -> Result<MultiStageOutcome, OptimError> {
        let mut action = seed.to_vec();
        let mut reports = Vec::with_capacity(self.stages.len());
        let mut executed = 0;
        let mut cost = None;
        let mut feasible = true;
        for stage in &mut self.stages {
            let name = stage.name();
            let layout = stage.layout();
            if layout.opt_dim() != seed.len() {
                return Err(OptimError::Shape {
                    what: "stage action",
                    expected: layout.opt_dim(),
                    found: seed.len(),
                });
            }
            if !stage.enabled() {
                reports.push(StageReport {
                    name,
                    skipped: true,
                    iterations: 0,
                    cost: None,
                    converged: None,
                    feasible: None,
                });
                continue;
            }
            let budget = stage.budget();
            budget.validate()?;
            if executed > 0 || reset_first {
                stage.reinitialize(&action)?;
            }
            let outcome = stage.optimize(&action)?;
            if outcome.action.len() != layout.opt_dim() {
                return Err(OptimError::Shape {
                    what: "stage result action",
                    expected: layout.opt_dim(),
                    found: outcome.action.len(),
                });
            }
            if !outcome.cost.is_finite() {
                return Err(OptimError::NonFinite {
                    field: "stage cost",
                    value: outcome.cost,
                });
            }
            if outcome.iterations > budget.num_iters {
                return Err(OptimError::Budget {
                    field: "stage iterations",
                    requirement: "at most stage num_iters",
                    value: outcome.iterations,
                });
            }
            reports.push(StageReport {
                name,
                skipped: false,
                iterations: outcome.iterations,
                cost: Some(outcome.cost),
                converged: Some(outcome.converged),
                feasible: Some(outcome.feasible),
            });
            action = outcome.action;
            cost = Some(outcome.cost);
            feasible = outcome.feasible;
            executed += 1;
        }
        Ok(MultiStageOutcome {
            action,
            cost,
            stages: reports,
            feasible,
        })
    }
}
