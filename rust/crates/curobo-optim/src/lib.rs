// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optimizers backing inverse kinematics and trajectory optimization.
//!
//! [`Lbfgs`] is the limited-memory BFGS solver: it keeps a bounded circular
//! history of curvature pairs and applies the inverse Hessian with the two-loop
//! recursion, the vector-free recurrence, or the compact `R`-factor form
//! ([`LbfgsHistory`]). [`ConjugateGradient`] applies the Fletcher-Reeves,
//! Polak-Ribiere, or Dai-Yuan direction over the shared line search, and
//! [`GradientDescent`] applies a fixed scaled step. Every value is `f32` in the
//! model's variable ordering, and the objective is supplied through
//! [`Objective`].
//!
//! [`LevenbergMarquardt`] is the trust-region solver for least-squares
//! objectives: it damps `JtJ`, factors the damped system, and accepts or
//! rejects each linearized step by its trust ratio, with a bounded damping
//! retry budget for singular systems.
//!
//! Line search is a trait ([`LineSearch`]) so the gradient solvers never own a
//! search strategy. [`LineSearchStrategy`] is the production probe-fan strategy
//! (greedy, Armijo, Wolfe, strong Wolfe, and the two approximate Wolfe forms);
//! [`BacktrackingTestDouble`] is the deterministic double the optimizer goldens
//! run against.
//!
//! [`SeedManager`] supplies deterministic action seeds and seed windows,
//! [`BestTracker`] keeps the best accepted cost and action per problem,
//! [`ActionBounds`] tiles joint limits across the action horizon, and
//! [`GoalManager`] owns reusable goal buffers. [`MultiStageOptimizer`] chains
//! stages in order and selects the best feasible seed. Iteration budgets follow
//! `docs/reference/api_overview.rst` through [`SolveBudget`] and [`StageBudget`].
//!
//! Failures are typed ([`OptimError`]): a vector of the wrong length is
//! [`OptimError::Shape`], a NaN or infinite cost, gradient, or history value is
//! [`OptimError::NonFinite`], a configuration value outside its documented
//! range is [`OptimError::Config`], and a step that cannot be computed is
//! [`OptimError::Numerical`] or [`OptimError::LineSearch`]. An invalid iteration,
//! seed, or stage budget is [`OptimError::Budget`], a mismatched provided seed
//! batch is [`OptimError::SeedBatch`], an invalid goal-buffer operation is
//! [`OptimError::GoalState`], and a solve whose seeds all fail is
//! [`OptimError::NoSolution`].

#![warn(missing_docs)]

mod action_bounds;
mod best_tracker;
mod budget;
mod conjugate_gradient;
mod error;
mod goal;
mod gradient_descent;
mod lbfgs;
mod line_search;
mod lm;
mod multi_stage;
mod seed;

pub use action_bounds::ActionBounds;
pub use best_tracker::{
    BEST_COST_EPSILON, BestThresholds, BestTracker, CLEARED_BEST_COST, INITIAL_BEST_COST,
};
pub use budget::{
    DEFAULT_INNER_ITERS, FINETUNE_ITERS, INITIAL_CHECK_INTERVAL, OuterIterations, POSE_MAX_ITERS,
    SolveBudget, SolveKind, StageBudget, WAYPOINT_MAX_ITERS,
};
pub use conjugate_gradient::{CgMethod, CgResult, ConjugateGradient, ConjugateGradientConfig};
pub use error::OptimError;
pub use goal::{GoalBuffer, GoalInputs, GoalManager, GoalState, SolveSpec};
pub use gradient_descent::{GradientDescent, GradientDescentConfig, GradientDescentResult};
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsHistory, LbfgsResult, LbfgsStep, MAX_HISTORY};
pub use line_search::{
    BacktrackingTestDouble, LineSearch, LineSearchConfig, LineSearchContext, LineSearchStatus,
    LineSearchStep, LineSearchStrategy, LineSearchType, MAX_BACKTRACK_ROUNDS, Objective,
};
pub use lm::{
    LeastSquaresObjective, LevenbergMarquardt, LmCandidate, LmConfig, LmDecision, LmResult,
    NormalEquations,
};
pub use multi_stage::{
    ActionLayout, MultiStageOptimizer, MultiStageOutcome, OptimizeStage, SeedAttempt,
    SeededOutcome, StageOutcome, StageReport,
};
pub use seed::{
    DEFAULT_RANDOM_SEED, HaltonSeeds, MAX_SEED_DIM, SEED_BUFFER_SIZE, SeedBatch, SeedInput,
    SeedManager, SeedWindow,
};
