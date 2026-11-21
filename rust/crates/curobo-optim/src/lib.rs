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
//! Failures are typed ([`OptimError`]): a vector of the wrong length is
//! [`OptimError::Shape`], a NaN or infinite cost, gradient, or history value is
//! [`OptimError::NonFinite`], a configuration value outside its documented
//! range is [`OptimError::Config`], and a step that cannot be computed is
//! [`OptimError::Numerical`] or [`OptimError::LineSearch`].

#![warn(missing_docs)]

mod conjugate_gradient;
mod error;
mod gradient_descent;
mod lbfgs;
mod line_search;
mod lm;

pub use conjugate_gradient::{CgMethod, CgResult, ConjugateGradient, ConjugateGradientConfig};
pub use error::OptimError;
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
