// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optimizers backing inverse kinematics and trajectory optimization.
//!
//! [`Lbfgs`] is the limited-memory BFGS solver: it keeps a bounded circular
//! history of curvature pairs and applies the inverse Hessian with the two-loop
//! recursion, the vector-free recurrence, or the compact `R`-factor form
//! ([`LbfgsHistory`]). Every value is `f32` in the model's variable ordering,
//! and the objective is supplied through [`Objective`].
//!
//! Line search is a trait ([`LineSearch`]) so the solver never owns a search
//! strategy. This crate ships one deterministic backtracking test double,
//! [`BacktrackingTestDouble`], instead of a production strategy.
//!
//! Failures are typed ([`OptimError`]): a vector of the wrong length is
//! [`OptimError::Shape`], a NaN or infinite cost, gradient, or history value is
//! [`OptimError::NonFinite`], and a configuration value outside its documented
//! range is [`OptimError::Config`].

#![warn(missing_docs)]

mod error;
mod lbfgs;
mod line_search;

pub use error::OptimError;
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsHistory, LbfgsResult, LbfgsStep, MAX_HISTORY};
pub use line_search::{
    BacktrackingTestDouble, LineSearch, LineSearchContext, LineSearchStatus, LineSearchStep,
    Objective,
};
