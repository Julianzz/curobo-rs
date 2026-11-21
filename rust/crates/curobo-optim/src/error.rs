// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for optimizer configuration, state, and numerical failures.

/// Failure while configuring or running an optimizer.
#[derive(Debug, thiserror::Error)]
pub enum OptimError {
    /// A vector argument does not have the length the optimizer needs.
    #[error("{what} expects {expected} values, found {found}")]
    Shape {
        /// Name of the offending argument.
        what: &'static str,
        /// Length the optimizer needs.
        expected: usize,
        /// Length the caller supplied.
        found: usize,
    },
    /// A cost, gradient, or history value was NaN or infinite.
    #[error("{field} is not finite: {value}")]
    NonFinite {
        /// Name of the offending value.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A numerical step could not produce a usable direction or accepted point.
    #[error("{what}")]
    Numerical {
        /// What the optimizer could not compute.
        what: &'static str,
    },
    /// A configuration value is outside its documented range.
    #[error("{field} must be {requirement}: {value}")]
    Config {
        /// Name of the offending configuration field.
        field: &'static str,
        /// Requirement the value failed, such as `positive` or `in 1..=128`.
        requirement: &'static str,
        /// Offending value.
        value: f32,
    },
    /// The line search could not find a point that improves the cost.
    #[error("{what}")]
    LineSearch {
        /// What the line search failed to satisfy.
        what: &'static str,
    },
    /// An iteration or seed budget is outside its documented range.
    #[error("{field} must be {requirement}: {value}")]
    Budget {
        /// Name of the offending budget field.
        field: &'static str,
        /// Requirement the value failed, such as `positive` or `at most 2000`.
        requirement: &'static str,
        /// Offending value.
        value: usize,
    },
    /// A provided seed batch does not have the problem batch dimension.
    #[error("seed batch {found} does not match the expected batch {expected}")]
    SeedBatch {
        /// Batch size of the problem.
        expected: usize,
        /// Batch size of the provided seeds.
        found: usize,
    },
    /// A goal buffer operation is invalid in the current state.
    #[error("{what}")]
    GoalState {
        /// What the goal buffer could not do.
        what: &'static str,
    },
    /// Every seed of a solve failed, so there is no solution to return.
    #[error("all {attempted} seeds failed; no feasible solution was found")]
    NoSolution {
        /// Number of seeds the solve attempted.
        attempted: usize,
    },
    /// A particle optimizer has no population to sample from.
    #[error("{what}")]
    InvalidPopulation {
        /// Why the population is empty.
        what: &'static str,
    },
    /// An algorithm name outside the adapter's supported set was requested.
    #[error("unsupported algorithm {name}; supported algorithms: {supported}")]
    UnsupportedAlgorithm {
        /// Requested algorithm name.
        name: String,
        /// Comma-separated names the adapter supports.
        supported: &'static str,
    },
}
