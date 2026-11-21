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
}
