// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures for shared pose refinement.

use core::fmt;

/// Errors returned by the shared refinement API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationError {
    /// The input does not constrain a rigid transform, or every measurement
    /// was rejected by the configured radius.
    Degenerate,
    /// A mesh refinement was requested with no triangles.
    EmptyMesh,
    /// A NaN, infinite value, or out-of-range index was supplied.
    NonFiniteInput,
    /// A configuration value is zero, negative, or otherwise invalid.
    InvalidConfig,
    /// A triangle index refers to a vertex that does not exist.
    InvalidIndex,
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Degenerate => "degenerate measurement set",
            Self::EmptyMesh => "mesh contains no triangles",
            Self::NonFiniteInput => "non-finite refinement input",
            Self::InvalidConfig => "invalid refinement configuration",
            Self::InvalidIndex => "triangle vertex index out of range",
        };
        f.write_str(message)
    }
}

impl std::error::Error for CalibrationError {}
