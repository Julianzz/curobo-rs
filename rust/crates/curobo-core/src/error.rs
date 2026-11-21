// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised by the float32 math primitives.

use thiserror::Error;

/// A math value could not be constructed from its inputs.
///
/// These are *input* failures, not numeric mismatches: every variant means the
/// value has no well-defined result (a non-finite component, a zero-length
/// direction, or a matrix that is not a rigid rotation).
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub enum MathError {
    /// A component was NaN or infinite.
    #[error("{name} is not finite: {value}")]
    NonFinite {
        /// Name of the offending input.
        name: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A direction with zero length cannot be normalized.
    #[error("{name} has zero length")]
    ZeroNormVector {
        /// Name of the offending input.
        name: &'static str,
    },
    /// A quaternion with zero norm has no rotation.
    #[error("quaternion has zero norm")]
    ZeroNormQuaternion,
    /// A matrix was not a proper rotation (`R^T R = I`, `det = +1`).
    #[error(
        "matrix is not a rotation: orthonormality error {orthonormal_error}, \
         determinant error {determinant_error}"
    )]
    NonOrthonormalMatrix {
        /// Maximum absolute entry of `R^T R - I`.
        orthonormal_error: f32,
        /// Absolute error of `det(R) - 1`.
        determinant_error: f32,
    },
    /// A homogeneous matrix had a bottom row other than `[0, 0, 0, 1]`.
    #[error("homogeneous matrix bottom row is not [0, 0, 0, 1]: {bottom_row:?}")]
    NonRigidMatrix {
        /// Offending bottom row.
        bottom_row: [f32; 4],
    },
}
