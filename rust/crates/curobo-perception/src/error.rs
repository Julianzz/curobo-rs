// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for array-based perception operations.

use std::fmt::{Display, Formatter};

/// Errors produced when perception inputs violate their declared array or camera contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptionError {
    /// Camera intrinsics have non-finite, zero, or negative focal lengths,
    /// or a non-finite depth scale.
    InvalidIntrinsics,
    /// An array length does not match the declared image or point layout.
    InvalidShape,
    /// An image dimension is zero or the flat index space overflows.
    InvalidImageSize,
    /// A pose has non-finite components or a zero-length quaternion.
    InvalidPose,
    /// A filter or segmentation setting is outside its supported range.
    InvalidConfig,
    /// Collision spheres are empty, malformed, or contain non-finite values.
    InvalidSpheres,
    /// Depth limits are non-finite, non-positive, or reversed.
    InvalidDepthRange,
}

impl Display for PerceptionError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidIntrinsics => "invalid camera intrinsics or depth scale",
            Self::InvalidShape => "array shape does not match the declared layout",
            Self::InvalidImageSize => "invalid image size",
            Self::InvalidPose => "invalid camera pose",
            Self::InvalidConfig => "invalid perception configuration",
            Self::InvalidSpheres => "invalid collision sphere array",
            Self::InvalidDepthRange => "invalid depth range",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for PerceptionError {}

/// Result alias for perception operations.
pub type Result<T> = std::result::Result<T, PerceptionError>;
