// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared orchestration services and the float32 math primitives.
//!
//! The math layer is a concrete `f32` port of the cuRobo geometry conventions:
//! meters, radians, `wxyz` quaternions, row-major rotation matrices, and
//! `a.compose(b) = matrix(a) * matrix(b)`. Invalid geometry (a non-finite
//! component, a zero-length direction, or a matrix that is not a proper
//! rotation) is rejected with [`MathError`] instead of producing NaN.

#![warn(missing_docs)]

mod error;
mod mat3;
mod quat;
mod se3;
mod vec3;

pub use error::MathError;
pub use mat3::{Mat3, ROTATION_TOLERANCE};
pub use quat::Quat;
pub use se3::Se3;
pub use vec3::Vec3;
