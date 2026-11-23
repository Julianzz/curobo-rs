// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scalar rotation helpers shared by the CubeCL kernels.
//!
//! A rotation component is a scalar expression rather than a matrix value so the
//! kernels stay free of fixed-size aggregate types, the portable subset this
//! crate relies on. `rotate_t_*` applies the transpose by rotating with the
//! conjugate quaternion.

use cubecl::prelude::*;

/// Row `0` of the rotation matrix applied to a vector.
#[cube]
pub fn rotate_x(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    (1.0f32 - 2.0f32 * (y * y + z * z)) * vx
        + 2.0f32 * (x * y - w * z) * vy
        + 2.0f32 * (x * z + w * y) * vz
}

/// Row `1` of the rotation matrix applied to a vector.
#[cube]
pub fn rotate_y(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    2.0f32 * (x * y + w * z) * vx
        + (1.0f32 - 2.0f32 * (x * x + z * z)) * vy
        + 2.0f32 * (y * z - w * x) * vz
}

/// Row `2` of the rotation matrix applied to a vector.
#[cube]
pub fn rotate_z(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    2.0f32 * (x * z - w * y) * vx
        + 2.0f32 * (y * z + w * x) * vy
        + (1.0f32 - 2.0f32 * (x * x + y * y)) * vz
}

/// Row `0` of the transposed rotation matrix applied to a vector.
#[cube]
pub fn rotate_t_x(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    rotate_x(w, -x, -y, -z, vx, vy, vz)
}

/// Row `1` of the transposed rotation matrix applied to a vector.
#[cube]
pub fn rotate_t_y(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    rotate_y(w, -x, -y, -z, vx, vy, vz)
}

/// Row `2` of the transposed rotation matrix applied to a vector.
#[cube]
pub fn rotate_t_z(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    rotate_z(w, -x, -y, -z, vx, vy, vz)
}

/// Extent `index` of the encoded `params` binding.
#[cube]
pub fn extent(params: &[f32], #[comptime] index: usize) -> usize {
    u32::cast_from(params[index]) as usize
}
