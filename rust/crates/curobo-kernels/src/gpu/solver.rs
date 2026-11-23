// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL solver kernel: IK seed pose errors and the success mask.

// The kernels are written in the portable CubeCL subset: no iterators over
// bindings, no slice copy APIs, and the position casts belong to the language.
// These lints fire on that subset or on macro-expanded code, not on host code.
#![allow(
    clippy::assign_op_pattern,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::unnecessary_cast
)]

use cubecl::prelude::*;

use super::math::extent;

/// Pose error and success mask of each IK seed, one thread per batch row.
#[cube(launch)]
pub fn ik_result_errors(
    params: &[f32],
    position: &[f32],
    quaternion: &[f32],
    goal_position: &[f32],
    goal_quaternion: &[f32],
    scalars: &[f32],
    position_error: &mut [f32],
    rotation_error: &mut [f32],
    success: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let source = row * 3;
    let dx = position[source] - goal_position[0];
    let dy = position[source + 1] - goal_position[1];
    let dz = position[source + 2] - goal_position[2];
    let position_norm = (dx * dx + dy * dy + dz * dz).sqrt();

    let rotation = row * 4;
    let cw = quaternion[rotation];
    let cx = quaternion[rotation + 1];
    let cy = quaternion[rotation + 2];
    let cz = quaternion[rotation + 3];
    let gw = goal_quaternion[0];
    let gx = goal_quaternion[1];
    let gy = goal_quaternion[2];
    let gz = goal_quaternion[3];
    let ew = cw * gw + cx * gx + cy * gy + cz * gz;
    let ex = -cw * gx + cx * gw - cy * gz + cz * gy;
    let ey = -cw * gy + cy * gw - cz * gx + cx * gz;
    let ez = -cw * gz + cz * gw - cx * gy + cy * gx;
    let length = (ew * ew + ex * ex + ey * ey + ez * ez).sqrt();
    let unit_w = ew / length;
    let unit_x = ex / length;
    let unit_y = ey / length;
    let unit_z = ez / length;
    let flip = if unit_w < 0.0f32 {
        true
    } else if unit_w == 0.0f32 {
        if unit_x != 0.0f32 {
            unit_x < 0.0f32
        } else if unit_y != 0.0f32 {
            unit_y < 0.0f32
        } else {
            unit_z < 0.0f32
        }
    } else {
        false
    };
    let mut rx = 2.0f32 * unit_x;
    let mut ry = 2.0f32 * unit_y;
    let mut rz = 2.0f32 * unit_z;
    if flip {
        rx = -rx;
        ry = -ry;
        rz = -rz;
    }
    let rotation_norm = (rx * rx + ry * ry + rz * rz).sqrt();

    position_error[row] = position_norm;
    rotation_error[row] = rotation_norm;
    success[row] = if position_norm <= scalars[0] && rotation_norm <= scalars[1] {
        1.0f32
    } else {
        0.0f32
    };
}
