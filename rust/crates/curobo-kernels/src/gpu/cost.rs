// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL cost kernels: the tool-pose quadratic metrics and the joint-space
//! bound hinge plus target term.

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

/// Tool-pose cost of one link and one goal, one thread per batch row.
#[cube(launch)]
pub fn tool_pose_cost(
    params: &[f32],
    position: &[f32],
    quaternion: &[f32],
    goal_position: &[f32],
    goal_quaternion: &[f32],
    metric: &[f32],
    scalars: &[f32],
    value: &mut [f32],
    position_distance: &mut [f32],
    rotation_distance: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let position_weight = scalars[0];
    let rotation_weight = scalars[1];
    let position_tolerance = scalars[2];
    let rotation_tolerance = scalars[3];

    let source = row * 3;
    let d0 = position[source] - goal_position[0];
    let d1 = position[source + 1] - goal_position[1];
    let d2 = position[source + 2] - goal_position[2];
    let p0 = metric[0] * d0 + metric[1] * d1 + metric[2] * d2;
    let p1 = metric[3] * d0 + metric[4] * d1 + metric[5] * d2;
    let p2 = metric[6] * d0 + metric[7] * d1 + metric[8] * d2;
    let raw_position = d0 * p0 + d1 * p1 + d2 * p2;
    let position_squared = if raw_position > 0.0f32 {
        raw_position
    } else {
        0.0f32
    };
    let distance = position_squared.sqrt();
    let position_cost = if distance <= position_tolerance {
        position_distance[row] = 0.0f32;
        0.0f32
    } else {
        position_distance[row] = distance;
        0.5f32 * position_weight * position_squared
    };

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
    let mut r0 = 2.0f32 * unit_x;
    let mut r1 = 2.0f32 * unit_y;
    let mut r2 = 2.0f32 * unit_z;
    if flip {
        r0 = -r0;
        r1 = -r1;
        r2 = -r2;
    }
    let m0 = metric[0] * r0 + metric[1] * r1 + metric[2] * r2;
    let m1 = metric[3] * r0 + metric[4] * r1 + metric[5] * r2;
    let m2 = metric[6] * r0 + metric[7] * r1 + metric[8] * r2;
    let raw_rotation = r0 * m0 + r1 * m1 + r2 * m2;
    let rotation_squared = if raw_rotation > 0.0f32 {
        raw_rotation
    } else {
        0.0f32
    };
    let angle = rotation_squared.sqrt();
    let rotation_cost = if angle <= rotation_tolerance {
        rotation_distance[row] = 0.0f32;
        0.0f32
    } else {
        rotation_distance[row] = angle;
        rotation_weight * rotation_squared
    };
    value[row] = position_cost + rotation_cost;
}

/// Joint-space bound hinge plus the target quadratic, one thread per batch row.
#[cube(launch)]
pub fn cspace_bound_cost(
    params: &[f32],
    position: &[f32],
    target: &[f32],
    lower: &[f32],
    upper: &[f32],
    scalars: &[f32],
    value: &mut [f32],
    gradient: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let activation = scalars[0];
    let bound_weight = scalars[1];
    let target_weight = scalars[2];

    let mut cost = 0.0f32;
    for joint in 0..dof {
        let index = row * dof + joint;
        let range = upper[joint] - lower[joint];
        let low = lower[joint] + activation * range;
        let high = upper[joint] - activation * range;
        let current = position[index];
        let mut delta = 0.0f32;
        if current < low {
            delta = current - low;
        } else if current > high {
            delta = current - high;
        }
        cost += 0.5f32 * bound_weight * delta * delta;
        let mut slope = bound_weight * delta;
        if target_weight > 0.0f32 {
            let error = current - target[joint];
            cost += target_weight * error * error;
            slope += 2.0f32 * target_weight * error;
        }
        gradient[index] = slope;
    }
    value[row] = cost;
}
