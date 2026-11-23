// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost references, mirroring `curobo/_src/cost/wp_pose_metric.py` and
//! `curobo/_src/cost/warp_bound_util.py` through the Rust cost crate.

use curobo_gpu::{GpuError, KernelContext};

use super::math::{mat_vec, quat_canonical, quat_inverse, quat_mul, vec3, vec4};
use super::{extents, read_vec, scalars, write_vec};

fn metric(values: &[f32]) -> [[f32; 3]; 3] {
    [
        [values[0], values[1], values[2]],
        [values[3], values[4], values[5]],
        [values[6], values[7], values[8]],
    ]
}

/// Rotation residual `2 * vec(q_current * q_goal^-1)` of the shortest arc.
pub(crate) fn rotation_residual(current: [f32; 4], goal: [f32; 4]) -> [f32; 3] {
    let error = quat_canonical(quat_mul(current, quat_inverse(goal)));
    [2.0 * error[1], 2.0 * error[2], 2.0 * error[3]]
}

/// Tool-pose cost of one link and one goal.
///
/// The position metric is `0.5 * weight * |delta|_M^2` and the rotation metric is
/// `weight * |residual|_M^2`, both zero inside their tolerance, exactly the
/// quadratic metrics the cost crate applies per state.
pub fn tool_pose_cost(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let batch = extents(context)?.batch;
    let position = read_vec(context, 1, batch * 3)?;
    let quaternion = read_vec(context, 2, batch * 4)?;
    let goal_position = read_vec(context, 3, 3)?;
    let goal_quaternion = read_vec(context, 4, 4)?;
    let projector = metric(&read_vec(context, 5, 9)?);
    let scalar_values = read_vec(context, 6, 4)?;
    let position_weight = scalar_values[0];
    let rotation_weight = scalar_values[1];
    let tolerances = [scalar_values[2], scalar_values[3]];

    let goal = vec3(&goal_position, 0);
    let goal_orientation = vec4(&goal_quaternion, 0);
    let mut value = vec![0.0f32; batch];
    let mut position_distance = vec![0.0f32; batch];
    let mut rotation_distance = vec![0.0f32; batch];
    for row in 0..batch {
        let current = vec3(&position, row * 3);
        let delta = [
            current[0] - goal[0],
            current[1] - goal[1],
            current[2] - goal[2],
        ];
        let projected = mat_vec(projector, delta);
        let position_squared =
            (delta[0] * projected[0] + delta[1] * projected[1] + delta[2] * projected[2]).max(0.0);
        let distance = position_squared.sqrt();
        let position_cost = if distance <= tolerances[0] {
            0.0
        } else {
            position_distance[row] = distance;
            0.5 * position_weight * position_squared
        };

        let residual = rotation_residual(vec4(&quaternion, row * 4), goal_orientation);
        let projected_residual = mat_vec(projector, residual);
        let rotation_squared = (residual[0] * projected_residual[0]
            + residual[1] * projected_residual[1]
            + residual[2] * projected_residual[2])
            .max(0.0);
        let angle = rotation_squared.sqrt();
        let rotation_cost = if angle <= tolerances[1] {
            0.0
        } else {
            rotation_distance[row] = angle;
            rotation_weight * rotation_squared
        };
        value[row] = position_cost + rotation_cost;
    }
    write_vec(context, 7, &value)?;
    write_vec(context, 8, &position_distance)?;
    write_vec(context, 9, &rotation_distance)
}

/// Joint-space bound hinge plus the target quadratic, per state.
///
/// The bounds are shrunk by the activation fraction first, exactly
/// `shrink`/`accumulate_bound`; the target term is
/// `weight * (q - q_target)^2` with derivative `2 * weight * (q - q_target)`.
pub fn cspace_bound_cost(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof) = (params.batch, params.dof);
    let position = read_vec(context, 1, batch * dof)?;
    let target = read_vec(context, 2, dof)?;
    let lower = read_vec(context, 3, dof)?;
    let upper = read_vec(context, 4, dof)?;
    let scalar_values = scalars(context, 5)?.to_vec();
    let activation = scalar_values[0];
    let bound_weight = scalar_values[1];
    let target_weight = scalar_values[2];

    let mut value = vec![0.0f32; batch];
    let mut gradient = vec![0.0f32; batch * dof];
    for (row, slot) in value.iter_mut().enumerate().take(batch) {
        let mut cost = 0.0f32;
        for joint in 0..dof {
            let index = row * dof + joint;
            let range = upper[joint] - lower[joint];
            let low = lower[joint] + activation * range;
            let high = upper[joint] - activation * range;
            let current = position[index];
            let delta = if current < low {
                current - low
            } else if current > high {
                current - high
            } else {
                0.0
            };
            cost += 0.5 * bound_weight * delta * delta;
            let mut slope = bound_weight * delta;
            if target_weight > 0.0 {
                let error = current - target[joint];
                cost += target_weight * error * error;
                slope += 2.0 * target_weight * error;
            }
            gradient[index] = slope;
        }
        *slot = cost;
    }
    write_vec(context, 6, &value)?;
    write_vec(context, 7, &gradient)
}
