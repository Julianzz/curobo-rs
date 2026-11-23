// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! IK result reference, mirroring `curobo/_src/solver/processor_ik_result.py`
//! and `curobo-solver/src/solver.rs`.

use curobo_gpu::{GpuError, KernelContext};

use super::math::{norm, vec3, vec4};
use super::{extents, read_vec, write_vec};

/// Pose error and success mask of each IK seed.
///
/// The position error is the Euclidean distance to the goal, the rotation error
/// is `2 * |vec|` of the shortest-arc error quaternion, and a seed is successful
/// when both are within their tolerances, the comparison the solver applies
/// before ranking.
pub fn ik_result_errors(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let batch = extents(context)?.batch;
    let position = read_vec(context, 1, batch * 3)?;
    let quaternion = read_vec(context, 2, batch * 4)?;
    let goal_position = read_vec(context, 3, 3)?;
    let goal_quaternion = read_vec(context, 4, 4)?;
    let tolerances = read_vec(context, 5, 2)?;

    let goal = vec3(&goal_position, 0);
    let goal_orientation = vec4(&goal_quaternion, 0);
    let mut position_error = vec![0.0f32; batch];
    let mut rotation_error = vec![0.0f32; batch];
    let mut success = vec![0.0f32; batch];
    for row in 0..batch {
        let current = vec3(&position, row * 3);
        let error = [
            current[0] - goal[0],
            current[1] - goal[1],
            current[2] - goal[2],
        ];
        let residual = super::cost::rotation_residual(vec4(&quaternion, row * 4), goal_orientation);
        let position_norm = norm(error);
        let rotation_norm = norm(residual);
        position_error[row] = position_norm;
        rotation_error[row] = rotation_norm;
        success[row] = if position_norm <= tolerances[0] && rotation_norm <= tolerances[1] {
            1.0
        } else {
            0.0
        };
    }
    write_vec(context, 6, &position_error)?;
    write_vec(context, 7, &rotation_error)?;
    write_vec(context, 8, &success)
}
