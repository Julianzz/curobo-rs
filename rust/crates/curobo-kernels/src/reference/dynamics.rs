// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spatial algebra references, mirroring `curobolib/kernels/common/spatial_algebra.cuh`
//! and the RNEA helpers in `curobolib/kernels/dynamics/rnea_helpers.cuh`.
//!
//! Motion and force vectors are ordered `[angular; linear]` and `[torque; force]`,
//! and a spatial inertia is row-major six-by-six in the same order.

use curobo_gpu::{GpuError, KernelContext};

use super::math::{quat_to_rows, vec3, vec4};
use super::{extents, read_vec, scratch_vec, write_vec};

/// Transforms a motion from child coordinates to parent coordinates: `X v`.
///
/// With `E = R^T` this is `[E w; E (v + w x p)]`, the child frame's motion in the
/// parent frame.
pub(crate) fn motion(transform: [f32; 7], value: [f32; 6]) -> [f32; 6] {
    let rotation = quat_to_rows([transform[0], transform[1], transform[2], transform[3]]);
    let [px, py, pz] = [transform[4], transform[5], transform[6]];
    let [w0, w1, w2, l0, l1, l2] = value;
    let u = [
        l0 + (w1 * pz - w2 * py),
        l1 + (w2 * px - w0 * pz),
        l2 + (w0 * py - w1 * px),
    ];
    let rotate = |x: f32, y: f32, z: f32| {
        [
            rotation[0][0] * x + rotation[1][0] * y + rotation[2][0] * z,
            rotation[0][1] * x + rotation[1][1] * y + rotation[2][1] * z,
            rotation[0][2] * x + rotation[1][2] * y + rotation[2][2] * z,
        ]
    };
    let angular = rotate(w0, w1, w2);
    let linear = rotate(u[0], u[1], u[2]);
    [
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2],
    ]
}

/// Transforms a force from child coordinates to parent coordinates: `X^T f`.
///
/// This is `[R n + p x (R f); R f]`.
pub(crate) fn force(transform: [f32; 7], value: [f32; 6]) -> [f32; 6] {
    let rotation = quat_to_rows([transform[0], transform[1], transform[2], transform[3]]);
    let [px, py, pz] = [transform[4], transform[5], transform[6]];
    let [n0, n1, n2, f0, f1, f2] = value;
    let rotate = |x: f32, y: f32, z: f32| {
        [
            rotation[0][0] * x + rotation[0][1] * y + rotation[0][2] * z,
            rotation[1][0] * x + rotation[1][1] * y + rotation[1][2] * z,
            rotation[2][0] * x + rotation[2][1] * y + rotation[2][2] * z,
        ]
    };
    let linear = rotate(f0, f1, f2);
    let torque = rotate(n0, n1, n2);
    [
        torque[0] + (py * linear[2] - pz * linear[1]),
        torque[1] + (pz * linear[0] - px * linear[2]),
        torque[2] + (px * linear[1] - py * linear[0]),
        linear[0],
        linear[1],
        linear[2],
    ]
}

fn pose(values: &[f32], offset: usize) -> [f32; 7] {
    let quaternion = vec4(values, offset);
    let translation = vec3(values, offset + 4);
    [
        quaternion[0],
        quaternion[1],
        quaternion[2],
        quaternion[3],
        translation[0],
        translation[1],
        translation[2],
    ]
}

/// Spatial motion transform `X v` for a batch of transforms.
pub fn spatial_motion_transform(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let batch = extents(context)?.batch;
    let transform = read_vec(context, 1, batch * 7)?;
    let motion_in = read_vec(context, 2, batch * 6)?;
    let mut out = vec![0.0f32; batch * 6];
    for row in 0..batch {
        let value = motion(pose(&transform, row * 7), vec6(&motion_in, row * 6));
        out[row * 6..row * 6 + 6].copy_from_slice(&value);
    }
    write_vec(context, 3, &out)
}

/// Spatial force transform `X^T f` for a batch of transforms.
pub fn spatial_force_transform(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let batch = extents(context)?.batch;
    let transform = read_vec(context, 1, batch * 7)?;
    let force_in = read_vec(context, 2, batch * 6)?;
    let mut out = vec![0.0f32; batch * 6];
    for row in 0..batch {
        let value = force(pose(&transform, row * 7), vec6(&force_in, row * 6));
        out[row * 6..row * 6 + 6].copy_from_slice(&value);
    }
    write_vec(context, 3, &out)
}

/// Composite inertia accumulation `I_parent += X^T I_child X`.
///
/// The columns of `X` are the child-coordinate unit motions, so each column is
/// transformed, applied, and transformed back before it accumulates into the
/// parent matrix, exactly the helper `curobo-kinematics` exposes as
/// `accumulate_transformed_inertia`.
pub fn spatial_inertia_accumulate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let batch = extents(context)?.batch;
    let transform = read_vec(context, 1, batch * 7)?;
    let child = read_vec(context, 2, batch * 36)?;
    let mut parent = scratch_vec(context, 3, batch * 36)?;
    for row in 0..batch {
        let transform = pose(&transform, row * 7);
        let child = &child[row * 36..row * 36 + 36];
        let row_out = &mut parent[row * 36..row * 36 + 36];
        for column in 0..6 {
            let mut unit = [0.0f32; 6];
            unit[column] = 1.0;
            let motion_in_child = motion(transform, unit);
            let applied = matrix_times(child, &motion_in_child);
            let parent_force = force(transform, applied);
            for (row_index, value) in parent_force.iter().enumerate() {
                row_out[row_index * 6 + column] += value;
            }
        }
    }
    write_vec(context, 3, &parent)
}

fn vec6(values: &[f32], offset: usize) -> [f32; 6] {
    [
        values[offset],
        values[offset + 1],
        values[offset + 2],
        values[offset + 3],
        values[offset + 4],
        values[offset + 5],
    ]
}

fn matrix_times(matrix: &[f32], vector: &[f32; 6]) -> [f32; 6] {
    let mut out = [0.0f32; 6];
    for (row, slot) in out.iter_mut().enumerate() {
        let mut value = 0.0;
        for column in 0..6 {
            value += matrix[row * 6 + column] * vector[column];
        }
        *slot = value;
    }
    out
}
