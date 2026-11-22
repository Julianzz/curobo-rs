// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Quaternion bridge between the pose cost and the geometric Jacobian.

use crate::error::IkError;

pub(crate) fn quat_product(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_conjugate(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

pub(crate) fn quat_normalize(q: [f32; 4]) -> Result<[f32; 4], IkError> {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(IkError::input(
            "quaternion",
            "must have a positive finite norm",
        ));
    }
    Ok([q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm])
}

fn canonical(mut q: [f32; 4]) -> [f32; 4] {
    let flip = if q[0] < 0.0 {
        true
    } else if q[0] == 0.0 {
        if q[1] != 0.0 {
            q[1] < 0.0
        } else if q[2] != 0.0 {
            q[2] < 0.0
        } else {
            q[3] < 0.0
        }
    } else {
        false
    };
    if flip {
        for value in &mut q {
            *value = -*value;
        }
    }
    q
}

/// Residual `2 * vector(current * target^-1)` and its linearization.
pub(crate) struct RotationResidual {
    pub(crate) residual: [f32; 3],
    /// `d residual / d omega`, the world angular velocity of the current pose.
    pub(crate) linearization: [[f32; 3]; 3],
}

pub(crate) fn rotation_residual(
    current: [f32; 4],
    target: [f32; 4],
) -> Result<RotationResidual, IkError> {
    let current = quat_normalize(current)?;
    let target = quat_normalize(target)?;
    let error = canonical(quat_normalize(quat_product(
        current,
        quat_conjugate(target),
    ))?);
    let vector = [error[1], error[2], error[3]];
    let scalar = error[0];
    Ok(RotationResidual {
        residual: [2.0 * vector[0], 2.0 * vector[1], 2.0 * vector[2]],
        linearization: [
            [scalar, vector[2], -vector[1]],
            [-vector[2], scalar, vector[0]],
            [vector[1], -vector[0], scalar],
        ],
    })
}

/// Pull a `wxyz` quaternion cotangent back to a world-frame angular gradient.
///
/// Mirrors `quaternion_cotangent_to_angular_gradient` in
/// `curobo/_src/geom/transform.py`, the transpose of
/// `q_dot = 0.5 * (0, omega) * q`.
pub(crate) fn angular_gradient(cotangent: [f32; 4], quaternion: [f32; 4]) -> [f32; 3] {
    let [qw, qx, qy, qz] = quat_normalize(quaternion).unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let [dqw, dqx, dqy, dqz] = cotangent;
    [
        0.5 * (-qx * dqw + qw * dqx - qz * dqy + qy * dqz),
        0.5 * (-qy * dqw + qz * dqx + qw * dqy - qx * dqz),
        0.5 * (-qz * dqw - qy * dqx + qx * dqy + qw * dqz),
    ]
}
