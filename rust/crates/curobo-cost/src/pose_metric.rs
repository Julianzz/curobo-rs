// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pose residuals and their analytic cotangents, shared by the tool-pose costs.
//!
//! These mirror `curobo/_src/cost/wp_pose_metric.py`: the rotation residual is
//! twice the vector part of the shortest-arc error quaternion, the position
//! metric is `0.5 * weight * |scale .* P * delta|^2`, and the rotation metric is
//! `weight * |scale .* P * residual|^2`.

use crate::error::CostError;

/// A row-major three-by-three matrix.
pub type Matrix3 = [[f32; 3]; 3];

/// Multiply two `wxyz` quaternions.
pub(crate) fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let (aw, av) = (a[0], [a[1], a[2], a[3]]);
    let (bw, bv) = (b[0], [b[1], b[2], b[3]]);
    let vector = [
        aw * bv[0] + bw * av[0] + av[1] * bv[2] - av[2] * bv[1],
        aw * bv[1] + bw * av[1] + av[2] * bv[0] - av[0] * bv[2],
        aw * bv[2] + bw * av[2] + av[0] * bv[1] - av[1] * bv[0],
    ];
    [
        aw * bw - av[0] * bv[0] - av[1] * bv[1] - av[2] * bv[2],
        vector[0],
        vector[1],
        vector[2],
    ]
}

/// Invert a unit `wxyz` quaternion.
pub(crate) fn quat_inverse(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Normalize a quaternion and choose its nonnegative-`w` hemisphere.
pub(crate) fn quat_canonical(q: [f32; 4]) -> Result<[f32; 4], CostError> {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(CostError::Invalid {
            what: "rotation error",
            detail: "the error quaternion has zero or non-finite norm".to_owned(),
        });
    }
    let mut canonical = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
    let flip = if canonical[0] < 0.0 {
        true
    } else if canonical[0] == 0.0 {
        // At pi the scalar part cannot pick the hemisphere, so the branch is
        // resolved lexicographically to keep both representations identical.
        if canonical[1] != 0.0 {
            canonical[1] < 0.0
        } else if canonical[2] != 0.0 {
            canonical[2] < 0.0
        } else {
            canonical[3] < 0.0
        }
    } else {
        false
    };
    if flip {
        for entry in canonical.iter_mut() {
            *entry = -*entry;
        }
    }
    Ok(canonical)
}

/// Rotation of a `wxyz` quaternion.
pub(crate) fn quat_to_matrix(q: [f32; 4]) -> Matrix3 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Apply a row-major matrix to a vector.
pub(crate) fn mat_vec(matrix: Matrix3, vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

/// Apply the transpose of a row-major matrix to a vector.
pub(crate) fn mat_t_vec(matrix: Matrix3, vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * vector[0] + matrix[1][0] * vector[1] + matrix[2][0] * vector[2],
        matrix[0][1] * vector[0] + matrix[1][1] * vector[1] + matrix[2][1] * vector[2],
        matrix[0][2] * vector[0] + matrix[1][2] * vector[1] + matrix[2][2] * vector[2],
    ]
}

/// Squared Euclidean length of a three-vector.
pub(crate) fn norm_squared(vector: [f32; 3]) -> f32 {
    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
}

/// Cross product of two three-vectors.
pub(crate) fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

/// Componentwise product of two three-vectors.
pub(crate) fn scale3(scale: [f32; 3], vector: [f32; 3]) -> [f32; 3] {
    [
        scale[0] * vector[0],
        scale[1] * vector[1],
        scale[2] * vector[2],
    ]
}

/// The rotation residual and its linearization.
pub(crate) struct RotationError {
    /// Twice the vector part of the canonical error quaternion.
    pub residual: [f32; 3],
    /// Matrix `M` with `residual(delta) = M * delta` under a world-left rotation.
    pub linearization: Matrix3,
}

/// Compute the shortest-arc rotation residual between two `wxyz` quaternions.
///
/// # Errors
///
/// Returns [`CostError::Invalid`] when the error quaternion is degenerate.
pub(crate) fn rotation_error(
    current: [f32; 4],
    target: [f32; 4],
) -> Result<RotationError, CostError> {
    let error = quat_canonical(quat_mul(current, quat_inverse(target)))?;
    let vector = [error[1], error[2], error[3]];
    let scalar = error[0];
    Ok(RotationError {
        residual: [2.0 * vector[0], 2.0 * vector[1], 2.0 * vector[2]],
        linearization: [
            [scalar, vector[2], -vector[1]],
            [-vector[2], scalar, vector[0]],
            [vector[1], -vector[0], scalar],
        ],
    })
}

/// Map a world-left angular cotangent to the `wxyz` quaternion cotangent.
pub(crate) fn quaternion_cotangent(angular: [f32; 3], quat: [f32; 4]) -> [f32; 4] {
    let angular_quat = [0.0, angular[0], angular[1], angular[2]];
    let product = quat_mul(angular_quat, quat);
    let denominator = quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
    [
        2.0 * product[0] / denominator,
        2.0 * product[1] / denominator,
        2.0 * product[2] / denominator,
        2.0 * product[3] / denominator,
    ]
}

/// Result of one projected position or rotation metric.
pub(crate) struct MetricValue {
    /// Cost contribution.
    pub cost: f32,
    /// Reported distance.
    pub distance: f32,
    /// Cotangent with respect to the position or angular coordinate.
    pub gradient: [f32; 3],
}

/// Projected position metric: `0.5 * weight * |scale .* P * delta|^2`.
pub(crate) fn projected_position_metric(
    current: [f32; 3],
    target: [f32; 3],
    projector: Matrix3,
    axis_scale: [f32; 3],
    tolerance: f32,
    weight: f32,
) -> MetricValue {
    let delta = [
        current[0] - target[0],
        current[1] - target[1],
        current[2] - target[2],
    ];
    let projected = mat_vec(projector, delta);
    let scaled = scale3(axis_scale, projected);
    let distance = norm_squared(scaled).sqrt();
    let scaled_gradient = scale3(axis_scale, scale3(axis_scale, projected));
    let gradient = mat_t_vec(projector, scaled_gradient);
    if distance <= tolerance {
        return MetricValue {
            cost: 0.0,
            distance: 0.0,
            gradient: [0.0; 3],
        };
    }
    MetricValue {
        cost: 0.5 * weight * distance * distance,
        distance,
        gradient: [
            weight * gradient[0],
            weight * gradient[1],
            weight * gradient[2],
        ],
    }
}

/// Projected rotation metric: `weight * |scale .* P * residual|^2`.
///
/// # Errors
///
/// Returns the [`rotation_error`] failure for a degenerate quaternion.
pub(crate) fn projected_rotation_metric(
    current: [f32; 4],
    target: [f32; 4],
    projector: Matrix3,
    axis_scale: [f32; 3],
    tolerance: f32,
    weight: f32,
) -> Result<MetricValue, CostError> {
    let error = rotation_error(current, target)?;
    let projected = mat_vec(projector, error.residual);
    let scaled = scale3(axis_scale, projected);
    let distance = norm_squared(scaled).sqrt();
    let scaled_gradient = scale3(axis_scale, scale3(axis_scale, projected));
    let error_gradient = mat_t_vec(projector, scaled_gradient);
    let angular = mat_t_vec(error.linearization, error_gradient);
    if distance <= tolerance {
        return Ok(MetricValue {
            cost: 0.0,
            distance: 0.0,
            gradient: [0.0; 3],
        });
    }
    Ok(MetricValue {
        cost: weight * distance * distance,
        distance,
        gradient: [
            2.0 * weight * angular[0],
            2.0 * weight * angular[1],
            2.0 * weight * angular[2],
        ],
    })
}

/// Quadratic position metric from a positive-semidefinite matrix.
pub(crate) fn quadratic_position_metric(
    current: [f32; 3],
    target: [f32; 3],
    metric: Matrix3,
    tolerance: f32,
    weight: f32,
) -> MetricValue {
    let delta = [
        current[0] - target[0],
        current[1] - target[1],
        current[2] - target[2],
    ];
    let metric_delta = mat_vec(metric, delta);
    let distance_squared = {
        let value =
            delta[0] * metric_delta[0] + delta[1] * metric_delta[1] + delta[2] * metric_delta[2];
        value.max(0.0)
    };
    let distance = distance_squared.sqrt();
    if distance <= tolerance {
        return MetricValue {
            cost: 0.0,
            distance: 0.0,
            gradient: [0.0; 3],
        };
    }
    MetricValue {
        cost: 0.5 * weight * distance_squared,
        distance,
        gradient: [
            weight * metric_delta[0],
            weight * metric_delta[1],
            weight * metric_delta[2],
        ],
    }
}

/// Quadratic rotation metric from a positive-semidefinite matrix.
///
/// # Errors
///
/// Returns the [`rotation_error`] failure for a degenerate quaternion.
pub(crate) fn quadratic_rotation_metric(
    current: [f32; 4],
    target: [f32; 4],
    metric: Matrix3,
    tolerance: f32,
    weight: f32,
) -> Result<MetricValue, CostError> {
    let trace = metric[0][0] + metric[1][1] + metric[2][2];
    if trace <= 0.0 || weight == 0.0 {
        return Ok(MetricValue {
            cost: 0.0,
            distance: 0.0,
            gradient: [0.0; 3],
        });
    }
    let error = rotation_error(current, target)?;
    let metric_error = mat_vec(metric, error.residual);
    let distance_squared = {
        let value = error.residual[0] * metric_error[0]
            + error.residual[1] * metric_error[1]
            + error.residual[2] * metric_error[2];
        value.max(0.0)
    };
    let distance = distance_squared.sqrt();
    if distance <= tolerance {
        return Ok(MetricValue {
            cost: 0.0,
            distance: 0.0,
            gradient: [0.0; 3],
        });
    }
    let error_gradient = [
        2.0 * weight * metric_error[0],
        2.0 * weight * metric_error[1],
        2.0 * weight * metric_error[2],
    ];
    let angular = mat_t_vec(error.linearization, error_gradient);
    Ok(MetricValue {
        cost: weight * distance_squared,
        distance,
        gradient: angular,
    })
}

/// Build `P^T diag(scale^2) P`, the quadratic metric of one projected residual.
pub(crate) fn quadratic_metric(projector: Matrix3, axis_scale: [f32; 3]) -> Matrix3 {
    let scaled = [
        [
            axis_scale[0] * projector[0][0],
            axis_scale[0] * projector[0][1],
            axis_scale[0] * projector[0][2],
        ],
        [
            axis_scale[1] * projector[1][0],
            axis_scale[1] * projector[1][1],
            axis_scale[1] * projector[1][2],
        ],
        [
            axis_scale[2] * projector[2][0],
            axis_scale[2] * projector[2][1],
            axis_scale[2] * projector[2][2],
        ],
    ];
    let mut metric = [[0.0f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            metric[row][column] = (0..3).map(|k| scaled[k][row] * scaled[k][column]).sum();
        }
    }
    metric
}
