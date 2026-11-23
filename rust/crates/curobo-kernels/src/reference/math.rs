// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Quaternion and three-vector arithmetic shared by the host references.
//!
//! The conventions match `curobo-cost/src/pose_metric.rs` and
//! `curobo-cost/src/bound_cost.rs`: `wxyz` quaternions, row-major three-by-three
//! matrices, and the lexicographic hemisphere choice at a half turn.

/// Multiplies two `wxyz` quaternions.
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

/// Inverts a unit `wxyz` quaternion.
pub(crate) fn quat_inverse(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Normalizes a quaternion and selects its nonnegative-`w` hemisphere.
pub(crate) fn quat_canonical(q: [f32; 4]) -> [f32; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let mut canonical = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
    let flip = if canonical[0] < 0.0 {
        true
    } else if canonical[0] == 0.0 {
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
        for entry in &mut canonical {
            *entry = -*entry;
        }
    }
    canonical
}

/// Rotation rows of a unit `wxyz` quaternion.
pub(crate) fn quat_to_rows(q: [f32; 4]) -> [[f32; 3]; 3] {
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

/// Applies a row-major matrix to a vector.
pub(crate) fn mat_vec(matrix: [[f32; 3]; 3], vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

/// Rotates a vector by a unit `wxyz` quaternion.
pub(crate) fn rotate(q: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    mat_vec(quat_to_rows(q), vector)
}

/// Unit quaternion of `angle` radians about `axis`.
pub(crate) fn axis_angle(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let norm = norm(axis);
    if norm <= 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let half = 0.5 * angle;
    let (sine, cosine) = half.sin_cos();
    [
        cosine,
        sine * axis[0] / norm,
        sine * axis[1] / norm,
        sine * axis[2] / norm,
    ]
}

/// Euclidean length of a three-vector.
pub(crate) fn norm(vector: [f32; 3]) -> f32 {
    dot(vector, vector).sqrt()
}

/// Dot product of two three-vectors.
pub(crate) fn dot(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

/// Cross product of two three-vectors.
pub(crate) fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

/// Reads three consecutive values as a vector.
pub(crate) fn vec3(values: &[f32], offset: usize) -> [f32; 3] {
    [values[offset], values[offset + 1], values[offset + 2]]
}

/// Reads four consecutive values as a `wxyz` quaternion.
pub(crate) fn vec4(values: &[f32], offset: usize) -> [f32; 4] {
    [
        values[offset],
        values[offset + 1],
        values[offset + 2],
        values[offset + 3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUARTER_TURN_Z: [f32; 4] = [0.707_106_77, 0.0, 0.0, 0.707_106_77];

    fn assert_close(actual: [f32; 3], expected: [f32; 3]) {
        for (found, wanted) in actual.iter().zip(expected) {
            assert!(
                (found - wanted).abs() <= 1.0e-6,
                "{actual:?} differs from {expected:?}"
            );
        }
    }

    #[test]
    fn quat_rotation_matches_the_axis_angle_definition() {
        assert_close(rotate(QUARTER_TURN_Z, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn quat_inverse_undoes_the_rotation() {
        let rotated = rotate(QUARTER_TURN_Z, [0.3, -0.2, 0.5]);
        assert_close(
            rotate(quat_inverse(QUARTER_TURN_Z), rotated),
            [0.3, -0.2, 0.5],
        );
    }

    #[test]
    fn canonical_chooses_the_nonnegative_scalar_hemisphere() {
        let negative = [-1.0, 0.0, 0.0, 0.0];
        assert_eq!(quat_canonical(negative), [1.0, 0.0, 0.0, 0.0]);
        let half_turn = [0.0, -1.0, 0.0, 0.0];
        assert_eq!(quat_canonical(half_turn), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn axis_angle_normalises_the_axis() {
        assert_eq!(
            axis_angle([0.0, 0.0, 4.0], core::f32::consts::FRAC_PI_2),
            QUARTER_TURN_Z
        );
        assert_eq!(axis_angle([0.0, 0.0, 0.0], 1.0), [1.0, 0.0, 0.0, 0.0]);
    }
}
