// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Row-major `3x3` float32 matrices.

use std::ops::Mul;

use crate::error::MathError;
use crate::quat::Quat;
use crate::vec3::Vec3;

/// Largest accepted entry error when checking `R^T R = I` and `det(R) = +1`.
pub const ROTATION_TOLERANCE: f32 = 1.0e-4;

/// A row-major `3x3` matrix.
///
/// A matrix built from [`Mat3::new`] may be any finite matrix; the rotation
/// checks run in [`Mat3::validate_rotation`], [`Mat3::to_quat`], and
/// [`crate::se3::Se3::new`], so a non-rigid matrix is never mistaken for a
/// rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    rows: [[f32; 3]; 3],
}

impl Mat3 {
    /// The identity matrix.
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// Build from row-major rows.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFinite`] for a NaN or infinite entry.
    pub fn new(rows: [[f32; 3]; 3]) -> Result<Self, MathError> {
        for row in rows {
            for value in row {
                if !value.is_finite() {
                    return Err(MathError::NonFinite {
                        name: "matrix element",
                        value,
                    });
                }
            }
        }
        Ok(Self { rows })
    }

    /// Build from three rows.
    pub fn from_rows(row0: Vec3, row1: Vec3, row2: Vec3) -> Self {
        Self {
            rows: [row0.to_array(), row1.to_array(), row2.to_array()],
        }
    }

    /// Rows as `[[f32; 3]; 3]`.
    pub fn to_rows(self) -> [[f32; 3]; 3] {
        self.rows
    }

    /// One row.
    pub fn row(self, index: usize) -> Vec3 {
        let row = self.rows[index];
        Vec3::new(row[0], row[1], row[2]).expect("matrix entries are finite")
    }

    /// One column.
    pub fn column(self, index: usize) -> Vec3 {
        Vec3::new(
            self.rows[0][index],
            self.rows[1][index],
            self.rows[2][index],
        )
        .expect("matrix entries are finite")
    }

    /// Transpose.
    pub fn transpose(self) -> Self {
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = self.rows;
        Self {
            rows: [[m00, m10, m20], [m01, m11, m21], [m02, m12, m22]],
        }
    }

    /// Determinant.
    pub fn determinant(self) -> f32 {
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = self.rows;
        m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
            + m02 * (m10 * m21 - m11 * m20)
    }

    /// Matrix-vector product `self * vector`.
    pub fn mul_vec(self, vector: Vec3) -> Vec3 {
        let v = vector.to_array();
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = self.rows;
        Vec3::new(
            m00 * v[0] + m01 * v[1] + m02 * v[2],
            m10 * v[0] + m11 * v[1] + m12 * v[2],
            m20 * v[0] + m21 * v[1] + m22 * v[2],
        )
        .expect("products of finite entries are finite")
    }

    /// Rotation matrix of a quaternion, renormalized first.
    ///
    /// # Errors
    ///
    /// Returns the [`Quat::normalize`] errors.
    pub fn from_quat(quat: Quat) -> Result<Self, MathError> {
        quat.to_mat3()
    }

    /// Quaternion of this matrix with canonical positive `w`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonOrthonormalMatrix`] when the matrix is not a
    /// proper rotation.
    pub fn to_quat(self) -> Result<Quat, MathError> {
        self.validate_rotation()?;
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = self.rows;
        let trace = m00 + m11 + m22;
        let components = if trace > 0.0 {
            let scale = 2.0 * (trace + 1.0).sqrt();
            [
                0.25 * scale,
                (m21 - m12) / scale,
                (m02 - m20) / scale,
                (m10 - m01) / scale,
            ]
        } else if m00 > m11 && m00 > m22 {
            let scale = 2.0 * (1.0 + m00 - m11 - m22).sqrt();
            [
                (m21 - m12) / scale,
                0.25 * scale,
                (m01 + m10) / scale,
                (m02 + m20) / scale,
            ]
        } else if m11 > m22 {
            let scale = 2.0 * (1.0 + m11 - m00 - m22).sqrt();
            [
                (m02 - m20) / scale,
                (m01 + m10) / scale,
                0.25 * scale,
                (m12 + m21) / scale,
            ]
        } else {
            let scale = 2.0 * (1.0 + m22 - m00 - m11).sqrt();
            [
                (m10 - m01) / scale,
                (m02 + m20) / scale,
                (m12 + m21) / scale,
                0.25 * scale,
            ]
        };
        Quat::from_array(components)?.normalize()
    }

    /// Check that this matrix is a proper rotation (`R^T R = I`, `det(R) = +1`).
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonOrthonormalMatrix`] with the measured
    /// orthonormality and determinant errors when either exceeds
    /// [`ROTATION_TOLERANCE`].
    pub fn validate_rotation(self) -> Result<(), MathError> {
        let transpose = self.transpose();
        let mut orthonormal_error = 0.0f32;
        for row in 0..3 {
            for column in 0..3 {
                let dot = transpose.row(row).dot(self.column(column));
                let target = if row == column { 1.0 } else { 0.0 };
                orthonormal_error = orthonormal_error.max((dot - target).abs());
            }
        }
        let determinant_error = (self.determinant() - 1.0).abs();
        if orthonormal_error > ROTATION_TOLERANCE || determinant_error > ROTATION_TOLERANCE {
            return Err(MathError::NonOrthonormalMatrix {
                orthonormal_error,
                determinant_error,
            });
        }
        Ok(())
    }
}

impl Mul for Mat3 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let rhs_columns = [
            rhs.column(0).to_array(),
            rhs.column(1).to_array(),
            rhs.column(2).to_array(),
        ];
        let mut rows = [[0.0f32; 3]; 3];
        for (row_index, row) in rows.iter_mut().enumerate() {
            let left = self.rows[row_index];
            for (column_index, value) in row.iter_mut().enumerate() {
                let right = rhs_columns[column_index];
                *value = left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
            }
        }
        Self { rows }
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;

    fn mul(self, rhs: Vec3) -> Vec3 {
        self.mul_vec(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    #[test]
    fn rows_and_columns_are_row_major() {
        let matrix = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]).unwrap();
        assert_eq!(matrix.row(1).to_array(), [4.0, 5.0, 6.0]);
        assert_eq!(matrix.column(1).to_array(), [2.0, 5.0, 8.0]);
        assert_eq!(matrix.mul_vec(Vec3::Y).to_array(), [2.0, 5.0, 8.0]);
        assert_eq!(matrix.to_rows()[2], [7.0, 8.0, 9.0]);
    }

    #[test]
    fn z_quarter_turn_columns_are_basis_images() {
        let quat = Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2).unwrap();
        let matrix = Mat3::from_quat(quat).unwrap();
        let x = matrix.column(0).to_array();
        assert!(x[0].abs() < 1e-6);
        assert!((x[1] - 1.0).abs() < 1e-6);
        assert!(x[2].abs() < 1e-6);
        assert_eq!(matrix.row(2).to_array(), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn transpose_inverts_a_rotation_and_round_trips_the_quaternion() {
        let quat = Quat::new(0.5, -0.5, 0.5, 0.5).unwrap().normalize().unwrap();
        let matrix = Mat3::from_quat(quat).unwrap();
        let product = matrix.transpose() * matrix;
        let identity = Mat3::IDENTITY.to_rows();
        for (row, expected_row) in product.to_rows().iter().zip(identity) {
            for (value, expected) in row.iter().zip(expected_row) {
                assert!((value - expected).abs() < 1e-6);
            }
        }
        assert!((matrix.determinant() - 1.0).abs() < 1e-6);
        let round_trip = matrix.to_quat().unwrap();
        for (actual, expected) in round_trip.to_array().iter().zip(quat.to_array()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn non_orthonormal_matrix_is_a_typed_error() {
        let scaled = Mat3::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
        assert!(matches!(
            scaled.to_quat(),
            Err(MathError::NonOrthonormalMatrix { .. })
        ));
        assert!(matches!(
            scaled.validate_rotation(),
            Err(MathError::NonOrthonormalMatrix { .. })
        ));
        let reflection = Mat3::new([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        assert!(matches!(
            reflection.to_quat(),
            Err(MathError::NonOrthonormalMatrix {
                determinant_error,
                ..
            }) if (determinant_error - 2.0).abs() < 1e-6
        ));
    }

    #[test]
    fn non_finite_entries_are_typed_errors() {
        assert!(matches!(
            Mat3::new([[1.0, 0.0, 0.0], [0.0, f32::NAN, 0.0], [0.0, 0.0, 1.0]]),
            Err(MathError::NonFinite {
                name: "matrix element",
                ..
            })
        ));
    }
}
