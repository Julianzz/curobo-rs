// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rigid transforms in `SE(3)`.

use std::ops::Mul;

use crate::error::MathError;
use crate::mat3::{Mat3, ROTATION_TOLERANCE};
use crate::quat::Quat;
use crate::vec3::Vec3;

/// A rigid transform: a proper rotation followed by a translation.
///
/// Composition follows the cuRobo convention `a.compose(b) = matrix(a) * matrix(b)`,
/// so `a.compose(b)` applies `b` first. `to_matrix` is the standard homogeneous
/// `4x4` form with the translation in the last column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Se3 {
    rotation: Mat3,
    translation: Vec3,
}

impl Se3 {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        rotation: Mat3::IDENTITY,
        translation: Vec3::ZERO,
    };

    /// Build from a rotation and a translation.
    ///
    /// # Errors
    ///
    /// Returns [`Mat3::validate_rotation`] errors when `rotation` is not a
    /// proper rotation.
    pub fn new(rotation: Mat3, translation: Vec3) -> Result<Self, MathError> {
        rotation.validate_rotation()?;
        Ok(Self {
            rotation,
            translation,
        })
    }

    /// Build from a position and a `wxyz` rotation quaternion.
    ///
    /// # Errors
    ///
    /// Returns the [`Quat::to_mat3`] errors.
    pub fn from_position_quaternion(position: Vec3, quaternion: Quat) -> Result<Self, MathError> {
        Ok(Self {
            rotation: quaternion.to_mat3()?,
            translation: position,
        })
    }

    /// Build from a homogeneous `4x4` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFinite`] for a NaN or infinite entry,
    /// [`MathError::NonRigidMatrix`] when the bottom row is not
    /// `[0, 0, 0, 1]`, and [`Mat3::validate_rotation`] errors for the `3x3`
    /// rotation block.
    pub fn from_matrix(matrix: [[f32; 4]; 4]) -> Result<Self, MathError> {
        for row in matrix {
            for value in row {
                if !value.is_finite() {
                    return Err(MathError::NonFinite {
                        name: "homogeneous matrix element",
                        value,
                    });
                }
            }
        }
        let bottom_row = matrix[3];
        let expected = [0.0, 0.0, 0.0, 1.0];
        if bottom_row
            .iter()
            .zip(expected)
            .any(|(actual, target)| (actual - target).abs() > ROTATION_TOLERANCE)
        {
            return Err(MathError::NonRigidMatrix { bottom_row });
        }
        let rotation = Mat3::new([
            [matrix[0][0], matrix[0][1], matrix[0][2]],
            [matrix[1][0], matrix[1][1], matrix[1][2]],
            [matrix[2][0], matrix[2][1], matrix[2][2]],
        ])?;
        let translation = Vec3::new(matrix[0][3], matrix[1][3], matrix[2][3])?;
        Self::new(rotation, translation)
    }

    /// Homogeneous `4x4` matrix with the translation in the last column.
    pub fn to_matrix(self) -> [[f32; 4]; 4] {
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = self.rotation.to_rows();
        let [x, y, z] = self.translation.to_array();
        [
            [m00, m01, m02, x],
            [m10, m11, m12, y],
            [m20, m21, m22, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    /// Rotation block.
    pub fn rotation(self) -> Mat3 {
        self.rotation
    }

    /// Translation.
    pub fn translation(self) -> Vec3 {
        self.translation
    }

    /// Rotation quaternion with canonical positive `w`.
    ///
    /// # Errors
    ///
    /// Returns the [`Mat3::to_quat`] errors.
    pub fn quaternion(self) -> Result<Quat, MathError> {
        self.rotation.to_quat()
    }

    /// Compose with `other`: `self * other`, applying `other` first.
    pub fn compose(self, other: Self) -> Self {
        Self {
            rotation: self.rotation * other.rotation,
            translation: (self.rotation * other.translation) + self.translation,
        }
    }

    /// Inverse transform `R^T, -R^T t`.
    pub fn inverse(self) -> Self {
        let rotation = self.rotation.transpose();
        Self {
            rotation,
            translation: -(rotation * self.translation),
        }
    }

    /// Apply the rotation and translation to a point.
    pub fn transform_point(self, point: Vec3) -> Vec3 {
        (self.rotation * point) + self.translation
    }

    /// Apply the rotation to a direction, without the translation.
    pub fn transform_vector(self, vector: Vec3) -> Vec3 {
        self.rotation * vector
    }
}

impl Mul for Se3 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        self.compose(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    fn quarter_turn_z() -> Se3 {
        Se3::from_position_quaternion(
            Vec3::new(1.0, 2.0, 3.0).unwrap(),
            Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn identity_leaves_points_and_vectors_unchanged() {
        let point = Vec3::new(0.5, -1.0, 2.0).unwrap();
        assert_eq!(Se3::IDENTITY.transform_point(point), point);
        assert_eq!(Se3::IDENTITY.transform_vector(point), point);
        assert_eq!(Se3::IDENTITY.to_matrix()[3], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn transform_point_applies_rotation_then_translation() {
        let transform = quarter_turn_z();
        let rotated = transform.transform_point(Vec3::X);
        assert!((rotated.x() - 1.0).abs() < 1e-6);
        assert!((rotated.y() - 3.0).abs() < 1e-6);
        assert!((rotated.z() - 3.0).abs() < 1e-6);
        let vector = transform.transform_vector(Vec3::X);
        assert!((vector.y() - 1.0).abs() < 1e-6);
        assert!(vector.z().abs() < 1e-6);
    }

    #[test]
    fn matrix_round_trip_preserves_the_transform() {
        let transform = quarter_turn_z();
        let round_trip = Se3::from_matrix(transform.to_matrix()).unwrap();
        assert_eq!(round_trip.to_matrix(), transform.to_matrix());
        let quaternion = round_trip.quaternion().unwrap();
        assert!((quaternion.z() - FRAC_1_SQRT_2).abs() < 1e-6);
        assert!(quaternion.w() > 0.0);
    }

    #[test]
    fn inverse_undoes_the_transform() {
        let transform = quarter_turn_z();
        let point = Vec3::new(-0.3, 0.7, 1.4).unwrap();
        let round_trip = transform
            .inverse()
            .transform_point(transform.transform_point(point));
        for (actual, expected) in round_trip.to_array().iter().zip(point.to_array()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn non_orthonormal_rotation_is_a_typed_error() {
        let scaled = Mat3::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
        assert!(matches!(
            Se3::new(scaled, Vec3::ZERO),
            Err(MathError::NonOrthonormalMatrix { .. })
        ));
        let mut matrix = quarter_turn_z().to_matrix();
        matrix[3] = [0.0, 0.0, 0.0, 2.0];
        assert!(matches!(
            Se3::from_matrix(matrix),
            Err(MathError::NonRigidMatrix { .. })
        ));
    }

    #[test]
    fn non_finite_homogeneous_entries_are_typed_errors() {
        let mut matrix = Se3::IDENTITY.to_matrix();
        matrix[1][1] = f32::NAN;
        assert!(matches!(
            Se3::from_matrix(matrix),
            Err(MathError::NonFinite {
                name: "homogeneous matrix element",
                ..
            })
        ));
    }

    #[test]
    fn zero_norm_quaternion_is_rejected() {
        assert!(matches!(
            Se3::from_position_quaternion(Vec3::ZERO, Quat::new(0.0, 0.0, 0.0, 0.0).unwrap()),
            Err(MathError::ZeroNormQuaternion)
        ));
    }
}
