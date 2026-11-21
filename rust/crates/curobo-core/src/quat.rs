// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `wxyz` rotation quaternions.

use std::ops::{Mul, Neg};

use crate::error::MathError;
use crate::mat3::Mat3;
use crate::vec3::Vec3;

/// A rotation quaternion stored scalar-first as `wxyz`, the cuRobo layout.
///
/// The components are not normalized on construction so non-unit inputs can be
/// passed through unchanged; use [`Quat::normalize`] before composing rotations
/// or converting to a matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    w: f32,
    x: f32,
    y: f32,
    z: f32,
}

impl Quat {
    /// The identity rotation `[1, 0, 0, 0]`.
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Build a quaternion from `w`, `x`, `y`, `z` in that order.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFinite`] for a NaN or infinite component.
    pub fn new(w: f32, x: f32, y: f32, z: f32) -> Result<Self, MathError> {
        for (name, value) in [("w", w), ("x", x), ("y", y), ("z", z)] {
            if !value.is_finite() {
                return Err(MathError::NonFinite { name, value });
            }
        }
        Ok(Self { w, x, y, z })
    }

    /// Build a quaternion from `[w, x, y, z]` in that order.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFinite`] for a NaN or infinite component.
    pub fn from_array(values: [f32; 4]) -> Result<Self, MathError> {
        Self::new(values[0], values[1], values[2], values[3])
    }

    /// Components as `[w, x, y, z]`.
    pub fn to_array(self) -> [f32; 4] {
        [self.w, self.x, self.y, self.z]
    }

    /// Scalar `w` component.
    pub fn w(self) -> f32 {
        self.w
    }

    /// `x` component.
    pub fn x(self) -> f32 {
        self.x
    }

    /// `y` component.
    pub fn y(self) -> f32 {
        self.y
    }

    /// `z` component.
    pub fn z(self) -> f32 {
        self.z
    }

    /// Vector part `[x, y, z]`.
    pub fn vector(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z).expect("quaternion components are finite")
    }

    /// Squared Euclidean norm.
    pub fn norm_squared(self) -> f32 {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Euclidean norm.
    pub fn norm(self) -> f32 {
        self.norm_squared().sqrt()
    }

    /// Normalize to unit length and flip the sign so `w >= 0`.
    ///
    /// This mirrors `curobo._src.geom.quaternion.normalize_quaternion`, except
    /// that the Python path substitutes a unit norm for a norm at or below
    /// `1e-7` and would keep a zero quaternion; the port rejects it so an
    /// invalid rotation fails loudly.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroNormQuaternion`] when the norm is at or below
    /// `1e-7`, and [`MathError::NonFinite`] when squaring the components
    /// overflows.
    pub fn normalize(self) -> Result<Self, MathError> {
        let norm = self.norm();
        if !norm.is_finite() {
            return Err(MathError::NonFinite {
                name: "quaternion norm",
                value: norm,
            });
        }
        if norm <= 1.0e-7 {
            return Err(MathError::ZeroNormQuaternion);
        }
        let normalized = Self {
            w: self.w / norm,
            x: self.x / norm,
            y: self.y / norm,
            z: self.z / norm,
        };
        Ok(if normalized.w < 0.0 {
            -normalized
        } else {
            normalized
        })
    }

    /// Conjugate `[w, -x, -y, -z]`.
    pub fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Multiplicative inverse `conjugate / |q|^2`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroNormQuaternion`] for a zero-norm quaternion.
    pub fn inverse(self) -> Result<Self, MathError> {
        let norm_squared = self.norm_squared();
        if !norm_squared.is_finite() {
            return Err(MathError::NonFinite {
                name: "quaternion norm squared",
                value: norm_squared,
            });
        }
        if norm_squared <= 1.0e-14 {
            return Err(MathError::ZeroNormQuaternion);
        }
        let conjugate = self.conjugate();
        Ok(Self {
            w: conjugate.w / norm_squared,
            x: conjugate.x / norm_squared,
            y: conjugate.y / norm_squared,
            z: conjugate.z / norm_squared,
        })
    }

    /// Dot product, equal to `cos(theta / 2)` for unit quaternions.
    pub fn dot(self, other: Self) -> f32 {
        self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Rotation matrix of this quaternion, renormalized first.
    ///
    /// # Errors
    ///
    /// Returns the [`Quat::normalize`] errors.
    pub fn to_mat3(self) -> Result<Mat3, MathError> {
        let q = self.normalize()?;
        let (w, x, y, z) = (q.w, q.x, q.y, q.z);
        Mat3::new([
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ])
    }

    /// Quaternion of a rotation matrix with canonical positive `w`.
    ///
    /// # Errors
    ///
    /// Returns [`Mat3::to_quat`] errors.
    pub fn from_mat3(matrix: Mat3) -> Result<Self, MathError> {
        matrix.to_quat()
    }
}

impl Mul for Quat {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + rhs.w * self.x + self.y * rhs.z - rhs.y * self.z,
            y: self.w * rhs.y + rhs.w * self.y + self.z * rhs.x - rhs.z * self.x,
            z: self.w * rhs.z + rhs.w * self.z + self.x * rhs.y - rhs.x * self.y,
        }
    }
}

impl Neg for Quat {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            w: -self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    #[test]
    fn components_are_scalar_first_wxyz() {
        let quat = Quat::new(0.25, 0.5, 0.75, 1.0).unwrap();
        assert_eq!(quat.to_array(), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(quat.w(), 0.25);
        assert_eq!(quat.vector().to_array(), [0.5, 0.75, 1.0]);
        assert_eq!(Quat::IDENTITY.to_array(), [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn z_rotation_uses_the_fourth_component() {
        let quat = Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2).unwrap();
        let rotated = quat.to_mat3().unwrap().mul_vec(Vec3::X);
        assert!((rotated.x()).abs() < 1e-6);
        assert!((rotated.y() - 1.0).abs() < 1e-6);
        assert!(rotated.z().abs() < 1e-6);
    }

    #[test]
    fn normalize_canonicalizes_a_positive_w() {
        let normalized = Quat::new(-2.0, 0.0, 0.0, 0.0).unwrap().normalize().unwrap();
        assert_eq!(normalized.to_array(), [1.0, 0.0, 0.0, 0.0]);
        let scaled = Quat::new(2.0, 0.0, 2.0, 0.0).unwrap().normalize().unwrap();
        assert!((scaled.to_array()[0] - FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((scaled.to_array()[2] - FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn zero_norm_quaternion_is_a_typed_error() {
        assert_eq!(
            Quat::new(0.0, 0.0, 0.0, 0.0).unwrap().normalize(),
            Err(MathError::ZeroNormQuaternion)
        );
        assert_eq!(
            Quat::new(0.0, 0.0, 0.0, 0.0).unwrap().inverse(),
            Err(MathError::ZeroNormQuaternion)
        );
        assert_eq!(
            Quat::new(0.0, 0.0, 0.0, 0.0).unwrap().to_mat3(),
            Err(MathError::ZeroNormQuaternion)
        );
    }

    #[test]
    fn non_finite_components_are_typed_errors() {
        assert!(matches!(
            Quat::new(f32::NAN, 0.0, 0.0, 0.0),
            Err(MathError::NonFinite { name: "w", .. })
        ));
        assert!(matches!(
            Quat::from_array([1.0, 0.0, f32::INFINITY, 0.0]),
            Err(MathError::NonFinite { name: "y", .. })
        ));
        assert!(matches!(
            Quat::new(1.0e38, 0.0, 0.0, 0.0).unwrap().normalize(),
            Err(MathError::NonFinite {
                name: "quaternion norm",
                ..
            })
        ));
    }

    #[test]
    fn hamilton_product_matches_a_known_pair() {
        let quarter_z = Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2).unwrap();
        let product = quarter_z * quarter_z;
        assert!((product.to_array()[0]).abs() < 1e-6);
        assert!((product.to_array()[3] - 1.0).abs() < 1e-6);
        assert_eq!(
            Quat::IDENTITY * Quat::IDENTITY,
            Quat::IDENTITY,
            "identity composes with itself"
        );
    }

    #[test]
    fn inverse_undoes_a_rotation() {
        let quat = Quat::new(0.36, -0.48, 0.48, 0.64)
            .unwrap()
            .normalize()
            .unwrap();
        let identity = (quat * quat.inverse().unwrap()).normalize().unwrap();
        for (actual, expected) in identity.to_array().iter().zip(Quat::IDENTITY.to_array()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
