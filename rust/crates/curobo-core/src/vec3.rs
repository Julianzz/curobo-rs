// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Three-component float32 vectors.

use std::ops::{Add, Mul, Neg, Sub};

use crate::error::MathError;

/// A three-component `f32` vector in meters or radians.
///
/// Construction rejects NaN and infinite components so invalid geometry fails
/// at the boundary instead of propagating silently through a transform.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    /// The zero vector.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// The unit `x` axis.
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };

    /// The unit `y` axis.
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };

    /// The unit `z` axis.
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// Build a vector, rejecting NaN or infinite components.
    pub fn new(x: f32, y: f32, z: f32) -> Result<Self, MathError> {
        let vector = Self { x, y, z };
        vector.check_finite()?;
        Ok(vector)
    }

    /// Build a vector from `[x, y, z]`, rejecting NaN or infinite components.
    pub fn from_array(values: [f32; 3]) -> Result<Self, MathError> {
        Self::new(values[0], values[1], values[2])
    }

    /// Components as `[x, y, z]`.
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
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

    /// Dot product.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product `self x other`.
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Squared Euclidean norm.
    pub fn norm_squared(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean norm.
    pub fn norm(self) -> f32 {
        self.norm_squared().sqrt()
    }

    /// Unit vector in the same direction.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroNormVector`] for a zero-length vector and
    /// [`MathError::NonFinite`] when squaring the components overflows.
    pub fn normalized(self) -> Result<Self, MathError> {
        let norm = self.norm();
        if !norm.is_finite() {
            return Err(MathError::NonFinite {
                name: "vector norm",
                value: norm,
            });
        }
        if norm <= 0.0 {
            return Err(MathError::ZeroNormVector { name: "vector" });
        }
        Ok(Self {
            x: self.x / norm,
            y: self.y / norm,
            z: self.z / norm,
        })
    }

    /// Whether every component is finite.
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    fn check_finite(self) -> Result<(), MathError> {
        for (name, value) in [("x", self.x), ("y", self.y), ("z", self.z)] {
            if !value.is_finite() {
                return Err(MathError::NonFinite { name, value });
            }
        }
        Ok(())
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

impl Neg for Vec3 {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_and_products_are_cartesian() {
        let a = Vec3::new(1.0, 2.0, 3.0).unwrap();
        let b = Vec3::new(4.0, 5.0, 6.0).unwrap();
        assert_eq!((a + b).to_array(), [5.0, 7.0, 9.0]);
        assert_eq!((b - a).to_array(), [3.0, 3.0, 3.0]);
        assert_eq!((a * 2.0).to_array(), [2.0, 4.0, 6.0]);
        assert_eq!((-a).to_array(), [-1.0, -2.0, -3.0]);
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(Vec3::X.cross(Vec3::Y).to_array(), Vec3::Z.to_array());
        assert!((a.norm() - 14.0f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn normalize_returns_a_unit_vector() {
        let unit = Vec3::new(3.0, 0.0, 4.0).unwrap().normalized().unwrap();
        assert!((unit.norm() - 1.0).abs() < 1e-6);
        assert!((unit.z() - 0.8).abs() < 1e-6);
    }

    #[test]
    fn zero_vector_is_a_typed_error() {
        assert_eq!(
            Vec3::ZERO.normalized(),
            Err(MathError::ZeroNormVector { name: "vector" })
        );
    }

    #[test]
    fn non_finite_components_are_typed_errors() {
        assert!(matches!(
            Vec3::new(0.0, f32::INFINITY, 0.0),
            Err(MathError::NonFinite { name: "y", .. })
        ));
        assert!(matches!(
            Vec3::from_array([f32::NAN, 0.0, 0.0]),
            Err(MathError::NonFinite { name: "x", .. })
        ));
        assert!(matches!(
            Vec3::new(1.0e38, 0.0, 0.0).unwrap().normalized(),
            Err(MathError::NonFinite {
                name: "vector norm",
                ..
            })
        ));
    }
}
