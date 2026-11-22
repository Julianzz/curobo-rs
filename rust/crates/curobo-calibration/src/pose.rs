// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimal `f32` rigid pose used by the shared refinement entry points.

use crate::error::CalibrationError;

/// A rigid transform with translation in meters and a `wxyz` quaternion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Translation `[x, y, z]`.
    pub translation: [f32; 3],
    /// Rotation `[w, x, y, z]`; normalized on construction.
    pub quaternion: [f32; 4],
}

impl Pose {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        translation: [0.0; 3],
        quaternion: [1.0, 0.0, 0.0, 0.0],
    };

    /// Build a pose from translation and an unnormalized `wxyz` quaternion.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::NonFiniteInput`] for non-finite components
    /// or a zero-length quaternion.
    pub fn new(translation: [f32; 3], quaternion: [f32; 4]) -> Result<Self, CalibrationError> {
        if !translation
            .iter()
            .chain(quaternion.iter())
            .all(|v| v.is_finite())
        {
            return Err(CalibrationError::NonFiniteInput);
        }
        let norm = (quaternion.iter().map(|v| v * v).sum::<f32>()).sqrt();
        if norm <= 1e-8 {
            return Err(CalibrationError::NonFiniteInput);
        }
        Ok(Self {
            translation,
            quaternion: quaternion.map(|v| v / norm),
        })
    }

    /// Rotation matrix in row-major order.
    pub fn rotation_matrix(self) -> [[f32; 3]; 3] {
        let [w, x, y, z] = self.quaternion;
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

    /// Apply the transform to a point.
    pub fn transform_point(self, point: [f32; 3]) -> [f32; 3] {
        let r = self.rotation_matrix();
        [
            r[0][0] * point[0] + r[0][1] * point[1] + r[0][2] * point[2] + self.translation[0],
            r[1][0] * point[0] + r[1][1] * point[1] + r[1][2] * point[2] + self.translation[1],
            r[2][0] * point[0] + r[2][1] * point[1] + r[2][2] * point[2] + self.translation[2],
        ]
    }

    /// Apply the inverse transform to a point.
    pub fn inverse_transform_point(self, point: [f32; 3]) -> [f32; 3] {
        let r = self.rotation_matrix();
        let d = [
            point[0] - self.translation[0],
            point[1] - self.translation[1],
            point[2] - self.translation[2],
        ];
        [
            r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
            r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
            r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
        ]
    }

    /// Apply a left `SE(3)` perturbation `[vx, vy, vz, wx, wy, wz]`.
    pub fn apply_delta(self, delta: [f32; 6]) -> Self {
        let omega = [delta[3], delta[4], delta[5]];
        let theta = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
        let skew = [
            [0.0, -omega[2], omega[1]],
            [omega[2], 0.0, -omega[0]],
            [-omega[1], omega[0], 0.0],
        ];
        let (rd, v) = if theta < 1e-6 {
            (
                [
                    [1.0 + skew[0][0], skew[0][1], skew[0][2]],
                    [skew[1][0], 1.0 + skew[1][1], skew[1][2]],
                    [skew[2][0], skew[2][1], 1.0 + skew[2][2]],
                ],
                [
                    delta[0]
                        + 0.5
                            * (skew[0][0] * delta[0]
                                + skew[0][1] * delta[1]
                                + skew[0][2] * delta[2]),
                    delta[1]
                        + 0.5
                            * (skew[1][0] * delta[0]
                                + skew[1][1] * delta[1]
                                + skew[1][2] * delta[2]),
                    delta[2]
                        + 0.5
                            * (skew[2][0] * delta[0]
                                + skew[2][1] * delta[1]
                                + skew[2][2] * delta[2]),
                ],
            )
        } else {
            let a = theta.sin() / theta;
            let b = (1.0 - theta.cos()) / (theta * theta);
            let c = (theta - theta.sin()) / (theta * theta * theta);
            let mut rd = [[0.0_f32; 3]; 3];
            let mut v = [0.0_f32; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let skew2 = (0..3).map(|k| skew[i][k] * skew[k][j]).sum::<f32>();
                    rd[i][j] = (if i == j { 1.0 } else { 0.0 }) + a * skew[i][j] + b * skew2;
                    v[i] += (if i == j { 1.0 } else { 0.0 }) * delta[j]
                        + b * skew[i][j] * delta[j]
                        + c * skew2 * delta[j];
                }
            }
            (rd, v)
        };
        let r = self.rotation_matrix();
        let mut rotated = [[0.0_f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rotated[i][j] = (0..3).map(|k| rd[i][k] * r[k][j]).sum();
            }
        }
        let translation = [
            (0..3).map(|k| rd[0][k] * self.translation[k]).sum::<f32>() + v[0],
            (0..3).map(|k| rd[1][k] * self.translation[k]).sum::<f32>() + v[1],
            (0..3).map(|k| rd[2][k] * self.translation[k]).sum::<f32>() + v[2],
        ];
        let quaternion = quaternion_from_matrix(rotated);
        Self {
            translation,
            quaternion,
        }
    }
}

fn quaternion_from_matrix(m: [[f32; 3]; 3]) -> [f32; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        let w = 0.25 * s;
        let x = (m[2][1] - m[1][2]) / s;
        let y = (m[0][2] - m[2][0]) / s;
        let z = (m[1][0] - m[0][1]) / s;
        [w, x, y, z]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        let w = (m[2][1] - m[1][2]) / s;
        let x = 0.25 * s;
        let y = (m[0][1] + m[1][0]) / s;
        let z = (m[0][2] + m[2][0]) / s;
        [w, x, y, z]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        let w = (m[0][2] - m[2][0]) / s;
        let x = (m[0][1] + m[1][0]) / s;
        let y = 0.25 * s;
        let z = (m[1][2] + m[2][1]) / s;
        [w, x, y, z]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        let w = (m[1][0] - m[0][1]) / s;
        let x = (m[0][2] + m[2][0]) / s;
        let y = (m[1][2] + m[2][1]) / s;
        let z = 0.25 * s;
        [w, x, y, z]
    }
}
