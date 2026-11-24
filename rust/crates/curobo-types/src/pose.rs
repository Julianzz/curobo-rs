// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Batched rigid poses: position plus `wxyz` quaternion.

use curobo_core::{Mat3, MathError, Quat, Se3, Vec3};

use crate::error::{ShapeError, TypeError};
use crate::tensor::{Tensor, broadcast_shape, require_last_dimension, require_nonzero_dims};

/// A batch of rigid poses, stored as `[..., 3]` positions and `[..., 4]` `wxyz`
/// quaternions with matching batch dimensions.
///
/// The last dimension of `position` is `xyz` in meters and the last dimension of
/// `quaternion` is `wxyz`. Every batch dimension precedes them, so a single pose
/// is `[1, 3]`/`[1, 4]` and a planner horizon is `[B, H, 3]`/`[B, H, 4]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    position: Tensor,
    quaternion: Tensor,
}

impl Pose {
    /// Build a pose batch from matching position and quaternion tensors.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] when the last dimensions are not `3` and `4`,
    /// when the batch shapes differ, or when a dimension is zero.
    pub fn new(position: Tensor, quaternion: Tensor) -> Result<Self, TypeError> {
        require_last_dimension(&position, "pose.position", 3)?;
        require_last_dimension(&quaternion, "pose.quaternion", 4)?;
        require_nonzero_dims(&position, "pose.position")?;
        require_nonzero_dims(&quaternion, "pose.quaternion")?;
        let position_batch = &position.shape()[..position.rank() - 1];
        let quaternion_batch = &quaternion.shape()[..quaternion.rank() - 1];
        if position_batch != quaternion_batch {
            return Err(ShapeError::Mismatch {
                what: "pose batch shape",
                expected: position_batch.to_vec(),
                got: quaternion_batch.to_vec(),
            }
            .into());
        }
        Ok(Self {
            position,
            quaternion,
        })
    }

    /// Build a pose batch at `position` with identity rotation.
    ///
    /// # Errors
    ///
    /// Returns the [`Pose::new`] shape errors.
    pub fn from_position(position: Tensor) -> Result<Self, TypeError> {
        require_last_dimension(&position, "pose.position", 3)?;
        require_nonzero_dims(&position, "pose.position")?;
        let rows = position.len() / 3;
        let mut data = Vec::with_capacity(rows * 4);
        for _ in 0..rows {
            data.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
        let mut shape = position.shape()[..position.rank() - 1].to_vec();
        shape.push(4);
        Self::new(position, Tensor::new(&shape, data)?)
    }

    /// Build the identity pose `[1, 3]`/`[1, 4]`.
    pub fn identity() -> Self {
        Self {
            position: Tensor::new(&[1, 3], vec![0.0, 0.0, 0.0])
                .expect("the identity position layout is valid"),
            quaternion: Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0])
                .expect("the identity quaternion layout is valid"),
        }
    }

    /// Build one pose from `[x, y, z, qw, qx, qy, qz]`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError`] for a non-finite component.
    pub fn from_list(values: [f32; 7]) -> Result<Self, TypeError> {
        Self::from_xyz_wxyz(
            [values[0], values[1], values[2]],
            [values[3], values[4], values[5], values[6]],
        )
    }

    /// Build one pose from an `xyz` position and a `wxyz` quaternion.
    ///
    /// The quaternion is stored as given; normalize it before composing
    /// rotations when it comes from an external source.
    ///
    /// # Errors
    ///
    /// Returns [`MathError`] for a non-finite component.
    pub fn from_xyz_wxyz(position: [f32; 3], quaternion: [f32; 4]) -> Result<Self, TypeError> {
        let position = Vec3::from_array(position)?;
        let quaternion = Quat::from_array(quaternion)?;
        Self::new(
            Tensor::new(&[1, 3], position.to_array().to_vec())?,
            Tensor::new(&[1, 4], quaternion.to_array().to_vec())?,
        )
    }

    /// Build a pose batch from rigid transforms, one row per transform.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for an empty slice and [`MathError`] when a
    /// transform cannot produce a quaternion.
    pub fn from_se3(transforms: &[Se3]) -> Result<Self, TypeError> {
        if transforms.is_empty() {
            return Err(TypeError::value("transforms", "must not be empty"));
        }
        let mut position = Vec::with_capacity(transforms.len() * 3);
        let mut quaternion = Vec::with_capacity(transforms.len() * 4);
        for transform in transforms {
            position.extend_from_slice(&transform.translation().to_array());
            quaternion.extend_from_slice(&transform.quaternion()?.to_array());
        }
        Self::new(
            Tensor::new(&[transforms.len(), 3], position)?,
            Tensor::new(&[transforms.len(), 4], quaternion)?,
        )
    }

    /// Position tensor `[..., 3]`.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Mutable position tensor `[..., 3]`.
    pub fn position_mut(&mut self) -> &mut Tensor {
        &mut self.position
    }

    /// Quaternion tensor `[..., 4]` in `wxyz` order.
    pub fn quaternion(&self) -> &Tensor {
        &self.quaternion
    }

    /// Mutable quaternion tensor `[..., 4]` in `wxyz` order.
    pub fn quaternion_mut(&mut self) -> &mut Tensor {
        &mut self.quaternion
    }

    /// Mutable position and quaternion buffers of one pose batch.
    pub fn data_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (self.position.data_mut(), self.quaternion.data_mut())
    }

    /// Batch dimensions, excluding the trailing `3`/`4` component dimension.
    pub fn batch_shape(&self) -> &[usize] {
        &self.position.shape()[..self.position.rank() - 1]
    }

    /// Number of poses in the batch.
    pub fn rows(&self) -> usize {
        self.position.len() / 3
    }

    /// Extract one pose as a `[1, 3]`/`[1, 4]` batch.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Index`] when `row` is out of bounds.
    pub fn row(&self, row: usize) -> Result<Self, TypeError> {
        let rows = self.rows();
        if row >= rows {
            return Err(ShapeError::Index {
                what: "pose row",
                axis: 0,
                index: row,
                extent: rows,
            }
            .into());
        }
        Self::new(
            Tensor::new(&[1, 3], self.position.data()[row * 3..row * 3 + 3].to_vec())?,
            Tensor::new(
                &[1, 4],
                self.quaternion.data()[row * 4..row * 4 + 4].to_vec(),
            )?,
        )
    }

    /// Broadcast the batch dimensions to `batch_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError`] when a batch dimension cannot be broadcast.
    pub fn broadcast_to(&self, batch_shape: &[usize]) -> Result<Self, TypeError> {
        let mut position_shape = batch_shape.to_vec();
        position_shape.push(3);
        let mut quaternion_shape = batch_shape.to_vec();
        quaternion_shape.push(4);
        Self::new(
            self.position.broadcast_to(&position_shape)?,
            self.quaternion.broadcast_to(&quaternion_shape)?,
        )
    }

    /// Rigid transforms of every row, in row-major batch order.
    ///
    /// # Errors
    ///
    /// Returns [`MathError`] for a non-finite component or a zero-norm
    /// quaternion.
    pub fn to_se3(&self) -> Result<Vec<Se3>, MathError> {
        (0..self.rows()).map(|row| self.se3_at(row)).collect()
    }

    /// Rotation matrices of every row.
    ///
    /// # Errors
    ///
    /// Returns [`MathError`] for a non-finite or zero-norm quaternion.
    pub fn rotation_matrices(&self) -> Result<Vec<Mat3>, MathError> {
        (0..self.rows())
            .map(|row| Quat::from_array(read_quaternion(&self.quaternion, row))?.to_mat3())
            .collect()
    }

    /// Inverse of every pose.
    ///
    /// # Errors
    ///
    /// Returns [`MathError`] for a quaternion that has no inverse.
    pub fn inverse(&self) -> Result<Self, TypeError> {
        let rows = self.rows();
        let mut position = Vec::with_capacity(rows * 3);
        let mut quaternion = Vec::with_capacity(rows * 4);
        for transform in self.to_se3()? {
            let inverse = transform.inverse();
            position.extend_from_slice(&inverse.translation().to_array());
            quaternion.extend_from_slice(&inverse.quaternion()?.to_array());
        }
        let mut position_shape = self.batch_shape().to_vec();
        position_shape.push(3);
        let mut quaternion_shape = self.batch_shape().to_vec();
        quaternion_shape.push(4);
        Self::new(
            Tensor::new(&position_shape, position)?,
            Tensor::new(&quaternion_shape, quaternion)?,
        )
    }

    /// Compose with `other`, applying `other` first:
    /// `self * other` follows `curobo_core::Se3::compose`.
    ///
    /// Batch dimensions broadcast by NumPy rules. The resulting quaternion is
    /// canonical (its scalar part is nonnegative), which is the same rotation up
    /// to sign.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError`] when the batch shapes cannot broadcast and
    /// [`MathError`] for a quaternion that cannot be normalized.
    pub fn multiply(&self, other: &Self) -> Result<Self, TypeError> {
        let batch = broadcast_shape(self.batch_shape(), other.batch_shape())?;
        let left = self.broadcast_to(&batch)?;
        let right = other.broadcast_to(&batch)?;
        let rows = left.rows();
        let mut position = Vec::with_capacity(rows * 3);
        let mut quaternion = Vec::with_capacity(rows * 4);
        for row in 0..rows {
            let composed = left.se3_at(row)?.compose(right.se3_at(row)?);
            position.extend_from_slice(&composed.translation().to_array());
            quaternion.extend_from_slice(&composed.quaternion()?.to_array());
        }
        let mut position_shape = batch.clone();
        position_shape.push(3);
        let mut quaternion_shape = batch;
        quaternion_shape.push(4);
        Self::new(
            Tensor::new(&position_shape, position)?,
            Tensor::new(&quaternion_shape, quaternion)?,
        )
    }

    /// Apply this pose to `[..., 3]` points.
    ///
    /// The pose must have one row or exactly one row per point. That is stricter
    /// than NumPy broadcasting on purpose: a `[B]` pose applied to `[B, N, 3]`
    /// points has no unambiguous meaning.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] when the point layout does not match and
    /// [`MathError`] for a non-finite component.
    pub fn transform_points(&self, points: &Tensor) -> Result<Tensor, TypeError> {
        require_last_dimension(points, "pose.points", 3)?;
        require_nonzero_dims(points, "pose.points")?;
        let point_batch = &points.shape()[..points.rank() - 1];
        let pose_rows = self.rows();
        let point_rows = points.len() / 3;
        if pose_rows != 1 && (pose_rows != point_rows || self.batch_shape() != point_batch) {
            return Err(ShapeError::Mismatch {
                what: "pose batch for transform_points",
                expected: point_batch.to_vec(),
                got: self.batch_shape().to_vec(),
            }
            .into());
        }
        let mut data = Vec::with_capacity(point_rows * 3);
        for row in 0..point_rows {
            let transform = self.se3_at(if pose_rows == 1 { 0 } else { row })?;
            let point = Vec3::new(
                points.data()[row * 3],
                points.data()[row * 3 + 1],
                points.data()[row * 3 + 2],
            )?;
            data.extend_from_slice(&transform.transform_point(point).to_array());
        }
        let mut shape = point_batch.to_vec();
        shape.push(3);
        Ok(Tensor::new(&shape, data)?)
    }

    fn se3_at(&self, row: usize) -> Result<Se3, MathError> {
        Se3::from_position_quaternion(
            Vec3::from_array(read_position(&self.position, row))?,
            Quat::from_array(read_quaternion(&self.quaternion, row))?,
        )
    }
}

fn read_position(position: &Tensor, row: usize) -> [f32; 3] {
    let offset = row * 3;
    [
        position.data()[offset],
        position.data()[offset + 1],
        position.data()[offset + 2],
    ]
}

fn read_quaternion(quaternion: &Tensor, row: usize) -> [f32; 4] {
    let offset = row * 4;
    [
        quaternion.data()[offset],
        quaternion.data()[offset + 1],
        quaternion.data()[offset + 2],
        quaternion.data()[offset + 3],
    ]
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    fn quarter_turn_z() -> Pose {
        Pose::from_xyz_wxyz([1.0, 2.0, 3.0], [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2]).unwrap()
    }

    #[test]
    fn from_list_reads_xyz_then_wxyz() {
        let pose = Pose::from_list([0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(pose.position().shape(), [1, 3]);
        assert_eq!(pose.quaternion().shape(), [1, 4]);
        assert_eq!(pose.position().data(), [0.5, 0.0, 0.5]);
        assert_eq!(pose.quaternion().data(), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(pose.batch_shape(), [1]);
        assert_eq!(pose.rows(), 1);
    }

    #[test]
    fn from_position_fills_identity_rotations() {
        let pose = Pose::from_position(Tensor::new(&[2, 3], vec![1.0; 6]).unwrap()).unwrap();
        assert_eq!(pose.quaternion().shape(), [2, 4]);
        assert_eq!(
            pose.quaternion().data(),
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn se3_conversion_round_trips() {
        let pose = quarter_turn_z();
        let round_trip = Pose::from_se3(&pose.to_se3().unwrap()).unwrap();
        assert!(round_trip.position().all_close(pose.position(), 1.0e-6));
        assert!(round_trip.quaternion().all_close(pose.quaternion(), 1.0e-6));
        assert!(matches!(
            Pose::from_se3(&[]),
            Err(TypeError::Value {
                what: "transforms",
                ..
            })
        ));
    }

    #[test]
    fn inverse_undoes_the_pose() {
        let pose = quarter_turn_z();
        let identity = pose.multiply(&pose.inverse().unwrap()).unwrap();
        for (value, expected) in identity.position().data().iter().zip([0.0, 0.0, 0.0]) {
            assert_abs_diff_eq!(*value, expected, epsilon = 1.0e-6);
        }
        assert_abs_diff_eq!(identity.quaternion().data()[0], 1.0, epsilon = 1.0e-6);
        assert_abs_diff_eq!(identity.quaternion().data()[3], 0.0, epsilon = 1.0e-6);
    }

    #[test]
    fn multiply_broadcasts_a_single_pose_over_a_batch() {
        let left = Pose::from_xyz_wxyz([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]).unwrap();
        let right = Pose::new(
            Tensor::new(&[2, 3], vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
            Tensor::new(&[2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let composed = left.multiply(&right).unwrap();
        assert_eq!(composed.batch_shape(), [2]);
        assert!(composed.position().all_close(
            &Tensor::new(&[2, 3], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0]).unwrap(),
            1.0e-6
        ));
        assert!(composed.quaternion().all_close(right.quaternion(), 1.0e-6));
    }

    #[test]
    fn composing_two_quarter_turns_is_a_half_turn() {
        let pose =
            Pose::from_xyz_wxyz([0.0, 0.0, 0.0], [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2]).unwrap();
        let half = pose.multiply(&pose).unwrap();
        assert_abs_diff_eq!(half.quaternion().data()[0].abs(), 0.0, epsilon = 1.0e-6);
        assert_abs_diff_eq!(half.quaternion().data()[3].abs(), 1.0, epsilon = 1.0e-6);
        assert!(half.position().all_close(pose.position(), 1.0e-6));
    }

    #[test]
    fn transform_points_applies_rotation_then_translation() {
        let pose = quarter_turn_z();
        let points =
            Tensor::new(&[3, 3], vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let transformed = pose.transform_points(&points).unwrap();
        assert_eq!(transformed.shape(), [3, 3]);
        let expected = [
            1.0, 2.0, 3.0, // origin lands at the translation
            1.0, 3.0, 3.0, // +x rotates onto +y
            0.0, 2.0, 3.0, // +y rotates onto -x
        ];
        for (value, expected) in transformed.data().iter().zip(expected) {
            assert_abs_diff_eq!(*value, expected, epsilon = 1.0e-6);
        }
    }

    #[test]
    fn transform_points_rejects_an_ambiguous_batch() {
        let pose = Pose::new(
            Tensor::new(&[2, 3], vec![0.0; 6]).unwrap(),
            Tensor::new(&[2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let points = Tensor::new(&[2, 4, 3], vec![0.0; 24]).unwrap();
        assert!(matches!(
            pose.transform_points(&points),
            Err(TypeError::Shape(ShapeError::Mismatch { .. }))
        ));
    }

    #[test]
    fn mismatched_batch_shapes_are_typed() {
        let result = Pose::new(
            Tensor::new(&[2, 3], vec![0.0; 6]).unwrap(),
            Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
        );
        assert!(matches!(
            result,
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "pose batch shape",
                ..
            }))
        ));
    }

    #[test]
    fn component_dimensions_are_enforced() {
        assert!(matches!(
            Pose::new(
                Tensor::new(&[1, 4], vec![0.0; 4]).unwrap(),
                Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
            ),
            Err(TypeError::Shape(ShapeError::LastDimension {
                what: "pose.position",
                expected: 3,
                got: 4,
            }))
        ));
        assert!(matches!(
            Pose::new(
                Tensor::new(&[1, 3], vec![0.0; 3]).unwrap(),
                Tensor::new(&[1, 4], vec![f32::NAN, 0.0, 0.0, 0.0]).unwrap(),
            )
            .and_then(|pose| pose.to_se3().map_err(TypeError::from)),
            Err(TypeError::Math(MathError::NonFinite { .. }))
        ));
    }

    #[test]
    fn row_extracts_one_pose_and_bounds_it() {
        let pose = Pose::new(
            Tensor::new(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            Tensor::new(&[2, 4], vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
        let second = pose.row(1).unwrap();
        assert_eq!(second.position().data(), [4.0, 5.0, 6.0]);
        assert_eq!(second.quaternion().data(), [0.0, 0.0, 0.0, 1.0]);
        assert!(matches!(
            pose.row(2),
            Err(TypeError::Shape(ShapeError::Index { .. }))
        ));
    }

    #[test]
    fn broadcast_extends_batch_dimensions() {
        let pose = Pose::from_xyz_wxyz([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0]).unwrap();
        let broadcast = pose.broadcast_to(&[2, 2]).unwrap();
        assert_eq!(broadcast.position().shape(), [2, 2, 3]);
        assert_eq!(broadcast.position().data(), [1.0, 2.0, 3.0].repeat(4));
        assert!(matches!(
            pose.broadcast_to(&[]),
            Err(TypeError::Shape(ShapeError::Rank { .. }))
        ));
    }
}
