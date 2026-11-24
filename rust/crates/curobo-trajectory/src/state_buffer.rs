// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Caller-owned joint-state buffers written in place.
//!
//! [`JointState`] exposes only its position buffer mutably, so a sampler or an
//! execution manager that writes positions and all three derivatives in place
//! needs a buffer type of its own. [`JointStateBuffer`] owns the same four
//! tensors plus the per-batch time step, validates the layout once at
//! construction, and converts to a [`JointState`] without copying.

use curobo_types::{JointState, ShapeError, Tensor, TypeError};

use crate::error::TrajectoryError;

/// A joint state whose position, derivatives, and time step are caller-owned.
///
/// Every tensor shares one batch shape and the joint dimension, exactly like
/// [`JointState`]. The time step is `[]` or `[B]`, never per horizon step,
/// matching the Python layout. A buffer validates its shape at construction and
/// is then writable through [`JointStateBuffer::position_mut`] and the
/// derivative accessors, so a dense writer allocates only when it creates (or
/// resizes) the buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct JointStateBuffer {
    position: Tensor,
    velocity: Tensor,
    acceleration: Tensor,
    jerk: Tensor,
    dt: Option<Tensor>,
}

impl JointStateBuffer {
    /// Allocate zero buffers of `batch_shape` plus one joint dimension.
    ///
    /// With `with_dt`, the time step is a zero vector of the first batch
    /// dimension (`1` when `batch_shape` is empty), the layout a [`JointState`]
    /// accepts.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for a zero joint dimension or any
    /// zero-length dimension, and the [`Tensor::zeros`] overflow error.
    pub fn zeros(batch_shape: &[usize], dof: usize, with_dt: bool) -> Result<Self, TypeError> {
        let mut shape = batch_shape.to_vec();
        shape.push(dof);
        if shape.contains(&0) {
            return Err(TypeError::value(
                "joint_state_buffer",
                format!("shape {shape:?} has a zero-length dimension"),
            ));
        }
        let position = Tensor::zeros(&shape)?;
        let batch = batch_shape.first().copied().unwrap_or(1);
        let dt = if with_dt {
            Some(Tensor::filled(&[batch], 0.0)?)
        } else {
            None
        };
        Ok(Self {
            position: position.clone(),
            velocity: position.clone(),
            acceleration: position.clone(),
            jerk: position,
            dt,
        })
    }

    /// Position shape `[...batch, D]`.
    pub fn shape(&self) -> &[usize] {
        self.position.shape()
    }

    /// Rank of the position buffer.
    pub fn rank(&self) -> usize {
        self.position.rank()
    }

    /// Size of the joint dimension.
    pub fn dof(&self) -> usize {
        *self
            .position
            .shape()
            .last()
            .expect("a buffer always has a joint dimension")
    }

    /// Batch dimensions before the joint dimension.
    pub fn batch_shape(&self) -> &[usize] {
        &self.position.shape()[..self.rank() - 1]
    }

    /// Position buffer.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Velocity buffer.
    pub fn velocity(&self) -> &Tensor {
        &self.velocity
    }

    /// Acceleration buffer.
    pub fn acceleration(&self) -> &Tensor {
        &self.acceleration
    }

    /// Jerk buffer.
    pub fn jerk(&self) -> &Tensor {
        &self.jerk
    }

    /// Time step `[]` or `[B]`, when this buffer carries one.
    pub fn dt(&self) -> Option<&Tensor> {
        self.dt.as_ref()
    }

    /// Mutable position buffer.
    pub fn position_mut(&mut self) -> &mut Tensor {
        &mut self.position
    }

    /// Mutable velocity buffer.
    pub fn velocity_mut(&mut self) -> &mut Tensor {
        &mut self.velocity
    }

    /// Mutable acceleration buffer.
    pub fn acceleration_mut(&mut self) -> &mut Tensor {
        &mut self.acceleration
    }

    /// Mutable jerk buffer.
    pub fn jerk_mut(&mut self) -> &mut Tensor {
        &mut self.jerk
    }

    /// Mutable time step, when this buffer carries one.
    pub fn dt_mut(&mut self) -> Option<&mut Tensor> {
        self.dt.as_mut()
    }

    /// Resize all buffers in place, reusing their existing capacity.
    pub fn resize(
        &mut self,
        batch_shape: &[usize],
        dof: usize,
        with_dt: bool,
    ) -> Result<(), TrajectoryError> {
        if batch_shape.len() != 2 || batch_shape[0] == 0 || batch_shape[1] == 0 || dof == 0 {
            return Err(TrajectoryError::Type(TypeError::value(
                "joint_state_buffer",
                "a dense buffer needs nonzero batch, horizon, and joint dimensions",
            )));
        }
        let shape = [batch_shape[0], batch_shape[1], dof];
        self.position
            .resize(&shape, 0.0)
            .map_err(TrajectoryError::shape)?;
        self.velocity
            .resize(&shape, 0.0)
            .map_err(TrajectoryError::shape)?;
        self.acceleration
            .resize(&shape, 0.0)
            .map_err(TrajectoryError::shape)?;
        self.jerk
            .resize(&shape, 0.0)
            .map_err(TrajectoryError::shape)?;
        match (&mut self.dt, with_dt) {
            (Some(dt), true) => dt
                .resize(&[batch_shape.first().copied().unwrap_or(1)], 0.0)
                .map_err(TrajectoryError::shape)?,
            (Some(_), false) => self.dt = None,
            (None, true) => {
                self.dt = Some(
                    Tensor::filled(&[batch_shape.first().copied().unwrap_or(1)], 0.0)
                        .map_err(TrajectoryError::shape)?,
                )
            }
            (None, false) => {}
        }
        Ok(())
    }

    /// Copy into a [`JointState`] that owns independent tensors.
    ///
    /// Use this when the buffer must stay reusable; [`JointStateBuffer::into_joint_state`]
    /// moves the tensors instead.
    ///
    /// # Errors
    ///
    /// Returns the [`JointState::new`] errors for a joint-name mismatch.
    pub fn to_joint_state(
        &self,
        joint_names: Option<Vec<String>>,
    ) -> Result<JointState, TypeError> {
        self.clone().into_joint_state(joint_names)
    }

    /// Move the tensors into a [`JointState`] without copying.
    ///
    /// # Errors
    ///
    /// Returns the [`JointState::new`] errors for a joint-name mismatch.
    pub fn into_joint_state(
        self,
        joint_names: Option<Vec<String>>,
    ) -> Result<JointState, TypeError> {
        JointState::new(
            self.position,
            Some(self.velocity),
            Some(self.acceleration),
            Some(self.jerk),
            self.dt,
            joint_names,
        )
    }

    /// The four element buffers, borrowed together.
    pub(crate) fn tensors_mut(&mut self) -> (&mut Tensor, &mut Tensor, &mut Tensor, &mut Tensor) {
        (
            &mut self.position,
            &mut self.velocity,
            &mut self.acceleration,
            &mut self.jerk,
        )
    }
}

/// Shape comparison used by writers that require an exact target layout.
pub(crate) fn require_shape(
    what: &'static str,
    expected: &[usize],
    got: &[usize],
) -> Result<(), TrajectoryError> {
    if expected == got {
        return Ok(());
    }
    Err(TrajectoryError::shape(ShapeError::Mismatch {
        what,
        expected: expected.to_vec(),
        got: got.to_vec(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_carry_every_derivative_and_an_optional_step() {
        let buffer = JointStateBuffer::zeros(&[1, 5], 3, true).unwrap();
        assert_eq!(buffer.shape(), [1, 5, 3]);
        assert_eq!(buffer.batch_shape(), [1, 5]);
        assert_eq!(buffer.dof(), 3);
        assert_eq!(buffer.dt().unwrap().shape(), [1]);
        assert!(
            JointStateBuffer::zeros(&[3], 2, false)
                .unwrap()
                .dt()
                .is_none()
        );
    }

    #[test]
    fn zero_dimensions_and_a_variable_step_are_rejected() {
        assert!(JointStateBuffer::zeros(&[2, 0], 3, false).is_err());
        assert!(JointStateBuffer::zeros(&[2], 0, false).is_err());
    }

    #[test]
    fn handoff_moves_the_values_and_names_into_a_joint_state() {
        let mut buffer = JointStateBuffer::zeros(&[1, 4], 3, true).unwrap();
        buffer.position_mut().data_mut()[0] = 1.5;
        buffer.dt_mut().unwrap().data_mut()[0] = 0.02;
        let names = vec!["j0".to_owned(), "j1".to_owned(), "j2".to_owned()];
        let state = buffer.into_joint_state(Some(names.clone())).unwrap();
        assert_eq!(state.position().data()[0], 1.5);
        assert_eq!(state.dt().unwrap().data()[0], 0.02);
        assert_eq!(state.joint_names().unwrap(), names);
        assert_eq!(state.velocity().unwrap().data(), [0.0; 12]);
    }

    #[test]
    fn a_joint_name_count_mismatch_is_rejected_at_handoff() {
        let buffer = JointStateBuffer::zeros(&[1, 2], 3, false).unwrap();
        assert!(
            buffer
                .into_joint_state(Some(vec!["j0".to_owned()]))
                .is_err()
        );
    }
}
