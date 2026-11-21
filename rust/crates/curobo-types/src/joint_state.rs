// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joint-space state: position, derivatives, time step, and joint names.

use crate::error::{NameError, ShapeError, TypeError};
use crate::tensor::{Tensor, require_nonzero_dims};

/// A batch of joint-space states with optional derivatives.
///
/// `position` and every derivative share one shape whose last dimension is the
/// number of joints, so `[D]` is a single configuration and `[B, H, D]` is a
/// batch of horizons. `joint_names` names the joint dimension in order; when
/// present, its length must equal that dimension and the names must be unique,
/// because reordering is by name.
#[derive(Clone, Debug, PartialEq)]
pub struct JointState {
    position: Tensor,
    velocity: Option<Tensor>,
    acceleration: Option<Tensor>,
    jerk: Option<Tensor>,
    dt: Option<Tensor>,
    joint_names: Option<Vec<String>>,
}

impl JointState {
    /// Build a state from already-shaped tensors.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] when a derivative does not match the position
    /// shape or `dt` is not `[]`/`[B]`, and a [`NameError`] when the joint names
    /// do not name the joint dimension exactly once.
    pub fn new(
        position: Tensor,
        velocity: Option<Tensor>,
        acceleration: Option<Tensor>,
        jerk: Option<Tensor>,
        dt: Option<Tensor>,
        joint_names: Option<Vec<String>>,
    ) -> Result<Self, TypeError> {
        let state = Self {
            position,
            velocity,
            acceleration,
            jerk,
            dt,
            joint_names,
        };
        state.validate()?;
        Ok(state)
    }

    /// Build a state at `position` with zero derivatives.
    ///
    /// This mirrors `JointState.from_position`, which fills velocity,
    /// acceleration, and jerk with zeros.
    ///
    /// # Errors
    ///
    /// Returns the [`JointState::new`] errors.
    pub fn from_position(
        position: Tensor,
        joint_names: Option<Vec<String>>,
    ) -> Result<Self, TypeError> {
        let zeros = Tensor::zeros(position.shape())?;
        Self::new(
            position,
            Some(zeros.clone()),
            Some(zeros.clone()),
            Some(zeros),
            None,
            joint_names,
        )
    }

    /// Build a zero state at `shape`.
    ///
    /// A rank-2-or-higher shape also gets a `[B]` time step of ones, matching
    /// `JointState.zeros`.
    ///
    /// # Errors
    ///
    /// Returns the [`JointState::new`] errors.
    pub fn zeros(shape: &[usize], joint_names: Option<Vec<String>>) -> Result<Self, TypeError> {
        let position = Tensor::zeros(shape)?;
        let dt = if shape.len() > 1 {
            Some(Tensor::filled(&[shape[0]], 1.0)?)
        } else {
            None
        };
        Self::new(
            position.clone(),
            Some(position.clone()),
            Some(position.clone()),
            Some(position),
            dt,
            joint_names,
        )
    }

    /// Position tensor `[..., D]` in radians or meters.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Mutable position element buffer.
    ///
    /// Only element values can change; the shape and joint names stay fixed, so
    /// the state's invariants hold after an in-place write.
    pub fn position_mut(&mut self) -> &mut Tensor {
        &mut self.position
    }

    /// Velocity tensor `[..., D]`, when present.
    pub fn velocity(&self) -> Option<&Tensor> {
        self.velocity.as_ref()
    }

    /// Acceleration tensor `[..., D]`, when present.
    pub fn acceleration(&self) -> Option<&Tensor> {
        self.acceleration.as_ref()
    }

    /// Jerk tensor `[..., D]`, when present.
    pub fn jerk(&self) -> Option<&Tensor> {
        self.jerk.as_ref()
    }

    /// Integration step `[]` or `[B]`, when present.
    pub fn dt(&self) -> Option<&Tensor> {
        self.dt.as_ref()
    }

    /// Joint names in joint-dimension order, when present.
    pub fn joint_names(&self) -> Option<&[String]> {
        self.joint_names.as_deref()
    }

    /// Rank of the position tensor.
    pub fn rank(&self) -> usize {
        self.position.rank()
    }

    /// Size of the joint dimension.
    pub fn dof(&self) -> usize {
        *self
            .position
            .shape()
            .last()
            .expect("a validated state has a joint dimension")
    }

    /// Batch dimensions before the joint dimension.
    pub fn batch_shape(&self) -> &[usize] {
        &self.position.shape()[..self.position.rank() - 1]
    }

    /// Whether every stored element is finite.
    pub fn is_finite(&self) -> bool {
        self.position.is_finite()
            && self.velocity.as_ref().is_none_or(Tensor::is_finite)
            && self.acceleration.as_ref().is_none_or(Tensor::is_finite)
            && self.jerk.as_ref().is_none_or(Tensor::is_finite)
            && self.dt.as_ref().is_none_or(Tensor::is_finite)
    }

    /// Return a copy reordered to `ordered_joint_names`.
    ///
    /// Every requested name must exist in this state, and the request must not
    /// repeat one. Names absent from the request are dropped, which is how a
    /// controller selects its commanded joints from a full state.
    ///
    /// # Errors
    ///
    /// Returns [`NameError::MissingJointNames`] when the state has no names,
    /// [`NameError::UnknownJoint`] for a name the state does not carry, and
    /// [`NameError::DuplicateJoint`] for a repeated request.
    pub fn reorder(&self, ordered_joint_names: &[String]) -> Result<Self, TypeError> {
        let names = self
            .joint_names
            .as_deref()
            .ok_or(NameError::MissingJointNames {
                what: "JointState::reorder",
            })?;
        let mut indices = Vec::with_capacity(ordered_joint_names.len());
        for (position, name) in ordered_joint_names.iter().enumerate() {
            if name.is_empty() {
                return Err(NameError::EmptyJointName { index: position }.into());
            }
            if indices.iter().any(|&index| names[index] == *name) {
                return Err(NameError::DuplicateJoint { name: name.clone() }.into());
            }
            let index = names
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| NameError::UnknownJoint { name: name.clone() })?;
            indices.push(index);
        }
        let axis = self.position.rank() - 1;
        Self::new(
            self.position.gather(axis, &indices)?,
            gather_optional(self.velocity.as_ref(), axis, &indices)?,
            gather_optional(self.acceleration.as_ref(), axis, &indices)?,
            gather_optional(self.jerk.as_ref(), axis, &indices)?,
            self.dt.clone(),
            Some(ordered_joint_names.to_vec()),
        )
    }

    /// Broadcast the batch dimensions to `batch_shape`.
    ///
    /// A `[B]` time step broadcasts along the leading batch dimension, matching
    /// the Python layout where `dt` is per batch and not per horizon step.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] when a dimension cannot be broadcast.
    pub fn broadcast_to(&self, batch_shape: &[usize]) -> Result<Self, TypeError> {
        let mut shape = batch_shape.to_vec();
        shape.push(self.dof());
        let position = self.position.broadcast_to(&shape)?;
        let velocity = broadcast_optional(self.velocity.as_ref(), &shape)?;
        let acceleration = broadcast_optional(self.acceleration.as_ref(), &shape)?;
        let jerk = broadcast_optional(self.jerk.as_ref(), &shape)?;
        let dt = match &self.dt {
            None => None,
            Some(dt) => match dt.rank() {
                0 => Some(dt.clone()),
                1 => {
                    let batch = batch_shape.first().copied().unwrap_or(1);
                    Some(dt.broadcast_to(&[batch])?)
                }
                rank => {
                    return Err(ShapeError::Rank {
                        what: "joint_state.dt",
                        expected: 1,
                        got: vec![rank],
                    }
                    .into());
                }
            },
        };
        Self::new(
            position,
            velocity,
            acceleration,
            jerk,
            dt,
            self.joint_names.clone(),
        )
    }

    fn validate(&self) -> Result<(), TypeError> {
        let shape = self.position.shape();
        if shape.is_empty() {
            return Err(ShapeError::Rank {
                what: "joint_state.position",
                expected: 1,
                got: shape.to_vec(),
            }
            .into());
        }
        require_nonzero_dims(&self.position, "joint_state.position")?;
        let dof = self.dof();
        for (what, tensor) in [
            ("joint_state.velocity", self.velocity.as_ref()),
            ("joint_state.acceleration", self.acceleration.as_ref()),
            ("joint_state.jerk", self.jerk.as_ref()),
        ] {
            if let Some(tensor) = tensor
                && tensor.shape() != shape
            {
                return Err(ShapeError::Mismatch {
                    what,
                    expected: shape.to_vec(),
                    got: tensor.shape().to_vec(),
                }
                .into());
            }
        }
        if let Some(names) = &self.joint_names {
            if names.len() != dof {
                return Err(NameError::JointCount {
                    names: names.len(),
                    coordinates: dof,
                }
                .into());
            }
            for (index, name) in names.iter().enumerate() {
                if name.is_empty() {
                    return Err(NameError::EmptyJointName { index }.into());
                }
                if names[..index].contains(name) {
                    return Err(NameError::DuplicateJoint { name: name.clone() }.into());
                }
            }
        }
        if let Some(dt) = &self.dt {
            match dt.rank() {
                0 => {}
                1 => {
                    let batch = if shape.len() > 1 { shape[0] } else { 1 };
                    if dt.shape()[0] != batch {
                        return Err(ShapeError::Mismatch {
                            what: "joint_state.dt",
                            expected: vec![batch],
                            got: dt.shape().to_vec(),
                        }
                        .into());
                    }
                }
                _ => {
                    return Err(ShapeError::Rank {
                        what: "joint_state.dt",
                        expected: 1,
                        got: dt.shape().to_vec(),
                    }
                    .into());
                }
            }
        }
        Ok(())
    }
}

fn gather_optional(
    tensor: Option<&Tensor>,
    axis: usize,
    indices: &[usize],
) -> Result<Option<Tensor>, ShapeError> {
    tensor
        .map(|tensor| tensor.gather(axis, indices))
        .transpose()
}

fn broadcast_optional(
    tensor: Option<&Tensor>,
    shape: &[usize],
) -> Result<Option<Tensor>, ShapeError> {
    tensor.map(|tensor| tensor.broadcast_to(shape)).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn state() -> JointState {
        JointState::new(
            Tensor::new(&[1, 3], vec![0.1, 0.2, 0.3]).unwrap(),
            Some(Tensor::new(&[1, 3], vec![1.0, 2.0, 3.0]).unwrap()),
            Some(Tensor::new(&[1, 3], vec![0.01, 0.02, 0.03]).unwrap()),
            Some(Tensor::new(&[1, 3], vec![10.0, 20.0, 30.0]).unwrap()),
            Some(Tensor::new(&[1], vec![0.5]).unwrap()),
            Some(names(&["joint_a", "joint_b", "joint_c"])),
        )
        .unwrap()
    }

    #[test]
    fn from_position_sets_zero_derivatives() {
        let state = JointState::from_position(
            Tensor::new(&[2, 3], vec![1.0; 6]).unwrap(),
            Some(names(&["a", "b", "c"])),
        )
        .unwrap();
        assert_eq!(state.velocity().unwrap().data(), [0.0; 6]);
        assert_eq!(state.acceleration().unwrap().data(), [0.0; 6]);
        assert_eq!(state.jerk().unwrap().data(), [0.0; 6]);
        assert!(state.dt().is_none());
        assert_eq!(state.dof(), 3);
        assert_eq!(state.batch_shape(), [2]);
    }

    #[test]
    fn zeros_gets_a_per_batch_time_step() {
        let state =
            JointState::zeros(&[4, 7], Some(names(&["a", "b", "c", "d", "e", "f", "g"]))).unwrap();
        assert_eq!(state.dt().unwrap().data(), [1.0; 4]);
        assert!(JointState::zeros(&[7], None).unwrap().dt().is_none());
    }

    #[test]
    fn derivative_shape_mismatch_is_a_shape_error() {
        let result = JointState::new(
            Tensor::new(&[1, 7], vec![0.0; 7]).unwrap(),
            Some(Tensor::new(&[1, 6], vec![0.0; 6]).unwrap()),
            None,
            None,
            None,
            None,
        );
        assert!(matches!(
            result,
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "joint_state.velocity",
                ..
            }))
        ));
    }

    #[test]
    fn joint_name_count_mismatch_is_a_name_error() {
        let result = JointState::from_position(
            Tensor::new(&[1, 7], vec![0.0; 7]).unwrap(),
            Some(names(&["a", "b", "c", "d", "e", "f"])),
        );
        assert!(matches!(
            result,
            Err(TypeError::Name(NameError::JointCount {
                names: 6,
                coordinates: 7
            }))
        ));
    }

    #[test]
    fn duplicate_joint_names_are_rejected() {
        assert!(matches!(
            JointState::from_position(
                Tensor::new(&[1, 2], vec![0.0; 2]).unwrap(),
                Some(names(&["a", "a"])),
            ),
            Err(TypeError::Name(NameError::DuplicateJoint { .. }))
        ));
    }

    #[test]
    fn dt_must_match_the_batch_dimension() {
        let result = JointState::new(
            Tensor::new(&[3, 7], vec![0.0; 21]).unwrap(),
            None,
            None,
            None,
            Some(Tensor::new(&[2], vec![0.1, 0.2]).unwrap()),
            None,
        );
        assert!(matches!(
            result,
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "joint_state.dt",
                ..
            }))
        ));
    }

    #[test]
    fn reorder_moves_every_field_and_the_names() {
        let reordered = state().reorder(&names(&["joint_c", "joint_a"])).unwrap();
        assert_eq!(reordered.joint_names().unwrap(), ["joint_c", "joint_a"]);
        assert_eq!(reordered.position().data(), [0.3, 0.1]);
        assert_eq!(reordered.velocity().unwrap().data(), [3.0, 1.0]);
        assert_eq!(reordered.acceleration().unwrap().data(), [0.03, 0.01]);
        assert_eq!(reordered.jerk().unwrap().data(), [30.0, 10.0]);
        assert_eq!(reordered.dt().unwrap().data(), [0.5]);
    }

    #[test]
    fn reorder_without_names_is_a_name_error() {
        let anonymous =
            JointState::from_position(Tensor::new(&[1, 2], vec![0.0; 2]).unwrap(), None).unwrap();
        assert!(matches!(
            anonymous.reorder(&names(&["a"])),
            Err(TypeError::Name(NameError::MissingJointNames { .. }))
        ));
    }

    #[test]
    fn reorder_with_a_missing_name_is_a_name_error() {
        assert!(matches!(
            state().reorder(&names(&["joint_c", "joint_z"])),
            Err(TypeError::Name(NameError::UnknownJoint { name })) if name == "joint_z"
        ));
    }

    #[test]
    fn reorder_with_a_repeated_name_is_a_name_error() {
        assert!(matches!(
            state().reorder(&names(&["joint_a", "joint_a"])),
            Err(TypeError::Name(NameError::DuplicateJoint { .. }))
        ));
    }

    #[test]
    fn broadcast_repeats_a_single_state_and_its_time_step() {
        let single = JointState::from_position(
            Tensor::new(&[1, 2], vec![1.0, 2.0]).unwrap(),
            Some(names(&["a", "b"])),
        )
        .unwrap();
        let broadcast = single.broadcast_to(&[3]).unwrap();
        assert_eq!(broadcast.position().shape(), [3, 2]);
        assert_eq!(broadcast.position().data(), [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        assert_eq!(broadcast.joint_names().unwrap(), ["a", "b"]);
    }

    #[test]
    fn clone_owns_its_buffers() {
        let mut state = state();
        let cloned = state.clone();
        state.position_mut().data_mut()[0] = 99.0;
        assert_eq!(cloned.position().data()[0], 0.1);
        assert_eq!(state.position().data()[0], 99.0);
    }
}
