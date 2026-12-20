// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joint-state operations: appending locked joints, filter blending, and
//! trajectory indexing.
//!
//! These are the host implementations of `curobo/_src/state/state_joint_ops.py`,
//! `state_joint_trajectory_ops.py`, and `filter_coeff.py` that the solvers call.
//! They operate on the shared [`JointState`] of `curobo-types`: the joint
//! dimension is last, a batch of horizons is `[B, H, D]`, and a trajectory keeps
//! its horizon on the second-to-last axis. Every operation preserves the state's
//! joint names and time step so a caller can chain them, and every index is
//! checked against the tensor extent, so a bad horizon or joint index is a typed
//! error instead of a panic.

use curobo_types::{JointState, NameError, ShapeError, Tensor, TypeError};
use thiserror::Error;

/// Blend weights of one filter update, one per derivative order.
///
/// This is the `FilterCoeff` data class of `curobo/_src/state/filter_coeff.py`,
/// not the task-config `curobo_model::FilterCoeff` that a `StateFilterCfg`
/// carries. A weight of one follows the raw command; zero holds the previous
/// command.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FilterCoeff {
    /// Weight of the raw position.
    pub position: f32,
    /// Weight of the raw velocity.
    pub velocity: f32,
    /// Weight of the raw acceleration.
    pub acceleration: f32,
    /// Weight of the raw jerk.
    pub jerk: f32,
}

impl FilterCoeff {
    /// Build a coefficient set from the four derivative weights.
    pub const fn new(position: f32, velocity: f32, acceleration: f32, jerk: f32) -> Self {
        Self {
            position,
            velocity,
            acceleration,
            jerk,
        }
    }
}

/// Any failure raised by a joint-state operation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum StateOpsError {
    /// A tensor layout does not match the operation.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// A joint name or coordinate violates its contract.
    #[error(transparent)]
    State(#[from] TypeError),
    /// An operation needs a derivative field that the state does not carry.
    #[error("{what} needs `{field}`, but the state has none")]
    MissingField {
        /// Operation that needs the field.
        what: &'static str,
        /// Missing `JointState` field.
        field: &'static str,
    },
}

impl From<NameError> for StateOpsError {
    fn from(error: NameError) -> Self {
        Self::State(TypeError::Name(error))
    }
}

/// Blend `new_state` into `target` with `coeff` and return the blended state.
///
/// Mirrors `blend_joint_states`: `target * (1 - coeff) + new_state * coeff` for
/// position, velocity, acceleration, and jerk. Both states must carry the same
/// fields and shapes; the result keeps `target`'s joint names and time step, and
/// is a new state because a [`JointState`] derivative has no mutable accessor.
///
/// # Errors
///
/// Returns [`StateOpsError::MissingField`] when a field present in one state is
/// absent from the other, and [`StateOpsError::Shape`] when the shapes differ.
pub fn blend_joint_states(
    target: &JointState,
    new_state: &JointState,
    coeff: &FilterCoeff,
) -> Result<JointState, StateOpsError> {
    let position = blend(target.position(), new_state.position(), coeff.position)?;
    let velocity = blend_optional(
        target.velocity(),
        new_state.velocity(),
        coeff.velocity,
        "velocity",
    )?;
    let acceleration = blend_optional(
        target.acceleration(),
        new_state.acceleration(),
        coeff.acceleration,
        "acceleration",
    )?;
    let jerk = blend_optional(target.jerk(), new_state.jerk(), coeff.jerk, "jerk")?;
    Ok(JointState::new(
        position,
        velocity,
        acceleration,
        jerk,
        target.dt().cloned(),
        target.joint_names().map(<[String]>::to_vec),
    )?)
}

/// Append `other`'s joints after `state`'s joints and return the wider state.
///
/// Mirrors `append_joints_to_state`: the locked state broadcasts over the
/// batch dimensions of `state`, and every appended derivative is zero because a
/// locked joint does not move. The names become `state` names followed by
/// `other` names, and `other`'s time step wins when both states carry one.
///
/// # Errors
///
/// Returns [`StateOpsError::State`] when either state lacks joint names, or one
/// of the `other` batch dimensions is neither equal to `state`'s nor one.
pub fn append_joints_to_state(
    state: &JointState,
    other: &JointState,
) -> Result<JointState, StateOpsError> {
    let other_names = other.joint_names().ok_or(NameError::MissingJointNames {
        what: "append_joints_to_state",
    })?;
    let names = state.joint_names().ok_or(NameError::MissingJointNames {
        what: "append_joints_to_state",
    })?;
    if other_names.is_empty() {
        return Err(NameError::MissingJointNames {
            what: "append_joints_to_state",
        }
        .into());
    }
    let mut target = state.batch_shape().to_vec();
    target.push(other.dof());
    let other_position = other.position().broadcast_to(&target)?;
    let position = concat_last(state.position(), &other_position)?;
    let zeros = Tensor::zeros(&target)?;

    let append = |field: Option<&Tensor>| -> Result<Option<Tensor>, StateOpsError> {
        match field {
            None => Ok(None),
            Some(field) => Ok(Some(concat_last(field, &zeros)?)),
        }
    };
    let velocity = append(state.velocity())?;
    let acceleration = append(state.acceleration())?;
    let jerk = append(state.jerk())?;

    let mut combined_names = names.to_vec();
    combined_names.extend_from_slice(other_names);
    Ok(JointState::new(
        position,
        velocity,
        acceleration,
        jerk,
        other.dt().cloned().or_else(|| state.dt().cloned()),
        Some(combined_names),
    )?)
}

/// Keep the horizon window `[start, end)` of a trajectory state.
///
/// Mirrors `trim_joint_state_trajectory`.
///
/// # Errors
///
/// Returns [`StateOpsError::Shape`] when the state has no horizon dimension or
/// the window is empty or past the end.
pub fn trim_joint_state_trajectory(
    state: &JointState,
    start: usize,
    end: usize,
) -> Result<JointState, StateOpsError> {
    let axis = horizon_axis(state)?;
    let horizon = state.position().shape()[axis];
    if start >= end || end > horizon {
        return Err(ShapeError::Index {
            what: "trim_joint_state_trajectory",
            axis,
            index: if end > horizon { end } else { start },
            extent: horizon,
        }
        .into());
    }
    let indices: Vec<usize> = (start..end).collect();
    let mut shape = state.position().shape().to_vec();
    shape[axis] = end - start;
    select_axis(
        state,
        axis,
        &indices,
        shape,
        state.joint_names().map(<[String]>::to_vec),
    )
}

/// One horizon step of a trajectory state, dropping the horizon dimension.
///
/// Mirrors `get_joint_state_at_horizon_index`.
///
/// # Errors
///
/// Returns [`StateOpsError::Shape`] when the state has no horizon dimension or
/// the index is out of range.
pub fn get_joint_state_at_horizon_index(
    state: &JointState,
    horizon_index: usize,
) -> Result<JointState, StateOpsError> {
    let axis = horizon_axis(state)?;
    let horizon = state.position().shape()[axis];
    if horizon_index >= horizon {
        return Err(ShapeError::Index {
            what: "get_joint_state_at_horizon_index",
            axis,
            index: horizon_index,
            extent: horizon,
        }
        .into());
    }
    let shape = without_axis(state.position().shape(), axis);
    select_axis(
        state,
        axis,
        &[horizon_index],
        shape,
        state.joint_names().map(<[String]>::to_vec),
    )
}

/// Select joints along the joint dimension, reordering the joint names with them.
///
/// Mirrors `index_joint_state_dof`.
///
/// # Errors
///
/// Returns [`StateOpsError::State`] when the state has no joint names, and
/// [`StateOpsError::Shape`] for an empty or out-of-range joint selection.
pub fn index_joint_state_dof(
    state: &JointState,
    indices: &[usize],
) -> Result<JointState, StateOpsError> {
    let names = state.joint_names().ok_or(NameError::MissingJointNames {
        what: "index_joint_state_dof",
    })?;
    if indices.is_empty() {
        return Err(ShapeError::TooSmall {
            what: "index_joint_state_dof",
            axis: state.rank() - 1,
            minimum: 1,
            got: 0,
        }
        .into());
    }
    for &index in indices {
        if index >= names.len() {
            return Err(ShapeError::Index {
                what: "index_joint_state_dof",
                axis: state.rank() - 1,
                index,
                extent: names.len(),
            }
            .into());
        }
    }
    let axis = state.rank() - 1;
    let selected = indices.iter().map(|index| names[*index].clone()).collect();
    let mut shape = state.position().shape().to_vec();
    shape[axis] = indices.len();
    select_axis(state, axis, indices, shape, Some(selected))
}

/// Gather the top seed trajectories of a `[B, S, H, D]` state.
///
/// Mirrors `gather_joint_state_by_seed`: `indices[b][k]` selects seed
/// `indices[b][k]` of batch `b`, and the result is `[B, K, H, D]`. The time step
/// is per batch in this crate's [`JointState`] contract, so it is carried over
/// unchanged instead of being gathered per seed.
///
/// # Errors
///
/// Returns [`StateOpsError::Shape`] when the state is not rank four, a row does
/// not match the batch size, a row is empty, or a seed index is out of range.
pub fn gather_joint_state_by_seed(
    state: &JointState,
    indices: &[Vec<usize>],
) -> Result<JointState, StateOpsError> {
    let shape = state.position().shape();
    if shape.len() != 4 {
        return Err(ShapeError::Rank {
            what: "gather_joint_state_by_seed position",
            expected: 4,
            got: shape.to_vec(),
        }
        .into());
    }
    let (batch, seeds, horizon, dof) = (shape[0], shape[1], shape[2], shape[3]);
    if indices.len() != batch {
        return Err(ShapeError::Mismatch {
            what: "gather_joint_state_by_seed indices",
            expected: vec![batch],
            got: vec![indices.len()],
        }
        .into());
    }
    let topk = indices[0].len();
    if topk == 0 {
        return Err(ShapeError::TooSmall {
            what: "gather_joint_state_by_seed indices",
            axis: 1,
            minimum: 1,
            got: 0,
        }
        .into());
    }
    let mut flat = Vec::with_capacity(batch * topk);
    for (row, row_indices) in indices.iter().enumerate() {
        if row_indices.len() != topk {
            return Err(ShapeError::Mismatch {
                what: "gather_joint_state_by_seed indices",
                expected: vec![batch, topk],
                got: indices.iter().map(Vec::len).collect(),
            }
            .into());
        }
        for &seed in row_indices {
            if seed >= seeds {
                return Err(ShapeError::Index {
                    what: "gather_joint_state_by_seed indices",
                    axis: 1,
                    index: seed,
                    extent: seeds,
                }
                .into());
            }
            flat.push(row * seeds + seed);
        }
    }
    let gathered_shape = [batch, topk, horizon, dof];
    let gather = |field: Option<&Tensor>| -> Result<Option<Tensor>, StateOpsError> {
        match field {
            None => Ok(None),
            Some(field) => {
                let flat_field = field.reshape(&[batch * seeds, horizon, dof])?;
                Ok(Some(flat_field.gather(0, &flat)?.reshape(&gathered_shape)?))
            }
        }
    };
    Ok(JointState::new(
        gather(Some(state.position()))?.expect("position is gathered"),
        gather(state.velocity())?,
        gather(state.acceleration())?,
        gather(state.jerk())?,
        state.dt().cloned(),
        state.joint_names().map(<[String]>::to_vec),
    )?)
}

/// Return `target` with every field of `source` copied at one leading index.
///
/// Mirrors `copy_joint_state_only_index`: a field missing from either state is
/// skipped, and the time step is copied when both carry one.
///
/// # Errors
///
/// Returns [`StateOpsError::Shape`] when a shared field has a different shape or
/// the index is outside the leading dimension.
pub fn copy_joint_state_at_index(
    target: &JointState,
    source: &JointState,
    index: usize,
) -> Result<JointState, StateOpsError> {
    let position = copy_index(target.position(), source.position(), index)?;
    let velocity = copy_optional(target.velocity(), source.velocity(), index, "velocity")?;
    let acceleration = copy_optional(
        target.acceleration(),
        source.acceleration(),
        index,
        "acceleration",
    )?;
    let jerk = copy_optional(target.jerk(), source.jerk(), index, "jerk")?;
    let dt = match (target.dt(), source.dt()) {
        (Some(target), Some(source)) => Some(copy_index(target, source, index)?),
        (target, _) => target.cloned(),
    };
    Ok(JointState::new(
        position,
        velocity,
        acceleration,
        jerk,
        dt,
        target.joint_names().map(<[String]>::to_vec),
    )?)
}

fn blend(target: &Tensor, new_state: &Tensor, coeff: f32) -> Result<Tensor, StateOpsError> {
    if target.shape() != new_state.shape() {
        return Err(ShapeError::Mismatch {
            what: "blend_joint_states",
            expected: target.shape().to_vec(),
            got: new_state.shape().to_vec(),
        }
        .into());
    }
    let data = target
        .data()
        .iter()
        .zip(new_state.data())
        .map(|(target, new)| coeff * new + (1.0 - coeff) * target)
        .collect();
    Ok(Tensor::new(target.shape(), data)?)
}

fn blend_optional(
    target: Option<&Tensor>,
    new_state: Option<&Tensor>,
    coeff: f32,
    field: &'static str,
) -> Result<Option<Tensor>, StateOpsError> {
    match (target, new_state) {
        (Some(target), Some(new_state)) => Ok(Some(blend(target, new_state, coeff)?)),
        (None, None) => Ok(None),
        (Some(_), None) => Err(StateOpsError::MissingField {
            what: "blend_joint_states",
            field,
        }),
        (None, Some(_)) => Err(StateOpsError::MissingField {
            what: "blend_joint_states target",
            field,
        }),
    }
}

fn copy_optional(
    target: Option<&Tensor>,
    source: Option<&Tensor>,
    index: usize,
    field: &'static str,
) -> Result<Option<Tensor>, StateOpsError> {
    match (target, source) {
        (Some(target), Some(source)) => Ok(Some(copy_index(target, source, index)?)),
        (None, None) => Ok(None),
        (Some(_), None) => Err(StateOpsError::MissingField {
            what: "copy_joint_state_at_index",
            field,
        }),
        (None, Some(_)) => Err(StateOpsError::MissingField {
            what: "copy_joint_state_at_index target",
            field,
        }),
    }
}

fn concat_last(left: &Tensor, right: &Tensor) -> Result<Tensor, ShapeError> {
    let rank = left.rank();
    if rank == 0 || rank != right.rank() || left.shape()[..rank - 1] != right.shape()[..rank - 1] {
        return Err(ShapeError::Mismatch {
            what: "concat_last",
            expected: left.shape().to_vec(),
            got: right.shape().to_vec(),
        });
    }
    let left_last = left.shape()[rank - 1];
    let right_last = right.shape()[rank - 1];
    let mut shape = left.shape().to_vec();
    shape[rank - 1] = left_last + right_last;
    let rows: usize = left.shape()[..rank - 1].iter().product();
    let mut data = Vec::with_capacity(left.len() + right.len());
    for row in 0..rows {
        let left_start = row * left_last;
        let right_start = row * right_last;
        data.extend_from_slice(&left.data()[left_start..left_start + left_last]);
        data.extend_from_slice(&right.data()[right_start..right_start + right_last]);
    }
    Tensor::new(&shape, data)
}

fn horizon_axis(state: &JointState) -> Result<usize, StateOpsError> {
    let rank = state.rank();
    if rank < 2 {
        return Err(ShapeError::Rank {
            what: "joint_state.position",
            expected: 2,
            got: state.position().shape().to_vec(),
        }
        .into());
    }
    Ok(rank - 2)
}

fn without_axis(shape: &[usize], axis: usize) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, extent)| *extent)
        .collect()
}

fn select_axis(
    state: &JointState,
    axis: usize,
    indices: &[usize],
    shape: Vec<usize>,
    names: Option<Vec<String>>,
) -> Result<JointState, StateOpsError> {
    let selected = |field: Option<&Tensor>| -> Result<Option<Tensor>, StateOpsError> {
        match field {
            None => Ok(None),
            Some(field) => Ok(Some(field.gather(axis, indices)?.reshape(&shape)?)),
        }
    };
    Ok(JointState::new(
        selected(Some(state.position()))?.expect("position is selected"),
        selected(state.velocity())?,
        selected(state.acceleration())?,
        selected(state.jerk())?,
        state.dt().cloned(),
        names,
    )?)
}

fn copy_index(target: &Tensor, source: &Tensor, index: usize) -> Result<Tensor, StateOpsError> {
    if target.shape() != source.shape() {
        return Err(ShapeError::Mismatch {
            what: "copy_joint_state_at_index",
            expected: target.shape().to_vec(),
            got: source.shape().to_vec(),
        }
        .into());
    }
    let extent = target.shape()[0];
    if index >= extent {
        return Err(ShapeError::Index {
            what: "copy_joint_state_at_index",
            axis: 0,
            index,
            extent,
        }
        .into());
    }
    let block = target.len() / extent;
    let start = index * block;
    let mut data = target.data().to_vec();
    data[start..start + block].copy_from_slice(&source.data()[start..start + block]);
    Ok(Tensor::new(target.shape(), data)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn concat_last_interleaves_rows_for_all_prefix_shapes() {
        let left = Tensor::new(&[1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let right = Tensor::new(&[1, 2, 2], vec![9.0, 10.0, 9.0, 10.0]).unwrap();
        let joined = concat_last(&left, &right).unwrap();
        assert_eq!(joined.shape(), [1, 2, 5]);
        assert_eq!(
            joined.data(),
            [1.0, 2.0, 3.0, 9.0, 10.0, 4.0, 5.0, 6.0, 9.0, 10.0]
        );

        let short_left = Tensor::new(&[3], vec![1.0, 2.0, 3.0]).unwrap();
        let short_right = Tensor::new(&[2], vec![4.0, 5.0]).unwrap();
        let short = concat_last(&short_left, &short_right).unwrap();
        assert_eq!(short.shape(), [5]);
        assert_eq!(short.data(), [1.0, 2.0, 3.0, 4.0, 5.0]);

        let matrix_left = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let matrix_right = Tensor::new(&[2, 1], vec![5.0, 6.0]).unwrap();
        let matrix = concat_last(&matrix_left, &matrix_right).unwrap();
        assert_eq!(matrix.shape(), [2, 3]);
        assert_eq!(matrix.data(), [1.0, 2.0, 5.0, 3.0, 4.0, 6.0]);
    }

    #[test]
    fn concat_last_handles_unit_empty_and_scalar_shapes() {
        let left = Tensor::new(&[2, 3, 1], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let right = Tensor::new(&[2, 3, 1], vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).unwrap();
        let unit = concat_last(&left, &right).unwrap();
        assert_eq!(unit.shape(), [2, 3, 2]);
        assert_eq!(
            unit.data(),
            [
                1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0, 5.0, 50.0, 6.0, 60.0
            ]
        );

        let padded = Tensor::new(&[2, 3, 2], (0..12).map(|value| value as f32).collect()).unwrap();
        let empty_right = Tensor::new(&[2, 3, 0], Vec::new()).unwrap();
        let preserved = concat_last(&padded, &empty_right).unwrap();
        assert_eq!(preserved, padded);

        let empty_left = Tensor::new(&[2, 0], Vec::new()).unwrap();
        let values = Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let filled = concat_last(&empty_left, &values).unwrap();
        assert_eq!(filled.shape(), [2, 2]);
        assert_eq!(filled.data(), [1.0, 2.0, 3.0, 4.0]);

        let single = Tensor::new(&[], vec![1.0]).unwrap();
        let error = concat_last(&single, &single).unwrap_err();
        assert!(matches!(error, ShapeError::Mismatch { .. }));

        let empty_prefix = Tensor::new(&[0, 3], Vec::new()).unwrap();
        let empty_prefix_right = Tensor::new(&[0, 2], Vec::new()).unwrap();
        let empty = concat_last(&empty_prefix, &empty_prefix_right).unwrap();
        assert_eq!(empty.shape(), [0, 5]);
        assert!(empty.data().is_empty());

        let rank_mismatch =
            concat_last(&values, &Tensor::new(&[2], vec![0.0; 2]).unwrap()).unwrap_err();
        assert!(matches!(rank_mismatch, ShapeError::Mismatch { .. }));

        let prefix_mismatch = concat_last(
            &Tensor::new(&[2, 3], vec![0.0; 6]).unwrap(),
            &Tensor::new(&[3, 2], vec![0.0; 6]).unwrap(),
        )
        .unwrap_err();
        assert!(matches!(prefix_mismatch, ShapeError::Mismatch { .. }));
    }

    #[test]
    fn append_joints_to_state_interleaves_batched_rows() {
        let left = JointState::new(
            Tensor::new(&[1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            Some(Tensor::new(&[1, 2, 3], vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap()),
            Some(Tensor::zeros(&[1, 2, 3]).unwrap()),
            Some(Tensor::zeros(&[1, 2, 3]).unwrap()),
            Some(Tensor::new(&[1], vec![0.5]).unwrap()),
            Some(names(&["a", "b", "c"])),
        )
        .unwrap();
        let right = JointState::new(
            Tensor::new(&[1, 2], vec![9.0, 10.0]).unwrap(),
            None,
            None,
            None,
            Some(Tensor::new(&[1], vec![0.25]).unwrap()),
            Some(names(&["x", "y"])),
        )
        .unwrap();

        let joined = append_joints_to_state(&left, &right).unwrap();
        assert_eq!(joined.position().shape(), [1, 2, 5]);
        assert_eq!(
            joined.position().data(),
            [1.0, 2.0, 3.0, 9.0, 10.0, 4.0, 5.0, 6.0, 9.0, 10.0]
        );
        assert_eq!(joined.velocity().unwrap().shape(), [1, 2, 5]);
        assert_eq!(
            joined.velocity().unwrap().data(),
            [0.1, 0.2, 0.3, 0.0, 0.0, 0.4, 0.5, 0.6, 0.0, 0.0]
        );
        assert_eq!(joined.acceleration().unwrap().shape(), [1, 2, 5]);
        assert_eq!(joined.jerk().unwrap().shape(), [1, 2, 5]);
        assert_eq!(
            joined.joint_names().unwrap(),
            names(&["a", "b", "c", "x", "y"])
        );
        assert_eq!(joined.dt().unwrap().data(), [0.25]);
    }

    #[test]
    fn append_joints_to_state_broadcasts_one_locked_joint_and_rejects_mismatch() {
        let left = JointState::from_position(
            Tensor::new(&[1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            Some(names(&["a", "b", "c"])),
        )
        .unwrap();
        let single = JointState::from_position(
            Tensor::new(&[1, 1], vec![9.0]).unwrap(),
            Some(names(&["x"])),
        )
        .unwrap();
        let joined = append_joints_to_state(&left, &single).unwrap();
        assert_eq!(joined.position().shape(), [1, 2, 4]);
        assert_eq!(
            joined.position().data(),
            [1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0, 9.0]
        );

        let mismatched = JointState::from_position(
            Tensor::new(&[3, 2], vec![0.0; 6]).unwrap(),
            Some(names(&["x", "y"])),
        )
        .unwrap();
        let error = append_joints_to_state(&left, &mismatched).unwrap_err();
        assert!(
            matches!(error, StateOpsError::Shape(ShapeError::Mismatch { .. })),
            "unexpected error: {error}"
        );
    }
}
