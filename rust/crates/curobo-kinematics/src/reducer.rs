// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Degree-of-freedom reduction: the links and joints a tool frame needs, and
//! the active/locked mapping back to the full joint state.
//!
//! This mirrors `curobo/_src/robot/kinematics/kinematics_reducer.py`. Reducing a
//! robot keeps only the parent chain of the requested tool frames, so the joints
//! that move those links stay active and every other joint is locked at its
//! default position. [`reduce_dof`] is the pure mapping step: it reports the kept
//! link and joint indices and builds the lock joint state, and
//! [`JointReduction::reconstruct`] appends those locked joints and reorders to a
//! target joint order, which is how an optimization in reduced coordinates
//! returns to the full robot. Reordering itself is the `JointState::reorder` of
//! `curobo-types`, so a repeated or unknown joint name is the typed
//! [`curobo_types::NameError`] there instead of a panic.

use std::collections::BTreeSet;

use curobo_model::KinematicsModel;
use curobo_types::{JointState, ShapeError, Tensor, TypeError};
use thiserror::Error;

use crate::state_ops::{StateOpsError, append_joints_to_state};

/// Any failure raised while reducing degrees of freedom.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ReducerError {
    /// None of the requested links is a tool frame of the model.
    #[error("none of the desired links {requested:?} is a tool frame of the model")]
    NoDesiredLinks {
        /// Requested link names.
        requested: Vec<String>,
    },
    /// The default-position slice does not cover every model joint.
    #[error("expected {expected} default joint positions for the model joints, got {got}")]
    DefaultPositionCount {
        /// Model joint count.
        expected: usize,
        /// Supplied count.
        got: usize,
    },
    /// A tensor layout does not match the reduction.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// A joint name or coordinate violates its contract.
    #[error(transparent)]
    State(#[from] TypeError),
    /// A joint-state operation failed while reconstructing the full state.
    #[error(transparent)]
    Ops(#[from] StateOpsError),
}

/// The active/locked mapping of one reduced degree-of-freedom set.
#[derive(Clone, Debug, PartialEq)]
pub struct JointReduction {
    needed_links: Vec<usize>,
    needed_joints: Vec<usize>,
    stored_indices: Vec<usize>,
    joint_names: Vec<String>,
    locked_joint_names: Vec<String>,
    locked_joint_positions: Vec<f32>,
}

/// Keep only the links and joints that `desired_link_names` needs.
///
/// `defaults` holds one default position per model joint, in
/// [`KinematicsModel::joint_names`] order; a joint removed by the reduction is
/// locked at its default, which is what `reduce_dof` reads from
/// `cspace.default_joint_position`. Locked joints the model already had are kept
/// first, in model order, and removed active joints follow in model order.
///
/// # Errors
///
/// Returns [`ReducerError::NoDesiredLinks`] when no requested link is a tool
/// frame, and [`ReducerError::DefaultPositionCount`] when `defaults` is not one
/// value per model joint.
pub fn reduce_dof(
    model: &KinematicsModel,
    desired_link_names: &[String],
    defaults: &[f32],
) -> Result<JointReduction, ReducerError> {
    if defaults.len() != model.dof() {
        return Err(ReducerError::DefaultPositionCount {
            expected: model.dof(),
            got: defaults.len(),
        });
    }
    let tool_frames = model.tool_frames();
    let stored_indices: Vec<usize> = tool_frames
        .iter()
        .enumerate()
        .filter(|(_, frame)| desired_link_names.contains(frame))
        .map(|(index, _)| index)
        .collect();
    if stored_indices.is_empty() {
        return Err(ReducerError::NoDesiredLinks {
            requested: desired_link_names.to_vec(),
        });
    }

    let mut needed_links = BTreeSet::new();
    for &stored in &stored_indices {
        let link = model.tool_frame_map()[stored];
        needed_links.extend(model.link_chain(link).iter().copied());
    }
    let needed_links: Vec<usize> = needed_links.into_iter().collect();

    let mut needed_joints = BTreeSet::new();
    for &link in &needed_links {
        if let Some(joint) = model.links()[link].joint {
            needed_joints.insert(joint);
        }
    }
    let needed_joints: Vec<usize> = needed_joints.into_iter().collect();
    let joint_names: Vec<String> = needed_joints
        .iter()
        .map(|joint| model.joint_names()[*joint].clone())
        .collect();

    let mut locked_joint_names = Vec::new();
    let mut locked_joint_positions = Vec::new();
    for locked in model.locked_joints() {
        if !joint_names.contains(&locked.name) {
            locked_joint_names.push(locked.name.clone());
            locked_joint_positions.push(locked.value);
        }
    }
    for (index, name) in model.joint_names().iter().enumerate() {
        if !joint_names.contains(name) {
            locked_joint_names.push(name.clone());
            locked_joint_positions.push(defaults[index]);
        }
    }

    Ok(JointReduction {
        needed_links,
        needed_joints,
        stored_indices,
        joint_names,
        locked_joint_names,
        locked_joint_positions,
    })
}

impl JointReduction {
    /// Link indices the reduced tree keeps, base first.
    pub fn needed_links(&self) -> &[usize] {
        &self.needed_links
    }

    /// Active joint indices the reduced tree keeps, in ascending model order.
    pub fn needed_joints(&self) -> &[usize] {
        &self.needed_joints
    }

    /// Tool-frame indices whose poses the reduced tree keeps.
    pub fn stored_indices(&self) -> &[usize] {
        &self.stored_indices
    }

    /// Reduced active joint names, in the order of the reduced joint dimension.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Joints locked at a fixed value, existing model locks first.
    pub fn locked_joint_names(&self) -> &[String] {
        &self.locked_joint_names
    }

    /// Value of each locked joint, aligned with
    /// [`JointReduction::locked_joint_names`].
    pub fn locked_joint_positions(&self) -> &[f32] {
        &self.locked_joint_positions
    }

    /// Number of active joints left after the reduction.
    pub fn dof(&self) -> usize {
        self.joint_names.len()
    }

    /// Lock joint state of the reduction, or `None` when nothing is locked.
    ///
    /// # Errors
    ///
    /// Returns [`ReducerError::Shape`] when the locked positions do not form a
    /// dense `[locked]` tensor.
    pub fn lock_joint_state(&self) -> Result<Option<JointState>, ReducerError> {
        if self.locked_joint_names.is_empty() {
            return Ok(None);
        }
        let position = Tensor::new(
            &[self.locked_joint_positions.len()],
            self.locked_joint_positions.clone(),
        )?;
        Ok(Some(JointState::from_position(
            position,
            Some(self.locked_joint_names.clone()),
        )?))
    }

    /// Rebuild a full state from one in reduced joint order.
    ///
    /// The locked joints are appended with zero derivatives and the result is
    /// reordered to `target_joint_names` when one is given; otherwise the order
    /// is the reduced joints followed by the locked joints.
    ///
    /// # Errors
    ///
    /// Returns [`ReducerError::Ops`] when the reduced state is not a valid
    /// `JointState` of this reduction, or when a target name is unknown or
    /// repeated (a `curobo_types::NameError`).
    pub fn reconstruct(
        &self,
        reduced: &JointState,
        target_joint_names: Option<&[String]>,
    ) -> Result<JointState, ReducerError> {
        let mut full = match self.lock_joint_state()? {
            Some(lock) => append_joints_to_state(reduced, &lock)?,
            None => reduced.clone(),
        };
        if let Some(target) = target_joint_names {
            full = full.reorder(target)?;
        }
        Ok(full)
    }
}
