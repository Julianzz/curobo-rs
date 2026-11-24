// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU forward kinematics, geometric Jacobians, inverse dynamics, and the
//! degree-of-freedom reduction and joint-state operations around them.
//!
//! [`Kinematics`] evaluates one fused pass of the cuRobo kinematics kernel on
//! the host: every link transform of the model's tree, the geometric Jacobian
//! of every tool frame, and the world position of every collision sphere, for a
//! `[batch, horizon]` grid of joint positions. The pass mirrors
//! `curobo/_src/curobolib/kernels/kinematics/kinematics_forward_kernel.cuh`:
//! a link transform is its parent transform composed with
//! `fixed_transform * joint_motion(multiplier * q + offset)`, links combine in
//! tree order, and a Jacobian column accumulates the contribution of every link
//! the joint moves (a mimic link can add a scaled copy).
//!
//! [`Dynamics`] evaluates inverse dynamics on the same tree with the RNEA and
//! CRBA of `curobo/_src/robot/dynamics/`: joint torques from a joint state, the
//! joint-space mass matrix, and the reverse-mode gradients of both, with
//! link-local mass properties that a payload can be folded into.
//!
//! # Conventions
//!
//! Positions are meters, angles are radians, mass is kilograms, and everything
//! is `f32`. Link poses are expressed in the model's base-link frame as `wxyz`
//! quaternions with a canonical nonnegative `w`. Jacobian rows are world-frame
//! linear `xyz` followed by angular `xyz`, and the tensor is `[B, H, T, 6, D]`
//! for `T` tool frames and `D` active joints. Only active joints contribute a
//! column; locked joints and mimic joints are folded into the tree by the model.
//!
//! The result type carries the full link set ([`KinematicsState::link_poses`])
//! as well as the tool-frame subset, because collision spheres and attachments
//! reference links that are not tool frames.
//!
//! [`reduce_dof`] keeps only the joints that move a set of tool frames and
//! reports the joints it locks, and [`JointReduction::reconstruct`] maps a state
//! in reduced coordinates back to the full joint order. The state operations the
//! solvers call live beside it: appending locked joints, filter blending with
//! [`FilterCoeff`], and the trajectory gather/trim/index helpers.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod dynamics;
mod forward;
mod kinematics;
mod reducer;
mod spatial;
mod state_ops;

pub use curobo_types::TypeError;
pub use dynamics::{Dynamics, DynamicsError, InverseDynamicsGradients, LinkInertia};
pub use kinematics::{Kinematics, KinematicsState, KinematicsWorkspace};
pub use reducer::{JointReduction, ReducerError, reduce_dof};
pub use spatial::{
    Matrix6, SpatialForce, SpatialMotion, accumulate_transformed_inertia, force_cross,
    motion_cross, transform_force, transform_motion,
};
pub use state_ops::{
    FilterCoeff, StateOpsError, append_joints_to_state, blend_joint_states,
    copy_joint_state_at_index, gather_joint_state_by_seed, get_joint_state_at_horizon_index,
    index_joint_state_dof, trim_joint_state_trajectory,
};
