// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU forward kinematics and geometric Jacobians.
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
//! # Conventions
//!
//! Positions are meters, angles are radians, and everything is `f32`. Link
//! poses are expressed in the model's base-link frame as `wxyz` quaternions with
//! a canonical nonnegative `w`. Jacobian rows are world-frame linear `xyz`
//! followed by angular `xyz`, and the tensor is `[B, H, T, 6, D]` for `T` tool
//! frames and `D` active joints. Only active joints contribute a column; locked
//! joints and mimic joints are folded into the tree by the model.
//!
//! The result type carries the full link set ([`KinematicsState::link_poses`])
//! as well as the tool-frame subset, because collision spheres and attachments
//! reference links that are not tool frames.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod forward;
mod kinematics;

pub use curobo_types::TypeError;
pub use kinematics::{Kinematics, KinematicsState};
