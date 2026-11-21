// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared value types for the cuRobo port.
//!
//! Every type here mirrors a Python cuRobo data class and keeps its tensor
//! layout: batches precede the horizon, the joint dimension is last on a
//! [`JointState`], tool poses are `[B, H, L, 3/4]`, goal tool poses add a goal-set
//! dimension (`[B, H, L, G, 3/4]`), and a spline carries `[B, C, D]` controls with
//! one physical timing law.
//!
//! Values are contiguous `f32` in meters, radians, seconds, and `wxyz`
//! quaternions. Container construction validates rank, dimension, name count,
//! and name uniqueness, so a malformed layout fails at the boundary with a
//! typed [`TypeError`] instead of propagating into a solver. Rotation math is
//! delegated to [`curobo_core`] so this crate never re-implements it.

#![warn(missing_docs)]

mod device_cfg;
mod error;
mod joint_state;
mod pose;
mod robot_state;
mod spline;
mod tensor;
mod tool_pose;

pub use curobo_core::{Mat3, MathError, Quat, Se3, Vec3};

pub use device_cfg::{DType, Device, DeviceCfg, DeviceKind};
pub use error::{NameError, ShapeError, TypeError};
pub use joint_state::JointState;
pub use pose::Pose;
pub use robot_state::RobotState;
pub use spline::{SplineTrajectory, TimeOptTiming, TrajectoryTiming, UniformTiming};
pub use tensor::Tensor;
pub use tool_pose::{GoalToolPose, ToolPose};
