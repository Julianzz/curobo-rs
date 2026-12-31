// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost terms for trajectory and inverse-kinematics optimization.
//!
//! Every term mirrors the arithmetic of one `curobo/_src/cost/` Warp kernel in
//! `f32`, reports a per-state value in `[batch, horizon]`, and exposes the
//! analytic derivative with respect to its own inputs. Terms that consume
//! forward-kinematics output (`tool_pose`, collision, tool speed limits) take
//! the tensors the kinematics pass produces, so the rollout owns the chain rule
//! back to joint space, exactly as the Python cost manager does.
//!
//! [`CostRegistration`] records the configured weight, the effective weight, and
//! the activation distances of every term; the only effective weight that
//! differs from its configuration is `self_collision`, divided by the
//! transition model's `interpolation_steps`.
//!
//! [`CostManager`] registers any [`CostComponent`], evaluates every enabled term
//! against one [`CostInputs`]/[`CostGoals`] pair, and aggregates the results into
//! [`RolloutMetrics`] without mixing batch rows. [`RobotCostManagerCfg`] is the
//! configuration a solver uses to build that manager.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod base;
mod bound_cost;
mod bounds;
mod collision;
mod component;
mod cspace;
mod error;
mod joint_limits;
mod manager;
mod manager_cfg;
mod pose_metric;
mod registration;
mod support_polygon;
mod tensor_util;
mod tool_pose;
mod tool_relative_transform;
mod tool_velocity_limit;

pub use base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
pub use bounds::Bounds;
pub use collision::{
    SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost, SelfCollisionCostCfg,
};
pub use component::{
    CSpaceComponent, CSpaceDistComponent, CSpaceTerm, CostComponent, CostGoals, CostInputs,
    SceneCollisionComponent, SelfCollisionComponent, ToolPoseComponent,
    ToolRelativeTransformComponent, ToolVelocityLimitComponent,
};
pub use cspace::{
    CSpaceCostCfg, CSpaceCostType, CSpaceDistCost, CSpaceDistCostCfg, PositionCSpaceCost,
    PositionCSpaceInputs, PositionCSpaceWorkspace, StateCSpaceCost, StateCSpaceInputs,
    StateCSpaceWorkspace,
};
pub use error::CostError;
pub use joint_limits::JointLimits;
pub use manager::{
    ConvergenceCollection, CostAggregate, CostCollection, CostManager, CostsAndConstraints,
    Feasibility, RolloutMetrics,
};
pub use manager_cfg::RobotCostManagerCfg;
pub use pose_metric::Matrix3;
pub use registration::{CostRegistration, CostRegistrationEntry, CostType};
pub use support_polygon::{
    SUPPORT_PADDING, SUPPORT_SMOOTHING, SupportPolygonCost, SupportPolygonCostCfg,
};
pub use tool_pose::{
    PoseErrorFrame, ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria, ToolPoseOutput,
};
pub use tool_relative_transform::{
    ToolRelativeTransformCost, ToolRelativeTransformCostCfg, ToolRelativeTransformCriteria,
    ToolRelativeTransformOutput,
};
pub use tool_velocity_limit::{
    ToolVelocityLimitCost, ToolVelocityLimitCostCfg, ToolVelocityLimitCriteria,
    ToolVelocityLimitOutput,
};
