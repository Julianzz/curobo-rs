// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot model loading, joint ordering, and kinematics parameters.
//!
//! [`RobotCfg`] reads the seven robot YAML/XRDF configurations under
//! `curobo/content/configs/robot`, [`TaskCfg`] reads the fourteen task
//! configurations under `curobo/content/configs/task`, and [`UrdfModel`]
//! parses the URDF link-joint tree they refer to. Parsing is pure: no Python
//! expressions are evaluated and no field is defaulted unless the cuRobo
//! loader itself defaults it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod authoring;
mod error;
mod model;
mod robot;
mod task;
mod urdf;
mod value;
mod xrdf;

pub use authoring::{
    CollisionCheck, CollisionMatrixStats, DebugReport, LinkFitMetrics, LiveModel, RobotBuilder,
    RobotDebugger, check_collision_spheres, default_joint_position, kinematics_config_value,
    write_robot_xrdf, write_robot_yaml, xrdf_config_value,
};
pub use error::{ConfigError, ModelError};
pub use model::{JointLimit, KinematicsModel, LinkNode, LockedJoint, MimicJoint, Sphere};
pub use robot::{
    CSpaceCfg, CollisionSphere, CollisionSpheres, DynamicsCfg, ExtraLink, KinematicsCfg, RobotCfg,
    ScalarOrVec, SphereBuffer,
};
pub use task::{
    CSpaceConstraintCfg, CSpaceCostCfg, ConstraintCfg, ConvergenceCfg, CostCfg, CspaceDistanceCfg,
    DtTrajParams, FilterCoeff, GraphPlannerCfg, GraphPlannerResourcesCfg, LbfgsCfg, MppiCfg,
    OptimizerCfg, OptimizerSettings, ParticleSamplerCfg, RolloutCfg, SampleRatioCfg,
    SceneCollisionCheckerCfg, SceneCollisionConstraintCfg, SelfCollisionConstraintCfg, SolverType,
    StateFilterCfg, TaskCfg, ToolPoseConvergenceCfg, ToolPoseCostCfg, ToolPoseCriteriaCfg,
    TransitionModelCfg,
};
pub use urdf::{
    CuroboJointType, Joint, JointLimits, JointType, Link, LinkGeometry, LinkInertial, LinkShape,
    MeshRef, Mimic, Origin, UrdfModel,
};
pub use value::ConfigValue;
pub use xrdf::XrdfCfg;
