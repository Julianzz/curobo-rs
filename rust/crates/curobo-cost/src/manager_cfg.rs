// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost-manager configuration a solver hands to [`CostManager`].
//!
//! Mirrors `curobo/_src/rollout/cost_manager/cost_manager_robot_cfg.py`: every
//! optional sub-config selects one term, and building the manager registers the
//! terms in the Python registration order. Two manager behaviours live here
//! because they are configuration decisions, not term arithmetic:
//!
//! - a self-collision or scene-collision term is registered disabled when the
//!   robot model has no collision spheres, and
//! - `requires_tool_jacobians` reports whether the transition model must compute
//!   tool Jacobians for the speed-limit term.

use curobo_model::KinematicsModel;

use crate::collision::{
    SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost, SelfCollisionCostCfg,
};
use crate::component::{
    CSpaceComponent, CSpaceDistComponent, SceneCollisionComponent, SelfCollisionComponent,
    ToolPoseComponent, ToolRelativeTransformComponent, ToolVelocityLimitComponent,
};
use crate::cspace::{
    CSpaceCostCfg, CSpaceCostType, CSpaceDistCost, CSpaceDistCostCfg, PositionCSpaceCost,
    StateCSpaceCost,
};
use crate::error::CostError;
use crate::manager::CostManager;
use crate::tool_pose::{ToolPoseCost, ToolPoseCostCfg};
use crate::tool_relative_transform::{ToolRelativeTransformCost, ToolRelativeTransformCostCfg};
use crate::tool_velocity_limit::{ToolVelocityLimitCost, ToolVelocityLimitCostCfg};

/// Optional sub-configuration of every cost term one manager can own.
///
/// A `None` field leaves that term unregistered, exactly as the Python
/// configuration does.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RobotCostManagerCfg {
    /// Robot self-collision cost.
    pub self_collision_cfg: Option<SelfCollisionCostCfg>,
    /// Robot-vs-scene collision cost.
    pub scene_collision_cfg: Option<SceneCollisionCostCfg>,
    /// Joint-space bound cost, position or state according to `cost_type`.
    pub cspace_cfg: Option<CSpaceCostCfg>,
    /// Distance from the start configuration, evaluated only for convergence.
    pub start_cspace_dist_cfg: Option<CSpaceDistCostCfg>,
    /// Distance to the target configuration, evaluated only for convergence.
    pub target_cspace_dist_cfg: Option<CSpaceDistCostCfg>,
    /// Absolute tool-pose tracking cost.
    pub tool_pose_cfg: Option<ToolPoseCostCfg>,
    /// Reference-relative tool-transform cost.
    pub tool_relative_transform_cfg: Option<ToolRelativeTransformCostCfg>,
    /// Projected tool speed-limit cost.
    pub tool_velocity_limit_cfg: Option<ToolVelocityLimitCostCfg>,
}

impl RobotCostManagerCfg {
    /// Build an empty configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether any term is configured.
    pub fn is_empty(&self) -> bool {
        self.cost_names().is_empty()
    }

    /// Manager keys of the configured terms, in registration order.
    pub fn cost_names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.self_collision_cfg.is_some() {
            names.push("self_collision");
        }
        if self.scene_collision_cfg.is_some() {
            names.push("scene_collision");
        }
        if self.cspace_cfg.is_some() {
            names.push("cspace");
        }
        if self.tool_pose_cfg.is_some() {
            names.push("tool_pose");
        }
        if self.tool_relative_transform_cfg.is_some() {
            names.push("tool_relative_transform");
        }
        if self.tool_velocity_limit_cfg.is_some() {
            names.push("tool_velocity_limit");
        }
        if self.start_cspace_dist_cfg.is_some() {
            names.push("start_cspace_dist");
        }
        if self.target_cspace_dist_cfg.is_some() {
            names.push("target_cspace_dist");
        }
        names
    }

    /// Whether a transition model must compute tool Jacobians for this manager.
    pub fn requires_tool_jacobians(&self) -> bool {
        self.tool_velocity_limit_cfg.is_some()
    }

    /// Validate every configured term whose configuration is self-contained.
    ///
    /// Self-collision is validated up to the model-dependent table, and the
    /// remaining terms run their full constructor validation.
    ///
    /// # Errors
    ///
    /// Returns the constructor failure of the first invalid term.
    pub fn validate(&self) -> Result<(), CostError> {
        if let Some(cfg) = &self.self_collision_cfg {
            cfg.base.validate("self_collision", 1)?;
            if cfg.interpolation_steps == 0 {
                return Err(CostError::Invalid {
                    what: "self_collision interpolation_steps",
                    detail: "must be at least 1".to_owned(),
                });
            }
        }
        if let Some(cfg) = &self.scene_collision_cfg {
            SceneCollisionCost::new(cfg.clone())?;
        }
        if let Some(cfg) = &self.cspace_cfg {
            match cfg.cost_type {
                CSpaceCostType::Position => drop(PositionCSpaceCost::new(cfg.clone())?),
                CSpaceCostType::State => drop(StateCSpaceCost::new(cfg.clone())?),
            }
        }
        if let Some(cfg) = &self.tool_pose_cfg {
            drop(ToolPoseCost::new(cfg.clone())?);
        }
        if let Some(cfg) = &self.tool_relative_transform_cfg {
            drop(ToolRelativeTransformCost::new(cfg.clone())?);
        }
        if let Some(cfg) = &self.tool_velocity_limit_cfg {
            drop(ToolVelocityLimitCost::new(cfg.clone())?);
        }
        if let Some(cfg) = &self.start_cspace_dist_cfg {
            drop(CSpaceDistCost::new(cfg.clone())?);
        }
        if let Some(cfg) = &self.target_cspace_dist_cfg {
            drop(CSpaceDistCost::new(cfg.clone())?);
        }
        Ok(())
    }

    /// Build the manager and register every configured term.
    ///
    /// `model` is required by the self-collision term and, when present, decides
    /// whether the collision terms start disabled for a sphereless robot.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when self-collision is configured without a
    /// model and the constructor failures of every configured term.
    pub fn build(
        &self,
        model: Option<&KinematicsModel>,
        sum_horizon: bool,
    ) -> Result<CostManager, CostError> {
        let mut manager = CostManager::new(sum_horizon);
        if let Some(cfg) = &self.self_collision_cfg {
            let model = model.ok_or_else(|| CostError::Invalid {
                what: "self_collision",
                detail: "a kinematics model is required to build self collision".to_owned(),
            })?;
            let cost = SelfCollisionCost::new(model, cfg.clone())?;
            let enabled = !model.spheres().is_empty();
            manager.register(Box::new(SelfCollisionComponent::with_enabled(
                cost, enabled,
            )))?;
        }
        let has_spheres = model.is_none_or(|model| !model.spheres().is_empty());
        if let Some(cfg) = &self.scene_collision_cfg {
            let cost = SceneCollisionCost::new(cfg.clone())?;
            manager.register(Box::new(SceneCollisionComponent::with_enabled(
                cost,
                has_spheres,
            )))?;
        }
        if let Some(cfg) = &self.cspace_cfg {
            let component = match cfg.cost_type {
                CSpaceCostType::Position => {
                    CSpaceComponent::position(PositionCSpaceCost::new(cfg.clone())?)
                }
                CSpaceCostType::State => CSpaceComponent::state(StateCSpaceCost::new(cfg.clone())?),
            };
            manager.register(Box::new(component))?;
        }
        if let Some(cfg) = &self.tool_pose_cfg {
            let cost = ToolPoseCost::new(cfg.clone())?;
            manager.register(Box::new(ToolPoseComponent::new(cost)))?;
        }
        if let Some(cfg) = &self.tool_relative_transform_cfg {
            let cost = ToolRelativeTransformCost::new(cfg.clone())?;
            manager.register(Box::new(ToolRelativeTransformComponent::new(cost)))?;
        }
        if let Some(cfg) = &self.tool_velocity_limit_cfg {
            let cost = ToolVelocityLimitCost::new(cfg.clone())?;
            manager.register(Box::new(ToolVelocityLimitComponent::new(cost)))?;
        }
        if let Some(cfg) = &self.start_cspace_dist_cfg {
            let cost = CSpaceDistCost::new(cfg.clone())?;
            manager.register(Box::new(CSpaceDistComponent::start(cost)))?;
        }
        if let Some(cfg) = &self.target_cspace_dist_cfg {
            let cost = CSpaceDistCost::new(cfg.clone())?;
            manager.register(Box::new(CSpaceDistComponent::target(cost)))?;
        }
        Ok(manager)
    }
}
