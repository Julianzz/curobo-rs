// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registration dump of the configured cost terms.
//!
//! The dump records every term's configured weight, the weight the term actually
//! evaluates with, its activation distance, and whether a manager-side divisor
//! was applied. The only cost whose two weights differ is `self_collision`,
//! which `RobotCostManager` divides by the transition model's
//! `interpolation_steps`.

use std::path::Path;

use serde::Serialize;

use crate::base::CostTerm;
use crate::collision::{SceneCollisionCost, SelfCollisionCost};
use crate::cspace::{CSpaceDistCost, PositionCSpaceCost, StateCSpaceCost};
use crate::error::CostError;
use crate::support_polygon::SupportPolygonCost;
use crate::tool_pose::ToolPoseCost;
use crate::tool_relative_transform::ToolRelativeTransformCost;
use crate::tool_velocity_limit::ToolVelocityLimitCost;

/// Canonical name of one cost term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CostType {
    /// Joint-space bounds and target.
    #[serde(rename = "cspace")]
    CSpace,
    /// Absolute tool-pose tracking.
    #[serde(rename = "tool_pose")]
    ToolPose,
    /// Robot-vs-scene collision.
    #[serde(rename = "scene_collision")]
    SceneCollision,
    /// Robot self-collision.
    #[serde(rename = "self_collision")]
    SelfCollision,
    /// Projected tool speed limits.
    #[serde(rename = "tool_velocity_limit")]
    ToolVelocityLimit,
    /// Planar support-polygon cost.
    #[serde(rename = "support_polygon")]
    SupportPolygon,
    /// Reference-relative tool transforms.
    #[serde(rename = "tool_relative_transform")]
    ToolRelativeTransform,
    /// Distance from the start configuration.
    #[serde(rename = "start_cspace_dist")]
    StartCSpaceDistance,
    /// Distance to the target configuration.
    #[serde(rename = "target_cspace_dist")]
    TargetCSpaceDistance,
}

impl CostType {
    /// Parse the cost-manager key.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::UnknownCostType`] for any other name.
    pub fn parse(name: &str) -> Result<Self, CostError> {
        match name {
            "cspace" => Ok(Self::CSpace),
            "tool_pose" => Ok(Self::ToolPose),
            "scene_collision" => Ok(Self::SceneCollision),
            "self_collision" => Ok(Self::SelfCollision),
            "tool_velocity_limit" => Ok(Self::ToolVelocityLimit),
            "support_polygon" => Ok(Self::SupportPolygon),
            "tool_relative_transform" => Ok(Self::ToolRelativeTransform),
            "start_cspace_dist" => Ok(Self::StartCSpaceDistance),
            "target_cspace_dist" => Ok(Self::TargetCSpaceDistance),
            other => Err(CostError::UnknownCostType {
                name: other.to_owned(),
            }),
        }
    }

    /// Cost-manager key of this type.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CSpace => "cspace",
            Self::ToolPose => "tool_pose",
            Self::SceneCollision => "scene_collision",
            Self::SelfCollision => "self_collision",
            Self::ToolVelocityLimit => "tool_velocity_limit",
            Self::SupportPolygon => "support_polygon",
            Self::ToolRelativeTransform => "tool_relative_transform",
            Self::StartCSpaceDistance => "start_cspace_dist",
            Self::TargetCSpaceDistance => "target_cspace_dist",
        }
    }
}

/// One registered cost term.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CostRegistrationEntry {
    /// Cost-manager key.
    pub name: &'static str,
    /// Cost type.
    pub cost_type: CostType,
    /// Weight as written in the Python configuration.
    pub configured_weight: Vec<f32>,
    /// Weight the term evaluates with.
    pub effective_weight: Vec<f32>,
    /// Activation distances, when the term has any.
    pub activation_distance: Vec<f32>,
    /// Manager-side divisor applied to the configured weight.
    pub weight_divisor: Option<f32>,
    /// Whether any effective weight is nonzero.
    pub enabled: bool,
}

/// Every registered cost term, in registration order.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CostRegistration {
    /// Registered terms.
    pub entries: Vec<CostRegistrationEntry>,
}

impl CostRegistration {
    /// Build an empty registration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a term whose effective weight equals its configured weight.
    pub fn add_term<T: CostTerm>(&mut self, cost_type: CostType, term: &T) -> &mut Self {
        self.push(
            cost_type,
            term.name(),
            term.weight(),
            term.activation_distance(),
            None,
        )
    }

    /// Register a joint-space bound cost.
    pub fn add_position_cspace(&mut self, cost: &PositionCSpaceCost) -> &mut Self {
        self.add_term(CostType::CSpace, cost)
    }

    /// Register a joint-space state cost.
    pub fn add_state_cspace(&mut self, cost: &StateCSpaceCost) -> &mut Self {
        self.add_term(CostType::CSpace, cost)
    }

    /// Register a goal-distance cost under its manager key.
    pub fn add_cspace_dist(&mut self, cost: &CSpaceDistCost, target: bool) -> &mut Self {
        let (cost_type, name) = if target {
            (CostType::TargetCSpaceDistance, "target_cspace_dist")
        } else {
            (CostType::StartCSpaceDistance, "start_cspace_dist")
        };
        self.push(cost_type, name, cost.weight(), &[], None)
    }

    /// Register an absolute tool-pose cost.
    pub fn add_tool_pose(&mut self, cost: &ToolPoseCost) -> &mut Self {
        self.add_term(CostType::ToolPose, cost)
    }

    /// Register a robot-vs-scene collision cost.
    pub fn add_scene_collision(&mut self, cost: &SceneCollisionCost) -> &mut Self {
        self.add_term(CostType::SceneCollision, cost)
    }

    /// Register a self-collision cost, recording the interpolation-step divisor.
    pub fn add_self_collision(&mut self, cost: &SelfCollisionCost) -> &mut Self {
        let cfg = cost.cfg();
        let divisor = if cfg.interpolation_steps > 1 {
            Some(cfg.interpolation_steps as f32)
        } else {
            None
        };
        self.push(
            CostType::SelfCollision,
            cost.name(),
            &cfg.base.weight,
            &[],
            divisor,
        )
    }

    /// Register a projected tool speed-limit cost.
    pub fn add_tool_velocity_limit(&mut self, cost: &ToolVelocityLimitCost) -> &mut Self {
        self.add_term(CostType::ToolVelocityLimit, cost)
    }

    /// Register a support-polygon cost.
    pub fn add_support_polygon(&mut self, cost: &SupportPolygonCost) -> &mut Self {
        self.add_term(CostType::SupportPolygon, cost)
    }

    /// Register a relative tool-transform cost.
    pub fn add_tool_relative_transform(&mut self, cost: &ToolRelativeTransformCost) -> &mut Self {
        self.add_term(CostType::ToolRelativeTransform, cost)
    }

    /// Look one entry up by its manager key.
    pub fn get(&self, name: &str) -> Option<&CostRegistrationEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// Verify that every effective weight is its configured weight divided by
    /// its recorded divisor, and that no weight or activation distance is
    /// negative.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] naming the first inconsistent entry.
    pub fn validate(&self) -> Result<(), CostError> {
        for entry in &self.entries {
            if entry.configured_weight.len() != entry.effective_weight.len() {
                return Err(CostError::Invalid {
                    what: "cost registration",
                    detail: format!("{}: weight lengths disagree", entry.name),
                });
            }
            let divisor = entry.weight_divisor.unwrap_or(1.0);
            for (configured, effective) in entry
                .configured_weight
                .iter()
                .zip(entry.effective_weight.iter())
            {
                let expected = configured / divisor;
                if (*effective - expected).abs() > 1e-6 {
                    return Err(CostError::Invalid {
                        what: "cost registration",
                        detail: format!(
                            "{}: effective weight {effective} is not {configured} / {divisor}",
                            entry.name
                        ),
                    });
                }
                if !configured.is_finite() || *configured < 0.0 {
                    return Err(CostError::InvalidWeight {
                        cost: entry.name,
                        value: *configured,
                    });
                }
            }
            if entry
                .activation_distance
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(CostError::Invalid {
                    what: "cost registration",
                    detail: format!("{}: activation distance is invalid", entry.name),
                });
            }
            let enabled = entry.effective_weight.iter().any(|weight| *weight != 0.0);
            if enabled != entry.enabled {
                return Err(CostError::Invalid {
                    what: "cost registration",
                    detail: format!("{}: enabled flag disagrees with its weight", entry.name),
                });
            }
        }
        Ok(())
    }

    /// Serialize the dump as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Serialization`] when serialization fails.
    pub fn dump_json(&self) -> Result<String, CostError> {
        serde_json::to_string_pretty(self)
            .map_err(|error| CostError::Serialization(error.to_string()))
    }

    /// Write the dump as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Serialization`] when serialization or the write fails.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), CostError> {
        let json = self.dump_json()?;
        std::fs::write(path, json).map_err(|error| CostError::Serialization(error.to_string()))
    }

    fn push(
        &mut self,
        cost_type: CostType,
        name: &'static str,
        configured_weight: &[f32],
        activation_distance: &[f32],
        weight_divisor: Option<f32>,
    ) -> &mut Self {
        let divisor = weight_divisor.unwrap_or(1.0);
        let effective_weight = configured_weight
            .iter()
            .map(|weight| weight / divisor)
            .collect::<Vec<f32>>();
        let enabled = effective_weight.iter().any(|weight| *weight != 0.0);
        self.entries.push(CostRegistrationEntry {
            name,
            cost_type,
            configured_weight: configured_weight.to_vec(),
            effective_weight,
            activation_distance: activation_distance.to_vec(),
            weight_divisor,
            enabled,
        });
        self
    }
}
