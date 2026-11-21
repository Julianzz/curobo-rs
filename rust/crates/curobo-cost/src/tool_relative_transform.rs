// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relative tool-transform cost around one moving reference frame.
//!
//! Mirrors `cost_tool_relative_transform.py`, `criteria_tool_relative_transform.py`,
//! and `wp_tool_relative_transform.py`: for every enabled relation the residual
//! is `inverse(T_reference) * T_related`, and the reference slot accumulates the
//! negative of the related gradients plus the rotation lever arm.

use curobo_types::{Tensor, ToolPose};

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
use crate::error::CostError;
use crate::pose_metric::{
    Matrix3, cross, projected_position_metric, projected_rotation_metric, quat_mul,
    quaternion_cotangent,
};
use crate::tensor_util::{check_indices, check_shape, from_vec, require_finite};
use crate::tool_pose::rotate_matrix;

/// Projected residual policy of one reference-relative tool transform.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolRelativeTransformCriteria {
    /// Projector of the relative position residual.
    pub position_projector: Matrix3,
    /// Projector of the relative rotation residual.
    pub rotation_projector: Matrix3,
    /// Per-axis scale of the relative position residual.
    pub position_axis_scale: [f32; 3],
    /// Per-axis scale of the relative rotation residual.
    pub rotation_axis_scale: [f32; 3],
    /// `[position, rotation]` deadband in meters and radians.
    pub tolerance: [f32; 2],
}

impl Default for ToolRelativeTransformCriteria {
    fn default() -> Self {
        Self::rigid()
    }
}

impl ToolRelativeTransformCriteria {
    /// Constrain the complete relative position and orientation.
    pub fn rigid() -> Self {
        Self {
            position_projector: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            rotation_projector: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            position_axis_scale: [1.0; 3],
            rotation_axis_scale: [1.0; 3],
            tolerance: [0.0; 2],
        }
    }

    /// Constrain the relative position while leaving orientation free.
    pub fn track_position() -> Self {
        Self {
            rotation_projector: [[0.0; 3]; 3],
            ..Self::rigid()
        }
    }

    /// Constrain the relative orientation while leaving position free.
    pub fn track_orientation() -> Self {
        Self {
            position_projector: [[0.0; 3]; 3],
            ..Self::rigid()
        }
    }

    /// Disable both residual components.
    pub fn disabled() -> Self {
        Self {
            position_projector: [[0.0; 3]; 3],
            rotation_projector: [[0.0; 3]; 3],
            ..Self::rigid()
        }
    }

    /// Whether either projected residual is active.
    pub fn enabled(&self) -> bool {
        self.position_projector
            .iter()
            .flatten()
            .any(|value| *value != 0.0)
            || self
                .rotation_projector
                .iter()
                .flatten()
                .any(|value| *value != 0.0)
    }

    /// Validate the projectors, scales, and deadband.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFinite`] for a non-finite entry and
    /// [`CostError::Invalid`] for a negative deadband.
    pub fn validate(&self) -> Result<(), CostError> {
        for projector in [&self.position_projector, &self.rotation_projector] {
            if projector.iter().flatten().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool relative transform projector",
                });
            }
        }
        for scale in [&self.position_axis_scale, &self.rotation_axis_scale] {
            if scale.iter().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool relative transform axis scale",
                });
            }
        }
        if self
            .tolerance
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(CostError::Invalid {
                what: "tool relative transform tolerance",
                detail: "tolerances must be finite and nonnegative".to_owned(),
            });
        }
        Ok(())
    }
}

/// Configuration of a one-reference relative tool-transform cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolRelativeTransformCostCfg {
    /// Weight vector `[position, rotation]` and output flags.
    pub base: BaseCostCfg,
    /// Tool frames in link order.
    pub tool_frames: Vec<String>,
    /// Index of the reference frame inside `tool_frames`.
    pub reference_link_index: usize,
    /// Criteria in the same order as `tool_frames`; the reference slot is ignored.
    pub criteria: Vec<ToolRelativeTransformCriteria>,
}

impl ToolRelativeTransformCostCfg {
    /// Build the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than two entries,
    /// [`CostError::Invalid`] for an empty or repeated frame list or an
    /// out-of-range reference, [`CostError::Shape`] for a mismatched criteria
    /// count, and the criteria validation failures.
    pub fn new(
        weight: &[f32],
        tool_frames: Vec<String>,
        reference_tool_frame: &str,
        criteria: Vec<ToolRelativeTransformCriteria>,
    ) -> Result<Self, CostError> {
        if weight.len() != 2 {
            return Err(CostError::WeightLength {
                cost: "tool_relative_transform",
                expected: 2,
                found: weight.len(),
            });
        }
        if tool_frames.is_empty() {
            return Err(CostError::Invalid {
                what: "tool_relative_transform tool_frames",
                detail: "at least one tool frame is required".to_owned(),
            });
        }
        for (index, frame) in tool_frames.iter().enumerate() {
            if tool_frames[..index].contains(frame) {
                return Err(CostError::Invalid {
                    what: "tool_relative_transform tool_frames",
                    detail: format!("frame `{frame}` appears twice"),
                });
            }
        }
        let reference_link_index = tool_frames
            .iter()
            .position(|frame| frame == reference_tool_frame)
            .ok_or_else(|| CostError::MissingToolFrame {
                frame: reference_tool_frame.to_owned(),
            })?;
        if criteria.len() != tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_relative_transform criteria",
                expected: vec![tool_frames.len()],
                found: vec![criteria.len()],
            });
        }
        for criteria in &criteria {
            criteria.validate()?;
        }
        if criteria[reference_link_index].enabled() {
            return Err(CostError::Invalid {
                what: "tool_relative_transform criteria",
                detail: "the reference slot must be disabled".to_owned(),
            });
        }
        Ok(Self {
            base: BaseCostCfg::new("tool_relative_transform", weight)?,
            tool_frames,
            reference_link_index,
            criteria,
        })
    }
}

/// Evaluation result of the relative tool-transform cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolRelativeTransformOutput {
    /// Cost and derivatives.
    pub output: CostOutput,
    /// Per-link position distance `[batch, horizon, links]`.
    pub position_distance: Tensor,
    /// Per-link rotation distance `[batch, horizon, links]`.
    pub rotation_distance: Tensor,
}

/// Relative tool-transform cost around one reference frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolRelativeTransformCost {
    cfg: ToolRelativeTransformCostCfg,
}

impl ToolRelativeTransformCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolRelativeTransformCostCfg::new`] failures.
    pub fn new(cfg: ToolRelativeTransformCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("tool_relative_transform", 2)?;
        if cfg.criteria.len() != cfg.tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_relative_transform criteria",
                expected: vec![cfg.tool_frames.len()],
                found: vec![cfg.criteria.len()],
            });
        }
        if cfg.reference_link_index >= cfg.tool_frames.len() {
            return Err(CostError::Invalid {
                what: "tool_relative_transform reference_link_index",
                detail: "the reference lies outside tool_frames".to_owned(),
            });
        }
        for criteria in &cfg.criteria {
            criteria.validate()?;
        }
        Ok(Self { cfg })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &ToolRelativeTransformCostCfg {
        &self.cfg
    }

    /// Evaluate the relative transforms.
    ///
    /// `target_position` is `[groups, links, 3]` and `target_quaternion` is
    /// `[groups, links, 4]` in the reference frame of each group; `idxs_target`
    /// selects the group used by each batch row.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::MissingToolFrame`] when the current poses and the
    /// configuration disagree on frame names, and the shape, finiteness, and
    /// index failures of the inputs.
    pub fn forward(
        &self,
        current: &ToolPose,
        target_position: &Tensor,
        target_quaternion: &Tensor,
        idxs_target: &[usize],
    ) -> Result<ToolRelativeTransformOutput, CostError> {
        for frame in &self.cfg.tool_frames {
            if !current
                .tool_frames()
                .iter()
                .any(|candidate| candidate == frame)
            {
                return Err(CostError::MissingToolFrame {
                    frame: frame.clone(),
                });
            }
        }
        if current.tool_frames().len() != self.cfg.tool_frames.len() {
            let unknown = current
                .tool_frames()
                .iter()
                .find(|frame| !self.cfg.tool_frames.contains(frame))
                .cloned()
                .or_else(|| self.cfg.tool_frames.last().cloned())
                .unwrap_or_default();
            return Err(CostError::MissingToolFrame { frame: unknown });
        }
        let links = self.cfg.tool_frames.len();
        let shape = current.position().shape();
        if shape.len() != 4 || shape[2] != links || shape[3] != 3 {
            return Err(CostError::Shape {
                what: "tool_relative_transform position",
                expected: vec![shape[0], shape[1], links, 3],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon) = (shape[0], shape[1]);
        require_finite("tool_relative_transform position", current.position())?;
        require_finite("tool_relative_transform quaternion", current.quaternion())?;
        if target_position.shape().len() != 3 || target_position.shape()[1] != links {
            return Err(CostError::Shape {
                what: "tool_relative_transform target_position",
                expected: vec![1, links, 3],
                found: target_position.shape().to_vec(),
            });
        }
        check_shape(
            "tool_relative_transform target_quaternion",
            target_quaternion,
            &[target_position.shape()[0], links, 4],
        )?;
        require_finite("tool_relative_transform target_position", target_position)?;
        require_finite(
            "tool_relative_transform target_quaternion",
            target_quaternion,
        )?;
        check_indices(
            "tool_relative_transform idxs_target",
            idxs_target,
            batch,
            target_position.shape()[0],
        )?;

        let position_weight = self.cfg.base.weight[0];
        let rotation_weight = self.cfg.base.weight[1];
        let reference = self.cfg.reference_link_index;
        let positions = current.position().data();
        let quaternions = current.quaternion().data();
        let target_positions = target_position.data();
        let target_quaternions = target_quaternion.data();

        let mut value = vec![0.0f32; batch * horizon];
        let mut gradient_position = vec![0.0f32; batch * horizon * links * 3];
        let mut gradient_quaternion = vec![0.0f32; batch * horizon * links * 4];
        let mut position_distance = vec![0.0f32; batch * horizon * links];
        let mut rotation_distance = vec![0.0f32; batch * horizon * links];

        for b in 0..batch {
            let group = idxs_target[b];
            for h in 0..horizon {
                let state_base = (b * horizon + h) * links;
                let reference_index = state_base + reference;
                let reference_position = [
                    positions[reference_index * 3],
                    positions[reference_index * 3 + 1],
                    positions[reference_index * 3 + 2],
                ];
                let reference_quaternion = [
                    quaternions[reference_index * 4],
                    quaternions[reference_index * 4 + 1],
                    quaternions[reference_index * 4 + 2],
                    quaternions[reference_index * 4 + 3],
                ];
                let inverse_reference = [
                    reference_quaternion[0],
                    -reference_quaternion[1],
                    -reference_quaternion[2],
                    -reference_quaternion[3],
                ];
                let reference_rotation = crate::pose_metric::quat_to_matrix(reference_quaternion);

                let mut reference_position_gradient = [0.0f32; 3];
                let mut reference_angular_gradient = [0.0f32; 3];

                for link in 0..links {
                    if link == reference || !self.cfg.criteria[link].enabled() {
                        continue;
                    }
                    let state_index = state_base + link;
                    let related_position = [
                        positions[state_index * 3],
                        positions[state_index * 3 + 1],
                        positions[state_index * 3 + 2],
                    ];
                    let related_quaternion = [
                        quaternions[state_index * 4],
                        quaternions[state_index * 4 + 1],
                        quaternions[state_index * 4 + 2],
                        quaternions[state_index * 4 + 3],
                    ];
                    let relative_position = rotate_matrix(
                        reference_rotation_transpose(reference_quaternion),
                        [
                            related_position[0] - reference_position[0],
                            related_position[1] - reference_position[1],
                            related_position[2] - reference_position[2],
                        ],
                    );
                    let relative_quaternion = quat_mul(inverse_reference, related_quaternion);
                    let criteria = &self.cfg.criteria[link];
                    let target_index = (group * links + link) * 3;
                    let target_quaternion_index = (group * links + link) * 4;
                    let position = projected_position_metric(
                        relative_position,
                        [
                            target_positions[target_index],
                            target_positions[target_index + 1],
                            target_positions[target_index + 2],
                        ],
                        criteria.position_projector,
                        criteria.position_axis_scale,
                        criteria.tolerance[0],
                        position_weight,
                    );
                    let rotation = projected_rotation_metric(
                        relative_quaternion,
                        [
                            target_quaternions[target_quaternion_index],
                            target_quaternions[target_quaternion_index + 1],
                            target_quaternions[target_quaternion_index + 2],
                            target_quaternions[target_quaternion_index + 3],
                        ],
                        criteria.rotation_projector,
                        criteria.rotation_axis_scale,
                        criteria.tolerance[1],
                        rotation_weight,
                    )?;
                    value[b * horizon + h] += position.cost + rotation.cost;
                    position_distance[state_index] = position.distance;
                    rotation_distance[state_index] = rotation.distance;

                    let related_position_gradient =
                        rotate_matrix(reference_rotation, position.gradient);
                    let related_angular_gradient =
                        rotate_matrix(reference_rotation, rotation.gradient);
                    gradient_position[state_index * 3..state_index * 3 + 3]
                        .copy_from_slice(&related_position_gradient);
                    let related_cotangent =
                        quaternion_cotangent(related_angular_gradient, related_quaternion);
                    gradient_quaternion[state_index * 4..state_index * 4 + 4]
                        .copy_from_slice(&related_cotangent);

                    for axis in 0..3 {
                        reference_position_gradient[axis] -= related_position_gradient[axis];
                    }
                    let lever = cross(position.gradient, relative_position);
                    let relative_angular = [
                        lever[0] - rotation.gradient[0],
                        lever[1] - rotation.gradient[1],
                        lever[2] - rotation.gradient[2],
                    ];
                    let reference_angular = rotate_matrix(reference_rotation, relative_angular);
                    for axis in 0..3 {
                        reference_angular_gradient[axis] += reference_angular[axis];
                    }
                }

                gradient_position[reference_index * 3..reference_index * 3 + 3]
                    .copy_from_slice(&reference_position_gradient);
                let reference_cotangent =
                    quaternion_cotangent(reference_angular_gradient, reference_quaternion);
                gradient_quaternion[reference_index * 4..reference_index * 4 + 4]
                    .copy_from_slice(&reference_cotangent);
            }
        }

        Ok(ToolRelativeTransformOutput {
            output: CostOutput::new(
                from_vec(&[batch, horizon], value)?,
                CostGradient {
                    tool_position: Some(from_vec(&[batch, horizon, links, 3], gradient_position)?),
                    tool_quaternion: Some(from_vec(
                        &[batch, horizon, links, 4],
                        gradient_quaternion,
                    )?),
                    ..CostGradient::default()
                },
            ),
            position_distance: from_vec(&[batch, horizon, links], position_distance)?,
            rotation_distance: from_vec(&[batch, horizon, links], rotation_distance)?,
        })
    }
}

impl CostTerm for ToolRelativeTransformCost {
    fn name(&self) -> &'static str {
        "tool_relative_transform"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}

fn reference_rotation_transpose(quaternion: [f32; 4]) -> Matrix3 {
    let matrix = crate::pose_metric::quat_to_matrix(quaternion);
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}
