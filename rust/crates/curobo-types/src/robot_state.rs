// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot state: a joint state plus the kinematics products computed from it.

use crate::error::{ShapeError, TypeError};
use crate::joint_state::JointState;
use crate::pose::Pose;
use crate::tensor::{Tensor, require_last_dimension, require_nonzero_dims};
use crate::tool_pose::ToolPose;

/// Components of a Jacobian row: linear `xyz` then angular `xyz`.
pub const JACOBIAN_ROWS: usize = 6;

/// Collision spheres per state: `xyz` plus radius.
pub const SPHERE_COMPONENTS: usize = 4;

/// A joint state together with the forward-kinematics products for that state.
///
/// The Python `RobotState` wraps a `KinematicsState` owned by the model crate.
/// This crate cannot depend on the model crate, so the same fields live here
/// directly: tool poses `[B, H, L, 3/4]`, robot spheres `[B, H, S, 4]`, and
/// tool Jacobians `[B, H, L, 6, D]`. A state without kinematics is valid; a
/// state with kinematics must agree on the batch, horizon, joint, and link
/// dimensions.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotState {
    joint_state: JointState,
    joint_torque: Option<Tensor>,
    tool_poses: Option<ToolPose>,
    robot_spheres: Option<Tensor>,
    tool_jacobians: Option<Tensor>,
}

impl RobotState {
    /// Build a state from a joint state alone.
    pub fn new(joint_state: JointState) -> Self {
        Self {
            joint_state,
            joint_torque: None,
            tool_poses: None,
            robot_spheres: None,
            tool_jacobians: None,
        }
    }

    /// Attach joint torques, which must match the joint-state shape exactly.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Mismatch`] when the torque shape differs.
    pub fn with_joint_torque(mut self, joint_torque: Tensor) -> Result<Self, TypeError> {
        if joint_torque.shape() != self.joint_state.position().shape() {
            return Err(ShapeError::Mismatch {
                what: "robot_state.joint_torque",
                expected: self.joint_state.position().shape().to_vec(),
                got: joint_torque.shape().to_vec(),
            }
            .into());
        }
        self.joint_torque = Some(joint_torque);
        Ok(self)
    }

    /// Attach forward-kinematics products for every state in the batch.
    ///
    /// `joint_state.position` must be `[B, H, D]`; `tool_poses` must be
    /// `[B, H, L, 3/4]`; `robot_spheres` must be `[B, H, S, 4]`; and
    /// `tool_jacobians`, when present, must be `[B, H, L, 6, D]`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] for any rank, dimension, or batch mismatch.
    pub fn with_kinematics(
        mut self,
        tool_poses: ToolPose,
        robot_spheres: Tensor,
        tool_jacobians: Option<Tensor>,
    ) -> Result<Self, TypeError> {
        let position = self.joint_state.position();
        if position.rank() != 3 {
            return Err(ShapeError::Rank {
                what: "robot_state.joint_state.position",
                expected: 3,
                got: position.shape().to_vec(),
            }
            .into());
        }
        let batch = [position.shape()[0], position.shape()[1]];
        if tool_poses.shape()[..2] != batch {
            return Err(ShapeError::Mismatch {
                what: "robot_state.tool_poses batch",
                expected: batch.to_vec(),
                got: tool_poses.shape()[..2].to_vec(),
            }
            .into());
        }
        if robot_spheres.rank() != 4 {
            return Err(ShapeError::Rank {
                what: "robot_state.robot_spheres",
                expected: 4,
                got: robot_spheres.shape().to_vec(),
            }
            .into());
        }
        require_last_dimension(
            &robot_spheres,
            "robot_state.robot_spheres",
            SPHERE_COMPONENTS,
        )?;
        require_nonzero_dims(&robot_spheres, "robot_state.robot_spheres")?;
        if robot_spheres.shape()[..2] != batch {
            return Err(ShapeError::Mismatch {
                what: "robot_state.robot_spheres batch",
                expected: batch.to_vec(),
                got: robot_spheres.shape()[..2].to_vec(),
            }
            .into());
        }
        if let Some(jacobians) = &tool_jacobians {
            let expected = [
                batch[0],
                batch[1],
                tool_poses.num_links(),
                JACOBIAN_ROWS,
                self.joint_state.dof(),
            ];
            if jacobians.shape() != expected {
                return Err(ShapeError::Mismatch {
                    what: "robot_state.tool_jacobians",
                    expected: expected.to_vec(),
                    got: jacobians.shape().to_vec(),
                }
                .into());
            }
        }
        self.tool_poses = Some(tool_poses);
        self.robot_spheres = Some(robot_spheres);
        self.tool_jacobians = tool_jacobians;
        Ok(self)
    }

    /// Joint state of this robot state.
    pub fn joint_state(&self) -> &JointState {
        &self.joint_state
    }

    /// Mutable joint state; every mutation goes through the [`JointState`]
    /// constructor checks.
    pub fn joint_state_mut(&mut self) -> &mut JointState {
        &mut self.joint_state
    }

    /// Joint torques `[..., D]`, when present.
    pub fn joint_torque(&self) -> Option<&Tensor> {
        self.joint_torque.as_ref()
    }

    /// Tool poses `[B, H, L, 3/4]`, when kinematics are attached.
    pub fn tool_poses(&self) -> Option<&ToolPose> {
        self.tool_poses.as_ref()
    }

    /// Robot collision spheres `[B, H, S, 4]`, when kinematics are attached.
    pub fn robot_spheres(&self) -> Option<&Tensor> {
        self.robot_spheres.as_ref()
    }

    /// Tool Jacobians `[B, H, L, 6, D]`, when they were attached.
    pub fn tool_jacobians(&self) -> Option<&Tensor> {
        self.tool_jacobians.as_ref()
    }

    /// Tool frame names in link-dimension order; empty without kinematics.
    pub fn tool_frames(&self) -> &[String] {
        self.tool_poses
            .as_ref()
            .map_or(&[], |poses| poses.tool_frames())
    }

    /// One link posed across the batch, flattened to `[B*H, 3/4]`.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] when kinematics are not attached and
    /// [`TypeError::Name`] for a link this state does not carry.
    pub fn get_link_pose(&self, link_name: &str) -> Result<Pose, TypeError> {
        let poses = self.tool_poses.as_ref().ok_or_else(|| {
            TypeError::value("robot_state.tool_poses", "kinematics are not attached")
        })?;
        poses.get_link_pose(link_name)
    }
}

impl From<JointState> for RobotState {
    fn from(joint_state: JointState) -> Self {
        Self::new(joint_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NameError;

    fn joint_state(batch: usize, horizon: usize) -> JointState {
        JointState::zeros(
            &[batch, horizon, 2],
            Some(vec!["j0".to_owned(), "j1".to_owned()]),
        )
        .unwrap()
    }

    fn identity_quaternions(count: usize) -> Tensor {
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
        Tensor::new(&[count, 4], data).unwrap()
    }

    fn tool_poses(batch: usize, horizon: usize, links: usize) -> ToolPose {
        let frames = (0..links).map(|index| format!("tool_{index}")).collect();
        ToolPose::new(
            frames,
            Tensor::zeros(&[batch, horizon, links, 3]).unwrap(),
            identity_quaternions(batch * horizon * links)
                .reshape(&[batch, horizon, links, 4])
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn torque_shape_must_match_the_joint_state() {
        let state = JointState::zeros(
            &[2, 7],
            Some((0..7).map(|index| format!("j{index}")).collect()),
        )
        .unwrap();
        assert!(matches!(
            RobotState::new(state.clone()).with_joint_torque(Tensor::zeros(&[2, 6]).unwrap()),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "robot_state.joint_torque",
                ..
            }))
        ));
        assert!(
            RobotState::new(state)
                .with_joint_torque(Tensor::zeros(&[2, 7]).unwrap())
                .is_ok()
        );
    }

    #[test]
    fn kinematics_require_a_batched_horizon() {
        let state =
            JointState::zeros(&[2, 2], Some(vec!["j0".to_owned(), "j1".to_owned()])).unwrap();
        assert!(matches!(
            RobotState::new(state).with_kinematics(
                tool_poses(2, 1, 1),
                Tensor::zeros(&[2, 1, 4, 4]).unwrap(),
                None,
            ),
            Err(TypeError::Shape(ShapeError::Rank {
                what: "robot_state.joint_state.position",
                expected: 3,
                ..
            }))
        ));
    }

    #[test]
    fn kinematics_attach_and_expose_a_link_pose() {
        let state = RobotState::new(joint_state(2, 3))
            .with_kinematics(
                tool_poses(2, 3, 1),
                Tensor::zeros(&[2, 3, 4, 4]).unwrap(),
                Some(Tensor::zeros(&[2, 3, 1, 6, 2]).unwrap()),
            )
            .unwrap();
        assert_eq!(state.tool_frames(), ["tool_0"]);
        assert_eq!(state.robot_spheres().unwrap().shape(), [2, 3, 4, 4]);
        assert_eq!(state.tool_jacobians().unwrap().shape(), [2, 3, 1, 6, 2]);
        assert_eq!(state.get_link_pose("tool_0").unwrap().rows(), 6);
        assert!(matches!(
            state.get_link_pose("missing"),
            Err(TypeError::Name(NameError::UnknownToolFrame { .. }))
        ));
    }

    #[test]
    fn a_state_without_kinematics_has_no_link_poses() {
        let state = RobotState::new(joint_state(1, 1));
        assert!(state.tool_frames().is_empty());
        assert!(matches!(
            state.get_link_pose("tool_0"),
            Err(TypeError::Value { .. })
        ));
    }

    #[test]
    fn jacobian_link_and_joint_dimensions_are_enforced() {
        assert!(matches!(
            RobotState::new(joint_state(2, 3)).with_kinematics(
                tool_poses(2, 3, 2),
                Tensor::zeros(&[2, 3, 4, 4]).unwrap(),
                Some(Tensor::zeros(&[2, 3, 1, 6, 2]).unwrap()),
            ),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "robot_state.tool_jacobians",
                ..
            }))
        ));
        assert!(matches!(
            RobotState::new(joint_state(2, 3)).with_kinematics(
                tool_poses(2, 3, 1),
                Tensor::zeros(&[2, 3, 4, 3]).unwrap(),
                None,
            ),
            Err(TypeError::Shape(ShapeError::LastDimension {
                what: "robot_state.robot_spheres",
                ..
            }))
        ));
    }

    #[test]
    fn batch_and_horizon_must_match_the_joint_state() {
        assert!(matches!(
            RobotState::new(joint_state(2, 3)).with_kinematics(
                tool_poses(2, 4, 1),
                Tensor::zeros(&[2, 3, 4, 4]).unwrap(),
                None,
            ),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "robot_state.tool_poses batch",
                ..
            }))
        ));
    }
}
