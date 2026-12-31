// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collision-aware objective of the L-BFGS stage.

use curobo_collision::Scene;
use curobo_core::{Mat3, Quat, Vec3};
use curobo_cost::{SceneCollisionCost, SelfCollisionCost};
use curobo_model::{CuroboJointType, KinematicsModel};
use curobo_optim::{Objective, OptimError};

use crate::geometry::angular_gradient;
use crate::residual::PoseContext;
use crate::solver::PoseWorkspace;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) rotation: Mat3,
    pub(crate) translation: Vec3,
}

/// Pose plus joint-limit plus scene/self collision objective of one problem.
pub(crate) struct CollisionAwareObjective<'a, 'b> {
    pub(crate) pose: PoseContext<'a>,
    pub(crate) problem: usize,
    pub(crate) lower: &'a [f32],
    pub(crate) upper: &'a [f32],
    pub(crate) joint_limit_weight: f32,
    pub(crate) scene: Option<&'a Scene>,
    pub(crate) scene_collision: Option<&'b mut SceneCollisionCost>,
    pub(crate) self_collision: Option<&'b mut SelfCollisionCost>,
    pub(crate) sphere_columns: &'a [Vec<(usize, usize)>],
    pub(crate) workspace: &'b mut PoseWorkspace,
}

impl Objective for CollisionAwareObjective<'_, '_> {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let dim = position.len();
        if gradient.len() != dim {
            return Err(OptimError::Shape {
                what: "ik gradient",
                expected: dim,
                found: gradient.len(),
            });
        }
        gradient.fill(0.0);
        self.pose.evaluate(self.workspace, position, self.problem)?;
        let mut cost = self.add_pose(gradient)?;
        cost += self.add_joint_limits(position, gradient);

        let has_scene = self.scene.is_some() && self.scene_collision.is_some();
        let has_self = self.self_collision.is_some();
        if has_scene || has_self {
            let model = self.pose.kinematics.model();
            let state = &self.workspace.state;
            link_frames_into(
                state.link_poses(),
                model.links().len(),
                &mut self.workspace.frames,
                0,
            )?;
            let frames = &self.workspace.frames;
            let spheres = state.robot_spheres();
            if let (Some(scene), Some(scene_collision)) =
                (self.scene, self.scene_collision.as_deref_mut())
            {
                scene_collision
                    .forward_into(&mut self.workspace.scene_output, scene, spheres, None)
                    .map_err(|_| OptimError::Numerical {
                        what: "ik scene collision query failed",
                    })?;
                let output = &self.workspace.scene_output;
                cost += output.value.data()[0];
                if let Some(spheres_gradient) = output.gradient.spheres.as_ref() {
                    chain_spheres(
                        gradient,
                        spheres.data(),
                        spheres_gradient.data(),
                        frames,
                        model,
                        self.sphere_columns,
                    )?;
                }
            }
            if let Some(self_collision) = self.self_collision.as_deref_mut() {
                self_collision
                    .forward_into(&mut self.workspace.self_output, spheres)
                    .map_err(|_| OptimError::Numerical {
                        what: "ik self-collision query failed",
                    })?;
                let output = &self.workspace.self_output;
                cost += output.value.data()[0];
                if let Some(spheres_gradient) = output.gradient.spheres.as_ref() {
                    chain_spheres(
                        gradient,
                        spheres.data(),
                        spheres_gradient.data(),
                        frames,
                        model,
                        self.sphere_columns,
                    )?;
                }
            }
        }

        if !cost.is_finite() || gradient.iter().any(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "ik objective",
                value: cost,
            });
        }
        Ok(cost)
    }
}

impl CollisionAwareObjective<'_, '_> {
    fn add_pose(&self, gradient: &mut [f32]) -> Result<f32, OptimError> {
        let dim = gradient.len();
        let output = &self.workspace.tool_output;
        let state = &self.workspace.state;
        let gradient_position =
            output
                .output
                .gradient
                .tool_position
                .as_ref()
                .ok_or(OptimError::Numerical {
                    what: "ik pose cost produced no position gradient",
                })?;
        let gradient_quaternion =
            output
                .output
                .gradient
                .tool_quaternion
                .as_ref()
                .ok_or(OptimError::Numerical {
                    what: "ik pose cost produced no quaternion gradient",
                })?;
        let tool_jacobian = state.tool_jacobians().data();
        let quaternion = state.tool_poses().quaternion().data();
        let gradient_position = gradient_position.data();
        let gradient_quaternion = gradient_quaternion.data();
        let links = self.pose.kinematics.tool_frames().len();
        for link in 0..links {
            let angular = angular_gradient(
                [
                    gradient_quaternion[link * 4],
                    gradient_quaternion[link * 4 + 1],
                    gradient_quaternion[link * 4 + 2],
                    gradient_quaternion[link * 4 + 3],
                ],
                [
                    quaternion[link * 4],
                    quaternion[link * 4 + 1],
                    quaternion[link * 4 + 2],
                    quaternion[link * 4 + 3],
                ],
            );
            let jacobian_base = link * 6 * dim;
            for joint in 0..dim {
                let mut value = 0.0;
                for axis in 0..3 {
                    value += tool_jacobian[jacobian_base + axis * dim + joint]
                        * gradient_position[link * 3 + axis];
                    value +=
                        tool_jacobian[jacobian_base + (3 + axis) * dim + joint] * angular[axis];
                }
                gradient[joint] += value;
            }
        }
        Ok(output.output.value.data()[0])
    }

    fn add_joint_limits(&self, position: &[f32], gradient: &mut [f32]) -> f32 {
        let weight = self.joint_limit_weight;
        let mut cost = 0.0;
        for (joint, value) in position.iter().enumerate() {
            let upper = (value - self.upper[joint]).max(0.0);
            let lower = (self.lower[joint] - value).max(0.0);
            if upper > 0.0 {
                cost += 0.5 * (weight * upper) * (weight * upper);
                gradient[joint] += weight * weight * upper;
            } else if lower > 0.0 {
                cost += 0.5 * (weight * lower) * (weight * lower);
                gradient[joint] -= weight * weight * lower;
            }
        }
        cost
    }
}

/// Copy the link frames of one sample of `poses` into `frames`.
///
/// `poses` holds `[batch, horizon, links]` positions and quaternions; `sample`
/// selects the horizon row. The IK objective uses sample `0` of a single-state
/// pose, and the trajectory objective walks every dense sample.
pub(crate) fn link_frames_into(
    poses: &curobo_types::Pose,
    links: usize,
    frames: &mut [Frame],
    sample: usize,
) -> Result<(), OptimError> {
    let position = poses.position().data();
    let quaternion = poses.quaternion().data();
    let base = sample * links;
    if position.len() < (base + links) * 3 || quaternion.len() < (base + links) * 4 {
        return Err(OptimError::Shape {
            what: "ik link poses",
            expected: (base + links) * 3,
            found: position.len(),
        });
    }
    if frames.len() < links {
        return Err(OptimError::Shape {
            what: "ik link frame scratch",
            expected: links,
            found: frames.len(),
        });
    }
    for link in 0..links {
        let rotation = Quat::from_array([
            quaternion[(base + link) * 4],
            quaternion[(base + link) * 4 + 1],
            quaternion[(base + link) * 4 + 2],
            quaternion[(base + link) * 4 + 3],
        ])
        .and_then(Quat::to_mat3)
        .map_err(|_| OptimError::Numerical {
            what: "ik link pose is not a rotation",
        })?;
        let translation = Vec3::from_array([
            position[(base + link) * 3],
            position[(base + link) * 3 + 1],
            position[(base + link) * 3 + 2],
        ])
        .map_err(|_| OptimError::Numerical {
            what: "ik link translation is not finite",
        })?;
        frames[link] = Frame {
            rotation,
            translation,
        };
    }
    Ok(())
}

/// Chain one state's sphere-center cotangents back to joint coordinates.
///
/// `points` and `cotangent` are the `[spheres * 4]` slices of one state, so the
/// IK objective and the per-sample trajectory objective share the same chain.
pub(crate) fn chain_spheres(
    gradient: &mut [f32],
    points: &[f32],
    cotangent: &[f32],
    frames: &[Frame],
    model: &KinematicsModel,
    sphere_columns: &[Vec<(usize, usize)>],
) -> Result<(), OptimError> {
    for (sphere, columns) in sphere_columns.iter().enumerate() {
        let offset = sphere * 4;
        let force = [
            cotangent[offset],
            cotangent[offset + 1],
            cotangent[offset + 2],
        ];
        if force.iter().all(|value| *value == 0.0) {
            continue;
        }
        let point = Vec3::from_array([points[offset], points[offset + 1], points[offset + 2]])
            .map_err(|_| OptimError::Numerical {
                what: "ik collision sphere center is not finite",
            })?;
        for &(joint, link) in columns {
            let frame = frames.get(link).ok_or(OptimError::Shape {
                what: "ik sphere link",
                expected: frames.len(),
                found: link,
            })?;
            let node = &model.links()[link];
            let (axis, prismatic) = axis_and_kind(node.joint_type);
            let axis_world = frame.rotation.column(axis) * node.joint_offset[0];
            let column = if prismatic {
                axis_world
            } else {
                axis_world.cross(point - frame.translation)
            };
            gradient[joint] +=
                force[0] * column.x() + force[1] * column.y() + force[2] * column.z();
        }
    }
    Ok(())
}

fn axis_and_kind(kind: CuroboJointType) -> (usize, bool) {
    use CuroboJointType::{
        Fixed, XPrism, XPrismNeg, XRot, XRotNeg, YPrism, YPrismNeg, YRot, YRotNeg, ZPrism,
        ZPrismNeg, ZRot, ZRotNeg,
    };
    match kind {
        XPrism | XPrismNeg => (0, true),
        YPrism | YPrismNeg => (1, true),
        ZPrism | ZPrismNeg => (2, true),
        XRot | XRotNeg => (0, false),
        YRot | YRotNeg => (1, false),
        ZRot | ZRotNeg => (2, false),
        Fixed => (0, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::PoseWorkspace;
    use crate::test_support::{goal, two_link_kinematics};
    use curobo_collision::Cuboid;
    use curobo_cost::{
        CostOutput, SceneCollisionCostCfg, ToolPoseCostCfg, ToolPoseCriteria, ToolPoseOutput,
    };
    use curobo_kinematics::KinematicsWorkspace;
    use curobo_types::JointState;

    #[test]
    fn ik_golden_collision_gradient_matches_finite_difference() {
        let kinematics = two_link_kinematics(true);
        let goals = goal(&kinematics, &[&[0.6, -1.2]]);
        let pose_cost = curobo_cost::ToolPoseCost::new(
            ToolPoseCostCfg::new(
                &[1.0, 1.0],
                kinematics.tool_frames().to_vec(),
                vec![ToolPoseCriteria::default()],
            )
            .expect("the pose cost configuration is valid"),
        )
        .expect("the pose cost builds");
        let mut scene = Scene::default();
        let pose = curobo_core::Se3::new(
            Mat3::IDENTITY,
            Vec3::new(0.42, 0.28, 0.0).expect("the box translation is finite"),
        )
        .expect("the box pose is valid");
        scene
            .add_cuboid(Cuboid::new("box", pose, [0.2, 0.2, 0.2]).expect("the cuboid is valid"))
            .expect("the cuboid fits the scene");
        let mut scene_collision =
            SceneCollisionCost::new(SceneCollisionCostCfg::new(&[1.0], 0.0).expect("valid"))
                .expect("the scene collision cost builds");
        let lower = [-3.0f32, -3.0];
        let upper = [3.0f32, 3.0];
        let sphere_columns = crate::solver::sphere_joint_columns(kinematics.model());
        let context = PoseContext {
            kinematics: &kinematics,
            cost: &pose_cost,
            goals: &goals,
            lower: &lower,
            upper: &upper,
            joint_limit_weight: 0.0,
        };
        let dof = kinematics.dof();
        let links = kinematics.tool_frames().len();
        let spheres = kinematics.num_spheres();
        let mut workspace = PoseWorkspace {
            joint_state: JointState::zeros(&[1, 1, dof], None).expect("the joint state builds"),
            state: kinematics
                .allocate_state(1, 1)
                .expect("the FK state builds"),
            kinematics: KinematicsWorkspace::new(&kinematics),
            tool_output: ToolPoseOutput::zeros(1, 1, links).expect("the tool output builds"),
            scene_output: CostOutput::zeros(&[1, 1], &[1, 1, spheres, 4])
                .expect("the collision output builds"),
            self_output: CostOutput::zeros(&[1, 1], &[1, 1, spheres, 4])
                .expect("the collision output builds"),
            targets: vec![0.0; links * 7],
            steps: vec![1],
            idxs_goal: vec![0],
            frames: vec![
                Frame {
                    rotation: Mat3::IDENTITY,
                    translation: Vec3::ZERO,
                };
                kinematics.model().links().len()
            ],
        };
        let mut objective = CollisionAwareObjective {
            pose: context,
            problem: 0,
            lower: &lower,
            upper: &upper,
            joint_limit_weight: 0.0,
            scene: Some(&scene),
            scene_collision: Some(&mut scene_collision),
            self_collision: None,
            sphere_columns: &sphere_columns,
            workspace: &mut workspace,
        };
        let position = [0.6f32, -1.2];
        let mut gradient = vec![0.0f32; position.len()];
        let value = objective
            .value_and_gradient(&position, &mut gradient)
            .expect("the objective evaluates");
        assert!(value > 0.0, "the colliding seed must cost more than zero");

        let step = 1.0e-3f32;
        let mut plus_gradient = vec![0.0f32; position.len()];
        let mut minus_gradient = vec![0.0f32; position.len()];
        for joint in 0..position.len() {
            let mut plus = position;
            plus[joint] += step;
            let mut minus = position;
            minus[joint] -= step;
            let plus_value = objective
                .value_and_gradient(&plus, &mut plus_gradient)
                .expect("the plus objective evaluates");
            let minus_value = objective
                .value_and_gradient(&minus, &mut minus_gradient)
                .expect("the minus objective evaluates");
            let finite_difference = (plus_value - minus_value) / (2.0 * step);
            let analytic = gradient[joint];
            assert!(
                (analytic - finite_difference).abs() <= 5.0e-3 + 5.0e-3 * finite_difference.abs(),
                "gradient joint {joint}: analytic {analytic} vs finite difference {finite_difference}"
            );
        }
    }
}
