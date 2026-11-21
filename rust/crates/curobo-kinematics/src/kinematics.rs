// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fused forward kinematics, tool-frame Jacobians, and collision spheres.

use curobo_core::{Se3, Vec3};
use curobo_model::KinematicsModel;
use curobo_types::{JointState, Pose, ShapeError, Tensor, ToolPose, TypeError};

use crate::forward::{LinkSpec, jacobian_column, link_transforms};

/// Forward-kinematics outputs for a `[B, H]` grid of joint configurations.
///
/// The tool-frame tensors keep the shapes of the CUDA runtime contract:
/// positions are `[B, H, T, 3]`, quaternions are `[B, H, T, 4]` in `wxyz` order,
/// and Jacobians are `[B, H, T, 6, D]` with linear `xyz` before angular `xyz`.
/// Collision spheres are `[B, H, S, 4]` as `x, y, z, radius`.
#[derive(Clone, Debug, PartialEq)]
pub struct KinematicsState {
    link_poses: Pose,
    tool_poses: ToolPose,
    tool_jacobians: Tensor,
    robot_spheres: Tensor,
}

impl KinematicsState {
    /// Poses of every link of the model, in tree order, `[B, H, N]`.
    ///
    /// This is a superset of the tool frames: sphere and attachment placement
    /// needs links that are not returned as tool poses.
    pub fn link_poses(&self) -> &Pose {
        &self.link_poses
    }

    /// Tool-frame poses in model tool-frame order.
    pub fn tool_poses(&self) -> &ToolPose {
        &self.tool_poses
    }

    /// Jacobians `[B, H, T, 6, D]` of the tool frames in the same order.
    pub fn tool_jacobians(&self) -> &Tensor {
        &self.tool_jacobians
    }

    /// Collision spheres `[B, H, S, 4]` in model sphere order.
    pub fn robot_spheres(&self) -> &Tensor {
        &self.robot_spheres
    }

    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        self.link_poses.position().shape()[0]
    }

    /// Horizon length `H`.
    pub fn horizon(&self) -> usize {
        self.link_poses.position().shape()[1]
    }
}

/// CPU implementation of the fused cuRobo forward-kinematics pass.
///
/// The model is immovable input: joint order, tool-frame order, collision
/// spheres, and the link tree are read from [`KinematicsModel`] once at
/// construction, so every request evaluates the same layout.
#[derive(Clone, Debug)]
pub struct Kinematics {
    model: KinematicsModel,
    links: Vec<LinkSpec>,
    tool_frames: Vec<String>,
    tool_links: Vec<usize>,
    tool_joint_links: Vec<Vec<usize>>,
}

impl Kinematics {
    /// Build the kinematics pass for a model.
    ///
    /// The model's links are in tree order (base link first), so one pass over
    /// them resolves every parent before its children, as the CUDA kernel
    /// assumes.
    pub fn new(model: KinematicsModel) -> Self {
        let links: Vec<LinkSpec> = model.links().iter().map(LinkSpec::new).collect();
        debug_assert!(
            links
                .iter()
                .enumerate()
                .all(|(index, link)| link.parent.is_none_or(|parent| parent < index)),
            "model links are in tree order"
        );
        let tool_links = model.tool_frame_map().to_vec();
        // A joint moves a tool frame only through the links that are on that
        // tool's ancestor chain; mirrors `tool_joint_links_data`.
        let mut tool_joint_links = Vec::with_capacity(tool_links.len() * model.dof());
        for &tool_link in &tool_links {
            let mut on_chain = vec![false; links.len()];
            for &link in model.link_chain(tool_link) {
                on_chain[link] = true;
            }
            for joint in 0..model.dof() {
                tool_joint_links.push(
                    model
                        .joint_links(joint)
                        .iter()
                        .copied()
                        .filter(|link| on_chain[*link])
                        .collect(),
                );
            }
        }
        Self {
            tool_frames: model.tool_frames().to_vec(),
            tool_links,
            tool_joint_links,
            links,
            model,
        }
    }

    /// The model this pass evaluates.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// Active joint names, in the order of the joint dimension.
    pub fn joint_names(&self) -> &[String] {
        self.model.joint_names()
    }

    /// Tool-frame names, in the order of the `T` dimension.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Number of active joints `D`.
    pub fn dof(&self) -> usize {
        self.model.dof()
    }

    /// Number of links `N` of the model tree.
    pub fn num_links(&self) -> usize {
        self.links.len()
    }

    /// Number of collision spheres `S`.
    pub fn num_spheres(&self) -> usize {
        self.model.spheres().len()
    }

    /// Compute link poses, tool-frame Jacobians, and collision spheres.
    ///
    /// `joint_state.position` may be `[D]`, `[B, D]`, or `[B, H, D]`; the
    /// missing dimensions are treated as `1`. Joint names, when present, must be
    /// the model joint names in the model order.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError`] for a joint dimension other than `D`, a rank above
    /// three, or a zero-length batch dimension, a [`TypeError::Value`] error for
    /// mismatched joint names or a non-finite position, and [`TypeError::Math`]
    /// when a scaled coordinate overflows.
    pub fn forward(&self, joint_state: &JointState) -> Result<KinematicsState, TypeError> {
        let (batch, horizon, position) = self.sample_grid(joint_state)?;
        let dof = self.dof();
        let links = self.links.len();
        let tools = self.tool_links.len();
        let spheres = self.model.spheres().len();
        let samples = batch * horizon;

        let mut link_position = Vec::with_capacity(samples * links * 3);
        let mut link_quaternion = Vec::with_capacity(samples * links * 4);
        let mut jacobian = vec![0.0f32; samples * tools * 6 * dof];
        let mut sphere_position = Vec::with_capacity(samples * spheres * 4);
        let mut transforms: Vec<Se3> = Vec::with_capacity(links);

        for sample in 0..samples {
            let configuration = &position[sample * dof..(sample + 1) * dof];
            link_transforms(&self.links, configuration, &mut transforms)?;
            for transform in &transforms {
                link_position.extend_from_slice(&transform.translation().to_array());
                link_quaternion.extend_from_slice(&transform.quaternion()?.to_array());
            }
            for (tool, &link) in self.tool_links.iter().enumerate() {
                let tool_position = transforms[link].translation();
                for joint in 0..dof {
                    let column = jacobian_column(
                        &self.links,
                        &transforms,
                        &self.tool_joint_links[tool * dof + joint],
                        tool_position,
                    );
                    for row in 0..6 {
                        jacobian[((sample * tools + tool) * 6 + row) * dof + joint] = column[row];
                    }
                }
            }
            for sphere in self.model.spheres() {
                let center = Vec3::from_array(sphere.center)?;
                let world = transforms[sphere.link].transform_point(center);
                sphere_position.extend_from_slice(&world.to_array());
                sphere_position.push(sphere.radius);
            }
        }

        let link_poses = Pose::new(
            Tensor::new(&[batch, horizon, links, 3], link_position)?,
            Tensor::new(&[batch, horizon, links, 4], link_quaternion)?,
        )?;
        let tool_poses = ToolPose::new(
            self.tool_frames.clone(),
            link_poses.position().gather(2, &self.tool_links)?,
            link_poses.quaternion().gather(2, &self.tool_links)?,
        )?;
        Ok(KinematicsState {
            link_poses,
            tool_poses,
            tool_jacobians: Tensor::new(&[batch, horizon, tools, 6, dof], jacobian)?,
            robot_spheres: Tensor::new(&[batch, horizon, spheres, 4], sphere_position)?,
        })
    }

    /// Validate the joint state and reduce it to `[batch, horizon, dof]`.
    fn sample_grid<'a>(
        &self,
        joint_state: &'a JointState,
    ) -> Result<(usize, usize, &'a [f32]), TypeError> {
        let position = joint_state.position();
        let shape = position.shape();
        if shape.is_empty() || shape.len() > 3 {
            return Err(ShapeError::Rank {
                what: "joint position",
                expected: 3,
                got: shape.to_vec(),
            }
            .into());
        }
        let joint_dimension = shape[shape.len() - 1];
        if joint_dimension != self.dof() {
            return Err(ShapeError::LastDimension {
                what: "joint position",
                expected: self.dof(),
                got: joint_dimension,
            }
            .into());
        }
        if shape.contains(&0) {
            return Err(ShapeError::EmptyDimension {
                what: "joint position",
                shape: shape.to_vec(),
            }
            .into());
        }
        if let Some(names) = joint_state.joint_names()
            && names != self.joint_names()
        {
            return Err(TypeError::value(
                "joint names",
                format!(
                    "forward kinematics needs the model joint order {:?}, got {names:?}",
                    self.joint_names()
                ),
            ));
        }
        if !position.is_finite() {
            return Err(TypeError::value(
                "joint position",
                "must contain only finite values",
            ));
        }
        let (batch, horizon) = match shape.len() {
            1 => (1, 1),
            2 => (shape[0], 1),
            _ => (shape[0], shape[1]),
        };
        Ok((batch, horizon, position.data()))
    }
}
