// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fused forward kinematics, tool-frame Jacobians, and collision spheres.

use curobo_core::{Se3, Vec3};
use curobo_model::{KinematicsModel, ModelError};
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

    /// Resize an allocated state for a new `[batch, horizon]` grid.
    pub fn resize(&mut self, batch: usize, horizon: usize) -> Result<(), TypeError> {
        let links = self.link_poses.position().shape()[2];
        let tools = self.tool_poses.position().shape()[2];
        let spheres = self.robot_spheres.shape()[2];
        let dof = self.tool_jacobians.shape()[4];
        self.link_poses
            .position_mut()
            .resize(&[batch, horizon, links, 3], 0.0)?;
        self.link_poses
            .quaternion_mut()
            .resize(&[batch, horizon, links, 4], 0.0)?;
        self.tool_poses
            .position_mut()
            .resize(&[batch, horizon, tools, 3], 0.0)?;
        self.tool_poses
            .quaternion_mut()
            .resize(&[batch, horizon, tools, 4], 0.0)?;
        self.tool_jacobians
            .resize(&[batch, horizon, tools, 6, dof], 0.0)?;
        self.robot_spheres
            .resize(&[batch, horizon, spheres, 4], 0.0)?;
        Ok(())
    }

    fn allocate(
        batch: usize,
        horizon: usize,
        links: usize,
        tools: usize,
        spheres: usize,
        dof: usize,
        tool_frames: &[String],
    ) -> Result<Self, TypeError> {
        let link_poses = Pose::new(
            Tensor::zeros(&[batch, horizon, links, 3])?,
            Tensor::zeros(&[batch, horizon, links, 4])?,
        )?;
        let tool_poses = ToolPose::new(
            tool_frames.to_vec(),
            Tensor::zeros(&[batch, horizon, tools, 3])?,
            Tensor::zeros(&[batch, horizon, tools, 4])?,
        )?;
        Ok(Self {
            link_poses,
            tool_poses,
            tool_jacobians: Tensor::zeros(&[batch, horizon, tools, 6, dof])?,
            robot_spheres: Tensor::zeros(&[batch, horizon, spheres, 4])?,
        })
    }
}

/// Reusable scratch storage for one fused forward-kinematics pass.
///
/// Construct this once from a [`Kinematics`] and pass it to
/// [`Kinematics::forward_into`] so steady-state requests do not allocate.
#[derive(Debug)]
pub struct KinematicsWorkspace {
    transforms: Vec<Se3>,
}

impl KinematicsWorkspace {
    /// Reserve link-transform storage for `kinematics`.
    pub fn new(kinematics: &Kinematics) -> Self {
        Self {
            transforms: Vec::with_capacity(kinematics.num_links()),
        }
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

    /// Copy already-locked joint values and their folded link transforms from a
    /// freshly built model with the same layout.
    ///
    /// The pass keeps its model storage, link ordering, tool frames, and
    /// precomputed Jacobian contributor tables; only the initial link
    /// transforms change, so a caller holding this pass across an update never
    /// sees moved buffer addresses or resized layouts. A model with a different
    /// link, active-joint, locked-joint, tool-frame, or sphere layout is
    /// rejected without changing this pass.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::TopologyChange`] when the fresh model layout
    /// differs from this model.
    pub fn update_locked_joints(&mut self, fresh: &KinematicsModel) -> Result<(), ModelError> {
        self.model.copy_locked_state_from(fresh)?;
        for (spec, link) in self.links.iter_mut().zip(self.model.links()) {
            *spec = LinkSpec::new(link);
        }
        Ok(())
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
        let mut state = self.allocate_state(batch, horizon)?;
        let mut workspace = KinematicsWorkspace::new(self);
        self.forward_grid(&mut state, &mut workspace, batch, horizon, position)?;
        Ok(state)
    }

    /// Allocate one output state for a fixed `[batch, horizon]` grid.
    ///
    /// Keep the state and a matching [`KinematicsWorkspace`] across requests.
    pub fn allocate_state(
        &self,
        batch: usize,
        horizon: usize,
    ) -> Result<KinematicsState, TypeError> {
        KinematicsState::allocate(
            batch,
            horizon,
            self.links.len(),
            self.tool_links.len(),
            self.model.spheres().len(),
            self.dof(),
            &self.tool_frames,
        )
    }

    /// Evaluate into preallocated output and scratch storage.
    ///
    /// The state's batch and horizon must match `joint_state`; no heap
    /// allocation happens on this path.
    pub fn forward_into(
        &self,
        state: &mut KinematicsState,
        workspace: &mut KinematicsWorkspace,
        joint_state: &JointState,
    ) -> Result<(), TypeError> {
        let (batch, horizon, position) = self.sample_grid(joint_state)?;
        if state.batch_size() != batch || state.horizon() != horizon {
            return Err(ShapeError::Mismatch {
                what: "kinematics state",
                expected: vec![batch, horizon],
                got: vec![state.batch_size(), state.horizon()],
            }
            .into());
        }
        self.forward_grid(state, workspace, batch, horizon, position)
    }

    fn forward_grid(
        &self,
        state: &mut KinematicsState,
        workspace: &mut KinematicsWorkspace,
        batch: usize,
        horizon: usize,
        position: &[f32],
    ) -> Result<(), TypeError> {
        let dof = self.dof();
        let links = self.links.len();
        let tools = self.tool_links.len();
        let spheres = self.model.spheres().len();
        let samples = batch * horizon;
        if workspace.transforms.capacity() < links {
            workspace
                .transforms
                .reserve_exact(links - workspace.transforms.capacity());
        }

        let KinematicsState {
            link_poses,
            tool_poses,
            tool_jacobians,
            robot_spheres,
        } = state;
        let (link_position, link_quaternion) = link_poses.data_mut();
        let (tool_position, tool_quaternion) = tool_poses.data_mut();
        let jacobian = tool_jacobians.data_mut();
        let sphere_position = robot_spheres.data_mut();

        for sample in 0..samples {
            let configuration = &position[sample * dof..(sample + 1) * dof];
            link_transforms(&self.links, configuration, &mut workspace.transforms)?;
            for (link, transform) in workspace.transforms.iter().enumerate() {
                let base = (sample * links + link) * 3;
                link_position[base..base + 3].copy_from_slice(&transform.translation().to_array());
                let base = (sample * links + link) * 4;
                link_quaternion[base..base + 4]
                    .copy_from_slice(&transform.quaternion()?.to_array());
            }
            for (tool, &link) in self.tool_links.iter().enumerate() {
                let transform = &workspace.transforms[link];
                let position_base = (sample * tools + tool) * 3;
                tool_position[position_base..position_base + 3]
                    .copy_from_slice(&transform.translation().to_array());
                let quaternion_base = (sample * tools + tool) * 4;
                tool_quaternion[quaternion_base..quaternion_base + 4]
                    .copy_from_slice(&transform.quaternion()?.to_array());
                let tool_translation = transform.translation();
                for joint in 0..dof {
                    let column = jacobian_column(
                        &self.links,
                        &workspace.transforms,
                        &self.tool_joint_links[tool * dof + joint],
                        tool_translation,
                    );
                    for row in 0..6 {
                        jacobian[((sample * tools + tool) * 6 + row) * dof + joint] = column[row];
                    }
                }
            }
            for (index, sphere) in self.model.spheres().iter().enumerate() {
                let center = Vec3::from_array(sphere.center)?;
                let world = workspace.transforms[sphere.link].transform_point(center);
                let base = (sample * spheres + index) * 4;
                sphere_position[base..base + 3].copy_from_slice(&world.to_array());
                sphere_position[base + 3] = sphere.radius;
            }
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use curobo_model::{KinematicsModel, ModelError, RobotCfg, UrdfModel};

    use super::*;

    fn robot_files() -> (PathBuf, PathBuf) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        (
            root.join("curobo/content/configs/robot/franka.yml"),
            root.join("curobo/content/assets/robot/franka_description/franka_panda.urdf"),
        )
    }

    fn model_from(cfg: &curobo_model::RobotCfg, urdf: &UrdfModel) -> KinematicsModel {
        KinematicsModel::from_config(&cfg.kinematics, urdf).expect("the Franka model builds")
    }

    fn configuration(model: &KinematicsModel) -> JointState {
        let shape = [1, 1, model.dof()];
        let position = Tensor::new(&shape, vec![0.0; model.dof()]).unwrap();
        JointState::from_position(position, Some(model.joint_names().to_vec())).unwrap()
    }

    #[test]
    fn update_locked_joints_copies_values_without_changing_layout() {
        let (robot_yaml, urdf_path) = robot_files();
        let mut cfg = RobotCfg::from_file(&robot_yaml).unwrap();
        cfg.kinematics
            .tool_frames
            .push("panda_leftfinger".to_owned());
        let urdf = UrdfModel::from_file(&urdf_path).unwrap();
        let model = model_from(&cfg, &urdf);
        let mut kinematics = Kinematics::new(model.clone());
        let before = kinematics.forward(&configuration(&model)).unwrap();

        cfg.kinematics.lock_joints = Some(vec![
            ("panda_finger_joint1".to_owned(), 0.02),
            ("panda_finger_joint2".to_owned(), 0.02),
        ]);
        let fresh = model_from(&cfg, &urdf);
        let shapes_before = (
            before.link_poses().position().shape().to_vec(),
            before.tool_poses().position().shape().to_vec(),
            before.tool_jacobians().shape().to_vec(),
            before.robot_spheres().shape().to_vec(),
        );
        let link_count = kinematics.num_links();
        let tool_frames = kinematics.tool_frames().to_vec();

        kinematics.update_locked_joints(&fresh).unwrap();
        let after = kinematics.forward(&configuration(&fresh)).unwrap();
        let fresh_direct = Kinematics::new(fresh)
            .forward(&configuration(&model))
            .unwrap();

        assert_eq!(kinematics.num_links(), link_count);
        assert_eq!(kinematics.tool_frames(), tool_frames.as_slice());
        assert_eq!(
            (
                after.link_poses().position().shape().to_vec(),
                after.tool_poses().position().shape().to_vec(),
                after.tool_jacobians().shape().to_vec(),
                after.robot_spheres().shape().to_vec(),
            ),
            shapes_before
        );
        let mut changed = false;
        for axis in 0..3 {
            let old = before
                .tool_poses()
                .position()
                .get(&[0, 0, 1, axis])
                .unwrap();
            let new = after.tool_poses().position().get(&[0, 0, 1, axis]).unwrap();
            changed |= old != new;
            assert_eq!(
                new,
                fresh_direct
                    .tool_poses()
                    .position()
                    .get(&[0, 0, 1, axis])
                    .unwrap()
            );
        }
        assert!(changed, "the locked finger value moves panda_leftfinger");
    }

    #[test]
    fn update_locked_joints_rejects_layout_changes() {
        let (robot_yaml, urdf_path) = robot_files();
        let mut cfg = RobotCfg::from_file(&robot_yaml).unwrap();
        let urdf = UrdfModel::from_file(&urdf_path).unwrap();
        let model = model_from(&cfg, &urdf);
        let mut kinematics = Kinematics::new(model);

        cfg.kinematics.lock_joints = Some(vec![("panda_finger_joint1".to_owned(), 0.02)]);
        let fresh = model_from(&cfg, &urdf);
        let error = kinematics.update_locked_joints(&fresh).unwrap_err();
        assert!(
            matches!(error, ModelError::TopologyChange { .. }),
            "unexpected error: {error}"
        );
        assert_eq!(kinematics.joint_names().len(), 7);
    }
}
