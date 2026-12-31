// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kinematics model construction from a parsed robot configuration and URDF.
//!
//! [`KinematicsModel`] mirrors `curobo._src.robot.loader.kinematics_loader.KinematicsLoader`
//! without building tensors or touching a device: it walks the URDF link-joint
//! tree from the configured base link, inserts extra links, folds locked joints
//! into fixed transforms, assigns collision spheres and the self-collision sphere
//! pair table, and records the mimic relations. The result is the immovable input
//! for forward kinematics, dynamics, and the kinematics reducer.
//!
//! Construction validates the tree first: a link without a parent, a cycle among
//! the configured links, or a tool frame that is not a link of the tree fails with
//! a typed [`ModelError`] instead of producing a partial model.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use curobo_core::{Mat3, Quat, Se3, Vec3};

use crate::error::ModelError;
use crate::robot::{CollisionSphere, ExtraLink, KinematicsCfg, RobotCfg};
use crate::urdf::{CuroboJointType, Joint, JointType, Link, UrdfModel};

/// One link of the built tree, in tree order with the base link at index `0`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkNode {
    /// Link name.
    pub name: String,
    /// Parent link index; `None` for the base link.
    pub parent: Option<usize>,
    /// Active joint index into [`KinematicsModel::joint_names`]; `None` for a
    /// fixed or locked link.
    pub joint: Option<usize>,
    /// Joint type in cuRobo spelling; [`CuroboJointType::Fixed`] for a fixed or
    /// locked link.
    pub joint_type: CuroboJointType,
    /// Joint offset `[multiplier, offset]`: the generalized coordinate is
    /// `multiplier * q[joint] + offset`.
    pub joint_offset: [f32; 2],
    /// Transform from the parent link frame to this link frame at zero joint
    /// value, or at the locked value for a locked joint.
    pub transform: Se3,
    /// Link mass in kilograms.
    pub mass: f32,
    /// Center of mass in the link frame.
    pub com: Vec3,
    /// Inertia about the center of mass, `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
}

/// Position, velocity, and effort limits of one active joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimit {
    /// Lower position limit.
    pub lower: f32,
    /// Upper position limit.
    pub upper: f32,
    /// Lower velocity limit (negative).
    pub velocity_lower: f32,
    /// Upper velocity limit (positive).
    pub velocity_upper: f32,
    /// Effort limit (positive magnitude).
    pub effort: f32,
}

/// A joint pinned at a fixed value.
#[derive(Clone, Debug, PartialEq)]
pub struct LockedJoint {
    /// Joint name.
    pub name: String,
    /// Value the joint is held at.
    pub value: f32,
}

/// A joint that follows an active joint.
#[derive(Clone, Debug, PartialEq)]
pub struct MimicJoint {
    /// Independent joint whose coordinate drives this joint.
    pub driving_joint: String,
    /// Mimic joint name.
    pub joint_name: String,
    /// `[multiplier, offset]` applied to the driving joint value.
    pub offset: [f32; 2],
}

/// One collision sphere in a link frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    /// Sphere center `[x, y, z]`.
    pub center: [f32; 3],
    /// Sphere radius after the collision-sphere buffer.
    pub radius: f32,
    /// Link that carries the sphere.
    pub link: usize,
    /// Self-collision padding applied to every pair that contains the sphere.
    pub self_collision_padding: f32,
}

/// The kinematics model: link tree, joint ordering, tool frames, and collision
/// geometry of one robot.
#[derive(Clone, Debug, PartialEq)]
pub struct KinematicsModel {
    base_link: String,
    links: Vec<LinkNode>,
    joint_names: Vec<String>,
    locked_joints: Vec<LockedJoint>,
    non_fixed_joint_names: Vec<String>,
    tool_frames: Vec<String>,
    tool_frame_map: Vec<usize>,
    mimic_joints: Vec<MimicJoint>,
    joint_limits: Vec<JointLimit>,
    joint_links: Vec<Vec<usize>>,
    link_chains: Vec<Vec<usize>>,
    link_index: BTreeMap<String, usize>,
    spheres: Vec<Sphere>,
    self_collision_pairs: Vec<[u32; 2]>,
}

impl KinematicsModel {
    /// Build the model from a parsed `robot_cfg.kinematics` section and the URDF
    /// it references.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] for a missing base link ancestor, a cycle among the
    /// configured links, an unknown tool frame or collision link, an unknown lock
    /// joint, or a cspace that does not list exactly the actuated tree joints plus
    /// the joints it locks.
    pub fn from_config(cfg: &KinematicsCfg, urdf: &UrdfModel) -> Result<Self, ModelError> {
        Builder::new(cfg, urdf)?.build()
    }

    /// Read a robot YAML and the URDF at `assets_root/<urdf_path>`, then build
    /// the model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when the config names no URDF, and
    /// any error of [`KinematicsModel::from_config`] or of the parsers.
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let cfg = RobotCfg::from_file(robot_yaml)?;
        let urdf_path = cfg
            .kinematics
            .urdf_path
            .as_ref()
            .ok_or(ModelError::MissingUrdfPath)?;
        let urdf = UrdfModel::from_file(assets_root.as_ref().join(urdf_path))?;
        Self::from_config(&cfg.kinematics, &urdf)
    }

    /// Root link the tree was built from.
    pub fn base_link(&self) -> &str {
        &self.base_link
    }

    /// Links in tree order, base link first.
    pub fn links(&self) -> &[LinkNode] {
        &self.links
    }

    /// Link by name.
    pub fn link(&self, name: &str) -> Option<&LinkNode> {
        self.link_index.get(name).map(|index| &self.links[*index])
    }

    /// Tree index of a link.
    pub fn link_index(&self, name: &str) -> Option<usize> {
        self.link_index.get(name).copied()
    }

    /// Active joint names, in the order of every per-joint model tensor.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Number of active joints.
    pub fn dof(&self) -> usize {
        self.joint_names.len()
    }

    /// Index of an active joint.
    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joint_names.iter().position(|joint| joint == name)
    }

    /// Joints held at a fixed value, in lock order.
    pub fn locked_joints(&self) -> &[LockedJoint] {
        &self.locked_joints
    }

    /// Active joints followed by locked joints; this is the reconstructed state
    /// order `KinematicsParams.non_fixed_joint_names` uses.
    pub fn non_fixed_joint_names(&self) -> &[String] {
        &self.non_fixed_joint_names
    }

    /// Tool frames in configuration order.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Link index of each tool frame, in configuration order.
    pub fn tool_frame_map(&self) -> &[usize] {
        &self.tool_frame_map
    }

    /// Mimic relations in tree order.
    pub fn mimic_joints(&self) -> &[MimicJoint] {
        &self.mimic_joints
    }

    /// Limits per active joint, in [`KinematicsModel::joint_names`] order.
    pub fn joint_limits(&self) -> &[JointLimit] {
        &self.joint_limits
    }

    /// Link indices that a joint moves, in joint order.
    pub fn joint_links(&self, joint: usize) -> &[usize] {
        &self.joint_links[joint]
    }

    /// Parent-chain link indices of every link, in tree order.
    pub fn link_chains(&self) -> &[Vec<usize>] {
        &self.link_chains
    }

    /// Parent-chain link indices of one link, base link first.
    pub fn link_chain(&self, link: usize) -> &[usize] {
        &self.link_chains[link]
    }

    /// Collision spheres, grouped by collision link in configuration order.
    pub fn spheres(&self) -> &[Sphere] {
        &self.spheres
    }

    /// Self-collision sphere index pairs, in ascending `[low, high]` order.
    pub fn self_collision_pairs(&self) -> &[[u32; 2]] {
        &self.self_collision_pairs
    }

    /// Copy locked-joint values and the folded link transforms they affect from
    /// a freshly built model with the same layout.
    ///
    /// Only numeric values already stored by this model are overwritten, so
    /// existing buffers keep their addresses and no topology is rebuilt. A
    /// model that differs in link/joint/tool/sphere layout is rejected with
    /// [`ModelError::TopologyChange`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::TopologyChange`] when layout differs.
    pub fn copy_locked_state_from(&mut self, fresh: &KinematicsModel) -> Result<(), ModelError> {
        if let Some(detail) = locked_layout_change(self, fresh) {
            return Err(ModelError::TopologyChange {
                surface: "the locked-joint model layout",
                detail,
            });
        }
        for (live, next) in self.links.iter_mut().zip(&fresh.links) {
            live.transform = next.transform;
        }
        for (live, next) in self.locked_joints.iter_mut().zip(&fresh.locked_joints) {
            live.value = next.value;
        }
        Ok(())
    }

    /// Links of the built tree, for in-place value copies by the authoring layer.
    ///
    /// Layout-changing edits stay behind [`crate::LiveModel`]; this view only
    /// lets a compatible model write numeric fields into the existing buffers.
    pub(crate) fn links_mut(&mut self) -> &mut [LinkNode] {
        &mut self.links
    }

    /// Locked joints, for in-place value copies by the authoring layer.
    pub(crate) fn locked_joints_mut(&mut self) -> &mut [LockedJoint] {
        &mut self.locked_joints
    }
}

/// First layout difference between `live` and `fresh`, if any.
fn locked_layout_change(live: &KinematicsModel, fresh: &KinematicsModel) -> Option<String> {
    if live.base_link != fresh.base_link {
        return Some("base link changed".to_owned());
    }
    if live.links.len() != fresh.links.len() {
        return Some(format!(
            "link count {} became {}",
            live.links.len(),
            fresh.links.len()
        ));
    }
    for (index, (live_link, fresh_link)) in live.links.iter().zip(&fresh.links).enumerate() {
        if live_link.name != fresh_link.name {
            return Some(format!("link {index} name changed"));
        }
        if live_link.parent != fresh_link.parent || live_link.joint != fresh_link.joint {
            return Some(format!("link {} tree position changed", live_link.name));
        }
        if live_link.joint_type != fresh_link.joint_type
            || live_link.joint_offset != fresh_link.joint_offset
        {
            return Some(format!("link {} joint mapping changed", live_link.name));
        }
    }
    if live.joint_names != fresh.joint_names {
        return Some("active joint names changed".to_owned());
    }
    let locked_names = |model: &KinematicsModel| -> Vec<String> {
        model
            .locked_joints
            .iter()
            .map(|joint| joint.name.clone())
            .collect()
    };
    if locked_names(live) != locked_names(fresh) {
        return Some("locked joint names changed".to_owned());
    }
    if live.non_fixed_joint_names != fresh.non_fixed_joint_names {
        return Some("non-fixed joint names changed".to_owned());
    }
    if live.tool_frames != fresh.tool_frames || live.tool_frame_map != fresh.tool_frame_map {
        return Some("tool frame map changed".to_owned());
    }
    if live.spheres.len() != fresh.spheres.len() {
        return Some("collision sphere count changed".to_owned());
    }
    for (index, (live_sphere, fresh_sphere)) in live.spheres.iter().zip(&fresh.spheres).enumerate()
    {
        if live_sphere.link != fresh_sphere.link {
            return Some(format!("collision sphere {index} link changed"));
        }
    }
    if live.self_collision_pairs != fresh.self_collision_pairs {
        return Some("self-collision pair layout changed".to_owned());
    }
    None
}

/// Link parameters as the loader builds them, before the tree is indexed.
#[derive(Clone, Debug)]
struct Body {
    name: String,
    parent: Option<String>,
    joint_name: String,
    joint_type: CuroboJointType,
    joint_offset: [f32; 2],
    transform: Se3,
    position_limits: Option<[f32; 2]>,
    velocity_limits: [f32; 2],
    effort_limit: f32,
    mimic_joint_name: Option<String>,
    mass: f32,
    com: Vec3,
    inertia: [f32; 6],
}

impl Body {
    fn from_link(
        name: &str,
        parent: Option<String>,
        transform: Se3,
        link: &Link,
    ) -> Result<Self, ModelError> {
        let com =
            Vec3::from_array(link.inertial.com).map_err(|error| ModelError::InvalidTransform {
                link: name.to_owned(),
                message: error.to_string(),
            })?;
        Ok(Self {
            name: name.to_owned(),
            parent,
            joint_name: "base_joint".to_owned(),
            joint_type: CuroboJointType::Fixed,
            joint_offset: [1.0, 0.0],
            transform,
            position_limits: None,
            velocity_limits: [-2.0, 2.0],
            effort_limit: 10_000.0,
            mimic_joint_name: None,
            mass: link.inertial.mass,
            com,
            inertia: link.inertial.inertia,
        })
    }
}

/// Parameters of one extra link, as `LinkParams.create` reads them.
#[derive(Clone, Debug)]
struct ExtraParams {
    link_name: String,
    parent_link_name: String,
    child_link_name: Option<String>,
    joint_name: String,
    joint_type: CuroboJointType,
    transform: Se3,
    mimic_joint_name: Option<String>,
    position_limits: Option<[f32; 2]>,
    velocity_limits: [f32; 2],
}

/// Where a link hangs in the configured parent map.
#[derive(Clone, Debug)]
struct ParentEntry {
    parent: String,
    joint: Option<String>,
}

struct Builder<'a> {
    cfg: &'a KinematicsCfg,
    urdf: &'a UrdfModel,
    base_link: String,
    tool_frames: Vec<String>,
    extra: BTreeMap<String, ExtraParams>,
    parents: BTreeMap<String, ParentEntry>,
    parent_order: Vec<String>,
    bodies: Vec<Body>,
    chain_names: Vec<String>,
    joint_names: Vec<String>,
    controlled: Vec<usize>,
    name_to_index: BTreeMap<String, usize>,
    joint_of: Vec<Option<usize>>,
    tool_frame_map: Vec<usize>,
    link_chains: Vec<Vec<usize>>,
    joint_links: Vec<Vec<usize>>,
}

/// A mass part folded into a tree link: mass, center of mass, and inertia tensor
/// expressed in the tree link frame.
type MassPart = (f32, Vec3, [[f32; 3]; 3]);

impl<'a> Builder<'a> {
    fn new(cfg: &'a KinematicsCfg, urdf: &'a UrdfModel) -> Result<Self, ModelError> {
        if cfg.tool_frames.is_empty() {
            return Err(ModelError::EmptyToolFrames);
        }
        let mut extra = BTreeMap::new();
        for (_, link) in &cfg.extra_links {
            let params = ExtraParams::from_extra_link(link)?;
            if extra
                .insert(params.link_name.clone(), params.clone())
                .is_some()
            {
                return Err(ModelError::DuplicateExtraLink {
                    link: params.link_name,
                });
            }
        }
        let mut parents = BTreeMap::new();
        let mut parent_order = Vec::new();
        for joint in &urdf.joints {
            parents.insert(
                joint.child.clone(),
                ParentEntry {
                    parent: joint.parent.clone(),
                    joint: Some(joint.name.clone()),
                },
            );
            parent_order.push(joint.child.clone());
        }
        for (name, params) in &extra {
            parents.insert(
                name.clone(),
                ParentEntry {
                    parent: params.parent_link_name.clone(),
                    joint: None,
                },
            );
            parent_order.push(name.clone());
        }
        for (name, params) in &extra {
            if let Some(child) = &params.child_link_name {
                match parents.get_mut(child) {
                    Some(entry) => entry.parent = name.clone(),
                    None => {
                        return Err(ModelError::MissingParent {
                            link: child.clone(),
                        });
                    }
                }
            }
        }
        let mut builder = Self {
            cfg,
            urdf,
            base_link: cfg.base_link.clone(),
            tool_frames: Vec::new(),
            extra,
            parents,
            parent_order,
            bodies: Vec::new(),
            chain_names: Vec::new(),
            joint_names: Vec::new(),
            controlled: Vec::new(),
            name_to_index: BTreeMap::new(),
            joint_of: Vec::new(),
            tool_frame_map: Vec::new(),
            link_chains: Vec::new(),
            joint_links: Vec::new(),
        };
        builder.tool_frames = builder.resolve_tool_frames();
        builder.validate_tree()?;
        Ok(builder)
    }

    fn resolve_tool_frames(&self) -> Vec<String> {
        let mut frames = self.cfg.tool_frames.clone();
        if self.cfg.load_tool_frames_with_mesh == Some(true) {
            for name in &self.cfg.mesh_link_names {
                if !frames.contains(name) {
                    frames.push(name.clone());
                }
            }
        }
        frames
    }

    fn validate_tree(&self) -> Result<(), ModelError> {
        for frame in &self.tool_frames {
            if !self.is_known_link(frame) {
                return Err(ModelError::UnknownToolFrame {
                    frame: frame.clone(),
                });
            }
        }
        let mut referenced: Vec<&str> = self.tool_frames.iter().map(String::as_str).collect();
        for link in &self.cfg.collision_link_names {
            referenced.push(link);
        }
        for (name, params) in &self.extra {
            referenced.push(name);
            referenced.push(&params.parent_link_name);
        }
        for link in referenced {
            self.chain_to_base(link)?;
        }
        Ok(())
    }

    fn is_known_link(&self, name: &str) -> bool {
        self.extra.contains_key(name) || self.urdf.link(name).is_some()
    }

    fn chain_to_base(&self, link: &str) -> Result<Vec<String>, ModelError> {
        let mut chain = vec![link.to_owned()];
        let mut current = link.to_owned();
        let mut seen: HashSet<String> = HashSet::from([current.clone()]);
        while current != self.base_link {
            let Some(entry) = self.parents.get(&current) else {
                return Err(ModelError::MissingParent { link: current });
            };
            if !seen.insert(entry.parent.clone()) {
                return Err(ModelError::CyclicTree { link: current });
            }
            current = entry.parent.clone();
            chain.push(current.clone());
        }
        chain.reverse();
        Ok(chain)
    }

    fn body(&self, name: &str, base: bool) -> Result<Body, ModelError> {
        if let Some(params) = self.extra.get(name) {
            return Ok(Body {
                name: params.link_name.clone(),
                parent: Some(params.parent_link_name.clone()),
                joint_name: params.joint_name.clone(),
                joint_type: params.joint_type,
                joint_offset: [1.0, 0.0],
                transform: params.transform,
                position_limits: params.position_limits,
                velocity_limits: params.velocity_limits,
                effort_limit: 10_000.0,
                mimic_joint_name: params.mimic_joint_name.clone(),
                mass: 0.01,
                com: Vec3::ZERO,
                inertia: [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0],
            });
        }
        let link = self
            .urdf
            .link(name)
            .ok_or_else(|| ModelError::MissingParent {
                link: name.to_owned(),
            })?;
        if base {
            return Body::from_link(name, None, Se3::IDENTITY, link);
        }
        let entry = self
            .parents
            .get(name)
            .ok_or_else(|| ModelError::MissingParent {
                link: name.to_owned(),
            })?;
        let joint_name = entry
            .joint
            .as_ref()
            .ok_or_else(|| ModelError::MissingParent {
                link: name.to_owned(),
            })?;
        let joint = self.joint(joint_name)?;
        let transform = joint_transform(joint)?;
        let mut body = Body::from_link(name, Some(entry.parent.clone()), transform, link)?;
        body.joint_name = joint.name.clone();
        if joint.joint_type == JointType::Fixed {
            return Ok(body);
        }
        let mut offset = [1.0, 0.0];
        let mut position = joint_position_limits(joint)?;
        if let Some(mimic) = &joint.mimic {
            offset = [mimic.multiplier, mimic.offset];
            let driving = self.joint(&mimic.joint)?;
            position = joint_position_limits(driving)?;
            body.joint_name = driving.name.clone();
            body.mimic_joint_name = Some(joint.name.clone());
        }
        if is_negative_axis(joint.curobo_type) {
            offset = [-offset[0], -offset[1]];
        }
        let limits = joint
            .limits
            .as_ref()
            .ok_or_else(|| ModelError::MissingJointLimit {
                joint: joint.name.clone(),
            })?;
        body.joint_type = positive_axis(joint.curobo_type);
        body.joint_offset = offset;
        body.position_limits = Some(position);
        body.velocity_limits = [-limits.velocity, limits.velocity];
        body.effort_limit = limits.effort;
        Ok(body)
    }

    fn joint(&self, name: &str) -> Result<&'a Joint, ModelError> {
        self.urdf
            .joint(name)
            .ok_or_else(|| ModelError::UndefinedJoint {
                joint: name.to_owned(),
            })
    }

    fn build(mut self) -> Result<KinematicsModel, ModelError> {
        self.build_chain()?;
        let mimic = self.capture_mimics();
        let mut locked = Vec::new();
        self.lock_tree_joints(&mut locked)?;
        self.lock_cspace_joints(&mut locked)?;
        self.index_tree()?;
        let spheres = self.collision_spheres()?;
        let pairs = self.self_collision_pairs(&spheres);
        self.assemble(mimic, locked, spheres, pairs)
    }

    fn build_chain(&mut self) -> Result<(), ModelError> {
        let mut other_links: Vec<String> = self.tool_frames.clone();
        for link in &self.cfg.collision_link_names {
            if !other_links.contains(link) {
                other_links.push(link.clone());
            }
        }
        for params in self.extra.values() {
            let parent = &params.parent_link_name;
            if !other_links.contains(parent) {
                other_links.push(parent.clone());
            }
        }
        let chain = self.chain_to_base(&self.tool_frames[0])?;
        self.add_base(&chain[0])?;
        self.chain_names.push(chain[0].clone());
        for link in &chain[1..] {
            self.add_link(link)?;
            self.chain_names.push(link.clone());
        }
        for link in other_links {
            if self.name_to_index.contains_key(&link) || self.extra.contains_key(&link) {
                continue;
            }
            for name in self.chain_to_base(&link)? {
                if self.chain_names.contains(&name) {
                    continue;
                }
                self.add_link(&name)?;
                self.chain_names.push(name);
            }
        }
        let extras: Vec<String> = self.extra.keys().cloned().collect();
        for name in extras {
            if self.chain_names.contains(&name) {
                continue;
            }
            self.add_link(&name)?;
            self.chain_names.push(name);
        }
        let positions: BTreeMap<String, f32> = self
            .cfg
            .lock_joint_values()
            .iter()
            .map(|(joint, value)| (joint.clone(), *value))
            .collect();
        self.retain_mimic_branches(&positions)?;
        self.lump_outside_links(&positions)
    }

    fn add_base(&mut self, link: &str) -> Result<(), ModelError> {
        let body = self.body(link, true)?;
        self.name_to_index
            .insert(link.to_owned(), self.bodies.len());
        self.bodies.push(body);
        Ok(())
    }

    fn add_link(&mut self, link: &str) -> Result<(), ModelError> {
        let body = self.body(link, false)?;
        let index = self.bodies.len();
        if body.joint_type != CuroboJointType::Fixed {
            self.controlled.push(index);
            if !self.joint_names.contains(&body.joint_name) {
                self.joint_names.push(body.joint_name.clone());
            }
        }
        self.name_to_index.insert(body.name.clone(), index);
        self.bodies.push(body);
        Ok(())
    }

    /// Keep a mimic branch that hangs off a modeled joint in the tree, so its
    /// mass and transform reach the model. Mirrors
    /// `KinematicsLoader._retain_inertial_mimic_branches`.
    fn retain_mimic_branches(
        &mut self,
        positions: &BTreeMap<String, f32>,
    ) -> Result<(), ModelError> {
        let candidates = self.parent_order.clone();
        for link in candidates {
            if self.name_to_index.contains_key(&link) || !self.has_link_mass(&link) {
                continue;
            }
            let mut path: Vec<Body> = Vec::new();
            let mut name = link.clone();
            while !self.name_to_index.contains_key(&name) && self.parents.contains_key(&name) {
                let body = self.body(&name, false)?;
                name = body
                    .parent
                    .clone()
                    .ok_or_else(|| ModelError::MissingParent { link: name.clone() })?;
                path.push(body);
            }
            if !self.name_to_index.contains_key(&name) {
                continue;
            }
            let Some(first_moving) = path.iter().position(|body| {
                body.joint_type != CuroboJointType::Fixed
                    && self.joint_names.contains(&body.joint_name)
            }) else {
                continue;
            };
            for body in path[first_moving..].iter().rev() {
                let mut body = body.clone();
                if body.joint_type != CuroboJointType::Fixed
                    && !self.joint_names.contains(&body.joint_name)
                {
                    let (_, transform) =
                        self.parent_transform(&body.name, positions)?
                            .ok_or_else(|| ModelError::MissingParent {
                                link: body.name.clone(),
                            })?;
                    body.joint_type = CuroboJointType::Fixed;
                    body.transform = transform;
                }
                let index = self.bodies.len();
                if body.joint_type != CuroboJointType::Fixed {
                    self.controlled.push(index);
                    if !self.joint_names.contains(&body.joint_name) {
                        self.joint_names.push(body.joint_name.clone());
                    }
                }
                self.name_to_index.insert(body.name.clone(), index);
                self.chain_names.push(body.name.clone());
                self.bodies.push(body);
            }
        }
        Ok(())
    }

    fn has_link_mass(&self, link: &str) -> bool {
        self.urdf
            .link(link)
            .map(|link| link.has_mass)
            .unwrap_or(false)
    }

    /// Fold the mass of links left outside the tree into the tree link they hang
    /// from, so total mass, center of mass, and inertia stay with the model.
    /// Mirrors `KinematicsLoader._lump_links_outside_tree`.
    fn lump_outside_links(&mut self, positions: &BTreeMap<String, f32>) -> Result<(), ModelError> {
        let mut lumped: BTreeMap<usize, Vec<MassPart>> = BTreeMap::new();
        for link in self.parent_order.clone() {
            if self.name_to_index.contains_key(&link) || !self.has_link_mass(&link) {
                continue;
            }
            let mut transform = Se3::IDENTITY;
            let mut name = link.clone();
            while !self.name_to_index.contains_key(&name) {
                let Some((parent, relative)) = self.parent_transform(&name, positions)? else {
                    break;
                };
                name = parent;
                transform = relative.compose(transform);
            }
            let Some(&target) = self.name_to_index.get(&name) else {
                continue;
            };
            let data = self
                .urdf
                .link(&link)
                .ok_or_else(|| ModelError::MissingParent { link: link.clone() })?;
            let com = Vec3::from_array(data.inertial.com).map_err(|error| {
                ModelError::InvalidTransform {
                    link: link.clone(),
                    message: error.to_string(),
                }
            })?;
            let rotation = transform.rotation().to_rows();
            lumped.entry(target).or_default().push((
                data.inertial.mass,
                transform.transform_point(com),
                rotate_inertia(rotation, inertia_matrix(data.inertial.inertia)),
            ));
        }
        for (index, parts) in lumped {
            let body = &mut self.bodies[index];
            let mut all = vec![(body.mass, body.com, inertia_matrix(body.inertia))];
            all.extend(parts);
            let mass: f32 = all.iter().map(|(mass, _, _)| *mass).sum();
            if mass <= 0.0 {
                continue;
            }
            let com = all
                .iter()
                .fold(Vec3::ZERO, |total, (mass, com, _)| total + (*com * *mass))
                * (1.0 / mass);
            let mut inertia = [[0.0f32; 3]; 3];
            for (part_mass, part_com, matrix) in &all {
                let [dx, dy, dz] = (*part_com - com).to_array();
                let distance = dx * dx + dy * dy + dz * dz;
                let rows = [[dx, dy, dz]; 3];
                let columns = [[dx, dx, dx], [dy, dy, dy], [dz, dz, dz]];
                for (row, values) in inertia.iter_mut().enumerate() {
                    for (column, value) in values.iter_mut().enumerate() {
                        let identity = if row == column { 1.0 } else { 0.0 };
                        *value += matrix[row][column]
                            + *part_mass
                                * (distance * identity - rows[row][column] * columns[row][column]);
                    }
                }
            }
            body.mass = mass;
            body.com = com;
            body.inertia = [
                inertia[0][0],
                inertia[1][1],
                inertia[2][2],
                inertia[0][1],
                inertia[0][2],
                inertia[1][2],
            ];
        }
        Ok(())
    }

    fn capture_mimics(&self) -> Vec<MimicJoint> {
        self.bodies
            .iter()
            .enumerate()
            .filter(|(index, _)| self.controlled.contains(index))
            .filter_map(|(_, body)| {
                body.mimic_joint_name.as_ref().map(|mimic| MimicJoint {
                    driving_joint: body.joint_name.clone(),
                    joint_name: mimic.clone(),
                    offset: body.joint_offset,
                })
            })
            .collect()
    }

    fn lock_tree_joints(&mut self, locked: &mut Vec<LockedJoint>) -> Result<(), ModelError> {
        for (name, _) in self.cfg.lock_joint_values() {
            if let Some(body) = self
                .bodies
                .iter()
                .find(|body| body.mimic_joint_name.as_deref() == Some(name.as_str()))
            {
                return Err(ModelError::LockedMimicJoint {
                    joint: name.clone(),
                    driving: body.joint_name.clone(),
                });
            }
        }
        let mut plan: Vec<(String, f32, Vec<usize>)> = Vec::new();
        for (name, value) in self.cfg.lock_joint_values() {
            let mut bodies: Vec<usize> = self
                .controlled
                .iter()
                .copied()
                .filter(|index| &self.bodies[*index].joint_name == name)
                .collect();
            if bodies.is_empty() {
                continue;
            }
            bodies.sort_by_key(|index| self.bodies[*index].mimic_joint_name.is_some());
            plan.push((name.clone(), *value, bodies));
        }
        if plan.is_empty() {
            return Ok(());
        }
        let positions: BTreeMap<String, f32> = self
            .cfg
            .lock_joint_values()
            .iter()
            .map(|(joint, value)| (joint.clone(), *value))
            .collect();
        let mut posed: Vec<String> = Vec::new();
        for (_, _, bodies) in &plan {
            for index in bodies {
                if let Some(parent) = &self.bodies[*index].parent
                    && !posed.contains(parent)
                {
                    posed.push(parent.clone());
                }
                let name = &self.bodies[*index].name;
                if !posed.contains(name) {
                    posed.push(name.clone());
                }
            }
        }
        let poses: BTreeMap<String, Se3> = posed
            .iter()
            .map(|link| Ok((link.clone(), self.link_pose(link, &positions)?)))
            .collect::<Result<_, ModelError>>()?;
        for (name, value, bodies) in plan {
            for index in bodies {
                let body = &self.bodies[index];
                let parent = body
                    .parent
                    .clone()
                    .ok_or_else(|| ModelError::MissingParent {
                        link: body.name.clone(),
                    })?;
                let transform =
                    poses
                        .get(&parent)
                        .ok_or_else(|| ModelError::MissingParent {
                            link: parent.clone(),
                        })?
                        .inverse()
                        .compose(*poses.get(&body.name).ok_or_else(|| {
                            ModelError::MissingParent {
                                link: body.name.clone(),
                            }
                        })?);
                let body = &mut self.bodies[index];
                body.transform = transform;
                body.joint_type = CuroboJointType::Fixed;
                self.controlled.retain(|value| *value != index);
            }
            locked.push(LockedJoint {
                name: name.clone(),
                value,
            });
            self.joint_names.retain(|joint| *joint != name);
        }
        Ok(())
    }

    fn lock_cspace_joints(&mut self, locked: &mut Vec<LockedJoint>) -> Result<(), ModelError> {
        let configured = self.cfg.lock_joint_values();
        if let Some(cspace) = &self.cfg.cspace {
            for (index, name) in cspace.joint_names.iter().enumerate() {
                if cspace.joint_names[..index].contains(name) {
                    return Err(ModelError::DuplicateCspaceJoint {
                        joint: name.clone(),
                    });
                }
            }
            for name in &self.joint_names {
                if !cspace.joint_names.contains(name) {
                    return Err(ModelError::MissingCspaceJoint {
                        joint: name.clone(),
                    });
                }
            }
            for name in &cspace.joint_names {
                if self.joint_names.contains(name) || locked.iter().any(|joint| &joint.name == name)
                {
                    continue;
                }
                match configured.iter().find(|(joint, _)| joint == name) {
                    Some((_, value)) => locked.push(LockedJoint {
                        name: name.clone(),
                        value: *value,
                    }),
                    None => {
                        return Err(ModelError::UnconfiguredCspaceJoint {
                            joint: name.clone(),
                        });
                    }
                }
            }
        }
        for (name, _) in configured {
            if !locked.iter().any(|joint| &joint.name == name) {
                return Err(ModelError::UnknownLockJoint {
                    joint: name.clone(),
                });
            }
        }
        Ok(())
    }

    fn link_pose(&self, link: &str, positions: &BTreeMap<String, f32>) -> Result<Se3, ModelError> {
        let mut pose = Se3::IDENTITY;
        let mut current = link.to_owned();
        while current != self.base_link {
            let Some((parent, relative)) = self.parent_transform(&current, positions)? else {
                break;
            };
            pose = relative.compose(pose);
            current = parent;
        }
        Ok(pose)
    }

    fn parent_transform(
        &self,
        link: &str,
        positions: &BTreeMap<String, f32>,
    ) -> Result<Option<(String, Se3)>, ModelError> {
        let Some(entry) = self.parents.get(link) else {
            return Ok(None);
        };
        let Some(joint_name) = &entry.joint else {
            let transform = self
                .extra
                .get(link)
                .map(|params| params.transform)
                .unwrap_or(Se3::IDENTITY);
            return Ok(Some((entry.parent.clone(), transform)));
        };
        let joint = self.joint(joint_name)?;
        let origin = joint_transform(joint)?;
        let mut value = positions.get(&joint.name).copied().unwrap_or(0.0);
        if let Some(mimic) = &joint.mimic {
            value = mimic.multiplier * positions.get(&mimic.joint).copied().unwrap_or(0.0)
                + mimic.offset;
        }
        if is_negative_axis(joint.curobo_type) {
            value = -value;
        }
        let motion = if value == 0.0 {
            Se3::IDENTITY
        } else {
            joint_motion(joint, value)?
        };
        Ok(Some((entry.parent.clone(), origin.compose(motion))))
    }

    fn index_tree(&mut self) -> Result<(), ModelError> {
        let mut joint_of = vec![None; self.bodies.len()];
        for &index in &self.controlled {
            let body = &self.bodies[index];
            if body.joint_type == CuroboJointType::Fixed {
                continue;
            }
            let joint = self
                .joint_names
                .iter()
                .position(|name| name == &body.joint_name)
                .ok_or_else(|| ModelError::MissingActiveJoint {
                    joint: body.joint_name.clone(),
                })?;
            joint_of[index] = Some(joint);
        }
        self.joint_links = vec![Vec::new(); self.joint_names.len()];
        for (index, joint) in joint_of.iter().enumerate() {
            if let Some(joint) = joint {
                self.joint_links[*joint].push(index);
            }
        }
        self.joint_of = joint_of;
        self.tool_frame_map =
            self.tool_frames
                .iter()
                .map(|frame| {
                    self.name_to_index.get(frame).copied().ok_or_else(|| {
                        ModelError::UnknownToolFrame {
                            frame: frame.clone(),
                        }
                    })
                })
                .collect::<Result<_, ModelError>>()?;
        self.link_chains = self
            .bodies
            .iter()
            .map(|body| {
                self.chain_to_base(&body.name)?
                    .iter()
                    .map(|link| {
                        self.name_to_index
                            .get(link)
                            .copied()
                            .ok_or_else(|| ModelError::MissingParent { link: link.clone() })
                    })
                    .collect::<Result<Vec<usize>, ModelError>>()
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(())
    }

    fn collision_spheres(&self) -> Result<Vec<Sphere>, ModelError> {
        let Some(collision_spheres) = &self.cfg.collision_spheres else {
            return Ok(Vec::new());
        };
        if self.cfg.collision_link_names.is_empty() {
            return Ok(Vec::new());
        }
        let mut spheres: BTreeMap<String, Vec<CollisionSphere>> =
            collision_spheres.iter().cloned().collect();
        if let Some(extras) = &self.cfg.extra_collision_spheres {
            for (link, count) in extras {
                spheres.insert(
                    link.clone(),
                    vec![
                        CollisionSphere {
                            center: [0.0, 0.0, 0.0],
                            radius: -100.0,
                        };
                        *count
                    ],
                );
            }
        }
        let mut buffer: BTreeMap<String, f32> = self
            .cfg
            .self_collision_buffer
            .iter()
            .flatten()
            .map(|(link, value)| (link.clone(), *value))
            .collect();
        let mut out = Vec::new();
        for link in &self.cfg.collision_link_names {
            let offset = self.cfg.sphere_buffer_for(link);
            let padding = buffer.entry(link.clone()).or_insert(0.0);
            *padding -= offset;
            let padding = *padding;
            let link_index = *self
                .name_to_index
                .get(link)
                .ok_or_else(|| ModelError::MissingParent { link: link.clone() })?;
            let link_spheres = spheres
                .get(link)
                .ok_or_else(|| ModelError::MissingCollisionSpheres { link: link.clone() })?;
            for sphere in link_spheres {
                out.push(Sphere {
                    center: sphere.center,
                    radius: sphere.radius + offset,
                    link: link_index,
                    self_collision_padding: padding,
                });
            }
        }
        Ok(out)
    }

    fn self_collision_pairs(&self, spheres: &[Sphere]) -> Vec<[u32; 2]> {
        let ignores = self.cfg.self_collision_ignore.clone().unwrap_or_default();
        let ignored = |link: usize, other: &str| {
            let name = &self.bodies[link].name;
            ignores
                .iter()
                .any(|(entry, values)| entry == name && values.iter().any(|value| value == other))
        };
        let mut pairs = Vec::new();
        for (low, first) in spheres.iter().enumerate() {
            for (high, second) in spheres.iter().enumerate().skip(low + 1) {
                if first.link == second.link {
                    continue;
                }
                let forward = ignored(first.link, &self.bodies[second.link].name);
                let backward = ignored(second.link, &self.bodies[first.link].name);
                if forward || backward {
                    continue;
                }
                pairs.push([low as u32, high as u32]);
            }
        }
        pairs
    }

    fn assemble(
        self,
        mimic: Vec<MimicJoint>,
        locked: Vec<LockedJoint>,
        spheres: Vec<Sphere>,
        self_collision_pairs: Vec<[u32; 2]>,
    ) -> Result<KinematicsModel, ModelError> {
        let mut links = Vec::with_capacity(self.bodies.len());
        let mut link_index = BTreeMap::new();
        for (index, body) in self.bodies.iter().enumerate() {
            link_index.insert(body.name.clone(), index);
            links.push(LinkNode {
                name: body.name.clone(),
                parent: body
                    .parent
                    .as_ref()
                    .and_then(|parent| self.name_to_index.get(parent).copied()),
                joint: self.joint_of[index],
                joint_type: body.joint_type,
                joint_offset: body.joint_offset,
                transform: body.transform,
                mass: body.mass,
                com: body.com,
                inertia: body.inertia,
            });
        }
        let mut joint_limits = vec![None; self.joint_names.len()];
        for (index, joint) in self.joint_of.iter().enumerate() {
            let Some(joint) = joint else { continue };
            let body = &self.bodies[index];
            if body.mimic_joint_name.is_some() {
                continue;
            }
            let position = body
                .position_limits
                .ok_or_else(|| ModelError::MissingJointLimit {
                    joint: body.joint_name.clone(),
                })?;
            joint_limits[*joint] = Some(JointLimit {
                lower: position[0],
                upper: position[1],
                velocity_lower: body.velocity_limits[0],
                velocity_upper: body.velocity_limits[1],
                effort: body.effort_limit,
            });
        }
        let joint_limits = joint_limits
            .into_iter()
            .zip(&self.joint_names)
            .map(|(limits, joint)| {
                limits.ok_or_else(|| ModelError::MissingActiveJoint {
                    joint: joint.clone(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut non_fixed_joint_names = self.joint_names.clone();
        non_fixed_joint_names.extend(locked.iter().map(|joint| joint.name.clone()));
        Ok(KinematicsModel {
            base_link: self.base_link,
            links,
            joint_names: self.joint_names,
            locked_joints: locked,
            non_fixed_joint_names,
            tool_frames: self.tool_frames,
            tool_frame_map: self.tool_frame_map,
            mimic_joints: mimic,
            joint_limits,
            joint_links: self.joint_links,
            link_chains: self.link_chains,
            link_index,
            spheres,
            self_collision_pairs,
        })
    }
}

impl ExtraParams {
    fn from_extra_link(link: &ExtraLink) -> Result<Self, ModelError> {
        let [x, y, z, w, qx, qy, qz] = link.fixed_transform;
        let quaternion = Quat::new(w, qx, qy, qz)
            .and_then(|quaternion| quaternion.normalize())
            .map_err(|error| ModelError::InvalidTransform {
                link: link.link_name.clone(),
                message: error.to_string(),
            })?;
        let rotation = quaternion
            .to_mat3()
            .map_err(|error| ModelError::InvalidTransform {
                link: link.link_name.clone(),
                message: error.to_string(),
            })?;
        let translation = Vec3::new(x, y, z).map_err(|error| ModelError::InvalidTransform {
            link: link.link_name.clone(),
            message: error.to_string(),
        })?;
        Ok(Self {
            link_name: link.link_name.clone(),
            parent_link_name: link.parent_link_name.clone(),
            child_link_name: link.child_link_name.clone(),
            joint_name: link.joint_name.clone(),
            joint_type: link.joint_type,
            transform: Se3::new(rotation, translation).map_err(|error| {
                ModelError::InvalidTransform {
                    link: link.link_name.clone(),
                    message: error.to_string(),
                }
            })?,
            mimic_joint_name: link.mimic_joint_name.clone(),
            position_limits: link.joint_limits,
            velocity_limits: link.joint_velocity_limits.unwrap_or([-2.0, 2.0]),
        })
    }
}

/// A joint is expressed as motion about or along its positive axis; a negative
/// URDF axis is represented by flipping the joint offset instead.
/// A joint is expressed as motion about or along its positive axis; a negative
/// URDF axis is represented by flipping the joint offset instead, which is how
/// `parser_urdf.get_link_parameters` builds the same joint.
fn is_negative_axis(kind: CuroboJointType) -> bool {
    matches!(
        kind,
        CuroboJointType::XPrismNeg
            | CuroboJointType::YPrismNeg
            | CuroboJointType::ZPrismNeg
            | CuroboJointType::XRotNeg
            | CuroboJointType::YRotNeg
            | CuroboJointType::ZRotNeg
    )
}

fn positive_axis(kind: CuroboJointType) -> CuroboJointType {
    match kind {
        CuroboJointType::XPrismNeg => CuroboJointType::XPrism,
        CuroboJointType::YPrismNeg => CuroboJointType::YPrism,
        CuroboJointType::ZPrismNeg => CuroboJointType::ZPrism,
        CuroboJointType::XRotNeg => CuroboJointType::XRot,
        CuroboJointType::YRotNeg => CuroboJointType::YRot,
        CuroboJointType::ZRotNeg => CuroboJointType::ZRot,
        kind => kind,
    }
}

fn inertia_matrix(inertia: [f32; 6]) -> [[f32; 3]; 3] {
    [
        [inertia[0], inertia[3], inertia[4]],
        [inertia[3], inertia[1], inertia[5]],
        [inertia[4], inertia[5], inertia[2]],
    ]
}

fn rotate_inertia(rotation: [[f32; 3]; 3], inertia: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            let mut sum = 0.0f32;
            for k in 0..3 {
                for l in 0..3 {
                    sum += rotation[row][k] * inertia[k][l] * rotation[column][l];
                }
            }
            out[row][column] = sum;
        }
    }
    out
}

fn joint_transform(joint: &Joint) -> Result<Se3, ModelError> {
    Se3::from_matrix(joint.origin.matrix).map_err(|error| ModelError::InvalidTransform {
        link: joint.name.clone(),
        message: error.to_string(),
    })
}

fn joint_position_limits(joint: &Joint) -> Result<[f32; 2], ModelError> {
    let limits = joint
        .limits
        .as_ref()
        .ok_or_else(|| ModelError::MissingJointLimit {
            joint: joint.name.clone(),
        })?;
    Ok(if joint.joint_type == JointType::Continuous {
        // A continuous joint spans one full turn; the exact constant avoids a
        // decimal approximation that only looks like a limit.
        [-core::f32::consts::TAU, core::f32::consts::TAU]
    } else {
        [limits.lower, limits.upper]
    })
}

fn joint_motion(joint: &Joint, value: f32) -> Result<Se3, ModelError> {
    let invalid = |message: String| ModelError::InvalidTransform {
        link: joint.name.clone(),
        message,
    };
    let axis = Vec3::from_array(joint.axis).map_err(|error| invalid(error.to_string()))?;
    match joint.joint_type {
        JointType::Prismatic => {
            let axis = axis
                .normalized()
                .map_err(|error| invalid(error.to_string()))?;
            Se3::new(Mat3::IDENTITY, axis * value).map_err(|error| invalid(error.to_string()))
        }
        JointType::Revolute | JointType::Continuous => {
            let axis = axis
                .normalized()
                .map_err(|error| invalid(error.to_string()))?;
            let (sine, cosine) = value.sin_cos();
            let [x, y, z] = axis.to_array();
            let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
            let mut rows = [[0.0f32; 3]; 3];
            for (row, values) in rows.iter_mut().enumerate() {
                for (column, value) in values.iter_mut().enumerate() {
                    let identity = if row == column { 1.0 } else { 0.0 };
                    let square: f32 = (0..3).map(|k| skew[row][k] * skew[k][column]).sum();
                    *value = identity + sine * skew[row][column] + (1.0 - cosine) * square;
                }
            }
            let rotation = Mat3::new(rows).map_err(|error| invalid(error.to_string()))?;
            Se3::new(rotation, Vec3::ZERO).map_err(|error| invalid(error.to_string()))
        }
        JointType::Fixed => Ok(Se3::IDENTITY),
    }
}
