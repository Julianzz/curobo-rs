// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot authoring: build a model from a URDF and its meshes, write the URDF
//! back, and update already-locked joint values in place.
//!
//! [`RobotBuilder`] mirrors `curobo.robot_builder.RobotBuilder` for the part the
//! model layer owns: it parses the URDF, resolves every mesh the URDF references
//! against the asset root, builds the [`KinematicsModel`], and exports the tree
//! as a URDF. Sphere fitting needs mesh geometry, so this layer takes spheres
//! and self-collision ignores from the robot configuration instead; the checks
//! that need mesh distance live in `curobo-collision`. [`RobotDebugger`] reports
//! the model facts those checks start from, and [`LiveModel`] owns the in-place
//! update path.
//!
//! [`LiveModel::update_locked_joints`] changes only the values of joints that
//! are already locked. It recomputes the folded link transforms in a scratch
//! model, checks that the layout is unchanged, and then copies the numeric
//! fields into the live buffers, which are allocated once at construction and
//! never resized. Changing the lock set, the active joint set, or the tree is a
//! separate operation ([`LiveModel::rebuilt`] or a new model) and fails the
//! in-place path with [`ModelError::TopologyChange`].

use std::path::{Path, PathBuf};

use crate::error::ModelError;
use crate::model::KinematicsModel;
use crate::robot::{KinematicsCfg, RobotCfg};
use crate::urdf::UrdfModel;

/// Build a robot model from a URDF and the meshes it references.
///
/// The builder owns the parsed tree and the roots that resolve its mesh
/// references: a relative path resolves against the URDF directory, a
/// `package://` path resolves under the asset root, and a `file://` or absolute
/// path is used as written.
#[derive(Clone, Debug)]
pub struct RobotBuilder {
    urdf: UrdfModel,
    urdf_dir: PathBuf,
    assets_root: PathBuf,
}

impl RobotBuilder {
    /// Read a URDF file and remember the directory its relative meshes hang
    /// from.
    ///
    /// # Errors
    ///
    /// Returns the parser failure for a malformed URDF.
    pub fn from_file(
        urdf_path: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let urdf_path = urdf_path.as_ref();
        let urdf = UrdfModel::from_file(urdf_path)?;
        let urdf_dir = urdf_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        Ok(Self {
            urdf,
            urdf_dir,
            assets_root: assets_root.as_ref().to_path_buf(),
        })
    }

    /// Read the URDF a robot YAML names, with the asset root the YAML path is
    /// relative to.
    ///
    /// Returns the parsed kinematics configuration beside the builder so the
    /// caller can build the model and reuse the configuration for a
    /// [`LiveModel`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when the configuration names no
    /// URDF, the parser failures of the YAML and the URDF, or an I/O failure
    /// reading the URDF.
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<(KinematicsCfg, Self), ModelError> {
        let cfg = RobotCfg::from_file(robot_yaml)?;
        let urdf_path = cfg
            .kinematics
            .urdf_path
            .clone()
            .ok_or(ModelError::MissingUrdfPath)?;
        let builder = Self::from_file(assets_root.as_ref().join(urdf_path), assets_root)?;
        Ok((cfg.kinematics, builder))
    }

    /// Parsed URDF tree.
    pub fn urdf(&self) -> &UrdfModel {
        &self.urdf
    }

    /// Take the parsed URDF tree, for handing it to a [`LiveModel`].
    pub fn into_urdf(self) -> UrdfModel {
        self.urdf
    }

    /// Path a mesh reference resolves to.
    ///
    /// A `package://` reference drops its package segment and resolves the rest
    /// under the asset root; a `file://` reference and an absolute path resolve
    /// as written; anything else is relative to the URDF directory.
    pub fn resolve_mesh(&self, mesh: &str) -> PathBuf {
        if let Some(rest) = mesh.strip_prefix("package://") {
            return match rest.split_once('/') {
                Some((_, path)) => self.assets_root.join(path),
                None => self.assets_root.join(rest),
            };
        }
        if let Some(rest) = mesh.strip_prefix("file://") {
            return PathBuf::from(rest);
        }
        let path = Path::new(mesh);
        if path.is_absolute() {
            return path.to_path_buf();
        }
        self.urdf_dir.join(path)
    }

    /// Resolve every mesh the URDF references, in link order with duplicates
    /// removed.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingMesh`] for the first reference that is not
    /// an existing file.
    pub fn mesh_paths(&self) -> Result<Vec<PathBuf>, ModelError> {
        let mut paths: Vec<PathBuf> = Vec::new();
        for link in &self.urdf.links {
            for mesh in link.visual_meshes.iter().chain(&link.collision_meshes) {
                let path = self.resolve_mesh(&mesh.filename);
                if !path.is_file() {
                    return Err(ModelError::MissingMesh {
                        link: link.name.clone(),
                        mesh: mesh.filename.clone(),
                        path: path.display().to_string(),
                    });
                }
                if !paths.contains(&path) {
                    paths.push(path);
                }
            }
        }
        Ok(paths)
    }

    /// Check that every referenced mesh exists, then build the model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingMesh`] when a mesh is absent, and any error
    /// of [`KinematicsModel::from_config`].
    pub fn build(&self, cfg: &KinematicsCfg) -> Result<KinematicsModel, ModelError> {
        self.mesh_paths()?;
        KinematicsModel::from_config(cfg, &self.urdf)
    }

    /// Write the tree back as a URDF document that parses into an equal tree.
    pub fn export_urdf(&self) -> String {
        self.urdf.to_urdf_string()
    }
}

/// A robot model that can update already-locked joint values without rebuilding.
///
/// The live model owns the built [`KinematicsModel`] and a locked-value buffer,
/// both sized at construction. An in-place update writes into those buffers and
/// leaves their addresses unchanged, so a caller holding the model across
/// captured graphs keeps the same storage. The model itself is not rebuilt or
/// cached per locked value.
#[derive(Clone, Debug)]
pub struct LiveModel {
    cfg: KinematicsCfg,
    urdf: UrdfModel,
    model: KinematicsModel,
    locked_values: Vec<f32>,
}

impl LiveModel {
    /// Build a model and size its live buffers.
    ///
    /// This is the operation that may change the model layout: the lock set,
    /// the active joints, and the tree all come from `cfg` and `urdf`, and the
    /// buffers are sized for that layout.
    ///
    /// # Errors
    ///
    /// Returns any error of [`KinematicsModel::from_config`].
    pub fn new(cfg: KinematicsCfg, urdf: UrdfModel) -> Result<Self, ModelError> {
        let model = KinematicsModel::from_config(&cfg, &urdf)?;
        let locked_values = model
            .locked_joints()
            .iter()
            .map(|joint| joint.value)
            .collect();
        Ok(Self {
            cfg,
            urdf,
            model,
            locked_values,
        })
    }

    /// Read a robot YAML and the URDF it names, then build the live model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when the configuration names no
    /// URDF, the parser failures of the YAML and the URDF, or any error of
    /// [`LiveModel::new`].
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let (cfg, builder) = RobotBuilder::from_robot_file(robot_yaml, assets_root)?;
        Self::new(cfg, builder.into_urdf())
    }

    /// The built model whose storage an update writes into.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// Locked joint values in [`KinematicsModel::locked_joints`] order; this
    /// buffer's address is stable across updates.
    pub fn locked_values(&self) -> &[f32] {
        &self.locked_values
    }

    /// Set new values for joints that are already locked, in place.
    ///
    /// The folded link transforms are recomputed in a scratch model with the
    /// same configuration and tree; when the scratch layout matches, only the
    /// values of `links` and `locked_joints` are copied into the live buffers.
    /// A name that is an active joint, a joint this model does not have, or one
    /// that would change the layout is rejected with
    /// [`ModelError::TopologyChange`] before anything is written. A non-finite
    /// value is rejected with [`ModelError::NonFiniteJointValue`].
    ///
    /// # Errors
    ///
    /// As above, plus any error of [`KinematicsModel::from_config`] for the
    /// scratch rebuild.
    pub fn update_locked_joints(&mut self, updates: &[(&str, f32)]) -> Result<(), ModelError> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut values: Vec<(String, f32)> = self
            .model
            .locked_joints()
            .iter()
            .map(|joint| (joint.name.clone(), joint.value))
            .collect();
        for (name, value) in updates {
            if !value.is_finite() {
                return Err(ModelError::NonFiniteJointValue {
                    joint: (*name).to_owned(),
                    value: *value,
                });
            }
            let Some(entry) = values.iter_mut().find(|(locked, _)| locked == name) else {
                let detail = if self.model.joint_index(name).is_some() {
                    format!(
                        "{name} is an active joint; changing the lock set needs LiveModel::rebuilt"
                    )
                } else {
                    format!("{name} is not a joint of this model")
                };
                return Err(ModelError::TopologyChange {
                    surface: "the locked joint set",
                    detail,
                });
            };
            entry.1 = *value;
        }
        let mut cfg = self.cfg.clone();
        cfg.lock_joints = Some(values.clone());
        let fresh = KinematicsModel::from_config(&cfg, &self.urdf)?;
        if let Some(detail) = layout_drift(&self.model, &fresh) {
            return Err(ModelError::TopologyChange {
                surface: "the model layout",
                detail,
            });
        }
        for (live, next) in self.model.links_mut().iter_mut().zip(fresh.links()) {
            live.transform = next.transform;
        }
        for (live, next) in self
            .model
            .locked_joints_mut()
            .iter_mut()
            .zip(fresh.locked_joints())
        {
            live.value = next.value;
        }
        for (live, (_, value)) in self.locked_values.iter_mut().zip(&values) {
            *live = *value;
        }
        self.cfg = cfg;
        Ok(())
    }

    /// Build a new live model from a different configuration, for a change the
    /// in-place path must refuse: a different lock set, different active joints,
    /// or a different tree.
    ///
    /// # Errors
    ///
    /// Returns any error of [`LiveModel::new`].
    pub fn rebuilt(&self, cfg: &KinematicsCfg) -> Result<Self, ModelError> {
        Self::new(cfg.clone(), self.urdf.clone())
    }
}

/// Layout surfaces the in-place copy depends on: the buffer lengths it zips
/// over and the ordering a captured graph binds.
fn layout_drift(live: &KinematicsModel, fresh: &KinematicsModel) -> Option<String> {
    if live.links().len() != fresh.links().len() {
        return Some(format!(
            "link count {} became {}",
            live.links().len(),
            fresh.links().len()
        ));
    }
    if live.joint_names() != fresh.joint_names() {
        return Some("active joint names changed".to_owned());
    }
    let locked_names = |model: &KinematicsModel| -> Vec<String> {
        model
            .locked_joints()
            .iter()
            .map(|joint| joint.name.clone())
            .collect()
    };
    if locked_names(live) != locked_names(fresh) {
        return Some("locked joint names changed".to_owned());
    }
    if live.tool_frame_map() != fresh.tool_frame_map() {
        return Some("tool frame map changed".to_owned());
    }
    None
}

/// Report the model facts a collision check starts from.
///
/// Distance and self-collision queries need `curobo-collision`; this debugger
/// covers what the model layer knows on its own: the joint sets, the tool
/// frames, the sphere layout per link, and how many cross-link pairs the
/// self-collision ignore table removes.
#[derive(Clone, Debug)]
pub struct RobotDebugger {
    model: KinematicsModel,
}

/// A snapshot of the facts [`RobotDebugger`] reports.
#[derive(Clone, Debug, PartialEq)]
pub struct DebugReport {
    /// Root link the model was built from.
    pub base_link: String,
    /// Active joint names in model order.
    pub active_joints: Vec<String>,
    /// Locked joint names and values in lock order.
    pub locked_joints: Vec<(String, f32)>,
    /// Tool frames in configuration order.
    pub tool_frames: Vec<String>,
    /// Sphere count per link with at least one sphere, in tree order.
    pub link_sphere_counts: Vec<(String, usize)>,
    /// Total collision spheres.
    pub sphere_count: usize,
    /// Sphere pairs the model keeps.
    pub self_collision_pair_count: usize,
    /// Cross-link sphere pairs the ignore table removes.
    pub ignored_pair_count: usize,
}

impl RobotDebugger {
    /// Wrap a built model.
    pub fn new(model: KinematicsModel) -> Self {
        Self { model }
    }

    /// Build the model a robot YAML names, then wrap it.
    ///
    /// # Errors
    ///
    /// Returns any error of [`KinematicsModel::from_robot_file`].
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        Ok(Self::new(KinematicsModel::from_robot_file(
            robot_yaml,
            assets_root,
        )?))
    }

    /// The wrapped model.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// Report the model facts.
    pub fn report(&self) -> DebugReport {
        let model = &self.model;
        let mut counts = vec![0usize; model.links().len()];
        for sphere in model.spheres() {
            counts[sphere.link] += 1;
        }
        let link_sphere_counts = model
            .links()
            .iter()
            .zip(&counts)
            .filter(|(_, count)| **count > 0)
            .map(|(link, count)| (link.name.clone(), *count))
            .collect();
        DebugReport {
            base_link: model.base_link().to_owned(),
            active_joints: model.joint_names().to_vec(),
            locked_joints: model
                .locked_joints()
                .iter()
                .map(|joint| (joint.name.clone(), joint.value))
                .collect(),
            tool_frames: model.tool_frames().to_vec(),
            link_sphere_counts,
            sphere_count: model.spheres().len(),
            self_collision_pair_count: model.self_collision_pairs().len(),
            ignored_pair_count: cross_link_pairs(model.spheres())
                - model.self_collision_pairs().len(),
        }
    }
}

fn cross_link_pairs(spheres: &[crate::model::Sphere]) -> usize {
    let mut pairs = 0usize;
    for (low, first) in spheres.iter().enumerate() {
        for second in spheres.iter().skip(low + 1) {
            if first.link != second.link {
                pairs += 1;
            }
        }
    }
    pairs
}
