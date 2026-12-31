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

use curobo_core::{ConfigValue, write_config_file};

use crate::error::{ConfigError, ModelError};
use crate::model::KinematicsModel;
use crate::robot::{
    CSpaceCfg, CollisionSphere, CollisionSpheres, KinematicsCfg, RobotCfg, ScalarOrVec,
    SphereBuffer,
};
use crate::urdf::UrdfModel;

/// Quality metrics recorded for one link's sphere fit, mirroring cuRobo's
/// `SphereFitMetrics` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinkFitMetrics {
    /// Number of fitted spheres.
    pub num_spheres: usize,
    /// Fraction of interior sample points covered by at least one sphere.
    pub coverage: f32,
    /// Fraction of sphere-surface sample points outside the mesh.
    pub protrusion: f32,
    /// Mean distance of protruding sphere-surface points to the mesh surface.
    pub protrusion_dist_mean: f32,
    /// 95th-percentile distance of protruding points to the mesh surface.
    pub protrusion_dist_p95: f32,
    /// Mean gap from mesh surface samples to the nearest sphere surface.
    pub surface_gap_mean: f32,
    /// 95th-percentile gap from mesh surface samples to the nearest sphere surface.
    pub surface_gap_p95: f32,
    /// Maximum gap from mesh surface samples to the nearest sphere surface.
    pub max_uncovered_gap: f32,
    /// Total sphere volume divided by mesh volume.
    pub volume_ratio: f32,
}

/// Outcome of checking self collision for one set of world-space spheres.
///
/// The pair metric follows cuRobo's self-collision kernel:
/// `(r_i + r_j)^2 - |c_i - c_j|^2` with each model sphere's self-collision
/// padding added to its radius, so a positive value means the two spheres
/// overlap.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionCheck {
    /// Whether any checked sphere pair overlaps.
    pub has_collision: bool,
    /// Number of overlapping sphere pairs.
    pub num_colliding_pairs: usize,
    /// Unique colliding link pairs, sorted by link index.
    pub colliding_pairs: Vec<(String, String)>,
    /// Largest positive pair metric among colliding pairs; zero when none.
    pub max_penetration: f32,
    /// Largest pair metric per colliding link pair, in `colliding_pairs` order.
    pub distances: Vec<((String, String), f32)>,
}

/// Statistics of a model's self-collision matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionMatrixStats {
    /// Total collision spheres in the model.
    pub num_spheres: usize,
    /// Every unordered pair of spheres.
    pub total_possible_pairs: usize,
    /// Sphere pairs the model keeps for self-collision checks.
    pub checked_pairs: usize,
    /// Sphere pairs excluded by the ignore table or same-link rule.
    pub ignored_pairs: usize,
    /// Distinct links that appear in checked sphere pairs.
    pub collision_links: usize,
}

/// Build a robot model from a URDF and the meshes it references.
///
/// The builder owns the parsed tree and the roots that resolve its mesh
/// references: a relative path resolves against the URDF directory, a
/// `package://` path resolves under the asset root, and a `file://` or absolute
/// path is used as written. It also carries the authoring state cuRobo's
/// `RobotBuilder` edits — tool frames, collision spheres, the self-collision
/// ignore matrix, buffers, c-space, and per-link fit metrics — so a built
/// configuration can be saved as cuRobo YAML or XRDF and reloaded.
#[derive(Clone, Debug)]
pub struct RobotBuilder {
    urdf: UrdfModel,
    urdf_dir: PathBuf,
    assets_root: PathBuf,
    urdf_path: String,
    asset_path: String,
    base_link: String,
    tool_frames: Vec<String>,
    base_cfg: Option<KinematicsCfg>,
    collision_spheres: Option<CollisionSpheres>,
    self_collision_ignore: Option<Vec<(String, Vec<String>)>>,
    self_collision_buffer: Vec<(String, f32)>,
    cspace: Option<CSpaceCfg>,
    link_metrics: Vec<(String, LinkFitMetrics)>,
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
        let base_link = urdf.root_link.clone();
        let tool_frames = urdf
            .links
            .last()
            .map(|link| vec![link.name.clone()])
            .unwrap_or_default();
        Ok(Self {
            urdf,
            urdf_dir,
            assets_root: assets_root.as_ref().to_path_buf(),
            urdf_path: urdf_path.display().to_string(),
            asset_path: assets_root.as_ref().display().to_string(),
            base_link,
            tool_frames,
            base_cfg: None,
            collision_spheres: None,
            self_collision_ignore: None,
            self_collision_buffer: Vec::new(),
            cspace: None,
            link_metrics: Vec::new(),
        })
    }

    /// Read the URDF a robot YAML names, with the asset root the YAML path is
    /// relative to, and load the configuration's authoring state.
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
        Self::from_config(robot_yaml, assets_root)
    }

    /// Read a robot YAML configuration for editing, loading its collision
    /// spheres, ignore matrix, buffers, c-space, and tool frames.
    ///
    /// The URDF named by `urdf_path` resolves under `assets_root`, matching
    /// cuRobo's `RobotBuilder.from_config`; `asset_root_path`, when present,
    /// resolves the same way and becomes the mesh root.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when the configuration names no
    /// URDF, the parser failures of the YAML and the URDF, or an I/O failure
    /// reading the URDF.
    pub fn from_config(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<(KinematicsCfg, Self), ModelError> {
        let cfg = RobotCfg::from_file(robot_yaml.as_ref())?;
        let kinematics = cfg.kinematics.clone();
        let urdf_path = kinematics
            .urdf_path
            .clone()
            .ok_or(ModelError::MissingUrdfPath)?;
        let assets_root = assets_root.as_ref();
        let urdf_file = assets_root.join(&urdf_path);
        let mesh_root = match kinematics.asset_root_path.as_deref() {
            Some(relative) if !relative.is_empty() => assets_root.join(relative),
            _ => urdf_file
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| assets_root.to_path_buf()),
        };
        let mut builder = Self::from_file(&urdf_file, &mesh_root)?;
        builder.urdf_path = urdf_path;
        builder.asset_path = kinematics.asset_root_path.clone().unwrap_or_default();
        builder.base_link = kinematics.base_link.clone();
        if !kinematics.tool_frames.is_empty() {
            builder.tool_frames = kinematics.tool_frames.clone();
        }
        builder.collision_spheres = kinematics.collision_spheres.clone();
        builder.self_collision_ignore = kinematics.self_collision_ignore.clone();
        builder.self_collision_buffer =
            kinematics.self_collision_buffer.clone().unwrap_or_default();
        builder.cspace = kinematics.cspace.clone();
        builder.base_cfg = Some(kinematics.clone());
        Ok((kinematics, builder))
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

    /// Replace the display paths stored in a built configuration.
    pub fn set_path_labels(&mut self, urdf_path: impl Into<String>, asset_path: impl Into<String>) {
        self.urdf_path = urdf_path.into();
        self.asset_path = asset_path.into();
    }

    /// Override the tool frames; an empty list keeps the default last-link frame.
    pub fn set_tool_frames(&mut self, tool_frames: Vec<String>) {
        if !tool_frames.is_empty() {
            self.tool_frames = tool_frames;
        }
    }

    /// URDF path written into a built configuration.
    pub fn urdf_path(&self) -> &str {
        &self.urdf_path
    }

    /// Mesh asset root written into a built configuration.
    pub fn asset_path(&self) -> &str {
        &self.asset_path
    }

    /// Base link of the kinematic tree.
    pub fn base_link(&self) -> &str {
        &self.base_link
    }

    /// Tool frames in configuration order.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Links that carry collision spheres, in insertion order.
    pub fn collision_link_names(&self) -> Vec<String> {
        self.collision_spheres
            .iter()
            .flatten()
            .map(|(link, _)| link.clone())
            .collect()
    }

    /// Fitted collision spheres, or `None` before a fit or a config load.
    pub fn collision_spheres(&self) -> Option<&CollisionSpheres> {
        self.collision_spheres.as_ref()
    }

    /// Self-collision ignore matrix, or `None` before it is computed or loaded.
    pub fn collision_matrix(&self) -> Option<&[(String, Vec<String>)]> {
        self.self_collision_ignore.as_deref()
    }

    /// Total collision spheres across all links.
    pub fn num_spheres(&self) -> usize {
        self.collision_spheres
            .iter()
            .flatten()
            .map(|(_, spheres)| spheres.len())
            .sum()
    }

    /// Per-link fit metrics recorded when `compute_metrics` was requested.
    pub fn link_metrics(&self) -> &[(String, LinkFitMetrics)] {
        &self.link_metrics
    }

    /// Record the fitted spheres of every link, replacing earlier spheres.
    pub fn set_collision_spheres(&mut self, spheres: CollisionSpheres) {
        self.collision_spheres = Some(spheres);
    }

    /// Set the fitted spheres of one link, appending a new link in fit order.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Config`] with [`ConfigError::InvalidValue`] when
    /// `link` is not a link of the robot.
    pub fn set_link_spheres(
        &mut self,
        link: &str,
        spheres: Vec<CollisionSphere>,
    ) -> Result<(), ModelError> {
        self.ensure_known_link(link, "collision_spheres")?;
        let entry = self.collision_spheres.get_or_insert_with(Vec::new);
        match entry.iter_mut().find(|(name, _)| name == link) {
            Some((_, existing)) => *existing = spheres,
            None => entry.push((link.to_owned(), spheres)),
        }
        Ok(())
    }

    /// Record fit metrics for one link, replacing earlier metrics.
    pub fn record_link_metrics(&mut self, link: &str, metrics: LinkFitMetrics) {
        match self.link_metrics.iter_mut().find(|(name, _)| name == link) {
            Some((_, existing)) => *existing = metrics,
            None => self.link_metrics.push((link.to_owned(), metrics)),
        }
    }

    /// Add ignore pairs, validating that both links belong to the robot.
    ///
    /// Returns how many pairs were newly added. An unknown link, or a link
    /// paired with itself, fails with [`ModelError::Config`] carrying
    /// [`ConfigError::InvalidValue`].
    ///
    /// # Errors
    ///
    /// As above.
    pub fn add_collision_ignore(
        &mut self,
        link_name: &str,
        ignore_links: &[String],
    ) -> Result<usize, ModelError> {
        self.validate_ignore_pair(link_name, ignore_links)?;
        let matrix = self.self_collision_ignore.get_or_insert_with(Vec::new);
        let entry = match matrix.iter_mut().find(|(name, _)| name == link_name) {
            Some((_, links)) => links,
            None => {
                matrix.push((link_name.to_owned(), Vec::new()));
                &mut matrix.last_mut().expect("just pushed").1
            }
        };
        let mut added = 0usize;
        for ignore_link in ignore_links {
            if !entry.iter().any(|existing| existing == ignore_link) {
                entry.push(ignore_link.clone());
                added += 1;
            }
        }
        Ok(added)
    }

    /// Remove ignore pairs. Links are still validated; removing an absent pair
    /// is a no-op and returns zero.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`RobotBuilder::add_collision_ignore`].
    pub fn remove_collision_ignore(
        &mut self,
        link_name: &str,
        ignore_links: &[String],
    ) -> Result<usize, ModelError> {
        self.validate_ignore_pair(link_name, ignore_links)?;
        let Some(matrix) = self.self_collision_ignore.as_mut() else {
            return Ok(0);
        };
        let Some((_, links)) = matrix.iter_mut().find(|(name, _)| name == link_name) else {
            return Ok(0);
        };
        let before = links.len();
        links.retain(|existing| !ignore_links.iter().any(|remove| remove == existing));
        Ok(before - links.len())
    }

    /// Parent-child ignore matrix, bidirectional, in URDF link order.
    pub fn neighbor_collision_ignore(&self) -> Vec<(String, Vec<String>)> {
        let mut matrix: Vec<(String, Vec<String>)> = Vec::new();
        for link in &self.urdf.links {
            if link.name == self.base_link {
                continue;
            }
            let Some(joint) = self
                .urdf
                .joints
                .iter()
                .find(|joint| joint.child == link.name)
            else {
                continue;
            };
            let parent = joint.parent.clone();
            push_ignore_pair(&mut matrix, &link.name, &parent);
            push_ignore_pair(&mut matrix, &parent, &link.name);
        }
        matrix
    }

    /// Reset the ignore matrix to the neighboring-link pairs.
    pub fn reset_collision_matrix(&mut self) {
        self.self_collision_ignore = Some(self.neighbor_collision_ignore());
    }

    /// Build the cuRobo kinematics configuration from the current authoring
    /// state.
    ///
    /// Missing collision spheres become an empty set and a missing ignore
    /// matrix becomes the neighboring-link matrix, matching cuRobo's
    /// `RobotBuilder.build`. A missing c-space is derived from the URDF joints
    /// so the built configuration lists every joint and its limits.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::EmptyToolFrames`] or
    /// [`ModelError::UnknownToolFrame`] when the tool frames are invalid, and
    /// any error of [`KinematicsModel::from_config`] while deriving c-space.
    pub fn build_config(&mut self) -> Result<KinematicsCfg, ModelError> {
        if self.collision_spheres.is_none() {
            self.collision_spheres = Some(Vec::new());
        }
        if self.self_collision_ignore.is_none() {
            self.self_collision_ignore = Some(self.neighbor_collision_ignore());
        }
        self.validate_tool_frames()?;
        let mut cfg = self.compose_config();
        if cfg.cspace.is_none() {
            let model = KinematicsModel::from_config(&cfg, &self.urdf)?;
            cfg.cspace = Some(cspace_from_model(&model));
        }
        Ok(cfg)
    }

    fn compose_config(&self) -> KinematicsCfg {
        let mut cfg = match &self.base_cfg {
            Some(base) => base.clone(),
            None => empty_kinematics_cfg(&self.urdf.root_link),
        };
        cfg.format_version = Some(2.0);
        cfg.base_link = self.base_link.clone();
        cfg.tool_frames = self.tool_frames.clone();
        cfg.urdf_path = if self.urdf_path.is_empty() {
            cfg.urdf_path
        } else {
            Some(self.urdf_path.clone())
        };
        cfg.asset_root_path = if self.asset_path.is_empty() {
            cfg.asset_root_path
        } else {
            Some(self.asset_path.clone())
        };
        let spheres = self.collision_spheres.clone().unwrap_or_default();
        let names: Vec<String> = spheres.iter().map(|(link, _)| link.clone()).collect();
        cfg.collision_link_names = names.clone();
        cfg.collision_spheres = Some(spheres);
        cfg.mesh_link_names = names;
        cfg.self_collision_buffer = if self.self_collision_buffer.is_empty() {
            None
        } else {
            Some(self.self_collision_buffer.clone())
        };
        cfg.self_collision_ignore = self.self_collision_ignore.clone();
        cfg.cspace = self.cspace.clone();
        cfg
    }

    fn validate_tool_frames(&self) -> Result<(), ModelError> {
        if self.tool_frames.is_empty() {
            return Err(ModelError::EmptyToolFrames);
        }
        for frame in &self.tool_frames {
            if !self.is_known_link(frame) {
                return Err(ModelError::UnknownToolFrame {
                    frame: frame.clone(),
                });
            }
        }
        Ok(())
    }

    fn is_known_link(&self, link: &str) -> bool {
        self.urdf.link(link).is_some()
            || self.base_cfg.as_ref().is_some_and(|cfg| {
                cfg.extra_links
                    .iter()
                    .any(|(name, extra)| name == link || extra.link_name == link)
            })
    }

    fn ensure_known_link(&self, link: &str, path: &str) -> Result<(), ModelError> {
        if self.is_known_link(link) {
            return Ok(());
        }
        Err(ModelError::Config(ConfigError::InvalidValue {
            path: path.to_owned(),
            message: format!("link '{link}' is not a link of this robot"),
        }))
    }

    fn validate_ignore_pair(
        &self,
        link_name: &str,
        ignore_links: &[String],
    ) -> Result<(), ModelError> {
        let invalid = |message: String| {
            ModelError::Config(ConfigError::InvalidValue {
                path: "self_collision_ignore".to_owned(),
                message,
            })
        };
        if !self.is_known_link(link_name) {
            return Err(invalid(format!(
                "link '{link_name}' is not a link of this robot"
            )));
        }
        for ignore in ignore_links {
            if ignore == link_name {
                return Err(invalid(format!("link '{link_name}' cannot ignore itself")));
            }
            if !self.is_known_link(ignore) {
                return Err(invalid(format!(
                    "link '{ignore}' is not a link of this robot"
                )));
            }
        }
        Ok(())
    }
}

fn empty_kinematics_cfg(root_link: &str) -> KinematicsCfg {
    KinematicsCfg {
        format_version: Some(2.0),
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: root_link.to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: None,
        collision_spheres: None,
        cspace: None,
        tool_frames: Vec::new(),
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints: None,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: None,
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: None,
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    }
}

fn cspace_from_model(model: &KinematicsModel) -> CSpaceCfg {
    let joint_names = model.non_fixed_joint_names().to_vec();
    let mut default_joint_position = vec![0.0f32; joint_names.len()];
    for locked in model.locked_joints() {
        if let Some(index) = joint_names.iter().position(|name| name == &locked.name) {
            default_joint_position[index] = locked.value;
        }
    }
    CSpaceCfg {
        joint_names,
        default_joint_position: Some(default_joint_position),
        null_space_weight: None,
        cspace_distance_weight: None,
        null_space_maximum_distance: None,
        max_acceleration: Some(ScalarOrVec::Scalar(10.0)),
        max_jerk: Some(ScalarOrVec::Scalar(500.0)),
        velocity_scale: Some(ScalarOrVec::Scalar(1.0)),
        acceleration_scale: Some(ScalarOrVec::Scalar(1.0)),
        jerk_scale: Some(ScalarOrVec::Scalar(1.0)),
        position_limit_clip: Some(ScalarOrVec::Scalar(0.0)),
    }
}

fn push_ignore_pair(matrix: &mut Vec<(String, Vec<String>)>, link: &str, ignore: &str) {
    let entry = match matrix.iter_mut().find(|(name, _)| name == link) {
        Some((_, links)) => links,
        None => {
            matrix.push((link.to_owned(), Vec::new()));
            &mut matrix.last_mut().expect("just pushed").1
        }
    };
    if !entry.iter().any(|existing| existing == ignore) {
        entry.push(ignore.to_owned());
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

/// Default active-joint positions in model joint order, read from the
/// configuration's c-space; an absent c-space or joint defaults to zero.
pub fn default_joint_position(cfg: &KinematicsCfg, model: &KinematicsModel) -> Vec<f32> {
    let Some(cspace) = &cfg.cspace else {
        return vec![0.0; model.dof()];
    };
    let defaults = cspace.default_position();
    model
        .joint_names()
        .iter()
        .map(|name| {
            cspace
                .joint_names
                .iter()
                .position(|joint| joint == name)
                .and_then(|index| defaults.get(index).copied())
                .unwrap_or(0.0)
        })
        .collect()
}

/// Check self collision for world-space spheres in model sphere order.
///
/// Every sphere is `[x, y, z, radius]`; each radius gets the model sphere's
/// self-collision padding added before the cuRobo squared pair metric
/// `(r_i + r_j)^2 - |c_i - c_j|^2` is evaluated over the model's enabled
/// self-collision pairs. Spheres with a negative radius are inactive, matching
/// the collision kernel.
///
/// # Errors
///
/// Returns [`ModelError::Config`] with [`ConfigError::InvalidValue`] when the
/// sphere count differs from the model's or a sphere is not finite.
pub fn check_collision_spheres(
    model: &KinematicsModel,
    spheres: &[[f32; 4]],
) -> Result<CollisionCheck, ModelError> {
    let model_spheres = model.spheres();
    if spheres.len() != model_spheres.len() {
        return Err(ModelError::Config(ConfigError::InvalidValue {
            path: "robot_spheres".to_owned(),
            message: format!(
                "expected {} spheres, got {}",
                model_spheres.len(),
                spheres.len()
            ),
        }));
    }
    let mut num_colliding_pairs = 0usize;
    let mut max_penetration = 0.0f32;
    let mut per_pair: Vec<((usize, usize), f32)> = Vec::new();
    for pair in model.self_collision_pairs() {
        let first = pair[0] as usize;
        let second = pair[1] as usize;
        let first_world = spheres[first];
        let second_world = spheres[second];
        if !first_world.iter().all(|value| value.is_finite())
            || !second_world.iter().all(|value| value.is_finite())
        {
            return Err(ModelError::Config(ConfigError::InvalidValue {
                path: "robot_spheres".to_owned(),
                message: format!("sphere pair [{first}, {second}] contains a non-finite value"),
            }));
        }
        if first_world[3] < 0.0 || second_world[3] < 0.0 {
            continue;
        }
        let first_radius = first_world[3] + model_spheres[first].self_collision_padding;
        let second_radius = second_world[3] + model_spheres[second].self_collision_padding;
        let dx = first_world[0] - second_world[0];
        let dy = first_world[1] - second_world[1];
        let dz = first_world[2] - second_world[2];
        let radius = first_radius + second_radius;
        let metric = radius * radius - (dx * dx + dy * dy + dz * dz);
        if metric <= 0.0 {
            continue;
        }
        num_colliding_pairs += 1;
        if metric > max_penetration {
            max_penetration = metric;
        }
        let key = (model_spheres[first].link, model_spheres[second].link);
        match per_pair.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, best)) => {
                if metric > *best {
                    *best = metric;
                }
            }
            None => per_pair.push((key, metric)),
        }
    }
    per_pair.sort_unstable_by_key(|(left, _)| *left);
    let names = |link: usize| model.links()[link].name.clone();
    let colliding_pairs: Vec<(String, String)> = per_pair
        .iter()
        .map(|((first, second), _)| (names(*first), names(*second)))
        .collect();
    let distances: Vec<((String, String), f32)> = per_pair
        .iter()
        .map(|((first, second), value)| ((names(*first), names(*second)), *value))
        .collect();
    Ok(CollisionCheck {
        has_collision: num_colliding_pairs > 0,
        num_colliding_pairs,
        colliding_pairs,
        max_penetration,
        distances,
    })
}

/// Report the model facts a collision check starts from.
///
/// Distance and self-collision queries need `curobo-collision`; this debugger
/// covers what the model layer knows on its own: the joint sets, the tool
/// frames, the sphere layout per link, the self-collision pair metric over
/// world-space spheres, and how many cross-link pairs the self-collision ignore
/// table removes.
#[derive(Clone, Debug)]
pub struct RobotDebugger {
    model: KinematicsModel,
    config: Option<KinematicsCfg>,
    config_path: Option<String>,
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
        Self {
            model,
            config: None,
            config_path: None,
        }
    }

    /// Build the model a robot YAML names, then wrap it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when the configuration names no
    /// URDF, the parser failures of the YAML and the URDF, or any error of
    /// [`KinematicsModel::from_config`].
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let robot_yaml = robot_yaml.as_ref();
        let cfg = RobotCfg::from_file(robot_yaml)?;
        let kinematics = cfg.kinematics;
        let urdf_path = kinematics
            .urdf_path
            .clone()
            .ok_or(ModelError::MissingUrdfPath)?;
        let urdf = UrdfModel::from_file(assets_root.as_ref().join(urdf_path))?;
        let model = KinematicsModel::from_config(&kinematics, &urdf)?;
        Ok(Self {
            model,
            config: Some(kinematics),
            config_path: Some(robot_yaml.display().to_string()),
        })
    }

    /// Build a debugger from an XRDF file and the URDF it describes.
    ///
    /// XRDF documents do not carry a URDF path, so `urdf_path` is required;
    /// a relative path resolves under `assets_root`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingUrdfPath`] when `urdf_path` is absent, the
    /// XRDF or URDF parser failures, and any error of
    /// [`KinematicsModel::from_config`].
    pub fn from_xrdf(
        xrdf_path: impl AsRef<Path>,
        urdf_path: Option<&Path>,
        assets_root: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let xrdf_path = xrdf_path.as_ref();
        let xrdf = crate::xrdf::XrdfCfg::from_file(xrdf_path)?;
        let urdf_path = urdf_path.ok_or(ModelError::MissingUrdfPath)?;
        let urdf_file = if urdf_path.is_absolute() {
            urdf_path.to_path_buf()
        } else {
            assets_root.as_ref().join(urdf_path)
        };
        let urdf = UrdfModel::from_file(&urdf_file)?;
        let kinematics = xrdf.to_kinematics(&urdf, &urdf_file.display().to_string())?;
        let model = KinematicsModel::from_config(&kinematics, &urdf)?;
        Ok(Self {
            model,
            config: Some(kinematics),
            config_path: Some(xrdf_path.display().to_string()),
        })
    }

    /// The wrapped model.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// The parsed kinematics configuration, when the debugger was loaded from a
    /// YAML or XRDF file.
    pub fn config(&self) -> Option<&KinematicsCfg> {
        self.config.as_ref()
    }

    /// Path the debugger was loaded from, when any.
    pub fn config_path(&self) -> Option<&str> {
        self.config_path.as_deref()
    }

    /// Default active-joint positions in model joint order.
    pub fn default_joint_position(&self) -> Vec<f32> {
        match &self.config {
            Some(cfg) => default_joint_position(cfg, &self.model),
            None => vec![0.0; self.model.dof()],
        }
    }

    /// Check self collision for world-space spheres in model sphere order.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`check_collision_spheres`].
    pub fn check_collision_spheres(
        &self,
        spheres: &[[f32; 4]],
    ) -> Result<CollisionCheck, ModelError> {
        check_collision_spheres(&self.model, spheres)
    }

    /// Statistics of the model's self-collision matrix.
    pub fn collision_matrix_stats(&self) -> CollisionMatrixStats {
        let model = &self.model;
        let num_spheres = model.spheres().len();
        let total_possible_pairs = num_spheres * (num_spheres.saturating_sub(1)) / 2;
        let checked_pairs = model.self_collision_pairs().len();
        let mut links: Vec<usize> = Vec::new();
        for pair in model.self_collision_pairs() {
            for sphere in pair.iter().map(|index| *index as usize) {
                let link = model.spheres()[sphere].link;
                if !links.contains(&link) {
                    links.push(link);
                }
            }
        }
        CollisionMatrixStats {
            num_spheres,
            total_possible_pairs,
            checked_pairs,
            ignored_pairs: total_possible_pairs.saturating_sub(checked_pairs),
            collision_links: links.len(),
        }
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

/// Render a kinematics configuration as the `kinematics` mapping cuRobo's
/// `RobotBuilder.save` writes.
///
/// Optional fields that are absent are omitted; `collision_link_names` and
/// `collision_spheres` are always written. `cspace` is included only when
/// `include_cspace` is set and the configuration carries one.
pub fn kinematics_config_value(cfg: &KinematicsCfg, include_cspace: bool) -> ConfigValue {
    let mut entries: Vec<(String, ConfigValue)> = Vec::new();
    if let Some(version) = cfg.format_version {
        entries.push(("format_version".to_owned(), float_value(version)));
    }
    if let Some(names) = &cfg.grasp_contact_link_names {
        entries.push(("grasp_contact_link_names".to_owned(), string_list(names)));
    }
    if let Some(path) = &cfg.asset_root_path {
        entries.push((
            "asset_root_path".to_owned(),
            ConfigValue::String(path.clone()),
        ));
    }
    entries.push((
        "base_link".to_owned(),
        ConfigValue::String(cfg.base_link.clone()),
    ));
    entries.push((
        "collision_link_names".to_owned(),
        string_list(&cfg.collision_link_names),
    ));
    if let Some(buffer) = &cfg.collision_sphere_buffer {
        entries.push((
            "collision_sphere_buffer".to_owned(),
            sphere_buffer_value(buffer),
        ));
    }
    let mut spheres = Vec::new();
    if let Some(items) = &cfg.collision_spheres {
        for (link, link_spheres) in items {
            spheres.push((
                link.clone(),
                ConfigValue::List(link_spheres.iter().map(sphere_value).collect()),
            ));
        }
    }
    entries.push(("collision_spheres".to_owned(), ConfigValue::Map(spheres)));
    if include_cspace && let Some(cspace) = &cfg.cspace {
        entries.push(("cspace".to_owned(), cspace_value(cspace)));
    }
    entries.push(("tool_frames".to_owned(), string_list(&cfg.tool_frames)));
    if let Some(extra) = &cfg.extra_collision_spheres {
        entries.push((
            "extra_collision_spheres".to_owned(),
            ConfigValue::Map(
                extra
                    .iter()
                    .map(|(link, count)| (link.clone(), ConfigValue::Integer(*count as i64)))
                    .collect(),
            ),
        ));
    }
    if !cfg.extra_links.is_empty() {
        entries.push((
            "extra_links".to_owned(),
            ConfigValue::Map(
                cfg.extra_links
                    .iter()
                    .map(|(name, link)| (name.clone(), extra_link_value(link)))
                    .collect(),
            ),
        ));
    }
    if let Some(locks) = &cfg.lock_joints {
        entries.push((
            "lock_joints".to_owned(),
            ConfigValue::Map(
                locks
                    .iter()
                    .map(|(joint, value)| (joint.clone(), float_value(*value)))
                    .collect(),
            ),
        ));
    }
    if !cfg.mesh_link_names.is_empty() {
        entries.push((
            "mesh_link_names".to_owned(),
            string_list(&cfg.mesh_link_names),
        ));
    }
    if let Some(buffer) = &cfg.self_collision_buffer {
        entries.push((
            "self_collision_buffer".to_owned(),
            ConfigValue::Map(
                buffer
                    .iter()
                    .map(|(link, value)| (link.clone(), float_value(*value)))
                    .collect(),
            ),
        ));
    }
    if let Some(ignore) = &cfg.self_collision_ignore {
        entries.push((
            "self_collision_ignore".to_owned(),
            ConfigValue::Map(
                ignore
                    .iter()
                    .map(|(link, links)| (link.clone(), string_list(links)))
                    .collect(),
            ),
        ));
    }
    if let Some(path) = &cfg.urdf_path {
        entries.push(("urdf_path".to_owned(), ConfigValue::String(path.clone())));
    }
    if let Some(flag) = cfg.use_global_cumul {
        entries.push(("use_global_cumul".to_owned(), ConfigValue::Bool(flag)));
    }
    if let Some(flag) = cfg.add_object_link {
        entries.push(("add_object_link".to_owned(), ConfigValue::Bool(flag)));
    }
    if let Some(debug) = &cfg.debug {
        entries.push(("debug".to_owned(), debug.clone()));
    }
    if let Some(path) = &cfg.external_asset_path {
        entries.push((
            "external_asset_path".to_owned(),
            ConfigValue::String(path.clone()),
        ));
    }
    if let Some(path) = &cfg.external_robot_configs_path {
        entries.push((
            "external_robot_configs_path".to_owned(),
            ConfigValue::String(path.clone()),
        ));
    }
    if let Some(flag) = cfg.load_meshes {
        entries.push(("load_meshes".to_owned(), ConfigValue::Bool(flag)));
    }
    if let Some(flag) = cfg.use_external_assets {
        entries.push(("use_external_assets".to_owned(), ConfigValue::Bool(flag)));
    }
    if let Some(flag) = cfg.load_tool_frames_with_mesh {
        entries.push((
            "load_tool_frames_with_mesh".to_owned(),
            ConfigValue::Bool(flag),
        ));
    }
    ConfigValue::Map(entries)
}

/// Render a kinematics configuration as an XRDF document value.
///
/// Mirrors `convert_curobo_to_xrdf`: `format: xrdf`, collision geometry named
/// `geometry_name`, self-collision ignore/buffer sections, tool frames, active
/// c-space joint limits, default joint positions, and base/extra-link modifiers.
pub fn xrdf_config_value(cfg: &KinematicsCfg, geometry_name: &str) -> ConfigValue {
    let mut entries: Vec<(String, ConfigValue)> = vec![
        ("format".to_owned(), ConfigValue::String("xrdf".to_owned())),
        ("format_version".to_owned(), float_value(1.0)),
        ("tool_frames".to_owned(), string_list(&cfg.tool_frames)),
    ];
    let mut modifiers = vec![ConfigValue::Map(vec![(
        "set_base_frame".to_owned(),
        ConfigValue::String(cfg.base_link.clone()),
    )])];
    for (name, link) in &cfg.extra_links {
        let frame_name = if link.link_name.is_empty() {
            name.clone()
        } else {
            link.link_name.clone()
        };
        let transform = ConfigValue::Map(vec![
            (
                "position".to_owned(),
                float_list(&link.fixed_transform[..3]),
            ),
            (
                "orientation".to_owned(),
                ConfigValue::Map(vec![
                    ("w".to_owned(), float_value(link.fixed_transform[3])),
                    ("xyz".to_owned(), float_list(&link.fixed_transform[4..7])),
                ]),
            ),
        ]);
        let frame = ConfigValue::Map(vec![
            ("frame_name".to_owned(), ConfigValue::String(frame_name)),
            (
                "parent_frame_name".to_owned(),
                ConfigValue::String(link.parent_link_name.clone()),
            ),
            (
                "joint_name".to_owned(),
                ConfigValue::String(link.joint_name.clone()),
            ),
            (
                "joint_type".to_owned(),
                ConfigValue::String(link.joint_type.name().to_owned()),
            ),
            ("fixed_transform".to_owned(), transform),
        ]);
        modifiers.push(ConfigValue::Map(vec![("add_frame".to_owned(), frame)]));
    }
    entries.push(("modifiers".to_owned(), ConfigValue::List(modifiers)));

    let mut spheres = Vec::new();
    if let Some(items) = &cfg.collision_spheres {
        for (link, link_spheres) in items {
            spheres.push((
                link.clone(),
                ConfigValue::List(link_spheres.iter().map(sphere_value).collect()),
            ));
        }
    }
    entries.push((
        "geometry".to_owned(),
        ConfigValue::Map(vec![(
            geometry_name.to_owned(),
            ConfigValue::Map(vec![("spheres".to_owned(), ConfigValue::Map(spheres))]),
        )]),
    ));
    entries.push((
        "collision".to_owned(),
        ConfigValue::Map(vec![
            (
                "geometry".to_owned(),
                ConfigValue::String(geometry_name.to_owned()),
            ),
            (
                "buffer_distance".to_owned(),
                cfg.collision_sphere_buffer
                    .as_ref()
                    .map(sphere_buffer_value)
                    .unwrap_or(ConfigValue::Float(0.0)),
            ),
        ]),
    ));
    entries.push((
        "self_collision".to_owned(),
        ConfigValue::Map(vec![
            (
                "geometry".to_owned(),
                ConfigValue::String(geometry_name.to_owned()),
            ),
            (
                "ignore".to_owned(),
                ConfigValue::Map(
                    cfg.self_collision_ignore
                        .iter()
                        .flatten()
                        .map(|(link, links)| (link.clone(), string_list(links)))
                        .collect(),
                ),
            ),
            (
                "buffer_distance".to_owned(),
                ConfigValue::Map(
                    cfg.self_collision_buffer
                        .iter()
                        .flatten()
                        .map(|(link, value)| (link.clone(), float_value(*value)))
                        .collect(),
                ),
            ),
        ]),
    ));

    let XrdfCspace {
        active_joints,
        defaults,
        acceleration,
        jerk,
    } = xrdf_cspace(cfg);
    entries.push((
        "cspace".to_owned(),
        ConfigValue::Map(vec![
            ("joint_names".to_owned(), string_list(&active_joints)),
            ("acceleration_limits".to_owned(), float_list(&acceleration)),
            ("jerk_limits".to_owned(), float_list(&jerk)),
        ]),
    ));
    entries.push((
        "default_joint_positions".to_owned(),
        ConfigValue::Map(defaults),
    ));
    ConfigValue::Map(entries)
}

/// Write a robot configuration as cuRobo robot YAML.
///
/// The document has a single `kinematics` root key, matching
/// `RobotBuilder.save`, and parses back through [`crate::RobotCfg::from_file`].
/// Missing parent directories are created.
///
/// # Errors
///
/// Returns [`ModelError::Config`] with [`ConfigError::Io`] when the file cannot
/// be written.
pub fn write_robot_yaml(
    cfg: &KinematicsCfg,
    output_path: impl AsRef<Path>,
    include_cspace: bool,
) -> Result<(), ModelError> {
    let value = ConfigValue::Map(vec![(
        "kinematics".to_owned(),
        kinematics_config_value(cfg, include_cspace),
    )]);
    write_yaml_value(&value, output_path.as_ref())
}

/// Write a robot configuration as an XRDF document.
///
/// The document parses back through [`crate::XrdfCfg::from_file`] using the
/// same geometry name. Missing parent directories are created.
///
/// # Errors
///
/// Returns [`ModelError::Config`] with [`ConfigError::Io`] when the file cannot
/// be written.
pub fn write_robot_xrdf(
    cfg: &KinematicsCfg,
    output_path: impl AsRef<Path>,
    geometry_name: &str,
) -> Result<(), ModelError> {
    let value = xrdf_config_value(cfg, geometry_name);
    write_yaml_value(&value, output_path.as_ref())
}

fn write_yaml_value(value: &ConfigValue, path: &Path) -> Result<(), ModelError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|error| {
            ModelError::Config(ConfigError::Io {
                path: parent.display().to_string(),
                message: error.to_string(),
            })
        })?;
    }
    write_config_file(value, path).map_err(|error| match error {
        curobo_core::ConfigError::Io { path, message } => {
            ModelError::Config(ConfigError::Io { path, message })
        }
        curobo_core::ConfigError::Parse { path, message } => {
            ModelError::Config(ConfigError::Yaml { path, message })
        }
    })
}

fn float_value(value: f32) -> ConfigValue {
    ConfigValue::Float(value)
}

fn float_list(values: &[f32]) -> ConfigValue {
    ConfigValue::List(
        values
            .iter()
            .map(|value| ConfigValue::Float(*value))
            .collect(),
    )
}

fn string_list(values: &[String]) -> ConfigValue {
    ConfigValue::List(
        values
            .iter()
            .map(|value| ConfigValue::String(value.clone()))
            .collect(),
    )
}

fn sphere_value(sphere: &CollisionSphere) -> ConfigValue {
    ConfigValue::Map(vec![
        ("center".to_owned(), float_list(&sphere.center)),
        ("radius".to_owned(), float_value(sphere.radius)),
    ])
}

fn sphere_buffer_value(buffer: &SphereBuffer) -> ConfigValue {
    match buffer {
        SphereBuffer::Scalar(value) => ConfigValue::Float(*value),
        SphereBuffer::PerLink(values) => ConfigValue::Map(
            values
                .iter()
                .map(|(link, value)| (link.clone(), float_value(*value)))
                .collect(),
        ),
    }
}

fn scalar_or_vec_value(value: &ScalarOrVec) -> ConfigValue {
    match value {
        ScalarOrVec::Scalar(number) => ConfigValue::Float(*number),
        ScalarOrVec::Vec(values) => float_list(values),
    }
}

fn cspace_value(cspace: &CSpaceCfg) -> ConfigValue {
    let mut entries = vec![("joint_names".to_owned(), string_list(&cspace.joint_names))];
    if let Some(values) = &cspace.default_joint_position {
        entries.push(("default_joint_position".to_owned(), float_list(values)));
    }
    if let Some(values) = &cspace.null_space_weight {
        entries.push(("null_space_weight".to_owned(), float_list(values)));
    }
    if let Some(values) = &cspace.cspace_distance_weight {
        entries.push(("cspace_distance_weight".to_owned(), float_list(values)));
    }
    if let Some(values) = &cspace.null_space_maximum_distance {
        entries.push(("null_space_maximum_distance".to_owned(), float_list(values)));
    }
    for (key, value) in [
        ("max_acceleration", &cspace.max_acceleration),
        ("max_jerk", &cspace.max_jerk),
        ("velocity_scale", &cspace.velocity_scale),
        ("acceleration_scale", &cspace.acceleration_scale),
        ("jerk_scale", &cspace.jerk_scale),
        ("position_limit_clip", &cspace.position_limit_clip),
    ] {
        if let Some(value) = value {
            entries.push((key.to_owned(), scalar_or_vec_value(value)));
        }
    }
    ConfigValue::Map(entries)
}

fn extra_link_value(link: &crate::robot::ExtraLink) -> ConfigValue {
    let mut entries = vec![
        (
            "link_name".to_owned(),
            ConfigValue::String(link.link_name.clone()),
        ),
        (
            "joint_name".to_owned(),
            ConfigValue::String(link.joint_name.clone()),
        ),
        (
            "joint_type".to_owned(),
            ConfigValue::String(link.joint_type.name().to_owned()),
        ),
        (
            "parent_link_name".to_owned(),
            ConfigValue::String(link.parent_link_name.clone()),
        ),
        (
            "fixed_transform".to_owned(),
            float_list(&link.fixed_transform),
        ),
    ];
    if let Some(child) = &link.child_link_name {
        entries.push((
            "child_link_name".to_owned(),
            ConfigValue::String(child.clone()),
        ));
    }
    if let Some(limits) = link.joint_limits {
        entries.push(("joint_limits".to_owned(), float_list(&limits)));
    }
    if let Some(limits) = link.joint_velocity_limits {
        entries.push(("joint_velocity_limits".to_owned(), float_list(&limits)));
    }
    if let Some(mimic) = &link.mimic_joint_name {
        entries.push((
            "mimic_joint_name".to_owned(),
            ConfigValue::String(mimic.clone()),
        ));
    }
    ConfigValue::Map(entries)
}

struct XrdfCspace {
    active_joints: Vec<String>,
    defaults: Vec<(String, ConfigValue)>,
    acceleration: Vec<f32>,
    jerk: Vec<f32>,
}

fn xrdf_cspace(cfg: &KinematicsCfg) -> XrdfCspace {
    let Some(cspace) = &cfg.cspace else {
        return XrdfCspace {
            active_joints: Vec::new(),
            defaults: Vec::new(),
            acceleration: Vec::new(),
            jerk: Vec::new(),
        };
    };
    let defaults = cspace.default_position();
    let locked: Vec<&str> = cfg
        .lock_joints
        .iter()
        .flatten()
        .map(|(joint, _)| joint.as_str())
        .collect();
    let active: Vec<String> = cspace
        .joint_names
        .iter()
        .filter(|name| !locked.contains(&name.as_str()))
        .cloned()
        .collect();
    let default_entries = cspace
        .joint_names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let value = defaults
                .get(index)
                .copied()
                .or_else(|| {
                    cfg.lock_joints
                        .iter()
                        .flatten()
                        .find(|(joint, _)| joint == name)
                        .map(|(_, value)| *value)
                })
                .unwrap_or(0.0);
            (name.clone(), float_value(value))
        })
        .collect();
    let index_of = |name: &str| cspace.joint_names.iter().position(|joint| joint == name);
    let acceleration = xrdf_limits(&active, &index_of, cspace.max_acceleration.as_ref(), 10.0);
    let jerk = xrdf_limits(&active, &index_of, cspace.max_jerk.as_ref(), 500.0);
    XrdfCspace {
        active_joints: active,
        defaults: default_entries,
        acceleration,
        jerk,
    }
}

fn xrdf_limits(
    active: &[String],
    index_of: &impl Fn(&str) -> Option<usize>,
    limits: Option<&ScalarOrVec>,
    fallback: f32,
) -> Vec<f32> {
    match limits {
        None => vec![fallback; active.len()],
        Some(ScalarOrVec::Scalar(value)) => vec![*value; active.len()],
        Some(ScalarOrVec::Vec(values)) => {
            let replacement = if values.is_empty() {
                0.0
            } else {
                values.iter().copied().fold(f32::MIN, f32::max)
            };
            active
                .iter()
                .map(|name| {
                    index_of(name)
                        .and_then(|index| values.get(index).copied())
                        .unwrap_or(replacement)
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod authoring_tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
    }

    fn robots_dir() -> PathBuf {
        root().join("curobo/content/configs/robot")
    }

    fn assets_dir() -> PathBuf {
        root().join("curobo/content/assets")
    }

    fn temp_path(case: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "curobo-authoring-unit-{}-{case}",
            std::process::id()
        ))
    }

    #[test]
    fn franka_config_round_trips_through_yaml_and_xrdf() {
        let (_, mut builder) =
            RobotBuilder::from_config(robots_dir().join("franka.yml"), assets_dir())
                .expect("franka config loads");
        let built = builder.build_config().expect("franka config builds");
        assert_eq!(built.base_link, "panda_link0");
        assert_eq!(built.tool_frames, ["panda_hand"]);
        assert!(built.collision_spheres.is_some());
        assert!(builder.num_spheres() > 0);
        let urdf_path = built.urdf_path.clone().expect("urdf path");
        let urdf = UrdfModel::from_file(assets_dir().join(&urdf_path)).expect("urdf loads");
        let model = KinematicsModel::from_config(&built, &urdf).expect("model builds");

        let yaml_path = temp_path("franka.yml");
        write_robot_yaml(&built, &yaml_path, true).expect("yaml writes");
        let loaded = RobotCfg::from_file(&yaml_path).expect("saved yaml reloads");
        assert_eq!(
            loaded.kinematics, built,
            "saved yaml parses to the same kinematics configuration"
        );
        let reloaded_model =
            KinematicsModel::from_config(&loaded.kinematics, &urdf).expect("reloaded model builds");
        assert_eq!(reloaded_model, model);

        let (_, mut reloaded) =
            RobotBuilder::from_config(&yaml_path, assets_dir()).expect("saved yaml loads");
        let rebuilt = reloaded.build_config().expect("reloaded config builds");
        assert_eq!(rebuilt, built);
        let second_path = temp_path("franka-second.yml");
        write_robot_yaml(&rebuilt, &second_path, true).expect("second yaml writes");
        let first_text = std::fs::read_to_string(&yaml_path).expect("first yaml reads");
        let second_text = std::fs::read_to_string(&second_path).expect("second yaml reads");
        assert_eq!(
            first_text, second_text,
            "save/reload/save is byte-identical"
        );

        let xrdf_path = temp_path("franka.xrdf");
        write_robot_xrdf(&built, &xrdf_path, "collision_model").expect("xrdf writes");
        let xrdf = crate::XrdfCfg::from_file(&xrdf_path).expect("xrdf parses");
        assert_eq!(xrdf.tool_frames, built.tool_frames);
        assert_eq!(xrdf.collision_link_names, built.collision_link_names);
        let debugger = RobotDebugger::from_xrdf(
            &xrdf_path,
            Some(&assets_dir().join(&urdf_path)),
            assets_dir(),
        )
        .expect("debugger loads from xrdf");
        assert_eq!(debugger.model().tool_frames(), built.tool_frames.as_slice());
        assert_eq!(debugger.model().spheres(), model.spheres());
        assert_eq!(
            debugger.default_joint_position().len(),
            debugger.model().dof()
        );
        let stats = debugger.collision_matrix_stats();
        assert_eq!(
            stats.checked_pairs + stats.ignored_pairs,
            stats.total_possible_pairs
        );
        for path in [yaml_path, second_path, xrdf_path] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn ignore_edits_validate_links_and_sphere_edits_replace() {
        let (_, mut builder) =
            RobotBuilder::from_config(robots_dir().join("franka.yml"), assets_dir())
                .expect("franka config loads");
        let added = builder
            .add_collision_ignore("panda_link0", &["panda_link7".to_owned()])
            .expect("known link pair adds");
        assert_eq!(added, 1);
        assert!(
            builder
                .collision_matrix()
                .expect("matrix present")
                .iter()
                .any(|(link, links)| link == "panda_link0"
                    && links.contains(&"panda_link7".to_owned()))
        );
        let added_again = builder
            .add_collision_ignore("panda_link0", &["panda_link7".to_owned()])
            .expect("duplicate add is accepted");
        assert_eq!(added_again, 0);
        let removed = builder
            .remove_collision_ignore("panda_link0", &["panda_link7".to_owned()])
            .expect("removal succeeds");
        assert_eq!(removed, 1);

        let error = builder
            .add_collision_ignore("panda_link0", &["not_a_link".to_owned()])
            .expect_err("unknown link is rejected");
        match error {
            ModelError::Config(ConfigError::InvalidValue { path, message }) => {
                assert_eq!(path, "self_collision_ignore");
                assert!(message.contains("not_a_link"), "{message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let error = builder
            .add_collision_ignore("panda_link0", &["panda_link0".to_owned()])
            .expect_err("self ignore is rejected");
        assert!(matches!(
            error,
            ModelError::Config(ConfigError::InvalidValue { .. })
        ));
        let error = builder
            .add_collision_ignore("not_a_link", &["panda_link1".to_owned()])
            .expect_err("unknown owner link is rejected");
        assert!(matches!(
            error,
            ModelError::Config(ConfigError::InvalidValue { .. })
        ));

        let before = builder.num_spheres();
        let hand_before = builder
            .collision_spheres()
            .expect("spheres loaded")
            .iter()
            .find(|(link, _)| link == "panda_hand")
            .expect("hand has spheres")
            .1
            .len();
        let replacement = vec![CollisionSphere {
            center: [0.0, 0.0, 0.1],
            radius: 0.04,
        }];
        builder
            .set_link_spheres("panda_hand", replacement.clone())
            .expect("known link sphere edit");
        assert_eq!(
            builder.num_spheres(),
            before - hand_before + replacement.len()
        );
        let metrics = LinkFitMetrics {
            num_spheres: 1,
            coverage: 0.5,
            ..LinkFitMetrics::default()
        };
        builder.record_link_metrics("panda_hand", metrics);
        assert_eq!(
            builder.link_metrics(),
            &[("panda_hand".to_owned(), metrics)]
        );
        let error = builder
            .set_link_spheres("not_a_link", Vec::new())
            .expect_err("unknown link sphere edit is rejected");
        assert!(matches!(
            error,
            ModelError::Config(ConfigError::InvalidValue { .. })
        ));
    }

    #[test]
    fn collision_check_detects_overlap_and_reports_links() {
        let (_, builder) = RobotBuilder::from_config(robots_dir().join("franka.yml"), assets_dir())
            .expect("franka config loads");
        let mut cfg = RobotCfg::from_file(robots_dir().join("franka.yml"))
            .expect("franka yaml loads")
            .kinematics;
        cfg.collision_link_names = builder.collision_link_names();
        let urdf = UrdfModel::from_file(assets_dir().join(cfg.urdf_path.clone().unwrap()))
            .expect("urdf loads");
        let model = KinematicsModel::from_config(&cfg, &urdf).expect("model builds");
        let debugger = RobotDebugger::new(model.clone());
        let separated: Vec<[f32; 4]> = (0..model.spheres().len())
            .map(|index| [index as f32 * 10.0, 0.0, 0.0, 0.001])
            .collect();
        let clear = debugger
            .check_collision_spheres(&separated)
            .expect("separated spheres check");
        assert!(!clear.has_collision);
        assert_eq!(clear.num_colliding_pairs, 0);
        assert_eq!(clear.max_penetration, 0.0);

        let pair = model.self_collision_pairs()[0];
        let first = pair[0] as usize;
        let second = pair[1] as usize;
        let first_link = model.spheres()[first].link;
        let second_link = model.spheres()[second].link;
        let mut overlapping = separated;
        overlapping[first] = [0.0, 0.0, 0.0, 0.05];
        overlapping[second] = [0.0, 0.0, 0.0, 0.05];
        let hit = debugger
            .check_collision_spheres(&overlapping)
            .expect("overlapping spheres check");
        assert!(hit.has_collision);
        assert!(hit.num_colliding_pairs >= 1);
        assert!(hit.max_penetration > 0.0);
        let expected = (
            model.links()[first_link].name.clone(),
            model.links()[second_link].name.clone(),
        );
        assert!(
            hit.colliding_pairs.contains(&expected),
            "colliding pairs {:?} include {expected:?}",
            hit.colliding_pairs
        );
        assert!(
            hit.distances
                .iter()
                .any(|(pair, value)| *pair == expected && *value > 0.0)
        );
        let error = debugger
            .check_collision_spheres(&overlapping[..1])
            .expect_err("sphere count mismatch is rejected");
        assert!(matches!(
            error,
            ModelError::Config(ConfigError::InvalidValue { .. })
        ));
        let stats = debugger.collision_matrix_stats();
        assert_eq!(stats.num_spheres, model.spheres().len());
        assert_eq!(
            stats.total_possible_pairs,
            model.spheres().len() * (model.spheres().len() - 1) / 2
        );
        assert_eq!(stats.checked_pairs, model.self_collision_pairs().len());
        assert_eq!(
            stats.checked_pairs + stats.ignored_pairs,
            stats.total_possible_pairs
        );
        assert!(stats.collision_links > 0);
    }

    #[test]
    fn debugger_from_yaml_reports_default_joints_and_rejects_missing_urdf() {
        let debugger =
            RobotDebugger::from_robot_file(robots_dir().join("franka.yml"), assets_dir())
                .expect("franka debugger loads");
        assert!(debugger.config().is_some());
        assert!(debugger.config_path().is_some());
        assert_eq!(
            debugger.default_joint_position(),
            vec![0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
        );
        let error = RobotDebugger::from_robot_file(temp_path("missing-config.yml"), assets_dir())
            .expect_err("missing config fails");
        assert!(matches!(error, ModelError::Config(ConfigError::Io { .. })));

        let xrdf_path = temp_path("missing-urdf.xrdf");
        let (_, mut builder) =
            RobotBuilder::from_config(robots_dir().join("franka.yml"), assets_dir())
                .expect("franka config loads");
        let built = builder.build_config().expect("franka config builds");
        write_robot_xrdf(&built, &xrdf_path, "collision_model").expect("xrdf writes");
        let error = RobotDebugger::from_xrdf(&xrdf_path, None, assets_dir())
            .expect_err("xrdf without urdf path is rejected");
        assert!(matches!(error, ModelError::MissingUrdfPath));
        let _ = std::fs::remove_file(xrdf_path);
    }
}
