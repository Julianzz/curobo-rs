// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! XRDF-to-cuRobo conversion.
//!
//! The XRDF format stores collision geometry, tool frames, and configuration
//! space in a compact document and delegates the joint tree to a URDF. The
//! conversion mirrors `curobo._src.util.xrdf_util.convert_xrdf_to_curobo`.

use crate::error::ConfigError;
use crate::robot::{
    CSpaceCfg, CollisionSphere, DynamicsCfg, ExtraLink, KinematicsCfg, ScalarOrVec, SphereBuffer,
};
use crate::urdf::{CuroboJointType, UrdfModel};
use crate::value::{Document, Node};

/// A parsed XRDF document.
#[derive(Clone, Debug, PartialEq)]
pub struct XrdfCfg {
    /// Format version.
    pub format_version: f32,
    /// Base link from a `set_base_frame` modifier, if any.
    pub base_link: Option<String>,
    /// Collision spheres.
    pub collision_spheres: Option<Vec<(String, Vec<CollisionSphere>)>>,
    /// Collision-sphere padding.
    pub collision_sphere_buffer: Option<SphereBuffer>,
    /// Links that carry collision spheres.
    pub collision_link_names: Vec<String>,
    /// Self-collision padding per link.
    pub self_collision_buffer: Option<Vec<(String, f32)>>,
    /// Self-collision ignore pairs.
    pub self_collision_ignore: Option<Vec<(String, Vec<String>)>>,
    /// Tool frames.
    pub tool_frames: Vec<String>,
    /// Extra links from `add_frame` modifiers.
    pub extra_links: Vec<(String, ExtraLink)>,
    /// Active joint names in XRDF order.
    pub active_joint_names: Vec<String>,
    /// Default joint positions keyed by joint name.
    pub default_joint_positions: Vec<(String, f32)>,
    /// Acceleration limits, one per active joint.
    pub acceleration_limits: Vec<f32>,
    /// Jerk limits, one per active joint.
    pub jerk_limits: Vec<f32>,
    /// Optional dynamics section.
    pub dynamics: Option<DynamicsCfg>,
}

impl XrdfCfg {
    /// Parse an XRDF document.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for malformed YAML, a missing or unknown
    /// section, mismatched collision geometry names, or a missing URDF.
    pub fn parse(text: &str, path: &str) -> Result<Self, ConfigError> {
        let document = Document::parse(text, path)?;
        Self::from_node(&document.root(), path)
    }

    /// Read and parse an XRDF file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, or the same
    /// failures as [`XrdfCfg::parse`].
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, ConfigError> {
        let display = path.as_ref().display().to_string();
        let text = std::fs::read_to_string(path.as_ref()).map_err(|error| ConfigError::Io {
            path: display.clone(),
            message: error.to_string(),
        })?;
        Self::parse(&text, &display)
    }

    fn from_node(root: &Node<'_>, path: &str) -> Result<Self, ConfigError> {
        let format = root.require("format")?.str()?;
        if format != "xrdf" {
            return Err(ConfigError::InvalidValue {
                path: root.child_path("format"),
                message: format!("expected \"xrdf\", got \"{format}\""),
            });
        }
        let format_version = root.require("format_version")?.f32()?;
        let mut base_link = None;
        let mut extra_links = Vec::new();
        if let Some(modifiers) = root.get("modifiers")?
            && !modifiers.is_null()
        {
            for modifier in modifiers.values()? {
                let entries = modifier.entries()?;
                if entries.len() != 1 {
                    return Err(ConfigError::InvalidValue {
                        path: modifier.path().to_owned(),
                        message: "each modifier must have exactly one key".to_owned(),
                    });
                }
                let (kind, value) = &entries[0];
                match kind.as_str() {
                    "set_base_frame" => base_link = Some(value.str()?.to_owned()),
                    "add_frame" => {
                        let frame = value;
                        let frame_name = frame.require("frame_name")?.str()?.to_owned();
                        let transform = frame.require("fixed_transform")?;
                        let position = transform.require("position")?.floats_n::<3>()?;
                        let orientation = transform.require("orientation")?;
                        let w = orientation.require("w")?.f32()?;
                        let xyz = orientation.require("xyz")?.floats_n::<3>()?;
                        let joint_type = frame.require("joint_type")?.str()?;
                        extra_links.push((
                            frame_name.clone(),
                            ExtraLink {
                                link_name: frame_name,
                                joint_name: frame.require("joint_name")?.str()?.to_owned(),
                                joint_type: CuroboJointType::parse(joint_type, path)?,
                                parent_link_name: frame
                                    .require("parent_frame_name")?
                                    .str()?
                                    .to_owned(),
                                child_link_name: None,
                                fixed_transform: [
                                    position[0],
                                    position[1],
                                    position[2],
                                    w,
                                    xyz[0],
                                    xyz[1],
                                    xyz[2],
                                ],
                                joint_limits: None,
                                joint_velocity_limits: None,
                                mimic_joint_name: None,
                            },
                        ));
                    }
                    _ => {}
                }
            }
        }
        let mut collision_spheres = None;
        let mut collision_sphere_buffer = None;
        let mut collision_link_names = Vec::new();
        let mut self_collision_buffer = None;
        let mut self_collision_ignore = None;
        if let Some(collision) = root.get("collision")? {
            let geometry_name = collision.require("geometry")?.str()?;
            let geometry = root.require("geometry")?.require(geometry_name)?;
            let spheres = geometry.require("spheres")?;
            let mut parsed = Vec::new();
            for (link, spheres) in spheres.entries()? {
                let mut link_spheres = Vec::new();
                for sphere in spheres.values()? {
                    link_spheres.push(CollisionSphere {
                        center: sphere.require("center")?.floats_n::<3>()?,
                        radius: sphere.require("radius")?.f32()?,
                    });
                }
                collision_link_names.push(link.clone());
                parsed.push((link, link_spheres));
            }
            collision_spheres = Some(parsed);
            collision_sphere_buffer = match collision.get("buffer_distance")? {
                None => Some(SphereBuffer::Scalar(0.0)),
                Some(node) if node.is_null() => Some(SphereBuffer::Scalar(0.0)),
                Some(node) if node.value().as_hash().is_some() => Some(SphereBuffer::PerLink(
                    node.entries()?
                        .into_iter()
                        .map(|(link, value)| Ok((link, value.f32()?)))
                        .collect::<Result<_, ConfigError>>()?,
                )),
                Some(node) => Some(SphereBuffer::Scalar(node.f32()?)),
            };
            let self_collision = root.require("self_collision")?;
            let self_geometry = self_collision.require("geometry")?.str()?;
            if self_geometry != geometry_name {
                return Err(ConfigError::InvalidValue {
                    path: self_collision.child_path("geometry"),
                    message: "self_collision geometry does not match collision geometry".to_owned(),
                });
            }
            self_collision_buffer = match self_collision.get("buffer_distance")? {
                None => Some(Vec::new()),
                Some(node) if node.is_null() => Some(Vec::new()),
                Some(node) => Some(
                    node.entries()?
                        .into_iter()
                        .map(|(link, value)| Ok((link, value.f32()?)))
                        .collect::<Result<_, ConfigError>>()?,
                ),
            };
            self_collision_ignore = match self_collision.get("ignore")? {
                None => Some(Vec::new()),
                Some(node) if node.is_null() => Some(Vec::new()),
                Some(node) => Some(
                    node.entries()?
                        .into_iter()
                        .map(|(link, ignored)| Ok((link, ignored.strings()?)))
                        .collect::<Result<_, ConfigError>>()?,
                ),
            };
        }
        let tool_frames = root.require("tool_frames")?.strings()?;
        let cspace = root.require("cspace")?;
        let active_joint_names = cspace.require("joint_names")?.strings()?;
        let acceleration_limits = cspace.require("acceleration_limits")?.floats()?;
        let jerk_limits = cspace.require("jerk_limits")?.floats()?;
        let default_joint_positions = root
            .require("default_joint_positions")?
            .entries()?
            .into_iter()
            .map(|(joint, value)| Ok((joint, value.f32()?)))
            .collect::<Result<Vec<_>, ConfigError>>()?;
        let dynamics = match root.get("dynamics")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => Some(DynamicsCfg {
                neural_inverse_dynamics_state_dict: node
                    .opt_str("neural_inverse_dynamics_state_dict")?
                    .map(str::to_owned),
                payload_joint: node.opt_str("payload_joint")?.map(str::to_owned),
                payload_mass_range: node
                    .get("payload_mass_range")?
                    .map(|node| node.floats_n::<2>())
                    .transpose()?,
            }),
        };
        Ok(Self {
            format_version,
            base_link,
            collision_spheres,
            collision_sphere_buffer,
            collision_link_names,
            self_collision_buffer,
            self_collision_ignore,
            tool_frames,
            extra_links,
            active_joint_names,
            default_joint_positions,
            acceleration_limits,
            jerk_limits,
            dynamics,
        })
    }

    /// Convert to a `robot_cfg.kinematics` configuration for `urdf`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::LengthMismatch`] when a limit array does not
    /// match the active-joint list.
    pub fn to_kinematics(
        &self,
        urdf: &UrdfModel,
        urdf_path: &str,
    ) -> Result<KinematicsCfg, ConfigError> {
        let active = &self.active_joint_names;
        if self.acceleration_limits.len() != active.len() {
            return Err(ConfigError::LengthMismatch {
                what: "cspace.acceleration_limits",
                expected_name: "cspace.joint_names",
                expected: active.len(),
                got: self.acceleration_limits.len(),
            });
        }
        if self.jerk_limits.len() != active.len() {
            return Err(ConfigError::LengthMismatch {
                what: "cspace.jerk_limits",
                expected_name: "cspace.joint_names",
                expected: active.len(),
                got: self.jerk_limits.len(),
            });
        }
        let defaults: Vec<(String, f32)> = self.default_joint_positions.clone();
        let lookup = |joint: &str| -> f32 {
            defaults
                .iter()
                .find(|(name, _)| name == joint)
                .map(|(_, value)| *value)
                .unwrap_or(0.0)
        };
        let active_positions: Vec<f32> = active.iter().map(|joint| lookup(joint)).collect();
        let locked: Vec<(String, f32)> = urdf
            .actuated_joint_names
            .iter()
            .filter(|joint| !active.iter().any(|active| active == *joint))
            .map(|joint| (joint.clone(), lookup(joint)))
            .collect();
        let max_acceleration = self
            .acceleration_limits
            .iter()
            .copied()
            .fold(f32::MIN, f32::max);
        let max_jerk = self.jerk_limits.iter().copied().fold(f32::MIN, f32::max);
        let mut joint_names = active.clone();
        joint_names.extend(locked.iter().map(|(joint, _)| joint.clone()));
        let mut default_joint_position = active_positions;
        default_joint_position.extend(locked.iter().map(|(_, value)| *value));
        let mut acceleration_limits = self.acceleration_limits.clone();
        acceleration_limits.resize(joint_names.len(), max_acceleration);
        let mut jerk_limits = self.jerk_limits.clone();
        jerk_limits.resize(joint_names.len(), max_jerk);
        Ok(KinematicsCfg {
            format_version: None,
            grasp_contact_link_names: None,
            asset_root_path: None,
            base_link: self
                .base_link
                .clone()
                .unwrap_or_else(|| urdf.root_link.clone()),
            collision_link_names: self.collision_link_names.clone(),
            collision_sphere_buffer: self.collision_sphere_buffer.clone(),
            collision_spheres: self.collision_spheres.clone(),
            cspace: Some(CSpaceCfg {
                joint_names: joint_names.clone(),
                default_joint_position: Some(default_joint_position),
                null_space_weight: Some(vec![1.0; joint_names.len()]),
                cspace_distance_weight: Some(vec![1.0; joint_names.len()]),
                null_space_maximum_distance: None,
                max_acceleration: Some(ScalarOrVec::Vec(acceleration_limits)),
                max_jerk: Some(ScalarOrVec::Vec(jerk_limits)),
                velocity_scale: None,
                acceleration_scale: None,
                jerk_scale: None,
                position_limit_clip: None,
            }),
            tool_frames: self.tool_frames.clone(),
            extra_collision_spheres: None,
            extra_links: self.extra_links.clone(),
            lock_joints: Some(locked),
            mesh_link_names: Vec::new(),
            self_collision_buffer: self.self_collision_buffer.clone(),
            self_collision_ignore: self.self_collision_ignore.clone(),
            urdf_path: Some(urdf_path.to_owned()),
            use_global_cumul: None,
            add_object_link: None,
            debug: None,
            external_asset_path: None,
            external_robot_configs_path: None,
            load_meshes: None,
            use_external_assets: None,
            load_tool_frames_with_mesh: None,
        })
    }
}
