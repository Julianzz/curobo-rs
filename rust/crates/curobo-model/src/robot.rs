// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `robot_cfg.kinematics` configuration parsing.

use crate::error::ConfigError;
use crate::urdf::CuroboJointType;
use crate::value::{ConfigValue, Document, Node};

const KINEMATICS_KEYS: &[&str] = &[
    "format_version",
    "grasp_contact_link_names",
    "asset_root_path",
    "base_link",
    "collision_link_names",
    "collision_sphere_buffer",
    "collision_spheres",
    "cspace",
    "tool_frames",
    "extra_collision_spheres",
    "extra_links",
    "lock_joints",
    "mesh_link_names",
    "self_collision_buffer",
    "self_collision_ignore",
    "urdf_path",
    "use_global_cumul",
    "add_object_link",
    "debug",
    "external_asset_path",
    "external_robot_configs_path",
    "load_meshes",
    "use_external_assets",
    "load_tool_frames_with_mesh",
];

const CSPACE_KEYS: &[&str] = &[
    "joint_names",
    "default_joint_position",
    "null_space_weight",
    "cspace_distance_weight",
    "null_space_maximum_distance",
    "max_acceleration",
    "max_jerk",
    "velocity_scale",
    "acceleration_scale",
    "jerk_scale",
    "position_limit_clip",
];

const EXTRA_LINK_KEYS: &[&str] = &[
    "link_name",
    "joint_name",
    "joint_type",
    "parent_link_name",
    "child_link_name",
    "fixed_transform",
    "joint_limits",
    "joint_velocity_limits",
    "mimic_joint_name",
];

/// A value that cuRobo accepts either as one scalar or as one entry per joint.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarOrVec {
    /// One value broadcast to every joint.
    Scalar(f32),
    /// One value per joint.
    Vec(Vec<f32>),
}

impl ScalarOrVec {
    /// Raw scalar, if the value is not a list.
    pub fn scalar(&self) -> Option<f32> {
        match self {
            Self::Scalar(value) => Some(*value),
            Self::Vec(_) => None,
        }
    }

    /// Values as a slice, with a scalar repeated in `out`.
    pub fn resolved(&self, count: usize, out: &mut Vec<f32>) {
        out.clear();
        match self {
            Self::Scalar(value) => out.resize(count, *value),
            Self::Vec(values) => out.extend_from_slice(values),
        }
    }
}

/// Collision-sphere padding: one value for every link or one per link.
#[derive(Clone, Debug, PartialEq)]
pub enum SphereBuffer {
    /// One value added to every sphere.
    Scalar(f32),
    /// One value per link, in mapping order.
    PerLink(Vec<(String, f32)>),
}

fn parse_sphere_buffer(node: &Node<'_>) -> Result<Option<SphereBuffer>, ConfigError> {
    match node.get("collision_sphere_buffer")? {
        None => Ok(None),
        Some(node) if node.is_null() => Ok(None),
        Some(node) if node.value().as_hash().is_some() => Ok(Some(SphereBuffer::PerLink(
            node.entries()?
                .into_iter()
                .map(|(link, value)| Ok((link, value.f32()?)))
                .collect::<Result<_, ConfigError>>()?,
        ))),
        Some(node) => Ok(Some(SphereBuffer::Scalar(node.f32()?))),
    }
}

/// Collision spheres grouped by link, in mapping order.
pub type CollisionSpheres = Vec<(String, Vec<CollisionSphere>)>;

/// One collision sphere in a link frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionSphere {
    /// Sphere center `[x, y, z]`.
    pub center: [f32; 3],
    /// Sphere radius.
    pub radius: f32,
}

fn parse_scalar_or_vec(node: &Node<'_>) -> Result<ScalarOrVec, ConfigError> {
    match node.value() {
        yaml_rust2::Yaml::Array(_) => Ok(ScalarOrVec::Vec(node.floats()?)),
        _ => Ok(ScalarOrVec::Scalar(node.f32()?)),
    }
}

fn parse_optional_scalar_or_vec(
    parent: &Node<'_>,
    key: &str,
) -> Result<Option<ScalarOrVec>, ConfigError> {
    match parent.get(key)? {
        None => Ok(None),
        Some(node) if node.is_null() => Ok(None),
        Some(node) => parse_scalar_or_vec(&node).map(Some),
    }
}

/// Configuration-space parameters from the robot YAML.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceCfg {
    /// Joint names in configuration-space order.
    pub joint_names: Vec<String>,
    /// Default joint positions in `joint_names` order.
    pub default_joint_position: Option<Vec<f32>>,
    /// Null-space regularization weight per joint.
    pub null_space_weight: Option<Vec<f32>>,
    /// Distance weight used by graph search.
    pub cspace_distance_weight: Option<Vec<f32>>,
    /// Maximum null-space distance per joint.
    pub null_space_maximum_distance: Option<Vec<f32>>,
    /// Maximum acceleration per joint.
    pub max_acceleration: Option<ScalarOrVec>,
    /// Maximum jerk per joint.
    pub max_jerk: Option<ScalarOrVec>,
    /// Velocity limit scale per joint.
    pub velocity_scale: Option<ScalarOrVec>,
    /// Acceleration limit scale per joint.
    pub acceleration_scale: Option<ScalarOrVec>,
    /// Jerk limit scale per joint.
    pub jerk_scale: Option<ScalarOrVec>,
    /// Position limit clip per joint.
    pub position_limit_clip: Option<ScalarOrVec>,
}

impl CSpaceCfg {
    fn parse(node: &Node<'_>) -> Result<Self, ConfigError> {
        node.deny_unknown(CSPACE_KEYS)?;
        let joint_names = node.require("joint_names")?.strings()?;
        if joint_names.is_empty() {
            return Err(ConfigError::InvalidValue {
                path: node.child_path("joint_names"),
                message: "at least one joint is required".to_owned(),
            });
        }
        let config = Self {
            joint_names,
            default_joint_position: node.opt_floats("default_joint_position")?,
            null_space_weight: node.opt_floats("null_space_weight")?,
            cspace_distance_weight: node.opt_floats("cspace_distance_weight")?,
            null_space_maximum_distance: node.opt_floats("null_space_maximum_distance")?,
            max_acceleration: parse_optional_scalar_or_vec(node, "max_acceleration")?,
            max_jerk: parse_optional_scalar_or_vec(node, "max_jerk")?,
            velocity_scale: parse_optional_scalar_or_vec(node, "velocity_scale")?,
            acceleration_scale: parse_optional_scalar_or_vec(node, "acceleration_scale")?,
            jerk_scale: parse_optional_scalar_or_vec(node, "jerk_scale")?,
            position_limit_clip: parse_optional_scalar_or_vec(node, "position_limit_clip")?,
        };
        config.validate_lengths()?;
        Ok(config)
    }

    fn validate_lengths(&self) -> Result<(), ConfigError> {
        let expected = self.joint_names.len();
        for (name, values) in [
            (
                "default_joint_position",
                self.default_joint_position.as_ref(),
            ),
            ("null_space_weight", self.null_space_weight.as_ref()),
            (
                "cspace_distance_weight",
                self.cspace_distance_weight.as_ref(),
            ),
            (
                "null_space_maximum_distance",
                self.null_space_maximum_distance.as_ref(),
            ),
        ] {
            if let Some(values) = values
                && values.len() != expected
            {
                return Err(ConfigError::LengthMismatch {
                    what: name,
                    expected_name: "cspace.joint_names",
                    expected,
                    got: values.len(),
                });
            }
        }
        Ok(())
    }

    /// Default position for each joint; missing entries fall back to `0.0`,
    /// matching cuRobo's `CSpaceParams` initialization.
    pub fn default_position(&self) -> Vec<f32> {
        self.default_joint_position
            .clone()
            .unwrap_or_else(|| vec![0.0; self.joint_names.len()])
    }

    /// Maximum acceleration resolved to one value per joint.
    pub fn max_acceleration_per_joint(&self) -> Vec<f32> {
        let mut out = Vec::new();
        if let Some(value) = &self.max_acceleration {
            value.resolved(self.joint_names.len(), &mut out);
        }
        out
    }

    /// Maximum jerk resolved to one value per joint.
    pub fn max_jerk_per_joint(&self) -> Vec<f32> {
        let mut out = Vec::new();
        if let Some(value) = &self.max_jerk {
            value.resolved(self.joint_names.len(), &mut out);
        }
        out
    }
}

/// An additional link attached to the parsed URDF tree.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtraLink {
    /// Link name.
    pub link_name: String,
    /// Joint that attaches the link.
    pub joint_name: String,
    /// Joint type in cuRobo spelling.
    pub joint_type: CuroboJointType,
    /// Parent link name.
    pub parent_link_name: String,
    /// Optional child link that this link is inserted above.
    pub child_link_name: Option<String>,
    /// Fixed transform as `[x, y, z, qw, qx, qy, qz]`.
    pub fixed_transform: [f32; 7],
    /// Position limits for the extra joint.
    pub joint_limits: Option<[f32; 2]>,
    /// Velocity limits for the extra joint.
    pub joint_velocity_limits: Option<[f32; 2]>,
    /// Mimic joint name, when the extra joint follows another joint.
    pub mimic_joint_name: Option<String>,
}

impl ExtraLink {
    fn parse(name: &str, node: &Node<'_>) -> Result<Self, ConfigError> {
        node.deny_unknown(EXTRA_LINK_KEYS)?;
        let link_name = node.opt_str("link_name")?.unwrap_or(name).to_owned();
        let joint_type = node.require("joint_type")?.str()?;
        Ok(Self {
            link_name,
            joint_name: node.require("joint_name")?.str()?.to_owned(),
            joint_type: CuroboJointType::parse(joint_type, name)?,
            parent_link_name: node.require("parent_link_name")?.str()?.to_owned(),
            child_link_name: node.opt_str("child_link_name")?.map(str::to_owned),
            fixed_transform: node.require("fixed_transform")?.floats_n::<7>()?,
            joint_limits: node
                .get("joint_limits")?
                .map(|node| node.floats_n::<2>())
                .transpose()?,
            joint_velocity_limits: node
                .get("joint_velocity_limits")?
                .map(|node| node.floats_n::<2>())
                .transpose()?,
            mimic_joint_name: node.opt_str("mimic_joint_name")?.map(str::to_owned),
        })
    }
}

/// `robot_cfg.kinematics` fields.
#[derive(Clone, Debug, PartialEq)]
pub struct KinematicsCfg {
    /// Format version declared by the file.
    pub format_version: Option<f32>,
    /// Links that may contact a grasped object.
    pub grasp_contact_link_names: Option<Vec<String>>,
    /// Root path for meshes, relative to the content asset root.
    pub asset_root_path: Option<String>,
    /// Base link of the kinematic tree.
    pub base_link: String,
    /// Links that carry collision spheres.
    pub collision_link_names: Vec<String>,
    /// Buffer added to every collision sphere, or per link.
    pub collision_sphere_buffer: Option<SphereBuffer>,
    /// Spheres per link, in mapping order.
    pub collision_spheres: Option<CollisionSpheres>,
    /// Configuration-space parameters.
    pub cspace: Option<CSpaceCfg>,
    /// Links whose poses are computed as tool frames.
    pub tool_frames: Vec<String>,
    /// Number of placeholder spheres to add per link.
    pub extra_collision_spheres: Option<Vec<(String, usize)>>,
    /// Extra links inserted into the parsed tree.
    pub extra_links: Vec<(String, ExtraLink)>,
    /// Joints fixed at the given values.
    pub lock_joints: Option<Vec<(String, f32)>>,
    /// Links to load meshes for.
    pub mesh_link_names: Vec<String>,
    /// Self-collision padding per link.
    pub self_collision_buffer: Option<Vec<(String, f32)>>,
    /// Self-collision ignore pairs.
    pub self_collision_ignore: Option<Vec<(String, Vec<String>)>>,
    /// URDF path, relative to the content asset root.
    pub urdf_path: Option<String>,
    /// Deprecated global cumulative transform flag.
    pub use_global_cumul: Option<bool>,
    /// Deprecated flag that adds one object link.
    pub add_object_link: Option<bool>,
    /// Debug options passed to the kinematics builder.
    pub debug: Option<ConfigValue>,
    /// Deprecated external asset root.
    pub external_asset_path: Option<String>,
    /// Deprecated external robot config root.
    pub external_robot_configs_path: Option<String>,
    /// Whether the parser loads meshes.
    pub load_meshes: Option<bool>,
    /// Deprecated external-asset flag.
    pub use_external_assets: Option<bool>,
    /// Whether mesh links are appended to the tool frames.
    pub load_tool_frames_with_mesh: Option<bool>,
}

impl KinematicsCfg {
    /// Parse a `robot_cfg.kinematics` mapping.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for unknown keys, missing required fields,
    /// wrong types, mismatched array lengths, or collision links without
    /// spheres.
    pub fn parse(node: &Node<'_>) -> Result<Self, ConfigError> {
        node.deny_unknown(KINEMATICS_KEYS)?;
        let base_link = node.require("base_link")?.str()?.to_owned();
        let tool_frames = node.require("tool_frames")?.strings()?;
        let collision_link_names = node
            .opt_strings("collision_link_names")?
            .unwrap_or_default();
        let collision_spheres = parse_collision_spheres(node)?;
        if !collision_link_names.is_empty() && collision_spheres.is_none() {
            return Err(ConfigError::InvalidValue {
                path: node.child_path("collision_spheres"),
                message: "collision_link_names are provided without collision spheres".to_owned(),
            });
        }
        let extra_links = match node.get("extra_links")? {
            None => Vec::new(),
            Some(node) if node.is_null() => Vec::new(),
            Some(node) => node
                .entries()?
                .into_iter()
                .map(|(name, link)| Ok((name.clone(), ExtraLink::parse(&name, &link)?)))
                .collect::<Result<_, ConfigError>>()?,
        };
        Ok(Self {
            format_version: node.get_f32("format_version")?,
            grasp_contact_link_names: node.opt_strings("grasp_contact_link_names")?,
            asset_root_path: node.opt_str("asset_root_path")?.map(str::to_owned),
            base_link,
            collision_link_names,
            collision_sphere_buffer: parse_sphere_buffer(node)?,
            collision_spheres,
            cspace: match node.get("cspace")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(CSpaceCfg::parse(&node)?),
            },
            tool_frames,
            extra_collision_spheres: match node.get("extra_collision_spheres")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(
                    node.entries()?
                        .into_iter()
                        .map(|(link, count)| Ok((link, count.usize()?)))
                        .collect::<Result<_, ConfigError>>()?,
                ),
            },
            extra_links,
            lock_joints: match node.get("lock_joints")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(
                    node.entries()?
                        .into_iter()
                        .map(|(joint, value)| Ok((joint, value.f32()?)))
                        .collect::<Result<_, ConfigError>>()?,
                ),
            },
            mesh_link_names: node.opt_strings("mesh_link_names")?.unwrap_or_default(),
            self_collision_buffer: parse_float_map(node, "self_collision_buffer")?,
            self_collision_ignore: match node.get("self_collision_ignore")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(
                    node.entries()?
                        .into_iter()
                        .map(|(link, ignored)| Ok((link, ignored.strings()?)))
                        .collect::<Result<_, ConfigError>>()?,
                ),
            },
            urdf_path: node.opt_str("urdf_path")?.map(str::to_owned),
            use_global_cumul: node.opt_bool("use_global_cumul")?,
            add_object_link: node.opt_bool("add_object_link")?,
            debug: node
                .get("debug")?
                .map(|node| node.config_value())
                .transpose()?,
            external_asset_path: node.opt_str("external_asset_path")?.map(str::to_owned),
            external_robot_configs_path: node
                .opt_str("external_robot_configs_path")?
                .map(str::to_owned),
            load_meshes: node.opt_bool("load_meshes")?,
            use_external_assets: node.opt_bool("use_external_assets")?,
            load_tool_frames_with_mesh: node.opt_bool("load_tool_frames_with_mesh")?,
        })
    }

    /// Buffer added to a link's spheres.
    pub fn sphere_buffer_for(&self, link: &str) -> f32 {
        match &self.collision_sphere_buffer {
            None => 0.0,
            Some(SphereBuffer::Scalar(value)) => *value,
            Some(SphereBuffer::PerLink(values)) => values
                .iter()
                .find(|(name, _)| name == link)
                .map(|(_, value)| *value)
                .unwrap_or(0.0),
        }
    }

    /// Locked joint values in mapping order.
    pub fn lock_joint_values(&self) -> &[(String, f32)] {
        self.lock_joints.as_deref().unwrap_or(&[])
    }

    /// Extra link by declared name.
    pub fn extra_link(&self, name: &str) -> Option<&ExtraLink> {
        self.extra_links
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, link)| link)
    }
}

fn parse_float_map(node: &Node<'_>, key: &str) -> Result<Option<Vec<(String, f32)>>, ConfigError> {
    match node.get(key)? {
        None => Ok(None),
        Some(node) if node.is_null() => Ok(None),
        Some(node) => Ok(Some(
            node.entries()?
                .into_iter()
                .map(|(name, value)| Ok((name, value.f32()?)))
                .collect::<Result<_, ConfigError>>()?,
        )),
    }
}

fn parse_collision_spheres(node: &Node<'_>) -> Result<Option<CollisionSpheres>, ConfigError> {
    let Some(spheres) = node.get("collision_spheres")? else {
        return Ok(None);
    };
    if spheres.is_null() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for (link, spheres) in spheres.entries()? {
        let mut parsed = Vec::new();
        for sphere in spheres.values()? {
            sphere.deny_unknown(&["center", "radius"])?;
            parsed.push(CollisionSphere {
                center: sphere.require("center")?.floats_n::<3>()?,
                radius: sphere.require("radius")?.f32()?,
            });
        }
        out.push((link, parsed));
    }
    Ok(Some(out))
}

/// `robot_cfg.dynamics` fields used by the payload model.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsCfg {
    /// Learned inverse-dynamics weights path.
    pub neural_inverse_dynamics_state_dict: Option<String>,
    /// Joint that carries the payload.
    pub payload_joint: Option<String>,
    /// Accepted payload mass range.
    pub payload_mass_range: Option<[f32; 2]>,
}

/// A complete robot configuration file.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotCfg {
    /// Kinematics section.
    pub kinematics: KinematicsCfg,
    /// Optional dynamics section.
    pub dynamics: Option<DynamicsCfg>,
    /// Whether the loader builds the dynamics model.
    pub load_dynamics: Option<bool>,
}

impl RobotCfg {
    /// Parse a robot YAML document.
    ///
    /// Accepts both the `robot_cfg: {kinematics: ...}` envelope and a
    /// document whose root is the `kinematics` mapping.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for malformed YAML, unknown keys, or missing
    /// required kinematics fields.
    pub fn parse(text: &str, path: &str) -> Result<Self, ConfigError> {
        let document = Document::parse(text, path)?;
        let root = document.root();
        root.expect_map()?;
        let keys: Vec<String> = root.entries()?.into_iter().map(|(key, _)| key).collect();
        match keys.as_slice() {
            [only] if only == "kinematics" => Ok(Self {
                kinematics: KinematicsCfg::parse(&root.require("kinematics")?)?,
                dynamics: None,
                load_dynamics: None,
            }),
            [only] if only == "robot_cfg" => {
                let robot = root.require("robot_cfg")?;
                robot.deny_unknown(&["kinematics", "dynamics", "load_dynamics"])?;
                Ok(Self {
                    kinematics: KinematicsCfg::parse(&robot.require("kinematics")?)?,
                    dynamics: match robot.get("dynamics")? {
                        None => None,
                        Some(node) if node.is_null() => None,
                        Some(node) => Some(parse_dynamics(&node)?),
                    },
                    load_dynamics: robot.opt_bool("load_dynamics")?,
                })
            }
            _ => Err(ConfigError::UnknownKey {
                path: "<root>".to_owned(),
                key: keys.first().cloned().unwrap_or_default(),
            }),
        }
    }

    /// Read and parse a robot YAML file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, or the same
    /// failures as [`RobotCfg::parse`].
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, ConfigError> {
        let display = path.as_ref().display().to_string();
        let text = std::fs::read_to_string(path.as_ref()).map_err(|error| ConfigError::Io {
            path: display.clone(),
            message: error.to_string(),
        })?;
        Self::parse(&text, &display)
    }
}

fn parse_dynamics(node: &Node<'_>) -> Result<DynamicsCfg, ConfigError> {
    node.deny_unknown(&[
        "neural_inverse_dynamics_state_dict",
        "payload_joint",
        "payload_mass_range",
    ])?;
    Ok(DynamicsCfg {
        neural_inverse_dynamics_state_dict: node
            .opt_str("neural_inverse_dynamics_state_dict")?
            .map(str::to_owned),
        payload_joint: node.opt_str("payload_joint")?.map(str::to_owned),
        payload_mass_range: node
            .get("payload_mass_range")?
            .map(|node| node.floats_n::<2>())
            .transpose()?,
    })
}
