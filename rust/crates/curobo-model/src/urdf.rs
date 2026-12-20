// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! URDF and XRDF link-joint tree parsing.
//!
//! The parser keeps URDF document order for links and joints, which is the
//! order cuRobo's `yourdfpy`-backed parser exposes. Joint types are mapped to
//! the cuRobo joint enum (`X_ROT`, `Z_PRISM`, ...) and every failure is a
//! typed [`ConfigError`].

use crate::error::ConfigError;

/// How a URDF joint moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointType {
    /// No motion; the joint only fixes a transform.
    Fixed,
    /// Rotation about a single coordinate axis.
    Revolute,
    /// Translation along a single coordinate axis.
    Prismatic,
    /// Rotation with no limits; cuRobo reads it as `[-2pi, 2pi]`.
    Continuous,
}

impl JointType {
    fn parse(text: &str, joint: &str) -> Result<Self, ConfigError> {
        match text {
            "fixed" => Ok(Self::Fixed),
            "revolute" => Ok(Self::Revolute),
            "prismatic" => Ok(Self::Prismatic),
            "continuous" => Ok(Self::Continuous),
            other => Err(ConfigError::InvalidJointType {
                joint: joint.to_owned(),
                kind: other.to_owned(),
            }),
        }
    }

    /// URDF spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Revolute => "revolute",
            Self::Prismatic => "prismatic",
            Self::Continuous => "continuous",
        }
    }
}

/// The axis-aligned joint enum cuRobo uses for kinematics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuroboJointType {
    /// Fixed joint.
    Fixed,
    /// Prismatic along `+x`.
    XPrism,
    /// Prismatic along `+y`.
    YPrism,
    /// Prismatic along `+z`.
    ZPrism,
    /// Prismatic along `-x`.
    XPrismNeg,
    /// Prismatic along `-y`.
    YPrismNeg,
    /// Prismatic along `-z`.
    ZPrismNeg,
    /// Revolute about `+x`.
    XRot,
    /// Revolute about `+y`.
    YRot,
    /// Revolute about `+z`.
    ZRot,
    /// Revolute about `-x`.
    XRotNeg,
    /// Revolute about `-y`.
    YRotNeg,
    /// Revolute about `-z`.
    ZRotNeg,
}

impl CuroboJointType {
    /// Enum name, matching `curobo._src.robot.types.joint_types.JointType`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "FIXED",
            Self::XPrism => "X_PRISM",
            Self::YPrism => "Y_PRISM",
            Self::ZPrism => "Z_PRISM",
            Self::XPrismNeg => "X_PRISM_NEG",
            Self::YPrismNeg => "Y_PRISM_NEG",
            Self::ZPrismNeg => "Z_PRISM_NEG",
            Self::XRot => "X_ROT",
            Self::YRot => "Y_ROT",
            Self::ZRot => "Z_ROT",
            Self::XRotNeg => "X_ROT_NEG",
            Self::YRotNeg => "Y_ROT_NEG",
            Self::ZRotNeg => "Z_ROT_NEG",
        }
    }

    /// Parse the cuRobo spelling used by `extra_links.joint_type`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidJointType`] for an unknown spelling.
    pub fn parse(text: &str, joint: &str) -> Result<Self, ConfigError> {
        let value = match text {
            "FIXED" => Self::Fixed,
            "X_PRISM" => Self::XPrism,
            "Y_PRISM" => Self::YPrism,
            "Z_PRISM" => Self::ZPrism,
            "X_PRISM_NEG" => Self::XPrismNeg,
            "Y_PRISM_NEG" => Self::YPrismNeg,
            "Z_PRISM_NEG" => Self::ZPrismNeg,
            "X_ROT" => Self::XRot,
            "Y_ROT" => Self::YRot,
            "Z_ROT" => Self::ZRot,
            "X_ROT_NEG" => Self::XRotNeg,
            "Y_ROT_NEG" => Self::YRotNeg,
            "Z_ROT_NEG" => Self::ZRotNeg,
            other => {
                return Err(ConfigError::InvalidJointType {
                    joint: joint.to_owned(),
                    kind: other.to_owned(),
                });
            }
        };
        Ok(value)
    }

    /// Whether the joint has one degree of freedom.
    pub fn is_actuated(self) -> bool {
        !matches!(self, Self::Fixed)
    }

    /// Whether the joint axis points along a negative coordinate.
    ///
    /// The parser stores the axis in the positive octant and encodes the sign in
    /// the joint type; a URDF export has to put it back on the axis.
    pub fn is_negative(self) -> bool {
        matches!(
            self,
            Self::XPrismNeg
                | Self::YPrismNeg
                | Self::ZPrismNeg
                | Self::XRotNeg
                | Self::YRotNeg
                | Self::ZRotNeg
        )
    }

    /// Numeric value of the matching `curobo._src.robot.types.joint_types.JointType`
    /// member, which is what the kinematics tensors store.
    pub fn index(self) -> i8 {
        match self {
            Self::Fixed => -1,
            Self::XPrism => 0,
            Self::YPrism => 1,
            Self::ZPrism => 2,
            Self::XRot => 3,
            Self::YRot => 4,
            Self::ZRot => 5,
            Self::XPrismNeg => 6,
            Self::YPrismNeg => 7,
            Self::ZPrismNeg => 8,
            Self::XRotNeg => 9,
            Self::YRotNeg => 10,
            Self::ZRotNeg => 11,
        }
    }
}

impl JointType {
    fn curobo_type(
        self,
        joint: &str,
        axis: [f32; 3],
    ) -> Result<(CuroboJointType, [f32; 3]), ConfigError> {
        if self == Self::Fixed {
            return Ok((CuroboJointType::Fixed, axis));
        }
        let negative = axis.iter().any(|component| *component == -1.0);
        let positive_axis = axis.map(f32::abs);
        let kind = match (self, positive_axis) {
            (Self::Prismatic, [1.0, 0.0, 0.0]) => CuroboJointType::XPrism,
            (Self::Prismatic, [0.0, 1.0, 0.0]) => CuroboJointType::YPrism,
            (Self::Prismatic, [0.0, 0.0, 1.0]) => CuroboJointType::ZPrism,
            (Self::Revolute | Self::Continuous, [1.0, 0.0, 0.0]) => CuroboJointType::XRot,
            (Self::Revolute | Self::Continuous, [0.0, 1.0, 0.0]) => CuroboJointType::YRot,
            (Self::Revolute | Self::Continuous, [0.0, 0.0, 1.0]) => CuroboJointType::ZRot,
            _ => {
                return Err(ConfigError::InvalidJointAxis {
                    joint: joint.to_owned(),
                    x: axis[0],
                    y: axis[1],
                    z: axis[2],
                });
            }
        };
        let kind = match (kind, negative) {
            (CuroboJointType::XPrism, true) => CuroboJointType::XPrismNeg,
            (CuroboJointType::YPrism, true) => CuroboJointType::YPrismNeg,
            (CuroboJointType::ZPrism, true) => CuroboJointType::ZPrismNeg,
            (CuroboJointType::XRot, true) => CuroboJointType::XRotNeg,
            (CuroboJointType::YRot, true) => CuroboJointType::YRotNeg,
            (CuroboJointType::ZRot, true) => CuroboJointType::ZRotNeg,
            (kind, _) => kind,
        };
        Ok((kind, positive_axis))
    }
}

/// Joint limits in the units of the joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimits {
    /// Lower position limit.
    pub lower: f32,
    /// Upper position limit.
    pub upper: f32,
    /// Velocity limit (positive magnitude).
    pub velocity: f32,
    /// Effort limit.
    pub effort: f32,
}

/// A mimic joint follows another joint as `multiplier * q + offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mimic {
    /// Joint this joint follows.
    pub joint: String,
    /// Position multiplier.
    pub multiplier: f32,
    /// Position offset.
    pub offset: f32,
}

/// Joint origin: translation, roll-pitch-yaw, and the composed matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Origin {
    /// Translation `[x, y, z]`.
    pub xyz: [f32; 3],
    /// Fixed-axis roll, pitch, yaw.
    pub rpy: [f32; 3],
    /// Homogeneous transform `Rz(yaw) * Ry(pitch) * Rx(roll)`.
    pub matrix: [[f32; 4]; 4],
}

impl Origin {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        xyz: [0.0; 3],
        rpy: [0.0; 3],
        matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// Build from translation and roll-pitch-yaw.
    pub fn from_xyz_rpy(xyz: [f32; 3], rpy: [f32; 3]) -> Self {
        let (sr, cr) = rpy[0].sin_cos();
        let (sp, cp) = rpy[1].sin_cos();
        let (sy, cy) = rpy[2].sin_cos();
        let rotation = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ];
        Self {
            xyz,
            rpy,
            matrix: [
                [rotation[0][0], rotation[0][1], rotation[0][2], xyz[0]],
                [rotation[1][0], rotation[1][1], rotation[1][2], xyz[1]],
                [rotation[2][0], rotation[2][1], rotation[2][2], xyz[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }
}

/// Mass properties of a link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkInertial {
    /// Mass in kilograms.
    pub mass: f32,
    /// Center of mass in the link frame.
    pub com: [f32; 3],
    /// Inertia about the center of mass as `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
}

impl LinkInertial {
    /// The placeholder cuRobo uses when a URDF link has no inertial block.
    pub const PLACEHOLDER: Self = Self {
        mass: 0.01,
        com: [0.0; 3],
        inertia: [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0],
    };
}

/// A mesh reference in a link's visual or collision geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshRef {
    /// `filename` attribute, verbatim.
    pub filename: String,
    /// Mesh origin in the link frame.
    pub origin: Origin,
    /// Optional `scale` attribute.
    pub scale: Option<[f32; 3]>,
}

/// Shape of one visual or collision geometry element.
#[derive(Clone, Debug, PartialEq)]
pub enum LinkShape {
    /// Box with `size = [x, y, z]`.
    Box {
        /// Box dimensions.
        size: [f32; 3],
    },
    /// Cylinder about the local z axis.
    Cylinder {
        /// Cylinder radius.
        radius: f32,
        /// Cylinder length.
        length: f32,
    },
    /// Sphere about the local origin.
    Sphere {
        /// Sphere radius.
        radius: f32,
    },
    /// Mesh file reference.
    Mesh(MeshRef),
}

/// A visual or collision geometry element in a link.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkGeometry {
    /// Optional `name` attribute of the `<visual>` or `<collision>` element.
    pub name: Option<String>,
    /// Geometry origin in the link frame.
    pub origin: Origin,
    /// Parsed shape or mesh reference.
    pub shape: LinkShape,
}

/// A parsed URDF link.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// Link name.
    pub name: String,
    /// Mass properties; [`LinkInertial::PLACEHOLDER`] when absent.
    pub inertial: LinkInertial,
    /// Whether the URDF declares an inertial block with a positive mass. Links
    /// without one carry placeholders instead of physical properties, and the
    /// model builder keeps them out of retained mimic branches, as
    /// `KinematicsLoader._retain_inertial_mimic_branches` does.
    pub has_mass: bool,
    /// Visual mesh references in document order.
    pub visual_meshes: Vec<MeshRef>,
    /// Collision mesh references in document order.
    pub collision_meshes: Vec<MeshRef>,
    /// Visual geometry elements in document order.
    pub visual_geometry: Vec<LinkGeometry>,
    /// Collision geometry elements in document order.
    pub collision_geometry: Vec<LinkGeometry>,
}

/// A URDF joint.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Joint name.
    pub name: String,
    /// Declared URDF type.
    pub joint_type: JointType,
    /// Axis-aligned cuRobo joint type.
    pub curobo_type: CuroboJointType,
    /// Parent link name.
    pub parent: String,
    /// Child link name.
    pub child: String,
    /// Origin of the child frame in the parent frame.
    pub origin: Origin,
    /// Axis in the joint frame; `[0, 0, 0]` for fixed joints without an axis.
    pub axis: [f32; 3],
    /// Position, velocity, and effort limits; `None` for fixed joints.
    pub limits: Option<JointLimits>,
    /// Mimic relation, if any.
    pub mimic: Option<Mimic>,
}

/// A parsed URDF kinematic tree.
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfModel {
    /// Robot name from the `<robot>` element, when present.
    pub robot_name: Option<String>,
    /// Root link of the tree.
    pub root_link: String,
    /// Links in document order.
    pub links: Vec<Link>,
    /// Joints in document order.
    pub joints: Vec<Joint>,
    /// Independently actuated joints (not fixed, not mimic) in document order.
    pub actuated_joint_names: Vec<String>,
    /// `(mimic joint, actuated joint)` pairs in document order.
    pub mimic_joint_map: Vec<(String, String)>,
}

impl UrdfModel {
    /// Parse a URDF document.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for malformed XML, duplicate link or joint
    /// names, missing links, multiple roots, multiple parents, cycles,
    /// unsupported joint types, or joints without limits.
    pub fn parse(text: &str, path: &str) -> Result<Self, ConfigError> {
        let root = parse_xml(text, path)?;
        if root.name != "robot" {
            return Err(ConfigError::Xml {
                path: path.to_owned(),
                message: format!("root element is <{}>, expected <robot>", root.name),
            });
        }
        let robot_name = root.attr("name").map(str::to_owned);
        let mut links = Vec::new();
        let mut joints = Vec::new();
        for child in &root.children {
            match child.name.as_str() {
                "link" => links.push(parse_link(child, path)?),
                "joint" => joints.push(parse_joint(child, path)?),
                _ => {}
            }
        }
        Self::build(robot_name, links, joints)
    }

    /// Read and parse a URDF file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, or the same
    /// failures as [`UrdfModel::parse`].
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, ConfigError> {
        let display = path.as_ref().display().to_string();
        let text = std::fs::read_to_string(path.as_ref()).map_err(|error| ConfigError::Io {
            path: display.clone(),
            message: error.to_string(),
        })?;
        Self::parse(&text, &display)
    }

    fn build(
        robot_name: Option<String>,
        links: Vec<Link>,
        joints: Vec<Joint>,
    ) -> Result<Self, ConfigError> {
        let mut seen_links = std::collections::HashSet::new();
        for link in &links {
            if !seen_links.insert(link.name.as_str()) {
                return Err(ConfigError::DuplicateLink {
                    link: link.name.clone(),
                });
            }
        }
        let mut seen_joints = std::collections::HashSet::new();
        for joint in &joints {
            if !seen_joints.insert(joint.name.as_str()) {
                return Err(ConfigError::DuplicateJoint {
                    joint: joint.name.clone(),
                });
            }
            for link in [&joint.parent, &joint.child] {
                if !seen_links.contains(link.as_str()) {
                    return Err(ConfigError::MissingLink {
                        joint: joint.name.clone(),
                        link: link.clone(),
                    });
                }
            }
        }
        let mut parent_of = std::collections::HashMap::new();
        for joint in &joints {
            if let Some(existing) = parent_of.insert(joint.child.as_str(), joint.name.as_str()) {
                return Err(ConfigError::MultipleParents {
                    link: joint.child.clone(),
                    first: existing.to_owned(),
                    second: joint.name.clone(),
                });
            }
        }
        let roots: Vec<&str> = links
            .iter()
            .filter(|link| !parent_of.contains_key(link.name.as_str()))
            .map(|link| link.name.as_str())
            .collect();
        let root_link = match roots.as_slice() {
            [only] => (*only).to_owned(),
            [] => {
                return Err(ConfigError::MissingRoot);
            }
            _ => {
                return Err(ConfigError::MultipleRoots {
                    roots: roots.iter().map(|name| (*name).to_owned()).collect(),
                });
            }
        };
        let children: std::collections::HashMap<&str, Vec<&str>> =
            joints
                .iter()
                .fold(std::collections::HashMap::new(), |mut map, joint| {
                    map.entry(joint.parent.as_str())
                        .or_default()
                        .push(joint.child.as_str());
                    map
                });
        let mut visited = std::collections::HashSet::new();
        let mut on_stack = std::collections::HashSet::new();
        let mut stack = vec![(root_link.as_str(), false)];
        while let Some((link, leaving)) = stack.pop() {
            if leaving {
                on_stack.remove(link);
                continue;
            }
            if !on_stack.insert(link) {
                return Err(ConfigError::CyclicTree {
                    link: link.to_owned(),
                });
            }
            visited.insert(link);
            stack.push((link, true));
            for child in children.get(link).into_iter().flatten() {
                stack.push((child, false));
            }
        }
        if visited.is_empty() {
            return Err(ConfigError::MissingRoot);
        }
        let mut reachable = std::collections::HashSet::new();
        reachable.insert(root_link.as_str());
        let mut pending = vec![root_link.as_str()];
        while let Some(link) = pending.pop() {
            for child in children.get(link).into_iter().flatten() {
                if reachable.insert(child) {
                    pending.push(child);
                }
            }
        }
        if let Some(link) = links
            .iter()
            .find(|link| !reachable.contains(link.name.as_str()))
        {
            return Err(ConfigError::CyclicTree {
                link: link.name.clone(),
            });
        }
        let actuated_joint_names = joints
            .iter()
            .filter(|joint| joint.curobo_type.is_actuated() && joint.mimic.is_none())
            .map(|joint| joint.name.clone())
            .collect();
        let mimic_joint_map = joints
            .iter()
            .filter_map(|joint| {
                joint
                    .mimic
                    .as_ref()
                    .map(|mimic| (joint.name.clone(), mimic.joint.clone()))
            })
            .collect();
        Ok(Self {
            robot_name,
            root_link,
            links,
            joints,
            actuated_joint_names,
            mimic_joint_map,
        })
    }

    /// Joint by name.
    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.joints.iter().find(|joint| joint.name == name)
    }

    /// Link by name.
    pub fn link(&self, name: &str) -> Option<&Link> {
        self.links.iter().find(|link| link.name == name)
    }

    /// Write this tree back as a URDF document.
    ///
    /// The text parses back into a tree equal to this one: link and joint order,
    /// inertial properties, joint origins, axes, limits, mimic relations, and
    /// visual/collision mesh references are preserved. A joint axis is written
    /// with the sign its cuRobo joint type encodes, because the parser keeps the
    /// stored axis in the positive octant and the sign in the type. An inertial
    /// origin is written without rotation because the parser stores the inertia
    /// already rotated into the link frame.
    pub fn to_urdf_string(&self) -> String {
        let mut out = String::from("<?xml version=\"1.0\"?>\n<robot");
        if let Some(name) = &self.robot_name {
            out.push_str(&format!(" name=\"{}\"", escape(name)));
        }
        out.push_str(">\n");
        for link in &self.links {
            out.push_str(&format!("  <link name=\"{}\">\n", escape(&link.name)));
            if link.has_mass {
                let inertial = link.inertial;
                out.push_str(&format!(
                    "    <inertial>\n      <origin xyz=\"{}\" rpy=\"0 0 0\"/>\n      <mass value=\"{}\"/>\n      <inertia ixx=\"{}\" iyy=\"{}\" izz=\"{}\" ixy=\"{}\" ixz=\"{}\" iyz=\"{}\"/>\n    </inertial>\n",
                    format_three(inertial.com),
                    inertial.mass,
                    inertial.inertia[0],
                    inertial.inertia[1],
                    inertial.inertia[2],
                    inertial.inertia[3],
                    inertial.inertia[4],
                    inertial.inertia[5],
                ));
            }
            for geometry in &link.visual_geometry {
                write_geometry(&mut out, "visual", geometry);
            }
            for geometry in &link.collision_geometry {
                write_geometry(&mut out, "collision", geometry);
            }
            out.push_str("  </link>\n");
        }
        for joint in &self.joints {
            out.push_str(&format!(
                "  <joint name=\"{}\" type=\"{}\">\n",
                escape(&joint.name),
                joint.joint_type.as_str()
            ));
            out.push_str(&format!(
                "    <origin xyz=\"{}\" rpy=\"{}\"/>\n",
                format_three(joint.origin.xyz),
                format_three(joint.origin.rpy)
            ));
            out.push_str(&format!(
                "    <parent link=\"{}\"/>\n",
                escape(&joint.parent)
            ));
            out.push_str(&format!("    <child link=\"{}\"/>\n", escape(&joint.child)));
            if joint.joint_type != JointType::Fixed {
                let axis = if joint.curobo_type.is_negative() {
                    joint
                        .axis
                        .map(|value| if value == 0.0 { 0.0 } else { -value })
                } else {
                    joint.axis
                };
                out.push_str(&format!("    <axis xyz=\"{}\"/>\n", format_three(axis)));
            }
            if let Some(limits) = &joint.limits {
                if joint.joint_type == JointType::Continuous {
                    out.push_str(&format!(
                        "    <limit velocity=\"{}\" effort=\"{}\"/>\n",
                        limits.velocity, limits.effort
                    ));
                } else {
                    out.push_str(&format!(
                        "    <limit lower=\"{}\" upper=\"{}\" velocity=\"{}\" effort=\"{}\"/>\n",
                        limits.lower, limits.upper, limits.velocity, limits.effort
                    ));
                }
            }
            if let Some(mimic) = &joint.mimic {
                out.push_str(&format!(
                    "    <mimic joint=\"{}\" multiplier=\"{}\" offset=\"{}\"/>\n",
                    escape(&mimic.joint),
                    mimic.multiplier,
                    mimic.offset
                ));
            }
            out.push_str("  </joint>\n");
        }
        out.push_str("</robot>\n");
        out
    }
}

fn parse_link(node: &XmlNode, path: &str) -> Result<Link, ConfigError> {
    let name = node
        .attr("name")
        .ok_or_else(|| ConfigError::Xml {
            path: path.to_owned(),
            message: "<link> without a name".to_owned(),
        })?
        .to_owned();
    let inertial = match node.children.iter().find(|child| child.name == "inertial") {
        None => (LinkInertial::PLACEHOLDER, false),
        Some(inertial) => {
            let mass = inertial
                .children
                .iter()
                .find(|child| child.name == "mass")
                .and_then(|mass| mass.attr("value"))
                .map(parse_f32)
                .transpose()?
                .unwrap_or(0.0);
            let origin = inertial
                .children
                .iter()
                .find(|child| child.name == "origin")
                .map(parse_origin)
                .transpose()?
                .unwrap_or(Origin::IDENTITY);
            let inertia_node = inertial
                .children
                .iter()
                .find(|child| child.name == "inertia");
            let inertia = match inertia_node {
                None => [0.0; 6],
                Some(node) => {
                    let mut values = [0.0; 6];
                    for (index, key) in ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"]
                        .iter()
                        .enumerate()
                    {
                        values[index] = node.attr(key).map(parse_f32).transpose()?.unwrap_or(0.0);
                    }
                    values
                }
            };
            let com = origin.xyz;
            let rotation = origin.matrix;
            let mut intermediate = [[0.0f32; 3]; 3];
            for (row, intermediate_row) in intermediate.iter_mut().enumerate() {
                for (column, value) in intermediate_row.iter_mut().enumerate() {
                    *value = (0..3)
                        .map(|k| rotation[row][k] * tensor_component(&inertia, k, column))
                        .sum();
                }
            }
            let mut rotated_matrix = [[0.0f32; 3]; 3];
            for (row, rotated_row) in rotated_matrix.iter_mut().enumerate() {
                for (column, value) in rotated_row.iter_mut().enumerate() {
                    *value = (0..3)
                        .map(|k| intermediate[row][k] * rotation[column][k])
                        .sum();
                }
            }
            let rotated = [
                rotated_matrix[0][0],
                rotated_matrix[1][1],
                rotated_matrix[2][2],
                rotated_matrix[0][1],
                rotated_matrix[0][2],
                rotated_matrix[1][2],
            ];
            let inertia = if rotated.iter().all(|value| *value == 0.0) {
                let scale = if mass > 0.0 { mass } else { 0.01 };
                [
                    1.0e-4 * scale,
                    1.0e-4 * scale,
                    1.0e-4 * scale,
                    0.0,
                    0.0,
                    0.0,
                ]
            } else {
                rotated
            };
            let has_mass = mass > 0.0;
            let mass = if has_mass { mass } else { 0.01 };
            (LinkInertial { mass, com, inertia }, has_mass)
        }
    };
    let (inertial, has_mass) = inertial;
    let visual_geometry = parse_link_geometry(node, "visual", path)?;
    let collision_geometry = parse_link_geometry(node, "collision", path)?;
    Ok(Link {
        name,
        inertial,
        has_mass,
        visual_meshes: mesh_refs(&visual_geometry),
        collision_meshes: mesh_refs(&collision_geometry),
        visual_geometry,
        collision_geometry,
    })
}

fn mesh_refs(geometries: &[LinkGeometry]) -> Vec<MeshRef> {
    geometries
        .iter()
        .filter_map(|geometry| match &geometry.shape {
            LinkShape::Mesh(mesh) => Some(mesh.clone()),
            _ => None,
        })
        .collect()
}

fn parse_link_geometry(
    node: &XmlNode,
    kind: &str,
    path: &str,
) -> Result<Vec<LinkGeometry>, ConfigError> {
    let mut geometries = Vec::new();
    for child in node.children.iter().filter(|child| child.name == kind) {
        let origin = child
            .children
            .iter()
            .find(|child| child.name == "origin")
            .map(parse_origin)
            .transpose()?
            .unwrap_or(Origin::IDENTITY);
        let Some(geometry) = child.children.iter().find(|child| child.name == "geometry") else {
            continue;
        };
        let mut shape = None;
        for element in &geometry.children {
            match element.name.as_str() {
                "mesh" => {
                    if let Some(filename) = element.attr("filename") {
                        shape = Some(LinkShape::Mesh(MeshRef {
                            filename: filename.to_owned(),
                            origin,
                            scale: element.attr("scale").map(parse_three).transpose()?,
                        }));
                        break;
                    }
                }
                "box" => {
                    let size = element.attr("size").ok_or_else(|| ConfigError::Xml {
                        path: path.to_owned(),
                        message: format!("<box> in <{kind}> has no size attribute"),
                    })?;
                    shape = Some(LinkShape::Box {
                        size: parse_three(size)?,
                    });
                    break;
                }
                "sphere" => {
                    let radius = element.attr("radius").ok_or_else(|| ConfigError::Xml {
                        path: path.to_owned(),
                        message: format!("<sphere> in <{kind}> has no radius attribute"),
                    })?;
                    shape = Some(LinkShape::Sphere {
                        radius: parse_f32(radius)?,
                    });
                    break;
                }
                "cylinder" => {
                    let radius = element.attr("radius").ok_or_else(|| ConfigError::Xml {
                        path: path.to_owned(),
                        message: format!("<cylinder> in <{kind}> has no radius attribute"),
                    })?;
                    let length = element.attr("length").ok_or_else(|| ConfigError::Xml {
                        path: path.to_owned(),
                        message: format!("<cylinder> in <{kind}> has no length attribute"),
                    })?;
                    shape = Some(LinkShape::Cylinder {
                        radius: parse_f32(radius)?,
                        length: parse_f32(length)?,
                    });
                    break;
                }
                _ => {}
            }
        }
        if let Some(shape) = shape {
            geometries.push(LinkGeometry {
                name: child.attr("name").map(str::to_owned),
                origin,
                shape,
            });
        }
    }
    Ok(geometries)
}

fn tensor_component(values: &[f32; 6], row: usize, column: usize) -> f32 {
    let (a, b) = if row <= column {
        (row, column)
    } else {
        (column, row)
    };
    match (a, b) {
        (0, 0) => values[0],
        (1, 1) => values[1],
        (2, 2) => values[2],
        (0, 1) => values[3],
        (0, 2) => values[4],
        (1, 2) => values[5],
        _ => 0.0,
    }
}

fn parse_joint(node: &XmlNode, path: &str) -> Result<Joint, ConfigError> {
    let name = node.attr("name").ok_or_else(|| ConfigError::Xml {
        path: path.to_owned(),
        message: "<joint> without a name".to_owned(),
    })?;
    let kind_text = node.attr("type").ok_or_else(|| ConfigError::Xml {
        path: path.to_owned(),
        message: format!("joint {name} has no type"),
    })?;
    let joint_type = JointType::parse(kind_text, name)?;
    let parent = node
        .children
        .iter()
        .find(|child| child.name == "parent")
        .and_then(|child| child.attr("link"))
        .ok_or_else(|| ConfigError::Xml {
            path: path.to_owned(),
            message: format!("joint {name} has no parent link"),
        })?
        .to_owned();
    let child = node
        .children
        .iter()
        .find(|child| child.name == "child")
        .and_then(|child| child.attr("link"))
        .ok_or_else(|| ConfigError::Xml {
            path: path.to_owned(),
            message: format!("joint {name} has no child link"),
        })?
        .to_owned();
    let origin = node
        .children
        .iter()
        .find(|child| child.name == "origin")
        .map(parse_origin)
        .transpose()?
        .unwrap_or(Origin::IDENTITY);
    let axis = node
        .children
        .iter()
        .find(|child| child.name == "axis")
        .and_then(|child| child.attr("xyz"))
        .map(parse_three)
        .transpose()?
        .unwrap_or([1.0, 0.0, 0.0]);
    let mimic = node
        .children
        .iter()
        .find(|child| child.name == "mimic")
        .map(|child| -> Result<Mimic, ConfigError> {
            Ok(Mimic {
                joint: child
                    .attr("joint")
                    .ok_or_else(|| ConfigError::Xml {
                        path: path.to_owned(),
                        message: format!("mimic of joint {name} has no joint attribute"),
                    })?
                    .to_owned(),
                multiplier: child
                    .attr("multiplier")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(1.0),
                offset: child
                    .attr("offset")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(0.0),
            })
        })
        .transpose()?;
    let (curobo_type, axis) = if joint_type == JointType::Fixed {
        (CuroboJointType::Fixed, [0.0; 3])
    } else {
        joint_type.curobo_type(name, axis)?
    };
    let limits = match joint_type {
        JointType::Fixed => None,
        JointType::Continuous => {
            let limit = node.children.iter().find(|child| child.name == "limit");
            let velocity = limit
                .and_then(|limit| limit.attr("velocity"))
                .map(parse_f32)
                .transpose()?
                .unwrap_or(100.0);
            let effort = limit
                .and_then(|limit| limit.attr("effort"))
                .map(parse_f32)
                .transpose()?
                .unwrap_or(100.0);
            Some(JointLimits {
                lower: -2.0 * std::f32::consts::PI,
                upper: 2.0 * std::f32::consts::PI,
                velocity,
                effort,
            })
        }
        JointType::Revolute | JointType::Prismatic => {
            let limit = node
                .children
                .iter()
                .find(|child| child.name == "limit")
                .ok_or_else(|| ConfigError::MissingJointLimit {
                    joint: name.to_owned(),
                    kind: joint_type.as_str().to_owned(),
                })?;
            let lower = limit
                .attr("lower")
                .ok_or_else(|| ConfigError::MissingJointLimit {
                    joint: name.to_owned(),
                    kind: joint_type.as_str().to_owned(),
                })?;
            let upper = limit
                .attr("upper")
                .ok_or_else(|| ConfigError::MissingJointLimit {
                    joint: name.to_owned(),
                    kind: joint_type.as_str().to_owned(),
                })?;
            Some(JointLimits {
                lower: parse_f32(lower)?,
                upper: parse_f32(upper)?,
                velocity: limit
                    .attr("velocity")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(100.0),
                effort: limit
                    .attr("effort")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(100.0),
            })
        }
    };
    Ok(Joint {
        name: name.to_owned(),
        joint_type,
        curobo_type,
        parent,
        child,
        origin,
        axis,
        limits,
        mimic,
    })
}

fn write_geometry(out: &mut String, kind: &str, geometry: &LinkGeometry) {
    match geometry.name {
        Some(ref name) => out.push_str(&format!("    <{kind} name=\"{}\">\n", escape(name))),
        None => out.push_str(&format!("    <{kind}>\n")),
    }
    out.push_str(&format!(
        "      <origin xyz=\"{}\" rpy=\"{}\"/>\n      <geometry>\n",
        format_three(geometry.origin.xyz),
        format_three(geometry.origin.rpy)
    ));
    match &geometry.shape {
        LinkShape::Mesh(mesh) => {
            out.push_str(&format!(
                "        <mesh filename=\"{}\"",
                escape(&mesh.filename)
            ));
            if let Some(scale) = mesh.scale {
                out.push_str(&format!(" scale=\"{}\"", format_three(scale)));
            }
            out.push_str("/>\n");
        }
        LinkShape::Box { size } => {
            out.push_str(&format!(
                "        <box size=\"{}\"/>\n",
                format_three(*size)
            ));
        }
        LinkShape::Sphere { radius } => {
            out.push_str(&format!("        <sphere radius=\"{}\"/>\n", radius));
        }
        LinkShape::Cylinder { radius, length } => {
            out.push_str(&format!(
                "        <cylinder radius=\"{}\" length=\"{}\"/>\n",
                radius, length
            ));
        }
    }
    out.push_str(&format!("      </geometry>\n    </{kind}>\n"));
}

fn format_three(values: [f32; 3]) -> String {
    format!("{} {} {}", values[0], values[1], values[2])
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn parse_origin(node: &XmlNode) -> Result<Origin, ConfigError> {
    let xyz = node
        .attr("xyz")
        .map(parse_three)
        .transpose()?
        .unwrap_or([0.0; 3]);
    let rpy = node
        .attr("rpy")
        .map(parse_three)
        .transpose()?
        .unwrap_or([0.0; 3]);
    Ok(Origin::from_xyz_rpy(xyz, rpy))
}

fn parse_three(text: &str) -> Result<[f32; 3], ConfigError> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(ConfigError::InvalidValue {
            path: text.to_owned(),
            message: "expected three numbers".to_owned(),
        });
    }
    Ok([
        parse_f32(parts[0])?,
        parse_f32(parts[1])?,
        parse_f32(parts[2])?,
    ])
}

fn parse_f32(text: &str) -> Result<f32, ConfigError> {
    let value = text.parse::<f32>().map_err(|_| ConfigError::InvalidValue {
        path: text.to_owned(),
        message: "expected a number".to_owned(),
    })?;
    if !value.is_finite() {
        return Err(ConfigError::InvalidValue {
            path: text.to_owned(),
            message: "value is not finite".to_owned(),
        });
    }
    Ok(value)
}

#[derive(Debug)]
struct XmlNode {
    name: String,
    attributes: Vec<(String, String)>,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }
}

struct XmlParser<'a> {
    text: &'a str,
    path: &'a str,
    cursor: usize,
}

impl<'a> XmlParser<'a> {
    fn error(&self, message: impl Into<String>) -> ConfigError {
        ConfigError::Xml {
            path: self.path.to_owned(),
            message: message.into(),
        }
    }

    fn rest(&self) -> &'a str {
        &self.text[self.cursor..]
    }

    fn skip_whitespace(&mut self) {
        while let Some(character) = self.rest().chars().next() {
            if character.is_whitespace() {
                self.cursor += character.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_until(&mut self, terminator: &str) -> Result<(), ConfigError> {
        match self.rest().find(terminator) {
            Some(offset) => {
                self.cursor += offset + terminator.len();
                Ok(())
            }
            None => Err(self.error(format!("unterminated construct, expected {terminator}"))),
        }
    }

    fn parse_element(&mut self) -> Result<XmlNode, ConfigError> {
        if !self.rest().starts_with('<') {
            return Err(self.error("expected an element"));
        }
        self.cursor += 1;
        let name = self.parse_name()?;
        let mut attributes = Vec::new();
        loop {
            self.skip_whitespace();
            if self.rest().starts_with("/>") {
                self.cursor += 2;
                return Ok(XmlNode {
                    name,
                    attributes,
                    children: Vec::new(),
                });
            }
            if self.rest().starts_with('>') {
                self.cursor += 1;
                break;
            }
            let key = self.parse_name()?;
            self.skip_whitespace();
            if !self.rest().starts_with('=') {
                return Err(self.error(format!("attribute {key} has no value")));
            }
            self.cursor += 1;
            self.skip_whitespace();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|character| *character == '"' || *character == '\'')
                .ok_or_else(|| self.error(format!("attribute {key} is not quoted")))?;
            self.cursor += quote.len_utf8();
            let end = self
                .rest()
                .find(quote)
                .ok_or_else(|| self.error(format!("attribute {key} is unterminated")))?;
            let raw = &self.rest()[..end];
            self.cursor += end + quote.len_utf8();
            attributes.push((key, decode_entities(raw)));
        }
        let mut children = Vec::new();
        loop {
            self.skip_whitespace();
            let rest = self.rest();
            if rest.is_empty() {
                return Err(self.error(format!("element {name} is unterminated")));
            }
            if rest.starts_with("</") {
                self.cursor += 2;
                let close = self.parse_name()?;
                if close != name {
                    return Err(
                        self.error(format!("closing tag </{close}> does not match <{name}>"))
                    );
                }
                self.skip_whitespace();
                if !self.rest().starts_with('>') {
                    return Err(self.error("expected >"));
                }
                self.cursor += 1;
                return Ok(XmlNode {
                    name,
                    attributes,
                    children,
                });
            }
            if rest.starts_with("<!--") {
                self.skip_until("-->")?;
                continue;
            }
            if rest.starts_with("<?") {
                self.skip_until("?>")?;
                continue;
            }
            if rest.starts_with("<![CDATA[") {
                self.skip_until("]]>")?;
                continue;
            }
            if rest.starts_with("<!") {
                self.skip_until(">")?;
                continue;
            }
            if rest.starts_with('<') {
                children.push(self.parse_element()?);
                continue;
            }
            let offset = rest.find('<').unwrap_or(rest.len());
            self.cursor += offset;
        }
    }

    fn parse_name(&mut self) -> Result<String, ConfigError> {
        let rest = self.rest();
        let length = rest
            .find(|character: char| {
                character.is_whitespace()
                    || character == '>'
                    || character == '/'
                    || character == '='
            })
            .unwrap_or(rest.len());
        if length == 0 {
            return Err(self.error("expected a name"));
        }
        let name = rest[..length].to_owned();
        self.cursor += length;
        Ok(name)
    }
}

fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let Some(end) = rest.find(';') else {
            out.push_str(rest);
            return out;
        };
        let entity = &rest[1..end];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            other => {
                out.push('&');
                out.push_str(other);
                out.push(';');
            }
        }
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

fn parse_xml(text: &str, path: &str) -> Result<XmlNode, ConfigError> {
    let mut parser = XmlParser {
        text,
        path,
        cursor: 0,
    };
    loop {
        parser.skip_whitespace();
        let rest = parser.rest();
        if rest.is_empty() {
            return Err(parser.error("document has no root element"));
        }
        if rest.starts_with("<!--") {
            parser.skip_until("-->")?;
        } else if rest.starts_with("<?") {
            parser.skip_until("?>")?;
        } else if rest.starts_with("<!DOCTYPE") {
            parser.skip_until(">")?;
        } else {
            return parser.parse_element();
        }
    }
}
