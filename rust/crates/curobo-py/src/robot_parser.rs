// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for URDF robot-description parsing.
//!
//! [`UrdfRobotParser`] wraps [`curobo_model::UrdfModel`] and exposes the parsed
//! links, joints, inertial properties, visual/collision geometry, and parent
//! transforms that `curobo.robot_parser.UrdfRobotParser` provides. Parsing is
//! pure Rust: `yourdfpy`, `lxml`, `trimesh`, and `torch` are never imported.

use std::collections::HashMap;
use std::path::Path;

use curobo_model::{
    ConfigError, CuroboJointType, Joint, JointLimits, JointType, Link, LinkGeometry, LinkShape,
    MeshRef, Origin, UrdfModel,
};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::error::value_error;

fn model_error(context: &str, error: ConfigError) -> PyErr {
    match error {
        ConfigError::Io { path, message } => PyFileNotFoundError::new_err(format!(
            "curobo_py: {context}: failed to read {path}: {message}"
        )),
        other => value_error(context, other),
    }
}

fn require_link<'a>(model: &'a UrdfModel, link_name: &str, context: &str) -> PyResult<&'a Link> {
    model
        .link(link_name)
        .ok_or_else(|| value_error(context, format!("unknown link '{link_name}'")))
}

fn limits_for(joint: &Joint, context: &str) -> PyResult<JointLimits> {
    joint.limits.ok_or_else(|| {
        value_error(
            context,
            format!(
                "Joint {} of type {} has no <limit> element",
                joint.name,
                joint.joint_type.as_str()
            ),
        )
    })
}

fn positive_joint_type_name(kind: CuroboJointType) -> &'static str {
    match kind {
        CuroboJointType::XPrismNeg => "X_PRISM",
        CuroboJointType::YPrismNeg => "Y_PRISM",
        CuroboJointType::ZPrismNeg => "Z_PRISM",
        CuroboJointType::XRotNeg => "X_ROT",
        CuroboJointType::YRotNeg => "Y_ROT",
        CuroboJointType::ZRotNeg => "Z_ROT",
        other => other.name(),
    }
}

fn affine_3x4(origin: &Origin) -> Vec<f32> {
    let matrix = origin.matrix;
    vec![
        matrix[0][0],
        matrix[0][1],
        matrix[0][2],
        matrix[0][3],
        matrix[1][0],
        matrix[1][1],
        matrix[1][2],
        matrix[1][3],
        matrix[2][0],
        matrix[2][1],
        matrix[2][2],
        matrix[2][3],
    ]
}

fn flat_matrix(origin: &Origin) -> Vec<f32> {
    origin
        .matrix
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect()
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

fn multiply4(left: [[f32; 4]; 4], right: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (column, value) in out_row.iter_mut().enumerate() {
            *value = (0..4).map(|k| left[row][k] * right[k][column]).sum();
        }
    }
    out
}

fn motion_matrix(joint: &Joint, value: f32) -> [[f32; 4]; 4] {
    let mut motion = [
        [1.0f32, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if value == 0.0 {
        return motion;
    }
    let axis = if joint.curobo_type.is_negative() {
        [-joint.axis[0], -joint.axis[1], -joint.axis[2]]
    } else {
        joint.axis
    };
    match joint.joint_type {
        JointType::Revolute | JointType::Continuous => {
            let [x, y, z] = axis;
            let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
            let mut skew_squared = [[0.0f32; 3]; 3];
            for (row, row_values) in skew_squared.iter_mut().enumerate() {
                for (column, value) in row_values.iter_mut().enumerate() {
                    *value = (0..3).map(|k| skew[row][k] * skew[k][column]).sum();
                }
            }
            let sin = value.sin();
            let cos_term = 1.0 - value.cos();
            for row in 0..3 {
                for column in 0..3 {
                    let identity = if row == column { 1.0 } else { 0.0 };
                    motion[row][column] =
                        identity + sin * skew[row][column] + cos_term * skew_squared[row][column];
                }
            }
        }
        JointType::Prismatic => {
            for (index, component) in axis.iter().enumerate() {
                motion[index][3] = component * value;
            }
        }
        JointType::Fixed => {}
    }
    motion
}

/// URDF robot parser over `curobo_model::UrdfModel`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct UrdfRobotParser {
    model: UrdfModel,
}

#[pymethods]
impl UrdfRobotParser {
    #[new]
    fn new(urdf_path: String) -> PyResult<Self> {
        if urdf_path.trim().is_empty() {
            return Err(value_error(
                "UrdfRobotParser",
                "urdf_path must be a non-empty string",
            ));
        }
        let model = UrdfModel::from_file(&urdf_path)
            .map_err(|error| model_error("UrdfRobotParser", error))?;
        Ok(Self { model })
    }

    #[getter]
    fn root_link(&self) -> String {
        self.model.root_link.clone()
    }

    fn get_link_names_from_urdf(&self) -> Vec<String> {
        self.model
            .links
            .iter()
            .map(|link| link.name.clone())
            .collect()
    }

    fn get_joint_names_from_urdf(&self) -> Vec<String> {
        self.model
            .joints
            .iter()
            .map(|joint| joint.name.clone())
            .collect()
    }

    fn joint_topology(&self) -> Vec<(String, String, String)> {
        self.model
            .joints
            .iter()
            .map(|joint| {
                (
                    joint.name.clone(),
                    joint.parent.clone(),
                    joint.child.clone(),
                )
            })
            .collect()
    }

    fn get_actuated_joint_names(&self) -> Vec<String> {
        self.model.actuated_joint_names.clone()
    }

    fn get_mimic_joint_map(&self) -> Vec<(String, String)> {
        self.model.mimic_joint_map.clone()
    }

    fn get_urdf_string(&self) -> String {
        self.model.to_urdf_string()
    }

    fn add_absolute_path_to_link_meshes(&mut self, mesh_dir: String) {
        let root = Path::new(&mesh_dir);
        for link in &mut self.model.links {
            for geometry in link
                .visual_geometry
                .iter_mut()
                .chain(link.collision_geometry.iter_mut())
            {
                if let LinkShape::Mesh(mesh) = &mut geometry.shape {
                    mesh.filename = root.join(&mesh.filename).to_string_lossy().into_owned();
                }
            }
            link.visual_meshes = mesh_refs(&link.visual_geometry);
            link.collision_meshes = mesh_refs(&link.collision_geometry);
        }
    }

    fn has_link_mass(&self, link_name: String) -> bool {
        self.model
            .link(&link_name)
            .is_some_and(|link| link.has_mass)
    }

    fn link_inertial(&self, link_name: String) -> PyResult<(f32, Vec<f32>, Vec<f32>)> {
        let link = require_link(&self.model, &link_name, "UrdfRobotParser.get_link_inertial")?;
        Ok((
            link.inertial.mass,
            link.inertial.com.to_vec(),
            link.inertial.inertia.to_vec(),
        ))
    }

    fn link_parameters<'py>(
        &self,
        py: Python<'py>,
        link_name: String,
        base: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let context = "UrdfRobotParser.get_link_parameters";
        let link = require_link(&self.model, &link_name, context)?;
        let result = PyDict::new(py);
        result.set_item("link_name", link.name.as_str())?;
        result.set_item("link_mass", link.inertial.mass)?;
        result.set_item("link_com", link.inertial.com.to_vec())?;
        result.set_item("link_inertia", link.inertial.inertia.to_vec())?;
        if base {
            result.set_item("parent_link_name", py.None())?;
            result.set_item(
                "fixed_transform",
                vec![
                    1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                ],
            )?;
            result.set_item("joint_name", "base_joint")?;
            result.set_item("joint_id", 0usize)?;
            result.set_item("joint_type", "FIXED")?;
            result.set_item("joint_limits", py.None())?;
            result.set_item("joint_axis", py.None())?;
            result.set_item("joint_offset", vec![1.0f32, 0.0])?;
            result.set_item("joint_velocity_limits", vec![-2.0f32, 2.0])?;
            result.set_item("joint_effort_limit", vec![10000.0f32])?;
            result.set_item("mimic_joint_name", py.None())?;
            return Ok(result);
        }
        let found = self
            .model
            .joints
            .iter()
            .enumerate()
            .find(|(_, joint)| joint.child == link_name);
        let Some((joint_id, joint)) = found else {
            return Err(value_error(
                context,
                format!("link '{link_name}' has no parent joint"),
            ));
        };
        result.set_item("parent_link_name", joint.parent.as_str())?;
        result.set_item("joint_id", joint_id)?;
        result.set_item("fixed_transform", affine_3x4(&joint.origin))?;
        let mut joint_offset = [1.0f32, 0.0];
        let mut joint_name = joint.name.clone();
        let mut mimic_joint_name: Option<String> = None;
        let mut joint_axis: Option<Vec<f32>> = None;
        let mut joint_limits: Option<Vec<f32>> = None;
        let mut velocity_limits = vec![-2.0f32, 2.0];
        let mut effort_limit = vec![10000.0f32];
        let joint_type_name = positive_joint_type_name(joint.curobo_type);
        if joint.curobo_type != CuroboJointType::Fixed {
            if let Some(mimic) = &joint.mimic {
                joint_offset = [mimic.multiplier, mimic.offset];
                let active_joint = self.model.joint(&mimic.joint).ok_or_else(|| {
                    value_error(
                        context,
                        format!(
                            "mimic joint '{}' references unknown active joint '{}'",
                            joint.name, mimic.joint
                        ),
                    )
                })?;
                let limits = limits_for(active_joint, context)?;
                joint_limits = Some(vec![limits.lower, limits.upper]);
                velocity_limits = vec![-limits.velocity, limits.velocity];
                effort_limit = vec![limits.effort];
                joint_name = mimic.joint.clone();
                mimic_joint_name = Some(joint.name.clone());
            } else {
                let limits = limits_for(joint, context)?;
                joint_limits = Some(vec![limits.lower, limits.upper]);
                velocity_limits = vec![-limits.velocity, limits.velocity];
                effort_limit = vec![limits.effort];
            }
            let mut axis = joint.axis;
            if joint.curobo_type.is_negative() {
                joint_offset = [-joint_offset[0], -joint_offset[1]];
                axis = axis.map(f32::abs);
            }
            joint_axis = Some(axis.to_vec());
        }
        result.set_item("joint_type", joint_type_name)?;
        result.set_item("joint_limits", joint_limits)?;
        result.set_item("joint_axis", joint_axis)?;
        result.set_item("joint_offset", joint_offset.to_vec())?;
        result.set_item("joint_velocity_limits", velocity_limits)?;
        result.set_item("joint_effort_limit", effort_limit)?;
        result.set_item("mimic_joint_name", mimic_joint_name)?;
        result.set_item("joint_name", joint_name)?;
        Ok(result)
    }

    fn get_parent_transform(
        &self,
        link_name: String,
        joint_positions: Vec<(String, f32)>,
    ) -> PyResult<Option<(String, Vec<f32>)>> {
        let context = "UrdfRobotParser.get_parent_transform";
        if joint_positions.iter().any(|(_, value)| !value.is_finite()) {
            return Err(value_error(
                context,
                "joint_positions contains a non-finite value",
            ));
        }
        let Some(joint) = self
            .model
            .joints
            .iter()
            .find(|joint| joint.child == link_name)
        else {
            return Ok(None);
        };
        let positions: HashMap<&str, f32> = joint_positions
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        let mut value = *positions.get(joint.name.as_str()).unwrap_or(&0.0);
        if let Some(mimic) = &joint.mimic {
            value = mimic.multiplier * *positions.get(mimic.joint.as_str()).unwrap_or(&0.0)
                + mimic.offset;
        }
        let motion = motion_matrix(joint, value);
        let pose = multiply4(joint.origin.matrix, motion);
        Ok(Some((
            joint.parent.clone(),
            pose.iter().flat_map(|row| row.iter().copied()).collect(),
        )))
    }

    fn link_geometry<'py>(
        &self,
        py: Python<'py>,
        link_name: String,
        use_collision_mesh: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let context = "UrdfRobotParser.get_link_geometry";
        let link = require_link(&self.model, &link_name, context)?;
        let geometries = if use_collision_mesh {
            &link.collision_geometry
        } else {
            &link.visual_geometry
        };
        let list = PyList::empty(py);
        for geometry in geometries {
            let item = PyDict::new(py);
            match &geometry.name {
                Some(name) => item.set_item("name", name.as_str())?,
                None => item.set_item("name", py.None())?,
            }
            item.set_item("origin", flat_matrix(&geometry.origin))?;
            match &geometry.shape {
                LinkShape::Mesh(mesh) => {
                    item.set_item("type", "mesh")?;
                    item.set_item("filename", mesh.filename.as_str())?;
                    match mesh.scale {
                        Some(scale) => item.set_item("scale", scale.to_vec())?,
                        None => item.set_item("scale", py.None())?,
                    }
                }
                LinkShape::Box { size } => {
                    item.set_item("type", "box")?;
                    item.set_item("size", size.to_vec())?;
                }
                LinkShape::Sphere { radius } => {
                    item.set_item("type", "sphere")?;
                    item.set_item("radius", *radius)?;
                }
                LinkShape::Cylinder { radius, length } => {
                    item.set_item("type", "cylinder")?;
                    item.set_item("radius", *radius)?;
                    item.set_item("length", *length)?;
                }
            }
            list.append(item)?;
        }
        Ok(list)
    }
}
