// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! USDA serialization for the public viewer data contract.

use std::{fmt::Write as _, fs, path::Path};

use crate::{
    error::ViewerError,
    scene::{SceneObject, ViewerPose, ViewerScene},
};

/// Writes viewer scene data to USDA text or a file.
#[derive(Clone, Copy, Debug, Default)]
pub struct UsdWriter;

impl UsdWriter {
    /// Create a writer with the default schema.
    pub fn new() -> Self {
        Self
    }

    /// Serialize a scene to USDA text.
    pub fn to_usda(&self, scene: &ViewerScene) -> Result<String, ViewerError> {
        let mut out = String::new();
        line(&mut out, 0, "#usda 1.0");
        line(&mut out, 0, "(");
        line(&mut out, 1, "defaultPrim = \"World\"");
        line(&mut out, 1, "upAxis = \"Z\"");
        line(&mut out, 1, "metersPerUnit = 1");
        line(&mut out, 0, ")");
        line(&mut out, 0, "def Xform \"World\" {");

        line(&mut out, 1, "def Xform \"Robot\" {");
        line(&mut out, 2, "custom string curobo:kind = \"robot\"");
        line(
            &mut out,
            2,
            format!("custom string curobo:name = {}", quoted(scene.robot_name())),
        );
        line(&mut out, 1, "}");
        for link in scene.links() {
            line(&mut out, 1, format!("def Xform {} {{", quoted(&link.name)));
            line(&mut out, 2, "custom string curobo:kind = \"robot_link\"");
            write_pose(&mut out, 2, &link.pose);
            line(
                &mut out,
                2,
                format!("asset inputs:file = {}", asset(&link.mesh_path)?),
            );
            line(&mut out, 1, "}");
        }

        line(&mut out, 1, "def Xform \"Spheres\" {");
        line(&mut out, 1, "}");
        for sphere in scene.spheres() {
            line(
                &mut out,
                1,
                format!("def Sphere {} {{", quoted(&sphere.name)),
            );
            line(&mut out, 2, "custom string curobo:kind = \"sphere\"");
            line(&mut out, 2, format!("float radius = {}", sphere.radius));
            write_pose(&mut out, 2, &sphere.pose);
            line(&mut out, 1, "}");
        }

        line(&mut out, 1, "def Xform \"Trajectories\" {");
        line(&mut out, 1, "}");
        for frame in scene.trajectories() {
            line(
                &mut out,
                1,
                format!("def Xform \"frame{}\" {{", frame.trajectory),
            );
            line(
                &mut out,
                2,
                "custom string curobo:kind = \"trajectory_frame\"",
            );
            line(
                &mut out,
                2,
                format!(
                    "custom string curobo:trajectory = {}",
                    quoted(&frame.trajectory)
                ),
            );
            line(
                &mut out,
                2,
                format!("custom float curobo:time = {}", frame.time_s),
            );
            write_pose(&mut out, 2, &frame.pose);
            line(&mut out, 1, "}");
        }

        line(&mut out, 1, "def Xform \"Scene\" {");
        line(&mut out, 1, "}");
        for object in scene.scene_objects() {
            match object {
                SceneObject::Cuboid { name, dims, pose } => {
                    line(&mut out, 1, format!("def Cube {} {{", quoted(name)));
                    line(&mut out, 2, "custom string curobo:kind = \"scene_cuboid\"");
                    line(&mut out, 2, format!("double3 size = {}", vec3(*dims)));
                    write_pose(&mut out, 2, pose);
                    line(&mut out, 1, "}");
                }
                SceneObject::Sphere { name, radius, pose } => {
                    line(&mut out, 1, format!("def Sphere {} {{", quoted(name)));
                    line(&mut out, 2, "custom string curobo:kind = \"scene_sphere\"");
                    line(&mut out, 2, format!("float radius = {radius}"));
                    write_pose(&mut out, 2, pose);
                    line(&mut out, 1, "}");
                }
                SceneObject::Mesh {
                    name,
                    mesh_path,
                    pose,
                } => {
                    line(&mut out, 1, format!("def Xform {} {{", quoted(name)));
                    line(&mut out, 2, "custom string curobo:kind = \"scene_mesh\"");
                    write_pose(&mut out, 2, pose);
                    line(
                        &mut out,
                        2,
                        format!("asset inputs:file = {}", asset(mesh_path)?),
                    );
                    line(&mut out, 1, "}");
                }
            }
        }
        line(&mut out, 0, "}");
        Ok(out)
    }

    /// Serialize a scene to `path`, rejecting an invalid output directory.
    pub fn write_file(
        &self,
        scene: &ViewerScene,
        path: impl AsRef<Path>,
    ) -> Result<(), ViewerError> {
        let text = self.to_usda(scene)?;
        let path = path.as_ref();
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(ViewerError::io(
                path,
                format!("output directory does not exist: {}", parent.display()),
            ));
        }
        fs::write(path, text).map_err(|error| ViewerError::io(path, error.to_string()))
    }
}

fn line(out: &mut String, indent: usize, text: impl std::fmt::Display) {
    let _ = writeln!(out, "{}{}", "    ".repeat(indent), text);
}

fn write_pose(out: &mut String, indent: usize, pose: &ViewerPose) {
    line(
        out,
        indent,
        format!("double3 xformOp:translate = {}", vec3(pose.position)),
    );
    line(
        out,
        indent,
        format!("quatf xformOp:orient = {}", vec4(pose.quaternion)),
    );
    line(
        out,
        indent,
        "uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]",
    );
}

fn vec3(values: [f32; 3]) -> String {
    format!("({}, {}, {})", values[0], values[1], values[2])
}

fn vec4(values: [f32; 4]) -> String {
    format!(
        "({}, {}, {}, {})",
        values[0], values[1], values[2], values[3]
    )
}

fn quoted(value: &str) -> String {
    format!("\"{value}\"")
}

fn asset(path: &Path) -> Result<String, ViewerError> {
    let text = path
        .to_str()
        .ok_or_else(|| ViewerError::invalid("mesh.path", "must be UTF-8"))?;
    if text.contains('@') || text.contains('\n') {
        return Err(ViewerError::invalid(
            "mesh.path",
            "contains a USDA delimiter",
        ));
    }
    Ok(format!("@{text}@"))
}
