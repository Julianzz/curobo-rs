// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public data contract consumed by the viewer data builder and USDA writer.

use std::path::{Path, PathBuf};

use curobo_types::Pose;

use crate::error::ViewerError;

/// Rigid transform in metres and radians, with a normalized `wxyz` quaternion.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerPose {
    /// Translation `[x, y, z]`.
    pub position: [f32; 3],
    /// Rotation `[w, x, y, z]`.
    pub quaternion: [f32; 4],
}

impl ViewerPose {
    /// Build and normalize a pose from position and `wxyz` quaternion arrays.
    pub fn new(position: [f32; 3], quaternion: [f32; 4]) -> Result<Self, ViewerError> {
        if !position.iter().all(|value| value.is_finite()) {
            return Err(ViewerError::invalid(
                "pose.position",
                "values must be finite",
            ));
        }
        if !quaternion.iter().all(|value| value.is_finite()) {
            return Err(ViewerError::invalid(
                "pose.quaternion",
                "values must be finite",
            ));
        }
        let norm = quaternion
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(ViewerError::invalid(
                "pose.quaternion",
                "norm must be positive",
            ));
        }
        Ok(Self {
            position,
            quaternion: quaternion.map(|value| value / norm),
        })
    }

    /// Identity transform at the origin.
    pub fn identity() -> Self {
        Self {
            position: [0.0; 3],
            quaternion: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Convert the first pose row of a cuRobo [`Pose`] into viewer form.
    pub fn from_pose(pose: &Pose) -> Result<Self, ViewerError> {
        let position = pose.position();
        let quaternion = pose.quaternion();
        if position.rank() != 2
            || quaternion.rank() != 2
            || position.shape()[0] == 0
            || position.shape()[0] != quaternion.shape()[0]
            || position.shape()[1] != 3
            || quaternion.shape()[1] != 4
        {
            return Err(ViewerError::invalid(
                "pose",
                "expected matching [N, 3] and [N, 4] tensors",
            ));
        }
        let get = |tensor: &curobo_types::Tensor,
                   index: [usize; 2],
                   what: &'static str|
         -> Result<f32, ViewerError> {
            tensor
                .get(&index)
                .map_err(|error| ViewerError::invalid(what, error.to_string()))
        };
        Self::new(
            [
                get(position, [0, 0], "pose.position.x")?,
                get(position, [0, 1], "pose.position.y")?,
                get(position, [0, 2], "pose.position.z")?,
            ],
            [
                get(quaternion, [0, 0], "pose.quaternion.w")?,
                get(quaternion, [0, 1], "pose.quaternion.x")?,
                get(quaternion, [0, 2], "pose.quaternion.y")?,
                get(quaternion, [0, 3], "pose.quaternion.z")?,
            ],
        )
    }

    /// Convert back to a single-row cuRobo [`Pose`].
    pub fn to_pose(&self) -> Result<Pose, curobo_types::TypeError> {
        Pose::from_xyz_wxyz(self.position, self.quaternion)
    }
}

/// A robot link's visual mesh and transform.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotLink {
    /// USD prim-safe link name.
    pub name: String,
    /// Path to the mesh asset.
    pub mesh_path: PathBuf,
    /// Link transform.
    pub pose: ViewerPose,
}

/// A collision sphere rendered alongside the robot.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerSphere {
    /// USD prim-safe sphere name.
    pub name: String,
    /// Sphere radius in metres.
    pub radius: f32,
    /// Sphere transform.
    pub pose: ViewerPose,
}

/// One sampled trajectory transform.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajectoryFrame {
    /// Name grouping frames into one trajectory.
    pub trajectory: String,
    /// Timestamp in seconds.
    pub time_s: f32,
    /// Tool or link transform at this timestamp.
    pub pose: ViewerPose,
}

/// A static scene obstacle.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneObject {
    /// Axis-aligned cuboid obstacle.
    Cuboid {
        /// USD prim-safe object name.
        name: String,
        /// Full extents `[x, y, z]` in metres.
        dims: [f32; 3],
        /// Object transform.
        pose: ViewerPose,
    },
    /// Spherical obstacle.
    Sphere {
        /// USD prim-safe object name.
        name: String,
        /// Radius in metres.
        radius: f32,
        /// Object transform.
        pose: ViewerPose,
    },
    /// Mesh obstacle.
    Mesh {
        /// USD prim-safe object name.
        name: String,
        /// Path to the mesh asset.
        mesh_path: PathBuf,
        /// Object transform.
        pose: ViewerPose,
    },
}

impl SceneObject {
    /// Object name used as the USD prim name.
    pub fn name(&self) -> &str {
        match self {
            Self::Cuboid { name, .. } | Self::Sphere { name, .. } | Self::Mesh { name, .. } => name,
        }
    }

    /// Object transform.
    pub fn pose(&self) -> &ViewerPose {
        match self {
            Self::Cuboid { pose, .. } | Self::Sphere { pose, .. } | Self::Mesh { pose, .. } => pose,
        }
    }
}

/// Ordered viewer scene data shared by the viewer and USDA writer.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerScene {
    pub(crate) robot_name: String,
    pub(crate) links: Vec<RobotLink>,
    pub(crate) spheres: Vec<ViewerSphere>,
    pub(crate) trajectories: Vec<TrajectoryFrame>,
    pub(crate) scene_objects: Vec<SceneObject>,
}

impl ViewerScene {
    /// Start building a scene with a non-empty robot name.
    pub fn builder(
        robot_name: impl Into<String>,
    ) -> Result<crate::builder::ViewerSceneBuilder, ViewerError> {
        let robot_name = robot_name.into();
        if robot_name.is_empty() {
            return Err(ViewerError::EmptyRobotName);
        }
        validate_name("robot.name", &robot_name)?;
        Ok(crate::builder::ViewerSceneBuilder {
            scene: Self {
                robot_name,
                links: Vec::new(),
                spheres: Vec::new(),
                trajectories: Vec::new(),
                scene_objects: Vec::new(),
            },
        })
    }

    /// Robot name written to the USDA robot prim.
    pub fn robot_name(&self) -> &str {
        &self.robot_name
    }

    /// Robot links in insertion order.
    pub fn links(&self) -> &[RobotLink] {
        &self.links
    }

    /// Collision spheres in insertion order.
    pub fn spheres(&self) -> &[ViewerSphere] {
        &self.spheres
    }

    /// Trajectory frames in insertion order.
    pub fn trajectories(&self) -> &[TrajectoryFrame] {
        &self.trajectories
    }

    /// Static scene objects in insertion order.
    pub fn scene_objects(&self) -> &[SceneObject] {
        &self.scene_objects
    }
}

pub(crate) fn validate_name(what: &'static str, name: &str) -> Result<(), ViewerError> {
    let bytes = name.as_bytes();
    let valid = !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
    if valid {
        Ok(())
    } else {
        Err(ViewerError::invalid(
            what,
            "must be a non-empty alphanumeric USD prim identifier",
        ))
    }
}

pub(crate) fn ensure_unique<'a>(
    what: &'static str,
    mut existing: impl Iterator<Item = &'a str>,
    name: &str,
) -> Result<(), ViewerError> {
    if existing.any(|other| other == name) {
        Err(ViewerError::invalid(
            what,
            format!("duplicate name: {name}"),
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn validate_mesh_path(link: &str, path: &Path) -> Result<(), ViewerError> {
    if path.as_os_str().is_empty() || !path.exists() {
        return Err(ViewerError::MissingMesh {
            link: link.to_owned(),
            path: path.to_string_lossy().into_owned(),
        });
    }
    Ok(())
}

pub(crate) fn validate_vec3(what: &'static str, values: [f32; 3]) -> Result<(), ViewerError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ViewerError::invalid(what, "values must be finite"))
    }
}

pub(crate) fn validate_positive(what: &'static str, value: f32) -> Result<(), ViewerError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ViewerError::invalid(what, "must be finite and positive"))
    }
}
