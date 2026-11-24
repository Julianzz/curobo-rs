// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Builder for the public viewer scene data contract.

use std::path::Path;

use crate::{
    error::ViewerError,
    scene::{
        SceneObject, ViewerScene, ensure_unique, validate_mesh_path, validate_name,
        validate_positive, validate_vec3,
    },
};

/// Collects robot, sphere, trajectory, and scene data before serialization.
#[derive(Debug)]
pub struct ViewerSceneBuilder {
    pub(crate) scene: ViewerScene,
}

impl ViewerSceneBuilder {
    /// Append a robot link with an existing mesh asset.
    pub fn link(
        mut self,
        name: impl Into<String>,
        mesh_path: impl AsRef<Path>,
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let name = name.into();
        validate_name("link.name", &name)?;
        ensure_unique(
            "link.name",
            self.scene.links.iter().map(|link| link.name.as_str()),
            &name,
        )?;
        let mesh_path = mesh_path.as_ref().to_path_buf();
        validate_mesh_path(&name, &mesh_path)?;
        self.scene.links.push(crate::scene::RobotLink {
            name,
            mesh_path,
            pose,
        });
        Ok(self)
    }

    /// Append a collision sphere.
    pub fn sphere(
        mut self,
        name: impl Into<String>,
        radius: f32,
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let name = name.into();
        validate_name("sphere.name", &name)?;
        ensure_unique(
            "sphere.name",
            self.scene.spheres.iter().map(|sphere| sphere.name.as_str()),
            &name,
        )?;
        validate_positive("sphere.radius", radius)?;
        self.scene
            .spheres
            .push(crate::scene::ViewerSphere { name, radius, pose });
        Ok(self)
    }

    /// Append a sampled trajectory transform.
    pub fn trajectory_frame(
        mut self,
        trajectory: impl Into<String>,
        time_s: f32,
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let trajectory = trajectory.into();
        validate_name("trajectory.name", &trajectory)?;
        if !time_s.is_finite() || time_s < 0.0 {
            return Err(ViewerError::invalid(
                "trajectory.time_s",
                "must be finite and non-negative",
            ));
        }
        self.scene.trajectories.push(crate::scene::TrajectoryFrame {
            trajectory,
            time_s,
            pose,
        });
        Ok(self)
    }

    /// Append a cuboid obstacle.
    pub fn cuboid(
        mut self,
        name: impl Into<String>,
        dims: [f32; 3],
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let name = name.into();
        self = self.validate_scene_name(&name)?;
        validate_vec3("scene_object.dims", dims)?;
        if dims.iter().any(|value| *value <= 0.0) {
            return Err(ViewerError::invalid(
                "scene_object.dims",
                "must be positive",
            ));
        }
        self.scene
            .scene_objects
            .push(SceneObject::Cuboid { name, dims, pose });
        Ok(self)
    }

    /// Append a spherical obstacle.
    pub fn scene_sphere(
        mut self,
        name: impl Into<String>,
        radius: f32,
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let name = name.into();
        self = self.validate_scene_name(&name)?;
        validate_positive("scene_object.radius", radius)?;
        self.scene
            .scene_objects
            .push(SceneObject::Sphere { name, radius, pose });
        Ok(self)
    }

    /// Append a mesh obstacle with an existing mesh asset.
    pub fn scene_mesh(
        mut self,
        name: impl Into<String>,
        mesh_path: impl AsRef<Path>,
        pose: crate::scene::ViewerPose,
    ) -> Result<Self, ViewerError> {
        let name = name.into();
        self = self.validate_scene_name(&name)?;
        let mesh_path = mesh_path.as_ref().to_path_buf();
        validate_mesh_path(&name, &mesh_path)?;
        self.scene.scene_objects.push(SceneObject::Mesh {
            name,
            mesh_path,
            pose,
        });
        Ok(self)
    }

    /// Finish the scene.
    pub fn build(self) -> ViewerScene {
        self.scene
    }

    fn validate_scene_name(self, name: &str) -> Result<Self, ViewerError> {
        validate_name("scene_object.name", name)?;
        ensure_unique(
            "scene_object.name",
            self.scene.scene_objects.iter().map(|object| object.name()),
            name,
        )?;
        Ok(self)
    }
}
