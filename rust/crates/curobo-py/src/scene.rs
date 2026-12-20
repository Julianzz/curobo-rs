// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_collision::{Cuboid, Scene as CollisionScene, SceneCapacity, Sphere};
use curobo_core::Se3;
use pyo3::prelude::*;

use crate::error::{pose_to_se3, require_finite, value_error};

#[derive(Clone)]
struct CuboidSpec {
    name: String,
    pose: Se3,
    dimensions: [f32; 3],
}

#[derive(Clone)]
struct SphereSpec {
    name: String,
    pose: Se3,
    radius: f32,
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct Scene {
    cuboids: Vec<CuboidSpec>,
    spheres: Vec<SphereSpec>,
}

#[pymethods]
impl Scene {
    #[new]
    fn new() -> Self {
        Self {
            cuboids: Vec::new(),
            spheres: Vec::new(),
        }
    }

    fn add_cuboid(&mut self, name: &str, pose: [f32; 7], dimensions: [f32; 3]) -> PyResult<()> {
        require_finite("cuboid dimensions", &dimensions)?;
        let pose = pose_to_se3("cuboid pose", pose)?;
        self.cuboids.push(CuboidSpec {
            name: name.to_owned(),
            pose,
            dimensions,
        });
        Ok(())
    }

    fn add_sphere(&mut self, name: &str, pose: [f32; 7], radius: f32) -> PyResult<()> {
        require_finite("sphere radius", &[radius])?;
        let pose = pose_to_se3("sphere pose", pose)?;
        self.spheres.push(SphereSpec {
            name: name.to_owned(),
            pose,
            radius,
        });
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.cuboids.len() + self.spheres.len()
    }
}

impl Scene {
    pub(crate) fn build(&self) -> PyResult<CollisionScene> {
        let capacity = SceneCapacity {
            cuboid: self.cuboids.len().max(1),
            sphere: self.spheres.len().max(1),
            ..SceneCapacity::default()
        };
        let mut scene = CollisionScene::new(capacity);
        for spec in &self.cuboids {
            let cuboid = Cuboid::new(spec.name.clone(), spec.pose, spec.dimensions)
                .map_err(|error| value_error("cuboid obstacle", error))?;
            scene
                .add_cuboid(cuboid)
                .map_err(|error| value_error("add cuboid", error))?;
        }
        for spec in &self.spheres {
            let sphere = Sphere::new(spec.name.clone(), spec.pose, spec.radius)
                .map_err(|error| value_error("sphere obstacle", error))?;
            scene
                .add_sphere(sphere)
                .map_err(|error| value_error("add sphere", error))?;
        }
        Ok(scene)
    }
}
