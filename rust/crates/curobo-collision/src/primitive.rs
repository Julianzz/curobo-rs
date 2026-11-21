// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Obstacle primitives and their analytic local-frame signed distance functions.
//!
//! Every function here mirrors the corresponding cuRobo data module
//! (`data_cuboid`, `data_capsule`, `data_cylinder`, `data_voxel`): the query
//! point is transformed into the obstacle frame by the scene and the local
//! signed distance is negative inside the obstacle and positive outside.

use curobo_types::{Se3, Vec3};

use crate::error::SceneError;

/// Segment length below which a capsule endpoint becomes a point.
pub(crate) const SDF_EPS: f32 = 1.0e-6;

pub(crate) fn require_finite(field: &'static str, value: f32) -> Result<(), SceneError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SceneError::NonFinite { field, value })
    }
}

pub(crate) fn require_non_negative(field: &'static str, value: f32) -> Result<(), SceneError> {
    require_finite(field, value)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(SceneError::OutOfRange {
            field,
            requirement: "non-negative",
            value,
        })
    }
}

pub(crate) fn require_positive(field: &'static str, value: f32) -> Result<(), SceneError> {
    require_finite(field, value)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(SceneError::OutOfRange {
            field,
            requirement: "positive",
            value,
        })
    }
}

pub(crate) trait Primitive {
    fn pose(&self) -> Se3;
    fn set_pose(&mut self, pose: Se3);
    fn local_sdf(&self, local: Vec3) -> f32;
}

/// Oriented box with full extents along its local axes.
#[derive(Clone, Debug)]
pub struct Cuboid {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the box frame.
    pub pose: Se3,
    /// Full extents `[x, y, z]` in meters.
    pub dimensions: [f32; 3],
}

impl Cuboid {
    /// Build a cuboid after checking that its extents are finite and non-negative.
    pub fn new(
        name: impl Into<String>,
        pose: Se3,
        dimensions: [f32; 3],
    ) -> Result<Self, SceneError> {
        let cuboid = Self {
            name: name.into(),
            pose,
            dimensions,
        };
        cuboid.validate()?;
        Ok(cuboid)
    }

    pub(crate) fn validate(&self) -> Result<(), SceneError> {
        for (axis, &extent) in ["x", "y", "z"].iter().zip(self.dimensions.iter()) {
            require_non_negative(
                match *axis {
                    "x" => "cuboid x extent",
                    "y" => "cuboid y extent",
                    _ => "cuboid z extent",
                },
                extent,
            )?;
        }
        Ok(())
    }
}

impl Primitive for Cuboid {
    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        let half = [
            self.dimensions[0] * 0.5,
            self.dimensions[1] * 0.5,
            self.dimensions[2] * 0.5,
        ];
        let qx = local.x().abs() - half[0];
        let qy = local.y().abs() - half[1];
        let qz = local.z().abs() - half[2];
        let cx = qx.max(0.0);
        let cy = qy.max(0.0);
        let cz = qz.max(0.0);
        let outside = (cx * cx + cy * cy + cz * cz).sqrt();
        outside + qx.max(qy).max(qz).min(0.0)
    }
}

/// Capsule: the Minkowski sum of a local-frame segment and a sphere.
#[derive(Clone, Debug)]
pub struct Capsule {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the capsule frame.
    pub pose: Se3,
    /// Local-frame segment start in meters.
    pub base: [f32; 3],
    /// Local-frame segment end in meters.
    pub tip: [f32; 3],
    /// Sphere radius in meters.
    pub radius: f32,
}

impl Capsule {
    /// Build a capsule after checking its endpoints and radius.
    pub fn new(
        name: impl Into<String>,
        pose: Se3,
        base: [f32; 3],
        tip: [f32; 3],
        radius: f32,
    ) -> Result<Self, SceneError> {
        let capsule = Self {
            name: name.into(),
            pose,
            base,
            tip,
            radius,
        };
        capsule.validate()?;
        Ok(capsule)
    }

    pub(crate) fn validate(&self) -> Result<(), SceneError> {
        for (index, value) in self.base.iter().enumerate() {
            require_finite(
                match index {
                    0 => "capsule base x",
                    1 => "capsule base y",
                    _ => "capsule base z",
                },
                *value,
            )?;
        }
        for (index, value) in self.tip.iter().enumerate() {
            require_finite(
                match index {
                    0 => "capsule tip x",
                    1 => "capsule tip y",
                    _ => "capsule tip z",
                },
                *value,
            )?;
        }
        require_non_negative("capsule radius", self.radius)
    }

    fn base_vec(&self) -> Vec3 {
        Vec3::from_array(self.base).expect("validated capsule base")
    }

    fn tip_vec(&self) -> Vec3 {
        Vec3::from_array(self.tip).expect("validated capsule tip")
    }
}

impl Primitive for Capsule {
    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        let base = self.base_vec();
        let segment = self.tip_vec() - base;
        let length = segment.norm();
        let closest = if length > SDF_EPS {
            let axis = segment * (1.0 / length);
            let along = (local - base).dot(axis).clamp(0.0, length);
            base + axis * along
        } else {
            base
        };
        (local - closest).norm() - self.radius
    }
}

/// Finite cylinder aligned with its local `z` axis.
#[derive(Clone, Debug)]
pub struct Cylinder {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the cylinder frame.
    pub pose: Se3,
    /// Cylinder radius in meters.
    pub radius: f32,
    /// Full cylinder height in meters.
    pub height: f32,
}

impl Cylinder {
    /// Build a cylinder after checking its radius and height.
    pub fn new(
        name: impl Into<String>,
        pose: Se3,
        radius: f32,
        height: f32,
    ) -> Result<Self, SceneError> {
        let cylinder = Self {
            name: name.into(),
            pose,
            radius,
            height,
        };
        cylinder.validate()?;
        Ok(cylinder)
    }

    pub(crate) fn validate(&self) -> Result<(), SceneError> {
        require_non_negative("cylinder radius", self.radius)?;
        require_non_negative("cylinder height", self.height)
    }
}

impl Primitive for Cylinder {
    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        let radial = (local.x() * local.x() + local.y() * local.y()).sqrt();
        let radial_delta = radial - self.radius;
        let axial_delta = local.z().abs() - 0.5 * self.height;
        let outside_radial = radial_delta.max(0.0);
        let outside_axial = axial_delta.max(0.0);
        let outside = (outside_radial * outside_radial + outside_axial * outside_axial).sqrt();
        outside + radial_delta.max(axial_delta).min(0.0)
    }
}

/// Sphere centered at the obstacle frame's origin.
#[derive(Clone, Debug)]
pub struct Sphere {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the sphere center.
    pub pose: Se3,
    /// Sphere radius in meters.
    pub radius: f32,
}

impl Sphere {
    /// Build a sphere after checking its radius.
    pub fn new(name: impl Into<String>, pose: Se3, radius: f32) -> Result<Self, SceneError> {
        let sphere = Self {
            name: name.into(),
            pose,
            radius,
        };
        sphere.validate()?;
        Ok(sphere)
    }

    pub(crate) fn validate(&self) -> Result<(), SceneError> {
        require_non_negative("sphere radius", self.radius)
    }
}

impl Primitive for Sphere {
    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        local.norm() - self.radius
    }
}

/// Dense ESDF grid centered at the obstacle frame's origin.
///
/// Values are stored in C order (`x * ny * nz + y * nz + z`), matching the
/// Python `VoxelData` feature tensor and the C++ `VoxelGrid::esdf` layout.
#[derive(Clone, Debug)]
pub struct VoxelGrid {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the grid center.
    pub pose: Se3,
    /// Voxel counts `[nx, ny, nz]`.
    pub dimensions: [usize; 3],
    /// Voxel edge length in meters.
    pub voxel_size: f32,
    /// Signed distances at every voxel center, in C order.
    pub esdf: Vec<f32>,
    /// Value returned for queries outside the sampled region.
    pub max_distance: f32,
}

impl VoxelGrid {
    /// Python `VoxelGrid.voxel_size` default, in meters.
    pub const DEFAULT_VOXEL_SIZE: f32 = 0.02;

    /// C++ `SceneConfig::max_esdf_distance` default, in meters.
    pub const DEFAULT_MAX_ESDF_DISTANCE: f32 = 100.0;

    /// Build a grid with the Python default voxel size.
    pub fn new(
        name: impl Into<String>,
        pose: Se3,
        dimensions: [usize; 3],
        esdf: Vec<f32>,
    ) -> Result<Self, SceneError> {
        Self::with_voxel_size(name, pose, dimensions, Self::DEFAULT_VOXEL_SIZE, esdf)
    }

    /// Build a grid with an explicit voxel size.
    pub fn with_voxel_size(
        name: impl Into<String>,
        pose: Se3,
        dimensions: [usize; 3],
        voxel_size: f32,
        esdf: Vec<f32>,
    ) -> Result<Self, SceneError> {
        let grid = Self {
            name: name.into(),
            pose,
            dimensions,
            voxel_size,
            esdf,
            max_distance: Self::DEFAULT_MAX_ESDF_DISTANCE,
        };
        grid.validate()?;
        Ok(grid)
    }

    pub(crate) fn validate(&self) -> Result<(), SceneError> {
        for &dimension in &self.dimensions {
            if dimension == 0 {
                return Err(SceneError::OutOfRange {
                    field: "voxel grid dimension",
                    requirement: "positive",
                    value: 0.0,
                });
            }
        }
        require_positive("voxel size", self.voxel_size)?;
        require_positive("max esdf distance", self.max_distance)?;
        self.validate_features(&self.esdf)
    }

    pub(crate) fn set_esdf(&mut self, esdf: Vec<f32>) -> Result<(), SceneError> {
        self.validate_features(&esdf)?;
        self.esdf = esdf;
        Ok(())
    }

    fn voxel_count(&self) -> Result<usize, SceneError> {
        self.dimensions
            .iter()
            .try_fold(1usize, |count, &dimension| count.checked_mul(dimension))
            .ok_or(SceneError::VoxelOverflow {
                field: "voxel count",
            })
    }

    fn validate_features(&self, esdf: &[f32]) -> Result<(), SceneError> {
        let expected = self.voxel_count()?;
        if esdf.len() != expected {
            return Err(SceneError::VoxelShape {
                field: "feature count",
                expected,
                found: esdf.len(),
            });
        }
        if let Some(&value) = esdf.iter().find(|value| !value.is_finite()) {
            return Err(SceneError::NonFinite {
                field: "voxel esdf value",
                value,
            });
        }
        Ok(())
    }

    fn sample_nearest(&self, local: Vec3) -> f32 {
        let [nx, ny, nz] = self.dimensions;
        let offset = [
            nx as f32 * self.voxel_size * 0.5,
            ny as f32 * self.voxel_size * 0.5,
            nz as f32 * self.voxel_size * 0.5,
        ];
        let ix = ((local.x() + offset[0]) / self.voxel_size) as i32;
        let iy = ((local.y() + offset[1]) / self.voxel_size) as i32;
        let iz = ((local.z() + offset[2]) / self.voxel_size) as i32;
        if ix < 0 || iy < 0 || iz < 0 || ix >= nx as i32 || iy >= ny as i32 || iz >= nz as i32 {
            return self.max_distance;
        }
        let flat = ix as usize * (ny * nz) + iy as usize * nz + iz as usize;
        self.esdf[flat]
    }

    fn sample_trilinear(&self, local: Vec3) -> f32 {
        let [nx, ny, nz] = self.dimensions;
        let inv_voxel = 1.0 / self.voxel_size;
        let vx = local.x() * inv_voxel + nx as f32 * 0.5 - 0.5;
        let vy = local.y() * inv_voxel + ny as f32 * 0.5 - 0.5;
        let vz = local.z() * inv_voxel + nz as f32 * 0.5 - 0.5;

        let x0 = vx.floor() as i32;
        let y0 = vy.floor() as i32;
        let z0 = vz.floor() as i32;
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let z1 = z0 + 1;

        let fx = vx - x0 as f32;
        let fy = vy - y0 as f32;
        let fz = vz - z0 as f32;
        let fx1 = 1.0 - fx;
        let fy1 = 1.0 - fy;
        let fz1 = 1.0 - fz;

        let stride_x = (ny * nz) as isize;
        let stride_y = nz as isize;
        let base = x0 as isize * stride_x + y0 as isize * stride_y + z0 as isize;

        let x0_ok = x0 >= 0 && x0 < nx as i32;
        let x1_ok = x1 >= 0 && x1 < nx as i32;
        let y0_ok = y0 >= 0 && y0 < ny as i32;
        let y1_ok = y1 >= 0 && y1 < ny as i32;
        let z0_ok = z0 >= 0 && z0 < nz as i32;
        let z1_ok = z1 >= 0 && z1 < nz as i32;

        if x0_ok && x1_ok && y0_ok && y1_ok && z0_ok && z1_ok {
            let at = |offset: isize| self.esdf[(base + offset) as usize];
            let s000 = at(0);
            let s001 = at(1);
            let s010 = at(stride_y);
            let s011 = at(stride_y + 1);
            let s100 = at(stride_x);
            let s101 = at(stride_x + 1);
            let s110 = at(stride_x + stride_y);
            let s111 = at(stride_x + stride_y + 1);
            return s000 * fx1 * fy1 * fz1
                + s001 * fx1 * fy1 * fz
                + s010 * fx1 * fy * fz1
                + s011 * fx1 * fy * fz
                + s100 * fx * fy1 * fz1
                + s101 * fx * fy1 * fz
                + s110 * fx * fy * fz1
                + s111 * fx * fy * fz;
        }

        let corners = [
            (x0_ok, y0_ok, z0_ok, 0, fx1 * fy1 * fz1),
            (x0_ok, y0_ok, z1_ok, 1, fx1 * fy1 * fz),
            (x0_ok, y1_ok, z0_ok, stride_y, fx1 * fy * fz1),
            (x0_ok, y1_ok, z1_ok, stride_y + 1, fx1 * fy * fz),
            (x1_ok, y0_ok, z0_ok, stride_x, fx * fy1 * fz1),
            (x1_ok, y0_ok, z1_ok, stride_x + 1, fx * fy1 * fz),
            (x1_ok, y1_ok, z0_ok, stride_x + stride_y, fx * fy * fz1),
            (x1_ok, y1_ok, z1_ok, stride_x + stride_y + 1, fx * fy * fz),
        ];
        let mut weighted_sum = 0.0;
        let mut weight_sum = 0.0;
        for (valid_x, valid_y, valid_z, offset, weight) in corners {
            if valid_x && valid_y && valid_z {
                weighted_sum += self.esdf[(base + offset) as usize] * weight;
                weight_sum += weight;
            }
        }
        if weight_sum <= 0.0 {
            return self.max_distance;
        }
        weighted_sum / weight_sum
    }
}

impl Primitive for VoxelGrid {
    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        if self.dimensions.iter().any(|&dimension| dimension < 2) {
            self.sample_nearest(local)
        } else {
            self.sample_trilinear(local)
        }
    }
}
