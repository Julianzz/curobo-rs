// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Obstacle primitives and their analytic local-frame signed distance functions.
//!
//! Every function here mirrors the corresponding cuRobo data module
//! (`data_cuboid`, `data_capsule`, `data_cylinder`, `data_voxel`): the query
//! point is transformed into the obstacle frame by the scene and the local
//! signed distance is negative inside the obstacle and positive outside.
//!
//! Each primitive also reports the gradient of the negation of its signed
//! distance. cuRobo differentiates a penetration depth `-sdf + radius` with
//! respect to the query center, so `d(-sdf)/d(point)` is the direction every
//! collision cost steps along; it points into the obstacle. The last method, a
//! local bounding box, answers only the swept query: a sphere sweep outside it
//! cannot touch the obstacle.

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
    /// Caller-supplied obstacle name.
    ///
    /// Names are caller-owned metadata, not identity: a scene rejects a
    /// same-category duplicate name at insert time, mirroring Python's
    /// per-type name lists, while cross-category duplicates stay allowed.
    fn name(&self) -> &str;

    fn pose(&self) -> Se3;
    fn set_pose(&mut self, pose: Se3);
    fn local_sdf(&self, local: Vec3) -> f32;

    /// Local signed distance and the gradient of its negation.
    ///
    /// The gradient is `d(-sdf)/d(point)`, cuRobo's
    /// `compute_local_sdf_with_grad` contract, in the obstacle frame.
    /// `query_distance` is the query sphere's adjusted radius, which only a
    /// mesh needs to bound its closest-point search.
    fn local_sdf_with_gradient(&self, local: Vec3, query_distance: f32) -> (f32, Vec3);

    /// Local-frame `(center, half_extents)` of a box enclosing the obstacle.
    ///
    /// A sphere sweep outside this box, inflated by `radius_adjusted` and a
    /// scale-relative epsilon, cannot touch the obstacle. `None` means no
    /// rejection is sound for this query distance.
    fn swept_bounds(&self, radius_adjusted: f32) -> Option<(Vec3, Vec3)>;
}

fn component_min(first: Vec3, second: Vec3) -> Vec3 {
    Vec3::from_array([
        first.x().min(second.x()),
        first.y().min(second.y()),
        first.z().min(second.z()),
    ])
    .expect("a component minimum of finite vectors is finite")
}

fn component_max(first: Vec3, second: Vec3) -> Vec3 {
    Vec3::from_array([
        first.x().max(second.x()),
        first.y().max(second.y()),
        first.z().max(second.z()),
    ])
    .expect("a component maximum of finite vectors is finite")
}

/// Whether both half-sweeps of a sphere are separated from a local-frame box.
///
/// Mirrors `is_swept_sphere_outside_box` in `data_obstacle_bounds.py`: the box
/// spanning the current, previous, and following centers plus the two
/// midpoints is inflated by the adjusted radius and `1e-6` of the largest
/// coordinate scale involved, so a `false` result is the safe answer.
pub(crate) fn is_swept_sphere_outside_box(
    current: Vec3,
    previous: Vec3,
    following: Vec3,
    center: Vec3,
    half_extents: Vec3,
    radius_adjusted: f32,
) -> bool {
    let previous_midpoint = (current + previous) * 0.5;
    let following_midpoint = (current + following) * 0.5;
    let lower = component_min(
        current,
        component_min(previous_midpoint, following_midpoint),
    ) - center;
    let upper = component_max(
        current,
        component_max(previous_midpoint, following_midpoint),
    ) - center;
    let mut bound_scale = 1.0f32;
    for value in [
        center.x(),
        center.y(),
        center.z(),
        half_extents.x(),
        half_extents.y(),
        half_extents.z(),
    ] {
        bound_scale = bound_scale.max(value.abs());
    }
    let padding = radius_adjusted + 1.0e-6 * bound_scale;
    lower.x() > half_extents.x() + padding
        || lower.y() > half_extents.y() + padding
        || lower.z() > half_extents.z() + padding
        || upper.x() < -half_extents.x() - padding
        || upper.y() < -half_extents.y() - padding
        || upper.z() < -half_extents.z() - padding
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

impl Cuboid {
    /// Per-axis distance to the box surface: negative inside, positive outside.
    fn axis_deltas(&self, local: Vec3) -> [f32; 3] {
        [
            local.x().abs() - self.dimensions[0] * 0.5,
            local.y().abs() - self.dimensions[1] * 0.5,
            local.z().abs() - self.dimensions[2] * 0.5,
        ]
    }

    fn sdf_from_deltas(q: [f32; 3]) -> f32 {
        let cx = q[0].max(0.0);
        let cy = q[1].max(0.0);
        let cz = q[2].max(0.0);
        (cx * cx + cy * cy + cz * cz).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
    }
}

impl Primitive for Cuboid {
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        Self::sdf_from_deltas(self.axis_deltas(local))
    }

    fn local_sdf_with_gradient(&self, local: Vec3, _query_distance: f32) -> (f32, Vec3) {
        let q = self.axis_deltas(local);
        let sdf = Self::sdf_from_deltas(q);
        let outside = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
        let outside_distance =
            (outside[0] * outside[0] + outside[1] * outside[1] + outside[2] * outside[2]).sqrt();
        let coordinates = [local.x(), local.y(), local.z()];
        let mut gradient = [0.0f32; 3];
        if outside_distance > SDF_EPS {
            let inverse = -1.0 / outside_distance;
            for (axis, value) in gradient.iter_mut().enumerate() {
                *value = outside[axis] * inverse;
                if coordinates[axis] < 0.0 {
                    *value = -*value;
                }
            }
        } else {
            let maximum = q[0].max(q[1]).max(q[2]);
            let axis = if (q[0] - maximum).abs() < SDF_EPS {
                0
            } else if (q[1] - maximum).abs() < SDF_EPS {
                1
            } else {
                2
            };
            gradient[axis] = if coordinates[axis] < 0.0 { 1.0 } else { -1.0 };
        }
        (
            sdf,
            Vec3::from_array(gradient).expect("a box normal is a finite unit vector"),
        )
    }

    fn swept_bounds(&self, _radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        Some((
            Vec3::ZERO,
            Vec3::from_array([
                self.dimensions[0] * 0.5,
                self.dimensions[1] * 0.5,
                self.dimensions[2] * 0.5,
            ])
            .expect("a validated cuboid has finite half extents"),
        ))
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

    /// Nearest point of the local-frame segment to `local`.
    fn closest_local(&self, local: Vec3) -> Vec3 {
        let base = self.base_vec();
        let segment = self.tip_vec() - base;
        let length = segment.norm();
        if length > SDF_EPS {
            let axis = segment * (1.0 / length);
            let along = (local - base).dot(axis).clamp(0.0, length);
            base + axis * along
        } else {
            base
        }
    }

    /// Unit direction from the base toward the tip, or zero for a point body.
    fn unit_axis(&self) -> Vec3 {
        let segment = self.tip_vec() - self.base_vec();
        let length = segment.norm();
        if length > SDF_EPS {
            segment * (1.0 / length)
        } else {
            Vec3::ZERO
        }
    }
}

impl Primitive for Capsule {
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        (local - self.closest_local(local)).norm() - self.radius
    }

    fn local_sdf_with_gradient(&self, local: Vec3, _query_distance: f32) -> (f32, Vec3) {
        let delta = local - self.closest_local(local);
        let length = delta.norm();
        let sdf = length - self.radius;
        if length > SDF_EPS {
            return (sdf, delta * (-1.0 / length));
        }
        // A query on the segment has no radial direction; the cuRobo kernel
        // picks a fixed normal from the segment axis instead.
        let fallback = Vec3::new(-1.0, 0.0, 0.0).expect("-1 is finite");
        let axis = self.unit_axis();
        if axis == Vec3::ZERO {
            return (sdf, fallback);
        }
        let reference = if axis.x().abs() > axis.y().abs() {
            Vec3::Y
        } else {
            Vec3::X
        };
        let normal = axis.cross(reference);
        let norm = normal.norm();
        if norm <= SDF_EPS {
            (sdf, fallback)
        } else {
            (sdf, normal * (-1.0 / norm))
        }
    }

    fn swept_bounds(&self, _radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        let base = self.base_vec();
        let half_segment = (self.tip_vec() - base) * 0.5;
        let extents = [
            half_segment.x().abs(),
            half_segment.y().abs(),
            half_segment.z().abs(),
        ];
        Some((
            base + half_segment,
            Vec3::from_array([
                extents[0] + self.radius,
                extents[1] + self.radius,
                extents[2] + self.radius,
            ])
            .expect("a validated capsule has finite bounds"),
        ))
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

impl Cylinder {
    /// Radial distance, radial surface delta, and axial surface delta.
    fn deltas(&self, local: Vec3) -> (f32, f32, f32) {
        let radial = (local.x() * local.x() + local.y() * local.y()).sqrt();
        (
            radial,
            radial - self.radius,
            local.z().abs() - 0.5 * self.height,
        )
    }

    fn sdf_from_deltas(radial_delta: f32, axial_delta: f32) -> f32 {
        let outside_radial = radial_delta.max(0.0);
        let outside_axial = axial_delta.max(0.0);
        let outside = (outside_radial * outside_radial + outside_axial * outside_axial).sqrt();
        outside + radial_delta.max(axial_delta).min(0.0)
    }
}

impl Primitive for Cylinder {
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        let (_, radial_delta, axial_delta) = self.deltas(local);
        Self::sdf_from_deltas(radial_delta, axial_delta)
    }

    fn local_sdf_with_gradient(&self, local: Vec3, _query_distance: f32) -> (f32, Vec3) {
        let (radial, radial_delta, axial_delta) = self.deltas(local);
        let sdf = Self::sdf_from_deltas(radial_delta, axial_delta);
        let outside_radial = radial_delta.max(0.0);
        let outside_axial = axial_delta.max(0.0);
        let outside = (outside_radial * outside_radial + outside_axial * outside_axial).sqrt();
        let mut gradient = [0.0f32; 3];
        if outside > SDF_EPS {
            if outside_radial > 0.0 && radial > SDF_EPS {
                let scale = -outside_radial / (outside * radial);
                gradient[0] = scale * local.x();
                gradient[1] = scale * local.y();
            }
            if outside_axial > 0.0 {
                let mut value = -outside_axial / outside;
                if local.z() < 0.0 {
                    value = -value;
                }
                gradient[2] = value;
            }
        } else if radial_delta >= axial_delta {
            if radial > SDF_EPS {
                gradient[0] = -local.x() / radial;
                gradient[1] = -local.y() / radial;
            } else {
                gradient[0] = -1.0;
            }
        } else {
            gradient[2] = if local.z() < 0.0 { 1.0 } else { -1.0 };
        }
        (
            sdf,
            Vec3::from_array(gradient).expect("a cylinder normal is a finite unit vector"),
        )
    }

    fn swept_bounds(&self, _radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        Some((
            Vec3::ZERO,
            Vec3::from_array([self.radius, self.radius, 0.5 * self.height])
                .expect("a validated cylinder has finite bounds"),
        ))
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
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        local.norm() - self.radius
    }

    fn local_sdf_with_gradient(&self, local: Vec3, _query_distance: f32) -> (f32, Vec3) {
        let norm = local.norm();
        let sdf = norm - self.radius;
        // The gradient is undefined at the center; cuRobo's other primitives
        // report zero rather than inventing a direction there.
        let gradient = if norm > SDF_EPS {
            local * (-1.0 / norm)
        } else {
            Vec3::ZERO
        };
        (sdf, gradient)
    }

    fn swept_bounds(&self, _radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        Some((
            Vec3::ZERO,
            Vec3::from_array([self.radius, self.radius, self.radius])
                .expect("a validated sphere has a finite radius"),
        ))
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

    /// Oriented world bounds of this grid, with extents in **meters**.
    ///
    /// The returned [`Cuboid`] keeps the grid's name and pose, so the box frame
    /// is the grid center, exactly the Python `get_voxel_grid` contract. Its
    /// `dimensions` are world extents in meters, `count * voxel_size` per axis,
    /// which is the unit conversion upstream #812 fixed: [`VoxelGrid::dimensions`]
    /// are voxel counts, and copying them into a [`Cuboid`] reported a box
    /// `1 / voxel_size` times too large.
    ///
    /// A grid that passed [`VoxelGrid::validate`] has positive voxel counts and
    /// a finite, positive voxel size, so every extent here is finite and
    /// positive; no axis can report a zero extent.
    pub fn bounds(&self) -> Cuboid {
        let mut dimensions = [0.0f32; 3];
        for (axis, &count) in self.dimensions.iter().enumerate() {
            dimensions[axis] = self.voxel_size * count as f32;
        }
        Cuboid {
            name: self.name.clone(),
            pose: self.pose,
            dimensions,
        }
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

    /// Flat C-order index of a zero-based grid-local `(x, y, z)` cell.
    ///
    /// The index is `x * ny * nz + y * nz + z`, the layout [`VoxelGrid::esdf`]
    /// stores and [`VoxelGrid::sample_nearest`] reads, so a value written through
    /// this index is the value the sampler returns at that cell. Each coordinate
    /// must be inside its grid dimension; the arithmetic is checked.
    pub(crate) fn flat_cell_index(&self, coordinate: [u32; 3]) -> Result<usize, SceneError> {
        let [nx, ny, nz] = self.dimensions;
        let dimensions = [nx, ny, nz];
        let axes = ["x", "y", "z"];
        for axis in 0..3 {
            if u64::from(coordinate[axis]) >= dimensions[axis] as u64 {
                return Err(SceneError::VoxelCoordinate {
                    obstacle: self.name.clone(),
                    coordinate,
                    axis: axes[axis],
                    voxels: dimensions[axis],
                });
            }
        }
        let yz = (coordinate[1] as usize)
            .checked_mul(nz)
            .and_then(|yz| yz.checked_add(coordinate[2] as usize))
            .ok_or(SceneError::VoxelOverflow {
                field: "voxel cell index",
            })?;
        (coordinate[0] as usize)
            .checked_mul(ny)
            .and_then(|x| x.checked_mul(nz))
            .and_then(|x| x.checked_add(yz))
            .ok_or(SceneError::VoxelOverflow {
                field: "voxel cell index",
            })
    }

    /// Write one ESDF value per unique zero-based cell coordinate, in place.
    ///
    /// Every check runs before the first write, so a rejected request leaves
    /// the stored values and the pose untouched. An empty request writes
    /// nothing and returns zero. Duplicate coordinates are ambiguous (the last
    /// value would silently win) and are rejected, matching the Python
    /// `update_features_at` contract.
    pub(crate) fn write_cells(
        &mut self,
        coordinates: &[[u32; 3]],
        values: &[f32],
    ) -> Result<usize, SceneError> {
        if coordinates.len() != values.len() {
            return Err(SceneError::VoxelShape {
                field: "cell value count",
                expected: coordinates.len(),
                found: values.len(),
            });
        }
        if let Some(&value) = values.iter().find(|value| !value.is_finite()) {
            return Err(SceneError::NonFinite {
                field: "voxel esdf value",
                value,
            });
        }
        if coordinates.is_empty() {
            return Ok(0);
        }
        let expected = self.voxel_count()?;
        if self.esdf.len() != expected {
            return Err(SceneError::VoxelShape {
                field: "voxel esdf length",
                expected,
                found: self.esdf.len(),
            });
        }
        let mut cells = Vec::with_capacity(coordinates.len());
        for (position, &coordinate) in coordinates.iter().enumerate() {
            cells.push((
                self.flat_cell_index(coordinate)?,
                coordinate,
                values[position],
            ));
        }
        cells.sort_unstable_by_key(|(index, _, _)| *index);
        if let Some(pair) = cells.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(SceneError::DuplicateVoxelCoordinate {
                obstacle: self.name.clone(),
                coordinate: pair[1].1,
            });
        }
        let count = cells.len();
        for (index, _, value) in cells {
            self.esdf[index] = value;
        }
        Ok(count)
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

    /// Trilinear sample of the ESDF and its gradient in local coordinates.
    ///
    /// A corner outside the grid is dropped and the remaining weights are
    /// renormalized; the value and the gradient come from that same
    /// interpolation, so the derivative is exact for the value returned. A
    /// query with no valid corner yields `max_distance` and no gradient.
    fn sample_trilinear_with_gradient(&self, local: Vec3) -> (f32, Vec3) {
        let [nx, ny, nz] = self.dimensions;
        let inv_voxel = 1.0 / self.voxel_size;
        let coordinates = [
            local.x() * inv_voxel + nx as f32 * 0.5 - 0.5,
            local.y() * inv_voxel + ny as f32 * 0.5 - 0.5,
            local.z() * inv_voxel + nz as f32 * 0.5 - 0.5,
        ];
        let low = [
            coordinates[0].floor() as i32,
            coordinates[1].floor() as i32,
            coordinates[2].floor() as i32,
        ];
        let fraction = [
            coordinates[0] - low[0] as f32,
            coordinates[1] - low[1] as f32,
            coordinates[2] - low[2] as f32,
        ];
        let dimensions = [nx as i32, ny as i32, nz as i32];
        let stride_y = nz as isize;
        let stride_x = (ny * nz) as isize;
        let strides = [stride_x, stride_y, 1isize];
        let base = low[0] as isize * stride_x + low[1] as isize * stride_y + low[2] as isize;

        let mut weighted_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        let mut weighted_derivative = [0.0f32; 3];
        let mut derivative_weight = [0.0f32; 3];
        for x_side in 0..2i32 {
            for y_side in 0..2i32 {
                for z_side in 0..2i32 {
                    let index = [low[0] + x_side, low[1] + y_side, low[2] + z_side];
                    if index
                        .iter()
                        .enumerate()
                        .any(|(axis, &value)| value < 0 || value >= dimensions[axis])
                    {
                        continue;
                    }
                    let weights = [
                        if x_side == 0 {
                            1.0 - fraction[0]
                        } else {
                            fraction[0]
                        },
                        if y_side == 0 {
                            1.0 - fraction[1]
                        } else {
                            fraction[1]
                        },
                        if z_side == 0 {
                            1.0 - fraction[2]
                        } else {
                            fraction[2]
                        },
                    ];
                    let derivative = [
                        if x_side == 0 { -1.0f32 } else { 1.0 },
                        if y_side == 0 { -1.0f32 } else { 1.0 },
                        if z_side == 0 { -1.0f32 } else { 1.0 },
                    ];
                    let offset = (index[0] - low[0]) as isize * strides[0]
                        + (index[1] - low[1]) as isize * strides[1]
                        + (index[2] - low[2]) as isize * strides[2];
                    let value = self.esdf[(base + offset) as usize];
                    let weight = weights[0] * weights[1] * weights[2];
                    weighted_sum += value * weight;
                    weight_sum += weight;
                    weighted_derivative[0] += value * derivative[0] * weights[1] * weights[2];
                    weighted_derivative[1] += value * weights[0] * derivative[1] * weights[2];
                    weighted_derivative[2] += value * weights[0] * weights[1] * derivative[2];
                    derivative_weight[0] += derivative[0] * weights[1] * weights[2];
                    derivative_weight[1] += weights[0] * derivative[1] * weights[2];
                    derivative_weight[2] += weights[0] * weights[1] * derivative[2];
                }
            }
        }
        if weight_sum <= 0.0 {
            return (self.max_distance, Vec3::ZERO);
        }
        let value = weighted_sum / weight_sum;
        let gradient = Vec3::from_array([
            (weighted_derivative[0] - value * derivative_weight[0]) / weight_sum * inv_voxel,
            (weighted_derivative[1] - value * derivative_weight[1]) / weight_sum * inv_voxel,
            (weighted_derivative[2] - value * derivative_weight[2]) / weight_sum * inv_voxel,
        ])
        .expect("a trilinear derivative of finite values is finite");
        (value, gradient)
    }

    fn sample_value(&self, local: Vec3) -> f32 {
        if self.dimensions.iter().any(|&dimension| dimension < 2) {
            self.sample_nearest(local)
        } else {
            self.sample_trilinear_with_gradient(local).0
        }
    }
}

impl Primitive for VoxelGrid {
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        self.sample_value(local)
    }

    fn local_sdf_with_gradient(&self, local: Vec3, _query_distance: f32) -> (f32, Vec3) {
        if self.dimensions.iter().any(|&dimension| dimension < 2) {
            return (self.sample_nearest(local), Vec3::ZERO);
        }
        let (sdf, derivative) = self.sample_trilinear_with_gradient(local);
        if sdf >= self.max_distance {
            return (self.max_distance, Vec3::ZERO);
        }
        let gradient = derivative * -1.0;
        let length = gradient.norm();
        let gradient = if length > SDF_EPS {
            gradient * (1.0 / length)
        } else {
            Vec3::ZERO
        };
        (sdf, gradient)
    }

    fn swept_bounds(&self, radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        // A radius that reaches the outside sentinel can never be rejected:
        // every sample beyond the grid reports a non-colliding distance.
        if radius_adjusted >= self.max_distance {
            return None;
        }
        let mut extents = [0.0f32; 3];
        for (axis, &dimension) in self.dimensions.iter().enumerate() {
            extents[axis] = self.voxel_size * (0.5 * dimension as f32 + 1.0);
        }
        Some((
            Vec3::ZERO,
            Vec3::from_array(extents).expect("a validated grid has finite extents"),
        ))
    }
}
