// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity scene storage and world-frame distance queries.
//!
//! A [`Scene`] allocates every category once in [`Scene::new`]; adding,
//! updating, removing, and querying reuse that storage and never allocate.
//! Query points are world-frame `f32` meters and each obstacle's cached inverse
//! pose transforms them into its local frame, mirroring the Python
//! `CuboidData`/`CapsuleData`/`CylinderData`/`VoxelData` `inv_pose` caches.

use curobo_types::{Se3, Vec3};

use crate::error::SceneError;
use crate::mesh::MeshObstacle;
use crate::primitive::{
    Capsule, Cuboid, Cylinder, Sphere, VoxelGrid, is_swept_sphere_outside_box, require_finite,
    require_non_negative,
};
use crate::storage::{
    EntryQuery, MAX_SCENE_SLOTS, ObstacleHandle, ObstacleType, SceneCapacity, Storage,
};

/// Smallest quaternion norm accepted for an obstacle pose.
///
/// The Python `validate_obstacle_pose` rejects `norm_squared <= 1e-12`, which is
/// a norm at or below `1e-6`; this port applies the same threshold, so the two
/// accept exactly the same poses. `curobo_types::Se3` only rejects norms at or
/// below `1e-7` while building a rotation matrix, so the `1e-7 ..= 1e-6` band is
/// the range this check exists to close.
pub(crate) const MIN_OBSTACLE_POSE_QUATERNION_NORM: f32 = 1.0e-6;

/// Reject a `wxyz` quaternion whose norm is at or below the obstacle-pose
/// threshold, reporting the obstacle that owns the pose.
pub(crate) fn validate_pose_quaternion(
    obstacle: &str,
    quaternion: [f32; 4],
) -> Result<(), SceneError> {
    let mut norm_squared = 0.0f32;
    for value in quaternion {
        require_finite("obstacle pose quaternion", value)?;
        norm_squared += value * value;
    }
    if !norm_squared.is_finite() {
        return Err(SceneError::NonFinite {
            field: "obstacle pose quaternion norm",
            value: norm_squared,
        });
    }
    let norm = norm_squared.sqrt();
    if norm <= MIN_OBSTACLE_POSE_QUATERNION_NORM {
        return Err(SceneError::DegeneratePose {
            obstacle: obstacle.to_owned(),
            norm,
        });
    }
    Ok(())
}

/// Registration-time and mutation-time rotation guard for a validated [`Se3`].
///
/// [`Se3`] stores a `Mat3` that already passed `validate_rotation` and rejected
/// quaternion norms at or below `1e-7`. The quaternion recovered from that
/// matrix is therefore unit length, so this check **cannot fail by
/// construction** for any pose a caller can build: the only failure is a matrix
/// that no longer converts back to a quaternion, which [`Se3`]'s constructors
/// exclude. It is kept as the single defensive path so every scene mutation
/// shares one pose-validation path.
///
/// [`SceneError::DegeneratePose`] is therefore unreachable from the `add_*` and
/// `update_*` entry points that take an [`Se3`]. The honest `1e-6` parity guard
/// for raw seven-value input is [`Scene::validate_obstacle_pose`], which is the
/// only place the quaternion band between `1e-7` and `1e-6` can be observed.
fn validate_pose(obstacle: &str, pose: Se3) -> Result<(), SceneError> {
    match pose.quaternion() {
        Ok(quaternion) => validate_pose_quaternion(obstacle, quaternion.to_array()),
        Err(_) => Err(SceneError::DegeneratePose {
            obstacle: obstacle.to_owned(),
            norm: 0.0,
        }),
    }
}

/// Validate every capacity dimension against the handle range.
///
/// [`ObstacleHandle`] stores its slot index in a `u32`, so every category, and
/// the total number of allocated slots across categories, must stay within
/// [`MAX_SCENE_SLOTS`]. Per-grid voxel capacity is bounded as well: a grid's
/// voxel count is a `usize` the ESDF code multiplies, and the same limit keeps
/// every grid addressable.
fn validate_capacity(capacity: SceneCapacity) -> Result<(), SceneError> {
    let dimensions = [
        ("cuboid", capacity.cuboid),
        ("mesh", capacity.mesh),
        ("capsule", capacity.capsule),
        ("cylinder", capacity.cylinder),
        ("sphere", capacity.sphere),
        ("voxel_grid", capacity.voxel_grid),
        ("voxels_per_grid", capacity.voxels_per_grid),
    ];
    for (field, value) in dimensions {
        if value > MAX_SCENE_SLOTS {
            return Err(SceneError::CapacityTooLarge {
                field,
                value,
                maximum: MAX_SCENE_SLOTS,
            });
        }
    }
    let mut total = 0usize;
    for value in [
        capacity.cuboid,
        capacity.mesh,
        capacity.capsule,
        capacity.cylinder,
        capacity.sphere,
        capacity.voxel_grid,
    ] {
        total = total.saturating_add(value);
    }
    if total > MAX_SCENE_SLOTS {
        return Err(SceneError::CapacityTooLarge {
            field: "total",
            value: total,
            maximum: MAX_SCENE_SLOTS,
        });
    }
    Ok(())
}

/// Collision world with per-category fixed capacity.
pub struct Scene {
    capacity: SceneCapacity,
    cuboids: Storage<Cuboid>,
    capsules: Storage<Capsule>,
    cylinders: Storage<Cylinder>,
    spheres: Storage<Sphere>,
    voxels: Storage<VoxelGrid>,
    meshes: Storage<MeshObstacle>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new(SceneCapacity::default())
    }
}

impl Scene {
    /// Allocate empty storage for every category in `capacity`.
    ///
    /// This constructor stays infallible for capacity bookkeeping: a dimension
    /// above [`MAX_SCENE_SLOTS`] is clamped to that limit, so every slot index
    /// stays representable in an [`ObstacleHandle`]'s `u32` and slot insertion
    /// never truncates one. A clamped request trips a `debug_assert!`, because
    /// it is a construction mistake; call [`Scene::try_new`] when the request
    /// must be rejected instead of silently repaired.
    ///
    /// A large, addressable capacity still allocates that many slot records; use
    /// [`Scene::try_new`] on untrusted input so an impossible request is a
    /// typed error rather than an allocator abort.
    pub fn new(capacity: SceneCapacity) -> Self {
        let clamped = capacity.clamped();
        debug_assert_eq!(
            clamped, capacity,
            "scene capacity {capacity:?} exceeds MAX_SCENE_SLOTS; Scene::new clamps \
             dimensions to that limit, use Scene::try_new to report the request"
        );
        Self::allocate(clamped)
    }

    /// Allocate empty storage for every category in `capacity`, or report a
    /// capacity that no handle could address.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::CapacityTooLarge`] when a category or the total
    /// number of obstacle slots across categories exceeds [`MAX_SCENE_SLOTS`].
    /// The limit is the range of an [`ObstacleHandle`]'s `u32` slot index, so
    /// rejecting the request keeps every inserted obstacle addressable instead
    /// of truncating a handle. Returns [`SceneError::Allocation`] when the
    /// capacity passes that check but the allocator refuses the slots, so a
    /// huge-but-legal request is an error rather than an abort.
    pub fn try_new(capacity: SceneCapacity) -> Result<Self, SceneError> {
        validate_capacity(capacity)?;
        Self::try_allocate(capacity)
    }

    fn try_allocate(capacity: SceneCapacity) -> Result<Self, SceneError> {
        Ok(Self {
            capacity,
            cuboids: Storage::try_new(ObstacleType::Cuboid, capacity.cuboid)?,
            capsules: Storage::try_new(ObstacleType::Capsule, capacity.capsule)?,
            cylinders: Storage::try_new(ObstacleType::Cylinder, capacity.cylinder)?,
            spheres: Storage::try_new(ObstacleType::Sphere, capacity.sphere)?,
            voxels: Storage::try_new(ObstacleType::VoxelGrid, capacity.voxel_grid)?,
            meshes: Storage::try_new(ObstacleType::Mesh, capacity.mesh)?,
        })
    }

    fn allocate(capacity: SceneCapacity) -> Self {
        Self {
            capacity,
            cuboids: Storage::new(ObstacleType::Cuboid, capacity.cuboid),
            capsules: Storage::new(ObstacleType::Capsule, capacity.capsule),
            cylinders: Storage::new(ObstacleType::Cylinder, capacity.cylinder),
            spheres: Storage::new(ObstacleType::Sphere, capacity.sphere),
            voxels: Storage::new(ObstacleType::VoxelGrid, capacity.voxel_grid),
            meshes: Storage::new(ObstacleType::Mesh, capacity.mesh),
        }
    }

    /// Capacity this scene was constructed with.
    pub fn capacity(&self) -> SceneCapacity {
        self.capacity
    }

    /// Number of live obstacles in one category, including disabled ones.
    ///
    /// A disabled obstacle keeps its reserved capacity slot, so it is still
    /// counted here (the Python `SceneCfg` reserved-slot semantics); the
    /// collision and swept queries skip it. Storage counts reserved slots so
    /// the count never exceeds the fixed category capacity.
    pub fn count(&self, kind: ObstacleType) -> usize {
        match kind {
            ObstacleType::Cuboid => self.cuboids.count(),
            ObstacleType::Capsule => self.capsules.count(),
            ObstacleType::Cylinder => self.cylinders.count(),
            ObstacleType::Sphere => self.spheres.count(),
            ObstacleType::VoxelGrid => self.voxels.count(),
            ObstacleType::Mesh => self.meshes.count(),
        }
    }

    /// Add a cuboid, returning its scene-local handle.
    ///
    /// The pose passes the shared internal rotation guard on every
    /// scene pose; a [`Se3`] built by a caller always satisfies it.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the cuboid slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's cuboids already hold
    /// `cuboid.name`, and the [`Cuboid::validate`] errors for invalid geometry.
    pub fn add_cuboid(&mut self, cuboid: Cuboid) -> Result<ObstacleHandle, SceneError> {
        cuboid.validate()?;
        validate_pose(&cuboid.name, cuboid.pose)?;
        self.cuboids.insert(cuboid)
    }

    /// Add a capsule, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the capsule slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's capsules already hold
    /// `capsule.name`, and the [`Capsule::validate`] errors for invalid
    /// geometry.
    pub fn add_capsule(&mut self, capsule: Capsule) -> Result<ObstacleHandle, SceneError> {
        capsule.validate()?;
        validate_pose(&capsule.name, capsule.pose)?;
        self.capsules.insert(capsule)
    }

    /// Add a cylinder, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the cylinder slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's cylinders already hold
    /// `cylinder.name`, and the [`Cylinder::validate`] errors for invalid
    /// geometry.
    pub fn add_cylinder(&mut self, cylinder: Cylinder) -> Result<ObstacleHandle, SceneError> {
        cylinder.validate()?;
        validate_pose(&cylinder.name, cylinder.pose)?;
        self.cylinders.insert(cylinder)
    }

    /// Add a sphere, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the sphere slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's spheres already hold
    /// `sphere.name`, and the [`Sphere::validate`] errors for invalid geometry.
    pub fn add_sphere(&mut self, sphere: Sphere) -> Result<ObstacleHandle, SceneError> {
        sphere.validate()?;
        validate_pose(&sphere.name, sphere.pose)?;
        self.spheres.insert(sphere)
    }

    /// Add a triangle mesh, returning its scene-local handle.
    ///
    /// The mesh owns its vertices, triangle list, and BVH; the handle's pose
    /// places the mesh frame in the world, matching the Python `Mesh` obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the mesh slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's meshes already hold
    /// `mesh.name`, and the internal pose guard of every scene mutation, which a
    /// validated [`Se3`] always satisfies.
    pub fn add_mesh(&mut self, mesh: MeshObstacle) -> Result<ObstacleHandle, SceneError> {
        validate_pose(&mesh.name, mesh.pose)?;
        self.meshes.insert(mesh)
    }

    /// Add a dense ESDF grid, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the grid slots are exhausted,
    /// [`SceneError::DuplicateName`] when this scene's grids already hold
    /// `grid.name`, [`SceneError::Capacity`] when the grid has more voxels than
    /// [`SceneCapacity::voxels_per_grid`], and the [`VoxelGrid::validate`]
    /// errors.
    pub fn add_voxel_grid(&mut self, grid: VoxelGrid) -> Result<ObstacleHandle, SceneError> {
        grid.validate()?;
        validate_pose(&grid.name, grid.pose)?;
        self.check_voxel_capacity(&grid)?;
        self.voxels.insert(grid)
    }

    /// Replace a live cuboid, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::DuplicateName`] when another live cuboid already holds
    /// `cuboid.name`, and the [`Cuboid::validate`] errors for invalid geometry.
    pub fn update_cuboid(
        &mut self,
        handle: ObstacleHandle,
        cuboid: Cuboid,
    ) -> Result<(), SceneError> {
        cuboid.validate()?;
        validate_pose(&cuboid.name, cuboid.pose)?;
        self.cuboids.replace(handle, cuboid)
    }

    /// Replace a live capsule, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::DuplicateName`] when another live capsule already holds
    /// `capsule.name`, and the [`Capsule::validate`] errors for invalid
    /// geometry.
    pub fn update_capsule(
        &mut self,
        handle: ObstacleHandle,
        capsule: Capsule,
    ) -> Result<(), SceneError> {
        capsule.validate()?;
        validate_pose(&capsule.name, capsule.pose)?;
        self.capsules.replace(handle, capsule)
    }

    /// Replace a live cylinder, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::DuplicateName`] when another live cylinder already holds
    /// `cylinder.name`, and the [`Cylinder::validate`] errors for invalid
    /// geometry.
    pub fn update_cylinder(
        &mut self,
        handle: ObstacleHandle,
        cylinder: Cylinder,
    ) -> Result<(), SceneError> {
        cylinder.validate()?;
        validate_pose(&cylinder.name, cylinder.pose)?;
        self.cylinders.replace(handle, cylinder)
    }

    /// Replace a live sphere, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::DuplicateName`] when another live sphere already holds
    /// `sphere.name`, and the [`Sphere::validate`] errors for invalid geometry.
    pub fn update_sphere(
        &mut self,
        handle: ObstacleHandle,
        sphere: Sphere,
    ) -> Result<(), SceneError> {
        sphere.validate()?;
        validate_pose(&sphere.name, sphere.pose)?;
        self.spheres.replace(handle, sphere)
    }

    /// Replace a live mesh, including its pose and geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and
    /// [`SceneError::DuplicateName`] when another live mesh already holds
    /// `mesh.name`.
    pub fn update_mesh(
        &mut self,
        handle: ObstacleHandle,
        mesh: MeshObstacle,
    ) -> Result<(), SceneError> {
        validate_pose(&mesh.name, mesh.pose)?;
        self.meshes.replace(handle, mesh)
    }

    /// Replace a live ESDF grid, including its pose and voxel shape.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::DuplicateName`] when another live grid already holds
    /// `grid.name`, [`SceneError::Capacity`] when the new grid exceeds
    /// [`SceneCapacity::voxels_per_grid`], and the [`VoxelGrid::validate`]
    /// errors.
    pub fn update_voxel_grid(
        &mut self,
        handle: ObstacleHandle,
        grid: VoxelGrid,
    ) -> Result<(), SceneError> {
        grid.validate()?;
        validate_pose(&grid.name, grid.pose)?;
        self.check_voxel_capacity(&grid)?;
        self.voxels.replace(handle, grid)
    }

    /// Replace one live grid's ESDF values without changing its shape or pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and
    /// [`SceneError::VoxelShape`] when `esdf` does not match the grid shape.
    pub fn update_voxel_esdf(
        &mut self,
        handle: ObstacleHandle,
        esdf: &[f32],
    ) -> Result<(), SceneError> {
        {
            let grid = &self.voxels.get(handle)?.data;
            validate_pose(&grid.name, grid.pose)?;
        }
        self.voxels.get_mut(handle)?.data.set_esdf(esdf.to_vec())
    }

    /// Write one ESDF value per unique grid-local cell coordinate, in place.
    ///
    /// `coordinates` are zero-based `(x, y, z)` voxel indices inside the grid,
    /// and `values` holds exactly one ESDF value per coordinate. Each value is
    /// written at the flat C-order index `x * ny * nz + y * nz + z` that the
    /// distance sampler reads, so the write is observable through
    /// [`Scene::signed_distance`] at the cell center. This mirrors the Python
    /// `SceneCollision.update_voxel_data` / `VoxelData.update_features_at`
    /// contract and returns the number of cells written.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category, [`SceneError::VoxelShape`] when the coordinate and
    /// value counts differ, [`SceneError::NonFinite`] for a non-finite value,
    /// [`SceneError::VoxelCoordinate`] for a coordinate outside the grid
    /// (naming the axis), and [`SceneError::DuplicateVoxelCoordinate`] for a
    /// repeated coordinate, whose write would be ambiguous. No error path
    /// modifies the stored values.
    pub fn update_voxel_cells(
        &mut self,
        handle: ObstacleHandle,
        coordinates: &[[u32; 3]],
        values: &[f32],
    ) -> Result<usize, SceneError> {
        let grid = &mut self.voxels.get_mut(handle)?.data;
        validate_pose(&grid.name, grid.pose)?;
        grid.write_cells(coordinates, values)
    }

    /// Oriented world bounds of one live voxel grid, extents in meters.
    ///
    /// This is the Rust side of the Python `SceneCollision.get_voxel_grid` /
    /// `VoxelData.get_voxel_grid` contract: a [`Cuboid`] carrying the grid's
    /// name and center pose, with `count * voxel_size` per axis. See
    /// [`VoxelGrid::bounds`] for the units note.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] when the handle is stale or
    /// belongs to another category.
    pub fn voxel_bounds(&self, handle: ObstacleHandle) -> Result<Cuboid, SceneError> {
        Ok(self.voxels.get(handle)?.data.bounds())
    }

    /// Resolve an obstacle name in one category to its handle.
    ///
    /// This is the Rust side of the Python `update_obstacle_pose(name)` and
    /// `get_obstacle(name)` lookup: the Python scene addresses obstacles by
    /// name, while Rust identity is the [`ObstacleHandle`].
    ///
    /// Names follow Python's per-type `names` lists: `add_*` and `update_*`
    /// reject a same-category duplicate with [`SceneError::DuplicateName`], so
    /// within one category this lookup cannot be ambiguous. Cross-category
    /// duplicates stay allowed, which is why the category is an argument.
    ///
    /// A disabled obstacle still resolves, matching Python's `names`, which are
    /// independent of the enable mask; the collision queries skip it, the name
    /// lookup does not. `None` means no live obstacle of that category carries
    /// `name`.
    pub fn find_by_name(&self, kind: ObstacleType, name: &str) -> Option<ObstacleHandle> {
        match kind {
            ObstacleType::Cuboid => self
                .cuboids
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
            ObstacleType::Capsule => self
                .capsules
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
            ObstacleType::Cylinder => self
                .cylinders
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
            ObstacleType::Sphere => self
                .spheres
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
            ObstacleType::VoxelGrid => self
                .voxels
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
            ObstacleType::Mesh => self
                .meshes
                .iter_all()
                .find(|(_, entry)| entry.data.name == name)
                .map(|(handle, _)| handle),
        }
    }

    /// Validate a raw `xyz` and `wxyz` obstacle pose before building an [`Se3`].
    ///
    /// This is the Rust mirror of the Python `validate_obstacle_pose(pose,
    /// name)`: all seven values must be finite, and the quaternion norm must
    /// exceed `1e-6` (the Python `norm_squared <= 1e-12` rejection). Call it
    /// on the raw values a caller supplies, before
    /// [`Se3::from_position_quaternion`], because that constructor renormalizes
    /// any quaternion it accepts and so hides the `1e-7 ..= 1e-6` band upstream
    /// rejects; it fails on the narrower `1e-7` floor instead.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::NonFinite`] for a NaN or infinite pose value and
    /// [`SceneError::DegeneratePose`] naming `obstacle` when the quaternion
    /// norm is at or below `1e-6`.
    pub fn validate_obstacle_pose(obstacle: &str, pose: [f32; 7]) -> Result<(), SceneError> {
        for value in pose {
            require_finite("obstacle pose value", value)?;
        }
        validate_pose_quaternion(obstacle, [pose[3], pose[4], pose[5], pose[6]])
    }

    /// Move a live obstacle, leaving its local geometry unchanged.
    ///
    /// The new pose passes the shared internal rotation guard on every scene
    /// pose; a [`Se3`] built by a caller always satisfies it.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn update_pose(&mut self, handle: ObstacleHandle, pose: Se3) -> Result<(), SceneError> {
        {
            let name = match handle.obstacle_type() {
                ObstacleType::Cuboid => &self.cuboids.get(handle)?.data.name,
                ObstacleType::Capsule => &self.capsules.get(handle)?.data.name,
                ObstacleType::Cylinder => &self.cylinders.get(handle)?.data.name,
                ObstacleType::Sphere => &self.spheres.get(handle)?.data.name,
                ObstacleType::VoxelGrid => &self.voxels.get(handle)?.data.name,
                ObstacleType::Mesh => &self.meshes.get(handle)?.data.name,
            };
            validate_pose(name, pose)?;
        }
        match handle.obstacle_type() {
            ObstacleType::Cuboid => self.cuboids.get_mut(handle)?.set_pose(pose),
            ObstacleType::Capsule => self.capsules.get_mut(handle)?.set_pose(pose),
            ObstacleType::Cylinder => self.cylinders.get_mut(handle)?.set_pose(pose),
            ObstacleType::Sphere => self.spheres.get_mut(handle)?.set_pose(pose),
            ObstacleType::VoxelGrid => self.voxels.get_mut(handle)?.set_pose(pose),
            ObstacleType::Mesh => self.meshes.get_mut(handle)?.set_pose(pose),
        }
        Ok(())
    }

    /// Remove a live obstacle and invalidate its handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn remove(&mut self, handle: ObstacleHandle) -> Result<(), SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => self.cuboids.remove(handle),
            ObstacleType::Capsule => self.capsules.remove(handle),
            ObstacleType::Cylinder => self.cylinders.remove(handle),
            ObstacleType::Sphere => self.spheres.remove(handle),
            ObstacleType::VoxelGrid => self.voxels.remove(handle),
            ObstacleType::Mesh => self.meshes.remove(handle),
        }
    }

    /// Remove every obstacle while keeping the allocated capacity.
    pub fn clear(&mut self) {
        self.cuboids.clear();
        self.capsules.clear();
        self.cylinders.clear();
        self.spheres.clear();
        self.voxels.clear();
        self.meshes.clear();
    }

    /// Enable or disable one obstacle for the collision and swept queries.
    ///
    /// Disabling keeps the slot, handle, geometry, and pose in place, matching
    /// the Python `SceneCollision.enable_obstacle(name, enable=False)`: a
    /// disabled obstacle is skipped by the scene-collision query and by
    /// [`Scene::swept_sphere_outside`], while [`Scene::signed_distance`] and
    /// [`Scene::count`] still see it. An obstacle attached to a robot link is
    /// disabled when the object is attached and enabled again on detach.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn set_obstacle_enabled(
        &mut self,
        handle: ObstacleHandle,
        enabled: bool,
    ) -> Result<(), SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => self.cuboids.set_enabled(handle, enabled),
            ObstacleType::Capsule => self.capsules.set_enabled(handle, enabled),
            ObstacleType::Cylinder => self.cylinders.set_enabled(handle, enabled),
            ObstacleType::Sphere => self.spheres.set_enabled(handle, enabled),
            ObstacleType::VoxelGrid => self.voxels.set_enabled(handle, enabled),
            ObstacleType::Mesh => self.meshes.set_enabled(handle, enabled),
        }
    }

    /// Whether one obstacle takes part in the collision and swept queries.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn is_obstacle_enabled(&self, handle: ObstacleHandle) -> Result<bool, SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => self.cuboids.is_enabled(handle),
            ObstacleType::Capsule => self.capsules.is_enabled(handle),
            ObstacleType::Cylinder => self.cylinders.is_enabled(handle),
            ObstacleType::Sphere => self.spheres.is_enabled(handle),
            ObstacleType::VoxelGrid => self.voxels.is_enabled(handle),
            ObstacleType::Mesh => self.meshes.is_enabled(handle),
        }
    }

    /// The cuboid behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn cuboid(&self, handle: ObstacleHandle) -> Result<&Cuboid, SceneError> {
        Ok(&self.cuboids.get(handle)?.data)
    }

    /// World pose of one live obstacle that can take part in an attachment.
    ///
    /// An attachment group is fitted in the current world pose of its first
    /// obstacle, so this exposes the same pose for a cuboid or a mesh. Other
    /// categories are [`SceneError::UnsupportedObstacle`]; a stale handle is
    /// [`SceneError::UnknownObstacle`].
    pub(crate) fn attachable_pose(&self, handle: ObstacleHandle) -> Result<Se3, SceneError> {
        let entry = self.entry_query(handle)?;
        match handle.obstacle_type() {
            ObstacleType::Cuboid | ObstacleType::Mesh => Ok(entry.pose()),
            kind => Err(SceneError::UnsupportedObstacle { kind }),
        }
    }

    /// The capsule behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn capsule(&self, handle: ObstacleHandle) -> Result<&Capsule, SceneError> {
        Ok(&self.capsules.get(handle)?.data)
    }

    /// The cylinder behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn cylinder(&self, handle: ObstacleHandle) -> Result<&Cylinder, SceneError> {
        Ok(&self.cylinders.get(handle)?.data)
    }

    /// The sphere behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn sphere(&self, handle: ObstacleHandle) -> Result<&Sphere, SceneError> {
        Ok(&self.spheres.get(handle)?.data)
    }

    /// The voxel grid behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn voxel_grid(&self, handle: ObstacleHandle) -> Result<&VoxelGrid, SceneError> {
        Ok(&self.voxels.get(handle)?.data)
    }

    /// The mesh obstacle behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle or one of
    /// another category.
    pub fn mesh(&self, handle: ObstacleHandle) -> Result<&MeshObstacle, SceneError> {
        Ok(&self.meshes.get(handle)?.data)
    }

    /// The name of the obstacle behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn obstacle_name(&self, handle: ObstacleHandle) -> Result<&str, SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => Ok(self.cuboid(handle)?.name.as_str()),
            ObstacleType::Capsule => Ok(self.capsule(handle)?.name.as_str()),
            ObstacleType::Cylinder => Ok(self.cylinder(handle)?.name.as_str()),
            ObstacleType::Sphere => Ok(self.sphere(handle)?.name.as_str()),
            ObstacleType::VoxelGrid => Ok(self.voxel_grid(handle)?.name.as_str()),
            ObstacleType::Mesh => Ok(self.mesh(handle)?.name.as_str()),
        }
    }

    /// The world pose of the obstacle behind a live handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn obstacle_pose(&self, handle: ObstacleHandle) -> Result<Se3, SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => Ok(self.cuboid(handle)?.pose),
            ObstacleType::Capsule => Ok(self.capsule(handle)?.pose),
            ObstacleType::Cylinder => Ok(self.cylinder(handle)?.pose),
            ObstacleType::Sphere => Ok(self.sphere(handle)?.pose),
            ObstacleType::VoxelGrid => Ok(self.voxel_grid(handle)?.pose),
            ObstacleType::Mesh => Ok(self.mesh(handle)?.pose),
        }
    }

    /// Signed distance from a world point to one obstacle.
    ///
    /// The value is negative inside the obstacle, matching the Python
    /// `compute_local_sdf` contract. Querying a handle the scene does not hold
    /// is an error rather than a distance.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn signed_distance(&self, handle: ObstacleHandle, point: Vec3) -> Result<f32, SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => Ok(self.cuboids.get(handle)?.local_sdf(point)),
            ObstacleType::Capsule => Ok(self.capsules.get(handle)?.local_sdf(point)),
            ObstacleType::Cylinder => Ok(self.cylinders.get(handle)?.local_sdf(point)),
            ObstacleType::Sphere => Ok(self.spheres.get(handle)?.local_sdf(point)),
            ObstacleType::VoxelGrid => Ok(self.voxels.get(handle)?.local_sdf(point)),
            ObstacleType::Mesh => Ok(self.meshes.get(handle)?.local_sdf(point)),
        }
    }

    /// Clearance from a query sphere to one obstacle.
    ///
    /// This is the signed distance minus `radius`, the Python
    /// `sdf - query_radius` convention.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and
    /// [`SceneError::OutOfRange`] for a negative or non-finite radius.
    pub fn clearance(
        &self,
        handle: ObstacleHandle,
        point: Vec3,
        radius: f32,
    ) -> Result<f32, SceneError> {
        crate::primitive::require_non_negative("query radius", radius)?;
        Ok(self.signed_distance(handle, point)? - radius)
    }

    /// Signed distance from a world point to the nearest obstacle.
    ///
    /// Returns [`f32::INFINITY`] when the scene holds no obstacles.
    pub fn min_distance(&self, point: Vec3) -> f32 {
        self.nearest(point)
            .map_or(f32::INFINITY, |(_, distance)| distance)
    }

    /// Nearest obstacle and its signed distance from a world point.
    pub fn nearest(&self, point: Vec3) -> Option<(ObstacleHandle, f32)> {
        let candidates = [
            self.cuboids.nearest(point),
            self.capsules.nearest(point),
            self.cylinders.nearest(point),
            self.spheres.nearest(point),
            self.voxels.nearest(point),
            self.meshes.nearest(point),
        ];
        let mut nearest: Option<(ObstacleHandle, f32)> = None;
        for candidate in candidates.into_iter().flatten() {
            if nearest.is_none_or(|(_, best)| candidate.1 < best) {
                nearest = Some(candidate);
            }
        }
        nearest
    }

    /// The obstacle behind a live handle, as the collision queries see it.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub(crate) fn entry_query(
        &self,
        handle: ObstacleHandle,
    ) -> Result<&dyn EntryQuery, SceneError> {
        match handle.obstacle_type() {
            ObstacleType::Cuboid => Ok(self.cuboids.get(handle)?),
            ObstacleType::Capsule => Ok(self.capsules.get(handle)?),
            ObstacleType::Cylinder => Ok(self.cylinders.get(handle)?),
            ObstacleType::Sphere => Ok(self.spheres.get(handle)?),
            ObstacleType::VoxelGrid => Ok(self.voxels.get(handle)?),
            ObstacleType::Mesh => Ok(self.meshes.get(handle)?),
        }
    }

    /// Visit every live obstacle, in category then slot order.
    pub(crate) fn visit_entries(&self, visitor: &mut dyn FnMut(ObstacleHandle, &dyn EntryQuery)) {
        for (handle, entry) in self.cuboids.iter() {
            visitor(handle, entry);
        }
        for (handle, entry) in self.capsules.iter() {
            visitor(handle, entry);
        }
        for (handle, entry) in self.cylinders.iter() {
            visitor(handle, entry);
        }
        for (handle, entry) in self.spheres.iter() {
            visitor(handle, entry);
        }
        for (handle, entry) in self.voxels.iter() {
            visitor(handle, entry);
        }
        for (handle, entry) in self.meshes.iter() {
            visitor(handle, entry);
        }
    }

    /// Whether both half-sweeps of a sphere are provably clear of one obstacle.
    ///
    /// `previous` and `following` are the neighboring trajectory samples and
    /// `radius_adjusted` is the sphere radius plus the collision activation
    /// distance. `true` means the two half-sweeps cannot touch the obstacle, so
    /// trajectory validation may skip the exact distance query; `false` never
    /// hides a collision, including for a high-speed step that leaves the
    /// single-sample bounding box.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and
    /// [`SceneError::OutOfRange`] for a negative or non-finite radius.
    pub fn swept_sphere_outside(
        &self,
        handle: ObstacleHandle,
        previous: Vec3,
        current: Vec3,
        following: Vec3,
        radius_adjusted: f32,
    ) -> Result<bool, SceneError> {
        require_non_negative("swept radius", radius_adjusted)?;
        let entry = self.entry_query(handle)?;
        let Some((center, half_extents)) = entry.swept_bounds(radius_adjusted) else {
            return Ok(false);
        };
        let inverse = entry.inverse();
        Ok(is_swept_sphere_outside_box(
            inverse.transform_point(current),
            inverse.transform_point(previous),
            inverse.transform_point(following),
            center,
            half_extents,
            radius_adjusted,
        ))
    }

    fn check_voxel_capacity(&self, grid: &VoxelGrid) -> Result<(), SceneError> {
        if grid.esdf.len() > self.capacity.voxels_per_grid {
            return Err(SceneError::Capacity {
                kind: ObstacleType::VoxelGrid,
                capacity: self.capacity.voxels_per_grid,
            });
        }
        Ok(())
    }
}

/// Several independent collision worlds, one per parallel environment.
///
/// This is the storage half of the Python `SceneCollision.num_envs` contract:
/// `SceneData.from_scene_cfg(..., num_envs=)` allocates each environment its
/// own obstacle slots, and `load_from_scene_cfg`, `update_obstacle_pose`,
/// `enable_obstacle`, and `clear` all take an `env_idx`. Every mutating and
/// querying method here takes that environment index explicitly and returns
/// [`SceneError::EnvIndex`] when it is out of range, so a call always reads or
/// writes exactly the environment it names.
///
/// Each environment is a separate [`Scene`] with the same [`SceneCapacity`].
/// A handle is environment-**local**: it encodes only kind, slot index, and
/// generation, never an environment. It carries meaning only as the pair
/// `(env, handle)` the caller obtained from that environment. Passing one
/// environment's handle with another environment's index is not detected when
/// that other environment happens to hold a live obstacle in the same slot with
/// the same generation — the call then silently addresses *that* obstacle — and
/// is [`SceneError::UnknownObstacle`] only when the slot is free or its
/// generation differs. Keep each environment's handles with the group they came
/// from; there is no global environment tag on a handle.
pub struct MultiEnvScene {
    capacity: SceneCapacity,
    envs: Vec<Scene>,
}

impl MultiEnvScene {
    /// Allocate `num_envs` independent empty scenes of `capacity`.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvCount`] when `num_envs` is zero; a fixed batch
    /// row always has an allocated obstacle environment. Returns
    /// [`SceneError::CapacityTooLarge`] when `capacity` cannot be addressed by
    /// [`ObstacleHandle`]; that check runs **once**, before any environment's
    /// slot storage is allocated, so an out-of-range capacity allocates nothing.
    ///
    /// Each environment still reserves its own slots afterwards, so a capacity
    /// that passes validation but the allocator refuses reports
    /// [`SceneError::Allocation`] for that environment; the environments built
    /// so far are dropped and no partially built scene is returned.
    pub fn new(capacity: SceneCapacity, num_envs: usize) -> Result<Self, SceneError> {
        if num_envs == 0 {
            return Err(SceneError::EnvCount { num_envs });
        }
        validate_capacity(capacity)?;
        let envs = (0..num_envs)
            .map(|_| Scene::try_allocate(capacity))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { capacity, envs })
    }

    /// Number of environments, the Python `SceneCollision.num_envs`.
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Capacity every environment was constructed with.
    pub fn capacity(&self) -> SceneCapacity {
        self.capacity
    }

    /// One environment's scene, for any call this type does not wrap.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn env(&self, env: usize) -> Result<&Scene, SceneError> {
        self.envs.get(env).ok_or(SceneError::EnvIndex {
            env,
            num_envs: self.envs.len(),
        })
    }

    /// One environment's scene, mutably.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn env_mut(&mut self, env: usize) -> Result<&mut Scene, SceneError> {
        let num_envs = self.envs.len();
        self.envs
            .get_mut(env)
            .ok_or(SceneError::EnvIndex { env, num_envs })
    }

    /// World pose of one environment's attachable obstacle.
    ///
    /// This is the pose an attachment fits its group in, so
    /// [`crate::AttachmentManager::attach_from_scene_multi`] can place the same
    /// fitted spheres in every environment.
    ///
    /// The argument pair is the contract: pass the `(env, handle)` you obtained
    /// from that same environment. A handle is environment-local (kind, slot
    /// index, and generation only), so a handle from env 0 used with env 1 is
    /// **not** detectable here — if env 1 happens to hold a live obstacle in the
    /// same slot with the same generation, this returns *that* obstacle's pose.
    /// Keep the handles of each environment in the group they came from; there
    /// is no cheaper guard, and none is added behind the API.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range,
    /// [`SceneError::UnknownObstacle`] when the pair's slot is free or holds
    /// another generation in `env`, and [`SceneError::UnsupportedObstacle`] for
    /// a category with no attachable pose.
    pub fn obstacle_pose(&self, env: usize, handle: ObstacleHandle) -> Result<Se3, SceneError> {
        self.env(env)?.attachable_pose(handle)
    }

    /// Add a cuboid to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_cuboid`] errors.
    pub fn add_cuboid(&mut self, env: usize, cuboid: Cuboid) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_cuboid(cuboid)
    }

    /// Add a capsule to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_capsule`] errors.
    pub fn add_capsule(
        &mut self,
        env: usize,
        capsule: Capsule,
    ) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_capsule(capsule)
    }

    /// Add a cylinder to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_cylinder`] errors.
    pub fn add_cylinder(
        &mut self,
        env: usize,
        cylinder: Cylinder,
    ) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_cylinder(cylinder)
    }

    /// Add a sphere to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_sphere`] errors.
    pub fn add_sphere(&mut self, env: usize, sphere: Sphere) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_sphere(sphere)
    }

    /// Add a triangle mesh to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_mesh`] errors.
    pub fn add_mesh(
        &mut self,
        env: usize,
        mesh: MeshObstacle,
    ) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_mesh(mesh)
    }

    /// Add a dense ESDF grid to one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::add_voxel_grid`] errors.
    pub fn add_voxel_grid(
        &mut self,
        env: usize,
        grid: VoxelGrid,
    ) -> Result<ObstacleHandle, SceneError> {
        self.env_mut(env)?.add_voxel_grid(grid)
    }

    /// Replace one environment's cuboid.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::update_cuboid`] errors.
    pub fn update_cuboid(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        cuboid: Cuboid,
    ) -> Result<(), SceneError> {
        self.env_mut(env)?.update_cuboid(handle, cuboid)
    }

    /// Replace one environment's mesh.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::update_mesh`] errors.
    pub fn update_mesh(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        mesh: MeshObstacle,
    ) -> Result<(), SceneError> {
        self.env_mut(env)?.update_mesh(handle, mesh)
    }

    /// Replace one environment's ESDF values without changing the grid shape.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::update_voxel_esdf`] errors.
    pub fn update_voxel_esdf(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        esdf: &[f32],
    ) -> Result<(), SceneError> {
        self.env_mut(env)?.update_voxel_esdf(handle, esdf)
    }

    /// Write one ESDF value per unique grid-local cell coordinate in one
    /// environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::update_voxel_cells`] errors.
    pub fn update_voxel_cells(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        coordinates: &[[u32; 3]],
        values: &[f32],
    ) -> Result<usize, SceneError> {
        self.env_mut(env)?
            .update_voxel_cells(handle, coordinates, values)
    }

    /// Oriented world bounds of one environment's voxel grid, extents in meters.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::voxel_bounds`] errors.
    pub fn voxel_bounds(&self, env: usize, handle: ObstacleHandle) -> Result<Cuboid, SceneError> {
        self.env(env)?.voxel_bounds(handle)
    }

    /// Resolve an obstacle name in one environment to its handle.
    ///
    /// The name is looked up inside `env` only, so a name registered in another
    /// environment never resolves here. See [`Scene::find_by_name`] for the
    /// name-ownership and disabled-obstacle notes.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range. An unknown
    /// name in a valid environment is `Ok(None)`, not an error.
    pub fn find_by_name(
        &self,
        env: usize,
        kind: ObstacleType,
        name: &str,
    ) -> Result<Option<ObstacleHandle>, SceneError> {
        Ok(self.env(env)?.find_by_name(kind, name))
    }

    /// Move one environment's obstacle, leaving its local geometry unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::update_pose`] errors.
    pub fn update_pose(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        pose: Se3,
    ) -> Result<(), SceneError> {
        self.env_mut(env)?.update_pose(handle, pose)
    }

    /// Enable or disable one environment's obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::set_obstacle_enabled`] errors.
    pub fn set_obstacle_enabled(
        &mut self,
        env: usize,
        handle: ObstacleHandle,
        enabled: bool,
    ) -> Result<(), SceneError> {
        self.env_mut(env)?.set_obstacle_enabled(handle, enabled)
    }

    /// Whether one environment's obstacle takes part in the collision queries.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::is_obstacle_enabled`] errors.
    pub fn is_obstacle_enabled(
        &self,
        env: usize,
        handle: ObstacleHandle,
    ) -> Result<bool, SceneError> {
        self.env(env)?.is_obstacle_enabled(handle)
    }

    /// Remove one environment's obstacle and invalidate its handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::remove`] errors.
    pub fn remove(&mut self, env: usize, handle: ObstacleHandle) -> Result<(), SceneError> {
        self.env_mut(env)?.remove(handle)
    }

    /// Remove every obstacle of one environment, keeping its capacity.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn clear(&mut self, env: usize) -> Result<(), SceneError> {
        self.env_mut(env)?.clear();
        Ok(())
    }

    /// Remove every obstacle of every environment, keeping their capacities.
    pub fn clear_all(&mut self) {
        for scene in &mut self.envs {
            scene.clear();
        }
    }

    /// Number of live obstacles of one category in one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn count(&self, env: usize, kind: ObstacleType) -> Result<usize, SceneError> {
        Ok(self.env(env)?.count(kind))
    }

    /// Signed distance from a world point to one environment's obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] for an out-of-range environment and the
    /// [`Scene::signed_distance`] errors.
    pub fn signed_distance(
        &self,
        env: usize,
        handle: ObstacleHandle,
        point: Vec3,
    ) -> Result<f32, SceneError> {
        self.env(env)?.signed_distance(handle, point)
    }

    /// Signed distance from a world point to the nearest obstacle of one
    /// environment; infinite when that environment holds no obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn min_distance(&self, env: usize, point: Vec3) -> Result<f32, SceneError> {
        Ok(self.env(env)?.min_distance(point))
    }

    /// Nearest obstacle and its signed distance in one environment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::EnvIndex`] when `env` is out of range.
    pub fn nearest(
        &self,
        env: usize,
        point: Vec3,
    ) -> Result<Option<(ObstacleHandle, f32)>, SceneError> {
        Ok(self.env(env)?.nearest(point))
    }
}

#[cfg(test)]
mod tests {
    use super::{Scene, validate_pose};
    use crate::primitive::Cuboid;
    use crate::storage::SceneCapacity;
    use curobo_types::{Quat, Se3, Vec3};

    #[test]
    fn band_quaternion_is_renormalized_and_registration_accepts_it() {
        // The `1e-7 ..= 1e-6` quaternion band: `Se3` renormalizes a 5e-7 norm
        // into a unit rotation, so the defensive `validate_pose` accepts the
        // frame and registration succeeds. Only the raw seven-value entry checks
        // the band, which is where `DegeneratePose` is reachable.
        let band = Quat::from_array([5.0e-7, 0.0, 0.0, 0.0]).expect("finite quaternion");
        let frame = Se3::from_position_quaternion(Vec3::ZERO, band)
            .expect("Se3 renormalizes a 5e-7 quaternion into a rigid frame");

        validate_pose("band", frame).expect("a validated Se3 always passes the shared pose guard");

        let mut scene = Scene::new(SceneCapacity::default());
        let cuboid = Cuboid::new("band", frame, [0.1, 0.1, 0.1]).expect("a valid cuboid");
        scene
            .add_cuboid(cuboid)
            .expect("registration accepts the renormalized frame");

        // Parity with upstream: the raw values that produced that frame are
        // still rejected by the explicit obstacle-pose check.
        assert!(matches!(
            Scene::validate_obstacle_pose("band", [0.0, 0.0, 0.0, 5.0e-7, 0.0, 0.0, 0.0]),
            Err(super::SceneError::DegeneratePose { ref obstacle, .. }) if obstacle == "band"
        ));
    }
}
