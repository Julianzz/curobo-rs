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
    Capsule, Cuboid, Cylinder, Sphere, VoxelGrid, is_swept_sphere_outside_box, require_non_negative,
};
use crate::storage::{EntryQuery, ObstacleHandle, ObstacleType, SceneCapacity, Storage};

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
    pub fn new(capacity: SceneCapacity) -> Self {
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

    /// Number of live obstacles in one category.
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
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the cuboid slots are exhausted and
    /// the [`Cuboid::validate`] errors for invalid geometry.
    pub fn add_cuboid(&mut self, cuboid: Cuboid) -> Result<ObstacleHandle, SceneError> {
        cuboid.validate()?;
        self.cuboids.insert(cuboid)
    }

    /// Add a capsule, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the capsule slots are exhausted and
    /// the [`Capsule::validate`] errors for invalid geometry.
    pub fn add_capsule(&mut self, capsule: Capsule) -> Result<ObstacleHandle, SceneError> {
        capsule.validate()?;
        self.capsules.insert(capsule)
    }

    /// Add a cylinder, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the cylinder slots are exhausted and
    /// the [`Cylinder::validate`] errors for invalid geometry.
    pub fn add_cylinder(&mut self, cylinder: Cylinder) -> Result<ObstacleHandle, SceneError> {
        cylinder.validate()?;
        self.cylinders.insert(cylinder)
    }

    /// Add a sphere, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the sphere slots are exhausted and
    /// the [`Sphere::validate`] errors for invalid geometry.
    pub fn add_sphere(&mut self, sphere: Sphere) -> Result<ObstacleHandle, SceneError> {
        sphere.validate()?;
        self.spheres.insert(sphere)
    }

    /// Add a triangle mesh, returning its scene-local handle.
    ///
    /// The mesh owns its vertices, triangle list, and BVH; the handle's pose
    /// places the mesh frame in the world, matching the Python `Mesh` obstacle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the mesh slots are exhausted.
    pub fn add_mesh(&mut self, mesh: MeshObstacle) -> Result<ObstacleHandle, SceneError> {
        self.meshes.insert(mesh)
    }

    /// Add a dense ESDF grid, returning its scene-local handle.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Capacity`] when the grid slots are exhausted or the
    /// grid has more voxels than [`SceneCapacity::voxels_per_grid`].
    pub fn add_voxel_grid(&mut self, grid: VoxelGrid) -> Result<ObstacleHandle, SceneError> {
        grid.validate()?;
        self.check_voxel_capacity(&grid)?;
        self.voxels.insert(grid)
    }

    /// Replace a live cuboid, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and the
    /// [`Cuboid::validate`] errors for invalid geometry.
    pub fn update_cuboid(
        &mut self,
        handle: ObstacleHandle,
        cuboid: Cuboid,
    ) -> Result<(), SceneError> {
        cuboid.validate()?;
        self.cuboids.replace(handle, cuboid)
    }

    /// Replace a live capsule, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and the
    /// [`Capsule::validate`] errors for invalid geometry.
    pub fn update_capsule(
        &mut self,
        handle: ObstacleHandle,
        capsule: Capsule,
    ) -> Result<(), SceneError> {
        capsule.validate()?;
        self.capsules.replace(handle, capsule)
    }

    /// Replace a live cylinder, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and the
    /// [`Cylinder::validate`] errors for invalid geometry.
    pub fn update_cylinder(
        &mut self,
        handle: ObstacleHandle,
        cylinder: Cylinder,
    ) -> Result<(), SceneError> {
        cylinder.validate()?;
        self.cylinders.replace(handle, cylinder)
    }

    /// Replace a live sphere, including its pose.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle and the
    /// [`Sphere::validate`] errors for invalid geometry.
    pub fn update_sphere(
        &mut self,
        handle: ObstacleHandle,
        sphere: Sphere,
    ) -> Result<(), SceneError> {
        sphere.validate()?;
        self.spheres.replace(handle, sphere)
    }

    /// Replace a live mesh, including its pose and geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn update_mesh(
        &mut self,
        handle: ObstacleHandle,
        mesh: MeshObstacle,
    ) -> Result<(), SceneError> {
        self.meshes.replace(handle, mesh)
    }

    /// Replace a live ESDF grid, including its pose and voxel shape.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle,
    /// [`SceneError::Capacity`] when the new grid exceeds
    /// [`SceneCapacity::voxels_per_grid`], and the [`VoxelGrid::validate`] errors.
    pub fn update_voxel_grid(
        &mut self,
        handle: ObstacleHandle,
        grid: VoxelGrid,
    ) -> Result<(), SceneError> {
        grid.validate()?;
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
        self.voxels.get_mut(handle)?.data.set_esdf(esdf.to_vec())
    }

    /// Move a live obstacle, leaving its local geometry unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownObstacle`] for a stale handle.
    pub fn update_pose(&mut self, handle: ObstacleHandle, pose: Se3) -> Result<(), SceneError> {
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
/// [`SceneError::EnvIndex`] when it is out of range, so one environment's
/// obstacle state is never reachable through another environment's index.
///
/// Each environment is a separate [`Scene`] with the same [`SceneCapacity`].
/// Handles stay meaningful inside their own environment only; passing an
/// environment's handle with another environment's index is an
/// [`SceneError::UnknownObstacle`], exactly as it would be inside a single
/// scene.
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
    /// row always has an allocated obstacle environment.
    pub fn new(capacity: SceneCapacity, num_envs: usize) -> Result<Self, SceneError> {
        if num_envs == 0 {
            return Err(SceneError::EnvCount { num_envs });
        }
        Ok(Self {
            capacity,
            envs: (0..num_envs).map(|_| Scene::new(capacity)).collect(),
        })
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
