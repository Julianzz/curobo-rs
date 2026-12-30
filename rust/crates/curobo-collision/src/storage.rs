// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity obstacle storage, handles, and capacity defaults.

use curobo_types::{Se3, Vec3};

use crate::error::SceneError;
use crate::primitive::Primitive;

/// Public obstacle categories, matching the Python `SceneCfg` fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObstacleType {
    /// Oriented box (`SceneCfg.cuboid`).
    Cuboid,
    /// Capsule segment (`SceneCfg.capsule`).
    Capsule,
    /// Local-`z` cylinder (`SceneCfg.cylinder`).
    Cylinder,
    /// Sphere (`SceneCfg.sphere`).
    Sphere,
    /// Dense ESDF grid (`SceneCfg.voxel`).
    VoxelGrid,
    /// Triangle mesh (`SceneCfg.mesh`).
    Mesh,
}

/// Scene-local identifier for one live obstacle.
///
/// Handles carry a slot generation, so a handle to a removed obstacle never
/// resolves to a later obstacle that reuses the same slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObstacleHandle {
    kind: ObstacleType,
    index: u32,
    generation: u32,
}

impl ObstacleHandle {
    pub(crate) fn new(kind: ObstacleType, index: u32, generation: u32) -> Self {
        Self {
            kind,
            index,
            generation,
        }
    }

    /// Obstacle category this handle names.
    pub fn obstacle_type(self) -> ObstacleType {
        self.kind
    }

    /// Slot index inside its category.
    pub fn index(self) -> u32 {
        self.index
    }

    pub(crate) fn generation(self) -> u32 {
        self.generation
    }
}

/// Obstacle counts allocated once per scene category.
///
/// The defaults follow the port's Capacity defaults table for the deployment
/// collision cache (`{cuboid: 8, mesh: 2}`) and the Python
/// `SceneData.create_cache` signature, whose capsule, cylinder, and voxel
/// caches default to `None`. Categories Python leaves unallocated therefore
/// default to zero here and must be requested explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneCapacity {
    /// Maximum cuboids.
    pub cuboid: usize,
    /// Maximum triangle meshes.
    pub mesh: usize,
    /// Maximum capsules.
    pub capsule: usize,
    /// Maximum cylinders.
    pub cylinder: usize,
    /// Maximum spheres.
    pub sphere: usize,
    /// Maximum ESDF grids.
    pub voxel_grid: usize,
    /// Maximum voxels in any one ESDF grid.
    pub voxels_per_grid: usize,
}

impl Default for SceneCapacity {
    fn default() -> Self {
        Self {
            cuboid: 8,
            mesh: 2,
            capsule: 0,
            cylinder: 0,
            sphere: 0,
            voxel_grid: 0,
            voxels_per_grid: 0,
        }
    }
}

pub(crate) struct Entry<T> {
    pub(crate) data: T,
    pub(crate) inverse: Se3,
    /// Whether the collision queries visit this obstacle.
    enabled: bool,
}

impl<T: Primitive> Entry<T> {
    fn new(data: T) -> Self {
        Self {
            inverse: data.pose().inverse(),
            data,
            enabled: true,
        }
    }

    pub(crate) fn local_sdf(&self, world: Vec3) -> f32 {
        self.data.local_sdf(self.inverse.transform_point(world))
    }

    pub(crate) fn replace(&mut self, data: T) {
        self.inverse = data.pose().inverse();
        self.data = data;
    }

    pub(crate) fn set_pose(&mut self, pose: Se3) {
        self.data.set_pose(pose);
        self.inverse = pose.inverse();
    }
}

struct Slot<T> {
    generation: u32,
    entry: Option<Entry<T>>,
}

pub(crate) struct Storage<T> {
    kind: ObstacleType,
    slots: Vec<Slot<T>>,
}

/// The uniform, object-safe view of one live obstacle that the collision
/// queries consume.
///
/// `Entry<T>` caches the inverse pose, so the collision loops do not need to
/// dispatch on the obstacle category.
pub(crate) trait EntryQuery {
    /// World-to-local pose of the obstacle.
    fn inverse(&self) -> Se3;
    /// World pose of the obstacle.
    fn pose(&self) -> Se3;
    /// Signed distance and the gradient of its negation, in the local frame.
    fn local_sdf_with_gradient(&self, local: Vec3, query_distance: f32) -> (f32, Vec3);
    /// Local-frame `(center, half_extents)` for swept rejection, or `None`.
    fn swept_bounds(&self, radius_adjusted: f32) -> Option<(Vec3, Vec3)>;
}

impl<T: Primitive> EntryQuery for Entry<T> {
    fn inverse(&self) -> Se3 {
        self.inverse
    }

    fn pose(&self) -> Se3 {
        self.data.pose()
    }

    fn local_sdf_with_gradient(&self, local: Vec3, query_distance: f32) -> (f32, Vec3) {
        self.data.local_sdf_with_gradient(local, query_distance)
    }

    fn swept_bounds(&self, radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        self.data.swept_bounds(radius_adjusted)
    }
}

impl<T: Primitive> Storage<T> {
    pub(crate) fn new(kind: ObstacleType, capacity: usize) -> Self {
        Self {
            kind,
            slots: (0..capacity)
                .map(|_| Slot {
                    generation: 0,
                    entry: None,
                })
                .collect(),
        }
    }

    pub(crate) fn insert(&mut self, data: T) -> Result<ObstacleHandle, SceneError> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.entry.is_none())
            .ok_or(SceneError::Capacity {
                kind: self.kind,
                capacity: self.slots.len(),
            })?;
        // Python checks capacity first and then rejects a duplicate name inside
        // one category (`data_cuboid.add`, `data_capsule.add`, ...). Its name
        // lists include disabled obstacles, so this scans every live entry rather
        // than the collision-visible ones. Names stay free across categories.
        if self
            .iter_all()
            .any(|(_, entry)| entry.data.name() == data.name())
        {
            return Err(SceneError::DuplicateName {
                kind: self.kind,
                name: data.name().to_owned(),
            });
        }
        let slot = &mut self.slots[index];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.entry = Some(Entry::new(data));
        Ok(ObstacleHandle::new(
            self.kind,
            index as u32,
            slot.generation,
        ))
    }

    fn slot_index(&self, handle: ObstacleHandle) -> Result<usize, SceneError> {
        let unknown = || SceneError::UnknownObstacle { handle };
        if handle.obstacle_type() != self.kind {
            return Err(unknown());
        }
        let index = handle.index() as usize;
        let slot = self.slots.get(index).ok_or_else(unknown)?;
        if slot.generation != handle.generation() || slot.entry.is_none() {
            return Err(unknown());
        }
        Ok(index)
    }

    pub(crate) fn get(&self, handle: ObstacleHandle) -> Result<&Entry<T>, SceneError> {
        let index = self.slot_index(handle)?;
        Ok(self.slots[index]
            .entry
            .as_ref()
            .expect("slot_index checks the entry is live"))
    }

    pub(crate) fn get_mut(&mut self, handle: ObstacleHandle) -> Result<&mut Entry<T>, SceneError> {
        let index = self.slot_index(handle)?;
        Ok(self.slots[index]
            .entry
            .as_mut()
            .expect("slot_index checks the entry is live"))
    }

    pub(crate) fn replace(&mut self, handle: ObstacleHandle, data: T) -> Result<(), SceneError> {
        let target = self.slot_index(handle)?;
        // A replacement carries its own name, so it can rename an obstacle. Keep
        // one name per category here as well, otherwise a name lookup would
        // become ambiguous. Python updates address obstacles by their (immutable)
        // name and therefore needs no equivalent check.
        if self.iter_all().any(|(other, entry)| {
            other.index() as usize != target && entry.data.name() == data.name()
        }) {
            return Err(SceneError::DuplicateName {
                kind: self.kind,
                name: data.name().to_owned(),
            });
        }
        self.get_mut(handle)?.replace(data);
        Ok(())
    }

    /// Enable or disable one live obstacle for the collision queries.
    ///
    /// A disabled obstacle keeps its slot, handle, and geometry: explicit
    /// distance queries still answer, replaced geometry keeps the disabled
    /// state, and [`Storage::iter`] (which every collision and swept query uses)
    /// skips it until it is enabled again.
    pub(crate) fn set_enabled(
        &mut self,
        handle: ObstacleHandle,
        enabled: bool,
    ) -> Result<(), SceneError> {
        self.get_mut(handle)?.enabled = enabled;
        Ok(())
    }

    pub(crate) fn is_enabled(&self, handle: ObstacleHandle) -> Result<bool, SceneError> {
        Ok(self.get(handle)?.enabled)
    }

    pub(crate) fn remove(&mut self, handle: ObstacleHandle) -> Result<(), SceneError> {
        let index = self.slot_index(handle)?;
        self.slots[index].entry = None;
        Ok(())
    }

    pub(crate) fn count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.entry.is_some())
            .count()
    }

    pub(crate) fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.entry = None;
        }
    }

    /// Every live obstacle, whether or not the collision queries visit it.
    ///
    /// Name lookups use this so a disabled obstacle still resolves, matching
    /// Python's `names` lists, which are independent of the enable mask. Every
    /// collision and swept query uses [`Storage::iter`], which skips disabled
    /// entries.
    pub(crate) fn iter_all(&self) -> impl Iterator<Item = (ObstacleHandle, &Entry<T>)> {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            slot.entry.as_ref().map(|entry| {
                (
                    ObstacleHandle::new(self.kind, index as u32, slot.generation),
                    entry,
                )
            })
        })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (ObstacleHandle, &Entry<T>)> {
        self.iter_all().filter(|(_, entry)| entry.enabled)
    }

    pub(crate) fn nearest(&self, world: Vec3) -> Option<(ObstacleHandle, f32)> {
        self.iter()
            .map(|(handle, entry)| (handle, entry.local_sdf(world)))
            .min_by(|left, right| left.1.total_cmp(&right.1))
    }
}
