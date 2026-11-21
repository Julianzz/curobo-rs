// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity collision scene with analytic distance queries.
//!
//! [`Scene`] mirrors the Python `SceneCfg` obstacle set for the primitive
//! categories: cuboid, capsule, cylinder, sphere, and dense ESDF voxel grid.
//! Storage for every category is allocated once from [`SceneCapacity`], and
//! adding, updating, removing, or querying an obstacle reuses that storage, so
//! a distance query never allocates. Mesh geometry and its BVH are not part of
//! this module.
//!
//! Distances use cuRobo's conventions: `f32` meters, `wxyz` quaternions through
//! [`curobo_types::Se3`], local-frame signed distances that are negative inside
//! an obstacle, and a cached world-to-local transform per obstacle.

#![warn(missing_docs)]

mod error;
mod primitive;
mod scene;
mod storage;

pub use error::SceneError;
pub use primitive::{Capsule, Cuboid, Cylinder, Sphere, VoxelGrid};
pub use scene::Scene;
pub use storage::{ObstacleHandle, ObstacleType, SceneCapacity};
