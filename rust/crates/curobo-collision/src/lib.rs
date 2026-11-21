// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity collision scene with analytic distance queries.
//!
//! [`Scene`] mirrors the Python `SceneCfg` obstacle set for the primitive
//! categories: cuboid, capsule, cylinder, sphere, and dense ESDF voxel grid.
//! Storage for every category is allocated once from [`SceneCapacity`], and
//! adding, updating, removing, or querying an obstacle reuses that storage, so
//! a distance query never allocates.
//!
//! [`TriangleMesh`] carries the mesh side of the collision model: a triangle
//! list, a deterministic BVH, and CPU closest-point, signed-distance, and ray
//! queries. Mesh obstacles are not yet part of [`Scene`]; the mesh queries run
//! in the mesh frame.
//!
//! Distances use cuRobo's conventions: `f32` meters, `wxyz` quaternions through
//! [`curobo_types::Se3`], local-frame signed distances that are negative inside
//! an obstacle, and a cached world-to-local transform per obstacle.

#![warn(missing_docs)]

mod error;
mod mesh;
mod primitive;
mod scene;
mod storage;

pub use error::{MeshError, SceneError};
pub use mesh::{ClosestPoint, RayHit, TriangleMesh};
pub use primitive::{Capsule, Cuboid, Cylinder, Sphere, VoxelGrid};
pub use scene::Scene;
pub use storage::{ObstacleHandle, ObstacleType, SceneCapacity};
