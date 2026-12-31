// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity collision scene with analytic distance queries and the
//! sphere-based robot collision queries built on it.
//!
//! [`Scene`] mirrors the Python `SceneCfg` obstacle set: cuboid, capsule,
//! cylinder, sphere, dense ESDF voxel grid, and triangle mesh. Storage for every
//! category is allocated once from [`SceneCapacity`], and adding, updating,
//! removing, or querying an obstacle reuses that storage, so a distance query
//! never allocates.
//!
//! [`TriangleMesh`] carries the mesh side of the collision model: a triangle
//! list, a deterministic BVH, and CPU closest-point, signed-distance, and ray
//! queries. [`MeshObstacle`] places one in the world, and the scene reserves
//! two mesh slots by default, the `{cuboid: 8, mesh: 2}` collision cache of the
//! deployment contract.
//!
//! [`SelfCollision`] checks sphere pairs of a robot model and [`SceneCollision`]
//! checks robot spheres against the scene, both producing the distance and
//! gradient buffers that the collision costs and `validate` consume.
//! [`Scene::swept_sphere_outside`] is the conservative bound trajectory
//! validation uses to skip an exact query; [`SweptCollision`] evaluates the
//! swept states themselves, and [`apply_speed_metric`] scales an accumulated
//! collision cost by sphere speed.
//!
//! [`fit_spheres_to_mesh`] approximates a mesh with inscribed spheres on a
//! deterministic voxel grid, [`morphit_sphere_fit`] refines those seeds with the
//! MorphIt Adam objective, [`compute_sphere_fit_metrics`] reports the coverage,
//! protrusion, and gap quality of either fit, and [`AttachmentManager`]
//! installs a grasped object's spheres in a robot link and combines payload
//! inertials, without rebuilding the planner or the model.
//!
//! [`MultiEnvScene`] holds one independent [`Scene`] per parallel environment,
//! the Python `SceneCollision.num_envs` storage, and
//! [`SceneCollision::forward_multi_env`] queries the environment each batch row
//! names, so no environment's obstacle state is reachable without its index.
//!
//! Distances use cuRobo's conventions: `f32` meters, `wxyz` quaternions through
//! [`curobo_types::Se3`], local-frame signed distances that are negative inside
//! an obstacle, and a cached world-to-local transform per obstacle.

#![warn(missing_docs)]

mod attachment;
mod collision;
mod error;
mod mesh;
mod primitive;
mod robot_checker;
mod scene;
mod sphere_fit;
mod sphere_fit_cluster;
mod sphere_fit_morphit;
mod storage;
mod swept;

pub use attachment::{
    AttachmentError, AttachmentManager, DetachOutcome, INACTIVE_SPHERE_RADIUS, LinkInertial,
};
pub use collision::{
    LinkPair, MAX_QUERY_ELEMENTS, MAX_QUERY_STATES, PairState, SceneCollision, SceneCollisionCfg,
    SelfCollision, SelfCollisionCfg, SelfCollisionReduction, SelfCollisionTable, SpherePair,
    validate_query_buffers,
};
pub use error::{MeshError, SceneError};
pub use mesh::{ClosestPoint, MeshObstacle, RayHit, TriangleMesh};
pub use primitive::{Capsule, Cuboid, Cylinder, Sphere, VoxelGrid};
pub use robot_checker::{
    RobotCheckerError, RobotCheckerResult, RobotCollisionChecker, RobotCollisionCheckerCfg,
};
pub use scene::{MultiEnvScene, Scene};
pub use sphere_fit::{
    MAX_GRID_POINTS, SphereFitConfig, SphereFitError, SphereFitMetricCfg, SphereFitMetrics,
    SphereFitResult, compute_sphere_fit_metrics, estimate_sphere_count, fit_spheres_to_mesh,
};
pub use sphere_fit_cluster::{
    ClusterFitError, ClusterFitResult, ClusterMeshFitConfig, ClusterMeshFitResult,
    ClusterSphereFitConfig, ClusterSphereFitter, cluster_fit_mesh,
};
pub use sphere_fit_morphit::{
    MorphItConfig, MorphItError, MorphItLossWeights, MorphItLosses, MorphItObjective,
    MorphItResult, MorphItWarning, morphit_loss_and_gradient, morphit_sphere_fit,
};
pub use storage::{MAX_SCENE_SLOTS, ObstacleHandle, ObstacleType, SceneCapacity};
pub use swept::{SWEEP_STEPS, SweptCollision, SweptCollisionCfg, apply_speed_metric};
