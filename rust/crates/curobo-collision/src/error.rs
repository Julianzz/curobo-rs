// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for scene and mesh construction, mutation, and distance queries.

use crate::storage::{ObstacleHandle, ObstacleType};

/// Failure while building, mutating, or querying a [`crate::Scene`].
///
/// `Clone` and `PartialEq` let callers store, compare, and forward a scene
/// failure (the collision cost error keeps the value instead of rendering it
/// into a string). `Eq` is deliberately absent: several variants carry `f32`
/// measurements, which have no total equality.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SceneError {
    /// A fixed-capacity obstacle category cannot accept another obstacle.
    #[error("{kind:?} capacity of {capacity} obstacles is exhausted")]
    Capacity {
        /// Category whose capacity was exceeded.
        kind: ObstacleType,
        /// Configured capacity of that category.
        capacity: usize,
    },
    /// A requested scene capacity exceeds the addressable slot range.
    ///
    /// [`ObstacleHandle`] stores its slot index in a `u32`, so a category with
    /// more than [`crate::MAX_SCENE_SLOTS`] slots could not name its last
    /// obstacle, and the scene rejects the configuration instead of truncating
    /// handles. This is a construction-time error: a live scene never changes
    /// its capacities.
    #[error("{field} capacity of {value} exceeds the {maximum}-slot limit")]
    CapacityTooLarge {
        /// Capacity dimension that failed the check, such as `cuboid` or
        /// `total`.
        field: &'static str,
        /// Requested capacity.
        value: usize,
        /// Largest accepted value.
        maximum: usize,
    },
    /// A scene category's slot storage could not be reserved.
    ///
    /// The capacity is within the addressable range but larger than the
    /// allocator grants; the request is a typed error rather than an abort, so
    /// an untrusted capacity never takes the process down.
    #[error("failed to reserve {capacity} {kind:?} slots: {message}")]
    Allocation {
        /// Category whose slots could not be reserved.
        kind: ObstacleType,
        /// Number of slots requested.
        capacity: usize,
        /// Underlying allocator message.
        message: String,
    },
    /// A same-category obstacle already holds this name.
    ///
    /// Python rejects a duplicate name inside one category on add for
    /// `data_cuboid`, `data_capsule`, `data_cylinder`, and `data_voxel`, and it
    /// checks capacity first. Its name lists include disabled obstacles, and no
    /// type de-duplicates names on a batch reload. `data_mesh.add` checks capacity
    /// only, so this port's mesh rule is deliberately stricter than upstream: it
    /// keeps [`crate::Scene::find_by_name`] unambiguous. Names stay free across
    /// categories, so a cuboid and a voxel grid may share one.
    #[error("{kind:?} obstacle named '{name}' already exists in this scene")]
    DuplicateName {
        /// Category the name is already used in.
        kind: ObstacleType,
        /// Duplicate name.
        name: String,
    },
    /// The handle is stale (removed, cleared, or never issued by this scene).
    #[error("obstacle {handle:?} is not present in this scene")]
    UnknownObstacle {
        /// Handle supplied by the caller.
        handle: ObstacleHandle,
    },
    /// An environment index is outside the multi-environment scene.
    #[error("environment {env} is outside the scene's {num_envs} environments")]
    EnvIndex {
        /// Environment index supplied by the caller.
        env: usize,
        /// Number of environments the scene holds.
        num_envs: usize,
    },
    /// A multi-environment scene was requested with no environments.
    #[error("num_envs must be at least 1, found {num_envs}")]
    EnvCount {
        /// Requested environment count.
        num_envs: usize,
    },
    /// A geometry or query value was NaN or infinite.
    #[error("{field} is not finite: {value}")]
    NonFinite {
        /// Name of the offending value.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A geometry value was outside its documented range.
    #[error("{field} must be {requirement}: {value}")]
    OutOfRange {
        /// Name of the offending value.
        field: &'static str,
        /// Requirement the value failed, such as `non-negative` or `positive`.
        requirement: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A dense voxel grid's feature buffer does not match its declared shape.
    #[error("voxel grid {field} expects {expected} values, found {found}")]
    VoxelShape {
        /// Name of the mismatched field.
        field: &'static str,
        /// Value implied by the grid dimensions.
        expected: usize,
        /// Value supplied by the caller.
        found: usize,
    },
    /// A voxel grid's dimensions overflowed the addressable voxel count.
    #[error("voxel grid {field} overflows the addressable voxel count")]
    VoxelOverflow {
        /// Name of the overflowing field.
        field: &'static str,
    },
    /// A voxel cell coordinate is outside its grid's dimensions.
    #[error(
        "voxel coordinate {coordinate:?} of obstacle {obstacle:?} is outside the grid: \
         axis {axis} has {voxels} voxels"
    )]
    VoxelCoordinate {
        /// Name of the voxel grid obstacle.
        obstacle: String,
        /// Zero-based grid-local coordinate supplied by the caller.
        coordinate: [u32; 3],
        /// Out-of-range axis: `"x"`, `"y"`, or `"z"`.
        axis: &'static str,
        /// Voxel count of the grid along that axis.
        voxels: usize,
    },
    /// The same voxel cell coordinate was written twice, which is ambiguous.
    #[error("voxel coordinate {coordinate:?} of obstacle {obstacle:?} is written more than once")]
    DuplicateVoxelCoordinate {
        /// Name of the voxel grid obstacle.
        obstacle: String,
        /// Grid-local coordinate that the caller repeated.
        coordinate: [u32; 3],
    },
    /// The obstacle category has no attachable pose representation.
    ///
    /// Attachment fits a group of obstacles in one obstacle frame, so it needs a
    /// cuboid or a mesh pose; every other category is rejected here.
    #[error("obstacle category {kind:?} has no attachable pose; use a cuboid or a mesh")]
    UnsupportedObstacle {
        /// Category of the rejected obstacle.
        kind: ObstacleType,
    },
    /// An obstacle pose carries a quaternion too close to zero to be a rotation.
    #[error("obstacle {obstacle:?} pose quaternion norm {norm} is at or below 1e-6")]
    DegeneratePose {
        /// Name of the obstacle whose pose failed the check.
        obstacle: String,
        /// Measured quaternion norm.
        norm: f32,
    },
    /// A collision buffer could not be built for the query shape.
    #[error("invalid query shape: {0}")]
    Shape(#[from] curobo_types::ShapeError),
    /// A query's reusable buffers exceed the documented capacity.
    ///
    /// [`crate::SelfCollision`] and [`crate::SceneCollision`] size their
    /// buffers from the `[batch, horizon, num_spheres, 4]` shape they are given,
    /// so an untrusted shape could otherwise demand an unbounded allocation or
    /// overflow the element product. The query reports this error before
    /// touching its buffers instead.
    #[error("collision query {field} of {value} exceeds the {maximum} limit")]
    QueryCapacity {
        /// Shape product that failed, `"batch * horizon"` or
        /// `"batch * horizon * num_spheres"`.
        field: &'static str,
        /// Offending value. It is `usize::MAX` when the product overflowed the
        /// addressable element count.
        value: usize,
        /// Largest accepted value, one of [`crate::MAX_QUERY_STATES`] or
        /// [`crate::MAX_QUERY_ELEMENTS`].
        maximum: usize,
    },
    /// A tensor argument has the wrong rank or trailing dimension.
    #[error("{what} expects {expected}, found {found:?}")]
    TensorShape {
        /// Name of the argument.
        what: &'static str,
        /// Shape the query needs, as a readable description.
        expected: &'static str,
        /// Shape the caller supplied.
        found: Vec<usize>,
    },
    /// A link name is not part of the robot model's collision links.
    #[error("link {link:?} is not part of the robot model")]
    UnknownLink {
        /// Link name supplied by the caller.
        link: String,
    },
    /// A sphere index is outside the self-collision table.
    #[error("sphere {sphere} is outside the model's {num_spheres} collision spheres")]
    UnknownSphere {
        /// Sphere index supplied by the caller.
        sphere: usize,
        /// Sphere count of the table.
        num_spheres: usize,
    },
    /// Two in-range sphere indices do not form a pair of the table.
    #[error("spheres {first} and {second} do not form a self-collision pair")]
    UnknownPair {
        /// First sphere index.
        first: usize,
        /// Second sphere index.
        second: usize,
    },
    /// A query named a link's own sphere pairs, which never collide by design.
    #[error("spheres of link {link:?} never take part in a self-collision pair")]
    SameLinkPair {
        /// Link whose own pairs were requested.
        link: String,
    },
}

/// Failure while loading a triangle mesh.
///
/// `Clone` and `PartialEq` match [`SceneError`], so an attachment failure that
/// wraps a mesh error can be stored and compared; `Eq` is absent because the
/// `NonFinite` variant carries an `f32`.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MeshError {
    /// The mesh has no vertices or no triangles.
    #[error("mesh has no triangles")]
    Empty,
    /// An OBJ line could not be parsed.
    #[error("OBJ line {line} is malformed: {detail}")]
    ObjSyntax {
        /// One-based OBJ line number.
        line: usize,
        /// What was wrong with the line.
        detail: &'static str,
    },
    /// A face references a vertex that does not exist.
    #[error("face {face} references vertex {index} but the mesh has {vertex_count} vertices")]
    IndexOutOfBounds {
        /// Index of the failing face.
        face: usize,
        /// Vertex index as written in the face (OBJ 1-based, or negative).
        index: i64,
        /// Vertices defined when the face was parsed.
        vertex_count: usize,
    },
    /// A face has more vertices than the supported triangle and quad cases.
    #[error("face {face} has {vertices} vertices; only triangles and quads are supported")]
    UnsupportedFace {
        /// Index of the failing face.
        face: usize,
        /// Vertex count of the face.
        vertices: usize,
    },
    /// A mesh coordinate was NaN or infinite.
    #[error("{field} is not finite: {value}")]
    NonFinite {
        /// Name of the offending value.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A mesh file could not be read.
    #[error("failed to read mesh file {path}: {message}")]
    Io {
        /// Path supplied by the caller.
        path: String,
        /// Underlying I/O error message.
        message: String,
    },
}
