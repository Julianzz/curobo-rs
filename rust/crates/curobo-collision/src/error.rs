// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for scene and mesh construction, mutation, and distance queries.

use crate::storage::{ObstacleHandle, ObstacleType};

/// Failure while building, mutating, or querying a [`crate::Scene`].
#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    /// A fixed-capacity obstacle category cannot accept another obstacle.
    #[error("{kind:?} capacity of {capacity} obstacles is exhausted")]
    Capacity {
        /// Category whose capacity was exceeded.
        kind: ObstacleType,
        /// Configured capacity of that category.
        capacity: usize,
    },
    /// The handle is stale (removed, cleared, or never issued by this scene).
    #[error("obstacle {handle:?} is not present in this scene")]
    UnknownObstacle {
        /// Handle supplied by the caller.
        handle: ObstacleHandle,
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
}

/// Failure while loading a triangle mesh.
#[derive(Debug, thiserror::Error)]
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
