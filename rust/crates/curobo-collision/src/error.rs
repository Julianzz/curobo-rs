// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for scene construction, mutation, and distance queries.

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
