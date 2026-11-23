// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for array-based perception operations.

use std::fmt::{Display, Formatter};

/// Errors produced when perception inputs violate their declared array or camera contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptionError {
    /// Camera intrinsics have non-finite, zero, or negative focal lengths,
    /// or a non-finite depth scale.
    InvalidIntrinsics,
    /// An array length does not match the declared image or point layout.
    InvalidShape,
    /// An image dimension is zero or the flat index space overflows.
    InvalidImageSize,
    /// A pose has non-finite components or a zero-length quaternion.
    InvalidPose,
    /// A filter or segmentation setting is outside its supported range.
    InvalidConfig,
    /// Collision spheres are empty, malformed, or contain non-finite values.
    InvalidSpheres,
    /// Depth limits are non-finite, non-positive, or reversed.
    InvalidDepthRange,
    /// The point set or mesh sample does not constrain a rigid pose, or a
    /// refinement rejected every measurement.
    Degenerate,
    /// A mesh-distance refinement was requested with a triangle-less mesh.
    EmptyMesh,
}

impl Display for PerceptionError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidIntrinsics => "invalid camera intrinsics or depth scale",
            Self::InvalidShape => "array shape does not match the declared layout",
            Self::InvalidImageSize => "invalid image size",
            Self::InvalidPose => "invalid camera pose",
            Self::InvalidConfig => "invalid perception configuration",
            Self::InvalidSpheres => "invalid collision sphere array",
            Self::InvalidDepthRange => "invalid depth range",
            Self::Degenerate => "degenerate measurement set",
            Self::EmptyMesh => "mesh contains no triangles",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for PerceptionError {}

/// Result alias for perception operations.
pub type Result<T> = std::result::Result<T, PerceptionError>;

/// Errors produced by block-sparse mapper storage, its decay/recycle pass, and
/// mapper block checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapperError {
    /// A storage setting is outside its supported range.
    InvalidConfig,
    /// A block coordinate is outside the packed hash layout range.
    InvalidBlockCoord,
    /// The block pool has no free or fresh slot left.
    Capacity,
    /// No empty or tombstone slot is reachable in the hash probe chain.
    HashTableFull,
    /// The pool index is not an active block of this storage instance.
    UnknownBlock,
    /// A caller-supplied block index names no live block of the target storage: it
    /// was never allocated, has been released, or lies past the pool high-water
    /// mark. Public entry points report this for a corrupt index argument, while
    /// storage methods keep reporting [`Self::UnknownBlock`].
    InvalidIndex,
    /// A voxel index does not fit the block's `block_size ** 3` voxels.
    InvalidVoxelIndex,
    /// An optional storage channel was addressed while disabled.
    ChannelDisabled,
    /// The checkpoint bytes are structurally invalid, truncated, or fail their checksum.
    CorruptCheckpoint,
    /// A valid checkpoint does not describe the target storage geometry or channels.
    CheckpointMismatch,
    /// A checkpoint can only be restored into an empty storage instance.
    TargetNotEmpty,
    /// One sensor pass touched more blocks than the integrator's visible cap.
    VisibleCapacity,
}

impl Display for MapperError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidConfig => "invalid mapper storage configuration",
            Self::InvalidBlockCoord => "block coordinate is outside the hash layout range",
            Self::Capacity => "block pool capacity is exhausted",
            Self::HashTableFull => "hash table has no insertable slot",
            Self::UnknownBlock => "pool index does not name an active block",
            Self::InvalidIndex => "block index does not name a live block of the target storage",
            Self::InvalidVoxelIndex => "voxel index is outside the block",
            Self::ChannelDisabled => "the addressed storage channel is disabled",
            Self::CorruptCheckpoint => "block checkpoint is corrupt or truncated",
            Self::CheckpointMismatch => "block checkpoint does not match the target storage",
            Self::TargetNotEmpty => "block checkpoint requires an empty target storage",
            Self::VisibleCapacity => "visible block count exceeds the integrator capacity",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for MapperError {}

/// Result alias for mapper storage operations.
pub type MapperResult<T> = std::result::Result<T, MapperError>;
