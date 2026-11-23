// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Array-based depth filtering, robot segmentation, and block-sparse TSDF storage.
//!
//! The crate consumes caller-owned arrays and returns views into reusable buffers.
//! All measurements use metres, radians, seconds, row-major images, and `wxyz`
//! quaternions. All numeric values are float32; there are no sensor drivers or CUDA dependencies.
//! The mapper storage keeps one pre-allocated block pool per channel, so a frame
//! allocates nothing while blocks are allocated, recycled, or decayed.

mod block_hash;
mod checkpoint;
mod depth;
mod error;
mod mapper_capacity;
mod observation;
mod segmentation;
mod storage;

pub use block_hash::{
    COORD_BIAS, COORD_MAX, COORD_MIN, HASH_BITS_PER_AXIS, HASH_EMPTY, HASH_PRIME_X, HASH_PRIME_Y,
    HASH_PRIME_Z, HASH_TOMBSTONE, KEY_MASK, MAX_POOL_IDX, PENDING_POOL_IDX, VALUE_BITS, VALUE_MASK,
    entry_is_occupied, entry_key, entry_pool_idx, is_valid_block_coord, pack_block_key,
    pack_hash_entry, spatial_hash,
};
pub use checkpoint::{CHECKPOINT_FORMAT, CHECKPOINT_VERSION, CheckpointMeta};
pub use depth::{DepthFilter, FilterDepthConfig, FilteredDepth};
pub use error::{MapperError, MapperResult, PerceptionError, Result};
pub use mapper_capacity::{
    DEFAULT_BLOCK_SIZE, DEFAULT_DEPTH_MAXIMUM_M, DEFAULT_DEPTH_MINIMUM_M,
    DEFAULT_ESDF_VOXEL_SIZE_M, DEFAULT_HASH_LOAD_FACTOR, DEFAULT_MINIMUM_TSDF_WEIGHT,
    DEFAULT_POOL_VOXEL_BUDGET, DEFAULT_TRUNCATION_DISTANCE_M, DEFAULT_VOXEL_SIZE_M, MAX_BLOCK_SIZE,
    REFERENCE_BLOCK_EMPTY_THRESHOLD, REFERENCE_BLOCK_SIZE, block_empty_threshold,
    default_max_blocks, hash_capacity, is_supported_block_size,
};
pub use observation::{
    CameraObservation, CameraObservationView, LidarObservation, LidarObservationView,
};
pub use segmentation::{RobotMask, RobotSegmenter};
pub use storage::{BlockSparseStorage, HashStats, StorageConfig, StorageStats};
