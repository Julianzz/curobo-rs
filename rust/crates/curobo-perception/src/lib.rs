// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Array-based depth filtering and robot segmentation for perception inputs.
//!
//! The crate consumes caller-owned arrays and returns views into reusable buffers.
//! All measurements use metres, radians, seconds, row-major images, and `wxyz`
//! quaternions. All numeric values are float32; there are no sensor drivers or CUDA dependencies.

mod depth;
mod error;
mod observation;
mod segmentation;

pub use depth::{DepthFilter, FilterDepthConfig, FilteredDepth};
pub use error::{PerceptionError, Result};
pub use observation::{
    CameraObservation, CameraObservationView, LidarObservation, LidarObservationView,
};
pub use segmentation::{RobotMask, RobotSegmenter};
