// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pose calibration for tool frames and sensors.
//!
//! Exposes shared `f32` refinement primitives used by hand-eye calibration
//! and retargeted pose calibration. No Python or C++ runtime is required.

pub mod error;
pub mod mesh;
pub mod pose;
pub mod pose_calibration;
pub mod refinement;

pub use error::CalibrationError;
pub use mesh::TriangleMesh;
pub use pose::Pose;
pub use pose_calibration::PoseCalibrator;
pub use refinement::{
    ConvergenceStatus, Correspondence, IcpInput, IcpMode, MeshRefinementInput, RefinementConfig,
    RefinementResult, refine_correspondences, refine_icp, refine_mesh_distance,
};
