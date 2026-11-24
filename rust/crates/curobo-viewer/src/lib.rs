// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Visualization data contract for cuRobo scenes, robots, spheres, and trajectories.
//!
//! This crate builds the data consumed by the public viewer and serializes it to
//! USDA. It does not depend on a Python runtime, a C++ runtime, or an interactive
//! visualization adapter; the USDA text is the portable interchange format.

pub mod builder;
pub mod error;
pub mod parser;
pub mod scene;
pub mod usda;

pub use builder::ViewerSceneBuilder;
pub use error::ViewerError;
pub use parser::parse_usda;
pub use scene::{RobotLink, SceneObject, TrajectoryFrame, ViewerPose, ViewerScene, ViewerSphere};
pub use usda::UsdWriter;
