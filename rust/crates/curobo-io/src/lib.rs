// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serialization of robot, scene, and artifact data.
//!
//! [`ArtifactBundle`] opens an export artifact directory: it parses the eight
//! robot manifests written by `cpp_runtime/robot/tools/export_robot_aot.py`,
//! checks their schema versions, dimensions, and SHA-256 checksums against the
//! artifact index, and loads raw tensors with size and checksum validation.
//! [`ArtifactBundle::export`] writes an opened artifact back out in the same
//! schema, recomputing checksums without a Python step.
//!
//! Fixture artifacts (`kind = "fixture"`) carry kernel entries without device
//! code, so [`KernelMetadata::cubin`] is optional metadata rather than a load
//! requirement. A fixture must never be treated as a deployment artifact.

mod artifact;
mod error;
mod export;
mod manifest;

pub use artifact::{ArtifactBundle, ArtifactElement, INDEX_FILE, Manifests, TensorData};
pub use error::ArtifactError;
pub use manifest::{
    ArtifactIndex, ArtifactManifest, DType, IK_SCHEMA_VERSION, IkManifest, IndexManifestEntry,
    IndexTensorEntry, KERNEL_KIND_FIXTURE, KINEMATICS_SCHEMA_VERSION, KernelMetadata, KernelPolicy,
    KinematicsManifest, MAPPER_SCHEMA_VERSION, MOTION_SCHEMA_VERSION, MPC_SCHEMA_VERSION,
    ManifestKind, MapperManifest, MotionManifest, MpcManifest, OptimizerSettings,
    ROLLOUT_SCHEMA_VERSION, RRT_SCHEMA_VERSION, RolloutManifest, RolloutProfile, RrtManifest,
    SceneCapacities, SplineLayout, TRAJOPT_SCHEMA_VERSION, TensorSpec, TrajoptManifest,
};
