// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL kernels for the hot paths of kinematics, dynamics, collision, cost,
//! optimization, IK result processing, and trajectory evaluation.
//!
//! Each [`CoreKernel`] has one CubeCL source and one host reference in
//! [`mod@reference`]. The reference is the native CPU oracle: the
//! [`curobo_gpu::CpuBackend`] executes it through [`run_reference`], and the
//! conformance suite compares the portable device result against it. The
//! reference mirrors the Python kernel named in each kernel's documentation, and
//! where a `curobo-*` crate already carries that arithmetic the crate is used as
//! a second oracle. The trajectory kernels of [`CoreKernel::TRAJECTORY`] call
//! `curobo-trajectory` directly and consume its basis and time-opt tables as
//! read bindings, so host and device share one indexing contract.
//!
//! # Public surface
//!
//! No CubeCL type appears in this crate's public API. A Rust consumer works with
//! fixtures and their registration specifications, the native oracle
//! ([`run_reference`]), the opaque [`KernelClient`] built by [`client_for`], the
//! fixed-shape [`TrajectoryPlan`], the capability matrix, and the typed errors.
//! The CubeCL sources and the client's interior are private to this crate, so a
//! consumer never names a CubeCL type.
//!
//! A fixture declares a fixed shape ([`CoreShape`]); [`Fixture::spec`] turns it
//! into the [`curobo_gpu::KernelSpec`] the backend registers, and the same
//! fixture is what [`KernelClient::run`] launches. Every function a kernel
//! computes is `f32`, matching the port's conventions.
//!
//! # Parity status
//!
//! Native CPU and `cubecl-wgpu` are measured here. CUDA is **G3-blocked**: this
//! host has no CUDA device, so [`capability_matrix`] reports it as
//! [`Support::Unmeasured`] and no CUDA result is claimed.
//!
//! # Escape hatches
//!
//! No kernel needs an escape hatch: every kernel — the core, trajectory, and
//! mapper families — is portable CubeCL, no direct CUDA kernel exists, and no
//! hand-written WGSL or MSL exists. The T2 spike measured the two primitives the
//! mapper family was expected to need, mesh BVH traversal and sparse compaction,
//! as portable, so neither is on a direct-backend path. The policy and the
//! per-platform rules are in `ESCAPE_HATCH.md`.

#![warn(missing_docs)]
// Only the launch helper needs `unsafe`: CubeCL 0.11.4 takes buffer lengths
// through `BufferArg::from_raw_parts`. Every other module is safe code.

pub mod catalog;
pub mod cpu;
mod device;
pub mod fixtures;
mod gpu;
pub mod mapper;
pub mod reference;
pub mod trajectory;

pub use catalog::{
    COMPACT_CAPACITY, CoreKernel, KernelParams, Subsystem, Support, UncoveredKernel,
    capability_matrix, uncovered_kernels,
};
pub use cpu::{KernelTiming, Outputs, PreparedReference, run_reference, time_reference};
pub use device::{KernelClient, client_for};
pub use fixtures::{CoreShape, Fixture, FixtureBuffer, PARAM_COUNT, fixtures};
pub use gpu::KernelError;
pub use mapper::{HashAllocation, hash_allocation, mapper_fixtures};
pub use trajectory::{TrajectoryPlan, TrajectoryShape, trajectory_fixtures, trajectory_shape};
