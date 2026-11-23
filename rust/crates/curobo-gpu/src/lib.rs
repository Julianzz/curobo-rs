// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device backend contract for the cuRobo Rust port.
//!
//! [`Backend`] owns every device resource: buffers, streams, and registered
//! kernels belong to exactly one backend instance, and a handle presented to a
//! different instance is a typed [`GpuError::ForeignResource`] instead of
//! undefined behaviour. A buffer reserves its capacity at allocation; a later
//! [`Backend::resize`] may reinterpret the layout inside that capacity but
//! never grows it.
//!
//! Capabilities are negotiated, never assumed. A kernel that requires a
//! capability its adapter lacks is rejected with a typed [`CapabilityError`]
//! when it is registered, and [`DispatchGraph`] capture requires
//! [`Capability::DispatchGraph`]. A missing capability is an error; no path
//! silently falls back to a slower backend or a host implementation.
//!
//! [`CpuBackend`] is the native Rust reference: it executes registered
//! reference kernels serially on the host and is the backend that portable
//! adapters are compared against. CubeCL-CPU is conformance-only:
//! [`BackendKind::role`] reports [`BackendRole::Conformance`] and
//! [`select_backend`] never returns it under [`BackendPolicy::Production`].
//!
//! No CubeCL type appears in this public surface. The CubeCL adapters that
//! implement [`Backend`] live behind this contract.
//!
//! # Parity status
//!
//! Correctness here is argued against the native CPU reference only.
//! Python-oracle parity and CUDA parity are **G3-blocked** on a host without a
//! CUDA device: [`DeviceProperties::declared`] returns `None` for
//! [`BackendKind::CubeClCuda`], the CUDA adapter is absent from a default
//! build, and a CUDA request fails with a typed error instead of falling back.
//! Neither parity suite is claimed as passing.

#![warn(missing_docs)]
#![forbid(unsafe_code)]

mod backend;
mod buffer;
mod capability;
mod cpu;
mod device;
mod dispatch;
mod error;
mod kernel;

pub use backend::{
    Backend, BackendAvailability, BackendId, BackendKind, BackendPolicy, BackendRequest,
    BackendRole, BackendSelection, StreamId, select_backend,
};
pub use buffer::{BufferId, BufferLayout, DType};
pub use capability::{Capability, CapabilityError, CapabilitySet};
pub use cpu::CpuBackend;
pub use device::DeviceProperties;
pub use dispatch::{DispatchGraph, DispatchOp};
pub use error::GpuError;
pub use kernel::{
    Access, BindingSpec, KernelContext, KernelHandle, KernelKey, KernelSpec, ReferenceKernel,
    WorkShape,
};
