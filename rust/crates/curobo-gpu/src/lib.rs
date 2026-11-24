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
//! [`CapturedGraph`] records a fixed-shape solver loop into the backend's
//! driver graph: wgpu (software graph), CUDA, and HIP can record, while
//! [`BackendKind::CubeClMetal`] and the CPU backends return a typed
//! [`CapabilityError`] instead. A shape or schedule change is a re-capture, and
//! data-dependent control flow stays a host loop across replays.
//!
//! [`CpuBackend`] is the native Rust reference: it executes registered
//! reference kernels serially on the host and is the backend that portable
//! adapters are compared against. CubeCL-CPU is conformance-only:
//! [`BackendKind::role`] reports [`BackendRole::Conformance`] and
//! [`select_backend`] never returns it under [`BackendPolicy::Production`].
//!
//! No CubeCL type appears in this public surface. The CubeCL adapters that
//! implement [`Backend`] live behind this contract. [`probe_portable_adapters`]
//! reports what each portable route's adapter actually states — limits,
//! atomics, f16, subgroup, workgroup storage, storage-buffer count — so a
//! caller negotiates against the host instead of a declared table; macOS
//! reports both its `cubecl-wgpu` and its `cubecl-metal` route.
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

mod adapter;
mod backend;
mod buffer;
mod capability;
mod cpu;
mod device;
mod dispatch;
mod error;
mod graph;
mod kernel;

pub use adapter::{
    AdapterApi, AdapterFeatures, AdapterLimits, AdapterProbe, AdapterReport,
    probe_portable_adapters,
};
pub use backend::{
    Backend, BackendAvailability, BackendId, BackendKind, BackendPolicy, BackendRequest,
    BackendRole, BackendSelection, StreamId, select_backend,
};
pub use buffer::{BufferId, BufferLayout, DType};
pub use capability::{
    Capability, CapabilityError, CapabilitySet, ConditionalGraphReport, ConditionalGraphStatus,
    HostLoopMeasurement, WAYPOINT_CONDITIONAL_SPEEDUP_GATE, conditional_graph_capabilities,
    conditional_graph_gate_report, require_conditional_graph_capability,
};
pub use cpu::CpuBackend;
pub use device::DeviceProperties;
pub use dispatch::{DispatchGraph, DispatchOp};
pub use error::GpuError;
pub use graph::{
    CaptureDevice, CaptureDeviceId, CapturedGraph, GraphConfig, GraphError, GraphOp, GraphStage,
    graph_capabilities,
};
pub use kernel::{
    Access, BindingSpec, KernelContext, KernelHandle, KernelKey, KernelSpec, ReferenceKernel,
    WorkShape,
};
