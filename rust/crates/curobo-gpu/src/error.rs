// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised by the backend contract.

use thiserror::Error;

use crate::backend::{BackendId, BackendKind, BackendPolicy};
use crate::buffer::BufferId;
use crate::capability::CapabilityError;
use crate::graph::{CaptureDeviceId, GraphConfig, GraphError};
use crate::kernel::{Access, KernelKey};

/// A backend contract violation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GpuError {
    /// A required device capability is missing.
    #[error(transparent)]
    Capability(#[from] CapabilityError),
    /// The requested backend kind is not compiled into this build.
    #[error("{kind:?} is not compiled into this build")]
    BackendUnavailable {
        /// Requested backend kind.
        kind: BackendKind,
    },
    /// No compiled backend satisfies the requested policy.
    #[error("no backend is available under {policy:?} policy")]
    NoBackendAvailable {
        /// Policy that filtered out every available backend.
        policy: BackendPolicy,
    },
    /// The backend is compiled into this build but the host exposes no adapter.
    #[error("no usable {kind:?} adapter is available on this host")]
    AdapterUnavailable {
        /// Adapter family that was probed.
        kind: BackendKind,
    },
    /// A handle produced by another backend instance was presented.
    #[error("the {resource} belongs to a different backend")]
    ForeignResource {
        /// Kind of resource, for example `"buffer"`.
        resource: &'static str,
    },
    /// The buffer slot is not live.
    #[error("buffer slot {slot} is not live")]
    UnknownBuffer {
        /// Slot number of the dead handle.
        slot: u32,
    },
    /// The stream slot is not live.
    #[error("stream slot {slot} is not live")]
    UnknownStream {
        /// Slot number of the dead handle.
        slot: u32,
    },
    /// The kernel is not registered on this backend.
    #[error("kernel {key} is not registered")]
    UnknownKernel {
        /// Key named by the stale handle.
        key: KernelKey,
    },
    /// The kernel key is already registered.
    #[error("kernel {key} is already registered")]
    DuplicateKernel {
        /// Key of the duplicate registration.
        key: KernelKey,
    },
    /// The kernel declaration is invalid.
    #[error("kernel {key} is invalid: {reason}")]
    InvalidKernel {
        /// Key of the rejected declaration.
        key: KernelKey,
        /// Why the declaration cannot be registered.
        reason: &'static str,
    },
    /// The kernel declares an empty grid, workgroup, or binding list.
    #[error("kernel {key} declares an empty work shape or binding list")]
    InvalidWorkShape {
        /// Key of the rejected declaration.
        key: KernelKey,
    },
    /// A buffer layout is not usable.
    #[error("invalid buffer layout: {reason}")]
    InvalidLayout {
        /// Why the layout cannot describe a buffer.
        reason: &'static str,
    },
    /// A layout would exceed the buffer's reserved capacity.
    #[error("layout needs {requested} elements but the buffer reserved {capacity}")]
    CapacityExceeded {
        /// Elements the new layout needs.
        requested: usize,
        /// Elements reserved at allocation.
        capacity: usize,
    },
    /// The launch supplied a different binding count than the kernel declares.
    #[error("kernel {key} declares {declared} bindings but {given} were supplied")]
    ArityMismatch {
        /// Key of the launched kernel.
        key: KernelKey,
        /// Bindings declared by the kernel.
        declared: usize,
        /// Buffers supplied by the launch.
        given: usize,
    },
    /// A bound buffer does not hold the element count the kernel was compiled for.
    #[error("kernel {key} binding {name} expects {expected} elements but the buffer holds {found}")]
    ShapeMismatch {
        /// Key of the launched kernel.
        key: KernelKey,
        /// Binding position.
        binding: usize,
        /// Declared binding name.
        name: &'static str,
        /// Elements the kernel declares.
        expected: usize,
        /// Elements the buffer holds.
        found: usize,
    },
    /// A reference kernel accessed a binding against its declared access mode.
    #[error("kernel {key} binding {index} is {access:?}-only")]
    BindingAccess {
        /// Key of the executing kernel.
        key: KernelKey,
        /// Binding position.
        index: usize,
        /// Declared access mode.
        access: Access,
    },
    /// A reference kernel addressed a binding that does not exist.
    #[error("kernel {key} has no binding {index}")]
    UnknownBinding {
        /// Key of the executing kernel.
        key: KernelKey,
        /// Binding position.
        index: usize,
    },
    /// Two bindings of one launch name the same buffer.
    #[error("binding {index} aliases buffer slot {slot}; each binding needs its own buffer")]
    AliasedBinding {
        /// Binding position holding the repeated buffer.
        index: usize,
        /// Reused buffer slot.
        slot: u32,
    },
    /// A host transfer length differs from the buffer's live length.
    #[error("{operation} of {found} elements does not match the buffer length {expected}")]
    HostTransferLength {
        /// Operation name, for example `"upload"`.
        operation: &'static str,
        /// Buffer's live element count.
        expected: usize,
        /// Elements the host supplied or requested.
        found: usize,
    },
    /// A captured graph no longer matches the bound buffer's shape.
    #[error("buffer {buffer} was captured as {captured:?} but is now {current:?}")]
    CaptureShapeChanged {
        /// Buffer whose shape changed after capture.
        buffer: BufferId,
        /// Dimensions pinned at capture.
        captured: Vec<usize>,
        /// Dimensions at replay.
        current: Vec<usize>,
    },
    /// A kernel has no host reference implementation.
    #[error("kernel {key} has no reference implementation on the native CPU backend")]
    MissingReferenceKernel {
        /// Key of the unexecutable kernel.
        key: KernelKey,
    },
    /// A handle passed to a graph replay belongs to a different backend instance.
    #[error("the dispatch graph belongs to backend {owner}")]
    ForeignGraph {
        /// Backend that captured the graph.
        owner: BackendId,
    },
    /// A driver graph captured for a different schedule or shape.
    #[error("the graph was captured for {captured} but replay requested {requested}")]
    GraphStale {
        /// Schedule pinned at capture.
        captured: GraphConfig,
        /// Schedule the replay asked for.
        requested: GraphConfig,
    },
    /// A driver graph was replayed through a different capture device.
    #[error("the graph belongs to {owner}")]
    ForeignCaptureGraph {
        /// Device that captured the graph.
        owner: CaptureDeviceId,
    },
    /// A driver graph capture or replay step was refused.
    #[error(transparent)]
    Graph(#[from] GraphError),
}
