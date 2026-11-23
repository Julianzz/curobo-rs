// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend identity, capability negotiation, and the device-owning trait.

use std::fmt::{Display, Formatter};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::buffer::{BufferId, BufferLayout};
use crate::capability::{CapabilityError, CapabilitySet};
use crate::device::DeviceProperties;
use crate::error::GpuError;
use crate::kernel::{KernelHandle, KernelKey, KernelSpec};

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Identity of one backend instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BackendId(u64);

impl BackendId {
    fn next() -> Self {
        Self(NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl Display for BackendId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "backend#{}", self.0)
    }
}

/// Backend family the contract negotiates over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BackendKind {
    /// Native Rust reference that executes kernels serially on the host.
    NativeCpu,
    /// Portable `cubecl-wgpu` adapter (Metal, Vulkan, or WebGPU at runtime).
    CubeClWgpu,
    /// Portable `cubecl-metal` adapter.
    CubeClMetal,
    /// `cubecl-cuda` adapter; requires a CUDA device and the `cuda` feature.
    CubeClCuda,
    /// `cubecl-cpu` adapter; conformance tests only, never production dispatch.
    CubeClCpu,
}

/// Whether a backend may serve production dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendRole {
    /// Selectable by production dispatch.
    Production,
    /// Selectable by conformance tests only.
    Conformance,
}

impl BackendKind {
    /// Every backend in deterministic production preference order.
    pub const PRODUCTION_ORDER: &[BackendKind] = &[
        BackendKind::CubeClCuda,
        BackendKind::CubeClWgpu,
        BackendKind::CubeClMetal,
        BackendKind::NativeCpu,
    ];

    /// Production order followed by the conformance-only adapters.
    pub const CONFORMANCE_ORDER: &[BackendKind] = &[
        BackendKind::CubeClCuda,
        BackendKind::CubeClWgpu,
        BackendKind::CubeClMetal,
        BackendKind::NativeCpu,
        BackendKind::CubeClCpu,
    ];

    /// Role this backend plays in dispatch.
    pub const fn role(self) -> BackendRole {
        match self {
            BackendKind::NativeCpu
            | BackendKind::CubeClWgpu
            | BackendKind::CubeClMetal
            | BackendKind::CubeClCuda => BackendRole::Production,
            BackendKind::CubeClCpu => BackendRole::Conformance,
        }
    }

    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            BackendKind::NativeCpu => "native-cpu",
            BackendKind::CubeClWgpu => "cubecl-wgpu",
            BackendKind::CubeClMetal => "cubecl-metal",
            BackendKind::CubeClCuda => "cubecl-cuda",
            BackendKind::CubeClCpu => "cubecl-cpu",
        }
    }
}

impl Display for BackendKind {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Policy that bounds backend selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendPolicy {
    /// Production dispatch; conformance-only backends are never selected.
    Production,
    /// Conformance dispatch; conformance-only backends may be selected.
    Conformance,
}

/// What a caller asks selection for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendRequest {
    /// Exact backend to use, or `None` to negotiate in preference order.
    pub preferred: Option<BackendKind>,
    /// Policy that bounds the answer.
    pub policy: BackendPolicy,
}

/// The backend selected for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendSelection {
    /// Selected backend family.
    pub kind: BackendKind,
    /// Role the selected backend plays under the request's policy.
    pub role: BackendRole,
}

/// Backends compiled into this build.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackendAvailability {
    kinds: Vec<BackendKind>,
}

impl BackendAvailability {
    /// Builds availability from an explicit list.
    pub fn new(kinds: &[BackendKind]) -> Self {
        Self {
            kinds: kinds.to_vec(),
        }
    }

    /// Adapters this build compiled in.
    ///
    /// The native CPU reference is always present. CubeCL adapters appear only
    /// with their feature enabled, and the conformance-only CubeCL-CPU adapter
    /// is never part of a production build.
    pub fn compiled() -> Self {
        let mut kinds = vec![BackendKind::NativeCpu];
        if cfg!(feature = "cuda") {
            kinds.push(BackendKind::CubeClCuda);
        }
        if cfg!(feature = "wgpu") {
            kinds.push(BackendKind::CubeClWgpu);
        }
        if cfg!(feature = "metal") {
            kinds.push(BackendKind::CubeClMetal);
        }
        Self { kinds }
    }

    /// Reports whether `kind` is available.
    pub fn contains(&self, kind: BackendKind) -> bool {
        self.kinds.contains(&kind)
    }
}

/// Resolves the backend for `request`.
///
/// A preferred backend that is unavailable is an error, never a fallback to a
/// different adapter. Under [`BackendPolicy::Production`] a conformance-only
/// backend is refused with [`CapabilityError::ConformanceOnly`], whether it was
/// requested explicitly or merely listed as available.
pub fn select_backend(
    request: BackendRequest,
    availability: &BackendAvailability,
) -> Result<BackendSelection, GpuError> {
    if let Some(preferred) = request.preferred {
        if !availability.contains(preferred) {
            return Err(GpuError::BackendUnavailable { kind: preferred });
        }
        if preferred.role() == BackendRole::Conformance
            && request.policy == BackendPolicy::Production
        {
            return Err(CapabilityError::ConformanceOnly {
                backend: preferred,
                policy: request.policy,
            }
            .into());
        }
        return Ok(BackendSelection {
            kind: preferred,
            role: preferred.role(),
        });
    }
    let order = match request.policy {
        BackendPolicy::Production => BackendKind::PRODUCTION_ORDER,
        BackendPolicy::Conformance => BackendKind::CONFORMANCE_ORDER,
    };
    order
        .iter()
        .copied()
        .find(|kind| {
            availability.contains(*kind)
                && (request.policy == BackendPolicy::Conformance
                    || kind.role() == BackendRole::Production)
        })
        .map(|kind| BackendSelection {
            kind,
            role: kind.role(),
        })
        .ok_or(GpuError::NoBackendAvailable {
            policy: request.policy,
        })
}

/// Handle to a command stream owned by one backend instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamId {
    backend: BackendId,
    slot: u32,
}

impl StreamId {
    pub(crate) fn new(backend: BackendId, slot: u32) -> Self {
        Self { backend, slot }
    }

    /// Backend that owns the stream.
    pub fn backend_id(self) -> BackendId {
        self.backend
    }

    pub(crate) fn slot(self) -> u32 {
        self.slot
    }
}

impl Display for StreamId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "stream#{}", self.slot)
    }
}

/// A device backend that owns buffers, streams, and registered kernels.
///
/// Every resource is owned by exactly one instance. Handles carry their
/// backend identity and are rejected with [`GpuError::ForeignResource`] when
/// presented elsewhere, so ownership cannot be crossed by mistake.
///
/// `upload` and `download` are host boundaries: they are ordered on a stream,
/// may not appear inside a captured graph, and are the only operations that
/// read or write host memory. `allocate`, `resize`, and `free` are host-side
/// resource operations that the caller serializes against in-flight work.
pub trait Backend {
    /// Identity of this backend instance.
    fn id(&self) -> BackendId;

    /// Backend family and role.
    fn kind(&self) -> BackendKind;

    /// Adapter limits.
    fn properties(&self) -> &DeviceProperties;

    /// Capabilities negotiated for this adapter.
    fn capabilities(&self) -> CapabilitySet;

    /// Reserves storage of `layout` with capacity `layout.count()`.
    fn allocate(&mut self, layout: BufferLayout) -> Result<BufferId, GpuError>;

    /// Releases a buffer; the handle becomes [`GpuError::UnknownBuffer`].
    fn free(&mut self, buffer: BufferId) -> Result<(), GpuError>;

    /// Reinterprets a buffer inside its reserved capacity.
    ///
    /// The new layout may have a smaller element count and any shape, but it
    /// may not exceed the capacity reserved at allocation.
    fn resize(&mut self, buffer: BufferId, layout: BufferLayout) -> Result<(), GpuError>;

    /// Current layout of a buffer.
    fn buffer_layout(&self, buffer: BufferId) -> Result<BufferLayout, GpuError>;

    /// Creates a command stream.
    fn create_stream(&mut self) -> Result<StreamId, GpuError>;

    /// Destroys a stream; the handle becomes [`GpuError::UnknownStream`].
    fn destroy_stream(&mut self, stream: StreamId) -> Result<(), GpuError>;

    /// Rejects an unknown or foreign stream.
    fn ensure_stream(&self, stream: StreamId) -> Result<(), GpuError>;

    /// Registers a kernel once.
    fn register_kernel(&mut self, spec: KernelSpec) -> Result<KernelHandle, GpuError>;

    /// Key of a registered kernel.
    fn kernel_key(&self, kernel: KernelHandle) -> Result<KernelKey, GpuError>;

    /// Binding count the kernel was registered with.
    fn kernel_bindings(&self, kernel: KernelHandle) -> Result<usize, GpuError>;

    /// Enqueues one launch on `stream`.
    fn launch(
        &mut self,
        stream: StreamId,
        kernel: KernelHandle,
        buffers: &[BufferId],
    ) -> Result<(), GpuError>;

    /// Copies host values into the buffer's live length, ordered after prior
    /// work enqueued on `stream`.
    fn upload(
        &mut self,
        stream: StreamId,
        buffer: BufferId,
        values: &[f32],
    ) -> Result<(), GpuError>;

    /// Copies the buffer's live length into `out`, ordered after `stream`.
    fn download(
        &mut self,
        stream: StreamId,
        buffer: BufferId,
        out: &mut [f32],
    ) -> Result<(), GpuError>;

    /// Completes all work enqueued on `stream`.
    fn synchronize(&mut self, stream: StreamId) -> Result<(), GpuError>;
}

pub(crate) fn new_backend_id() -> BackendId {
    BackendId::next()
}
