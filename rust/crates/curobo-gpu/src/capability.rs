// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capability vocabulary and the typed capability failure.

use std::fmt::{Display, Formatter};

use thiserror::Error;

use crate::backend::{BackendKind, BackendPolicy};

/// A device feature a kernel or dispatch path may require.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Register and launch kernels.
    KernelLaunch,
    /// Upload and download host memory.
    HostTransfer,
    /// Record a fixed-shape kernel sequence and replay it.
    DispatchGraph,
    /// Capture the sequence into a driver graph; absent on CubeCL-CPU and Metal.
    HardwareGraphCapture,
    /// Device-wide `f32` atomic add.
    F32AtomicAdd,
    /// Device-wide `f32` atomic min/max; absent on wgpu and Metal.
    F32AtomicMinMax,
    /// Half-precision storage.
    F16Storage,
    /// Workgroup shared memory.
    SharedMemory,
    /// Warp or subgroup shuffle; absent on CubeCL-CPU (`plane = 1..1`).
    WarpShuffle,
    /// Native CUDA graph conditional node for data-dependent waypoint branches.
    ///
    /// The C++ runtime uses `cudaGraphConditionalHandle` and a conditional
    /// node; no Rust backend exposes that node, so the v1 host loop stays the
    /// correctness path (T59).
    CudaGraphConditionalNode,
}

impl Capability {
    const ALL: [Capability; 10] = [
        Capability::KernelLaunch,
        Capability::HostTransfer,
        Capability::DispatchGraph,
        Capability::HardwareGraphCapture,
        Capability::F32AtomicAdd,
        Capability::F32AtomicMinMax,
        Capability::F16Storage,
        Capability::SharedMemory,
        Capability::WarpShuffle,
        Capability::CudaGraphConditionalNode,
    ];

    const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }
}

/// A set of [`Capability`] values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CapabilitySet(u32);

impl CapabilitySet {
    /// The empty set.
    pub const EMPTY: Self = Self(0);

    /// Builds a set from the listed capabilities.
    pub fn of(capabilities: &[Capability]) -> Self {
        let mut set = Self::EMPTY;
        for capability in capabilities {
            set.insert(*capability);
        }
        set
    }

    /// Inserts one capability.
    pub fn insert(&mut self, capability: Capability) {
        self.0 |= capability.bit();
    }

    /// Reports whether the set contains `capability`.
    pub fn contains(self, capability: Capability) -> bool {
        self.0 & capability.bit() != 0
    }

    /// Returns the first capability of `required` that this set lacks.
    pub fn missing(self, required: Self) -> Option<Capability> {
        required
            .iter()
            .find(|capability| !self.contains(*capability))
    }

    /// Iterates the members in declaration order.
    pub fn iter(self) -> impl Iterator<Item = Capability> {
        Capability::ALL
            .into_iter()
            .filter(move |capability| self.contains(*capability))
    }
}

/// A negotiated capability requirement that the adapter cannot satisfy.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CapabilityError {
    /// The adapter lacks a capability the kernel or dispatch path requires.
    #[error("{backend:?} lacks the {capability:?} capability")]
    Missing {
        /// Adapter that was asked for the capability.
        backend: BackendKind,
        /// Capability that is absent.
        capability: Capability,
    },
    /// A conformance-only backend was requested by production dispatch.
    #[error("{backend:?} is conformance-only and cannot run under {policy:?} policy")]
    ConformanceOnly {
        /// Backend that production dispatch refused.
        backend: BackendKind,
        /// Policy that refused it.
        policy: BackendPolicy,
    },
    /// The kernel binds more buffers than the adapter supports.
    #[error("binding count {requested} exceeds the {backend:?} limit of {limit}")]
    BindingLimit {
        /// Adapter whose limit was exceeded.
        backend: BackendKind,
        /// Bindings the kernel declares.
        requested: usize,
        /// Adapter binding limit.
        limit: usize,
    },
    /// The workgroup is larger than the adapter's per-axis limit.
    #[error("workgroup {requested:?} exceeds the {backend:?} limit of {limit:?}")]
    WorkgroupLimit {
        /// Adapter whose limit was exceeded.
        backend: BackendKind,
        /// Requested workgroup dimensions.
        requested: [u32; 3],
        /// Adapter per-axis limit.
        limit: [u32; 3],
    },
    /// The workgroup holds more threads than the adapter supports.
    #[error("workgroup of {requested} threads exceeds the {backend:?} limit of {limit}")]
    UnitsLimit {
        /// Adapter whose limit was exceeded.
        backend: BackendKind,
        /// Requested threads per workgroup.
        requested: u64,
        /// Adapter thread limit.
        limit: u64,
    },
    /// The grid is larger than the adapter's per-axis limit.
    #[error("grid {requested:?} exceeds the {backend:?} limit of {limit:?}")]
    GridLimit {
        /// Adapter whose limit was exceeded.
        backend: BackendKind,
        /// Requested grid dimensions.
        requested: [u32; 3],
        /// Adapter per-axis limit.
        limit: [u32; 3],
    },
    /// The kernel requests more shared memory than the adapter supports.
    #[error("shared memory of {requested} bytes exceeds the {backend:?} limit of {limit}")]
    SharedMemoryLimit {
        /// Adapter whose limit was exceeded.
        backend: BackendKind,
        /// Bytes the kernel requests.
        requested: usize,
        /// Adapter limit in bytes.
        limit: usize,
    },
}

/// Speedup over the T46 host loop required before building a CUDA conditional-node path.
pub const WAYPOINT_CONDITIONAL_SPEEDUP_GATE: f32 = 1.5;

/// Capabilities available for the T59 waypoint conditional-node path.
///
/// No Rust backend exposes a native graph branch: CubeCL has no conditional
/// node, so portable backends keep the T46 host loop and a CUDA path is only
/// justified after the 1.5x gate is measured on a CUDA host.
pub fn conditional_graph_capabilities(_kind: BackendKind) -> CapabilitySet {
    CapabilitySet::EMPTY
}

/// Refuses a conditional-node path unless the backend provides a native branch.
pub fn require_conditional_graph_capability(backend: BackendKind) -> Result<(), CapabilityError> {
    let required = CapabilitySet::of(&[Capability::CudaGraphConditionalNode]);
    if let Some(capability) = conditional_graph_capabilities(backend).missing(required) {
        return Err(CapabilityError::Missing {
            backend,
            capability,
        });
    }
    Ok(())
}

/// Host-loop work observed across graph replays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLoopMeasurement {
    /// Number of host decisions made between replays.
    pub steps: u32,
    /// Number of replay dispatches issued.
    pub replays: u64,
}

/// Status of the T59 conditional-node comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionalGraphStatus {
    /// The host loop stays the correctness path; the CUDA comparison is blocked.
    G3Blocked,
}

/// Capability and gate report for waypoint graph branching.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalGraphReport {
    /// Backend the report describes.
    pub backend: BackendKind,
    /// Comparison status.
    pub status: ConditionalGraphStatus,
    /// Structural host-loop measurement, when one was taken.
    pub host_loop: Option<HostLoopMeasurement>,
    /// Speedup gate that remains in force.
    pub speedup_gate: f32,
    /// Whether a CUDA conditional path was timed; false until G3 runs on a CUDA host.
    pub conditional_path_measured: bool,
}

impl Display for ConditionalGraphReport {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "backend={:?} status={:?} speedup_gate={} conditional_path_measured={}",
            self.backend, self.status, self.speedup_gate, self.conditional_path_measured
        )?;
        match self.host_loop {
            Some(measurement) => write!(
                formatter,
                " host_loop_steps={} host_loop_replays={}",
                measurement.steps, measurement.replays
            ),
            None => formatter.write_str(" host_loop=not_measured"),
        }
    }
}

/// Builds a report without claiming any unmeasured conditional-node result.
pub fn conditional_graph_gate_report(
    backend: BackendKind,
    host_loop: Option<HostLoopMeasurement>,
) -> ConditionalGraphReport {
    ConditionalGraphReport {
        backend,
        status: ConditionalGraphStatus::G3Blocked,
        host_loop,
        speedup_gate: WAYPOINT_CONDITIONAL_SPEEDUP_GATE,
        conditional_path_measured: false,
    }
}
