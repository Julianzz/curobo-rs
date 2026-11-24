// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Driver graph capture and replay around a fixed-shape solver loop.
//!
//! A [`CapturedGraph`] records a loop's kernel launches into the backend's
//! driver graph and replays them as one dispatch. The window follows CubeCL
//! 0.11.4's capture contract, which is the same shape for a hardware graph
//! (CUDA, HIP) and for the software graph of `cubecl-wgpu`:
//!
//! 1. [`CaptureDevice::prepare`] reserves the pages the recording will ask for.
//! 2. the caller's warmup runs the loop once, outside the window, so every
//!    allocation and autotuning decision is made before recording starts —
//!    nothing may allocate or autotune inside the window.
//! 3. [`CaptureDevice::begin`] opens the window, the caller's recorded closure
//!    issues the loop's launches only, and [`CaptureDevice::instantiate`] closes
//!    it into an executable. This is the driver's `begin`/`instantiate` pair;
//!    [`CaptureDevice::replay`] is its `upload`/`replay` pair, where the driver
//!    stages the executable on its first replay.
//!
//! # What capture cannot do
//!
//! Capture is implemented for CUDA, HIP, and wgpu (software graph);
//! `cubecl-metal` and `cubecl-cpu` return `graph capture is not supported by
//! this backend` (T2 spike, `rust/spikes/cubecl-feasibility/REPORT.md`). This
//! crate refuses those adapters with [`CapabilityError::Missing`] before the
//! runtime is touched, so the macOS graph path is `cubecl-wgpu`, never
//! `cubecl-metal`.
//!
//! There is no conditional node in the API and no rebinding: a graph replays
//! the recorded launches against the exact device buffers it captured, at the
//! shapes recorded with them. Data-dependent control flow is therefore a host
//! loop across replays (see [`CapturedGraph::replay_until`], the v1 Python
//! semantics), and a shape or schedule change needs a new capture, which
//! [`CapturedGraph::replay`] enforces with [`GpuError::GraphStale`].
//!
//! A graph is never required for correctness: direct dispatch stays the
//! reference, and a replay has to reproduce it.
//!
//! # Stream ownership
//!
//! A graph replays on the stream it was captured on, while an input write or an
//! output read between replays is ordered only against the stream that issued
//! it. The contract is therefore one device, used from one thread, for the
//! whole capture/replay lifetime: the [`CaptureDevice`] owns the client that
//! performs every write, replay, and read. Refreshing an input means writing the
//! buffer the graph captured (its handle is pinned by the capture), never
//! binding a new one.

use std::fmt::{Display, Formatter};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use crate::backend::BackendKind;
use crate::capability::{Capability, CapabilityError, CapabilitySet};
use crate::error::GpuError;
use crate::kernel::KernelKey;

static NEXT_CAPTURE_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

/// Identity of one capture device instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CaptureDeviceId(u64);

impl CaptureDeviceId {
    /// Mints an identity. A capture device calls this once, at construction.
    pub fn new() -> Self {
        Self(NEXT_CAPTURE_DEVICE_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl Default for CaptureDeviceId {
    fn default() -> Self {
        Self::new()
    }
}

impl Display for CaptureDeviceId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "capture-device#{}", self.0)
    }
}

/// One kernel launch of a recorded loop iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphOp {
    kernel: KernelKey,
    extents: Vec<usize>,
}

impl GraphOp {
    /// Declares one launch: `kernel` bound to buffers of `extents` elements.
    pub fn new(kernel: KernelKey, extents: Vec<usize>) -> Self {
        Self { kernel, extents }
    }

    /// Kernel this op launches.
    pub fn kernel(&self) -> KernelKey {
        self.kernel
    }

    /// Element extent of every binding, in binding order.
    pub fn extents(&self) -> &[usize] {
        &self.extents
    }
}

/// The schedule a graph was captured for: one iteration's launches and how many
/// iterations were recorded.
///
/// The configuration is the graph's identity. A replay with a different one is
/// [`GpuError::GraphStale`], because the driver replays the recorded kernels at
/// the recorded shapes and nothing can rebind them. Keeping the declaration next
/// to the graph is what turns "the loop changed shape" into a typed re-capture
/// instead of silently wrong output.
///
/// The recorded closure has to issue exactly [`GraphConfig::launches`] launches;
/// the declaration is not observable from inside the window, so the test suite
/// pins it with CubeCL's launch observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphConfig {
    steps: u32,
    ops: Vec<GraphOp>,
}

impl GraphConfig {
    /// Declares `steps` recorded iterations of `ops`.
    pub fn new(steps: u32, ops: Vec<GraphOp>) -> Self {
        Self { steps, ops }
    }

    /// Recorded iterations.
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// Launches of one iteration, in launch order.
    pub fn ops(&self) -> &[GraphOp] {
        &self.ops
    }

    /// Launches the whole recording issues.
    pub fn launches(&self) -> usize {
        usize::try_from(self.steps)
            .unwrap_or(usize::MAX)
            .saturating_mul(self.ops.len())
    }
}

impl Display for GraphConfig {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} steps of {} launches",
            self.steps,
            self.ops.len()
        )
    }
}

/// The step of the capture protocol that a driver refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphStage {
    /// Reserve the pages the recording will ask for.
    Prepare,
    /// Open the recording.
    Begin,
    /// Close the recording into an executable.
    Instantiate,
    /// Enqueue the recorded launches.
    Replay,
}

impl GraphStage {
    /// Verb naming the stage.
    pub const fn name(self) -> &'static str {
        match self {
            GraphStage::Prepare => "prepare",
            GraphStage::Begin => "begin",
            GraphStage::Instantiate => "instantiate",
            GraphStage::Replay => "replay",
        }
    }
}

impl Display for GraphStage {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A driver refusal on the graph path.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphError {
    /// The backend's driver refused a capture or replay step.
    #[error("the driver refused to {stage} the graph: {reason}")]
    Refused {
        /// Step that was refused.
        stage: GraphStage,
        /// Runtime failure text.
        reason: String,
    },
    /// The recording did not close, so no graph could be handed back.
    #[error("the capture window is still open after it was closed")]
    WindowStillOpen,
}

/// The capabilities a backend family offers for driver graph capture.
///
/// Measured in the T2 spike: `cubecl-wgpu` records a software graph, CUDA and
/// HIP record a hardware graph, and `cubecl-metal` and `cubecl-cpu` report
/// `graph capture is not supported by this backend`. CUDA/HIP are declared from
/// that source evidence and stay G3-blocked on a host without the device.
///
/// Only the two capabilities the capture path depends on are listed; the
/// adapter's full set is a [`Backend::capabilities`](crate::Backend::capabilities)
/// answer.
pub fn graph_capabilities(kind: BackendKind) -> CapabilitySet {
    const RECORDS: &[Capability] = &[Capability::KernelLaunch, Capability::HardwareGraphCapture];
    const LAUNCHES: &[Capability] = &[Capability::KernelLaunch];
    match kind {
        BackendKind::CubeClCuda | BackendKind::CubeClWgpu => CapabilitySet::of(RECORDS),
        BackendKind::CubeClMetal | BackendKind::CubeClCpu | BackendKind::NativeCpu => {
            CapabilitySet::of(LAUNCHES)
        }
    }
}

/// A backend that can record its stream into a driver graph.
///
/// The trait is the contract between this crate's capture policy and the crate
/// that owns the client: the owner forwards each step to its runtime and keeps
/// the client private, so no CubeCL type reaches an algorithm API. Every method
/// takes `&self` because a runtime client is shared-borrowed; implementations
/// are used from one thread for the whole capture/replay lifetime (see the
/// module documentation on stream ownership).
pub trait CaptureDevice {
    /// The instantiated graph the driver hands back from
    /// [`instantiate`](Self::instantiate). Opaque to this crate: only the
    /// implementation knows how to replay it.
    type Executable;

    /// Identity of this device instance.
    fn id(&self) -> CaptureDeviceId;

    /// Backend family this device drives.
    fn kind(&self) -> BackendKind;

    /// Capabilities this adapter offers; [`graph_capabilities`] is the
    /// measured table for the portable families.
    fn capture_capabilities(&self) -> CapabilitySet;

    /// Reserve the pages the warmup run and the recording ask for.
    fn prepare(&self) -> Result<(), GpuError>;

    /// Open the recording window.
    fn begin(&self) -> Result<(), GpuError>;

    /// Close the window into an executable.
    ///
    /// Called on every exit path that opened the window, including one where
    /// the recorded work failed: a stream left recording would record every
    /// later launch.
    fn instantiate(&self) -> Result<Self::Executable, GpuError>;

    /// Enqueue the executable's recorded launches.
    ///
    /// # Safety contract of the implementation
    ///
    /// The caller guarantees, as [`CapturedGraph`] does, that the executable
    /// belongs to this device, that every buffer it captured is still live, and
    /// that no other thread touches those buffers while the replay runs.
    fn replay(&self, executable: &Self::Executable) -> Result<(), GpuError>;

    /// Whether the recording window is open.
    fn is_capturing(&self) -> bool;
}

/// A loop iteration schedule recorded into a driver graph.
///
/// The graph is bound to the device that captured it and to the buffers that
/// device owns; [`replay`](Self::replay) refuses a different device and a
/// different [`GraphConfig`].
///
/// Dropping the graph releases the driver's executable and the device pages the
/// capture pinned, so a graph never outlives a pool or schedule change: the new
/// shape is a new capture, never a rebind.
pub struct CapturedGraph<D: CaptureDevice> {
    executable: D::Executable,
    device: CaptureDeviceId,
    config: GraphConfig,
    replays: AtomicU64,
}

impl<D: CaptureDevice> CapturedGraph<D> {
    /// Records `config`'s schedule into a driver graph.
    ///
    /// The protocol is fixed: [`CaptureDevice::prepare`], then `warmup` outside
    /// the window (it may allocate, upload, read, and therefore autotune), then
    /// [`CaptureDevice::begin`], then `record` — launches only — and finally
    /// [`CaptureDevice::instantiate`]. A failure in `warmup`, `begin`, or
    /// `record` still closes the window and is the error returned; a graph is
    /// only handed back when the whole recording instantiated.
    ///
    /// # Errors
    ///
    /// [`CapabilityError::Missing`] before the runtime is touched when the
    /// adapter has no [`Capability::HardwareGraphCapture`], and
    /// [`GraphError`] for a driver refusal.
    pub fn capture(
        device: &D,
        config: GraphConfig,
        warmup: impl FnOnce(&D) -> Result<(), GpuError>,
        record: impl FnOnce(&D) -> Result<(), GpuError>,
    ) -> Result<Self, GpuError> {
        if let Some(capability) = device.capture_capabilities().missing(CapabilitySet::of(&[
            Capability::KernelLaunch,
            Capability::HardwareGraphCapture,
        ])) {
            return Err(CapabilityError::Missing {
                backend: device.kind(),
                capability,
            }
            .into());
        }
        device.prepare()?;
        let recorded = warmup(device)
            .and_then(|()| device.begin())
            .and_then(|()| record(device));
        // Closing is unconditional: a window left open records every later
        // launch, and a refused recording may still have sealed device state.
        let instantiated = device.instantiate();
        recorded?;
        let executable = instantiated?;
        if device.is_capturing() {
            return Err(GraphError::WindowStillOpen.into());
        }
        Ok(Self {
            executable,
            device: device.id(),
            config,
            replays: AtomicU64::new(0),
        })
    }

    /// Re-validates the graph and enqueues its recorded launches.
    ///
    /// Nothing is uploaded and nothing is read here: refresh the captured input
    /// buffers through the device *before* the replay, and read the captured
    /// output buffers *after* it, on the same thread.
    ///
    /// # Errors
    ///
    /// [`GpuError::ForeignCaptureGraph`] when `device` is not the capturing
    /// instance, [`GpuError::GraphStale`] when `config` differs from the captured
    /// schedule (re-capture instead), and [`GraphError`] for a driver refusal.
    pub fn replay(&self, device: &D, config: &GraphConfig) -> Result<(), GpuError> {
        if device.id() != self.device {
            return Err(GpuError::ForeignCaptureGraph { owner: self.device });
        }
        if *config != self.config {
            return Err(GpuError::GraphStale {
                captured: self.config.clone(),
                requested: config.clone(),
            });
        }
        device.replay(&self.executable)?;
        self.replays.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Replays until `done` reports convergence, or `max_steps` is reached.
    ///
    /// This is the v1 conditional path, matching the Python
    /// `cuda_graph_util` semantics: `done` reads the graph's decision output on
    /// the host *between* replays and returns whether the loop finished. The
    /// branch therefore costs one host round trip per step. It cannot move into
    /// the graph — CubeCL's graph API has no branch node, and the capture window
    /// refuses the host read a branch would need — so the CUDA conditional-node
    /// performance path is T59. `done` is evaluated after each replay and is not
    /// called again once `max_steps` is reached.
    ///
    /// Returns the number of replays issued.
    ///
    /// # Errors
    ///
    /// Whatever [`replay`](Self::replay) or `done` returns.
    pub fn replay_until(
        &self,
        device: &D,
        config: &GraphConfig,
        max_steps: u32,
        mut done: impl FnMut(&D, u32) -> Result<bool, GpuError>,
    ) -> Result<u32, GpuError> {
        if max_steps == 0 {
            return Ok(0);
        }
        self.replay(device, config)?;
        let mut steps = 1;
        while steps < max_steps {
            if done(device, steps)? {
                break;
            }
            self.replay(device, config)?;
            steps += 1;
        }
        Ok(steps)
    }

    /// Schedule this graph was captured for.
    pub fn config(&self) -> &GraphConfig {
        &self.config
    }

    /// Replays issued so far.
    pub fn replays(&self) -> u64 {
        self.replays.load(Ordering::Relaxed)
    }
}

impl<D: CaptureDevice> std::fmt::Debug for CapturedGraph<D> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CapturedGraph")
            .field("device", &self.device)
            .field("config", &self.config)
            .field("replays", &self.replays())
            .finish()
    }
}
