// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Driver graph capture and replay of a fixed-shape optimizer loop.
//!
//! The portable path is `cubecl-wgpu` (software graph), the only capture backend
//! this host has: the CUDA/HIP hardware graph is G3-blocked without a CUDA
//! device, and `cubecl-metal`/CPU refuse capture by contract. Every device test
//! holds one process-wide lock, so the launch observer sees only the work of the
//! test that installed it.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::logging::{LaunchObservation, LaunchObserver};
use cubecl_runtime::runtime::Runtime;
use curobo_gpu::{
    BackendKind, Capability, CapabilityError, CapabilitySet, CaptureDevice, CaptureDeviceId,
    CapturedGraph, ConditionalGraphStatus, GpuError, GraphConfig, GraphError, GraphOp, GraphStage,
    HostLoopMeasurement, KernelKey, WAYPOINT_CONDITIONAL_SPEEDUP_GATE,
    conditional_graph_gate_report, graph_capabilities, require_conditional_graph_capability,
};

static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cube(launch)]
fn affine_step(x: &[f32], w: &[f32], out: &mut [f32], bias: f32) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = x[i] * w[i] + bias;
    }
}

#[cube(launch)]
fn accumulate_step(update: &[f32], acc: &mut [f32], gain: f32) {
    let i = ABSOLUTE_POS;
    if i < acc.len() {
        acc[i] += gain * update[i];
    }
}

const BIAS: f32 = 0.25;
const GAIN: f32 = 0.5;

struct PortableDevice {
    id: CaptureDeviceId,
    kind: BackendKind,
    client: Client,
    len: usize,
    input: Handle,
    weight: Handle,
    update: Handle,
    accumulator: Handle,
}

impl PortableDevice {
    fn new(kind: BackendKind, len: usize) -> Self {
        let client = <cubecl_wgpu::WgpuRuntime>::client(&Default::default());
        let zeros = vec![0.0f32; len];
        Self {
            id: CaptureDeviceId::new(),
            kind,
            input: client.create_from_slice(f32::as_bytes(&input(len, 0.5))),
            weight: client.create_from_slice(f32::as_bytes(&weights(len))),
            update: client.create_from_slice(f32::as_bytes(&zeros)),
            accumulator: client.create_from_slice(f32::as_bytes(&zeros)),
            client,
            len,
        }
    }

    fn arg(&self, handle: &Handle) -> BufferArg {
        // SAFETY: every handle this device owns holds exactly `len` f32 values,
        // and each kernel below indexes only inside its declared length.
        unsafe { BufferArg::from_raw_parts(handle.clone(), self.len) }
    }

    fn dims(&self) -> (CubeCount, CubeDim) {
        let units = u32::try_from(self.len.clamp(1, 64)).unwrap_or(1);
        let cubes = u32::try_from(self.len).unwrap_or(u32::MAX).div_ceil(units);
        (CubeCount::new_1d(cubes.max(1)), CubeDim::new_1d(units))
    }

    fn step(&self) {
        let (count, dim) = self.dims();
        affine_step::launch(
            &self.client,
            count.clone(),
            dim,
            self.arg(&self.input),
            self.arg(&self.weight),
            self.arg(&self.update),
            BIAS,
        );
        accumulate_step::launch(
            &self.client,
            count,
            dim,
            self.arg(&self.update),
            self.arg(&self.accumulator),
            GAIN,
        );
    }

    fn steps(&self, steps: u32) {
        for _ in 0..steps {
            self.step();
        }
    }

    fn refresh(&self, input: &[f32], accumulator: &[f32]) {
        self.client.write(
            &self.input,
            Bytes::from_bytes_vec(f32::as_bytes(input).to_vec()),
        );
        self.client.write(
            &self.accumulator,
            Bytes::from_bytes_vec(f32::as_bytes(accumulator).to_vec()),
        );
    }

    fn read(&self, handle: &Handle) -> Result<Vec<f32>, String> {
        self.client
            .read_one(handle.clone())
            .map(|bytes| f32::from_bytes(&bytes).to_vec())
            .map_err(|error| error.to_string())
    }

    fn accumulator_value(&self) -> Vec<f32> {
        self.read(&self.accumulator)
            .expect("the accumulator reads back")
    }
}

impl CaptureDevice for PortableDevice {
    type Executable = cubecl::client::Graph;

    fn id(&self) -> CaptureDeviceId {
        self.id
    }

    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn capture_capabilities(&self) -> CapabilitySet {
        graph_capabilities(self.kind)
    }

    fn prepare(&self) -> Result<(), GpuError> {
        self.client
            .graph_prepare()
            .map_err(|error| refused(GraphStage::Prepare, error))
    }

    fn begin(&self) -> Result<(), GpuError> {
        self.client
            .start_capture()
            .map_err(|error| refused(GraphStage::Begin, error))
    }

    fn instantiate(&self) -> Result<Self::Executable, GpuError> {
        self.client
            .stop_capture()
            .map_err(|error| refused(GraphStage::Instantiate, error))
    }

    fn replay(&self, executable: &Self::Executable) -> Result<(), GpuError> {
        // SAFETY: `CapturedGraph` guarantees the executable belongs to this
        // device, every captured handle is still live (the device owns them),
        // and this device performs every write, replay, and read on one thread.
        unsafe { executable.replay() }.map_err(|error| refused(GraphStage::Replay, error))
    }

    fn is_capturing(&self) -> bool {
        self.client.is_capturing()
    }
}

fn refused(stage: GraphStage, error: impl std::fmt::Display) -> GpuError {
    GraphError::Refused {
        stage,
        reason: error.to_string(),
    }
    .into()
}

fn input(len: usize, start: f32) -> Vec<f32> {
    (0..len).map(|i| start + (i as f32) * 0.001).collect()
}

fn weights(len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.5 + ((i % 7) as f32) * 0.25).collect()
}

fn host_expected(input: &[f32], accumulator: &[f32], steps: u32) -> Vec<f32> {
    let weight = weights(input.len());
    let mut acc = accumulator.to_vec();
    for _ in 0..steps {
        let update: Vec<f32> = input
            .iter()
            .zip(&weight)
            .map(|(x, w)| x * w + BIAS)
            .collect();
        for (slot, delta) in acc.iter_mut().zip(&update) {
            *slot += GAIN * delta;
        }
    }
    acc
}

fn config(steps: u32, len: usize) -> GraphConfig {
    GraphConfig::new(
        steps,
        vec![
            GraphOp::new(KernelKey::new("affine_step"), vec![len, len, len]),
            GraphOp::new(KernelKey::new("accumulate_step"), vec![len, len]),
        ],
    )
}

fn capture_steps(device: &PortableDevice, steps: u32, len: usize) -> CapturedGraph<PortableDevice> {
    CapturedGraph::capture(
        device,
        config(steps, len),
        |device| {
            device.steps(1);
            device.accumulator_value();
            Ok(())
        },
        |device| {
            device.steps(steps);
            Ok(())
        },
    )
    .expect("the portable graph captures")
}

const LEN: usize = 1024;
const STEPS: u32 = 50;

/// Skips the calling test on a host that exposes no portable adapter.
///
/// `cubecl-wgpu` and `cubecl-metal` panic with `Unable to acquire wgpu device`
/// when the host has no driver for them, which would report a missing CI GPU as
/// a broken capture path. Every device test therefore returns before it builds
/// a client, and prints one line so the skip is visible in the log and can never
/// be mistaken for a silent pass. A host that does have an adapter runs the test
/// with every assertion intact.
fn without_portable_adapter() -> bool {
    if curobo_gpu::probe_portable_adapters().reports.is_empty() {
        println!("blocked: no portable adapter on this host");
        return true;
    }
    false
}

#[test]
fn cuda_graph_replay_reproduces_direct_dispatch() {
    if without_portable_adapter() {
        return;
    }
    let _gpu = gpu_lock();
    let device = PortableDevice::new(BackendKind::CubeClWgpu, LEN);
    let graph = capture_steps(&device, STEPS, LEN);
    assert_eq!(graph.config().steps(), STEPS);
    assert_eq!(graph.config().launches(), 100);

    let restarted = vec![0.0f32; LEN];
    for (round, refreshed) in [input(LEN, 0.75), input(LEN, -1.5)].into_iter().enumerate() {
        device.refresh(&refreshed, &restarted);
        graph
            .replay(&device, &config(STEPS, LEN))
            .expect("the captured graph replays");
        let replayed = device.accumulator_value();

        let direct_device = PortableDevice::new(BackendKind::CubeClWgpu, LEN);
        direct_device.refresh(&refreshed, &restarted);
        direct_device.steps(STEPS);
        let direct = direct_device.accumulator_value();

        assert_eq!(
            replayed, direct,
            "round {round}: a replay has to reproduce direct dispatch bit-exactly"
        );
        let host = host_expected(&refreshed, &restarted, STEPS);
        for (replay, host) in replayed.iter().zip(&host) {
            let tolerance = 1e-5 * host.abs().max(1.0);
            assert!(
                (replay - host).abs() <= tolerance,
                "round {round}: replay {replay} differs from the host reference {host}"
            );
        }
    }
    assert_eq!(graph.replays(), 2);
}

#[test]
fn cuda_graph_schedule_or_shape_change_needs_a_recapture() {
    if without_portable_adapter() {
        return;
    }
    let _gpu = gpu_lock();
    let device = PortableDevice::new(BackendKind::CubeClWgpu, LEN);
    let graph = capture_steps(&device, STEPS, LEN);

    match graph.replay(&device, &config(STEPS + 1, LEN)) {
        Err(GpuError::GraphStale {
            captured,
            requested,
        }) => {
            assert_eq!(captured, config(STEPS, LEN));
            assert_eq!(requested, config(STEPS + 1, LEN));
        }
        other => panic!("a changed step count must be refused as stale: {other:?}"),
    }
    assert!(
        matches!(
            graph.replay(&device, &config(STEPS, 2 * LEN)),
            Err(GpuError::GraphStale { .. })
        ),
        "a changed extent must be refused as stale"
    );
    assert_eq!(graph.replays(), 0, "a refused replay runs nothing");

    let wide = 2 * LEN;
    let wide_device = PortableDevice::new(BackendKind::CubeClWgpu, wide);
    let wide_graph = capture_steps(&wide_device, STEPS, wide);
    let refreshed = input(wide, 1.25);
    let restarted = vec![0.0f32; wide];
    wide_device.refresh(&refreshed, &restarted);
    wide_graph
        .replay(&wide_device, &config(STEPS, wide))
        .expect("a re-captured graph replays");
    let replayed = wide_device.accumulator_value();

    let direct_device = PortableDevice::new(BackendKind::CubeClWgpu, wide);
    direct_device.refresh(&refreshed, &restarted);
    direct_device.steps(STEPS);
    assert_eq!(replayed, direct_device.accumulator_value());
}

#[test]
fn cuda_graph_metal_and_cpu_refuse_capture_before_touching_the_device() {
    for kind in [
        BackendKind::CubeClMetal,
        BackendKind::CubeClCpu,
        BackendKind::NativeCpu,
    ] {
        assert!(
            !graph_capabilities(kind).contains(Capability::HardwareGraphCapture),
            "{kind} cannot record a driver graph"
        );
        let device = FakeDevice::with_kind(kind);
        let warmup_ran = Cell::new(false);
        let outcome = CapturedGraph::capture(
            &device,
            config(1, 16),
            |_| {
                warmup_ran.set(true);
                Ok(())
            },
            |_| Ok(()),
        );
        match outcome {
            Err(GpuError::Capability(CapabilityError::Missing {
                backend,
                capability,
            })) => {
                assert_eq!(backend, kind);
                assert_eq!(capability, Capability::HardwareGraphCapture);
            }
            other => panic!("{kind} must return a typed capability error: {other:?}"),
        }
        assert!(
            !warmup_ran.get(),
            "the capability gate must fire before the warmup runs"
        );
        assert!(!device.is_capturing());
    }
    for kind in [BackendKind::CubeClWgpu, BackendKind::CubeClCuda] {
        assert!(
            graph_capabilities(kind).contains(Capability::HardwareGraphCapture),
            "{kind} records a driver graph"
        );
    }
}

#[test]
fn cuda_graph_host_traffic_inside_the_window_is_refused() {
    if without_portable_adapter() {
        return;
    }
    let _gpu = gpu_lock();
    let device = PortableDevice::new(BackendKind::CubeClWgpu, 64);
    let read_refused = Arc::new(AtomicBool::new(false));
    let flag = read_refused.clone();
    let outcome = CapturedGraph::capture(
        &device,
        config(1, 64),
        |device| {
            device.steps(1);
            device.accumulator_value();
            Ok(())
        },
        move |device| {
            device.steps(1);
            if device.read(&device.update).is_err() {
                flag.store(true, Ordering::Relaxed);
            }
            // A write cannot enter a recording: the runtime reports it at stop_capture.
            device.refresh(&input(64, 0.0), &vec![0.0f32; 64]);
            Ok(())
        },
    );

    assert!(
        read_refused.load(Ordering::Relaxed),
        "a wgpu capture window records dispatches only, so a host read inside it is refused"
    );
    match outcome {
        Err(GpuError::Graph(GraphError::Refused {
            stage: GraphStage::Instantiate,
            ..
        })) => {}
        other => panic!("a window carrying a host write must not hand back a graph: {other:?}"),
    }
    assert!(
        !device.is_capturing(),
        "a failed capture has to close its window"
    );
}

// `cubecl-metal` exports `MetalRuntime` only on Apple targets. Keep this test
// aligned with the capability suite in `wgpu_capabilities.rs`: on Linux the
// `metal` feature is a no-op and the test must not be compiled.
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn cuda_graph_metal_runtime_refuses_the_window() {
    if without_portable_adapter() {
        return;
    }
    let client = <cubecl_metal::MetalRuntime>::client(&Default::default());
    // Measured here: pool preparation succeeds on Metal, and the refusal is the
    // window itself, because `cubecl-metal` implements no `GraphDriver`.
    let prepared = client.graph_prepare();
    assert!(
        client.start_capture().is_err(),
        "a Metal capture window cannot open (prepare succeeded: {})",
        prepared.is_ok()
    );
    let _ = client.stop_capture();
    assert!(!client.is_capturing(), "the refused window is closed again");
}

#[derive(Default)]
struct LaunchLog(Mutex<Vec<&'static str>>);

impl LaunchObserver for LaunchLog {
    fn launched(&self, kernel: &'static str) {
        if kernel.contains("affine_step") || kernel.contains("accumulate_step") {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(kernel);
        }
    }
}

#[test]
fn cuda_graph_observer_sees_every_recorded_launch_and_no_replay_launch() {
    if without_portable_adapter() {
        return;
    }
    let _gpu = gpu_lock();
    let device = PortableDevice::new(BackendKind::CubeClWgpu, LEN);
    let log = Arc::new(LaunchLog::default());
    let watching = LaunchObservation::new(log.clone());

    let graph = capture_steps(&device, STEPS, LEN);
    let recorded = log
        .0
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert_eq!(
        recorded.len(),
        2 * (1 + STEPS as usize),
        "one warmup iteration plus {STEPS} recorded ones, two launches each"
    );
    for (index, kernel) in recorded.iter().enumerate() {
        let expected = if index % 2 == 0 {
            "affine_step"
        } else {
            "accumulate_step"
        };
        assert!(
            kernel.contains(expected),
            "launch {index} was {kernel}, expected {expected}"
        );
    }

    device.refresh(&input(LEN, 0.5), &vec![0.0f32; LEN]);
    graph
        .replay(&device, &config(STEPS, LEN))
        .expect("the captured graph replays");
    device.accumulator_value();
    assert_eq!(
        log.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        recorded.len(),
        "a replay must not re-enter the per-kernel launch path"
    );
    drop(watching);
}

struct FakeDevice {
    id: CaptureDeviceId,
    kind: BackendKind,
    calls: RefCell<Vec<&'static str>>,
    capturing: Cell<bool>,
    fail_instantiate: Cell<bool>,
    leave_window_open: Cell<bool>,
    replays: Cell<u32>,
}

impl FakeDevice {
    fn new() -> Self {
        Self::with_kind(BackendKind::CubeClWgpu)
    }

    fn with_kind(kind: BackendKind) -> Self {
        Self {
            id: CaptureDeviceId::new(),
            kind,
            calls: RefCell::new(Vec::new()),
            capturing: Cell::new(false),
            fail_instantiate: Cell::new(false),
            leave_window_open: Cell::new(false),
            replays: Cell::new(0),
        }
    }

    fn call(&self, name: &'static str) {
        self.calls.borrow_mut().push(name);
    }
}

impl CaptureDevice for FakeDevice {
    type Executable = u32;

    fn id(&self) -> CaptureDeviceId {
        self.id
    }

    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn capture_capabilities(&self) -> CapabilitySet {
        graph_capabilities(self.kind)
    }

    fn prepare(&self) -> Result<(), GpuError> {
        self.call("prepare");
        self.capturing.set(true);
        Ok(())
    }

    fn begin(&self) -> Result<(), GpuError> {
        self.call("begin");
        Ok(())
    }

    fn instantiate(&self) -> Result<u32, GpuError> {
        self.call("instantiate");
        if !self.leave_window_open.get() {
            self.capturing.set(false);
        }
        if self.fail_instantiate.get() {
            return Err(refused(GraphStage::Instantiate, "doomed recording"));
        }
        Ok(1)
    }

    fn replay(&self, _: &u32) -> Result<(), GpuError> {
        self.call("replay");
        self.replays.set(self.replays.get() + 1);
        Ok(())
    }

    fn is_capturing(&self) -> bool {
        self.capturing.get()
    }
}

#[test]
fn cuda_graph_capture_follows_the_driver_protocol() {
    let device = FakeDevice::new();
    let graph = CapturedGraph::capture(
        &device,
        config(2, 8),
        |device| {
            device.call("warmup");
            Ok(())
        },
        |device| {
            device.call("record");
            Ok(())
        },
    )
    .expect("capture");

    assert_eq!(
        *device.calls.borrow(),
        ["prepare", "warmup", "begin", "record", "instantiate"],
        "the warmup has to leave the pools and the autotuner settled before the window opens"
    );
    assert!(!device.is_capturing());
    assert_eq!(graph.config().launches(), 4);
}

#[test]
fn cuda_graph_failed_recording_closes_the_window_and_returns_its_error() {
    let device = FakeDevice::new();
    let outcome = CapturedGraph::capture(
        &device,
        config(1, 4),
        |_| Ok(()),
        |_| Err(GpuError::UnknownStream { slot: 7 }),
    );

    assert!(matches!(outcome, Err(GpuError::UnknownStream { slot: 7 })));
    assert_eq!(device.calls.borrow().last(), Some(&"instantiate"));
    assert!(!device.is_capturing(), "the window has to be closed");
}

#[test]
fn cuda_graph_refused_instantiate_hands_back_no_graph() {
    let device = FakeDevice::new();
    device.fail_instantiate.set(true);
    let outcome = CapturedGraph::capture(&device, config(1, 4), |_| Ok(()), |_| Ok(()));

    match outcome {
        Err(GpuError::Graph(GraphError::Refused {
            stage: GraphStage::Instantiate,
            reason,
        })) => assert_eq!(reason, "doomed recording"),
        other => panic!("{other:?}"),
    }
    assert!(!device.is_capturing());
}

#[test]
fn cuda_graph_an_open_window_after_instantiate_hands_back_no_graph() {
    let device = FakeDevice::new();
    device.leave_window_open.set(true);
    let outcome = CapturedGraph::capture(&device, config(1, 4), |_| Ok(()), |_| Ok(()));

    assert!(matches!(
        outcome,
        Err(GpuError::Graph(GraphError::WindowStillOpen))
    ));
}

#[test]
fn cuda_graph_foreign_device_cannot_replay() {
    let owner = FakeDevice::new();
    let other = FakeDevice::new();
    let graph =
        CapturedGraph::capture(&owner, config(1, 4), |_| Ok(()), |_| Ok(())).expect("capture");

    match graph.replay(&other, &config(1, 4)) {
        Err(GpuError::ForeignCaptureGraph { owner: reported }) => {
            assert_eq!(reported, owner.id());
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(other.replays.get(), 0);
}

#[test]
fn cuda_graph_conditional_loop_replays_until_the_host_branch_finishes() {
    let device = FakeDevice::new();
    let graph =
        CapturedGraph::capture(&device, config(2, 4), |_| Ok(()), |_| Ok(())).expect("capture");

    let steps = graph
        .replay_until(&device, &config(2, 4), 10, |_, step| Ok(step == 3))
        .expect("conditional loop");
    assert_eq!(steps, 3);
    assert_eq!(graph.replays(), 3);

    let bounded = graph
        .replay_until(&device, &config(2, 4), 5, |_, _| Ok(false))
        .expect("conditional loop");
    assert_eq!(bounded, 5);
    assert_eq!(graph.replays(), 8);

    let none = graph
        .replay_until(&device, &config(2, 4), 0, |_, _| Ok(true))
        .expect("conditional loop");
    assert_eq!(none, 0);
    assert_eq!(graph.replays(), 8);
}

#[test]
fn conditional_graph_gate_reports_typed_unsupported_capability() {
    for backend in [
        BackendKind::CubeClWgpu,
        BackendKind::CubeClMetal,
        BackendKind::CubeClCpu,
        BackendKind::NativeCpu,
        BackendKind::CubeClCuda,
    ] {
        match require_conditional_graph_capability(backend) {
            Err(CapabilityError::Missing {
                backend: reported,
                capability,
            }) => {
                assert_eq!(reported, backend);
                assert_eq!(capability, Capability::CudaGraphConditionalNode);
            }
            other => panic!("{backend:?} must refuse a native branch: {other:?}"),
        }
    }

    let report = conditional_graph_gate_report(BackendKind::CubeClCuda, None);
    assert_eq!(report.status, ConditionalGraphStatus::G3Blocked);
    assert!(!report.conditional_path_measured);
    assert_eq!(report.speedup_gate, WAYPOINT_CONDITIONAL_SPEEDUP_GATE);
    assert_eq!(WAYPOINT_CONDITIONAL_SPEEDUP_GATE, 1.5);
    assert!(format!("{report}").contains("speedup_gate=1.5"));
}

#[test]
fn conditional_graph_gate_measures_host_loop_without_a_conditional_path() {
    let device = FakeDevice::new();
    let graph =
        CapturedGraph::capture(&device, config(2, 4), |_| Ok(()), |_| Ok(())).expect("capture");

    let started = std::time::Instant::now();
    let steps = graph
        .replay_until(&device, &config(2, 4), 10, |_, step| Ok(step == 3))
        .expect("host-loop replay");
    let elapsed = started.elapsed();
    let measurement = HostLoopMeasurement {
        steps,
        replays: graph.replays(),
    };
    let report = conditional_graph_gate_report(device.kind(), Some(measurement));

    assert_eq!(
        measurement,
        HostLoopMeasurement {
            steps: 3,
            replays: 3
        }
    );
    assert_eq!(report.host_loop, Some(measurement));
    assert_eq!(report.status, ConditionalGraphStatus::G3Blocked);
    assert!(!report.conditional_path_measured);
    println!(
        "conditional_graph_gate_capability_report: {report}; elapsed_ns={}",
        elapsed.as_nanos()
    );
}
