// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native CPU execution of a fixture through the backend contract.

use std::time::Instant;

use curobo_gpu::{
    Backend, BufferId, BufferLayout, Capability, CapabilitySet, CpuBackend, GpuError, KernelHandle,
    StreamId,
};

use crate::catalog::CoreKernel;
use crate::fixtures::Fixture;

/// Backend the oracle runs on: the native CPU reference, advertising the
/// capabilities its scalar execution genuinely provides.
///
/// The shipped [`CpuBackend::new`] advertises launch, transfer, and the software
/// dispatch graph only. A reference kernel that declares workgroup shared memory
/// is still executed serially by the same backend, so the oracle instance also
/// advertises [`Capability::SharedMemory`]; nothing else is added, so a kernel
/// needing a device feature the scalar path cannot provide still fails loudly.
pub(crate) fn oracle_backend() -> CpuBackend {
    CpuBackend::with_capabilities(CapabilitySet::of(&[
        Capability::KernelLaunch,
        Capability::HostTransfer,
        Capability::DispatchGraph,
        Capability::SharedMemory,
    ]))
}

/// Values of every write binding, in argument order.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    values: Vec<Vec<f32>>,
}

impl Outputs {
    /// Builds outputs from write-binding values in argument order.
    pub(crate) fn from_values(values: Vec<Vec<f32>>) -> Self {
        Self { values }
    }

    /// Output at `position` in write-binding order.
    pub fn get(&self, position: usize) -> Option<&[f32]> {
        self.values.get(position).map(Vec::as_slice)
    }

    /// Every output in write-binding order.
    pub fn all(&self) -> &[Vec<f32>] {
        &self.values
    }
}

/// Runs `fixture` on the native CPU backend and returns its write bindings.
///
/// # Errors
///
/// Returns the backend's typed failures: registration, allocation, arity, shape,
/// and the reference kernel's own rejection.
pub fn run_reference(fixture: &Fixture) -> Result<Outputs, GpuError> {
    let mut backend = oracle_backend();
    let stream = backend.create_stream()?;
    let kernel = backend.register_kernel(fixture.spec())?;
    let mut buffers = Vec::with_capacity(fixture.buffers().len());
    for binding in fixture.buffers() {
        let layout = BufferLayout::flat_f32(binding.count())?;
        let id = backend.allocate(layout)?;
        if let Some(values) = binding.data() {
            backend.upload(stream, id, values)?;
        }
        buffers.push(id);
    }
    backend.launch(stream, kernel, &buffers)?;
    let mut values = Vec::new();
    for (position, count) in write_bindings(fixture) {
        let mut out = vec![0.0f32; count];
        backend.download(stream, buffers[position], &mut out)?;
        values.push(out);
    }
    Ok(Outputs { values })
}

/// Backend, stream, kernel, and buffers allocated once for repeated reference runs.
pub struct PreparedReference {
    backend: CpuBackend,
    stream: StreamId,
    kernel: KernelHandle,
    buffers: Vec<BufferId>,
    outputs: Vec<usize>,
}

impl PreparedReference {
    /// Allocates and uploads every binding of one fixed-shape fixture.
    pub fn new(fixture: &Fixture) -> Result<Self, GpuError> {
        let mut backend = oracle_backend();
        let stream = backend.create_stream()?;
        let kernel = backend.register_kernel(fixture.spec())?;
        let mut buffers = Vec::with_capacity(fixture.buffers().len());
        for binding in fixture.buffers() {
            let id = backend.allocate(BufferLayout::flat_f32(binding.count())?)?;
            if let Some(values) = binding.data() {
                backend.upload(stream, id, values)?;
            }
            buffers.push(id);
        }
        let outputs = write_bindings(fixture)
            .map(|(slot, _)| slot)
            .collect::<Vec<_>>();
        Ok(Self {
            backend,
            stream,
            kernel,
            buffers,
            outputs,
        })
    }

    /// Launches the reference kernel and downloads its write bindings.
    pub fn run(&mut self) -> Result<Outputs, GpuError> {
        self.backend
            .launch(self.stream, self.kernel, &self.buffers)?;
        let mut values = Vec::with_capacity(self.outputs.len());
        for slot in &self.outputs {
            let count = self.backend.buffer_layout(self.buffers[*slot])?.count();
            let mut output = vec![0.0_f32; count];
            self.backend
                .download(self.stream, self.buffers[*slot], &mut output)?;
            values.push(output);
        }
        Ok(Outputs::from_values(values))
    }
}

fn write_bindings(fixture: &Fixture) -> impl Iterator<Item = (usize, usize)> + '_ {
    fixture
        .output_slots()
        .map(move |slot| (slot, fixture.count(slot)))
}

/// Timing of one kernel on one backend.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTiming {
    /// Kernel that was timed.
    pub kernel: CoreKernel,
    /// Backend family that executed it.
    pub backend: &'static str,
    /// Wall time of one launch and its readback, in microseconds.
    pub micros: f32,
    /// Timed repetitions.
    pub reps: usize,
}

/// Times `reps` reference launches of `fixture` and reports the mean.
///
/// # Errors
///
/// Returns any typed failure of the reference run.
pub fn time_reference(fixture: &Fixture, reps: usize) -> Result<KernelTiming, GpuError> {
    run_reference(fixture)?;
    let reps = reps.max(1);
    let mut backend = oracle_backend();
    let stream = backend.create_stream()?;
    let kernel = backend.register_kernel(fixture.spec())?;
    let mut buffers: Vec<BufferId> = Vec::with_capacity(fixture.buffers().len());
    for binding in fixture.buffers() {
        let id = backend.allocate(BufferLayout::flat_f32(binding.count())?)?;
        if let Some(values) = binding.data() {
            backend.upload(stream, id, values)?;
        }
        buffers.push(id);
    }
    let sync_slot = fixture.output_slots().next().unwrap_or(0);
    let mut output = vec![0.0f32; fixture.count(sync_slot)];
    let start = Instant::now();
    for _ in 0..reps {
        backend.launch(stream, kernel, &buffers)?;
        backend.download(stream, buffers[sync_slot], &mut output)?;
    }
    let elapsed = start.elapsed();
    #[allow(clippy::cast_precision_loss)]
    let micros = elapsed.as_secs_f32() * 1.0e6 / reps as f32;
    Ok(KernelTiming {
        kernel: fixture.kernel(),
        backend: "native-cpu",
        micros,
        reps,
    })
}
