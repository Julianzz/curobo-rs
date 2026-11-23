// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust reference backend.

mod memory;

use std::collections::HashMap;

use crate::backend::{Backend, BackendId, BackendKind, StreamId, new_backend_id};
use crate::buffer::{BufferId, BufferLayout};
use crate::capability::{Capability, CapabilityError, CapabilitySet};
use crate::device::DeviceProperties;
use crate::error::GpuError;
use crate::kernel::{Access, BindingSpec, KernelContext, KernelHandle, KernelKey, KernelSpec};
use memory::CpuMemory;

static NATIVE_PROPERTIES: DeviceProperties = DeviceProperties::NATIVE_CPU;

/// Reference backend that executes registered kernels serially on the host.
///
/// It is the backend the shipped algorithms and the portable adapters are
/// checked against: a scalar implementation with the same ownership and
/// validation rules as the trait describes. Two bindings of one launch may
/// never name the same buffer, and a buffer never grows past the capacity
/// reserved at allocation.
pub struct CpuBackend {
    id: BackendId,
    capabilities: CapabilitySet,
    memory: CpuMemory,
    streams: Vec<bool>,
    kernels: Vec<Option<KernelSpec>>,
    kernel_slots: HashMap<KernelKey, u32>,
    launch_log: Vec<KernelKey>,
}

impl CpuBackend {
    /// Reference backend advertising the software capabilities it implements.
    pub fn new() -> Self {
        Self::with_capabilities(CapabilitySet::of(&[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::DispatchGraph,
        ]))
    }

    /// Reference backend with an explicit capability set.
    ///
    /// Narrowing the set exercises the negotiation path, which is what the
    /// conformance harnesses need. Production dispatch always constructs
    /// [`CpuBackend::new`].
    pub fn with_capabilities(capabilities: CapabilitySet) -> Self {
        let id = new_backend_id();
        Self {
            id,
            capabilities,
            memory: CpuMemory::new(id),
            streams: Vec::new(),
            kernels: Vec::new(),
            kernel_slots: HashMap::new(),
            launch_log: Vec::new(),
        }
    }

    /// Kernel keys of validated launches, in enqueue order.
    pub fn launch_log(&self) -> &[KernelKey] {
        &self.launch_log
    }

    /// Clears the launch log.
    pub fn clear_launch_log(&mut self) {
        self.launch_log.clear();
    }

    fn live_kernel(&self, kernel: KernelHandle) -> Result<&KernelSpec, GpuError> {
        if kernel.backend_id() != self.id {
            return Err(GpuError::ForeignResource { resource: "kernel" });
        }
        let index = usize::try_from(kernel.slot())
            .map_err(|_| GpuError::UnknownKernel { key: kernel.key() })?;
        self.kernels
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(GpuError::UnknownKernel { key: kernel.key() })
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn id(&self) -> BackendId {
        self.id
    }

    fn kind(&self) -> BackendKind {
        BackendKind::NativeCpu
    }

    fn properties(&self) -> &DeviceProperties {
        &NATIVE_PROPERTIES
    }

    fn capabilities(&self) -> CapabilitySet {
        self.capabilities
    }

    fn allocate(&mut self, layout: BufferLayout) -> Result<BufferId, GpuError> {
        self.memory.allocate(layout)
    }

    fn free(&mut self, buffer: BufferId) -> Result<(), GpuError> {
        self.memory.free(buffer)
    }

    fn resize(&mut self, buffer: BufferId, layout: BufferLayout) -> Result<(), GpuError> {
        self.memory.resize(buffer, layout)
    }

    fn buffer_layout(&self, buffer: BufferId) -> Result<BufferLayout, GpuError> {
        self.memory.layout(buffer)
    }

    fn create_stream(&mut self) -> Result<StreamId, GpuError> {
        let slot = u32::try_from(self.streams.len()).map_err(|_| GpuError::InvalidLayout {
            reason: "stream slot space is exhausted",
        })?;
        self.streams.push(true);
        Ok(StreamId::new(self.id, slot))
    }

    fn destroy_stream(&mut self, stream: StreamId) -> Result<(), GpuError> {
        self.ensure_stream(stream)?;
        self.streams[usize::try_from(stream.slot()).unwrap_or(usize::MAX)] = false;
        Ok(())
    }

    fn ensure_stream(&self, stream: StreamId) -> Result<(), GpuError> {
        if stream.backend_id() != self.id {
            return Err(GpuError::ForeignResource { resource: "stream" });
        }
        let index = usize::try_from(stream.slot()).map_err(|_| GpuError::UnknownStream {
            slot: stream.slot(),
        })?;
        match self.streams.get(index) {
            Some(true) => Ok(()),
            _ => Err(GpuError::UnknownStream {
                slot: stream.slot(),
            }),
        }
    }

    fn register_kernel(&mut self, spec: KernelSpec) -> Result<KernelHandle, GpuError> {
        let key = spec.key();
        if let Some(capability) = self.capabilities.missing(spec.required_capabilities()) {
            return Err(CapabilityError::Missing {
                backend: self.kind(),
                capability,
            }
            .into());
        }
        let work = spec.work();
        if work.grid().contains(&0) || work.workgroup().contains(&0) || spec.bindings().is_empty() {
            return Err(GpuError::InvalidWorkShape { key });
        }
        if spec.bindings().iter().any(|binding| binding.count() == 0) {
            return Err(GpuError::InvalidKernel {
                key,
                reason: "binding counts must be positive",
            });
        }
        self.properties()
            .check(spec.bindings().len(), work, spec.shared_bytes_requested())?;
        if self.kernel_slots.contains_key(&key) {
            return Err(GpuError::DuplicateKernel { key });
        }
        let slot = u32::try_from(self.kernels.len()).map_err(|_| GpuError::InvalidLayout {
            reason: "kernel slot space is exhausted",
        })?;
        self.kernel_slots.insert(key, slot);
        self.kernels.push(Some(spec));
        Ok(KernelHandle::new(self.id, slot, key))
    }

    fn kernel_key(&self, kernel: KernelHandle) -> Result<KernelKey, GpuError> {
        Ok(self.live_kernel(kernel)?.key())
    }

    fn kernel_bindings(&self, kernel: KernelHandle) -> Result<usize, GpuError> {
        Ok(self.live_kernel(kernel)?.bindings().len())
    }

    fn launch(
        &mut self,
        stream: StreamId,
        kernel: KernelHandle,
        buffers: &[BufferId],
    ) -> Result<(), GpuError> {
        self.ensure_stream(stream)?;
        let spec = self.live_kernel(kernel)?;
        let key = spec.key();
        if spec.bindings().len() != buffers.len() {
            return Err(GpuError::ArityMismatch {
                key,
                declared: spec.bindings().len(),
                given: buffers.len(),
            });
        }
        let mut slots = Vec::with_capacity(buffers.len());
        for (index, buffer) in buffers.iter().enumerate() {
            let storage = self.memory.buffer(*buffer)?;
            let declared = spec.bindings()[index];
            if storage.count() != declared.count() {
                return Err(GpuError::ShapeMismatch {
                    key,
                    binding: index,
                    name: declared.name(),
                    expected: declared.count(),
                    found: storage.count(),
                });
            }
            if slots.contains(&buffer.slot()) {
                return Err(GpuError::AliasedBinding {
                    index,
                    slot: buffer.slot(),
                });
            }
            slots.push(buffer.slot());
        }
        let work = spec.work();
        let reference = spec
            .reference_kernel()
            .ok_or(GpuError::MissingReferenceKernel { key })?;
        let declarations: Vec<BindingSpec> = spec.bindings().to_vec();

        self.launch_log.push(key);
        let mut staged = self.memory.take(&slots)?;
        let access: Vec<Access> = declarations
            .iter()
            .map(|binding| binding.access())
            .collect();
        let outcome = {
            let mut views: Vec<&mut [f32]> = staged
                .iter_mut()
                .map(|(_, storage)| storage.as_mut_slice())
                .collect();
            let mut context = KernelContext::new(key, work, &access, &mut views);
            reference(&mut context)
        };
        self.memory.restore(staged);
        outcome
    }

    fn upload(
        &mut self,
        stream: StreamId,
        buffer: BufferId,
        values: &[f32],
    ) -> Result<(), GpuError> {
        self.ensure_stream(stream)?;
        self.memory.upload(buffer, values)
    }

    fn download(
        &mut self,
        stream: StreamId,
        buffer: BufferId,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        self.synchronize(stream)?;
        self.memory.download(buffer, out)
    }

    fn synchronize(&mut self, stream: StreamId) -> Result<(), GpuError> {
        self.ensure_stream(stream)
    }
}
