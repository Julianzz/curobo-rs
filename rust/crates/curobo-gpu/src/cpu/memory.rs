// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffer storage and ownership checks of the native CPU reference backend.

use crate::backend::BackendId;
use crate::buffer::{BufferId, BufferLayout};
use crate::error::GpuError;

pub(super) struct CpuBuffer {
    layout: BufferLayout,
    capacity: usize,
    data: Vec<f32>,
}

impl CpuBuffer {
    fn new(layout: BufferLayout) -> Self {
        let count = layout.count();
        Self {
            layout,
            capacity: count,
            data: vec![0.0f32; count],
        }
    }

    pub(super) fn count(&self) -> usize {
        self.layout.count()
    }

    pub(super) fn layout(&self) -> &BufferLayout {
        &self.layout
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn set_layout(&mut self, layout: BufferLayout) {
        self.layout = layout;
    }

    pub(super) fn as_slice(&self) -> &[f32] {
        let count = self.layout.count();
        &self.data[..count]
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [f32] {
        let count = self.layout.count();
        &mut self.data[..count]
    }

    pub(super) fn write(&mut self, values: &[f32]) {
        let count = self.count();
        self.data[..count].copy_from_slice(values);
    }
}

/// Buffer arena of one reference backend instance.
pub(super) struct CpuMemory {
    backend: BackendId,
    buffers: Vec<Option<CpuBuffer>>,
}

impl CpuMemory {
    pub(super) fn new(backend: BackendId) -> Self {
        Self {
            backend,
            buffers: Vec::new(),
        }
    }

    pub(super) fn allocate(&mut self, layout: BufferLayout) -> Result<BufferId, GpuError> {
        let slot = u32::try_from(self.buffers.len()).map_err(|_| GpuError::InvalidLayout {
            reason: "buffer slot space is exhausted",
        })?;
        self.buffers.push(Some(CpuBuffer::new(layout)));
        Ok(BufferId::new(self.backend, slot))
    }

    pub(super) fn free(&mut self, buffer: BufferId) -> Result<(), GpuError> {
        self.check_owner(buffer)?;
        self.buffers[Self::index(buffer.slot())?] = None;
        Ok(())
    }

    pub(super) fn resize(
        &mut self,
        buffer: BufferId,
        layout: BufferLayout,
    ) -> Result<(), GpuError> {
        let storage = self.buffer_mut(buffer)?;
        if layout.count() > storage.capacity() {
            return Err(GpuError::CapacityExceeded {
                requested: layout.count(),
                capacity: storage.capacity(),
            });
        }
        storage.set_layout(layout);
        Ok(())
    }

    pub(super) fn layout(&self, buffer: BufferId) -> Result<BufferLayout, GpuError> {
        Ok(self.buffer(buffer)?.layout().clone())
    }

    pub(super) fn buffer(&self, buffer: BufferId) -> Result<&CpuBuffer, GpuError> {
        self.check_owner(buffer)?;
        self.buffers
            .get(Self::index(buffer.slot())?)
            .and_then(Option::as_ref)
            .ok_or(GpuError::UnknownBuffer {
                slot: buffer.slot(),
            })
    }

    pub(super) fn buffer_mut(&mut self, buffer: BufferId) -> Result<&mut CpuBuffer, GpuError> {
        self.check_owner(buffer)?;
        self.buffers
            .get_mut(Self::index(buffer.slot())?)
            .and_then(Option::as_mut)
            .ok_or(GpuError::UnknownBuffer {
                slot: buffer.slot(),
            })
    }

    pub(super) fn upload(&mut self, buffer: BufferId, values: &[f32]) -> Result<(), GpuError> {
        let storage = self.buffer_mut(buffer)?;
        let count = storage.count();
        if values.len() != count {
            return Err(GpuError::HostTransferLength {
                operation: "upload",
                expected: count,
                found: values.len(),
            });
        }
        storage.write(values);
        Ok(())
    }

    pub(super) fn download(&self, buffer: BufferId, out: &mut [f32]) -> Result<(), GpuError> {
        let storage = self.buffer(buffer)?;
        let count = storage.count();
        if out.len() != count {
            return Err(GpuError::HostTransferLength {
                operation: "download",
                expected: count,
                found: out.len(),
            });
        }
        out.copy_from_slice(storage.as_slice());
        Ok(())
    }

    pub(super) fn take(&mut self, slots: &[u32]) -> Result<Vec<(u32, CpuBuffer)>, GpuError> {
        let mut staged = Vec::with_capacity(slots.len());
        for slot in slots {
            match self.buffers[Self::index(*slot)?].take() {
                Some(storage) => staged.push((*slot, storage)),
                None => {
                    self.restore(staged);
                    return Err(GpuError::UnknownBuffer { slot: *slot });
                }
            }
        }
        Ok(staged)
    }

    pub(super) fn restore(&mut self, staged: Vec<(u32, CpuBuffer)>) {
        for (slot, storage) in staged {
            self.buffers[Self::index(slot).unwrap_or(usize::MAX)] = Some(storage);
        }
    }

    fn check_owner(&self, buffer: BufferId) -> Result<(), GpuError> {
        if buffer.backend_id() != self.backend {
            return Err(GpuError::ForeignResource { resource: "buffer" });
        }
        Ok(())
    }

    fn index(slot: u32) -> Result<usize, GpuError> {
        usize::try_from(slot).map_err(|_| GpuError::UnknownBuffer { slot })
    }
}
