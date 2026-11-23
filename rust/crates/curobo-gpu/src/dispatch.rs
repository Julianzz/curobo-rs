// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-shape dispatch graph.

use crate::backend::{Backend, BackendId, StreamId};
use crate::buffer::{BufferId, BufferLayout};
use crate::capability::{Capability, CapabilityError, CapabilitySet};
use crate::error::GpuError;
use crate::kernel::{KernelHandle, KernelKey};

/// One kernel launch of a graph.
#[derive(Clone, Debug)]
pub struct DispatchOp {
    kernel: KernelHandle,
    buffers: Vec<BufferId>,
}

impl DispatchOp {
    /// Binds `kernel` to the buffers of one launch.
    pub fn new(kernel: KernelHandle, buffers: Vec<BufferId>) -> Self {
        Self { kernel, buffers }
    }

    /// Kernel launched by this op.
    pub fn kernel(&self) -> KernelHandle {
        self.kernel
    }

    /// Buffers bound in argument order.
    pub fn buffers(&self) -> &[BufferId] {
        &self.buffers
    }
}

#[derive(Clone, Debug)]
struct CapturedOp {
    kernel: KernelHandle,
    buffers: Vec<BufferId>,
    layouts: Vec<BufferLayout>,
}

/// A fixed-shape kernel sequence bound to one backend and stream.
///
/// Capture validates the sequence and pins every bound buffer's layout, but
/// launches nothing and reads nothing back. Replay re-validates that the
/// kernels and buffers are still live with the captured shapes, then enqueues
/// the launches in capture order without a host synchronization between them.
/// A shape change after capture is [`GpuError::CaptureShapeChanged`]; the
/// sequence has to be captured again.
#[derive(Clone, Debug)]
pub struct DispatchGraph {
    backend: BackendId,
    stream: StreamId,
    ops: Vec<CapturedOp>,
}

impl DispatchGraph {
    /// Records `ops` for replay on `stream`.
    pub fn capture(
        backend: &mut dyn Backend,
        stream: StreamId,
        ops: &[DispatchOp],
    ) -> Result<Self, GpuError> {
        if let Some(capability) = backend
            .capabilities()
            .missing(CapabilitySet::of(&[Capability::DispatchGraph]))
        {
            return Err(CapabilityError::Missing {
                backend: backend.kind(),
                capability,
            }
            .into());
        }
        backend.ensure_stream(stream)?;
        let mut captured = Vec::with_capacity(ops.len());
        for op in ops {
            let key = backend.kernel_key(op.kernel)?;
            let declared = backend.kernel_bindings(op.kernel)?;
            if declared != op.buffers.len() {
                return Err(GpuError::ArityMismatch {
                    key,
                    declared,
                    given: op.buffers.len(),
                });
            }
            let mut layouts = Vec::with_capacity(op.buffers.len());
            for buffer in &op.buffers {
                layouts.push(backend.buffer_layout(*buffer)?);
            }
            captured.push(CapturedOp {
                kernel: op.kernel,
                buffers: op.buffers.clone(),
                layouts,
            });
        }
        Ok(Self {
            backend: backend.id(),
            stream,
            ops: captured,
        })
    }

    /// Re-validates and enqueues the captured sequence.
    pub fn replay(&self, backend: &mut dyn Backend) -> Result<(), GpuError> {
        if backend.id() != self.backend {
            return Err(GpuError::ForeignGraph {
                owner: self.backend,
            });
        }
        backend.ensure_stream(self.stream)?;
        for op in &self.ops {
            backend.kernel_key(op.kernel)?;
            for (buffer, captured) in op.buffers.iter().zip(&op.layouts) {
                let current = backend.buffer_layout(*buffer)?;
                if current != *captured {
                    return Err(GpuError::CaptureShapeChanged {
                        buffer: *buffer,
                        captured: captured.shape().to_vec(),
                        current: current.shape().to_vec(),
                    });
                }
            }
            backend.launch(self.stream, op.kernel, &op.buffers)?;
        }
        Ok(())
    }

    /// Stream the sequence is bound to.
    pub fn stream(&self) -> StreamId {
        self.stream
    }

    /// Number of captured launches.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Reports whether the graph captures no launches.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Captured kernel keys in launch order.
    pub fn kernel_keys(&self) -> impl Iterator<Item = KernelKey> + '_ {
        self.ops.iter().map(|op| op.kernel.key())
    }
}
