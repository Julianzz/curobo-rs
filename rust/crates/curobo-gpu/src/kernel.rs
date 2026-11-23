// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel declarations, handles, dispatch shapes, and the reference kernel interface.

use std::fmt::{Display, Formatter};

use crate::backend::BackendId;
use crate::capability::CapabilitySet;
use crate::error::GpuError;

/// How a kernel accesses one binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read-only.
    Read,
    /// Write-only.
    Write,
    /// Read and write.
    ReadWrite,
}

impl Access {
    /// Reports whether a kernel may read through this binding.
    pub fn readable(self) -> bool {
        matches!(self, Access::Read | Access::ReadWrite)
    }

    /// Reports whether a kernel may write through this binding.
    pub fn writable(self) -> bool {
        matches!(self, Access::Write | Access::ReadWrite)
    }
}

/// One declared argument of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingSpec {
    name: &'static str,
    access: Access,
    count: usize,
}

impl BindingSpec {
    /// Declares a read-only binding of `count` `f32` elements.
    pub fn read(name: &'static str, count: usize) -> Self {
        Self {
            name,
            access: Access::Read,
            count,
        }
    }

    /// Declares a write-only binding of `count` `f32` elements.
    pub fn write(name: &'static str, count: usize) -> Self {
        Self {
            name,
            access: Access::Write,
            count,
        }
    }

    /// Declares a read-write binding of `count` `f32` elements.
    pub fn read_write(name: &'static str, count: usize) -> Self {
        Self {
            name,
            access: Access::ReadWrite,
            count,
        }
    }

    /// Argument name used in diagnostics.
    pub fn name(self) -> &'static str {
        self.name
    }

    /// Declared access mode.
    pub fn access(self) -> Access {
        self.access
    }

    /// Element count the kernel was compiled for.
    pub fn count(self) -> usize {
        self.count
    }
}

/// Stable kernel name used for registration, lookup, and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KernelKey(&'static str);

impl KernelKey {
    /// Names a kernel.
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }
}

impl Display for KernelKey {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

/// Grid and workgroup dimensions of one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkShape {
    grid: [u32; 3],
    workgroup: [u32; 3],
}

impl WorkShape {
    /// Builds a shape from explicit grid and workgroup dimensions.
    pub const fn new(grid: [u32; 3], workgroup: [u32; 3]) -> Self {
        Self { grid, workgroup }
    }

    /// One thread per element, grouped 64 per workgroup.
    pub fn linear(count: usize) -> Self {
        let count = count.max(1);
        let workgroup = 64u64;
        let grid = u64::try_from(count).unwrap_or(u64::MAX).div_ceil(workgroup);
        Self {
            grid: [u32::try_from(grid).unwrap_or(u32::MAX), 1, 1],
            workgroup: [64, 1, 1],
        }
    }

    /// Grid dimensions.
    pub const fn grid(&self) -> [u32; 3] {
        self.grid
    }

    /// Workgroup dimensions.
    pub const fn workgroup(&self) -> [u32; 3] {
        self.workgroup
    }

    /// Threads per workgroup.
    pub fn units(&self) -> u64 {
        self.workgroup
            .iter()
            .map(|dimension| u64::from(*dimension))
            .product()
    }
}

/// Host reference implementation of a kernel.
///
/// The native CPU backend executes this function for a launch. Portable
/// adapters compile the same kernel from CubeCL source and never consult it.
pub type ReferenceKernel = fn(&mut KernelContext<'_>) -> Result<(), GpuError>;

/// Everything a backend needs to register and launch a kernel.
#[derive(Clone, Debug)]
pub struct KernelSpec {
    key: KernelKey,
    work: WorkShape,
    bindings: Vec<BindingSpec>,
    shared_bytes: usize,
    required: CapabilitySet,
    reference: Option<ReferenceKernel>,
}

impl KernelSpec {
    /// Declares a kernel compiled for `work`.
    pub fn new(key: KernelKey, work: WorkShape) -> Self {
        Self {
            key,
            work,
            bindings: Vec::new(),
            shared_bytes: 0,
            required: CapabilitySet::EMPTY,
            reference: None,
        }
    }

    /// Appends one binding.
    pub fn bind(mut self, binding: BindingSpec) -> Self {
        self.bindings.push(binding);
        self
    }

    /// Declares shared memory the kernel needs, in bytes.
    pub fn shared_bytes(mut self, bytes: usize) -> Self {
        self.shared_bytes = bytes;
        self
    }

    /// Adds a required capability.
    pub fn require(mut self, capability: crate::capability::Capability) -> Self {
        self.required.insert(capability);
        self
    }

    /// Attaches the host reference implementation.
    pub fn reference(mut self, kernel: ReferenceKernel) -> Self {
        self.reference = Some(kernel);
        self
    }

    /// Registered name.
    pub fn key(&self) -> KernelKey {
        self.key
    }

    /// Dispatch shape the kernel was compiled for.
    pub fn work(&self) -> WorkShape {
        self.work
    }

    /// Declared bindings in argument order.
    pub fn bindings(&self) -> &[BindingSpec] {
        &self.bindings
    }

    /// Shared memory the kernel needs, in bytes.
    pub fn shared_bytes_requested(&self) -> usize {
        self.shared_bytes
    }

    /// Capabilities the adapter must advertise.
    pub fn required_capabilities(&self) -> CapabilitySet {
        self.required
    }

    pub(crate) fn reference_kernel(&self) -> Option<ReferenceKernel> {
        self.reference
    }
}

/// Handle to a kernel registered on one backend instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelHandle {
    backend: BackendId,
    slot: u32,
    key: KernelKey,
}

impl KernelHandle {
    pub(crate) fn new(backend: BackendId, slot: u32, key: KernelKey) -> Self {
        Self { backend, slot, key }
    }

    /// Backend that owns the registration.
    pub fn backend_id(self) -> BackendId {
        self.backend
    }

    /// Registered kernel name.
    pub fn key(self) -> KernelKey {
        self.key
    }

    pub(crate) fn slot(self) -> u32 {
        self.slot
    }
}

impl Display for KernelHandle {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.key)
    }
}

/// Buffers and dispatch shape visible to one reference kernel execution.
pub struct KernelContext<'a> {
    key: KernelKey,
    work: WorkShape,
    access: &'a [Access],
    data: &'a mut [&'a mut [f32]],
}

impl<'a> KernelContext<'a> {
    pub(crate) fn new(
        key: KernelKey,
        work: WorkShape,
        access: &'a [Access],
        data: &'a mut [&'a mut [f32]],
    ) -> Self {
        Self {
            key,
            work,
            access,
            data,
        }
    }

    /// Dispatch shape of this launch.
    pub fn work(&self) -> WorkShape {
        self.work
    }

    /// Registered name of the executing kernel.
    pub fn key(&self) -> KernelKey {
        self.key
    }

    /// Reads binding `index`.
    pub fn read(&self, index: usize) -> Result<&[f32], GpuError> {
        let access = self.binding_access(index)?;
        if !access.readable() {
            return Err(GpuError::BindingAccess {
                key: self.key,
                index,
                access,
            });
        }
        Ok(&*self.data[index])
    }

    /// Writes binding `index`.
    pub fn read_mut(&mut self, index: usize) -> Result<&mut [f32], GpuError> {
        let access = self.binding_access(index)?;
        if !access.writable() {
            return Err(GpuError::BindingAccess {
                key: self.key,
                index,
                access,
            });
        }
        Ok(&mut *self.data[index])
    }

    fn binding_access(&self, index: usize) -> Result<Access, GpuError> {
        self.access
            .get(index)
            .copied()
            .ok_or(GpuError::UnknownBinding {
                key: self.key,
                index,
            })
    }
}
