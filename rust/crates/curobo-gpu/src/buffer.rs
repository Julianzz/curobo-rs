// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffer layouts and the backend-owned buffer handle.

use std::fmt::{Display, Formatter};

use crate::backend::BackendId;
use crate::error::GpuError;

/// Element type of a device buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE-754 binary32, the only storage type the port ships.
    F32,
}

impl Display for DType {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("f32")
    }
}

/// Shape, element type, and element count of a device buffer.
///
/// A layout is valid only when every dimension is positive and the element
/// count fits `usize`; allocation and resize reject the rest with
/// [`GpuError::InvalidLayout`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferLayout {
    dtype: DType,
    shape: Vec<usize>,
    count: usize,
}

impl BufferLayout {
    /// Builds an `f32` layout from an explicit shape.
    pub fn f32(shape: &[usize]) -> Result<Self, GpuError> {
        if shape.is_empty() {
            return Err(GpuError::InvalidLayout {
                reason: "a buffer needs at least one dimension",
            });
        }
        let mut count = 1usize;
        for dimension in shape {
            if *dimension == 0 {
                return Err(GpuError::InvalidLayout {
                    reason: "buffer dimensions must be positive",
                });
            }
            count = count
                .checked_mul(*dimension)
                .ok_or(GpuError::InvalidLayout {
                    reason: "buffer element count overflows usize",
                })?;
        }
        Ok(Self {
            dtype: DType::F32,
            shape: shape.to_vec(),
            count,
        })
    }

    /// Builds a flat `f32` layout of `count` elements.
    pub fn flat_f32(count: usize) -> Result<Self, GpuError> {
        Self::f32(&[count])
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Dimensions in row-major order.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Element count, the product of the dimensions.
    pub fn count(&self) -> usize {
        self.count
    }
}

impl Display for BufferLayout {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}[", self.dtype)?;
        for (position, dimension) in self.shape.iter().enumerate() {
            if position > 0 {
                formatter.write_str("x")?;
            }
            write!(formatter, "{dimension}")?;
        }
        formatter.write_str("]")
    }
}

/// Handle to storage owned by one backend instance.
///
/// The handle carries only identity. The storage lives inside the backend, is
/// reserved to a fixed capacity at allocation, and is released by
/// [`crate::Backend::free`]. Presenting the handle to another backend is a
/// typed [`GpuError::ForeignResource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId {
    backend: BackendId,
    slot: u32,
}

impl BufferId {
    pub(crate) fn new(backend: BackendId, slot: u32) -> Self {
        Self { backend, slot }
    }

    /// Backend that owns the storage.
    pub fn backend_id(self) -> BackendId {
        self.backend
    }

    pub(crate) fn slot(self) -> u32 {
        self.slot
    }
}

impl Display for BufferId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "buffer#{}", self.slot)
    }
}
