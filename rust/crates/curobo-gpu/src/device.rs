// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapter limits that kernel declarations are validated against.

use crate::backend::BackendKind;
use crate::capability::CapabilityError;
use crate::kernel::WorkShape;

/// Adapter limits that kernel declarations are validated against.
///
/// The portable numbers are the measured CubeCL 0.11.4 adapter limits recorded
/// in `rust/spikes/cubecl-feasibility/REPORT.md` (T2); kernels size tiles and
/// workgroups from these values instead of hardcoding them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceProperties {
    /// Backend family these limits describe.
    pub kind: BackendKind,
    /// Maximum threads per workgroup (`max_units_per_cube`).
    pub max_units_per_cube: u32,
    /// Maximum workgroup dimension (`max_cube_dim`).
    pub max_cube_dim: [u32; 3],
    /// Maximum grid dimension (`max_cube_count`).
    pub max_cube_count: [u32; 3],
    /// Maximum bindings per kernel.
    pub max_bindings: u32,
    /// Maximum shared memory per workgroup, in bytes.
    pub max_shared_memory_bytes: u32,
    /// Subgroup (plane) size; `(1, 1)` means the adapter has none.
    pub plane_size: (u32, u32),
    /// Maximum vector width.
    pub max_vector_size: u32,
}

impl DeviceProperties {
    /// Limits of the native CPU reference, which executes serially and is
    /// therefore unbounded on every device limit.
    pub const NATIVE_CPU: Self = Self {
        kind: BackendKind::NativeCpu,
        max_units_per_cube: u32::MAX,
        max_cube_dim: [u32::MAX; 3],
        max_cube_count: [u32::MAX; 3],
        max_bindings: u32::MAX,
        max_shared_memory_bytes: u32::MAX,
        plane_size: (1, 1),
        max_vector_size: u32::MAX,
    };

    /// Limits of the adapters measured in the T2 spike.
    ///
    /// `None` for [`BackendKind::CubeClCuda`]: the spike recorded CUDA as
    /// blocked without a CUDA host, so its limits must be queried from the
    /// adapter at runtime rather than declared.
    pub fn declared(kind: BackendKind) -> Option<Self> {
        let properties = match kind {
            BackendKind::NativeCpu => Self::NATIVE_CPU,
            BackendKind::CubeClCpu => Self {
                kind,
                max_units_per_cube: 10,
                max_cube_dim: [10, 10, 10],
                max_cube_count: [u32::MAX; 3],
                max_bindings: u32::MAX,
                max_shared_memory_bytes: 65_536,
                plane_size: (1, 1),
                max_vector_size: u32::MAX,
            },
            BackendKind::CubeClWgpu => Self {
                kind,
                max_units_per_cube: 1024,
                max_cube_dim: [1024, 1024, 1024],
                max_cube_count: [65_535, 65_535, 65_535],
                max_bindings: 28,
                max_shared_memory_bytes: 32_768,
                plane_size: (32, 32),
                max_vector_size: 4,
            },
            BackendKind::CubeClMetal => Self {
                kind,
                max_units_per_cube: 1024,
                max_cube_dim: [1024, 1024, 1024],
                max_cube_count: [u32::MAX; 3],
                max_bindings: 30,
                max_shared_memory_bytes: 32_768,
                plane_size: (32, 32),
                max_vector_size: 4,
            },
            BackendKind::CubeClCuda => return None,
        };
        Some(properties)
    }

    /// Validates a kernel's declaration against these limits.
    pub fn check(
        &self,
        bindings: usize,
        work: WorkShape,
        shared_bytes: usize,
    ) -> Result<(), CapabilityError> {
        if u64::try_from(bindings).unwrap_or(u64::MAX) > u64::from(self.max_bindings) {
            return Err(CapabilityError::BindingLimit {
                backend: self.kind,
                requested: bindings,
                limit: usize::try_from(self.max_bindings).unwrap_or(usize::MAX),
            });
        }
        let workgroup = work.workgroup();
        if workgroup
            .iter()
            .zip(self.max_cube_dim)
            .any(|(requested, limit)| *requested > limit)
        {
            return Err(CapabilityError::WorkgroupLimit {
                backend: self.kind,
                requested: workgroup,
                limit: self.max_cube_dim,
            });
        }
        if work.units() > u64::from(self.max_units_per_cube) {
            return Err(CapabilityError::UnitsLimit {
                backend: self.kind,
                requested: work.units(),
                limit: u64::from(self.max_units_per_cube),
            });
        }
        let grid = work.grid();
        if grid
            .iter()
            .zip(self.max_cube_count)
            .any(|(requested, limit)| *requested > limit)
        {
            return Err(CapabilityError::GridLimit {
                backend: self.kind,
                requested: grid,
                limit: self.max_cube_count,
            });
        }
        if u64::try_from(shared_bytes).unwrap_or(u64::MAX) > u64::from(self.max_shared_memory_bytes)
        {
            return Err(CapabilityError::SharedMemoryLimit {
                backend: self.kind,
                requested: shared_bytes,
                limit: usize::try_from(self.max_shared_memory_bytes).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }
}
