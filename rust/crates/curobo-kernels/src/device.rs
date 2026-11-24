// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device client selection and the opaque client a caller runs fixtures with.

use cubecl::server::Handle;
use curobo_gpu::{BackendKind, GpuError};

use crate::cpu::Outputs;
use crate::fixtures::Fixture;
use crate::gpu::{self, KernelError, run_on_client};

/// A portable device that runs the core kernels.
///
/// The CubeCL client it wraps is private to this crate: a consumer builds one
/// with [`client_for`], runs fixtures through [`KernelClient::run`], and never
/// names a CubeCL type. The handle owns every device resource it hands out, so
/// it is reused across launches instead of being rebuilt per request.
pub struct KernelClient {
    client: cubecl::client::Client,
}

impl KernelClient {
    /// Runs one fixture on this client and returns its write bindings.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Readback`] when the runtime cannot copy an output
    /// back to the host.
    pub fn run(&self, fixture: &Fixture) -> Result<Outputs, KernelError> {
        run_on_client(&self.client, fixture)
    }

    /// Allocates and uploads a fixed fixture once for repeated launches.
    pub fn prepare(&self, fixture: &Fixture) -> PreparedFixture {
        PreparedFixture {
            fixture: fixture.clone(),
            handles: gpu::prepare(&self.client, fixture),
        }
    }

    /// Launches a prepared fixture without reallocating or re-uploading buffers.
    pub fn launch(&self, prepared: &PreparedFixture) {
        gpu::launch(&self.client, &prepared.fixture, &prepared.handles);
    }

    /// Reads the write bindings of a prepared fixture.
    pub fn read(&self, prepared: &PreparedFixture) -> Result<Outputs, KernelError> {
        gpu::read_outputs(&self.client, &prepared.fixture, &prepared.handles)
    }

    /// Launches a prepared fixture and reads its outputs.
    pub fn run_prepared(&self, prepared: &PreparedFixture) -> Result<Outputs, KernelError> {
        self.launch(prepared);
        self.read(prepared)
    }
}

/// Device buffers uploaded once for one fixed-shape fixture.
pub struct PreparedFixture {
    fixture: Fixture,
    handles: Vec<Handle>,
}

impl std::fmt::Debug for PreparedFixture {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedFixture")
            .field("fixture", &self.fixture)
            .field("bindings", &self.handles.len())
            .finish()
    }
}

impl std::fmt::Debug for KernelClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("KernelClient")
    }
}

/// A [`KernelClient`] for the requested portable backend.
///
/// A backend whose runtime feature is not compiled into this build is a typed
/// [`GpuError::BackendUnavailable`], never a fallback to a different adapter.
///
/// # Errors
///
/// Returns [`GpuError::BackendUnavailable`] when this build compiled no runtime
/// for `kind`.
#[cfg(feature = "wgpu")]
pub fn client_for(kind: BackendKind) -> Result<KernelClient, GpuError> {
    use cubecl_runtime::runtime::Runtime;
    match kind {
        BackendKind::CubeClWgpu => Ok(KernelClient {
            client: <cubecl_wgpu::WgpuRuntime>::client(&Default::default()),
        }),
        other => unavailable(other),
    }
}

/// A [`KernelClient`] for the requested portable backend.
///
/// # Errors
///
/// Returns [`GpuError::BackendUnavailable`] when this build compiled no runtime
/// for `kind`.
#[cfg(not(feature = "wgpu"))]
pub fn client_for(kind: BackendKind) -> Result<KernelClient, GpuError> {
    unavailable(kind)
}

fn unavailable(kind: BackendKind) -> Result<KernelClient, GpuError> {
    Err(GpuError::BackendUnavailable { kind })
}
