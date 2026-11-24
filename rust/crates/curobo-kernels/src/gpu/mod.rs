// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The portable CubeCL sources of the core kernels and the client-side launcher.
//!
//! This module is private to the crate: no CubeCL type it uses appears in the
//! public API, which exposes the opaque [`crate::KernelClient`] instead. One
//! `#[cube(launch)]` function implements each [`CoreKernel`](crate::CoreKernel);
//! the source is runtime-generic, and the only route this crate wires is
//! `cubecl-wgpu` (T47 owns the Metal/Vulkan wiring, T46 the CUDA graph path).
//! The launcher allocates a device buffer per binding, launches the kernel once
//! with the fixture's fixed shape, and reads every write binding back.
//!
//! A kernel indexes its bindings through the extents in the leading `params`
//! binding, so that binding must describe the buffer counts declared with the
//! launch: the backend enforces the declared counts, and a `params` payload that
//! contradicts them is a caller error the conformance fixtures never produce.
//! A reference kernel rejects the same contradiction with a typed error, so a
//! silent divergence cannot pass the conformance suite.

mod collision;
mod cost;
mod dispatch;
mod dynamics;
mod kinematics;
pub(crate) mod launch;
mod mapper;
mod math;
mod optimizer;
mod solver;
mod trajectory;

use cubecl::client::Client;
use cubecl::server::Handle;
use curobo_gpu::KernelKey;

use crate::cpu::Outputs;
use crate::fixtures::Fixture;

/// A portable kernel launch or readback failure.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// A write binding could not be read back to the host.
    #[error("kernel {kernel} binding {binding} could not be read back: {reason}")]
    Readback {
        /// Kernel whose output was read.
        kernel: KernelKey,
        /// Declared binding name.
        binding: &'static str,
        /// Runtime failure text.
        reason: String,
    },
    /// The fixture is not one of the trajectory kernels.
    #[error("kernel {kernel} is not a trajectory kernel")]
    NotTrajectory {
        /// Kernel the fixture names.
        kernel: KernelKey,
    },
    /// The requested trajectory shape is not usable.
    #[error("trajectory shape is invalid: {reason}")]
    InvalidShape {
        /// Why the shape cannot describe a trajectory launch.
        reason: &'static str,
    },
    /// A trajectory extent changed after the plan captured its shape.
    #[error("trajectory {what} was captured as {expected} but is now {found}")]
    ShapeChanged {
        /// Extent that changed.
        what: &'static str,
        /// Extent the plan captured.
        expected: usize,
        /// Extent the fixture carries.
        found: usize,
    },
    /// A trajectory input binding holds a non-finite value.
    #[error("trajectory binding {binding} holds a non-finite value at index {index}")]
    NonFinite {
        /// Declared binding name.
        binding: &'static str,
        /// Index of the first non-finite value.
        index: usize,
    },
    /// A mapper hash table could not place every requested block.
    #[error(
        "mapper hash {reason} ran out after {allocated} blocks; {failures} keys were not placed"
    )]
    HashCapacity {
        /// Capacity that ran out: `"pool"` or `"probe chain"`.
        reason: &'static str,
        /// Blocks the table held when the launch finished.
        allocated: usize,
        /// Keys the launch could not place.
        failures: usize,
    },
    /// A mapper result binding is missing or shorter than the kernel contract.
    #[error("mapper output {what} is missing or short")]
    MapperShape {
        /// Output that could not be decoded.
        what: &'static str,
    },
}

/// Allocates and uploads every binding of one fixed-shape fixture.
pub(crate) fn prepare(client: &Client, fixture: &Fixture) -> Vec<Handle> {
    let handles: Vec<Handle> = fixture
        .buffers()
        .iter()
        .map(|binding| match binding.data() {
            Some(values) => launch::upload(client, values),
            None => launch::upload(client, &vec![0.0f32; binding.count()]),
        })
        .collect();
    handles
}

/// Launches one prepared fixture without reallocating or re-uploading buffers.
pub(crate) fn launch(client: &Client, fixture: &Fixture, handles: &[Handle]) {
    dispatch::launch(client, fixture, handles)
}

/// Reads every write binding of one prepared launch.
pub(crate) fn read_outputs(
    client: &Client,
    fixture: &Fixture,
    handles: &[Handle],
) -> Result<Outputs, KernelError> {
    let mut values = Vec::new();
    for slot in fixture.output_slots() {
        let binding = fixture.buffers()[slot].name();
        let values_for_slot =
            launch::read(client, &handles[slot]).map_err(|reason| KernelError::Readback {
                kernel: fixture.kernel().key(),
                binding,
                reason,
            })?;
        values.push(values_for_slot);
    }
    Ok(Outputs::from_values(values))
}

/// Runs a fixture through the original allocate/upload/launch/read path.
pub(crate) fn run_on_client(client: &Client, fixture: &Fixture) -> Result<Outputs, KernelError> {
    let handles = prepare(client, fixture);
    launch(client, fixture, &handles);
    read_outputs(client, fixture, &handles)
}
