// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one unsafe boundary of the crate.

use cubecl::client::Client;
use cubecl::prelude::{BufferArg, CubeElement};
use cubecl::server::Handle;

/// Wraps a handle and its element count as a launch argument.
///
/// SAFETY: `handle` was created by `client` for exactly `len` `f32` elements
/// (an upload of `len` values or an allocation of `len` values), and CubeCL
/// indexes a binding only inside its declared length. Every call site below
/// passes the fixture's declared binding count for the buffer it names.
pub(crate) fn buffer(handle: &Handle, len: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

/// Uploads host values into a fresh device buffer.
pub(crate) fn upload(client: &Client, values: &[f32]) -> Handle {
    client.create_from_slice(f32::as_bytes(values))
}

/// Reads a device buffer back to the host.
///
/// # Errors
///
/// Returns the runtime's readback failure as text.
pub(crate) fn read(client: &Client, handle: &Handle) -> Result<Vec<f32>, String> {
    client
        .read_one(handle.clone())
        .map(|bytes| f32::from_bytes(&bytes).to_vec())
        .map_err(|error| error.to_string())
}
