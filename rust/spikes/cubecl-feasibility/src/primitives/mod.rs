// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod atomic;
pub mod bvh;
pub mod f16_storage;
pub mod graph;
pub mod reduce;
pub mod scan;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::client::Client;

use crate::probe::{Failure, failed};

pub fn upload_f32(client: &Client, data: &[f32]) -> Handle {
    client.create_from_slice(f32::as_bytes(data))
}

pub fn upload_u32(client: &Client, data: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(data))
}

pub fn empty_f32(client: &Client, len: usize) -> Handle {
    client.empty(len * size_of::<f32>())
}

pub fn empty_u32(client: &Client, len: usize) -> Handle {
    client.empty(len * size_of::<u32>())
}

pub fn read_f32(client: &Client, handle: &Handle) -> Result<Vec<f32>, Failure> {
    let bytes = client
        .read_one(handle.clone())
        .map_err(|error| failed(format!("reading f32 buffer failed: {error}")))?;
    Ok(f32::from_bytes(&bytes).to_vec())
}

pub fn read_u32(client: &Client, handle: &Handle) -> Result<Vec<u32>, Failure> {
    let bytes = client
        .read_one(handle.clone())
        .map_err(|error| failed(format!("reading u32 buffer failed: {error}")))?;
    Ok(u32::from_bytes(&bytes).to_vec())
}

pub fn pow2_at_most(value: usize) -> usize {
    let mut out = 1usize;
    while out * 2 <= value.max(1) {
        out *= 2;
    }
    out
}

pub fn units(client: &Client) -> usize {
    client.properties().hardware.max_units_per_cube as usize
}
