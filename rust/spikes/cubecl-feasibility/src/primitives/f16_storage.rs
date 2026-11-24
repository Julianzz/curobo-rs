// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use half::f16;

use crate::probe::{Probe, caps, failed};
use crate::primitives::{empty_f32, read_f32, upload_f32, units, pow2_at_most};

#[cube(launch)]
fn store_half<F: Float>(input: &[f32], out: &mut [F]) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        out[i] = F::cast_from(input[i]);
    }
}

#[cube(launch)]
fn load_half<F: Float>(input: &[F], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        out[i] = f32::cast_from(input[i]);
    }
}

pub fn run(client: &Client, backend: &'static str) -> Probe {
    if !client.properties().features.supports_type(f16::elem_type_native()) {
        return Err(caps(backend, "f16_storage", "the device does not report f16 type support"));
    }

    let n = 2048usize;
    let dim = pow2_at_most(units(client).min(64));
    let cubes = n.div_ceil(dim) as u32;
    let values: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 - 0.5).collect();
    let input = upload_f32(client, &values);
    let stored = client.empty(n * size_of::<f16>());

    for _ in 0..4 {
        store_half::launch::<f16>(
            client,
            CubeCount::new_1d(cubes),
            CubeDim::new_1d(dim as u32),
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(stored.clone(), n) },
        );
    }

    let bytes = client.read_one(stored.clone()).map_err(|e| failed(format!("{e}")))?;
    let got_half = f16::from_bytes(&bytes);
    if got_half.len() != n {
        return Err(failed(format!("stored buffer reports {} f16 values, expected {n}", got_half.len())));
    }
    let mut mismatches = 0usize;
    for (value, got) in values.iter().zip(got_half) {
        if *got != f16::from_f32(*value) {
            mismatches += 1;
        }
    }
    if mismatches != 0 {
        return Err(failed(format!("{mismatches} of {n} stored f16 values differ from host rounding")));
    }

    let back = empty_f32(client, n);
    load_half::launch::<f16>(
        client,
        CubeCount::new_1d(cubes),
        CubeDim::new_1d(dim as u32),
        // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
        // client with exactly the element count passed here, and the launch indexes each
        // binding only within that declared length; cloning the handle keeps it alive.
        unsafe { BufferArg::from_raw_parts(stored, n) },
        // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
        // client with exactly the element count passed here, and the launch indexes each
        // binding only within that declared length; cloning the handle keeps it alive.
        unsafe { BufferArg::from_raw_parts(back.clone(), n) },
    );
    let widened = read_f32(client, &back)?;
    let mut worst = 0.0f32;
    for (value, got) in values.iter().zip(&widened) {
        worst = worst.max((f16::from_f32(*value).to_f32() - *got).abs());
    }
    if worst != 0.0 {
        return Err(failed(format!("f16 round trip through a second kernel differs, worst abs err {worst}")));
    }

    Ok(format!(
        "{n} f32 -> f16 stores exact vs host rounding, {} bytes stored ({} bytes/value), read back into f32 exactly",
        n * size_of::<f16>(),
        size_of::<f16>()
    ))
}
