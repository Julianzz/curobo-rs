// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cubecl::features::AtomicUsage;
use cubecl::prelude::*;
use cubecl_runtime::client::Client;

use crate::probe::{Probe, caps, failed};
use crate::primitives::{pow2_at_most, read_f32, units, upload_f32};

#[cube(launch)]
fn atomic_add_f32(values: &[f32], total: &[Atomic<f32>]) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        total[0].fetch_add(values[i]);
    }
}

pub fn run(client: &Client, backend: &'static str) -> Probe {
    let ty = Type::atomic(f32::elem_type_native().with_vector_size(1));
    if !client.properties().atomic_type_usage(ty).contains(AtomicUsage::Add) {
        return Err(caps(backend, "atomic_add_f32", "f32 atomic Add is not in the device's atomic usage set"));
    }

    let n = 4096usize;
    let dim = pow2_at_most(units(client).min(64));
    let cubes = n.div_ceil(dim).max(1);
    let values = vec![1.0f32; n];
    let input = upload_f32(client, &values);
    let out = upload_f32(client, &[0.0f32]);

    // Four launches, not one: an atomic accumulator must stay exact across launches too, and
    // repeating the same launch is what catches a backend that silently resets the target.
    let reps = 4usize;
    for _ in 0..reps {
        atomic_add_f32::launch(
            client,
            CubeCount::new_1d(cubes as u32),
            CubeDim::new_1d(dim as u32),
            // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
            // client with exactly the element count passed here, and the launch indexes the binding
            // only within that declared length; cloning the handle keeps the allocation alive.
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(out.clone(), 1) },
        );
    }
    let got = read_f32(client, &out)?;
    let expected = (n * reps) as f32;
    if got[0] != expected {
        return Err(failed(format!(
            "sum of {n} increments of 1.0 over {reps} launches is {}, expected {expected}",
            got[0]
        )));
    }
    Ok(format!(
        "{n} f32 fetch_add increments x {reps} launches -> {} (exact, no lost updates)",
        got[0]
    ))
}
