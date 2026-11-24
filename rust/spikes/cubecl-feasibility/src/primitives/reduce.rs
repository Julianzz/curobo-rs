// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cubecl::prelude::*;
use cubecl_runtime::client::Client;

use crate::probe::{Probe, failed};
use crate::primitives::{empty_f32, pow2_at_most, read_f32, upload_f32, units};

// Shared-memory tree reductions are written as `for` loops over a comptime round
// count, not as `while` loops: cubecl-cpu 0.11.4 lowers a `while` loop that
// touches `Shared` memory into an LLVM module that fails verification
// ("Expected operand type llvm.ptr, but found builtin.integer"). The `for` form
// unrolls at comptime into straight-line shared accesses and compiles on all
// backends this spike runs.

#[cube(launch)]
fn block_sum(
    input: &[f32],
    out: &mut [f32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
) {
    let mut tile = Shared::<[f32]>::new_slice(block);
    let tid = UNIT_POS as usize;
    let cube = CUBE_POS as usize;
    tile[tid] = input[cube * block + tid];
    sync_cube();
    for r in 0..rounds {
        let stride = block >> (r + 1);
        if tid < stride {
            tile[tid] = tile[tid] + tile[tid + stride];
        }
        sync_cube();
    }
    if tid == 0 {
        out[cube] = tile[0];
    }
}

#[cube(launch)]
fn tile_partial(
    input: &[f32],
    out: &mut [f32],
    #[comptime] tdx: usize,
    #[comptime] tdy: usize,
    #[comptime] rounds: usize,
) {
    let mut tile = Shared::<[f32]>::new_slice(tdx * tdy);
    let x = UNIT_POS_X as usize;
    let y = UNIT_POS_Y as usize;
    let cube = CUBE_POS as usize;
    let lane = y * tdx + x;
    tile[lane] = input[cube * tdx * tdy + lane];
    sync_cube();

    for r in 0..rounds {
        let stride = tdx >> (r + 1);
        if x < stride {
            tile[y * tdx + x] = tile[y * tdx + x] + tile[y * tdx + x + stride];
        }
        sync_cube();
    }

    if x == 0 && y == 0 {
        let mut acc = tile[0];
        for row in 1..tdy {
            acc = acc + tile[row * tdx];
        }
        out[cube] = acc;
    }
}

#[cube(launch)]
fn serial_sum(partials: &[f32], out: &mut [f32]) {
    if UNIT_POS == 0 {
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i < partials.len() {
            acc = acc + partials[i];
            i += 1usize;
        }
        out[0] = acc;
    }
}

pub fn run_shared(client: &Client) -> Probe {
    let block = pow2_at_most(units(client).min(256));
    let rounds = block.trailing_zeros() as usize;
    let cubes = 32usize;
    let n = block * cubes;
    let values: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 - 0.5).collect();
    let input = upload_f32(client, &values);
    let out = empty_f32(client, cubes);

    block_sum::launch(
        client,
        CubeCount::new_1d(cubes as u32),
        CubeDim::new_1d(block as u32),
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(out.clone(), cubes) },
        block,
        rounds,
    );
    let got = read_f32(client, &out)?;
    let mut worst = 0.0f32;
    for (cube, got) in got.iter().enumerate() {
        let expected: f32 = values[cube * block..(cube + 1) * block].iter().sum();
        let err = (got - expected).abs() / expected.abs().max(1.0);
        worst = worst.max(err);
    }
    if worst > 1e-5 {
        return Err(failed(format!(
            "block sums differ from host sums, worst relative error {worst}"
        )));
    }
    Ok(format!(
        "{cubes} cubes x {block} units, {rounds}-round tree reduce in shared memory, worst rel err {worst:.3e}"
    ))
}

pub fn run_tile(client: &Client) -> Probe {
    let unit_limit = units(client);
    let tdx = pow2_at_most(unit_limit.min(32));
    let tdy = pow2_at_most((unit_limit / tdx).min(4)).max(1);
    let rounds = tdx.trailing_zeros() as usize;
    let tiles = 32usize;
    let n = tdx * tdy * tiles;
    let values: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) - 48.0).collect();
    let input = upload_f32(client, &values);
    let partials = empty_f32(client, tiles);
    let total = empty_f32(client, 1);

    tile_partial::launch(
        client,
        CubeCount::new_1d(tiles as u32),
        CubeDim::new_2d(tdx as u32, tdy as u32),
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(partials.clone(), tiles) },
        tdx,
        tdy,
        rounds,
    );
    serial_sum::launch(
        client,
        CubeCount::new_1d(1),
        CubeDim::new_1d(1),
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(partials.clone(), tiles) },
        unsafe { BufferArg::from_raw_parts(total.clone(), 1) },
    );

    let got = read_f32(client, &partials)?;
    let host_total: f32 = values.iter().sum();
    let mut worst = 0.0f32;
    for (tile, got) in got.iter().enumerate() {
        let expected: f32 = values[tile * tdx * tdy..(tile + 1) * tdx * tdy].iter().sum();
        worst = worst.max((got - expected).abs() / expected.abs().max(1.0));
    }
    let got_total = read_f32(client, &total)?[0];
    let total_err = (got_total - host_total).abs() / host_total.abs();
    if worst > 1e-5 || total_err > 1e-5 {
        return Err(failed(format!(
            "tile reduction mismatch: worst tile rel err {worst}, total rel err {total_err} ({got_total} vs {host_total})"
        )));
    }
    Ok(format!(
        "{tiles} tiles of {tdy}x{tdx} (tdx={tdx}, tdy={tdy}), tile rel err {worst:.3e}, total {got_total}"
    ))
}
