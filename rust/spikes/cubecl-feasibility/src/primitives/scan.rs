// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cubecl::prelude::*;
use cubecl_runtime::client::Client;

use crate::probe::{Probe, failed};
use crate::primitives::{empty_f32, empty_u32, pow2_at_most, read_f32, read_u32, units, upload_f32};

// Two-pass stream compaction: per-block predicate counts, then an inclusive
// Hillis-Steele scan of the keep flags combined with a serial exclusive prefix
// over the block counts. Both passes are written as comptime `for` loops; see
// reduce.rs for why a `while` loop over `Shared` memory is not portable to the
// cubecl-cpu 0.11.4 backend.

#[cube(launch)]
fn count_block(
    input: &[f32],
    counts: &mut [u32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
) {
    let mut tile = Shared::<[u32]>::new_slice(block);
    let tid = UNIT_POS as usize;
    let cube = CUBE_POS as usize;
    tile[tid] = if input[cube * block + tid] > 0.0 { 1u32 } else { 0u32 };
    sync_cube();
    for r in 0..rounds {
        let stride = block >> (r + 1);
        if tid < stride {
            tile[tid] = tile[tid] + tile[tid + stride];
        }
        sync_cube();
    }
    if tid == 0 {
        counts[cube] = tile[0];
    }
}

#[cube(launch)]
fn propagate_index(
    input: &[f32],
    counts: &[u32],
    out: &mut [f32],
    total: &mut [u32],
    #[comptime] block: usize,
    #[comptime] n_blocks: usize,
    #[comptime] scan_rounds: usize,
) {
    let mut flags = Shared::<[u32]>::new_slice(block);
    let mut block_prefix = Shared::<[u32]>::new_slice(n_blocks);
    let tid = UNIT_POS as usize;
    let cube = CUBE_POS as usize;
    let idx = cube * block + tid;
    let keep = if input[idx] > 0.0 { 1u32 } else { 0u32 };
    flags[tid] = keep;
    sync_cube();

    // Inclusive Hillis-Steele scan of the block's keep flags.
    for r in 0..scan_rounds {
        let stride = 1usize << r;
        let mut previous = 0u32;
        if tid >= stride {
            previous = flags[tid - stride];
        }
        sync_cube();
        flags[tid] = flags[tid] + previous;
        sync_cube();
    }

    if tid == 0 {
        let mut acc = 0u32;
        for b in 0..n_blocks {
            block_prefix[b] = acc;
            acc = acc + counts[b];
        }
        total[0] = acc;
    }
    sync_cube();

    let local_exclusive = flags[tid] - keep;
    if keep == 1u32 {
        out[(block_prefix[cube] + local_exclusive) as usize] = input[idx];
    }
}

pub fn run(client: &Client) -> Probe {
    let block = pow2_at_most(units(client).min(64));
    let rounds = block.trailing_zeros() as usize;
    let scan_rounds = rounds;
    let n_blocks = 64usize;
    let n = block * n_blocks;
    let values: Vec<f32> = (0..n)
        .map(|i| {
            let x = ((i as i64 * 2654435761) % 2001) as f32 / 1000.0 - 1.0;
            if i % 3 == 0 { -x } else { x }
        })
        .collect();
    let expected: Vec<f32> = values.iter().copied().filter(|v| *v > 0.0).collect();

    let input = upload_f32(client, &values);
    let counts = empty_u32(client, n_blocks);
    let out = empty_f32(client, n);
    let total = empty_u32(client, 1);

    count_block::launch(
        client,
        CubeCount::new_1d(n_blocks as u32),
        CubeDim::new_1d(block as u32),
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(counts.clone(), n_blocks) },
        block,
        rounds,
    );
    propagate_index::launch(
        client,
        CubeCount::new_1d(n_blocks as u32),
        CubeDim::new_1d(block as u32),
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(counts.clone(), n_blocks) },
        // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
        // client with exactly the element count passed here, and the launch indexes the binding
        // only within that declared length; cloning the handle keeps the allocation alive.
        unsafe { BufferArg::from_raw_parts(out.clone(), n) },
        unsafe { BufferArg::from_raw_parts(total.clone(), 1) },
        block,
        n_blocks,
        scan_rounds,
    );

    let got_counts = read_u32(client, &counts)?;
    let mut worst_count = 0usize;
    for (b, got) in got_counts.iter().enumerate() {
        let expected_count = values[b * block..(b + 1) * block]
            .iter()
            .filter(|v| **v > 0.0)
            .count();
        worst_count = worst_count.max((*got as usize).abs_diff(expected_count));
    }
    if worst_count != 0 {
        return Err(failed(format!(
            "pass-1 block counts differ from host, worst delta {worst_count}"
        )));
    }

    let got_total = read_u32(client, &total)?[0] as usize;
    if got_total != expected.len() {
        return Err(failed(format!(
            "compacted total {got_total}, expected {}",
            expected.len()
        )));
    }
    let compacted = read_f32(client, &out)?;
    for (i, expected) in expected.iter().enumerate() {
        if compacted[i] != *expected {
            return Err(failed(format!(
                "compacted element {i} is {}, expected {expected}",
                compacted[i]
            )));
        }
    }

    Ok(format!(
        "{n_blocks} blocks x {block} elements: pass1 = {n_blocks} block counts, pass2 = {rounds}-round exclusive prefix + propagate, {} of {n} compacted in order",
        expected.len()
    ))
}
