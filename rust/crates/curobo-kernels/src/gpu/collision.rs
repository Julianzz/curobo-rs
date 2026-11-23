// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL collision kernel: the reduced self-collision pair metric.

// The kernels are written in the portable CubeCL subset: no iterators over
// bindings, no slice copy APIs, and the position casts belong to the language.
// These lints fire on that subset or on macro-expanded code, not on host code.
#![allow(
    clippy::assign_op_pattern,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::unnecessary_cast
)]

use cubecl::prelude::*;

use super::math::extent;

/// Sphere-pair metric `(r_i + r_j)^2 - |c_i - c_j|^2` reduced per state.
///
/// One workgroup per batch row; each lane owns every `block`-th pair and the
/// workgroup reduces the per-lane value in shared memory. The reduction is a
/// comptime round-count `for` loop, the portable shared-memory form this crate
/// uses because a `while` loop over `Shared` does not compile on cubecl-cpu
/// 0.11.4. Mode `0` keeps the largest positive metric, mode `1` sums them, and
/// the published distance is `0.5 * weight * metric`.
#[cube(launch)]
pub fn self_collision_metric(
    params: &[f32],
    scalars: &[f32],
    spheres: &[f32],
    pairs: &[f32],
    out: &mut [f32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
) {
    let batch = extent(params, 0usize);
    let sphere_count = extent(params, 3usize);
    let pair_count = extent(params, 4usize);
    let weight = scalars[0];
    let mode = scalars[1];
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }

    let mut value = 0.0f32;
    let mut pair = lane;
    while pair < pair_count {
        let first = u32::cast_from(pairs[pair * 2]) as usize;
        let second = u32::cast_from(pairs[pair * 2 + 1]) as usize;
        if first < sphere_count && second < sphere_count {
            let first_base = (row * sphere_count + first) * 4;
            let second_base = (row * sphere_count + second) * 4;
            let first_radius = spheres[first_base + 3];
            let second_radius = spheres[second_base + 3];
            if first_radius >= 0.0f32 && second_radius >= 0.0f32 {
                let radius = first_radius + second_radius;
                let dx = spheres[first_base] - spheres[second_base];
                let dy = spheres[first_base + 1] - spheres[second_base + 1];
                let dz = spheres[first_base + 2] - spheres[second_base + 2];
                let metric = radius * radius - (dx * dx + dy * dy + dz * dz);
                if metric > 0.0f32 {
                    if mode < 0.5f32 {
                        if metric > value {
                            value = metric;
                        }
                    } else {
                        value += metric;
                    }
                }
            }
        }
        pair += block;
    }

    let mut tile = Shared::<[f32]>::new_slice(block);
    tile[lane] = value;
    sync_cube();
    for round in 0..rounds {
        let stride = block >> (round + 1);
        if lane < stride {
            let other = tile[lane + stride];
            if mode < 0.5f32 {
                if other > tile[lane] {
                    tile[lane] = other;
                }
            } else {
                tile[lane] = tile[lane] + other;
            }
        }
        sync_cube();
    }
    if lane == 0 {
        out[row] = 0.5f32 * weight * tile[0];
    }
}
