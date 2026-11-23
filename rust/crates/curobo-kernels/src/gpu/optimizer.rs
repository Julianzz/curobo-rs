// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL optimizer kernels: the batched dot reduction and the L-BFGS two-loop
//! direction.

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
use crate::catalog::LBFGS_ALPHA_CAPACITY;

/// Dot product per batch row, one workgroup per row.
///
/// Each lane owns every `block`-th column and the workgroup reduces the partial
/// sums in shared memory with a comptime round-count loop.
#[cube(launch)]
pub fn dot_reduce(
    params: &[f32],
    left: &[f32],
    right: &[f32],
    out: &mut [f32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let mut partial = 0.0f32;
    let mut column = lane;
    while column < dof {
        partial += left[row * dof + column] * right[row * dof + column];
        column += block;
    }
    let mut tile = Shared::<[f32]>::new_slice(block);
    tile[lane] = partial;
    sync_cube();
    for round in 0..rounds {
        let stride = block >> (round + 1);
        if lane < stride {
            tile[lane] = tile[lane] + tile[lane + stride];
        }
        sync_cube();
    }
    if lane == 0 {
        out[row] = tile[0];
    }
}

/// L-BFGS two-loop inverse-Hessian direction `-H g`, one thread per problem.
///
/// The history is oldest first. The first loop walks it newest to oldest
/// accumulating `alpha`, the scale is the newest pair's `s.y / y.y` (falling back
/// to `epsilon`), and the second loop re-applies the pairs oldest to newest.
#[cube(launch)]
pub fn lbfgs_two_loop(
    params: &[f32],
    gradient: &[f32],
    s: &[f32],
    y: &[f32],
    rho: &[f32],
    scalars: &[f32],
    out: &mut [f32],
) {
    let dof = extent(params, 1usize);
    let history = extent(params, 5usize);
    let epsilon = scalars[0];
    if history > LBFGS_ALPHA_CAPACITY {
        terminate!();
    }
    for column in 0..dof {
        out[column] = gradient[column];
    }
    let mut alpha = Shared::<[f32]>::new_slice(LBFGS_ALPHA_CAPACITY);
    for step in 0..history {
        let logical = history - 1usize - step;
        let mut inner = 0.0f32;
        for column in 0..dof {
            inner += out[column] * s[logical * dof + column];
        }
        let value = rho[logical] * inner;
        alpha[step] = value;
        for column in 0..dof {
            out[column] -= value * y[logical * dof + column];
        }
    }
    let mut gamma = epsilon;
    if history > 0usize {
        let last = history - 1usize;
        let mut step_dot = 0.0f32;
        let mut curvature = 0.0f32;
        for column in 0..dof {
            let step = s[last * dof + column];
            let change = y[last * dof + column];
            step_dot += step * change;
            curvature += change * change;
        }
        let scale = step_dot / curvature;
        if scale > 0.0f32 {
            gamma = scale;
        }
    }
    for column in 0..dof {
        out[column] = gamma * out[column];
    }
    for index in 0..history {
        let mut inner = 0.0f32;
        for column in 0..dof {
            inner += out[column] * y[index * dof + column];
        }
        let coefficient = alpha[history - 1usize - index] - rho[index] * inner;
        for column in 0..dof {
            out[column] += coefficient * s[index * dof + column];
        }
    }
    for column in 0..dof {
        out[column] = -out[column];
    }
}
