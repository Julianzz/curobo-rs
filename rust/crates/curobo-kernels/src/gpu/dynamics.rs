// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL spatial algebra kernels: motion and force transforms and the
//! composite inertia accumulation.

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

use super::math::{extent, rotate_t_x, rotate_t_y, rotate_t_z, rotate_x, rotate_y, rotate_z};

/// Spatial motion transform `X v`, one thread per batch row.
#[cube(launch)]
pub fn spatial_motion_transform(
    params: &[f32],
    transform: &[f32],
    motion: &[f32],
    out: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let pose = row * 7;
    let qw = transform[pose];
    let qx = transform[pose + 1];
    let qy = transform[pose + 2];
    let qz = transform[pose + 3];
    let px = transform[pose + 4];
    let py = transform[pose + 5];
    let pz = transform[pose + 6];
    let source = row * 6;
    let w0 = motion[source];
    let w1 = motion[source + 1];
    let w2 = motion[source + 2];
    let l0 = motion[source + 3];
    let l1 = motion[source + 4];
    let l2 = motion[source + 5];
    let u0 = l0 + (w1 * pz - w2 * py);
    let u1 = l1 + (w2 * px - w0 * pz);
    let u2 = l2 + (w0 * py - w1 * px);
    out[source] = rotate_t_x(qw, qx, qy, qz, w0, w1, w2);
    out[source + 1] = rotate_t_y(qw, qx, qy, qz, w0, w1, w2);
    out[source + 2] = rotate_t_z(qw, qx, qy, qz, w0, w1, w2);
    out[source + 3] = rotate_t_x(qw, qx, qy, qz, u0, u1, u2);
    out[source + 4] = rotate_t_y(qw, qx, qy, qz, u0, u1, u2);
    out[source + 5] = rotate_t_z(qw, qx, qy, qz, u0, u1, u2);
}

/// Spatial force transform `X^T f`, one thread per batch row.
#[cube(launch)]
pub fn spatial_force_transform(params: &[f32], transform: &[f32], force: &[f32], out: &mut [f32]) {
    let batch = extent(params, 0usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let pose = row * 7;
    let qw = transform[pose];
    let qx = transform[pose + 1];
    let qy = transform[pose + 2];
    let qz = transform[pose + 3];
    let px = transform[pose + 4];
    let py = transform[pose + 5];
    let pz = transform[pose + 6];
    let source = row * 6;
    let n0 = force[source];
    let n1 = force[source + 1];
    let n2 = force[source + 2];
    let f0 = force[source + 3];
    let f1 = force[source + 4];
    let f2 = force[source + 5];
    let linear_x = rotate_x(qw, qx, qy, qz, f0, f1, f2);
    let linear_y = rotate_y(qw, qx, qy, qz, f0, f1, f2);
    let linear_z = rotate_z(qw, qx, qy, qz, f0, f1, f2);
    out[source] = rotate_x(qw, qx, qy, qz, n0, n1, n2) + (py * linear_z - pz * linear_y);
    out[source + 1] = rotate_y(qw, qx, qy, qz, n0, n1, n2) + (pz * linear_x - px * linear_z);
    out[source + 2] = rotate_z(qw, qx, qy, qz, n0, n1, n2) + (px * linear_y - py * linear_x);
    out[source + 3] = linear_x;
    out[source + 4] = linear_y;
    out[source + 5] = linear_z;
}

/// Composite inertia accumulation `I_parent += X^T I_child X`, one thread per row.
///
/// The six columns of `X` are the child-coordinate unit motions; each column is
/// transformed, applied to the child inertia, and transformed back before it
/// accumulates.
#[cube(launch)]
pub fn spatial_inertia_accumulate(
    params: &[f32],
    transform: &[f32],
    child: &[f32],
    out: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let pose = row * 7;
    let qw = transform[pose];
    let qx = transform[pose + 1];
    let qy = transform[pose + 2];
    let qz = transform[pose + 3];
    let px = transform[pose + 4];
    let py = transform[pose + 5];
    let pz = transform[pose + 6];
    let base = row * 36;
    #[unroll]
    for column in 0..6usize {
        let u0 = if column == 0usize { 1.0f32 } else { 0.0f32 };
        let u1 = if column == 1usize { 1.0f32 } else { 0.0f32 };
        let u2 = if column == 2usize { 1.0f32 } else { 0.0f32 };
        let u3 = if column == 3usize { 1.0f32 } else { 0.0f32 };
        let u4 = if column == 4usize { 1.0f32 } else { 0.0f32 };
        let u5 = if column == 5usize { 1.0f32 } else { 0.0f32 };
        let m0 = rotate_t_x(qw, qx, qy, qz, u0, u1, u2);
        let m1 = rotate_t_y(qw, qx, qy, qz, u0, u1, u2);
        let m2 = rotate_t_z(qw, qx, qy, qz, u0, u1, u2);
        let v0 = u3 + (u1 * pz - u2 * py);
        let v1 = u4 + (u2 * px - u0 * pz);
        let v2 = u5 + (u0 * py - u1 * px);
        let m3 = rotate_t_x(qw, qx, qy, qz, v0, v1, v2);
        let m4 = rotate_t_y(qw, qx, qy, qz, v0, v1, v2);
        let m5 = rotate_t_z(qw, qx, qy, qz, v0, v1, v2);

        let a0 = child[base] * m0
            + child[base + 1] * m1
            + child[base + 2] * m2
            + child[base + 3] * m3
            + child[base + 4] * m4
            + child[base + 5] * m5;
        let a1 = child[base + 6] * m0
            + child[base + 7] * m1
            + child[base + 8] * m2
            + child[base + 9] * m3
            + child[base + 10] * m4
            + child[base + 11] * m5;
        let a2 = child[base + 12] * m0
            + child[base + 13] * m1
            + child[base + 14] * m2
            + child[base + 15] * m3
            + child[base + 16] * m4
            + child[base + 17] * m5;
        let a3 = child[base + 18] * m0
            + child[base + 19] * m1
            + child[base + 20] * m2
            + child[base + 21] * m3
            + child[base + 22] * m4
            + child[base + 23] * m5;
        let a4 = child[base + 24] * m0
            + child[base + 25] * m1
            + child[base + 26] * m2
            + child[base + 27] * m3
            + child[base + 28] * m4
            + child[base + 29] * m5;
        let a5 = child[base + 30] * m0
            + child[base + 31] * m1
            + child[base + 32] * m2
            + child[base + 33] * m3
            + child[base + 34] * m4
            + child[base + 35] * m5;

        let t0 = rotate_x(qw, qx, qy, qz, a0, a1, a2);
        let t1 = rotate_y(qw, qx, qy, qz, a0, a1, a2);
        let t2 = rotate_z(qw, qx, qy, qz, a0, a1, a2);
        let f0 = rotate_x(qw, qx, qy, qz, a3, a4, a5);
        let f1 = rotate_y(qw, qx, qy, qz, a3, a4, a5);
        let f2 = rotate_z(qw, qx, qy, qz, a3, a4, a5);
        out[base + column] += t0 + (py * f2 - pz * f1);
        out[base + 6 + column] += t1 + (pz * f0 - px * f2);
        out[base + 12 + column] += t2 + (px * f1 - py * f0);
        out[base + 18 + column] += f0;
        out[base + 24 + column] += f1;
        out[base + 30 + column] += f2;
    }
}
