// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL kinematics kernels: forward kinematics, the geometric Jacobian, and
//! the collision sphere write.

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

use super::math::{extent, rotate_x, rotate_y, rotate_z};

/// Forward kinematics of a joint tree, one thread per batch row.
///
/// Links are stored in tree order, so a parent pose is in the output buffer
/// before any child reads it. The local pose is the fixed transform composed
/// with the joint rotation about its axis.
#[cube(launch)]
pub fn fk_chain(
    params: &[f32],
    q: &[f32],
    fixed_pose: &[f32],
    parent: &[f32],
    joint_of_link: &[f32],
    axis: &[f32],
    out: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let links = extent(params, 2usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let state = row * dof;
    let base = row * links * 7;
    for link in 0..links {
        let fixed = link * 7;
        let fw = fixed_pose[fixed];
        let fx = fixed_pose[fixed + 1];
        let fy = fixed_pose[fixed + 2];
        let fz = fixed_pose[fixed + 3];

        let mut mw = 1.0f32;
        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        let mut mz = 0.0f32;
        let joint = joint_of_link[link];
        if joint >= 0.0f32 {
            let index = state + u32::cast_from(joint) as usize;
            let half = 0.5f32 * q[index];
            let sine = half.sin();
            let ax = axis[link * 3];
            let ay = axis[link * 3 + 1];
            let az = axis[link * 3 + 2];
            let length = (ax * ax + ay * ay + az * az).sqrt();
            if length > 0.0f32 {
                mw = half.cos();
                mx = sine * ax / length;
                my = sine * ay / length;
                mz = sine * az / length;
            }
        }

        let lw = fw * mw - fx * mx - fy * my - fz * mz;
        let lx = fw * mx + fx * mw + fy * mz - fz * my;
        let ly = fw * my + fy * mw + fz * mx - fx * mz;
        let lz = fw * mz + fz * mw + fx * my - fy * mx;
        let t0 = fixed_pose[fixed + 4];
        let t1 = fixed_pose[fixed + 5];
        let t2 = fixed_pose[fixed + 6];

        let parent_link = parent[link];
        let write = base + link * 7;
        if parent_link < 0.0f32 {
            out[write] = lw;
            out[write + 1] = lx;
            out[write + 2] = ly;
            out[write + 3] = lz;
            out[write + 4] = t0;
            out[write + 5] = t1;
            out[write + 6] = t2;
        } else {
            let source = base + u32::cast_from(parent_link) as usize * 7;
            let pw = out[source];
            let px = out[source + 1];
            let py = out[source + 2];
            let pz = out[source + 3];
            out[write] = pw * lw - px * lx - py * ly - pz * lz;
            out[write + 1] = pw * lx + px * lw + py * lz - pz * ly;
            out[write + 2] = pw * ly + py * lw + pz * lx - px * lz;
            out[write + 3] = pw * lz + pz * lw + px * ly - py * lx;
            out[write + 4] = out[source + 4] + rotate_x(pw, px, py, pz, t0, t1, t2);
            out[write + 5] = out[source + 5] + rotate_y(pw, px, py, pz, t0, t1, t2);
            out[write + 6] = out[source + 6] + rotate_z(pw, px, py, pz, t0, t1, t2);
        }
    }
}

/// Geometric Jacobian of one tool link, one thread per batch row.
#[cube(launch)]
pub fn joint_jacobian(
    params: &[f32],
    link_pose: &[f32],
    parent: &[f32],
    joint_of_link: &[f32],
    axis: &[f32],
    tool_link: &[f32],
    out: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let links = extent(params, 2usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    let tool = u32::cast_from(tool_link[0]) as usize;
    if tool >= links {
        terminate!();
    }
    let base = row * links * 7;
    let tool_base = base + tool * 7;
    let tx = link_pose[tool_base + 4];
    let ty = link_pose[tool_base + 5];
    let tz = link_pose[tool_base + 6];

    for joint in 0..dof {
        let mut link = 0usize;
        let mut found = false;
        for candidate in 0..links {
            let value = joint_of_link[candidate];
            if !found && value >= 0.0f32 && u32::cast_from(value) as usize == joint {
                link = candidate;
                found = true;
            }
        }
        if found {
            let mut qw = 1.0f32;
            let mut qx = 0.0f32;
            let mut qy = 0.0f32;
            let mut qz = 0.0f32;
            let parent_link = parent[link];
            if parent_link >= 0.0f32 {
                let source = base + u32::cast_from(parent_link) as usize * 7;
                qw = link_pose[source];
                qx = link_pose[source + 1];
                qy = link_pose[source + 2];
                qz = link_pose[source + 3];
            }
            let ax = axis[link * 3];
            let ay = axis[link * 3 + 1];
            let az = axis[link * 3 + 2];
            let wx = rotate_x(qw, qx, qy, qz, ax, ay, az);
            let wy = rotate_y(qw, qx, qy, qz, ax, ay, az);
            let wz = rotate_z(qw, qx, qy, qz, ax, ay, az);
            let origin = base + link * 7;
            let lever_x = tx - link_pose[origin + 4];
            let lever_y = ty - link_pose[origin + 5];
            let lever_z = tz - link_pose[origin + 6];
            let start = row * 6 * dof + joint;
            out[start] = wy * lever_z - wz * lever_y;
            out[start + dof] = wz * lever_x - wx * lever_z;
            out[start + 2 * dof] = wx * lever_y - wy * lever_x;
            out[start + 3 * dof] = wx;
            out[start + 4 * dof] = wy;
            out[start + 5 * dof] = wz;
        }
    }
}

/// World collision spheres `[B, S, 4]`: centre plus radius.
#[cube(launch)]
pub fn sphere_positions(
    params: &[f32],
    link_pose: &[f32],
    sphere_link: &[f32],
    sphere_offset: &[f32],
    sphere_radius: &[f32],
    out: &mut [f32],
) {
    let batch = extent(params, 0usize);
    let links = extent(params, 2usize);
    let spheres = extent(params, 3usize);
    let row = CUBE_POS as usize;
    if row >= batch {
        terminate!();
    }
    for sphere in 0..spheres {
        let link = u32::cast_from(sphere_link[sphere]) as usize;
        if link >= links {
            terminate!();
        }
        let source = row * links * 7 + link * 7;
        let qw = link_pose[source];
        let qx = link_pose[source + 1];
        let qy = link_pose[source + 2];
        let qz = link_pose[source + 3];
        let ox = sphere_offset[sphere * 3];
        let oy = sphere_offset[sphere * 3 + 1];
        let oz = sphere_offset[sphere * 3 + 2];
        let write = (row * spheres + sphere) * 4;
        out[write] = link_pose[source + 4] + rotate_x(qw, qx, qy, qz, ox, oy, oz);
        out[write + 1] = link_pose[source + 5] + rotate_y(qw, qx, qy, qz, ox, oy, oz);
        out[write + 2] = link_pose[source + 6] + rotate_z(qw, qx, qy, qz, ox, oy, oz);
        out[write + 3] = sphere_radius[sphere];
    }
}
