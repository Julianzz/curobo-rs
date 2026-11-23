// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL mapper kernels: hashing, TSDF and LiDAR fusion, JFA/ESDF fields,
//! sparse compaction, marching cubes, and raycasting.
//!
//! Every kernel owns disjoint output elements, so a launch needs no atomic and no
//! barrier — except the compaction scan, which is one workgroup of shared memory.
//! The two kernels that must be order-deterministic, the hash allocator and the
//! compaction scan, run one workgroup by design: a parallel claim or a parallel
//! scatter would make the pool indices and the compacted order depend on
//! scheduling, and both the CPU table and the Python kernels define them in input
//! order.
//!
//! The kernels use the conservative subset of this crate's CubeCL style: no local
//! array values, no closures, scalar-only helper returns, and fixed data read
//! from the `tables` binding. Per-cube marching-cubes intermediates go to a
//! read-write scratch binding, the same form the trajectory kernels use for their
//! scratch.

// The kernels are written in the portable CubeCL subset: no iterators over
// bindings, no slice copy APIs, and the position casts belong to the language.
// These lints fire on that subset or on macro-expanded code, not on host code.
// `manual_clamp` is in the list because the portable float trait this crate is
// pinned to has no `clamp`, so the two-branch form is the only one a kernel can
// express.
#![allow(
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unnecessary_cast,
    clippy::while_immutable_condition
)]

use cubecl::prelude::*;

use crate::mapper::{HASH_ENTRY_WORDS, MC_CORNER_OFFSET, MC_COUNT_OFFSET, MC_EDGE_OFFSET};
use crate::mapper::{MC_TABLE_WORDS, MC_TRIANGLES_MAX, MC_VERTICES_PER_TRIANGLE};

use super::math::extent;

const HASH_PRIME_X: u32 = 73_856_093;
const HASH_PRIME_Y: u32 = 19_349_663;
const HASH_PRIME_Z: u32 = 83_492_791;

const NO_SAMPLE: f32 = 1.0e30f32;

/// X component of `vector` rotated by a quaternion, in the arithmetic of
/// `curobo_perception`'s `rotate_quaternion`.
#[cube]
fn rotate_x(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    let cy = 2.0f32 * (z * vx - x * vz);
    let cz = 2.0f32 * (x * vy - y * vx);
    vx + w * 2.0f32 * (y * vz - z * vy) + y * cz - z * cy
}

/// Y component of the same rotation.
#[cube]
fn rotate_y(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    let cx = 2.0f32 * (y * vz - z * vy);
    let cz = 2.0f32 * (x * vy - y * vx);
    vy + w * 2.0f32 * (z * vx - x * vz) + z * cx - x * cz
}

/// Z component of the same rotation.
#[cube]
fn rotate_z(w: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32, vz: f32) -> f32 {
    let cx = 2.0f32 * (y * vz - z * vy);
    let cy = 2.0f32 * (z * vx - x * vz);
    vz + w * 2.0f32 * (x * vy - y * vx) + x * cy - y * cx
}

/// X component of a world point mapped into a sensor frame.
#[cube]
fn local_x(pose: &[f32], wx: f32, wy: f32, wz: f32) -> f32 {
    rotate_x(
        pose[3],
        -pose[4],
        -pose[5],
        -pose[6],
        wx - pose[0],
        wy - pose[1],
        wz - pose[2],
    )
}

/// Y component of a world point mapped into a sensor frame.
#[cube]
fn local_y(pose: &[f32], wx: f32, wy: f32, wz: f32) -> f32 {
    rotate_y(
        pose[3],
        -pose[4],
        -pose[5],
        -pose[6],
        wx - pose[0],
        wy - pose[1],
        wz - pose[2],
    )
}

/// Z component of a world point mapped into a sensor frame.
#[cube]
fn local_z(pose: &[f32], wx: f32, wy: f32, wz: f32) -> f32 {
    rotate_z(
        pose[3],
        -pose[4],
        -pose[5],
        -pose[6],
        wx - pose[0],
        wy - pose[1],
        wz - pose[2],
    )
}

/// Slot and collision depth of every block key.
#[cube(launch)]
pub fn hash_probe(params: &[f32], blocks: &[f32], slot: &mut [f32], depth: &mut [f32]) {
    let count = extent(params, 16usize);
    let capacity = extent(params, 14usize);
    let index = CUBE_POS as usize;
    if index >= count || capacity == 0 {
        terminate!();
    }
    let x = i32::cast_from(blocks[index * 3]);
    let y = i32::cast_from(blocks[index * 3 + 1]);
    let z = i32::cast_from(blocks[index * 3 + 2]);
    let mixed = (u32::cast_from(x) * HASH_PRIME_X)
        ^ (u32::cast_from(y) * HASH_PRIME_Y)
        ^ (u32::cast_from(z) * HASH_PRIME_Z);
    let slot_index = mixed % u32::cast_from(capacity);
    slot[index] = f32::cast_from(slot_index);

    let mut collisions = 0.0f32;
    let mut other = 0usize;
    while other < index {
        let ox = i32::cast_from(blocks[other * 3]);
        let oy = i32::cast_from(blocks[other * 3 + 1]);
        let oz = i32::cast_from(blocks[other * 3 + 2]);
        let other_mixed = (u32::cast_from(ox) * HASH_PRIME_X)
            ^ (u32::cast_from(oy) * HASH_PRIME_Y)
            ^ (u32::cast_from(oz) * HASH_PRIME_Z);
        if other_mixed % u32::cast_from(capacity) == slot_index {
            collisions += 1.0f32;
        }
        other += 1;
    }
    depth[index] = collisions;
}

/// Deterministic block-table allocation with linear probing and pool reuse.
#[cube(launch)]
pub fn hash_allocate(
    params: &[f32],
    blocks: &[f32],
    scalars: &[f32],
    pool: &mut [f32],
    reused: &mut [f32],
    entries: &mut [f32],
    stats: &mut [f32],
) {
    if CUBE_POS != 0usize || UNIT_POS != 0u32 {
        terminate!();
    }
    let count = extent(params, 16usize);
    let capacity = extent(params, 14usize);
    if capacity == 0 {
        terminate!();
    }
    let pool_capacity = scalars[0];
    let mut slot = 0usize;
    while slot < capacity {
        entries[slot * HASH_ENTRY_WORDS + 3] = -1.0f32;
        slot += 1;
    }

    let mut allocated = 0.0f32;
    let mut pool_failures = 0.0f32;
    let mut table_failures = 0.0f32;
    let mut reuse_count = 0.0f32;
    let mut index = 0usize;
    while index < count {
        let x = i32::cast_from(blocks[index * 3]);
        let y = i32::cast_from(blocks[index * 3 + 1]);
        let z = i32::cast_from(blocks[index * 3 + 2]);
        let mixed = (u32::cast_from(x) * HASH_PRIME_X)
            ^ (u32::cast_from(y) * HASH_PRIME_Y)
            ^ (u32::cast_from(z) * HASH_PRIME_Z);
        let start = (mixed % u32::cast_from(capacity)) as usize;

        let mut found = false;
        let mut existing = 0.0f32;
        let mut vacant = capacity;
        let mut probe = 0usize;
        while probe < capacity {
            let spot = (start + probe) % capacity;
            let base = spot * HASH_ENTRY_WORDS;
            if entries[base + 3] < 0.0f32 {
                vacant = spot;
                probe = capacity;
            } else if i32::cast_from(entries[base]) == x
                && i32::cast_from(entries[base + 1]) == y
                && i32::cast_from(entries[base + 2]) == z
            {
                existing = entries[base + 3];
                found = true;
                probe = capacity;
            } else {
                probe += 1;
            }
        }
        if found {
            pool[index] = existing;
            reused[index] = 1.0f32;
            reuse_count += 1.0f32;
        } else if vacant < capacity {
            if allocated < pool_capacity {
                let base = vacant * HASH_ENTRY_WORDS;
                entries[base] = f32::cast_from(x);
                entries[base + 1] = f32::cast_from(y);
                entries[base + 2] = f32::cast_from(z);
                entries[base + 3] = allocated;
                pool[index] = allocated;
                allocated += 1.0f32;
            } else {
                pool_failures += 1.0f32;
            }
        } else {
            table_failures += 1.0f32;
        }
        index += 1;
    }
    stats[0] = allocated;
    stats[1] = pool_failures;
    stats[2] = table_failures;
    stats[3] = reuse_count;
}

/// One camera frame fused into per-voxel TSDF sums.
#[cube(launch)]
pub fn tsdf_integrate(
    params: &[f32],
    voxel: &[f32],
    depth: &[f32],
    intrinsics: &[f32],
    pose: &[f32],
    scalars: &[f32],
    sdf_weight: &mut [f32],
    weight: &mut [f32],
) {
    let count = extent(params, 15usize);
    let width = extent(params, 11usize);
    let height = extent(params, 12usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let fx = intrinsics[0];
    let cx = intrinsics[2];
    let fy = intrinsics[4];
    let cy = intrinsics[5];
    let truncation = scalars[0];
    let depth_min = scalars[1];
    let depth_max = scalars[2];
    let voxel_size = scalars[3];
    let observation = scalars[4];

    let wx = voxel[index * 3];
    let wy = voxel[index * 3 + 1];
    let wz = voxel[index * 3 + 2];
    let lz = local_z(pose, wx, wy, wz);
    if lz <= depth_min {
        terminate!();
    }
    let u = fx * local_x(pose, wx, wy, wz) / lz + cx;
    let v = fy * local_y(pose, wx, wy, wz) / lz + cy;
    let px = i32::cast_from(u);
    let py = i32::cast_from(v);
    if px < 0 || py < 0 {
        terminate!();
    }
    if u32::cast_from(px) >= u32::cast_from(width) {
        terminate!();
    }
    if u32::cast_from(py) >= u32::cast_from(height) {
        terminate!();
    }
    let sample = depth[u32::cast_from(py) as usize * width + u32::cast_from(px) as usize];
    if sample < depth_min || sample > depth_max {
        terminate!();
    }
    let mut sdf = sample - lz;
    if sdf < -truncation {
        terminate!();
    }
    if sdf > truncation {
        sdf = truncation;
    }
    let coverage = (fx * voxel_size / lz) * (fy * voxel_size / lz);
    let mut observed = coverage;
    if observed < 1.0f32 {
        observed = 1.0f32;
    }
    let applied = observation * observed;
    sdf_weight[index] = sdf * applied;
    weight[index] = applied;
}

/// Whether one stored range sample is a usable LiDAR return.
#[cube]
fn range_valid(value: f32, min_range: f32, max_range: f32) -> bool {
    value > 0.0f32 && value >= min_range && value <= max_range
}

/// One LiDAR range image fused into per-voxel TSDF sums.
#[cube(launch)]
pub fn lidar_integrate(
    params: &[f32],
    voxel: &[f32],
    range: &[f32],
    pose: &[f32],
    scalars: &[f32],
    sdf_weight: &mut [f32],
    weight: &mut [f32],
) {
    let count = extent(params, 15usize);
    let width = extent(params, 11usize);
    let height = extent(params, 12usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let truncation = scalars[0];
    let min_range = scalars[1];
    let max_range = scalars[2];
    let min_elevation = scalars[3];
    let max_elevation = scalars[4];
    let linear_limit = scalars[5];
    let nearest_limit = scalars[6];
    let observation = scalars[7];

    let wx = voxel[index * 3];
    let wy = voxel[index * 3 + 1];
    let wz = voxel[index * 3 + 2];
    let lx = local_x(pose, wx, wy, wz);
    let ly = local_y(pose, wx, wy, wz);
    let lz = local_z(pose, wx, wy, wz);
    let distance = (lx * lx + ly * ly + lz * lz).sqrt();
    if distance < min_range || distance > max_range {
        terminate!();
    }
    let horizontal = (lx * lx + ly * ly).sqrt();
    let elevation = lz.atan2(horizontal);
    let mut v_float = 0.0f32;
    if height > 1 {
        if elevation < min_elevation || elevation > max_elevation {
            terminate!();
        }
        v_float = (max_elevation - elevation) * f32::cast_from(height - 1)
            / (max_elevation - min_elevation);
    }
    let pi = core::f32::consts::PI;
    let tau = core::f32::consts::TAU;
    let azimuth = ly.atan2(lx);
    let mut u_float = (azimuth + pi) * (f32::cast_from(width) / tau);
    if u_float >= f32::cast_from(width) {
        u_float -= f32::cast_from(width);
    }
    if u_float < 0.0f32 {
        u_float += f32::cast_from(width);
    }

    let mut surface = 0.0f32;
    let mut surface_valid = false;
    if height > 1 {
        let v0 = i32::cast_from(v_float.floor());
        if v0 >= 0 && u32::cast_from(v0) + 1 < u32::cast_from(height) {
            let mut u0 = i32::cast_from(u_float.floor());
            if u0 < 0 {
                u0 += i32::cast_from(width);
            }
            if u32::cast_from(u0) >= u32::cast_from(width) {
                u0 -= i32::cast_from(width);
            }
            let mut u1 = u32::cast_from(u0) as usize + 1;
            if u1 >= width {
                u1 = 0;
            }
            let row0 = u32::cast_from(v0) as usize * width;
            let row1 = row0 + width;
            let column0 = u32::cast_from(u0) as usize;
            let d00 = range[row0 + column0];
            let d01 = range[row0 + u1];
            let d10 = range[row1 + column0];
            let d11 = range[row1 + u1];
            if range_valid(d00, min_range, max_range)
                && range_valid(d01, min_range, max_range)
                && range_valid(d10, min_range, max_range)
                && range_valid(d11, min_range, max_range)
            {
                let fu = u_float - u_float.floor();
                let fv = v_float - v_float.floor();
                let top = d00 * (1.0f32 - fu) + d01 * fu;
                let bottom = d10 * (1.0f32 - fu) + d11 * fu;
                let bilinear = top * (1.0f32 - fv) + bottom * fv;
                let mut difference = (d00 - bilinear).abs();
                if (d01 - bilinear).abs() > difference {
                    difference = (d01 - bilinear).abs();
                }
                if (d10 - bilinear).abs() > difference {
                    difference = (d10 - bilinear).abs();
                }
                if (d11 - bilinear).abs() > difference {
                    difference = (d11 - bilinear).abs();
                }
                if difference <= linear_limit {
                    surface = bilinear;
                    surface_valid = true;
                }
            }
        }
    }
    if !surface_valid {
        let mut u_near = i32::cast_from((u_float + 0.5f32).floor());
        if u32::cast_from(u_near) >= u32::cast_from(width) {
            u_near -= i32::cast_from(width);
        }
        if u_near < 0 {
            u_near += i32::cast_from(width);
        }
        let mut usable = true;
        let mut v_near = 0usize;
        if height > 1 {
            let v = i32::cast_from((v_float + 0.5f32).floor());
            if v < 0 || u32::cast_from(v) >= u32::cast_from(height) {
                usable = false;
            } else {
                v_near = u32::cast_from(v) as usize;
            }
        }
        if usable {
            let nearest = range[v_near * width + u32::cast_from(u_near) as usize];
            if range_valid(nearest, min_range, max_range) {
                let pixel_azimuth = f32::cast_from(u_near) * tau / f32::cast_from(width) - pi;
                let mut pixel_elevation = min_elevation;
                if height > 1 {
                    pixel_elevation = max_elevation
                        - f32::cast_from(v_near) * (max_elevation - min_elevation)
                            / f32::cast_from(height - 1);
                }
                let cos_elevation = pixel_elevation.cos();
                let rx = pixel_azimuth.cos() * cos_elevation;
                let ry = pixel_azimuth.sin() * cos_elevation;
                let rz = pixel_elevation.sin();
                let projection = lx * rx + ly * ry + lz * rz;
                let ox = lx - rx * projection;
                let oy = ly - ry * projection;
                let oz = lz - rz * projection;
                if (ox * ox + oy * oy + oz * oz).sqrt() <= nearest_limit {
                    surface = nearest;
                    surface_valid = true;
                }
            }
        }
    }
    if !surface_valid {
        terminate!();
    }
    let mut sdf = surface - distance;
    if sdf < -truncation {
        terminate!();
    }
    if sdf > truncation {
        sdf = truncation;
    }
    sdf_weight[index] = sdf * observation;
    weight[index] = observation;
}

/// Seeds a site at every observed voxel inside the truncation band.
#[cube(launch)]
pub fn esdf_site_init(
    params: &[f32],
    sdf: &[f32],
    weight: &[f32],
    scalars: &[f32],
    site: &mut [f32],
) {
    let count = extent(params, 15usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let minimum_weight = scalars[0];
    let band = scalars[1];
    if weight[index] < minimum_weight || sdf[index].abs() > band {
        terminate!();
    }
    let z = index % nz;
    let y = (index / nz) % ny;
    let x = index / (nz * ny);
    site[index * 4] = f32::cast_from(x);
    site[index * 4 + 1] = f32::cast_from(y);
    site[index * 4 + 2] = f32::cast_from(z);
    site[index * 4 + 3] = 1.0f32;
}

/// One jump-flooding pass over the 18-connected neighbourhood at `step`.
#[cube(launch)]
pub fn esdf_jfa_pass(params: &[f32], site: &[f32], scalars: &[f32], out: &mut [f32]) {
    let count = extent(params, 15usize);
    let nx = extent(params, 11usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let step = i32::cast_from(scalars[0]);
    let z0 = index % nz;
    let y0 = (index / nz) % ny;
    let x0 = index / (nz * ny);

    let mut best_valid = false;
    let mut best_x = 0i32;
    let mut best_y = 0i32;
    let mut best_z = 0i32;
    let mut best_distance = 0.0f32;
    if site[index * 4 + 3] > 0.5f32 {
        best_x = i32::cast_from(site[index * 4]);
        best_y = i32::cast_from(site[index * 4 + 1]);
        best_z = i32::cast_from(site[index * 4 + 2]);
        let dx = x0 as i32 - best_x;
        let dy = y0 as i32 - best_y;
        let dz = z0 as i32 - best_z;
        best_distance = f32::cast_from(dx * dx + dy * dy + dz * dz);
        best_valid = true;
    }
    for ox in 0..3usize {
        for oy in 0..3usize {
            for oz in 0..3usize {
                let mut faces = 0i32;
                if ox == 1 {
                    faces += 1;
                }
                if oy == 1 {
                    faces += 1;
                }
                if oz == 1 {
                    faces += 1;
                }
                if faces == 1 || faces == 2 {
                    let next_x = x0 as i32 + (ox as i32 - 1) * step;
                    let next_y = y0 as i32 + (oy as i32 - 1) * step;
                    let next_z = z0 as i32 + (oz as i32 - 1) * step;
                    if next_x >= 0
                        && next_y >= 0
                        && next_z >= 0
                        && u32::cast_from(next_x) < u32::cast_from(nx)
                        && u32::cast_from(next_y) < u32::cast_from(ny)
                        && u32::cast_from(next_z) < u32::cast_from(nz)
                    {
                        let next_index = (u32::cast_from(next_x) as usize * ny
                            + u32::cast_from(next_y) as usize)
                            * nz
                            + u32::cast_from(next_z) as usize;
                        if site[next_index * 4 + 3] > 0.5f32 {
                            let candidate_x = i32::cast_from(site[next_index * 4]);
                            let candidate_y = i32::cast_from(site[next_index * 4 + 1]);
                            let candidate_z = i32::cast_from(site[next_index * 4 + 2]);
                            let dx = x0 as i32 - candidate_x;
                            let dy = y0 as i32 - candidate_y;
                            let dz = z0 as i32 - candidate_z;
                            let distance = f32::cast_from(dx * dx + dy * dy + dz * dz);
                            if !best_valid || distance < best_distance {
                                best_distance = distance;
                                best_x = candidate_x;
                                best_y = candidate_y;
                                best_z = candidate_z;
                                best_valid = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if best_valid {
        out[index * 4] = f32::cast_from(best_x);
        out[index * 4 + 1] = f32::cast_from(best_y);
        out[index * 4 + 2] = f32::cast_from(best_z);
        out[index * 4 + 3] = 1.0f32;
    }
}

/// Distance to the propagated site, signed by the query-local TSDF.
#[cube(launch)]
pub fn esdf_resolve(
    params: &[f32],
    site: &[f32],
    sdf: &[f32],
    scalars: &[f32],
    distance: &mut [f32],
) {
    let count = extent(params, 15usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let voxel_size = scalars[0];
    let limit = scalars[1];
    let unobserved = scalars[2];
    if site[index * 4 + 3] <= 0.5f32 {
        distance[index] = unobserved;
        terminate!();
    }
    let z = index % nz;
    let y = (index / nz) % ny;
    let x = index / (nz * ny);
    let dx = f32::cast_from(x) - site[index * 4];
    let dy = f32::cast_from(y) - site[index * 4 + 1];
    let dz = f32::cast_from(z) - site[index * 4 + 2];
    let magnitude = (dx * dx + dy * dy + dz * dz).sqrt() * voxel_size;
    let sample = sdf[index];
    if sample > limit {
        distance[index] = magnitude;
    } else if sample < 0.0f32 {
        distance[index] = -magnitude;
    } else {
        distance[index] = magnitude;
    }
}

/// One separable `[1, 2, 1]` pass along `axis` of the field.
#[cube(launch)]
pub fn esdf_smooth_axis(
    params: &[f32],
    field: &[f32],
    weight: &[f32],
    scalars: &[f32],
    out: &mut [f32],
) {
    let count = extent(params, 15usize);
    let nx = extent(params, 11usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let index = CUBE_POS as usize;
    if index >= count {
        terminate!();
    }
    let axis = u32::cast_from(scalars[0]) as usize;
    let minimum_weight = scalars[1];
    let masked = scalars[2] > 0.5f32;
    let limit = scalars[3];
    if axis > 2 {
        terminate!();
    }
    if masked && weight[index] < minimum_weight {
        out[index] = field[index];
        terminate!();
    }
    let centre = field[index];
    if centre < -limit || centre > limit {
        out[index] = centre;
        terminate!();
    }
    let z = index % nz;
    let y = (index / nz) % ny;
    let x = index / (nz * ny);
    let mut coord = x;
    if axis == 1 {
        coord = y;
    }
    if axis == 2 {
        coord = z;
    }
    let mut stride = nz;
    let mut axis_len = ny;
    if axis == 2 {
        stride = 1;
        axis_len = nz;
    }
    if axis == 0 {
        stride = nz * ny;
        axis_len = nx;
    }
    let mut total = 2.0f32 * centre;
    let mut applied = 2.0f32;
    if coord > 0 {
        let value = field[index - stride];
        if value > -limit && value < limit {
            total += value;
            applied += 1.0f32;
        }
    }
    if coord + 1 < axis_len {
        let value = field[index + stride];
        if value > -limit && value < limit {
            total += value;
            applied += 1.0f32;
        }
    }
    out[index] = total / applied;
}

/// Order-preserving compaction of the selected entries.
#[cube(launch)]
pub fn extract_compact(
    params: &[f32],
    flags: &[f32],
    indices: &mut [f32],
    stats: &mut [f32],
    #[comptime] capacity: usize,
    #[comptime] rounds: usize,
) {
    let count = extent(params, 15usize);
    let lane = UNIT_POS as usize;
    if CUBE_POS != 0usize || lane >= capacity {
        terminate!();
    }
    let mut flag = 0.0f32;
    if lane < count {
        flag = flags[lane];
    }
    let mut tile = Shared::<[f32]>::new_slice(capacity);
    tile[lane] = flag;
    sync_cube();
    for round in 0..rounds {
        let stride = 1usize << round;
        let mut value = tile[lane];
        if lane >= stride {
            value += tile[lane - stride];
        }
        sync_cube();
        tile[lane] = value;
        sync_cube();
    }
    if lane < count && flag > 0.5f32 {
        let position = u32::cast_from(tile[lane]) as usize;
        if position > 0 {
            indices[position - 1] = f32::cast_from(lane);
        }
    }
    if lane + 1 == capacity {
        stats[0] = tile[lane];
    }
}

/// Lattice index of one cube corner, read from the lookup table's offsets.
#[cube]
fn corner_index(
    tables: &[f32],
    ny: usize,
    nz: usize,
    x: usize,
    y: usize,
    z: usize,
    slot: usize,
) -> usize {
    let ox = i32::cast_from(tables[MC_CORNER_OFFSET + slot * 3]);
    let oy = i32::cast_from(tables[MC_CORNER_OFFSET + slot * 3 + 1]);
    let oz = i32::cast_from(tables[MC_CORNER_OFFSET + slot * 3 + 2]);
    let cx = u32::cast_from(x as i32 + ox) as usize;
    let cy = u32::cast_from(y as i32 + oy) as usize;
    let cz = u32::cast_from(z as i32 + oz) as usize;
    (cx * ny + cy) * nz + cz
}

/// Marching-cubes isosurface of one dense cube lattice.
///
/// The `edges` binding is scratch: the owning thread writes the twelve
/// crossings of its cube there and reads them back through the lookup table's
/// edge indices, the portable alternative to a local array value.
#[cube(launch)]
pub fn marching_cubes(
    params: &[f32],
    corner_pos: &[f32],
    corner_sdf: &[f32],
    corner_observed: &[f32],
    tables: &[f32],
    scalars: &[f32],
    edges: &mut [f32],
    tri_count: &mut [f32],
    triangles: &mut [f32],
) {
    let cubes = extent(params, 15usize);
    let nx = extent(params, 11usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let cube = CUBE_POS as usize;
    if cube >= cubes {
        terminate!();
    }
    let cube_nx = nx - 1;
    let cube_ny = ny - 1;
    let z = cube / (cube_nx * cube_ny);
    let y = (cube / cube_nx) % cube_ny;
    let x = cube % cube_nx;
    let band = scalars[0];

    let mut complete = true;
    let mut has_positive = false;
    let mut has_negative = false;
    let mut near_band = false;
    for corner in 0..8usize {
        let ox = i32::cast_from(tables[MC_CORNER_OFFSET + corner * 3]);
        let oy = i32::cast_from(tables[MC_CORNER_OFFSET + corner * 3 + 1]);
        let oz = i32::cast_from(tables[MC_CORNER_OFFSET + corner * 3 + 2]);
        let cx = x as i32 + ox;
        let cy = y as i32 + oy;
        let cz = z as i32 + oz;
        if cx < 0
            || cy < 0
            || cz < 0
            || u32::cast_from(cx) >= u32::cast_from(nx)
            || u32::cast_from(cy) >= u32::cast_from(ny)
            || u32::cast_from(cz) >= u32::cast_from(nz)
        {
            complete = false;
        } else {
            let index = (u32::cast_from(cx) as usize * ny + u32::cast_from(cy) as usize) * nz
                + u32::cast_from(cz) as usize;
            if corner_observed[index] <= 0.5f32 {
                complete = false;
            } else {
                let value = corner_sdf[index];
                if value > 0.0f32 {
                    has_positive = true;
                }
                if value < 0.0f32 {
                    has_negative = true;
                }
                if value.abs() < band {
                    near_band = true;
                }
            }
        }
    }
    if !complete || !has_positive || !has_negative {
        terminate!();
    }
    if band > 0.0f32 && !near_band {
        terminate!();
    }

    let base = cube * 12 * 3;
    for edge in 0..12usize {
        let start_slot = u32::cast_from(tables[MC_EDGE_OFFSET + edge * 2]) as usize;
        let end_slot = u32::cast_from(tables[MC_EDGE_OFFSET + edge * 2 + 1]) as usize;
        let start = corner_index(tables, ny, nz, x, y, z, start_slot);
        let end = corner_index(tables, ny, nz, x, y, z, end_slot);
        let start_sdf = corner_sdf[start];
        let end_sdf = corner_sdf[end];
        let mut vertex_x = corner_pos[start * 3];
        let mut vertex_y = corner_pos[start * 3 + 1];
        let mut vertex_z = corner_pos[start * 3 + 2];
        let difference = end_sdf - start_sdf;
        if difference.abs() >= 1.0e-10f32 {
            let mut t = -start_sdf / difference;
            if t < 0.0f32 {
                t = 0.0f32;
            } else if t > 1.0f32 {
                t = 1.0f32;
            }
            vertex_x += t * (corner_pos[end * 3] - vertex_x);
            vertex_y += t * (corner_pos[end * 3 + 1] - vertex_y);
            vertex_z += t * (corner_pos[end * 3 + 2] - vertex_z);
        }
        edges[base + edge * 3] = vertex_x;
        edges[base + edge * 3 + 1] = vertex_y;
        edges[base + edge * 3 + 2] = vertex_z;
    }

    let mut config = 0usize;
    for corner in 0..8usize {
        let index = corner_index(tables, ny, nz, x, y, z, corner);
        if corner_sdf[index] < 0.0f32 {
            config += 1usize << corner;
        }
    }
    let emitted = u32::cast_from(tables[MC_COUNT_OFFSET + config]) as usize;
    tri_count[cube] = f32::cast_from(emitted);
    let mut triangle = 0usize;
    while triangle < MC_TRIANGLES_MAX {
        let table_base = config * MC_TABLE_WORDS + triangle * 3;
        let e0 = i32::cast_from(tables[table_base]);
        if e0 < 0 {
            triangle = MC_TRIANGLES_MAX;
        } else {
            let e1 = u32::cast_from(tables[table_base + 1]) as usize;
            let e2 = u32::cast_from(tables[table_base + 2]) as usize;
            for vertex in 0..MC_VERTICES_PER_TRIANGLE {
                let mut edge = u32::cast_from(e0) as usize;
                if vertex == 1 {
                    edge = e2;
                }
                if vertex == 2 {
                    edge = e1;
                }
                let target =
                    ((cube * MC_TRIANGLES_MAX + triangle) * MC_VERTICES_PER_TRIANGLE + vertex) * 3;
                triangles[target] = edges[base + edge * 3];
                triangles[target + 1] = edges[base + edge * 3 + 1];
                triangles[target + 2] = edges[base + edge * 3 + 2];
            }
            triangle += 1;
        }
    }
}

/// Trilinear sample of the dense field, or `fallback` outside the grid.
#[cube]
fn sample_trilinear(
    field: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    voxel: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    fallback: f32,
) -> f32 {
    let gx = wx / voxel;
    let gy = wy / voxel;
    let gz = wz / voxel;
    let cx = u32::cast_from(gx.floor()) as usize;
    let cy = u32::cast_from(gy.floor()) as usize;
    let cz = u32::cast_from(gz.floor()) as usize;
    let fx = gx - gx.floor();
    let fy = gy - gy.floor();
    let fz = gz - gz.floor();
    let mut total = fallback;
    if gx >= 0.0f32 && gy >= 0.0f32 && gz >= 0.0f32 && cx + 1 < nx && cy + 1 < ny && cz + 1 < nz {
        {
            total = 0.0f32;
            for dx in 0..2usize {
                for dy in 0..2usize {
                    for dz in 0..2usize {
                        let mut wx = 1.0f32 - fx;
                        if dx == 1 {
                            wx = fx;
                        }
                        let mut wy = 1.0f32 - fy;
                        if dy == 1 {
                            wy = fy;
                        }
                        let mut wz = 1.0f32 - fz;
                        if dz == 1 {
                            wz = fz;
                        }
                        let index = ((cx + dx) * ny + (cy + dy)) * nz + (cz + dz);
                        total += wx * wy * wz * field[index];
                    }
                }
            }
        }
    }
    total
}

/// First positive-to-negative zero crossing of the dense field along each ray.
#[cube(launch)]
pub fn raycast(
    params: &[f32],
    sdf: &[f32],
    rays: &[f32],
    scalars: &[f32],
    hit_t: &mut [f32],
    hit: &mut [f32],
) {
    let count = extent(params, 15usize);
    let nx = extent(params, 11usize);
    let ny = extent(params, 12usize);
    let nz = extent(params, 13usize);
    let ray = CUBE_POS as usize;
    if ray >= count {
        terminate!();
    }
    let voxel = scalars[0];
    let step = voxel * scalars[1];
    let max_steps = u32::cast_from(scalars[2]) as usize;
    let depth_min = scalars[3];
    let depth_max = scalars[4];
    let ox = rays[ray * 6];
    let oy = rays[ray * 6 + 1];
    let oz = rays[ray * 6 + 2];
    let dx = rays[ray * 6 + 3];
    let dy = rays[ray * 6 + 4];
    let dz = rays[ray * 6 + 5];

    let mut t = depth_min;
    let mut previous_t = depth_min;
    let mut previous_value = 0.0f32;
    let mut has_previous = false;
    let mut steps = 0usize;
    hit_t[ray] = -1.0f32;
    hit[ray] = 0.0f32;
    while steps < max_steps && t <= depth_max {
        let value = sample_trilinear(
            sdf,
            nx,
            ny,
            nz,
            voxel,
            ox + dx * t,
            oy + dy * t,
            oz + dz * t,
            NO_SAMPLE,
        );
        if value > 1.0e29f32 {
            has_previous = false;
        } else if has_previous && previous_value > 0.0f32 && value < 0.0f32 {
            let span = previous_value - value;
            let mut fraction = 0.0f32;
            if span.abs() > 1.0e-30f32 {
                fraction = previous_value / span;
            }
            hit_t[ray] = previous_t + (t - previous_t) * fraction;
            hit[ray] = 1.0f32;
            steps = max_steps;
        } else {
            has_previous = true;
            previous_t = t;
            previous_value = value;
        }
        t += step;
        steps += 1;
    }
}
