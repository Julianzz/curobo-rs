// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host references of the mapper kernels, mirroring
//! `curobo/_src/perception/mapper/kernel/*.py`, `esdf/kernel/wp_jfa.py`, and
//! `marching_cubes/kernel/wp_mc_filter.py`.
//!
//! Every reference here works on the flat `f32` bindings the backend contract
//! defines and reproduces the rule documented on its kernel. Where
//! `curobo-perception` carries the same rule the conformance suite compares this
//! reference with that crate, so the crate stays the second oracle.

use std::f32::consts::{PI, TAU};

use curobo_gpu::{GpuError, KernelContext};
use curobo_perception::{MC_CORNER_OFFSETS, MC_EDGE_PARALLEL_EPSILON};

use super::{extents, read_vec, scalars, write_vec};
use crate::catalog::KernelParams;
use crate::mapper::{
    HASH_ENTRY_WORDS, MC_COUNT_OFFSET, MC_EDGE_OFFSET, MC_TABLE_WORDS, MC_TRIANGLES_MAX,
    MC_VERTICES_PER_TRIANGLE,
};

/// 32-bit wrapping spatial hash of one block coordinate.
///
/// The CPU table mixes in 64 bits; WGSL has no 64-bit integer, so this portable
/// form wraps at 32 bits and the device computes the same value. The slot index
/// is an internal detail of one route; the allocation contract is not.
pub(crate) fn device_hash(coords: [i32; 3], capacity: u32) -> u32 {
    let mixed = (coords[0] as u32).wrapping_mul(curobo_perception::HASH_PRIME_X as u32)
        ^ (coords[1] as u32).wrapping_mul(curobo_perception::HASH_PRIME_Y as u32)
        ^ (coords[2] as u32).wrapping_mul(curobo_perception::HASH_PRIME_Z as u32);
    mixed % capacity
}

/// Rotation of `vector` by `q`, the arithmetic of
/// `curobo_perception`'s `rotate_quaternion`.
fn rotate(w: f32, x: f32, y: f32, z: f32, vector: [f32; 3]) -> [f32; 3] {
    let [vx, vy, vz] = vector;
    let cross = [
        2.0 * (y * vz - z * vy),
        2.0 * (z * vx - x * vz),
        2.0 * (x * vy - y * vx),
    ];
    [
        vx + w * cross[0] + y * cross[2] - z * cross[1],
        vy + w * cross[1] + z * cross[0] - x * cross[2],
        vz + w * cross[2] + x * cross[1] - y * cross[0],
    ]
}

/// Maps a world point into a sensor frame whose pose is `[x, y, z, qw, qx, qy, qz]`.
fn to_local(pose: [f32; 7], world: [f32; 3]) -> [f32; 3] {
    rotate(
        pose[3],
        -pose[4],
        -pose[5],
        -pose[6],
        [world[0] - pose[0], world[1] - pose[1], world[2] - pose[2]],
    )
}

fn invalid(context: &KernelContext<'_>, reason: &'static str) -> GpuError {
    GpuError::InvalidKernel {
        key: context.key(),
        reason,
    }
}

fn grid_shape(params: KernelParams) -> [usize; 3] {
    [params.width, params.height, params.depth]
}

/// Slot and collision depth of every block key.
pub fn hash_probe(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    if params.capacity == 0 {
        return Err(invalid(context, "the hash capacity is zero"));
    }
    let blocks = read_vec(context, 1, params.blocks * 3)?;
    let mut slot = vec![0.0f32; params.blocks];
    let mut depth = vec![0.0f32; params.blocks];
    let capacity = u32::try_from(params.capacity).unwrap_or(u32::MAX);
    let mut seen: Vec<u32> = Vec::with_capacity(params.blocks);
    for index in 0..params.blocks {
        let coords = key_at(&blocks, index);
        let slot_index = device_hash(coords, capacity);
        slot[index] = slot_index as f32;
        depth[index] = seen.iter().filter(|&&value| value == slot_index).count() as f32;
        seen.push(slot_index);
    }
    write_vec(context, 2, &slot)?;
    write_vec(context, 3, &depth)
}

fn key_at(blocks: &[f32], index: usize) -> [i32; 3] {
    [
        blocks[index * 3] as i32,
        blocks[index * 3 + 1] as i32,
        blocks[index * 3 + 2] as i32,
    ]
}

/// Deterministic block-table allocation with linear probing and pool reuse.
///
/// One writer owns the table: probe order decides the pool index, so a parallel
/// claim would make the indices order-dependent and break the CPU table's
/// contract. `pool_capacity` bounds the pool; a key that finds no pool index or
/// no vacant slot is reported in `stats` instead of being written.
pub fn hash_allocate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    if params.capacity == 0 {
        return Err(invalid(context, "the hash capacity is zero"));
    }
    let blocks = read_vec(context, 1, params.blocks * 3)?;
    let pool_capacity = scalars(context, 2)?[0];
    let capacity = params.capacity;
    let mut entries = vec![0.0f32; capacity * HASH_ENTRY_WORDS];
    for slot in 0..capacity {
        entries[slot * HASH_ENTRY_WORDS + 3] = -1.0;
    }
    let mut pool = vec![-1.0f32; params.blocks];
    let mut reused = vec![0.0f32; params.blocks];
    let mut allocated = 0usize;
    let mut pool_failures = 0usize;
    let mut table_failures = 0usize;
    let mut reuse_count = 0usize;

    for index in 0..params.blocks {
        let key = key_at(&blocks, index);
        let start = device_hash(key, u32::try_from(capacity).unwrap_or(u32::MAX)) as usize;
        let mut existing = None;
        let mut vacant = None;
        for probe in 0..capacity {
            let slot = (start + probe) % capacity;
            let base = slot * HASH_ENTRY_WORDS;
            let pool_idx = entries[base + 3];
            if pool_idx < 0.0 {
                vacant = Some(slot);
                break;
            }
            let matches = entries[base] as i32 == key[0]
                && entries[base + 1] as i32 == key[1]
                && entries[base + 2] as i32 == key[2];
            if matches {
                existing = Some(pool_idx);
                break;
            }
        }
        if let Some(pool_idx) = existing {
            pool[index] = pool_idx;
            reused[index] = 1.0;
            reuse_count += 1;
            continue;
        }
        let Some(slot) = vacant else {
            table_failures += 1;
            continue;
        };
        if allocated as f32 >= pool_capacity {
            pool_failures += 1;
            continue;
        }
        let base = slot * HASH_ENTRY_WORDS;
        entries[base] = key[0] as f32;
        entries[base + 1] = key[1] as f32;
        entries[base + 2] = key[2] as f32;
        entries[base + 3] = allocated as f32;
        pool[index] = allocated as f32;
        allocated += 1;
    }

    write_vec(context, 3, &pool)?;
    write_vec(context, 4, &reused)?;
    write_vec(context, 5, &entries)?;
    write_vec(
        context,
        6,
        &[
            allocated as f32,
            pool_failures as f32,
            table_failures as f32,
            reuse_count as f32,
        ],
    )
}

/// One camera frame fused into per-voxel TSDF sums (`wp_tsdf_integrate`).
///
/// The rule is `curobo_perception::project_camera::fuse_visible_blocks`: a voxel
/// centre is mapped into the camera frame, projected with the pinhole
/// intrinsics, gated on the depth range, truncated, weighted by the camera
/// coverage factor, and accumulated.
pub fn tsdf_integrate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let (width, height) = (params.width, params.height);
    let positions = read_vec(context, 1, voxels * 3)?;
    let depth = read_vec(context, 2, width * height)?;
    let intrinsics = read_vec(context, 3, 9)?;
    let pose = read_vec(context, 4, 7)?;
    let values = scalars(context, 5)?.to_vec();
    let [
        truncation,
        depth_min,
        depth_max,
        voxel_size,
        observation_weight,
    ] = [values[0], values[1], values[2], values[3], values[4]];
    let (fx, cx, fy, cy) = (intrinsics[0], intrinsics[2], intrinsics[4], intrinsics[5]);
    let camera = [
        pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], pose[6],
    ];

    let mut sdf_sum = vec![0.0f32; voxels];
    let mut weight = vec![0.0f32; voxels];
    for voxel in 0..voxels {
        let world = [
            positions[voxel * 3],
            positions[voxel * 3 + 1],
            positions[voxel * 3 + 2],
        ];
        let local = to_local(camera, world);
        let z_cam = local[2];
        if z_cam <= depth_min {
            continue;
        }
        let u = fx * local[0] / z_cam + cx;
        let v = fy * local[1] / z_cam + cy;
        let px = u as i32;
        let py = v as i32;
        if px < 0 || py < 0 || px >= width as i32 || py >= height as i32 {
            continue;
        }
        let sample = depth[py as usize * width + px as usize];
        if !(depth_min..=depth_max).contains(&sample) {
            continue;
        }
        let mut sdf = sample - z_cam;
        if sdf < -truncation {
            continue;
        }
        sdf = sdf.min(truncation);
        let coverage = (fx * voxel_size / z_cam) * (fy * voxel_size / z_cam);
        let observation = observation_weight * coverage.max(1.0);
        sdf_sum[voxel] = sdf * observation;
        weight[voxel] = observation;
    }
    write_vec(context, 6, &sdf_sum)?;
    write_vec(context, 7, &weight)
}

/// Reference direction of the ray through one LiDAR pixel.
fn pixel_ray(px: i32, py: i32, elevation: [f32; 2], width: usize, height: usize) -> [f32; 3] {
    let azimuth = px as f32 * TAU / width as f32 - PI;
    let elevation = if height > 1 {
        elevation[1] - py as f32 * (elevation[1] - elevation[0]) / (height - 1) as f32
    } else {
        elevation[0]
    };
    let cos_elevation = elevation.cos();
    [
        azimuth.cos() * cos_elevation,
        azimuth.sin() * cos_elevation,
        elevation.sin(),
    ]
}
/// Geometry and acceptance tolerances for one LiDAR ray sample.
struct LidarSample {
    point: [f32; 3],
    valid_range: [f32; 2],
    elevation: [f32; 2],
    tolerances: [f32; 2],
}

fn lidar_interpolate(
    range: &[f32],
    width: usize,
    height: usize,
    u_float: f32,
    v_float: f32,
    sample: LidarSample,
) -> Option<f32> {
    let valid = |value: f32| {
        value > 0.0 && (sample.valid_range[0]..=sample.valid_range[1]).contains(&value)
    };
    if height > 1 {
        let mut u0 = u_float.floor() as i32;
        let v0 = v_float.floor() as i32;
        if v0 >= 0 && v0 < height as i32 - 1 {
            if u0 < 0 {
                u0 += width as i32;
            }
            if u0 >= width as i32 {
                u0 -= width as i32;
            }
            let u1 = if u0 + 1 >= width as i32 { 0 } else { u0 + 1 };
            let v1 = v0 + 1;
            let row0 = v0 as usize * width;
            let row1 = v1 as usize * width;
            let d00 = range[row0 + u0 as usize];
            let d01 = range[row0 + u1 as usize];
            let d10 = range[row1 + u0 as usize];
            let d11 = range[row1 + u1 as usize];
            if valid(d00) && valid(d01) && valid(d10) && valid(d11) {
                let fu = u_float - u_float.floor();
                let fv = v_float - v_float.floor();
                let top = d00 * (1.0 - fu) + d01 * fu;
                let bottom = d10 * (1.0 - fu) + d11 * fu;
                let bilinear = top * (1.0 - fv) + bottom * fv;
                let max_difference = (d00 - bilinear)
                    .abs()
                    .max((d01 - bilinear).abs())
                    .max((d10 - bilinear).abs())
                    .max((d11 - bilinear).abs());
                if max_difference <= sample.tolerances[0] {
                    return Some(bilinear);
                }
            }
        }
    }
    let mut u_near = (u_float + 0.5).floor() as i32;
    if u_near >= width as i32 {
        u_near -= width as i32;
    }
    if u_near < 0 {
        u_near += width as i32;
    }
    let v_near = if height == 1 {
        0
    } else {
        let v = (v_float + 0.5).floor() as i32;
        if v < 0 || v >= height as i32 {
            return None;
        }
        v
    };
    let surface_range = range[v_near as usize * width + u_near as usize];
    if !valid(surface_range) {
        return None;
    }
    let ray = pixel_ray(u_near, v_near, sample.elevation, width, height);
    let projection = sample.point[0] * ray[0] + sample.point[1] * ray[1] + sample.point[2] * ray[2];
    let offset = [
        sample.point[0] - ray[0] * projection,
        sample.point[1] - ray[1] * projection,
        sample.point[2] - ray[2] * projection,
    ];
    let distance_to_ray =
        (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
    if distance_to_ray > sample.tolerances[1] {
        return None;
    }
    Some(surface_range)
}

/// One LiDAR range image fused into per-voxel TSDF sums.
pub fn lidar_integrate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let (width, height) = (params.width, params.height);
    let positions = read_vec(context, 1, voxels * 3)?;
    let range = read_vec(context, 2, width * height)?;
    let pose = read_vec(context, 3, 7)?;
    let values = scalars(context, 4)?.to_vec();
    let truncation = values[0];
    let valid_range = [values[1], values[2]];
    let elevation = [values[3], values[4]];
    let tolerances = [values[5], values[6]];
    let observation_weight = values[7];
    let sensor = [
        pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], pose[6],
    ];

    let mut sdf_sum = vec![0.0f32; voxels];
    let mut weight = vec![0.0f32; voxels];
    for voxel in 0..voxels {
        let world = [
            positions[voxel * 3],
            positions[voxel * 3 + 1],
            positions[voxel * 3 + 2],
        ];
        let point = to_local(sensor, world);
        let distance = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
        if distance < valid_range[0] || distance > valid_range[1] {
            continue;
        }
        let horizontal = (point[0] * point[0] + point[1] * point[1]).sqrt();
        let angle = point[2].atan2(horizontal);
        let v_float = if height == 1 {
            0.0
        } else {
            if angle < elevation[0] || angle > elevation[1] {
                continue;
            }
            (elevation[1] - angle) * ((height - 1) as f32) / (elevation[1] - elevation[0])
        };
        let azimuth = point[1].atan2(point[0]);
        let mut u_float = (azimuth + PI) * (width as f32 / TAU);
        if u_float >= width as f32 {
            u_float -= width as f32;
        }
        if u_float < 0.0 {
            u_float += width as f32;
        }
        let Some(surface) = lidar_interpolate(
            &range,
            width,
            height,
            u_float,
            v_float,
            LidarSample {
                point,
                valid_range,
                elevation,
                tolerances,
            },
        ) else {
            continue;
        };
        let mut sdf = surface - distance;
        if sdf < -truncation {
            continue;
        }
        sdf = sdf.min(truncation);
        sdf_sum[voxel] = sdf * observation_weight;
        weight[voxel] = observation_weight;
    }
    write_vec(context, 5, &sdf_sum)?;
    write_vec(context, 6, &weight)
}

/// Seeds a site at every observed voxel inside the truncation band.
pub fn esdf_site_init(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let sdf = read_vec(context, 1, voxels)?;
    let weight = read_vec(context, 2, voxels)?;
    let values = scalars(context, 3)?.to_vec();
    let (minimum_weight, band) = (values[0], values[1]);
    let shape = grid_shape(params);
    let mut site = vec![0.0f32; voxels * 4];
    for index in 0..voxels {
        if weight[index] < minimum_weight || sdf[index].abs() > band {
            continue;
        }
        let (x, y, z) = coords_of(index, shape);
        site[index * 4] = x as f32;
        site[index * 4 + 1] = y as f32;
        site[index * 4 + 2] = z as f32;
        site[index * 4 + 3] = 1.0;
    }
    write_vec(context, 4, &site)
}

fn coords_of(index: usize, shape: [usize; 3]) -> (usize, usize, usize) {
    let z = index % shape[2];
    let y = (index / shape[2]) % shape[1];
    let x = index / (shape[2] * shape[1]);
    (x, y, z)
}

fn site_at(site: &[f32], index: usize) -> Option<[i32; 3]> {
    if site[index * 4 + 3] <= 0.5 {
        return None;
    }
    Some([
        site[index * 4] as i32,
        site[index * 4 + 1] as i32,
        site[index * 4 + 2] as i32,
    ])
}

fn voxel_distance(centre: [i32; 3], site: [i32; 3]) -> f32 {
    let dx = centre[0] - site[0];
    let dy = centre[1] - site[1];
    let dz = centre[2] - site[2];
    (dx * dx + dy * dy + dz * dz) as f32
}

/// One jump-flooding pass over the 18-connected neighbourhood at `step`.
pub fn esdf_jfa_pass(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let site = read_vec(context, 1, voxels * 4)?;
    let step = scalars(context, 2)?[0] as i32;
    let shape = grid_shape(params);
    let mut out = vec![0.0f32; voxels * 4];
    for index in 0..voxels {
        let (x, y, z) = coords_of(index, shape);
        let centre = [x as i32, y as i32, z as i32];
        let mut best = site_at(&site, index);
        let mut best_distance = best.map_or(f32::INFINITY, |found| voxel_distance(centre, found));
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if (dx == 0 && dy == 0 && dz == 0) || (dx != 0 && dy != 0 && dz != 0) {
                        continue;
                    }
                    let next = [
                        centre[0] + dx * step,
                        centre[1] + dy * step,
                        centre[2] + dz * step,
                    ];
                    let (Ok(next_x), Ok(next_y), Ok(next_z)) = (
                        usize::try_from(next[0]),
                        usize::try_from(next[1]),
                        usize::try_from(next[2]),
                    ) else {
                        continue;
                    };
                    if next_x >= shape[0] || next_y >= shape[1] || next_z >= shape[2] {
                        continue;
                    }
                    let next_index = (next_x * shape[1] + next_y) * shape[2] + next_z;
                    let Some(candidate) = site_at(&site, next_index) else {
                        continue;
                    };
                    let distance = voxel_distance(centre, candidate);
                    if distance < best_distance {
                        best_distance = distance;
                        best = Some(candidate);
                    }
                }
            }
        }
        if let Some(found) = best {
            out[index * 4] = found[0] as f32;
            out[index * 4 + 1] = found[1] as f32;
            out[index * 4 + 2] = found[2] as f32;
            out[index * 4 + 3] = 1.0;
        }
    }
    write_vec(context, 3, &out)
}

/// Distance to the propagated site, signed by the query-local TSDF.
pub fn esdf_resolve(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let site = read_vec(context, 1, voxels * 4)?;
    let sdf = read_vec(context, 2, voxels)?;
    let values = scalars(context, 3)?.to_vec();
    let (voxel_size, limit, unobserved) = (values[0], values[1], values[2]);
    let shape = grid_shape(params);
    let mut distance = vec![0.0f32; voxels];
    for index in 0..voxels {
        let Some(found) = site_at(&site, index) else {
            distance[index] = unobserved;
            continue;
        };
        let (x, y, z) = coords_of(index, shape);
        let delta = [
            x as f32 - found[0] as f32,
            y as f32 - found[1] as f32,
            z as f32 - found[2] as f32,
        ];
        let magnitude =
            (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt() * voxel_size;
        let sample = sdf[index];
        distance[index] = if sample > limit {
            magnitude
        } else if sample < 0.0 {
            -magnitude
        } else {
            magnitude
        };
    }
    write_vec(context, 4, &distance)
}

/// One separable `[1, 2, 1]` pass along `axis` of the field.
pub fn esdf_smooth_axis(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let voxels = params.voxels;
    let field = read_vec(context, 1, voxels)?;
    let weight = read_vec(context, 2, voxels)?;
    let values = scalars(context, 3)?.to_vec();
    let (axis, minimum_weight, masked, limit) =
        (values[0] as usize, values[1], values[2] > 0.5, values[3]);
    let shape = grid_shape(params);
    let Some(stride) = axis
        .saturating_add(1)
        .le(&3)
        .then(|| shape[axis + 1..].iter().product::<usize>())
    else {
        return Err(invalid(context, "the smoothing axis is outside the grid"));
    };
    let mut out = vec![0.0f32; voxels];
    for index in 0..voxels {
        if masked && weight[index] < minimum_weight {
            out[index] = field[index];
            continue;
        }
        let centre = field[index];
        if !(-limit..=limit).contains(&centre) {
            out[index] = centre;
            continue;
        }
        let mut total = 2.0 * centre;
        let mut count = 2.0f32;
        let mut coord = [0usize; 3];
        coord[2] = index % shape[2];
        coord[1] = (index / shape[2]) % shape[1];
        coord[0] = index / (shape[2] * shape[1]);
        if coord[axis] > 0 {
            let value = field[index - stride];
            if (-limit..limit).contains(&value) {
                total += value;
                count += 1.0;
            }
        }
        if coord[axis] + 1 < shape[axis] {
            let value = field[index + stride];
            if (-limit..limit).contains(&value) {
                total += value;
                count += 1.0;
            }
        }
        out[index] = total / count;
    }
    write_vec(context, 4, &out)
}

/// Order-preserving compaction of the selected entries.
pub fn extract_compact(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    if params.voxels > crate::catalog::COMPACT_CAPACITY {
        return Err(invalid(
            context,
            "the selection is wider than the compaction scan",
        ));
    }
    let flags = read_vec(context, 1, params.voxels)?;
    let mut indices = vec![0.0f32; crate::catalog::COMPACT_CAPACITY];
    let mut total = 0usize;
    for (index, &flag) in flags.iter().enumerate() {
        if flag > 0.5 {
            indices[total] = index as f32;
            total += 1;
        }
    }
    write_vec(context, 2, &indices)?;
    write_vec(context, 3, &[total as f32])
}

fn cube_corner_positions(positions: &[f32], corner: [i32; 3], shape: [usize; 3]) -> [f32; 3] {
    let (Ok(x), Ok(y), Ok(z)) = (
        usize::try_from(corner[0]),
        usize::try_from(corner[1]),
        usize::try_from(corner[2]),
    ) else {
        return [f32::NAN; 3];
    };
    let index = (x * shape[1] + y) * shape[2] + z;
    [
        positions[index * 3],
        positions[index * 3 + 1],
        positions[index * 3 + 2],
    ]
}

fn table_at(tables: &[f32], index: usize) -> usize {
    tables[index] as usize
}

/// Marching-cubes isosurface of one dense cube lattice.
///
/// A cube is a surface cube when all eight corners are observed, the corner SDFs
/// straddle the isosurface, and — when `band` is positive — at least one corner
/// lies inside that band. Triangles are emitted in lookup-table order with the
/// `e0, e2, e1` winding of `extract_mesh_block`.
pub fn marching_cubes(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let shape = grid_shape(params);
    if shape.iter().any(|&axis| axis < 2) {
        return Err(invalid(
            context,
            "the cube lattice needs two corners per axis",
        ));
    }
    let corner_count = shape[0] * shape[1] * shape[2];
    let cubes = params.voxels;
    let positions = read_vec(context, 1, corner_count * 3)?;
    let sdf = read_vec(context, 2, corner_count)?;
    let observed = read_vec(context, 3, corner_count)?;
    let tables = read_vec(context, 4, crate::mapper::MC_TABLE_LEN)?;
    let values = scalars(context, 5)?.to_vec();
    let band = values[0];
    let cube_shape = [shape[0] - 1, shape[1] - 1, shape[2] - 1];
    let mut counts = vec![0.0f32; cubes];
    let mut triangles = vec![0.0f32; cubes * MC_TRIANGLES_MAX * MC_VERTICES_PER_TRIANGLE * 3];

    for (cube, count_slot) in counts.iter_mut().enumerate() {
        let x = cube % cube_shape[0];
        let y = (cube / cube_shape[0]) % cube_shape[1];
        let z = cube / (cube_shape[0] * cube_shape[1]);
        let local = [x as i32, y as i32, z as i32];
        let mut corners = [[0.0f32; 3]; 8];
        let mut values_at = [0.0f32; 8];
        let mut complete = true;
        for (slot, offset) in MC_CORNER_OFFSETS.iter().enumerate() {
            let corner = [
                local[0] + offset[0],
                local[1] + offset[1],
                local[2] + offset[2],
            ];
            let (Ok(cx), Ok(cy), Ok(cz)) = (
                usize::try_from(corner[0]),
                usize::try_from(corner[1]),
                usize::try_from(corner[2]),
            ) else {
                complete = false;
                break;
            };
            let index = (cx * shape[1] + cy) * shape[2] + cz;
            if observed[index] <= 0.5 {
                complete = false;
                break;
            }
            values_at[slot] = sdf[index];
            corners[slot] = cube_corner_positions(&positions, corner, shape);
        }
        if !complete {
            continue;
        }
        let has_positive = values_at.iter().any(|&value| value > 0.0);
        let has_negative = values_at.iter().any(|&value| value < 0.0);
        if !(has_positive && has_negative) {
            continue;
        }
        if band > 0.0 && !values_at.iter().any(|&value| value.abs() < band) {
            continue;
        }
        let mut config = 0usize;
        for (bit, &value) in values_at.iter().enumerate() {
            if value < 0.0 {
                config |= 1 << bit;
            }
        }
        let triangle_count = table_at(&tables, MC_COUNT_OFFSET + config);
        *count_slot = triangle_count as f32;
        for triangle in 0..MC_TRIANGLES_MAX {
            let base = config * MC_TABLE_WORDS + triangle * 3;
            if tables[base] < 0.0 {
                break;
            }
            let edges = [
                table_at(&tables, base),
                table_at(&tables, base + 1),
                table_at(&tables, base + 2),
            ];
            for (slot, &edge) in [edges[0], edges[2], edges[1]].iter().enumerate() {
                let vertex = interpolate_edge(edge, &corners, &values_at, &tables);
                let target =
                    ((cube * MC_TRIANGLES_MAX + triangle) * MC_VERTICES_PER_TRIANGLE + slot) * 3;
                triangles[target] = vertex[0];
                triangles[target + 1] = vertex[1];
                triangles[target + 2] = vertex[2];
            }
        }
    }
    write_vec(context, 7, &counts)?;
    write_vec(context, 8, &triangles)
}

fn interpolate_edge(
    edge: usize,
    corners: &[[f32; 3]; 8],
    sdf: &[f32; 8],
    tables: &[f32],
) -> [f32; 3] {
    let start = table_at(tables, MC_EDGE_OFFSET + edge * 2);
    let end = table_at(tables, MC_EDGE_OFFSET + edge * 2 + 1);
    let p0 = corners[start];
    let p1 = corners[end];
    let s0 = sdf[start];
    let s1 = sdf[end];
    if (s0 - s1).abs() < MC_EDGE_PARALLEL_EPSILON {
        return p0;
    }
    let t = (-s0 / (s1 - s0)).clamp(0.0, 1.0);
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}

fn sample_trilinear(field: &[f32], shape: [usize; 3], voxel: f32, world: [f32; 3]) -> Option<f32> {
    let mut base = [0usize; 3];
    let mut frac = [0.0f32; 3];
    for axis in 0..3 {
        let coordinate = world[axis] / voxel;
        if !coordinate.is_finite() || coordinate < 0.0 {
            return None;
        }
        let floor = coordinate.floor();
        let index = floor as usize;
        if index + 1 >= shape[axis] {
            return None;
        }
        base[axis] = index;
        frac[axis] = coordinate - floor;
    }
    let value = |dx: usize, dy: usize, dz: usize| {
        let index = ((base[0] + dx) * shape[1] + (base[1] + dy)) * shape[2] + base[2] + dz;
        field[index]
    };
    let mut total = 0.0f32;
    for dx in 0..2 {
        for dy in 0..2 {
            for dz in 0..2 {
                let weight = if dx == 1 { frac[0] } else { 1.0 - frac[0] }
                    * if dy == 1 { frac[1] } else { 1.0 - frac[1] }
                    * if dz == 1 { frac[2] } else { 1.0 - frac[2] };
                total += weight * value(dx, dy, dz);
            }
        }
    }
    Some(total)
}

/// First positive-to-negative zero crossing of the dense field along each ray.
pub fn raycast(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let shape = grid_shape(params);
    let count = params.voxels;
    let field = read_vec(context, 1, shape[0] * shape[1] * shape[2])?;
    let rays = read_vec(context, 2, count * 6)?;
    let values = scalars(context, 3)?.to_vec();
    let (voxel, step_scale, max_steps, depth_min, depth_max) = (
        values[0],
        values[1],
        values[2] as usize,
        values[3],
        values[4],
    );
    let step = voxel * step_scale;
    let mut hit_t = vec![-1.0f32; count];
    let mut hit = vec![0.0f32; count];
    for ray in 0..count {
        let origin = [rays[ray * 6], rays[ray * 6 + 1], rays[ray * 6 + 2]];
        let direction = [rays[ray * 6 + 3], rays[ray * 6 + 4], rays[ray * 6 + 5]];
        let mut t = depth_min;
        let mut previous: Option<(f32, f32)> = None;
        for _ in 0..max_steps {
            if t > depth_max {
                break;
            }
            let world = [
                origin[0] + direction[0] * t,
                origin[1] + direction[1] * t,
                origin[2] + direction[2] * t,
            ];
            match sample_trilinear(&field, shape, voxel, world) {
                Some(value) => {
                    if let Some((previous_t, previous_value)) = previous
                        && previous_value > 0.0
                        && value < 0.0
                    {
                        {
                            let span = previous_value - value;
                            let fraction = if span.abs() < f32::EPSILON {
                                0.0
                            } else {
                                previous_value / span
                            };
                            let distance = previous_t + (t - previous_t) * fraction;
                            hit_t[ray] = distance;
                            hit[ray] = 1.0;
                            break;
                        }
                    }
                    previous = Some((t, value));
                }
                None => previous = None,
            }
            t += step;
        }
    }
    write_vec(context, 4, &hit_t)?;
    write_vec(context, 5, &hit)
}
