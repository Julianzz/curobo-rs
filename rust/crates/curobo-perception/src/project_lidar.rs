// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LiDAR range-image TSDF integration.
//!
//! Rust counterpart of the LiDAR kernels in
//! `curobo/_src/perception/mapper/kernel/builder/builder_lidar_integrate.py`:
//! `lidar_compute_block_keys_only_kernel` (ray-marched block discovery) and
//! `lidar_integrate_voxels_kernel` (one thread per voxel, looking the voxel's
//! range up in the range image).
//!
//! Range lookup prefers a bilinear sample at the voxel's (azimuth, elevation)
//! pixel coordinates and falls back to the nearest pixel when a corner is
//! invalid, when the bilinear value disagrees with a corner by more than the
//! configured tolerance, or when the image has a single row. The nearest
//! fallback also rejects voxels farther than the configured distance from the
//! chosen ray, which suppresses interpolating across surface discontinuities.

use std::f32::consts::{PI, TAU};

use crate::error::MapperResult;
use crate::integrator_tsdf::{FusionParams, LidarTolerances, VisibleScratch};
use crate::observation::LidarRangeImage;
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::{RigidTransform, VoxelGeometry};

/// Allocates every block touched by a ray-marched range sample.
///
/// Each valid pixel marches from `range - truncation` (clamped to the sensor's
/// minimum range) toward `range + truncation` in steps of [`FusionParams::step`]
/// along the pixel's ray, matching `lidar_compute_block_keys_only_kernel`.
pub(crate) fn allocate_visible_blocks(
    geometry: &VoxelGeometry,
    storage: &mut BlockSparseStorage,
    scratch: &mut VisibleScratch,
    image: &LidarRangeImage<'_>,
    params: &FusionParams,
) -> MapperResult<()> {
    let width = image.width();
    let height = image.height();
    let [min_range, _max_range] = image.valid_range();
    let [min_elevation, max_elevation] = image.elevation_range();
    let transform = RigidTransform::from_pose(image.pose());
    for py in 0..height {
        for px in 0..width {
            let range = image.range(py * width + px);
            if !image.range_valid(range) {
                continue;
            }
            let ray = pixel_ray(
                px as i32,
                py as i32,
                min_elevation,
                max_elevation,
                width,
                height,
            );
            let start = (range - params.truncation).max(min_range);
            let limit = range + params.truncation + params.step;
            for sample_index in 0..params.num_samples {
                let distance = start + sample_index as f32 * params.step;
                if distance > limit {
                    break;
                }
                let point =
                    transform.to_world([ray[0] * distance, ray[1] * distance, ray[2] * distance]);
                let Some((key, _local)) = geometry.world_to_block_and_local(point) else {
                    continue;
                };
                scratch.allocate(storage, key)?;
            }
        }
    }
    Ok(())
}

/// Accumulates one range image into every voxel of the visible blocks.
pub(crate) fn fuse_visible_blocks(
    geometry: &VoxelGeometry,
    storage: &mut BlockSparseStorage,
    visible: &[u32],
    image: &LidarRangeImage<'_>,
    tolerances: &LidarTolerances,
    params: &FusionParams,
    updated: &mut u32,
) -> MapperResult<()> {
    let width = image.width();
    let height = image.height();
    let [min_range, max_range] = image.valid_range();
    let [min_elevation, max_elevation] = image.elevation_range();
    let transform = RigidTransform::from_pose(image.pose());
    for &pool_idx in visible {
        let key = storage.block_coords(pool_idx)?;
        let voxels = storage.voxels_mut(pool_idx)?;
        for (local, voxel) in voxels.iter_mut().enumerate() {
            let point = transform.to_local(geometry.block_local_to_world(key, local));
            let distance = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            if distance < min_range || distance > max_range {
                continue;
            }
            let horizontal = (point[0] * point[0] + point[1] * point[1]).sqrt();
            let elevation = point[2].atan2(horizontal);
            let v_float = if height == 1 {
                0.0
            } else {
                if elevation < min_elevation || elevation > max_elevation {
                    continue;
                }
                (max_elevation - elevation) * ((height - 1) as f32)
                    / (max_elevation - min_elevation)
            };
            let azimuth = point[1].atan2(point[0]);
            let mut u_float = (azimuth + PI) * (width as f32 / TAU);
            if u_float >= width as f32 {
                u_float -= width as f32;
            }
            if u_float < 0.0 {
                u_float += width as f32;
            }
            let Some(surface_range) = interpolate_range(image, u_float, v_float, point, tolerances)
            else {
                continue;
            };
            let sdf = surface_range - distance;
            if sdf < -params.truncation {
                continue;
            }
            let sdf = sdf.min(params.truncation);
            let weight = crate::integrator_tsdf::tsdf_observation_weight();
            voxel[0] += sdf * weight;
            voxel[1] += weight;
            *updated += 1;
        }
    }
    Ok(())
}

/// Direction of the ray through integer pixel `(px, py)` in the sensor frame.
fn pixel_ray(
    px: i32,
    py: i32,
    min_elevation: f32,
    max_elevation: f32,
    width: usize,
    height: usize,
) -> [f32; 3] {
    let azimuth = px as f32 * TAU / width as f32 - PI;
    let elevation = if height > 1 {
        max_elevation - py as f32 * (max_elevation - min_elevation) / (height - 1) as f32
    } else {
        min_elevation
    };
    let cos_elevation = elevation.cos();
    [
        azimuth.cos() * cos_elevation,
        azimuth.sin() * cos_elevation,
        elevation.sin(),
    ]
}

fn interpolate_range(
    image: &LidarRangeImage<'_>,
    u_float: f32,
    v_float: f32,
    point: [f32; 3],
    tolerances: &LidarTolerances,
) -> Option<f32> {
    let width = image.width();
    let height = image.height();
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
            let d00 = image.range(row0 + u0 as usize);
            let d01 = image.range(row0 + u1 as usize);
            let d10 = image.range(row1 + u0 as usize);
            let d11 = image.range(row1 + u1 as usize);
            if image.range_valid(d00)
                && image.range_valid(d01)
                && image.range_valid(d10)
                && image.range_valid(d11)
            {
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
                if max_difference <= tolerances.linear_max_difference {
                    return Some(bilinear);
                }
            }
        }
    }
    nearest_range(image, u_float, v_float, point, tolerances)
}

fn nearest_range(
    image: &LidarRangeImage<'_>,
    u_float: f32,
    v_float: f32,
    point: [f32; 3],
    tolerances: &LidarTolerances,
) -> Option<f32> {
    let width = image.width();
    let height = image.height();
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
    let surface_range = image.range(v_near as usize * width + u_near as usize);
    if !image.range_valid(surface_range) {
        return None;
    }
    let [min_elevation, max_elevation] = image.elevation_range();
    let ray = pixel_ray(u_near, v_near, min_elevation, max_elevation, width, height);
    let projection = point[0] * ray[0] + point[1] * ray[1] + point[2] * ray[2];
    let offset = [
        point[0] - ray[0] * projection,
        point[1] - ray[1] * projection,
        point[2] - ray[2] * projection,
    ];
    let distance_to_ray =
        (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
    if distance_to_ray > tolerances.nearest_max_distance_to_ray {
        return None;
    }
    Some(surface_range)
}
