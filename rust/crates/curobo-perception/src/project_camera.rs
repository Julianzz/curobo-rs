// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Camera projective TSDF integration.
//!
//! Rust counterpart of the camera kernels in
//! `curobo/_src/perception/mapper/kernel/builder/builder_camera_integrate.py`:
//! `compute_block_keys_only_kernel` (ray-marched block discovery) and
//! `integrate_voxels_kernel` (one thread per voxel, projecting every voxel
//! center into the depth image).
//!
//! Fusion stores the unnormalized pair `[sum(sdf * weight), sum(weight)]` per
//! voxel, exactly as the Python `block_data` channel does. Python keeps that
//! pair in float16; this crate keeps float32, so the stored sums are the
//! float32 arithmetic the Python kernels perform before their float16 store.

use crate::error::MapperResult;
use crate::integrator_tsdf::{FusionParams, VisibleScratch};
use crate::observation::CameraObservationView;
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::{RigidTransform, VoxelGeometry};

/// Borrowed camera frame in the layout the integration kernels consume.
pub(crate) struct CameraFrame<'a> {
    depth: &'a [f32],
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    depth_to_meter: f32,
    transform: RigidTransform,
}

impl<'a> CameraFrame<'a> {
    /// Wraps a validated observation view without copying its depth image.
    pub(crate) fn from_view(view: &CameraObservationView<'a>) -> Self {
        Self {
            depth: view.depth(),
            height: view.height(),
            width: view.width(),
            intrinsics: view.intrinsics(),
            depth_to_meter: view.depth_to_meter(),
            transform: RigidTransform::from_pose(view.pose()),
        }
    }

    /// Stored depth value converted to metres.
    fn sample(&self, index: usize) -> f32 {
        self.depth[index] * self.depth_to_meter
    }
}

/// Allocates every block touched by a ray-marched depth sample.
///
/// Each valid pixel marches from `depth - truncation` (clamped to the minimum
/// depth) toward `depth + truncation` in steps of [`FusionParams::step`],
/// matching `compute_block_keys_only_kernel`. Blocks outside the bounded grid
/// are skipped, and pool exhaustion is counted in the scratch stats instead of
/// aborting the frame, matching Python's allocation-failure counter.
pub(crate) fn allocate_visible_blocks(
    geometry: &VoxelGeometry,
    storage: &mut BlockSparseStorage,
    scratch: &mut VisibleScratch,
    frame: &CameraFrame<'_>,
    params: &FusionParams,
) -> MapperResult<()> {
    let [fx, _, cx, _, fy, cy, _, _, _] = frame.intrinsics;
    let width = frame.width;
    for py in 0..frame.height {
        for px in 0..width {
            let depth = frame.sample(py * width + px);
            if !(depth >= params.depth_min && depth <= params.depth_max) {
                continue;
            }
            let u_norm = (px as f32 + 0.5 - cx) / fx;
            let v_norm = (py as f32 + 0.5 - cy) / fy;
            let z_start = (depth - params.truncation).max(params.depth_min);
            let z_limit = depth + params.truncation + params.step;
            for sample_index in 0..params.num_samples {
                let z_cam = z_start + sample_index as f32 * params.step;
                if z_cam > z_limit {
                    break;
                }
                let point = frame
                    .transform
                    .to_world([u_norm * z_cam, v_norm * z_cam, z_cam]);
                let Some((key, _local)) = geometry.world_to_block_and_local(point) else {
                    continue;
                };
                scratch.allocate(storage, key)?;
            }
        }
    }
    Ok(())
}

/// Accumulates one observation into every voxel of the visible blocks.
///
/// For each voxel center the kernel keeps a sample when the voxel is in front
/// of the camera (`z_cam > depth_min`), projects inside the image, the stored
/// depth is inside the configured depth range, and `depth - z_cam` is at or
/// beyond `-truncation`. The truncated signed distance is multiplied by the
/// observation weight and the pixel-coverage factor `max((fx*V/z)*(fy*V/z), 1)`,
/// and `updated` counts the voxels that received weight.
pub(crate) fn fuse_visible_blocks(
    geometry: &VoxelGeometry,
    storage: &mut BlockSparseStorage,
    visible: &[u32],
    frame: &CameraFrame<'_>,
    params: &FusionParams,
    updated: &mut u32,
) -> MapperResult<()> {
    let [fx, _, cx, _, fy, cy, _, _, _] = frame.intrinsics;
    let width = frame.width as i32;
    let height = frame.height as i32;
    for &pool_idx in visible {
        let key = storage.block_coords(pool_idx)?;
        let voxels = storage.voxels_mut(pool_idx)?;
        for (local, voxel) in voxels.iter_mut().enumerate() {
            let camera = frame
                .transform
                .to_local(geometry.block_local_to_world(key, local));
            let z_cam = camera[2];
            if z_cam <= params.depth_min {
                continue;
            }
            let u = fx * camera[0] / z_cam + cx;
            let v = fy * camera[1] / z_cam + cy;
            let px = u as i32;
            let py = v as i32;
            if px < 0 || py < 0 || px >= width || py >= height {
                continue;
            }
            let depth = frame.sample(py as usize * frame.width + px as usize);
            if !(depth >= params.depth_min && depth <= params.depth_max) {
                continue;
            }
            let sdf = depth - z_cam;
            if sdf < -params.truncation {
                continue;
            }
            let sdf = sdf.min(params.truncation);
            let coverage = (fx * params.voxel_size / z_cam) * (fy * params.voxel_size / z_cam);
            let weight = crate::integrator_tsdf::tsdf_observation_weight() * coverage.max(1.0);
            voxel[0] += sdf * weight;
            voxel[1] += weight;
            *updated += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observation::CameraObservationView;
    use crate::storage::{BlockSparseStorage, StorageConfig};

    fn storage() -> BlockSparseStorage {
        let mut config = StorageConfig::new([16, 16, 16]);
        config.voxel_size = 0.1;
        config.block_size = 4;
        config.truncation_distance = 0.2;
        config.max_blocks = 64;
        BlockSparseStorage::new(config).expect("valid config")
    }

    #[test]
    fn an_all_zero_depth_image_allocates_no_blocks() {
        let mut storage = storage();
        let config = *storage.config();
        let geometry = VoxelGeometry::from_config(&config);
        let mut scratch = VisibleScratch::new(config.max_blocks, 64);
        scratch.begin_frame();
        let depth = [0.0_f32; 256];
        let view = CameraObservationView::new(
            &depth,
            16,
            16,
            [10.0, 0.0, 8.0, 0.0, 10.0, 8.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            1.0,
        )
        .expect("valid view");
        let params = FusionParams::new(&config, 0.1, 2.0);
        let frame = CameraFrame::from_view(&view);
        allocate_visible_blocks(&geometry, &mut storage, &mut scratch, &frame, &params)
            .expect("frame");
        assert_eq!(scratch.visible_len(), 0);
        assert_eq!(storage.active_blocks(), 0);
    }
}
