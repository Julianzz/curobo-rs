// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Combined SDF sampling and raycasting over block-sparse storage.
//!
//! Rust counterpart of the sampler and raycast helpers in
//! `curobo/_src/perception/mapper/kernel/builder/builder_raycast.py`
//! (`sample_voxel`, `sample_tsdf`, `sample_tsdf_trilinear`,
//! `sample_tsdf_trilinear_observed`, `compute_gradient`, `refine_hit_bisection`,
//! `ray_block_exit_t`, `raycast_block_sparse_kernel`).
//!
//! Every sample combines the dynamic channel (normalized when its weight reaches
//! `minimum_tsdf_weight`) and the optional static channel (`min()` of the two,
//! `+inf` meaning unscanned), exactly like the Python combined sampler. Distances
//! are metres and the bounded grid is center-origin.

use crate::error::{PerceptionError, Result};
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::{RigidTransform, VoxelGeometry};

/// "No SDF here" sentinel returned by the Python samplers (`_SDF_INFINITY`).
pub const SDF_INFINITY: f32 = 1.0e10;
/// Ray-march step as a fraction of one voxel (`MIN_STEP_SCALE`).
pub const RAYCAST_STEP_SCALE: f32 = 0.5;
/// Ray-march iteration cap, matching the Python `max_iterations`.
pub const RAYCAST_MAX_STEPS: u32 = 10_000;
/// Secant/bisection refinement iterations for one hit (`HIT_REFINE_ITERATIONS`).
pub const HIT_REFINE_ITERATIONS: u32 = 10;

/// One combined SDF sample.
///
/// `support` is `0.0` or `1.0` for voxel, nearest, and raycast-trilinear
/// samples, and the observed fraction in `(0, 1]` for
/// [`TsdfSampler::sample_observed`]. `is_valid` follows the Python `>= 0.5`
/// gate; `is_observed` is the stricter `sample_observed` gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfSample {
    /// Combined signed distance in metres, [`SDF_INFINITY`] when invalid.
    pub sdf: f32,
    /// Observed support in `[0, 1]`.
    pub support: f32,
}

impl SdfSample {
    /// The invalid sample every sampler returns for unobserved geometry.
    pub const INVALID: Self = Self {
        sdf: SDF_INFINITY,
        support: 0.0,
    };
    /// Returns true when at least half the support is observed.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.support >= 0.5
    }

    /// Returns true when any support is observed.
    #[must_use]
    pub fn is_observed(&self) -> bool {
        self.support > 0.0
    }
}

impl Default for SdfSample {
    fn default() -> Self {
        Self::INVALID
    }
}

/// First surface hit along one ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Distance along the unit ray direction in metres.
    pub distance: f32,
    /// World position of the zero crossing.
    pub position: [f32; 3],
    /// Unit surface normal from the combined SDF gradient.
    pub normal: [f32; 3],
}

/// One camera's raycast frame and depth gates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelRaycastSettings {
    /// Image height in pixels.
    pub height: usize,
    /// Image width in pixels.
    pub width: usize,
    /// Row-major `[fx, 0, cx, 0, fy, cy, 0, 0, 1]` intrinsics.
    pub intrinsics: [f32; 9],
    /// Camera-to-world pose as `[x, y, z, qw, qx, qy, qz]`.
    pub pose: [f32; 7],
    /// Nearest ray distance in metres.
    pub depth_minimum_distance: f32,
    /// Farthest ray distance in metres.
    pub depth_maximum_distance: f32,
}

impl PixelRaycastSettings {
    fn validate(&self) -> Result<()> {
        if self.height == 0 || self.width == 0 {
            return Err(PerceptionError::InvalidImageSize);
        }
        let [fx, _, cx, _, fy, cy, _, _, _] = self.intrinsics;
        let finite_intrinsics = [fx, fy, cx, cy].into_iter().all(|value| value.is_finite());
        if !finite_intrinsics || fx <= 0.0 || fy <= 0.0 {
            return Err(PerceptionError::InvalidIntrinsics);
        }
        let [tx, ty, tz, qw, qx, qy, qz] = self.pose;
        let quaternion_norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        if [tx, ty, tz, qw, qx, qy, qz]
            .into_iter()
            .any(|value| !value.is_finite())
            || quaternion_norm <= 0.0
        {
            return Err(PerceptionError::InvalidPose);
        }
        let min = self.depth_minimum_distance;
        let max = self.depth_maximum_distance;
        if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= min {
            return Err(PerceptionError::InvalidDepthRange);
        }
        Ok(())
    }
}

/// Per-pixel raycast results; rows without a hit keep the previous call's
/// contents, so read [`RaycastHits::mask`] and [`RaycastHits::hit_count`].
#[derive(Debug)]
pub struct RaycastBuffers {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    depths: Vec<f32>,
    mask: Vec<u8>,
    hits: u32,
}

impl RaycastBuffers {
    /// Allocates one row per pixel.
    #[must_use]
    pub fn new(pixel_count: usize) -> Self {
        Self {
            positions: vec![[0.0; 3]; pixel_count],
            normals: vec![[0.0; 3]; pixel_count],
            depths: vec![0.0; pixel_count],
            mask: vec![0; pixel_count],
            hits: 0,
        }
    }

    /// Grows the buffers to hold `pixel_count` rows.
    ///
    /// Buffer growth is the only allocation point of the raycast path; call it
    /// once for the largest image and reuse the buffers for every frame.
    pub fn reserve(&mut self, pixel_count: usize) {
        if self.positions.len() < pixel_count {
            self.positions.resize(pixel_count, [0.0; 3]);
            self.normals.resize(pixel_count, [0.0; 3]);
            self.depths.resize(pixel_count, 0.0);
            self.mask.resize(pixel_count, 0);
        }
    }

    /// Borrows the hit rows of a frame with `pixels` pixels.
    #[must_use]
    pub fn view_for(&self, pixels: usize) -> RaycastHits<'_> {
        let pixels = pixels.min(self.mask.len());
        RaycastHits {
            positions: &self.positions[..pixels],
            normals: &self.normals[..pixels],
            depths: &self.depths[..pixels],
            mask: &self.mask[..pixels],
            hits: self.hits,
        }
    }
}

/// Borrowed per-pixel raycast results.
#[derive(Debug, Clone, Copy)]
pub struct RaycastHits<'a> {
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    depths: &'a [f32],
    mask: &'a [u8],
    hits: u32,
}

impl<'a> RaycastHits<'a> {
    /// World hit positions, one row per pixel (zeros where `mask` is zero).
    #[must_use]
    pub fn positions(&self) -> &'a [[f32; 3]] {
        self.positions
    }

    /// Unit surface normals, one row per pixel.
    #[must_use]
    pub fn normals(&self) -> &'a [[f32; 3]] {
        self.normals
    }

    /// Camera-frame z depth of every hit in metres.
    #[must_use]
    pub fn depths(&self) -> &'a [f32] {
        self.depths
    }

    /// Per-pixel hit mask (`1` = hit).
    #[must_use]
    pub fn mask(&self) -> &'a [u8] {
        self.mask
    }

    /// Number of pixels with a hit.
    #[must_use]
    pub fn hit_count(&self) -> u32 {
        self.hits
    }
}

/// Combined SDF sampler and ray caster for one storage instance.
#[derive(Debug)]
pub struct TsdfSampler<'a> {
    storage: &'a BlockSparseStorage,
    geometry: VoxelGeometry,
    minimum_tsdf_weight: f32,
}

impl<'a> TsdfSampler<'a> {
    /// Binds `storage` with the minimum weight a dynamic voxel must reach.
    #[must_use]
    pub fn new(storage: &'a BlockSparseStorage, minimum_tsdf_weight: f32) -> Self {
        Self {
            storage,
            geometry: VoxelGeometry::from_config(storage.config()),
            minimum_tsdf_weight,
        }
    }

    /// Coordinate frame of the bound storage.
    #[must_use]
    pub fn geometry(&self) -> &VoxelGeometry {
        &self.geometry
    }

    /// Samples the combined SDF of one active block voxel.    ///
    /// Mirrors `sample_voxel`: the dynamic value is `sdf_weight / weight` when
    /// `weight >= minimum_tsdf_weight`, the static value participates when it is
    /// below `1e9`, and the result is their minimum.
    #[must_use]
    pub fn sample_pool_voxel(&self, pool_idx: u32, local_index: usize) -> SdfSample {
        let Ok(dynamic) = self.storage.voxels(pool_idx) else {
            return SdfSample::INVALID;
        };
        let Some(&[sdf_weight, weight]) = dynamic.get(local_index) else {
            return SdfSample::INVALID;
        };
        let mut sdf = SDF_INFINITY;
        let mut observed = false;
        if weight >= self.minimum_tsdf_weight {
            sdf = sdf_weight / weight;
            observed = true;
        }
        if let Ok(static_sdf) = self.storage.static_voxels(pool_idx)
            && let Some(&value) = static_sdf.get(local_index)
            && value < 1.0e9
        {
            sdf = sdf.min(value);
            observed = true;
        }
        if observed {
            SdfSample { sdf, support: 1.0 }
        } else {
            SdfSample::INVALID
        }
    }

    /// Samples the combined SDF with nearest-neighbour lookup (`sample_tsdf`).
    #[must_use]
    pub fn sample_nearest(&self, world: [f32; 3]) -> SdfSample {
        let Some((key, local_index)) = self.geometry.world_to_block_and_local(world) else {
            return SdfSample::INVALID;
        };
        let Some(pool_idx) = self.storage.find_block(key) else {
            return SdfSample::INVALID;
        };
        self.sample_pool_voxel(pool_idx, local_index)
    }

    /// Trilinear sample used by raycasting (`sample_tsdf_trilinear`).
    ///
    /// Unknown corners are replaced by `+truncation_distance`; the sample is
    /// valid when at least one corner is observed.
    #[must_use]
    pub fn sample_trilinear(&self, world: [f32; 3]) -> SdfSample {
        let corners = self.trilinear_corners(world);
        let mut valid = 0_u32;
        for corner in &corners.samples {
            if corner.is_valid() {
                valid += 1;
            }
        }
        if valid == 0 {
            return SdfSample::INVALID;
        }
        let fallback = self.storage.config().truncation_distance;
        let mut sdf = 0.0_f32;
        for (weight, corner) in corners.weights.iter().zip(&corners.samples) {
            let value = if corner.is_valid() {
                corner.sdf
            } else {
                fallback
            };
            sdf += weight * value;
        }
        SdfSample { sdf, support: 1.0 }
    }

    /// Trilinear sample over observed corners only (`sample_tsdf_trilinear_observed`).
    ///
    /// `support` is the renormalizing weight sum, so the surface-point extractor
    /// can reject interpolations that lean on unobserved geometry.
    #[must_use]
    pub fn sample_observed(&self, world: [f32; 3]) -> SdfSample {
        let corners = self.trilinear_corners(world);
        let mut support = 0.0_f32;
        let mut sdf = 0.0_f32;
        for (weight, corner) in corners.weights.iter().zip(&corners.samples) {
            if corner.is_valid() {
                let observed = weight * corner.support;
                support += observed;
                sdf += observed * corner.sdf;
            }
        }
        if support <= 0.0 {
            SdfSample::INVALID
        } else {
            SdfSample {
                sdf: sdf / support,
                support: support.min(1.0),
            }
        }
    }

    /// Unit surface normal from the central-difference SDF gradient.
    ///
    /// Returns `[0, 0, 1]` when any stencil sample is unobserved or the gradient
    /// vanishes, matching `compute_gradient`.
    #[must_use]
    pub fn gradient(&self, world: [f32; 3]) -> [f32; 3] {
        let eps = self.geometry.voxel_size();
        let mut values = [0.0_f32; 6];
        for axis in 0..3 {
            for (slot, sign) in [-1.0_f32, 1.0].into_iter().enumerate() {
                let mut probe = world;
                probe[axis] += sign * eps;
                values[axis * 2 + slot] = self.sample_trilinear(probe).sdf;
            }
        }
        if values.iter().any(|&value| value > 1.0e9) {
            return [0.0, 0.0, 1.0];
        }
        let gradient = [
            (values[1] - values[0]) / (2.0 * eps),
            (values[3] - values[2]) / (2.0 * eps),
            (values[5] - values[4]) / (2.0 * eps),
        ];
        let magnitude =
            (gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2])
                .sqrt();
        if magnitude < 1.0e-6 {
            return [0.0, 0.0, 1.0];
        }
        [
            gradient[0] / magnitude,
            gradient[1] / magnitude,
            gradient[2] / magnitude,
        ]
    }

    /// Marches `direction` from `origin` and returns the first positive-to-negative
    /// zero crossing (`raycast_hit_t`).
    ///
    /// Empty regions, unallocated blocks, and rays that never cross return
    /// `None`, so an empty map yields zero hits.
    #[must_use]
    pub fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        depth_minimum_distance: f32,
        depth_maximum_distance: f32,
    ) -> Option<RayHit> {
        let step = self.geometry.voxel_size() * RAYCAST_STEP_SCALE;
        let mut t = depth_minimum_distance;
        let mut previous_sdf = SDF_INFINITY;
        let mut previous_t = depth_minimum_distance;
        let mut cached_key: Option<[i32; 3]> = None;
        let mut cached_allocated = false;
        let mut cached_exit = 0.0_f32;
        for _ in 0..RAYCAST_MAX_STEPS {
            if t > depth_maximum_distance {
                break;
            }
            let position = [
                origin[0] + direction[0] * t,
                origin[1] + direction[1] * t,
                origin[2] + direction[2] * t,
            ];
            let Some((key, _)) = self.geometry.world_to_block_and_local(position) else {
                previous_sdf = SDF_INFINITY;
                t += step;
                continue;
            };
            if cached_key != Some(key) {
                cached_key = Some(key);
                cached_allocated = self.storage.find_block(key).is_some();
                cached_exit = self.block_exit_distance(origin, direction, key);
            }
            if !cached_allocated {
                t = cached_exit + step;
                previous_sdf = SDF_INFINITY;
                continue;
            }
            let sample = self.sample_trilinear(position);
            if !sample.is_valid() {
                t += step;
                continue;
            }
            if previous_sdf < 1.0e9 && previous_sdf > 0.0 && sample.sdf < 0.0 {
                let distance =
                    self.refine_hit(origin, direction, previous_t, t, previous_sdf, sample.sdf);
                let hit_position = [
                    origin[0] + direction[0] * distance,
                    origin[1] + direction[1] * distance,
                    origin[2] + direction[2] * distance,
                ];
                return Some(RayHit {
                    distance,
                    position: hit_position,
                    normal: self.gradient(hit_position),
                });
            }
            previous_sdf = sample.sdf;
            previous_t = t;
            t += step;
        }
        None
    }

    /// Raycasts every pixel of one camera and writes hits into `out`.
    ///
    /// Rows are `py * width + px`; `depths` holds the camera-frame z of each hit
    /// (`hit_t * ray_cam_z` in the Python kernel). `out` is grown once here and
    /// reused afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidImageSize`],
    /// [`PerceptionError::InvalidIntrinsics`], [`PerceptionError::InvalidPose`],
    /// or [`PerceptionError::InvalidDepthRange`] for inputs outside the camera
    /// contract.
    pub fn raycast_pixels<'b>(
        &self,
        settings: &PixelRaycastSettings,
        out: &'b mut RaycastBuffers,
    ) -> Result<RaycastHits<'b>> {
        settings.validate()?;
        let pixels = settings.height * settings.width;
        out.reserve(pixels);
        let transform = RigidTransform::from_pose(settings.pose);
        let camera = transform.to_world([0.0; 3]);
        let [fx, _, cx, _, fy, cy, _, _, _] = settings.intrinsics;
        let mut hits = 0_u32;
        for py in 0..settings.height {
            for px in 0..settings.width {
                let row = py * settings.width + px;
                #[allow(clippy::cast_precision_loss)]
                let raw = [
                    (px as f32 + 0.5 - cx) / fx,
                    (py as f32 + 0.5 - cy) / fy,
                    1.0,
                ];
                let length = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                let ray_camera = [raw[0] / length, raw[1] / length, raw[2] / length];
                let ray_world = transform.rotate(ray_camera);
                match self.raycast(
                    camera,
                    ray_world,
                    settings.depth_minimum_distance,
                    settings.depth_maximum_distance,
                ) {
                    Some(hit) => {
                        out.positions[row] = hit.position;
                        out.normals[row] = hit.normal;
                        out.depths[row] = hit.distance * ray_camera[2];
                        out.mask[row] = 1;
                        hits += 1;
                    }
                    None => {
                        out.positions[row] = [0.0; 3];
                        out.normals[row] = [0.0; 3];
                        out.depths[row] = 0.0;
                        out.mask[row] = 0;
                    }
                }
            }
        }
        out.hits = hits;
        Ok(out.view_for(pixels))
    }

    fn trilinear_corners(&self, world: [f32; 3]) -> TrilinearCorners {
        let block_size = self.geometry.block_size() as f32;
        let continuous = self.geometry.world_to_continuous_voxel(world);
        let mut grid_block = [0_i32; 3];
        let mut local = [0.0_f32; 3];
        for axis in 0..3 {
            grid_block[axis] = (continuous[axis] / block_size).floor() as i32;
            local[axis] = continuous[axis] - grid_block[axis] as f32 * block_size - 0.5;
        }
        let key = self.geometry.grid_to_block_key(grid_block);
        let mut lower = [0_i32; 3];
        let mut fraction = [0.0_f32; 3];
        for axis in 0..3 {
            lower[axis] = local[axis].floor() as i32;
            fraction[axis] = local[axis] - lower[axis] as f32;
        }
        let mut corners = TrilinearCorners::default();
        for (corner, (dx, dy, dz)) in [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let wx = if dx == 1 {
                fraction[0]
            } else {
                1.0 - fraction[0]
            };
            let wy = if dy == 1 {
                fraction[1]
            } else {
                1.0 - fraction[1]
            };
            let wz = if dz == 1 {
                fraction[2]
            } else {
                1.0 - fraction[2]
            };
            corners.weights[corner] = wx * wy * wz;
            corners.samples[corner] =
                self.sample_at_block_local(key, lower[0] + dx, lower[1] + dy, lower[2] + dz);
        }
        corners
    }

    fn sample_at_block_local(&self, key: [i32; 3], lx: i32, ly: i32, lz: i32) -> SdfSample {
        let block_size = self.geometry.block_size();
        let mut actual_key = key;
        let mut coordinates = [lx, ly, lz];
        for (axis, coordinate) in coordinates.iter_mut().enumerate() {
            if *coordinate < 0 {
                actual_key[axis] -= 1;
                *coordinate += block_size;
            } else if *coordinate >= block_size {
                actual_key[axis] += 1;
                *coordinate = 0;
            }
        }
        let Some(pool_idx) = self.storage.find_block(actual_key) else {
            return SdfSample::INVALID;
        };
        let local_index = (coordinates[2] * block_size * block_size
            + coordinates[1] * block_size
            + coordinates[0]) as usize;
        self.sample_pool_voxel(pool_idx, local_index)
    }

    fn refine_hit(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        t_low: f32,
        t_high: f32,
        sdf_low: f32,
        sdf_high: f32,
    ) -> f32 {
        let mut t_low = t_low;
        let mut sdf_low = sdf_low;
        let mut sdf_high = sdf_high;
        let mut denominator = sdf_low - sdf_high;
        if denominator.abs() < 1.0e-6 {
            return (t_low + t_high) * 0.5;
        }
        let mut t_mid = t_low + sdf_low * (t_high - t_low) / denominator;
        for _ in 0..HIT_REFINE_ITERATIONS {
            let position = [
                origin[0] + direction[0] * t_mid,
                origin[1] + direction[1] * t_mid,
                origin[2] + direction[2] * t_mid,
            ];
            let sample = self.sample_trilinear(position);
            if !sample.is_valid() || sample.sdf.abs() < 1.0e-6 {
                break;
            }
            if sample.sdf > 0.0 {
                t_low = t_mid;
                sdf_low = sample.sdf;
            } else {
                sdf_high = sample.sdf;
            }
            denominator = sdf_low - sdf_high;
            t_mid = if denominator.abs() < 1.0e-6 {
                (t_low + t_high) * 0.5
            } else {
                t_low + sdf_low * (t_high - t_low) / denominator
            };
        }
        t_mid
    }

    fn block_exit_distance(&self, origin: [f32; 3], direction: [f32; 3], key: [i32; 3]) -> f32 {
        let continuous_origin = self.geometry.world_to_continuous_voxel(origin);
        let voxel_size = self.geometry.voxel_size();
        let offset = self.geometry.block_offset();
        let block_size = self.geometry.block_size() as f32;
        let mut exit = f32::INFINITY;
        for axis in 0..3 {
            let minimum = (key[axis] + offset[axis]) as f32 * block_size;
            let maximum = minimum + block_size;
            let inverse = if direction[axis].abs() > 1.0e-8 {
                1.0 / (direction[axis] / voxel_size)
            } else {
                1.0e10
            };
            let first = (minimum - continuous_origin[axis]) * inverse;
            let second = (maximum - continuous_origin[axis]) * inverse;
            exit = exit.min(first.max(second));
        }
        exit
    }
}

#[derive(Clone, Copy, Default)]
struct TrilinearCorners {
    weights: [f32; 8],
    samples: [SdfSample; 8],
}
