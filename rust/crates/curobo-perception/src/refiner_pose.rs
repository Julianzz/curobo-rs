// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raycast-based camera pose refinement against the block-sparse TSDF.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/pose_refiner.py`
//! (`BlockSparseRaycastRefinerCfg`, `BlockSparseRaycastPoseRefiner`), the
//! along-ray SDF-alignment kernel of `kernel/wp_raycast_pose_refine.py`, and the
//! Levenberg-Marquardt state kernels in
//! `curobo/_src/curobolib/kernels/optimization/pose_refiner/pose_refiner_lm_kernel.cuh`.
//!
//! Each iteration samples the combined SDF along the measured ray at
//! `samples_per_ray` offsets, builds one 6-DOF residual/Jacobian row per sample
//! with Huber weighting that grows with depth, and solves the damped 6x6 normal
//! equations by Cholesky. A candidate pose is accepted when the trust ratio is
//! non-negative and it keeps more than `minimum_valid_depth_pixels`
//! correspondences, mirroring the CUDA accept kernel. The Python
//! `min_valid_ratio` field is not carried because that kernel never reads it.
//!
//! The refiner allocates nothing per call: all accumulators are stack values and
//! the depth image stays caller-owned.

use crate::error::{PerceptionError, Result};
use crate::raycast_tsdf::TsdfSampler;
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::RigidTransform;

/// Nearest sample distance along a ray (`sample_t >= 0.1` in the kernel).
const MIN_SAMPLE_DISTANCE_M: f32 = 0.1;
/// Huber threshold at one metre, scaled by `depth ** 2` (`huber_base`).
const HUBER_BASE: f32 = 0.05;
/// Denominator guard added to observed counts (`+ 1.0e-8`).
const COUNT_EPSILON: f32 = 1.0e-8;
/// Cholesky rejection threshold for a non-positive pivot.
const PIVOT_EPSILON: f32 = 1.0e-12;

/// Configuration for one [`RaycastPoseRefiner`], mirroring
/// `BlockSparseRaycastRefinerCfg`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseRefinerConfig {
    /// Target number of pixels used for correspondences (sets the stride).
    pub n_points: usize,
    /// Fewest valid depth pixels that may start a refinement.
    pub minimum_valid_depth_pixels: usize,
    /// Iteration cap; `outer * inner` is the number of LM steps.
    pub max_iterations: u32,
    /// Steps between trust-region graph replays in the Python executor.
    pub inner_iterations: u32,
    /// Maximum `|sdf|` at the surface sample that admits a ray.
    pub distance_threshold: f32,
    /// SDF samples taken per ray, centred on the measured surface.
    pub samples_per_ray: usize,
    /// Nearest accepted depth in metres.
    pub depth_minimum_distance: f32,
    /// Farthest accepted depth in metres.
    pub depth_maximum_distance: f32,
    /// Minimum TSDF weight that counts as observed.
    pub minimum_tsdf_weight: f32,
    /// Initial Levenberg-Marquardt damping.
    pub lambda_initial: f32,
    /// Damping multiplier and divisor per rejected or accepted step.
    pub lambda_factor: f32,
    /// Smallest damping.
    pub lambda_min: f32,
    /// Largest damping.
    pub lambda_max: f32,
}

impl Default for PoseRefinerConfig {
    fn default() -> Self {
        Self {
            n_points: 1280 * 720 / 10,
            minimum_valid_depth_pixels: 100,
            max_iterations: 100,
            inner_iterations: 4,
            distance_threshold: 0.1,
            samples_per_ray: 1,
            depth_minimum_distance: 0.1,
            depth_maximum_distance: 10.0,
            minimum_tsdf_weight: 2.0,
            lambda_initial: 1.0e-3,
            lambda_factor: 10.0,
            lambda_min: 1.0e-7,
            lambda_max: 1.0e7,
        }
    }
}

impl PoseRefinerConfig {
    /// Number of outer refinement passes (`max_iterations / inner_iterations`).
    #[must_use]
    pub fn outer_iterations(&self) -> u32 {
        self.max_iterations / self.inner_iterations.max(1)
    }

    fn validate(&self) -> Result<()> {
        if self.n_points == 0
            || self.minimum_valid_depth_pixels == 0
            || self.inner_iterations == 0
            || self.samples_per_ray == 0
        {
            return Err(PerceptionError::InvalidConfig);
        }
        let min = self.depth_minimum_distance;
        let max = self.depth_maximum_distance;
        if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= min {
            return Err(PerceptionError::InvalidDepthRange);
        }
        if !self.distance_threshold.is_finite() || self.distance_threshold < 0.0 {
            return Err(PerceptionError::InvalidConfig);
        }
        let positive = [
            self.minimum_tsdf_weight,
            self.lambda_initial,
            self.lambda_min,
            self.lambda_max,
        ];
        if positive
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || !self.lambda_factor.is_finite()
            || self.lambda_factor <= 1.0
            || self.lambda_min > self.lambda_max
        {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(())
    }
}

/// Outcome of one refinement pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseRefineStatus {
    /// The refinement returned poses with enough correspondences.
    Success,
    /// Fewer than `minimum_valid_depth_pixels` depth pixels passed the range.
    TooFewDepthPixels,
    /// The starting pose had no more than `minimum_valid_depth_pixels`
    /// correspondences (the accept kernel's strict `>` gate).
    TooFewCorrespondences,
    /// The damped 6x6 normal equations had no positive Cholesky pivot.
    LinearSolveFailed,
}

/// Refined pose and the diagnostics the CUDA result buffers carry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseRefinement {
    /// Refined camera-to-world pose as `[x, y, z, qw, qx, qy, qz]`.
    pub pose: [f32; 7],
    /// RMS SDF residual in metres; `inf` when no pose was evaluated.
    pub rms_error: f32,
    /// Completed outer passes; the Python `refine_pose` third return value.
    /// A linear-solve failure stops the loop early, so this can be below
    /// [`PoseRefinerConfig::outer_iterations`].
    pub iterations: u32,
    /// LM steps the accept kernel completed (`RESULT_ITERATIONS`).
    pub lm_steps: u32,
    /// Correspondences of the best pose.
    pub valid_count: u32,
    /// Steps accepted by the trust region.
    pub accepted_steps: u32,
    /// Why the loop stopped.
    pub status: PoseRefineStatus,
}

/// Stateless raycast pose refiner; the storage supplies all map state.
#[derive(Debug, Clone, Copy)]
pub struct RaycastPoseRefiner {
    config: PoseRefinerConfig,
}

impl RaycastPoseRefiner {
    /// Builds a refiner, rejecting a configuration outside the Python contract.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidConfig`] or
    /// [`PerceptionError::InvalidDepthRange`] for values the kernel cannot use.
    pub fn new(config: PoseRefinerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the configuration this refiner was built with.
    #[must_use]
    pub fn config(&self) -> &PoseRefinerConfig {
        &self.config
    }

    /// Refines `pose` against `depth`.
    ///
    /// An empty map, or a map whose surface is not under the sampled rays,
    /// returns [`PoseRefineStatus::TooFewCorrespondences`] with the input
    /// position, its quaternion normalized, infinite error, and zero iterations.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidShape`] when `depth` does not match
    /// `height * width`, [`PerceptionError::InvalidIntrinsics`] or
    /// [`PerceptionError::InvalidPose`] for malformed camera parameters, and
    /// [`PerceptionError::InvalidDepthRange`] for a bad configuration.
    pub fn refine(
        &self,
        storage: &BlockSparseStorage,
        depth: &[f32],
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        pose: [f32; 7],
    ) -> Result<PoseRefinement> {
        let frame = Frame::new(depth, height, width, intrinsics, self.config.n_points)?;
        let position = [pose[0], pose[1], pose[2]];
        let quaternion = normalized_quaternion([pose[3], pose[4], pose[5], pose[6]]);
        if quaternion.is_none() {
            return Err(PerceptionError::InvalidPose);
        }
        let sampler = TsdfSampler::new(storage, self.config.minimum_tsdf_weight);
        let truncation = storage.config().truncation_distance;

        let valid_depth = frame.count_valid_depth(
            self.config.depth_minimum_distance,
            self.config.depth_maximum_distance,
        );
        if valid_depth < self.config.minimum_valid_depth_pixels {
            return Ok(PoseRefinement {
                pose,
                rms_error: f32::INFINITY,
                iterations: 0,
                lm_steps: 0,
                valid_count: 0,
                accepted_steps: 0,
                status: PoseRefineStatus::TooFewDepthPixels,
            });
        }

        let initial = frame.accumulate(
            &sampler,
            truncation,
            &self.config,
            position,
            quaternion.expect("validated quaternion"),
        );
        let mut state = State {
            position,
            quaternion: quaternion.expect("validated quaternion"),
            accumulator: initial,
            error: rms_error(&initial),
            lambda: self.config.lambda_initial,
            lm_steps: 0,
            accepted_steps: 0,
            status: if initial.valid <= self.config.minimum_valid_depth_pixels as u32 {
                PoseRefineStatus::TooFewCorrespondences
            } else {
                PoseRefineStatus::Success
            },
        };

        let mut outer_passes = 0_u32;
        for _ in 0..self.config.outer_iterations() {
            for _ in 0..self.config.inner_iterations {
                if state.status != PoseRefineStatus::Success {
                    break;
                }
                let Some(candidate) = solve_candidate(
                    &state.accumulator,
                    state.position,
                    state.quaternion,
                    state.lambda,
                ) else {
                    state.status = PoseRefineStatus::LinearSolveFailed;
                    break;
                };
                let candidate_accumulator = frame.accumulate(
                    &sampler,
                    truncation,
                    &self.config,
                    candidate.position,
                    candidate.quaternion,
                );
                accept_candidate(
                    &mut state,
                    &candidate,
                    candidate_accumulator,
                    self.config.minimum_valid_depth_pixels as u32,
                    self.config.lambda_factor,
                    self.config.lambda_min,
                    self.config.lambda_max,
                );
            }
            if state.status != PoseRefineStatus::Success {
                break;
            }
            outer_passes += 1;
        }

        Ok(PoseRefinement {
            pose: [
                state.position[0],
                state.position[1],
                state.position[2],
                state.quaternion[0],
                state.quaternion[1],
                state.quaternion[2],
                state.quaternion[3],
            ],
            rms_error: state.error,
            iterations: outer_passes,
            lm_steps: state.lm_steps,
            valid_count: state.accumulator.valid,
            accepted_steps: state.accepted_steps,
            status: state.status,
        })
    }
}

/// One accumulated normal-equation system for the sampled correspondences.
#[derive(Debug, Clone, Copy)]
struct Accumulator {
    jtj: [f32; 36],
    jtr: [f32; 6],
    sum_sq_residuals: f32,
    valid: u32,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            jtj: [0.0; 36],
            jtr: [0.0; 6],
            sum_sq_residuals: 0.0,
            valid: 0,
        }
    }
}

/// Trust-region state carried between LM steps.
#[derive(Debug, Clone, Copy)]
struct State {
    position: [f32; 3],
    quaternion: [f32; 4],
    accumulator: Accumulator,
    error: f32,
    lambda: f32,
    lm_steps: u32,
    accepted_steps: u32,
    status: PoseRefineStatus,
}

/// One candidate LM step and its predicted quadratic reduction.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    position: [f32; 3],
    quaternion: [f32; 4],
    predicted_reduction: f32,
}

struct Frame<'a> {
    depth: &'a [f32],
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    stride: usize,
    out_height: usize,
    out_width: usize,
}

impl<'a> Frame<'a> {
    fn new(
        depth: &'a [f32],
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        n_points: usize,
    ) -> Result<Self> {
        if height == 0 || width == 0 || depth.len() != height * width {
            return Err(PerceptionError::InvalidShape);
        }
        let [fx, _, cx, _, fy, cy, _, _, _] = intrinsics;
        if [fx, fy, cx, cy].into_iter().any(|value| !value.is_finite()) || fx <= 0.0 || fy <= 0.0 {
            return Err(PerceptionError::InvalidIntrinsics);
        }
        #[allow(clippy::cast_precision_loss)]
        let ratio = (height * width) as f32 / n_points.max(1) as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let stride = (ratio.sqrt() as usize).max(1);
        Ok(Self {
            depth,
            height,
            width,
            intrinsics,
            stride,
            out_height: height.div_ceil(stride),
            out_width: width.div_ceil(stride),
        })
    }

    fn count_valid_depth(&self, minimum: f32, maximum: f32) -> usize {
        self.depth
            .iter()
            .filter(|&&value| value.is_finite() && value > minimum && value < maximum)
            .count()
    }

    fn accumulate(
        &self,
        sampler: &TsdfSampler<'_>,
        truncation: f32,
        config: &PoseRefinerConfig,
        position: [f32; 3],
        quaternion: [f32; 4],
    ) -> Accumulator {
        let mut accumulator = Accumulator::default();
        let transform = RigidTransform::from_pose([
            position[0],
            position[1],
            position[2],
            quaternion[0],
            quaternion[1],
            quaternion[2],
            quaternion[3],
        ]);
        let [fx, _, cx, _, fy, cy, _, _, _] = self.intrinsics;
        let voxel_size = sampler.geometry().voxel_size();
        #[allow(clippy::cast_possible_wrap)]
        let half = (config.samples_per_ray / 2) as i32;
        for out_i in 0..self.out_height {
            for out_j in 0..self.out_width {
                let pi = out_i * self.stride;
                let pj = out_j * self.stride;
                if pi >= self.height || pj >= self.width {
                    continue;
                }
                let depth = self.depth[pi * self.width + pj];
                if !depth.is_finite()
                    || depth < config.depth_minimum_distance
                    || depth > config.depth_maximum_distance
                {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let raw = [(pj as f32 - cx) / fx, (pi as f32 - cy) / fy, 1.0];
                let length = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                let ray_camera = [raw[0] / length, raw[1] / length, raw[2] / length];
                let ray_world = transform.rotate(ray_camera);
                let observed_t = depth * length;
                let surface = [
                    position[0] + ray_world[0] * observed_t,
                    position[1] + ray_world[1] * observed_t,
                    position[2] + ray_world[2] * observed_t,
                ];
                let surface_sample = sampler.sample_trilinear(surface);
                if !surface_sample.is_valid()
                    || surface_sample.sdf.abs() > config.distance_threshold
                {
                    continue;
                }
                for k in -half..=half {
                    #[allow(clippy::cast_precision_loss)]
                    let offset = k as f32;
                    let sample_t = observed_t + offset * voxel_size;
                    if sample_t < MIN_SAMPLE_DISTANCE_M {
                        continue;
                    }
                    let point = [
                        position[0] + ray_world[0] * sample_t,
                        position[1] + ray_world[1] * sample_t,
                        position[2] + ray_world[2] * sample_t,
                    ];
                    let sample = sampler.sample_trilinear(point);
                    let expected = -offset * voxel_size;
                    if !sample.is_valid() || expected.abs() > truncation {
                        continue;
                    }
                    let mut residual = sample.sdf - expected;
                    let huber_delta = HUBER_BASE * sample_t * sample_t;
                    let scale = if residual.abs() > huber_delta {
                        (huber_delta / residual.abs()).sqrt()
                    } else {
                        1.0
                    };
                    residual *= scale;
                    let gradient = sampler.gradient(point);
                    let (gx, gy, gz) = (gradient[0], gradient[1], gradient[2]);
                    let (px, py, pz) = (point[0], point[1], point[2]);
                    let jacobian = [
                        gx * scale,
                        gy * scale,
                        gz * scale,
                        (gz * py - gy * pz) * scale,
                        (gx * pz - gz * px) * scale,
                        (gy * px - gx * py) * scale,
                    ];
                    for row in 0..6 {
                        accumulator.jtr[row] += jacobian[row] * residual;
                        for column in 0..6 {
                            accumulator.jtj[row * 6 + column] += jacobian[row] * jacobian[column];
                        }
                    }
                    accumulator.sum_sq_residuals += residual * residual;
                    accumulator.valid += 1;
                }
            }
        }
        accumulator
    }
}

fn rms_error(accumulator: &Accumulator) -> f32 {
    if accumulator.valid == 0 {
        f32::INFINITY
    } else {
        #[allow(clippy::cast_precision_loss)]
        let count = accumulator.valid as f32;
        (accumulator.sum_sq_residuals / (count + COUNT_EPSILON)).sqrt()
    }
}

fn solve_candidate(
    accumulator: &Accumulator,
    position: [f32; 3],
    quaternion: [f32; 4],
    lambda: f32,
) -> Option<Candidate> {
    let delta = solve_lm_cholesky(&accumulator.jtj, &accumulator.jtr, lambda)?;
    let mut jtj_delta = [0.0_f32; 6];
    for (row, slot) in jtj_delta.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (column, &value) in delta.iter().enumerate() {
            sum += accumulator.jtj[row * 6 + column] * value;
        }
        *slot = sum;
    }
    let linear_term: f32 = (0..6)
        .map(|index| delta[index] * accumulator.jtr[index])
        .sum();
    let quadratic_term: f32 = (0..6).map(|index| delta[index] * jtj_delta[index]).sum();
    let delta_quaternion = euler_xyz_extrinsic_to_quaternion([delta[3], delta[4], delta[5]]);
    let rotated = RigidTransform::from_pose([
        0.0,
        0.0,
        0.0,
        delta_quaternion[0],
        delta_quaternion[1],
        delta_quaternion[2],
        delta_quaternion[3],
    ])
    .rotate(position);
    let candidate_quaternion =
        normalized_quaternion(quaternion_multiply(delta_quaternion, quaternion))?;
    Some(Candidate {
        position: [
            delta[0] + rotated[0],
            delta[1] + rotated[1],
            delta[2] + rotated[2],
        ],
        quaternion: candidate_quaternion,
        predicted_reduction: -linear_term - 0.5 * quadratic_term,
    })
}

fn accept_candidate(
    state: &mut State,
    candidate: &Candidate,
    accumulator: Accumulator,
    minimum_valid_correspondences: u32,
    lambda_factor: f32,
    lambda_min: f32,
    lambda_max: f32,
) {
    let has_enough_valid = accumulator.valid > minimum_valid_correspondences;
    let candidate_error = if has_enough_valid {
        rms_error(&accumulator)
    } else {
        f32::INFINITY
    };
    let actual_reduction = state.accumulator.sum_sq_residuals - accumulator.sum_sq_residuals;
    let trust_ratio = actual_reduction / (candidate.predicted_reduction + COUNT_EPSILON);
    let accepted = has_enough_valid && trust_ratio >= 0.0;
    if accepted {
        state.position = candidate.position;
        state.quaternion = candidate.quaternion;
        state.accumulator = accumulator;
        state.error = candidate_error;
        state.lambda = (state.lambda / lambda_factor).clamp(lambda_min, lambda_max);
        state.accepted_steps += 1;
    } else {
        state.lambda = (state.lambda * lambda_factor).clamp(lambda_min, lambda_max);
    }
    state.lm_steps += 1;
}

fn solve_lm_cholesky(jtj: &[f32; 36], jtr: &[f32; 6], lambda: f32) -> Option<[f32; 6]> {
    let mut system = *jtj;
    let mut cholesky = [0.0_f32; 36];
    for index in 0..6 {
        system[index * 6 + index] += lambda;
    }
    for row in 0..6 {
        for column in 0..=row {
            let mut sum = system[row * 6 + column];
            for index in 0..column {
                sum -= cholesky[row * 6 + index] * cholesky[column * 6 + index];
            }
            if row == column {
                if !sum.is_finite() || sum <= PIVOT_EPSILON {
                    return None;
                }
                cholesky[row * 6 + column] = sum.sqrt();
            } else {
                let diagonal = cholesky[column * 6 + column];
                if !diagonal.is_finite() || diagonal.abs() <= PIVOT_EPSILON {
                    return None;
                }
                cholesky[row * 6 + column] = sum / diagonal;
            }
        }
    }
    let mut intermediate = [0.0_f32; 6];
    for row in 0..6 {
        let mut sum = -jtr[row];
        for index in 0..row {
            sum -= cholesky[row * 6 + index] * intermediate[index];
        }
        intermediate[row] = sum / cholesky[row * 6 + row];
    }
    let mut delta = [0.0_f32; 6];
    for row in (0..6).rev() {
        let mut sum = intermediate[row];
        for index in row + 1..6 {
            sum -= cholesky[index * 6 + row] * delta[index];
        }
        delta[row] = sum / cholesky[row * 6 + row];
        if !delta[row].is_finite() {
            return None;
        }
    }
    Some(delta)
}

fn quaternion_multiply(first: [f32; 4], second: [f32; 4]) -> [f32; 4] {
    let [aw, ax, ay, az] = first;
    let [bw, bx, by, bz] = second;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + bw * ax + ay * bz - az * by,
        aw * by + bw * ay + az * bx - ax * bz,
        aw * bz + bw * az + ax * by - ay * bx,
    ]
}

fn normalized_quaternion(quaternion: [f32; 4]) -> Option<[f32; 4]> {
    let [w, x, y, z] = quaternion;
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm <= 1.0e-7 {
        return None;
    }
    let inverse = 1.0 / norm;
    Some([w * inverse, x * inverse, y * inverse, z * inverse])
}

fn euler_xyz_extrinsic_to_quaternion(euler: [f32; 3]) -> [f32; 4] {
    let (rx, ry, rz) = (0.5 * euler[0], 0.5 * euler[1], 0.5 * euler[2]);
    let (cx, sx) = (rx.cos(), rx.sin());
    let (cy, sy) = (ry.cos(), ry.sin());
    let (cz, sz) = (rz.cos(), rz.sin());
    [
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refiner_pose_defaults_mirror_the_python_config() {
        let config = PoseRefinerConfig::default();
        assert_eq!(config.n_points, 92_160);
        assert_eq!(config.minimum_valid_depth_pixels, 100);
        assert_eq!(config.max_iterations, 100);
        assert_eq!(config.inner_iterations, 4);
        assert_eq!(config.outer_iterations(), 25);
        assert_eq!(config.samples_per_ray, 1);
        assert_eq!(config.minimum_tsdf_weight, 2.0);
        assert_eq!(config.lambda_initial, 1.0e-3);
        assert_eq!(config.lambda_factor, 10.0);
        assert_eq!(config.lambda_min, 1.0e-7);
        assert_eq!(config.lambda_max, 1.0e7);
    }

    #[test]
    fn refiner_pose_quaternion_helpers_round_trip() {
        let identity = euler_xyz_extrinsic_to_quaternion([0.0, 0.0, 0.0]);
        assert_eq!(identity, [1.0, 0.0, 0.0, 0.0]);
        let quarter = euler_xyz_extrinsic_to_quaternion([0.0, 0.0, std::f32::consts::FRAC_PI_2]);
        let rotated = RigidTransform::from_pose([
            0.0, 0.0, 0.0, quarter[0], quarter[1], quarter[2], quarter[3],
        ])
        .rotate([1.0, 0.0, 0.0]);
        assert!((rotated[0] - 0.0).abs() < 1e-6);
        assert!((rotated[1] - 1.0).abs() < 1e-6);
        assert!(normalized_quaternion([0.0; 4]).is_none());
    }

    #[test]
    fn refiner_pose_cholesky_rejects_a_singular_system() {
        let jtj = [0.0_f32; 36];
        assert!(solve_lm_cholesky(&jtj, &[0.0; 6], 0.0).is_none());
        assert!(solve_lm_cholesky(&jtj, &[0.0; 6], 1.0e-3).is_some());
    }
}
