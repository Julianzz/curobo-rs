// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host references of the trajectory kernels.
//!
//! Each reference calls the `curobo-trajectory` implementation that owns the
//! algorithm instead of re-deriving it: the spline path evaluates the polygon,
//! the seed fitter owns arc-length resampling and the required-timestep scale,
//! and `TimingBasis` owns both the squared-speed table and the fixed-iteration
//! time-table inversion. The fixtures pass the same basis and time-opt tables to
//! the device source, so host and device consume one indexing contract.

use curobo_gpu::{GpuError, KernelContext};
use curobo_trajectory::{
    QUADRATURE_NODES, SPEED_CONTROLS, SplinePath, TimingBasis, TrajectoryTiming, UniformTiming,
    required_timestep, resample_by_arc_length,
};
use curobo_types::Tensor;

use super::{extents, read_vec, write_vec};

/// Typed rejection of a fixture the CPU trajectory crate cannot describe.
fn invalid(context: &KernelContext<'_>) -> GpuError {
    GpuError::InvalidKernel {
        key: context.key(),
        reason: "the trajectory fixture does not describe a valid trajectory",
    }
}

/// Evaluates a complete cubic polygon at normalized progress.
///
/// Reconstructs each sample's progress from the shared `segments` and `local`
/// tables, then delegates to [`SplinePath::sample_progress`], which is the same
/// evaluation the device source performs with the shared basis table.
pub fn bspline_interpolate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, controls, samples) =
        (params.batch, params.dof, params.controls, params.samples);
    let control_values = read_vec(context, 1, batch * controls * dof)?;
    let segments = read_vec(context, 2, samples)?;
    let local = read_vec(context, 3, samples)?;
    let spans = (controls - 3) as f32;
    let control_tensor =
        Tensor::new(&[batch, controls, dof], control_values).map_err(|_| invalid(context))?;
    let knot_dt = Tensor::new(&[batch], vec![1.0f32; batch]).map_err(|_| invalid(context))?;
    let timing =
        TrajectoryTiming::Uniform(UniformTiming::new(knot_dt).map_err(|_| invalid(context))?);
    let path = SplinePath::from_parts(&control_tensor, &timing).map_err(|_| invalid(context))?;
    let mut rows = vec![[0.0f32; 4]; dof];
    let mut position = vec![0.0f32; batch * samples * dof];
    let mut velocity = vec![0.0f32; batch * samples * dof];
    let mut acceleration = vec![0.0f32; batch * samples * dof];
    let mut jerk = vec![0.0f32; batch * samples * dof];
    for lane in 0..batch {
        for sample in 0..samples {
            let progress = (segments[sample] + local[sample]) / spans;
            path.sample_progress(lane, progress, &mut rows)
                .map_err(|_| invalid(context))?;
            let offset = lane * samples * dof + sample * dof;
            for (joint, row) in rows.iter().enumerate() {
                position[offset + joint] = row[0];
                velocity[offset + joint] = row[1];
                acceleration[offset + joint] = row[2];
                jerk[offset + joint] = row[3];
            }
        }
    }
    write_vec(context, 5, &position)?;
    write_vec(context, 6, &velocity)?;
    write_vec(context, 7, &acceleration)?;
    write_vec(context, 8, &jerk)
}

/// Arc-length resampling of a dense graph path.
pub fn seed_resample(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, samples) = (params.batch, params.dof, params.samples);
    let target_values = read_vec(context, 1, batch * samples * dof)?;
    let arc_progress = read_vec(context, 2, samples)?;
    let target =
        Tensor::new(&[batch, samples, dof], target_values).map_err(|_| invalid(context))?;
    let resampled = resample_by_arc_length(&target, &arc_progress).map_err(|_| invalid(context))?;
    write_vec(context, 3, resampled.data())
}

/// Required-timestep reduction of one lane's native derivatives.
pub fn seed_required_dt(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, samples) = (params.batch, params.dof, params.samples);
    let states = batch * samples * dof;
    let velocity = read_vec(context, 1, states)?;
    let acceleration = read_vec(context, 2, states)?;
    let jerk = read_vec(context, 3, states)?;
    let max_velocity = read_vec(context, 4, dof)?;
    let max_acceleration = read_vec(context, 5, dof)?;
    let max_jerk = read_vec(context, 6, dof)?;
    let scalars = read_vec(context, 7, 2)?;
    let mut required = vec![0.0f32; batch];
    for (lane, slot) in required.iter_mut().enumerate() {
        let state = lane * samples * dof..(lane + 1) * samples * dof;
        let scale = required_timestep(
            &velocity[state.clone()],
            &acceleration[state.clone()],
            &jerk[state],
            &max_velocity,
            &max_acceleration,
            &max_jerk,
        );
        *slot = scale * scalars[0] * (1.0 + scalars[1]);
    }
    write_vec(context, 8, &required)
}

/// Duration quadrature over the shared time-opt interval tables.
pub fn timeopt_duration(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, intervals) = (params.batch, params.intervals);
    let timing = read_vec(context, 1, batch * SPEED_CONTROLS)?;
    let rows = intervals * QUADRATURE_NODES;
    let time_basis = read_vec(context, 2, rows * 4)?;
    let time_first = read_vec(context, 3, rows)?;
    let weights = read_vec(context, 4, QUADRATURE_NODES)?;
    let mut duration = vec![0.0f32; batch];
    for lane in 0..batch {
        let controls = &timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS];
        let mut total = 0.0f32;
        for interval in 0..intervals {
            let mut cell = 0.0f32;
            for (node, weight) in weights.iter().enumerate() {
                let row = interval * QUADRATURE_NODES + node;
                let first = time_first[row] as usize;
                let mut speed = 0.0f32;
                for slot in 0..4 {
                    speed += time_basis[row * 4 + slot] * controls[first + slot];
                }
                cell += *weight / speed.max(1.0e-20).sqrt();
            }
            total += cell / intervals as f32;
        }
        duration[lane] = total;
    }
    write_vec(context, 5, &duration)
}

/// Fixed-iteration inversion of the integrated time table.
pub fn timeopt_progress(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, samples, intervals) = (params.batch, params.samples, params.intervals);
    let time = read_vec(context, 1, batch * (intervals + 1))?;
    let timing = read_vec(context, 2, batch * SPEED_CONTROLS)?;
    let requested = read_vec(context, 6, batch * samples)?;
    let basis = TimingBasis::new();
    let mut rate = vec![0.0f32; batch * samples * 4];
    for lane in 0..batch {
        let time_lane = &time[lane * (intervals + 1)..(lane + 1) * (intervals + 1)];
        let timing_lane = &timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS];
        for sample in 0..samples {
            let value = basis
                .progress_at_time(time_lane, timing_lane, requested[lane * samples + sample])
                .map_err(|_| invalid(context))?;
            let offset = (lane * samples + sample) * 4;
            rate[offset] = value.progress;
            rate[offset + 1] = value.first;
            rate[offset + 2] = value.second;
            rate[offset + 3] = value.third;
        }
    }
    write_vec(context, 7, &rate)
}

/// Dense physical-time interpolation of one spline per lane.
pub fn interpolate(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, controls, samples, intervals) = (
        params.batch,
        params.dof,
        params.controls,
        params.samples,
        params.intervals,
    );
    let control_values = read_vec(context, 1, batch * controls * dof)?;
    let modes = read_vec(context, 2, batch)?;
    let knot_dt = read_vec(context, 3, batch)?;
    let timing = read_vec(context, 4, batch * SPEED_CONTROLS)?;
    let time = read_vec(context, 5, batch * (intervals + 1))?;
    let seconds = read_vec(context, 12, samples)?;
    let basis = TimingBasis::new();
    let mut rows = vec![[0.0f32; 4]; dof];
    let mut position = vec![0.0f32; batch * samples * dof];
    let mut velocity = vec![0.0f32; batch * samples * dof];
    let mut acceleration = vec![0.0f32; batch * samples * dof];
    let mut jerk = vec![0.0f32; batch * samples * dof];
    for lane in 0..batch {
        let lane_controls =
            control_values[lane * controls * dof..(lane + 1) * controls * dof].to_vec();
        let control_tensor =
            Tensor::new(&[1, controls, dof], lane_controls).map_err(|_| invalid(context))?;
        let lane_timing = if modes[lane] < 0.5 {
            let dt = Tensor::new(&[1], vec![knot_dt[lane]]).map_err(|_| invalid(context))?;
            TrajectoryTiming::Uniform(UniformTiming::new(dt).map_err(|_| invalid(context))?)
        } else {
            let lane_controls = timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS].to_vec();
            let lane_time = time[lane * (intervals + 1)..(lane + 1) * (intervals + 1)].to_vec();
            let speed =
                Tensor::new(&[1, SPEED_CONTROLS], lane_controls).map_err(|_| invalid(context))?;
            let nodes =
                Tensor::new(&[1, intervals + 1], lane_time).map_err(|_| invalid(context))?;
            TrajectoryTiming::TimeOpt(
                curobo_trajectory::TimeOptTiming::new(speed, nodes)
                    .map_err(|_| invalid(context))?,
            )
        };
        let path =
            SplinePath::from_parts(&control_tensor, &lane_timing).map_err(|_| invalid(context))?;
        for (sample, seconds) in seconds.iter().enumerate() {
            path.sample_time(0, *seconds, &basis, &mut rows)
                .map_err(|_| invalid(context))?;
            let offset = lane * samples * dof + sample * dof;
            for (joint, row) in rows.iter().enumerate() {
                position[offset + joint] = row[0];
                velocity[offset + joint] = row[1];
                acceleration[offset + joint] = row[2];
                jerk[offset + joint] = row[3];
            }
        }
    }
    write_vec(context, 13, &position)?;
    write_vec(context, 14, &velocity)?;
    write_vec(context, 15, &acceleration)?;
    write_vec(context, 16, &jerk)
}
