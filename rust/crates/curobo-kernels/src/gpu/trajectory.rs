// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CubeCL trajectory kernels: B-spline evaluation, seed-fitting reductions,
//! time-opt table reductions and the fixed-iteration time-table solve, and dense
//! physical-time interpolation.
//!
//! Every source here is runtime-generic portable CubeCL. The basis rows, path
//! segments, span-local coordinates, and time-opt tables arrive as read
//! bindings computed by `curobo-trajectory` on the host, so this module gathers
//! and dots the CPU crate's tables instead of re-deriving them; only the
//! per-element arithmetic the CUDA kernels own is expressed here. The native
//! reference in [`crate::reference::trajectory`] calls the same CPU crate
//! functions, so a divergence cannot pass conformance.
//!
//! The time-table inversion runs the fixed five Gauss-corrected iterations of
//! `progress_at_time` in
//! `curobo/_src/curobolib/kernels/trajectory/timeopt/timeopt_path_helpers.cuh`;
//! a fixed count makes replay deterministic by construction.

// The kernels are written in the portable CubeCL subset: no fixed-size
// aggregate types, no iterators over bindings, and the position casts belong to
// the language. These lints fire on that subset or on macro-expanded code, not
// on host code.
#![allow(
    clippy::assign_op_pattern,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::unnecessary_cast
)]

use cubecl::prelude::*;
use curobo_trajectory::{CUBIC_SUPPORT, SPEED_CONTROLS, SPEED_SPANS};

use super::math::extent;

/// Iterations of the fixed-point time-table inversion.
///
/// Matches `PROGRESS_ITERATIONS` in `curobo-trajectory/src/timing.rs` and the
/// `iteration < 5` loop of `progress_at_time` in the CUDA path helpers.
const PROGRESS_ITERATIONS: usize = 5;

/// `max(a, b)` without relying on a method the portable subset may not lower.
#[cube]
fn maxf(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `min(a, b)` for extents.
#[cube]
fn min_usize(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// `|value|` without relying on a method the portable subset may not lower.
#[cube]
fn absf(value: f32) -> f32 {
    if value < 0.0f32 { -value } else { value }
}

/// `clamp(value, low, high)`.
#[cube]
fn clampf(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// Dot product of one four-wide basis row and its supporting controls.
#[cube]
fn dot4(b0: f32, b1: f32, b2: f32, b3: f32, v0: f32, v1: f32, v2: f32, v3: f32) -> f32 {
    b0 * v0 + b1 * v1 + b2 * v2 + b3 * v3
}

/// One power row of the clamped cubic timing polynomial.
///
/// `power` is `0..=3` (local cubed to constant) and `timing_base` indexes the
/// lane's 32 timing controls, exactly `timing_state` in `timeopt_path_helpers.cuh`.
#[cube]
fn timing_power(
    polynomial: &[f32],
    timing: &[f32],
    timing_base: usize,
    sample: f32,
    power: usize,
) -> f32 {
    let span = min_usize(
        ((sample * SPEED_SPANS as f32) + 1.0e-6f32) as usize,
        SPEED_SPANS - 1,
    );
    let mut sum = 0.0f32;
    let mut k = 0usize;
    while k < CUBIC_SUPPORT {
        sum += polynomial[(span * 4 + power) * SPEED_CONTROLS + span + k]
            * timing[timing_base + span + k];
        k += 1;
    }
    sum
}

/// Squared speed `x(s)` of one lane's timing controls at `sample`.
#[cube]
fn squared_speed(polynomial: &[f32], timing: &[f32], timing_base: usize, sample: f32) -> f32 {
    let span = min_usize(
        ((sample * SPEED_SPANS as f32) + 1.0e-6f32) as usize,
        SPEED_SPANS - 1,
    );
    let local = sample - span as f32 / SPEED_SPANS as f32;
    let a0 = timing_power(polynomial, timing, timing_base, sample, 0usize);
    let a1 = timing_power(polynomial, timing, timing_base, sample, 1usize);
    let a2 = timing_power(polynomial, timing, timing_base, sample, 2usize);
    let a3 = timing_power(polynomial, timing, timing_base, sample, 3usize);
    ((a0 * local + a1) * local + a2) * local + a3
}

/// First and second progress derivatives of the squared speed, packed as
/// `[x(s), dx/ds, d2x/ds2]` through three successive calls.
#[cube]
fn timing_derivative(
    polynomial: &[f32],
    timing: &[f32],
    timing_base: usize,
    sample: f32,
    order: usize,
) -> f32 {
    let span = min_usize(
        ((sample * SPEED_SPANS as f32) + 1.0e-6f32) as usize,
        SPEED_SPANS - 1,
    );
    let local = sample - span as f32 / SPEED_SPANS as f32;
    let a0 = timing_power(polynomial, timing, timing_base, sample, 0usize);
    let a1 = timing_power(polynomial, timing, timing_base, sample, 1usize);
    let a2 = timing_power(polynomial, timing, timing_base, sample, 2usize);
    if order == 1usize {
        (3.0f32 * a0 * local + 2.0f32 * a1) * local + a2
    } else {
        6.0f32 * a0 * local + 2.0f32 * a1
    }
}

/// Invert the integrated time table at `requested` seconds.
///
/// `time_base` indexes the lane's `intervals + 1` nodes. The body is the fixed
/// five-iteration Gauss-corrected solve of the CPU `TimingBasis`; the final
/// endpoint shortcut is the CUDA helper's.
#[cube]
fn progress_at_time(
    time: &[f32],
    polynomial: &[f32],
    timing: &[f32],
    timing_base: usize,
    nodes: &[f32],
    weights: &[f32],
    #[comptime] intervals: usize,
    time_base: usize,
    requested: f32,
) -> f32 {
    let duration = time[time_base + intervals];
    let mut progress = 0.0f32;
    if duration > 0.0f32 {
        let target = clampf(requested, 0.0f32, duration);
        let mut cell = 0usize;
        for candidate in 0..intervals {
            if time[time_base + candidate] <= target {
                cell = candidate;
            }
        }
        let left = cell as f32 / intervals as f32;
        let right = (cell + 1usize) as f32 / intervals as f32;
        let width = maxf(
            time[time_base + cell + 1usize] - time[time_base + cell],
            1.0e-20f32,
        );
        progress = left + (right - left) * (target - time[time_base + cell]) / width;
        let mut iteration = 0usize;
        while iteration < PROGRESS_ITERATIONS {
            let mut elapsed = 0.0f32;
            let mut k = 0usize;
            while k < 6usize {
                let sample = left + (progress - left) * nodes[k];
                let state = squared_speed(polynomial, timing, timing_base, sample);
                elapsed += weights[k] / maxf(state, 1.0e-20f32).sqrt();
                k += 1usize;
            }
            let state = squared_speed(polynomial, timing, timing_base, progress);
            let correction = (time[time_base + cell] + (progress - left) * elapsed - target)
                * maxf(state, 1.0e-20f32).sqrt();
            progress = clampf(progress - correction, left, right);
            iteration += 1usize;
        }
        if target <= 0.0f32 {
            progress = 0.0f32;
        } else if target >= duration {
            progress = 1.0f32;
        }
    }
    progress
}

/// Complete cubic polygon evaluation at normalized progress, one workgroup per
/// trajectory.
///
/// The basis and indexing tables are read bindings (`segments`, `local`, and a
/// `[points][4][support]` table of value, first, second, and third basis rows),
/// so this kernel only gathers four controls, centers the derivative support,
/// and dots. Outputs are the normalized derivatives
/// `[P, dP/ds, d2P/ds2, d3P/ds3]`, matching `SplinePath::sample_progress`.
#[cube(launch)]
pub fn bspline_interpolate(
    params: &[f32],
    controls: &[f32],
    segments: &[f32],
    basis: &[f32],
    position: &mut [f32],
    velocity: &mut [f32],
    acceleration: &mut [f32],
    jerk: &mut [f32],
    #[comptime] block: usize,
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let control_count = extent(params, 8usize);
    let samples = extent(params, 9usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let spans = control_count - 3usize;
    let span_scale = spans as f32;
    let lane_base = row * control_count * dof;
    let output_base = row * samples * dof;
    let total = samples * dof;
    let mut index = lane;
    while index < total {
        let sample = index / dof;
        let joint = index - sample * dof;
        let segment = u32::cast_from(segments[sample]) as usize;
        let base = sample * 16usize;
        let s0 = controls[lane_base + segment * dof + joint];
        let s1 = controls[lane_base + (segment + 1usize) * dof + joint];
        let s2 = controls[lane_base + (segment + 2usize) * dof + joint];
        let s3 = controls[lane_base + (segment + 3usize) * dof + joint];
        let c1 = s1 - s0;
        let c2 = s2 - s0;
        let c3 = s3 - s0;
        position[output_base + index] = dot4(
            basis[base],
            basis[base + 1usize],
            basis[base + 2usize],
            basis[base + 3usize],
            s0,
            s1,
            s2,
            s3,
        );
        velocity[output_base + index] = dot4(
            basis[base + 4usize],
            basis[base + 5usize],
            basis[base + 6usize],
            basis[base + 7usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale;
        acceleration[output_base + index] = dot4(
            basis[base + 8usize],
            basis[base + 9usize],
            basis[base + 10usize],
            basis[base + 11usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale
            * span_scale;
        jerk[output_base + index] = dot4(
            basis[base + 12usize],
            basis[base + 13usize],
            basis[base + 14usize],
            basis[base + 15usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale
            * span_scale
            * span_scale;
        index += block;
    }
}

/// Arc-length resample of a dense polyline, one workgroup per lane.
///
/// Mirrors `resample_dense_kernel`: segment lengths and the cumulative table
/// live in one shared scratch of `2 * steps` floats, one thread computes the
/// prefix scan in the original order, and each output sample binary-searches
/// the segment that contains its query distance.
#[cube(launch)]
pub fn seed_resample(
    params: &[f32],
    target: &[f32],
    arc_progress: &[f32],
    arc_target: &mut [f32],
    #[comptime] steps: usize,
    #[comptime] scratch_len: usize,
    #[comptime] block: usize,
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let base = row * steps * dof;
    let mut scratch = Shared::<[f32]>::new_slice(scratch_len);
    for segment in 0..steps - 1usize {
        if segment % block == lane {
            let mut squared = 0.0f32;
            for joint in 0..dof {
                let delta = target[base + (segment + 1usize) * dof + joint]
                    - target[base + segment * dof + joint];
                squared += delta * delta;
            }
            scratch[segment] = squared.sqrt();
        }
    }
    sync_cube();
    if lane == 0usize {
        scratch[steps] = 0.0f32;
        for index in 0..steps - 1usize {
            scratch[steps + index + 1usize] = scratch[steps + index] + scratch[index];
        }
    }
    sync_cube();
    let total = scratch[scratch_len - 1usize];
    for sample in 0..steps {
        if sample % block == lane {
            let query = arc_progress[sample] * total;
            let mut selected = 0usize;
            for candidate in 0..steps - 1usize {
                if scratch[steps + candidate + 1usize] < query {
                    selected += 1usize;
                }
            }
            let mut alpha = 0.0f32;
            let segment_length = scratch[selected];
            if total > 1.0e-8f32 && segment_length > 1.0e-8f32 {
                alpha = clampf(
                    (query - scratch[steps + selected]) / segment_length,
                    0.0f32,
                    1.0f32,
                );
            }
            for joint in 0..dof {
                let start = target[base + selected * dof + joint];
                let end = target[base + (selected + 1usize) * dof + joint];
                arc_target[base + sample * dof + joint] = start + alpha * (end - start);
            }
        }
    }
}

/// Required-timestep reduction of one lane's native derivatives.
///
/// Reduces the three maximum ratios over `steps * dof` values in a shared tree,
/// then applies `max(v, sqrt(a), cbrt(j)) * trajectory_dt * (1 + epsilon)` as
/// `required_dt_kernel` does; the scale itself is
/// `curobo_trajectory::required_timestep`.
#[cube(launch)]
pub fn seed_required_dt(
    params: &[f32],
    velocity: &[f32],
    acceleration: &[f32],
    jerk: &[f32],
    max_velocity: &[f32],
    max_acceleration: &[f32],
    max_jerk: &[f32],
    scalars: &[f32],
    required_dt: &mut [f32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
    #[comptime] scratch_len: usize,
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let samples = extent(params, 9usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let state_base = row * samples * dof;
    let total = samples * dof;
    let mut velocity_score = 0.0f32;
    let mut acceleration_score = 0.0f32;
    let mut jerk_score = 0.0f32;
    let mut index = lane;
    while index < total {
        let joint = index % dof;
        velocity_score = maxf(
            velocity_score,
            absf(velocity[state_base + index]) / max_velocity[joint],
        );
        acceleration_score = maxf(
            acceleration_score,
            absf(acceleration[state_base + index]) / max_acceleration[joint],
        );
        jerk_score = maxf(jerk_score, absf(jerk[state_base + index]) / max_jerk[joint]);
        index += block;
    }
    let mut scratch = Shared::<[f32]>::new_slice(scratch_len);
    scratch[lane] = velocity_score;
    scratch[block + lane] = acceleration_score;
    scratch[2usize * block + lane] = jerk_score;
    sync_cube();
    let mut round = 0usize;
    while round < rounds {
        let stride = block >> (round + 1usize);
        if lane < stride {
            scratch[lane] = maxf(scratch[lane], scratch[lane + stride]);
            scratch[block + lane] = maxf(scratch[block + lane], scratch[block + lane + stride]);
            scratch[2usize * block + lane] = maxf(
                scratch[2usize * block + lane],
                scratch[2usize * block + lane + stride],
            );
        }
        sync_cube();
        round += 1usize;
    }
    if lane == 0usize {
        let acceleration_root = scratch[block].sqrt();
        let jerk_root = scratch[2usize * block].powf(1.0f32 / 3.0f32);
        let scale = maxf(scratch[0], maxf(acceleration_root, jerk_root));
        required_dt[row] = scale * scalars[0] * (1.0f32 + scalars[1]);
    }
}

/// Duration quadrature over the time-opt interval tables, one workgroup per lane.
///
/// Each interval integrates `1 / sqrt(x(s))` at the six exported Gauss nodes,
/// weighted by the tables' half-scaled weights and divided by the interval
/// count, exactly `TimeOptSolver::finish_lane`'s time cell.
#[cube(launch)]
pub fn timeopt_duration(
    params: &[f32],
    timing: &[f32],
    time_basis: &[f32],
    time_first: &[f32],
    weights: &[f32],
    duration: &mut [f32],
    #[comptime] block: usize,
    #[comptime] rounds: usize,
) {
    let batch = extent(params, 0usize);
    let intervals = extent(params, 10usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let timing_base = row * SPEED_CONTROLS;
    let rows = intervals * 6usize;
    let mut partial = 0.0f32;
    let mut index = lane;
    while index < rows {
        let node = index % 6usize;
        let first = u32::cast_from(time_first[index]) as usize;
        let speed = dot4(
            time_basis[index * 4usize],
            time_basis[index * 4usize + 1usize],
            time_basis[index * 4usize + 2usize],
            time_basis[index * 4usize + 3usize],
            timing[timing_base + first],
            timing[timing_base + first + 1usize],
            timing[timing_base + first + 2usize],
            timing[timing_base + first + 3usize],
        );
        partial += weights[node] / maxf(speed, 1.0e-20f32).sqrt();
        index += block;
    }
    let mut scratch = Shared::<[f32]>::new_slice(block);
    scratch[lane] = partial;
    sync_cube();
    let mut round = 0usize;
    while round < rounds {
        let stride = block >> (round + 1usize);
        if lane < stride {
            scratch[lane] = scratch[lane] + scratch[lane + stride];
        }
        sync_cube();
        round += 1usize;
    }
    if lane == 0usize {
        duration[row] = scratch[0] / intervals as f32;
    }
}

/// Fixed-iteration inversion of the integrated time table, one workgroup per lane.
///
/// Writes `[progress, ds/dt, d2s/dt2, d3s/dt3]` per requested time, the same
/// rows `TimingBasis::progress_at_time` returns. The derivative assembly is the
/// CPU solver's: `first = sqrt(x)`, `second = x'/2`, `third = x'' * first / 2`.
#[cube(launch)]
pub fn timeopt_progress(
    params: &[f32],
    time: &[f32],
    timing: &[f32],
    polynomial: &[f32],
    nodes: &[f32],
    weights: &[f32],
    requested: &[f32],
    rate: &mut [f32],
    #[comptime] block: usize,
    #[comptime] intervals: usize,
) {
    let batch = extent(params, 0usize);
    let samples = extent(params, 9usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let timing_base = row * SPEED_CONTROLS;
    let time_base = row * (intervals + 1usize);
    let requested_base = row * samples;
    let mut index = lane;
    while index < samples {
        let progress = progress_at_time(
            time,
            polynomial,
            timing,
            timing_base,
            nodes,
            weights,
            intervals,
            time_base,
            requested[requested_base + index],
        );
        let state = squared_speed(polynomial, timing, timing_base, progress);
        let first = maxf(state, 0.0f32).sqrt();
        let second = timing_derivative(polynomial, timing, timing_base, progress, 1usize) * 0.5f32;
        let third = if first > 0.0f32 {
            timing_derivative(polynomial, timing, timing_base, progress, 2usize) * first * 0.5f32
        } else {
            0.0f32
        };
        let out = (requested_base + index) * 4usize;
        rate[out] = progress;
        rate[out + 1usize] = first;
        rate[out + 2usize] = second;
        rate[out + 3usize] = third;
        index += block;
    }
}

/// Dense physical-time interpolation, one workgroup per trajectory.
///
/// A lane whose `mode` is zero uses uniform timing (`knot_dt * spans` seconds per
/// path); any other lane inverts its time table with the fixed five-iteration
/// solve. The basis table and path indexing are the shared host tables, and the
/// final assembly is `physical_derivatives` from `curobo-trajectory`.
#[cube(launch)]
pub fn interpolate(
    params: &[f32],
    controls: &[f32],
    modes: &[f32],
    knot_dt: &[f32],
    timing: &[f32],
    time: &[f32],
    polynomial: &[f32],
    nodes: &[f32],
    weights: &[f32],
    segments: &[f32],
    basis: &[f32],
    seconds: &[f32],
    position: &mut [f32],
    velocity: &mut [f32],
    acceleration: &mut [f32],
    jerk: &mut [f32],
    #[comptime] block: usize,
    #[comptime] intervals: usize,
) {
    let batch = extent(params, 0usize);
    let dof = extent(params, 1usize);
    let control_count = extent(params, 8usize);
    let samples = extent(params, 9usize);
    let row = CUBE_POS as usize;
    let lane = UNIT_POS as usize;
    if row >= batch {
        terminate!();
    }
    let spans = control_count - 3usize;
    let span_scale = spans as f32;
    let lane_base = row * control_count * dof;
    let output_base = row * samples * dof;
    let timing_base = row * SPEED_CONTROLS;
    let time_base = row * (intervals + 1usize);
    let uniform = modes[row] < 0.5f32;
    let uniform_duration = knot_dt[row] * span_scale;
    let mut index = lane;
    while index < samples * dof {
        let sample = index / dof;
        let joint = index - sample * dof;
        let mut rate_first = 0.0f32;
        let mut rate_second = 0.0f32;
        let mut rate_third = 0.0f32;
        if uniform {
            if uniform_duration > 0.0f32 {
                rate_first = 1.0f32 / uniform_duration;
            }
        } else {
            let progress = progress_at_time(
                time,
                polynomial,
                timing,
                timing_base,
                nodes,
                weights,
                intervals,
                time_base,
                seconds[sample],
            );
            let state = squared_speed(polynomial, timing, timing_base, progress);
            rate_first = maxf(state, 0.0f32).sqrt();
            rate_second =
                timing_derivative(polynomial, timing, timing_base, progress, 1usize) * 0.5f32;
            rate_third = if rate_first > 0.0f32 {
                timing_derivative(polynomial, timing, timing_base, progress, 2usize)
                    * rate_first
                    * 0.5f32
            } else {
                0.0f32
            };
        }
        let table = row * samples + sample;
        let segment = u32::cast_from(segments[table]) as usize;
        let base = table * 16usize;
        let s0 = controls[lane_base + segment * dof + joint];
        let s1 = controls[lane_base + (segment + 1usize) * dof + joint];
        let s2 = controls[lane_base + (segment + 2usize) * dof + joint];
        let s3 = controls[lane_base + (segment + 3usize) * dof + joint];
        let c1 = s1 - s0;
        let c2 = s2 - s0;
        let c3 = s3 - s0;
        let normalized_position = dot4(
            basis[base],
            basis[base + 1usize],
            basis[base + 2usize],
            basis[base + 3usize],
            s0,
            s1,
            s2,
            s3,
        );
        let normalized_first = dot4(
            basis[base + 4usize],
            basis[base + 5usize],
            basis[base + 6usize],
            basis[base + 7usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale;
        let normalized_second = dot4(
            basis[base + 8usize],
            basis[base + 9usize],
            basis[base + 10usize],
            basis[base + 11usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale
            * span_scale;
        let normalized_third = dot4(
            basis[base + 12usize],
            basis[base + 13usize],
            basis[base + 14usize],
            basis[base + 15usize],
            0.0f32,
            c1,
            c2,
            c3,
        ) * span_scale
            * span_scale
            * span_scale;
        let speed = rate_first;
        let speed_squared = speed * speed;
        position[output_base + index] = normalized_position;
        velocity[output_base + index] = normalized_first * speed;
        acceleration[output_base + index] =
            normalized_second * speed_squared + normalized_first * rate_second;
        jerk[output_base + index] = normalized_third * speed_squared * speed
            + 3.0f32 * normalized_second * speed * rate_second
            + normalized_first * rate_third;
        index += block;
    }
}
