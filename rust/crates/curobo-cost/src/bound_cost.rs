// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scalar bound and regularization kernels of `warp_bound_util.py`.

/// Shrink a bound by an activation distance expressed as a fraction of its range.
pub(crate) fn shrink(lower: f32, upper: f32, activation_distance: f32) -> (f32, f32) {
    let range = upper - lower;
    (
        lower + activation_distance * range,
        upper - activation_distance * range,
    )
}

/// Accumulate a quadratic hinge on one bound and its derivative.
pub(crate) fn accumulate_bound(
    value: f32,
    lower: f32,
    upper: f32,
    weight: f32,
    cost: &mut f32,
    gradient: &mut f32,
) {
    let delta = if value < lower {
        value - lower
    } else if value > upper {
        value - upper
    } else {
        return;
    };
    *cost += 0.5 * weight * delta * delta;
    *gradient += weight * delta;
}

/// Accumulate `0.5 * weight * value^2` and its derivative.
pub(crate) fn accumulate_squared(value: f32, weight: f32, cost: &mut f32, gradient: &mut f32) {
    let scaled = weight * value;
    *cost += 0.5 * scaled * value;
    *gradient += scaled;
}

/// Accumulate the electrical-energy regularization `weight * (tau * v * dt)^2`.
pub(crate) fn accumulate_energy(
    torque: f32,
    velocity: f32,
    dt: f32,
    weight: f32,
    cost: &mut f32,
    gradient_torque: &mut f32,
    gradient_velocity: &mut f32,
) {
    let energy = torque * velocity * dt;
    *cost += weight * energy * energy;
    *gradient_torque += 2.0 * weight * energy * velocity * dt;
    *gradient_velocity += 2.0 * weight * energy * torque * dt;
}
