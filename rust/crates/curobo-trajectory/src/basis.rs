// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cubic cardinal B-spline basis shared by boundary support and dense output.

/// Degree of the trajectories this crate represents.
///
/// Mirrors the cubic degree of `curobo_types::SplineTrajectory`; the port only
/// accepts cubic complete control polygons.
pub const CUBIC_DEGREE: usize = 3;

/// Number of control points that influence one cubic span.
pub const CUBIC_SUPPORT: usize = CUBIC_DEGREE + 1;

/// Cubic basis values and their first three derivatives at one span coordinate.
///
/// Row `k` multiplies the four supporting controls of derivative order `k`, with
/// respect to the span-local coordinate in `[0, 1]`. The physical derivative is
/// `row / (span_dt)^k`, where `span_dt` is the seconds per span.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CubicBasis {
    /// Position basis: the four cubic cardinal polynomials.
    pub position: [f32; CUBIC_SUPPORT],
    /// First-derivative basis.
    pub velocity: [f32; CUBIC_SUPPORT],
    /// Second-derivative basis.
    pub acceleration: [f32; CUBIC_SUPPORT],
    /// Third-derivative basis; constant for a cubic.
    pub jerk: [f32; CUBIC_SUPPORT],
}

/// Evaluate the factored cubic basis at span-local `t` in `[0, 1]`.
///
/// The expressions are the `FACTORED` backend of
/// `curobo/_src/curobolib/kernels/trajectory/bspline/basis/bspline_basis_factored.cuh`.
#[must_use]
pub fn cubic_basis(t: f32) -> CubicBasis {
    const ONE_SIXTH: f32 = 1.0 / 6.0;
    const ONE_HALF: f32 = 0.5;
    let one_minus_t = 1.0 - t;
    let one_minus_t_sq = one_minus_t * one_minus_t;
    let t_sq = t * t;
    let t_cu = t_sq * t;
    CubicBasis {
        position: [
            ONE_SIXTH * one_minus_t_sq * one_minus_t,
            ONE_SIXTH * (4.0 - 6.0 * t_sq + 3.0 * t_cu),
            ONE_SIXTH * (1.0 + 3.0 * t + 3.0 * t_sq - 3.0 * t_cu),
            ONE_SIXTH * t_cu,
        ],
        velocity: [
            -ONE_HALF * one_minus_t_sq,
            ONE_HALF * (3.0 * t_sq - 4.0 * t),
            ONE_HALF * (1.0 + 2.0 * t - 3.0 * t_sq),
            ONE_HALF * t_sq,
        ],
        acceleration: [1.0 - t, 3.0 * t - 2.0, 1.0 - 3.0 * t, t],
        jerk: [-1.0, 3.0, -3.0, 1.0],
    }
}
