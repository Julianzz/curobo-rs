// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical timing laws: uniform intervals and the clamped cubic squared speed.

use crate::basis::{CUBIC_DEGREE, CUBIC_SUPPORT};
use crate::error::TrajectoryError;

/// Coefficients of the clamped cubic squared-speed profile.
///
/// Matches `SPEED_CONTROLS` in `curobo_types::TimeOptTiming` and
/// `CubicTimingBasis(32, ...)` in `curobo/_src/trajectory/timeopt/timeopt_basis.py`.
pub const SPEED_CONTROLS: usize = 32;

/// Spans of the clamped cubic squared-speed profile.
pub const SPEED_SPANS: usize = SPEED_CONTROLS - CUBIC_DEGREE;

/// Sixth-order Gauss-Legendre nodes mapped to `[0, 1]`, as
/// `np.polynomial.legendre.leggauss(6)` is mapped in Python.
pub(crate) const GAUSS_NODES: [f32; 6] = [
    0.033_765_243,
    0.169_395_31,
    0.380_690_4,
    0.619_309_6,
    0.830_604_7,
    0.966_234_76,
];

/// Weights paired with [`GAUSS_NODES`] on `[0, 1]`.
pub(crate) const GAUSS_WEIGHTS: [f32; 6] = [
    0.085_662_25,
    0.180_380_79,
    0.233_956_97,
    0.233_956_97,
    0.180_380_79,
    0.085_662_25,
];

/// Iterations of the fixed-point progress solve, matching `progress_at_time`.
const PROGRESS_ITERATIONS: usize = 5;

/// Squared speed and its first two derivatives with respect to progress.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimingState {
    /// `x(s) = (ds/dt)^2`.
    pub squared_speed: f32,
    /// `dx/ds`.
    pub first: f32,
    /// `d2x/ds2`.
    pub second: f32,
}

/// Normalized progress and its time derivatives at one physical time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimingRate {
    /// Progress in `[0, 1]`.
    pub progress: f32,
    /// `ds/dt`.
    pub first: f32,
    /// `d2s/dt2`.
    pub second: f32,
    /// `d3s/dt3`.
    pub third: f32,
}

/// Clamped cubic squared-speed basis on `[0, 1]` with 32 coefficients.
///
/// The cubic coefficients of every span are precomputed once, mirroring the
/// static `polynomial` table the CUDA time-opt path exports; evaluation is a
/// multiply-add chain over four active coefficients and allocates nothing.
#[derive(Clone, Copy, Debug)]
pub struct TimingBasis {
    /// `[span][power][active coefficient]`, power `0..=3` is `local^3..=local^0`.
    coefficients: [[[f32; CUBIC_SUPPORT]; 4]; SPEED_SPANS],
}

impl Default for TimingBasis {
    fn default() -> Self {
        Self::new()
    }
}

impl TimingBasis {
    /// Evaluate every span polynomial from the clamped cubic knot vector.
    #[must_use]
    pub fn new() -> Self {
        let mut coefficients = [[[0.0; CUBIC_SUPPORT]; 4]; SPEED_SPANS];
        for (span, row) in coefficients.iter_mut().enumerate() {
            let sample = span as f32 / SPEED_SPANS as f32;
            for (active, index) in (span..span + CUBIC_SUPPORT).enumerate() {
                row[0][active] = basis_derivative(index, CUBIC_DEGREE, 3, sample) / 6.0;
                row[1][active] = basis_derivative(index, CUBIC_DEGREE, 2, sample) / 2.0;
                row[2][active] = basis_derivative(index, CUBIC_DEGREE, 1, sample);
                row[3][active] = basis_value(index, CUBIC_DEGREE, sample);
            }
        }
        Self { coefficients }
    }

    /// Squared speed and its progress derivatives at normalized `progress`.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::TimingLength`] unless `coefficients` holds
    /// [`SPEED_CONTROLS`] values and [`TrajectoryError::InvalidValue`] for a
    /// non-finite progress.
    pub fn state(
        &self,
        progress: f32,
        coefficients: &[f32],
    ) -> Result<TimingState, TrajectoryError> {
        if coefficients.len() != SPEED_CONTROLS {
            return Err(TrajectoryError::TimingLength {
                what: "time_opt.controls",
                expected: SPEED_CONTROLS,
                got: coefficients.len(),
            });
        }
        if !progress.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.progress",
                detail: "must be finite".to_owned(),
            });
        }
        let sample = progress.clamp(0.0, 1.0);
        let span = breakpoint_span(sample);
        let local = sample - span as f32 / SPEED_SPANS as f32;
        let row = &self.coefficients[span];
        let mut state = TimingState::default();
        for (active, coefficient) in coefficients[span..span + CUBIC_SUPPORT].iter().enumerate() {
            let cubic = row[0][active];
            let quadratic = row[1][active];
            let linear = row[2][active];
            let constant = row[3][active];
            state.squared_speed +=
                (((cubic * local + quadratic) * local + linear) * local + constant) * coefficient;
            state.first += ((3.0 * cubic * local + 2.0 * quadratic) * local + linear) * coefficient;
            state.second += (6.0 * cubic * local + 2.0 * quadratic) * coefficient;
        }
        Ok(state)
    }

    /// Value and first two derivatives of the four active coefficients at `sample`.
    ///
    /// Evaluates the clamped cubic basis directly, as the exported `basis` tensor
    /// gathers `CubicTimingBasis.spline(points, nu=k)` columns in
    /// `curobo/_src/trajectory/timeopt/timeopt_solver.py`. Coefficients are
    /// returned in the order of the support window `point_first..point_first + 4`.
    #[must_use]
    pub fn basis_at(
        &self,
        sample: f32,
    ) -> (
        [f32; CUBIC_SUPPORT],
        [f32; CUBIC_SUPPORT],
        [f32; CUBIC_SUPPORT],
    ) {
        let sample = if sample.is_finite() {
            sample.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let span = breakpoint_span(sample);
        let mut value = [0.0; CUBIC_SUPPORT];
        let mut first = [0.0; CUBIC_SUPPORT];
        let mut second = [0.0; CUBIC_SUPPORT];
        for slot in 0..CUBIC_SUPPORT {
            let index = span + slot;
            value[slot] = basis_value(index, CUBIC_DEGREE, sample);
            first[slot] = basis_derivative(index, CUBIC_DEGREE, 1, sample);
            second[slot] = basis_derivative(index, CUBIC_DEGREE, 2, sample);
        }
        (value, first, second)
    }

    /// Dense `[span][power][control]` cubic table.
    ///
    /// Only the four controls of a span are nonzero. Row order is the third
    /// derivative over six, the second over two, the first derivative, then the
    /// value, matching the exported `polynomial` tensor of the CUDA time-opt path.
    #[must_use]
    pub fn polynomial(&self) -> &[[[f32; CUBIC_SUPPORT]; 4]; SPEED_SPANS] {
        &self.coefficients
    }

    /// Invert the integrated time table at `seconds`.
    ///
    /// `time` holds increasing seconds at uniform progress nodes, starting at
    /// zero. This follows `progress_at_time` in
    /// `curobo/_src/curobolib/kernels/trajectory/timeopt/timeopt_path_helpers.cuh`:
    /// a table lookup seeds a progress in the same interval, then five
    /// Gauss-Legendre corrected fixed-point iterations refine it.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::TimingLength`] unless `coefficients` holds
    /// [`SPEED_CONTROLS`] values and `time` holds at least two nodes, and
    /// [`TrajectoryError::InvalidValue`] for non-finite or non-monotone tables
    /// or a non-finite time.
    pub fn progress_at_time(
        &self,
        time: &[f32],
        coefficients: &[f32],
        seconds: f32,
    ) -> Result<TimingRate, TrajectoryError> {
        if coefficients.len() != SPEED_CONTROLS {
            return Err(TrajectoryError::TimingLength {
                what: "time_opt.controls",
                expected: SPEED_CONTROLS,
                got: coefficients.len(),
            });
        }
        if time.len() < 2 {
            return Err(TrajectoryError::TimingLength {
                what: "time_opt.time",
                expected: 2,
                got: time.len(),
            });
        }
        if !seconds.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.seconds",
                detail: "must be finite".to_owned(),
            });
        }
        if time.iter().any(|node| !node.is_finite())
            || time.windows(2).any(|pair| pair[1] < pair[0])
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.time",
                detail: "nodes must be finite and nondecreasing".to_owned(),
            });
        }
        let intervals = time.len() - 1;
        let duration = time[intervals];
        if duration <= 0.0 {
            return Ok(TimingRate::default());
        }
        let target = seconds.clamp(0.0, duration);
        let mut low = 0;
        let mut high = intervals;
        while low < high {
            let middle = (low + high).div_ceil(2);
            if time[middle] <= target {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        let cell = low.min(intervals - 1);
        let left = cell as f32 / intervals as f32;
        let right = (cell + 1) as f32 / intervals as f32;
        let width = (time[cell + 1] - time[cell]).max(1e-20);
        let mut progress = left + (right - left) * (target - time[cell]) / width;
        for _ in 0..PROGRESS_ITERATIONS {
            let mut elapsed = 0.0;
            for (node, weight) in GAUSS_NODES.iter().zip(GAUSS_WEIGHTS.iter()) {
                let sample = left + (progress - left) * node;
                let state = self.state(sample, coefficients)?;
                elapsed += weight / state.squared_speed.max(1e-20).sqrt();
            }
            let state = self.state(progress, coefficients)?;
            let correction = (time[cell] + (progress - left) * elapsed - target)
                * state.squared_speed.max(1e-20).sqrt();
            progress = (progress - correction).clamp(left, right);
        }
        if target <= 0.0 {
            progress = 0.0;
        } else if target >= duration {
            progress = 1.0;
        }
        let state = self.state(progress, coefficients)?;
        let first = state.squared_speed.max(0.0).sqrt();
        let second = state.first * 0.5;
        let third = if first > 0.0 {
            state.second * first * 0.5
        } else {
            0.0
        };
        Ok(TimingRate {
            progress,
            first,
            second,
            third,
        })
    }
}

/// Combine a normalized path derivative with a progress rate into physical units.
///
/// `normalized` is `[position, dP/ds, d2P/ds2, d3P/ds3]` in normalized progress;
/// the result is the same stack in physical seconds.
#[must_use]
pub fn physical_derivatives(normalized: &[f32; 4], rate: &TimingRate) -> [f32; 4] {
    let speed = rate.first;
    let acceleration = rate.second;
    let jerk = normalized[3] * speed * speed * speed
        + 3.0 * normalized[2] * speed * acceleration
        + normalized[1] * rate.third;
    [
        normalized[0],
        normalized[1] * speed,
        normalized[2] * speed * speed + normalized[1] * acceleration,
        jerk,
    ]
}

/// Span index of `sample`, tolerant of a breakpoint rounded just below itself.
///
/// `s = k / 29` can land a few ulps under `k` after a float32 division, which
/// would place an exact breakpoint in the previous span. The offset is far below
/// one span (every grid gap is at least `1 / (29 * 64)`), so it only recovers
/// the intended index. The C++/CUDA sampler truncates without this epsilon;
/// the difference is a known cross-runtime gap at exact breakpoints.
pub(crate) fn breakpoint_span(sample: f32) -> usize {
    (((sample * SPEED_SPANS as f32) + 1.0e-6) as usize).min(SPEED_SPANS - 1)
}

/// Value of knot `index` in the clamped cubic speed basis.
///
/// Knots are `[0, 0, 0, linspace(0, 1, 30), 1, 1, 1]`, so index `3 + k` holds
/// `k / 29` and both endpoints have multiplicity four.
fn knot(index: usize) -> f32 {
    if index < CUBIC_DEGREE {
        0.0
    } else if index <= SPEED_SPANS + CUBIC_DEGREE {
        (index - CUBIC_DEGREE) as f32 / SPEED_SPANS as f32
    } else {
        1.0
    }
}

/// Cox-de Boor value of basis function `index` of `degree` at `sample`.
///
/// The final knot interval is closed on the right so the endpoint at `sample == 1`
/// evaluates to the limit from inside the domain, as the exported table does.
fn basis_value(index: usize, degree: usize, sample: f32) -> f32 {
    if degree == 0 {
        let left = knot(index);
        let right = knot(index + 1);
        let closed = sample == 1.0 && right == 1.0 && left < 1.0;
        return if sample >= left && (sample < right || closed) {
            1.0
        } else {
            0.0
        };
    }
    let mut value = 0.0;
    let left = knot(index + degree) - knot(index);
    if left != 0.0 {
        value += (sample - knot(index)) / left * basis_value(index, degree - 1, sample);
    }
    let right = knot(index + degree + 1) - knot(index + 1);
    if right != 0.0 {
        value += (knot(index + degree + 1) - sample) / right
            * basis_value(index + 1, degree - 1, sample);
    }
    value
}

/// Derivative of order `order` of basis function `index` at `sample`.
fn basis_derivative(index: usize, degree: usize, order: usize, sample: f32) -> f32 {
    if order == 0 {
        return basis_value(index, degree, sample);
    }
    if degree == 0 {
        return 0.0;
    }
    let mut derivative = 0.0;
    let left = knot(index + degree) - knot(index);
    if left != 0.0 {
        derivative += basis_derivative(index, degree - 1, order - 1, sample) / left;
    }
    let right = knot(index + degree + 1) - knot(index + 1);
    if right != 0.0 {
        derivative -= basis_derivative(index + 1, degree - 1, order - 1, sample) / right;
    }
    degree as f32 * derivative
}
