// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete cubic control polygons with one physical timing law.

use crate::basis::{CUBIC_DEGREE, CUBIC_SUPPORT, cubic_basis};
use crate::error::TrajectoryError;
use crate::layout::validate_control_count;
use crate::timing::{SPEED_CONTROLS, TimingBasis, TimingRate, physical_derivatives};
use curobo_types::{ShapeError, SplineTrajectory, Tensor, TrajectoryTiming};

/// Path progress expressed as a span index and a span-local coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanCoordinate {
    /// Span index in `0..span_count`.
    pub segment: usize,
    /// Span-local coordinate in `[0, 1]`.
    pub local: f32,
}

/// Decompose normalized path `progress` into its active span.
///
/// `progress` is clamped to `[0, 1]` (a non-finite value maps to zero) and the
/// endpoint stays in the final span at `local == 1`, matching
/// `interpolate_spline_kernel` in
/// `curobo/_src/curobolib/kernels/trajectory/timeopt/trajectory_spline_kernel.cuh`.
#[must_use]
pub fn span_coordinate(progress: f32, span_count: usize) -> SpanCoordinate {
    let span_count = span_count.max(1);
    let progress = if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let coordinate = progress * span_count as f32;
    let segment = (coordinate as usize).min(span_count - 1);
    SpanCoordinate {
        segment,
        local: coordinate - segment as f32,
    }
}

/// A borrowed complete cubic polygon with one physical timing law.
///
/// Controls are `[B, C, D]` and include every boundary support, so the path has
/// `C - 3` spans. Sampling writes into caller buffers; no evaluation allocates.
#[derive(Clone, Copy, Debug)]
pub struct SplinePath<'a> {
    controls: &'a [f32],
    batch: usize,
    count: usize,
    dof: usize,
    timing: &'a TrajectoryTiming,
}

impl<'a> SplinePath<'a> {
    /// Borrow a constructed spline trajectory.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SplinePath::from_parts`].
    pub fn new(spline: &'a SplineTrajectory) -> Result<Self, TrajectoryError> {
        Self::from_parts(spline.control_points(), spline.timing())
    }

    /// Borrow `[B, C, D]` controls and the timing law that describes them.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a non-`[B, C, D]` or empty layout,
    /// [`TrajectoryError::InvalidControlCount`] unless `12 <= C <= 1024`, and
    /// [`TrajectoryError::TimingLength`] when the timing law names another batch
    /// or lacks the `[B, 32]`/`[B, G]` length of the controls.
    pub fn from_parts(
        control_points: &'a Tensor,
        timing: &'a TrajectoryTiming,
    ) -> Result<Self, TrajectoryError> {
        if control_points.rank() != 3 {
            return Err(TrajectoryError::shape(ShapeError::Rank {
                what: "spline.control_points",
                expected: 3,
                got: control_points.shape().to_vec(),
            }));
        }
        let shape = control_points.shape();
        let (batch, count, dof) = (shape[0], shape[1], shape[2]);
        if batch == 0 || count == 0 || dof == 0 {
            return Err(TrajectoryError::shape(ShapeError::EmptyDimension {
                what: "spline.control_points",
                shape: shape.to_vec(),
            }));
        }
        validate_control_count(count)?;
        match timing {
            TrajectoryTiming::Uniform(uniform) => {
                if uniform.batch_size() != batch {
                    return Err(TrajectoryError::TimingLength {
                        what: "uniform.knot_dt",
                        expected: batch,
                        got: uniform.batch_size(),
                    });
                }
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                if time_opt.batch_size() != batch {
                    return Err(TrajectoryError::TimingLength {
                        what: "time_opt.controls",
                        expected: batch,
                        got: time_opt.batch_size(),
                    });
                }
                let time_batch = time_opt.time().shape()[0];
                if time_batch != batch {
                    return Err(TrajectoryError::TimingLength {
                        what: "time_opt.time",
                        expected: batch,
                        got: time_batch,
                    });
                }
            }
        }
        Ok(Self {
            controls: control_points.data(),
            batch,
            count,
            dof,
            timing,
        })
    }

    /// Number of trajectories `B`.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch
    }

    /// Number of complete control points `C`, including boundary support.
    #[must_use]
    pub const fn control_count(&self) -> usize {
        self.count
    }

    /// Number of control coordinates `D`.
    #[must_use]
    pub const fn dof(&self) -> usize {
        self.dof
    }

    /// Active spans `C - 3`.
    #[must_use]
    pub const fn span_count(&self) -> usize {
        self.count - CUBIC_DEGREE
    }

    /// Physical timing law.
    #[must_use]
    pub const fn timing(&self) -> &'a TrajectoryTiming {
        self.timing
    }

    /// One lane's `[C, D]` controls.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a lane outside `0..B`.
    pub fn lane(&self, batch: usize) -> Result<&'a [f32], TrajectoryError> {
        if batch >= self.batch {
            return Err(TrajectoryError::shape(ShapeError::Index {
                what: "spline lane",
                axis: 0,
                index: batch,
                extent: self.batch,
            }));
        }
        let stride = self.count * self.dof;
        Ok(&self.controls[batch * stride..(batch + 1) * stride])
    }

    /// Span-local decomposition of normalized `progress`.
    #[must_use]
    pub fn span(&self, progress: f32) -> SpanCoordinate {
        span_coordinate(progress, self.span_count())
    }

    /// Physical duration of one lane.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a lane outside `0..B`.
    pub fn duration(&self, batch: usize) -> Result<f32, TrajectoryError> {
        self.lane(batch)?;
        Ok(match self.timing {
            TrajectoryTiming::Uniform(uniform) => {
                uniform.knot_dt().data()[batch] * self.span_count() as f32
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                let nodes = time_opt.time().shape()[1];
                time_opt.time().data()[batch * nodes + nodes - 1]
            }
        })
    }

    /// Write one lane's position and its first three derivatives with respect to
    /// normalized path progress.
    ///
    /// `out[d]` receives `[P, dP/ds, d2P/ds2, d3P/ds3]` for coordinate `d`; the
    /// caller owns the `D` rows, so sampling allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a lane outside `0..B`,
    /// [`TrajectoryError::InvalidValue`] for a non-finite progress or an output
    /// buffer whose length is not `D`.
    pub fn sample_progress(
        &self,
        batch: usize,
        progress: f32,
        out: &mut [[f32; 4]],
    ) -> Result<(), TrajectoryError> {
        let lane = self.lane(batch)?;
        self.check_sample(progress, out.len())?;
        let coordinate = self.span(progress);
        let basis = cubic_basis(coordinate.local);
        let spans = self.span_count() as f32;
        for (index, slot) in out.iter_mut().enumerate() {
            let (support, centered) = gather(lane, coordinate.segment, self.dof, index);
            *slot = [
                dot(&basis.position, &support),
                dot(&basis.velocity, &centered) * spans,
                dot(&basis.acceleration, &centered) * spans * spans,
                dot(&basis.jerk, &centered) * spans * spans * spans,
            ];
        }
        Ok(())
    }

    /// Progress and its time derivatives at one physical time.
    ///
    /// Uniform timing advances at `1 / duration` per second; optimized timing
    /// inverts the integrated squared-speed table and needs `basis`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a lane outside `0..B`,
    /// [`TrajectoryError::InvalidValue`] for non-finite or negative durations and
    /// non-finite times, and the [`TimingBasis::progress_at_time`] errors for a
    /// malformed optimized timing law.
    pub fn progress_rate(
        &self,
        batch: usize,
        seconds: f32,
        basis: &TimingBasis,
    ) -> Result<TimingRate, TrajectoryError> {
        self.lane(batch)?;
        if !seconds.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "spline.time",
                detail: "must be finite".to_owned(),
            });
        }
        match self.timing {
            TrajectoryTiming::Uniform(uniform) => {
                let duration = uniform.knot_dt().data()[batch] * self.span_count() as f32;
                if !duration.is_finite() || duration < 0.0 {
                    return Err(TrajectoryError::InvalidValue {
                        what: "uniform.knot_dt",
                        detail: "duration must be finite and nonnegative".to_owned(),
                    });
                }
                if duration == 0.0 {
                    return Ok(TimingRate::default());
                }
                Ok(TimingRate {
                    progress: (seconds / duration).clamp(0.0, 1.0),
                    first: 1.0 / duration,
                    second: 0.0,
                    third: 0.0,
                })
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                let nodes = time_opt.time().shape()[1];
                let time = &time_opt.time().data()[batch * nodes..(batch + 1) * nodes];
                let controls = &time_opt.controls().data()
                    [batch * SPEED_CONTROLS..(batch + 1) * SPEED_CONTROLS];
                basis.progress_at_time(time, controls, seconds)
            }
        }
    }

    /// Write one lane's physical position, velocity, acceleration, and jerk at
    /// `seconds`.
    ///
    /// Outside the horizon the endpoint state is held, matching the dense
    /// interpolation kernel. `out[d]` receives `[P, dP/dt, d2P/dt2, d3P/dt3]`.
    ///
    /// # Errors
    ///
    /// Returns the [`SplinePath::progress_rate`] errors and
    /// [`TrajectoryError::InvalidValue`] when `out` does not have `D` rows.
    pub fn sample_time(
        &self,
        batch: usize,
        seconds: f32,
        basis: &TimingBasis,
        out: &mut [[f32; 4]],
    ) -> Result<(), TrajectoryError> {
        let rate = self.progress_rate(batch, seconds, basis)?;
        let lane = self.lane(batch)?;
        if out.len() != self.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "spline.sample",
                detail: format!("needs {} rows, found {}", self.dof, out.len()),
            });
        }
        sample_physical(
            lane,
            self.dof,
            self.span(rate.progress),
            self.span_count() as f32,
            &rate,
            out,
        );
        Ok(())
    }

    /// Validate a progress sample request before any indexing.
    fn check_sample(&self, progress: f32, rows: usize) -> Result<(), TrajectoryError> {
        if !progress.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "spline.progress",
                detail: "must be finite".to_owned(),
            });
        }
        if rows != self.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "spline.sample",
                detail: format!("needs {} rows, found {rows}", self.dof),
            });
        }
        Ok(())
    }
}

/// Gather one coordinate's four supporting controls and the centered copy used
/// by every derivative.
///
/// Subtracting the first support leaves derivative sums unchanged (their basis
/// rows sum to zero) and keeps small derivative terms alive in `f32`, as the
/// CUDA interpolation kernel does.
fn gather(
    lane: &[f32],
    segment: usize,
    dof: usize,
    index: usize,
) -> ([f32; CUBIC_SUPPORT], [f32; CUBIC_SUPPORT]) {
    let mut support = [0.0; CUBIC_SUPPORT];
    for (offset, slot) in support.iter_mut().enumerate() {
        *slot = lane[(segment + offset) * dof + index];
    }
    let anchor = support[0];
    let mut centered = support;
    for value in &mut centered {
        *value -= anchor;
    }
    (support, centered)
}

/// Dot product of one basis row and its supporting controls.
fn dot(weights: &[f32; CUBIC_SUPPORT], values: &[f32; CUBIC_SUPPORT]) -> f32 {
    let mut sum = 0.0;
    for (weight, value) in weights.iter().zip(values.iter()) {
        sum += weight * value;
    }
    sum
}

/// Write one lane's physical state at `coordinate` into caller-owned `out`.
///
/// `lane` is `[count, dof]` row-major and `out` holds one `[P, dP/dt, d2P/dt2,
/// d3P/dt3]` row per coordinate. This is the dense-interpolation body shared by
/// [`SplinePath::sample_time`] and [`crate::interpolate_into`], which accepts any
/// cubic control count rather than only the optimizer's `12..=1024` polygon.
pub(crate) fn sample_physical(
    lane: &[f32],
    dof: usize,
    coordinate: SpanCoordinate,
    spans: f32,
    rate: &TimingRate,
    out: &mut [[f32; 4]],
) {
    let basis_values = cubic_basis(coordinate.local);
    for (index, slot) in out.iter_mut().enumerate() {
        let (support, centered) = gather(lane, coordinate.segment, dof, index);
        let normalized = [
            dot(&basis_values.position, &support),
            dot(&basis_values.velocity, &centered) * spans,
            dot(&basis_values.acceleration, &centered) * spans * spans,
            dot(&basis_values.jerk, &centered) * spans * spans * spans,
        ];
        *slot = physical_derivatives(&normalized, rate);
    }
}
