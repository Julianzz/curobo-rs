// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dense interpolation of a complete spline into caller-owned buffers.
//!
//! This mirrors `SplineTrajectory.interpolate(dt)` in
//! `curobo/_src/trajectory/trajectory_spline.py` and the execution-side
//! contracts in `trajectory_execution_manager.py`. `dt` is a maximum interval in
//! seconds: the final sample count is `ceil(duration / dt) + 1`, and the stored
//! interval is `duration / ceil(duration / dt)`, so the first sample is at zero,
//! the last is exactly the duration, and no gap exceeds the request.
//!
//! A zero-duration time-opt path is stationary: it writes one state at the
//! constant control value with zero derivatives and reports no interval, as the
//! Python API does (`dt=None`) and as the native runtime reports it (`dt=0`).
//! Dense interpolation allocates nothing per request once a plan, a workspace,
//! and a [`JointStateBuffer`] exist; it only reads the spline and writes the
//! buffers. It is also a capture-exclusive operation, so a request issued inside
//! an active graph capture window returns [`Capability::OutsideCapture`] instead
//! of allocating or synchronizing behind the caller's back.

use crate::error::{Capability, TrajectoryError};
use crate::spline::{sample_physical, span_coordinate};
use crate::state_buffer::{JointStateBuffer, require_shape};
use crate::timing::{SPEED_CONTROLS, TimingBasis, TimingRate};
use curobo_types::{JointState, SplineTrajectory, TrajectoryTiming};

/// Context in which an interpolation request is issued.
///
/// Python queries `torch.cuda.is_current_stream_capturing()`; the port takes the
/// state explicitly, so a caller cannot accidentally allocate inside a capture
/// and nothing here reads a device or a stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutionContext {
    /// A host-issued request outside any graph capture window.
    #[default]
    Direct,
    /// A request issued inside an active graph capture window.
    Capture,
}

/// One dense interpolation request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpolationRequest {
    max_dt: f32,
    context: ExecutionContext,
}

impl InterpolationRequest {
    /// Request samples no further apart than `max_dt` seconds, outside capture.
    pub const fn new(max_dt: f32) -> Self {
        Self {
            max_dt,
            context: ExecutionContext::Direct,
        }
    }

    /// Mark this request as issued inside an active graph capture window.
    ///
    /// Such a request is refused with [`Capability::OutsideCapture`]: dense
    /// interpolation allocates checked output and reads the duration, which a
    /// capture cannot record. Prepare the buffer outside capture instead.
    pub const fn within_capture(mut self) -> Self {
        self.context = ExecutionContext::Capture;
        self
    }

    /// Maximum interval in seconds.
    pub const fn max_dt(&self) -> f32 {
        self.max_dt
    }

    /// Execution context of the request.
    pub const fn context(&self) -> ExecutionContext {
        self.context
    }
}

/// Sample count, actual interval, and duration of one dense request.
///
/// A plan reads the trajectory once and touches no output buffer, so a caller
/// can validate a request and size its buffers before writing anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpolationPlan {
    duration: f32,
    samples: usize,
    dt: Option<f32>,
    dof: usize,
}

impl InterpolationPlan {
    /// Plan a dense interpolation without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidDt`] unless `max_dt` is finite and
    /// positive, [`TrajectoryError::Capability`] for a capture-window request, and
    /// [`TrajectoryError::InvalidValue`] unless exactly one trajectory is selected
    /// with finite values and a usable time law.
    pub fn new(
        spline: &SplineTrajectory,
        request: InterpolationRequest,
    ) -> Result<Self, TrajectoryError> {
        if !request.max_dt().is_finite() || request.max_dt() <= 0.0 {
            return Err(TrajectoryError::InvalidDt {
                dt: request.max_dt(),
            });
        }
        if request.context() == ExecutionContext::Capture {
            return Err(TrajectoryError::Capability {
                what: "interpolate",
                capability: Capability::OutsideCapture,
            });
        }
        if spline.batch_size() != 1 {
            return Err(TrajectoryError::InvalidValue {
                what: "spline.batch_size",
                detail: format!(
                    "interpolation needs one selected trajectory, got {}",
                    spline.batch_size()
                ),
            });
        }
        if !spline.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "spline",
                detail: "controls and timing must be finite".to_owned(),
            });
        }
        let dof = spline.dof();
        let duration = lane_duration(spline)?;
        let (samples, dt) = if duration > 0.0 {
            let intervals = (duration / request.max_dt()).ceil();
            if !intervals.is_finite() || intervals < 1.0 {
                return Err(TrajectoryError::InvalidValue {
                    what: "spline.interpolation",
                    detail: "duration and dt must produce at least one interval".to_owned(),
                });
            }
            let intervals = intervals as usize;
            let samples = intervals.checked_add(1).ok_or_else(sample_overflow)?;
            let elements = samples
                .checked_mul(4)
                .and_then(|count| count.checked_mul(dof))
                .ok_or_else(sample_overflow)?;
            if elements > i32::MAX as usize {
                return Err(sample_overflow());
            }
            (samples, Some(duration / intervals as f32))
        } else {
            require_stationary(spline)?;
            (1, None)
        };
        Ok(Self {
            duration,
            samples,
            dt,
            dof,
        })
    }

    /// Physical duration in seconds.
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    /// Number of states written, including both endpoints.
    pub const fn samples(&self) -> usize {
        self.samples
    }

    /// Actual interval in seconds, or `None` for a stationary path.
    ///
    /// This is the documented `dt=None` of the Python API and the `dt=0` of the
    /// native runtime: both mean one state and no sampling interval.
    pub const fn dt(&self) -> Option<f32> {
        self.dt
    }

    /// Joint dimension the plan writes.
    pub const fn dof(&self) -> usize {
        self.dof
    }

    /// Shape `[1, N, D]` of the dense state this plan writes.
    pub fn state_shape(&self) -> [usize; 3] {
        [1, self.samples, self.dof]
    }

    /// Physical time of sample `index`.
    ///
    /// The final sample sits exactly on the duration, so rounding in
    /// `index * actual_dt` can never drop the endpoint. Returns `None` outside
    /// `0..samples`.
    pub fn sample_time(&self, index: usize) -> Option<f32> {
        if index >= self.samples {
            return None;
        }
        if self.samples == 1 {
            return Some(0.0);
        }
        let dt = self.dt?;
        if index + 1 == self.samples {
            Some(self.duration)
        } else {
            Some((index as f32 * dt).min(self.duration))
        }
    }

    /// Allocate the dense state this plan writes.
    ///
    /// This is the one allocation of a dense pass; keep the buffer and reuse it
    /// for later requests with the same shape.
    ///
    /// # Errors
    ///
    /// Returns the [`JointStateBuffer::zeros`] errors.
    pub fn allocate(&self) -> Result<JointStateBuffer, TrajectoryError> {
        Ok(JointStateBuffer::zeros(
            &[1, self.samples],
            self.dof,
            self.dt.is_some(),
        )?)
    }
}

/// Reusable scratch space of one dense interpolation.
///
/// Construction allocates the per-coordinate rows and builds the timing basis
/// once; every later request reuses both, so sampling allocates nothing.
#[derive(Clone, Debug)]
pub struct InterpolationWorkspace {
    rows: Vec<[f32; 4]>,
    basis: TimingBasis,
}

impl InterpolationWorkspace {
    /// Build a workspace for a trajectory with `dof` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for a zero joint dimension.
    pub fn new(dof: usize) -> Result<Self, TrajectoryError> {
        if dof == 0 {
            return Err(TrajectoryError::InvalidValue {
                what: "interpolation.workspace",
                detail: "needs at least one joint coordinate".to_owned(),
            });
        }
        Ok(Self {
            rows: vec![[0.0; 4]; dof],
            basis: TimingBasis::new(),
        })
    }

    /// Joint dimension this workspace holds.
    pub fn dof(&self) -> usize {
        self.rows.len()
    }
}

/// Write a planned dense interpolation into caller-owned buffers.
///
/// The buffers must have [`InterpolationPlan::state_shape`] and a time step
/// exactly when the plan has one. Nothing is allocated and no device or stream
/// is touched; the call only reads the spline and the plan and writes `out`.
///
/// # Errors
///
/// Returns [`TrajectoryError::InvalidValue`] for a plan, workspace, or buffer
/// that does not describe this trajectory, and [`TrajectoryError::Type`] for a
/// buffer of the wrong shape.
pub fn interpolate_into(
    spline: &SplineTrajectory,
    plan: InterpolationPlan,
    out: &mut JointStateBuffer,
    workspace: &mut InterpolationWorkspace,
) -> Result<(), TrajectoryError> {
    if plan.dof() != spline.dof() {
        return Err(TrajectoryError::InvalidValue {
            what: "interpolation.plan",
            detail: format!(
                "plan is for {} joints but the spline has {}",
                plan.dof(),
                spline.dof()
            ),
        });
    }
    if workspace.dof() != plan.dof() {
        return Err(TrajectoryError::InvalidValue {
            what: "interpolation.workspace",
            detail: format!(
                "workspace holds {} joints but the plan writes {}",
                workspace.dof(),
                plan.dof()
            ),
        });
    }
    require_shape("interpolation.output", &plan.state_shape(), out.shape())?;
    if out.dt().is_some() != plan.dt().is_some() {
        return Err(TrajectoryError::InvalidValue {
            what: "interpolation.output",
            detail: "the time step must be present exactly when the plan reports one".to_owned(),
        });
    }
    if let (Some(dt), Some(buffer)) = (plan.dt(), out.dt_mut()) {
        buffer.data_mut()[0] = dt;
    }
    let dof = plan.dof();
    let spans = spline.num_controls() - spline.degree();
    let lane = spline.control_points().data();
    debug_assert_eq!(lane.len(), spline.num_controls() * dof);
    let (position, velocity, acceleration, jerk) = out.tensors_mut();
    let position = position.data_mut();
    let velocity = velocity.data_mut();
    let acceleration = acceleration.data_mut();
    let jerk = jerk.data_mut();
    for index in 0..plan.samples() {
        let rate = sample_rate(spline, plan, index, &workspace.basis)?;
        let coordinate = span_coordinate(rate.progress, spans);
        sample_physical(
            lane,
            dof,
            coordinate,
            spans as f32,
            &rate,
            &mut workspace.rows,
        );
        let offset = index * dof;
        for (joint, row) in workspace.rows.iter().enumerate() {
            position[offset + joint] = row[0];
            velocity[offset + joint] = row[1];
            acceleration[offset + joint] = row[2];
            jerk[offset + joint] = row[3];
        }
    }
    Ok(())
}

/// Interpolate one trajectory into a freshly allocated [`JointState`].
///
/// This is the Python-parity convenience entry point: it allocates the output
/// once and hands it over with the spline's joint names. Long-running callers
/// should keep a plan, a workspace, and a [`JointStateBuffer`] instead and call
/// [`interpolate_into`].
///
/// # Errors
///
/// Returns the [`InterpolationPlan::new`], [`InterpolationPlan::allocate`], and
/// [`interpolate_into`] errors, plus the [`JointState::new`] errors for a
/// joint-name mismatch.
pub fn interpolate(
    spline: &SplineTrajectory,
    request: InterpolationRequest,
) -> Result<(JointState, InterpolationPlan), TrajectoryError> {
    let plan = InterpolationPlan::new(spline, request)?;
    let mut output = plan.allocate()?;
    let mut workspace = InterpolationWorkspace::new(plan.dof())?;
    interpolate_into(spline, plan, &mut output, &mut workspace)?;
    let state = output.into_joint_state(Some(spline.joint_names().to_vec()))?;
    Ok((state, plan))
}

/// One lane's duration, validating the values the time law needs.
///
/// This applies the same value rules as `SplineTrajectory::validate_time_law`
/// without materializing its per-lane duration tensor.
fn lane_duration(spline: &SplineTrajectory) -> Result<f32, TrajectoryError> {
    let spans = (spline.num_controls() - spline.degree()) as f32;
    match spline.timing() {
        TrajectoryTiming::Uniform(uniform) => {
            let interval = uniform.knot_dt().data()[0];
            if !interval.is_finite() || interval <= 0.0 {
                return Err(TrajectoryError::InvalidValue {
                    what: "uniform.knot_dt",
                    detail: "intervals must be finite and positive".to_owned(),
                });
            }
            Ok(interval * spans)
        }
        TrajectoryTiming::TimeOpt(timing) => {
            let controls = &timing.controls().data()[..SPEED_CONTROLS];
            if controls
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(TrajectoryError::InvalidValue {
                    what: "time_opt.controls",
                    detail: "coefficients must be finite and nonnegative".to_owned(),
                });
            }
            let nodes = timing.time().shape()[1];
            let time = &timing.time().data()[..nodes];
            if time.iter().any(|node| !node.is_finite())
                || time[0] != 0.0
                || time.windows(2).any(|pair| pair[1] < pair[0])
            {
                return Err(TrajectoryError::InvalidValue {
                    what: "time_opt.time",
                    detail: "nodes must be finite, start at zero, and be monotone".to_owned(),
                });
            }
            let duration = time[nodes - 1];
            if duration > 0.0 && !controls.iter().any(|value| *value > 0.0) {
                return Err(TrajectoryError::InvalidValue {
                    what: "time_opt.controls",
                    detail: "a moving trajectory needs a positive squared speed".to_owned(),
                });
            }
            Ok(duration)
        }
    }
}

/// Require a zero-duration path to hold one constant control point.
fn require_stationary(spline: &SplineTrajectory) -> Result<(), TrajectoryError> {
    let dof = spline.dof();
    let controls = spline.control_points().data();
    let first = &controls[..dof];
    if controls.chunks_exact(dof).any(|row| row != first) {
        return Err(TrajectoryError::InvalidValue {
            what: "spline.control_points",
            detail: "a zero-duration path requires every control point to be equal".to_owned(),
        });
    }
    Ok(())
}

/// Progress and its time derivatives at sample `index`.
fn sample_rate(
    spline: &SplineTrajectory,
    plan: InterpolationPlan,
    index: usize,
    basis: &TimingBasis,
) -> Result<TimingRate, TrajectoryError> {
    let seconds = plan
        .sample_time(index)
        .ok_or_else(|| TrajectoryError::InvalidValue {
            what: "interpolation.sample",
            detail: format!("index {index} is outside {} samples", plan.samples()),
        })?;
    match spline.timing() {
        TrajectoryTiming::Uniform(_) => {
            let duration = plan.duration();
            Ok(TimingRate {
                progress: (seconds / duration).clamp(0.0, 1.0),
                first: 1.0 / duration,
                second: 0.0,
                third: 0.0,
            })
        }
        TrajectoryTiming::TimeOpt(timing) => {
            let nodes = timing.time().shape()[1];
            basis.progress_at_time(
                &timing.time().data()[..nodes],
                &timing.controls().data()[..SPEED_CONTROLS],
                seconds,
            )
        }
    }
}

/// Typed failure for a request whose element count exceeds the supported range.
fn sample_overflow() -> TrajectoryError {
    TrajectoryError::InvalidValue {
        what: "spline.interpolation",
        detail: "requested interpolation exceeds the supported sample count".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_types::{Tensor, UniformTiming};

    fn linear_spline() -> SplineTrajectory {
        let data: Vec<f32> = (0..7).map(|value| value as f32).collect();
        SplineTrajectory::new(
            Tensor::new(&[1, 7, 1], data).unwrap(),
            vec!["joint".to_owned()],
            TrajectoryTiming::Uniform(
                UniformTiming::new(Tensor::new(&[1], vec![0.1]).unwrap()).unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn plans_round_an_interval_up_and_keep_both_endpoints() {
        let spline = linear_spline();
        let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(0.03)).unwrap();
        assert_eq!(plan.duration(), 0.4);
        assert_eq!(plan.samples(), 15);
        assert_eq!(plan.dt(), Some(0.4 / 14.0));
        assert_eq!(plan.sample_time(0), Some(0.0));
        assert_eq!(plan.sample_time(14), Some(0.4));
        assert_eq!(plan.sample_time(15), None);
    }

    #[test]
    fn invalid_and_capture_requests_fail_before_any_buffer_exists() {
        let spline = linear_spline();
        for dt in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                InterpolationPlan::new(&spline, InterpolationRequest::new(dt)),
                Err(TrajectoryError::InvalidDt { .. })
            ));
        }
        assert!(matches!(
            InterpolationPlan::new(&spline, InterpolationRequest::new(0.01).within_capture()),
            Err(TrajectoryError::Capability {
                capability: Capability::OutsideCapture,
                ..
            })
        ));
    }
}
