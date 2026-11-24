// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cubic spline trajectories with exactly one physical timing law.

use crate::error::{NameError, ShapeError, TypeError};
use crate::tensor::{Tensor, require_nonzero_dims};

/// Spatial degree the port supports; only cubic controls are valid.
pub const CUBIC_DEGREE: usize = 3;

/// Minimum control count for a cubic spline: degree plus one boundary support.
pub const MIN_CONTROLS: usize = 4;

/// Number of coefficients in a squared-speed polynomial.
pub const SPEED_CONTROLS: usize = 32;

/// Uniform physical timing: one interval in seconds per cardinal spatial span.
#[derive(Clone, Debug, PartialEq)]
pub struct UniformTiming {
    knot_dt: Tensor,
}

impl UniformTiming {
    /// Build uniform timing from a `[B]` interval vector.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] unless `knot_dt` is a nonempty rank-1 tensor.
    pub fn new(knot_dt: Tensor) -> Result<Self, TypeError> {
        if knot_dt.rank() != 1 {
            return Err(ShapeError::Rank {
                what: "uniform.knot_dt",
                expected: 1,
                got: knot_dt.shape().to_vec(),
            }
            .into());
        }
        require_nonzero_dims(&knot_dt, "uniform.knot_dt")?;
        Ok(Self { knot_dt })
    }

    /// Interval vector `[B]` in seconds.
    pub fn knot_dt(&self) -> &Tensor {
        &self.knot_dt
    }

    /// Mutable interval vector `[B]` in seconds.
    pub fn knot_dt_mut(&mut self) -> &mut Tensor {
        &mut self.knot_dt
    }

    /// Number of trajectories `B`.
    pub fn batch_size(&self) -> usize {
        self.knot_dt.shape()[0]
    }
}

/// Optimized physical timing: a squared-speed law and its integrated time.
///
/// `controls` holds the `[B, 32]` coefficients of `x(s) = (ds/dt)^2` on
/// normalized progress, and `time` holds `[B, G]` integrated seconds at
/// `G >= 2` uniform progress nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeOptTiming {
    controls: Tensor,
    time: Tensor,
}

impl TimeOptTiming {
    /// Build optimized timing from `[B, 32]` coefficients and `[B, G]` nodes.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] for any rank, coefficient-count, node-count, or
    /// batch mismatch.
    pub fn new(controls: Tensor, time: Tensor) -> Result<Self, TypeError> {
        if controls.rank() != 2 {
            return Err(ShapeError::Rank {
                what: "time_opt.controls",
                expected: 2,
                got: controls.shape().to_vec(),
            }
            .into());
        }
        if controls.shape()[1] != SPEED_CONTROLS {
            return Err(ShapeError::LastDimension {
                what: "time_opt.controls",
                expected: SPEED_CONTROLS,
                got: controls.shape()[1],
            }
            .into());
        }
        if time.rank() != 2 {
            return Err(ShapeError::Rank {
                what: "time_opt.time",
                expected: 2,
                got: time.shape().to_vec(),
            }
            .into());
        }
        if time.shape()[1] < 2 {
            return Err(ShapeError::TooSmall {
                what: "time_opt.time",
                axis: 1,
                minimum: 2,
                got: time.shape()[1],
            }
            .into());
        }
        require_nonzero_dims(&controls, "time_opt.controls")?;
        require_nonzero_dims(&time, "time_opt.time")?;
        if controls.shape()[0] != time.shape()[0] {
            return Err(ShapeError::Mismatch {
                what: "time_opt batch",
                expected: vec![controls.shape()[0]],
                got: vec![time.shape()[0]],
            }
            .into());
        }
        Ok(Self { controls, time })
    }

    /// Squared-speed coefficients `[B, 32]`.
    pub fn controls(&self) -> &Tensor {
        &self.controls
    }

    /// Integrated seconds `[B, G]` at uniform progress nodes.
    pub fn time(&self) -> &Tensor {
        &self.time
    }

    /// Number of trajectories `B`.
    pub fn batch_size(&self) -> usize {
        self.controls.shape()[0]
    }
}

/// The one physical timing representation a spline carries.
#[derive(Clone, Debug, PartialEq)]
pub enum TrajectoryTiming {
    /// Uniform seconds per span.
    Uniform(UniformTiming),
    /// Optimized squared-speed law.
    TimeOpt(TimeOptTiming),
}

impl TrajectoryTiming {
    /// Number of trajectories `B`.
    pub fn batch_size(&self) -> usize {
        match self {
            Self::Uniform(timing) => timing.batch_size(),
            Self::TimeOpt(timing) => timing.batch_size(),
        }
    }
}

impl From<UniformTiming> for TrajectoryTiming {
    fn from(timing: UniformTiming) -> Self {
        Self::Uniform(timing)
    }
}

impl From<TimeOptTiming> for TrajectoryTiming {
    fn from(timing: TimeOptTiming) -> Self {
        Self::TimeOpt(timing)
    }
}

/// A complete cubic spline path with physical timing.
///
/// `control_points` is `[B, C, D]` and includes every boundary support, so a
/// cubic path needs `C >= 4`. `joint_names` names the `D` control coordinates
/// exactly once. The timing law must describe the same `B` trajectories.
#[derive(Clone, Debug, PartialEq)]
pub struct SplineTrajectory {
    control_points: Tensor,
    joint_names: Vec<String>,
    timing: TrajectoryTiming,
    degree: usize,
}

impl SplineTrajectory {
    /// Build a cubic spline from `[B, C, D]` controls, joint names, and timing.
    ///
    /// # Errors
    ///
    /// Returns the [`SplineTrajectory::new_with_degree`] errors.
    pub fn new(
        control_points: Tensor,
        joint_names: Vec<String>,
        timing: TrajectoryTiming,
    ) -> Result<Self, TypeError> {
        Self::new_with_degree(control_points, joint_names, timing, CUBIC_DEGREE)
    }

    /// Build a spline whose spatial degree must be cubic.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for a non-cubic degree or too few controls,
    /// a [`ShapeError`] unless the controls are `[B, C, D]` with no zero
    /// dimension and the timing matches `B`, and a [`NameError`] unless the
    /// joint names uniquely cover `D`.
    pub fn new_with_degree(
        control_points: Tensor,
        joint_names: Vec<String>,
        timing: TrajectoryTiming,
        degree: usize,
    ) -> Result<Self, TypeError> {
        if degree != CUBIC_DEGREE {
            return Err(TypeError::value(
                "degree",
                format!("only cubic splines are supported, got degree {degree}"),
            ));
        }
        if control_points.rank() != 3 {
            return Err(ShapeError::Rank {
                what: "spline.control_points",
                expected: 3,
                got: control_points.shape().to_vec(),
            }
            .into());
        }
        require_nonzero_dims(&control_points, "spline.control_points")?;
        let [batch, controls, dof] = control_points.shape() else {
            unreachable!("control points are always three-dimensional")
        };
        if *controls < MIN_CONTROLS {
            return Err(TypeError::value(
                "control_points",
                format!("a cubic spline needs at least {MIN_CONTROLS} controls, got {controls}"),
            ));
        }
        if joint_names.len() != *dof {
            return Err(NameError::JointCount {
                names: joint_names.len(),
                coordinates: *dof,
            }
            .into());
        }
        for (index, name) in joint_names.iter().enumerate() {
            if name.is_empty() {
                return Err(NameError::EmptyJointName { index }.into());
            }
            if joint_names[..index].contains(name) {
                return Err(NameError::DuplicateJoint { name: name.clone() }.into());
            }
        }
        match &timing {
            TrajectoryTiming::Uniform(uniform) => {
                if uniform.batch_size() != *batch {
                    return Err(ShapeError::Mismatch {
                        what: "uniform.knot_dt",
                        expected: vec![*batch],
                        got: uniform.knot_dt().shape().to_vec(),
                    }
                    .into());
                }
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                if time_opt.batch_size() != *batch {
                    return Err(ShapeError::Mismatch {
                        what: "time_opt batch",
                        expected: vec![*batch],
                        got: vec![time_opt.batch_size()],
                    }
                    .into());
                }
            }
        }
        Ok(Self {
            control_points,
            joint_names,
            timing,
            degree,
        })
    }

    /// Control points `[B, C, D]`, including boundary support.
    pub fn control_points(&self) -> &Tensor {
        &self.control_points
    }

    /// Mutable control points `[B, C, D]`.
    pub fn control_points_mut(&mut self) -> &mut Tensor {
        &mut self.control_points
    }

    /// Joint names in control-coordinate order.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Physical timing law.
    pub fn timing(&self) -> &TrajectoryTiming {
        &self.timing
    }

    /// Mutable physical timing law.
    pub fn timing_mut(&mut self) -> &mut TrajectoryTiming {
        &mut self.timing
    }

    /// Spatial degree; always [`CUBIC_DEGREE`].
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Number of trajectories `B`.
    pub fn batch_size(&self) -> usize {
        self.control_points.shape()[0]
    }

    /// Number of control points `C`.
    pub fn num_controls(&self) -> usize {
        self.control_points.shape()[1]
    }

    /// Number of control coordinates `D`.
    pub fn dof(&self) -> usize {
        self.control_points.shape()[2]
    }

    /// Whether every control and timing value is finite.
    pub fn is_finite(&self) -> bool {
        let timing_finite = match &self.timing {
            TrajectoryTiming::Uniform(uniform) => uniform.knot_dt().is_finite(),
            TrajectoryTiming::TimeOpt(time_opt) => {
                time_opt.controls().is_finite() && time_opt.time().is_finite()
            }
        };
        self.control_points.is_finite() && timing_finite
    }

    /// Physical duration `[B]` on the trajectory's time law.
    pub fn duration(&self) -> Tensor {
        let batch = self.batch_size();
        match &self.timing {
            TrajectoryTiming::Uniform(uniform) => {
                let scale = (self.num_controls() - self.degree) as f32;
                let data = uniform
                    .knot_dt()
                    .data()
                    .iter()
                    .map(|interval| interval * scale)
                    .collect();
                Tensor::new(&[batch], data).expect("uniform duration matches the validated batch")
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                let nodes = time_opt.time().shape()[1];
                let data = (0..batch)
                    .map(|lane| time_opt.time().data()[lane * nodes + nodes - 1])
                    .collect();
                Tensor::new(&[batch], data).expect("time-opt duration matches the validated batch")
            }
        }
    }

    /// Select trajectories by lane index, keeping controls and timing aligned.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for an empty selection and a [`ShapeError`]
    /// for an out-of-bounds lane.
    pub fn select_lanes(&self, lanes: &[usize]) -> Result<Self, TypeError> {
        if lanes.is_empty() {
            return Err(TypeError::value("lanes", "must not be empty"));
        }
        let control_points = self.control_points.gather(0, lanes)?;
        let timing = match &self.timing {
            TrajectoryTiming::Uniform(uniform) => {
                TrajectoryTiming::Uniform(UniformTiming::new(uniform.knot_dt().gather(0, lanes)?)?)
            }
            TrajectoryTiming::TimeOpt(time_opt) => TrajectoryTiming::TimeOpt(TimeOptTiming::new(
                time_opt.controls().gather(0, lanes)?,
                time_opt.time().gather(0, lanes)?,
            )?),
        };
        Self::new_with_degree(
            control_points,
            self.joint_names.clone(),
            timing,
            self.degree,
        )
    }

    /// Check the values the timing law needs at interpolation handoff.
    ///
    /// Construction validates shapes only, matching the Python descriptor check;
    /// this method validates the time law itself: finite positive intervals for
    /// uniform timing, and nonnegative finite coefficients with a finite,
    /// monotone time table starting at zero for optimized timing.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] describing the first violated time-law rule.
    pub fn validate_time_law(&self) -> Result<(), TypeError> {
        match &self.timing {
            TrajectoryTiming::Uniform(uniform) => {
                if uniform
                    .knot_dt()
                    .data()
                    .iter()
                    .any(|interval| !interval.is_finite() || *interval <= 0.0)
                {
                    return Err(TypeError::value(
                        "uniform.knot_dt",
                        "intervals must be finite and positive",
                    ));
                }
            }
            TrajectoryTiming::TimeOpt(time_opt) => {
                if !time_opt.controls().is_finite()
                    || time_opt.controls().data().iter().any(|value| *value < 0.0)
                {
                    return Err(TypeError::value(
                        "time_opt.controls",
                        "coefficients must be finite and nonnegative",
                    ));
                }
                let time = time_opt.time();
                if !time.is_finite() {
                    return Err(TypeError::value("time_opt.time", "nodes must be finite"));
                }
                let nodes = time.shape()[1];
                for lane in 0..time.shape()[0] {
                    let row = &time.data()[lane * nodes..lane * nodes + nodes];
                    if row[0] != 0.0 {
                        return Err(TypeError::value(
                            "time_opt.time",
                            format!("lane {lane} must start at zero seconds"),
                        ));
                    }
                    if row.windows(2).any(|pair| pair[1] < pair[0]) {
                        return Err(TypeError::value(
                            "time_opt.time",
                            format!("lane {lane} must be monotone nondecreasing"),
                        ));
                    }
                }
                if self
                    .duration()
                    .data()
                    .iter()
                    .any(|duration| *duration > 0.0)
                    && !time_opt.controls().data().iter().any(|value| *value > 0.0)
                {
                    return Err(TypeError::value(
                        "time_opt.controls",
                        "a moving trajectory needs a positive squared speed",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn controls(batch: usize, count: usize, dof: usize) -> Tensor {
        let elements: Vec<f32> = (0..batch * count * dof).map(|index| index as f32).collect();
        Tensor::new(&[batch, count, dof], elements).unwrap()
    }

    fn uniform(knot_dt: Vec<f32>) -> TrajectoryTiming {
        TrajectoryTiming::Uniform(
            UniformTiming::new(Tensor::new(&[knot_dt.len()], knot_dt).unwrap()).unwrap(),
        )
    }

    #[test]
    fn uniform_duration_is_spans_times_interval() {
        let spline = SplineTrajectory::new(
            controls(2, 6, 2),
            names(&["j0", "j1"]),
            uniform(vec![0.1, 0.2]),
        )
        .unwrap();
        assert_eq!(spline.degree(), CUBIC_DEGREE);
        assert_eq!(spline.num_controls(), 6);
        assert_eq!(spline.dof(), 2);
        assert_eq!(spline.duration().shape(), [2]);
        assert!(
            spline
                .duration()
                .all_close(&Tensor::new(&[2], vec![0.3, 0.6]).unwrap(), 1.0e-6)
        );
    }

    #[test]
    fn time_opt_duration_is_the_last_time_node() {
        let timing = TrajectoryTiming::TimeOpt(
            TimeOptTiming::new(
                Tensor::zeros(&[2, SPEED_CONTROLS]).unwrap(),
                Tensor::new(&[2, 3], vec![0.0, 0.5, 1.0, 0.0, 0.25, 0.75]).unwrap(),
            )
            .unwrap(),
        );
        let spline = SplineTrajectory::new(controls(2, 4, 1), names(&["j0"]), timing).unwrap();
        assert!(
            spline
                .duration()
                .all_close(&Tensor::new(&[2], vec![1.0, 0.75]).unwrap(), 1.0e-6)
        );
    }

    #[test]
    fn mismatched_timing_length_is_a_shape_error() {
        assert!(matches!(
            SplineTrajectory::new(controls(2, 6, 2), names(&["j0", "j1"]), uniform(vec![0.1])),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "uniform.knot_dt",
                ..
            }))
        ));
        let timing = TrajectoryTiming::TimeOpt(
            TimeOptTiming::new(
                Tensor::zeros(&[1, SPEED_CONTROLS]).unwrap(),
                Tensor::new(&[1, 2], vec![0.0, 1.0]).unwrap(),
            )
            .unwrap(),
        );
        assert!(matches!(
            SplineTrajectory::new(controls(2, 6, 2), names(&["j0", "j1"]), timing),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "time_opt batch",
                ..
            }))
        ));
    }

    #[test]
    fn time_opt_layout_is_enforced() {
        assert!(matches!(
            TimeOptTiming::new(
                Tensor::zeros(&[1, SPEED_CONTROLS - 1]).unwrap(),
                Tensor::new(&[1, 2], vec![0.0, 1.0]).unwrap(),
            ),
            Err(TypeError::Shape(ShapeError::LastDimension {
                what: "time_opt.controls",
                ..
            }))
        ));
        assert!(matches!(
            TimeOptTiming::new(
                Tensor::zeros(&[1, SPEED_CONTROLS]).unwrap(),
                Tensor::new(&[1, 1], vec![0.0]).unwrap(),
            ),
            Err(TypeError::Shape(ShapeError::TooSmall {
                what: "time_opt.time",
                ..
            }))
        ));
    }

    #[test]
    fn only_cubic_splines_are_accepted() {
        assert!(matches!(
            SplineTrajectory::new_with_degree(
                controls(1, 4, 1),
                names(&["j0"]),
                uniform(vec![0.1]),
                2,
            ),
            Err(TypeError::Value { what: "degree", .. })
        ));
        assert!(matches!(
            SplineTrajectory::new(
                controls(1, MIN_CONTROLS - 1, 1),
                names(&["j0"]),
                uniform(vec![0.1])
            ),
            Err(TypeError::Value {
                what: "control_points",
                ..
            })
        ));
        assert!(matches!(
            SplineTrajectory::new(
                Tensor::zeros(&[1, 4]).unwrap(),
                names(&["j0"]),
                uniform(vec![0.1]),
            ),
            Err(TypeError::Shape(ShapeError::Rank { .. }))
        ));
    }

    #[test]
    fn joint_names_must_cover_the_control_dimension() {
        assert!(matches!(
            SplineTrajectory::new(controls(1, 4, 3), names(&["j0", "j1"]), uniform(vec![0.1])),
            Err(TypeError::Name(NameError::JointCount {
                names: 2,
                coordinates: 3
            }))
        ));
        assert!(matches!(
            SplineTrajectory::new(controls(1, 4, 2), names(&["j0", "j0"]), uniform(vec![0.1])),
            Err(TypeError::Name(NameError::DuplicateJoint { .. }))
        ));
    }

    #[test]
    fn select_lanes_keeps_controls_and_timing_aligned() {
        let spline = SplineTrajectory::new(
            controls(2, 4, 2),
            names(&["j0", "j1"]),
            uniform(vec![0.1, 0.2]),
        )
        .unwrap();
        let selected = spline.select_lanes(&[1]).unwrap();
        assert_eq!(selected.batch_size(), 1);
        let all = controls(2, 4, 2);
        assert_eq!(selected.control_points().data(), &all.data()[8..]);
        assert!(
            selected
                .duration()
                .all_close(&Tensor::new(&[1], vec![0.2]).unwrap(), 1.0e-6)
        );
        assert!(matches!(
            spline.select_lanes(&[2]),
            Err(TypeError::Shape(ShapeError::Index { .. }))
        ));
        assert!(matches!(
            spline.select_lanes(&[]),
            Err(TypeError::Value { what: "lanes", .. })
        ));
    }

    #[test]
    fn time_law_values_are_checked_at_handoff() {
        let uniform_spline =
            SplineTrajectory::new(controls(1, 4, 1), names(&["j0"]), uniform(vec![0.0])).unwrap();
        assert!(matches!(
            uniform_spline.validate_time_law(),
            Err(TypeError::Value {
                what: "uniform.knot_dt",
                ..
            })
        ));
        let mut speed = Tensor::zeros(&[1, SPEED_CONTROLS]).unwrap();
        speed.data_mut()[0] = -1.0;
        let negative = TrajectoryTiming::TimeOpt(
            TimeOptTiming::new(speed, Tensor::new(&[1, 2], vec![0.0, 1.0]).unwrap()).unwrap(),
        );
        let spline = SplineTrajectory::new(controls(1, 4, 1), names(&["j0"]), negative).unwrap();
        assert!(matches!(
            spline.validate_time_law(),
            Err(TypeError::Value {
                what: "time_opt.controls",
                ..
            })
        ));
    }

    #[test]
    fn time_opt_time_must_start_at_zero_and_never_decrease() {
        let late_start = TrajectoryTiming::TimeOpt(
            TimeOptTiming::new(
                Tensor::filled(&[1, SPEED_CONTROLS], 1.0).unwrap(),
                Tensor::new(&[1, 3], vec![0.1, 0.2, 0.3]).unwrap(),
            )
            .unwrap(),
        );
        let spline = SplineTrajectory::new(controls(1, 4, 1), names(&["j0"]), late_start).unwrap();
        assert!(matches!(
            spline.validate_time_law(),
            Err(TypeError::Value {
                what: "time_opt.time",
                ..
            })
        ));
        let backwards = TrajectoryTiming::TimeOpt(
            TimeOptTiming::new(
                Tensor::filled(&[1, SPEED_CONTROLS], 1.0).unwrap(),
                Tensor::new(&[1, 3], vec![0.0, 0.5, 0.25]).unwrap(),
            )
            .unwrap(),
        );
        let spline = SplineTrajectory::new(controls(1, 4, 1), names(&["j0"]), backwards).unwrap();
        assert!(spline.validate_time_law().is_err());
    }

    #[test]
    fn clone_and_finiteness_cover_every_buffer() {
        let spline =
            SplineTrajectory::new(controls(1, 4, 1), names(&["j0"]), uniform(vec![0.1])).unwrap();
        let cloned = spline.clone();
        assert_eq!(cloned, spline);
        assert!(cloned.is_finite());
    }
}
