// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed spline geometry shared by optimization, reference construction, and dense output.

use crate::error::TrajectoryError;

/// Smallest optimized action-knot count accepted by trajectory optimization.
pub const MIN_TRAJOPT_KNOTS: usize = 12;
/// Largest spline action-knot count.
pub const MAX_SPLINE_KNOTS: usize = 1024;
/// Smallest complete cubic control count this crate samples.
pub const MIN_CONTROLS: usize = 12;
/// Largest complete cubic control count this crate samples.
pub const MAX_CONTROLS: usize = 1024;
/// Native samples per spline span in the default layout.
pub const DEFAULT_INTERPOLATION_STEPS: usize = 4;

/// Control-space convention of an optimization grid.
///
/// `BSpline3`, `BSpline4`, and `BSpline5` carry the matching B-spline degree;
/// the direct position, velocity, and acceleration spaces carry none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControlSpace {
    /// Direct position actions.
    Position,
    /// Direct velocity actions.
    Velocity,
    /// Direct acceleration actions.
    Acceleration,
    /// Cubic B-spline position controls.
    #[default]
    BSpline3,
    /// Quartic B-spline position controls.
    BSpline4,
    /// Quintic B-spline position controls.
    BSpline5,
}

impl ControlSpace {
    /// Whether this control space uses a B-spline basis.
    #[must_use]
    pub const fn is_bspline(self) -> bool {
        matches!(self, Self::BSpline3 | Self::BSpline4 | Self::BSpline5)
    }

    /// B-spline degree, or zero for the direct action spaces.
    #[must_use]
    pub const fn spline_degree(self) -> usize {
        match self {
            Self::BSpline3 => 3,
            Self::BSpline4 => 4,
            Self::BSpline5 => 5,
            Self::Position | Self::Velocity | Self::Acceleration => 0,
        }
    }

    /// Complete control count of `action_knots` optimized controls.
    #[must_use]
    pub const fn spline_total_knots(self, action_knots: usize) -> usize {
        if self.is_bspline() {
            action_knots + self.spline_degree() + 1
        } else {
            action_knots
        }
    }

    /// Native state count for `action_knots` controls, including the final endpoint.
    #[must_use]
    pub const fn spline_total_interpolation_steps(
        self,
        action_knots: usize,
        interpolation_steps: usize,
    ) -> usize {
        self.spline_total_knots(action_knots)
            .saturating_mul(interpolation_steps)
            .saturating_add(1)
    }
}

/// Geometry shared by spline optimization, reference construction, and dense output.
///
/// `num_knots` counts optimized action controls and excludes boundary support,
/// matching `curobo/_src/types/spline_layout.py`; a cubic TrajOpt layout with
/// `num_knots` actions samples a complete polygon of `num_knots + 7` controls.
/// Construction validates the action count that Python validates when a solver
/// is configured, so the supported range fails at one place. Counts saturate
/// instead of overflowing for pathological interpolation densities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplineLayout {
    num_knots: usize,
    control_space: ControlSpace,
    interpolation_steps: usize,
}

impl SplineLayout {
    /// Build the default cubic layout with four native samples per span.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidControlCount`] unless
    /// `12 <= num_knots <= 1024`.
    pub fn new(num_knots: usize) -> Result<Self, TrajectoryError> {
        Self::with_control_space(
            num_knots,
            ControlSpace::BSpline3,
            DEFAULT_INTERPOLATION_STEPS,
        )
    }

    /// Build a layout for an explicit control space and sampling density.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidControlCount`] unless
    /// `12 <= num_knots <= 1024`, and [`TrajectoryError::InvalidValue`] for a
    /// zero native sampling density.
    pub fn with_control_space(
        num_knots: usize,
        control_space: ControlSpace,
        interpolation_steps: usize,
    ) -> Result<Self, TrajectoryError> {
        validate_trajopt_knots(num_knots)?;
        if interpolation_steps == 0 {
            return Err(TrajectoryError::InvalidValue {
                what: "spline_layout.interpolation_steps",
                detail: "must be at least one native sample per span".to_owned(),
            });
        }
        Ok(Self {
            num_knots,
            control_space,
            interpolation_steps,
        })
    }

    /// Optimized action controls, excluding boundary support.
    #[must_use]
    pub const fn num_knots(&self) -> usize {
        self.num_knots
    }

    /// B-spline degree and boundary convention.
    #[must_use]
    pub const fn control_space(&self) -> ControlSpace {
        self.control_space
    }

    /// Native samples per spline span.
    #[must_use]
    pub const fn interpolation_steps(&self) -> usize {
        self.interpolation_steps
    }

    /// Degree of the configured basis.
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.control_space.spline_degree()
    }

    /// Number of native states, including the final endpoint.
    #[must_use]
    pub const fn native_horizon(&self) -> usize {
        self.control_space
            .spline_total_interpolation_steps(self.num_knots, self.interpolation_steps)
    }

    /// Native intervals reserved for each stationary boundary span.
    #[must_use]
    pub const fn padding(&self) -> usize {
        self.interpolation_steps
    }

    /// Active native intervals between the stationary boundary spans.
    #[must_use]
    pub const fn reference_intervals(&self) -> usize {
        self.native_horizon()
            .saturating_sub(self.padding().saturating_mul(2))
            .saturating_sub(1)
    }

    /// Complete control count of the polygon this layout samples.
    ///
    /// A complete polygon contributes `degree` boundary controls at each end and
    /// drops the final action control, so a cubic layout needs `num_knots + 7`.
    #[must_use]
    pub const fn complete_controls(&self) -> usize {
        self.num_knots
            .saturating_add(self.degree().saturating_mul(2))
            .saturating_add(1)
    }

    /// Capacity for dense output over the configured native-timestep range.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] unless both timesteps are finite
    /// and positive.
    pub fn dense_horizon(
        &self,
        maximum_dt: f32,
        interpolation_dt: f32,
    ) -> Result<usize, TrajectoryError> {
        if !maximum_dt.is_finite()
            || maximum_dt <= 0.0
            || !interpolation_dt.is_finite()
            || interpolation_dt <= 0.0
        {
            return Err(TrajectoryError::InvalidValue {
                what: "dense sampling timesteps",
                detail: "must be finite and positive".to_owned(),
            });
        }
        let steps =
            (maximum_dt * self.interpolation_steps as f32 / interpolation_dt).ceil() as usize;
        Ok(self
            .control_space
            .spline_total_interpolation_steps(self.num_knots, steps.saturating_add(1)))
    }

    /// Native target indices, excluding the separately supplied start pose.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] when the padded native grid
    /// cannot preserve `num_waypoints` targets.
    pub fn waypoint_indices(&self, num_waypoints: usize) -> Result<Vec<usize>, TrajectoryError> {
        reference_sample_indices(self.native_horizon(), self.padding(), num_waypoints)
    }
}

/// Require an initialization-time control count supported by trajectory optimization.
///
/// # Errors
///
/// Returns [`TrajectoryError::InvalidControlCount`] outside `12..=1024`.
pub fn validate_trajopt_knots(num_knots: usize) -> Result<(), TrajectoryError> {
    if !(MIN_TRAJOPT_KNOTS..=MAX_SPLINE_KNOTS).contains(&num_knots) {
        return Err(TrajectoryError::InvalidControlCount {
            min: MIN_TRAJOPT_KNOTS,
            max: MAX_SPLINE_KNOTS,
            count: num_knots,
        });
    }
    Ok(())
}

/// Require a complete control count this crate can sample.
///
/// # Errors
///
/// Returns [`TrajectoryError::InvalidControlCount`] outside `12..=1024`.
pub fn validate_control_count(count: usize) -> Result<(), TrajectoryError> {
    if !(MIN_CONTROLS..=MAX_CONTROLS).contains(&count) {
        return Err(TrajectoryError::InvalidControlCount {
            min: MIN_CONTROLS,
            max: MAX_CONTROLS,
            count,
        });
    }
    Ok(())
}

/// Indices of retained targets on a padded native reference grid.
///
/// Mirrors `reference_sample_indices` in `curobo/_src/types/spline_layout.py`,
/// including ties-to-even rounding of `intervals * i / num_waypoints`.
///
/// # Errors
///
/// Returns [`TrajectoryError::InvalidValue`] when `padding` is zero or
/// `num_waypoints` is outside `1..=intervals`.
pub fn reference_sample_indices(
    native_horizon: usize,
    padding: usize,
    num_waypoints: usize,
) -> Result<Vec<usize>, TrajectoryError> {
    let intervals = native_horizon
        .saturating_sub(padding.saturating_mul(2))
        .saturating_sub(1);
    if padding < 1 || num_waypoints < 1 || num_waypoints > intervals {
        return Err(TrajectoryError::InvalidValue {
            what: "num_waypoints",
            detail: format!(
                "reference grid cannot preserve {num_waypoints} targets; it supports 1 to {intervals} with the configured native horizon and padding"
            ),
        });
    }
    Ok((1..=num_waypoints)
        .map(|index| {
            let offset = intervals as f32 * index as f32 / num_waypoints as f32;
            padding + offset.round_ties_even() as usize
        })
        .collect())
}
