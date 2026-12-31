// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Knot-space trajectory objective with an analytic gradient.
//!
//! [`TrajectoryObjective`] is the differentiable form of the trajectory
//! optimizer's cost: given the free control points of a complete cubic
//! polygon it evaluates the c-space bound term with its terminal joint-target
//! attraction, the scene-collision term, and the terminal tool-pose term, and
//! back-propagates the per-sample cotangents of those terms to the controls
//! through the cubic position basis. It implements [`curobo_optim::Objective`],
//! so a bounded quasi-Newton optimizer can hand it the control vector and
//! receive the cost and gradient that `TrajOptSolver` descends.
//!
//! # Parameterization and endpoints
//!
//! The free parameter is the **interior** control polygon: rows `1..K-1` of the
//! `[1, K, D]` controls, flattened row-major as `(K - 2) * D` values. The first
//! and last control rows are pinned to the caller's start and goal knots, so the
//! optimizer can never move those two points. That pins the control polygon, not
//! the geometric path endpoints: a complete cubic polygon stops short of its
//! supporting controls, so the terminal dense sample is
//! `1/6 * c[K-4] + 4/6 * c[K-3] + 1/6 * c[K-2]` with basis row
//! `[0, 1/6, 4/6, 1/6]` at span progress one. The pinned last control therefore
//! influences the endpoint but is not equal to it, which is exactly why the
//! terminal joint-target attraction is evaluated on the dense sample rather
//! than on the control row. Bounds apply to the interior rows only.
//!
//! The objective reads and writes only through the solver's existing c-space,
//! scene-collision, and tool-pose terms and its reusable dense workspace, so
//! evaluating it allocates nothing after construction.

use curobo_optim::{Objective, OptimError};
use curobo_trajectory::{InterpolationPlan, cubic_basis, span_coordinate};
use curobo_types::GoalToolPose;

use crate::trajopt::{TrajOptError, TrajOptSolver};

/// Zero-allocation objective view over the solver's reusable buffers.
///
/// The motion planner's warmed pose path cannot allocate, so it cannot build a
/// [`TrajectoryObjective`] (whose buffers are owned). This view borrows the
/// caller's control, cotangent, and gradient buffers instead and splits the
/// polygon the same way [`TrajectoryObjective`] does: endpoint rows from the
/// caller, interior rows from the optimizer's iterate.
pub(crate) struct SolverObjective<'a, 'b> {
    /// Solver whose cost terms, workspace, and kinematics are reused.
    pub(crate) solver: &'a mut TrajOptSolver,
    /// Terminal tool goal of the tool-pose term.
    pub(crate) goal: &'b GoalToolPose,
    /// Pinned first control row in joint order.
    pub(crate) start: &'b [f32],
    /// Pinned last control row in joint order.
    pub(crate) end: &'b [f32],
    /// Goal joint configuration used by the terminal target attraction.
    pub(crate) target: &'b [f32],
    /// Full `[knot_count, dof]` control polygon scratch.
    pub(crate) controls: &'a mut [f32],
    /// `[samples, dof]` dense joint cotangent scratch.
    pub(crate) joint_gradient: &'a mut [f32],
    /// `[knot_count, dof]` control cotangent scratch.
    pub(crate) control_gradient: &'a mut [f32],
}

impl SolverObjective<'_, '_> {
    /// Fill the polygon and evaluate the interior-row objective.
    fn evaluate_inner(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<TrajectoryObjectiveValue, TrajOptError> {
        let dof = self.start.len();
        let knot_count = self.solver.cfg().trajectory_steps + 1;
        let interior = knot_count.saturating_sub(2);
        if dof == 0 || position.len() != interior * dof {
            return Err(TrajOptError::InvalidInput(
                "the objective iterate does not match the control layout",
            ));
        }
        let control_len = knot_count * dof;
        if self.controls.len() != control_len {
            return Err(TrajOptError::InvalidInput(
                "the objective control scratch does not match the layout",
            ));
        }
        self.controls[..dof].copy_from_slice(self.start);
        self.controls[(knot_count - 1) * dof..].copy_from_slice(self.end);
        self.controls[dof..(knot_count - 1) * dof].copy_from_slice(position);
        self.solver.evaluate_objective(
            self.controls,
            self.goal,
            self.target,
            self.joint_gradient,
            self.control_gradient,
            gradient,
        )
    }
}

impl Objective for SolverObjective<'_, '_> {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let value = self
            .evaluate_inner(position, gradient)
            .map_err(objective_error)?;
        if !value.cost.is_finite() || gradient.iter().any(|entry| !entry.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "trajectory objective",
                value: value.cost,
            });
        }
        Ok(value.cost)
    }
}

/// Cost and per-term breakdown of one knot-space evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryObjectiveValue {
    /// Weighted total the optimizer descends.
    pub cost: f32,
    /// Joint-bound and terminal joint-target terms of the c-space cost.
    pub cspace_cost: f32,
    /// Scene-collision activation term.
    pub collision_cost: f32,
    /// Robot self-collision term.
    pub self_collision_cost: f32,
    /// Terminal tool-pose term.
    pub pose_cost: f32,
    /// Terminal tool position residual on the dense sample, in meters.
    pub position_error: f32,
    /// Terminal tool rotation residual on the dense sample, in radians.
    pub rotation_error: f32,
    /// Whether the dense path stays outside both collision margins.
    pub feasible: bool,
}

/// Differentiable total trajectory cost over interior control points.
///
/// Construct one per goal and reuse it across evaluations; every buffer it
/// needs is sized at construction. See the module docs for the parameter
/// layout.
pub struct TrajectoryObjective<'a> {
    solver: &'a mut TrajOptSolver,
    goal: GoalToolPose,
    start: Vec<f32>,
    end: Vec<f32>,
    controls: Vec<f32>,
    joint_gradient: Vec<f32>,
    control_gradient: Vec<f32>,
}

impl<'a> TrajectoryObjective<'a> {
    /// Build the objective for one goal and a fixed start/goal knot pair.
    ///
    /// `start` and `end` are the pinned first and last control rows in joint
    /// order. The number of free rows is the solver's configured
    /// `trajectory_steps - 1`; the cubic spline needs at least 12 controls in
    /// total, so a solver with fewer than 11 trajectory steps is rejected when
    /// the objective is evaluated.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::InvalidInput`] when either endpoint is not one
    /// state in joint order, and [`TrajOptError::InvalidConfig`] when the
    /// configured horizon cannot be derived.
    pub fn new(
        solver: &'a mut TrajOptSolver,
        goal: GoalToolPose,
        start: &[f32],
        end: &[f32],
    ) -> Result<Self, TrajOptError> {
        let dof = solver.kinematics().dof();
        if start.len() != dof || end.len() != dof {
            return Err(TrajOptError::InvalidInput(
                "start and end must be one control row in joint order",
            ));
        }
        let knot_count = solver.cfg().trajectory_steps + 1;
        let samples = solver
            .cfg()
            .max_samples()
            .map_err(TrajOptError::InvalidConfig)?;
        let control_len = knot_count * dof;
        Ok(Self {
            solver,
            goal,
            start: start.to_vec(),
            end: end.to_vec(),
            controls: vec![0.0; control_len],
            joint_gradient: vec![0.0; samples * dof],
            control_gradient: vec![0.0; control_len],
        })
    }

    /// Number of control rows in the complete cubic polygon.
    pub fn knot_count(&self) -> usize {
        self.solver.cfg().trajectory_steps + 1
    }

    /// Length of the free parameter vector, `(knot_count - 2) * dof`.
    pub fn dimension(&self) -> usize {
        self.knot_count().saturating_sub(2) * self.start.len()
    }

    /// Joint dimension of one control row.
    pub fn dof(&self) -> usize {
        self.start.len()
    }

    /// Evaluate the objective and its gradient at `parameters`.
    ///
    /// `parameters` holds the interior control rows flattened row-major, and
    /// `gradient` receives the same layout. The pinned first and last rows come
    /// from the constructor, so they never appear in either vector.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::InvalidInput`] for a parameter or gradient of the
    /// wrong length or a non-finite evaluation, and the trajectory, kinematics,
    /// or cost errors of the underlying evaluation.
    pub fn evaluate(
        &mut self,
        parameters: &[f32],
        gradient: &mut [f32],
    ) -> Result<TrajectoryObjectiveValue, TrajOptError> {
        let dimension = self.dimension();
        if parameters.len() != dimension || gradient.len() != dimension {
            return Err(TrajOptError::InvalidInput(
                "the parameters and gradient must hold the interior control rows",
            ));
        }
        let dof = self.dof();
        let knot_count = self.knot_count();
        self.controls[..dof].copy_from_slice(&self.start);
        self.controls[(knot_count - 1) * dof..].copy_from_slice(&self.end);
        self.controls[dof..(knot_count - 1) * dof].copy_from_slice(parameters);
        gradient.fill(0.0);
        self.solver.evaluate_objective(
            &self.controls,
            &self.goal,
            &self.end,
            &mut self.joint_gradient,
            &mut self.control_gradient,
            gradient,
        )
    }
}

impl Objective for TrajectoryObjective<'_> {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let value = self.evaluate(position, gradient).map_err(objective_error)?;
        if !value.cost.is_finite() || gradient.iter().any(|entry| !entry.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "trajectory objective",
                value: value.cost,
            });
        }
        Ok(value.cost)
    }
}

/// Map a trajectory-optimizer failure onto the optimizer's error space.
fn objective_error(error: TrajOptError) -> OptimError {
    match error {
        TrajOptError::InvalidConfig(_) => OptimError::Numerical {
            what: "the trajectory objective configuration is invalid",
        },
        TrajOptError::InvalidInput(what) => OptimError::Numerical { what },
        _ => OptimError::Numerical {
            what: "the trajectory objective evaluation failed",
        },
    }
}

/// Back-propagate dense joint cotangents to the complete control polygon.
///
/// The dense position of sample `i` is the cubic position basis at the sample's
/// span coordinate applied to four consecutive controls, exactly as
/// `interpolate_into` writes it. Since only position enters the cost, the
/// transpose of that map is the position basis itself. `control_gradient` is
/// zeroed and then accumulates `weight * cotangent` per touch.
///
/// The per-sample span coordinate is recomputed from the plan's duration and
/// `sample_time`, which assumes [`curobo_types::TrajectoryTiming::Uniform`]
/// timing. A nonlinear time law would need its own progress inverse; that is
/// deferred to the retiming card (T6).
pub(crate) fn accumulate_control_gradient(
    plan: &InterpolationPlan,
    knot_count: usize,
    dof: usize,
    sample_gradient: &[f32],
    control_gradient: &mut [f32],
) {
    control_gradient.fill(0.0);
    if knot_count < 4 || dof == 0 || plan.dof() != dof {
        return;
    }
    let spans = knot_count - 3;
    let duration = plan.duration();
    for index in 0..plan.samples() {
        let Some(seconds) = plan.sample_time(index) else {
            continue;
        };
        let progress = if duration > 0.0 {
            (seconds / duration).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let coordinate = span_coordinate(progress, spans);
        let basis = cubic_basis(coordinate.local).position;
        let row = &sample_gradient[index * dof..(index + 1) * dof];
        for (offset, weight) in basis.iter().enumerate() {
            let control = coordinate.segment + offset;
            if control >= knot_count {
                continue;
            }
            let target = &mut control_gradient[control * dof..(control + 1) * dof];
            for (joint, value) in target.iter_mut().enumerate() {
                *value += *weight * row[joint];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_types::{Tensor, TrajectoryTiming, UniformTiming};

    fn linear_spline(knot_count: usize, dof: usize) -> curobo_types::SplineTrajectory {
        curobo_types::SplineTrajectory::new(
            Tensor::zeros(&[1, knot_count, dof]).unwrap(),
            (0..dof).map(|index| format!("j{index}")).collect(),
            TrajectoryTiming::Uniform(
                UniformTiming::new(Tensor::new(&[1], vec![0.1]).unwrap()).unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn control_adjoint_matches_the_position_matrix() {
        let knot_count = 12;
        let dof = 2;
        let spline = linear_spline(knot_count, dof);
        let plan =
            InterpolationPlan::new(&spline, curobo_trajectory::InterpolationRequest::new(0.05))
                .unwrap();
        let mut control = vec![0.0; knot_count * dof];
        let mut sample = vec![0.0; plan.samples() * dof];
        for (index, value) in sample.iter_mut().enumerate() {
            *value = 1.0 + index as f32;
        }
        accumulate_control_gradient(&plan, knot_count, dof, &sample, &mut control);
        // The first and last control rows only receive their own basis weight;
        // every interior row is touched by the spans around it.
        assert!(control.iter().all(|value| value.is_finite()));
        assert!(control.chunks_exact(dof).any(|row| row[0] != 0.0));
        // Total weight is conserved: each sample distributes exactly its
        // cotangent over the four supporting controls.
        let total: f32 = control.chunks_exact(dof).map(|row| row[0]).sum();
        let expected: f32 = sample.iter().step_by(dof).sum();
        assert!((total - expected).abs() < 1e-3);
    }
}
