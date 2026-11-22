// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composed motion planner built from the shared IK, trajectory, and graph ports.
//!
//! The planner is constructed once, warmed, and reused. It owns exactly one
//! `TrajOptSolver`, which in turn owns exactly one IK solver. No planner or IK
//! solver is created inside a request, and no cache indexed by a locked-joint
//! value exists. Python/CUDA parity is a G3-blocked gate; the tests here are
//! deterministic self-consistency and analytical fixtures only.

use curobo_collision::{LinkInertial, Scene};
use curobo_cost::ToolPoseCriteria;
use curobo_graph::{BidirectionalRrt, EdgeValidator, GraphPlannerConfig};
use curobo_solver::{TrajOptConfig, TrajOptResult, TrajOptSolver};
use curobo_types::{GoalToolPose, JointState, Tensor, Vec3};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

/// Typed failures of motion-planner configuration and requests.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MotionPlannerError {
    /// The planner configuration is invalid.
    #[error("invalid planner config: {0}")]
    InvalidConfig(&'static str),
    /// A request argument is malformed.
    #[error("invalid planner input: {0}")]
    InvalidInput(&'static str),
    /// The shared solver rejected a value.
    #[error("solver failure: {0}")]
    Solver(String),
    /// The graph planner rejected a request.
    #[error("graph failure: {0}")]
    Graph(String),
    /// A batch request exceeds the planner's fixed capacity.
    #[error("batch capacity exceeded")]
    Capacity,
    /// The planner was destroyed and cannot be reused.
    #[error("motion planner has been destroyed")]
    Destroyed,
}

/// Alias used by batch callers that name the typed planner error `PlannerError`.
pub type PlannerError = MotionPlannerError;

/// Which attempt produced one planning result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptKind {
    /// Direct trajectory optimization from start to goal.
    Direct,
    /// Graph-seeded trajectory optimization.
    Graph,
}

/// Final status of one planning request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionPlannerStatus {
    /// A feasible trajectory was found.
    Success,
    /// No feasible trajectory was found.
    NoSolution,
    /// The endpoint IK problem had no successful seed.
    Unreachable,
    /// Every configured attempt was consumed without success.
    AttemptsExhausted,
}

/// Configuration of the composed planner.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionPlannerConfig {
    /// Shared trajectory-optimizer configuration.
    pub trajopt: TrajOptConfig,
    /// Total direct/graph attempts allowed per request.
    pub max_attempts: usize,
    /// Outer refinement iterations applied to direct attempts.
    pub outer_iterations: usize,
    /// Attempt index at which the graph fallback is first enabled.
    pub graph_attempt_after: usize,
    /// Stop after the first successful attempt.
    pub stop_on_success: bool,
    /// Halton proposals per graph growth iteration.
    pub graph_samples_per_iteration: usize,
    /// Growth iterations of one graph attempt.
    pub graph_max_iterations: usize,
    /// Maximum nodes per RRT tree.
    pub graph_max_nodes_per_tree: usize,
    /// Weighted configuration-space resolution of the graph.
    pub graph_cspace_resolution: f32,
    /// Fixed steering steps of the graph profile.
    pub graph_fixed_steer_steps: usize,
    /// Base seed of the deterministic Halton stream.
    pub graph_sampler_seed: u64,
    /// Samples used by the graph edge validator at actuator resolution.
    pub edge_validation_steps: usize,
    /// Minimum clearance added to collision-sphere radii.
    pub collision_margin: f32,
    /// Number of IK solutions returned per endpoint problem.
    pub return_seeds: usize,
}

impl Default for MotionPlannerConfig {
    fn default() -> Self {
        Self {
            trajopt: TrajOptConfig::default(),
            max_attempts: 2,
            outer_iterations: 1,
            graph_attempt_after: 1,
            stop_on_success: true,
            graph_samples_per_iteration: 4,
            graph_max_iterations: 200,
            graph_max_nodes_per_tree: 400,
            graph_cspace_resolution: 0.1,
            graph_fixed_steer_steps: 4,
            graph_sampler_seed: 11,
            edge_validation_steps: 8,
            collision_margin: 0.01,
            return_seeds: 1,
        }
    }
}

impl MotionPlannerConfig {
    /// Validate positive budgets and finite resolutions.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::InvalidConfig`] for zero budgets or
    /// non-finite, non-positive resolutions.
    pub fn validate(&self) -> Result<(), MotionPlannerError> {
        if self.max_attempts == 0 {
            return Err(MotionPlannerError::InvalidConfig("max_attempts"));
        }
        if self.outer_iterations == 0 {
            return Err(MotionPlannerError::InvalidConfig("outer_iterations"));
        }
        if self.return_seeds == 0 {
            return Err(MotionPlannerError::InvalidConfig("return_seeds"));
        }
        if self.graph_samples_per_iteration == 0 {
            return Err(MotionPlannerError::InvalidConfig(
                "graph_samples_per_iteration",
            ));
        }
        if self.graph_max_iterations == 0 {
            return Err(MotionPlannerError::InvalidConfig("graph_max_iterations"));
        }
        if self.graph_max_nodes_per_tree == 0 {
            return Err(MotionPlannerError::InvalidConfig(
                "graph_max_nodes_per_tree",
            ));
        }
        if self.graph_fixed_steer_steps == 0 {
            return Err(MotionPlannerError::InvalidConfig("graph_fixed_steer_steps"));
        }
        if self.edge_validation_steps < 2 {
            return Err(MotionPlannerError::InvalidConfig("edge_validation_steps"));
        }
        if !self.graph_cspace_resolution.is_finite() || self.graph_cspace_resolution <= 0.0 {
            return Err(MotionPlannerError::InvalidConfig("graph_cspace_resolution"));
        }
        if !self.collision_margin.is_finite() || self.collision_margin < 0.0 {
            return Err(MotionPlannerError::InvalidConfig("collision_margin"));
        }
        Ok(())
    }
}

/// Cumulative counters of one planner instance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlannerTelemetry {
    /// Number of planning calls after construction.
    pub calls: usize,
    /// Number of direct and graph attempts run.
    pub attempts: usize,
    /// Number of direct attempts run.
    pub direct_attempts: usize,
    /// Number of graph attempts run.
    pub graph_attempts: usize,
    /// Number of graph searches that returned a path.
    pub graph_paths: usize,
    /// Number of calls with at least one successful result.
    pub successes: usize,
    /// Number of calls with no successful result.
    pub failures: usize,
    /// Number of solver constructions; always one for a live planner.
    pub constructed_solvers: usize,
    /// Number of calls served by the already-constructed solver.
    pub reused_calls: usize,
}

/// One planning outcome with per-problem success flags.
#[derive(Clone, Debug)]
pub struct MotionPlannerResult {
    positions: Tensor,
    joint_names: Vec<String>,
    success: Vec<bool>,
    status: MotionPlannerStatus,
    cost: f32,
    duration: f32,
    attempts: Vec<AttemptKind>,
}

impl MotionPlannerResult {
    fn no_solution(
        dof: usize,
        joint_names: Vec<String>,
        status: MotionPlannerStatus,
        attempts: Vec<AttemptKind>,
    ) -> Result<Self, MotionPlannerError> {
        let positions = Tensor::zeros(&[1, 1, dof])
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        Ok(Self {
            positions,
            joint_names,
            success: vec![false],
            status,
            cost: f32::INFINITY,
            duration: 0.0,
            attempts,
        })
    }

    fn from_trajopt(result: &TrajOptResult, attempts: Vec<AttemptKind>) -> Self {
        let status = if result.is_success() {
            MotionPlannerStatus::Success
        } else {
            MotionPlannerStatus::NoSolution
        };
        let positions = result.positions().cloned().unwrap_or_else(|| {
            Tensor::zeros(&[1, 1, result.joint_names().len()])
                .expect("zero tensor with validated shape")
        });
        Self {
            positions,
            joint_names: result.joint_names().to_vec(),
            success: vec![result.is_success()],
            status,
            cost: result.cost(),
            duration: result.duration(),
            attempts,
        }
    }

    /// Per-problem success flags.
    pub fn success(&self) -> &[bool] {
        &self.success
    }

    /// Whether any problem succeeded.
    #[must_use]
    pub fn any_success(&self) -> bool {
        self.success.iter().any(|flag| *flag)
    }

    /// Dense joint positions `[batch, horizon, dof]`.
    pub fn positions(&self) -> &Tensor {
        &self.positions
    }

    /// Joint names in the order of the last tensor axis.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Terminal status after all attempts.
    pub const fn status(&self) -> MotionPlannerStatus {
        self.status
    }

    /// Selected trajectory cost.
    pub const fn cost(&self) -> f32 {
        self.cost
    }

    /// Selected trajectory duration in seconds.
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    /// Attempts run in request order.
    pub fn attempts(&self) -> &[AttemptKind] {
        &self.attempts
    }
}

struct BoundsValidator<'a> {
    kinematics: &'a curobo_kinematics::Kinematics,
    scene: Option<&'a Scene>,
    lower: &'a [f32],
    upper: &'a [f32],
    joint_names: &'a [String],
    enabled_links: &'a HashSet<String>,
    sphere_owners: &'a [String],
    steps: usize,
    margin: f32,
}

impl BoundsValidator<'_> {
    fn finite_and_in_bounds(&self, state: &[f32]) -> bool {
        state.len() == self.lower.len()
            && state
                .iter()
                .zip(self.lower.iter())
                .all(|(value, lower)| value.is_finite() && *value >= *lower)
            && state
                .iter()
                .zip(self.upper.iter())
                .all(|(value, upper)| value.is_finite() && *value <= *upper)
    }

    fn collision_free(&self, state: &[f32]) -> bool {
        let Some(scene) = self.scene else {
            return true;
        };
        let Ok(position) = Tensor::new(&[1, state.len()], state.to_vec()) else {
            return false;
        };
        let Ok(joint_state) = JointState::from_position(position, Some(self.joint_names.to_vec()))
        else {
            return false;
        };
        let Ok(forward) = self.kinematics.forward(&joint_state) else {
            return false;
        };
        let spheres = forward.robot_spheres();
        let data = spheres.data();
        let count = spheres.shape().get(2).copied().unwrap_or(0);
        for index in 0..count {
            let base = index * 4;
            if base + 3 >= data.len() {
                return false;
            }
            let Some(owner) = self.sphere_owners.get(index) else {
                return false;
            };
            if !self.enabled_links.contains(owner.as_str()) {
                continue;
            }
            let Ok(center) = Vec3::new(data[base], data[base + 1], data[base + 2]) else {
                return false;
            };
            if scene.min_distance(center) < data[base + 3] + self.margin {
                return false;
            }
        }
        true
    }
}

impl EdgeValidator for BoundsValidator<'_> {
    fn state_valid(&self, state: &[f32]) -> bool {
        self.finite_and_in_bounds(state) && self.collision_free(state)
    }

    fn edge_valid(&self, from: &[f32], to: &[f32]) -> bool {
        if !self.state_valid(from) || !self.state_valid(to) {
            return false;
        }
        let mut previous = from.to_vec();
        for step in 1..=self.steps {
            let alpha = step as f32 / self.steps as f32;
            let sample: Vec<f32> = from
                .iter()
                .zip(to.iter())
                .map(|(a, b)| a + (b - a) * alpha)
                .collect();
            if !self.state_valid(&sample) || !self.segment_swept_clear(&previous, &sample) {
                return false;
            }
            previous = sample;
        }
        true
    }
}

impl BoundsValidator<'_> {
    fn segment_swept_clear(&self, from: &[f32], to: &[f32]) -> bool {
        let Some(scene) = self.scene else {
            return true;
        };
        let Ok(position_from) = Tensor::new(&[1, from.len()], from.to_vec()) else {
            return false;
        };
        let Ok(position_to) = Tensor::new(&[1, to.len()], to.to_vec()) else {
            return false;
        };
        let Ok(state_from) =
            JointState::from_position(position_from, Some(self.joint_names.to_vec()))
        else {
            return false;
        };
        let Ok(state_to) = JointState::from_position(position_to, Some(self.joint_names.to_vec()))
        else {
            return false;
        };
        let Ok(forward_from) = self.kinematics.forward(&state_from) else {
            return false;
        };
        let Ok(forward_to) = self.kinematics.forward(&state_to) else {
            return false;
        };
        let spheres_from = forward_from.robot_spheres();
        let spheres_to = forward_to.robot_spheres();
        let count = spheres_from.shape().get(2).copied().unwrap_or(0);
        for index in 0..count {
            let base = index * 4;
            let a = spheres_from.data();
            let b = spheres_to.data();
            if base + 3 >= a.len() || base + 3 >= b.len() {
                return false;
            }
            let Some(owner) = self.sphere_owners.get(index) else {
                return false;
            };
            if !self.enabled_links.contains(owner.as_str()) {
                continue;
            }
            let Ok(center_a) = Vec3::new(a[base], a[base + 1], a[base + 2]) else {
                return false;
            };
            let Ok(center_b) = Vec3::new(b[base], b[base + 1], b[base + 2]) else {
                return false;
            };
            let radius = a[base + 3].max(b[base + 3]) + self.margin;
            let Some((handle, _)) = scene.nearest(center_a) else {
                continue;
            };
            if !scene
                .swept_sphere_outside(handle, center_a, center_a, center_b, radius)
                .unwrap_or(false)
            {
                return false;
            }
        }
        true
    }
}

/// Reusable composed motion planner.
pub struct MotionPlanner {
    trajopt: TrajOptSolver,
    cfg: MotionPlannerConfig,
    graph: BidirectionalRrt,
    lower: Vec<f32>,
    upper: Vec<f32>,
    destroyed: bool,
    telemetry: PlannerTelemetry,
    known_links: HashSet<String>,
    enabled_links: HashSet<String>,
    sphere_owners: Vec<String>,
    link_inertials: HashMap<String, LinkInertial>,
}

impl MotionPlanner {
    /// Construct one planner over an existing kinematics instance.
    ///
    /// # Errors
    ///
    /// Returns a typed error for invalid configuration or solver construction.
    pub fn new(
        kinematics: curobo_kinematics::Kinematics,
        cfg: MotionPlannerConfig,
    ) -> Result<Self, MotionPlannerError> {
        cfg.validate()?;
        let limits = kinematics.model().joint_limits();
        let lower = limits.iter().map(|limit| limit.lower).collect::<Vec<_>>();
        let upper = limits.iter().map(|limit| limit.upper).collect::<Vec<_>>();
        let dof = lower.len();
        let graph_cfg = GraphPlannerConfig {
            num_dof: dof,
            lower: lower.clone(),
            upper: upper.clone(),
            distance_weight: vec![1.0; dof],
            samples_per_iteration: cfg.graph_samples_per_iteration,
            max_iterations: cfg.graph_max_iterations,
            max_nodes_per_tree: cfg.graph_max_nodes_per_tree,
            max_batched_lanes: 1,
            cspace_resolution: cfg.graph_cspace_resolution,
            fixed_steer_steps: cfg.graph_fixed_steer_steps,
            max_extension_distance: cfg.graph_cspace_resolution
                * cfg.graph_fixed_steer_steps as f32,
            similarity_threshold: cfg.graph_cspace_resolution * 0.25,
            sampler_seed: cfg.graph_sampler_seed,
            shortcut_path: false,
            shortcut_path_capacity: 64,
            max_path_nodes: cfg.graph_max_nodes_per_tree,
            prm_samples: 128,
            prm_connection_radius: cfg.graph_cspace_resolution * 4.0,
            prm_max_neighbors: 12,
        };
        graph_cfg
            .validate()
            .map_err(|error| MotionPlannerError::Graph(format!("{error:?}")))?;
        let graph = BidirectionalRrt::new(graph_cfg)
            .map_err(|error| MotionPlannerError::Graph(format!("{error:?}")))?;
        let trajopt = TrajOptSolver::new(kinematics, cfg.trajopt.clone())
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        let model = trajopt.kinematics().model();
        let links = model.links();
        let enabled_links = links
            .iter()
            .map(|link| link.name.clone())
            .collect::<HashSet<_>>();
        let sphere_owners = model
            .spheres()
            .iter()
            .map(|sphere| links[sphere.link].name.clone())
            .collect::<Vec<_>>();
        Ok(Self {
            trajopt,
            cfg,
            graph,
            lower,
            upper,
            destroyed: false,
            telemetry: PlannerTelemetry {
                constructed_solvers: 1,
                ..PlannerTelemetry::default()
            },
            known_links: enabled_links.clone(),
            enabled_links,
            sphere_owners,
            link_inertials: HashMap::new(),
        })
    }

    fn ensure_active(&self) -> Result<(), MotionPlannerError> {
        if self.destroyed {
            Err(MotionPlannerError::Destroyed)
        } else {
            Ok(())
        }
    }

    /// Planner telemetry accumulated so far.
    pub fn telemetry(&self) -> &PlannerTelemetry {
        &self.telemetry
    }

    /// Joint names in planner state order.
    pub fn joint_names(&self) -> &[String] {
        self.trajopt.joint_names()
    }

    /// The single IK solver owned by this planner's trajectory optimizer.
    pub fn ik_solver(&self) -> &curobo_solver::IkSolver {
        self.trajopt.ik()
    }

    /// Mutable access to the single owned IK solver.
    pub fn ik_solver_mut(&mut self) -> &mut curobo_solver::IkSolver {
        self.trajopt.ik_mut()
    }

    /// Reorder caller state to the planner's joint order.
    ///
    /// # Errors
    ///
    /// Returns a typed error for malformed state or missing names.
    pub fn reorder_state(&self, state: &JointState) -> Result<JointState, MotionPlannerError> {
        state
            .reorder(self.joint_names())
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))
    }

    fn joint_state(&self, values: &[f32]) -> Result<JointState, MotionPlannerError> {
        let position = Tensor::new(&[1, values.len()], values.to_vec())
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        JointState::from_position(position, Some(self.joint_names().to_vec()))
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))
    }

    fn endpoint_config(
        &mut self,
        goal: &GoalToolPose,
        current: &JointState,
    ) -> Result<Option<Vec<f32>>, MotionPlannerError> {
        let ik = self
            .trajopt
            .ik_mut()
            .solve_pose(goal, Some(current), None, self.cfg.return_seeds)
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        let Some(index) = ik.success().iter().position(|flag| *flag) else {
            return Ok(None);
        };
        let solution = ik.solution();
        let shape = solution.shape();
        let dof = *shape.last().unwrap_or(&0);
        let base = index * dof;
        if dof == 0 || base + dof > solution.data().len() {
            return Ok(None);
        }
        Ok(Some(solution.data()[base..base + dof].to_vec()))
    }

    fn direct_attempt(&mut self, start: &JointState, goal: &JointState) -> TrajOptResult {
        self.trajopt
            .solve_cspace(start, goal)
            .unwrap_or_else(|error| {
                TrajOptResult::no_solution(format!("direct trajectory solve failed: {error:?}"))
            })
    }

    fn graph_attempt(
        &mut self,
        start: &JointState,
        goal: &JointState,
    ) -> Result<Option<MotionPlannerResult>, MotionPlannerError> {
        let start_values = start.position().data().to_vec();
        let goal_values = goal.position().data().to_vec();
        let query = {
            let validator = BoundsValidator {
                kinematics: self.trajopt.kinematics(),
                scene: self.trajopt.scene(),
                lower: &self.lower,
                upper: &self.upper,
                joint_names: self.trajopt.joint_names(),
                enabled_links: &self.enabled_links,
                sphere_owners: &self.sphere_owners,
                steps: self.cfg.edge_validation_steps,
                margin: self.cfg.collision_margin,
            };
            self.graph
                .find_path(&start_values, &goal_values, &validator)
        }
        .map_err(|error| MotionPlannerError::Graph(format!("{error:?}")))?;
        if !query.success() {
            return Ok(None);
        }
        self.telemetry.graph_paths += 1;
        let waypoints = query.path.map_or_else(Vec::new, |path| path.waypoints);
        self.refine_waypoints(&waypoints)
    }

    fn refine_waypoints(
        &mut self,
        waypoints: &[Vec<f32>],
    ) -> Result<Option<MotionPlannerResult>, MotionPlannerError> {
        if waypoints.len() < 2 {
            return Ok(None);
        }
        let mut positions = Vec::new();
        let mut cost = 0.0_f32;
        let mut duration = 0.0_f32;
        let mut success = true;
        for pair in waypoints.windows(2) {
            let start = self.joint_state(&pair[0])?;
            let goal = self.joint_state(&pair[1])?;
            let result = self
                .trajopt
                .solve_cspace(&start, &goal)
                .unwrap_or_else(|error| {
                    TrajOptResult::no_solution(format!(
                        "waypoint trajectory solve failed: {error:?}"
                    ))
                });
            if !result.is_success() {
                success = false;
                break;
            }
            let Some(dense) = result.positions() else {
                success = false;
                break;
            };
            if positions.is_empty() {
                positions.extend_from_slice(dense.data());
            } else {
                let dof = self.joint_names().len();
                positions.extend_from_slice(&dense.data()[dof..]);
            }
            cost += result.cost();
            duration += result.duration();
        }
        if !success || positions.is_empty() {
            return Ok(None);
        }
        let dof = self.joint_names().len();
        let steps = positions.len() / dof;
        let tensor = Tensor::new(&[1, steps, dof], positions)
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        Ok(Some(MotionPlannerResult {
            positions: tensor,
            joint_names: self.joint_names().to_vec(),
            success: vec![true],
            status: MotionPlannerStatus::Success,
            cost,
            duration,
            attempts: vec![AttemptKind::Graph],
        }))
    }

    fn attempt_kind(&self, attempt: usize) -> AttemptKind {
        if attempt < self.cfg.graph_attempt_after {
            AttemptKind::Direct
        } else {
            AttemptKind::Graph
        }
    }

    fn plan_joint_goal(
        &mut self,
        start: &JointState,
        goal: &JointState,
        max_attempts: usize,
        count_call: bool,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        let start = self.reorder_state(start)?;
        let goal = self.reorder_state(goal)?;
        let attempts_limit = max_attempts.max(1);
        let mut attempts = Vec::new();
        let mut best: Option<MotionPlannerResult> = None;
        for attempt in 0..attempts_limit {
            let kind = self.attempt_kind(attempt);
            attempts.push(kind);
            self.telemetry.attempts += 1;
            let candidate = match kind {
                AttemptKind::Direct => {
                    self.telemetry.direct_attempts += 1;
                    let result = self.direct_attempt(&start, &goal);
                    MotionPlannerResult::from_trajopt(&result, attempts.clone())
                }
                AttemptKind::Graph => {
                    self.telemetry.graph_attempts += 1;
                    match self.graph_attempt(&start, &goal)? {
                        Some(result) => result,
                        None => MotionPlannerResult::no_solution(
                            self.joint_names().len(),
                            self.joint_names().to_vec(),
                            MotionPlannerStatus::NoSolution,
                            attempts.clone(),
                        )?,
                    }
                }
            };
            let better = candidate.any_success()
                && best
                    .as_ref()
                    .is_none_or(|current| candidate.cost() < current.cost());
            if better {
                best = Some(candidate);
                if self.cfg.stop_on_success {
                    break;
                }
            }
        }
        if count_call {
            self.telemetry.calls += 1;
            self.telemetry.reused_calls += 1;
        }
        if let Some(ref mut result) = best {
            result.attempts = attempts.clone();
        }
        let result = match best {
            Some(result) => {
                self.telemetry.successes += 1;
                result
            }
            None => {
                self.telemetry.failures += 1;
                let status = MotionPlannerStatus::AttemptsExhausted;
                MotionPlannerResult::no_solution(
                    self.joint_names().len(),
                    self.joint_names().to_vec(),
                    status,
                    attempts,
                )?
            }
        };
        Ok(result)
    }

    /// Plan a joint-space path.
    pub fn plan_cspace(
        &mut self,
        start: &JointState,
        goal: &JointState,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.plan_joint_goal(start, goal, max_attempts, true)
    }

    /// Plan a tool-pose path using the planner's single owned IK solver.
    pub fn plan_pose(
        &mut self,
        goal: &GoalToolPose,
        start: &JointState,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        let start = self.reorder_state(start)?;
        let dof = self.joint_names().len();
        let names = self.joint_names().to_vec();
        let Some(values) = self.endpoint_config(goal, &start)? else {
            self.telemetry.calls += 1;
            self.telemetry.failures += 1;
            return MotionPlannerResult::no_solution(
                dof,
                names,
                MotionPlannerStatus::Unreachable,
                Vec::new(),
            );
        };
        let goal_state = self.joint_state(&values)?;
        let mut result = self.plan_joint_goal(&start, &goal_state, max_attempts, true)?;
        if result.status() == MotionPlannerStatus::Unreachable {
            result = MotionPlannerResult::no_solution(
                dof,
                names,
                MotionPlannerStatus::Unreachable,
                result.attempts().to_vec(),
            )?;
        }
        Ok(result)
    }

    /// Plan through an ordered sequence of tool-pose waypoints.
    pub fn plan_pose_waypoints(
        &mut self,
        goals: &[GoalToolPose],
        start: &JointState,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        if goals.is_empty() {
            return Err(MotionPlannerError::InvalidInput("goals must not be empty"));
        }
        let mut current = self.reorder_state(start)?;
        let dof = self.joint_names().len();
        let names = self.joint_names().to_vec();
        let mut combined: Vec<f32> = Vec::new();
        let mut cost = 0.0_f32;
        let mut duration = 0.0_f32;
        let mut attempts = Vec::new();
        for goal in goals {
            let segment = self.plan_pose(goal, &current, max_attempts)?;
            attempts.extend_from_slice(segment.attempts());
            if !segment.any_success() {
                return MotionPlannerResult::no_solution(dof, names, segment.status(), attempts);
            }
            let positions = segment.positions();
            if combined.is_empty() {
                combined.extend_from_slice(positions.data());
            } else {
                combined.extend_from_slice(&positions.data()[dof..]);
            }
            cost += segment.cost();
            duration += segment.duration();
            let shape = positions.shape();
            let steps = shape.get(1).copied().unwrap_or(0);
            if steps == 0 {
                return MotionPlannerResult::no_solution(dof, names, segment.status(), attempts);
            }
            let region = &positions.data()[(steps - 1) * dof..steps * dof];
            current = self.joint_state(region)?;
        }
        let steps = combined.len() / dof;
        let tensor = Tensor::new(&[1, steps, dof], combined)
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))?;
        Ok(MotionPlannerResult {
            positions: tensor,
            joint_names: names,
            success: vec![true],
            status: MotionPlannerStatus::Success,
            cost,
            duration,
            attempts,
        })
    }

    /// Plan an approach-to-grasp sequence.
    pub fn plan_grasp(
        &mut self,
        start: &JointState,
        approach: &GoalToolPose,
        grasp: &GoalToolPose,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.plan_pose_waypoints(&[approach.clone(), grasp.clone()], start, max_attempts)
    }

    /// Warm direct and graph branches with representative calls.
    pub fn warmup(
        &mut self,
        start: &JointState,
        goal: &GoalToolPose,
        iterations: usize,
        enable_graph: bool,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        for _ in 0..iterations.max(1) {
            let attempts = if enable_graph {
                self.cfg.max_attempts.max(2)
            } else {
                1
            };
            let _ = self.plan_pose(goal, start, attempts)?;
        }
        self.reset_seed();
        Ok(())
    }

    /// Replay all seed windows from their first sample.
    pub fn reset_seed(&mut self) {
        self.trajopt.reset_seed();
    }

    /// Clear cached shape state; this backend keeps no per-shape cache.
    pub fn reset_shape(&mut self) {}

    /// Reset graph replay state; the CPU backend has no CUDA graph to replay.
    pub fn reset_cuda_graph(&mut self) {
        self.graph = BidirectionalRrt::new(self.graph.config().clone())
            .expect("validated graph configuration");
    }

    /// Replace the collision world on both the solver and graph validator.
    pub fn update_world(&mut self, scene: Scene) {
        self.trajopt.update_world(scene);
        self.reset_seed();
    }

    /// Enable or disable one link's contribution to graph collision checks.
    pub fn enable_link_collision(
        &mut self,
        link: &str,
        enabled: bool,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        if !self.known_links.contains(link) {
            return Err(MotionPlannerError::InvalidInput("unknown link"));
        }
        if enabled {
            self.enabled_links.insert(link.to_owned());
        } else {
            self.enabled_links.remove(link);
        }
        Ok(())
    }

    /// Whether a link contributes to graph collision checks.
    #[must_use]
    pub fn link_collision_enabled(&self, link: &str) -> bool {
        self.enabled_links.contains(link)
    }

    /// Replace one link-local inertial for payload accounting.
    pub fn update_link_inertial(
        &mut self,
        link: &str,
        inertial: LinkInertial,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        if !self.known_links.contains(link) {
            return Err(MotionPlannerError::InvalidInput("unknown link"));
        }
        self.link_inertials.insert(link.to_owned(), inertial);
        Ok(())
    }

    /// Replace several link-local inertials atomically.
    pub fn update_links_inertials(
        &mut self,
        inertials: &[(String, LinkInertial)],
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        for (link, _) in inertials {
            if !self.known_links.contains(link.as_str()) {
                return Err(MotionPlannerError::InvalidInput("unknown link"));
            }
        }
        for (link, inertial) in inertials {
            self.link_inertials.insert(link.clone(), *inertial);
        }
        Ok(())
    }

    /// Return the registered inertial for a link.
    pub fn link_inertial(&self, link: &str) -> Option<&LinkInertial> {
        self.link_inertials.get(link)
    }

    /// Replace the tool-pose criteria on the shared optimizer.
    pub fn update_tool_criteria(
        &mut self,
        criteria: Vec<ToolPoseCriteria>,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        self.trajopt
            .update_tool_criteria(criteria)
            .map_err(|error| MotionPlannerError::Solver(format!("{error:?}")))
    }

    /// Release solver-owned state and mark the planner unusable.
    pub fn destroy(&mut self) {
        self.destroyed = true;
        self.enabled_links.clear();
        self.link_inertials.clear();
    }

    /// Whether this planner has been destroyed.
    #[must_use]
    pub fn is_destroyed(&self) -> bool {
        self.destroyed
    }
}
