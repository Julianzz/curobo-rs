// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composed motion planner built from the shared IK, trajectory, and graph ports.
//!
//! The planner is constructed once, warmed, and reused. It owns exactly one
//! `TrajOptSolver`, which in turn owns exactly one IK solver. No planner or IK
//! solver is created inside a request, and no cache indexed by a locked-joint
//! value exists. Python/CUDA parity is a G3-blocked gate; the tests here are
//! deterministic self-consistency and analytical fixtures only.

use curobo_collision::{AttachmentManager, LinkInertial, Scene, SceneCapacity};
use curobo_cost::{ToolPoseCriteria, ToolRelativeTransformCriteria, ToolVelocityLimitCriteria};
use curobo_graph::{BidirectionalRrt, EdgeValidator, GraphError, GraphPlannerConfig};
use curobo_solver::{
    LinkInertialUpdate, TrajOptConfig, TrajOptError, TrajOptResult, TrajOptScratch, TrajOptSolver,
};
use curobo_types::{GoalToolPose, JointState, ShapeError, Tensor, TypeError, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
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
    /// The shared trajectory optimizer rejected a value.
    #[error("solver failure: {0}")]
    Solver(#[from] TrajOptError),
    /// The graph planner rejected a request.
    #[error("graph failure: {0}")]
    Graph(#[from] GraphError),
    /// A request exceeds the planner's fixed capacity.
    #[error("configured capacity exceeded")]
    Capacity,
    /// A batch capacity request exceeds the documented construction limit.
    ///
    /// [`crate::BatchMotionPlanner::new`] builds one isolated planner per slot,
    /// so a capacity beyond [`crate::BATCH_CAPACITY_LIMIT`] is rejected before
    /// any planner is constructed.
    #[error("batch capacity {value} exceeds the {maximum}-slot limit")]
    CapacityTooLarge {
        /// Requested capacity.
        value: usize,
        /// Largest accepted capacity.
        maximum: usize,
    },
    /// The planner was destroyed and cannot be reused.
    #[error("motion planner has been destroyed")]
    Destroyed,
}

impl From<ShapeError> for MotionPlannerError {
    fn from(error: ShapeError) -> Self {
        Self::Solver(TrajOptError::from(error))
    }
}

impl From<TypeError> for MotionPlannerError {
    fn from(error: TypeError) -> Self {
        Self::Solver(TrajOptError::from(error))
    }
}

impl From<curobo_solver::IkError> for MotionPlannerError {
    fn from(error: curobo_solver::IkError) -> Self {
        Self::Solver(TrajOptError::from(error))
    }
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

/// Result slots allocated once and reused across calls.
///
/// Each slot holds `[1, max_steps, dof]` positions, where `max_steps` is the
/// validated dense horizon capped by `curobo_solver::MAX_TRAJECTORY_STEPS`; the
/// slot count and the horizon together bound the eager allocation.
const REUSABLE_RESULT_SLOTS: usize = 1024;

/// Tolerances and orientation policy of one waypoint request.
///
/// Tolerances are `[position_m, orientation_rad]`; the orientation angle must
/// stay in `(0, pi]`. `final_tolerance` applies to the last waypoint and
/// `path_tolerance` to intermediate waypoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaypointPlanOptions {
    /// Intermediate waypoint `[position_m, orientation_rad]` tolerance.
    pub path_tolerance: [f32; 2],
    /// Final waypoint `[position_m, orientation_rad]` tolerance.
    pub final_tolerance: [f32; 2],
    /// Track orientation targets; `false` ignores waypoint rotations.
    pub track_orientation: bool,
}

impl Default for WaypointPlanOptions {
    fn default() -> Self {
        Self {
            path_tolerance: [0.02, 10.0_f32.to_radians()],
            final_tolerance: [0.005, 0.05],
            track_orientation: true,
        }
    }
}

impl WaypointPlanOptions {
    /// Validate both `[position_m, orientation_rad]` tolerance pairs.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::InvalidInput`] for non-finite or
    /// out-of-range tolerances.
    pub fn validate(&self) -> Result<(), MotionPlannerError> {
        for tolerance in [self.path_tolerance, self.final_tolerance] {
            if !tolerance[0].is_finite() || tolerance[0] <= 0.0 {
                return Err(MotionPlannerError::InvalidInput(
                    "position tolerance must be finite and positive",
                ));
            }
            if !tolerance[1].is_finite()
                || tolerance[1] <= 0.0
                || tolerance[1] > std::f32::consts::PI
            {
                return Err(MotionPlannerError::InvalidInput(
                    "orientation tolerance must be finite and in (0, pi]",
                ));
            }
        }
        Ok(())
    }
}

/// Sanitized scalar telemetry of one graph-planner invocation.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphCallTelemetry {
    /// Wall time spent in the graph search, in seconds.
    pub solve_time: f32,
    /// Whether the search returned a path.
    pub success: bool,
    /// Optional wall time reported by the host timer.
    pub wall_time: Option<f32>,
    /// Optional graph growth iterations used by the search.
    pub growth_steps: Option<usize>,
    /// Whether the search exhausted its growth budget without a path.
    pub budget_exhausted: Option<bool>,
    /// Whether a failure-extension phase produced the recorded path.
    pub used_failure_extension: Option<bool>,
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
    /// Number of native states in the configured reference grid.
    pub native_horizon: usize,
    /// Stationary boundary samples reserved at each end of the native grid.
    pub waypoint_padding: usize,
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
            native_horizon: 81,
            waypoint_padding: 4,
        }
    }
}

impl MotionPlannerConfig {
    /// Validate positive budgets, finite resolutions, and the optimize horizon.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::InvalidConfig`] for zero budgets,
    /// non-finite or non-positive resolutions, and for a trajectory-optimizer
    /// configuration whose `max_dt` is below `1e-4` or whose dense sample
    /// count would exceed `MAX_TRAJECTORY_STEPS`. The horizon check runs here,
    /// before any buffer is allocated, so a tiny `max_dt` is a typed
    /// configuration error rather than an allocation failure or panic.
    pub fn validate(&self) -> Result<(), MotionPlannerError> {
        self.trajopt
            .validate()
            .map_err(MotionPlannerError::InvalidConfig)?;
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
        if self.waypoint_padding == 0
            || self
                .native_horizon
                .checked_sub(2 * self.waypoint_padding + 1)
                .is_none()
        {
            return Err(MotionPlannerError::InvalidConfig("native_horizon"));
        }
        Ok(())
    }
}

/// Cumulative counters of one planner instance.
#[derive(Clone, Debug, Default, PartialEq)]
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
    /// Outer planning attempts executed by the last planning call.
    pub last_planning_attempts: usize,
    /// Graph-plan time accumulated during the last planning call, in seconds.
    pub last_graph_time: f32,
    /// Graph-plan invocations made during the last planning call.
    pub last_graph_calls: usize,
    /// Whether any graph invocation in the last planning call found a path.
    pub last_graph_success: bool,
    /// One record per graph invocation in the last planning call.
    pub last_graph_call_telemetry: Vec<GraphCallTelemetry>,
}

#[derive(Debug)]
struct ResultSlot {
    positions: Tensor,
    joint_names: Vec<String>,
    success: Vec<bool>,
    status: MotionPlannerStatus,
    cost: f32,
    duration: f32,
    dt: f32,
    attempts: Vec<AttemptKind>,
}

impl ResultSlot {
    fn new(
        dof: usize,
        joint_names: &[String],
        max_steps: usize,
        max_attempts: usize,
    ) -> Result<Self, MotionPlannerError> {
        Ok(Self {
            positions: Tensor::zeros(&[1, max_steps, dof])?,
            joint_names: joint_names.to_vec(),
            success: vec![false],
            status: MotionPlannerStatus::NoSolution,
            cost: f32::INFINITY,
            duration: 0.0,
            dt: 0.0,
            attempts: Vec::with_capacity(max_attempts.max(1)),
        })
    }
}

/// One planning outcome with per-problem success flags.
#[derive(Clone, Debug)]
pub struct MotionPlannerResult {
    slot: Arc<ResultSlot>,
}

struct PlannerScratch {
    endpoint_values: Vec<f32>,
    positions: Vec<f32>,
}

impl MotionPlannerResult {
    fn no_solution(
        dof: usize,
        joint_names: Vec<String>,
        status: MotionPlannerStatus,
        attempts: Vec<AttemptKind>,
    ) -> Result<Self, MotionPlannerError> {
        let max_steps = 1;
        let mut slot = ResultSlot::new(dof, &joint_names, max_steps, attempts.len())?;
        slot.status = status;
        slot.attempts = attempts;
        Ok(Self {
            slot: Arc::new(slot),
        })
    }

    fn from_trajopt(
        result: &TrajOptResult,
        attempts: Vec<AttemptKind>,
    ) -> Result<Self, MotionPlannerError> {
        let status = if result.is_success() {
            MotionPlannerStatus::Success
        } else {
            MotionPlannerStatus::NoSolution
        };
        let dof = result.joint_names().len();
        let steps = result
            .positions()
            .and_then(|positions| positions.shape().get(1).copied())
            .unwrap_or(1);
        let mut slot = ResultSlot::new(dof, result.joint_names(), steps, attempts.len())?;
        slot.positions.resize(&[1, steps, dof], 0.0)?;
        if let Some(positions) = result.positions() {
            slot.positions.data_mut().copy_from_slice(positions.data());
        }
        slot.success[0] = result.is_success();
        slot.status = status;
        slot.cost = result.cost();
        slot.duration = result.duration();
        slot.dt = result.dt();
        slot.attempts = attempts;
        Ok(Self {
            slot: Arc::new(slot),
        })
    }

    fn set_attempts(&mut self, attempts: &[AttemptKind]) {
        if let Some(slot) = Arc::get_mut(&mut self.slot) {
            slot.attempts.clear();
            slot.attempts.extend_from_slice(attempts);
        }
    }

    /// Per-problem success flags.
    pub fn success(&self) -> &[bool] {
        &self.slot.success
    }

    /// Whether any problem succeeded.
    #[must_use]
    pub fn any_success(&self) -> bool {
        self.success().iter().any(|flag| *flag)
    }

    /// Dense joint positions `[batch, horizon, dof]`.
    pub fn positions(&self) -> &Tensor {
        &self.slot.positions
    }

    /// Joint names in the order of the last tensor axis.
    pub fn joint_names(&self) -> &[String] {
        &self.slot.joint_names
    }

    /// Terminal status after all attempts.
    pub fn status(&self) -> MotionPlannerStatus {
        self.slot.status
    }

    /// Selected trajectory cost.
    pub fn cost(&self) -> f32 {
        self.slot.cost
    }

    /// Selected trajectory duration in seconds.
    pub fn duration(&self) -> f32 {
        self.slot.duration
    }

    /// Uniform dense time step between trajectory samples, in seconds.
    pub fn dt(&self) -> f32 {
        self.slot.dt
    }

    /// Attempts run in request order.
    pub fn attempts(&self) -> &[AttemptKind] {
        &self.slot.attempts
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
    result_slots: Vec<Arc<ResultSlot>>,
    scratch: PlannerScratch,
    max_steps: usize,
    attachment_manager: AttachmentManager,
    scene_capacity: SceneCapacity,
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
        let scene_capacity = cfg.trajopt.scene_capacity;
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
            // One environment, one query: lanes are query concurrency, not envs.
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
        graph_cfg.validate()?;
        let graph = BidirectionalRrt::new(graph_cfg)?;
        let trajopt = TrajOptSolver::new(kinematics, cfg.trajopt.clone())?;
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
        let names = trajopt.joint_names().to_vec();
        // The dense horizon was validated against `MAX_TRAJECTORY_STEPS` when
        // the solver was built, so every slot below is bounded.
        let max_steps = trajopt
            .cfg()
            .max_samples()
            .map_err(MotionPlannerError::InvalidConfig)?;
        let scratch_len = max_steps
            .checked_mul(dof)
            .ok_or(MotionPlannerError::InvalidConfig(
                "max_steps * dof overflows usize",
            ))?;
        let attachment_manager = AttachmentManager::from_model(trajopt.kinematics().model());
        let scratch = PlannerScratch {
            endpoint_values: vec![0.0; dof],
            positions: vec![0.0; scratch_len],
        };
        let mut result_slots = Vec::with_capacity(REUSABLE_RESULT_SLOTS);
        for _ in 0..REUSABLE_RESULT_SLOTS {
            result_slots.push(Arc::new(ResultSlot::new(
                dof,
                &names,
                max_steps,
                cfg.max_attempts,
            )?));
        }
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
            result_slots,
            scratch,
            max_steps,
            attachment_manager,
            scene_capacity,
        })
    }

    fn ensure_active(&self) -> Result<(), MotionPlannerError> {
        if self.destroyed {
            Err(MotionPlannerError::Destroyed)
        } else {
            Ok(())
        }
    }

    fn begin_planning_telemetry(&mut self) {
        self.telemetry.last_planning_attempts = 0;
        self.telemetry.last_graph_time = 0.0;
        self.telemetry.last_graph_calls = 0;
        self.telemetry.last_graph_success = false;
        self.telemetry.last_graph_call_telemetry.clear();
    }

    fn prepare_result_slot<'a>(
        slots: &'a mut Vec<Arc<ResultSlot>>,
        dof: usize,
        joint_names: &[String],
        max_steps: usize,
        max_attempts: usize,
    ) -> &'a mut Arc<ResultSlot> {
        if let Some(index) = slots.iter().position(|slot| Arc::strong_count(slot) == 1) {
            return &mut slots[index];
        }
        slots.push(Arc::new(
            ResultSlot::new(dof, joint_names, max_steps, max_attempts)
                .expect("the slot layout was validated at construction"),
        ));
        slots.last_mut().expect("a slot was just pushed")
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

    /// Forward kinematics shared by this planner's solvers.
    pub fn kinematics(&self) -> &curobo_kinematics::Kinematics {
        self.trajopt.kinematics()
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
        Ok(state.reorder(self.joint_names())?)
    }

    fn joint_state(&self, values: &[f32]) -> Result<JointState, MotionPlannerError> {
        let position = Tensor::new(&[1, values.len()], values.to_vec())?;
        Ok(JointState::from_position(
            position,
            Some(self.joint_names().to_vec()),
        )?)
    }

    fn endpoint_config(
        &mut self,
        goal: &GoalToolPose,
        current: &JointState,
    ) -> Result<Option<Vec<f32>>, MotionPlannerError> {
        let ik =
            self.trajopt
                .ik_mut()
                .solve_pose(goal, Some(current), None, self.cfg.return_seeds)?;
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

    /// Run one direct optimization attempt.
    ///
    /// # Errors
    ///
    /// A malformed start or goal is a typed solver failure and propagates;
    /// it must not be reported as [`MotionPlannerStatus::NoSolution`]. Only an
    /// optimizer outcome (`TrajOptResult` with `success == false`) is a
    /// no-solution result.
    fn direct_attempt(
        &mut self,
        start: &JointState,
        goal: &JointState,
    ) -> Result<TrajOptResult, MotionPlannerError> {
        Ok(self.trajopt.solve_cspace(start, goal)?)
    }

    /// Validator used by every graph search and sample-feasibility query.
    ///
    /// A single constructor keeps the acceptance used for planned starts and
    /// for [`MotionPlanner::check_samples_feasibility`] identical.
    fn edge_validator(&self) -> BoundsValidator<'_> {
        BoundsValidator {
            kinematics: self.trajopt.kinematics(),
            scene: self.trajopt.scene(),
            lower: &self.lower,
            upper: &self.upper,
            joint_names: self.trajopt.joint_names(),
            enabled_links: &self.enabled_links,
            sphere_owners: &self.sphere_owners,
            steps: self.cfg.edge_validation_steps,
            margin: self.cfg.collision_margin,
        }
    }

    fn graph_attempt(
        &mut self,
        start: &JointState,
        goal: &JointState,
    ) -> Result<Option<MotionPlannerResult>, MotionPlannerError> {
        let start_values = start.position().data().to_vec();
        let goal_values = goal.position().data().to_vec();
        let started = Instant::now();
        let query = {
            let validator = self.edge_validator();
            self.graph
                .find_path(&start_values, &goal_values, &validator)
        };
        let elapsed = started.elapsed().as_secs_f32();
        let success = query.as_ref().is_ok_and(|result| result.success());
        self.telemetry.last_graph_time += elapsed;
        self.telemetry.last_graph_calls += 1;
        self.telemetry.last_graph_success |= success;
        self.telemetry
            .last_graph_call_telemetry
            .push(GraphCallTelemetry {
                solve_time: elapsed,
                success,
                wall_time: None,
                growth_steps: None,
                budget_exhausted: Some(!success),
                used_failure_extension: None,
            });
        let query = query?;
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
        let mut dt = 0.0_f32;
        let mut success = true;
        for pair in waypoints.windows(2) {
            let start = self.joint_state(&pair[0])?;
            let goal = self.joint_state(&pair[1])?;
            let result = self.trajopt.solve_cspace(&start, &goal)?;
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
            dt = result.dt();
        }
        if !success || positions.is_empty() {
            return Ok(None);
        }
        let dof = self.joint_names().len();
        let steps = positions.len() / dof;
        let tensor = Tensor::new(&[1, steps, dof], positions)?;
        let mut slot = ResultSlot::new(dof, self.joint_names(), steps, 1)?;
        slot.positions.data_mut().copy_from_slice(tensor.data());
        slot.success[0] = true;
        slot.status = MotionPlannerStatus::Success;
        slot.cost = cost;
        slot.duration = duration;
        slot.dt = if steps > 1 {
            duration / (steps - 1) as f32
        } else {
            dt
        };
        slot.attempts.push(AttemptKind::Graph);
        Ok(Some(MotionPlannerResult {
            slot: Arc::new(slot),
        }))
    }

    fn attempt_kind(&self, attempt: usize, enable_graph_attempt: usize) -> AttemptKind {
        if attempt < enable_graph_attempt {
            AttemptKind::Direct
        } else {
            AttemptKind::Graph
        }
    }

    fn can_use_scratch(
        &self,
        goal: &GoalToolPose,
        start: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> bool {
        let shape = goal.position().shape();
        max_attempts.max(1) == 1
            && self.attempt_kind(0, enable_graph_attempt) == AttemptKind::Direct
            && goal.tool_frames() == self.trajopt.kinematics().tool_frames()
            && shape.len() == 5
            && shape[0] == 1
            && shape[1] == 1
            && start
                .joint_names()
                .is_none_or(|names| names == self.joint_names())
            && start.position().data().len() == self.lower.len()
    }

    fn plan_pose_scratch(
        &mut self,
        goal: &GoalToolPose,
        start: &JointState,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        let dof = self.lower.len();
        let start_values = start.position().data();
        self.telemetry.attempts += 1;
        self.telemetry.direct_attempts += 1;
        let endpoint = {
            let PlannerScratch {
                endpoint_values, ..
            } = &mut self.scratch;
            self.trajopt
                .ik_mut()
                .solve_pose_values(goal, Some(start), endpoint_values)?
        };
        let mut dt = 0.0;
        let mut cost = f32::INFINITY;
        let mut duration = 0.0;
        let mut iterations = 0usize;
        let solved = if endpoint {
            let mut output = TrajOptScratch {
                dt: &mut dt,
                cost: &mut cost,
                duration: &mut duration,
                iterations: &mut iterations,
            };
            let PlannerScratch {
                endpoint_values,
                positions,
            } = &mut self.scratch;
            self.trajopt.solve_cspace_values(
                start_values,
                endpoint_values,
                goal,
                positions,
                &mut output,
            )?
        } else {
            false
        };
        let _ = iterations;
        let success = endpoint && solved;
        let status = if success {
            MotionPlannerStatus::Success
        } else if endpoint {
            MotionPlannerStatus::NoSolution
        } else {
            MotionPlannerStatus::Unreachable
        };
        let direct = [AttemptKind::Direct];
        let attempts: &[AttemptKind] = if endpoint { &direct } else { &[] };
        self.telemetry.calls += 1;
        self.telemetry.reused_calls += 1;
        self.telemetry.last_planning_attempts = 1;
        if success {
            self.telemetry.successes += 1;
        } else {
            self.telemetry.failures += 1;
        }
        let steps = if success {
            self.scratch.positions.len() / dof
        } else {
            1
        };
        let dof = self.lower.len();
        let slot = Self::prepare_result_slot(
            &mut self.result_slots,
            dof,
            self.trajopt.joint_names(),
            self.max_steps,
            self.cfg.max_attempts,
        );
        let result = Arc::get_mut(slot).expect("a free result slot is unique");
        result.positions.resize(&[1, steps, dof], 0.0)?;
        if success {
            result
                .positions
                .data_mut()
                .copy_from_slice(&self.scratch.positions);
        }
        result.success[0] = success;
        result.status = status;
        result.cost = if success { cost } else { f32::INFINITY };
        result.duration = if success { duration } else { 0.0 };
        result.dt = if success { dt } else { 0.0 };
        result.attempts.clear();
        result.attempts.extend_from_slice(attempts);
        Ok(MotionPlannerResult { slot: slot.clone() })
    }

    fn plan_joint_goal(
        &mut self,
        start: &JointState,
        goal: &JointState,
        max_attempts: usize,
        count_call: bool,
        enable_graph_attempt: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        let start = self.reorder_state(start)?;
        let goal = self.reorder_state(goal)?;
        let attempts_limit = max_attempts.max(1);
        let mut attempts = Vec::new();
        let mut best: Option<MotionPlannerResult> = None;
        for attempt in 0..attempts_limit {
            let kind = self.attempt_kind(attempt, enable_graph_attempt);
            attempts.push(kind);
            self.telemetry.attempts += 1;
            let candidate = match kind {
                AttemptKind::Direct => {
                    self.telemetry.direct_attempts += 1;
                    let result = self.direct_attempt(&start, &goal)?;
                    MotionPlannerResult::from_trajopt(&result, attempts.clone())?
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
        self.telemetry.last_planning_attempts = attempts.len();
        if count_call {
            self.telemetry.calls += 1;
            self.telemetry.reused_calls += 1;
        }
        if let Some(ref mut result) = best {
            result.set_attempts(&attempts);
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
        let threshold = self.cfg.graph_attempt_after;
        self.plan_cspace_with_graph_attempt(start, goal, max_attempts, threshold)
    }

    /// Plan a joint-space path with a per-request graph activation attempt.
    pub fn plan_cspace_with_graph_attempt(
        &mut self,
        start: &JointState,
        goal: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        self.begin_planning_telemetry();
        self.plan_joint_goal(start, goal, max_attempts, true, enable_graph_attempt)
    }

    /// Evaluate exact per-sample state feasibility through the graph validator.
    ///
    /// This is the Rust API-parity surface for Python
    /// `BiRRTPlanner.check_samples_feasibility`: `samples` is a rank-2
    /// `[batch, dof]` tensor whose rows are tested with the same exact state
    /// validator the planner's own graph search uses. Exactness matters here:
    /// an approximation could accept a start the planner later rejects as
    /// `InvalidStart`, or a waypoint whose exact edge segment it later
    /// rejects, so a cheap approximation would disagree with the planner.
    ///
    /// The Python `clone_output` flag has no analogue: the returned mask is
    /// owned, so there is no borrowed internal buffer to clone or lend.
    ///
    /// # Single-goal contract
    ///
    /// `goal_query_idx` is deliberately absent, and there is no parameter that
    /// could select a goal. Upstream `e170ad6` only added a delegation layer:
    /// Python's `check_samples_feasibility` can carry a goal index because the
    /// planner owns a goal table and a rollout metric that the index selects
    /// from. This port has neither — its one goal is the argument of
    /// [`MotionPlanner::plan_pose`], and the graph validator has no goal-aware
    /// cost — so an index would select nothing. Accepting one would silently
    /// suggest that feasibility depends on a goal, when it depends only on the
    /// measured state, the world, and the joint limits.
    ///
    /// The mask is therefore goal-independent: `samples` is tested with
    /// [`EdgeValidator::state_valid`], which is the same acceptance a planned
    /// start receives. The `feasibility_mask_matches_graph_start_acceptance`
    /// and `feasibility_mask_is_goal_independent` goldens pin that contract.
    /// When a goal table and rollout metric exist, a `goal_query_idx` parameter
    /// can be added together with the state that makes it meaningful.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::Destroyed`] after [`MotionPlanner::destroy`],
    /// [`MotionPlannerError::InvalidInput`] when `samples` is not rank 2, does
    /// not have one column per joint, or is not finite, and
    /// [`MotionPlannerError::Graph`] for a malformed or out-of-range
    /// `env_query_idx`. An empty batch returns an empty mask without
    /// consulting the validator.
    pub fn check_samples_feasibility(
        &self,
        samples: &Tensor,
    ) -> Result<Vec<bool>, MotionPlannerError> {
        self.check_samples_feasibility_with_env(samples, None)
    }

    /// [`MotionPlanner::check_samples_feasibility`] with per-sample environments.
    ///
    /// The composed planner owns one world, so its graph configuration exposes
    /// a single environment lane; an index other than `0` is rejected. The
    /// validator's default [`EdgeValidator::state_valid_with_env`] ignores the
    /// index, so every sample is tested against that same world.
    ///
    /// There is no `goal_query_idx`: see the single-goal contract on
    /// [`MotionPlanner::check_samples_feasibility`]. An environment index
    /// selects a collision world, which this port does model; a goal index
    /// would select from a goal table, which it does not.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`MotionPlanner::check_samples_feasibility`],
    /// plus a [`MotionPlannerError::Graph`] error for a wrong-length or
    /// out-of-range index list.
    pub fn check_samples_feasibility_with_env(
        &self,
        samples: &Tensor,
        env_query_idx: Option<&[usize]>,
    ) -> Result<Vec<bool>, MotionPlannerError> {
        self.ensure_active()?;
        let shape = samples.shape();
        if shape.len() != 2 {
            return Err(MotionPlannerError::InvalidInput(
                "samples must be a rank-2 tensor",
            ));
        }
        let dof = self.joint_names().len();
        if shape[1] != dof {
            return Err(MotionPlannerError::InvalidInput(
                "samples must have one column per joint",
            ));
        }
        if !samples.is_finite() {
            return Err(MotionPlannerError::InvalidInput("samples must be finite"));
        }
        let rows = samples
            .data()
            .chunks_exact(dof)
            .map(<[f32]>::to_vec)
            .collect::<Vec<_>>();
        let validator = self.edge_validator();
        Ok(self
            .graph
            .check_samples_feasibility(&rows, &validator, env_query_idx)?)
    }

    /// Plan a tool-pose path using the planner's single owned IK solver.
    pub fn plan_pose(
        &mut self,
        goal: &GoalToolPose,
        start: &JointState,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        let threshold = self.cfg.graph_attempt_after;
        self.plan_pose_with_graph_attempt(goal, start, max_attempts, threshold)
    }

    /// Plan a tool-pose path with a per-request graph activation attempt.
    pub fn plan_pose_with_graph_attempt(
        &mut self,
        goal: &GoalToolPose,
        start: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        self.begin_planning_telemetry();
        self.plan_pose_inner(goal, start, max_attempts, enable_graph_attempt)
    }

    fn plan_pose_inner(
        &mut self,
        goal: &GoalToolPose,
        start: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        if self.can_use_scratch(goal, start, max_attempts, enable_graph_attempt) {
            return self.plan_pose_scratch(goal, start);
        }
        let start = self.reorder_state(start)?;
        let dof = self.joint_names().len();
        let names = self.joint_names().to_vec();
        let Some(values) = self.endpoint_config(goal, &start)? else {
            self.telemetry.calls += 1;
            self.telemetry.failures += 1;
            self.telemetry.last_planning_attempts = 1;
            return MotionPlannerResult::no_solution(
                dof,
                names,
                MotionPlannerStatus::Unreachable,
                Vec::new(),
            );
        };
        let goal_state = self.joint_state(&values)?;
        let mut result = self.plan_joint_goal(
            &start,
            &goal_state,
            max_attempts,
            true,
            enable_graph_attempt,
        )?;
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

    /// Resample ordered tool-pose targets onto the configured native grid.
    ///
    /// Positions interpolate linearly and quaternions use sign-consistent
    /// SLERP, retaining every requested target on a native sample and copying
    /// the start/last poses into the stationary boundary padding, matching
    /// `interpolate_pose_waypoints` in the Python reference.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::InvalidInput`] for malformed targets or
    /// mismatched tool frames, and [`MotionPlannerError::InvalidConfig`] for
    /// an unusable native grid.
    pub fn prepare_pose_waypoints(
        &self,
        waypoints: &GoalToolPose,
        current: &JointState,
    ) -> Result<GoalToolPose, MotionPlannerError> {
        self.ensure_active()?;
        let shape = waypoints.position().shape();
        if shape.len() != 5 || waypoints.quaternion().shape().len() != 5 {
            return Err(MotionPlannerError::InvalidInput(
                "waypoints must be a 5D goal pose",
            ));
        }
        if shape[0] != 1 {
            return Err(MotionPlannerError::InvalidInput(
                "waypoints require batch size 1",
            ));
        }
        let horizon = shape[1];
        if !(1..=256).contains(&horizon) {
            return Err(MotionPlannerError::InvalidInput(
                "waypoints require 1 to 256 targets",
            ));
        }
        if shape[3] != 1 {
            return Err(MotionPlannerError::InvalidInput(
                "waypoints require goalset size one",
            ));
        }
        let links = waypoints.num_links();
        let padding = self.cfg.waypoint_padding;
        let native_horizon = self.cfg.native_horizon;
        if padding < 1 || native_horizon <= 2 * padding + 1 {
            return Err(MotionPlannerError::InvalidConfig("native_horizon"));
        }
        let intervals = native_horizon - 2 * padding - 1;
        if horizon > intervals {
            return Err(MotionPlannerError::InvalidInput(
                "waypoints exceed the native reference grid",
            ));
        }
        let start = self.reorder_state(current)?;
        let state = self
            .trajopt
            .kinematics()
            .forward(&start)
            .map_err(MotionPlannerError::from)?;
        let start_tool = state.tool_poses();
        if start_tool.tool_frames() != waypoints.tool_frames() {
            return Err(MotionPlannerError::InvalidInput(
                "waypoint frames must match the model tool frames",
            ));
        }
        if start_tool.batch_size() != 1 || start_tool.horizon() != 1 {
            return Err(MotionPlannerError::InvalidInput(
                "current_state must be one configuration",
            ));
        }
        let points = horizon + 1;
        let mut seq_pos = vec![0.0f32; points * links * 3];
        let mut seq_quat = vec![0.0f32; points * links * 4];
        let start_position = start_tool.position().data();
        let start_quaternion = start_tool.quaternion().data();
        for link in 0..links {
            let position = &start_position[link * 3..link * 3 + 3];
            if !position.iter().all(|value| value.is_finite()) {
                return Err(MotionPlannerError::InvalidInput(
                    "current tool pose must be finite",
                ));
            }
            seq_pos[link * 3..link * 3 + 3].copy_from_slice(position);
            let quaternion = &start_quaternion[link * 4..link * 4 + 4];
            let normalized = normalize_quaternion(quaternion)?;
            seq_quat[link * 4..link * 4 + 4].copy_from_slice(&normalized);
        }
        let waypoint_position = waypoints.position().data();
        let waypoint_quaternion = waypoints.quaternion().data();
        for step in 0..horizon {
            for link in 0..links {
                let waypoint_index = step * links + link;
                let position = &waypoint_position[waypoint_index * 3..waypoint_index * 3 + 3];
                if !position.iter().all(|value| value.is_finite()) {
                    return Err(MotionPlannerError::InvalidInput(
                        "waypoint positions must be finite",
                    ));
                }
                let point = step + 1;
                let position_base = (point * links + link) * 3;
                seq_pos[position_base..position_base + 3].copy_from_slice(position);
                let quaternion = &waypoint_quaternion[waypoint_index * 4..waypoint_index * 4 + 4];
                let mut normalized = normalize_quaternion(quaternion)?;
                let previous_base = ((point - 1) * links + link) * 4;
                let dot = seq_quat[previous_base..previous_base + 4]
                    .iter()
                    .zip(normalized.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                if dot < 0.0 {
                    for value in &mut normalized {
                        *value = -*value;
                    }
                }
                let base = (point * links + link) * 4;
                seq_quat[base..base + 4].copy_from_slice(&normalized);
            }
        }
        let mut grid = vec![0usize; points];
        for (index, slot) in grid.iter_mut().enumerate().skip(1) {
            *slot = round_div_half_even(intervals * index, horizon);
        }
        let active = native_horizon - 2 * padding;
        let mut out_pos = vec![0.0f32; native_horizon * links * 3];
        let mut out_quat = vec![0.0f32; native_horizon * links * 4];
        for out_step in 0..native_horizon {
            let (point_or_segment, interpolate, t) = if out_step < padding {
                (Some(0usize), false, 0.0f32)
            } else if out_step >= padding + active {
                (Some(horizon), false, 0.0f32)
            } else {
                let query = out_step - padding;
                if let Some(point) = grid.iter().position(|value| *value == query) {
                    (Some(point), false, 0.0f32)
                } else {
                    let mut segment = 0usize;
                    while segment + 1 < grid.len() && grid[segment + 1] <= query {
                        segment += 1;
                    }
                    if segment + 1 >= grid.len() {
                        segment = grid.len() - 2;
                    }
                    let x0 = grid[segment];
                    let x1 = grid[segment + 1];
                    let t = if x1 > x0 {
                        (query - x0) as f32 / (x1 - x0) as f32
                    } else {
                        0.0
                    };
                    (Some(segment), true, t)
                }
            };
            let point_or_segment = point_or_segment.expect("every output step has a source");
            for link in 0..links {
                let base = (out_step * links + link) * 3;
                let quat_base = (out_step * links + link) * 4;
                if !interpolate {
                    let source = (point_or_segment * links + link) * 3;
                    out_pos[base..base + 3].copy_from_slice(&seq_pos[source..source + 3]);
                    let source = (point_or_segment * links + link) * 4;
                    out_quat[quat_base..quat_base + 4]
                        .copy_from_slice(&seq_quat[source..source + 4]);
                    continue;
                }
                let next = (point_or_segment + 1).min(points - 1);
                let p0 = &seq_pos[(point_or_segment * links + link) * 3..][..3];
                let p1 = &seq_pos[(next * links + link) * 3..][..3];
                for axis in 0..3 {
                    out_pos[base + axis] = p0[axis] + (p1[axis] - p0[axis]) * t;
                }
                let q0: [f32; 4] = seq_quat[(point_or_segment * links + link) * 4..][..4]
                    .try_into()
                    .expect("four quaternion entries");
                let q1: [f32; 4] = seq_quat[(next * links + link) * 4..][..4]
                    .try_into()
                    .expect("four quaternion entries");
                let slerped = slerp(&q0, &q1, t);
                out_quat[quat_base..quat_base + 4].copy_from_slice(&slerped);
            }
        }
        let position = Tensor::new(&[1, native_horizon, links, 1, 3], out_pos)
            .map_err(MotionPlannerError::from)?;
        let quaternion = Tensor::new(&[1, native_horizon, links, 1, 4], out_quat)
            .map_err(MotionPlannerError::from)?;
        GoalToolPose::new(waypoints.tool_frames().to_vec(), position, quaternion)
            .map_err(MotionPlannerError::from)
    }

    /// Plan through an ordered sequence of tool-pose waypoints.
    pub fn plan_pose_waypoints(
        &mut self,
        goals: &[GoalToolPose],
        start: &JointState,
        max_attempts: usize,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.plan_pose_waypoints_impl(goals, start, max_attempts, None)
    }

    /// Plan through ordered tool-pose waypoints with explicit tolerances.
    pub fn plan_pose_waypoints_with_options(
        &mut self,
        goals: &[GoalToolPose],
        start: &JointState,
        max_attempts: usize,
        options: WaypointPlanOptions,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        options.validate()?;
        self.plan_pose_waypoints_impl(goals, start, max_attempts, Some(options))
    }

    fn plan_pose_waypoints_impl(
        &mut self,
        goals: &[GoalToolPose],
        start: &JointState,
        max_attempts: usize,
        options: Option<WaypointPlanOptions>,
    ) -> Result<MotionPlannerResult, MotionPlannerError> {
        self.ensure_active()?;
        self.begin_planning_telemetry();
        if goals.is_empty() {
            return Err(MotionPlannerError::InvalidInput("goals must not be empty"));
        }
        let mut current = self.reorder_state(start)?;
        let dof = self.joint_names().len();
        let names = self.joint_names().to_vec();
        let mut combined: Vec<f32> = Vec::new();
        let mut cost = 0.0_f32;
        let mut duration = 0.0_f32;
        let mut last_dt = 0.0_f32;
        let mut attempts = Vec::new();
        for (goal_index, goal) in goals.iter().enumerate() {
            if goal.position().shape().len() != 5
                || goal.position().shape()[0] != 1
                || goal.position().shape()[1] != 1
            {
                return Err(MotionPlannerError::InvalidInput(
                    "waypoint goals require batch size 1 and horizon 1",
                ));
            }
            let plan_goal = match options {
                Some(option) if !option.track_orientation => {
                    self.goal_with_current_orientation(goal, &current)?
                }
                _ => goal.clone(),
            };
            let segment = self.plan_pose_inner(
                &plan_goal,
                &current,
                max_attempts,
                self.cfg.graph_attempt_after,
            )?;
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
            last_dt = segment.dt();
            let shape = positions.shape();
            let steps = shape.get(1).copied().unwrap_or(0);
            if steps == 0 {
                return MotionPlannerResult::no_solution(dof, names, segment.status(), attempts);
            }
            let region = &positions.data()[(steps - 1) * dof..steps * dof];
            let end_state = self.joint_state(region)?;
            if let Some(option) = options {
                let is_final = goal_index + 1 == goals.len();
                let tolerance = if is_final {
                    option.final_tolerance
                } else {
                    option.path_tolerance
                };
                let [position_error, rotation_error] = self.pose_error(&end_state, goal)?;
                if position_error > tolerance[0]
                    || (option.track_orientation && rotation_error > tolerance[1])
                {
                    return MotionPlannerResult::no_solution(
                        dof,
                        names,
                        segment.status(),
                        attempts,
                    );
                }
            }
            current = end_state;
        }
        let steps = combined.len() / dof;
        let tensor = Tensor::new(&[1, steps, dof], combined)?;
        let mut slot = ResultSlot::new(dof, &names, steps, attempts.len())?;
        slot.positions.data_mut().copy_from_slice(tensor.data());
        slot.success[0] = true;
        slot.status = MotionPlannerStatus::Success;
        slot.cost = cost;
        slot.duration = duration;
        slot.dt = if steps > 1 {
            duration / (steps - 1) as f32
        } else {
            last_dt
        };
        slot.attempts = attempts;
        Ok(MotionPlannerResult {
            slot: Arc::new(slot),
        })
    }

    /// Pick the first reachable goal-set entry with the planner's owned IK.
    pub fn select_grasp_goalset(
        &mut self,
        goal: &GoalToolPose,
        current: &JointState,
    ) -> Result<GoalsetSelection, MotionPlannerError> {
        self.ensure_active()?;
        let start = self.reorder_state(current)?;
        let result = self
            .trajopt
            .ik_mut()
            .solve_pose(goal, Some(&start), None, 1)
            .map_err(MotionPlannerError::from)?;
        let success = result.success().iter().any(|flag| *flag);
        let dof = self.lower.len();
        let solution_tensor = result.solution();
        let mut solution = vec![0.0f32; dof];
        if success && solution_tensor.data().len() >= dof {
            solution.copy_from_slice(&solution_tensor.data()[..dof]);
        }
        let goalset_index = result.goalset_index().first().copied().unwrap_or(0).max(0) as usize;
        Ok(GoalsetSelection {
            success,
            goalset_index,
            solution,
        })
    }

    fn goal_with_current_orientation(
        &self,
        goal: &GoalToolPose,
        current: &JointState,
    ) -> Result<GoalToolPose, MotionPlannerError> {
        let frames = self.trajopt.kinematics().tool_frames().to_vec();
        let ordered = if goal.tool_frames() == frames.as_slice() {
            goal.clone()
        } else {
            goal.reorder_links(&frames)
                .map_err(MotionPlannerError::from)?
        };
        let state = self
            .trajopt
            .kinematics()
            .forward(current)
            .map_err(MotionPlannerError::from)?;
        let tool = state.tool_poses();
        if tool.batch_size() != 1 || tool.horizon() != 1 {
            return Err(MotionPlannerError::InvalidInput(
                "current_state must be one configuration",
            ));
        }
        let links = ordered.num_links();
        let goalset = ordered.num_goalset();
        let current_quaternion = tool.quaternion().data();
        let position_tensor = Tensor::new(
            ordered.position().shape(),
            ordered.position().data().to_vec(),
        )
        .map_err(MotionPlannerError::from)?;
        let mut out = Vec::with_capacity(links * goalset * 4);
        for link in 0..links {
            let q = &current_quaternion[link * 4..link * 4 + 4];
            for _ in 0..goalset {
                out.extend_from_slice(q);
            }
        }
        let quaternion =
            Tensor::new(&[1, 1, links, goalset, 4], out).map_err(MotionPlannerError::from)?;
        GoalToolPose::new(ordered.tool_frames().to_vec(), position_tensor, quaternion)
            .map_err(MotionPlannerError::from)
    }

    fn pose_error(
        &self,
        state: &JointState,
        goal: &GoalToolPose,
    ) -> Result<[f32; 2], MotionPlannerError> {
        let frames = self.trajopt.kinematics().tool_frames().to_vec();
        let ordered = if goal.tool_frames() == frames.as_slice() {
            goal.clone()
        } else {
            goal.reorder_links(&frames)
                .map_err(MotionPlannerError::from)?
        };
        let forward = self
            .trajopt
            .kinematics()
            .forward(state)
            .map_err(MotionPlannerError::from)?;
        let tool = forward.tool_poses();
        if tool.batch_size() != 1 || tool.horizon() != 1 {
            return Err(MotionPlannerError::InvalidInput(
                "endpoint must be one configuration",
            ));
        }
        let links = frames.len();
        let goalset = ordered.num_goalset();
        let current_position = tool.position().data();
        let current_quaternion = tool.quaternion().data();
        let goal_position = ordered.position().data();
        let goal_quaternion = ordered.quaternion().data();
        let mut max_position = 0.0f32;
        let mut max_rotation = 0.0f32;
        for link in 0..links {
            let cp = &current_position[link * 3..link * 3 + 3];
            let cq = normalize_quaternion(&current_quaternion[link * 4..link * 4 + 4])?;
            let mut best_position = f32::INFINITY;
            let mut best_rotation = 0.0f32;
            for entry in 0..goalset {
                let base = (link * goalset + entry) * 3;
                let gp = &goal_position[base..base + 3];
                let distance =
                    ((cp[0] - gp[0]).powi(2) + (cp[1] - gp[1]).powi(2) + (cp[2] - gp[2]).powi(2))
                        .sqrt();
                let q_base = (link * goalset + entry) * 4;
                let gq = normalize_quaternion(&goal_quaternion[q_base..q_base + 4])?;
                let dot = cq
                    .iter()
                    .zip(gq.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    .abs()
                    .clamp(0.0, 1.0);
                let angle = 2.0 * dot.acos();
                if distance < best_position {
                    best_position = distance;
                    best_rotation = angle;
                }
            }
            max_position = max_position.max(best_position);
            max_rotation = max_rotation.max(best_rotation);
        }
        Ok([max_position, max_rotation])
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
        self.telemetry.last_graph_time = 0.0;
        self.telemetry.last_graph_calls = 0;
        self.telemetry.last_graph_success = false;
        self.telemetry.last_graph_call_telemetry.clear();
        self.reset_seed();
        Ok(())
    }

    /// Replay all seed windows from their first sample.
    pub fn reset_seed(&mut self) {
        self.trajopt.reset_seed();
    }

    /// Clear cached shape state on the owned solver.
    ///
    /// The planner itself holds no per-shape cache; it delegates to the
    /// trajectory optimizer, whose CPU backend keeps only the last result.
    pub fn reset_shape(&mut self) {
        self.trajopt.reset_shape();
    }

    /// Reset graph replay state; the CPU backend has no CUDA graph to replay.
    pub fn reset_cuda_graph(&mut self) {
        self.graph = BidirectionalRrt::new(self.graph.config().clone())
            .expect("validated graph configuration");
    }

    /// Replace the collision world on both the solver and graph validator.
    ///
    /// The replacement must fit the solver's `scene_capacity` budget
    /// ([`MotionPlannerConfig::trajopt`]'s `scene_capacity`). A larger world is
    /// rejected before anything is mutated, so the previous world stays active
    /// and a later plan still sees it.
    ///
    /// # Errors
    ///
    /// Returns [`MotionPlannerError::Capacity`] when any obstacle category of
    /// the replacement exceeds the configured capacity.
    pub fn update_world(&mut self, scene: Scene) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        self.trajopt
            .update_world(scene)
            .map_err(|_| MotionPlannerError::Capacity)?;
        self.scene_capacity = self.trajopt.cfg().scene_capacity;
        self.reset_seed();
        self.reset_cuda_graph();
        Ok(())
    }

    /// Clear the collision world and graph nodes while retaining buffer capacities.
    pub fn clear_scene_cache(&mut self) {
        if self.destroyed {
            return;
        }
        let empty = Scene::new(self.scene_capacity);
        let _ = self.trajopt.update_world(empty);
        self.reset_seed();
        self.reset_cuda_graph();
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
        self.update_link_inertial_parts(
            link,
            Some(inertial.mass),
            Some(inertial.center_of_mass.to_array()),
            Some(inertial.inertia),
        )
    }

    /// Replace selected fields of one link-local inertial.
    pub fn update_link_inertial_parts(
        &mut self,
        link: &str,
        mass: Option<f32>,
        com: Option<[f32; 3]>,
        inertia: Option<[f32; 6]>,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        if !self.known_links.contains(link) {
            return Err(MotionPlannerError::InvalidInput("unknown link"));
        }
        if mass.is_none() && com.is_none() && inertia.is_none() {
            return Err(MotionPlannerError::InvalidInput(
                "at least one of mass, com, or inertia is required",
            ));
        }
        self.trajopt
            .update_link_inertial(link, mass, com, inertia)
            .map_err(MotionPlannerError::from)?;
        if let Some(updated) = self.trajopt.ik().link_inertial(link).copied() {
            self.link_inertials.insert(link.to_owned(), updated);
        }
        Ok(())
    }

    /// Replace several link-local inertials atomically.
    pub fn update_links_inertials(
        &mut self,
        inertials: &[(String, LinkInertial)],
    ) -> Result<(), MotionPlannerError> {
        let updates = inertials
            .iter()
            .map(|(link, inertial)| {
                (
                    link.clone(),
                    Some(inertial.mass),
                    Some(inertial.center_of_mass.to_array()),
                    Some(inertial.inertia),
                )
            })
            .collect::<Vec<_>>();
        self.update_links_inertial_parts(&updates)
    }

    /// Replace selected fields of several link-local inertials atomically.
    pub fn update_links_inertial_parts(
        &mut self,
        updates: &[LinkInertialUpdate],
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        if updates.is_empty() {
            return Err(MotionPlannerError::InvalidInput(
                "inertials must not be empty",
            ));
        }
        for (link, mass, com, inertia) in updates {
            if !self.known_links.contains(link.as_str()) {
                return Err(MotionPlannerError::InvalidInput("unknown link"));
            }
            if mass.is_none() && com.is_none() && inertia.is_none() {
                return Err(MotionPlannerError::InvalidInput(
                    "at least one of mass, com, or inertia is required",
                ));
            }
        }
        self.trajopt
            .update_links_inertial(updates)
            .map_err(MotionPlannerError::from)?;
        for (link, ..) in updates {
            if let Some(updated) = self.trajopt.ik().link_inertial(link).copied() {
                self.link_inertials.insert(link.clone(), updated);
            }
        }
        Ok(())
    }

    /// Return the registered inertial for a link.
    pub fn link_inertial(&self, link: &str) -> Option<&LinkInertial> {
        self.link_inertials.get(link)
    }

    /// The attachment manager of the planner's model.
    pub fn attachment_manager(&self) -> &AttachmentManager {
        &self.attachment_manager
    }

    /// Mutable attachment manager of the planner's model.
    pub fn attachment_manager_mut(&mut self) -> &mut AttachmentManager {
        &mut self.attachment_manager
    }

    /// Replace the tool-pose criteria on the shared optimizer.
    pub fn update_tool_criteria(
        &mut self,
        criteria: Vec<ToolPoseCriteria>,
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        Ok(self.trajopt.update_tool_criteria(criteria)?)
    }

    /// Replace tool-pose criteria for named frames on the shared optimizer.
    pub fn update_tool_pose_criteria(
        &mut self,
        updates: &[(String, ToolPoseCriteria)],
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        self.trajopt
            .update_tool_pose_criteria(updates)
            .map_err(MotionPlannerError::from)
    }

    /// Replace relative-transform criteria for named tool frames.
    pub fn update_tool_relative_transform_criteria(
        &mut self,
        updates: &[(String, ToolRelativeTransformCriteria)],
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        self.trajopt
            .update_tool_relative_transform_criteria(updates)
            .map_err(MotionPlannerError::from)
    }

    /// Replace tool velocity-limit criteria for named tool frames.
    pub fn update_tool_velocity_limit_criteria(
        &mut self,
        updates: &[(String, ToolVelocityLimitCriteria)],
    ) -> Result<(), MotionPlannerError> {
        self.ensure_active()?;
        self.trajopt
            .update_tool_velocity_limit_criteria(updates)
            .map_err(MotionPlannerError::from)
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

/// First reachable goal-set entry selected by the planner's owned IK.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalsetSelection {
    /// Whether any goal-set entry was reachable.
    pub success: bool,
    /// Index of the selected goal-set entry for the first tool link.
    pub goalset_index: usize,
    /// Joint configuration of the selected entry, in planner joint order.
    pub solution: Vec<f32>,
}

fn normalize_quaternion(values: &[f32]) -> Result<[f32; 4], MotionPlannerError> {
    if values.len() != 4 || values.iter().any(|value| !value.is_finite()) {
        return Err(MotionPlannerError::InvalidInput(
            "quaternions must be finite and nonzero",
        ));
    }
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(MotionPlannerError::InvalidInput(
            "quaternions must be finite and nonzero",
        ));
    }
    Ok([
        values[0] / norm,
        values[1] / norm,
        values[2] / norm,
        values[3] / norm,
    ])
}

fn slerp(a: &[f32; 4], b: &[f32; 4], t: f32) -> [f32; 4] {
    let mut target = *b;
    let mut dot = a
        .iter()
        .zip(target.iter())
        .map(|(left, right)| left * right)
        .sum::<f32>();
    if dot < 0.0 {
        for value in &mut target {
            *value = -*value;
        }
        dot = -dot;
    }
    let dot = dot.clamp(-1.0, 1.0);
    let (first_weight, second_weight) = if dot > 1.0 - 1.0e-7 {
        (1.0 - t, t)
    } else {
        let theta = dot.acos();
        let sin = theta.sin();
        (((1.0 - t) * theta).sin() / sin, (t * theta).sin() / sin)
    };
    let result = [
        first_weight * a[0] + second_weight * target[0],
        first_weight * a[1] + second_weight * target[1],
        first_weight * a[2] + second_weight * target[2],
        first_weight * a[3] + second_weight * target[3],
    ];
    let norm = result.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        [
            result[0] / norm,
            result[1] / norm,
            result[2] / norm,
            result[3] / norm,
        ]
    } else {
        *a
    }
}

fn round_div_half_even(numerator: usize, denominator: usize) -> usize {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let twice = remainder * 2;
    if twice < denominator {
        quotient
    } else if twice > denominator {
        quotient + 1
    } else if quotient.is_multiple_of(2) {
        quotient
    } else {
        quotient + 1
    }
}
