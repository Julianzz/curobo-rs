// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic configuration-space graph planning.
//!
//! This crate owns the bounded bidirectional RRT and PRM search used to seed a
//! motion planner. It never approximates collision checking: callers supply an
//! [`EdgeValidator`] whose edge query must come from the same exact swept
//! collision oracle the planner uses for trajectories. States are `f32`
//! vectors in radians or metres, in the model's joint order.

use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// Samples drawn per growth iteration in the exported Franka profile.
pub const DEFAULT_SAMPLES_PER_ITERATION: usize = 24;
/// Growth iterations in the exported Franka profile.
pub const DEFAULT_MAX_ITERATIONS: usize = 32;
/// Nodes kept in each RRT tree.
pub const DEFAULT_MAX_NODES_PER_TREE: usize = 1024;
/// Concurrent query lanes in the exported Franka profile.
pub const DEFAULT_MAX_BATCHED_LANES: usize = 128;
/// Configuration-space resolution, radians.
pub const DEFAULT_CSPACE_RESOLUTION: f32 = 0.02;
/// Fixed steering steps used by the exported profile.
pub const DEFAULT_FIXED_STEER_STEPS: usize = 64;
/// Longest single extension, metres in the weighted configuration metric.
pub const DEFAULT_MAX_EXTENSION_DISTANCE: f32 =
    (DEFAULT_FIXED_STEER_STEPS as f32 - 2.0) * DEFAULT_CSPACE_RESOLUTION;
/// Duplicate-state threshold in the weighted configuration metric.
pub const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.005;
/// Default Halton stream seed.
pub const DEFAULT_SAMPLER_SEED: u64 = 0;
/// Longest shortcut path.
pub const DEFAULT_SHORTCUT_PATH_CAPACITY: usize = 16;
/// Longest returned RRT path.
pub const DEFAULT_MAX_PATH_NODES: usize = 68;
/// Default PRM milestone count.
pub const DEFAULT_PRM_SAMPLES: usize = 256;
/// Default PRM connection radius.
pub const DEFAULT_PRM_CONNECTION_RADIUS: f32 = 0.8;
/// Default PRM degree bound.
pub const DEFAULT_PRM_MAX_NEIGHBORS: usize = 12;

const HALTON_PRIMES: [u32; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
const STEER_SCALES: [f32; 4] = [1.0, 0.5, 0.25, 0.125];
const GOLDEN_RATIO: u64 = 0x9E37_79B9_7F4A_7C15;

/// Invalid request or planner configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A configuration field is outside its supported range.
    InvalidConfig(String),
    /// A state has the wrong joint count.
    InvalidDimension {
        /// User-facing name of the state.
        what: &'static str,
        /// Required number of joints.
        expected: usize,
        /// Number of joints supplied.
        found: usize,
    },
    /// A state or path failed exact validation.
    InvalidPath(&'static str),
    /// A non-finite value reached a planner entry point.
    NonFinite(&'static str),
    /// More lanes were requested than the configured capacity.
    LaneLimit {
        /// Requested lane count.
        requested: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A per-sample environment index is outside the configured lane count.
    EnvIndexOutOfRange {
        /// Requested environment index.
        requested: usize,
        /// Configured lane count.
        limit: usize,
    },
    /// A returned path exceeded the configured node capacity.
    PathTooLong {
        /// Number of waypoints found.
        found: usize,
        /// Configured maximum.
        limit: usize,
    },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(formatter, "invalid graph config: {message}"),
            Self::InvalidDimension {
                what,
                expected,
                found,
            } => write!(formatter, "{what} has {found} joints, expected {expected}"),
            Self::InvalidPath(what) => write!(formatter, "invalid graph path: {what}"),
            Self::NonFinite(what) => write!(formatter, "{what} is not finite"),
            Self::LaneLimit { requested, limit } => write!(
                formatter,
                "requested {requested} lanes, configured maximum is {limit}"
            ),
            Self::PathTooLong { found, limit } => write!(
                formatter,
                "path has {found} waypoints, configured maximum is {limit}"
            ),
            Self::EnvIndexOutOfRange { requested, limit } => write!(
                formatter,
                "environment index {requested} exceeds configured lane count {limit}"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

/// Why one planning lane stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerStatus {
    /// An exact, capacity-bounded path was returned.
    Success,
    /// The iteration and node budgets were exhausted without a connection.
    NoPath,
    /// The start state failed exact validation.
    InvalidStart,
    /// The goal state failed exact validation.
    InvalidGoal,
    /// The query mask disabled this lane.
    Skipped,
}

/// Exact state and edge validation contract consumed by a motion planner.
///
/// `edge_valid` must validate the entire swept configuration-space segment,
/// including every intermediate robot pose and obstacle. Sampling a few points
/// along the segment inside an implementation would be an approximation and is
/// deliberately not provided by this crate.
pub trait EdgeValidator {
    /// Return whether one configuration is collision-free and in bounds.
    fn state_valid(&self, state: &[f32]) -> bool;

    /// Return whether `state` is feasible in the environment selected by `env`.
    ///
    /// [`BidirectionalRrt::check_samples_feasibility`] calls this when the
    /// caller supplies a per-sample environment index, mirroring the Python
    /// `env_query_idx` argument that selects one batched environment per
    /// sample. The default implementation ignores `env` and forwards to
    /// [`EdgeValidator::state_valid`] (`let _ = env;`), so implementors that
    /// hold a single environment compile unchanged. Override it to select a
    /// different scene or constraint set per environment.
    fn state_valid_with_env(&self, state: &[f32], env: usize) -> bool {
        let _ = env;
        self.state_valid(state)
    }

    /// Return whether the whole segment from `from` to `to` is feasible.
    fn edge_valid(&self, from: &[f32], to: &[f32]) -> bool;
}

/// Shared configuration for bidirectional RRT and PRM searches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphPlannerConfig {
    /// Number of active joints.
    pub num_dof: usize,
    /// Inclusive lower joint bounds.
    pub lower: Vec<f32>,
    /// Inclusive upper joint bounds.
    pub upper: Vec<f32>,
    /// Positive weights of the weighted configuration-space metric.
    pub distance_weight: Vec<f32>,
    /// Global Halton proposals per growth iteration.
    pub samples_per_iteration: usize,
    /// Growth iterations before reporting no path.
    pub max_iterations: usize,
    /// Maximum nodes in each RRT tree.
    pub max_nodes_per_tree: usize,
    /// Maximum simultaneous feasibility queries.
    ///
    /// This is a query-concurrency bound, not an environment bound: lanes do
    /// not map to simulation environments. `MotionPlanner` pins it to 1 (one
    /// environment, one query at a time); batched planning runs each problem
    /// through its own planner. A multi-environment graph search would need a
    /// separate environment bound so the two limits cannot be confused.
    pub max_batched_lanes: usize,
    /// Configuration-space resolution used to derive the extension distance.
    pub cspace_resolution: f32,
    /// Number of fixed steering steps in the exported profile.
    pub fixed_steer_steps: usize,
    /// Longest single extension in the weighted metric.
    pub max_extension_distance: f32,
    /// Duplicate-state threshold.
    pub similarity_threshold: f32,
    /// Base seed of the deterministic Halton stream.
    pub sampler_seed: u64,
    /// Whether returned paths are shortcut before validation.
    pub shortcut_path: bool,
    /// Longest state sequence the shortcut search may emit.
    pub shortcut_path_capacity: usize,
    /// Longest returned path.
    pub max_path_nodes: usize,
    /// PRM milestone count used by [`PrmPlanner::construct`].
    pub prm_samples: usize,
    /// PRM connection radius in the weighted metric.
    pub prm_connection_radius: f32,
    /// Maximum PRM neighbors per milestone.
    pub prm_max_neighbors: usize,
}

impl Default for GraphPlannerConfig {
    fn default() -> Self {
        Self {
            num_dof: 7,
            lower: vec![0.0; 7],
            upper: vec![1.0; 7],
            distance_weight: vec![1.0; 7],
            samples_per_iteration: DEFAULT_SAMPLES_PER_ITERATION,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_nodes_per_tree: DEFAULT_MAX_NODES_PER_TREE,
            max_batched_lanes: DEFAULT_MAX_BATCHED_LANES,
            cspace_resolution: DEFAULT_CSPACE_RESOLUTION,
            fixed_steer_steps: DEFAULT_FIXED_STEER_STEPS,
            max_extension_distance: DEFAULT_MAX_EXTENSION_DISTANCE,
            similarity_threshold: DEFAULT_SIMILARITY_THRESHOLD,
            sampler_seed: DEFAULT_SAMPLER_SEED,
            shortcut_path: true,
            shortcut_path_capacity: DEFAULT_SHORTCUT_PATH_CAPACITY,
            max_path_nodes: DEFAULT_MAX_PATH_NODES,
            prm_samples: DEFAULT_PRM_SAMPLES,
            prm_connection_radius: DEFAULT_PRM_CONNECTION_RADIUS,
            prm_max_neighbors: DEFAULT_PRM_MAX_NEIGHBORS,
        }
    }
}

impl GraphPlannerConfig {
    /// Validate dimensions, limits, and finite metric fields.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidConfig`], [`GraphError::InvalidDimension`],
    /// or [`GraphError::NonFinite`] for an unusable configuration.
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.num_dof == 0 {
            return Err(GraphError::InvalidConfig(
                "num_dof must be positive".to_owned(),
            ));
        }
        for (what, values) in [
            ("lower", self.lower.as_slice()),
            ("upper", self.upper.as_slice()),
            ("distance_weight", self.distance_weight.as_slice()),
        ] {
            if values.len() != self.num_dof {
                return Err(GraphError::InvalidDimension {
                    what: match what {
                        "lower" => "lower bounds",
                        "upper" => "upper bounds",
                        _ => "distance weights",
                    },
                    expected: self.num_dof,
                    found: values.len(),
                });
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(GraphError::NonFinite(what));
            }
        }
        for (index, (low, high)) in self.lower.iter().zip(&self.upper).enumerate() {
            if low > high {
                return Err(GraphError::InvalidConfig(format!(
                    "joint {index} has lower bound above upper bound"
                )));
            }
        }
        if self
            .distance_weight
            .iter()
            .any(|weight| !weight.is_finite() || *weight <= 0.0)
        {
            return Err(GraphError::InvalidConfig(
                "distance weights must be positive and finite".to_owned(),
            ));
        }
        for (what, value) in [
            ("cspace_resolution", self.cspace_resolution),
            ("max_extension_distance", self.max_extension_distance),
            ("similarity_threshold", self.similarity_threshold),
            ("prm_connection_radius", self.prm_connection_radius),
        ] {
            if !value.is_finite() {
                return Err(GraphError::NonFinite(what));
            }
            if value < 0.0 {
                return Err(GraphError::InvalidConfig(format!(
                    "{what} must be non-negative"
                )));
            }
        }
        if self.cspace_resolution == 0.0
            || self.max_extension_distance == 0.0
            || self.prm_connection_radius == 0.0
        {
            return Err(GraphError::InvalidConfig(
                "resolution, extension distance, and PRM radius must be positive".to_owned(),
            ));
        }
        for (what, value) in [
            ("samples_per_iteration", self.samples_per_iteration),
            ("max_iterations", self.max_iterations),
            ("max_batched_lanes", self.max_batched_lanes),
            ("fixed_steer_steps", self.fixed_steer_steps),
            ("shortcut_path_capacity", self.shortcut_path_capacity),
            ("max_path_nodes", self.max_path_nodes),
            ("prm_samples", self.prm_samples),
            ("prm_max_neighbors", self.prm_max_neighbors),
        ] {
            if value == 0 {
                return Err(GraphError::InvalidConfig(format!(
                    "{what} must be positive"
                )));
            }
        }
        if self.max_nodes_per_tree < 2 {
            return Err(GraphError::InvalidConfig(
                "max_nodes_per_tree must hold both roots".to_owned(),
            ));
        }
        if self.shortcut_path_capacity < 2 || self.max_path_nodes < 2 {
            return Err(GraphError::InvalidConfig(
                "path capacities must hold a start and a goal".to_owned(),
            ));
        }
        Ok(())
    }
}

/// One feasible path returned by a graph search.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPath {
    /// Exact, validated configuration-space waypoints from start to goal.
    pub waypoints: Vec<Vec<f32>>,
    /// Number of growth iterations used before the path was found.
    pub iterations: usize,
}

impl GraphPath {
    /// Number of edges in the path.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.waypoints.len().saturating_sub(1)
    }
}

/// Outcome of one query lane.
#[derive(Clone, Debug, PartialEq)]
pub struct PathResult {
    /// Why the lane stopped.
    pub status: PlannerStatus,
    /// A feasible path when `status` is [`PlannerStatus::Success`].
    pub path: Option<GraphPath>,
}

impl PathResult {
    /// Return whether the lane produced a feasible path.
    #[must_use]
    pub fn success(&self) -> bool {
        self.status == PlannerStatus::Success && self.path.is_some()
    }
}

/// Lane-shaped result of [`BidirectionalRrt::find_path_batched`].
#[derive(Clone, Debug, PartialEq)]
pub struct BatchedGraphResult {
    /// One result per requested lane, in request order.
    pub results: Vec<PathResult>,
}

impl BatchedGraphResult {
    /// Number of successful lanes.
    #[must_use]
    pub fn success_count(&self) -> usize {
        self.results
            .iter()
            .filter(|result| result.success())
            .count()
    }
}

/// Deterministic, seeded Halton schedule over the configured joint bounds.
#[derive(Clone, Debug)]
pub struct HaltonSchedule {
    lower: Vec<f32>,
    upper: Vec<f32>,
    seed: u64,
    offset: u64,
}

impl HaltonSchedule {
    /// Build a schedule for `config` using `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when `config` is invalid.
    pub fn new(config: &GraphPlannerConfig, seed: u64) -> Result<Self, GraphError> {
        config.validate()?;
        Ok(Self {
            lower: config.lower.clone(),
            upper: config.upper.clone(),
            seed,
            offset: 0,
        })
    }

    /// Seed driving the digit permutation and index rotation.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Rewind the stream without changing the seed.
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Map global sample `index` into the bounded configuration space.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidDimension`] when `out` has the wrong length.
    pub fn sample(&self, index: u64, out: &mut [f32]) -> Result<(), GraphError> {
        if out.len() != self.lower.len() {
            return Err(GraphError::InvalidDimension {
                what: "Halton output",
                expected: self.lower.len(),
                found: out.len(),
            });
        }
        let rotated = index
            .wrapping_add(1)
            .wrapping_add(self.seed.wrapping_rem(65_521));
        for (dimension, value) in out.iter_mut().enumerate() {
            let prime = HALTON_PRIMES[dimension.min(HALTON_PRIMES.len() - 1)];
            let base = u64::from(prime);
            let shift =
                mix64(self.seed ^ (dimension as u64).wrapping_mul(GOLDEN_RATIO)).wrapping_rem(base);
            let unit = radical_inverse(rotated, base, shift);
            *value = self.lower[dimension] + unit * (self.upper[dimension] - self.lower[dimension]);
        }
        Ok(())
    }

    /// Draw the next sample and advance the stream.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidDimension`] when `out` has the wrong length.
    pub fn next(&mut self, out: &mut [f32]) -> Result<(), GraphError> {
        self.sample(self.offset, out)?;
        self.offset = self.offset.wrapping_add(1);
        Ok(())
    }
}

fn mix64(value: u64) -> u64 {
    let mut state = value;
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

fn radical_inverse(mut index: u64, base: u64, digit_shift: u64) -> f32 {
    let mut denominator = base as f32;
    let mut value = 0.0f32;
    while index > 0 {
        let digit = (index % base + digit_shift) % base;
        value += digit as f32 / denominator;
        index /= base;
        denominator *= base as f32;
    }
    value
}

fn weighted_distance_squared(a: &[f32], b: &[f32], weights: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .zip(weights)
        .map(|((left, right), weight)| {
            let delta = weight * (right - left);
            delta * delta
        })
        .sum()
}

fn weighted_distance(a: &[f32], b: &[f32], weights: &[f32]) -> f32 {
    weighted_distance_squared(a, b, weights).sqrt()
}

fn check_dimension(state: &[f32], expected: usize, what: &'static str) -> Result<(), GraphError> {
    if state.len() != expected {
        return Err(GraphError::InvalidDimension {
            what,
            expected,
            found: state.len(),
        });
    }
    if state.iter().any(|value| !value.is_finite()) {
        return Err(GraphError::NonFinite(what));
    }
    Ok(())
}

/// Validate every state and every exact edge of a path.
///
/// # Errors
///
/// Returns [`GraphError::InvalidPath`] for an empty, malformed, or infeasible
/// path.
pub fn validate_path(validator: &dyn EdgeValidator, path: &[Vec<f32>]) -> Result<(), GraphError> {
    if path.len() < 2 {
        return Err(GraphError::InvalidPath("a path needs a start and a goal"));
    }
    for state in path {
        if !validator.state_valid(state) {
            return Err(GraphError::InvalidPath("state"));
        }
    }
    for pair in path.windows(2) {
        if !validator.edge_valid(&pair[0], &pair[1]) {
            return Err(GraphError::InvalidPath("edge"));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Node {
    state: Vec<f32>,
    parent: Option<usize>,
}

#[derive(Clone, Debug)]
struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn new(root: &[f32]) -> Self {
        Self {
            nodes: vec![Node {
                state: root.to_vec(),
                parent: None,
            }],
        }
    }

    fn root_to_node(&self, index: usize) -> Vec<Vec<f32>> {
        let mut states = Vec::new();
        let mut cursor = Some(index);
        while let Some(node_index) = cursor {
            states.push(self.nodes[node_index].state.clone());
            cursor = self.nodes[node_index].parent;
        }
        states.reverse();
        states
    }
}

/// Snapshot of the two explored trees from the most recent planned lane.
#[derive(Debug, Default)]
struct LastTrees(Mutex<Option<[Tree; 2]>>);

impl LastTrees {
    fn set(&self, trees: [Tree; 2]) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(trees);
    }

    fn clear(&self) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = None;
    }

    fn read(&self) -> Option<[Tree; 2]> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Clone for LastTrees {
    fn clone(&self) -> Self {
        Self(Mutex::new(self.read()))
    }
}

fn nearest_index(tree: &Tree, target: &[f32], config: &GraphPlannerConfig) -> usize {
    let mut best = (0usize, f32::INFINITY);
    for (index, node) in tree.nodes.iter().enumerate() {
        let distance = weighted_distance_squared(&node.state, target, &config.distance_weight);
        if distance < best.1 {
            best = (index, distance);
        }
    }
    best.0
}

fn steer_candidate(from: &[f32], to: &[f32], config: &GraphPlannerConfig, scale: f32) -> Vec<f32> {
    let distance = weighted_distance(from, to, &config.distance_weight);
    if distance <= config.similarity_threshold {
        return to.to_vec();
    }
    let step = (config.max_extension_distance * scale).min(distance);
    let ratio = step / distance;
    from.iter()
        .zip(to)
        .map(|(left, right)| left + (right - left) * ratio)
        .collect()
}

fn extend_tree(
    tree: &mut Tree,
    target: &[f32],
    config: &GraphPlannerConfig,
    validator: &dyn EdgeValidator,
) -> Option<usize> {
    let nearest = nearest_index(tree, target, config);
    let distance = weighted_distance(&tree.nodes[nearest].state, target, &config.distance_weight);
    if distance <= config.similarity_threshold || tree.nodes.len() >= config.max_nodes_per_tree {
        return None;
    }
    for scale in STEER_SCALES {
        let candidate = steer_candidate(&tree.nodes[nearest].state, target, config, scale);
        if candidate
            .iter()
            .zip(&tree.nodes[nearest].state)
            .all(|(left, right)| left == right)
        {
            continue;
        }
        if validator.state_valid(&candidate)
            && validator.edge_valid(&tree.nodes[nearest].state, &candidate)
        {
            let index = tree.nodes.len();
            tree.nodes.push(Node {
                state: candidate,
                parent: Some(nearest),
            });
            return Some(index);
        }
    }
    None
}

fn combine_trees(
    trees: &[Tree; 2],
    active_tree: usize,
    active_node: usize,
    passive_node: usize,
) -> Vec<Vec<f32>> {
    // Tree 0 is rooted at the query start and tree 1 at the query goal, so a
    // path must follow tree 0 first and tree 1 last regardless of which tree
    // made the connection. `root_to_node` runs away from its root, so the tree
    // 1 chain has to be reversed before it is appended. The old active/passive
    // ordering returned a goal-to-start path when tree 1 made the connection.
    let start_node = if active_tree == 0 {
        active_node
    } else {
        passive_node
    };
    let goal_node = if active_tree == 1 {
        active_node
    } else {
        passive_node
    };
    let mut path = trees[0].root_to_node(start_node);
    let mut to_goal = trees[1].root_to_node(goal_node);
    to_goal.reverse();
    path.extend(to_goal);
    path
}

fn shortcut_path(
    path: &[Vec<f32>],
    config: &GraphPlannerConfig,
    validator: &dyn EdgeValidator,
) -> Result<Vec<Vec<f32>>, GraphError> {
    if !config.shortcut_path || path.len() <= 2 {
        return Ok(path.to_vec());
    }
    let last = path.len() - 1;
    let mut result = vec![path[0].clone()];
    let mut cursor = 0usize;
    while cursor < last {
        let mut next = cursor + 1;
        let limit = (cursor + config.shortcut_path_capacity).min(last);
        for candidate in (cursor + 2..=limit).rev() {
            if validator.edge_valid(&path[cursor], &path[candidate]) {
                next = candidate;
                break;
            }
        }
        result.push(path[next].clone());
        cursor = next;
    }
    if result.len() > config.max_path_nodes {
        return Err(GraphError::PathTooLong {
            found: result.len(),
            limit: config.max_path_nodes,
        });
    }
    validate_path(validator, &result)?;
    Ok(result)
}

fn check_batch_request(
    lane_count: usize,
    goal_count: usize,
    query_mask: Option<&[bool]>,
    limit: usize,
) -> Result<(), GraphError> {
    if lane_count != goal_count {
        return Err(GraphError::InvalidConfig(
            "start and goal lane counts differ".to_owned(),
        ));
    }
    if let Some(mask) = query_mask
        && mask.len() != lane_count
    {
        return Err(GraphError::InvalidConfig(
            "query mask lane count differs".to_owned(),
        ));
    }
    if lane_count > limit {
        return Err(GraphError::LaneLimit {
            requested: lane_count,
            limit,
        });
    }
    Ok(())
}

/// Bounded bidirectional RRT with a deterministic Halton proposal stream.
#[derive(Clone, Debug)]
pub struct BidirectionalRrt {
    config: GraphPlannerConfig,
    seed: u64,
    last_trees: LastTrees,
}

impl BidirectionalRrt {
    /// Build a planner with the configuration's sampler seed.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when `config` is invalid.
    pub fn new(config: GraphPlannerConfig) -> Result<Self, GraphError> {
        let seed = config.sampler_seed;
        Self::with_seed(config, seed)
    }

    /// Build a planner with an explicit sampler seed.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when `config` is invalid.
    pub fn with_seed(config: GraphPlannerConfig, seed: u64) -> Result<Self, GraphError> {
        config.validate()?;
        Ok(Self {
            config,
            seed,
            last_trees: LastTrees::default(),
        })
    }

    /// Configuration this planner uses.
    #[must_use]
    pub fn config(&self) -> &GraphPlannerConfig {
        &self.config
    }

    /// Current base seed.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Replace the base seed; subsequent calls start from the new stream.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.last_trees.clear();
    }

    /// Restore the configuration's original sampler seed.
    pub fn reset_seed(&mut self) {
        self.seed = self.config.sampler_seed;
        self.last_trees.clear();
    }

    /// States explored by the most recent planned lane.
    ///
    /// Start-tree states appear in insertion order, followed by goal-tree
    /// states. The result is empty before a query with valid endpoints.
    #[must_use]
    pub fn milestones(&self) -> Vec<Vec<f32>> {
        self.last_trees
            .read()
            .into_iter()
            .flat_map(|trees| {
                trees
                    .into_iter()
                    .flat_map(|tree| tree.nodes.into_iter().map(|node| node.state))
            })
            .collect()
    }

    /// Number of parent edges in the trees from the most recent planned lane.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.last_trees
            .read()
            .into_iter()
            .flat_map(|trees| trees.into_iter().flat_map(|tree| tree.nodes))
            .filter(|node| node.parent.is_some())
            .count()
    }

    /// Plan one start-goal pair.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a malformed or over-capacity request.
    pub fn find_path(
        &self,
        start: &[f32],
        goal: &[f32],
        validator: &dyn EdgeValidator,
    ) -> Result<PathResult, GraphError> {
        let batched =
            self.find_path_batched(&[start.to_vec()], &[goal.to_vec()], validator, None)?;
        Ok(batched
            .results
            .into_iter()
            .next()
            .expect("one start was requested"))
    }

    /// Plan paired queries; every lane has an independent seeded stream.
    ///
    /// `query_mask` may disable individual lanes. Results always keep the
    /// request order and never depend on elapsed time or shared mutable state.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a shape mismatch, malformed state, or request
    /// above [`GraphPlannerConfig::max_batched_lanes`].
    pub fn find_path_batched(
        &self,
        starts: &[Vec<f32>],
        goals: &[Vec<f32>],
        validator: &dyn EdgeValidator,
        query_mask: Option<&[bool]>,
    ) -> Result<BatchedGraphResult, GraphError> {
        check_batch_request(
            starts.len(),
            goals.len(),
            query_mask,
            self.config.max_batched_lanes,
        )?;
        let mut results = Vec::with_capacity(starts.len());
        for (lane, (start, goal)) in starts.iter().zip(goals).enumerate() {
            if query_mask.is_some_and(|mask| !mask[lane]) {
                results.push(PathResult {
                    status: PlannerStatus::Skipped,
                    path: None,
                });
                continue;
            }
            results.push(self.plan_lane(lane, start, goal, validator)?);
        }
        Ok(BatchedGraphResult { results })
    }

    /// Evaluate exact per-sample state feasibility, in request order.
    ///
    /// This is the Rust surface for the Python `BiRRTPlanner.check_samples_feasibility`
    /// contract: each `(batch, dof)` row is tested with
    /// [`EdgeValidator::state_valid`] alone, with no interpolation and no
    /// segment sampling. Feasibility is exact rather than approximate because
    /// a cheaper approximation could report a sample as feasible that the
    /// planner later rejects when it validates the state or the edge into it.
    ///
    /// The Python argument `clone_output` has no analogue here: the returned
    /// mask is owned, so there is no internal buffer to borrow or clone.
    ///
    /// `env_query_idx`, when present, must hold one environment index per
    /// sample, matching the Python `(batch_size,)` shape rule. Indices are
    /// resolved through [`EdgeValidator::state_valid_with_env`]. Without it,
    /// samples are tested with [`EdgeValidator::state_valid`].
    ///
    /// # Single-goal contract
    ///
    /// `goal_query_idx` is deliberately absent, and upstream `e170ad6` is not
    /// a counter-argument: that commit only added a delegation layer. In
    /// Python the index selects from the planner's goal table and its
    /// rollout metric; this port owns neither, because one request names its
    /// single goal explicitly (for example through a `MotionPlanner::plan_pose`
    /// argument) and [`EdgeValidator`] has no goal-aware cost to evaluate.
    /// An index here would therefore select nothing and would falsely imply
    /// that state feasibility depends on a goal. It depends on the state, the
    /// collision world, and the joint limits only, which is why the mask is
    /// goal-independent. A `goal_query_idx` belongs here only once a goal
    /// table and rollout metric exist to be indexed.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidDimension`] when a sample does not have
    /// [`GraphPlannerConfig::num_dof`] values or when `env_query_idx` does not
    /// have one entry per sample, and [`GraphError::EnvIndexOutOfRange`] when
    /// an environment index is not below
    /// [`GraphPlannerConfig::max_batched_lanes`]. An empty `samples` slice is
    /// valid and returns an empty mask without consulting the validator.
    pub fn check_samples_feasibility(
        &self,
        samples: &[Vec<f32>],
        validator: &dyn EdgeValidator,
        env_query_idx: Option<&[usize]>,
    ) -> Result<Vec<bool>, GraphError> {
        let env = env_query_idx;
        if let Some(indices) = env {
            if indices.len() != samples.len() {
                return Err(GraphError::InvalidDimension {
                    what: "env_query_idx",
                    expected: samples.len(),
                    found: indices.len(),
                });
            }
            for &index in indices {
                if index >= self.config.max_batched_lanes {
                    return Err(GraphError::EnvIndexOutOfRange {
                        requested: index,
                        limit: self.config.max_batched_lanes,
                    });
                }
            }
        }
        // Validate every row before asking the validator anything, so a
        // malformed request has no partial evaluation side effects.
        for sample in samples {
            if sample.len() != self.config.num_dof {
                return Err(GraphError::InvalidDimension {
                    what: "sample",
                    expected: self.config.num_dof,
                    found: sample.len(),
                });
            }
        }
        let mut mask = Vec::with_capacity(samples.len());
        for (lane, sample) in samples.iter().enumerate() {
            let feasible = match env {
                Some(indices) => validator.state_valid_with_env(sample, indices[lane]),
                None => validator.state_valid(sample),
            };
            mask.push(feasible);
        }
        Ok(mask)
    }

    fn plan_lane(
        &self,
        lane: usize,
        start: &[f32],
        goal: &[f32],
        validator: &dyn EdgeValidator,
    ) -> Result<PathResult, GraphError> {
        let dof = self.config.num_dof;
        check_dimension(start, dof, "start")?;
        check_dimension(goal, dof, "goal")?;
        if !validator.state_valid(start) {
            return Ok(PathResult {
                status: PlannerStatus::InvalidStart,
                path: None,
            });
        }
        if !validator.state_valid(goal) {
            return Ok(PathResult {
                status: PlannerStatus::InvalidGoal,
                path: None,
            });
        }
        let lane_seed = mix64(self.seed ^ (lane as u64).wrapping_mul(GOLDEN_RATIO));
        let schedule = HaltonSchedule::new(&self.config, lane_seed)?;
        if validator.edge_valid(start, goal) {
            self.last_trees.set([Tree::new(start), Tree::new(goal)]);
            return self.finish(validator, vec![start.to_vec(), goal.to_vec()], 0);
        }
        let mut trees = [Tree::new(start), Tree::new(goal)];
        let mut sample = vec![0.0f32; dof];
        for iteration in 0..self.config.max_iterations {
            let active_tree = iteration % 2;
            for proposal in 0..self.config.samples_per_iteration {
                let index = (iteration * self.config.samples_per_iteration + proposal) as u64;
                schedule.sample(index, &mut sample)?;
                if let Some(active_node) =
                    extend_tree(&mut trees[active_tree], &sample, &self.config, validator)
                {
                    let active_state = trees[active_tree].nodes[active_node].state.clone();
                    let passive_tree = 1 - active_tree;
                    let passive_node =
                        nearest_index(&trees[passive_tree], &active_state, &self.config);
                    if validator.edge_valid(
                        &active_state,
                        &trees[passive_tree].nodes[passive_node].state,
                    ) {
                        self.last_trees.set(trees.clone());
                        let path = combine_trees(&trees, active_tree, active_node, passive_node);
                        return self.finish(validator, path, iteration);
                    }
                    if let Some(passive_node) = extend_tree(
                        &mut trees[passive_tree],
                        &active_state,
                        &self.config,
                        validator,
                    ) && validator.edge_valid(
                        &active_state,
                        &trees[passive_tree].nodes[passive_node].state,
                    ) {
                        self.last_trees.set(trees.clone());
                        let path = combine_trees(&trees, active_tree, active_node, passive_node);
                        return self.finish(validator, path, iteration);
                    }
                }
                if trees
                    .iter()
                    .all(|tree| tree.nodes.len() >= self.config.max_nodes_per_tree)
                {
                    break;
                }
            }
            if trees
                .iter()
                .all(|tree| tree.nodes.len() >= self.config.max_nodes_per_tree)
            {
                break;
            }
        }
        self.last_trees.set(trees);
        Ok(PathResult {
            status: PlannerStatus::NoPath,
            path: None,
        })
    }

    fn finish(
        &self,
        validator: &dyn EdgeValidator,
        raw_path: Vec<Vec<f32>>,
        iterations: usize,
    ) -> Result<PathResult, GraphError> {
        let waypoints = shortcut_path(&raw_path, &self.config, validator)?;
        Ok(PathResult {
            status: PlannerStatus::Success,
            path: Some(GraphPath {
                waypoints,
                iterations,
            }),
        })
    }
}

/// Probabilistic roadmap with exact, bounded milestone construction.
#[derive(Clone, Debug)]
pub struct PrmPlanner {
    config: GraphPlannerConfig,
    seed: u64,
    milestones: Vec<Vec<f32>>,
    adjacency: Vec<Vec<(usize, f32)>>,
}

impl PrmPlanner {
    /// Build an empty roadmap.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when `config` is invalid.
    pub fn new(config: GraphPlannerConfig) -> Result<Self, GraphError> {
        let seed = config.sampler_seed;
        Self::with_seed(config, seed)
    }

    /// Build an empty roadmap with an explicit sampler seed.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when `config` is invalid.
    pub fn with_seed(config: GraphPlannerConfig, seed: u64) -> Result<Self, GraphError> {
        config.validate()?;
        Ok(Self {
            config,
            seed,
            milestones: Vec::new(),
            adjacency: Vec::new(),
        })
    }

    /// Number of feasible milestones currently in the roadmap.
    #[must_use]
    pub fn milestone_count(&self) -> usize {
        self.milestones.len()
    }

    /// Discard all milestones while retaining the configuration and seed.
    pub fn reset(&mut self) {
        self.milestones.clear();
        self.adjacency.clear();
    }

    /// Fill the roadmap from the deterministic Halton stream.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a bad sample count or malformed state.
    pub fn construct(
        &mut self,
        sample_count: usize,
        validator: &dyn EdgeValidator,
    ) -> Result<usize, GraphError> {
        if sample_count == 0 {
            return Err(GraphError::InvalidConfig(
                "PRM sample count must be positive".to_owned(),
            ));
        }
        let mut schedule = HaltonSchedule::new(&self.config, self.seed)?;
        let mut sample = vec![0.0f32; self.config.num_dof];
        for _ in 0..sample_count {
            schedule.next(&mut sample)?;
            if validator.state_valid(&sample) {
                self.add_milestone(&sample, validator)?;
            }
        }
        Ok(self.milestones.len())
    }

    /// Add one exact-validated milestone and its visible neighbors.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a malformed or infeasible milestone.
    pub fn add_milestone(
        &mut self,
        state: &[f32],
        validator: &dyn EdgeValidator,
    ) -> Result<usize, GraphError> {
        check_dimension(state, self.config.num_dof, "milestone")?;
        if !validator.state_valid(state) {
            return Err(GraphError::InvalidPath("milestone"));
        }
        if self.milestones.iter().any(|existing| {
            weighted_distance(existing, state, &self.config.distance_weight)
                <= self.config.similarity_threshold
        }) {
            return Err(GraphError::InvalidPath("duplicate milestone"));
        }
        let index = self.milestones.len();
        let mut neighbors = Vec::new();
        for (other, milestone) in self.milestones.iter().enumerate() {
            let distance = weighted_distance(milestone, state, &self.config.distance_weight);
            if distance <= self.config.prm_connection_radius
                && validator.edge_valid(milestone, state)
            {
                neighbors.push((other, distance));
            }
        }
        neighbors.sort_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        neighbors.truncate(self.config.prm_max_neighbors);
        self.adjacency.push(neighbors.clone());
        for (other, distance) in neighbors {
            self.adjacency[other].push((index, distance));
            self.adjacency[other].sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            self.adjacency[other].truncate(self.config.prm_max_neighbors);
        }
        self.milestones.push(state.to_vec());
        Ok(index)
    }

    /// Search the roadmap with Dijkstra and exact endpoint connections.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a malformed query or an invalid returned path.
    pub fn find_path(
        &self,
        start: &[f32],
        goal: &[f32],
        validator: &dyn EdgeValidator,
    ) -> Result<PathResult, GraphError> {
        let dof = self.config.num_dof;
        check_dimension(start, dof, "start")?;
        check_dimension(goal, dof, "goal")?;
        if !validator.state_valid(start) {
            return Ok(PathResult {
                status: PlannerStatus::InvalidStart,
                path: None,
            });
        }
        if !validator.state_valid(goal) {
            return Ok(PathResult {
                status: PlannerStatus::InvalidGoal,
                path: None,
            });
        }
        if validator.edge_valid(start, goal) {
            return Ok(PathResult {
                status: PlannerStatus::Success,
                path: Some(GraphPath {
                    waypoints: vec![start.to_vec(), goal.to_vec()],
                    iterations: 0,
                }),
            });
        }
        let count = self.milestones.len();
        let start_index = count;
        let goal_index = count + 1;
        let mut adjacency = self.adjacency.clone();
        adjacency.push(Vec::new());
        adjacency.push(Vec::new());
        for (index, milestone) in self.milestones.iter().enumerate() {
            let start_distance = weighted_distance(start, milestone, &self.config.distance_weight);
            if validator.edge_valid(start, milestone) {
                adjacency[start_index].push((index, start_distance));
                adjacency[index].push((start_index, start_distance));
            }
            let goal_distance = weighted_distance(goal, milestone, &self.config.distance_weight);
            if validator.edge_valid(milestone, goal) {
                adjacency[goal_index].push((index, goal_distance));
                adjacency[index].push((goal_index, goal_distance));
            }
        }
        let node_count = count + 2;
        let mut distance = vec![f32::INFINITY; node_count];
        let mut parent = vec![None; node_count];
        let mut visited = vec![false; node_count];
        distance[start_index] = 0.0;
        for _ in 0..node_count {
            let mut current = None;
            for (index, value) in distance.iter().enumerate() {
                if !visited[index] && (current.is_none() || *value < distance[current.unwrap()]) {
                    current = Some(index);
                }
            }
            let Some(current) = current else { break };
            if distance[current].is_infinite() {
                break;
            }
            if current == goal_index {
                break;
            }
            visited[current] = true;
            for &(neighbor, cost) in &adjacency[current] {
                if !visited[neighbor] {
                    let candidate = distance[current] + cost;
                    if candidate < distance[neighbor] {
                        distance[neighbor] = candidate;
                        parent[neighbor] = Some(current);
                    }
                }
            }
        }
        if parent[goal_index].is_none() {
            return Ok(PathResult {
                status: PlannerStatus::NoPath,
                path: None,
            });
        }
        let mut reversed = Vec::new();
        let mut cursor = Some(goal_index);
        while let Some(index) = cursor {
            reversed.push(self.state_at(index, start, goal).to_vec());
            cursor = parent[index];
        }
        reversed.reverse();
        let waypoints = shortcut_path(&reversed, &self.config, validator)?;
        Ok(PathResult {
            status: PlannerStatus::Success,
            path: Some(GraphPath {
                waypoints,
                iterations: count,
            }),
        })
    }

    /// Plan paired queries against the same roadmap.
    ///
    /// `query_mask` may disable individual lanes. Results always keep the
    /// request order and never depend on elapsed time.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for a shape mismatch, malformed state, or a
    /// request above [`GraphPlannerConfig::max_batched_lanes`].
    pub fn find_path_batched(
        &self,
        starts: &[Vec<f32>],
        goals: &[Vec<f32>],
        validator: &dyn EdgeValidator,
        query_mask: Option<&[bool]>,
    ) -> Result<BatchedGraphResult, GraphError> {
        check_batch_request(
            starts.len(),
            goals.len(),
            query_mask,
            self.config.max_batched_lanes,
        )?;
        let mut results = Vec::with_capacity(starts.len());
        for (lane, (start, goal)) in starts.iter().zip(goals).enumerate() {
            if query_mask.is_some_and(|mask| !mask[lane]) {
                results.push(PathResult {
                    status: PlannerStatus::Skipped,
                    path: None,
                });
                continue;
            }
            results.push(self.find_path(start, goal, validator)?);
        }
        Ok(BatchedGraphResult { results })
    }

    fn state_at<'a>(&'a self, index: usize, start: &'a [f32], goal: &'a [f32]) -> &'a [f32] {
        if index < self.milestones.len() {
            &self.milestones[index]
        } else if index == self.milestones.len() {
            start
        } else {
            goal
        }
    }
}
