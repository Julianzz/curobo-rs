// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed task configurations for IK, TrajOpt, graph planning, and MPC.
//!
//! Each task YAML is parsed into the sections the cost and optimizer
//! registries consume (`rollout.cost_cfg`, `rollout.constraint_cfg`,
//! `optimizer`, graph planner, transition model, and metrics). Every section
//! rejects keys outside its schema with [`ConfigError::UnknownKey`].

use crate::error::ConfigError;
use crate::robot::ScalarOrVec;
use crate::value::{ConfigValue, Document, Node};

/// Optimizer implementations registered by cuRobo's optimizer factory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverType {
    /// L-BFGS.
    Lbfgs,
    /// Plain gradient descent.
    GradientDescent,
    /// Gradient descent with line search.
    LineSearchGradientDescent,
    /// Conjugate gradient.
    ConjugateGradient,
    /// SciPy optimizer.
    Scipy,
    /// Torch optimizer.
    Torch,
    /// Model predictive path integral.
    Mppi,
    /// Evolution strategies.
    Es,
}

impl SolverType {
    /// Registry key.
    pub fn name(self) -> &'static str {
        match self {
            Self::Lbfgs => "lbfgs",
            Self::GradientDescent => "gradient_descent",
            Self::LineSearchGradientDescent => "line_search_gradient_descent",
            Self::ConjugateGradient => "conjugate_gradient",
            Self::Scipy => "scipy",
            Self::Torch => "torch",
            Self::Mppi => "mppi",
            Self::Es => "es",
        }
    }

    /// Parse a registry key.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::UnsupportedSolver`] for unknown keys.
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        match text {
            "lbfgs" => Ok(Self::Lbfgs),
            "gradient_descent" => Ok(Self::GradientDescent),
            "line_search_gradient_descent" => Ok(Self::LineSearchGradientDescent),
            "conjugate_gradient" => Ok(Self::ConjugateGradient),
            "scipy" => Ok(Self::Scipy),
            "torch" => Ok(Self::Torch),
            "mppi" => Ok(Self::Mppi),
            "es" => Ok(Self::Es),
            other => Err(ConfigError::UnsupportedSolver {
                solver_type: other.to_owned(),
            }),
        }
    }
}

/// Terminal pose tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseCriteriaCfg {
    /// Terminal tolerance per position and orientation.
    pub terminal_tolerance: Option<Vec<f32>>,
}

/// Tool-pose cost term.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseCostCfg {
    /// Cost weight per position and orientation.
    pub weight: Option<ScalarOrVec>,
    /// Terminal criteria.
    pub default_tool_pose_criteria: Option<ToolPoseCriteriaCfg>,
    /// Whether to consume a gradient input.
    pub use_grad_input: Option<bool>,
}

/// Configuration-space cost term.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceCostCfg {
    /// Activation distance per term.
    pub activation_distance: Option<ScalarOrVec>,
    /// Cost weight.
    pub weight: Option<ScalarOrVec>,
    /// `POSITION` or `STATE`.
    pub cost_type: Option<String>,
    /// Weight of the target configuration.
    pub cspace_target_weight: Option<f32>,
    /// Regularization weights for velocity and acceleration.
    pub squared_l2_regularization_weight: Option<Vec<f32>>,
    /// Whether to retime the weights.
    pub retime_weights: Option<bool>,
    /// Whether to retime the regularization weights.
    pub retime_regularization_weights: Option<bool>,
    /// Weight factor for non-terminal steps.
    pub cspace_non_terminal_weight_factor: Option<f32>,
}

/// Cost terms of a rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct CostCfg {
    /// Configuration-space term.
    pub cspace_cfg: Option<CSpaceCostCfg>,
    /// Tool-pose term.
    pub tool_pose_cfg: Option<ToolPoseCostCfg>,
}

/// A scene-collision constraint term.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCollisionConstraintCfg {
    /// Constraint weight.
    pub weight: Option<f32>,
    /// Whether to use the swept volume.
    pub use_sweep: Option<bool>,
    /// Whether to convert the distance to a binary collision.
    pub convert_to_binary: Option<bool>,
    /// Activation distance.
    pub activation_distance: Option<f32>,
    /// Whether to use the speed metric.
    pub use_speed_metric: Option<bool>,
    /// Whether to use the sweep kernel.
    pub use_sweep_kernel: Option<bool>,
}

/// A self-collision constraint term.
#[derive(Clone, Debug, PartialEq)]
pub struct SelfCollisionConstraintCfg {
    /// Constraint weight.
    pub weight: Option<f32>,
    /// Whether to convert the distance to a binary collision.
    pub convert_to_binary: Option<bool>,
}

/// A configuration-space constraint term.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceConstraintCfg {
    /// Weight per state derivative.
    pub weight: Option<Vec<f32>>,
    /// Activation distance per state derivative.
    pub activation_distance: Option<Vec<f32>>,
    /// `STATE` cost type.
    pub cost_type: Option<String>,
}

/// Constraint terms of a rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintCfg {
    /// Scene-collision term.
    pub scene_collision_cfg: Option<SceneCollisionConstraintCfg>,
    /// Self-collision term.
    pub self_collision_cfg: Option<SelfCollisionConstraintCfg>,
    /// Configuration-space term.
    pub cspace_cfg: Option<CSpaceConstraintCfg>,
}

/// Tool-pose convergence term.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseConvergenceCfg {
    /// Weight per position and orientation.
    pub weight: Option<Vec<f32>>,
}

/// Configuration-space distance convergence term.
#[derive(Clone, Debug, PartialEq)]
pub struct CspaceDistanceCfg {
    /// Term weight.
    pub weight: Option<f32>,
}

/// Convergence terms of a rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvergenceCfg {
    /// Tool-pose term.
    pub tool_pose_cfg: Option<ToolPoseConvergenceCfg>,
    /// Target configuration-distance term.
    pub target_cspace_dist_cfg: Option<CspaceDistanceCfg>,
    /// Start configuration-distance term.
    pub start_cspace_dist_cfg: Option<CspaceDistanceCfg>,
}

/// Rollout configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutCfg {
    /// Cost terms.
    pub cost_cfg: Option<CostCfg>,
    /// Constraint terms.
    pub constraint_cfg: Option<ConstraintCfg>,
    /// Convergence terms.
    pub convergence_cfg: Option<ConvergenceCfg>,
}

/// L-BFGS settings from a task YAML.
#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsCfg {
    /// Solver name.
    pub solver_name: Option<String>,
    /// Cost change considered converged.
    pub cost_convergence: Option<f32>,
    /// Absolute cost-delta threshold.
    pub cost_delta_threshold: Option<f32>,
    /// Relative cost threshold.
    pub cost_relative_threshold: Option<f32>,
    /// Iteration at which convergence is checked.
    pub convergence_iteration: Option<i64>,
    /// Convergence ratio at which the solver stops.
    pub convergence_ratio: Option<f32>,
    /// Initial inverse-Hessian scale.
    pub epsilon: Option<f32>,
    /// Whether the iteration count is fixed.
    pub fixed_iters: Option<bool>,
    /// Minimum iterations, spelled `minum_iters` in the config files.
    pub minum_iters: Option<i64>,
    /// History length.
    pub history: Option<i64>,
    /// Inner iterations per outer step.
    pub inner_iters: Option<i64>,
    /// Line-search scales.
    pub line_search_scale: Option<Vec<f32>>,
    /// Line-search type.
    pub line_search_type: Option<String>,
    /// Total iterations.
    pub num_iters: Option<i64>,
    /// Number of parallel problems.
    pub num_problems: Option<i64>,
    /// Whether the solver runs in stable mode.
    pub stable_mode: Option<bool>,
    /// Step scale.
    pub step_scale: Option<f32>,
    /// Whether to store debug data.
    pub store_debug: Option<bool>,
    /// Whether to synchronize CUDA when timing.
    pub sync_cuda_time: Option<bool>,
    /// Whether to use the CUDA line-search kernel.
    pub use_cuda_kernel_line_search: Option<bool>,
    /// Whether to use shared CUDA buffers.
    pub use_cuda_kernel_shared_buffers: Option<bool>,
    /// Whether to use the fused CUDA direction kernel.
    pub use_cuda_kernel: Option<bool>,
    /// Whether to use the CUDA update-best kernel.
    pub use_cuda_kernel_update_best: Option<bool>,
    /// Whether to use a sparse COO layout.
    pub use_coo_sparse: Option<bool>,
    /// Whether to use the CUDA line-search kernel variant.
    pub use_cuda_line_search_kernel: Option<bool>,
    /// Whether to use the CUDA update-best kernel variant.
    pub use_cuda_update_best_kernel: Option<bool>,
    /// Whether to use the shared-buffers kernel variant.
    pub use_shared_buffers_kernel: Option<bool>,
    /// Whether to return the best action.
    pub return_best_action: Option<bool>,
    /// Initial step scale.
    pub initial_step_scale: Option<f32>,
    /// Iteration whose action is kept as the best.
    pub last_best: Option<i64>,
    /// Whether to retry failed line-search probes.
    pub line_search_backtracking: Option<bool>,
    /// Armijo constant for the Wolfe line search.
    pub line_search_wolfe_c_1: Option<f32>,
    /// Curvature constant for the Wolfe line search.
    pub line_search_wolfe_c_2: Option<f32>,
    /// Whether to use geometric scaling for the initial inverse Hessian.
    pub use_geometric_scaling: Option<bool>,
}

const LBFGS_KEYS: &[&str] = &[
    "solver_type",
    "solver_name",
    "cost_convergence",
    "cost_delta_threshold",
    "cost_relative_threshold",
    "convergence_iteration",
    "convergence_ratio",
    "debug_info",
    "epsilon",
    "fixed_iters",
    "minum_iters",
    "history",
    "inner_iters",
    "line_search_scale",
    "line_search_type",
    "num_iters",
    "num_problems",
    "stable_mode",
    "step_scale",
    "store_debug",
    "sync_cuda_time",
    "use_cuda_kernel_line_search",
    "use_cuda_kernel_shared_buffers",
    "use_cuda_kernel",
    "use_cuda_kernel_update_best",
    "use_coo_sparse",
    "use_cuda_line_search_kernel",
    "use_cuda_update_best_kernel",
    "use_shared_buffers_kernel",
    "return_best_action",
    "initial_step_scale",
    "last_best",
    "line_search_backtracking",
    "line_search_wolfe_c_1",
    "line_search_wolfe_c_2",
    "use_geometric_scaling",
];

/// Sampler ratios for MPPI.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleRatioCfg {
    /// Halton ratio.
    pub halton: Option<f32>,
    /// Halton-knot ratio.
    pub halton_knot: Option<f32>,
    /// Random ratio.
    pub random: Option<f32>,
    /// Random-knot ratio.
    pub random_knot: Option<f32>,
    /// STOMP ratio.
    pub stomp: Option<f32>,
}

/// Particle sampler settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSamplerCfg {
    /// Filter coefficients.
    pub filter_coeffs: Option<Vec<f32>>,
    /// Whether to reuse fixed samples.
    pub fixed_samples: Option<bool>,
    /// Number of knots.
    pub n_knots: Option<i64>,
    /// Sampling ratios.
    pub sample_ratio: Option<SampleRatioCfg>,
    /// Sampler seed.
    pub seed: Option<i64>,
}

/// MPPI settings from a task YAML.
#[derive(Clone, Debug, PartialEq)]
pub struct MppiCfg {
    /// Solver name.
    pub solver_name: Option<String>,
    /// Temperature.
    pub gamma: Option<f32>,
    /// Initial covariance scale.
    pub init_cov: Option<f32>,
    /// Covariance floor.
    pub kappa: Option<f32>,
    /// Mean/covariance trade-off.
    pub beta: Option<f32>,
    /// Covariance smoothing factor.
    pub step_size_cov: Option<f32>,
    /// Mean smoothing factor.
    pub step_size_mean: Option<f32>,
    /// Total iterations.
    pub num_iters: Option<i64>,
    /// Inner iterations.
    pub inner_iters: Option<i64>,
    /// Number of parallel problems.
    pub num_problems: Option<i64>,
    /// Fraction of null actions.
    pub null_act_frac: Option<f32>,
    /// Number of particles.
    pub num_particles: Option<i64>,
    /// Whether the mean is resampled each iteration.
    pub random_mean: Option<bool>,
    /// Sample-selection mode.
    pub sample_mode: Option<String>,
    /// Particle sampler settings.
    pub sample_params: Option<ParticleSamplerCfg>,
    /// Whether samples are per problem.
    pub sample_per_problem: Option<bool>,
    /// Distribution seed.
    pub seed: Option<i64>,
    /// Action squash function.
    pub squash_fn: Option<String>,
    /// Whether to store debug data.
    pub store_debug: Option<bool>,
    /// Whether to synchronize CUDA when timing.
    pub sync_cuda_time: Option<bool>,
    /// Whether to update the covariance.
    pub update_cov: Option<bool>,
    /// Whether to use a sparse COO layout.
    pub use_coo_sparse: Option<bool>,
}

const MPPI_KEYS: &[&str] = &[
    "solver_type",
    "solver_name",
    "gamma",
    "init_cov",
    "kappa",
    "beta",
    "step_size_cov",
    "step_size_mean",
    "num_iters",
    "inner_iters",
    "num_problems",
    "null_act_frac",
    "num_particles",
    "random_mean",
    "sample_mode",
    "sample_params",
    "sample_per_problem",
    "seed",
    "squash_fn",
    "store_debug",
    "sync_cuda_time",
    "update_cov",
    "use_coo_sparse",
    "debug_info",
];

/// Solver-specific optimizer settings.
#[derive(Clone, Debug, PartialEq)]
pub enum OptimizerSettings {
    /// L-BFGS settings.
    Lbfgs(LbfgsCfg),
    /// MPPI settings.
    Mppi(MppiCfg),
}

impl OptimizerSettings {
    /// L-BFGS settings, when the solver is L-BFGS.
    pub fn lbfgs(&self) -> Option<&LbfgsCfg> {
        match self {
            Self::Lbfgs(settings) => Some(settings),
            Self::Mppi(_) => None,
        }
    }

    /// MPPI settings, when the solver is MPPI.
    pub fn mppi(&self) -> Option<&MppiCfg> {
        match self {
            Self::Mppi(settings) => Some(settings),
            Self::Lbfgs(_) => None,
        }
    }
}

/// Optimizer section of a task YAML.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerCfg {
    /// Registered solver type.
    pub solver_type: SolverType,
    /// Typed settings for the solver.
    pub settings: OptimizerSettings,
}

/// Graph-planner settings.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPlannerCfg {
    /// Maximum number of nodes.
    pub max_nodes: Option<i64>,
    /// Neighbors per node.
    pub neighbors_per_node: Option<i64>,
    /// Nodes added per iteration.
    pub new_nodes_per_iteration: Option<i64>,
    /// Maximum path-finding iterations.
    pub max_path_finding_iterations: Option<i64>,
    /// Minimum finetune iterations.
    pub min_finetune_iterations: Option<i64>,
    /// Whether the default position is the heuristic.
    pub use_default_position_heuristic: Option<bool>,
    /// Initial exploration radius.
    pub exploration_radius: Option<f32>,
    /// Radius growth factor.
    pub exploration_radius_growth_factor: Option<f32>,
    /// Sampler buffer size.
    pub sampler_buffer_size: Option<i64>,
    /// Whether terminal nodes connect to their nearest neighbor.
    pub connect_terminal_nodes_with_nearest: Option<bool>,
    /// Ellipsoid projection method.
    pub ellipsoid_projection_method: Option<String>,
    /// Neighbor growth factor.
    pub neighbors_per_node_growth_factor: Option<f32>,
    /// New-node growth factor.
    pub new_nodes_per_iteration_growth_factor: Option<f32>,
}

/// Graph-planner resource settings.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPlannerResourcesCfg {
    /// Steering buffer size.
    pub steer_buffer_size: Option<i64>,
    /// Configuration-space similarity threshold.
    pub cspace_similarity_threshold: Option<f32>,
    /// Sample rejection ratio.
    pub sample_rejection_ratio: Option<i64>,
    /// Feasibility buffer size.
    pub feasibility_buffer_size: Option<i64>,
    /// Sampler seed.
    pub sampler_seed: Option<i64>,
}

/// Time-step parameters of a transition model.
#[derive(Clone, Debug, PartialEq)]
pub struct DtTrajParams {
    /// Base time step.
    pub base_dt: Option<f32>,
    /// Base ratio.
    pub base_ratio: Option<f32>,
    /// Maximum time step.
    pub max_dt: Option<f32>,
}

/// Filter coefficients of a state filter.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterCoeff {
    /// Position coefficient.
    pub position: Option<f32>,
    /// Velocity coefficient.
    pub velocity: Option<f32>,
    /// Acceleration coefficient.
    pub acceleration: Option<f32>,
}

/// State filter settings.
#[derive(Clone, Debug, PartialEq)]
pub struct StateFilterCfg {
    /// Whether the filter is enabled.
    pub enable: Option<bool>,
    /// Filter coefficients.
    pub filter_coeff: Option<FilterCoeff>,
}

/// Transition-model settings.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionModelCfg {
    /// Control space: `POSITION`, `VELOCITY`, or `BSPLINE_3`.
    pub control_space: Option<String>,
    /// Time-step parameters.
    pub dt_traj_params: Option<DtTrajParams>,
    /// Prediction horizon.
    pub horizon: Option<i64>,
    /// Interpolation steps.
    pub interpolation_steps: Option<i64>,
    /// Number of spline knots.
    pub n_knots: Option<i64>,
    /// State filter.
    pub state_filter_cfg: Option<StateFilterCfg>,
    /// Whether the transition teleports.
    pub teleport_mode: Option<bool>,
    /// Velocity scale.
    pub vel_scale: Option<f32>,
    /// Whether the full action buffer is returned.
    pub return_full_act_buffer: Option<bool>,
}

/// Scene-collision checker settings from the metrics config.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCollisionCheckerCfg {
    /// Checker type.
    pub checker_type: Option<String>,
    /// Maximum query distance.
    pub max_distance: Option<f32>,
}

/// A complete task configuration file.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskCfg {
    /// Rollout costs, constraints, and convergence.
    pub rollout: Option<RolloutCfg>,
    /// Optimizer settings.
    pub optimizer: Option<OptimizerCfg>,
    /// Graph-planner settings.
    pub graph_planner: Option<GraphPlannerCfg>,
    /// Graph-planner resource settings.
    pub graph_planner_resources: Option<GraphPlannerResourcesCfg>,
    /// Transition-model settings.
    pub transition_model_cfg: Option<TransitionModelCfg>,
    /// Scene-collision checker settings.
    pub scene_collision_checker_cfg: Option<SceneCollisionCheckerCfg>,
}

impl TaskCfg {
    /// Parse a task YAML document.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for malformed YAML, unknown keys, wrong types,
    /// unknown solver types, or solvers whose settings are not modeled.
    pub fn parse(text: &str, path: &str) -> Result<Self, ConfigError> {
        let document = Document::parse(text, path)?;
        let root = document.root();
        root.deny_unknown(&[
            "rollout",
            "optimizer",
            "graph_planner",
            "graph_planner_resources",
            "transition_model_cfg",
            "scene_collision_checker_cfg",
        ])?;
        Ok(Self {
            rollout: match root.get("rollout")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_rollout(&node)?),
            },
            optimizer: match root.get("optimizer")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_optimizer(&node)?),
            },
            graph_planner: match root.get("graph_planner")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_graph_planner(&node)?),
            },
            graph_planner_resources: match root.get("graph_planner_resources")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_graph_planner_resources(&node)?),
            },
            transition_model_cfg: match root.get("transition_model_cfg")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_transition_model(&node)?),
            },
            scene_collision_checker_cfg: match root.get("scene_collision_checker_cfg")? {
                None => None,
                Some(node) if node.is_null() => None,
                Some(node) => Some(parse_scene_collision_checker(&node)?),
            },
        })
    }

    /// Read and parse a task YAML file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, or the same
    /// failures as [`TaskCfg::parse`].
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, ConfigError> {
        let display = path.as_ref().display().to_string();
        let text = std::fs::read_to_string(path.as_ref()).map_err(|error| ConfigError::Io {
            path: display.clone(),
            message: error.to_string(),
        })?;
        Self::parse(&text, &display)
    }

    /// Serialize the typed settings back to the YAML shape they came from.
    pub fn to_config_value(&self) -> ConfigValue {
        ConfigValue::Map(optional_entries([
            ("rollout", self.rollout.as_ref().map(rollout_value)),
            ("optimizer", self.optimizer.as_ref().map(optimizer_value)),
            (
                "graph_planner",
                self.graph_planner.as_ref().map(graph_planner_value),
            ),
            (
                "graph_planner_resources",
                self.graph_planner_resources
                    .as_ref()
                    .map(graph_planner_resources_value),
            ),
            (
                "transition_model_cfg",
                self.transition_model_cfg
                    .as_ref()
                    .map(transition_model_value),
            ),
            (
                "scene_collision_checker_cfg",
                self.scene_collision_checker_cfg
                    .as_ref()
                    .map(scene_collision_checker_value),
            ),
        ]))
    }
}

fn optional_entries<const N: usize>(
    entries: [(&str, Option<ConfigValue>); N],
) -> Vec<(String, ConfigValue)> {
    entries
        .into_iter()
        .filter_map(|(key, value)| value.map(|value| (key.to_owned(), value)))
        .collect()
}

fn float(value: f32) -> ConfigValue {
    ConfigValue::Float(value)
}

fn opt_float(value: Option<f32>) -> Option<ConfigValue> {
    value.map(float)
}

fn opt_int(value: Option<i64>) -> Option<ConfigValue> {
    value.map(ConfigValue::Integer)
}

fn opt_bool(value: Option<bool>) -> Option<ConfigValue> {
    value.map(ConfigValue::Bool)
}

fn opt_string(value: Option<&String>) -> Option<ConfigValue> {
    value.map(|value| ConfigValue::String(value.clone()))
}

fn opt_floats(value: &Option<Vec<f32>>) -> Option<ConfigValue> {
    value
        .as_ref()
        .map(|values| ConfigValue::List(values.iter().copied().map(float).collect()))
}

fn opt_scalar_or_vec(value: &Option<ScalarOrVec>) -> Option<ConfigValue> {
    value.as_ref().map(|value| match value {
        ScalarOrVec::Scalar(value) => float(*value),
        ScalarOrVec::Vec(values) => ConfigValue::List(values.iter().copied().map(float).collect()),
    })
}

fn parse_scalar_or_vec(node: &Node<'_>) -> Result<ScalarOrVec, ConfigError> {
    match node.value() {
        yaml_rust2::Yaml::Array(_) => Ok(ScalarOrVec::Vec(node.floats()?)),
        _ => Ok(ScalarOrVec::Scalar(node.f32()?)),
    }
}

fn optional_scalar_or_vec(node: &Node<'_>, key: &str) -> Result<Option<ScalarOrVec>, ConfigError> {
    match node.get(key)? {
        None => Ok(None),
        Some(node) if node.is_null() => Ok(None),
        Some(node) => parse_scalar_or_vec(&node).map(Some),
    }
}

fn parse_rollout(node: &Node<'_>) -> Result<RolloutCfg, ConfigError> {
    node.deny_unknown(&["cost_cfg", "constraint_cfg", "convergence_cfg"])?;
    Ok(RolloutCfg {
        cost_cfg: match node.get("cost_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => Some(parse_cost(&node)?),
        },
        constraint_cfg: match node.get("constraint_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => Some(parse_constraint(&node)?),
        },
        convergence_cfg: match node.get("convergence_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => Some(parse_convergence(&node)?),
        },
    })
}

fn parse_cost(node: &Node<'_>) -> Result<CostCfg, ConfigError> {
    node.deny_unknown(&["cspace_cfg", "tool_pose_cfg"])?;
    Ok(CostCfg {
        cspace_cfg: match node.get("cspace_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&[
                    "activation_distance",
                    "weight",
                    "cost_type",
                    "cspace_target_weight",
                    "squared_l2_regularization_weight",
                    "retime_weights",
                    "retime_regularization_weights",
                    "cspace_non_terminal_weight_factor",
                ])?;
                Some(CSpaceCostCfg {
                    activation_distance: optional_scalar_or_vec(&node, "activation_distance")?,
                    weight: optional_scalar_or_vec(&node, "weight")?,
                    cost_type: node.opt_str("cost_type")?.map(str::to_owned),
                    cspace_target_weight: node.get_f32("cspace_target_weight")?,
                    squared_l2_regularization_weight: node
                        .opt_floats("squared_l2_regularization_weight")?,
                    retime_weights: node.opt_bool("retime_weights")?,
                    retime_regularization_weights: node
                        .opt_bool("retime_regularization_weights")?,
                    cspace_non_terminal_weight_factor: node
                        .get_f32("cspace_non_terminal_weight_factor")?,
                })
            }
        },
        tool_pose_cfg: match node.get("tool_pose_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["weight", "default_tool_pose_criteria", "use_grad_input"])?;
                Some(ToolPoseCostCfg {
                    weight: optional_scalar_or_vec(&node, "weight")?,
                    default_tool_pose_criteria: match node.get("default_tool_pose_criteria")? {
                        None => None,
                        Some(node) if node.is_null() => None,
                        Some(node) => {
                            node.deny_unknown(&["terminal_tolerance"])?;
                            Some(ToolPoseCriteriaCfg {
                                terminal_tolerance: node.opt_floats("terminal_tolerance")?,
                            })
                        }
                    },
                    use_grad_input: node.opt_bool("use_grad_input")?,
                })
            }
        },
    })
}

fn parse_constraint(node: &Node<'_>) -> Result<ConstraintCfg, ConfigError> {
    node.deny_unknown(&["scene_collision_cfg", "self_collision_cfg", "cspace_cfg"])?;
    Ok(ConstraintCfg {
        scene_collision_cfg: match node.get("scene_collision_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&[
                    "weight",
                    "use_sweep",
                    "convert_to_binary",
                    "activation_distance",
                    "use_speed_metric",
                    "use_sweep_kernel",
                ])?;
                Some(SceneCollisionConstraintCfg {
                    weight: node.get_f32("weight")?,
                    use_sweep: node.opt_bool("use_sweep")?,
                    convert_to_binary: node.opt_bool("convert_to_binary")?,
                    activation_distance: node.get_f32("activation_distance")?,
                    use_speed_metric: node.opt_bool("use_speed_metric")?,
                    use_sweep_kernel: node.opt_bool("use_sweep_kernel")?,
                })
            }
        },
        self_collision_cfg: match node.get("self_collision_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["weight", "convert_to_binary"])?;
                Some(SelfCollisionConstraintCfg {
                    weight: node.get_f32("weight")?,
                    convert_to_binary: node.opt_bool("convert_to_binary")?,
                })
            }
        },
        cspace_cfg: match node.get("cspace_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["weight", "activation_distance", "cost_type"])?;
                Some(CSpaceConstraintCfg {
                    weight: node.opt_floats("weight")?,
                    activation_distance: node.opt_floats("activation_distance")?,
                    cost_type: node.opt_str("cost_type")?.map(str::to_owned),
                })
            }
        },
    })
}

fn parse_convergence(node: &Node<'_>) -> Result<ConvergenceCfg, ConfigError> {
    node.deny_unknown(&[
        "tool_pose_cfg",
        "target_cspace_dist_cfg",
        "start_cspace_dist_cfg",
    ])?;
    let parse_distance = |key: &str| -> Result<Option<CspaceDistanceCfg>, ConfigError> {
        match node.get(key)? {
            None => Ok(None),
            Some(node) if node.is_null() => Ok(None),
            Some(node) => {
                node.deny_unknown(&["weight"])?;
                Ok(Some(CspaceDistanceCfg {
                    weight: node.get_f32("weight")?,
                }))
            }
        }
    };
    Ok(ConvergenceCfg {
        tool_pose_cfg: match node.get("tool_pose_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["weight"])?;
                Some(ToolPoseConvergenceCfg {
                    weight: node.opt_floats("weight")?,
                })
            }
        },
        target_cspace_dist_cfg: parse_distance("target_cspace_dist_cfg")?,
        start_cspace_dist_cfg: parse_distance("start_cspace_dist_cfg")?,
    })
}

fn parse_optimizer(node: &Node<'_>) -> Result<OptimizerCfg, ConfigError> {
    let solver_type = SolverType::parse(node.require("solver_type")?.str()?)?;
    match solver_type {
        SolverType::Lbfgs => {
            node.deny_unknown(LBFGS_KEYS)?;
            Ok(OptimizerCfg {
                solver_type,
                settings: OptimizerSettings::Lbfgs(LbfgsCfg {
                    solver_name: node.opt_str("solver_name")?.map(str::to_owned),
                    cost_convergence: node.get_f32("cost_convergence")?,
                    cost_delta_threshold: node.get_f32("cost_delta_threshold")?,
                    cost_relative_threshold: node.get_f32("cost_relative_threshold")?,
                    convergence_iteration: node.opt_i64("convergence_iteration")?,
                    convergence_ratio: node.get_f32("convergence_ratio")?,
                    epsilon: node.get_f32("epsilon")?,
                    fixed_iters: node.opt_bool("fixed_iters")?,
                    minum_iters: node.opt_i64("minum_iters")?,
                    history: node.opt_i64("history")?,
                    inner_iters: node.opt_i64("inner_iters")?,
                    line_search_scale: node.opt_floats("line_search_scale")?,
                    line_search_type: node.opt_str("line_search_type")?.map(str::to_owned),
                    num_iters: node.opt_i64("num_iters")?,
                    num_problems: node.opt_i64("num_problems")?,
                    stable_mode: node.opt_bool("stable_mode")?,
                    step_scale: node.get_f32("step_scale")?,
                    store_debug: node.opt_bool("store_debug")?,
                    sync_cuda_time: node.opt_bool("sync_cuda_time")?,
                    use_cuda_kernel_line_search: node.opt_bool("use_cuda_kernel_line_search")?,
                    use_cuda_kernel_shared_buffers: node
                        .opt_bool("use_cuda_kernel_shared_buffers")?,
                    use_cuda_kernel: node.opt_bool("use_cuda_kernel")?,
                    use_cuda_kernel_update_best: node.opt_bool("use_cuda_kernel_update_best")?,
                    use_coo_sparse: node.opt_bool("use_coo_sparse")?,
                    use_cuda_line_search_kernel: node.opt_bool("use_cuda_line_search_kernel")?,
                    use_cuda_update_best_kernel: node.opt_bool("use_cuda_update_best_kernel")?,
                    use_shared_buffers_kernel: node.opt_bool("use_shared_buffers_kernel")?,
                    return_best_action: node.opt_bool("return_best_action")?,
                    initial_step_scale: node.get_f32("initial_step_scale")?,
                    last_best: node.opt_i64("last_best")?,
                    line_search_backtracking: node.opt_bool("line_search_backtracking")?,
                    line_search_wolfe_c_1: node.get_f32("line_search_wolfe_c_1")?,
                    line_search_wolfe_c_2: node.get_f32("line_search_wolfe_c_2")?,
                    use_geometric_scaling: node.opt_bool("use_geometric_scaling")?,
                }),
            })
        }
        SolverType::Mppi => {
            node.deny_unknown(MPPI_KEYS)?;
            Ok(OptimizerCfg {
                solver_type,
                settings: OptimizerSettings::Mppi(MppiCfg {
                    solver_name: node.opt_str("solver_name")?.map(str::to_owned),
                    gamma: node.get_f32("gamma")?,
                    init_cov: node.get_f32("init_cov")?,
                    kappa: node.get_f32("kappa")?,
                    beta: node.get_f32("beta")?,
                    step_size_cov: node.get_f32("step_size_cov")?,
                    step_size_mean: node.get_f32("step_size_mean")?,
                    num_iters: node.opt_i64("num_iters")?,
                    inner_iters: node.opt_i64("inner_iters")?,
                    num_problems: node.opt_i64("num_problems")?,
                    null_act_frac: node.get_f32("null_act_frac")?,
                    num_particles: node.opt_i64("num_particles")?,
                    random_mean: node.opt_bool("random_mean")?,
                    sample_mode: node.opt_str("sample_mode")?.map(str::to_owned),
                    sample_params: match node.get("sample_params")? {
                        None => None,
                        Some(node) if node.is_null() => None,
                        Some(node) => {
                            node.deny_unknown(&[
                                "filter_coeffs",
                                "fixed_samples",
                                "n_knots",
                                "sample_ratio",
                                "seed",
                            ])?;
                            Some(ParticleSamplerCfg {
                                filter_coeffs: node.opt_floats("filter_coeffs")?,
                                fixed_samples: node.opt_bool("fixed_samples")?,
                                n_knots: node.opt_i64("n_knots")?,
                                sample_ratio: match node.get("sample_ratio")? {
                                    None => None,
                                    Some(node) if node.is_null() => None,
                                    Some(node) => {
                                        node.deny_unknown(&[
                                            "halton",
                                            "halton-knot",
                                            "random",
                                            "random-knot",
                                            "stomp",
                                        ])?;
                                        Some(SampleRatioCfg {
                                            halton: node.get_f32("halton")?,
                                            halton_knot: node.get_f32("halton-knot")?,
                                            random: node.get_f32("random")?,
                                            random_knot: node.get_f32("random-knot")?,
                                            stomp: node.get_f32("stomp")?,
                                        })
                                    }
                                },
                                seed: node.opt_i64("seed")?,
                            })
                        }
                    },
                    sample_per_problem: node.opt_bool("sample_per_problem")?,
                    seed: node.opt_i64("seed")?,
                    squash_fn: node.opt_str("squash_fn")?.map(str::to_owned),
                    store_debug: node.opt_bool("store_debug")?,
                    sync_cuda_time: node.opt_bool("sync_cuda_time")?,
                    update_cov: node.opt_bool("update_cov")?,
                    use_coo_sparse: node.opt_bool("use_coo_sparse")?,
                }),
            })
        }
        other => Err(ConfigError::UnmodeledSolver {
            solver_type: other.name().to_owned(),
        }),
    }
}

fn parse_graph_planner(node: &Node<'_>) -> Result<GraphPlannerCfg, ConfigError> {
    node.deny_unknown(&[
        "max_nodes",
        "neighbors_per_node",
        "new_nodes_per_iteration",
        "max_path_finding_iterations",
        "min_finetune_iterations",
        "use_default_position_heuristic",
        "exploration_radius",
        "exploration_radius_growth_factor",
        "sampler_buffer_size",
        "connect_terminal_nodes_with_nearest",
        "ellipsoid_projection_method",
        "neighbors_per_node_growth_factor",
        "new_nodes_per_iteration_growth_factor",
    ])?;
    Ok(GraphPlannerCfg {
        max_nodes: node.opt_i64("max_nodes")?,
        neighbors_per_node: node.opt_i64("neighbors_per_node")?,
        new_nodes_per_iteration: node.opt_i64("new_nodes_per_iteration")?,
        max_path_finding_iterations: node.opt_i64("max_path_finding_iterations")?,
        min_finetune_iterations: node.opt_i64("min_finetune_iterations")?,
        use_default_position_heuristic: node.opt_bool("use_default_position_heuristic")?,
        exploration_radius: node.get_f32("exploration_radius")?,
        exploration_radius_growth_factor: node.get_f32("exploration_radius_growth_factor")?,
        sampler_buffer_size: node.opt_i64("sampler_buffer_size")?,
        connect_terminal_nodes_with_nearest: node
            .opt_bool("connect_terminal_nodes_with_nearest")?,
        ellipsoid_projection_method: node
            .opt_str("ellipsoid_projection_method")?
            .map(str::to_owned),
        neighbors_per_node_growth_factor: node.get_f32("neighbors_per_node_growth_factor")?,
        new_nodes_per_iteration_growth_factor: node
            .get_f32("new_nodes_per_iteration_growth_factor")?,
    })
}

fn parse_graph_planner_resources(node: &Node<'_>) -> Result<GraphPlannerResourcesCfg, ConfigError> {
    node.deny_unknown(&[
        "steer_buffer_size",
        "cspace_similarity_threshold",
        "sample_rejection_ratio",
        "feasibility_buffer_size",
        "sampler_seed",
    ])?;
    Ok(GraphPlannerResourcesCfg {
        steer_buffer_size: node.opt_i64("steer_buffer_size")?,
        cspace_similarity_threshold: node.get_f32("cspace_similarity_threshold")?,
        sample_rejection_ratio: node.opt_i64("sample_rejection_ratio")?,
        feasibility_buffer_size: node.opt_i64("feasibility_buffer_size")?,
        sampler_seed: node.opt_i64("sampler_seed")?,
    })
}

fn parse_transition_model(node: &Node<'_>) -> Result<TransitionModelCfg, ConfigError> {
    node.deny_unknown(&[
        "control_space",
        "dt_traj_params",
        "horizon",
        "interpolation_steps",
        "n_knots",
        "state_filter_cfg",
        "teleport_mode",
        "vel_scale",
        "return_full_act_buffer",
    ])?;
    Ok(TransitionModelCfg {
        control_space: node.opt_str("control_space")?.map(str::to_owned),
        dt_traj_params: match node.get("dt_traj_params")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["base_dt", "base_ratio", "max_dt"])?;
                Some(DtTrajParams {
                    base_dt: node.get_f32("base_dt")?,
                    base_ratio: node.get_f32("base_ratio")?,
                    max_dt: node.get_f32("max_dt")?,
                })
            }
        },
        horizon: node.opt_i64("horizon")?,
        interpolation_steps: node.opt_i64("interpolation_steps")?,
        n_knots: node.opt_i64("n_knots")?,
        state_filter_cfg: match node.get("state_filter_cfg")? {
            None => None,
            Some(node) if node.is_null() => None,
            Some(node) => {
                node.deny_unknown(&["enable", "filter_coeff"])?;
                Some(StateFilterCfg {
                    enable: node.opt_bool("enable")?,
                    filter_coeff: match node.get("filter_coeff")? {
                        None => None,
                        Some(node) if node.is_null() => None,
                        Some(node) => {
                            node.deny_unknown(&["position", "velocity", "acceleration"])?;
                            Some(FilterCoeff {
                                position: node.get_f32("position")?,
                                velocity: node.get_f32("velocity")?,
                                acceleration: node.get_f32("acceleration")?,
                            })
                        }
                    },
                })
            }
        },
        teleport_mode: node.opt_bool("teleport_mode")?,
        vel_scale: node.get_f32("vel_scale")?,
        return_full_act_buffer: node.opt_bool("return_full_act_buffer")?,
    })
}

fn parse_scene_collision_checker(node: &Node<'_>) -> Result<SceneCollisionCheckerCfg, ConfigError> {
    node.deny_unknown(&["cache", "checker_type", "max_distance"])?;
    Ok(SceneCollisionCheckerCfg {
        checker_type: node.opt_str("checker_type")?.map(str::to_owned),
        max_distance: node.get_f32("max_distance")?,
    })
}

fn rollout_value(rollout: &RolloutCfg) -> ConfigValue {
    ConfigValue::Map(optional_entries([
        (
            "cost_cfg",
            rollout.cost_cfg.as_ref().map(|cost| {
                ConfigValue::Map(optional_entries([
                    (
                        "cspace_cfg",
                        cost.cspace_cfg.as_ref().map(|cspace| {
                            ConfigValue::Map(optional_entries([
                                (
                                    "activation_distance",
                                    opt_scalar_or_vec(&cspace.activation_distance),
                                ),
                                ("weight", opt_scalar_or_vec(&cspace.weight)),
                                ("cost_type", opt_string(cspace.cost_type.as_ref())),
                                (
                                    "cspace_target_weight",
                                    opt_float(cspace.cspace_target_weight),
                                ),
                                (
                                    "squared_l2_regularization_weight",
                                    opt_floats(&cspace.squared_l2_regularization_weight),
                                ),
                                ("retime_weights", opt_bool(cspace.retime_weights)),
                                (
                                    "retime_regularization_weights",
                                    opt_bool(cspace.retime_regularization_weights),
                                ),
                                (
                                    "cspace_non_terminal_weight_factor",
                                    opt_float(cspace.cspace_non_terminal_weight_factor),
                                ),
                            ]))
                        }),
                    ),
                    (
                        "tool_pose_cfg",
                        cost.tool_pose_cfg.as_ref().map(|tool| {
                            ConfigValue::Map(optional_entries([
                                ("weight", opt_scalar_or_vec(&tool.weight)),
                                (
                                    "default_tool_pose_criteria",
                                    tool.default_tool_pose_criteria.as_ref().map(|criteria| {
                                        ConfigValue::Map(optional_entries([(
                                            "terminal_tolerance",
                                            opt_floats(&criteria.terminal_tolerance),
                                        )]))
                                    }),
                                ),
                                ("use_grad_input", opt_bool(tool.use_grad_input)),
                            ]))
                        }),
                    ),
                ]))
            }),
        ),
        (
            "constraint_cfg",
            rollout.constraint_cfg.as_ref().map(|constraint| {
                ConfigValue::Map(optional_entries([
                    (
                        "scene_collision_cfg",
                        constraint.scene_collision_cfg.as_ref().map(|scene| {
                            ConfigValue::Map(optional_entries([
                                ("weight", opt_float(scene.weight)),
                                ("use_sweep", opt_bool(scene.use_sweep)),
                                ("convert_to_binary", opt_bool(scene.convert_to_binary)),
                                ("activation_distance", opt_float(scene.activation_distance)),
                                ("use_speed_metric", opt_bool(scene.use_speed_metric)),
                                ("use_sweep_kernel", opt_bool(scene.use_sweep_kernel)),
                            ]))
                        }),
                    ),
                    (
                        "self_collision_cfg",
                        constraint.self_collision_cfg.as_ref().map(|s| {
                            ConfigValue::Map(optional_entries([
                                ("weight", opt_float(s.weight)),
                                ("convert_to_binary", opt_bool(s.convert_to_binary)),
                            ]))
                        }),
                    ),
                    (
                        "cspace_cfg",
                        constraint.cspace_cfg.as_ref().map(|cspace| {
                            ConfigValue::Map(optional_entries([
                                ("weight", opt_floats(&cspace.weight)),
                                (
                                    "activation_distance",
                                    opt_floats(&cspace.activation_distance),
                                ),
                                ("cost_type", opt_string(cspace.cost_type.as_ref())),
                            ]))
                        }),
                    ),
                ]))
            }),
        ),
        (
            "convergence_cfg",
            rollout.convergence_cfg.as_ref().map(|convergence| {
                ConfigValue::Map(optional_entries([
                    (
                        "tool_pose_cfg",
                        convergence.tool_pose_cfg.as_ref().map(|tool| {
                            ConfigValue::Map(optional_entries([(
                                "weight",
                                opt_floats(&tool.weight),
                            )]))
                        }),
                    ),
                    (
                        "target_cspace_dist_cfg",
                        convergence.target_cspace_dist_cfg.as_ref().map(|dist| {
                            ConfigValue::Map(optional_entries([("weight", opt_float(dist.weight))]))
                        }),
                    ),
                    (
                        "start_cspace_dist_cfg",
                        convergence.start_cspace_dist_cfg.as_ref().map(|dist| {
                            ConfigValue::Map(optional_entries([("weight", opt_float(dist.weight))]))
                        }),
                    ),
                ]))
            }),
        ),
    ]))
}

fn optimizer_value(optimizer: &OptimizerCfg) -> ConfigValue {
    let mut entries = vec![(
        "solver_type".to_owned(),
        ConfigValue::String(optimizer.solver_type.name().to_owned()),
    )];
    match &optimizer.settings {
        OptimizerSettings::Lbfgs(settings) => {
            entries.extend(optional_entries([
                ("solver_name", opt_string(settings.solver_name.as_ref())),
                ("cost_convergence", opt_float(settings.cost_convergence)),
                (
                    "cost_delta_threshold",
                    opt_float(settings.cost_delta_threshold),
                ),
                (
                    "cost_relative_threshold",
                    opt_float(settings.cost_relative_threshold),
                ),
                (
                    "convergence_iteration",
                    opt_int(settings.convergence_iteration),
                ),
                ("convergence_ratio", opt_float(settings.convergence_ratio)),
                ("epsilon", opt_float(settings.epsilon)),
                ("fixed_iters", opt_bool(settings.fixed_iters)),
                ("minum_iters", opt_int(settings.minum_iters)),
                ("history", opt_int(settings.history)),
                ("inner_iters", opt_int(settings.inner_iters)),
                ("line_search_scale", opt_floats(&settings.line_search_scale)),
                (
                    "line_search_type",
                    opt_string(settings.line_search_type.as_ref()),
                ),
                ("num_iters", opt_int(settings.num_iters)),
                ("num_problems", opt_int(settings.num_problems)),
                ("stable_mode", opt_bool(settings.stable_mode)),
                ("step_scale", opt_float(settings.step_scale)),
                ("store_debug", opt_bool(settings.store_debug)),
                ("sync_cuda_time", opt_bool(settings.sync_cuda_time)),
                (
                    "use_cuda_kernel_line_search",
                    opt_bool(settings.use_cuda_kernel_line_search),
                ),
                (
                    "use_cuda_kernel_shared_buffers",
                    opt_bool(settings.use_cuda_kernel_shared_buffers),
                ),
                ("use_cuda_kernel", opt_bool(settings.use_cuda_kernel)),
                (
                    "use_cuda_kernel_update_best",
                    opt_bool(settings.use_cuda_kernel_update_best),
                ),
                ("use_coo_sparse", opt_bool(settings.use_coo_sparse)),
                (
                    "use_cuda_line_search_kernel",
                    opt_bool(settings.use_cuda_line_search_kernel),
                ),
                (
                    "use_cuda_update_best_kernel",
                    opt_bool(settings.use_cuda_update_best_kernel),
                ),
                (
                    "use_shared_buffers_kernel",
                    opt_bool(settings.use_shared_buffers_kernel),
                ),
                ("return_best_action", opt_bool(settings.return_best_action)),
                ("initial_step_scale", opt_float(settings.initial_step_scale)),
                ("last_best", opt_int(settings.last_best)),
                (
                    "line_search_backtracking",
                    opt_bool(settings.line_search_backtracking),
                ),
                (
                    "line_search_wolfe_c_1",
                    opt_float(settings.line_search_wolfe_c_1),
                ),
                (
                    "line_search_wolfe_c_2",
                    opt_float(settings.line_search_wolfe_c_2),
                ),
                (
                    "use_geometric_scaling",
                    opt_bool(settings.use_geometric_scaling),
                ),
            ]));
        }
        OptimizerSettings::Mppi(settings) => {
            entries.extend(optional_entries([
                ("solver_name", opt_string(settings.solver_name.as_ref())),
                ("gamma", opt_float(settings.gamma)),
                ("init_cov", opt_float(settings.init_cov)),
                ("kappa", opt_float(settings.kappa)),
                ("beta", opt_float(settings.beta)),
                ("step_size_cov", opt_float(settings.step_size_cov)),
                ("step_size_mean", opt_float(settings.step_size_mean)),
                ("num_iters", opt_int(settings.num_iters)),
                ("inner_iters", opt_int(settings.inner_iters)),
                ("num_problems", opt_int(settings.num_problems)),
                ("null_act_frac", opt_float(settings.null_act_frac)),
                ("num_particles", opt_int(settings.num_particles)),
                ("random_mean", opt_bool(settings.random_mean)),
                ("sample_mode", opt_string(settings.sample_mode.as_ref())),
                (
                    "sample_params",
                    settings.sample_params.as_ref().map(|sampler| {
                        ConfigValue::Map(optional_entries([
                            ("filter_coeffs", opt_floats(&sampler.filter_coeffs)),
                            ("fixed_samples", opt_bool(sampler.fixed_samples)),
                            ("n_knots", opt_int(sampler.n_knots)),
                            (
                                "sample_ratio",
                                sampler.sample_ratio.as_ref().map(|ratio| {
                                    ConfigValue::Map(optional_entries([
                                        ("halton", opt_float(ratio.halton)),
                                        ("halton-knot", opt_float(ratio.halton_knot)),
                                        ("random", opt_float(ratio.random)),
                                        ("random-knot", opt_float(ratio.random_knot)),
                                        ("stomp", opt_float(ratio.stomp)),
                                    ]))
                                }),
                            ),
                            ("seed", opt_int(sampler.seed)),
                        ]))
                    }),
                ),
                ("sample_per_problem", opt_bool(settings.sample_per_problem)),
                ("seed", opt_int(settings.seed)),
                ("squash_fn", opt_string(settings.squash_fn.as_ref())),
                ("store_debug", opt_bool(settings.store_debug)),
                ("sync_cuda_time", opt_bool(settings.sync_cuda_time)),
                ("update_cov", opt_bool(settings.update_cov)),
                ("use_coo_sparse", opt_bool(settings.use_coo_sparse)),
            ]));
        }
    }
    ConfigValue::Map(entries)
}

fn graph_planner_value(graph: &GraphPlannerCfg) -> ConfigValue {
    ConfigValue::Map(optional_entries([
        ("max_nodes", opt_int(graph.max_nodes)),
        ("neighbors_per_node", opt_int(graph.neighbors_per_node)),
        (
            "new_nodes_per_iteration",
            opt_int(graph.new_nodes_per_iteration),
        ),
        (
            "max_path_finding_iterations",
            opt_int(graph.max_path_finding_iterations),
        ),
        (
            "min_finetune_iterations",
            opt_int(graph.min_finetune_iterations),
        ),
        (
            "use_default_position_heuristic",
            opt_bool(graph.use_default_position_heuristic),
        ),
        ("exploration_radius", opt_float(graph.exploration_radius)),
        (
            "exploration_radius_growth_factor",
            opt_float(graph.exploration_radius_growth_factor),
        ),
        ("sampler_buffer_size", opt_int(graph.sampler_buffer_size)),
        (
            "connect_terminal_nodes_with_nearest",
            opt_bool(graph.connect_terminal_nodes_with_nearest),
        ),
        (
            "ellipsoid_projection_method",
            opt_string(graph.ellipsoid_projection_method.as_ref()),
        ),
        (
            "neighbors_per_node_growth_factor",
            opt_float(graph.neighbors_per_node_growth_factor),
        ),
        (
            "new_nodes_per_iteration_growth_factor",
            opt_float(graph.new_nodes_per_iteration_growth_factor),
        ),
    ]))
}

fn graph_planner_resources_value(resources: &GraphPlannerResourcesCfg) -> ConfigValue {
    ConfigValue::Map(optional_entries([
        ("steer_buffer_size", opt_int(resources.steer_buffer_size)),
        (
            "cspace_similarity_threshold",
            opt_float(resources.cspace_similarity_threshold),
        ),
        (
            "sample_rejection_ratio",
            opt_int(resources.sample_rejection_ratio),
        ),
        (
            "feasibility_buffer_size",
            opt_int(resources.feasibility_buffer_size),
        ),
        ("sampler_seed", opt_int(resources.sampler_seed)),
    ]))
}

fn transition_model_value(model: &TransitionModelCfg) -> ConfigValue {
    ConfigValue::Map(optional_entries([
        ("control_space", opt_string(model.control_space.as_ref())),
        (
            "dt_traj_params",
            model.dt_traj_params.as_ref().map(|params| {
                ConfigValue::Map(optional_entries([
                    ("base_dt", opt_float(params.base_dt)),
                    ("base_ratio", opt_float(params.base_ratio)),
                    ("max_dt", opt_float(params.max_dt)),
                ]))
            }),
        ),
        ("horizon", opt_int(model.horizon)),
        ("interpolation_steps", opt_int(model.interpolation_steps)),
        ("n_knots", opt_int(model.n_knots)),
        (
            "state_filter_cfg",
            model.state_filter_cfg.as_ref().map(|filter| {
                ConfigValue::Map(optional_entries([
                    ("enable", opt_bool(filter.enable)),
                    (
                        "filter_coeff",
                        filter.filter_coeff.as_ref().map(|coeff| {
                            ConfigValue::Map(optional_entries([
                                ("position", opt_float(coeff.position)),
                                ("velocity", opt_float(coeff.velocity)),
                                ("acceleration", opt_float(coeff.acceleration)),
                            ]))
                        }),
                    ),
                ]))
            }),
        ),
        ("teleport_mode", opt_bool(model.teleport_mode)),
        ("vel_scale", opt_float(model.vel_scale)),
        (
            "return_full_act_buffer",
            opt_bool(model.return_full_act_buffer),
        ),
    ]))
}

fn scene_collision_checker_value(checker: &SceneCollisionCheckerCfg) -> ConfigValue {
    ConfigValue::Map(optional_entries([
        ("checker_type", opt_string(checker.checker_type.as_ref())),
        ("max_distance", opt_float(checker.max_distance)),
    ]))
}
