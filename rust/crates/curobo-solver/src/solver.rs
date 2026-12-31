// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construct-once inverse-kinematics solver.

use std::collections::BTreeMap;
use std::path::Path;

use curobo_collision::{LinkInertial, Scene};
use curobo_core::{Mat3, Vec3};
use curobo_cost::{
    CostOutput, SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost, SelfCollisionCostCfg,
    ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria, ToolPoseOutput, ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
};
use curobo_kinematics::{Kinematics, KinematicsState, KinematicsWorkspace};
use curobo_model::{CuroboJointType, KinematicsModel};
use curobo_optim::{
    Lbfgs, LbfgsConfig, LbfgsWorkspace, LevenbergMarquardt, LineSearchConfig, LineSearchStrategy,
    LmConfig, LmWorkspace, OptimError, SeedInput, SeedManager, SeedWindow,
};
use curobo_types::{GoalToolPose, JointState, Tensor};

use crate::config::IkSolverCfg;
use crate::error::IkError;
use crate::objective::CollisionAwareObjective;
use crate::objective::Frame;
use crate::residual::{PoseContext, PoseResidual};
use crate::result::IkResult;

const RANK_PENALTY: f32 = 1.0e16;
const POSE_TOLERANCE_DEADBAND: f32 = 1.0e-8;

/// Partial or complete link-inertial replacement: `(link, mass, com, inertia)`.
pub type LinkInertialUpdate = (String, Option<f32>, Option<[f32; 3]>, Option<[f32; 6]>);

pub(crate) struct CandidateMetrics {
    position_error: f32,
    rotation_error: f32,
    collision_cost: f32,
    goalset_index: Vec<i32>,
    feasible: bool,
    success: bool,
    rank: f32,
}

impl CandidateMetrics {
    fn empty(links: usize) -> Self {
        Self {
            position_error: 0.0,
            rotation_error: 0.0,
            collision_cost: 0.0,
            goalset_index: vec![0; links],
            feasible: false,
            success: false,
            rank: f32::INFINITY,
        }
    }
}

pub(crate) struct PoseWorkspace {
    pub(crate) joint_state: JointState,
    pub(crate) state: KinematicsState,
    pub(crate) kinematics: KinematicsWorkspace,
    pub(crate) tool_output: ToolPoseOutput,
    pub(crate) scene_output: CostOutput,
    pub(crate) self_output: CostOutput,
    pub(crate) targets: Vec<f32>,
    pub(crate) steps: Vec<usize>,
    pub(crate) idxs_goal: Vec<usize>,
    pub(crate) frames: Vec<Frame>,
}

pub(crate) struct IkWorkspace {
    pub(crate) pose: PoseWorkspace,
    pub(crate) seed_scratch: Vec<f32>,
    pub(crate) candidates: Vec<f32>,
    pub(crate) metrics: Vec<CandidateMetrics>,
}

struct ResultLayout<'a> {
    joint_names: &'a [String],
    batch_size: usize,
    num_seeds: usize,
    return_seeds: usize,
    num_links: usize,
    dof: usize,
    seed_window: SeedWindow,
    lbfgs_candidates: usize,
}

struct SolveContext<'a, 'b> {
    kinematics: &'a Kinematics,
    pose_cost: &'a ToolPoseCost,
    seed_pose_cost: &'a ToolPoseCost,
    goals: &'a GoalToolPose,
    cfg: &'a IkSolverCfg,
    lower: &'a [f32],
    upper: &'a [f32],
    seed_lower: &'a [f32],
    seed_upper: &'a [f32],
    current: Option<&'a [f32]>,
    scene: Option<&'a Scene>,
    sphere_columns: &'a [Vec<(usize, usize)>],
    joint_position_tracking: bool,
    scene_collision: &'b mut SceneCollisionCost,
    self_collision: Option<&'b mut SelfCollisionCost>,
}

/// One reusable inverse-kinematics solver for a fixed robot model.
///
/// The solver owns its kinematics, cost terms, collision queries, optimizers,
/// and seed window. Reuse it across requests and update the world with
/// [`IkSolver::update_world`]; a motion planner owns one instance and calls
/// [`IkSolver::solve_pose`] instead of constructing another solver.
pub struct IkSolver {
    cfg: IkSolverCfg,
    kinematics: Kinematics,
    pose_cost: ToolPoseCost,
    seed_pose_cost: ToolPoseCost,
    seed_manager: SeedManager,
    attempt: usize,
    lower: Vec<f32>,
    upper: Vec<f32>,
    seed_lower: Vec<f32>,
    seed_upper: Vec<f32>,
    lm: LevenbergMarquardt,
    lbfgs: Lbfgs,
    line_search: LineSearchStrategy,
    scene: Option<Scene>,
    scene_collision: SceneCollisionCost,
    self_collision: Option<SelfCollisionCost>,
    sphere_columns: Vec<Vec<(usize, usize)>>,
    tool_criteria: Vec<ToolPoseCriteria>,
    relative_criteria: BTreeMap<String, ToolRelativeTransformCriteria>,
    velocity_limit_criteria: BTreeMap<String, ToolVelocityLimitCriteria>,
    link_inertials: BTreeMap<String, LinkInertial>,
    joint_position_tracking: bool,
    sample_offset: usize,
    last_result: Option<IkResult>,
    workspace: IkWorkspace,
    lm_workspace: LmWorkspace,
    lbfgs_workspace: LbfgsWorkspace,
    current: Vec<f32>,
    position: Vec<f32>,
}

impl IkSolver {
    /// Build a solver around a kinematics pass.
    ///
    /// # Errors
    ///
    /// Returns [`IkError::InvalidConfig`] for an invalid configuration, the cost
    /// and collision configuration failures, and [`IkError::InvalidInput`] when
    /// the model has no active joint or an empty joint range.
    pub fn new(kinematics: Kinematics, cfg: IkSolverCfg) -> Result<Self, IkError> {
        cfg.validate()?;
        let dof = kinematics.dof();
        let link_count = kinematics.tool_frames().len();
        let sphere_count = kinematics.num_spheres();
        if dof == 0 {
            return Err(IkError::input(
                "robot model",
                "needs at least one active joint",
            ));
        }
        let model = kinematics.model();
        let mut lower = Vec::with_capacity(dof);
        let mut upper = Vec::with_capacity(dof);
        for (index, limit) in model.joint_limits().iter().enumerate() {
            if !limit.lower.is_finite() || !limit.upper.is_finite() || limit.lower >= limit.upper {
                return Err(IkError::input(
                    "joint limits",
                    format!("joint {index} needs a finite range with lower < upper"),
                ));
            }
            lower.push(limit.lower);
            upper.push(limit.upper);
        }
        // Python documents `joint_limit_margin` in radians. Shrinking by a
        // fraction of the joint range produced a different seed window for
        // every joint and changed the returned solution for current-state
        // seeded queries.
        let seed_lower: Vec<f32> = lower
            .iter()
            .map(|low| low + cfg.joint_limit_margin)
            .collect();
        let seed_upper: Vec<f32> = upper
            .iter()
            .map(|high| high - cfg.joint_limit_margin)
            .collect();

        let tool_frames = kinematics.tool_frames().to_vec();
        let criteria =
            vec![
                ToolPoseCriteria::default()
                    .with_tolerance([POSE_TOLERANCE_DEADBAND; 2], [POSE_TOLERANCE_DEADBAND; 2],);
                tool_frames.len()
            ];
        let pose_cost = ToolPoseCost::new(ToolPoseCostCfg::new(
            &cfg.pose_weight,
            tool_frames.clone(),
            criteria.clone(),
        )?)?;
        let seed_pose_cost = ToolPoseCost::new(ToolPoseCostCfg::new(
            &cfg.seed_pose_weight,
            tool_frames,
            criteria.clone(),
        )?)?;
        let scene_collision = SceneCollisionCost::new(SceneCollisionCostCfg::new(
            &[cfg.scene_collision_weight],
            cfg.collision_activation_distance,
        )?)?;
        let self_collision = if cfg.self_collision_check {
            Some(SelfCollisionCost::new(
                model,
                SelfCollisionCostCfg::new(&[cfg.self_collision_weight], 1)?,
            )?)
        } else {
            None
        };
        let seed_manager = SeedManager::new(dof, &seed_lower, &seed_upper, cfg.random_seed)?;
        let lm = LevenbergMarquardt::new(LmConfig {
            max_iters: cfg.lm_iterations,
            ..LmConfig::default()
        })?;
        let lbfgs = Lbfgs::new(
            LbfgsConfig {
                max_iters: cfg.lbfgs_iterations,
                history: 8,
                ..LbfgsConfig::default()
            },
            dof,
        )?;
        let line_search = LineSearchStrategy::new(LineSearchConfig {
            backtrack_rounds: 2,
            ..LineSearchConfig::default()
        })?;
        let sphere_columns = sphere_joint_columns(model);
        let link_inertials: BTreeMap<String, LinkInertial> = kinematics
            .model()
            .links()
            .iter()
            .map(|link| {
                (
                    link.name.clone(),
                    LinkInertial {
                        mass: link.mass,
                        center_of_mass: link.com,
                        inertia: link.inertia,
                    },
                )
            })
            .collect();
        let probe_budget = line_search.probe_budget();
        let workspace = IkWorkspace {
            pose: PoseWorkspace {
                joint_state: JointState::zeros(&[1, 1, dof], None)?,
                state: kinematics.allocate_state(1, 1)?,
                kinematics: KinematicsWorkspace::new(&kinematics),
                tool_output: ToolPoseOutput::zeros(1, 1, link_count)?,
                scene_output: CostOutput::zeros(&[1, 1], &[1, 1, sphere_count, 4])?,
                self_output: CostOutput::zeros(&[1, 1], &[1, 1, sphere_count, 4])?,
                targets: vec![0.0; link_count * 7],
                steps: vec![1],
                idxs_goal: vec![0],
                frames: vec![
                    Frame {
                        rotation: Mat3::IDENTITY,
                        translation: Vec3::ZERO,
                    };
                    kinematics.model().links().len()
                ],
            },
            seed_scratch: vec![0.0; dof],
            candidates: vec![0.0; dof * cfg.num_seeds],
            metrics: (0..cfg.num_seeds)
                .map(|_| CandidateMetrics {
                    position_error: 0.0,
                    rotation_error: 0.0,
                    collision_cost: 0.0,
                    goalset_index: vec![0; link_count],
                    feasible: false,
                    success: false,
                    rank: f32::INFINITY,
                })
                .collect(),
        };
        Ok(Self {
            cfg,
            kinematics,
            pose_cost,
            seed_pose_cost,
            seed_manager,
            attempt: 0,
            lower,
            upper,
            seed_lower,
            seed_upper,
            lm,
            lbfgs,
            line_search,
            scene: None,
            scene_collision,
            self_collision,
            sphere_columns,
            tool_criteria: criteria,
            relative_criteria: BTreeMap::new(),
            velocity_limit_criteria: BTreeMap::new(),
            link_inertials,
            joint_position_tracking: true,
            sample_offset: 0,
            last_result: None,
            workspace,
            lm_workspace: LmWorkspace::new(dof, 6 * link_count + dof)?,
            lbfgs_workspace: LbfgsWorkspace::new(dof, 8, dof, probe_budget)?,
            current: vec![0.0; dof],
            position: vec![0.0; dof],
        })
    }

    /// Load a robot YAML and build a solver around its kinematics.
    ///
    /// # Errors
    ///
    /// Returns the [`KinematicsModel::from_robot_file`] failures and every
    /// [`IkSolver::new`] failure.
    pub fn from_robot_file(
        robot_yaml: impl AsRef<Path>,
        assets_root: impl AsRef<Path>,
        cfg: IkSolverCfg,
    ) -> Result<Self, IkError> {
        let model = KinematicsModel::from_robot_file(robot_yaml, assets_root)?;
        Self::new(Kinematics::new(model), cfg)
    }

    /// The kinematics pass this solver evaluates.
    pub fn kinematics(&self) -> &Kinematics {
        &self.kinematics
    }

    /// The configuration this solver was built with.
    pub fn cfg(&self) -> &IkSolverCfg {
        &self.cfg
    }

    /// Active joint names in solution order.
    pub fn joint_names(&self) -> &[String] {
        self.kinematics.joint_names()
    }

    /// Controlled tool frames in goal-link order.
    pub fn tool_frames(&self) -> &[String] {
        self.kinematics.tool_frames()
    }

    /// Replace the collision scene, keeping the query buffers and seed state.
    ///
    /// `update_world` follows the Python `IKSolver.update_world`: the whole scene
    /// is replaced, so include every obstacle that should remain active.
    pub fn update_world(&mut self, scene: Scene) {
        self.scene = Some(scene);
    }

    /// The active collision scene, when one was installed.
    pub fn scene(&self) -> Option<&Scene> {
        self.scene.as_ref()
    }

    /// Rewind the seed window so the next solve replays the first window.
    pub fn reset_seed(&mut self) {
        self.seed_manager.reset_seed();
        self.attempt = 0;
        self.sample_offset = 0;
    }

    /// Clear cached shape state; this CPU backend keeps no per-shape cache.
    pub fn reset_shape(&mut self) {
        self.last_result = None;
    }

    /// Reset graph replay state; the CPU reference path has no CUDA graph to reset.
    pub fn reset_cuda_graph(&mut self) {}

    /// Release cached solve state held by the wrapper-backed solver.
    pub fn destroy(&mut self) {
        self.scene = None;
        self.last_result = None;
    }

    /// Number of optimization problems (`batch * num_seeds`) in the last solve.
    pub fn problem_batch_size(&self) -> usize {
        self.last_result
            .as_ref()
            .map_or(0, |result| result.batch_size() * result.num_seeds())
    }

    /// Solve tool-pose goals, returning the best `return_seeds` rows per problem.
    ///
    /// `current_state` is used for the current-configuration seed and for the
    /// c-space ranking term. `seed_config` holds caller seeds as
    /// `[batch, seeds, dof]` (or the transposed layout the seed manager accepts);
    /// when absent, the current state (one seed) or the seed window fills them.
    ///
    /// Velocity-aware IK (`optimization_dt`) is not part of this solver: only the
    /// position of `current_state` is read and its derivatives are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`IkError::UnknownToolFrame`] when a goal frame is not a model tool
    /// frame, the batch and goal-set capacity failures, and a typed error for a
    /// malformed current state or seed input. An unreachable target is not an
    /// error; it is a result whose `success` flags are `false`.
    pub fn solve_pose(
        &mut self,
        goal_tool_poses: &GoalToolPose,
        current_state: Option<&JointState>,
        seed_config: Option<&SeedInput>,
        return_seeds: usize,
    ) -> Result<IkResult, IkError> {
        self.solve_pose_impl(
            goal_tool_poses,
            current_state,
            seed_config,
            return_seeds,
            true,
        )
    }

    /// Solve tool-pose goals with control over the collision-aware stage.
    ///
    /// `run_optimizer = false` returns after the Levenberg-Marquardt seed stage,
    /// matching the Python `IKSolver.solve_pose(run_optimizer=False)` path.
    pub fn solve_pose_with_optimizer(
        &mut self,
        goal_tool_poses: &GoalToolPose,
        current_state: Option<&JointState>,
        seed_config: Option<&SeedInput>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> Result<IkResult, IkError> {
        self.solve_pose_impl(
            goal_tool_poses,
            current_state,
            seed_config,
            return_seeds,
            run_optimizer,
        )
    }

    fn solve_pose_impl(
        &mut self,
        goal_tool_poses: &GoalToolPose,
        current_state: Option<&JointState>,
        seed_config: Option<&SeedInput>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> Result<IkResult, IkError> {
        if return_seeds == 0 {
            return Err(IkError::input("return_seeds", "must be at least 1"));
        }
        let goals = self.reordered_goals(goal_tool_poses)?;
        let batch = goals.batch_size();
        if batch > self.cfg.max_batch_size {
            return Err(IkError::BatchTooLarge {
                batch,
                max: self.cfg.max_batch_size,
            });
        }
        if goals.num_goalset() > self.cfg.max_goalset {
            return Err(IkError::GoalsetTooLarge {
                goalset: goals.num_goalset(),
                max: self.cfg.max_goalset,
            });
        }
        if goals.horizon() != 1 {
            return Err(IkError::input(
                "goal horizon",
                "IK solves one static pose per problem and needs horizon 1",
            ));
        }
        let dof = self.kinematics.dof();
        let num_seeds = self.cfg.num_seeds.max(return_seeds);
        let current = self.prepare_current(current_state, batch)?;
        let owned_seeds = match (&current, seed_config) {
            (Some(data), None) => Some(SeedInput::batch_major(data.clone(), batch, 1, dof)?),
            _ => None,
        };
        let provided = seed_config.or(owned_seeds.as_ref());
        let (mut candidates, seed_window) = self.prepare_seeds(batch, num_seeds, provided)?;

        let mut metrics: Vec<CandidateMetrics> = (0..batch * num_seeds)
            .map(|_| CandidateMetrics::empty(self.kinematics.tool_frames().len()))
            .collect();
        let mut lbfgs_candidates = 0usize;
        {
            let mut context = SolveContext {
                kinematics: &self.kinematics,
                pose_cost: &self.pose_cost,
                seed_pose_cost: &self.seed_pose_cost,
                goals: &goals,
                cfg: &self.cfg,
                lower: &self.lower,
                upper: &self.upper,
                seed_lower: &self.seed_lower,
                seed_upper: &self.seed_upper,
                current: current.as_deref(),
                scene: self.scene.as_ref(),
                sphere_columns: &self.sphere_columns,
                joint_position_tracking: self.joint_position_tracking,
                scene_collision: &mut self.scene_collision,
                self_collision: self.self_collision.as_mut(),
            };
            context.run_seed_stage(
                &mut self.workspace.pose,
                &mut self.lm_workspace,
                &mut self.position,
                &mut self.lm,
                &mut candidates,
                num_seeds,
            )?;
            context.collect_metrics(
                &mut self.workspace.pose,
                &candidates,
                batch,
                num_seeds,
                &mut metrics,
            )?;
            let solved = (0..batch)
                .filter(|problem| {
                    (0..num_seeds).any(|seed| metrics[problem * num_seeds + seed].success)
                })
                .count();
            let exit_early = !run_optimizer
                || (self.cfg.exit_early
                    && solved as f32 / batch as f32 >= self.cfg.exit_early_batch_success_threshold);
            if !exit_early {
                lbfgs_candidates = context.run_collision_stage(
                    &mut self.workspace.pose,
                    &mut self.lbfgs_workspace,
                    &mut self.position,
                    &mut self.lbfgs,
                    &mut self.line_search,
                    &mut candidates,
                    num_seeds,
                )?;
                context.collect_metrics(
                    &mut self.workspace.pose,
                    &candidates,
                    batch,
                    num_seeds,
                    &mut metrics,
                )?;
            }
        }

        let selection = select_rows(&metrics, batch, num_seeds, return_seeds);
        let layout = ResultLayout {
            joint_names: self.kinematics.joint_names(),
            batch_size: batch,
            num_seeds,
            return_seeds,
            num_links: self.kinematics.tool_frames().len(),
            dof,
            seed_window,
            lbfgs_candidates,
        };
        let result = build_result(&layout, &candidates, &metrics, &selection)?;
        self.last_result = Some(result.clone());
        Ok(result)
    }

    /// Solve one ordered tool-pose goal into a caller-owned configuration.
    ///
    /// The goal must use the model's tool-frame order, have batch/horizon one,
    /// and `out` must hold exactly one joint configuration. The solver reuses
    /// its own buffers; a goal needing frame reordering takes the allocating
    /// [`IkSolver::solve_pose`] path instead. The returned flag is the success
    /// of the selected seed.
    pub fn solve_pose_values(
        &mut self,
        goal: &GoalToolPose,
        current: Option<&JointState>,
        out: &mut [f32],
    ) -> Result<bool, IkError> {
        let dof = self.kinematics.dof();
        if out.len() != dof {
            return Err(IkError::input(
                "solution output",
                format!("needs {dof} joints, found {}", out.len()),
            ));
        }
        let goal_shape = goal.position().shape();
        let ordered = goal.tool_frames() == self.kinematics.tool_frames()
            && goal_shape.len() == 5
            && goal_shape[0] == 1
            && goal_shape[1] == 1;
        let current_state = match current {
            Some(state)
                if state
                    .joint_names()
                    .is_none_or(|names| names == self.kinematics.joint_names())
                    && state.position().data().len() == dof =>
            {
                Some(state)
            }
            _ => None,
        };
        if !ordered || (current.is_some() && current_state.is_none()) {
            let result = self.solve_pose(goal, current, None, 1)?;
            let success = result.success().first().copied().unwrap_or(false);
            if success {
                out.copy_from_slice(&result.solution().data()[..dof]);
            }
            return Ok(success);
        }
        if let Some(state) = current_state {
            self.current.copy_from_slice(state.position().data());
        }
        let num_seeds = self.cfg.num_seeds.max(1);
        {
            let IkWorkspace {
                seed_scratch,
                candidates,
                ..
            } = &mut self.workspace;
            let provided = current_state.map(|_| self.current.as_slice());
            self.seed_manager.prepare_action_seeds_into(
                candidates,
                seed_scratch,
                1,
                num_seeds,
                provided,
            )?;
        }
        let current_slice = current_state.map(|_| self.current.as_slice());
        {
            let mut context = SolveContext {
                kinematics: &self.kinematics,
                pose_cost: &self.pose_cost,
                seed_pose_cost: &self.seed_pose_cost,
                goals: goal,
                cfg: &self.cfg,
                lower: &self.lower,
                upper: &self.upper,
                seed_lower: &self.seed_lower,
                seed_upper: &self.seed_upper,
                current: current_slice,
                scene: self.scene.as_ref(),
                sphere_columns: &self.sphere_columns,
                joint_position_tracking: self.joint_position_tracking,
                scene_collision: &mut self.scene_collision,
                self_collision: self.self_collision.as_mut(),
            };
            context.run_seed_stage(
                &mut self.workspace.pose,
                &mut self.lm_workspace,
                &mut self.position,
                &mut self.lm,
                &mut self.workspace.candidates,
                num_seeds,
            )?;
            context.collect_metrics(
                &mut self.workspace.pose,
                &self.workspace.candidates,
                1,
                num_seeds,
                &mut self.workspace.metrics,
            )?;
            // Use the same early-exit policy as `solve_pose`. The previous
            // hard-coded `false` always ran L-BFGS and could replace a valid
            // seed-stage solution with a different (or failed) candidate.
            let solved = (0..num_seeds)
                .filter(|seed| self.workspace.metrics[*seed].success)
                .count();
            let exit_early =
                self.cfg.exit_early && solved as f32 >= self.cfg.exit_early_batch_success_threshold;
            if !exit_early {
                context.run_collision_stage(
                    &mut self.workspace.pose,
                    &mut self.lbfgs_workspace,
                    &mut self.position,
                    &mut self.lbfgs,
                    &mut self.line_search,
                    &mut self.workspace.candidates,
                    num_seeds,
                )?;
            }
            context.collect_metrics(
                &mut self.workspace.pose,
                &self.workspace.candidates,
                1,
                num_seeds,
                &mut self.workspace.metrics,
            )?;
        }
        let mut best_rank = f32::INFINITY;
        let mut best_seed = None;
        for seed in 0..num_seeds {
            let metric = &self.workspace.metrics[seed];
            if metric.success && metric.rank < best_rank {
                best_rank = metric.rank;
                best_seed = Some(seed);
            }
        }
        let Some(seed) = best_seed else {
            return Ok(false);
        };
        let base = seed * dof;
        out.copy_from_slice(&self.workspace.candidates[base..base + dof]);
        Ok(true)
    }

    /// Goal-set entry point; identical to [`IkSolver::solve_pose`].
    ///
    /// The Python `solve_goalset` defaults its seeds from the current state, which
    /// [`IkSolver::solve_pose`] already does when `seed_config` is absent.
    ///
    /// # Errors
    ///
    /// Returns the [`IkSolver::solve_pose`] failures.
    pub fn solve_goalset(
        &mut self,
        goal_tool_poses: &GoalToolPose,
        current_state: Option<&JointState>,
        seed_config: Option<&SeedInput>,
        return_seeds: usize,
    ) -> Result<IkResult, IkError> {
        self.solve_pose(goal_tool_poses, current_state, seed_config, return_seeds)
    }

    /// Goal-set entry point with control over the collision-aware stage.
    pub fn solve_goalset_with_optimizer(
        &mut self,
        goal_tool_poses: &GoalToolPose,
        current_state: Option<&JointState>,
        seed_config: Option<&SeedInput>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> Result<IkResult, IkError> {
        self.solve_pose_impl(
            goal_tool_poses,
            current_state,
            seed_config,
            return_seeds,
            run_optimizer,
        )
    }

    /// Replace tool-pose criteria for named frames without rebuilding the solver.
    ///
    /// The update is applied atomically: all frames and criteria are validated
    /// before the pose and seed-pose costs are rebuilt.
    pub fn update_tool_pose_criteria(
        &mut self,
        updates: &[(String, ToolPoseCriteria)],
    ) -> Result<(), IkError> {
        let mut criteria = self.tool_criteria.clone();
        for (frame, update) in updates {
            let index = self
                .kinematics
                .tool_frames()
                .iter()
                .position(|candidate| candidate == frame)
                .ok_or_else(|| {
                    IkError::input(
                        "tool_pose_criteria",
                        format!("unknown tool frame `{frame}`"),
                    )
                })?;
            update.validate()?;
            criteria[index] = update.clone();
        }
        self.rebuild_pose_costs(&criteria)
    }

    /// Enable or disable pose tracking on the named frames; `None` selects all.
    pub fn set_tool_pose_tracking(
        &mut self,
        frames: Option<&[String]>,
        enabled: bool,
    ) -> Result<(), IkError> {
        let enabled_criteria = ToolPoseCriteria::default()
            .with_tolerance([POSE_TOLERANCE_DEADBAND; 2], [POSE_TOLERANCE_DEADBAND; 2]);
        let disabled_criteria = ToolPoseCriteria::disabled();
        let mut criteria = self.tool_criteria.clone();
        let indices: Vec<usize> = match frames {
            None => (0..criteria.len()).collect(),
            Some(names) => {
                let mut indices = Vec::with_capacity(names.len());
                for name in names {
                    let index = self
                        .kinematics
                        .tool_frames()
                        .iter()
                        .position(|candidate| candidate == name)
                        .ok_or_else(|| {
                            IkError::input(
                                "tool_pose_tracking",
                                format!("unknown tool frame `{name}`"),
                            )
                        })?;
                    indices.push(index);
                }
                indices
            }
        };
        for index in indices {
            criteria[index] = if enabled {
                enabled_criteria.clone()
            } else {
                disabled_criteria.clone()
            };
        }
        self.rebuild_pose_costs(&criteria)
    }

    /// Whether the c-space distance-to-start ranking term is active.
    pub fn joint_position_tracking(&self) -> bool {
        self.joint_position_tracking
    }

    /// Enable joint-position tracking in seeding and ranking.
    pub fn enable_joint_position_tracking(&mut self) {
        self.joint_position_tracking = true;
    }

    /// Disable joint-position tracking in seeding and ranking.
    pub fn disable_joint_position_tracking(&mut self) {
        self.joint_position_tracking = false;
    }

    /// Replace relative-transform criteria for named tool frames.
    ///
    /// Criteria are validated and retained for rollout consumers; the static IK
    /// objective does not evaluate a relative-transform target.
    pub fn update_tool_relative_transform_criteria(
        &mut self,
        updates: &[(String, ToolRelativeTransformCriteria)],
    ) -> Result<(), IkError> {
        for (frame, criteria) in updates {
            if !self
                .kinematics
                .tool_frames()
                .iter()
                .any(|candidate| candidate == frame)
            {
                return Err(IkError::input(
                    "tool_relative_transform_criteria",
                    format!("unknown tool frame `{frame}`"),
                ));
            }
            criteria.validate()?;
        }
        for (frame, criteria) in updates {
            self.relative_criteria
                .insert(frame.clone(), criteria.clone());
        }
        Ok(())
    }

    /// Stored relative-transform criteria of a tool frame, when set.
    pub fn relative_criteria(&self, frame: &str) -> Option<&ToolRelativeTransformCriteria> {
        self.relative_criteria.get(frame)
    }

    /// Replace tool velocity-limit criteria for named tool frames.
    ///
    /// Criteria are validated and retained for rollout consumers; the static IK
    /// objective does not evaluate tool speed limits.
    pub fn update_tool_velocity_limit_criteria(
        &mut self,
        updates: &[(String, ToolVelocityLimitCriteria)],
    ) -> Result<(), IkError> {
        for (frame, criteria) in updates {
            if !self
                .kinematics
                .tool_frames()
                .iter()
                .any(|candidate| candidate == frame)
            {
                return Err(IkError::input(
                    "tool_velocity_limit_criteria",
                    format!("unknown tool frame `{frame}`"),
                ));
            }
            criteria.validate()?;
        }
        for (frame, criteria) in updates {
            self.velocity_limit_criteria
                .insert(frame.clone(), criteria.clone());
        }
        Ok(())
    }

    /// Stored tool velocity-limit criteria of a tool frame, when set.
    pub fn velocity_limit_criteria(&self, frame: &str) -> Option<&ToolVelocityLimitCriteria> {
        self.velocity_limit_criteria.get(frame)
    }

    /// Prepare action seeds `[batch * num_seeds, 1, dof]` from the seed manager.
    ///
    /// `current_state` is accepted for signature compatibility and ignored,
    /// matching the Python `SeedManager.prepare_action_seeds` behavior.
    pub fn prepare_action_seeds(
        &mut self,
        batch_size: usize,
        num_seeds: usize,
        seed_config: Option<&SeedInput>,
    ) -> Result<Tensor, IkError> {
        let seeds = self
            .seed_manager
            .prepare_action_seeds(batch_size, num_seeds, seed_config)?;
        Ok(Tensor::new(
            &[seeds.batch() * seeds.seeds(), 1, seeds.dim()],
            seeds.data().to_vec(),
        )?)
    }

    /// Sample feasible joint configurations `[n <= num_samples, dof]`.
    ///
    /// Candidates are drawn deterministically from the configured bounds and
    /// rejected when a joint is outside limits or a collision is active. The
    /// sample offset advances per call and rewinds with [`IkSolver::reset_seed`].
    pub fn sample_configs(
        &mut self,
        num_samples: usize,
        rejection_ratio: usize,
    ) -> Result<Tensor, IkError> {
        let dof = self.kinematics.dof();
        if num_samples == 0 {
            return Ok(Tensor::zeros(&[1, dof])?);
        }
        if rejection_ratio == 0 {
            return Err(IkError::input("rejection_ratio", "must be at least 1"));
        }
        let total = num_samples
            .checked_mul(rejection_ratio)
            .ok_or_else(|| IkError::input("num_samples", "requested sample count overflows"))?;
        let sampler = self.seed_manager.sampler().clone();
        let mut selected = Vec::with_capacity(num_samples * dof);
        let mut sample = vec![0.0f32; dof];
        let mut consumed = 0usize;
        for step in 0..total {
            consumed = step + 1;
            sampler.uniform_into(self.sample_offset.wrapping_add(step), &mut sample);
            for (joint, value) in sample.iter_mut().enumerate() {
                *value = self.lower[joint] + *value * (self.upper[joint] - self.lower[joint]);
            }
            if self.is_feasible_sample(&sample)? {
                selected.extend_from_slice(&sample);
                if selected.len() == num_samples * dof {
                    break;
                }
            }
        }
        self.sample_offset = self.sample_offset.wrapping_add(consumed);
        let rows = selected.len() / dof;
        Ok(Tensor::new(&[rows, dof], selected)?)
    }

    /// Registered link inertial of the model.
    pub fn link_inertial(&self, link: &str) -> Option<&LinkInertial> {
        self.link_inertials.get(link)
    }

    /// Replace one link's mass, center of mass, and inertia selectively.
    pub fn update_link_inertial(
        &mut self,
        link: &str,
        mass: Option<f32>,
        com: Option<[f32; 3]>,
        inertia: Option<[f32; 6]>,
    ) -> Result<(), IkError> {
        if self.kinematics.model().link_index(link).is_none() {
            return Err(IkError::input(
                "update_link_inertial",
                format!("unknown link `{link}`"),
            ));
        }
        if mass.is_none() && com.is_none() && inertia.is_none() {
            return Err(IkError::input(
                "update_link_inertial",
                "at least one of mass, com, or inertia is required",
            ));
        }
        let current = self.link_inertials.get(link).copied().ok_or_else(|| {
            IkError::input(
                "update_link_inertial",
                format!("no inertial state for link `{link}`"),
            )
        })?;
        let updated = apply_inertial_update(current, mass, com, inertia)?;
        self.link_inertials.insert(link.to_owned(), updated);
        Ok(())
    }

    /// Replace several link inertials atomically.
    pub fn update_links_inertial(&mut self, updates: &[LinkInertialUpdate]) -> Result<(), IkError> {
        if updates.is_empty() {
            return Err(IkError::input(
                "update_links_inertial",
                "link_properties cannot be empty",
            ));
        }
        let mut pending = Vec::with_capacity(updates.len());
        for (link, mass, com, inertia) in updates {
            if self.kinematics.model().link_index(link).is_none() {
                return Err(IkError::input(
                    "update_links_inertial",
                    format!("unknown link `{link}`"),
                ));
            }
            if mass.is_none() && com.is_none() && inertia.is_none() {
                return Err(IkError::input(
                    "update_links_inertial",
                    format!("no properties specified for link `{link}`"),
                ));
            }
            let current = self.link_inertials.get(link).copied().ok_or_else(|| {
                IkError::input(
                    "update_links_inertial",
                    format!("no inertial state for link `{link}`"),
                )
            })?;
            let updated = apply_inertial_update(current, *mass, *com, *inertia)?;
            pending.push((link.clone(), updated));
        }
        for (link, inertial) in pending {
            self.link_inertials.insert(link, inertial);
        }
        Ok(())
    }

    fn rebuild_pose_costs(&mut self, criteria: &[ToolPoseCriteria]) -> Result<(), IkError> {
        let current = self.pose_cost.cfg();
        let pose_cfg = ToolPoseCostCfg {
            base: current.base.clone(),
            tool_frames: current.tool_frames.clone(),
            criteria: criteria.to_vec(),
        };
        let next_pose = ToolPoseCost::new(pose_cfg)?;
        let seed_current = self.seed_pose_cost.cfg();
        let seed_cfg = ToolPoseCostCfg {
            base: seed_current.base.clone(),
            tool_frames: seed_current.tool_frames.clone(),
            criteria: criteria.to_vec(),
        };
        let next_seed = ToolPoseCost::new(seed_cfg)?;
        self.pose_cost = next_pose;
        self.seed_pose_cost = next_seed;
        self.tool_criteria = criteria.to_vec();
        Ok(())
    }

    fn is_feasible_sample(&mut self, position: &[f32]) -> Result<bool, IkError> {
        if position
            .iter()
            .enumerate()
            .any(|(joint, value)| *value < self.lower[joint] || *value > self.upper[joint])
        {
            return Ok(false);
        }
        let Self {
            kinematics,
            scene,
            scene_collision,
            self_collision,
            workspace,
            ..
        } = self;
        let pose = &mut workspace.pose;
        pose.joint_state
            .position_mut()
            .data_mut()
            .copy_from_slice(position);
        kinematics.forward_into(&mut pose.state, &mut pose.kinematics, &pose.joint_state)?;
        if let Some(scene) = scene.as_ref() {
            scene_collision.forward_into(
                &mut pose.scene_output,
                scene,
                pose.state.robot_spheres(),
                None,
            )?;
            if pose.scene_output.value.data()[0] > 0.0 {
                return Ok(false);
            }
        }
        if let Some(collision) = self_collision.as_mut() {
            collision.forward_into(&mut pose.self_output, pose.state.robot_spheres())?;
            if pose.self_output.value.data()[0] > 0.0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Distinct configurations of the last result after rounding each joint.
    ///
    /// # Errors
    ///
    /// Returns [`IkError::InvalidInput`] before the first solve or for a
    /// `roundoff_decimals` outside `0..=6`.
    pub fn get_unique_solution(&self, roundoff_decimals: i32) -> Result<Tensor, IkError> {
        let result = self
            .last_result
            .as_ref()
            .ok_or_else(|| IkError::input("get_unique_solution", "no solve has been run yet"))?;
        result.unique_solutions(roundoff_decimals)
    }

    /// Extend a result's solutions with the model's locked joints.
    ///
    /// The returned state is in active-joint order followed by the locked joints,
    /// matching [`KinematicsModel::non_fixed_joint_names`].
    ///
    /// # Errors
    ///
    /// Returns [`IkError::Type`] or [`IkError::StateOps`] when the locked-joint
    /// state cannot be appended.
    pub fn full_joint_solution(&self, result: &IkResult) -> Result<JointState, IkError> {
        let solution = result.solution_joint_state();
        let locked = self.kinematics.model().locked_joints();
        if locked.is_empty() {
            return Ok(solution);
        }
        let shape = solution.position().shape().to_vec();
        let dof = *shape.last().ok_or_else(|| {
            IkError::input("full_joint_solution", "solution has no joint dimension")
        })?;
        let rows = solution.position().data().len() / dof;
        let source = solution.position().data();
        let mut values = Vec::with_capacity(rows * (dof + locked.len()));
        for row in 0..rows {
            values.extend_from_slice(&source[row * dof..(row + 1) * dof]);
            values.extend(locked.iter().map(|joint| joint.value));
        }
        let mut full_shape = shape;
        *full_shape
            .last_mut()
            .expect("a solution tensor has at least one axis") += locked.len();
        let mut names = solution
            .joint_names()
            .map(|names| names.to_vec())
            .unwrap_or_default();
        names.extend(locked.iter().map(|joint| joint.name.clone()));
        Ok(JointState::from_position(
            Tensor::new(&full_shape, values)?,
            Some(names),
        )?)
    }

    fn reordered_goals(&self, goal_tool_poses: &GoalToolPose) -> Result<GoalToolPose, IkError> {
        for name in goal_tool_poses.tool_frames() {
            if !self
                .kinematics
                .tool_frames()
                .iter()
                .any(|frame| frame == name)
            {
                return Err(IkError::UnknownToolFrame { name: name.clone() });
            }
        }
        goal_tool_poses
            .reorder_links(self.kinematics.tool_frames())
            .map_err(IkError::from_frames)
    }

    fn prepare_current(
        &self,
        state: Option<&JointState>,
        batch: usize,
    ) -> Result<Option<Vec<f32>>, IkError> {
        let Some(state) = state else {
            return Ok(None);
        };
        let state = match state.joint_names() {
            Some(names) if names != self.kinematics.joint_names() => {
                state.reorder(self.kinematics.joint_names())?
            }
            _ => state.clone(),
        };
        let position = state.position();
        let dof = self.kinematics.dof();
        let (rows, dimension) = match position.rank() {
            1 => (1, position.shape()[0]),
            2 => (position.shape()[0], position.shape()[1]),
            rank => {
                return Err(IkError::input(
                    "current_state",
                    format!("position must be [dof] or [batch, dof], found rank {rank}"),
                ));
            }
        };
        if dimension != dof {
            return Err(IkError::input(
                "current_state",
                format!("needs {dof} joints, found {dimension}"),
            ));
        }
        if rows != batch && rows != 1 {
            return Err(IkError::input(
                "current_state",
                format!("batch {rows} does not match the goal batch {batch}"),
            ));
        }
        let mut data = Vec::with_capacity(batch * dof);
        for row in 0..batch {
            let source = if rows == 1 { 0 } else { row };
            data.extend_from_slice(&position.data()[source * dof..(source + 1) * dof]);
        }
        Ok(Some(data))
    }

    fn prepare_seeds(
        &mut self,
        batch: usize,
        num_seeds: usize,
        provided: Option<&SeedInput>,
    ) -> Result<(Vec<f32>, SeedWindow), IkError> {
        let dof = self.kinematics.dof();
        if let Some(input) = provided {
            if input.dim() != dof {
                return Err(IkError::input(
                    "seed_config",
                    format!("needs {dof} joints, found {}", input.dim()),
                ));
            }
            if input.rows() != batch && input.cols() != batch {
                return Err(IkError::input(
                    "seed_config",
                    format!(
                        "needs batch {batch}, found {} x {} seeds",
                        input.rows(),
                        input.cols()
                    ),
                ));
            }
        }
        let cursor = self.seed_manager.cursor();
        let buffer = self.seed_manager.buffer_size();
        let seeds = self
            .seed_manager
            .prepare_action_seeds(batch, num_seeds, provided)?;
        let width = seeds.generated() * batch;
        let start = if width == 0 || cursor + width <= buffer {
            cursor
        } else {
            0
        };
        let window = SeedWindow {
            attempt: self.attempt,
            start,
            width,
        };
        self.attempt = self.attempt.wrapping_add(1);
        Ok((seeds.data().to_vec(), window))
    }
}

impl<'a, 'b> SolveContext<'a, 'b> {
    fn seed_pose(&self) -> PoseContext<'a> {
        PoseContext {
            kinematics: self.kinematics,
            cost: self.seed_pose_cost,
            goals: self.goals,
            lower: self.seed_lower,
            upper: self.seed_upper,
            joint_limit_weight: self.cfg.joint_limit_weight,
        }
    }

    fn optimizer_pose(&self) -> PoseContext<'a> {
        PoseContext {
            kinematics: self.kinematics,
            cost: self.pose_cost,
            goals: self.goals,
            lower: self.lower,
            upper: self.upper,
            joint_limit_weight: self.cfg.joint_limit_weight,
        }
    }

    fn run_seed_stage(
        &self,
        workspace: &mut PoseWorkspace,
        lm_workspace: &mut LmWorkspace,
        position: &mut [f32],
        lm: &mut LevenbergMarquardt,
        candidates: &mut [f32],
        num_seeds: usize,
    ) -> Result<(), IkError> {
        let dim = self.kinematics.dof();
        let num_seeds = num_seeds.max(1);
        let rows = candidates.len() / dim;
        let batch = rows / num_seeds;
        debug_assert_eq!(rows, batch * num_seeds);
        let pose = self.seed_pose();
        for problem in 0..batch {
            for seed in 0..num_seeds {
                let index = (problem * num_seeds + seed) * dim;
                position.copy_from_slice(&candidates[index..index + dim]);
                let mut objective = PoseResidual::new(pose, problem, workspace);
                lm.reset();
                match lm.minimize_with_workspace(&mut objective, position, lm_workspace) {
                    Ok(_)
                    | Err(OptimError::Numerical { .. })
                    | Err(OptimError::LineSearch { .. }) => {}
                    Err(error) => return Err(error.into()),
                }
                for (value, (low, high)) in position
                    .iter_mut()
                    .zip(self.seed_lower.iter().zip(self.seed_upper.iter()))
                {
                    *value = value.clamp(*low, *high);
                }
                candidates[index..index + dim].copy_from_slice(position);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_collision_stage(
        &mut self,
        workspace: &mut PoseWorkspace,
        lbfgs_workspace: &mut LbfgsWorkspace,
        position: &mut [f32],
        lbfgs: &mut Lbfgs,
        line_search: &mut LineSearchStrategy,
        candidates: &mut [f32],
        num_seeds: usize,
    ) -> Result<usize, IkError> {
        let dim = self.kinematics.dof();
        let num_seeds = num_seeds.max(1);
        let rows = candidates.len() / dim;
        let batch = rows / num_seeds;
        debug_assert_eq!(rows, batch * num_seeds);
        for problem in 0..batch {
            for seed in 0..num_seeds {
                let index = (problem * num_seeds + seed) * dim;
                position.copy_from_slice(&candidates[index..index + dim]);
                let pose = self.optimizer_pose();
                {
                    let mut objective = CollisionAwareObjective {
                        pose,
                        problem,
                        lower: self.lower,
                        upper: self.upper,
                        joint_limit_weight: self.cfg.joint_limit_weight,
                        scene: self.scene,
                        scene_collision: Some(&mut *self.scene_collision),
                        self_collision: self.self_collision.as_deref_mut(),
                        sphere_columns: self.sphere_columns,
                        workspace,
                    };
                    match lbfgs.minimize_with_workspace(
                        &mut objective,
                        position,
                        line_search,
                        lbfgs_workspace,
                    ) {
                        Ok(_)
                        | Err(OptimError::Numerical { .. })
                        | Err(OptimError::LineSearch { .. }) => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                for (value, (low, high)) in position
                    .iter_mut()
                    .zip(self.lower.iter().zip(self.upper.iter()))
                {
                    *value = value.clamp(*low, *high);
                }
                candidates[index..index + dim].copy_from_slice(position);
            }
        }
        Ok(batch * num_seeds)
    }

    fn collect_metrics(
        &mut self,
        workspace: &mut PoseWorkspace,
        candidates: &[f32],
        batch: usize,
        num_seeds: usize,
        metrics: &mut [CandidateMetrics],
    ) -> Result<(), IkError> {
        let dim = self.kinematics.dof();
        for problem in 0..batch {
            for seed in 0..num_seeds {
                let index = (problem * num_seeds + seed) * dim;
                self.evaluate_into(
                    problem,
                    &candidates[index..index + dim],
                    workspace,
                    &mut metrics[problem * num_seeds + seed],
                )?;
            }
        }
        Ok(())
    }

    fn evaluate_into(
        &mut self,
        problem: usize,
        position: &[f32],
        workspace: &mut PoseWorkspace,
        metric: &mut CandidateMetrics,
    ) -> Result<(), IkError> {
        workspace
            .joint_state
            .position_mut()
            .data_mut()
            .copy_from_slice(position);
        self.kinematics.forward_into(
            &mut workspace.state,
            &mut workspace.kinematics,
            &workspace.joint_state,
        )?;
        workspace.idxs_goal[0] = problem;
        self.pose_cost.forward_into(
            &mut workspace.tool_output,
            workspace.state.tool_poses(),
            self.goals,
            &workspace.idxs_goal,
            &workspace.steps,
        )?;
        let links = self.kinematics.tool_frames().len();
        let output = &workspace.tool_output;
        let position_error = output
            .position_distance
            .data()
            .iter()
            .fold(0.0f32, |maximum, value| maximum.max(*value));
        let rotation_error = output
            .rotation_distance
            .data()
            .iter()
            .fold(0.0f32, |maximum, value| maximum.max(*value));
        for (slot, value) in metric
            .goalset_index
            .iter_mut()
            .zip(output.goalset_index.iter().take(links))
        {
            *slot = *value as i32;
        }
        let mut collision_cost = 0.0f32;
        if let Some(scene) = self.scene {
            self.scene_collision.forward_into(
                &mut workspace.scene_output,
                scene,
                workspace.state.robot_spheres(),
                None,
            )?;
            collision_cost += workspace.scene_output.value.data()[0];
        }
        if let Some(self_collision) = self.self_collision.as_deref_mut() {
            self_collision
                .forward_into(&mut workspace.self_output, workspace.state.robot_spheres())?;
            collision_cost += workspace.self_output.value.data()[0];
        }
        let inside_limits = position
            .iter()
            .enumerate()
            .all(|(joint, value)| *value >= self.lower[joint] && *value <= self.upper[joint]);
        let feasible = inside_limits && collision_cost <= 0.0;
        let pose_converged = position_error < self.cfg.position_tolerance
            && rotation_error < self.cfg.orientation_tolerance;
        let success = if self.cfg.success_requires_convergence {
            pose_converged && feasible
        } else {
            feasible
        };
        let mut rank = self.cfg.position_rank_weight * position_error
            + self.cfg.orientation_rank_weight * rotation_error;
        if self.joint_position_tracking
            && let Some(current) = self.current
        {
            let mut distance = 0.0f32;
            for (joint, value) in position.iter().enumerate() {
                let delta = value - current[problem * position.len() + joint];
                distance += delta * delta;
            }
            // Python ranks with `cspace_rank_weight * Σ w_j * Δq_j^2`. The
            // exported per-joint weight is already folded into this scalar, so
            // the squared distance is used directly, not its square root.
            rank += self.cfg.cspace_rank_weight * distance;
        }
        if !success {
            rank += RANK_PENALTY;
        }
        metric.position_error = position_error;
        metric.rotation_error = rotation_error;
        metric.collision_cost = collision_cost;
        metric.feasible = feasible;
        metric.success = success;
        metric.rank = rank;
        Ok(())
    }
}

pub(crate) fn sphere_joint_columns(model: &KinematicsModel) -> Vec<Vec<(usize, usize)>> {
    model
        .spheres()
        .iter()
        .map(|sphere| {
            let chain = model.link_chain(sphere.link);
            let mut columns = Vec::new();
            for joint in 0..model.dof() {
                for &link in model.joint_links(joint) {
                    if chain.contains(&link)
                        && model.links()[link].joint_type != CuroboJointType::Fixed
                    {
                        columns.push((joint, link));
                    }
                }
            }
            columns
        })
        .collect()
}

fn apply_inertial_update(
    mut inertial: LinkInertial,
    mass: Option<f32>,
    com: Option<[f32; 3]>,
    inertia: Option<[f32; 6]>,
) -> Result<LinkInertial, IkError> {
    if let Some(mass) = mass {
        if !mass.is_finite() || mass < 0.0 {
            return Err(IkError::input(
                "link inertial mass",
                format!("must be finite and nonnegative, found {mass}"),
            ));
        }
        inertial.mass = mass;
    }
    if let Some(com) = com {
        if com.iter().any(|value| !value.is_finite()) {
            return Err(IkError::input(
                "link inertial center of mass",
                "must contain finite values",
            ));
        }
        inertial.center_of_mass = Vec3::from_array(com)
            .map_err(|_| IkError::input("link inertial center of mass", "is not finite"))?;
    }
    if let Some(inertia) = inertia {
        if inertia.iter().any(|value| !value.is_finite()) {
            return Err(IkError::input(
                "link inertial inertia",
                "must contain finite values",
            ));
        }
        inertial.inertia = inertia;
    }
    Ok(inertial)
}

fn select_rows(
    metrics: &[CandidateMetrics],
    batch: usize,
    num_seeds: usize,
    return_seeds: usize,
) -> Vec<Vec<usize>> {
    (0..batch)
        .map(|problem| {
            let mut order: Vec<usize> = (0..num_seeds).collect();
            order.sort_by(|left, right| {
                let left_rank = metrics[problem * num_seeds + left].rank;
                let right_rank = metrics[problem * num_seeds + right].rank;
                left_rank.total_cmp(&right_rank).then(left.cmp(right))
            });
            order.truncate(return_seeds);
            order
        })
        .collect()
}

fn build_result(
    layout: &ResultLayout<'_>,
    candidates: &[f32],
    metrics: &[CandidateMetrics],
    selection: &[Vec<usize>],
) -> Result<IkResult, IkError> {
    let rows = layout.batch_size * layout.return_seeds;
    let mut solution = Vec::with_capacity(rows * layout.dof);
    let mut position_error = Vec::with_capacity(rows);
    let mut rotation_error = Vec::with_capacity(rows);
    let mut collision_cost = Vec::with_capacity(rows);
    let mut goalset_index = Vec::with_capacity(rows * layout.num_links);
    let mut success = Vec::with_capacity(rows);
    let mut feasible = Vec::with_capacity(rows);
    let mut seed_index = Vec::with_capacity(rows);
    for (problem, seeds) in selection.iter().enumerate() {
        for &seed in seeds {
            let index = (problem * layout.num_seeds + seed) * layout.dof;
            solution.extend_from_slice(&candidates[index..index + layout.dof]);
            let metric = &metrics[problem * layout.num_seeds + seed];
            position_error.push(metric.position_error);
            rotation_error.push(metric.rotation_error);
            collision_cost.push(metric.collision_cost);
            goalset_index.extend_from_slice(&metric.goalset_index);
            success.push(metric.success);
            feasible.push(metric.feasible);
            seed_index.push(seed);
        }
    }
    let seed_cost: Vec<f32> = metrics.iter().map(|metric| metric.rank).collect();
    Ok(IkResult {
        batch_size: layout.batch_size,
        return_seeds: layout.return_seeds,
        num_seeds: layout.num_seeds,
        num_links: layout.num_links,
        dof: layout.dof,
        joint_names: layout.joint_names.to_vec(),
        success,
        feasible,
        solution: Tensor::new(
            &[layout.batch_size, layout.return_seeds, layout.dof],
            solution,
        )?,
        position_error: Tensor::new(&[layout.batch_size, layout.return_seeds], position_error)?,
        rotation_error: Tensor::new(&[layout.batch_size, layout.return_seeds], rotation_error)?,
        collision_cost: Tensor::new(&[layout.batch_size, layout.return_seeds], collision_cost)?,
        goalset_index,
        seed_index,
        optimized_seeds: Tensor::new(
            &[layout.batch_size, layout.num_seeds, layout.dof],
            candidates.to_vec(),
        )?,
        seed_cost: Tensor::new(&[layout.batch_size, layout.num_seeds], seed_cost)?,
        seed_window: layout.seed_window,
        lbfgs_candidates: layout.lbfgs_candidates,
    })
}

#[cfg(test)]
mod gap_tests {
    use super::*;
    use crate::test_support::{goal, two_link_kinematics};
    use curobo_types::Pose;

    fn two_link_cfg() -> IkSolverCfg {
        IkSolverCfg {
            max_batch_size: 4,
            max_goalset: 2,
            num_seeds: 8,
            self_collision_check: false,
            lm_iterations: 4,
            lbfgs_iterations: 4,
            ..IkSolverCfg::default()
        }
    }

    fn unreachable_goal() -> GoalToolPose {
        let pose = Pose::new(
            Tensor::new(&[1, 3], vec![5.0, 0.0, 0.0]).expect("position shape"),
            Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0]).expect("quaternion shape"),
        )
        .expect("pose");
        GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("goal")
    }

    #[test]
    fn sample_configs_respects_bounds_and_reset_seed() {
        let kinematics = two_link_kinematics(false);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        let first = solver.sample_configs(5, 4).expect("samples");
        assert!(first.shape()[0] <= 5);
        assert_eq!(first.shape()[1], 2);
        assert!(first.data().iter().all(|value| value.is_finite()));
        for (index, value) in first.data().iter().enumerate() {
            let joint = index % 2;
            assert!(*value >= solver.lower[joint] && *value <= solver.upper[joint]);
        }
        solver.reset_seed();
        let replay = solver.sample_configs(5, 4).expect("samples");
        assert_eq!(first.shape(), replay.shape());
        assert_eq!(first.data(), replay.data());
        assert!(solver.sample_configs(2, 0).is_err());
        let zero = solver.sample_configs(0, 4).expect("zero samples");
        assert_eq!(zero.shape(), [1, 2]);
        assert!(zero.data().iter().all(|value| *value == 0.0));
    }

    #[test]
    fn tracking_toggles_change_tool_pose_and_cspace_ranking() {
        let kinematics = two_link_kinematics(false);
        let goal = goal(&kinematics, &[&[0.3f32, -0.7]]);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        assert!(solver.joint_position_tracking());
        solver.disable_joint_position_tracking();
        assert!(!solver.joint_position_tracking());
        solver.enable_joint_position_tracking();
        assert!(solver.joint_position_tracking());

        let unreachable = unreachable_goal();
        let failed = solver
            .solve_pose(&unreachable, None, None, 1)
            .expect("unreachable solve runs");
        assert!(!failed.success()[0]);
        solver
            .set_tool_pose_tracking(None, false)
            .expect("disable tracking");
        let disabled = solver
            .solve_pose(&unreachable, None, None, 1)
            .expect("disabled solve");
        assert!(disabled.success()[0]);
        assert_eq!(disabled.position_error().data()[0], 0.0);
        assert_eq!(disabled.rotation_error().data()[0], 0.0);
        solver
            .set_tool_pose_tracking(None, true)
            .expect("enable tracking");
        let restored = solver
            .solve_pose(&unreachable, None, None, 1)
            .expect("restored solve");
        assert!(!restored.success()[0]);
        let unknown = vec!["missing".to_owned()];
        assert!(solver.set_tool_pose_tracking(Some(&unknown), true).is_err());
        assert!(solver.solve_pose(&goal, None, None, 1).is_ok());
    }

    #[test]
    fn criteria_updates_validate_and_store_state() {
        let kinematics = two_link_kinematics(false);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        solver
            .update_tool_pose_criteria(&[(
                "tool".to_owned(),
                ToolPoseCriteria::default().with_tolerance([1.0e-8; 2], [1.0e-8; 2]),
            )])
            .expect("criteria update");
        let unknown = vec![("missing".to_owned(), ToolPoseCriteria::default())];
        assert!(solver.update_tool_pose_criteria(&unknown).is_err());

        solver
            .update_tool_relative_transform_criteria(&[(
                "tool".to_owned(),
                ToolRelativeTransformCriteria::rigid(),
            )])
            .expect("relative criteria");
        assert!(solver.relative_criteria("tool").is_some());
        let unknown_relative = vec![("missing".to_owned(), ToolRelativeTransformCriteria::rigid())];
        assert!(
            solver
                .update_tool_relative_transform_criteria(&unknown_relative)
                .is_err()
        );

        solver
            .update_tool_velocity_limit_criteria(&[(
                "tool".to_owned(),
                ToolVelocityLimitCriteria::limit(1.0, 2.0),
            )])
            .expect("velocity criteria");
        let limits = solver.velocity_limit_criteria("tool").expect("stored");
        assert_eq!(limits.max_linear_speed, 1.0);
        assert_eq!(limits.max_angular_speed, 2.0);
        let unknown_velocity = vec![("missing".to_owned(), ToolVelocityLimitCriteria::disabled())];
        assert!(
            solver
                .update_tool_velocity_limit_criteria(&unknown_velocity)
                .is_err()
        );
    }

    #[test]
    fn link_inertials_update_individually_and_atomically() {
        let kinematics = two_link_kinematics(false);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        let before = *solver.link_inertial("link1").expect("link1 inertial");
        solver
            .update_link_inertial("link1", Some(2.0), Some([0.1, 0.2, 0.3]), None)
            .expect("update mass/com");
        let updated = *solver.link_inertial("link1").expect("updated inertial");
        assert_eq!(updated.mass, 2.0);
        assert_eq!(updated.center_of_mass.to_array(), [0.1, 0.2, 0.3]);
        assert_eq!(updated.inertia, before.inertia);
        assert!(
            solver
                .update_link_inertial("missing", Some(1.0), None, None)
                .is_err()
        );
        assert!(
            solver
                .update_link_inertial("link1", Some(-1.0), None, None)
                .is_err()
        );
        assert!(
            solver
                .update_link_inertial("link1", None, None, None)
                .is_err()
        );

        let snapshot = *solver.link_inertial("link2").expect("link2 inertial");
        let bulk = vec![
            (
                "link1".to_owned(),
                Some(3.0),
                None,
                Some([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]),
            ),
            ("link2".to_owned(), Some(4.0), None, None),
        ];
        solver.update_links_inertial(&bulk).expect("bulk update");
        assert_eq!(solver.link_inertial("link1").expect("link1").mass, 3.0);
        assert_eq!(solver.link_inertial("link2").expect("link2").mass, 4.0);
        let partial_failure = vec![
            ("link1".to_owned(), Some(9.0), None, None),
            ("missing".to_owned(), Some(1.0), None, None),
        ];
        assert!(solver.update_links_inertial(&partial_failure).is_err());
        assert_eq!(solver.link_inertial("link1").expect("link1").mass, 3.0);
        assert_eq!(solver.link_inertial("link2").expect("link2").mass, 4.0);
        assert_eq!(
            solver.link_inertial("link2").expect("link2").inertia,
            snapshot.inertia
        );
        assert!(solver.update_links_inertial(&[]).is_err());
    }

    #[test]
    fn prepare_action_seeds_shape_bounds_and_provided_columns() {
        let kinematics = two_link_kinematics(false);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        let generated = solver
            .prepare_action_seeds(2, 3, None)
            .expect("generated seeds");
        assert_eq!(generated.shape(), [6, 1, 2]);
        assert!(generated.data().iter().all(|value| value.is_finite()));
        let provided =
            SeedInput::batch_major(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 2, 2, 2)
                .expect("provided seeds");
        solver.reset_seed();
        let mixed = solver
            .prepare_action_seeds(2, 3, Some(&provided))
            .expect("mixed seeds");
        assert_eq!(mixed.shape(), [6, 1, 2]);
        let data = mixed.data();
        assert_eq!(&data[0..2], &[0.1, 0.2]);
        assert_eq!(&data[2..4], &[0.3, 0.4]);
        assert_eq!(&data[6..8], &[0.5, 0.6]);
        assert_eq!(&data[8..10], &[0.7, 0.8]);
    }

    #[test]
    fn reset_shape_graph_and_destroy_clear_wrapper_state() {
        let kinematics = two_link_kinematics(false);
        let goal = goal(&kinematics, &[&[0.3f32, -0.7]]);
        let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("solver");
        assert_eq!(solver.problem_batch_size(), 0);
        let result = solver.solve_pose(&goal, None, None, 1).expect("solve");
        assert_eq!(
            solver.problem_batch_size(),
            result.batch_size() * result.num_seeds()
        );
        assert!(solver.get_unique_solution(2).is_ok());
        solver.reset_shape();
        assert!(solver.get_unique_solution(2).is_err());
        solver.reset_cuda_graph();
        assert!(solver.solve_pose(&goal, None, None, 1).is_ok());
        assert!(solver.get_unique_solution(2).is_ok());
        solver.destroy();
        assert!(solver.get_unique_solution(2).is_err());
        assert!(solver.scene().is_none());
        assert!(
            solver
                .update_link_inertial("link1", Some(1.0), None, None)
                .is_ok()
        );
        let skipped = solver
            .solve_pose_with_optimizer(&goal, None, None, 1, false)
            .expect("seed-only solve");
        assert_eq!(skipped.lbfgs_candidates(), 0);
    }
}
