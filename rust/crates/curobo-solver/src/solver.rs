// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construct-once inverse-kinematics solver.

use std::path::Path;

use curobo_collision::Scene;
use curobo_core::{Mat3, Vec3};
use curobo_cost::{
    CostOutput, SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost, SelfCollisionCostCfg,
    ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria, ToolPoseOutput,
};
use curobo_kinematics::{Kinematics, KinematicsState, KinematicsWorkspace, append_joints_to_state};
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
            criteria,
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
            let exit_early = self.cfg.exit_early
                && solved as f32 / batch as f32 >= self.cfg.exit_early_batch_success_threshold;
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
        let values: Vec<f32> = locked.iter().map(|joint| joint.value).collect();
        let names: Vec<String> = locked.iter().map(|joint| joint.name.clone()).collect();
        let locked_state =
            JointState::from_position(Tensor::new(&[1, locked.len()], values)?, Some(names))?;
        Ok(append_joints_to_state(&solution, &locked_state)?)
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
        if let Some(current) = self.current {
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
