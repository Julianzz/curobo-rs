// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arm-side benchmark runtimes.

use curobo_collision::{Cuboid, Scene, SceneCollision, SceneCollisionCfg};
use curobo_kinematics::Kinematics;
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_solver::{
    IkSolver, IkSolverCfg, MpcConfig, MpcController, TrajOptConfig, TrajOptSolver,
};
use curobo_types::{Mat3, Se3, Vec3};

use super::{Adapter, RobotEnv};
use crate::{
    config::{BenchmarkConfig, Limits},
    corpus::BenchProblem,
    error::BenchmarkError,
};

enum Runtime {
    Fk(Kinematics),
    Ik {
        goal_kinematics: Kinematics,
        solver: Box<IkSolver>,
    },
    Collision {
        kinematics: Kinematics,
        scene: Box<Scene>,
        query: Box<SceneCollision>,
    },
    TrajOpt(Box<TrajOptSolver>),
    Planning(Box<MotionPlanner>),
    PlanPose {
        goal_kinematics: Kinematics,
        planner: Box<MotionPlanner>,
    },
    Mpc(Box<MpcController>),
}

/// Constructed state for one arm adapter.
pub struct ArmRuntime {
    env: RobotEnv,
    runtime: Runtime,
}

impl ArmRuntime {
    /// Builds the solver or query object reused by warm measurements.
    pub fn new(
        adapter: Adapter,
        env: RobotEnv,
        config: &BenchmarkConfig,
    ) -> Result<Self, BenchmarkError> {
        let limits = &config.limits;
        let runtime = match adapter {
            Adapter::Fk => Runtime::Fk(Kinematics::new(env.model().clone())),
            Adapter::Ik => {
                let cfg = IkSolverCfg {
                    max_batch_size: 1,
                    max_goalset: 1,
                    num_seeds: limits.ik_seeds,
                    self_collision_check: false,
                    lbfgs_iterations: limits.lbfgs_iterations,
                    ..IkSolverCfg::default()
                };
                Runtime::Ik {
                    goal_kinematics: Kinematics::new(env.model().clone()),
                    solver: Box::new(
                        IkSolver::new(Kinematics::new(env.model().clone()), cfg)
                            .map_err(|error| BenchmarkError::adapter("ik", "setup", error))?,
                    ),
                }
            }
            Adapter::Collision => {
                let pose = Se3::new(
                    Mat3::IDENTITY,
                    Vec3::new(0.16, 0.0, 0.64)
                        .map_err(|error| BenchmarkError::adapter("collision", "setup", error))?,
                )
                .map_err(|error| BenchmarkError::adapter("collision", "setup", error))?;
                let mut scene = Scene::default();
                scene
                    .add_cuboid(
                        Cuboid::new("bench_box", pose, [0.2, 0.2, 0.2]).map_err(|error| {
                            BenchmarkError::adapter("collision", "setup", error)
                        })?,
                    )
                    .map_err(|error| BenchmarkError::adapter("collision", "setup", error))?;
                Runtime::Collision {
                    kinematics: Kinematics::new(env.model().clone()),
                    scene: Box::new(scene),
                    query: Box::new(
                        SceneCollision::new(SceneCollisionCfg::default()).map_err(|error| {
                            BenchmarkError::adapter("collision", "setup", error)
                        })?,
                    ),
                }
            }
            Adapter::TrajOpt => {
                let cfg = TrajOptConfig {
                    initial_max_iters: limits.trajopt_initial_iterations,
                    finetune_max_iters: limits.trajopt_finetune_iterations,
                    outer_iterations: 1,
                    ..TrajOptConfig::default()
                };
                Runtime::TrajOpt(Box::new(
                    TrajOptSolver::new(Kinematics::new(env.model().clone()), cfg)
                        .map_err(|error| BenchmarkError::adapter("trajopt", "setup", error))?,
                ))
            }
            Adapter::Planning => Runtime::Planning(Box::new(
                MotionPlanner::new(Kinematics::new(env.model().clone()), planner_config(limits))
                    .map_err(|error| BenchmarkError::adapter("planning", "setup", error))?,
            )),
            Adapter::PlanPose => Runtime::PlanPose {
                goal_kinematics: Kinematics::new(env.model().clone()),
                planner: Box::new(
                    MotionPlanner::new(
                        Kinematics::new(env.model().clone()),
                        planner_config(limits),
                    )
                    .map_err(|error| BenchmarkError::adapter("plan_pose", "setup", error))?,
                ),
            },
            Adapter::Mpc => {
                let cfg = MpcConfig {
                    horizon: limits.mpc_horizon,
                    iterations: limits.mpc_iterations,
                    dt: 0.1,
                    candidate_dts: vec![0.05, 0.1, 0.2],
                    goal_weight: 1.0,
                    velocity_weight: 0.02,
                    acceleration_weight: 0.001,
                    cost_limit: f32::INFINITY,
                    scene_collision_weight: 10_000.0,
                    self_collision_weight: 100_000.0,
                };
                Runtime::Mpc(Box::new(
                    MpcController::setup(Kinematics::new(env.model().clone()), cfg)
                        .map_err(|error| BenchmarkError::adapter("mpc", "setup", error))?,
                ))
            }
            Adapter::Mapping => {
                return Err(BenchmarkError::Corpus {
                    reason: "mapping is not an arm adapter".to_owned(),
                });
            }
        };
        Ok(Self { env, runtime })
    }

    /// Runs one problem through the constructed component.
    pub fn run(&mut self, problem: &BenchProblem) -> Result<(), BenchmarkError> {
        match &mut self.runtime {
            Runtime::Fk(kinematics) => {
                let start = self.env.start_state(problem)?;
                let state = kinematics
                    .forward(&start)
                    .map_err(|error| BenchmarkError::adapter("fk", &problem.id, error))?;
                require(
                    state
                        .tool_poses()
                        .position()
                        .data()
                        .iter()
                        .all(|value| value.is_finite()),
                    Adapter::Fk,
                    problem,
                    "non-finite tool pose",
                )
            }
            Runtime::Ik {
                goal_kinematics,
                solver,
            } => {
                let start = self.env.start_state(problem)?;
                let goal_state = self.env.goal_state(problem)?;
                let goal =
                    self.env
                        .tool_goal(goal_kinematics, goal_state.position().data(), problem)?;
                let result = solver
                    .solve_pose(&goal, Some(&start), None, 1)
                    .map_err(|error| BenchmarkError::adapter("ik", &problem.id, error))?;
                require(
                    result.success().first().copied().unwrap_or(false),
                    Adapter::Ik,
                    problem,
                    "IK did not converge",
                )
            }
            Runtime::Collision {
                kinematics,
                scene,
                query,
            } => {
                let start = self.env.start_state(problem)?;
                let state = kinematics
                    .forward(&start)
                    .map_err(|error| BenchmarkError::adapter("collision", &problem.id, error))?;
                query
                    .forward(scene, state.robot_spheres())
                    .map_err(|error| BenchmarkError::adapter("collision", &problem.id, error))
            }
            Runtime::TrajOpt(solver) => {
                let start = self.env.start_state(problem)?;
                let goal = self.env.goal_state(problem)?;
                let result = solver
                    .solve_cspace(&start, &goal)
                    .map_err(|error| BenchmarkError::adapter("trajopt", &problem.id, error))?;
                require(
                    result.is_success(),
                    Adapter::TrajOpt,
                    problem,
                    "trajectory optimization found no feasible path",
                )
            }
            Runtime::Planning(planner) => {
                let start = self.env.start_state(problem)?;
                let goal = self.env.goal_state(problem)?;
                let result = planner
                    .plan_cspace(&start, &goal, 1)
                    .map_err(|error| BenchmarkError::adapter("planning", &problem.id, error))?;
                require(
                    result.any_success(),
                    Adapter::Planning,
                    problem,
                    "planner found no path",
                )
            }
            Runtime::PlanPose {
                goal_kinematics,
                planner,
            } => {
                let start = self.env.start_state(problem)?;
                let goal_state = self.env.goal_state(problem)?;
                let goal =
                    self.env
                        .tool_goal(goal_kinematics, goal_state.position().data(), problem)?;
                let result = planner
                    .plan_pose(&goal, &start, 1)
                    .map_err(|error| BenchmarkError::adapter("plan_pose", &problem.id, error))?;
                require(
                    result.any_success(),
                    Adapter::PlanPose,
                    problem,
                    "pose planner found no path",
                )
            }
            Runtime::Mpc(controller) => {
                let start = self.env.start_state(problem)?;
                let goal = self.env.goal_state(problem)?;
                controller
                    .update_current_state(&start)
                    .map_err(|error| BenchmarkError::adapter("mpc", &problem.id, error))?;
                controller
                    .update_goal_joint_state(&goal)
                    .map_err(|error| BenchmarkError::adapter("mpc", &problem.id, error))?;
                let status = controller
                    .optimize_action_sequence()
                    .map_err(|error| BenchmarkError::adapter("mpc", &problem.id, error))?;
                require(
                    status.is_success(),
                    Adapter::Mpc,
                    problem,
                    "MPC rejected every candidate",
                )
            }
        }
    }
}

/// Planner configuration shared by the joint-space and tool-pose adapters.
fn planner_config(limits: &Limits) -> MotionPlannerConfig {
    MotionPlannerConfig {
        max_attempts: 1,
        trajopt: TrajOptConfig {
            initial_max_iters: limits.trajopt_initial_iterations,
            finetune_max_iters: limits.trajopt_finetune_iterations,
            ..TrajOptConfig::default()
        },
        ..MotionPlannerConfig::default()
    }
}

fn require(
    success: bool,
    adapter: Adapter,
    problem: &BenchProblem,
    reason: &str,
) -> Result<(), BenchmarkError> {
    if success {
        return Ok(());
    }
    Err(BenchmarkError::Adapter {
        adapter: adapter.name(),
        problem: problem.id.clone(),
        reason: reason.to_owned(),
    })
}
