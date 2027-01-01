// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behaviour-parity dump for the Rust implementation.
//!
//! Runs the same 20-problem corpus through forward kinematics, inverse
//! kinematics, joint-space planning and trajectory optimization, and records
//! the observable outcome: the FK tool pose of each goal, the IK success flag
//! and endpoint residual to the requested tool pose, and the tool pose reached
//! at the end of each planned/optimized trajectory. The Python counterpart
//! `rust/tools/parity_python_dump.py` writes the identical JSON contract, and
//! `rust/tools/compare_parity.py` compares the two documents.
//!
//! Residual definitions (both sides):
//! * position error is the Euclidean distance in metres between the FK tool
//!   position of the returned configuration and the goal tool position;
//! * rotation error is the geodesic angle `2 * acos(|dot(q1, q2)|)` in radians.
//!
//! Budgets mirror the benchmark limits (`Limits::default()`): 16 IK seeds,
//! 32 L-BFGS iterations, 12 initial plus 6 finetune trajectory iterations.
//!
//! Usage: `parity_dump --out /tmp/parity_rust.json [--corpus PATH] [--artifact DIR]`
//! Exit codes: 0 wrote the document, 2 usage or runtime failure (no file).

use std::path::PathBuf;

use curobo_bench::adapters::RobotEnv;
use curobo_bench::config::{Limits, repo_root};
use curobo_bench::corpus;
use curobo_kinematics::Kinematics;
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_solver::{IkSolver, IkSolverCfg, TrajOptConfig, TrajOptSolver};
use curobo_types::{JointState, Tensor};
use serde_json::{Value, json};

fn main() {
    if let Err(error) = run() {
        eprintln!("parity_dump: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut out = PathBuf::from("/tmp/parity_rust.json");
    let mut corpus_path = repo_root().join("rust/fixtures/bench/corpus-subset-20.json");
    let mut artifact = repo_root().join("rust/fixtures/artifacts/franka");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--out" => out = PathBuf::from(value),
            "--corpus" => corpus_path = PathBuf::from(value),
            "--artifact" => artifact = PathBuf::from(value),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let set = corpus::load(&corpus_path).map_err(|error| format!("corpus: {error}"))?;
    let env = RobotEnv::open(&artifact).map_err(|error| format!("artifact: {error}"))?;
    let limits = Limits::default();
    let names = env.joint_names().to_vec();

    let kinematics = Kinematics::new(env.model().clone());
    let mut ik = IkSolver::new(
        Kinematics::new(env.model().clone()),
        IkSolverCfg {
            max_batch_size: 1,
            max_goalset: 1,
            num_seeds: limits.ik_seeds,
            self_collision_check: false,
            lbfgs_iterations: limits.lbfgs_iterations,
            ..IkSolverCfg::default()
        },
    )
    .map_err(|error| format!("ik setup: {error}"))?;
    let mut trajopt = TrajOptSolver::new(
        Kinematics::new(env.model().clone()),
        TrajOptConfig {
            initial_max_iters: limits.trajopt_initial_iterations,
            finetune_max_iters: limits.trajopt_finetune_iterations,
            outer_iterations: 1,
            ..TrajOptConfig::default()
        },
    )
    .map_err(|error| format!("trajopt setup: {error}"))?;
    let mut planner = MotionPlanner::new(
        Kinematics::new(env.model().clone()),
        MotionPlannerConfig {
            max_attempts: 1,
            trajopt: TrajOptConfig {
                initial_max_iters: limits.trajopt_initial_iterations,
                finetune_max_iters: limits.trajopt_finetune_iterations,
                ..TrajOptConfig::default()
            },
            ..MotionPlannerConfig::default()
        },
    )
    .map_err(|error| format!("planner setup: {error}"))?;

    let mut rows: Vec<Value> = Vec::with_capacity(set.problems.len());
    for problem in &set.problems {
        let start = env
            .start_state(problem)
            .map_err(|error| format!("{}: start: {error}", problem.id))?;
        let goal = env
            .goal_state(problem)
            .map_err(|error| format!("{}: goal: {error}", problem.id))?;

        let goal_pose = tool_pose(&kinematics, &names, goal.position().data())?;
        let goal_values = env
            .tool_goal(&kinematics, goal.position().data(), problem)
            .map_err(|error| format!("{}: tool goal: {error}", problem.id))?;

        // Inverse kinematics.
        let ik_result = ik
            .solve_pose(&goal_values, Some(&start), None, 1)
            .map_err(|error| format!("{}: ik: {error}", problem.id))?;
        let ik_success = ik_result.success().first().copied().unwrap_or(false);
        let ik_solution = ik_result.solution_joint_state();
        let ik_dof = ik_solution.position().shape().last().copied().unwrap_or(0);
        let ik_values = &ik_solution.position().data()[..ik_dof];
        let ik_pose = tool_pose(&kinematics, &names, ik_values)?;
        let (ik_position_error, ik_rotation_error) = residual(ik_pose, goal_pose);

        // Joint-space planning.
        let planned = planner
            .plan_cspace(&start, &goal, 1)
            .map_err(|error| format!("{}: planning: {error}", problem.id))?;
        let plan_success = planned.any_success();
        let plan_endpoint = if plan_success {
            Some(endpoint_pose(
                &kinematics,
                &names,
                planned.positions(),
                "planning",
                &problem.id,
            )?)
        } else {
            None
        };

        // Trajectory optimization.
        let optimized = trajopt
            .solve_cspace(&start, &goal)
            .map_err(|error| format!("{}: trajopt: {error}", problem.id))?;
        let traj_success = optimized.is_success();
        let traj_endpoint = if traj_success {
            let positions = optimized
                .positions()
                .ok_or_else(|| format!("{}: trajopt result has no positions", problem.id))?;
            Some(endpoint_pose(
                &kinematics,
                &names,
                positions,
                "trajopt",
                &problem.id,
            )?)
        } else {
            None
        };

        rows.push(json!({
            "id": problem.id,
            "fk_goal": pose_json(goal_pose),
            "ik": {
                "success": ik_success,
                "position_error": finite(ik_position_error, "ik position error")?,
                "rotation_error": finite(ik_rotation_error, "ik rotation error")?,
            },
            "planning": {
                "success": plan_success,
                "endpoint_position": plan_endpoint.map(pose_json).unwrap_or(Value::Null),
            },
            "trajopt": {
                "success": traj_success,
                "endpoint_position": traj_endpoint.map(pose_json).unwrap_or(Value::Null),
            },
        }));
    }

    let document = json!({
        "implementation": "rust",
        "config": {
            "ik_seeds": limits.ik_seeds,
            "lbfgs_iterations": limits.lbfgs_iterations,
            "trajopt_initial_iterations": limits.trajopt_initial_iterations,
            "trajopt_finetune_iterations": limits.trajopt_finetune_iterations,
            "max_attempts": 1,
            "return_seeds": 1,
            "tool_frame": env.tool_frame(),
            "cspace_state": false,
            "retime": true,
        },
        "notes": [
            "ik.position_error is the Euclidean metre distance between FK(q_solution) and the goal tool position.",
            "ik.rotation_error is 2*acos(|dot(q_solution, q_goal)|) in radians.",
            "planning/trajopt endpoint_position is the FK tool pose of the last trajectory configuration; null when the solve failed.",
        ],
        "problems": rows,
    });
    let text =
        serde_json::to_string_pretty(&document).map_err(|error| format!("serialize: {error}"))?;
    std::fs::write(&out, text).map_err(|error| format!("{}: {error}", out.display()))?;
    println!(
        "parity_dump: wrote {} ({} problems)",
        out.display(),
        set.problems.len()
    );
    Ok(())
}

type ToolPoseValues = ([f32; 3], [f32; 4]);

fn pose_json(pose: ToolPoseValues) -> Value {
    json!({
        "position": pose.0.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        "quaternion": pose.1.iter().map(|v| *v as f64).collect::<Vec<_>>(),
    })
}

fn finite(value: f32, what: &str) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value as f64)
    } else {
        Err(format!("{what} is not finite ({value})"))
    }
}

fn tool_pose(
    kinematics: &Kinematics,
    names: &[String],
    q: &[f32],
) -> Result<ToolPoseValues, String> {
    let tensor = Tensor::new(&[1, q.len()], q.to_vec()).map_err(|error| format!("{error:?}"))?;
    let state = JointState::from_position(tensor, Some(names.to_vec()))
        .map_err(|error| format!("{error:?}"))?;
    let forward = kinematics
        .forward(&state)
        .map_err(|error| format!("fk: {error}"))?;
    let position = forward.tool_poses().position().data();
    let quaternion = forward.tool_poses().quaternion().data();
    if position.len() != 3 || quaternion.len() != 4 {
        return Err(format!(
            "unexpected tool pose width: position {} quaternion {}",
            position.len(),
            quaternion.len()
        ));
    }
    Ok((
        [position[0], position[1], position[2]],
        [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
    ))
}

fn endpoint_pose(
    kinematics: &Kinematics,
    names: &[String],
    positions: &Tensor,
    what: &str,
    id: &str,
) -> Result<ToolPoseValues, String> {
    let shape = positions.shape();
    if shape.len() < 2 || positions.data().is_empty() {
        return Err(format!("{id}: {what} positions have shape {shape:?}"));
    }
    let steps = shape[shape.len() - 2];
    let dof = *shape.last().unwrap_or(&0);
    if steps == 0 || dof != names.len() {
        return Err(format!(
            "{id}: {what} positions shape {shape:?} does not fit {} joints",
            names.len()
        ));
    }
    let offset = (steps - 1) * dof;
    let row = &positions.data()[offset..offset + dof];
    tool_pose(kinematics, names, row)
}

fn residual(pose: ToolPoseValues, goal: ToolPoseValues) -> (f32, f32) {
    let dx = pose.0[0] - goal.0[0];
    let dy = pose.0[1] - goal.0[1];
    let dz = pose.0[2] - goal.0[2];
    let position = (dx * dx + dy * dy + dz * dz).sqrt();
    let dot = (0..4)
        .map(|index| pose.1[index] * goal.1[index])
        .sum::<f32>()
        .abs()
        .clamp(0.0, 1.0);
    let rotation = 2.0 * dot.acos();
    (position, rotation)
}
