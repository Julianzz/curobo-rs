// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic trajectory-optimization goldens.
//!
//! These tests pin the analytical contract of [`TrajOptSolver`] with the
//! two-link planar model and the shipped Franka model: successful joint-space
//! and Cartesian plans report a finite cost and a positive duration, an
//! infeasible collision margin yields a no-solution result, failed or padded
//! results can only be consumed through a typed error, and pose/c-space seed
//! evaluation is dual when both describe the same endpoint.
//!
//! Python-oracle parity is a G3-blocked gate: this workspace has no CUDA host,
//! so no reference trajectory can be produced here. These are self-consistent
//! checks and make no parity claim.

use std::path::PathBuf;

use curobo_collision::{Cuboid, Scene};
use curobo_core::{Mat3, Se3, Vec3};
use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_solver::{
    MAX_TRAJECTORY_STEPS, NoSolutionFailure, TrajOptConfig, TrajOptError, TrajOptResult,
    TrajOptSolver, TrajectoryObjective,
};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

const TWO_LINK_URDF: &str = r#"<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="tool"/>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="tool_fixed" type="fixed">
    <parent link="link2"/>
    <child link="tool"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"#;

const TWO_TOOL_URDF: &str = r#"<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="tool"/>
  <link name="tool2"/>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="tool_fixed" type="fixed">
    <parent link="link2"/>
    <child link="tool"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="tool2_fixed" type="fixed">
    <parent link="link2"/>
    <child link="tool2"/>
    <origin xyz="0.3 0.2 0" rpy="0 0 0.5"/>
  </joint>
</robot>
"#;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn two_link_kinematics(with_spheres: bool) -> Kinematics {
    let collision_link_names = if with_spheres {
        vec!["link1".to_owned(), "link2".to_owned(), "tool".to_owned()]
    } else {
        Vec::new()
    };
    let collision_spheres = with_spheres.then(|| {
        vec![
            (
                "link1".to_owned(),
                vec![CollisionSphere {
                    center: [0.5, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "link2".to_owned(),
                vec![CollisionSphere {
                    center: [0.25, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "tool".to_owned(),
                vec![CollisionSphere {
                    center: [0.0, 0.0, 0.0],
                    radius: 0.08,
                }],
            ),
        ]
    });
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names,
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres,
        cspace: None,
        tool_frames: vec!["tool".to_owned()],
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints: None,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: None,
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: None,
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    };
    let urdf = UrdfModel::parse(TWO_LINK_URDF, "two_link.urdf").expect("the two-link URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the two-link model builds"))
}

fn two_link_kinematics_with_velocity(velocity: f32, with_spheres: bool) -> Kinematics {
    let urdf = TWO_LINK_URDF.replace("velocity=\"1\"", &format!("velocity=\"{velocity}\""));
    let collision_link_names = if with_spheres {
        vec!["link1".to_owned(), "link2".to_owned(), "tool".to_owned()]
    } else {
        Vec::new()
    };
    let collision_spheres = with_spheres.then(|| {
        vec![
            (
                "link1".to_owned(),
                vec![CollisionSphere {
                    center: [0.5, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "link2".to_owned(),
                vec![CollisionSphere {
                    center: [0.25, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "tool".to_owned(),
                vec![CollisionSphere {
                    center: [0.0, 0.0, 0.0],
                    radius: 0.08,
                }],
            ),
        ]
    });
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names,
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres,
        cspace: None,
        tool_frames: vec!["tool".to_owned()],
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints: None,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: None,
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: None,
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    };
    let urdf = UrdfModel::parse(&urdf, "two_link_fast.urdf").expect("the fast URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the fast model builds"))
}

fn two_tool_kinematics() -> Kinematics {
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres: None,
        cspace: None,
        tool_frames: vec!["tool".to_owned(), "tool2".to_owned()],
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints: None,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: None,
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: None,
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    };
    let urdf = UrdfModel::parse(TWO_TOOL_URDF, "two_tool.urdf").expect("the two-tool URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the two-tool model builds"))
}

fn joint_state(values: &[f32]) -> JointState {
    JointState::from_position(
        Tensor::new(&[1, values.len()], values.to_vec()).expect("the state layout is valid"),
        None,
    )
    .expect("the joint state is valid")
}

fn tool_pose(kinematics: &Kinematics, values: &[f32]) -> Pose {
    let state = kinematics
        .forward(&joint_state(values))
        .expect("forward kinematics evaluates the model");
    let tool = state.tool_poses();
    Pose::new(
        Tensor::new(&[1, 3], tool.position().data().to_vec())
            .expect("the position layout is valid"),
        Tensor::new(&[1, 4], tool.quaternion().data().to_vec())
            .expect("the quaternion layout is valid"),
    )
    .expect("the tool pose is valid")
}

fn tool_goal(kinematics: &Kinematics, values: &[f32]) -> GoalToolPose {
    GoalToolPose::from_poses(&[("tool".to_owned(), tool_pose(kinematics, values))], 1)
        .expect("the tool goal builds")
}

#[test]
fn trajopt_golden_two_link_cspace_success() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start = joint_state(&[0.1, 0.2]);
    let goal = joint_state(&[0.6, -0.4]);
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the c-space solve runs");
    assert!(result.is_success());
    assert!(result.cost().is_finite());
    assert!(result.cost() >= 0.0);
    assert!(result.duration() > 0.0);
    assert!(result.iterations() > 0);
    assert_eq!(result.valid_steps(), result.total_steps());
    assert_eq!(result.joint_names(), ["j1".to_owned(), "j2".to_owned()]);
    let trajectory = result
        .interpolated_trajectory()
        .expect("a successful result is consumable");
    assert_eq!(
        trajectory.position().shape(),
        result.positions().unwrap().shape()
    );
    let dt = solver
        .compute_trajectory_dt(&result)
        .expect("the dense plan has a time step");
    assert!(dt > 0.0);
    assert!(dt <= solver.cfg().knot_dt);
}

#[test]
fn trajopt_golden_two_link_pose_entry_point() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start_values = [0.2f32, 0.3];
    let goal_values = [0.5f32, -0.2];
    let goal_pose = tool_pose(solver.kinematics(), &goal_values);
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), goal_pose)], 1)
        .expect("the Cartesian goal builds");
    let result = solver
        .solve_pose(&joint_state(&start_values), &goal)
        .expect("the pose solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert!(result.cost().is_finite());
    assert!(result.duration() > 0.0);
}

#[test]
fn trajopt_golden_franka_seed_success_reports_cost_duration() {
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model loads");
    let mut solver = TrajOptSolver::new(Kinematics::new(model), TrajOptConfig::default())
        .expect("the Franka solver builds");
    assert_eq!(solver.joint_names()[0], "panda_joint1");
    let start = joint_state(&[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]);
    let goal = joint_state(&[0.15, -1.2, 0.1, -2.4, 0.1, 1.45, 0.85]);
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the Franka c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert!(result.cost().is_finite());
    assert!(result.duration() > 0.0);
    assert_eq!(result.valid_steps(), result.total_steps());
}

#[test]
fn trajopt_golden_infeasible_margin_has_no_solution() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(true), TrajOptConfig::default())
        .expect("the solver builds");
    let box_pose = Se3::new(
        Mat3::IDENTITY,
        Vec3::new(0.42, 0.28, 0.0).expect("the box translation is finite"),
    )
    .expect("the box pose is valid");
    let mut scene = Scene::default();
    scene
        .add_cuboid(Cuboid::new("box", box_pose, [0.2, 0.2, 0.2]).expect("the cuboid is valid"))
        .expect("the cuboid fits the scene");
    solver
        .update_world(scene)
        .expect("the scene fits the configured capacity");
    let colliding = joint_state(&[0.6, -1.2]);
    let result = solver
        .solve_cspace(&colliding, &colliding)
        .expect("an infeasible plan is a result, not an error");
    assert!(!result.is_success());
    // The failure is classified structurally, and the reason string is exactly
    // the classification's `Display` text rather than a loose substring match.
    assert_eq!(
        result.failure(),
        Some(&NoSolutionFailure::CollisionMargin),
        "an infeasible margin must be classified as a collision-margin outcome"
    );
    assert_eq!(
        result.reason(),
        Some("the path violates the configured collision margin")
    );
    assert!(matches!(
        result.interpolated_trajectory(),
        Err(TrajOptError::UnsuccessfulResult { .. })
    ));
}

#[test]
fn trajopt_golden_failed_and_padded_consumption_is_typed() {
    let solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let failed = TrajOptResult::no_solution("infeasible");
    assert!(matches!(
        failed.interpolated_trajectory(),
        Err(TrajOptError::UnsuccessfulResult { cost, .. }) if cost.is_infinite()
    ));
    let padded = TrajOptResult::padded(3, 5);
    assert!(matches!(
        padded.interpolated_trajectory(),
        Err(TrajOptError::PaddedResult {
            valid_steps: 3,
            total_steps: 5,
        })
    ));
    assert!(matches!(
        solver.compute_trajectory_dt(&padded),
        Err(TrajOptError::PaddedResult { .. })
    ));
}

#[test]
fn trajopt_golden_pose_cspace_seed_duality() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start = joint_state(&[0.1, 0.2]);
    let goal = joint_state(&[0.5, -0.4]);
    let seed = joint_state(&[0.3, -0.1]);
    let goal_pose = tool_pose(solver.kinematics(), &[0.5, -0.4]);
    let pose_seed = solver
        .evaluate_pose_seed(&start, &goal_pose, &seed)
        .expect("the pose seed is evaluated");
    let cspace_seed = solver
        .evaluate_cspace_seed(&start, &goal, &seed)
        .expect("the c-space seed is evaluated");
    assert!((pose_seed.cost - cspace_seed.cost).abs() <= 1.0e-5);
    assert!((pose_seed.pose_cost - cspace_seed.pose_cost).abs() <= 1.0e-5);
    assert_eq!(pose_seed.cspace_cost, cspace_seed.cspace_cost);
    assert!(pose_seed.duration > 0.0);
}

#[test]
fn trajopt_golden_horizon_bounds_are_typed_config_errors() {
    // A tiny `max_dt` must be rejected as configuration, not turn into an
    // unbounded sample request that the planner later allocates.
    let tiny = TrajOptConfig {
        max_dt: 1.0e-6,
        ..TrajOptConfig::default()
    };
    assert_eq!(tiny.validate(), Err("max_dt must be at least 1e-4 seconds"));
    assert!(matches!(
        TrajOptSolver::new(two_link_kinematics(false), tiny),
        Err(TrajOptError::InvalidConfig(
            "max_dt must be at least 1e-4 seconds"
        ))
    ));

    // A long knot spacing implies a sample count above the documented bound.
    let huge = TrajOptConfig {
        knot_dt: 1_000.0,
        ..TrajOptConfig::default()
    };
    assert_eq!(
        huge.max_samples(),
        Err("the configured horizon exceeds MAX_TRAJECTORY_STEPS")
    );
    assert!(matches!(
        TrajOptSolver::new(two_link_kinematics(false), huge),
        Err(TrajOptError::InvalidConfig(
            "the configured horizon exceeds MAX_TRAJECTORY_STEPS"
        ))
    ));

    // The default horizon stays inside the bound the planner allocates for.
    let samples = TrajOptConfig::default()
        .max_samples()
        .expect("the default horizon is valid");
    assert_eq!(samples, 29);
    assert!(samples <= MAX_TRAJECTORY_STEPS);
}

fn assert_knot_gradient_matches_fd(
    objective: &mut TrajectoryObjective<'_>,
    parameters: &[f32],
    gradient: &[f32],
) {
    let step = 1e-2f32;
    let mut worst_error = 0.0f32;
    let mut worst_index = 0usize;
    let mut worst_fd = 0.0f32;
    let mut analytic = vec![0.0f32; parameters.len()];
    for index in 0..parameters.len() {
        let base = parameters[index];
        let mut plus = parameters.to_vec();
        plus[index] = base + step;
        let forward = objective
            .evaluate(&plus, &mut analytic)
            .expect("the perturbed objective evaluates")
            .cost;
        let mut minus = parameters.to_vec();
        minus[index] = base - step;
        let backward = objective
            .evaluate(&minus, &mut analytic)
            .expect("the perturbed objective evaluates")
            .cost;
        let finite_difference = (forward - backward) / (2.0 * step);
        let error = (gradient[index] - finite_difference).abs();
        let tolerance = 5e-3 + 5e-3 * finite_difference.abs();
        assert!(
            error <= tolerance,
            "component {index}: analytic {} vs central difference {finite_difference} \
             (error {error}, tolerance {tolerance})",
            gradient[index]
        );
        if error > worst_error {
            worst_error = error;
            worst_index = index;
            worst_fd = finite_difference;
        }
    }
    println!("worst knot gradient component {worst_index}: fd {worst_fd}, error {worst_error}");
}

#[test]
fn trajopt_golden_knot_gradient_matches_finite_difference() {
    // The decisive T1 artifact, extended by T4: the analytic adjoint must be
    // the gradient of the whole objective, including the STATE velocity,
    // acceleration, and jerk c-space rows, not only the position term. The
    // fixture combines all terms in one two-link problem: interior control rows
    // displaced from the straight line so the derivative channels are active, a
    // cuboid every sample penetrates, and a terminal tool goal. The smallest
    // complete cubic polygon has 12 control rows, so the free parameter is the
    // 10 interior rows of a 2-joint robot.
    //
    // The cuboid is a wide slab whose near face is the x-min plane for every
    // sphere on the whole path, so the collision term is linear in each sphere
    // center and has no activation or face-switch kink inside the finite-
    // difference ball. Its weight is 0.2 so the cost stays small enough that an
    // f32 central difference with h = 1e-2 is well conditioned.
    //
    // The robot uses a huge velocity limit so all five STATE *bound*
    // activations stay inactive inside the perturbation ball: the derivative
    // channels are then exercised through the quadratic squared-l2 terms
    // (velocity 1e3·dt, acceleration 1e4·dt^2, jerk 5·dt^3), which are smooth,
    // and the position bound still activates on the spike row. A kink from a
    // velocity/acceleration/jerk activation edge inside h = 1e-2 would
    // otherwise dominate the central difference without indicating an adjoint
    // error.
    let mut solver = TrajOptSolver::new(
        two_link_kinematics_with_velocity(1.0e5, true),
        TrajOptConfig {
            trajectory_steps: 11,
            knot_dt: 1.0,
            cspace_state: true,
            collision_weight: 0.2,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    let box_pose = Se3::new(
        Mat3::IDENTITY,
        Vec3::new(2.0, 0.0, 0.0).expect("the box translation is finite"),
    )
    .expect("the box pose is valid");
    let mut scene = Scene::default();
    scene
        .add_cuboid(Cuboid::new("box", box_pose, [8.0, 20.0, 20.0]).expect("the cuboid is valid"))
        .expect("the cuboid fits the scene");
    solver
        .update_world(scene)
        .expect("the scene fits the configured capacity");
    let kinematics = solver.kinematics().clone();
    let goal = tool_goal(&kinematics, &[1.1, 0.4]);

    let knot_count = 12;
    let dof = 2;
    let start = [0.3f32, 0.2];
    let end = [1.1f32, 0.4];
    // Before perturbing anything, the objective must reproduce `path_cost`
    // exactly: `evaluate_cspace_seed` builds the same linear control polygon
    // and evaluates the same three terms with a goal on every tool frame.
    let seed_evaluation = solver
        .evaluate_cspace_seed(&joint_state(&start), &joint_state(&end), &joint_state(&end))
        .expect("the seed evaluation runs");
    let mut linear = vec![0.0f32; (knot_count - 2) * dof];
    for row in 0..knot_count - 2 {
        let alpha = (row + 1) as f32 / (knot_count - 1) as f32;
        linear[row * dof] = start[0] + alpha * (end[0] - start[0]);
        linear[row * dof + 1] = start[1] + alpha * (end[1] - start[1]);
    }
    let mut parameters = vec![0.0f32; (knot_count - 2) * dof];
    for row in 0..knot_count - 2 {
        let alpha = (row + 1) as f32 / (knot_count - 1) as f32;
        parameters[row * dof] = start[0] + alpha * (end[0] - start[0]);
        parameters[row * dof + 1] = start[1] + alpha * (end[1] - start[1]);
    }
    // Push three interior rows off the straight line so the derivative channels
    // carry a non-zero cotangent through the squared-l2 terms. The values stay
    // below the position activation band; the c-space cost they contribute is
    // the l2 block, not a bound.
    for row in 4..7 {
        parameters[row * dof] = 1.0;
    }

    let mut objective =
        TrajectoryObjective::new(&mut solver, goal, &start, &end).expect("the objective builds");
    assert_eq!(objective.knot_count(), knot_count);
    assert_eq!(objective.dimension(), parameters.len());

    let mut gradient = vec![0.0f32; parameters.len()];
    let linear_value = objective
        .evaluate(&linear, &mut gradient)
        .expect("the linear objective evaluates");
    assert!(
        (linear_value.cost - seed_evaluation.cost).abs() <= 1e-4 * seed_evaluation.cost.abs(),
        "objective cost {} must match the seed evaluation {}",
        linear_value.cost,
        seed_evaluation.cost
    );
    assert!(
        (linear_value.collision_cost - seed_evaluation.collision_cost).abs() <= 1e-4,
        "collision term {} must match {}",
        linear_value.collision_cost,
        seed_evaluation.collision_cost
    );
    assert!(
        (linear_value.pose_cost - seed_evaluation.pose_cost).abs() <= 1e-4,
        "pose term {} must match {}",
        linear_value.pose_cost,
        seed_evaluation.pose_cost
    );
    let value = objective
        .evaluate(&parameters, &mut gradient)
        .expect("the objective evaluates");
    assert!(
        value.cspace_cost > 0.0,
        "the c-space bound term must contribute: {value:?}"
    );
    assert!(
        value.collision_cost > 0.0,
        "the cuboid must be penetrated somewhere on the path: {value:?}"
    );
    assert!(
        value.pose_cost > 0.0,
        "the terminal tool goal must contribute: {value:?}"
    );
    assert!(!value.feasible, "the slab must make the path infeasible");

    // The same evaluation through the optimizer trait must agree, so a later
    // bounded L-BFGS-B can consume this object unchanged.
    let mut trait_gradient = vec![0.0f32; parameters.len()];
    let trait_cost = curobo_optim::Objective::value_and_gradient(
        &mut objective,
        &parameters,
        &mut trait_gradient,
    )
    .expect("the objective implements the optimizer trait");
    assert_eq!(trait_cost, value.cost);
    assert_eq!(trait_gradient, gradient);

    assert_knot_gradient_matches_fd(&mut objective, &parameters, &gradient);
}

fn interior_rows(controls: &Tensor, dof: usize) -> Vec<f32> {
    let knots = controls.shape()[1];
    controls.data()[dof..(knots - 1) * dof].to_vec()
}

fn linear_interior(start: &[f32], end: &[f32], knot_count: usize) -> Vec<f32> {
    let dof = start.len();
    let mut rows = vec![0.0f32; (knot_count - 2) * dof];
    for row in 0..knot_count - 2 {
        let alpha = (row + 1) as f32 / (knot_count - 1) as f32;
        for joint in 0..dof {
            rows[row * dof + joint] = start[joint] + alpha * (end[joint] - start[joint]);
        }
    }
    rows
}

#[test]
fn trajopt_golden_bounded_descent_reduces_cost_and_tool_pose_residual() {
    // Pre-change the relaxation moved every interior row a fixed fraction of
    // the way to the goal and never evaluated the tool-pose term, so the
    // terminal residual did not strictly decrease under a descent it could
    // report. This fixture requires both: a joint goal whose tool pose differs
    // from the seeded path, and a solve that has to accept at least three steps.
    let kinematics = two_link_kinematics(false);
    let mut solver = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let start = [0.2f32, 0.15];
    let goal = [0.9f32, -0.55];
    let goal_pose = tool_goal(&kinematics, &goal);
    let knot_count = TrajOptConfig::default().trajectory_steps + 1;

    let (before, before_params) = {
        let mut objective = TrajectoryObjective::new(&mut solver, goal_pose.clone(), &start, &goal)
            .expect("the objective builds");
        let params = linear_interior(&start, &goal, knot_count);
        let mut gradient = vec![0.0f32; objective.dimension()];
        let value = objective
            .evaluate(&params, &mut gradient)
            .expect("the seeded objective evaluates");
        (value, params)
    };
    assert!(
        before.pose_cost > 0.0,
        "the seeded path must carry a non-zero terminal tool-pose residual: {before:?}"
    );

    let result = solver
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the bounded c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert!(
        result.iterations() >= 3,
        "the descent accepted only {} iterations",
        result.iterations()
    );
    let controls = result
        .control_points()
        .expect("a successful solve owns its control polygon");
    let after_params = interior_rows(controls, start.len());
    let after = {
        let mut objective = TrajectoryObjective::new(&mut solver, goal_pose, &start, &goal)
            .expect("the objective rebuilds");
        let mut gradient = vec![0.0f32; objective.dimension()];
        objective
            .evaluate(&after_params, &mut gradient)
            .expect("the solved objective evaluates")
    };
    assert!(
        after.cost < before.cost,
        "total cost must decrease: {} -> {}",
        before.cost,
        after.cost
    );
    assert!(
        after.pose_cost < before.pose_cost,
        "tool-pose residual must decrease: {} -> {}",
        before.pose_cost,
        after.pose_cost
    );
    assert_eq!(before_params.len(), after_params.len());
    // Guards, not discriminators. The pinned control rows never moved. The
    // dense endpoint is not a control row: the cubic stops short of its last
    // controls, so it is `1/6 c[K-4] + 4/6 c[K-3] + 1/6 c[K-2]`. This fixture
    // measures 1.8e-5 rad of worst-joint offset from the goal knot, and the
    // terminal joint target keeps it under the 0.05 rad guard.
    assert_eq!(
        controls.data()[..start.len()],
        start,
        "the first control row is pinned to the start"
    );
    assert_eq!(
        controls.data()[(knot_count - 1) * start.len()..],
        goal,
        "the last control row is pinned to the goal"
    );
    let positions = result
        .positions()
        .expect("a successful solve owns dense states");
    let steps = positions.shape()[1];
    let dense_end = &positions.data()[(steps - 1) * start.len()..steps * start.len()];
    let dense_offset = dense_end
        .iter()
        .zip(goal.iter())
        .map(|(value, target)| (value - target).abs())
        .fold(0.0f32, f32::max);
    assert!(
        dense_offset <= 0.05,
        "the dense endpoint must stay near the goal knot, offset {dense_offset}"
    );
    // Timing invariant. Until retiming landed this guard was
    // `dt ∈ (0, knot_dt]` with `dt = max_dt = 0.05`, 29 samples, duration 1.4 s
    // for the uniform schedule. This fixture retimes to a duration of 1.887 s
    // over 39 samples at `dt = 0.049667` s. A retimed result states its own knot
    // table instead: the duration must equal that table's last node, and dense
    // sampling still honors `max_dt`.
    let timing = result
        .time_opt_timing()
        .expect("a retimed solve carries its schedule");
    let last = *timing
        .time()
        .data()
        .last()
        .expect("the time table has nodes");
    eprintln!(
        "T6D duration={} last={} dt={} samples={}",
        result.duration(),
        last,
        result.dt(),
        result.valid_steps()
    );
    assert!(
        (result.duration() - last).abs() <= 1e-4 * last.abs().max(1.0),
        "duration {} must equal the retimed last knot {last}",
        result.duration()
    );
    let dt = result.dt();
    assert!(dt > 0.0 && dt <= TrajOptConfig::default().max_dt);
}

#[test]
fn trajopt_golden_bounded_descent_escapes_a_blocked_straight_line() {
    // Pre-change the relaxation kept the seeded straight line, so the cuboid on
    // it made the solve return no solution. The bounded descent has to bend the
    // interior rows until the dense path clears the box with an exact zero
    // collision cost; the assertion is not weakened if it cannot.
    let kinematics = two_link_kinematics(true);
    let mut solver = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let start = [0.0f32, 0.0];
    let goal = [1.2f32, 0.6];
    let mid = [0.5 * (start[0] + goal[0]), 0.5 * (start[1] + goal[1])];
    let box_pose = tool_pose(&kinematics, &mid);
    let translation = [
        box_pose.position().data()[0],
        box_pose.position().data()[1],
        0.0,
    ];
    let mut scene = Scene::default();
    scene
        .add_cuboid(
            Cuboid::new(
                "blocker",
                Se3::new(
                    Mat3::IDENTITY,
                    Vec3::new(translation[0], translation[1], translation[2])
                        .expect("the box translation is finite"),
                )
                .expect("the box pose is valid"),
                [0.2, 0.2, 0.2],
            )
            .expect("the cuboid is valid"),
        )
        .expect("the cuboid fits the scene");
    solver
        .update_world(scene)
        .expect("the scene fits the configured capacity");
    let goal_pose = tool_goal(&kinematics, &goal);
    let knot_count = TrajOptConfig::default().trajectory_steps + 1;

    let seeded = {
        let mut objective = TrajectoryObjective::new(&mut solver, goal_pose.clone(), &start, &goal)
            .expect("the objective builds");
        let params = linear_interior(&start, &goal, knot_count);
        let mut gradient = vec![0.0f32; objective.dimension()];
        let value = objective
            .evaluate(&params, &mut gradient)
            .expect("the seeded objective evaluates");
        (value, params)
    };
    assert!(
        seeded.0.collision_cost > 0.0,
        "the fixture must place the box on the seeded line: {:?}",
        seeded.0
    );

    let result = solver
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the bounded c-space solve runs");
    assert!(
        result.is_success(),
        "the solve must escape the box, reason {:?}",
        result.reason()
    );
    let controls = result
        .control_points()
        .expect("a successful solve owns its control polygon");
    let after = {
        let mut objective = TrajectoryObjective::new(&mut solver, goal_pose, &start, &goal)
            .expect("the objective rebuilds");
        let mut gradient = vec![0.0f32; objective.dimension()];
        objective
            .evaluate(&interior_rows(controls, start.len()), &mut gradient)
            .expect("the solved objective evaluates")
    };
    assert_eq!(
        after.collision_cost, 0.0,
        "the solved path must have an exact zero collision cost, found {:?} (seeded {:?})",
        after, seeded.0
    );
    assert!(after.pose_cost < seeded.0.pose_cost);
    assert!(result.iterations() >= 3);
    assert_eq!(controls.data()[..start.len()], start);
    assert_eq!(controls.data()[(knot_count - 1) * start.len()..], goal);
    let positions = result
        .positions()
        .expect("a successful solve owns dense states");
    let steps = positions.shape()[1];
    let dense_end = &positions.data()[(steps - 1) * start.len()..steps * start.len()];
    let dense_offset = dense_end
        .iter()
        .zip(goal.iter())
        .map(|(value, target)| (value - target).abs())
        .fold(0.0f32, f32::max);
    assert!(
        dense_offset <= 0.05,
        "the dense endpoint must stay near the goal knot, offset {dense_offset}"
    );
    // Timing invariant. Until retiming landed this guard was
    // `dt ∈ (0, knot_dt]` with `dt = max_dt = 0.05`, 29 samples, duration 1.4 s
    // for the uniform schedule. This fixture retimes to a duration of 22.021 s
    // over 442 samples at `dt = 0.049934` s, because the detour needs far more
    // acceleration and jerk time. A retimed result states its own knot table
    // instead: the duration must equal that table's last node, and dense
    // sampling still honors `max_dt`.
    let timing = result
        .time_opt_timing()
        .expect("a retimed solve carries its schedule");
    let last = *timing
        .time()
        .data()
        .last()
        .expect("the time table has nodes");
    eprintln!(
        "T6D duration={} last={} dt={} samples={}",
        result.duration(),
        last,
        result.dt(),
        result.valid_steps()
    );
    assert!(
        (result.duration() - last).abs() <= 1e-4 * last.abs().max(1.0),
        "duration {} must equal the retimed last knot {last}",
        result.duration()
    );
    let dt = result.dt();
    assert!(dt > 0.0 && dt <= TrajOptConfig::default().max_dt);
}

#[test]
fn trajopt_golden_multi_tool_frame_goal_matches_fk_for_every_frame() {
    // `goal_tool_pose` must forward-kinematics the whole [1, 1, links, *]
    // layout. Reusing frame 0 for every frame (the pre-fix behaviour) would ask
    // tool2 to reach tool's pose, which this fixture makes impossible because
    // the two fixed frames have different origins and rotations.
    let kinematics = two_tool_kinematics();
    let solver = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    assert_eq!(solver.joint_names().len(), 2);
    let state = joint_state(&[0.4, -0.7]);
    let goal = solver
        .goal_tool_pose(&state)
        .expect("the multi-frame goal builds");
    let forward = kinematics.forward(&state).expect("forward kinematics runs");
    let tool = forward.tool_poses();
    assert_eq!(tool.position().shape(), &[1, 1, 2, 3]);
    assert_eq!(tool.quaternion().shape(), &[1, 1, 2, 4]);
    assert_eq!(goal.tool_frames(), &["tool".to_owned(), "tool2".to_owned()]);
    assert_eq!(goal.position().shape(), &[1, 1, 2, 1, 3]);
    assert_eq!(goal.quaternion().shape(), &[1, 1, 2, 1, 4]);
    let expected_position = tool.position().data();
    let expected_quaternion = tool.quaternion().data();
    let goal_position = goal.position().data();
    let goal_quaternion = goal.quaternion().data();
    for frame in 0..2 {
        let goal_position_row = &goal_position[frame * 3..frame * 3 + 3];
        let expected_position_row = &expected_position[frame * 3..frame * 3 + 3];
        assert!(
            goal_position_row
                .iter()
                .zip(expected_position_row)
                .all(|(value, expected)| (value - expected).abs() <= 1e-6),
            "frame {frame} goal position {goal_position_row:?} != fk {expected_position_row:?}"
        );
        let goal_quaternion_row = &goal_quaternion[frame * 4..frame * 4 + 4];
        let expected_quaternion_row = &expected_quaternion[frame * 4..frame * 4 + 4];
        assert!(
            goal_quaternion_row
                .iter()
                .zip(expected_quaternion_row)
                .all(|(value, expected)| (value - expected).abs() <= 1e-6),
            "frame {frame} goal quaternion {goal_quaternion_row:?} != fk {expected_quaternion_row:?}"
        );
    }
}

#[test]
fn trajopt_golden_joint_goal_attraction_lands_on_the_goal_configuration() {
    // A redundant goal for the joint-space solve: only the terminal joint
    // target can decide where the arm stops, because the tool pose does not
    // constrain the null space. Pre-fix (target attraction disabled) the same
    // fixture measured 0.107 rad of worst-joint error on the terminal dense
    // sample; with the attraction it measures 5.9e-5 rad. The guard is 0.05 rad
    // per joint on the terminal dense sample, which is the configuration the
    // caller actually receives.
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model loads");
    let mut solver = TrajOptSolver::new(Kinematics::new(model), TrajOptConfig::default())
        .expect("the Franka solver builds");
    let start = joint_state(&[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]);
    let goal_values = [0.3f32, -0.3, 0.3, -0.3, 0.3, 0.3, 0.3];
    let goal = joint_state(&goal_values);
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the Franka c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    let positions = result
        .positions()
        .expect("a successful solve owns dense states");
    let steps = positions.shape()[1];
    let last = &positions.data()[(steps - 1) * goal_values.len()..steps * goal_values.len()];
    let worst = last
        .iter()
        .zip(goal_values.iter())
        .map(|(value, target)| (value - target).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= 0.05,
        "the terminal configuration must be within 0.05 rad of the goal, worst joint {worst}: {last:?}"
    );
}

#[test]
fn trajopt_golden_failed_evaluation_does_not_wedge_the_optimizer() {
    // The optimizer state is borrowed out of the solver for one solve. A goal
    // naming a tool frame the pose cost does not know makes the evaluation
    // fail after that borrow started; the solve must report the typed cost
    // error and leave the solver usable, not strand the optimizer as `None`.
    use curobo_cost::CostError;

    let kinematics = two_link_kinematics(false);
    let mut solver = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let start = [0.1f32, 0.2];
    let goal = [0.6f32, -0.4];
    let bad_goal = GoalToolPose::from_poses(
        &[("missing_tool".to_owned(), tool_pose(&kinematics, &goal))],
        1,
    )
    .expect("the goal builds without model validation");
    let mut dt = 0.0f32;
    let mut cost = 0.0f32;
    let mut duration = 0.0f32;
    let mut iterations = 0usize;
    let mut scratch = curobo_solver::TrajOptScratch {
        dt: &mut dt,
        cost: &mut cost,
        duration: &mut duration,
        iterations: &mut iterations,
    };
    let mut positions = Vec::new();
    let error = solver
        .solve_cspace_values(&start, &goal, &bad_goal, &mut positions, &mut scratch)
        .expect_err("the unknown goal frame must fail the evaluation");
    match error {
        // The pose cost reports its own configured frame as the one its
        // `frames` argument lacks, which is still the typed variant.
        TrajOptError::Cost(CostError::MissingToolFrame { frame }) => {
            assert_eq!(frame, "tool");
        }
        other => panic!("expected the typed missing-frame cost error, got {other:?}"),
    }

    // A later normal solve on the same solver must succeed.
    let result = solver
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the solver still runs after a failed evaluation");
    assert!(result.is_success(), "{:?}", result.reason());
    // And the allocating-free values path must also work again.
    let good_goal = solver
        .goal_tool_pose(&joint_state(&goal))
        .expect("the good goal builds");
    let mut dt = 0.0f32;
    let mut cost = 0.0f32;
    let mut duration = 0.0f32;
    let mut iterations = 0usize;
    let mut scratch = curobo_solver::TrajOptScratch {
        dt: &mut dt,
        cost: &mut cost,
        duration: &mut duration,
        iterations: &mut iterations,
    };
    let mut positions = Vec::new();
    assert!(
        solver
            .solve_cspace_values(&start, &goal, &good_goal, &mut positions, &mut scratch)
            .expect("the recovered values solve runs")
    );
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let tolerance = 1e-4 * expected.abs().max(1.0e-6);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} vs {expected} exceeds {tolerance}"
    );
}

#[test]
fn trajopt_golden_result_terms_match_the_seed_breakdown() {
    // The result contract has to expose the same per-term split the seed
    // evaluator reports for the same controls, so a caller can reason about a
    // solve with the numbers `evaluate_cspace_seed` documents.
    let kinematics = two_link_kinematics(true);
    let mut solver = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let start = [0.1f32, 0.2];
    let goal = [0.6f32, -0.4];
    let start_state = joint_state(&start);
    let goal_state = joint_state(&goal);
    let seeded = solver
        .evaluate_cspace_seed(&start_state, &goal_state, &goal_state)
        .expect("the seeded breakdown evaluates");
    let knot_count = TrajOptConfig::default().trajectory_steps + 1;
    let seed = linear_interior(&start, &goal, knot_count);
    let objective_value = {
        let mut objective =
            TrajectoryObjective::new(&mut solver, tool_goal(&kinematics, &goal), &start, &goal)
                .expect("the objective builds");
        let mut gradient = vec![0.0f32; objective.dimension()];
        objective
            .evaluate(&seed, &mut gradient)
            .expect("the seeded objective evaluates")
    };
    assert_close(objective_value.cost, seeded.cost, "seed total");
    assert_close(
        objective_value.cspace_cost,
        seeded.cspace_cost,
        "seed cspace",
    );
    assert_close(
        objective_value.collision_cost,
        seeded.collision_cost,
        "seed scene collision",
    );
    assert_close(
        objective_value.self_collision_cost,
        seeded.self_collision_cost,
        "seed self collision",
    );
    assert_close(
        objective_value.pose_cost,
        seeded.pose_cost,
        "seed tool pose",
    );
    assert_close(
        objective_value.position_error,
        seeded.position_error,
        "seed position error",
    );
    assert_close(
        objective_value.rotation_error,
        seeded.rotation_error,
        "seed rotation error",
    );

    // A solve exposes the same split for the controls it actually returned.
    let result = solver
        .solve_cspace(&start_state, &goal_state)
        .expect("the c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    let controls = result
        .control_points()
        .expect("a successful solve owns its controls");
    let after = {
        let mut objective =
            TrajectoryObjective::new(&mut solver, tool_goal(&kinematics, &goal), &start, &goal)
                .expect("the objective rebuilds");
        let mut gradient = vec![0.0f32; objective.dimension()];
        objective
            .evaluate(&interior_rows(controls, start.len()), &mut gradient)
            .expect("the solved objective evaluates")
    };
    assert_close(result.cost(), after.cost, "result total");
    assert_close(result.cspace_cost(), after.cspace_cost, "result cspace");
    assert_close(
        result.collision_cost(),
        after.collision_cost,
        "result scene collision",
    );
    assert_close(
        result.self_collision_cost(),
        after.self_collision_cost,
        "result self collision",
    );
    assert_close(result.pose_cost(), after.pose_cost, "result tool pose");
    assert_close(
        result.position_error(),
        after.position_error,
        "result position error",
    );
    assert_close(
        result.rotation_error(),
        after.rotation_error,
        "result rotation error",
    );
}

#[test]
fn trajopt_golden_goal_reached_uses_terminal_pose_tolerances() {
    // A converged pose solve reaches the terminal tolerances. The same fixture
    // with the terminal terms disabled keeps solver success but leaves the
    // terminal tool position out of tolerance, so `goal_reached` is the surface
    // that distinguishes the two. A joint goal is never judged by that pose
    // tolerance: it reports the joint distance instead.
    use curobo_solver::TrajectoryGoal;

    let kinematics = two_link_kinematics(false);
    let start = joint_state(&[0.1, 0.2]);
    let goal_pose = tool_goal(&kinematics, &[0.5, -0.4]);
    let mut strict = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let converged = strict
        .solve_pose(&start, &goal_pose)
        .expect("the strict pose solve runs");
    assert!(converged.is_success());
    assert!(converged.goal_reached());
    assert_eq!(converged.goal(), TrajectoryGoal::Pose);
    assert!(converged.position_error() <= TrajOptConfig::default().position_tolerance);

    let mut loose = TrajOptSolver::new(
        kinematics.clone(),
        TrajOptConfig {
            pose_weight: 0.0,
            cspace_target_weight: 0.0,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    let out_of_tolerance = loose
        .solve_pose(&start, &goal_pose)
        .expect("the loose pose solve runs");
    assert!(out_of_tolerance.is_success());
    assert!(!out_of_tolerance.goal_reached());
    assert!(
        out_of_tolerance.position_error() > TrajOptConfig::default().position_tolerance,
        "the fixture must leave the pose out of tolerance, found {}",
        out_of_tolerance.position_error()
    );

    let joint_result = loose
        .solve_cspace(&start, &joint_state(&[0.5, -0.4]))
        .expect("the joint solve runs");
    assert!(joint_result.is_success());
    assert_eq!(joint_result.goal(), TrajectoryGoal::Joint);
    assert!(joint_result.goal_reached());
    assert!(
        joint_result.position_error() > TrajOptConfig::default().position_tolerance,
        "the joint solve is not judged by the tool-pose tolerance"
    );
}

#[test]
fn trajopt_golden_franka_start_pose_has_zero_self_collision() {
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model loads");
    let mut solver = TrajOptSolver::new(Kinematics::new(model), TrajOptConfig::default())
        .expect("the Franka solver builds");
    assert_eq!(solver.kinematics().num_spheres(), 65);
    let start = joint_state(&[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]);
    let evaluation = solver
        .evaluate_cspace_seed(&start, &start, &start)
        .expect("the nominal seed evaluates");
    assert_eq!(
        evaluation.self_collision_cost, 0.0,
        "the nominal Franka pose must not self-collide: {evaluation:?}"
    );
}

#[test]
fn trajopt_golden_self_colliding_seed_is_repaired() {
    // Two collision-free Franka configurations whose straight interpolation
    // folds the arm onto itself. The seed is forced into self-collision at
    // `1e4` weight; the bounded solve has to bend the interior rows until the
    // dense self-collision cost is exactly zero.
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model loads");
    let mut solver = TrajOptSolver::new(
        Kinematics::new(model),
        TrajOptConfig {
            self_collision_weight: 1.0e5,
            ..TrajOptConfig::default()
        },
    )
    .expect("the Franka solver builds");
    let start = joint_state(&[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]);
    let goal = joint_state(&[
        -1.2693924, 1.7474833, -1.7556727, -2.5453086, -1.1457784, 0.46257612, 0.5884857,
    ]);
    let seeded_self = solver
        .evaluate_cspace_seed(&start, &goal, &goal)
        .expect("the seeded breakdown evaluates")
        .self_collision_cost;
    assert!(
        seeded_self > 0.0,
        "the fixture must force the linear seed into self-collision, found {seeded_self}"
    );
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert_eq!(
        result.self_collision_cost(),
        0.0,
        "the solved path must be self-collision free, seeded {seeded_self}"
    );
    assert!(
        result.cost() < seeded_self,
        "the solve must strictly reduce the cost: {} vs seeded self {}",
        result.cost(),
        seeded_self
    );
}

#[test]
fn trajopt_golden_sphereless_model_skips_self_collision() {
    // The manager registers self-collision disabled for a model without
    // spheres, so the sphere-less fixtures keep their previous behaviour and a
    // solve reports an exact zero self-collision term.
    let kinematics = two_link_kinematics(false);
    assert_eq!(kinematics.num_spheres(), 0);
    let mut solver =
        TrajOptSolver::new(kinematics, TrajOptConfig::default()).expect("the solver builds");
    let result = solver
        .solve_cspace(&joint_state(&[0.0, 0.0]), &joint_state(&[0.6, -0.4]))
        .expect("the c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert_eq!(result.self_collision_cost(), 0.0);
}

#[test]
fn trajopt_golden_config_surface_is_validated_and_retime_keeps_the_solve() {
    let default = TrajOptConfig::default();
    assert_eq!(default.num_seeds, 1);
    assert_eq!(default.self_collision_weight, 1.0e4);
    assert_eq!(default.position_tolerance, 0.005);
    assert_eq!(default.rotation_tolerance, 0.05);
    assert!(default.retime);

    for (cfg, expected) in [
        (
            TrajOptConfig {
                self_collision_weight: -1.0,
                ..default.clone()
            },
            "self_collision_weight must be finite and nonnegative",
        ),
        (
            TrajOptConfig {
                position_tolerance: 0.0,
                ..default.clone()
            },
            "position_tolerance must be finite and positive",
        ),
        (
            TrajOptConfig {
                rotation_tolerance: f32::NAN,
                ..default.clone()
            },
            "rotation_tolerance must be finite and positive",
        ),
        (
            TrajOptConfig {
                num_seeds: 0,
                ..default.clone()
            },
            "num_seeds must be positive",
        ),
    ] {
        assert_eq!(cfg.validate(), Err(expected));
    }

    // `retime` is active: it changes the physical schedule, not the solve.
    let kinematics = two_link_kinematics(false);
    let mut with_retime =
        TrajOptSolver::new(kinematics.clone(), default.clone()).expect("the solver builds");
    let mut without_retime = TrajOptSolver::new(
        kinematics,
        TrajOptConfig {
            retime: false,
            ..default
        },
    )
    .expect("the solver builds");
    let start = joint_state(&[0.0, 0.0]);
    let goal = joint_state(&[0.6, -0.4]);
    let retimed = with_retime
        .solve_cspace(&start, &goal)
        .expect("the retimed solve runs");
    let uniform = without_retime
        .solve_cspace(&start, &goal)
        .expect("the uniform solve runs");
    assert!(retimed.is_success() && uniform.is_success());
    // The optimization itself is identical: same controls, same cost.
    assert_eq!(retimed.control_points(), uniform.control_points());
    assert_eq!(retimed.cost().to_bits(), uniform.cost().to_bits());
    assert_eq!(retimed.iterations(), uniform.iterations());
    // Only the schedule differs. `retime = false` reproduces the previous
    // uniform schedule exactly: `dt = max_dt` and no time-opt table.
    assert!(uniform.time_opt_timing().is_none());
    assert_eq!(uniform.dt().to_bits(), default.max_dt.to_bits());
    let retimed_timing = retimed
        .time_opt_timing()
        .expect("the retimed solve carries its schedule");
    let last = *retimed_timing
        .time()
        .data()
        .last()
        .expect("the time table has nodes");
    assert!(
        (retimed.duration() - last).abs() <= 1e-4 * last.abs().max(1.0),
        "duration {} must equal the retimed last knot {last}",
        retimed.duration()
    );
    assert!(retimed.dt() > 0.0 && retimed.dt() <= default.max_dt);
}

#[test]
fn trajopt_golden_retimed_schedule_is_nonuniform() {
    // A path with speed variation retimes into a squared-speed law whose
    // integrated time table is not uniform in progress. `retime = false` keeps
    // the previous uniform schedule exactly.
    let kinematics = two_link_kinematics(false);
    let mut retimed = TrajOptSolver::new(kinematics.clone(), TrajOptConfig::default())
        .expect("the solver builds");
    let mut uniform = TrajOptSolver::new(
        kinematics,
        TrajOptConfig {
            retime: false,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    let start = joint_state(&[0.1, 0.2]);
    let goal = joint_state(&[0.6, -0.4]);
    let result = retimed
        .solve_cspace(&start, &goal)
        .expect("the retimed solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    let timing = result
        .time_opt_timing()
        .expect("the retimed solve carries its schedule");
    let nodes = timing.time().data();
    assert!(nodes.len() >= 2);
    let duration = nodes[nodes.len() - 1];
    assert!(
        (result.duration() - duration).abs() <= 1e-4 * duration.abs().max(1.0),
        "duration {} must equal the schedule's last node {duration}",
        result.duration()
    );
    let mut smallest = f32::INFINITY;
    let mut largest = 0.0f32;
    for pair in nodes.windows(2) {
        let gap = pair[1] - pair[0];
        assert!(gap >= 0.0, "the time table must be nondecreasing");
        smallest = smallest.min(gap);
        largest = largest.max(gap);
    }
    eprintln!(
        "T6 nonuniform: duration={} min_gap={smallest} max_gap={largest} ratio={}",
        result.duration(),
        largest / smallest
    );
    assert!(
        largest > 1.05 * smallest,
        "the retimed schedule must space progress nodes unevenly, min {smallest} max {largest}"
    );
    assert!(result.dt() > 0.0 && result.dt() <= TrajOptConfig::default().max_dt);

    let baseline = uniform
        .solve_cspace(&start, &goal)
        .expect("the uniform solve runs");
    assert!(baseline.time_opt_timing().is_none());
    assert_eq!(
        baseline.dt().to_bits(),
        TrajOptConfig::default().max_dt.to_bits()
    );
    assert_eq!(result.control_points(), baseline.control_points());
}

#[test]
fn trajopt_golden_multi_seed_picks_the_better_bulged_seed() {
    // A blocked corridor with a deliberately small optimization budget: the
    // linear seed (index 0) converges to a cost of 3.176e-3, the first bulged
    // seed (index 1) reaches 2.206e-5, and the second (index 2) stalls at
    // 1.166e-2. Multi-seed selection must return seed 1's trajectory, which is
    // 144x cheaper than the linear-only solve at the same budget, and it must do
    // so deterministically (the seed rule is closed form, no RNG).
    let config = TrajOptConfig {
        num_seeds: 3,
        initial_max_iters: 2,
        finetune_max_iters: 1,
        outer_iterations: 1,
        ..TrajOptConfig::default()
    };
    let kinematics = two_link_kinematics(true);
    let start = [0.2f32, 0.1];
    let goal = [0.9f32, -0.3];
    let make_scene = || {
        let mut scene = Scene::default();
        scene
            .add_cuboid(
                Cuboid::new(
                    "blocker",
                    Se3::new(Mat3::IDENTITY, Vec3::new(0.9, 0.35, 0.0).expect("finite"))
                        .expect("valid"),
                    [0.2, 0.2, 0.2],
                )
                .expect("valid"),
            )
            .expect("fits");
        scene
    };
    let build = |num_seeds: usize| {
        let mut solver = TrajOptSolver::new(
            kinematics.clone(),
            TrajOptConfig {
                num_seeds,
                ..config.clone()
            },
        )
        .expect("the solver builds");
        solver
            .update_world(make_scene())
            .expect("the scene fits the configured capacity");
        solver
    };

    let mut first = build(3);
    let a = first
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the multi-seed solve runs");
    assert!(a.is_success(), "{:?}", a.reason());
    let seeds = a.seeds().expect("a multi-seed solve reports its seeds");
    assert_eq!(seeds.len(), 3);
    assert!(seeds[0].feasible && seeds[1].feasible && seeds[2].feasible);
    assert!(
        seeds[1].cost < seeds[0].cost,
        "the bulged seed must beat the linear seed: {:?}",
        seeds
    );
    assert_eq!(
        a.cost().to_bits(),
        seeds[1].cost.to_bits(),
        "the result must return the cheapest seed: {:?}",
        seeds
    );
    let cheapest = seeds
        .iter()
        .filter(|seed| seed.feasible)
        .map(|seed| seed.cost)
        .fold(f32::INFINITY, f32::min);
    assert_eq!(a.cost().to_bits(), cheapest.to_bits());

    // A second identical run returns the same trajectory and the same seed
    // ranking: no RNG, no hash-order dependence.
    let mut second = build(3);
    let b = second
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the repeated multi-seed solve runs");
    assert_eq!(a.cost().to_bits(), b.cost().to_bits());
    assert_eq!(a.seeds(), b.seeds());
    assert_eq!(a.control_points(), b.control_points());

    // The single-seed contract is untouched: same budget returns exactly the
    // linear seed's cost and exposes no seed list.
    let mut single = build(1);
    let c = single
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the single-seed solve runs");
    assert!(c.is_success());
    assert!(c.seeds().is_none());
    assert_eq!(c.cost().to_bits(), seeds[0].cost.to_bits());

    // The owned IK endpoint seeder is unchanged (its argument is `return_seeds`,
    // not a seed count), but the pose solve still ranks its trajectory seeds.
    let goal_pose = tool_goal(&kinematics, &goal);
    let mut pose_solver = build(3);
    let pose = pose_solver
        .solve_pose(&joint_state(&start), &goal_pose)
        .expect("the multi-seed pose solve runs");
    assert!(pose.is_success(), "{:?}", pose.reason());
    assert_eq!(
        pose.seeds().map(<[curobo_solver::TrajOptSeed]>::len),
        Some(3)
    );
}

#[test]
fn trajopt_golden_state_cspace_matches_the_cost_crate() {
    use curobo_cost::{StateCSpaceCost, StateCSpaceInputs};
    use curobo_trajectory::{InterpolationPlan, InterpolationRequest, interpolate_into};
    use curobo_types::{SplineTrajectory, Tensor, TrajectoryTiming, UniformTiming};

    let kinematics = two_link_kinematics(false);
    let mut solver = TrajOptSolver::new(
        kinematics,
        TrajOptConfig {
            cspace_state: true,
            retime: false,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    let start = [0.1f32, 0.2];
    let goal = [0.6f32, -0.4];
    let result = solver
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the state c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());

    // Rebuild the exact dense states of the returned polygon and evaluate the
    // same STATE term through `curobo-cost` directly.
    let controls = result
        .control_points()
        .expect("a successful solve owns its controls");
    let knot_dt = TrajOptConfig::default().knot_dt;
    let spline = SplineTrajectory::new(
        controls.clone(),
        solver.joint_names().to_vec(),
        TrajectoryTiming::Uniform(
            UniformTiming::new(Tensor::filled(&[1], knot_dt).expect("valid")).expect("valid"),
        ),
    )
    .expect("the spline rebuilds");
    let plan =
        InterpolationPlan::new(&spline, InterpolationRequest::new(0.05)).expect("the plan builds");
    let mut buffer = plan.allocate().expect("the buffer allocates");
    let mut workspace =
        curobo_trajectory::InterpolationWorkspace::new(plan.dof()).expect("the workspace builds");
    interpolate_into(&spline, plan, &mut buffer, &mut workspace).expect("the interpolation runs");
    let dt = [plan.dt().expect("a moving plan has an interval")];
    let target_row = Tensor::new(&[1, 2], goal.to_vec()).expect("the target row builds");
    let reference = StateCSpaceCost::new(solver.cspace_cost().cfg().clone())
        .expect("the reference term builds");
    let output = reference
        .forward(
            &StateCSpaceInputs::new(
                buffer.position(),
                buffer.velocity(),
                buffer.acceleration(),
                buffer.jerk(),
                &dt,
            )
            .with_target(&target_row, &[0]),
        )
        .expect("the reference cost evaluates");
    let reference_cost = output.value.data().iter().copied().sum::<f32>();
    assert!(
        (reference_cost - result.cspace_cost()).abs() <= 1e-4 * reference_cost.abs().max(1.0),
        "the solver reports {} for the c-space term, curobo-cost reports {reference_cost}",
        result.cspace_cost()
    );
    assert!(result.cspace_cost() > 0.0);
}

#[test]
fn trajopt_golden_state_cspace_velocity_bound_pressure() {
    // Discriminating fixture attempt for the velocity bound: a joint delta of
    // 2.0 rad over 15 knot intervals at 0.1 s forces the physical minimum path
    // speed to 2.0 / 1.5 = 1.333 rad/s, above the model's 1 rad/s limit. With
    // pinned endpoints and a fixed span time no reshaping can lower the peak
    // below that average, so the STATE velocity cost stays active and the
    // solved peak cannot fall under the bound. The measured values are
    // reported instead of a bound assertion that cannot physically hold.
    let kinematics = two_link_kinematics(false);
    let mut solver = TrajOptSolver::new(
        kinematics,
        TrajOptConfig {
            cspace_state: true,
            retime: false,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    let start = [0.0f32, 0.0];
    let goal = [2.0f32, 0.0];
    let result = solver
        .solve_cspace(&joint_state(&start), &joint_state(&goal))
        .expect("the state c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    let positions = result.positions().expect("dense states");
    let samples = positions.shape()[1];
    let steps = samples.saturating_sub(1) as f32;
    let dt = result.dt();
    assert!(steps > 0.0 && dt > 0.0);
    // Rebuild the returned polygon as a uniform spline and read its physical
    // velocities, the same states the STATE cost sees.
    use curobo_trajectory::{InterpolationPlan, InterpolationRequest, interpolate_into};
    use curobo_types::{SplineTrajectory, Tensor, TrajectoryTiming, UniformTiming};
    let controls = result
        .control_points()
        .expect("a successful solve owns its controls");
    let spline = SplineTrajectory::new(
        controls.clone(),
        solver.joint_names().to_vec(),
        TrajectoryTiming::Uniform(
            UniformTiming::new(
                Tensor::filled(&[1], TrajOptConfig::default().knot_dt).expect("valid"),
            )
            .expect("valid"),
        ),
    )
    .expect("the spline rebuilds");
    let plan =
        InterpolationPlan::new(&spline, InterpolationRequest::new(0.05)).expect("the plan builds");
    let mut buffer = plan.allocate().expect("the buffer allocates");
    let mut workspace =
        curobo_trajectory::InterpolationWorkspace::new(plan.dof()).expect("the workspace builds");
    interpolate_into(&spline, plan, &mut buffer, &mut workspace).expect("the interpolation runs");
    let solved_peak = buffer
        .velocity()
        .data()
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()));
    let seeded_peak = goal[0].abs()
        / (((TrajOptConfig::default().trajectory_steps + 1) - 1) as f32
            * TrajOptConfig::default().knot_dt);
    // Measured on this fixture (state mode on, uniform timing): linear seed
    // peak 1.25 rad/s, solved peak 1.609 rad/s against a 1.0 rad/s bound. The
    // bound cannot be met because the endpoint delta over the fixed span sets a
    // floor of 2.0 / 1.5 = 1.333 rad/s and the terminal target pins the tail.
    // The assertions therefore record the pressure instead of claiming a
    // feasibility that the physics forbids.
    assert!(
        seeded_peak > 1.0 && solved_peak > 1.0,
        "the fixture must exceed the 1 rad/s velocity bound, seed {seeded_peak} solved {solved_peak}"
    );
    assert!(
        result.cspace_cost() > 0.0,
        "the STATE velocity/acceleration terms must contribute"
    );
}

#[test]
fn trajopt_golden_update_world_capacity_is_typed_and_atomic() {
    use curobo_collision::SceneCapacity;

    let mut solver = TrajOptSolver::new(two_link_kinematics(true), TrajOptConfig::default())
        .expect("the solver builds");
    let box_pose =
        Se3::new(Mat3::IDENTITY, Vec3::new(0.42, 0.28, 0.0).expect("finite")).expect("valid");
    let mut blocker = Scene::default();
    blocker
        .add_cuboid(Cuboid::new("box", box_pose, [0.2, 0.2, 0.2]).expect("valid"))
        .expect("fits");
    solver
        .update_world(blocker)
        .expect("a default-capacity world is accepted");
    let colliding = joint_state(&[0.6, -1.2]);
    let before = solver
        .solve_cspace(&colliding, &colliding)
        .expect("the colliding request returns a result");
    assert!(!before.is_success());

    // Above the solver's DEFAULT_SCENE_CAPACITY budget (64 cuboids).
    let over = Scene::new(SceneCapacity {
        cuboid: 65,
        ..SceneCapacity::default()
    });
    assert!(matches!(
        solver.update_world(over),
        Err(TrajOptError::InvalidInput(
            "scene capacity exceeds the configured scene capacity"
        ))
    ));
    // The previous world is still active.
    let after = solver
        .solve_cspace(&colliding, &colliding)
        .expect("the colliding request still returns a result");
    assert!(!after.is_success());

    solver
        .update_world(Scene::default())
        .expect("a same-capacity world is accepted");
    let goal = joint_state(&[0.1, 0.2]);
    let clear = solver
        .solve_cspace(&joint_state(&[0.0, 0.0]), &goal)
        .expect("the cleared solve runs");
    assert!(clear.is_success());
}

#[test]
fn trajopt_golden_position_only_knot_gradient_matches_finite_difference() {
    // The shipped default configuration is position-only c-space. This fixture
    // pins the whole-objective adjoint there: three interior rows inside the
    // joint-limit activation band (the same shape as the T1 artifact), a slab
    // the path penetrates, and a terminal tool goal. The derivative cotangents
    // of the STATE channels are exactly zero in this mode, so this is a
    // position-plus-scene-plus-pose FD check.
    let mut solver = TrajOptSolver::new(
        two_link_kinematics(true),
        TrajOptConfig {
            trajectory_steps: 11,
            collision_weight: 1.0,
            cspace_state: false,
            ..TrajOptConfig::default()
        },
    )
    .expect("the solver builds");
    assert!(!solver.cfg().cspace_state);
    let box_pose = Se3::new(
        Mat3::IDENTITY,
        Vec3::new(2.0, 0.0, 0.0).expect("the box translation is finite"),
    )
    .expect("the box pose is valid");
    let mut scene = Scene::default();
    scene
        .add_cuboid(Cuboid::new("box", box_pose, [8.0, 20.0, 20.0]).expect("the cuboid is valid"))
        .expect("the cuboid fits the scene");
    solver
        .update_world(scene)
        .expect("the scene fits the configured capacity");
    let kinematics = solver.kinematics().clone();
    let goal = tool_goal(&kinematics, &[1.1, 0.4]);
    let knot_count = 12;
    let dof = 2;
    let start = [0.3f32, 0.2];
    let end = [1.1f32, 0.4];
    let mut parameters = linear_interior(&start, &end, knot_count);
    for row in 4..7 {
        parameters[row * dof] = 3.2;
    }
    let mut objective =
        TrajectoryObjective::new(&mut solver, goal, &start, &end).expect("the objective builds");
    let mut gradient = vec![0.0f32; parameters.len()];
    let value = objective
        .evaluate(&parameters, &mut gradient)
        .expect("the objective evaluates");
    assert!(value.cspace_cost > 0.0, "{value:?}");
    assert!(value.collision_cost > 0.0, "{value:?}");
    assert!(value.pose_cost > 0.0, "{value:?}");
    assert_knot_gradient_matches_fd(&mut objective, &parameters, &gradient);
}
