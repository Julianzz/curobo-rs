// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Analytical and self-consistency checks of the CPU inverse dynamics.
//!
//! The two-link planar arm has a hand-derived mass matrix, Coriolis vector, and
//! gravity torque, so it fixes the torque convention without any fixture. The
//! remaining checks hold the same implementation against itself where the
//! physics is exact - RNEA torques must satisfy `tau = M qdd + tau(q, qd, 0)`,
//! and both reverse-mode passes must match a central difference - on the Franka
//! tree and on a mimic chain where two links share one generalized coordinate.
//! The Python-oracle torque fixture needs a CUDA host, so it is `blocked` and
//! not claimed here.

use std::path::{Path, PathBuf};

use curobo_kinematics::{Dynamics, DynamicsError, LinkInertia};
use curobo_model::{KinematicsCfg, KinematicsModel, UrdfModel};
use curobo_types::{JointState, Tensor};

/// Absolute torque tolerance of the analytical and self-consistency contracts.
const TORQUE_TOLERANCE: f32 = 1e-4;
/// Step of the central difference.
const STEP: f32 = 1e-3;
/// Tolerance of a central difference against an analytical gradient.
const GRADIENT_TOLERANCE: f32 = 5e-3;
/// Gravity used by the planar arm, whose joint axes are `z` and whose links lie
/// in the `x`-`y` plane.
const PLANAR_GRAVITY: f32 = 9.81;

const TWO_LINK_URDF: &str = r#"<?xml version="1.0"?>
<robot name="planar_two_link">
  <link name="base">
    <inertial>
      <mass value="0.5"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="link1">
    <inertial>
      <mass value="1.0"/>
      <origin xyz="0.5 0 0"/>
      <inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <mass value="2.0"/>
      <origin xyz="0.4 0 0"/>
      <inertia ixx="0.03" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="100" velocity="2"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="100" velocity="2"/>
  </joint>
</robot>
"#;

const MIMIC_URDF: &str = r#"<?xml version="1.0"?>
<robot name="mimic_chain">
  <link name="base">
    <inertial>
      <mass value="0.5"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="link1">
    <inertial>
      <mass value="1.0"/>
      <origin xyz="0.2 0 0"/>
      <inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <mass value="0.6"/>
      <origin xyz="0.15 0 0"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="link3">
    <inertial>
      <mass value="0.4"/>
      <origin xyz="0.1 0 0"/>
      <inertia ixx="0.005" iyy="0.005" izz="0.005" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="100" velocity="2"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <mimic joint="j1" multiplier="1.5" offset="0.2"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="100" velocity="2"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="link2"/>
    <child link="link3"/>
    <origin xyz="0.4 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="100" velocity="2"/>
  </joint>
</robot>
"#;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

fn kinematics_cfg(base_link: &str, tool_frame: &str) -> KinematicsCfg {
    KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: base_link.to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: None,
        collision_spheres: None,
        cspace: None,
        tool_frames: vec![tool_frame.to_owned()],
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
    }
}

fn inline_model(urdf: &str, name: &str, base_link: &str, tool_frame: &str) -> KinematicsModel {
    let parsed = UrdfModel::parse(urdf, name).expect("the inline URDF parses");
    KinematicsModel::from_config(&kinematics_cfg(base_link, tool_frame), &parsed)
        .expect("the inline model builds")
}

fn two_link_dynamics() -> Dynamics {
    let model = inline_model(TWO_LINK_URDF, "planar_two_link.urdf", "base", "link2");
    Dynamics::new(model)
        .expect("the two-link model has usable inertias")
        .with_gravity([0.0, -PLANAR_GRAVITY, 0.0])
        .expect("the planar gravity vector is finite")
}

fn mimic_dynamics() -> Dynamics {
    let model = inline_model(MIMIC_URDF, "mimic_chain.urdf", "base", "link3");
    Dynamics::new(model).expect("the mimic model has usable inertias")
}

fn robot_dynamics(file: &str) -> Dynamics {
    let model = KinematicsModel::from_robot_file(robots_dir().join(file), assets_dir())
        .unwrap_or_else(|error| panic!("{file} builds: {error}"));
    Dynamics::new(model).unwrap_or_else(|error| panic!("{file} has usable inertias: {error}"))
}

fn state(position: &[f32], velocity: &[f32], acceleration: &[f32], names: &[String]) -> JointState {
    let shape = [position.len()];
    JointState::new(
        Tensor::new(&shape, position.to_vec()).expect("the position is dense"),
        Some(Tensor::new(&shape, velocity.to_vec()).expect("the velocity is dense")),
        Some(Tensor::new(&shape, acceleration.to_vec()).expect("the acceleration is dense")),
        None,
        None,
        Some(names.to_vec()),
    )
    .expect("the derivatives match the position")
}

fn torque(
    dynamics: &Dynamics,
    position: &[f32],
    velocity: &[f32],
    acceleration: &[f32],
) -> Vec<f32> {
    dynamics
        .inverse_dynamics(&state(
            position,
            velocity,
            acceleration,
            dynamics.joint_names(),
        ))
        .expect("inverse dynamics evaluates")
        .data()
        .to_vec()
}

fn mass_matrix(dynamics: &Dynamics, position: &[f32]) -> Vec<f32> {
    dynamics
        .mass_matrix(&Tensor::new(&[position.len()], position.to_vec()).unwrap())
        .expect("the mass matrix evaluates")
        .data()
        .to_vec()
}

/// Closed-form dynamics of the planar two-link arm.
struct PlanarArm {
    mass: [f32; 2],
    com: [f32; 2],
    inertia: [f32; 2],
    length: f32,
}

impl PlanarArm {
    fn mass_matrix(&self, q2: f32) -> [[f32; 2]; 2] {
        let cosine = q2.cos();
        let first = self.inertia[0]
            + self.inertia[1]
            + self.mass[0] * self.com[0] * self.com[0]
            + self.mass[1]
                * (self.length * self.length
                    + self.com[1] * self.com[1]
                    + 2.0 * self.length * self.com[1] * cosine);
        let coupling = self.inertia[1]
            + self.mass[1] * (self.com[1] * self.com[1] + self.length * self.com[1] * cosine);
        let second = self.inertia[1] + self.mass[1] * self.com[1] * self.com[1];
        [[first, coupling], [coupling, second]]
    }

    fn torque(&self, q: [f32; 2], qd: [f32; 2], qdd: [f32; 2]) -> [f32; 2] {
        let matrix = self.mass_matrix(q[1]);
        let coupling = self.mass[1] * self.length * self.com[1] * q[1].sin();
        let first = matrix[0][0] * qdd[0] + matrix[0][1] * qdd[1]
            - coupling * (2.0 * qd[0] * qd[1] + qd[1] * qd[1]);
        let second = matrix[1][0] * qdd[0] + matrix[1][1] * qdd[1] + coupling * qd[0] * qd[0];
        [first + self.gravity(q)[0], second + self.gravity(q)[1]]
    }

    fn gravity(&self, q: [f32; 2]) -> [f32; 2] {
        let distal = q[0] + q[1];
        [
            PLANAR_GRAVITY
                * (self.mass[0] * self.com[0] * q[0].cos()
                    + self.mass[1] * (self.length * q[0].cos() + self.com[1] * distal.cos())),
            PLANAR_GRAVITY * self.mass[1] * self.com[1] * distal.cos(),
        ]
    }
}

fn planar_arm() -> PlanarArm {
    PlanarArm {
        mass: [1.0, 2.0],
        com: [0.5, 0.4],
        inertia: [0.02, 0.03],
        length: 1.0,
    }
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

#[test]
fn dynamics_golden_two_link_torque_matches_closed_form() {
    let dynamics = two_link_dynamics();
    let arm = planar_arm();
    assert_eq!(dynamics.joint_names(), ["j1".to_owned(), "j2".to_owned()]);
    assert_eq!(dynamics.dof(), 2);
    assert_eq!(dynamics.gravity(), [0.0, -PLANAR_GRAVITY, 0.0]);

    for (q, qd, qdd) in [
        ([0.3f32, -0.7f32], [0.4f32, -0.9f32], [1.1f32, 0.6f32]),
        ([-1.2, 0.4], [-0.6, 0.3], [-0.5, 1.4]),
        ([2.5, 2.9], [1.0, -1.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
    ] {
        let actual = torque(&dynamics, &q, &qd, &qdd);
        let expected = arm.torque(q, qd, qdd);
        for joint in 0..2 {
            assert_close(
                actual[joint],
                expected[joint],
                TORQUE_TOLERANCE,
                &format!("torque {joint} at q {q:?} qd {qd:?} qdd {qdd:?}"),
            );
        }

        let matrix = mass_matrix(&dynamics, &q);
        let expected_matrix = arm.mass_matrix(q[1]);
        for row in 0..2 {
            for column in 0..2 {
                assert_close(
                    matrix[row * 2 + column],
                    expected_matrix[row][column],
                    TORQUE_TOLERANCE,
                    &format!("mass matrix [{row}][{column}] at q {q:?}"),
                );
            }
        }
    }
}

#[test]
fn dynamics_golden_static_pose_is_gravity_torque() {
    let dynamics = two_link_dynamics();
    let arm = planar_arm();
    for q in [[0.0f32, 0.0f32], [0.6, -1.1], [-2.0, 0.9]] {
        let actual = torque(&dynamics, &q, &[0.0, 0.0], &[0.0, 0.0]);
        let expected = arm.gravity(q);
        for joint in 0..2 {
            assert_close(
                actual[joint],
                expected[joint],
                TORQUE_TOLERANCE,
                &format!("gravity torque {joint} at q {q:?}"),
            );
        }
    }
}

#[test]
fn dynamics_golden_rnea_and_crba_agree() {
    for dynamics in [robot_dynamics("franka.yml"), mimic_dynamics()] {
        let dof = dynamics.dof();
        let names = dynamics.joint_names().to_vec();
        for phase in 0..3 {
            let position: Vec<f32> = (0..dof)
                .map(|joint| 0.4 * ((joint as f32) * 1.3 + phase as f32).sin())
                .collect();
            let velocity: Vec<f32> = (0..dof)
                .map(|joint| 0.2 * ((joint as f32) * 0.7 + 0.5 * phase as f32).cos())
                .collect();
            let acceleration: Vec<f32> = (0..dof)
                .map(|joint| 0.3 * ((joint as f32) * 1.9 - phase as f32).sin())
                .collect();

            let full = torque(&dynamics, &position, &velocity, &acceleration);
            let bias = torque(&dynamics, &position, &velocity, &vec![0.0; dof]);
            let matrix = mass_matrix(&dynamics, &position);
            let mut predicted = bias.clone();
            for row in 0..dof {
                for column in 0..dof {
                    predicted[row] += matrix[row * dof + column] * acceleration[column];
                }
            }
            for joint in 0..dof {
                assert_close(
                    full[joint],
                    predicted[joint],
                    TORQUE_TOLERANCE,
                    &format!(
                        "RNEA against CRBA on {names:?} phase {phase} joint {}",
                        names[joint]
                    ),
                );
            }
            for row in 0..dof {
                for column in 0..dof {
                    assert_close(
                        matrix[row * dof + column],
                        matrix[column * dof + row],
                        1e-5,
                        &format!("mass matrix symmetry at [{row}][{column}] phase {phase}"),
                    );
                }
            }

            let static_velocity = vec![0.0; dof];
            let gravity_torque = torque(&dynamics, &position, &static_velocity, &static_velocity);
            for (joint, value) in gravity_torque.iter().enumerate() {
                assert!(
                    value.is_finite(),
                    "gravity torque at joint {joint} is finite"
                );
            }
        }
    }
}

#[test]
fn dynamics_golden_payload_changes_are_reflected() {
    let base = two_link_dynamics();
    let arm = planar_arm();
    let q = [0.4f32, -0.8f32];
    let qd = [0.5f32, 0.25f32];
    let qdd = [0.9f32, -0.3f32];
    let before = torque(&base, &q, &qd, &qdd);

    let payload = LinkInertia::new("payload", 0.8, [0.35, 0.0, 0.0], [0.0; 6])
        .expect("the payload has a usable mass");
    let mut loaded = base.clone();
    let replaced = loaded
        .attach_payload("link2", &payload)
        .expect("link2 can carry the payload");

    let mass = 2.0 + 0.8;
    let com = (2.0 * 0.4 + 0.8 * 0.35) / mass;
    let inertia = 0.03 + 2.0 * (0.4 - com) * (0.4 - com) + 0.8 * (0.35 - com) * (0.35 - com);
    let combined = loaded.link_inertia("link2").expect("link2 exists");
    assert_close(combined.mass(), mass, 1e-5, "combined mass");
    assert_close(combined.com().x(), com, 1e-6, "combined center of mass");
    assert_close(combined.com().y(), 0.0, 1e-6, "combined center of mass y");
    assert_close(
        combined.inertia()[2],
        inertia,
        1e-6,
        "combined inertia about z",
    );

    let loaded_arm = PlanarArm {
        mass: [arm.mass[0], mass],
        com: [arm.com[0], com],
        inertia: [arm.inertia[0], inertia],
        length: arm.length,
    };
    let after = torque(&loaded, &q, &qd, &qdd);
    let expected = loaded_arm.torque(q, qd, qdd);
    for joint in 0..2 {
        assert_close(
            after[joint],
            expected[joint],
            TORQUE_TOLERANCE,
            &format!("loaded torque {joint}"),
        );
        assert!(
            (after[joint] - before[joint]).abs() > 1e-2,
            "the payload changes torque {joint} from {} to {}",
            before[joint],
            after[joint]
        );
    }

    loaded
        .set_link_inertia("link2", replaced)
        .expect("link2 restores the unloaded inertia");
    let restored = torque(&loaded, &q, &qd, &qdd);
    for joint in 0..2 {
        assert_close(restored[joint], before[joint], 1e-6, "released torque");
    }

    let before_matrix = mass_matrix(&base, &q);
    let mut heavier = base.clone();
    heavier
        .set_link_inertia(
            "link2",
            LinkInertia::new(
                "link2",
                2.0,
                [0.4, 0.0, 0.0],
                [0.53, 0.53, 0.53, 0.0, 0.0, 0.0],
            )
            .expect("the inertia is usable"),
        )
        .expect("link2 accepts the inertia");
    let after_matrix = mass_matrix(&heavier, &q);
    for (index, (before, after)) in before_matrix.iter().zip(&after_matrix).enumerate() {
        assert_close(
            *after,
            *before + 0.5,
            1e-5,
            &format!("inertia change at mass matrix entry {index}"),
        );
    }
}

#[test]
fn dynamics_golden_invalid_mass_is_a_typed_error() {
    for mass in [-1.0f32, 0.0, f32::NAN, f32::INFINITY] {
        match LinkInertia::new("payload", mass, [0.0; 3], [0.0; 6]) {
            Err(DynamicsError::InvalidMass {
                link,
                mass: rejected,
            }) => {
                assert_eq!(link, "payload");
                assert!(rejected.is_nan() || rejected == mass);
            }
            other => panic!("mass {mass} must be an InvalidMass error, got {other:?}"),
        }
    }

    assert_eq!(
        LinkInertia::new("payload", 1.0, [f32::NAN, 0.0, 0.0], [0.0; 6]),
        Err(DynamicsError::NonFiniteInertia {
            link: "payload".to_owned(),
            what: "center of mass",
        })
    );

    let mut dynamics = two_link_dynamics();
    let payload = LinkInertia::new("payload", 1.0, [0.0; 3], [0.0; 6]).unwrap();
    assert_eq!(
        dynamics.attach_payload("missing_link", &payload),
        Err(DynamicsError::UnknownLink {
            link: "missing_link".to_owned(),
        })
    );
    assert_eq!(
        dynamics.set_link_inertia("missing_link", payload),
        Err(DynamicsError::UnknownLink {
            link: "missing_link".to_owned(),
        })
    );

    let without_acceleration = JointState::new(
        Tensor::new(&[2], vec![0.1, 0.2]).unwrap(),
        Some(Tensor::new(&[2], vec![0.0; 2]).unwrap()),
        None,
        None,
        None,
        Some(dynamics.joint_names().to_vec()),
    )
    .expect("a state without acceleration is still a valid state");
    assert_eq!(
        dynamics.inverse_dynamics(&without_acceleration),
        Err(DynamicsError::MissingAcceleration)
    );
}

#[test]
fn dynamics_golden_inverse_dynamics_gradients_match_finite_difference() {
    for dynamics in [
        two_link_dynamics(),
        robot_dynamics("franka.yml"),
        mimic_dynamics(),
    ] {
        let dof = dynamics.dof();
        let names = dynamics.joint_names().to_vec();
        let position: Vec<f32> = (0..dof)
            .map(|joint| 0.35 * ((joint as f32) * 1.1 + 0.2).sin())
            .collect();
        let velocity: Vec<f32> = (0..dof)
            .map(|joint| 0.25 * ((joint as f32) * 0.6 - 0.4).cos())
            .collect();
        let acceleration: Vec<f32> = (0..dof)
            .map(|joint| 0.3 * ((joint as f32) * 1.7 + 0.8).sin())
            .collect();
        let upstream: Vec<f32> = (0..dof).map(|joint| 0.3 + 0.2 * joint as f32).collect();
        let loss = |position: &[f32], velocity: &[f32], acceleration: &[f32]| -> f32 {
            torque(&dynamics, position, velocity, acceleration)
                .iter()
                .zip(&upstream)
                .map(|(value, weight)| value * weight)
                .sum()
        };

        let gradients = dynamics
            .inverse_dynamics_gradients(
                &state(&position, &velocity, &acceleration, &names),
                &Tensor::new(&[dof], upstream.clone()).unwrap(),
            )
            .expect("the gradient evaluates");

        let matrix = mass_matrix(&dynamics, &position);
        for joint in 0..dof {
            let expected: f32 = (0..dof)
                .map(|row| matrix[row * dof + joint] * upstream[row])
                .sum();
            assert_close(
                gradients.acceleration().data()[joint],
                expected,
                1e-5,
                &format!("gradient of qdd {joint} against the mass matrix"),
            );
        }

        for joint in 0..dof {
            let mut plus = position.clone();
            plus[joint] += STEP;
            let mut minus = position.clone();
            minus[joint] -= STEP;
            let difference = (loss(&plus, &velocity, &acceleration)
                - loss(&minus, &velocity, &acceleration))
                / (2.0 * STEP);
            assert_close(
                gradients.position().data()[joint],
                difference,
                GRADIENT_TOLERANCE,
                &format!("gradient of q {joint} on {names:?}"),
            );

            let mut plus = velocity.clone();
            plus[joint] += STEP;
            let mut minus = velocity.clone();
            minus[joint] -= STEP;
            let difference = (loss(&position, &plus, &acceleration)
                - loss(&position, &minus, &acceleration))
                / (2.0 * STEP);
            assert_close(
                gradients.velocity().data()[joint],
                difference,
                GRADIENT_TOLERANCE,
                &format!("gradient of qd {joint} on {names:?}"),
            );
        }
    }
}

#[test]
fn dynamics_golden_mass_matrix_gradient_matches_finite_difference() {
    for dynamics in [
        two_link_dynamics(),
        robot_dynamics("franka.yml"),
        mimic_dynamics(),
    ] {
        let dof = dynamics.dof();
        let names = dynamics.joint_names().to_vec();
        let position: Vec<f32> = (0..dof)
            .map(|joint| 0.45 * ((joint as f32) * 0.9 + 0.6).sin())
            .collect();
        let weights: Vec<f32> = (0..dof * dof)
            .map(|index| 0.5 * ((index as f32) * 0.7 + 0.1).sin())
            .collect();
        let loss = |position: &[f32]| -> f32 {
            mass_matrix(&dynamics, position)
                .iter()
                .zip(&weights)
                .map(|(value, weight)| value * weight)
                .sum()
        };
        let gradients = dynamics
            .mass_matrix_gradient(
                &Tensor::new(&[dof], position.clone()).unwrap(),
                &Tensor::new(&[dof, dof], weights.clone()).unwrap(),
            )
            .expect("the mass-matrix gradient evaluates");
        for joint in 0..dof {
            let mut plus = position.clone();
            plus[joint] += STEP;
            let mut minus = position.clone();
            minus[joint] -= STEP;
            let difference = (loss(&plus) - loss(&minus)) / (2.0 * STEP);
            assert_close(
                gradients.data()[joint],
                difference,
                GRADIENT_TOLERANCE,
                &format!("mass-matrix gradient of q {joint} on {names:?}"),
            );
        }
    }
}

#[test]
fn dynamics_golden_batched_shapes_follow_the_state() {
    let dynamics = robot_dynamics("franka.yml");
    let dof = dynamics.dof();
    let names = dynamics.joint_names().to_vec();
    let batch = 3;
    let horizon = 2;
    let position: Vec<f32> = (0..batch * horizon * dof)
        .map(|index| 0.2 * ((index as f32) * 0.37).sin())
        .collect();
    let velocity: Vec<f32> = (0..batch * horizon * dof)
        .map(|index| 0.1 * ((index as f32) * 0.11).cos())
        .collect();
    let acceleration: Vec<f32> = (0..batch * horizon * dof)
        .map(|index| 0.05 * ((index as f32) * 0.23).sin())
        .collect();
    let shape = [batch, horizon, dof];
    let batched = JointState::new(
        Tensor::new(&shape, position.clone()).unwrap(),
        Some(Tensor::new(&shape, velocity.clone()).unwrap()),
        Some(Tensor::new(&shape, acceleration.clone()).unwrap()),
        None,
        None,
        Some(names.clone()),
    )
    .expect("the batched state is consistent");

    let torques = dynamics
        .inverse_dynamics(&batched)
        .expect("torques evaluate");
    assert_eq!(torques.shape(), shape);
    let matrices = dynamics
        .mass_matrix(&Tensor::new(&shape, position.clone()).unwrap())
        .expect("mass matrices evaluate");
    assert_eq!(matrices.shape(), [batch, horizon, dof, dof]);

    let gradients = dynamics
        .inverse_dynamics_gradients(&batched, &torques)
        .expect("the batched gradient evaluates");
    assert_eq!(gradients.position().shape(), shape);
    assert_eq!(gradients.velocity().shape(), shape);
    assert_eq!(gradients.acceleration().shape(), shape);

    for sample in 0..batch * horizon {
        let single_position = &position[sample * dof..(sample + 1) * dof];
        let single_velocity = &velocity[sample * dof..(sample + 1) * dof];
        let single_acceleration = &acceleration[sample * dof..(sample + 1) * dof];
        let single = dynamics
            .inverse_dynamics(&state(
                single_position,
                single_velocity,
                single_acceleration,
                &names,
            ))
            .expect("the single sample evaluates");
        for joint in 0..dof {
            let batched_value = torques
                .get(&[sample / horizon, sample % horizon, joint])
                .unwrap();
            assert_close(
                batched_value,
                single.data()[joint],
                1e-5,
                &format!("batched torque sample {sample} joint {joint}"),
            );
        }
    }
}
