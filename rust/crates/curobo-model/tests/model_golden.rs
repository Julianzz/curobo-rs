// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION AND AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Builds the Franka, UR10e, G1 29dof, and mimic-robot models and compares them
//! with the yourdfpy/numpy dump in `tests/expected/model_dump.json`.
//!
//! Regenerate the dump from the repository root with
//! `python rust/crates/curobo-model/tests/python_model.py rust/crates/curobo-model/tests/expected/model_dump.json`.
//! The repository ignores `*.json`, so the dump is added with `git add -f`.

use std::path::{Path, PathBuf};

use curobo_model::{
    CuroboJointType, KinematicsCfg, KinematicsModel, ModelError, RobotCfg, UrdfModel,
};
use serde_json::{Map, Value, json};

const ROBOTS: [(&str, &str); 4] = [
    ("franka", "franka.yml"),
    ("ur10e", "ur10e.yml"),
    ("unitree_g1_29dof", "unitree_g1_29dof.yml"),
    ("simple_mimic_robot", "simple_mimic_robot.yml"),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

fn expected_dump() -> Value {
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected/model_dump.json"),
    )
    .expect(
        "tests/expected/model_dump.json exists; regenerate it with \
         `python rust/crates/curobo-model/tests/python_model.py \
         rust/crates/curobo-model/tests/expected/model_dump.json`",
    );
    serde_json::from_str(&text).expect("model dump is json")
}

fn build(name: &str, file: &str) -> (KinematicsCfg, KinematicsModel) {
    let cfg = RobotCfg::from_file(robots_dir().join(file)).expect("robot config parses");
    let model = KinematicsModel::from_robot_file(robots_dir().join(file), assets_dir())
        .unwrap_or_else(|error| panic!("{name} model builds: {error}"));
    (cfg.kinematics, model)
}

fn string_list(values: &[String]) -> Value {
    Value::Array(
        values
            .iter()
            .map(|value| Value::String(value.clone()))
            .collect(),
    )
}

fn indexed(values: &[usize]) -> Value {
    Value::Array(values.iter().map(|value| json!(value)).collect())
}

fn packed(chains: &[Vec<usize>]) -> (Value, Value) {
    let mut data = Vec::new();
    let mut offsets = vec![json!(0usize)];
    for chain in chains {
        data.extend(chain.iter().map(|value| json!(value)));
        offsets.push(json!(data.len()));
    }
    (Value::Array(data), Value::Array(offsets))
}

fn dump(cfg: &KinematicsCfg, model: &KinematicsModel) -> Value {
    let links = model.links();
    let link_map: Vec<usize> = links.iter().map(|link| link.parent.unwrap_or(0)).collect();
    let joint_map: Vec<i64> = links
        .iter()
        .map(|link| link.joint.map_or(-1, |joint| joint as i64))
        .collect();
    let joint_map_type: Vec<i64> = links
        .iter()
        .map(|link| i64::from(link.joint_type.index()))
        .collect();
    let joint_offset_map: Vec<Value> = links
        .iter()
        .map(|link| json!([link.joint_offset[0], link.joint_offset[1]]))
        .collect();
    let fixed_transforms: Vec<Value> = links
        .iter()
        .map(|link| {
            let matrix = link.transform.to_matrix();
            Value::Array(
                matrix[..3]
                    .iter()
                    .map(|row| Value::Array(row.iter().map(|value| json!(value)).collect()))
                    .collect(),
            )
        })
        .collect();
    let mut mimic = Map::new();
    for relation in model.mimic_joints() {
        mimic
            .entry(relation.driving_joint.clone())
            .or_insert_with(|| Value::Array(Vec::new()))
            .as_array_mut()
            .expect("array")
            .push(json!({
                "joint_name": relation.joint_name,
                "joint_offset": [relation.offset[0], relation.offset[1]],
            }));
    }
    let mut joint_limits = Map::new();
    for (name, limits) in model.joint_names().iter().zip(model.joint_limits()) {
        joint_limits.insert(
            name.clone(),
            json!([
                limits.lower,
                limits.upper,
                limits.velocity_lower,
                limits.velocity_upper,
                limits.effort
            ]),
        );
    }
    let mut sphere_counts = Map::new();
    for link in &cfg.collision_link_names {
        let index = model.link_index(link).expect("collision link in tree");
        let count = model.spheres().iter().filter(|s| s.link == index).count();
        sphere_counts.insert(link.clone(), json!(count));
    }
    let (link_chain_data, link_chain_offsets) = packed(model.link_chains());
    let joint_chains: Vec<Vec<usize>> = (0..model.dof())
        .map(|joint| model.joint_links(joint).to_vec())
        .collect();
    let (joint_links_data, joint_links_offsets) = packed(&joint_chains);
    let link_spheres: Vec<Value> = model
        .spheres()
        .iter()
        .map(|sphere| {
            json!([
                sphere.center[0],
                sphere.center[1],
                sphere.center[2],
                sphere.radius
            ])
        })
        .collect();
    let sphere_links: Vec<usize> = model.spheres().iter().map(|sphere| sphere.link).collect();
    let pairs: Vec<Value> = model
        .self_collision_pairs()
        .iter()
        .map(|pair| json!([pair[0], pair[1]]))
        .collect();
    json!({
        "links": string_list(&links.iter().map(|link| link.name.clone()).collect::<Vec<_>>()),
        "link_map": indexed(&link_map),
        "joint_map": Value::Array(joint_map.iter().map(|value| json!(value)).collect()),
        "joint_map_type": Value::Array(joint_map_type.iter().map(|value| json!(value)).collect()),
        "joint_offset_map": Value::Array(joint_offset_map),
        "fixed_transforms": Value::Array(fixed_transforms),
        "joint_names": string_list(model.joint_names()),
        "num_dof": json!(model.dof()),
        "non_fixed_joint_names": string_list(model.non_fixed_joint_names()),
        "locked_joints": string_list(
            &model.locked_joints().iter().map(|j| j.name.clone()).collect::<Vec<_>>(),
        ),
        "locked_values": Value::Array(
            model.locked_joints().iter().map(|j| json!(j.value)).collect(),
        ),
        "tool_frames": string_list(model.tool_frames()),
        "tool_frame_map": indexed(model.tool_frame_map()),
        "mimic_joints": Value::Object(mimic),
        "joint_limits": Value::Object(joint_limits),
        "link_chain_data": link_chain_data,
        "link_chain_offsets": link_chain_offsets,
        "joint_links_data": joint_links_data,
        "joint_links_offsets": joint_links_offsets,
        "sphere_counts": Value::Object(sphere_counts),
        "total_spheres": json!(model.spheres().len()),
        "link_spheres": Value::Array(link_spheres),
        "link_sphere_idx_map": indexed(&sphere_links),
        "link_masses_com": Value::Array(
            links
                .iter()
                .map(|link| {
                    json!([
                        link.com.x(),
                        link.com.y(),
                        link.com.z(),
                        link.mass
                    ])
                })
                .collect(),
        ),
        "link_inertias": Value::Array(
            links
                .iter()
                .map(|link| json!(link.inertia))
                .collect(),
        ),
        "self_collision_pairs": Value::Array(pairs),
    })
}

fn numbers_match(actual: f32, expected: f32) -> bool {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    (actual - expected).abs() <= 1.0e-6 * scale
}

fn number_as_f32(number: &serde_json::Number) -> Option<f32> {
    number.to_string().parse().ok()
}

fn collect_diffs(actual: &Value, expected: &Value, path: &str, out: &mut Vec<String>) {
    match (actual, expected) {
        (Value::Number(actual), Value::Number(expected)) => {
            match (number_as_f32(actual), number_as_f32(expected)) {
                (Some(actual), Some(expected)) if numbers_match(actual, expected) => {}
                _ => out.push(format!("{path}: {actual} != {expected}")),
            }
        }
        (Value::Object(actual), Value::Object(expected)) => {
            for (key, expected) in expected {
                match actual.get(key) {
                    Some(actual) => collect_diffs(actual, expected, &format!("{path}.{key}"), out),
                    None => out.push(format!("{path}.{key}: missing from rust dump")),
                }
            }
            for key in actual.keys() {
                if !expected.contains_key(key) {
                    out.push(format!("{path}.{key}: unexpected in rust dump"));
                }
            }
        }
        (Value::Array(actual), Value::Array(expected)) => {
            if actual.len() != expected.len() {
                out.push(format!(
                    "{path}: length {} != {}",
                    actual.len(),
                    expected.len()
                ));
                return;
            }
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                collect_diffs(actual, expected, &format!("{path}[{index}]"), out);
            }
        }
        _ if actual != expected => out.push(format!("{path}: {actual} != {expected}")),
        _ => {}
    }
}

#[test]
fn model_golden() {
    let expected = expected_dump();
    let mut failures = Vec::new();
    for (name, file) in ROBOTS {
        let (cfg, model) = build(name, file);
        let actual = dump(&cfg, &model);
        let mut diffs = Vec::new();
        collect_diffs(&actual, &expected[name], name, &mut diffs);
        if !diffs.is_empty() {
            failures.push(format!("{name}:\n{}", diffs.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn model_counts_match_the_python_dump() {
    let expected = expected_dump();
    for (name, file) in ROBOTS {
        let (_, model) = build(name, file);
        let robot = &expected[name];
        assert_eq!(
            model.links().len(),
            robot["links"].as_array().unwrap().len(),
            "{name}"
        );
        assert_eq!(
            model.dof(),
            robot["num_dof"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert_eq!(
            model.spheres().len(),
            robot["total_spheres"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert_eq!(
            model.self_collision_pairs().len(),
            robot["self_collision_pairs"].as_array().unwrap().len(),
            "{name}"
        );
    }

    let (_, franka) = build("franka", "franka.yml");
    assert_eq!(franka.links().len(), 13);
    assert_eq!(franka.dof(), 7);
    assert_eq!(franka.tool_frames(), ["panda_hand"]);
    assert_eq!(franka.tool_frame_map(), [9]);
    assert_eq!(
        franka
            .locked_joints()
            .iter()
            .map(|joint| (joint.name.as_str(), joint.value))
            .collect::<Vec<_>>(),
        [("panda_finger_joint1", 0.04), ("panda_finger_joint2", 0.04)]
    );
    let finger = franka.link("panda_leftfinger").expect("finger in tree");
    assert_eq!(finger.joint, None);
    assert_eq!(finger.joint_type, CuroboJointType::Fixed);
    assert!((finger.transform.translation().y() - 0.04).abs() < 1.0e-6);
    assert!(
        franka
            .link("attached_object")
            .expect("attached object slot")
            .joint_type
            == CuroboJointType::Fixed
    );

    let (_, ur10e) = build("ur10e", "ur10e.yml");
    assert_eq!(ur10e.links().len(), 10);
    assert_eq!(ur10e.dof(), 6);
    assert_eq!(ur10e.tool_frames(), ["tool0"]);
    assert!(ur10e.locked_joints().is_empty());

    let (_, g1) = build("unitree_g1_29dof", "unitree_g1_29dof.yml");
    assert_eq!(g1.links().len(), 42);
    assert_eq!(g1.dof(), 35);
    assert_eq!(g1.tool_frames().len(), 4);
    let base_x = g1.link("base_link_x").expect("extra link");
    assert_eq!(base_x.joint_type, CuroboJointType::XPrism);
    assert_eq!(base_x.parent, Some(0));
    let z_theta = g1.link("base_link_ztheta").expect("extra link");
    assert_eq!(z_theta.joint_type, CuroboJointType::ZRot);
    assert_eq!(
        g1.link("pelvis").expect("pelvis").parent,
        g1.link_index("base_link_ztheta")
    );
    assert_eq!(
        g1.joint_limits()[g1.joint_index("base_j_x").expect("base j x")].lower,
        -10.0
    );

    let (_, mimic) = build("simple_mimic_robot", "simple_mimic_robot.yml");
    assert_eq!(mimic.links().len(), 4);
    assert_eq!(mimic.dof(), 1);
    assert_eq!(mimic.joint_names(), ["active_joint_2"]);
    assert_eq!(mimic.locked_joints()[0].name, "chain_1_active_joint_1");
    assert_eq!(mimic.mimic_joints().len(), 1);
    assert_eq!(mimic.mimic_joints()[0].joint_name, "chain_1_mimic_joint_2");
    assert_eq!(
        mimic.mimic_joints()[0].driving_joint,
        "chain_1_active_joint_1"
    );
    assert_eq!(mimic.mimic_joints()[0].offset, [-1.5, 0.5]);
    assert!(mimic.spheres().is_empty());
}

#[test]
fn model_comparison_rejects_a_perturbed_value() {
    let expected = expected_dump();
    let robot = &expected["franka"];
    let mut perturbed = robot.clone();
    perturbed["num_dof"] = json!(8);
    let mut diffs = Vec::new();
    collect_diffs(robot, &perturbed, "franka", &mut diffs);
    assert!(
        diffs.iter().any(|diff| diff.contains("num_dof")),
        "{diffs:?}"
    );
    let mut perturbed = robot.clone();
    let transform = robot["fixed_transforms"][9][2][3]
        .as_number()
        .and_then(number_as_f32)
        .expect("number");
    perturbed["fixed_transforms"][9][2][3] = json!(transform + 0.01);
    let mut diffs = Vec::new();
    collect_diffs(robot, &perturbed, "franka", &mut diffs);
    assert!(
        diffs
            .iter()
            .any(|diff| diff.contains("fixed_transforms[9][2][3]")),
        "{diffs:?}"
    );
}

#[test]
fn model_conserves_link_mass() {
    for (name, file) in ROBOTS {
        let cfg = RobotCfg::from_file(robots_dir().join(file)).expect("config parses");
        let urdf = UrdfModel::from_file(
            assets_dir().join(cfg.kinematics.urdf_path.as_ref().expect("urdf path")),
        )
        .expect("urdf parses");
        let (_, model) = build(name, file);
        let urdf_total: f32 = urdf
            .links
            .iter()
            .filter(|link| link.has_mass)
            .map(|link| link.inertial.mass)
            .sum();
        let extra_links = model
            .links()
            .iter()
            .filter(|link| urdf.link(&link.name).is_none_or(|link| !link.has_mass))
            .count() as f32;
        let model_total: f32 = model.links().iter().map(|link| link.mass).sum();
        let expected = urdf_total + 0.01 * extra_links;
        assert!(
            (model_total - expected).abs() <= 1.0e-5 * expected.max(1.0),
            "{name}: model mass {model_total} != urdf {urdf_total} + extra {extra_links}"
        );
    }
}

const ROTATED_INERTIAL_URDF: &str = r#"<robot name="rotated_inertial">
  <link name="base"><inertial><mass value="1.0"/></inertial></link>
  <link name="arm">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" iyy="0.02" izz="0.03" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="camera">
    <inertial>
      <mass value="2.0"/>
      <inertia ixx="0.1" iyy="0.2" izz="0.3" ixy="0.05" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" velocity="1.0" effort="10.0"/>
  </joint>
  <joint name="j_camera" type="fixed">
    <origin rpy="0 0 1.5707963"/>
    <parent link="arm"/><child link="camera"/>
  </joint>
</robot>"#;

#[test]
fn model_rotates_a_lumped_inertia_into_the_tree_frame() {
    let urdf = UrdfModel::parse(ROTATED_INERTIAL_URDF, "rotated.urdf").expect("urdf parses");
    let cfg =
        kinematics("robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [arm]\n");
    let model = KinematicsModel::from_config(&cfg, &urdf).expect("model builds");
    assert!(model.link("camera").is_none());
    let arm = model.link("arm").expect("arm in tree");
    assert!((arm.mass - 3.0).abs() < 1.0e-6);
    let expected = [0.21, 0.12, 0.33, -0.05, 0.0, 0.0];
    for (actual, expected) in arm.inertia.iter().zip(expected) {
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "inertia {:?} != {:?}",
            arm.inertia,
            expected
        );
    }
}

fn kinematics(yaml: &str) -> KinematicsCfg {
    RobotCfg::parse(yaml, "robot.yml")
        .expect("config parses")
        .kinematics
}

const CHAIN_URDF: &str = r#"<robot name="chain">
  <link name="base"><inertial><mass value="1.0"/></inertial></link>
  <link name="tip"><inertial><mass value="1.0"/></inertial></link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="tip"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" velocity="1.0" effort="10.0"/>
  </joint>
</robot>"#;

const MIMIC_BRANCH_URDF: &str = r#"<robot name="mimic_branch">
  <link name="base"><inertial><mass value="1.0"/></inertial></link>
  <link name="arm"><inertial><mass value="1.0"/></inertial></link>
  <link name="tip"><inertial><mass value="1.0"/></inertial></link>
  <link name="follower"><inertial><mass value="1.0"/></inertial></link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" velocity="1.0" effort="10.0"/>
  </joint>
  <joint name="j_tip" type="fixed">
    <parent link="arm"/><child link="tip"/>
  </joint>
  <joint name="j_mimic" type="revolute">
    <parent link="arm"/><child link="follower"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" velocity="1.0" effort="10.0"/>
    <mimic joint="j1" multiplier="2.0" offset="0.1"/>
  </joint>
</robot>"#;

#[test]
fn model_keeps_a_mimic_branch_driven_by_a_modeled_joint() {
    let urdf = UrdfModel::parse(MIMIC_BRANCH_URDF, "mimic_branch.urdf").expect("urdf parses");
    let cfg =
        kinematics("robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n");
    let model = KinematicsModel::from_config(&cfg, &urdf).expect("model builds");
    let names: Vec<&str> = model
        .links()
        .iter()
        .map(|link| link.name.as_str())
        .collect();
    assert_eq!(names, ["base", "arm", "tip", "follower"]);
    let follower = model.link("follower").expect("retained branch");
    assert_eq!(follower.joint, Some(0));
    assert_eq!(follower.joint_type, CuroboJointType::ZRot);
    assert_eq!(follower.joint_offset, [2.0, 0.1]);
    assert_eq!(model.joint_links(0), [1, 3]);
    assert_eq!(model.link_chain(3), [0, 1, 3]);
    assert_eq!(model.mimic_joints().len(), 1);
    assert_eq!(model.mimic_joints()[0].joint_name, "j_mimic");
}

#[test]
fn model_errors_are_typed() {
    let urdf = UrdfModel::parse(CHAIN_URDF, "chain.urdf").expect("urdf parses");

    let missing_parent = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    collision_link_names: [ghost]\n    collision_spheres:\n      ghost: []\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&missing_parent, &urdf),
        Err(ModelError::MissingParent { ref link }) if link == "ghost"
    ));

    let unknown_tool =
        kinematics("robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [nope]\n");
    assert!(matches!(
        KinematicsModel::from_config(&unknown_tool, &urdf),
        Err(ModelError::UnknownToolFrame { ref frame }) if frame == "nope"
    ));

    let cyclic = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    extra_links:\n      loop_a:\n        parent_link_name: loop_b\n        joint_name: loop_a_joint\n        joint_type: FIXED\n        fixed_transform: [0, 0, 0, 1, 0, 0, 0]\n      loop_b:\n        parent_link_name: loop_a\n        joint_name: loop_b_joint\n        joint_type: FIXED\n        fixed_transform: [0, 0, 0, 1, 0, 0, 0]\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&cyclic, &urdf),
        Err(ModelError::CyclicTree { .. })
    ));

    let no_urdf = RobotCfg::parse(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n",
        "robot.yml",
    )
    .expect("config parses");
    let no_urdf_path = std::env::temp_dir().join("curobo_model_no_urdf.yml");
    std::fs::write(
        &no_urdf_path,
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n",
    )
    .expect("temp config writes");
    assert!(matches!(
        KinematicsModel::from_robot_file(&no_urdf_path, assets_dir()),
        Err(ModelError::MissingUrdfPath)
    ));
    assert!(
        KinematicsModel::from_config(
            &no_urdf.kinematics,
            &UrdfModel::parse(CHAIN_URDF, "chain.urdf").expect("urdf")
        )
        .is_ok()
    );

    let missing_cspace_joint = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    cspace:\n      joint_names: [j1]\n",
    );
    assert!(KinematicsModel::from_config(&missing_cspace_joint, &urdf).is_ok());
    let unconfigured = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    cspace:\n      joint_names: [j1, extra]\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&unconfigured, &urdf),
        Err(ModelError::UnconfiguredCspaceJoint { ref joint }) if joint == "extra"
    ));
    let unknown_lock = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    lock_joints:\n      not_a_joint: 0.5\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&unknown_lock, &urdf),
        Err(ModelError::UnknownLockJoint { ref joint }) if joint == "not_a_joint"
    ));

    let cspace_missing = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    cspace:\n      joint_names: [other]\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&cspace_missing, &urdf),
        Err(ModelError::MissingCspaceJoint { ref joint }) if joint == "j1"
    ));

    let missing_spheres = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    collision_link_names: [tip]\n    collision_spheres:\n      base: []\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&missing_spheres, &urdf),
        Err(ModelError::MissingCollisionSpheres { ref link }) if link == "tip"
    ));

    let duplicate_cspace = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    cspace:\n      joint_names: [j1, j1]\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&duplicate_cspace, &urdf),
        Err(ModelError::DuplicateCspaceJoint { ref joint }) if joint == "j1"
    ));

    let mimic_urdf = UrdfModel::parse(MIMIC_BRANCH_URDF, "mimic_branch.urdf").expect("urdf parses");
    let mimic_lock = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    lock_joints:\n      j_mimic: 0.1\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&mimic_lock, &mimic_urdf),
        Err(ModelError::LockedMimicJoint { ref joint, ref driving })
            if joint == "j_mimic" && driving == "j1"
    ));

    let duplicate_extra = kinematics(
        "robot_cfg:\n  kinematics:\n    base_link: base\n    tool_frames: [tip]\n    extra_links:\n      first:\n        link_name: same\n        parent_link_name: base\n        joint_name: first_joint\n        joint_type: FIXED\n        fixed_transform: [0, 0, 0, 1, 0, 0, 0]\n      second:\n        link_name: same\n        parent_link_name: base\n        joint_name: second_joint\n        joint_type: FIXED\n        fixed_transform: [0, 0, 0, 1, 0, 0, 0]\n",
    );
    assert!(matches!(
        KinematicsModel::from_config(&duplicate_extra, &urdf),
        Err(ModelError::DuplicateExtraLink { ref link }) if link == "same"
    ));
}
