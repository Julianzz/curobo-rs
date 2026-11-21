// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parses every robot and task configuration and compares the result with the
//! PyYAML/yourdfpy dump in `tests/expected/config_dump.json`.

use std::path::{Path, PathBuf};

use curobo_model::{
    ConfigError, ConfigValue, KinematicsCfg, RobotCfg, TaskCfg, UrdfModel, XrdfCfg,
};
use serde_json::{Map, Value, json};

const ROBOTS: [(&str, &str); 6] = [
    ("franka", "franka.yml"),
    ("ur10e", "ur10e.yml"),
    ("dual_ur10e", "dual_ur10e.yml"),
    ("unitree_g1", "unitree_g1.yml"),
    ("unitree_g1_29dof", "unitree_g1_29dof.yml"),
    ("simple_mimic_robot", "simple_mimic_robot.yml"),
];

const TASKS: [&str; 14] = [
    "graph_planner/exact_graph_planner.yml",
    "graph_planner/resources.yml",
    "graph_planner/transition_graph_planner.yml",
    "ik/lbfgs_ik.yml",
    "ik/lbfgs_retarget_ik.yml",
    "ik/particle_ik.yml",
    "ik/transition_ik.yml",
    "metrics_base.yml",
    "mpc/lbfgs_mpc.yml",
    "mpc/lbfgs_retarget_mpc.yml",
    "mpc/transition_bspline_mpc.yml",
    "trajopt/lbfgs_bspline_trajopt.yml",
    "trajopt/particle_trajopt.yml",
    "trajopt/transition_bspline_trajopt.yml",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn tasks_dir() -> PathBuf {
    root().join("curobo/content/configs/task")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

fn f32_text(value: f32) -> Value {
    Value::String(format!("{value:.12}"))
}

fn f32_text4(value: f32) -> Value {
    let text = format!("{value:.4}");
    Value::String(if text == "-0.0000" {
        "0.0000".to_owned()
    } else {
        text
    })
}

fn f32_list(values: &[f32]) -> Value {
    Value::Array(values.iter().map(|value| f32_text(*value)).collect())
}

fn f32_list4(values: &[f32]) -> Value {
    Value::Array(values.iter().map(|value| f32_text4(*value)).collect())
}

fn string_list(values: &[String]) -> Value {
    Value::Array(
        values
            .iter()
            .map(|value| Value::String(value.clone()))
            .collect(),
    )
}

fn optional_string(value: &Option<String>) -> Value {
    value
        .as_ref()
        .map_or(Value::Null, |value| Value::String(value.clone()))
}

fn config_value(value: &ConfigValue) -> Value {
    match value {
        ConfigValue::Null => Value::Null,
        ConfigValue::Bool(value) => Value::Bool(*value),
        ConfigValue::Integer(value) => json!(value),
        ConfigValue::Float(value) => f32_text(*value),
        ConfigValue::String(value) => Value::String(value.clone()),
        ConfigValue::List(values) => Value::Array(values.iter().map(config_value).collect()),
        ConfigValue::Map(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| (key.clone(), config_value(value)))
                .collect(),
        ),
    }
}

fn scalar_or_vec(value: &Option<curobo_model::ScalarOrVec>) -> Value {
    value.as_ref().map_or(Value::Null, |value| match value {
        curobo_model::ScalarOrVec::Scalar(value) => f32_text(*value),
        curobo_model::ScalarOrVec::Vec(values) => f32_list(values),
    })
}

fn f64_map(entries: &Option<Vec<(String, f32)>>) -> Value {
    match entries {
        None => Value::Null,
        Some(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| (key.clone(), f32_text(*value)))
                .collect(),
        ),
    }
}

fn kinematics_json(cfg: &KinematicsCfg) -> Value {
    let cspace = cfg.cspace.as_ref();
    let mut cspace_json = Map::new();
    cspace_json.insert(
        "joint_names".to_owned(),
        cspace.map_or(Value::Null, |cspace| string_list(&cspace.joint_names)),
    );
    for (key, value) in [
        (
            "default_joint_position",
            cspace
                .and_then(|c| c.default_joint_position.as_ref())
                .map_or(Value::Null, |v| f32_list(v)),
        ),
        (
            "null_space_weight",
            cspace
                .and_then(|c| c.null_space_weight.as_ref())
                .map_or(Value::Null, |v| f32_list(v)),
        ),
        (
            "cspace_distance_weight",
            cspace
                .and_then(|c| c.cspace_distance_weight.as_ref())
                .map_or(Value::Null, |v| f32_list(v)),
        ),
        (
            "null_space_maximum_distance",
            cspace
                .and_then(|c| c.null_space_maximum_distance.as_ref())
                .map_or(Value::Null, |v| f32_list(v)),
        ),
        (
            "max_acceleration",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.max_acceleration)),
        ),
        (
            "max_jerk",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.max_jerk)),
        ),
        (
            "velocity_scale",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.velocity_scale)),
        ),
        (
            "acceleration_scale",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.acceleration_scale)),
        ),
        (
            "jerk_scale",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.jerk_scale)),
        ),
        (
            "position_limit_clip",
            cspace.map_or(Value::Null, |c| scalar_or_vec(&c.position_limit_clip)),
        ),
    ] {
        cspace_json.insert(key.to_owned(), value);
    }
    let sphere_buffer = match &cfg.collision_sphere_buffer {
        None => Value::Null,
        Some(curobo_model::SphereBuffer::Scalar(value)) => f32_text(*value),
        Some(curobo_model::SphereBuffer::PerLink(entries)) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| (key.clone(), f32_text(*value)))
                .collect(),
        ),
    };
    let spheres = match &cfg.collision_spheres {
        None => Value::Null,
        Some(links) => Value::Object(
            links
                .iter()
                .map(|(link, spheres)| {
                    (
                        link.clone(),
                        Value::Array(
                            spheres
                                .iter()
                                .map(|sphere| {
                                    json!({
                                        "center": f32_list(&sphere.center),
                                        "radius": f32_text(sphere.radius),
                                    })
                                })
                                .collect(),
                        ),
                    )
                })
                .collect(),
        ),
    };
    let extra_collision_spheres = match &cfg.extra_collision_spheres {
        None => Value::Null,
        Some(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| (key.clone(), json!(value)))
                .collect(),
        ),
    };
    let extra_links = Value::Object(
        cfg.extra_links
            .iter()
            .map(|(key, link)| {
                (
                    key.clone(),
                    json!({
                        "link_name": link.link_name,
                        "joint_name": link.joint_name,
                        "joint_type": link.joint_type.name(),
                        "parent_link_name": link.parent_link_name,
                        "child_link_name": optional_string(&link.child_link_name),
                        "fixed_transform": f32_list(&link.fixed_transform),
                        "joint_limits": link.joint_limits.map_or(Value::Null, |v| f32_list(&v)),
                        "joint_velocity_limits": link.joint_velocity_limits.map_or(Value::Null, |v| f32_list(&v)),
                        "mimic_joint_name": optional_string(&link.mimic_joint_name),
                    }),
                )
            })
            .collect(),
    );
    let self_collision_ignore = match &cfg.self_collision_ignore {
        None => Value::Null,
        Some(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, ignored)| (key.clone(), string_list(ignored)))
                .collect(),
        ),
    };
    json!({
        "format_version": cfg.format_version.map_or(Value::Null, f32_text),
        "grasp_contact_link_names": cfg.grasp_contact_link_names.as_ref().map_or(Value::Null, |v| string_list(v)),
        "asset_root_path": optional_string(&cfg.asset_root_path),
        "base_link": cfg.base_link,
        "collision_link_names": string_list(&cfg.collision_link_names),
        "collision_sphere_buffer": sphere_buffer,
        "collision_spheres": spheres,
        "cspace": Value::Object(cspace_json),
        "tool_frames": string_list(&cfg.tool_frames),
        "extra_collision_spheres": extra_collision_spheres,
        "extra_links": extra_links,
        "lock_joints": f64_map(&cfg.lock_joints),
        "mesh_link_names": string_list(&cfg.mesh_link_names),
        "self_collision_buffer": f64_map(&cfg.self_collision_buffer),
        "self_collision_ignore": self_collision_ignore,
        "urdf_path": optional_string(&cfg.urdf_path),
        "use_global_cumul": cfg.use_global_cumul.map_or(Value::Null, Value::Bool),
        "add_object_link": cfg.add_object_link.map_or(Value::Null, Value::Bool),
        "external_asset_path": optional_string(&cfg.external_asset_path),
        "external_robot_configs_path": optional_string(&cfg.external_robot_configs_path),
        "load_meshes": cfg.load_meshes.map_or(Value::Null, Value::Bool),
        "use_external_assets": cfg.use_external_assets.map_or(Value::Null, Value::Bool),
        "load_tool_frames_with_mesh": cfg.load_tool_frames_with_mesh.map_or(Value::Null, Value::Bool),
    })
}

fn urdf_json(urdf: &UrdfModel) -> Value {
    let joints: Vec<Value> = urdf
        .joints
        .iter()
        .map(|joint| {
            let origin: Vec<Value> = joint
                .origin
                .matrix
                .iter()
                .map(|row| f32_list4(row))
                .collect();
            let axis = if joint.curobo_type == curobo_model::CuroboJointType::Fixed {
                Value::Null
            } else {
                f32_list4(&joint.axis)
            };
            let limits = joint.limits.map_or(Value::Null, |limits| {
                json!({
                    "lower": f32_text4(limits.lower),
                    "upper": f32_text4(limits.upper),
                    "velocity": f32_text4(limits.velocity),
                    "effort": f32_text4(limits.effort),
                })
            });
            let mimic = joint.mimic.as_ref().map_or(Value::Null, |mimic| {
                json!({
                    "joint": mimic.joint,
                    "multiplier": f32_text4(mimic.multiplier),
                    "offset": f32_text4(mimic.offset),
                })
            });
            json!({
                "name": joint.name,
                "type": joint.joint_type.as_str(),
                "curobo_type": joint.curobo_type.name(),
                "parent": joint.parent,
                "child": joint.child,
                "origin": Value::Array(origin),
                "axis": axis,
                "limits": limits,
                "mimic": mimic,
            })
        })
        .collect();
    json!({
        "root_link": urdf.root_link,
        "link_names": string_list(&urdf.links.iter().map(|link| link.name.clone()).collect::<Vec<_>>()),
        "joints": joints,
        "actuated_joint_names": string_list(&urdf.actuated_joint_names),
        "mimic_joint_map": Value::Object(
            urdf.mimic_joint_map
                .iter()
                .map(|(key, value)| (key.clone(), Value::String(value.clone())))
                .collect(),
        ),
    })
}

fn load_urdf(relative: &str) -> UrdfModel {
    UrdfModel::from_file(assets_dir().join(relative))
        .unwrap_or_else(|error| panic!("{relative}: {error}"))
}

#[test]
fn config_all() {
    let mut robots = Map::new();
    for (key, file) in ROBOTS {
        let config = RobotCfg::from_file(robots_dir().join(file)).expect("robot config parses");
        let urdf_path = config.kinematics.urdf_path.clone().expect("urdf path");
        let urdf = load_urdf(&urdf_path);
        robots.insert(
            key.to_owned(),
            json!({
                "cfg": kinematics_json(&config.kinematics),
                "urdf": urdf_json(&urdf),
            }),
        );
    }
    let xrdf_urdf = "robot/ur_description/ur10e.urdf";
    let xrdf = XrdfCfg::from_file(robots_dir().join("ur10e.xrdf")).expect("xrdf parses");
    let kinematics = xrdf
        .to_kinematics(&load_urdf(xrdf_urdf), xrdf_urdf)
        .expect("xrdf converts");
    robots.insert(
        "ur10e_xrdf".to_owned(),
        json!({
            "cfg": kinematics_json(&kinematics),
            "urdf": urdf_json(&load_urdf(xrdf_urdf)),
        }),
    );
    assert_eq!(robots.len(), 7);

    let mut tasks = Map::new();
    for file in TASKS {
        let task = TaskCfg::from_file(tasks_dir().join(file)).expect("task config parses");
        tasks.insert(file.to_owned(), config_value(&task.to_config_value()));
    }
    assert_eq!(tasks.len(), 14);

    let actual = json!({ "robots": robots, "tasks": tasks });
    let expected: Value = serde_json::from_str(include_str!("expected/config_dump.json"))
        .expect("expected dump is valid JSON");
    if actual != expected {
        let mut mismatches = Vec::new();
        collect_diffs("", &actual, &expected, &mut mismatches);
        panic!("python dump mismatch:\n{}", mismatches.join("\n"));
    }
}

fn collect_diffs(path: &str, actual: &Value, expected: &Value, out: &mut Vec<String>) {
    match (actual, expected) {
        (Value::Object(actual), Value::Object(expected)) => {
            for (key, value) in actual {
                let child = format!("{path}.{key}");
                match expected.get(key) {
                    Some(expected) => collect_diffs(&child, value, expected, out),
                    None => out.push(format!("{child}: unexpected in rust dump")),
                }
                if out.len() > 30 {
                    return;
                }
            }
            for key in expected.keys() {
                if !actual.contains_key(key) {
                    out.push(format!("{path}.{key}: missing from rust dump"));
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
                collect_diffs(&format!("{path}[{index}]"), actual, expected, out);
            }
        }
        _ if actual != expected => {
            out.push(format!("{path}: {actual} != {expected}"));
        }
        _ => {}
    }
}

#[test]
fn config_robot_counts_and_links() {
    let franka = RobotCfg::from_file(robots_dir().join("franka.yml")).expect("franka parses");
    let cspace = franka.kinematics.cspace.as_ref().expect("franka cspace");
    assert_eq!(cspace.joint_names.len(), 9);
    assert_eq!(franka.kinematics.tool_frames, vec!["panda_hand".to_owned()]);
    assert_eq!(franka.kinematics.lock_joint_values().len(), 2);
    let attached = franka
        .kinematics
        .extra_link("attached_object")
        .expect("attached object slot");
    assert_eq!(attached.parent_link_name, "panda_hand");
    let urdf = load_urdf("robot/franka_description/franka_panda.urdf");
    assert_eq!(urdf.root_link, "base_link");
    assert_eq!(urdf.actuated_joint_names.len(), 9);

    let mimic = load_urdf("robot/simple/simple_mimic_robot.urdf");
    assert_eq!(mimic.mimic_joint_map.len(), 1);
    assert_eq!(
        mimic.mimic_joint_map[0],
        (
            "chain_1_mimic_joint_2".to_owned(),
            "chain_1_active_joint_1".to_owned()
        )
    );
    assert!(
        !mimic
            .actuated_joint_names
            .contains(&"chain_1_mimic_joint_2".to_owned())
    );

    let g1 = RobotCfg::from_file(robots_dir().join("unitree_g1.yml")).expect("g1 parses");
    assert_eq!(g1.kinematics.extra_links.len(), 6);
    assert_eq!(
        g1.kinematics
            .extra_link("base_link_z")
            .expect("z link")
            .joint_type,
        curobo_model::CuroboJointType::ZPrism
    );
}

#[test]
fn config_errors_are_typed() {
    let malformed = RobotCfg::parse("robot_cfg: [", "malformed.yml");
    assert!(matches!(malformed, Err(ConfigError::Yaml { .. })));

    let duplicate_link = UrdfModel::parse(
        r#"<robot name="r">
             <link name="a"/><link name="a"/>
           </robot>"#,
        "duplicate.urdf",
    );
    assert!(matches!(
        duplicate_link,
        Err(ConfigError::DuplicateLink { ref link }) if link == "a"
    ));

    let missing_parent = UrdfModel::parse(
        r#"<robot name="r">
             <link name="a"/><link name="b"/>
             <joint name="j" type="fixed">
               <parent link="a"/><child link="c"/>
             </joint>
           </robot>"#,
        "missing_parent.urdf",
    );
    assert!(matches!(
        missing_parent,
        Err(ConfigError::MissingLink { ref link, .. }) if link == "c"
    ));

    let undeclared_parent = UrdfModel::parse(
        r#"<robot name="r">
             <link name="a"/>
             <joint name="j" type="fixed">
               <parent link="missing"/><child link="a"/>
             </joint>
           </robot>"#,
        "undeclared_parent.urdf",
    );
    assert!(matches!(
        undeclared_parent,
        Err(ConfigError::MissingLink { ref link, .. }) if link == "missing"
    ));

    let invalid_type = UrdfModel::parse(
        r#"<robot name="r">
             <link name="a"/><link name="b"/>
             <joint name="j" type="floating">
               <parent link="a"/><child link="b"/>
             </joint>
           </robot>"#,
        "invalid_type.urdf",
    );
    assert!(matches!(
        invalid_type,
        Err(ConfigError::InvalidJointType { ref joint, .. }) if joint == "j"
    ));

    let cyclic = UrdfModel::parse(
        r#"<robot name="r">
             <link name="a"/><link name="b"/>
             <joint name="j1" type="fixed">
               <parent link="a"/><child link="b"/>
             </joint>
             <joint name="j2" type="fixed">
               <parent link="b"/><child link="a"/>
             </joint>
           </robot>"#,
        "cyclic.urdf",
    );
    assert!(matches!(
        cyclic,
        Err(ConfigError::MissingRoot) | Err(ConfigError::CyclicTree { .. })
    ));

    let unknown_task = TaskCfg::parse(
        "optimizer:\n  solver_type: lbfgs\n  not_a_setting: 1\n",
        "unknown.yml",
    );
    assert!(matches!(
        unknown_task,
        Err(ConfigError::UnknownKey { ref key, .. }) if key == "not_a_setting"
    ));

    let unknown_robot = RobotCfg::parse(
        "robot_cfg:\n  kinematics:\n    base_link: a\n    tool_frames: [a]\n    not_a_field: 1\n",
        "unknown_robot.yml",
    );
    assert!(matches!(
        unknown_robot,
        Err(ConfigError::UnknownKey { ref key, .. }) if key == "not_a_field"
    ));

    let bad_cspace_lengths = RobotCfg::parse(
        "robot_cfg:\n  kinematics:\n    base_link: a\n    tool_frames: [a]\n    cspace:\n      joint_names: [j1, j2]\n      default_joint_position: [0.0]\n",
        "lengths.yml",
    );
    assert!(matches!(
        bad_cspace_lengths,
        Err(ConfigError::LengthMismatch { .. })
    ));

    let bad_solver = TaskCfg::parse("optimizer:\n  solver_type: not_a_solver\n", "solver.yml");
    assert!(matches!(
        bad_solver,
        Err(ConfigError::UnsupportedSolver { .. })
    ));
}
