// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Builds robots from their URDF and meshes, exports the URDF, reloads it, and
//! updates already-locked joint values in place.

use std::path::{Path, PathBuf};

use curobo_model::{
    KinematicsCfg, KinematicsModel, LiveModel, ModelError, RobotBuilder, RobotDebugger, UrdfModel,
};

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

fn franka() -> (KinematicsCfg, RobotBuilder) {
    RobotBuilder::from_robot_file(robots_dir().join("franka.yml"), assets_dir())
        .expect("franka robot config and urdf build")
}

fn temp_urdf(case: &str, label: &str, text: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "curobo-authoring-{}-{case}-{label}.urdf",
        std::process::id()
    ));
    std::fs::write(&path, text).expect("exported urdf writes");
    path
}

#[test]
fn authoring_golden_franka_build_export_reload() {
    let (cfg, builder) = franka();
    let model = builder.build(&cfg).expect("franka model builds");
    let path = temp_urdf("franka", "build", &builder.export_urdf());
    let reloaded_tree = UrdfModel::from_file(&path).expect("exported urdf parses");
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        &reloaded_tree,
        builder.urdf(),
        "exported tree parses back into the same tree"
    );

    let reloaded =
        KinematicsModel::from_config(&cfg, &reloaded_tree).expect("exported model builds");
    let names = |model: &KinematicsModel| -> Vec<(String, Option<usize>)> {
        model
            .links()
            .iter()
            .map(|link| (link.name.clone(), link.parent))
            .collect()
    };
    let transforms = |model: &KinematicsModel| -> Vec<_> {
        model.links().iter().map(|link| link.transform).collect()
    };
    assert_eq!(names(&reloaded), names(&model), "link names and parents");
    assert_eq!(transforms(&reloaded), transforms(&model), "link transforms");
    assert_eq!(reloaded.joint_names(), model.joint_names());
    assert_eq!(reloaded.joint_limits(), model.joint_limits());
    assert_eq!(reloaded.locked_joints(), model.locked_joints());
    assert_eq!(reloaded.tool_frames(), model.tool_frames());
    assert_eq!(reloaded.spheres(), model.spheres(), "collision spheres");
    assert_eq!(
        reloaded.self_collision_pairs(),
        model.self_collision_pairs()
    );
    assert_eq!(reloaded, model, "reloaded model equals the built model");
}

#[test]
fn authoring_golden_urdf_round_trips_every_configured_robot() {
    for (label, file) in ROBOTS {
        let (cfg, builder) = RobotBuilder::from_robot_file(robots_dir().join(file), assets_dir())
            .unwrap_or_else(|error| panic!("{label} builds: {error}"));
        builder
            .mesh_paths()
            .unwrap_or_else(|error| panic!("{label} meshes resolve: {error}"));
        let model = builder
            .build(&cfg)
            .unwrap_or_else(|error| panic!("{label} model builds: {error}"));
        let path = temp_urdf("all", label, &builder.export_urdf());
        let reloaded_tree = UrdfModel::from_file(&path)
            .unwrap_or_else(|error| panic!("{label} exported urdf parses: {error}"));
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            &reloaded_tree,
            builder.urdf(),
            "{label} exported tree round-trips"
        );
        let reloaded = KinematicsModel::from_config(&cfg, &reloaded_tree)
            .unwrap_or_else(|error| panic!("{label} exported model builds: {error}"));
        assert_eq!(reloaded, model, "{label} exported model round-trips");
    }
}

#[test]
fn authoring_golden_in_place_lock_update_preserves_layout() {
    let (cfg, builder) = franka();
    let urdf = builder.into_urdf();
    let mut live = LiveModel::new(cfg.clone(), urdf.clone()).expect("franka live model builds");
    let locked: Vec<String> = live
        .model()
        .locked_joints()
        .iter()
        .map(|joint| joint.name.clone())
        .collect();
    assert_eq!(locked, ["panda_finger_joint1", "panda_finger_joint2"]);
    let dof = live.model().dof();
    let links = live.model().links().to_vec();
    let spheres = live.model().spheres().to_vec();
    let pairs = live.model().self_collision_pairs().to_vec();
    assert_eq!(live.locked_values(), &[0.04, 0.04]);
    let links_ptr = live.model().links().as_ptr();
    let spheres_ptr = live.model().spheres().as_ptr();
    let pairs_ptr = live.model().self_collision_pairs().as_ptr();
    let values_ptr = live.locked_values().as_ptr();

    live.update_locked_joints(&[("panda_finger_joint1", 0.02), ("panda_finger_joint2", 0.02)])
        .expect("locked joint values update in place");

    assert_eq!(live.locked_values(), &[0.02, 0.02]);
    assert_eq!(live.model().dof(), dof);
    assert_eq!(live.model().links().as_ptr(), links_ptr, "link buffer");
    assert_eq!(
        live.model().spheres().as_ptr(),
        spheres_ptr,
        "sphere buffer"
    );
    assert_eq!(
        live.model().self_collision_pairs().as_ptr(),
        pairs_ptr,
        "pair buffer"
    );
    assert_eq!(
        live.locked_values().as_ptr(),
        values_ptr,
        "locked value buffer"
    );
    assert_eq!(live.model().spheres(), spheres.as_slice());
    assert_eq!(live.model().self_collision_pairs(), pairs.as_slice());

    let changed: Vec<usize> = live
        .model()
        .links()
        .iter()
        .zip(&links)
        .enumerate()
        .filter(|(_, (live, before))| *live != *before)
        .map(|(index, _)| index)
        .collect();
    assert!(!changed.is_empty(), "the fingers move with their joints");
    assert!(
        changed.len() < links.len(),
        "the base and arm links keep their transforms"
    );
    let base = live.model().link_index("panda_link0").expect("franka base");
    assert!(!changed.contains(&base));

    let mut expected_cfg = cfg;
    expected_cfg.lock_joints = Some(vec![
        ("panda_finger_joint1".to_owned(), 0.02),
        ("panda_finger_joint2".to_owned(), 0.02),
    ]);
    let expected = KinematicsModel::from_config(&expected_cfg, &urdf).expect("model rebuilds");
    assert_eq!(live.model(), &expected, "in-place model equals a rebuild");
}

#[test]
fn authoring_golden_in_place_update_rejects_active_joint() {
    let (cfg, builder) = franka();
    let mut live = LiveModel::new(cfg, builder.into_urdf()).expect("franka live model builds");
    let before = live.model().clone();
    let error = live
        .update_locked_joints(&[("panda_joint1", 0.1)])
        .expect_err("changing the active joint set is not an in-place update");
    match error {
        ModelError::TopologyChange { surface, detail } => {
            assert_eq!(surface, "the locked joint set");
            assert!(detail.contains("panda_joint1"), "detail names the joint");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(live.model(), &before, "a rejected update writes nothing");
    assert_eq!(live.locked_values(), &[0.04, 0.04]);
}

#[test]
fn authoring_golden_in_place_update_rejects_unknown_or_non_finite_joint() {
    let (cfg, builder) = franka();
    let mut live = LiveModel::new(cfg, builder.into_urdf()).expect("franka live model builds");
    let error = live
        .update_locked_joints(&[("not_a_joint", 0.1)])
        .expect_err("an unknown joint is a topology change");
    assert!(matches!(error, ModelError::TopologyChange { .. }));
    let error = live
        .update_locked_joints(&[("panda_finger_joint1", f32::NAN)])
        .expect_err("a non-finite value is rejected");
    assert!(
        matches!(error, ModelError::NonFiniteJointValue { ref joint, .. } if joint == "panda_finger_joint1")
    );
    assert_eq!(live.locked_values(), &[0.04, 0.04]);
}

#[test]
fn authoring_golden_rebuilt_takes_a_different_lock_set() {
    let (cfg, builder) = franka();
    let live = LiveModel::new(cfg.clone(), builder.into_urdf()).expect("franka live model builds");
    let mut single = cfg;
    single.lock_joints = Some(vec![("panda_finger_joint1".to_owned(), 0.0)]);
    let rebuilt = live
        .rebuilt(&single)
        .expect("a lock set change is a separate operation");
    assert_eq!(rebuilt.model().dof(), live.model().dof() + 1);
    assert_eq!(rebuilt.model().locked_joints().len(), 1);
    assert_eq!(rebuilt.locked_values(), &[0.0]);
}

#[test]
fn authoring_golden_missing_mesh_is_typed() {
    let dir = std::env::temp_dir().join(format!(
        "curobo-authoring-missing-mesh-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp mesh dir creates");
    let text = concat!(
        "<?xml version=\"1.0\"?>\n<robot name=\"missing\">\n",
        "  <link name=\"base\"/>\n",
        "  <link name=\"tip\"><visual><geometry>",
        "<mesh filename=\"meshes/absent.obj\"/>",
        "</geometry></visual></link>\n",
        "  <joint name=\"j\" type=\"fixed\"><parent link=\"base\"/><child link=\"tip\"/></joint>\n",
        "</robot>\n",
    );
    let path = dir.join("robot.urdf");
    std::fs::write(&path, text).expect("urdf writes");
    let builder = RobotBuilder::from_file(&path, &dir).expect("urdf parses");
    assert_eq!(
        builder.resolve_mesh("meshes/a.obj"),
        dir.join("meshes/a.obj")
    );
    assert_eq!(
        builder.resolve_mesh("package://pkg/meshes/a.obj"),
        dir.join("meshes/a.obj")
    );
    assert_eq!(
        builder.resolve_mesh("file:///tmp/a.obj"),
        PathBuf::from("/tmp/a.obj")
    );
    let error = builder.mesh_paths().expect_err("a missing mesh fails");
    match error {
        ModelError::MissingMesh { link, mesh, path } => {
            assert_eq!(link, "tip");
            assert_eq!(mesh, "meshes/absent.obj");
            assert!(
                path.ends_with("meshes/absent.obj"),
                "resolved path is named"
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn authoring_golden_export_preserves_signed_axes_and_mimic() {
    let text = concat!(
        "<?xml version=\"1.0\"?>\n<robot name=\"signed\">\n",
        "  <link name=\"base\"/>\n",
        "  <link name=\"rot\"><inertial>",
        "<origin xyz=\"0.1 0.2 0.3\" rpy=\"0 0.7 0\"/>",
        "<mass value=\"1.5\"/>",
        "<inertia ixx=\"0.01\" iyy=\"0.02\" izz=\"0.03\" ixy=\"0.001\" ixz=\"0\" iyz=\"0\"/>",
        "</inertial>",
        "<visual><origin xyz=\"0 0 0.1\" rpy=\"0 1.57 0\"/><geometry>",
        "<mesh filename=\"meshes/part.stl\" scale=\"1 2 1\"/>",
        "</geometry></visual>",
        "<collision><geometry>",
        "<mesh filename=\"package://pkg/meshes/part.stl\"/>",
        "</geometry></collision></link>\n",
        "  <link name=\"tip\"/>\n",
        "  <joint name=\"j_rev\" type=\"continuous\">",
        "<origin xyz=\"0 0 0.05\"/><parent link=\"base\"/><child link=\"rot\"/>",
        "<axis xyz=\"0 -1 0\"/><limit velocity=\"2\" effort=\"10\"/></joint>\n",
        "  <joint name=\"j_neg\" type=\"revolute\">",
        "<origin xyz=\"0 0.1 0\"/><parent link=\"rot\"/><child link=\"tip\"/>",
        "<axis xyz=\"0 0 -1\"/>\n",
        "<limit lower=\"-1\" upper=\"1\" velocity=\"1\" effort=\"5\"/>\n",
        "<mimic joint=\"j_rev\" multiplier=\"-1\" offset=\"0.5\"/></joint>\n",
        "</robot>\n",
    );
    let parsed = UrdfModel::parse(text, "signed.urdf").expect("synthetic urdf parses");
    let exported = parsed.to_urdf_string();
    assert!(
        exported.contains("<axis xyz=\"0 -1 0\"/>"),
        "a negative y axis is written back"
    );
    assert!(
        exported.contains("<axis xyz=\"0 0 -1\"/>"),
        "a negative z axis is written back"
    );
    let reloaded = UrdfModel::parse(&exported, "signed-export.urdf").expect("export parses");
    assert_eq!(
        reloaded, parsed,
        "signed axes, mimic, and meshes round-trip"
    );
}

#[test]
fn authoring_golden_debugger_reports_model_facts() {
    let debugger = RobotDebugger::from_robot_file(robots_dir().join("franka.yml"), assets_dir())
        .expect("franka debugger builds");
    let model = debugger.model().clone();
    let report = debugger.report();
    assert_eq!(report.base_link, model.base_link());
    assert_eq!(report.active_joints, model.joint_names());
    assert_eq!(
        report.locked_joints,
        vec![
            ("panda_finger_joint1".to_owned(), 0.04),
            ("panda_finger_joint2".to_owned(), 0.04),
        ]
    );
    assert_eq!(report.tool_frames, model.tool_frames());
    assert_eq!(report.sphere_count, model.spheres().len());
    let counted: usize = report
        .link_sphere_counts
        .iter()
        .map(|(_, count)| *count)
        .sum();
    assert_eq!(counted, report.sphere_count);
    let mut cross_link = 0usize;
    for (low, first) in model.spheres().iter().enumerate() {
        for second in model.spheres().iter().skip(low + 1) {
            if first.link != second.link {
                cross_link += 1;
            }
        }
    }
    assert_eq!(
        report.self_collision_pair_count,
        model.self_collision_pairs().len()
    );
    assert_eq!(
        report.self_collision_pair_count + report.ignored_pair_count,
        cross_link
    );
    assert!(
        report.ignored_pair_count > 0,
        "the ignore table removes pairs"
    );
}
