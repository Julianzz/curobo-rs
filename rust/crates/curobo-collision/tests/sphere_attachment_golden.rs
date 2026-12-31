// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the voxel sphere fit and the attachment lifecycle with the
//! committed golden fixture and with the model's own inertial properties.
//!
//! `tests/expected/sphere_fit.json` is produced by an independent NumPy
//! implementation in `generate_expected.py`: the voxel grid, the closest-face
//! sign, and every metric sample set are recomputed with `trimesh` proximity
//! queries and NumPy, so a Rust regression in either the fit or the metrics
//! shows up as a value mismatch. The fit is also compared against the analytic
//! unit-cube result (pitch 0.5, two cells per axis, radius 0.25).
//!
//! The attachment half of the fixture is the real Franka model: `attached_object`
//! reserves four collision-sphere slots, and the tests attach a scene cuboid,
//! check that the world copy stops colliding while the attached spheres collide
//! with the adjacent wall, then detach and check the original spheres, the
//! re-enabled world object, and the payload inertial are restored.

use std::path::{Path, PathBuf};

use curobo_collision::{
    AttachmentError, AttachmentManager, Cuboid, INACTIVE_SPHERE_RADIUS, LinkInertial, MeshObstacle,
    ObstacleType, Scene, SceneCapacity, SceneCollision, SceneCollisionCfg, SphereFitConfig,
    SphereFitMetricCfg, TriangleMesh, compute_sphere_fit_metrics, fit_spheres_to_mesh,
};
use curobo_model::KinematicsModel;
use curobo_types::{Quat, Se3, Tensor, Vec3};
use serde_json::Value;

/// Center and radius tolerance of the fit, in meters.
const SPHERE_ATOL: f32 = 1e-5;

/// Fraction tolerance of coverage and protrusion, and of the volume ratio.
const FRACTION_ATOL: f32 = 0.02;

/// Distance tolerance of the gap and protrusion statistics, in meters.
const DISTANCE_ATOL: f32 = 5e-4;

/// Pitch tolerance of the voxel grid, in meters.
const PITCH_ATOL: f32 = 1e-6;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

fn dump() -> Value {
    let text = std::fs::read_to_string(expected_dir().join("sphere_fit.json"))
        .expect("the committed sphere-fit dump is readable");
    serde_json::from_str(&text).expect("the sphere-fit dump is json")
}

/// Reads a JSON number as float32 without a float64 round trip.
fn number(value: &Value, what: &str) -> f32 {
    assert!(value.is_number(), "{what} is a JSON number, found {value}");
    value
        .to_string()
        .parse::<f32>()
        .unwrap_or_else(|error| panic!("{what} {value} parses as float32: {error}"))
}

fn count(value: &Value, what: &str) -> usize {
    let parsed = number(value, what);
    assert!(
        parsed >= 0.0 && parsed.fract() == 0.0,
        "{what} is a non-negative integer, found {value}"
    );
    parsed as usize
}

fn floats(value: &Value, what: &str) -> Vec<f32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what} is a JSON array"))
        .iter()
        .map(|entry| number(entry, what))
        .collect()
}

fn assert_close(actual: f32, expected: f32, atol: f32, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= atol,
        "{what}: actual {actual}, expected {expected}, error {error} above {atol}"
    );
}

fn franka_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(
        root().join("curobo/content/configs/robot/franka.yml"),
        root().join("curobo/content/assets"),
    )
    .expect("the Franka model builds")
}

fn finger_mesh() -> TriangleMesh {
    TriangleMesh::from_obj_file(fixtures_dir().join("franka_finger.obj"))
        .expect("the Franka finger fixture loads")
}

fn sphere_tensor(
    spheres: &[curobo_model::CollisionSphere],
    radius_override: Option<f32>,
) -> Tensor {
    let mut values = Vec::with_capacity(spheres.len() * 4);
    for sphere in spheres {
        values.extend_from_slice(&[
            sphere.center[0],
            sphere.center[1],
            sphere.center[2],
            radius_override.unwrap_or(sphere.radius),
        ]);
    }
    Tensor::new(&[1, 1, spheres.len(), 4], values).expect("the sphere tensor layout is valid")
}

fn scene_cost(scene: &Scene, spheres: &Tensor) -> Vec<f32> {
    let mut collision =
        SceneCollision::new(SceneCollisionCfg::default()).expect("the scene query is valid");
    collision
        .forward(scene, spheres)
        .expect("the scene query accepts the tensor");
    collision.distance().data().to_vec()
}

fn identity() -> Se3 {
    Se3::from_position_quaternion(
        Vec3::new(0.0, 0.0, 0.0).expect("zero is finite"),
        Quat::new(1.0, 0.0, 0.0, 0.0).expect("the identity quaternion is finite"),
    )
    .expect("the identity pose is rigid")
}

fn translation(values: [f32; 3]) -> Se3 {
    Se3::from_position_quaternion(
        Vec3::from_array(values).expect("a translation is finite"),
        Quat::new(1.0, 0.0, 0.0, 0.0).expect("the identity quaternion is finite"),
    )
    .expect("a translation is rigid")
}

fn quarter_turn_z() -> Se3 {
    let half = std::f32::consts::FRAC_1_SQRT_2;
    Se3::from_position_quaternion(
        Vec3::new(0.0, 0.0, 0.0).expect("zero is finite"),
        Quat::new(half, 0.0, 0.0, half).expect("a unit quaternion is finite"),
    )
    .expect("a rotation is rigid")
}

#[test]
fn sphere_attachment_golden_fit_metrics_match_the_independent_dump() {
    let golden = dump();
    let finger = &golden["franka_finger"];
    let expected_triangles = count(&finger["triangle_count"], "finger triangle count");
    let expected_vertices = count(&finger["vertex_count"], "finger vertex count");
    let mesh = finger_mesh();
    assert_eq!(mesh.triangle_count(), expected_triangles);
    assert_eq!(mesh.vertex_count(), expected_vertices);

    let config = SphereFitConfig {
        num_spheres: count(&finger["num_spheres"], "finger num_spheres"),
        minimum_radius: number(&finger["minimum_radius"], "finger minimum_radius"),
    };
    let fitted = fit_spheres_to_mesh(&mesh, config).expect("the finger mesh fits");
    assert_eq!(
        fitted.candidate_count,
        count(&finger["candidate_count"], "finger candidate count")
    );
    assert_close(
        fitted.voxel_pitch,
        number(&finger["voxel_pitch"], "finger voxel pitch"),
        PITCH_ATOL,
        "finger voxel pitch",
    );
    let expected_spheres = finger["spheres"]
        .as_array()
        .expect("the golden spheres are an array");
    assert_eq!(
        fitted.spheres.len(),
        expected_spheres.len(),
        "fitted sphere count"
    );
    for (index, (sphere, expected)) in fitted.spheres.iter().zip(expected_spheres).enumerate() {
        let expected = floats(expected, "golden sphere");
        assert_eq!(expected.len(), 4, "a golden sphere has four values");
        for (axis, value) in expected.iter().take(3).enumerate() {
            assert_close(
                sphere.center[axis],
                *value,
                SPHERE_ATOL,
                &format!("sphere {index} center {axis}"),
            );
        }
        assert_close(
            sphere.radius,
            expected[3],
            SPHERE_ATOL,
            &format!("sphere {index} radius"),
        );
    }

    let repeated = fit_spheres_to_mesh(&mesh, config).expect("the finger mesh fits again");
    assert_eq!(fitted, repeated, "the voxel fit is deterministic");

    let metric_cfg = SphereFitMetricCfg {
        interior_samples: count(
            &golden["metric_cfg"]["interior_samples"],
            "interior sample count",
        ),
        surface_samples: count(
            &golden["metric_cfg"]["surface_samples"],
            "surface sample count",
        ),
        sphere_surface_samples: count(
            &golden["metric_cfg"]["sphere_surface_samples"],
            "sphere surface sample count",
        ),
    };
    let metrics = compute_sphere_fit_metrics(&mesh, &fitted.spheres, metric_cfg)
        .expect("the fitted centers are finite");
    let expected = &finger["metrics"];
    assert_eq!(
        metrics.num_spheres,
        count(&expected["num_spheres"], "metric sphere count")
    );
    assert_close(
        metrics.coverage,
        number(&expected["coverage"], "golden coverage"),
        FRACTION_ATOL,
        "coverage",
    );
    assert_close(
        metrics.protrusion,
        number(&expected["protrusion"], "golden protrusion"),
        FRACTION_ATOL,
        "protrusion",
    );
    assert_close(
        metrics.protrusion_dist_mean,
        number(&expected["protrusion_dist_mean"], "golden protrusion mean"),
        DISTANCE_ATOL,
        "protrusion distance mean",
    );
    assert_close(
        metrics.protrusion_dist_p95,
        number(&expected["protrusion_dist_p95"], "golden protrusion p95"),
        DISTANCE_ATOL,
        "protrusion distance p95",
    );
    assert_close(
        metrics.surface_gap_mean,
        number(&expected["surface_gap_mean"], "golden surface gap mean"),
        DISTANCE_ATOL,
        "surface gap mean",
    );
    assert_close(
        metrics.surface_gap_p95,
        number(&expected["surface_gap_p95"], "golden surface gap p95"),
        DISTANCE_ATOL,
        "surface gap p95",
    );
    assert_close(
        metrics.max_uncovered_gap,
        number(&expected["max_uncovered_gap"], "golden maximum gap"),
        DISTANCE_ATOL,
        "maximum uncovered gap",
    );
    assert_close(
        metrics.volume_ratio,
        number(&expected["volume_ratio"], "golden volume ratio"),
        FRACTION_ATOL,
        "volume ratio",
    );

    assert_eq!(
        metrics.protrusion, 0.0,
        "an inscribed fit on the finger shell does not protrude"
    );
    assert!(
        metrics.coverage >= 0.5,
        "half of the finger interior is covered, found {}",
        metrics.coverage
    );
    assert!(
        metrics.surface_gap_mean < 0.005,
        "mean surface gap under 5 mm, found {}",
        metrics.surface_gap_mean
    );
}

#[test]
fn sphere_attachment_golden_analytic_cube_fit_is_exact() {
    let golden = dump();
    let cube = &golden["unit_cube_analytic"];
    let mesh = TriangleMesh::from_obj_file(fixtures_dir().join("unit_cube.obj"))
        .expect("the unit cube fixture loads");
    assert_eq!(mesh.triangle_count(), 12);
    assert!(mesh.is_watertight(), "the unit cube fixture is closed");

    let fitted = fit_spheres_to_mesh(
        &mesh,
        SphereFitConfig {
            num_spheres: count(&cube["num_spheres"], "cube num_spheres"),
            minimum_radius: 0.0,
        },
    )
    .expect("the unit cube fits");
    assert_close(
        fitted.voxel_pitch,
        number(&cube["voxel_pitch"], "cube voxel pitch"),
        PITCH_ATOL,
        "cube voxel pitch",
    );
    assert_eq!(
        fitted.candidate_count,
        count(&cube["candidate_count"], "cube candidate count")
    );
    let expected = cube["spheres"]
        .as_array()
        .expect("cube spheres are an array");
    assert_eq!(fitted.spheres.len(), expected.len());
    for (index, (sphere, golden)) in fitted.spheres.iter().zip(expected).enumerate() {
        let golden = floats(golden, "golden cube sphere");
        for (axis, value) in golden.iter().take(3).enumerate() {
            assert_close(
                sphere.center[axis],
                *value,
                SPHERE_ATOL,
                &format!("cube sphere {index} center {axis}"),
            );
        }
        assert_close(
            sphere.radius,
            golden[3],
            SPHERE_ATOL,
            &format!("cube sphere {index} radius"),
        );
    }
}

#[test]
fn sphere_attachment_golden_attach_changes_collision_and_detach_restores() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let capacity = manager
        .link_capacity("attached_object")
        .expect("the attachment link is a model link");
    assert_eq!(capacity, 4, "franka.yml reserves four attachment spheres");
    let nominal = manager
        .nominal_spheres("attached_object")
        .expect("the attachment link has spheres")
        .to_vec();
    assert!(
        nominal
            .iter()
            .all(|sphere| sphere.radius == INACTIVE_SPHERE_RADIUS),
        "reserved attachment slots start inactive"
    );
    assert!(!manager.is_attached("attached_object").unwrap());

    let mut scene = Scene::new(SceneCapacity::default());
    let box_handle = scene
        .add_cuboid(Cuboid::new("box", identity(), [0.2, 0.2, 0.2]).expect("the box is valid"))
        .expect("the box fits the scene");
    let wall_handle = scene
        .add_cuboid(
            Cuboid::new("wall", translation([0.14, 0.0, 0.0]), [0.1, 1.0, 1.0])
                .expect("the wall is valid"),
        )
        .expect("the wall fits the scene");

    let probe = Tensor::new(&[1, 1, 1, 4], vec![0.0, 0.0, 0.0, 0.01])
        .expect("the probe sphere tensor is valid");
    let before = scene_cost(&scene, &probe);
    assert!(
        before[0] > 0.0,
        "the probe collides with the world box before attaching, found {}",
        before[0]
    );

    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[box_handle],
            SphereFitConfig {
                num_spheres: 4,
                minimum_radius: 0.0,
            },
            translation([0.13, 0.0, 0.0]),
        )
        .expect("the box attaches to the link");
    assert_eq!(fitted.spheres.len(), 4, "four slots hold four spheres");
    assert!(
        !scene.is_obstacle_enabled(box_handle).unwrap(),
        "attaching disables the world copy"
    );
    assert!(
        scene.is_obstacle_enabled(wall_handle).unwrap(),
        "attaching leaves other obstacles enabled"
    );
    assert_eq!(
        scene.count(ObstacleType::Cuboid),
        2,
        "the disabled world copy keeps its slot"
    );

    let after_attach = scene_cost(&scene, &probe);
    assert_eq!(
        after_attach[0], 0.0,
        "the disabled world copy no longer collides with the probe"
    );

    let attached = manager
        .link_spheres("attached_object")
        .expect("the attachment link has spheres")
        .to_vec();
    assert_eq!(attached.len(), 4);
    for (sphere, fitted) in attached.iter().zip(&fitted.spheres) {
        assert!(
            sphere.radius > 0.0,
            "the installed spheres are live, found {}",
            sphere.radius
        );
        assert_close(
            sphere.center[0],
            fitted.center[0] + 0.13,
            1e-6,
            "object_in_link maps the sphere x",
        );
        assert_close(sphere.center[1], fitted.center[1], 1e-6, "mapped y");
        assert_close(sphere.center[2], fitted.center[2], 1e-6, "mapped z");
    }
    let attached_cost = scene_cost(&scene, &sphere_tensor(&attached, None));
    assert!(
        attached_cost.iter().any(|cost| *cost > 0.0),
        "the attached spheres reach into the wall, found {attached_cost:?}"
    );

    let outcome = manager.detach(&mut scene, None).expect("detach succeeds");
    assert_eq!(outcome.link.as_deref(), Some("attached_object"));
    assert_eq!(outcome.restored_objects, vec![box_handle]);
    assert!(
        scene.is_obstacle_enabled(box_handle).unwrap(),
        "detach re-enables the world copy"
    );
    assert_eq!(
        manager
            .link_spheres("attached_object")
            .expect("the attachment link has spheres"),
        nominal.as_slice(),
        "detach restores the nominal spheres"
    );
    assert!(!manager.is_attached("attached_object").unwrap());

    let restored_cost = scene_cost(&scene, &probe);
    assert!(
        restored_cost[0] > 0.0,
        "the restored world box collides with the probe again, found {}",
        restored_cost[0]
    );
    let restored_attachment = scene_cost(&scene, &sphere_tensor(&nominal, None));
    assert!(
        restored_attachment.iter().all(|cost| *cost == 0.0),
        "the restored inactive slots contribute no collision, found {restored_attachment:?}"
    );
}

#[test]
fn sphere_attachment_golden_unknown_link_is_a_typed_error() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());
    let sphere = curobo_model::CollisionSphere {
        center: [0.0, 0.0, 0.0],
        radius: 0.01,
    };

    let error = manager
        .attach("not_a_link", &[sphere], identity())
        .expect_err("an unknown link is rejected");
    assert!(
        matches!(&error, AttachmentError::UnknownLink { link } if link == "not_a_link"),
        "expected UnknownLink, found {error:?}"
    );

    let box_handle = scene
        .add_cuboid(Cuboid::new("box", identity(), [0.1, 0.1, 0.1]).expect("the box is valid"))
        .expect("the box fits the scene");
    let error = manager
        .attach_from_scene(
            &mut scene,
            "not_a_link",
            &[box_handle],
            SphereFitConfig::default(),
            identity(),
        )
        .expect_err("an unknown link is rejected before fitting");
    assert!(
        matches!(&error, AttachmentError::UnknownLink { link } if link == "not_a_link"),
        "expected UnknownLink, found {error:?}"
    );
    assert!(scene.is_obstacle_enabled(box_handle).unwrap());

    let error = manager
        .detach(&mut scene, Some("not_a_link"))
        .expect_err("detaching an unknown link is rejected");
    assert!(
        matches!(&error, AttachmentError::UnknownLink { link } if link == "not_a_link"),
        "expected UnknownLink, found {error:?}"
    );

    let error = manager
        .link_spheres("not_a_link")
        .expect_err("an unknown link has no spheres");
    assert!(matches!(error, AttachmentError::UnknownLink { .. }));
}

#[test]
fn sphere_attachment_golden_detach_twice_is_a_typed_noop() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());
    let sphere = curobo_model::CollisionSphere {
        center: [0.1, 0.0, 0.0],
        radius: 0.01,
    };
    let attach_pose = translation([0.2, 0.3, 0.4]);
    manager
        .attach("attached_object", &[sphere], attach_pose)
        .expect("the sphere attaches");
    let installed = manager
        .link_spheres("attached_object")
        .expect("the attachment link has spheres")
        .to_vec();
    assert_eq!(installed.len(), 4);
    assert_close(installed[0].center[0], 0.3, 1e-6, "mapped center x");
    assert_close(installed[0].center[1], 0.3, 1e-6, "mapped center y");
    assert_close(installed[0].center[2], 0.4, 1e-6, "mapped center z");
    assert_eq!(installed[1].radius, INACTIVE_SPHERE_RADIUS);

    let first = manager.detach(&mut scene, None).expect("the first detach");
    assert_eq!(first.link.as_deref(), Some("attached_object"));
    assert!(!first.is_noop());
    let restored = manager
        .link_spheres("attached_object")
        .expect("the attachment link has spheres")
        .to_vec();

    let second = manager
        .detach(&mut scene, None)
        .expect("a second detach is a no-op, not a panic");
    assert!(second.is_noop(), "the second detach changed nothing");
    assert_eq!(second.link, None);
    assert!(second.restored_objects.is_empty());
    assert_eq!(
        manager
            .link_spheres("attached_object")
            .expect("the attachment link has spheres"),
        restored.as_slice(),
        "the second detach leaves the restored spheres untouched"
    );

    let explicit = manager
        .detach(&mut scene, Some("attached_object"))
        .expect("detaching a restored link is a no-op");
    assert!(explicit.is_noop());
}

#[test]
fn sphere_attachment_golden_payload_inertial_combines_and_restores() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());
    let sphere = curobo_model::CollisionSphere {
        center: [0.0, 0.0, 0.0],
        radius: 0.01,
    };
    manager
        .attach("attached_object", &[sphere], identity())
        .expect("the sphere attaches");

    let payload = LinkInertial {
        mass: 2.0,
        center_of_mass: Vec3::new(0.0, 0.0, 0.3).expect("the payload center is finite"),
        inertia: [0.01, 0.02, 0.03, 0.0, 0.0, 0.0],
    };
    let translated = translation([0.1, 0.0, 0.0]);
    let combined = manager
        .attach_payload_inertial("attached_object", payload, translated)
        .expect("the payload combines with the link");
    let model_link = &model.links()[manager_link_index(&model, "attached_object")];
    let nominal = LinkInertial {
        mass: model_link.mass,
        center_of_mass: model_link.com,
        inertia: model_link.inertia,
    };
    let (mass, center, inertia) = expected_combined_inertial(nominal, payload, translated);
    assert_close(combined.mass, mass, 1e-6, "combined mass");
    for (axis, (actual, expected)) in combined
        .center_of_mass
        .to_array()
        .iter()
        .zip(center)
        .enumerate()
    {
        assert_close(
            *actual,
            expected,
            1e-6,
            &format!("combined center of mass {axis}"),
        );
    }
    for (term, (actual, expected)) in combined.inertia.iter().zip(inertia).enumerate() {
        assert_close(
            *actual,
            expected,
            1e-6,
            &format!("combined inertia term {term}"),
        );
    }

    let rotated_payload = LinkInertial {
        mass: 2.0,
        center_of_mass: Vec3::new(0.0, 0.0, 0.0).expect("zero is finite"),
        inertia: [0.01, 0.02, 0.03, 0.0, 0.0, 0.0],
    };
    let rotated = manager
        .attach_payload_inertial("attached_object", rotated_payload, quarter_turn_z())
        .expect("a rotated payload combines");
    let (_, _, rotated_inertia) =
        expected_combined_inertial(nominal, rotated_payload, quarter_turn_z());
    assert_close(
        rotated.inertia[3],
        0.0,
        1e-6,
        "a quarter turn keeps the products of inertia zero",
    );
    for (term, (actual, expected)) in rotated.inertia.iter().zip(rotated_inertia).enumerate() {
        assert_close(
            *actual,
            expected,
            1e-6,
            &format!("rotated payload inertia term {term}"),
        );
    }

    let error = manager
        .attach_payload_inertial("panda_hand", payload, identity())
        .expect_err("a link without an attachment rejects payload inertials");
    assert!(
        matches!(&error, AttachmentError::NotAttached { link } if link == "panda_hand"),
        "expected NotAttached, found {error:?}"
    );

    let outcome = manager.detach(&mut scene, None).expect("detach succeeds");
    assert_eq!(outcome.link.as_deref(), Some("attached_object"));
    let restored = manager
        .link_inertial("attached_object")
        .expect("the attachment link is a model link");
    assert_eq!(restored.mass, model_link.mass);
    assert_eq!(restored.center_of_mass, model_link.com);
    assert_eq!(restored.inertia, model_link.inertia);
}

#[test]
fn sphere_attachment_golden_rejects_over_capacity_and_fits_mesh_obstacles() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let sphere = curobo_model::CollisionSphere {
        center: [0.0, 0.0, 0.0],
        radius: 0.01,
    };
    let error = manager
        .attach("attached_object", &[sphere; 5], identity())
        .expect_err("five spheres do not fit four slots");
    assert!(
        matches!(
            &error,
            AttachmentError::InsufficientSlots {
                capacity: 4,
                requested: 5,
                ..
            }
        ),
        "expected InsufficientSlots, found {error:?}"
    );

    let mut scene = Scene::new(SceneCapacity::default());
    let mesh = finger_mesh();
    let [lower, upper] = mesh.bounds();
    let obstacle_pose = translation([0.5, 0.0, 0.2]);
    let handle = scene
        .add_mesh(MeshObstacle::new("finger", obstacle_pose, mesh))
        .expect("the finger fits the scene");
    // The fit is in the obstacle frame, so the world-to-link transform at this
    // obstacle pose maps it back onto the mesh's own bounds.
    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[handle],
            SphereFitConfig {
                num_spheres: 4,
                minimum_radius: 0.0,
            },
            obstacle_pose.inverse(),
        )
        .expect("the finger obstacle attaches");
    assert!(!fitted.spheres.is_empty(), "the finger fit found centers");
    assert!(fitted.spheres.len() <= 4, "the fit respects four slots");
    assert!(!scene.is_obstacle_enabled(handle).unwrap());
    let installed = manager
        .link_spheres("attached_object")
        .expect("the attachment link has spheres")
        .to_vec();
    for sphere in &installed[..fitted.spheres.len()] {
        for axis in 0..3 {
            let minimum = lower[axis];
            let maximum = upper[axis];
            assert!(
                sphere.center[axis] >= minimum && sphere.center[axis] <= maximum,
                "installed sphere {axis} {} is inside the posed finger bounds [{minimum}, {maximum}]",
                sphere.center[axis]
            );
        }
    }

    let outcome = manager.detach(&mut scene, None).expect("detach succeeds");
    assert_eq!(outcome.restored_objects, vec![handle]);
    assert!(scene.is_obstacle_enabled(handle).unwrap());
}

fn manager_link_index(model: &KinematicsModel, name: &str) -> usize {
    model
        .links()
        .iter()
        .position(|link| link.name == name)
        .expect("the link is part of the model")
}

/// Independent expected combination of two inertials about the combined center.
///
/// The tensor paths here are dense `3x3` matrices; the manager packs the same
/// physics into a six-term symmetric vector.
fn expected_combined_inertial(
    link: LinkInertial,
    payload: LinkInertial,
    object_in_link: Se3,
) -> (f32, [f32; 3], [f32; 6]) {
    let rows = object_in_link.rotation().to_rows();
    let payload_com = object_in_link
        .transform_point(payload.center_of_mass)
        .to_array();
    let payload_tensor = symmetric_to_matrix(payload.inertia);
    let mut rotated = [[0.0f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            rotated[row][column] = (0..3)
                .map(|inner| rows[row][inner] * payload_tensor[inner][column])
                .sum();
        }
    }
    let mut payload_in_link = [[0.0f32; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            payload_in_link[row][column] = (0..3)
                .map(|inner| rotated[row][inner] * rows[column][inner])
                .sum();
        }
    }
    let total_mass = link.mass + payload.mass;
    let link_com = link.center_of_mass.to_array();
    let mut center = [0.0f32; 3];
    for axis in 0..3 {
        center[axis] =
            (link_com[axis] * link.mass + payload_com[axis] * payload.mass) * (1.0 / total_mass);
    }
    let mut tensor = payload_in_link;
    let link_tensor = symmetric_to_matrix(link.inertia);
    for row in 0..3 {
        for column in 0..3 {
            tensor[row][column] += link_tensor[row][column];
        }
    }
    add_parallel_term(&mut tensor, link.mass, subtract(center, link_com));
    add_parallel_term(&mut tensor, payload.mass, subtract(center, payload_com));
    (
        total_mass,
        center,
        [
            tensor[0][0],
            tensor[1][1],
            tensor[2][2],
            tensor[0][1],
            tensor[0][2],
            tensor[1][2],
        ],
    )
}

fn symmetric_to_matrix(inertia: [f32; 6]) -> [[f32; 3]; 3] {
    [
        [inertia[0], inertia[3], inertia[4]],
        [inertia[3], inertia[1], inertia[5]],
        [inertia[4], inertia[5], inertia[2]],
    ]
}

fn subtract(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    [
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    ]
}

fn add_parallel_term(tensor: &mut [[f32; 3]; 3], mass: f32, offset: [f32; 3]) {
    let squared = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
    for row in 0..3 {
        for column in 0..3 {
            let identity = if row == column { squared } else { 0.0 };
            tensor[row][column] += mass * (identity - offset[row] * offset[column]);
        }
    }
}
