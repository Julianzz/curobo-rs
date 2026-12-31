// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The attached-object sphere fit is expressed in the obstacle frame (#763).
//!
//! Python `AttachmentManager.fit_spheres` documents its spheres as being in the
//! obstacle frame and `update()` places them with `world_objects_pose_offset`,
//! the obstacle world pose; `_obstacles_to_trimesh` used to bake that pose into
//! the mesh, so a world-frame fit was installed as link-local offsets and the
//! object landed near the robot base instead of inside the gripper. These tests
//! pin the corrected contract:
//!
//! * at the grasp configuration the fitted spheres lie inside the attached
//!   cuboid once mapped by the link pose (`_assert_attached_spheres_inside`);
//! * the default fit follows the obstacle's *current* scene pose, including a
//!   pose changed by `Scene::update_pose`;
//! * an explicit `world_objects_pose_offset` chooses the fit frame instead, and
//!   the group still describes the same rigid geometry;
//! * a mesh obstacle keeps its own vertices and the world copy is restored on
//!   detach;
//! * a later obstacle in a group is expressed in the first obstacle's frame,
//!   for cuboid groups and for mixed cuboid and mesh groups.
//!
//! Python `#764` reshaped the transformed centers to `[n, 3]` so a single fitted
//! sphere keeps its batch dimension; spheres are a `Vec` here, so there is no
//! shape regression to reproduce.

use std::path::{Path, PathBuf};

use curobo_collision::{
    AttachmentError, AttachmentManager, Cuboid, INACTIVE_SPHERE_RADIUS, MeshObstacle, Scene,
    SceneCapacity, SceneError, SphereFitConfig, TriangleMesh,
};
use curobo_model::KinematicsModel;
use curobo_types::{Quat, Se3, Vec3};

/// Tolerance of a sphere center after one or two rigid translations, in meters.
const ATOL: f32 = 1e-5;

/// Slack when deciding whether a sphere center lies inside a box, in meters.
const CONTAINMENT_SLACK: f32 = 1e-3;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn franka_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(
        root().join("curobo/content/configs/robot/franka.yml"),
        root().join("curobo/content/assets"),
    )
    .expect("the Franka model builds")
}

fn finger_mesh() -> TriangleMesh {
    TriangleMesh::from_obj_file(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/franka_finger.obj"),
    )
    .expect("the Franka finger fixture loads")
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

fn point(values: [f32; 3]) -> Vec3 {
    Vec3::from_array(values).expect("a test point is finite")
}

fn fit_config(num_spheres: usize) -> SphereFitConfig {
    SphereFitConfig {
        num_spheres,
        minimum_radius: 0.0,
    }
}

/// Live (non-padding) spheres installed in the attachment link, in the link frame.
fn installed(manager: &AttachmentManager) -> Vec<[f32; 3]> {
    manager
        .link_spheres("attached_object")
        .expect("the attachment link has spheres")
        .iter()
        .filter(|sphere| sphere.radius > 0.0)
        .map(|sphere| sphere.center)
        .collect()
}

/// Whether `values` lies inside a box of full extents `dims` centered at the
/// origin of its own frame.
fn inside_local(values: [f32; 3], dims: [f32; 3]) -> bool {
    (0..3).all(|axis| values[axis].abs() <= 0.5 * dims[axis] + CONTAINMENT_SLACK)
}

fn assert_point_close(actual: Vec3, expected: Vec3, what: &str) {
    let error = (actual - expected).norm();
    assert!(
        error <= ATOL,
        "{what}: actual {actual:?}, expected {expected:?}, error {error} above {ATOL}"
    );
}

#[test]
fn attachment_frame_grasp_pose_spheres_lie_inside_the_cuboid() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    let dims = [0.3f32, 0.3f32, 0.3f32];
    let cuboid_pose = translation([0.4, -0.05, 0.25]);
    let handle = scene
        .add_cuboid(Cuboid::new("box", cuboid_pose, dims).expect("the box is valid"))
        .expect("the box fits the scene");

    // The grasp link pose: the attached spheres are the world placement pushed
    // into the link by the world-to-link transform.
    let grasp = translation([0.35, 0.0, 0.6]);
    let object_in_link = grasp.inverse();

    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            object_in_link,
        )
        .expect("the box attaches to the link");
    assert!(
        !fitted.spheres.is_empty(),
        "the voxel fit finds interior centers"
    );
    assert!(fitted.spheres.len() <= 4, "the fit respects four slots");

    // The result is in the obstacle frame: every center is inside the box's
    // local extents, not at its world position.
    for sphere in &fitted.spheres {
        assert!(
            inside_local(sphere.center, dims),
            "fitted center {:?} is inside the cuboid's local bounds {:?}",
            sphere.center,
            dims
        );
    }

    // After FK at the grasp configuration the installed spheres are the fitted
    // centers placed by the obstacle pose and then by the link transform, so they
    // lie inside the attached cuboid in the world.
    let live = installed(&manager);
    assert_eq!(
        live.len(),
        fitted.spheres.len(),
        "every fitted sphere is live in the link"
    );
    for (index, (center, sphere)) in live.iter().zip(&fitted.spheres).enumerate() {
        let expected =
            object_in_link.transform_point(cuboid_pose.transform_point(point(sphere.center)));
        assert_point_close(
            point(*center),
            expected,
            &format!("installed sphere {index} after the grasp transform"),
        );

        let world = grasp.transform_point(point(*center));
        let local = cuboid_pose.inverse().transform_point(world).to_array();
        assert!(
            inside_local(local, dims),
            "installed sphere {index} is inside the attached cuboid at the grasp pose, \
             found {local:?}"
        );
    }
}

#[test]
fn attachment_frame_default_offset_follows_the_current_obstacle_pose() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    let dims = [0.3f32, 0.3f32, 0.3f32];
    let added_at = identity();
    let moved_to = translation([0.9, 0.4, -0.2]);
    let handle = scene
        .add_cuboid(Cuboid::new("box", added_at, dims).expect("the box is valid"))
        .expect("the box fits the scene");
    scene
        .update_pose(handle, moved_to)
        .expect("the box is live");

    // The identity object-to-link transform leaves the world placement of the
    // fitted spheres readable in the link frame.
    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            identity(),
        )
        .expect("the moved box attaches to the link");
    let live = installed(&manager);
    assert_eq!(live.len(), fitted.spheres.len());

    for (index, (center, sphere)) in live.iter().zip(&fitted.spheres).enumerate() {
        let expected = moved_to.transform_point(point(sphere.center));
        assert_point_close(
            point(*center),
            expected,
            &format!("sphere {index} follows the moved pose"),
        );
        let local = moved_to
            .inverse()
            .transform_point(point(*center))
            .to_array();
        assert!(
            inside_local(local, dims),
            "sphere {index} is inside the moved cuboid, found {local:?}"
        );
        assert!(
            !inside_local(*center, dims),
            "sphere {index} at {center:?} is nowhere near the original pose, so the fit \
             used the current pose rather than the pose the box was added with"
        );
    }
}

#[test]
fn attachment_frame_explicit_offset_sets_the_fit_frame() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    let dims = [0.3f32, 0.3f32, 0.3f32];
    let obstacle_pose = translation([0.9, 0.4, -0.2]);
    let offset = translation([0.15, 0.05, -0.1]);
    let handle = scene
        .add_cuboid(Cuboid::new("box", obstacle_pose, dims).expect("the box is valid"))
        .expect("the box fits the scene");

    let default_fit = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            identity(),
        )
        .expect("the box attaches at its own pose");
    let default_world: Vec<Vec3> = default_fit
        .spheres
        .iter()
        .map(|sphere| obstacle_pose.transform_point(point(sphere.center)))
        .collect();
    let default_radii: Vec<f32> = default_fit
        .spheres
        .iter()
        .map(|sphere| sphere.radius)
        .collect();

    let offset_fit = manager
        .attach_from_scene_with_offset(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            identity(),
            Some(offset),
        )
        .expect("the explicit offset attaches the box");
    assert_eq!(
        offset_fit.spheres.len(),
        default_fit.spheres.len(),
        "the same group fits the same number of spheres in either frame"
    );

    // The fit frame is the offset, not the obstacle: centers sit where the box
    // lies relative to the offset, which is a full 0.7 m away from its local
    // extents.
    for sphere in &offset_fit.spheres {
        assert!(
            !inside_local(sphere.center, dims),
            "the offset frame origin is not the obstacle origin, found {:?}",
            sphere.center
        );
    }

    // The group still covers the same rigid geometry: the offset maps the
    // fitted centers onto exactly the world points the default fit produced.
    let live = installed(&manager);
    assert_eq!(live.len(), offset_fit.spheres.len());
    for (index, ((center, sphere), expected)) in live
        .iter()
        .zip(&offset_fit.spheres)
        .zip(&default_world)
        .enumerate()
    {
        assert_point_close(
            point(*center),
            offset.transform_point(point(sphere.center)),
            &format!("offset sphere {index} is placed by the offset"),
        );
        assert_point_close(
            point(*center),
            *expected,
            &format!("offset sphere {index} matches the default fit's world point"),
        );
        assert!(
            (sphere.radius - default_radii[index]).abs() <= ATOL,
            "sphere {index} keeps its radius in either frame: {} against {}",
            sphere.radius,
            default_radii[index]
        );
    }

    // The pre-#763 world-frame behavior is reachable only through this path,
    // with the identity as the explicit offset: the fit frame is then the world,
    // so the fitted centers are the world geometry directly.
    let world_fit = manager
        .attach_from_scene_with_offset(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            identity(),
            Some(Se3::IDENTITY),
        )
        .expect("the identity offset fits in the world frame");
    assert_eq!(world_fit.spheres.len(), default_world.len());
    for (index, (sphere, expected)) in world_fit.spheres.iter().zip(&default_world).enumerate() {
        assert_point_close(
            point(sphere.center),
            *expected,
            &format!("identity-offset center {index} is the world geometry"),
        );
    }
}

#[test]
fn attachment_frame_mesh_obstacle_keeps_its_vertices_and_detach_restores() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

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

    let mesh = finger_mesh();
    let [lower, upper] = mesh.bounds();
    let obstacle_pose = translation([0.2, -0.1, 0.4]);
    let handle = scene
        .add_mesh(MeshObstacle::new("finger", obstacle_pose, mesh))
        .expect("the finger fits the scene");

    // A caller's object-to-link transform: the link sits at the obstacle pose.
    let object_in_link = obstacle_pose.inverse();
    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[handle],
            fit_config(4),
            object_in_link,
        )
        .expect("the finger obstacle attaches");
    assert!(!fitted.spheres.is_empty(), "the finger fit found centers");
    assert!(fitted.spheres.len() <= 4, "the fit respects four slots");

    // A mesh contributes its own vertices, so the fit stays inside its local
    // bounds instead of being translated into the world.
    for sphere in &fitted.spheres {
        for axis in 0..3 {
            assert!(
                sphere.center[axis] >= lower[axis] - CONTAINMENT_SLACK
                    && sphere.center[axis] <= upper[axis] + CONTAINMENT_SLACK,
                "fitted center {:?} is inside the mesh frame bounds {lower:?}..{upper:?}",
                sphere.center
            );
        }
    }

    // The pose is applied exactly once: placed by the obstacle pose and then by
    // the inverse link transform, the spheres equal the fit.
    let live = installed(&manager);
    assert_eq!(live.len(), fitted.spheres.len());
    for (index, (center, sphere)) in live.iter().zip(&fitted.spheres).enumerate() {
        assert_point_close(
            point(*center),
            point(sphere.center),
            &format!("installed mesh sphere {index} is the fitted center"),
        );
    }

    let outcome = manager.detach(&mut scene, None).expect("detach succeeds");
    assert_eq!(outcome.link.as_deref(), Some("attached_object"));
    assert_eq!(outcome.restored_objects, vec![handle]);
    assert!(
        scene.is_obstacle_enabled(handle).unwrap(),
        "detach re-enables the world mesh"
    );
    assert_eq!(
        manager
            .link_spheres("attached_object")
            .expect("the attachment link has spheres"),
        nominal.as_slice(),
        "detach restores the nominal spheres"
    );
}

#[test]
fn attachment_frame_later_cuboid_is_expressed_in_the_first_frame() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    // Two equal boxes 0.3 m apart. The combined grid keeps two spheres per box
    // (four slots) once the second box is expressed in the first box's frame.
    let dims = [0.2f32, 0.2f32, 0.2f32];
    let first_pose = translation([-0.15, 0.0, 0.0]);
    let second_pose = translation([0.15, 0.0, 0.0]);
    let first = scene
        .add_cuboid(Cuboid::new("first", first_pose, dims).expect("the first box is valid"))
        .expect("the first box fits the scene");
    let second = scene
        .add_cuboid(Cuboid::new("second", second_pose, dims).expect("the second box is valid"))
        .expect("the second box fits the scene");

    // The link sits at the first obstacle, so `first_pose.inverse()` keeps the
    // fitted centers readable in the first obstacle's frame.
    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[first, second],
            fit_config(4),
            first_pose.inverse(),
        )
        .expect("the group attaches");
    assert!(
        fitted.spheres.len() >= 2,
        "both boxes contribute spheres to the slots, found {}",
        fitted.spheres.len()
    );

    // Where the second box sits in the first box's frame: `first.inverse() *
    // second`, i.e. 0.3 m along x, not 0.15 m where it sits in the world.
    let second_in_first = first_pose.inverse().compose(second_pose);
    let second_center = second_in_first.translation().to_array();
    let mut first_spheres = 0usize;
    let mut second_spheres = 0usize;
    for sphere in &fitted.spheres {
        if inside_local(sphere.center, dims) {
            first_spheres += 1;
        } else {
            assert_center_in_box(sphere.center, second_center, dims, "the second box");
            second_spheres += 1;
        }
    }
    assert!(
        fitted.spheres.len() >= 2,
        "the group fills the four slots, found {}",
        fitted.spheres.len()
    );
    assert!(first_spheres >= 1, "the first box keeps a sphere");
    assert!(
        second_spheres >= 1,
        "the second box is covered after its frame mapping, found spheres only in the first box"
    );
    assert!(
        second_center[0] > 0.2,
        "the second box is 0.3 m from the first, not 0.15 m: {second_center:?}"
    );
}

/// Whether `values` lies inside a box of full extents `dims` centered at
/// `box_center`.
fn inside_box(values: [f32; 3], box_center: [f32; 3], dims: [f32; 3]) -> bool {
    (0..3)
        .all(|axis| (values[axis] - box_center[axis]).abs() <= 0.5 * dims[axis] + CONTAINMENT_SLACK)
}

/// Whether `values` lies inside an axis-aligned box with explicit bounds.
fn inside_aabb(values: [f32; 3], center: [f32; 3], lower: [f32; 3], upper: [f32; 3]) -> bool {
    (0..3).all(|axis| {
        let offset = values[axis] - center[axis];
        offset >= lower[axis] - CONTAINMENT_SLACK && offset <= upper[axis] + CONTAINMENT_SLACK
    })
}

fn assert_center_in_box(center: [f32; 3], box_center: [f32; 3], dims: [f32; 3], what: &str) {
    for axis in 0..3 {
        let offset = (center[axis] - box_center[axis]).abs();
        assert!(
            offset <= 0.5 * dims[axis] + CONTAINMENT_SLACK,
            "center {center:?} is inside {what} at {box_center:?} with extents {dims:?}, \
             found axis {axis} offset {offset}"
        );
    }
}

#[test]
fn attachment_frame_mixed_cuboid_and_mesh_group_uses_the_reference_frame() {
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    // The cuboid first, the mesh second: 0.5 m apart in the cuboid frame but
    // 0.9 m apart in the world, so a world-frame mesh would land at the wrong x.
    let box_dims = [0.1f32, 0.1f32, 0.1f32];
    let first_pose = translation([0.4, 0.0, 0.0]);
    let mesh_pose = translation([0.9, 0.0, 0.0]);
    let mesh = finger_mesh();
    let [mesh_lower, mesh_upper] = mesh.bounds();
    let first = scene
        .add_cuboid(Cuboid::new("box", first_pose, box_dims).expect("the box is valid"))
        .expect("the box fits the scene");
    let second = scene
        .add_mesh(MeshObstacle::new("finger", mesh_pose, mesh))
        .expect("the finger fits the scene");

    let fitted = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[first, second],
            fit_config(4),
            first_pose.inverse(),
        )
        .expect("the mixed group attaches");
    assert!(!fitted.spheres.is_empty(), "the mixed group fits");

    let mesh_in_first = first_pose.inverse().compose(mesh_pose);
    let mesh_center = mesh_in_first.translation().to_array();
    assert!(
        mesh_center[0] > 0.45,
        "the mesh sits 0.5 m from the cuboid, not 0.9 m: {mesh_center:?}"
    );
    for sphere in &fitted.spheres {
        assert!(
            inside_box(sphere.center, [0.0, 0.0, 0.0], box_dims)
                || inside_aabb(sphere.center, mesh_center, mesh_lower, mesh_upper),
            "fitted center {:?} is in the cuboid or in the mesh expressed in the cuboid's \
             frame {mesh_center:?}",
            sphere.center
        );
    }

    // The same group fitted in the mesh's frame: the reference pose then applies
    // to the cuboid too, so it lands at -0.5 m rather than at its world 0.4 m.
    let mesh_fit = manager
        .attach_from_scene_with_offset(
            &mut scene,
            "attached_object",
            &[first, second],
            fit_config(4),
            first_pose.inverse(),
            Some(mesh_pose),
        )
        .expect("the mixed group attaches in the mesh frame");
    assert!(
        !mesh_fit.spheres.is_empty(),
        "the mesh-frame fit is non-empty"
    );
    let box_in_mesh = mesh_pose
        .inverse()
        .compose(first_pose)
        .translation()
        .to_array();
    assert!(
        box_in_mesh[0] < -0.45,
        "the cuboid sits 0.5 m from the mesh, not 0.4 m: {box_in_mesh:?}"
    );
    for sphere in &mesh_fit.spheres {
        assert!(
            inside_box(sphere.center, box_in_mesh, box_dims)
                || inside_aabb(sphere.center, [0.0, 0.0, 0.0], mesh_lower, mesh_upper),
            "fitted center {:?} is in the cuboid or the mesh expressed in the mesh's frame",
            sphere.center
        );
    }
}

#[test]
fn attachment_frame_stale_handle_leaves_manager_and_scene_unchanged() {
    // A request that names a stale obstacle must be rejected before any
    // mutation: the previous attachment stays installed, its world object stays
    // disabled, and the stale request's own obstacles stay enabled.
    let model = franka_model();
    let mut manager = AttachmentManager::from_model(&model);
    let mut scene = Scene::new(SceneCapacity::default());

    let dims = [0.2f32, 0.2f32, 0.2f32];
    let live_pose = translation([0.3, 0.0, 0.2]);
    let live = scene
        .add_cuboid(Cuboid::new("live", live_pose, dims).expect("the box is valid"))
        .expect("the box fits the scene");
    let doomed_pose = translation([0.6, 0.0, 0.2]);
    let doomed = scene
        .add_cuboid(Cuboid::new("doomed", doomed_pose, dims).expect("the box is valid"))
        .expect("the box fits the scene");

    let installed_fit = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[live],
            fit_config(4),
            identity(),
        )
        .expect("the live box attaches");
    assert!(
        !scene.is_obstacle_enabled(live).expect("live handle"),
        "the attached world copy is disabled"
    );

    // The doomed obstacle is removed, so its handle no longer resolves.
    scene.remove(doomed).expect("the doomed box is live");
    let previous_spheres = installed(&manager);

    let error = manager
        .attach_from_scene(
            &mut scene,
            "attached_object",
            &[live, doomed],
            fit_config(4),
            identity(),
        )
        .expect_err("a stale handle must fail the request");
    assert!(
        matches!(
            error,
            AttachmentError::Scene(SceneError::UnknownObstacle { .. })
                | AttachmentError::Scene(SceneError::UnsupportedObstacle { .. })
        ),
        "unexpected failure: {error:?}"
    );

    // Manager: the previous attachment is still installed and live.
    assert!(manager.is_attached("attached_object").expect("known link"));
    assert_eq!(
        installed(&manager),
        previous_spheres,
        "the failed request did not replace the installed spheres"
    );
    assert_eq!(
        installed(&manager).len(),
        installed_fit.spheres.len(),
        "the previous fit is still installed"
    );

    // Scene: the still-live obstacle is still disabled and the failed request
    // did not disable anything new or drop the previous restore record.
    assert!(
        !scene.is_obstacle_enabled(live).expect("live handle"),
        "the previous attachment still owns the live world copy"
    );
    let outcome = manager
        .detach(&mut scene, Some("attached_object"))
        .expect("detach restores the previous attachment");
    assert_eq!(
        outcome.restored_objects,
        vec![live],
        "exactly the previously disabled obstacle is restored"
    );
    assert!(
        scene.is_obstacle_enabled(live).expect("live handle"),
        "the world copy is enabled again"
    );
}
