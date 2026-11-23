// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rigid and articulated object geometry for pose estimation.
//!
//! Rust counterpart of `curobo/_src/perception/pose_estimation/geometry.py`
//! (`RigidObjectGeometry`, `ArticulatedRobotGeometry`) and the articulated link
//! model of `mesh_robot.py` (`RobotMesh`: per-link meshes whose world poses come
//! from the joint configuration).
//!
//! Geometry is built once and updated in place: [`ArticulatedObject::set_joint_angles`]
//! rewrites the cached link poses without allocating, and surface sampling is
//! deterministic for a given seed so golden fixtures stay stable. Every pose is a
//! [`Pose`], so the same object frame is consumed by the shared pose refinement
//! in `curobo-calibration`.

use curobo_calibration::{Pose, TriangleMesh};

use crate::error::{PerceptionError, Result};

/// A rigid object: one validated triangle mesh and its pose in the scene frame.
#[derive(Debug, Clone)]
pub struct RigidObject {
    name: String,
    mesh: TriangleMesh,
    pose: Pose,
}

impl RigidObject {
    /// Builds a rigid object from a validated mesh and its scene pose.
    #[must_use]
    pub fn new(name: impl Into<String>, mesh: TriangleMesh, pose: Pose) -> Self {
        Self {
            name: name.into(),
            mesh,
            pose,
        }
    }

    /// Object name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Scene-frame pose of the object mesh.
    #[must_use]
    pub fn pose(&self) -> Pose {
        self.pose
    }

    /// Replaces the scene pose; no allocation.
    pub fn set_pose(&mut self, pose: Pose) {
        self.pose = pose;
    }

    /// Mesh in the object frame.
    #[must_use]
    pub fn mesh(&self) -> &TriangleMesh {
        &self.mesh
    }

    /// Deterministic area-weighted surface samples in the scene frame.
    ///
    /// Samples use a uniform barycentric distribution per triangle, so the
    /// expected point density is proportional to triangle area. An empty mesh,
    /// a triangle-less mesh, or a zero-area mesh returns no points.
    #[must_use]
    pub fn sample_surface_points(&self, count: usize, seed: u64) -> Vec<[f32; 3]> {
        let mut points = sample_mesh_points(&self.mesh, count, seed);
        for point in &mut points {
            *point = self.pose.transform_point(*point);
        }
        points
    }
}

/// One link of an articulated object: a validated mesh in the link frame.
#[derive(Debug, Clone)]
pub struct ArticulatedLink {
    name: String,
    mesh: TriangleMesh,
}

impl ArticulatedLink {
    /// Builds a link from a validated mesh; the mesh stays in the link frame.
    #[must_use]
    pub fn new(name: impl Into<String>, mesh: TriangleMesh) -> Self {
        Self {
            name: name.into(),
            mesh,
        }
    }

    /// Link name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Mesh in the link frame.
    #[must_use]
    pub fn mesh(&self) -> &TriangleMesh {
        &self.mesh
    }
}

/// A revolute joint of a serial articulated chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectJoint {
    name: String,
    axis: [f32; 3],
    origin: Pose,
    limits: [f32; 2],
}

impl ObjectJoint {
    /// Builds a joint, normalizing `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidConfig`] for a non-finite or
    /// zero-length axis, non-finite limits, or reversed limits.
    pub fn new(
        name: impl Into<String>,
        axis: [f32; 3],
        origin: Pose,
        limits: [f32; 2],
    ) -> Result<Self> {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if !norm.is_finite() || norm <= 1.0e-8 {
            return Err(PerceptionError::InvalidConfig);
        }
        if limits.iter().any(|value| !value.is_finite()) || limits[0] > limits[1] {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(Self {
            name: name.into(),
            axis: [axis[0] / norm, axis[1] / norm, axis[2] / norm],
            origin,
            limits,
        })
    }

    /// Joint name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Unit rotation axis in the parent link frame.
    #[must_use]
    pub fn axis(&self) -> [f32; 3] {
        self.axis
    }

    /// Joint frame in the parent link frame.
    #[must_use]
    pub fn origin(&self) -> Pose {
        self.origin
    }

    /// Inclusive angle limits in radians.
    #[must_use]
    pub fn limits(&self) -> [f32; 2] {
        self.limits
    }
}

/// A serial articulated object: link `0` is the base and joint `i` drives
/// link `i + 1`, so `links.len() == joints.len() + 1`.
#[derive(Debug, Clone)]
pub struct ArticulatedObject {
    name: String,
    base_pose: Pose,
    links: Vec<ArticulatedLink>,
    joints: Vec<ObjectJoint>,
    link_poses: Vec<Pose>,
    joint_angles: Vec<f32>,
}

impl ArticulatedObject {
    /// Builds an articulated object with every joint at zero.
    ///
    /// Zero is the constructor configuration even when a joint's limits exclude
    /// it; call [`Self::set_joint_angles`] with an in-limit vector afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidShape`] unless
    /// `links.len() == joints.len() + 1` with at least one link.
    pub fn new(
        name: impl Into<String>,
        base_pose: Pose,
        links: Vec<ArticulatedLink>,
        joints: Vec<ObjectJoint>,
    ) -> Result<Self> {
        if links.is_empty() || links.len() != joints.len() + 1 {
            return Err(PerceptionError::InvalidShape);
        }
        let link_poses = vec![base_pose; links.len()];
        let joint_angles = vec![0.0; joints.len()];
        let mut object = Self {
            name: name.into(),
            base_pose,
            links,
            joints,
            link_poses,
            joint_angles,
        };
        object.recompute_link_poses();
        Ok(object)
    }

    /// Object name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of degrees of freedom (revolute joints).
    #[must_use]
    pub fn dof(&self) -> usize {
        self.joints.len()
    }

    /// Link names in chain order.
    pub fn link_names(&self) -> impl Iterator<Item = &str> {
        self.links.iter().map(ArticulatedLink::name)
    }

    /// Joint names in chain order.
    pub fn joint_names(&self) -> impl Iterator<Item = &str> {
        self.joints.iter().map(ObjectJoint::name)
    }

    /// Current joint values in radians.
    #[must_use]
    pub fn joint_angles(&self) -> &[f32] {
        &self.joint_angles
    }

    /// Cached scene-frame pose of every link.
    #[must_use]
    pub fn link_poses(&self) -> &[Pose] {
        &self.link_poses
    }

    /// Cached scene-frame pose of one link.
    #[must_use]
    pub fn link_pose(&self, index: usize) -> Option<Pose> {
        self.link_poses.get(index).copied()
    }

    /// Sets every joint value and rewrites the cached link poses in place.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidShape`] for the wrong number of values
    /// and [`PerceptionError::InvalidConfig`] for a non-finite value outside its
    /// joint limits.
    pub fn set_joint_angles(&mut self, angles: &[f32]) -> Result<()> {
        if angles.len() != self.joints.len() {
            return Err(PerceptionError::InvalidShape);
        }
        for (angle, joint) in angles.iter().zip(&self.joints) {
            if !angle.is_finite() || *angle < joint.limits[0] || *angle > joint.limits[1] {
                return Err(PerceptionError::InvalidConfig);
            }
        }
        self.joint_angles.copy_from_slice(angles);
        self.recompute_link_poses();
        Ok(())
    }

    /// Deterministic area-weighted surface samples of every link in the scene
    /// frame, split evenly across links (earlier links take the remainder).
    #[must_use]
    pub fn sample_surface_points(&self, count: usize, seed: u64) -> Vec<[f32; 3]> {
        let link_count = self.links.len();
        let mut points = Vec::with_capacity(count);
        for (index, link) in self.links.iter().enumerate() {
            let share = count / link_count + usize::from(index < count % link_count);
            let link_seed = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let pose = self.link_poses[index];
            points.extend(
                sample_mesh_points(link.mesh(), share, link_seed)
                    .into_iter()
                    .map(|point| pose.transform_point(point)),
            );
        }
        points
    }

    fn recompute_link_poses(&mut self) {
        self.link_poses[0] = self.base_pose;
        for index in 0..self.joints.len() {
            let joint = &self.joints[index];
            let rotation = axis_angle_pose(joint.axis, self.joint_angles[index]);
            let offset = compose_pose(&joint.origin, &rotation);
            self.link_poses[index + 1] = compose_pose(&self.link_poses[index], &offset);
        }
    }
}

/// Deterministic xorshift-style generator for reproducible surface samples.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let value = ((self.0 >> 40) as f32) / ((1_u32 << 24) as f32);
        value
    }
}

fn sample_mesh_points(mesh: &TriangleMesh, count: usize, seed: u64) -> Vec<[f32; 3]> {
    let triangles = mesh.triangles();
    if count == 0 || triangles.is_empty() {
        return Vec::new();
    }
    let vertices = mesh.vertices();
    let mut cumulative = Vec::with_capacity(triangles.len());
    let mut total = 0.0_f32;
    for triangle in triangles {
        let a = vertices[triangle[0]];
        let b = vertices[triangle[1]];
        let c = vertices[triangle[2]];
        total += 0.5 * norm(cross(sub(b, a), sub(c, a)));
        cumulative.push(total);
    }
    if !total.is_finite() || total <= 0.0 {
        return Vec::new();
    }
    let mut rng = Lcg::new(seed);
    let last = triangles.len() - 1;
    let mut points = Vec::with_capacity(count);
    for _ in 0..count {
        let target = rng.next_unit() * total;
        let index = cumulative.partition_point(|area| *area < target).min(last);
        let root = rng.next_unit().sqrt();
        let third = rng.next_unit();
        let (u, v) = (1.0 - root, root * third);
        let triangle = triangles[index];
        let a = vertices[triangle[0]];
        let b = vertices[triangle[1]];
        let c = vertices[triangle[2]];
        points.push([
            a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]),
            a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]),
            a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]),
        ]);
    }
    points
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn axis_angle_pose(axis: [f32; 3], angle: f32) -> Pose {
    let half = 0.5 * angle;
    let sin = half.sin();
    Pose {
        translation: [0.0; 3],
        quaternion: [half.cos(), axis[0] * sin, axis[1] * sin, axis[2] * sin],
    }
}

fn compose_pose(parent: &Pose, child: &Pose) -> Pose {
    let rotated = rotate_vector(parent.quaternion, child.translation);
    let translation = [
        parent.translation[0] + rotated[0],
        parent.translation[1] + rotated[1],
        parent.translation[2] + rotated[2],
    ];
    let mut quaternion = multiply_quaternions(parent.quaternion, child.quaternion);
    let length = quaternion
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if length > 1.0e-8 {
        quaternion = quaternion.map(|value| value / length);
    }
    Pose {
        translation,
        quaternion,
    }
}

fn multiply_quaternions(first: [f32; 4], second: [f32; 4]) -> [f32; 4] {
    let [aw, ax, ay, az] = first;
    let [bw, bx, by, bz] = second;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + bw * ax + ay * bz - az * by,
        aw * by + bw * ay + az * bx - ax * bz,
        aw * bz + bw * az + ax * by - ay * bx,
    ]
}

fn rotate_vector(quaternion: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    let [w, x, y, z] = quaternion;
    let axis = [x, y, z];
    let uv = cross(axis, vector);
    let uuv = cross(axis, uv);
    [
        vector[0] + 2.0 * (w * uv[0] + uuv[0]),
        vector[1] + 2.0 * (w * uv[1] + uuv[1]),
        vector[2] + 2.0 * (w * uv[2] + uuv[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(half: [f32; 3]) -> TriangleMesh {
        let [x, y, z] = half;
        let vertices = vec![
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriangleMesh::new(vertices, triangles).unwrap()
    }

    #[test]
    fn geometry_sampling_stays_on_the_mesh_and_is_repeatable() {
        let object = RigidObject::new("box", box_mesh([0.1, 0.06, 0.04]), Pose::IDENTITY);
        let first = object.sample_surface_points(64, 7);
        let second = object.sample_surface_points(64, 7);
        assert_eq!(first.len(), 64);
        assert_eq!(first, second);
        for point in &first {
            let (distance, _) = object.mesh().distance_and_gradient(*point).unwrap();
            assert!(distance < 1.0e-5, "sample is {distance} m off the surface");
        }
        let moved = RigidObject::new("box", box_mesh([0.1, 0.06, 0.04]), Pose::IDENTITY);
        assert_eq!(moved.sample_surface_points(0, 7).len(), 0);
    }

    #[test]
    fn articulated_chain_composes_joint_rotations() {
        let angle = std::f32::consts::FRAC_PI_2;
        let joint = ObjectJoint::new(
            "j0",
            [0.0, 0.0, 1.0],
            Pose {
                translation: [0.1, 0.0, 0.0],
                quaternion: [1.0, 0.0, 0.0, 0.0],
            },
            [-angle, angle],
        )
        .unwrap();
        let mut object = ArticulatedObject::new(
            "arm",
            Pose::IDENTITY,
            vec![
                ArticulatedLink::new("base", box_mesh([0.1, 0.1, 0.1])),
                ArticulatedLink::new("arm", box_mesh([0.1, 0.02, 0.02])),
            ],
            vec![joint],
        )
        .unwrap();
        assert_eq!(object.dof(), 1);
        assert!(object.link_names().eq(["base", "arm"]));
        let zero_angle = object.link_pose(1).unwrap();
        assert!((zero_angle.translation[0] - 0.1).abs() < 1.0e-6);
        object.set_joint_angles(&[angle]).unwrap();
        let link = object.link_pose(1).unwrap();
        assert!((link.translation[0] - 0.1).abs() < 1.0e-6);
        assert!(link.translation[1].abs() < 1.0e-6);
        let rotated = link.transform_point([1.0, 0.0, 0.0]);
        assert!((rotated[0] - 0.1).abs() < 1.0e-5);
        assert!((rotated[1] - 1.0).abs() < 1.0e-5);
        let points = object.sample_surface_points(32, 3);
        assert_eq!(points.len(), 32);
        assert!(object.set_joint_angles(&[2.0 * angle]).is_err());
        assert!(object.set_joint_angles(&[]).is_err());
    }
}
