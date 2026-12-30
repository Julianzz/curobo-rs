// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Triangle meshes with a deterministic BVH and CPU distance queries.
//!
//! A [`TriangleMesh`] owns `f32` vertices, triangle indices, and a bounding
//! volume hierarchy built once when the mesh is constructed. The query surface
//! mirrors the Warp mesh queries cuRobo runs on device
//! (`wp.mesh_query_point`, `wp.mesh_query_ray`):
//!
//! * [`TriangleMesh::closest_point`] returns the nearest surface point,
//! * [`TriangleMesh::signed_distance`] is negative inside the surface and
//!   positive outside it, with the sign taken from a ray-parity containment
//!   test,
//! * [`TriangleMesh::oriented_signed_distance`] keeps the same distance but
//!   takes the sign from the closest triangle's winding, the Warp
//!   `mesh_query_point` convention that stays defined on an open mesh,
//! * [`TriangleMesh::is_watertight`] and [`TriangleMesh::volume`] report whether
//!   the ray-parity sign is meaningful and the enclosed volume when it is,
//! * [`TriangleMesh::ray`] returns the nearest surface hit along a ray.
//!
//! Everything here runs on the CPU with `f32` math. There is no Warp, Python,
//! or GPU runtime dependency, and no double-precision value is computed or
//! stored.
//!
//! # Determinism
//!
//! The BVH build is reproducible: every split sorts the current triangle range
//! by `(centroid on the widest centroid axis, triangle index)` and splits it at
//! the median, so a given vertex list and triangle list always produce the same
//! node array and the same leaf order ([`TriangleMesh::bvh_triangle_order`]).
//! No hash map, thread pool, or order-dependent floating-point reduction takes
//! part.
//!
//! # Conventions
//!
//! * Vertices, query points, distances, and ray parameters are `f32` meters in
//!   the mesh frame.
//! * The signed-distance sign assumes a closed surface. The containment test
//!   counts the intersections of a fixed non-axis-aligned ray with the triangle
//!   set, so the odd-count region is "inside". An open mesh (for example the
//!   Franka collision meshes) has no well-defined interior; its sign is only
//!   meaningful outside the opened surface. This matches the cuRobo mesh SDF,
//!   whose sign comes from the Warp ray-parity containment test.
//! * A degenerate triangle, defined by Warp's sliver test
//!   `|cross(b - a, c - a)| < 1e-6 * (|b - a|^2 + |c - a|^2 + |c - b|^2)`, is
//!   queried as its longest edge, and a triangle whose vertices all coincide is
//!   a single point. Such a triangle never registers a ray hit. No query
//!   panics, and every distance query on a non-empty mesh returns a value.
//! * [`TriangleMesh::signed_distance_clamped`] mirrors the cuRobo `max_dist`
//!   contract: when the nearest surface point is farther than `max_distance`
//!   it returns `max_distance` (positive, as Warp's "not found" path does),
//!   even for a point deep inside the mesh.

use std::fs;
use std::path::Path;

use curobo_types::{Se3, Vec3};

use crate::error::MeshError;
use crate::primitive::{Primitive, SDF_EPS};

/// Maximum number of triangles stored in one BVH leaf, matching Warp's
/// `WARP_BVH_LEAF_SIZE`.
const LEAF_SIZE: usize = 4;

/// Maximum BVH depth. A node reached at this depth becomes a leaf even when it
/// holds more than [`LEAF_SIZE`] triangles, which bounds the query stack.
const MAX_DEPTH: usize = 64;

/// Depth-first query stack. A node at [`MAX_DEPTH`] is a leaf, so a traversal
/// holds at most one pending sibling per level.
const STACK_SIZE: usize = MAX_DEPTH + 2;

/// Warp's sliver threshold `|cross| / (|e0|^2 + |e1|^2 + |e2|^2)`.
const SLIVER_RATIO: f32 = 1.0e-6;

/// Query ray for the containment (inside/outside) test.
///
/// The components are deliberately not axis-aligned, so an axis-aligned facet
/// or grid of the mesh is not parallel to the ray.
const CONTAINMENT_DIRECTION: [f32; 3] = [0.438_241_66, 0.906_311_8, 0.024_577_85];

/// Distance below which the signed-distance gradient is reported as zero,
/// matching the `1e-8` guard in `wp_mesh_query.py`.
const GRADIENT_EPS: f32 = 1.0e-8;

/// Nearest point on a mesh surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestPoint {
    /// Closest surface point in the mesh frame.
    pub point: Vec3,
    /// Distance from the query point to [`ClosestPoint::point`], in meters.
    pub distance: f32,
    /// Index of the triangle that contains [`ClosestPoint::point`].
    pub triangle: usize,
}

/// Nearest surface hit of a ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Ray parameter `t` in meters: `point = origin + t * direction`.
    pub distance: f32,
    /// Hit position in the mesh frame.
    pub point: Vec3,
    /// Index of the hit triangle.
    pub triangle: usize,
    /// Barycentric weights `[w, u, v]` of the hit inside the triangle.
    pub barycentric: [f32; 3],
}

/// Axis-aligned bounding box over `f32` meters.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    /// Empty box that absorbs the first point it is extended with.
    const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    fn from_point(point: Vec3) -> Self {
        let position = point.to_array();
        Self {
            min: position,
            max: position,
        }
    }

    fn extend(&mut self, point: Vec3) {
        let position = point.to_array();
        for ((minimum, maximum), value) in
            self.min.iter_mut().zip(self.max.iter_mut()).zip(position)
        {
            *minimum = (*minimum).min(value);
            *maximum = (*maximum).max(value);
        }
    }

    fn union(&mut self, other: Self) {
        let other = other.min.iter().zip(other.max.iter());
        for ((minimum, maximum), (other_minimum, other_maximum)) in
            self.min.iter_mut().zip(self.max.iter_mut()).zip(other)
        {
            *minimum = (*minimum).min(*other_minimum);
            *maximum = (*maximum).max(*other_maximum);
        }
    }

    fn distance_squared(&self, point: Vec3) -> f32 {
        let position = point.to_array();
        let mut total = 0.0;
        for ((minimum, maximum), value) in self.min.iter().zip(self.max.iter()).zip(position) {
            let below = minimum - value;
            let above = value - maximum;
            let gap = below.max(above).max(0.0);
            total += gap * gap;
        }
        total
    }

    fn contains(&self, point: Vec3) -> bool {
        let position = point.to_array();
        (0..3).all(|axis| position[axis] >= self.min[axis] && position[axis] <= self.max[axis])
    }

    fn extent(&self, axis: usize) -> f32 {
        self.max[axis] - self.min[axis]
    }

    /// Whether `origin + t * direction` can touch this box for `t` in
    /// `[0, t_max]`.
    fn hit_by_ray(&self, origin: Vec3, direction: Vec3, t_max: f32) -> bool {
        let start = origin.to_array();
        let step = direction.to_array();
        let mut t_start = 0.0f32;
        let mut t_end = t_max;
        for axis in 0..3 {
            let inverse = 1.0 / step[axis];
            let first = (self.min[axis] - start[axis]) * inverse;
            let second = (self.max[axis] - start[axis]) * inverse;
            let (near, far) = if first <= second {
                (first, second)
            } else {
                (second, first)
            };
            t_start = t_start.max(near);
            t_end = t_end.min(far);
            if t_start > t_end {
                return false;
            }
        }
        true
    }
}

/// One BVH node: a leaf when [`BvhNode::count`] is non-zero, else an interior
/// node with two children.
#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    /// First position in [`Bvh::order`] for a leaf.
    start: u32,
    /// Triangles in the leaf; zero marks an interior node.
    count: u32,
    left: u32,
    right: u32,
}

/// Bounding volume hierarchy over triangle indices.
#[derive(Clone, Debug)]
struct Bvh {
    /// Depth-first node array; node 0 is the root.
    nodes: Vec<BvhNode>,
    /// Triangle indices in leaf order.
    order: Vec<u32>,
}

impl Bvh {
    fn build(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Self {
        let count = triangles.len();
        let mut centroids = Vec::with_capacity(count);
        let mut bounds = Vec::with_capacity(count);
        for indices in triangles {
            let corners = corners(vertices, indices);
            centroids.push((corners[0] + corners[1] + corners[2]) * (1.0 / 3.0));
            let mut triangle_bounds = Aabb::from_point(corners[0]);
            triangle_bounds.extend(corners[1]);
            triangle_bounds.extend(corners[2]);
            bounds.push(triangle_bounds);
        }
        let mut bvh = Self {
            nodes: Vec::new(),
            order: (0..count as u32).collect(),
        };
        bvh.build_node(0, count, 0, &centroids, &bounds);
        bvh
    }

    fn build_node(
        &mut self,
        start: usize,
        end: usize,
        depth: usize,
        centroids: &[Vec3],
        bounds: &[Aabb],
    ) -> u32 {
        let index = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            bounds: Aabb::EMPTY,
            start: 0,
            count: 0,
            left: 0,
            right: 0,
        });

        let mut node_bounds = Aabb::EMPTY;
        for position in start..end {
            node_bounds.union(bounds[self.order[position] as usize]);
        }

        let count = end - start;
        if count <= LEAF_SIZE || depth == MAX_DEPTH {
            self.nodes[index as usize] = BvhNode {
                bounds: node_bounds,
                start: start as u32,
                count: count as u32,
                left: 0,
                right: 0,
            };
            return index;
        }

        let mut centroid_bounds = Aabb::EMPTY;
        for position in start..end {
            centroid_bounds.extend(centroids[self.order[position] as usize]);
        }
        let mut axis = 0;
        let mut widest = centroid_bounds.extent(0);
        for candidate in 1..3 {
            let extent = centroid_bounds.extent(candidate);
            if extent > widest {
                axis = candidate;
                widest = extent;
            }
        }

        // Total order: centroid on the split axis, then triangle index. The
        // index tie-break makes the permutation independent of the sort
        // algorithm and of coincident centroids.
        self.order[start..end].sort_unstable_by(|first, second| {
            let first_centroid = centroids[*first as usize].to_array()[axis];
            let second_centroid = centroids[*second as usize].to_array()[axis];
            first_centroid
                .total_cmp(&second_centroid)
                .then(first.cmp(second))
        });

        let middle = start + count / 2;
        let left = self.build_node(start, middle, depth + 1, centroids, bounds);
        let right = self.build_node(middle, end, depth + 1, centroids, bounds);
        self.nodes[index as usize] = BvhNode {
            bounds: node_bounds,
            start: 0,
            count: 0,
            left,
            right,
        };
        index
    }
}

/// Triangle mesh with a deterministic BVH.
///
/// Build it with [`TriangleMesh::from_triangles`], [`TriangleMesh::from_obj_str`],
/// or [`TriangleMesh::from_obj_file`]; each query then walks the same BVH, so a
/// mesh is constructed once and queried many times.
#[derive(Clone, Debug)]
pub struct TriangleMesh {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    bounds: Aabb,
    bvh: Bvh,
}

impl TriangleMesh {
    /// Build a mesh from vertices and triangle indices.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::Empty`] when there are no vertices or no triangles,
    /// and [`MeshError::IndexOutOfBounds`] when a triangle references a vertex
    /// that does not exist.
    pub fn from_triangles(
        vertices: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
    ) -> Result<Self, MeshError> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(MeshError::Empty);
        }
        for (face, indices) in triangles.iter().enumerate() {
            for &index in indices {
                if index as usize >= vertices.len() {
                    return Err(MeshError::IndexOutOfBounds {
                        face,
                        index: i64::from(index),
                        vertex_count: vertices.len(),
                    });
                }
            }
        }

        let mut bounds = Aabb::from_point(vertices[0]);
        for vertex in &vertices[1..] {
            bounds.extend(*vertex);
        }
        let bvh = Bvh::build(&vertices, &triangles);
        Ok(Self {
            vertices,
            triangles,
            bounds,
            bvh,
        })
    }

    /// Load a Wavefront OBJ mesh held in `text`.
    ///
    /// `v` lines define vertices, `f` lines define triangles or quads, and every
    /// other line is ignored. Quad faces are split with the cuRobo
    /// `triangulate_quads_kernel` rule: of the two diagonals, the one whose two
    /// triangles agree better on their normal (`dot(n_a1, n_a2)` against
    /// `dot(n_b1, n_b2)`) wins, with the second diagonal as the tie-break.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::Empty`] for a file with no triangle faces,
    /// [`MeshError::ObjSyntax`] for a malformed number or face token,
    /// [`MeshError::IndexOutOfBounds`] for a face index outside the vertices
    /// defined so far, and [`MeshError::UnsupportedFace`] for a face with more
    /// than four vertices.
    pub fn from_obj_str(text: &str) -> Result<Self, MeshError> {
        let mut vertices: Vec<Vec3> = Vec::new();
        let mut triangles: Vec<[u32; 3]> = Vec::new();

        for (offset, line) in text.lines().enumerate() {
            let line_number = offset + 1;
            let mut tokens = line.split_whitespace();
            let Some(keyword) = tokens.next() else {
                continue;
            };
            match keyword {
                "v" => vertices.push(parse_obj_vertex(&mut tokens, line_number)?),
                "f" => parse_obj_face(&mut tokens, line_number, &vertices, &mut triangles)?,
                _ => {}
            }
        }

        Self::from_triangles(vertices, triangles)
    }

    /// Load a Wavefront OBJ mesh from a file.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::Io`] when the file cannot be read, and every error
    /// [`TriangleMesh::from_obj_str`] can return.
    pub fn from_obj_file(path: impl AsRef<Path>) -> Result<Self, MeshError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|error| MeshError::Io {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        Self::from_obj_str(&text)
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Mesh bounds as `[[min_x, min_y, min_z], [max_x, max_y, max_z]]`.
    pub fn bounds(&self) -> [[f32; 3]; 2] {
        [self.bounds.min, self.bounds.max]
    }

    /// Number of BVH nodes.
    pub fn bvh_node_count(&self) -> usize {
        self.bvh.nodes.len()
    }

    /// Corners of triangle `index`, or `None` when the index is out of range.
    pub fn triangle(&self, index: usize) -> Option<[Vec3; 3]> {
        self.triangles
            .get(index)
            .map(|indices| corners(&self.vertices, indices))
    }

    /// Triangle indices in the deterministic BVH leaf order.
    ///
    /// Two meshes built from the same vertices and triangle indices report the
    /// same slice.
    pub fn bvh_triangle_order(&self) -> &[u32] {
        &self.bvh.order
    }

    /// Nearest surface point to `point`.
    ///
    /// Ties keep the triangle that the traversal reaches first; the seed is
    /// triangle 0, so the answer is deterministic.
    pub fn closest_point(&self, point: Vec3) -> ClosestPoint {
        let mut nearest = {
            let corners = self.corners(0);
            let candidate = closest_point_on_triangle(point, corners[0], corners[1], corners[2]);
            let offset = candidate - point;
            (offset.norm_squared(), candidate, 0usize)
        };

        let mut stack = [0u32; STACK_SIZE];
        let mut depth = 0;
        stack[depth] = 0;
        depth += 1;
        while depth > 0 {
            depth -= 1;
            let node = self.bvh.nodes[stack[depth] as usize];
            if node.bounds.distance_squared(point) >= nearest.0 {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for position in node.start..end {
                    let index = self.bvh.order[position as usize];
                    let corners = self.corners(index);
                    let candidate =
                        closest_point_on_triangle(point, corners[0], corners[1], corners[2]);
                    let offset = candidate - point;
                    let squared = offset.norm_squared();
                    if squared < nearest.0 {
                        nearest = (squared, candidate, index as usize);
                    }
                }
                continue;
            }

            let left = self.bvh.nodes[node.left as usize];
            let right = self.bvh.nodes[node.right as usize];
            let left_squared = left.bounds.distance_squared(point);
            let right_squared = right.bounds.distance_squared(point);
            // Push the farther child first so the nearer one is visited first.
            let (near, near_squared, far, far_squared) = if left_squared <= right_squared {
                (node.left, left_squared, node.right, right_squared)
            } else {
                (node.right, right_squared, node.left, left_squared)
            };
            if far_squared <= nearest.0 {
                stack[depth] = far;
                depth += 1;
            }
            if near_squared <= nearest.0 {
                stack[depth] = near;
                depth += 1;
            }
        }

        ClosestPoint {
            point: nearest.1,
            distance: nearest.0.sqrt(),
            triangle: nearest.2,
        }
    }

    /// Signed distance to the surface: negative inside, positive outside.
    ///
    /// The sign comes from [`TriangleMesh::contains`], which assumes a closed
    /// surface.
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        let closest = self.closest_point(point);
        if self.contains(point) {
            -closest.distance
        } else {
            closest.distance
        }
    }

    /// Signed distance with the Warp `mesh_query_point` sign.
    ///
    /// The sign comes from the closest triangle's winding: a point behind that
    /// triangle's normal plane is negative (inside), a point in front of it is
    /// positive (outside). This is the convention of
    /// `WarpMeshQuery.query_sdf` in the sphere-fitting module
    /// (`result.sign * distance`), and unlike [`TriangleMesh::signed_distance`]
    /// it is defined for the open collision shells cuRobo ships, for example the
    /// Franka finger mesh. A sliver triangle has no usable normal; such a query
    /// falls back to the ray-parity sign of [`TriangleMesh::contains`].
    pub fn oriented_signed_distance(&self, point: Vec3) -> f32 {
        let closest = self.closest_point(point);
        oriented_sign(self, point, &closest) * closest.distance
    }

    /// Signed distance with the Warp sign and its gradient.
    ///
    /// The value follows [`TriangleMesh::oriented_signed_distance`]; the
    /// gradient `d(signed_distance)/d(point)` points toward increasing distance
    /// and is zero when the query point lies within `1e-8` meters of the
    /// surface. This is the differentiable pair the MorphIt losses query, the
    /// winding-sign counterpart of [`TriangleMesh::signed_distance_with_gradient`].
    pub fn oriented_signed_distance_with_gradient(&self, point: Vec3) -> (f32, Vec3) {
        let closest = self.closest_point(point);
        let sign = oriented_sign(self, point, &closest);
        let gradient = if closest.distance > GRADIENT_EPS {
            (point - closest.point) * (sign / closest.distance)
        } else {
            Vec3::ZERO
        };
        (sign * closest.distance, gradient)
    }

    /// Whether every undirected edge is shared by exactly two triangles.
    ///
    /// This is trimesh's `is_watertight` predicate: a mesh with an open boundary
    /// or a non-manifold edge is not watertight, and the ray-parity sign of
    /// [`TriangleMesh::signed_distance`] is only meaningful when it is.
    pub fn is_watertight(&self) -> bool {
        let mut edges: Vec<u64> = Vec::with_capacity(self.triangles.len() * 3);
        for triangle in &self.triangles {
            for (first, second) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                let (low, high) = if first <= second {
                    (first, second)
                } else {
                    (second, first)
                };
                edges.push((u64::from(low) << 32) | u64::from(high));
            }
        }
        edges.sort_unstable();
        let mut position = 0;
        while position < edges.len() {
            let edge = edges[position];
            let mut end = position + 1;
            while end < edges.len() && edges[end] == edge {
                end += 1;
            }
            if end - position != 2 {
                return false;
            }
            position = end;
        }
        true
    }

    /// Signed enclosed volume by the divergence theorem.
    ///
    /// Returns `None` for a mesh that [is not watertight](Self::is_watertight),
    /// and `Some(volume)` otherwise: positive for consistent outward winding,
    /// negative for consistent inward winding. Mirrors trimesh's `mesh.volume`,
    /// which the sphere-fit volume ratio uses for closed meshes.
    pub fn volume(&self) -> Option<f32> {
        if !self.is_watertight() {
            return None;
        }
        let mut total = 0.0f32;
        for index in 0..self.triangles.len() {
            let corners = self.corners(index as u32);
            total += corners[0].dot(corners[1].cross(corners[2]));
        }
        Some(total / 6.0)
    }

    /// Signed distance, clamped to `max_distance` in the cuRobo sense.
    ///
    /// When the nearest surface point is farther than `max_distance` the value
    /// is `max_distance` (positive), mirroring the Warp "not found within
    /// `max_dist`" result that `compute_local_sdf` substitutes. A NaN or
    /// negative `max_distance` is returned unchanged.
    pub fn signed_distance_clamped(&self, point: Vec3, max_distance: f32) -> f32 {
        if max_distance.is_nan() || max_distance < 0.0 {
            return max_distance;
        }
        let closest = self.closest_point(point);
        if closest.distance > max_distance {
            return max_distance;
        }
        if self.contains(point) {
            -closest.distance
        } else {
            closest.distance
        }
    }

    /// Signed distance and its gradient, mirroring `compute_local_sdf_with_grad`.
    ///
    /// The gradient `d(signed_distance)/d(point)` points toward increasing
    /// distance (outward) and is zero when the query point lies within
    /// `1e-8` meters of the surface.
    pub fn signed_distance_with_gradient(&self, point: Vec3) -> (f32, Vec3) {
        let closest = self.closest_point(point);
        let sign = if self.contains(point) { -1.0 } else { 1.0 };
        let gradient = if closest.distance > GRADIENT_EPS {
            (point - closest.point) * (sign / closest.distance)
        } else {
            Vec3::ZERO
        };
        (sign * closest.distance, gradient)
    }

    /// Whether `point` is inside the surface.
    ///
    /// Inside means an odd number of crossings of a fixed ray from `point`
    /// through the triangle set. A point outside the mesh bounds is outside
    /// without a traversal, and a crossing exactly at `point` is not counted,
    /// so a point on the surface reports a distance of zero of either sign.
    pub fn contains(&self, point: Vec3) -> bool {
        if !self.bounds.contains(point) {
            return false;
        }
        let direction = Vec3::from_array(CONTAINMENT_DIRECTION).unwrap_or(Vec3::X);
        self.crossings(point, direction) % 2 == 1
    }

    /// Nearest surface hit along `origin + t * direction` for `t` in
    /// `[0, max_distance]`.
    ///
    /// `direction` is normalized internally, so `max_distance`, the returned
    /// [`RayHit::distance`], and [`RayHit::point`] are in meters. Triangles are
    /// hit from both sides, a zero-length direction or a negative
    /// `max_distance` yields `None`, and a degenerate triangle is never hit.
    /// Ties keep the smallest parameter, then the first triangle reached in the
    /// deterministic traversal.
    pub fn ray(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<RayHit> {
        let Ok(direction) = direction.normalized() else {
            return None;
        };
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }

        let mut nearest: Option<(f32, u32, [f32; 3])> = None;
        let mut stack = [0u32; STACK_SIZE];
        let mut depth = 0;
        stack[depth] = 0;
        depth += 1;
        while depth > 0 {
            depth -= 1;
            let node = self.bvh.nodes[stack[depth] as usize];
            let limit = nearest.map_or(max_distance, |hit| hit.0.min(max_distance));
            if !node.bounds.hit_by_ray(origin, direction, limit) {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for position in node.start..end {
                    let index = self.bvh.order[position as usize];
                    let corners = self.corners(index);
                    let Some((parameter, barycentric)) =
                        ray_triangle(origin, direction, corners[0], corners[1], corners[2])
                    else {
                        continue;
                    };
                    if parameter > max_distance {
                        continue;
                    }
                    if nearest.is_none_or(|hit| parameter < hit.0) {
                        nearest = Some((parameter, index, barycentric));
                    }
                }
                continue;
            }

            let left = self.bvh.nodes[node.left as usize];
            let right = self.bvh.nodes[node.right as usize];
            let limit = nearest.map_or(max_distance, |hit| hit.0.min(max_distance));
            let left_hit = left.bounds.hit_by_ray(origin, direction, limit);
            let right_hit = right.bounds.hit_by_ray(origin, direction, limit);
            // Push the farther child first so the nearer one is visited first.
            let left_squared = if left_hit {
                left.bounds.distance_squared(origin)
            } else {
                f32::INFINITY
            };
            let right_squared = if right_hit {
                right.bounds.distance_squared(origin)
            } else {
                f32::INFINITY
            };
            let (near, near_hit, far, far_hit) = if left_squared <= right_squared {
                (node.left, left_hit, node.right, right_hit)
            } else {
                (node.right, right_hit, node.left, left_hit)
            };
            if far_hit {
                stack[depth] = far;
                depth += 1;
            }
            if near_hit {
                stack[depth] = near;
                depth += 1;
            }
        }

        nearest.map(|(parameter, triangle, barycentric)| RayHit {
            distance: parameter,
            point: origin + direction * parameter,
            triangle: triangle as usize,
            barycentric,
        })
    }

    fn corners(&self, index: u32) -> [Vec3; 3] {
        corners(&self.vertices, &self.triangles[index as usize])
    }

    fn crossings(&self, origin: Vec3, direction: Vec3) -> u32 {
        let mut count = 0u32;
        let mut stack = [0u32; STACK_SIZE];
        let mut depth = 0;
        stack[depth] = 0;
        depth += 1;
        while depth > 0 {
            depth -= 1;
            let node = self.bvh.nodes[stack[depth] as usize];
            if !node.bounds.hit_by_ray(origin, direction, f32::INFINITY) {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for position in node.start..end {
                    let index = self.bvh.order[position as usize];
                    let corners = self.corners(index);
                    if let Some((parameter, _)) =
                        ray_triangle(origin, direction, corners[0], corners[1], corners[2])
                        && parameter > 0.0
                    {
                        count += 1;
                    }
                }
                continue;
            }
            stack[depth] = node.left;
            depth += 1;
            stack[depth] = node.right;
            depth += 1;
        }
        count
    }
}

/// A triangle mesh placed by a pose, ready to serve as a scene obstacle.
///
/// The vertices stay in the mesh frame and `pose` places that frame in the
/// world, mirroring `MeshData`'s cached `inv_pose`. A distance query is clamped
/// at half the mesh bounding-box diagonal, the `data_mesh.compute_local_sdf`
/// contract, or at the query sphere's adjusted radius when that is larger.
///
/// The reported gradient is `d(-sdf)/d(point)`, uniform with the closed-form
/// primitives. `data_mesh.compute_local_sdf_with_grad` returns
/// `sign * delta / |delta|` with `delta = closest - point`, that is
/// `-grad(sdf)`, so it points into the obstacle on both sides of the surface,
/// matching this port; the emitted collision gradient therefore stays the true
/// derivative of the cost with respect to the query center.
#[derive(Clone, Debug)]
pub struct MeshObstacle {
    /// Obstacle name, matching the Python `Obstacle.name`.
    pub name: String,
    /// World pose of the mesh frame.
    pub pose: Se3,
    /// Mesh geometry and its BVH.
    pub mesh: TriangleMesh,
}

impl MeshObstacle {
    /// Place `mesh` at `pose`.
    pub fn new(name: impl Into<String>, pose: Se3, mesh: TriangleMesh) -> Self {
        Self {
            name: name.into(),
            pose,
            mesh,
        }
    }

    /// Half the mesh bounding-box diagonal, in meters.
    pub fn max_query_distance(&self) -> f32 {
        let [minimum, maximum] = self.mesh.bounds();
        let mut squared = 0.0f32;
        for axis in 0..3 {
            let extent = maximum[axis] - minimum[axis];
            squared += extent * extent;
        }
        squared.sqrt() * 0.5
    }

    /// Signed distance and the gradient of its negation, clamped at the larger
    /// of the bounding-box diagonal and `query_distance`.
    fn local_sdf_with_query(&self, local: Vec3, query_distance: f32) -> (f32, Vec3) {
        let max_distance = self.max_query_distance().max(query_distance);
        let closest = self.mesh.closest_point(local);
        if closest.distance > max_distance {
            return (max_distance, Vec3::ZERO);
        }
        let inside = self.mesh.contains(local);
        let sign = if inside { -1.0f32 } else { 1.0 };
        let signed = sign * closest.distance;
        // Python writes `sign * delta / |delta|` with `delta = closest - point`,
        // that is `-grad(sdf)`: into the obstacle on both sides. Here
        // `local - closest.point` is `-delta`, so this is the same expression.
        let gradient = if closest.distance > SDF_EPS {
            (local - closest.point) * (-sign / closest.distance)
        } else {
            Vec3::ZERO
        };
        (signed, gradient)
    }
}

impl Primitive for MeshObstacle {
    fn name(&self) -> &str {
        &self.name
    }

    fn pose(&self) -> Se3 {
        self.pose
    }

    fn set_pose(&mut self, pose: Se3) {
        self.pose = pose;
    }

    fn local_sdf(&self, local: Vec3) -> f32 {
        self.local_sdf_with_query(local, 0.0).0
    }

    fn local_sdf_with_gradient(&self, local: Vec3, query_distance: f32) -> (f32, Vec3) {
        self.local_sdf_with_query(local, query_distance)
    }

    fn swept_bounds(&self, _radius_adjusted: f32) -> Option<(Vec3, Vec3)> {
        let [minimum, maximum] = self.mesh.bounds();
        let center = [
            (maximum[0] + minimum[0]) * 0.5,
            (maximum[1] + minimum[1]) * 0.5,
            (maximum[2] + minimum[2]) * 0.5,
        ];
        let half = [
            (maximum[0] - minimum[0]) * 0.5,
            (maximum[1] - minimum[1]) * 0.5,
            (maximum[2] - minimum[2]) * 0.5,
        ];
        if center.iter().any(|value| !value.is_finite())
            || half.iter().any(|value| !value.is_finite() || *value < 0.0)
        {
            return None;
        }
        // World center recovery can cancel large coordinates; enlarge the box
        // rather than under-bound the sweep, as `data_mesh` does.
        let center = Vec3::from_array(center).expect("a finite mesh center");
        let world_center = self.pose.transform_point(center);
        let translation = self.pose.translation();
        let mut scale = 0.0f32;
        for value in [
            world_center.x(),
            world_center.y(),
            world_center.z(),
            translation.x(),
            translation.y(),
            translation.z(),
        ] {
            scale = scale.max(value.abs());
        }
        let allowance = 1.0e-6 * scale;
        Some((
            center,
            Vec3::from_array([
                half[0] + allowance,
                half[1] + allowance,
                half[2] + allowance,
            ])
            .expect("a finite inflated mesh half extent"),
        ))
    }
}

/// Sign of a closest-point query under the Warp closest-face-normal convention.
///
/// A sliver triangle has no usable normal, so the ray-parity sign is used
/// instead; that keeps every query defined and never panics.
fn oriented_sign(mesh: &TriangleMesh, point: Vec3, closest: &ClosestPoint) -> f32 {
    let corners = mesh.corners(closest.triangle as u32);
    let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
    if normal.norm_squared() > 0.0 && normal.is_finite() {
        if normal.dot(point - closest.point) >= 0.0 {
            1.0
        } else {
            -1.0
        }
    } else if mesh.contains(point) {
        -1.0
    } else {
        1.0
    }
}

fn corners(vertices: &[Vec3], indices: &[u32; 3]) -> [Vec3; 3] {
    [
        vertices[indices[0] as usize],
        vertices[indices[1] as usize],
        vertices[indices[2] as usize],
    ]
}

/// Whether the triangle is below Warp's sliver threshold.
fn is_sliver(edge0: Vec3, edge1: Vec3, edge2: Vec3) -> bool {
    let scale = edge0.norm_squared() + edge1.norm_squared() + edge2.norm_squared();
    if scale == 0.0 {
        return true;
    }
    edge0.cross(edge1).norm() < SLIVER_RATIO * scale
}

fn closest_point_on_edge(point: Vec3, start: Vec3, end: Vec3) -> Vec3 {
    let edge = end - start;
    let length_squared = edge.norm_squared();
    if length_squared == 0.0 {
        return start;
    }
    let parameter = ((point - start).dot(edge) / length_squared).clamp(0.0, 1.0);
    start + edge * parameter
}

fn closest_point_on_longest_edge(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let mut longest = (b - a).norm_squared();
    let mut best = (a, b);
    let ac = (c - a).norm_squared();
    if ac > longest {
        longest = ac;
        best = (a, c);
    }
    if (c - b).norm_squared() > longest {
        best = (b, c);
    }
    closest_point_on_edge(point, best.0, best.1)
}

/// Closest point on a triangle, with the degenerate cases mapped to the
/// triangle's longest edge and a fully collapsed triangle mapped to its vertex.
fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    if is_sliver(ab, ac, bc) {
        return closest_point_on_longest_edge(point, a, b, c);
    }

    // Ericson, Real-Time Collision Detection: which Voronoi region of the
    // triangle contains the projection of the query point.
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }

    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + bc * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }

    let denominator = va + vb + vc;
    if !denominator.is_finite() || denominator <= 0.0 {
        return closest_point_on_longest_edge(point, a, b, c);
    }
    let inverse = 1.0 / denominator;
    a + ab * (vb * inverse) + ac * (vc * inverse)
}

/// Möller-Trumbore intersection of the ray `origin + t * direction`.
///
/// Returns the parameter and barycentric weights `[w, u, v]` for `t >= 0`. The
/// direction is assumed to be normalized by the caller.
fn ray_triangle(
    origin: Vec3,
    direction: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
) -> Option<(f32, [f32; 3])> {
    let edge1 = b - a;
    let edge2 = c - a;
    let pvec = direction.cross(edge2);
    let determinant = edge1.dot(pvec);
    if determinant == 0.0 {
        return None;
    }
    let inverse = 1.0 / determinant;
    let tvec = origin - a;
    let u = tvec.dot(pvec) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(edge1);
    let v = direction.dot(qvec) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let parameter = edge2.dot(qvec) * inverse;
    if !parameter.is_finite() || parameter < 0.0 {
        return None;
    }
    Some((parameter, [1.0 - u - v, u, v]))
}

fn parse_obj_vertex<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    line: usize,
) -> Result<Vec3, MeshError> {
    let mut components = [0.0f32; 3];
    for component in &mut components {
        let Some(token) = tokens.next() else {
            return Err(MeshError::ObjSyntax {
                line,
                detail: "vertex needs three coordinates",
            });
        };
        *component = token.parse::<f32>().map_err(|_| MeshError::ObjSyntax {
            line,
            detail: "vertex coordinate is not a number",
        })?;
    }
    match Vec3::from_array(components) {
        Ok(vertex) => Ok(vertex),
        Err(error) => Err(match error {
            curobo_types::MathError::NonFinite { value, .. } => MeshError::NonFinite {
                field: "OBJ vertex",
                value,
            },
            _ => MeshError::NonFinite {
                field: "OBJ vertex",
                value: f32::NAN,
            },
        }),
    }
}

fn parse_obj_face<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    line: usize,
    vertices: &[Vec3],
    triangles: &mut Vec<[u32; 3]>,
) -> Result<(), MeshError> {
    let face = triangles.len();
    let mut indices: Vec<u32> = Vec::new();
    for token in tokens {
        let position = token.split('/').next().unwrap_or_default();
        let index = position.parse::<i64>().map_err(|_| MeshError::ObjSyntax {
            line,
            detail: "face vertex index is not an integer",
        })?;
        let resolved = if index < 0 {
            vertices.len() as i64 + index
        } else {
            index - 1
        };
        if resolved < 0 || resolved >= vertices.len() as i64 {
            return Err(MeshError::IndexOutOfBounds {
                face,
                index,
                vertex_count: vertices.len(),
            });
        }
        indices.push(resolved as u32);
    }

    match indices.len() {
        3 => triangles.push([indices[0], indices[1], indices[2]]),
        4 => {
            let corners = [
                vertices[indices[0] as usize],
                vertices[indices[1] as usize],
                vertices[indices[2] as usize],
                vertices[indices[3] as usize],
            ];
            let first_a = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            let first_b = (corners[2] - corners[0]).cross(corners[3] - corners[0]);
            let second_a = (corners[3] - corners[1]).cross(corners[0] - corners[1]);
            let second_b = (corners[2] - corners[1]).cross(corners[3] - corners[1]);
            let first = unit_or_zero(first_a).dot(unit_or_zero(first_b));
            let second = unit_or_zero(second_a).dot(unit_or_zero(second_b));
            if first > second {
                triangles.push([indices[0], indices[1], indices[2]]);
                triangles.push([indices[0], indices[2], indices[3]]);
            } else {
                triangles.push([indices[1], indices[3], indices[0]]);
                triangles.push([indices[1], indices[2], indices[3]]);
            }
        }
        count => {
            return Err(MeshError::UnsupportedFace {
                face,
                vertices: count,
            });
        }
    }
    Ok(())
}

fn unit_or_zero(vector: Vec3) -> Vec3 {
    vector.normalized().unwrap_or(Vec3::ZERO)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{MeshObstacle, Se3, TriangleMesh, Vec3};
    use crate::primitive::Primitive;

    /// The committed closed unit cube, whose faces sit at `±0.5` m.
    fn unit_cube() -> TriangleMesh {
        TriangleMesh::from_obj_file(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/unit_cube.obj"),
        )
        .expect("the unit cube fixture loads")
    }

    fn point(values: [f32; 3]) -> Vec3 {
        Vec3::from_array(values).expect("a test point is finite")
    }

    fn close(actual: f32, expected: f32, atol: f32) -> bool {
        (actual - expected).abs() <= atol
    }

    /// Central difference of `-signed_distance` along one axis.
    fn finite_difference(mesh: &TriangleMesh, at: Vec3, axis: usize, step: f32) -> f32 {
        let mut forward = at.to_array();
        let mut backward = at.to_array();
        forward[axis] += step;
        backward[axis] -= step;
        let along = |values: [f32; 3]| mesh.signed_distance(point(values));
        -(along(forward) - along(backward)) / (2.0 * step)
    }

    #[test]
    fn mesh_sdf_gradient_points_into_the_cube_from_both_sides() {
        let mesh = unit_cube();
        assert!(
            mesh.is_watertight(),
            "the interior direction assumes a closed cube"
        );
        let obstacle = MeshObstacle::new("cube", Se3::IDENTITY, mesh.clone());

        // Interior: the nearest face is `y = 0.5`, so "further inside" is `-y`,
        // away from that face rather than toward the closest surface point.
        let inside = point([0.1, 0.2, 0.1]);
        let (signed, gradient) = obstacle.local_sdf_with_gradient(inside, 0.0);
        assert!(
            close(signed, -0.3, 1.0e-4),
            "the interior point is 0.3 m from the nearest face, found {signed}"
        );
        assert!(
            close(gradient.y(), -1.0, 1.0e-4),
            "the interior gradient leaves the nearest face, found {gradient:?}"
        );
        assert!(
            close(gradient.x(), 0.0, 1.0e-4) && close(gradient.z(), 0.0, 1.0e-4),
            "the interior gradient is along one axis, found {gradient:?}"
        );

        // Exterior: the nearest face is `x = 0.5`, so the gradient points back
        // toward the cube, the direction every collision cost descends.
        let outside = point([1.2, 0.0, 0.0]);
        let (signed, gradient) = obstacle.local_sdf_with_gradient(outside, 0.0);
        assert!(
            close(signed, 0.7, 1.0e-4),
            "the exterior point is 0.7 m from the nearest face, found {signed}"
        );
        assert!(
            close(gradient.x(), -1.0, 1.0e-4),
            "the exterior gradient points toward the cube, found {gradient:?}"
        );
        assert!(
            close(gradient.y(), 0.0, 1.0e-4) && close(gradient.z(), 0.0, 1.0e-4),
            "the exterior gradient is along one axis, found {gradient:?}"
        );

        for gradient in [
            obstacle.local_sdf_with_gradient(inside, 0.0).1,
            obstacle.local_sdf_with_gradient(outside, 0.0).1,
        ] {
            assert!(
                close(gradient.norm(), 1.0, 1.0e-3),
                "a point away from the 1e-8 surface band has a unit gradient, found {}",
                gradient.norm()
            );
        }
    }

    #[test]
    fn mesh_sdf_gradient_matches_the_negated_signed_distance_derivative() {
        let mesh = unit_cube();
        let obstacle = MeshObstacle::new("cube", Se3::IDENTITY, mesh.clone());
        let step = 1.0e-3f32;
        for at in [point([0.1, 0.2, 0.1]), point([1.2, 0.0, 0.0])] {
            let (_, gradient) = obstacle.local_sdf_with_gradient(at, 0.0);
            for (axis, actual) in [gradient.x(), gradient.y(), gradient.z()]
                .into_iter()
                .enumerate()
            {
                let numeric = finite_difference(&mesh, at, axis, step);
                assert!(
                    close(actual, numeric, 1.0e-3),
                    "axis {axis} of the reported gradient {actual} matches the \
                     finite difference {numeric} of -signed_distance"
                );
            }
        }
    }

    #[test]
    fn oriented_gradient_keeps_the_outward_morphit_contract() {
        let mesh = unit_cube();
        let obstacle = MeshObstacle::new("cube", Se3::IDENTITY, mesh.clone());

        // The MorphIt losses query `+grad(sdf)`, which points away from the
        // surface inside and outside; the emitter queries its negation.
        let outside = point([1.2, 0.0, 0.0]);
        let (signed, outward) = mesh.oriented_signed_distance_with_gradient(outside);
        assert!(close(signed, 0.7, 1.0e-4), "oriented outside distance");
        assert!(
            close(outward.x(), 1.0, 1.0e-4),
            "the outside oriented gradient is outward, found {outward:?}"
        );

        let inside = point([0.1, 0.2, 0.1]);
        let (signed, outward) = mesh.oriented_signed_distance_with_gradient(inside);
        assert!(close(signed, -0.3, 1.0e-4), "oriented inside distance");
        assert!(
            close(outward.y(), 1.0, 1.0e-4),
            "the inside oriented gradient follows +grad(sdf), found {outward:?}"
        );

        for at in [inside, outside] {
            let (_, outward) = mesh.oriented_signed_distance_with_gradient(at);
            let (_, into) = obstacle.local_sdf_with_gradient(at, 0.0);
            assert!(
                close(into.x() + outward.x(), 0.0, 1.0e-4)
                    && close(into.y() + outward.y(), 0.0, 1.0e-4)
                    && close(into.z() + outward.z(), 0.0, 1.0e-4),
                "the emitted gradient is the negation of the oriented one, \
                 found {into:?} against {outward:?}"
            );
        }
    }
}
