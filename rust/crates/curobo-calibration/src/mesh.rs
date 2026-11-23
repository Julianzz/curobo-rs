// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Triangle mesh distance field used by mesh-distance refinement.

use crate::error::CalibrationError;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A validated indexed triangle mesh.
#[derive(Debug, Clone)]
pub struct TriangleMesh {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[usize; 3]>,
}

impl TriangleMesh {
    /// Build a mesh from vertices and triangle indices.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::InvalidIndex`] for an out-of-range vertex
    /// index and [`CalibrationError::NonFiniteInput`] for non-finite vertices.
    pub fn new(
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[usize; 3]>,
    ) -> Result<Self, CalibrationError> {
        if vertices.iter().flatten().any(|v| !v.is_finite()) {
            return Err(CalibrationError::NonFiniteInput);
        }
        if triangles
            .iter()
            .flatten()
            .any(|index| *index >= vertices.len())
        {
            return Err(CalibrationError::InvalidIndex);
        }
        Ok(Self {
            vertices,
            triangles,
        })
    }

    /// Vertices in the mesh frame, indexed by [`Self::triangles`].
    #[must_use]
    pub fn vertices(&self) -> &[[f32; 3]] {
        &self.vertices
    }

    /// Triangle indices into [`Self::vertices`].
    #[must_use]
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Unsigned distance and its unit gradient at a query point.
    ///
    /// # Errors
    ///
    /// Returns [`CalibrationError::EmptyMesh`] when the mesh has no triangles.
    pub fn distance_and_gradient(
        &self,
        point: [f32; 3],
    ) -> Result<(f32, [f32; 3]), CalibrationError> {
        if self.triangles.is_empty() {
            return Err(CalibrationError::EmptyMesh);
        }
        let mut best = (f32::INFINITY, [0.0_f32; 3]);
        for tri in &self.triangles {
            let a = self.vertices[tri[0]];
            let b = self.vertices[tri[1]];
            let c = self.vertices[tri[2]];
            let closest = closest_point_on_triangle(point, a, b, c);
            let d = norm(sub(point, closest));
            if d < best.0 {
                best = (d, closest);
            }
        }
        let delta = sub(point, best.1);
        let d = norm(delta);
        let gradient = if d > 1e-8 {
            scale(delta, 1.0 / d)
        } else {
            let a = self.vertices[self.triangles[0][0]];
            let b = self.vertices[self.triangles[0][1]];
            let c = self.vertices[self.triangles[0][2]];
            let n = cross(sub(b, a), sub(c, a));
            let nn = norm(n);
            if nn > 1e-8 {
                scale(n, 1.0 / nn)
            } else {
                [0.0, 1.0, 0.0]
            }
        };
        Ok((best.0, gradient))
    }
}

fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, scale(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, scale(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, scale(sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add(a, add(scale(ab, v), scale(ac, w)))
}
