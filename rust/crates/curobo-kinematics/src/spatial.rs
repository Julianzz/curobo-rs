// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Featherstone six-dimensional spatial algebra in `f32`.
//!
//! The conventions mirror
//! `curobo/_src/curobolib/kernels/dynamics/spatial_algebra.cuh`: a motion vector
//! is `[angular; linear]`, a force vector is `[torque; force]`, and a rigid
//! transform is a child frame expressed in its parent frame by a rotation `R`
//! and a translation `p`. Writing `E = R^T` and `p^` for the skew matrix of `p`,
//! the motion transform is `X = [E, 0; -E p^, E]` and the force transform is
//! `X^T = [R, p^ R; 0, R]`. A spatial inertia maps a motion to a force and is
//! symmetric, so its transpose maps a force adjoint back to a motion adjoint.
//!
//! [`SpatialMotion`] and [`SpatialForce`] pair through [`SpatialMotion::dot`].
//! Reverse-mode passes swap the two types: the adjoint of a force is
//! motion-shaped, and the adjoint of a motion is force-shaped.

/// A `6 x 6` spatial matrix in row-major order, used for mass-matrix assembly.
pub type Matrix6 = [[f32; 6]; 6];

/// A spatial motion vector `[angular; linear]` in radians or meters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialMotion([f32; 6]);

impl SpatialMotion {
    /// The zero motion.
    pub const ZERO: Self = Self([0.0; 6]);

    /// Build a motion from its angular and linear parts.
    pub fn new(angular: [f32; 3], linear: [f32; 3]) -> Self {
        Self([
            angular[0], angular[1], angular[2], linear[0], linear[1], linear[2],
        ])
    }

    /// Build a motion from six components in `[angular; linear]` order.
    pub fn from_array(values: [f32; 6]) -> Self {
        Self(values)
    }

    /// Unit motion along one component, scaled by `scale`.
    ///
    /// Components `0..3` are angular axes and `3..6` are linear axes, which is
    /// the motion subspace `S` of a revolute or prismatic joint.
    pub fn axis(index: usize, scale: f32) -> Self {
        let mut values = [0.0f32; 6];
        values[index] = scale;
        Self(values)
    }

    /// Components in `[angular; linear]` order.
    pub fn to_array(self) -> [f32; 6] {
        self.0
    }

    /// Angular part `[x, y, z]`.
    pub fn angular(self) -> [f32; 3] {
        [self.0[0], self.0[1], self.0[2]]
    }

    /// Linear part `[x, y, z]`.
    pub fn linear(self) -> [f32; 3] {
        [self.0[3], self.0[4], self.0[5]]
    }

    /// One component.
    pub fn component(self, index: usize) -> f32 {
        self.0[index]
    }

    /// The same motion with one component replaced.
    pub fn with_component(self, index: usize, value: f32) -> Self {
        let mut values = self.0;
        values[index] = value;
        Self(values)
    }

    /// Pairing with a force: `sum(motion * force)`.
    ///
    /// This is the power of a motion against a force, and the scalar both
    /// forward torque extraction and the adjoint passes contract over.
    pub fn dot(self, force: SpatialForce) -> f32 {
        (0..6).map(|index| self.0[index] * force.0[index]).sum()
    }
}

impl std::ops::Add for SpatialMotion {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let mut values = self.0;
        for (value, addend) in values.iter_mut().zip(other.0) {
            *value += addend;
        }
        Self(values)
    }
}

impl std::ops::Sub for SpatialMotion {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        let mut values = self.0;
        for (value, subtrahend) in values.iter_mut().zip(other.0) {
            *value -= subtrahend;
        }
        Self(values)
    }
}

/// A spatial force vector `[torque; force]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpatialForce([f32; 6]);

impl SpatialForce {
    /// The zero force.
    pub const ZERO: Self = Self([0.0; 6]);

    /// Build a force from its torque and linear parts.
    pub fn new(torque: [f32; 3], force: [f32; 3]) -> Self {
        Self([
            torque[0], torque[1], torque[2], force[0], force[1], force[2],
        ])
    }

    /// Build a force from six components in `[torque; force]` order.
    pub fn from_array(values: [f32; 6]) -> Self {
        Self(values)
    }

    /// Components in `[torque; force]` order.
    pub fn to_array(self) -> [f32; 6] {
        self.0
    }

    /// Torque part `[x, y, z]`.
    pub fn torque(self) -> [f32; 3] {
        [self.0[0], self.0[1], self.0[2]]
    }

    /// Linear part `[x, y, z]`.
    pub fn force(self) -> [f32; 3] {
        [self.0[3], self.0[4], self.0[5]]
    }

    /// One component.
    pub fn component(self, index: usize) -> f32 {
        self.0[index]
    }

    /// The same force with one component replaced.
    pub fn with_component(self, index: usize, value: f32) -> Self {
        let mut values = self.0;
        values[index] = value;
        Self(values)
    }

    /// Pairing with a motion: `sum(force * motion)`.
    pub fn dot(self, motion: SpatialMotion) -> f32 {
        motion.dot(self)
    }
}

impl std::ops::Add for SpatialForce {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let mut values = self.0;
        for (value, addend) in values.iter_mut().zip(other.0) {
            *value += addend;
        }
        Self(values)
    }
}

impl std::ops::Sub for SpatialForce {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        let mut values = self.0;
        for (value, subtrahend) in values.iter_mut().zip(other.0) {
            *value -= subtrahend;
        }
        Self(values)
    }
}

/// Column of a spatial matrix.
pub(crate) fn matrix_column(matrix: &Matrix6, column: usize) -> [f32; 6] {
    std::array::from_fn(|row| matrix[row][column])
}

/// Row-major matrix times a six-vector.
pub(crate) fn matrix_times_vector(matrix: &Matrix6, vector: &[f32; 6]) -> [f32; 6] {
    std::array::from_fn(|row| {
        (0..6)
            .map(|column| matrix[row][column] * vector[column])
            .sum()
    })
}

/// Transform a motion from parent coordinates to child coordinates: `X * v`.
///
/// With `E = R^T` this is `[E w; E (v + w x p)]`, the motion transform of the
/// child frame in its parent frame.
pub fn transform_motion(transform: curobo_core::Se3, motion: SpatialMotion) -> SpatialMotion {
    let rows = transform.rotation().to_rows();
    let [px, py, pz] = transform.translation().to_array();
    let [w0, w1, w2, l0, l1, l2] = motion.0;
    let u = [
        l0 + (w1 * pz - w2 * py),
        l1 + (w2 * px - w0 * pz),
        l2 + (w0 * py - w1 * px),
    ];
    let rotate = |x: f32, y: f32, z: f32| {
        [
            rows[0][0] * x + rows[1][0] * y + rows[2][0] * z,
            rows[0][1] * x + rows[1][1] * y + rows[2][1] * z,
            rows[0][2] * x + rows[1][2] * y + rows[2][2] * z,
        ]
    };
    let angular = rotate(w0, w1, w2);
    let linear = rotate(u[0], u[1], u[2]);
    SpatialMotion([
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2],
    ])
}

/// Transform a force from child coordinates to parent coordinates: `X^T * f`.
///
/// This is `[R n + p x (R f); R f]`.
pub fn transform_force(transform: curobo_core::Se3, force: SpatialForce) -> SpatialForce {
    let rows = transform.rotation().to_rows();
    let [px, py, pz] = transform.translation().to_array();
    let [n0, n1, n2, f0, f1, f2] = force.0;
    let rotate = |x: f32, y: f32, z: f32| {
        [
            rows[0][0] * x + rows[0][1] * y + rows[0][2] * z,
            rows[1][0] * x + rows[1][1] * y + rows[1][2] * z,
            rows[2][0] * x + rows[2][1] * y + rows[2][2] * z,
        ]
    };
    let linear = rotate(f0, f1, f2);
    let torque = rotate(n0, n1, n2);
    SpatialForce([
        torque[0] + (py * linear[2] - pz * linear[1]),
        torque[1] + (pz * linear[0] - px * linear[2]),
        torque[2] + (px * linear[1] - py * linear[0]),
        linear[0],
        linear[1],
        linear[2],
    ])
}

/// Spatial motion cross product `a x_m b = crm(a) b`.
///
/// Result `[a_w x b_w; a_v x b_w + a_w x b_v]`.
pub fn motion_cross(a: SpatialMotion, b: SpatialMotion) -> SpatialMotion {
    let [aw0, aw1, aw2, av0, av1, av2] = a.0;
    let [bw0, bw1, bw2, bv0, bv1, bv2] = b.0;
    SpatialMotion([
        aw1 * bw2 - aw2 * bw1,
        aw2 * bw0 - aw0 * bw2,
        aw0 * bw1 - aw1 * bw0,
        av1 * bw2 - av2 * bw1 + aw1 * bv2 - aw2 * bv1,
        av2 * bw0 - av0 * bw2 + aw2 * bv0 - aw0 * bv2,
        av0 * bw1 - av1 * bw0 + aw0 * bv1 - aw1 * bv0,
    ])
}

/// Spatial force cross product `v x* f = crf(v) f`.
///
/// Result `[v_w x f_n + v_v x f_f; v_w x f_f]`.
pub fn force_cross(motion: SpatialMotion, force: SpatialForce) -> SpatialForce {
    let [w0, w1, w2, v0, v1, v2] = motion.0;
    let [n0, n1, n2, f0, f1, f2] = force.0;
    SpatialForce([
        -w2 * n1 + w1 * n2 - v2 * f1 + v1 * f2,
        w2 * n0 - w0 * n2 + v2 * f0 - v0 * f2,
        -w1 * n0 + w0 * n1 - v1 * f0 + v0 * f1,
        -w2 * f1 + w1 * f2,
        w2 * f0 - w0 * f2,
        -w1 * f0 + w0 * f1,
    ])
}

/// Accumulate a child spatial inertia into its parent: `parent += X^T child X`.
///
/// `transform` is the child frame in the parent frame, and both matrices are in
/// row-major `[torque; force]` order. The columns of `X` are the child-coordinate
/// unit motions, so each column is transformed, applied, and transformed back.
pub fn accumulate_transformed_inertia(
    transform: curobo_core::Se3,
    child: &Matrix6,
    parent: &mut Matrix6,
) {
    for column in 0..6 {
        let motion = transform_motion(transform, SpatialMotion::axis(column, 1.0)).to_array();
        let force = matrix_times_vector(child, &motion);
        let parent_force = transform_force(transform, SpatialForce::from_array(force)).to_array();
        for (row, value) in parent.iter_mut().zip(parent_force) {
            row[column] += value;
        }
    }
}
