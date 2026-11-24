// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU inverse dynamics: spatial algebra, RNEA, CRBA, link inertias, and payloads.
//!
//! [`Dynamics`] evaluates the inverse dynamics of a [`KinematicsModel`] on the
//! host: joint torques from a joint state, the joint-space mass matrix, and the
//! reverse-mode gradients of both. It mirrors
//! `curobo/_src/robot/dynamics/dynamics.py` and the CUDA kernels under
//! `curobo/_src/curobolib/kernels/dynamics/` without collapsing fixed bodies:
//! a fixed link has no generalized coordinate, contributes its inertia to every
//! ancestor, and adds no torque column, which is the same result the CUDA path
//! obtains by folding it into a movable ancestor.
//!
//! # Conventions
//!
//! Mass is kilograms, length is meters, force is newtons, and everything is
//! `f32`. Gravity is the acceleration vector of the model's base frame, default
//! `[0, 0, -9.81]`, and is applied as a base acceleration of `-gravity`, the
//! Featherstone convention the CUDA kernel uses. Mass properties are link-local:
//! a payload is attached by combining its mass, center of mass, and inertia with
//! the link's (parallel-axis theorem), exactly as `planner.update_link_inertial`
//! expects a pre-combined inertia.
//!
//! Torques follow the state's shape `[..., D]`, and the mass matrix is
//! `[..., D, D]` with `D` active joints.

use std::borrow::Cow;

use curobo_core::{Se3, Vec3};
use curobo_model::KinematicsModel;
use curobo_types::{JointState, ShapeError, Tensor, TypeError};
use thiserror::Error;

use crate::forward::{LinkSpec, local_transform};
use crate::spatial::{
    Matrix6, SpatialForce, SpatialMotion, accumulate_transformed_inertia, force_cross,
    matrix_column, matrix_times_vector, motion_cross, transform_force, transform_motion,
};

/// Any failure raised while building or evaluating the dynamics model.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DynamicsError {
    /// A body mass is zero, negative, or not finite.
    #[error("body `{link}` has mass {mass}, which must be finite and greater than zero")]
    InvalidMass {
        /// Body that declared the mass.
        link: String,
        /// Rejected mass.
        mass: f32,
    },
    /// A center of mass or inertia entry is not finite.
    #[error("body `{link}` has a non-finite {what}")]
    NonFiniteInertia {
        /// Body that declared the inertia.
        link: String,
        /// Offending field.
        what: &'static str,
    },
    /// An input tensor contains a non-finite value.
    #[error("{what} must contain only finite values")]
    NonFinite {
        /// Name of the offending tensor.
        what: &'static str,
    },
    /// The requested link is not part of the model.
    #[error("link `{link}` is not part of the model")]
    UnknownLink {
        /// Missing link.
        link: String,
    },
    /// The state carries no acceleration, which inverse dynamics requires.
    #[error("inverse dynamics needs joint acceleration, but the state has none")]
    MissingAcceleration,
    /// A tensor layout violated its container's shape contract.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// A joint name or coordinate violated its contract.
    #[error(transparent)]
    State(#[from] TypeError),
}

/// Mass properties of one rigid body in its own link frame.
///
/// The inertia is about the center of mass as
/// `[ixx, iyy, izz, ixy, ixz, iyz]`, the packing the model and the CUDA kernels
/// share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkInertia {
    mass: f32,
    com: Vec3,
    inertia: [f32; 6],
}

impl LinkInertia {
    /// Build an inertia, rejecting a zero, negative, or non-finite mass.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::InvalidMass`] when `mass` is not a positive
    /// finite number, and [`DynamicsError::NonFiniteInertia`] for a non-finite
    /// center of mass or inertia entry. `link` names the body in the message.
    pub fn new(
        link: &str,
        mass: f32,
        com: [f32; 3],
        inertia: [f32; 6],
    ) -> Result<Self, DynamicsError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(DynamicsError::InvalidMass {
                link: link.to_owned(),
                mass,
            });
        }
        let com = Vec3::from_array(com).map_err(|_| DynamicsError::NonFiniteInertia {
            link: link.to_owned(),
            what: "center of mass",
        })?;
        if !inertia.iter().all(|value| value.is_finite()) {
            return Err(DynamicsError::NonFiniteInertia {
                link: link.to_owned(),
                what: "inertia",
            });
        }
        Ok(Self { mass, com, inertia })
    }

    /// Mass in kilograms.
    pub fn mass(&self) -> f32 {
        self.mass
    }

    /// Center of mass in the link frame.
    pub fn com(&self) -> Vec3 {
        self.com
    }

    /// Inertia about the center of mass, `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub fn inertia(&self) -> [f32; 6] {
        self.inertia
    }

    /// Combine this body with another body rigidly attached in the same frame.
    ///
    /// Masses add, the center of mass is the mass-weighted mean, and each
    /// inertia moves to the combined center of mass by the parallel-axis
    /// theorem. This is how a payload is folded into a link, so the result can
    /// replace the link inertia through [`Dynamics::set_link_inertia`].
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::NonFiniteInertia`] when the combined values
    /// overflow `f32`.
    pub fn combine(&self, other: &Self) -> Result<Self, DynamicsError> {
        let mass = self.mass + other.mass;
        let com = (self.com * self.mass + other.com * other.mass) * (1.0 / mass);
        let mut matrix = inertia_matrix(self.inertia);
        add_parallel_axis(&mut matrix, self.mass, self.com - com);
        let other_matrix = inertia_matrix(other.inertia);
        add_parallel_axis(&mut matrix, other.mass, other.com - com);
        for (row, values) in matrix.iter_mut().enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                *value += other_matrix[row][column];
            }
        }
        Self::new(
            "combined inertia",
            mass,
            com.to_array(),
            [
                matrix[0][0],
                matrix[1][1],
                matrix[2][2],
                matrix[0][1],
                matrix[0][2],
                matrix[1][2],
            ],
        )
    }

    /// Spatial inertia as a row-major `6 x 6` matrix in `[torque; force]` order.
    pub(crate) fn spatial_matrix(&self) -> Matrix6 {
        let [cx, cy, cz] = self.com.to_array();
        let mass = self.mass;
        let [ixx, iyy, izz, ixy, ixz, iyz] = self.inertia;
        [
            [
                ixx + mass * (cy * cy + cz * cz),
                ixy - mass * cx * cy,
                ixz - mass * cx * cz,
                0.0,
                -mass * cz,
                mass * cy,
            ],
            [
                ixy - mass * cx * cy,
                iyy + mass * (cx * cx + cz * cz),
                iyz - mass * cy * cz,
                mass * cz,
                0.0,
                -mass * cx,
            ],
            [
                ixz - mass * cx * cz,
                iyz - mass * cy * cz,
                izz + mass * (cx * cx + cy * cy),
                -mass * cy,
                mass * cx,
                0.0,
            ],
            [0.0, mass * cz, -mass * cy, mass, 0.0, 0.0],
            [-mass * cz, 0.0, mass * cx, 0.0, mass, 0.0],
            [mass * cy, -mass * cx, 0.0, 0.0, 0.0, mass],
        ]
    }

    /// Spatial inertia applied to a six-vector: `I * v`.
    ///
    /// The formula is `h = v_linear + w x c`, `force = m h`, and
    /// `torque = Ic w + m (c x h)`, the efficient form of the CUDA kernel.
    fn apply(&self, vector: [f32; 6]) -> [f32; 6] {
        let [cx, cy, cz] = self.com.to_array();
        let mass = self.mass;
        let [ixx, iyy, izz, ixy, ixz, iyz] = self.inertia;
        let [w0, w1, w2, v0, v1, v2] = vector;
        let h0 = v0 + w1 * cz - w2 * cy;
        let h1 = v1 + w2 * cx - w0 * cz;
        let h2 = v2 + w0 * cy - w1 * cx;
        let iw0 = ixx * w0 + ixy * w1 + ixz * w2;
        let iw1 = ixy * w0 + iyy * w1 + iyz * w2;
        let iw2 = ixz * w0 + iyz * w1 + izz * w2;
        [
            iw0 + mass * (cy * h2 - cz * h1),
            iw1 + mass * (cz * h0 - cx * h2),
            iw2 + mass * (cx * h1 - cy * h0),
            mass * h0,
            mass * h1,
            mass * h2,
        ]
    }

    /// Spatial inertia applied to a motion: `I * v`, a force.
    pub(crate) fn mul_motion(&self, motion: SpatialMotion) -> SpatialForce {
        SpatialForce::from_array(self.apply(motion.to_array()))
    }
}

/// Packed inertia `[ixx, iyy, izz, ixy, ixz, iyz]` as a symmetric matrix.
fn inertia_matrix(inertia: [f32; 6]) -> [[f32; 3]; 3] {
    [
        [inertia[0], inertia[3], inertia[4]],
        [inertia[3], inertia[1], inertia[5]],
        [inertia[4], inertia[5], inertia[2]],
    ]
}

/// Add `mass * (|d|^2 E - d d^T)` to a rotational inertia matrix.
fn add_parallel_axis(matrix: &mut [[f32; 3]; 3], mass: f32, offset: Vec3) {
    let [dx, dy, dz] = offset.to_array();
    let distance = dx * dx + dy * dy + dz * dz;
    let rows = [[dx, dy, dz]; 3];
    let columns = [[dx, dx, dx], [dy, dy, dy], [dz, dz, dz]];
    for (row, values) in matrix.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            let identity = if row == column { 1.0 } else { 0.0 };
            *value += mass * (distance * identity - rows[row][column] * columns[row][column]);
        }
    }
}

/// Gradient of the joint torques with respect to the joint state.
///
/// Every tensor has the shape of the position that produced it: `[..., D]` for
/// `D` active joints.
#[derive(Clone, Debug, PartialEq)]
pub struct InverseDynamicsGradients {
    position: Tensor,
    velocity: Tensor,
    acceleration: Tensor,
}

impl InverseDynamicsGradients {
    /// Gradient with respect to joint position `q`.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Gradient with respect to joint velocity `qd`.
    pub fn velocity(&self) -> &Tensor {
        &self.velocity
    }

    /// Gradient with respect to joint acceleration `qdd`.
    pub fn acceleration(&self) -> &Tensor {
        &self.acceleration
    }
}

/// Reusable per-sample buffers sized for one model tree.
struct Workspace {
    transforms: Vec<Se3>,
    motion: Vec<SpatialMotion>,
    accel: Vec<SpatialMotion>,
    force: Vec<SpatialForce>,
    composite: Vec<Matrix6>,
    force_adjoint: Vec<SpatialMotion>,
    accel_adjoint: Vec<SpatialForce>,
    velocity_adjoint: Vec<SpatialForce>,
    composite_adjoint: Vec<Matrix6>,
    path_links: Vec<usize>,
    path_forces: Vec<SpatialForce>,
    tau: Vec<f32>,
}

impl Workspace {
    fn new(links: usize, dof: usize) -> Self {
        Self {
            transforms: vec![Se3::IDENTITY; links],
            motion: vec![SpatialMotion::ZERO; links],
            accel: vec![SpatialMotion::ZERO; links],
            force: vec![SpatialForce::ZERO; links],
            composite: vec![[[0.0; 6]; 6]; links],
            force_adjoint: vec![SpatialMotion::ZERO; links],
            accel_adjoint: vec![SpatialForce::ZERO; links],
            velocity_adjoint: vec![SpatialForce::ZERO; links],
            composite_adjoint: vec![[[0.0; 6]; 6]; links],
            path_links: vec![0; links],
            path_forces: vec![SpatialForce::ZERO; links],
            tau: vec![0.0; dof],
        }
    }
}

/// Output gradients of one inverse-dynamics sample.
struct InverseDynamicsSampleGradients<'a> {
    q: &'a mut [f32],
    qd: &'a mut [f32],
    qdd: &'a mut [f32],
}

/// CPU inverse dynamics, mass matrix, and reverse-mode gradients of one model.
///
/// The model fixes the tree, joint order, and link order at construction, so
/// every request evaluates the same layout. Mass properties stay mutable:
/// [`Dynamics::set_link_inertia`] replaces one body, and
/// [`Dynamics::attach_payload`] folds a payload into a link and returns the
/// inertia it replaced so the unloaded state can be restored.
#[derive(Clone, Debug)]
pub struct Dynamics {
    model: KinematicsModel,
    links: Vec<LinkSpec>,
    inertias: Vec<LinkInertia>,
    gravity: Vec3,
}

impl Dynamics {
    /// Build the dynamics model of a kinematics model.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::InvalidMass`] for a non-positive or non-finite
    /// link mass and [`DynamicsError::NonFiniteInertia`] for a non-finite
    /// center of mass or inertia.
    pub fn new(model: KinematicsModel) -> Result<Self, DynamicsError> {
        let links: Vec<LinkSpec> = model.links().iter().map(LinkSpec::new).collect();
        debug_assert!(
            links
                .iter()
                .enumerate()
                .all(|(index, link)| link.parent.is_none_or(|parent| parent < index)),
            "model links are in tree order"
        );
        let mut inertias = Vec::with_capacity(links.len());
        for link in model.links() {
            inertias.push(LinkInertia::new(
                &link.name,
                link.mass,
                link.com.to_array(),
                link.inertia,
            )?);
        }
        Ok(Self {
            model,
            links,
            inertias,
            gravity: Vec3::from_array([0.0, 0.0, -9.81]).expect("the default gravity is finite"),
        })
    }

    /// Replace the gravity acceleration of the base frame, in m/s^2.
    ///
    /// The default is `[0, 0, -9.81]`.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::NonFinite`] for a non-finite vector.
    pub fn with_gravity(mut self, gravity: [f32; 3]) -> Result<Self, DynamicsError> {
        self.gravity =
            Vec3::from_array(gravity).map_err(|_| DynamicsError::NonFinite { what: "gravity" })?;
        Ok(self)
    }

    /// Gravity acceleration of the base frame, in m/s^2.
    pub fn gravity(&self) -> [f32; 3] {
        self.gravity.to_array()
    }

    /// The model this instance evaluates.
    pub fn model(&self) -> &KinematicsModel {
        &self.model
    }

    /// Active joint names, in the order of the joint dimension.
    pub fn joint_names(&self) -> &[String] {
        self.model.joint_names()
    }

    /// Number of active joints `D`.
    pub fn dof(&self) -> usize {
        self.model.dof()
    }

    /// Number of links `N` of the model tree.
    pub fn num_links(&self) -> usize {
        self.links.len()
    }

    /// Mass properties of a link, by name.
    pub fn link_inertia(&self, link: &str) -> Option<&LinkInertia> {
        self.model
            .link_index(link)
            .map(|index| &self.inertias[index])
    }

    /// Replace the mass properties of a link.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::UnknownLink`] when the model has no such link.
    pub fn set_link_inertia(
        &mut self,
        link: &str,
        inertia: LinkInertia,
    ) -> Result<(), DynamicsError> {
        let index = self
            .model
            .link_index(link)
            .ok_or_else(|| DynamicsError::UnknownLink {
                link: link.to_owned(),
            })?;
        self.inertias[index] = inertia;
        Ok(())
    }

    /// Fold a payload into a link and return the inertia it replaced.
    ///
    /// The payload is expressed in the link frame, the frame
    /// `planner.attachment_manager.attach_from_scene` fits attached geometry in.
    /// Pass the returned inertia to [`Dynamics::set_link_inertia`] to release
    /// the payload.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::UnknownLink`] for a link the model does not have
    /// and the [`LinkInertia::combine`] errors for an unusable payload.
    pub fn attach_payload(
        &mut self,
        link: &str,
        payload: &LinkInertia,
    ) -> Result<LinkInertia, DynamicsError> {
        let index = self
            .model
            .link_index(link)
            .ok_or_else(|| DynamicsError::UnknownLink {
                link: link.to_owned(),
            })?;
        let combined = self.inertias[index].combine(payload)?;
        Ok(std::mem::replace(&mut self.inertias[index], combined))
    }

    /// Joint torques `[..., D]` that realize a joint state's motion.
    ///
    /// The state must carry an acceleration; a missing velocity is treated as
    /// zero. Torques include gravity, Coriolis, and inertial terms.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicsError::MissingAcceleration`] when the state has no
    /// acceleration, [`DynamicsError::NonFinite`] for a non-finite value, the
    /// crate's shape and name errors for a mismatched layout, and
    /// [`DynamicsError::State`] for a coordinate whose sine or cosine overflows.
    pub fn inverse_dynamics(&self, state: &JointState) -> Result<Tensor, DynamicsError> {
        let batch = self.state_samples(state)?;
        let dof = self.dof();
        let samples = batch.batch * batch.horizon;
        let mut workspace = Workspace::new(self.links.len(), dof);
        let mut tau = vec![0.0f32; samples * dof];
        for sample in 0..samples {
            let range = sample * dof..(sample + 1) * dof;
            self.evaluate(
                &batch.position[range.clone()],
                &batch.velocity[range.clone()],
                &batch.acceleration[range.clone()],
                &mut workspace,
            )?;
            tau[range].copy_from_slice(&workspace.tau);
        }
        Ok(Tensor::new(state.position().shape(), tau)?)
    }

    /// Joint-space mass matrix `M(q)` with shape `[..., D, D]`.
    ///
    /// `position` may be `[D]`, `[B, D]`, or `[B, H, D]`; the missing
    /// dimensions are treated as `1`.
    ///
    /// # Errors
    ///
    /// Returns the crate's shape errors for a mismatched layout,
    /// [`DynamicsError::NonFinite`] for a non-finite position, and
    /// [`DynamicsError::State`] for a coordinate whose sine or cosine overflows.
    pub fn mass_matrix(&self, position: &Tensor) -> Result<Tensor, DynamicsError> {
        let (batch, horizon, values) = self.grid(position)?;
        let dof = self.dof();
        let samples = batch * horizon;
        let mut workspace = Workspace::new(self.links.len(), dof);
        let mut matrix = vec![0.0f32; samples * dof * dof];
        for sample in 0..samples {
            self.composite_inertias(&values[sample * dof..(sample + 1) * dof], &mut workspace)?;
            let out = &mut matrix[sample * dof * dof..(sample + 1) * dof * dof];
            self.mass_matrix_rows(&mut workspace, out);
        }
        let mut shape = position.shape().to_vec();
        shape.pop();
        shape.push(dof);
        shape.push(dof);
        Ok(Tensor::new(&shape, matrix)?)
    }

    /// Reverse-mode gradient of the joint torques.
    ///
    /// `grad_torque` is the upstream gradient of a scalar loss with respect to
    /// [`Dynamics::inverse_dynamics`] and must have the state's shape. This is
    /// the CPU form of `rnea_backward_kernel`, covering position, velocity, and
    /// acceleration; external wrenches are not part of this model.
    ///
    /// # Errors
    ///
    /// Returns the [`Dynamics::inverse_dynamics`] errors plus
    /// [`DynamicsError::Shape`] when `grad_torque` does not match the state.
    pub fn inverse_dynamics_gradients(
        &self,
        state: &JointState,
        grad_torque: &Tensor,
    ) -> Result<InverseDynamicsGradients, DynamicsError> {
        let batch = self.state_samples(state)?;
        if grad_torque.shape() != state.position().shape() {
            return Err(ShapeError::Mismatch {
                what: "grad_torque",
                expected: state.position().shape().to_vec(),
                got: grad_torque.shape().to_vec(),
            }
            .into());
        }
        if !grad_torque.is_finite() {
            return Err(DynamicsError::NonFinite {
                what: "grad_torque",
            });
        }
        let dof = self.dof();
        let samples = batch.batch * batch.horizon;
        let mut workspace = Workspace::new(self.links.len(), dof);
        let mut position = vec![0.0f32; samples * dof];
        let mut velocity = vec![0.0f32; samples * dof];
        let mut acceleration = vec![0.0f32; samples * dof];
        for sample in 0..samples {
            let range = sample * dof..(sample + 1) * dof;
            let mut grad_q = vec![0.0f32; dof];
            let mut grad_qd = vec![0.0f32; dof];
            let mut grad_qdd = vec![0.0f32; dof];
            self.inverse_dynamics_gradients_sample(
                &batch.position[range.clone()],
                &batch.velocity[range.clone()],
                &batch.acceleration[range.clone()],
                &grad_torque.data()[range.clone()],
                &mut workspace,
                &mut InverseDynamicsSampleGradients {
                    q: &mut grad_q,
                    qd: &mut grad_qd,
                    qdd: &mut grad_qdd,
                },
            )?;
            position[range.clone()].copy_from_slice(&grad_q);
            velocity[range.clone()].copy_from_slice(&grad_qd);
            acceleration[range].copy_from_slice(&grad_qdd);
        }
        let shape = state.position().shape();
        Ok(InverseDynamicsGradients {
            position: Tensor::new(shape, position)?,
            velocity: Tensor::new(shape, velocity)?,
            acceleration: Tensor::new(shape, acceleration)?,
        })
    }

    /// Reverse-mode gradient of `sum(grad_mass_matrix * M(q))` with respect to `q`.
    ///
    /// `position` is `[..., D]` and `grad_mass_matrix` is `[..., D, D]`; the
    /// upstream matrix need not be symmetric. This is the CPU form of
    /// `crba_backward_kernel`. The result has the position's shape.
    ///
    /// # Errors
    ///
    /// Returns the [`Dynamics::mass_matrix`] errors plus
    /// [`DynamicsError::Shape`] when `grad_mass_matrix` does not match.
    pub fn mass_matrix_gradient(
        &self,
        position: &Tensor,
        grad_mass_matrix: &Tensor,
    ) -> Result<Tensor, DynamicsError> {
        let (batch, horizon, values) = self.grid(position)?;
        let dof = self.dof();
        let mut expected = position.shape().to_vec();
        expected.pop();
        expected.push(dof);
        expected.push(dof);
        if grad_mass_matrix.shape() != expected {
            return Err(ShapeError::Mismatch {
                what: "grad_mass_matrix",
                expected,
                got: grad_mass_matrix.shape().to_vec(),
            }
            .into());
        }
        if !grad_mass_matrix.is_finite() {
            return Err(DynamicsError::NonFinite {
                what: "grad_mass_matrix",
            });
        }
        let samples = batch * horizon;
        let mut workspace = Workspace::new(self.links.len(), dof);
        let mut gradient = vec![0.0f32; samples * dof];
        for sample in 0..samples {
            let mut grad_q = vec![0.0f32; dof];
            self.mass_matrix_gradient_sample(
                &values[sample * dof..(sample + 1) * dof],
                &grad_mass_matrix.data()[sample * dof * dof..(sample + 1) * dof * dof],
                &mut workspace,
                &mut grad_q,
            )?;
            gradient[sample * dof..(sample + 1) * dof].copy_from_slice(&grad_q);
        }
        Ok(Tensor::new(position.shape(), gradient)?)
    }

    /// Gravity used as the base acceleration, `-gravity` in the base frame.
    fn gravity_motion(&self) -> SpatialMotion {
        let [gx, gy, gz] = self.gravity.to_array();
        SpatialMotion::new([0.0; 3], [-gx, -gy, -gz])
    }

    /// Effective generalized coordinate of one link at `q`.
    fn effective_position(&self, spec: &LinkSpec, q: &[f32]) -> f32 {
        match spec.joint {
            Some(joint) => spec.multiplier * q[joint] + spec.offset,
            None => 0.0,
        }
    }

    /// One forward RNEA sample: fills the workspace and writes `workspace.tau`.
    fn evaluate(
        &self,
        q: &[f32],
        qd: &[f32],
        qdd: &[f32],
        workspace: &mut Workspace,
    ) -> Result<(), DynamicsError> {
        workspace.tau.fill(0.0);
        let links = self.links.len();
        let gravity = self.gravity_motion();
        for index in 0..links {
            let spec = &self.links[index];
            let position = self.effective_position(spec, q);
            let local = local_transform(spec, position)?;
            workspace.transforms[index] = local;
            let mut motion = match spec.parent {
                Some(parent) => transform_motion(local, workspace.motion[parent]),
                None => SpatialMotion::ZERO,
            };
            let mut accel = match spec.parent {
                Some(parent) => transform_motion(local, workspace.accel[parent]),
                None => transform_motion(local, gravity),
            };
            if let Some(joint) = spec.joint {
                let axis = motion_axis(spec);
                let velocity = spec.multiplier * qd[joint];
                let acceleration = spec.multiplier * qdd[joint];
                motion = motion.with_component(axis, motion.component(axis) + velocity);
                accel = accel.with_component(axis, accel.component(axis) + acceleration);
                accel = accel + motion_cross(motion, SpatialMotion::axis(axis, velocity));
            }
            workspace.motion[index] = motion;
            workspace.accel[index] = accel;
        }
        for index in 0..links {
            let inertia = &self.inertias[index];
            let inertial = inertia.mul_motion(workspace.accel[index]);
            let momentum = inertia.mul_motion(workspace.motion[index]);
            workspace.force[index] = inertial + force_cross(workspace.motion[index], momentum);
        }
        for index in (0..links).rev() {
            let spec = &self.links[index];
            if let Some(joint) = spec.joint {
                let axis = motion_axis(spec);
                workspace.tau[joint] += spec.multiplier * workspace.force[index].component(axis);
            }
            if let Some(parent) = spec.parent {
                let propagated =
                    transform_force(workspace.transforms[index], workspace.force[index]);
                workspace.force[parent] = workspace.force[parent] + propagated;
            }
        }
        Ok(())
    }

    /// Local transforms and composite inertias of one configuration.
    fn composite_inertias(
        &self,
        q: &[f32],
        workspace: &mut Workspace,
    ) -> Result<(), DynamicsError> {
        let links = self.links.len();
        for index in 0..links {
            let spec = &self.links[index];
            workspace.transforms[index] = local_transform(spec, self.effective_position(spec, q))?;
            workspace.composite[index] = self.inertias[index].spatial_matrix();
        }
        for index in (0..links).rev() {
            if let Some(parent) = self.links[index].parent {
                let child = workspace.composite[index];
                accumulate_transformed_inertia(
                    workspace.transforms[index],
                    &child,
                    &mut workspace.composite[parent],
                );
            }
        }
        Ok(())
    }

    /// Mass-matrix rows from completed composite inertias.
    fn mass_matrix_rows(&self, workspace: &mut Workspace, out: &mut [f32]) {
        out.fill(0.0);
        let links = self.links.len();
        let dof = self.dof();
        for row_link in 0..links {
            let spec = &self.links[row_link];
            let Some(joint) = spec.joint else {
                continue;
            };
            let multiplier = spec.multiplier;
            let axis = motion_axis(spec);
            let column = matrix_column(&workspace.composite[row_link], axis);
            let mut propagated =
                SpatialForce::from_array(std::array::from_fn(|row| multiplier * column[row]));
            out[joint * dof + joint] += multiplier * propagated.component(axis);
            let mut link = row_link;
            while let Some(parent) = self.links[link].parent {
                propagated = transform_force(workspace.transforms[link], propagated);
                link = parent;
                let parent_spec = &self.links[link];
                if let Some(parent_joint) = parent_spec.joint {
                    let contribution =
                        parent_spec.multiplier * propagated.component(motion_axis(parent_spec));
                    out[joint * dof + parent_joint] += contribution;
                    out[parent_joint * dof + joint] += contribution;
                }
            }
        }
    }

    /// One reverse-mode RNEA sample: gradients with respect to `q`, `qd`, `qdd`.
    fn inverse_dynamics_gradients_sample(
        &self,
        q: &[f32],
        qd: &[f32],
        qdd: &[f32],
        grad_torque: &[f32],
        workspace: &mut Workspace,
        grads: &mut InverseDynamicsSampleGradients<'_>,
    ) -> Result<(), DynamicsError> {
        grads.q.fill(0.0);
        grads.qd.fill(0.0);
        grads.qdd.fill(0.0);
        self.evaluate(q, qd, qdd, workspace)?;
        let links = self.links.len();
        let gravity = self.gravity_motion();
        for adjoint in &mut workspace.accel_adjoint {
            *adjoint = SpatialForce::ZERO;
        }
        for adjoint in &mut workspace.velocity_adjoint {
            *adjoint = SpatialForce::ZERO;
        }

        for index in 0..links {
            let spec = &self.links[index];
            let axis = motion_axis(spec);
            let mut force_adjoint = SpatialMotion::ZERO;
            if let Some(joint) = spec.joint {
                force_adjoint =
                    force_adjoint.with_component(axis, spec.multiplier * grad_torque[joint]);
            }
            if let Some(parent) = spec.parent {
                let from_parent =
                    transform_motion(workspace.transforms[index], workspace.force_adjoint[parent]);
                force_adjoint = force_adjoint + from_parent;
                if let Some(joint) = spec.joint {
                    let cross = force_cross(
                        SpatialMotion::axis(axis, spec.multiplier),
                        workspace.force[index],
                    );
                    grads.q[joint] += from_parent.dot(cross);
                }
            }
            workspace.force_adjoint[index] = force_adjoint;
        }

        for index in (0..links).rev() {
            let spec = &self.links[index];
            let axis = motion_axis(spec);
            let inertia = &self.inertias[index];
            let force_adjoint = workspace.force_adjoint[index];
            let accel_adjoint = workspace.accel_adjoint[index] + inertia.mul_motion(force_adjoint);
            let momentum = inertia.mul_motion(workspace.motion[index]);
            let velocity_adjoint = workspace.velocity_adjoint[index]
                - force_cross(force_adjoint, momentum)
                - inertia.mul_motion(motion_cross(workspace.motion[index], force_adjoint));
            workspace.accel_adjoint[index] = accel_adjoint;
            workspace.velocity_adjoint[index] = velocity_adjoint;
            if let Some(joint) = spec.joint {
                grads.qdd[joint] += spec.multiplier * accel_adjoint.component(axis);
                let cross = force_cross(workspace.motion[index], accel_adjoint);
                grads.qd[joint] -= spec.multiplier * cross.component(axis);
                workspace.velocity_adjoint[index] = velocity_adjoint
                    + force_cross(
                        SpatialMotion::axis(axis, spec.multiplier * qd[joint]),
                        accel_adjoint,
                    );
            }
            let velocity_adjoint = workspace.velocity_adjoint[index];
            match spec.parent {
                Some(parent) => {
                    let transform = workspace.transforms[index];
                    workspace.accel_adjoint[parent] =
                        workspace.accel_adjoint[parent] + transform_force(transform, accel_adjoint);
                    workspace.velocity_adjoint[parent] = workspace.velocity_adjoint[parent]
                        + transform_force(transform, velocity_adjoint);
                    if let Some(joint) = spec.joint {
                        let unit = SpatialMotion::axis(axis, 1.0);
                        let parent_accel = transform_motion(transform, workspace.accel[parent]);
                        grads.q[joint] -=
                            spec.multiplier * accel_adjoint.dot(motion_cross(unit, parent_accel));
                        let parent_motion = transform_motion(transform, workspace.motion[parent]);
                        grads.q[joint] -= spec.multiplier
                            * velocity_adjoint.dot(motion_cross(unit, parent_motion));
                    }
                }
                None => {
                    if let Some(joint) = spec.joint {
                        let gravity_accel = transform_motion(workspace.transforms[index], gravity);
                        grads.q[joint] -= spec.multiplier
                            * accel_adjoint
                                .dot(motion_cross(SpatialMotion::axis(axis, 1.0), gravity_accel));
                    }
                }
            }
            if let Some(joint) = spec.joint {
                grads.qd[joint] += spec.multiplier * velocity_adjoint.component(axis);
            }
        }
        Ok(())
    }

    /// One reverse-mode CRBA sample: `dL/dq` from `dL/dM`.
    fn mass_matrix_gradient_sample(
        &self,
        q: &[f32],
        grad_mass_matrix: &[f32],
        workspace: &mut Workspace,
        grad_q: &mut [f32],
    ) -> Result<(), DynamicsError> {
        grad_q.fill(0.0);
        self.composite_inertias(q, workspace)?;
        let links = self.links.len();
        let dof = self.dof();
        for adjoint in &mut workspace.composite_adjoint {
            *adjoint = [[0.0; 6]; 6];
        }
        for row_link in 0..links {
            let row_spec = &self.links[row_link];
            if row_spec.joint.is_none() {
                continue;
            }
            let row_axis = motion_axis(row_spec);
            let row_multiplier = row_spec.multiplier;
            let column = matrix_column(&workspace.composite[row_link], row_axis);
            let mut path_size = 1;
            workspace.path_links[0] = row_link;
            workspace.path_forces[0] =
                SpatialForce::from_array(std::array::from_fn(|row| row_multiplier * column[row]));
            let mut force_link = row_link;
            while let Some(parent) = self.links[force_link].parent {
                workspace.path_forces[path_size] = transform_force(
                    workspace.transforms[force_link],
                    workspace.path_forces[path_size - 1],
                );
                workspace.path_links[path_size] = parent;
                path_size += 1;
                force_link = parent;
            }

            let root_link = workspace.path_links[path_size - 1];
            let mut force_adjoint = SpatialMotion::ZERO;
            let root_spec = &self.links[root_link];
            if root_spec.joint.is_some() {
                let weight = mass_weight(grad_mass_matrix, dof, &self.links, row_link, root_link);
                force_adjoint = force_adjoint
                    .with_component(motion_axis(root_spec), weight * root_spec.multiplier);
            }
            for path_index in (0..path_size.saturating_sub(1)).rev() {
                let child_link = workspace.path_links[path_index];
                let transform = workspace.transforms[child_link];
                let mut child_adjoint = transform_motion(transform, force_adjoint);
                let child_spec = &self.links[child_link];
                if let Some(child_joint) = child_spec.joint {
                    let axis = motion_axis(child_spec);
                    grad_q[child_joint] += child_spec.multiplier
                        * child_adjoint.dot(force_cross(
                            SpatialMotion::axis(axis, 1.0),
                            workspace.path_forces[path_index],
                        ));
                    let weight =
                        mass_weight(grad_mass_matrix, dof, &self.links, row_link, child_link);
                    child_adjoint = child_adjoint.with_component(
                        axis,
                        child_adjoint.component(axis) + weight * child_spec.multiplier,
                    );
                }
                force_adjoint = child_adjoint;
            }
            let adjoint = force_adjoint.to_array();
            let row_composite_adjoint = &mut workspace.composite_adjoint[row_link];
            for (spatial, value) in adjoint.iter().enumerate() {
                row_composite_adjoint[spatial][row_axis] += row_multiplier * value;
            }
        }

        for link in 0..links {
            let Some(parent) = self.links[link].parent else {
                continue;
            };
            let child_matrix = workspace.composite[link];
            let parent_adjoint = workspace.composite_adjoint[parent];
            let mut child_adjoint = workspace.composite_adjoint[link];
            let spec = &self.links[link];
            let motion_index = spec.joint.map(|_| motion_axis(spec));
            let gradient = transform_inertia_gradient(
                workspace.transforms[link],
                &child_matrix,
                &parent_adjoint,
                &mut child_adjoint,
                motion_index,
            );
            if let Some(joint) = spec.joint {
                grad_q[joint] += spec.multiplier * gradient;
            }
            workspace.composite_adjoint[link] = child_adjoint;
        }
        Ok(())
    }

    /// Reduce a joint state to its `[batch, horizon, dof]` slices.
    fn state_samples<'a>(&self, state: &'a JointState) -> Result<StateBatch<'a>, DynamicsError> {
        let (batch, horizon, position) = self.grid(state.position())?;
        if let Some(names) = state.joint_names()
            && names != self.joint_names()
        {
            return Err(TypeError::value(
                "joint names",
                format!(
                    "inverse dynamics needs the model joint order {:?}, got {names:?}",
                    self.joint_names()
                ),
            )
            .into());
        }
        let velocity = match state.velocity() {
            Some(velocity) => {
                if !velocity.is_finite() {
                    return Err(DynamicsError::NonFinite {
                        what: "joint velocity",
                    });
                }
                Cow::Borrowed(velocity.data())
            }
            None => Cow::Owned(vec![0.0f32; position.len()]),
        };
        let acceleration = state
            .acceleration()
            .ok_or(DynamicsError::MissingAcceleration)?;
        if !acceleration.is_finite() {
            return Err(DynamicsError::NonFinite {
                what: "joint acceleration",
            });
        }
        Ok(StateBatch {
            batch,
            horizon,
            position,
            velocity,
            acceleration: acceleration.data(),
        })
    }

    /// Reduce a position tensor to its `[batch, horizon, dof]` slice.
    fn grid<'a>(&self, tensor: &'a Tensor) -> Result<(usize, usize, &'a [f32]), DynamicsError> {
        let shape = tensor.shape();
        if shape.is_empty() || shape.len() > 3 {
            return Err(ShapeError::Rank {
                what: "joint position",
                expected: 3,
                got: shape.to_vec(),
            }
            .into());
        }
        let dof = self.dof();
        let joint_dimension = shape[shape.len() - 1];
        if joint_dimension != dof {
            return Err(ShapeError::LastDimension {
                what: "joint position",
                expected: dof,
                got: joint_dimension,
            }
            .into());
        }
        if shape.contains(&0) {
            return Err(ShapeError::EmptyDimension {
                what: "joint position",
                shape: shape.to_vec(),
            }
            .into());
        }
        if !tensor.is_finite() {
            return Err(DynamicsError::NonFinite {
                what: "joint position",
            });
        }
        let (batch, horizon) = match shape.len() {
            1 => (1, 1),
            2 => (shape[0], 1),
            _ => (shape[0], shape[1]),
        };
        Ok((batch, horizon, tensor.data()))
    }
}

/// One state reduced to flat sample slices.
struct StateBatch<'a> {
    batch: usize,
    horizon: usize,
    position: &'a [f32],
    velocity: Cow<'a, [f32]>,
    acceleration: &'a [f32],
}

/// Motion-subspace component of a link: angular `0..3`, linear `3..6`.
fn motion_axis(spec: &LinkSpec) -> usize {
    spec.axis + if spec.prismatic { 3 } else { 0 }
}

/// Upstream weight of one physical mass-matrix contribution.
///
/// CRBA writes each off-diagonal contribution to both symmetric entries, and a
/// mimic link can map both ends of a contribution to the same joint, in which
/// case the diagonal receives it twice.
fn mass_weight(
    grad_mass_matrix: &[f32],
    dof: usize,
    links: &[LinkSpec],
    row_link: usize,
    current_link: usize,
) -> f32 {
    let Some(row_joint) = links[row_link].joint else {
        return 0.0;
    };
    let Some(current_joint) = links[current_link].joint else {
        return 0.0;
    };
    if current_link == row_link {
        return grad_mass_matrix[row_joint * dof + row_joint];
    }
    if current_joint == row_joint {
        return 2.0 * grad_mass_matrix[row_joint * dof + row_joint];
    }
    grad_mass_matrix[row_joint * dof + current_joint]
        + grad_mass_matrix[current_joint * dof + row_joint]
}

/// Reverse `parent += X^T child X` for one tree edge.
///
/// Returns the derivative with respect to the edge's effective coordinate and
/// accumulates the child-inertia adjoint. The transform derivatives use the same
/// cross-product identities as the RNEA adjoint.
fn transform_inertia_gradient(
    transform: Se3,
    child: &Matrix6,
    parent_adjoint: &Matrix6,
    child_adjoint: &mut Matrix6,
    motion_index: Option<usize>,
) -> f32 {
    let mut gradient = 0.0f32;
    for column in 0..6 {
        let motion = transform_motion(transform, SpatialMotion::axis(column, 1.0));
        let child_motion = motion.to_array();
        let child_force = matrix_times_vector(child, &child_motion);
        let parent_column = SpatialMotion::from_array(matrix_column(parent_adjoint, column));
        let force_adjoint = transform_motion(transform, parent_column);
        let force_adjoint_values = force_adjoint.to_array();
        if let Some(index) = motion_index {
            gradient += force_adjoint.dot(force_cross(
                SpatialMotion::axis(index, 1.0),
                SpatialForce::from_array(child_force),
            ));
            let motion_adjoint: [f32; 6] = std::array::from_fn(|component| {
                (0..6)
                    .map(|row| child[row][component] * force_adjoint_values[row])
                    .sum()
            });
            gradient -= SpatialForce::from_array(motion_adjoint)
                .dot(motion_cross(SpatialMotion::axis(index, 1.0), motion));
        }
        for (row, value) in force_adjoint_values.iter().enumerate() {
            for (child_column, motion_value) in child_motion.iter().enumerate() {
                child_adjoint[row][child_column] += value * motion_value;
            }
        }
    }
    gradient
}
