// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attachment of grasped objects to robot links.
//!
//! [`AttachmentManager`] ports `curobo/_src/collision/attachment_manager.py` and
//! the attachment runtime of `cpp_runtime/robot/src/attachment_runtime.cpp`
//! without a GPU copy of the robot model:
//!
//! * it owns the collision spheres of every model link, split into the nominal
//!   spheres the model was built with and the current spheres a query sees;
//! * [`AttachmentManager::attach`] maps an object's fitted spheres from the
//!   object frame into the target link frame and installs them in that link's
//!   preallocated slots, disabling unused slots with a `-100` radius, the C++
//!   `LinkSphereAttachment` contract;
//! * [`AttachmentManager::attach_from_scene`] additionally fits the spheres from
//!   scene obstacles and disables their world copies, mirroring
//!   `attach_from_scene` in Python;
//! * [`AttachmentManager::detach`] restores the nominal spheres, the nominal
//!   inertial properties, and the world obstacles, and is a documented no-op
//!   when nothing is attached;
//! * [`AttachmentManager::attach_payload_inertial`] combines the link's inertial
//!   properties with a payload's, the `update_link_inertial` contract in
//!   `AGENTS.md`.
//!
//! The manager never constructs, rebuilds, or warms up a planner or a kinematic
//! model: it edits the collision spheres and inertials of the one model the
//! caller already owns, and it never changes the model's locked-joint values.
//! The caller transforms the current link spheres with FK for the request it is
//! serving, exactly as the planner does for every link.

use std::collections::BTreeMap;

use curobo_model::KinematicsModel;
use curobo_types::{Se3, Vec3};

use crate::error::SceneError;
use crate::mesh::TriangleMesh;
use crate::scene::Scene;
use crate::sphere_fit::{SphereFitConfig, SphereFitError, SphereFitResult, fit_spheres_to_mesh};
use crate::storage::{ObstacleHandle, ObstacleType};

/// Radius written to an unused or restored attachment slot.
///
/// A negative radius marks a sphere inactive in the collision queries, matching
/// the `-100.0F` the C++ attachment runtime writes and the padding the model
/// builder reserves with `extra_collision_spheres`.
pub const INACTIVE_SPHERE_RADIUS: f32 = -100.0;

/// Mass, center of mass, and inertia of one link or payload.
///
/// `inertia` is the rotational inertia about `center_of_mass` in the frame the
/// struct is expressed in, as the symmetric six-term vector
/// `[ixx, iyy, izz, ixy, ixz, iyz]` of `LinkInertialUpdate` in
/// `cpp_runtime/robot/include/curobo_robot_runtime/inertial.h`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkInertial {
    /// Mass in kilograms.
    pub mass: f32,
    /// Center of mass in meters.
    pub center_of_mass: Vec3,
    /// Inertia about the center of mass, `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
}

/// Failure while attaching, detaching, or combining attachment inertials.
#[derive(Debug, thiserror::Error)]
pub enum AttachmentError {
    /// The named link is not part of the robot model.
    #[error("link {link:?} is not part of the robot model")]
    UnknownLink {
        /// Link name supplied by the caller.
        link: String,
    },
    /// The attachment needs more spheres than the link's preallocated slots.
    #[error(
        "link {link:?} has {capacity} collision-sphere slots but the attachment needs {requested}"
    )]
    InsufficientSlots {
        /// Link name supplied by the caller.
        link: String,
        /// Slots the link was built with.
        capacity: usize,
        /// Spheres the attachment needs.
        requested: usize,
    },
    /// The attachment carries no spheres.
    #[error("an attachment must contain at least one sphere")]
    NoSpheres,
    /// One sphere center has a NaN or infinite component.
    #[error("attachment sphere {index} has a non-finite center")]
    NonFiniteSphere {
        /// Position of the sphere in the caller's list.
        index: usize,
    },
    /// One sphere radius is not finite and positive.
    #[error("attachment sphere {index} has radius {radius}; radii must be finite and positive")]
    InvalidRadius {
        /// Position of the sphere in the caller's list.
        index: usize,
        /// Offending radius, in meters.
        radius: f32,
    },
    /// The obstacle category cannot be converted to a fitting mesh.
    #[error("obstacle category {kind:?} cannot be attached; use a cuboid or a mesh")]
    UnsupportedObstacle {
        /// Category of the rejected obstacle.
        kind: ObstacleType,
    },
    /// The inertial payload is not physically valid.
    #[error("inertial field {field} is invalid: {value}")]
    InvalidInertial {
        /// Name of the offending field.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A payload inertial was requested for a link with no active attachment.
    #[error("link {link:?} has no active attachment to update")]
    NotAttached {
        /// Link name supplied by the caller.
        link: String,
    },
    /// The sphere fit failed.
    #[error(transparent)]
    SphereFit(#[from] SphereFitError),
    /// The scene lookup or mutation failed.
    #[error(transparent)]
    Scene(#[from] SceneError),
    /// The combined obstacle mesh could not be built.
    #[error(transparent)]
    Mesh(#[from] crate::error::MeshError),
}

/// What one [`AttachmentManager::detach`] call restored.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetachOutcome {
    /// Link that was detached, or `None` when nothing was attached.
    pub link: Option<String>,
    /// World obstacles re-enabled in the scene, in the order they were
    /// disabled. Their handles and geometry were never removed.
    pub restored_objects: Vec<ObstacleHandle>,
}

impl DetachOutcome {
    /// Whether the call changed any state.
    pub fn is_noop(&self) -> bool {
        self.link.is_none()
    }
}

/// Collision spheres and inertials of every model link, with an attachment slot
/// per link.
///
/// One manager serves every attachment state of one model. Attaching edits the
/// link's existing sphere slots and disabling a world obstacle edits its scene
/// entry, so no planner, model, or fixed tensor layout is rebuilt, matching the
/// construct-once contract in `AGENTS.md`.
pub struct AttachmentManager {
    links: Vec<LinkState>,
    index: BTreeMap<String, usize>,
    attachments: BTreeMap<String, AttachmentRecord>,
    last_attached: Option<String>,
}

struct LinkState {
    name: String,
    nominal_spheres: Vec<curobo_model::CollisionSphere>,
    current_spheres: Vec<curobo_model::CollisionSphere>,
    nominal_inertial: LinkInertial,
}

#[derive(Default)]
struct AttachmentRecord {
    disabled_objects: Vec<ObstacleHandle>,
    attached_inertial: Option<LinkInertial>,
}

impl AttachmentManager {
    /// Build the manager from the collision spheres and inertials of `model`.
    ///
    /// Every model link gets an entry, so a link with no sphere slots reports
    /// [`AttachmentError::InsufficientSlots`] rather than
    /// [`AttachmentError::UnknownLink`]. A link's capacity is the number of
    /// spheres the model was built with, including the padding spheres
    /// `extra_collision_spheres` reserves.
    pub fn from_model(model: &KinematicsModel) -> Self {
        let links = model
            .links()
            .iter()
            .enumerate()
            .map(|(index, link)| {
                let nominal_spheres: Vec<curobo_model::CollisionSphere> = model
                    .spheres()
                    .iter()
                    .filter(|sphere| sphere.link == index)
                    .map(|sphere| curobo_model::CollisionSphere {
                        center: sphere.center,
                        radius: sphere.radius,
                    })
                    .collect();
                LinkState {
                    name: link.name.clone(),
                    current_spheres: nominal_spheres.clone(),
                    nominal_spheres,
                    nominal_inertial: LinkInertial {
                        mass: link.mass,
                        center_of_mass: link.com,
                        inertia: link.inertia,
                    },
                }
            })
            .collect::<Vec<_>>();
        let index = links
            .iter()
            .enumerate()
            .map(|(position, link)| (link.name.clone(), position))
            .collect();
        Self {
            links,
            index,
            attachments: BTreeMap::new(),
            last_attached: None,
        }
    }

    /// Number of collision-sphere slots the link was built with.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link.
    pub fn link_capacity(&self, link: &str) -> Result<usize, AttachmentError> {
        Ok(self.link(link)?.nominal_spheres.len())
    }

    /// The collision spheres a query must use for this link, in the link frame.
    ///
    /// Before an attachment these are the model's nominal spheres; after one
    /// they are the installed payload spheres plus inactive padding.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link.
    pub fn link_spheres(
        &self,
        link: &str,
    ) -> Result<&[curobo_model::CollisionSphere], AttachmentError> {
        Ok(&self.link(link)?.current_spheres)
    }

    /// The model's original spheres for this link, in the link frame.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link.
    pub fn nominal_spheres(
        &self,
        link: &str,
    ) -> Result<&[curobo_model::CollisionSphere], AttachmentError> {
        Ok(&self.link(link)?.nominal_spheres)
    }

    /// Whether `link` currently carries an attachment or payload inertial.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link.
    pub fn is_attached(&self, link: &str) -> Result<bool, AttachmentError> {
        self.link(link)?;
        Ok(self.attachments.contains_key(link))
    }

    /// Link of the most recent attachment, or `None`.
    pub fn attached_link(&self) -> Option<&str> {
        self.last_attached.as_deref()
    }

    /// Current inertial properties of a link: the payload combination after
    /// [`AttachmentManager::attach_payload_inertial`], else the model's values.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link.
    pub fn link_inertial(&self, link: &str) -> Result<LinkInertial, AttachmentError> {
        let state = self.link(link)?;
        Ok(self
            .attachments
            .get(link)
            .and_then(|record| record.attached_inertial)
            .unwrap_or(state.nominal_inertial))
    }

    /// Install `spheres` in the link's collision-sphere slots.
    ///
    /// The spheres are expressed in the object frame; `object_in_link` maps that
    /// frame into the target link frame, so the stored spheres are the ones FK
    /// transforms to the world for a query. Slots beyond `spheres.len()` are
    /// disabled with [`INACTIVE_SPHERE_RADIUS`]. Attaching replaces the link's
    /// collision geometry until [`AttachmentManager::detach`]; use a link whose
    /// slots were reserved for attachments, such as the `attached_object` link
    /// of the cuRobo robot configurations.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for an unknown link,
    /// [`AttachmentError::NoSpheres`] for an empty attachment,
    /// [`AttachmentError::NonFiniteSphere`] or
    /// [`AttachmentError::InvalidRadius`] for invalid geometry, and
    /// [`AttachmentError::InsufficientSlots`] when the attachment needs more
    /// slots than the link has.
    pub fn attach(
        &mut self,
        link: &str,
        spheres: &[curobo_model::CollisionSphere],
        object_in_link: Se3,
    ) -> Result<usize, AttachmentError> {
        let position = self.position(link)?;
        self.install(position, spheres, object_in_link)
    }

    /// Fit the named scene obstacles, install them in `link`, and disable their
    /// world copies.
    ///
    /// The obstacles are combined in the scene's world frame and fitted there,
    /// so `object_in_link` must map the world frame into `link` (that is, the
    /// link pose inverse). Their world entries stay allocated with their handles
    /// and geometry, and only stop taking part in the collision queries; a later
    /// [`AttachmentManager::detach`] re-enables them. An existing attachment on
    /// the same link is detached first, so its world obstacles are re-enabled
    /// before the new fit is installed.
    ///
    /// # Errors
    ///
    /// Returns the [`AttachmentManager::attach`] errors, the
    /// [`AttachmentError::UnsupportedObstacle`] error for a scene category with
    /// no triangle mesh, and the [`SphereFitError`] of the fit.
    pub fn attach_from_scene(
        &mut self,
        scene: &mut Scene,
        link: &str,
        handles: &[ObstacleHandle],
        config: SphereFitConfig,
        object_in_link: Se3,
    ) -> Result<SphereFitResult, AttachmentError> {
        let position = self.position(link)?;
        if handles.is_empty() {
            return Err(AttachmentError::NoSpheres);
        }
        let mesh = combined_mesh(scene, handles)?;
        let fitted = fit_spheres_to_mesh(&mesh, config)?;
        self.detach(scene, Some(link))?;
        self.install(position, &fitted.spheres, object_in_link)?;
        let record = self.attachments.entry(link.to_string()).or_default();
        for handle in handles {
            scene.set_obstacle_enabled(*handle, false)?;
            record.disabled_objects.push(*handle);
        }
        Ok(fitted)
    }

    /// Restore a link's nominal spheres and inertial, and re-enable the world
    /// obstacles its attachment disabled.
    ///
    /// `link` defaults to the most recent attachment. Detaching a link with no
    /// active attachment, or calling detach again after a detach, is a typed
    /// no-op: it returns an empty [`DetachOutcome`], leaves every sphere and
    /// inertial unchanged, and never panics. An unknown explicit `link` name is
    /// still [`AttachmentError::UnknownLink`].
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for an unknown explicit link and
    /// the [`SceneError`] of re-enabling a disabled obstacle.
    pub fn detach(
        &mut self,
        scene: &mut Scene,
        link: Option<&str>,
    ) -> Result<DetachOutcome, AttachmentError> {
        let position = match link {
            Some(name) => Some(self.position(name)?),
            None => self
                .last_attached
                .as_deref()
                .and_then(|name| self.index.get(name).copied()),
        };
        let Some(position) = position else {
            return Ok(DetachOutcome::default());
        };
        let name = self.links[position].name.clone();
        if !self.attachments.contains_key(&name) {
            return Ok(DetachOutcome::default());
        }
        let nominal = self.links[position].nominal_spheres.clone();
        self.links[position].current_spheres = nominal;
        let mut restored_objects = Vec::new();
        if let Some(record) = self.attachments.remove(&name) {
            for handle in record.disabled_objects {
                scene.set_obstacle_enabled(handle, true)?;
                restored_objects.push(handle);
            }
        }
        self.last_attached = None;
        Ok(DetachOutcome {
            link: Some(name),
            restored_objects,
        })
    }

    /// Combine the link's nominal inertial properties with a payload's and store
    /// the result as the link's current inertial.
    ///
    /// The payload inertial is expressed in the object frame and the result in
    /// the link frame: its center of mass is moved by `object_in_link`, its
    /// inertia tensor is rotated into the link frame, the two masses and
    /// parallel-axis terms are combined about the combined center of mass, and
    /// the combined tensor is about that combined center. This is the
    /// "combine the link and payload inertials before updating" step of
    /// `AGENTS.md`; the returned value is what an effort check uses, and a later
    /// detach restores the model's values.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for an unknown link,
    /// [`AttachmentError::NotAttached`] when the link has no active attachment,
    /// and [`AttachmentError::InvalidInertial`] for a negative or non-finite
    /// mass, a non-finite inertia term, or a combined mass of zero.
    pub fn attach_payload_inertial(
        &mut self,
        link: &str,
        payload: LinkInertial,
        object_in_link: Se3,
    ) -> Result<LinkInertial, AttachmentError> {
        let position = self.position(link)?;
        validate_inertial("payload mass", payload)?;
        let nominal = self.links[position].nominal_inertial;
        let record =
            self.attachments
                .get_mut(link)
                .ok_or_else(|| AttachmentError::NotAttached {
                    link: link.to_string(),
                })?;
        let combined = combine_inertials(nominal, payload, object_in_link)?;
        record.attached_inertial = Some(combined);
        Ok(combined)
    }

    fn position(&self, link: &str) -> Result<usize, AttachmentError> {
        self.index
            .get(link)
            .copied()
            .ok_or_else(|| AttachmentError::UnknownLink {
                link: link.to_string(),
            })
    }

    fn link(&self, link: &str) -> Result<&LinkState, AttachmentError> {
        Ok(&self.links[self.position(link)?])
    }

    fn install(
        &mut self,
        position: usize,
        spheres: &[curobo_model::CollisionSphere],
        object_in_link: Se3,
    ) -> Result<usize, AttachmentError> {
        if spheres.is_empty() {
            return Err(AttachmentError::NoSpheres);
        }
        for (sphere_index, sphere) in spheres.iter().enumerate() {
            if sphere.center.iter().any(|value| !value.is_finite()) {
                return Err(AttachmentError::NonFiniteSphere {
                    index: sphere_index,
                });
            }
            if !sphere.radius.is_finite() || sphere.radius <= 0.0 {
                return Err(AttachmentError::InvalidRadius {
                    index: sphere_index,
                    radius: sphere.radius,
                });
            }
        }
        let state = &mut self.links[position];
        let capacity = state.nominal_spheres.len();
        if spheres.len() > capacity {
            return Err(AttachmentError::InsufficientSlots {
                link: state.name.clone(),
                capacity,
                requested: spheres.len(),
            });
        }
        let mut current: Vec<curobo_model::CollisionSphere> = spheres
            .iter()
            .map(|sphere| curobo_model::CollisionSphere {
                center: object_in_link
                    .transform_point(
                        Vec3::from_array(sphere.center).expect("the sphere center is finite"),
                    )
                    .to_array(),
                radius: sphere.radius,
            })
            .collect();
        current.resize(
            capacity,
            curobo_model::CollisionSphere {
                center: [0.0, 0.0, 0.0],
                radius: INACTIVE_SPHERE_RADIUS,
            },
        );
        state.current_spheres = current;
        let name = state.name.clone();
        self.attachments.entry(name.clone()).or_default();
        self.last_attached = Some(name);
        Ok(spheres.len())
    }
}

fn validate_inertial(
    mass_field: &'static str,
    inertial: LinkInertial,
) -> Result<(), AttachmentError> {
    if !inertial.mass.is_finite() || inertial.mass < 0.0 {
        return Err(AttachmentError::InvalidInertial {
            field: mass_field,
            value: inertial.mass,
        });
    }
    for (axis, value) in inertial.inertia.iter().enumerate() {
        if !value.is_finite() {
            return Err(AttachmentError::InvalidInertial {
                field: "inertia",
                value: inertial.inertia[axis],
            });
        }
    }
    Ok(())
}

/// Combine link and payload inertials about the combined center of mass.
fn combine_inertials(
    link: LinkInertial,
    payload: LinkInertial,
    object_in_link: Se3,
) -> Result<LinkInertial, AttachmentError> {
    validate_inertial("link mass", link)?;
    let payload_com = object_in_link.transform_point(payload.center_of_mass);
    let payload_inertia = rotate_inertia(object_in_link.rotation().to_rows(), payload.inertia);
    let mut inertia = [0.0f32; 6];
    for (combined, (link_term, payload_term)) in inertia
        .iter_mut()
        .zip(link.inertia.iter().zip(payload_inertia.iter()))
    {
        *combined = link_term + payload_term;
    }
    let total_mass = link.mass + payload.mass;
    if total_mass <= 0.0 || !total_mass.is_finite() {
        return Err(AttachmentError::InvalidInertial {
            field: "combined mass",
            value: total_mass,
        });
    }
    let center_of_mass =
        (link.center_of_mass * link.mass + payload_com * payload.mass) * (1.0 / total_mass);
    add_parallel_axis(
        &mut inertia,
        link.mass,
        center_of_mass - link.center_of_mass,
    );
    add_parallel_axis(&mut inertia, payload.mass, center_of_mass - payload_com);
    for value in &inertia {
        if !value.is_finite() {
            return Err(AttachmentError::InvalidInertial {
                field: "combined inertia",
                value: *value,
            });
        }
    }
    Ok(LinkInertial {
        mass: total_mass,
        center_of_mass,
        inertia,
    })
}

/// Rotate a symmetric inertia tensor: `R * I * R^T`.
fn rotate_inertia(rows: [[f32; 3]; 3], inertia: [f32; 6]) -> [f32; 6] {
    let matrix = [
        [inertia[0], inertia[3], inertia[4]],
        [inertia[3], inertia[1], inertia[5]],
        [inertia[4], inertia[5], inertia[2]],
    ];
    let mut rotated = [[0.0f32; 3]; 3];
    for (row, rotated_row) in rotated.iter_mut().enumerate() {
        for (column, value) in rotated_row.iter_mut().enumerate() {
            *value = rows[row][0] * matrix[0][column]
                + rows[row][1] * matrix[1][column]
                + rows[row][2] * matrix[2][column];
        }
    }
    let mut result = [[0.0f32; 3]; 3];
    for (row, result_row) in result.iter_mut().enumerate() {
        for (column, value) in result_row.iter_mut().enumerate() {
            *value = rotated[row][0] * rows[column][0]
                + rotated[row][1] * rows[column][1]
                + rotated[row][2] * rows[column][2];
        }
    }
    [
        result[0][0],
        result[1][1],
        result[2][2],
        result[0][1],
        result[0][2],
        result[1][2],
    ]
}

/// Add the parallel-axis term of `mass` at `offset` to a symmetric tensor.
fn add_parallel_axis(inertia: &mut [f32; 6], mass: f32, offset: Vec3) {
    if mass == 0.0 {
        return;
    }
    let [x, y, z] = offset.to_array();
    inertia[0] += mass * (y * y + z * z);
    inertia[1] += mass * (x * x + z * z);
    inertia[2] += mass * (x * x + y * y);
    inertia[3] -= mass * x * y;
    inertia[4] -= mass * x * z;
    inertia[5] -= mass * y * z;
}

/// Combine the selected scene obstacles into one world-frame triangle mesh.
fn combined_mesh(
    scene: &Scene,
    handles: &[ObstacleHandle],
) -> Result<TriangleMesh, AttachmentError> {
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for handle in handles {
        let (mesh_vertices, mesh_triangles) = match handle.obstacle_type() {
            ObstacleType::Cuboid => {
                let cuboid = scene.cuboid(*handle)?;
                cuboid_mesh(cuboid)
            }
            ObstacleType::Mesh => {
                let obstacle = scene.mesh(*handle)?;
                transformed_mesh(&obstacle.mesh, obstacle.pose)
            }
            kind => return Err(AttachmentError::UnsupportedObstacle { kind }),
        };
        let offset = vertices.len() as u32;
        vertices.extend(mesh_vertices);
        for triangle in mesh_triangles {
            triangles.push([
                triangle[0] + offset,
                triangle[1] + offset,
                triangle[2] + offset,
            ]);
        }
    }
    Ok(TriangleMesh::from_triangles(vertices, triangles)?)
}

/// World-frame corners and triangles of a cuboid.
fn cuboid_mesh(cuboid: &crate::primitive::Cuboid) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let half = [
        cuboid.dimensions[0] * 0.5,
        cuboid.dimensions[1] * 0.5,
        cuboid.dimensions[2] * 0.5,
    ];
    let corners = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let vertices = corners
        .iter()
        .map(|corner| {
            cuboid.pose.transform_point(
                Vec3::from_array([
                    corner[0] * half[0],
                    corner[1] * half[1],
                    corner[2] * half[2],
                ])
                .expect("a validated cuboid has finite corners"),
            )
        })
        .collect();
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
    (vertices, triangles)
}

/// World-frame copies of a mesh obstacle's triangles.
fn transformed_mesh(mesh: &TriangleMesh, pose: Se3) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let count = mesh.triangle_count();
    let mut vertices = Vec::with_capacity(count * 3);
    let mut triangles = Vec::with_capacity(count);
    for index in 0..count {
        let corners = mesh.triangle(index).expect("a triangle index is in range");
        for corner in corners {
            vertices.push(pose.transform_point(corner));
        }
        let base = (index * 3) as u32;
        triangles.push([base, base + 1, base + 2]);
    }
    (vertices, triangles)
}
