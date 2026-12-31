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
//!   scene obstacles in the first obstacle's frame and disables their world
//!   copies, mirroring `attach_from_scene` in Python, and
//!   [`AttachmentManager::attach_from_scene_multi`] fits one group once in
//!   environment 0 and installs the same spheres at each environment's own
//!   world pose;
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
use crate::scene::{MultiEnvScene, Scene};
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
///
/// `Clone` and `PartialEq` let a caller keep an attachment failure as a value
/// (the collision cost error stores it rather than rendering it); every wrapped
/// error type supports them. `Eq` is absent because the sphere and inertial
/// variants carry `f32` values.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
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
    /// The same obstacle appears more than once in one attachment group.
    ///
    /// A repeated obstacle would contribute its geometry twice and the world
    /// copy could be disabled twice, so the request is rejected before any
    /// state changes.
    #[error("obstacle {handle:?} is listed more than once in the attachment group")]
    DuplicateObstacle {
        /// Handle the request repeated.
        handle: ObstacleHandle,
    },
    /// A multi-environment attachment request does not cover every environment.
    #[error(
        "multi-environment attachment for link {link:?} received {given} group(s) for \
         {num_envs} environment(s)"
    )]
    EnvironmentMismatch {
        /// Link the attachment targets.
        link: String,
        /// Number of handle groups or offsets supplied.
        given: usize,
        /// Number of environments in the scene.
        num_envs: usize,
    },
    /// An environment index is outside the attachment's per-environment sets.
    #[error(
        "attachment environment {env} is outside the {num_envs} environment(s) of link {link:?}"
    )]
    UnknownEnvironment {
        /// Link whose environment sets were addressed.
        link: String,
        /// Environment index supplied by the caller.
        env: usize,
        /// Number of environments the attachment covers.
        num_envs: usize,
    },
    /// A multi-environment attachment was released through the single-scene API.
    #[error(
        "link {link:?} carries a multi-environment attachment; release it with \
         AttachmentManager::detach_multi"
    )]
    MultiEnvAttachment {
        /// Link that carries the attachment.
        link: String,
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
    /// The combined attachment mesh exceeds the `u32` vertex index range.
    ///
    /// [`TriangleMesh`] stores vertex indices as `u32`, so a combined group needs
    /// at most 4,294,967,296 vertices (`u32::MAX` is the largest index), and one
    /// obstacle needs at most 1,431,655,765 triangles because each triangle
    /// consumes three indices. Beyond that the index arithmetic is reported here
    /// instead of truncating.
    #[error("attachment mesh vertex index {position} exceeds the {maximum}-vertex u32 index range")]
    VertexIndexOverflow {
        /// Index needed by the combined mesh.
        position: usize,
        /// Largest addressable index.
        maximum: usize,
    },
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
    /// Per-environment installed spheres after a multi-environment attachment;
    /// `None` for a single-scene attachment, whose `current_spheres` serve every
    /// query. Environment 0's set is kept in `current_spheres` as well.
    env_spheres: Option<Vec<Vec<curobo_model::CollisionSphere>>>,
    nominal_inertial: LinkInertial,
}

#[derive(Default)]
struct AttachmentRecord {
    disabled_objects: Vec<DisabledObject>,
    attached_inertial: Option<LinkInertial>,
}

/// One world obstacle disabled by an attachment.
///
/// `env` is `None` for a single-scene attachment, and the environment index for
/// a [`AttachmentManager::attach_from_scene_multi`] attachment, so a release
/// path re-enables the handle in the sole scene that can resolve it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DisabledObject {
    env: Option<usize>,
    handle: ObstacleHandle,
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
                    env_spheres: None,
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
    /// **A multi-environment attachment makes this accessor environment-blind.**
    /// It reports environment 0's set, which is also what
    /// `link_spheres_multi(link, 0)` returns. Whenever the link may carry an
    /// attachment created by [`AttachmentManager::attach_from_scene_multi`],
    /// pass the environment index your query is serving to
    /// [`AttachmentManager::link_spheres_multi`] instead, including when that
    /// index is `0`; environment 0's world pose in one environment is not
    /// another environment's. The accessor stays valid, and deliberately does
    /// not assert, for single-scene use, where one set serves every query.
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

    /// The collision spheres one environment's query must use, in the link
    /// frame.
    ///
    /// A multi-environment attachment installs a per-environment set, because
    /// the same link at the same joint configuration still grasps an object that
    /// sits at a different world pose in each environment. A single-scene
    /// attachment has one set, which `env == 0` returns.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for a name that is not a model
    /// link and [`AttachmentError::UnknownEnvironment`] for an environment index
    /// outside the installed sets.
    pub fn link_spheres_multi(
        &self,
        link: &str,
        env: usize,
    ) -> Result<&[curobo_model::CollisionSphere], AttachmentError> {
        let state = self.link(link)?;
        match &state.env_spheres {
            Some(sets) => sets.get(env).map(Vec::as_slice).ok_or_else(|| {
                AttachmentError::UnknownEnvironment {
                    link: link.to_string(),
                    env,
                    num_envs: sets.len(),
                }
            }),
            None if env == 0 => Ok(&state.current_spheres),
            None => Err(AttachmentError::UnknownEnvironment {
                link: link.to_string(),
                env,
                num_envs: 1,
            }),
        }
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
    /// The group is fitted in the frame of its *first* obstacle, as the Python
    /// `_obstacles_to_trimesh` does: a mesh contributes its own vertices, a
    /// cuboid its corners in its own local frame, and every later obstacle is
    /// expressed in that frame with `first_pose.inverse().compose(handle_pose)`,
    /// so a mixed cuboid and mesh group is combined rigidly.
    ///
    /// The returned [`SphereFitResult`] is therefore in that obstacle frame, and
    /// the fit follows the obstacle's *current* pose: a pose changed by
    /// [`Scene::update_pose`] places the installed spheres at its new world
    /// position, exactly as Python `attach_from_scene` defaults
    /// `world_objects_pose_offset` to the first obstacle's scene pose. To fit
    /// against a fixed pose instead, use
    /// [`AttachmentManager::attach_from_scene_with_offset`].
    ///
    /// `object_in_link` maps the world frame into `link`, so a fitted center
    /// lands at `object_in_link(first_pose(center))` in the link frame. The
    /// obstacles' world entries stay allocated with their handles and geometry,
    /// and only stop taking part in the collision queries; a later
    /// [`AttachmentManager::detach`] re-enables them. An existing attachment on
    /// the same link is detached first, so its world obstacles are re-enabled
    /// before the new fit is installed.
    ///
    /// The Python sibling of this fit also keeps the sphere batch dimension when
    /// a single sphere is fitted (#764, reshaping the transformed centers to
    /// `[n, 3]`); spheres are a `Vec` here, so that shape regression has no
    /// analogue in this port.
    ///
    /// # Errors
    ///
    /// Returns the [`AttachmentManager::attach`] errors, the
    /// [`AttachmentError::UnsupportedObstacle`] error for a scene category with
    /// no triangle mesh, the [`SceneError`] of a stale or missing obstacle, the
    /// [`AttachmentError::DuplicateObstacle`] error for a repeated handle, and
    /// the [`SphereFitError`] of the fit.
    pub fn attach_from_scene(
        &mut self,
        scene: &mut Scene,
        link: &str,
        handles: &[ObstacleHandle],
        config: SphereFitConfig,
        object_in_link: Se3,
    ) -> Result<SphereFitResult, AttachmentError> {
        self.attach_from_scene_with_offset(scene, link, handles, config, object_in_link, None)
    }

    /// [`AttachmentManager::attach_from_scene`] with an explicit fit-frame pose.
    ///
    /// `world_objects_pose_offset` is the pose of the frame the group is fitted
    /// in, the Python `world_objects_pose_offset`: `None` uses the first
    /// obstacle's current scene pose, while a supplied offset wins. With an
    /// explicit offset the fitted spheres are placed by it rather than by the
    /// obstacle, and its inverse expresses every obstacle in the fit frame with
    /// `offset.inverse().compose(handle_pose)`.
    ///
    /// The pre-#763 public behavior, a fit in the world frame installed with
    /// `object_in_link` as a world-to-link transform, is reachable only through
    /// this path, with [`Se3::IDENTITY`] as the offset: the identity fit frame
    /// keeps the world geometry unchanged, and `object_in_link` then maps it into
    /// the link exactly once.
    ///
    /// The returned [`SphereFitResult`] is in the fit frame; see
    /// [`AttachmentManager::attach_from_scene`] for the containment, disable, and
    /// detach contracts.
    ///
    /// Every handle is validated before any state changes: each must be live in
    /// `scene`, of a category with an attachable pose, and distinct. The fit and
    /// the install slots are validated next, so the mutation phase — detaching
    /// the previous attachment, disabling the world copies, and installing the
    /// new spheres — only runs when the whole request is known to succeed. A
    /// failed request therefore leaves both the manager and the scene unchanged.
    ///
    /// # Errors
    ///
    /// Returns the [`AttachmentManager::attach_from_scene`] errors,
    /// [`AttachmentError::DuplicateObstacle`] when `handles` repeats an obstacle,
    /// [`AttachmentError::MultiEnvAttachment`] when the link carries an
    /// attachment created by [`AttachmentManager::attach_from_scene_multi`]
    /// (release it with [`AttachmentManager::detach_multi`] first), and the
    /// [`SceneError`] of reading the first obstacle's pose when
    /// `world_objects_pose_offset` is `None`.
    pub fn attach_from_scene_with_offset(
        &mut self,
        scene: &mut Scene,
        link: &str,
        handles: &[ObstacleHandle],
        config: SphereFitConfig,
        object_in_link: Se3,
        world_objects_pose_offset: Option<Se3>,
    ) -> Result<SphereFitResult, AttachmentError> {
        let position = self.position(link)?;
        validate_obstacle_group(scene, handles)?;
        let first = handles.first().copied().ok_or(AttachmentError::NoSpheres)?;
        let reference_pose = match world_objects_pose_offset {
            Some(offset) => offset,
            None => obstacle_pose(scene, first)?,
        };
        let mesh = combined_mesh(scene, handles, reference_pose)?;
        let fitted = fit_spheres_to_mesh(&mesh, config)?;
        let world_spheres = place_spheres(&fitted, reference_pose)?;
        self.validate_install(position, &world_spheres)?;

        // Mutation phase: every step below has been validated, so the request
        // either completes or fails before touching any state.
        self.detach(scene, Some(link))?;
        for handle in handles {
            scene.set_obstacle_enabled(*handle, false)?;
        }
        let record = self.attachments.entry(link.to_string()).or_default();
        record
            .disabled_objects
            .extend(handles.iter().map(|handle| DisabledObject {
                env: None,
                handle: *handle,
            }));
        self.install(position, &world_spheres, object_in_link)?;
        Ok(fitted)
    }

    /// Fit one obstacle group and install the same spheres in every environment.
    ///
    /// `handles` holds one group per environment of `scene` (index `0` is the
    /// first environment), matched to environments by position. Handles are
    /// environment-local, so a group passed out of order or swapped between
    /// positions is not detectable; each entry must be the group the caller
    /// collected from that environment. Each environment's group is fitted once: the
    /// fit uses environment 0's geometry in environment 0's first obstacle frame,
    /// exactly as [`AttachmentManager::attach_from_scene`]. Each environment's
    /// world placement is then its own first obstacle's current pose, so the same
    /// named obstacle at pose `A` in one environment and pose `B` in another
    /// receives the fitted spheres at `A` and at `B`. A supplied
    /// `world_objects_pose_offsets` entry wins over the obstacle pose for that
    /// environment, one pose per environment, in the same way as
    /// [`AttachmentManager::attach_from_scene_with_offset`].
    ///
    /// The returned [`SphereFitResult`] is in the fit frame (environment 0's
    /// first obstacle frame). Every handle is validated before any mutation, and
    /// an existing multi-environment attachment on `link` is released first with
    /// [`AttachmentManager::detach_multi`]; release the installed state with that
    /// method, since a single [`Scene`] cannot reach the other environments'
    /// disabled obstacles.
    ///
    /// # Errors
    ///
    /// Returns the [`AttachmentManager::attach`] and
    /// [`AttachmentManager::attach_from_scene`] errors,
    /// [`AttachmentError::EnvironmentMismatch`] when `handles` or the offsets do
    /// not cover every environment, [`AttachmentError::DuplicateObstacle`] when
    /// one environment's group repeats an obstacle,
    /// [`AttachmentError::MultiEnvAttachment`] when `link` carries a single-scene
    /// attachment (release it with [`AttachmentManager::detach`] first), and the
    /// [`SceneError`] of an out-of-range environment or of reading an
    /// environment's first obstacle pose.
    pub fn attach_from_scene_multi(
        &mut self,
        scene: &mut MultiEnvScene,
        link: &str,
        handles: &[&[ObstacleHandle]],
        config: SphereFitConfig,
        object_in_link: Se3,
        world_objects_pose_offsets: Option<&[Se3]>,
    ) -> Result<SphereFitResult, AttachmentError> {
        let position = self.position(link)?;
        let num_envs = scene.num_envs();
        if handles.len() != num_envs {
            return Err(AttachmentError::EnvironmentMismatch {
                link: link.to_string(),
                given: handles.len(),
                num_envs,
            });
        }
        if let Some(offsets) = world_objects_pose_offsets
            && offsets.len() != num_envs
        {
            return Err(AttachmentError::EnvironmentMismatch {
                link: link.to_string(),
                given: offsets.len(),
                num_envs,
            });
        }
        for (env, group) in handles.iter().enumerate() {
            validate_obstacle_group(scene.env(env)?, group)?;
        }

        // One fit, in environment 0's first obstacle frame.
        let reference_group = handles.first().copied().ok_or(AttachmentError::NoSpheres)?;
        let first = reference_group
            .first()
            .copied()
            .ok_or(AttachmentError::NoSpheres)?;
        let reference_pose = obstacle_pose(scene.env(0)?, first)?;
        let mesh = combined_mesh(scene.env(0)?, reference_group, reference_pose)?;
        let fitted = fit_spheres_to_mesh(&mesh, config)?;

        // One world placement per environment: an explicit offset wins over the
        // environment's own first obstacle pose.
        let placements = match world_objects_pose_offsets {
            Some(offsets) => offsets.to_vec(),
            None => handles
                .iter()
                .enumerate()
                .map(|(env, group)| {
                    let first = group.first().copied().ok_or(AttachmentError::NoSpheres)?;
                    obstacle_pose(scene.env(env)?, first)
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let world_spheres = placements
            .iter()
            .map(|placement| place_spheres(&fitted, *placement))
            .collect::<Result<Vec<_>, _>>()?;
        for spheres in &world_spheres {
            self.validate_install(position, spheres)?;
        }
        // A single-scene attachment cannot be re-enabled through a
        // multi-environment scene, so it must be released explicitly first.
        if let Some(record) = self.attachments.get(link)
            && record
                .disabled_objects
                .iter()
                .any(|object| object.env.is_none())
        {
            return Err(AttachmentError::MultiEnvAttachment {
                link: link.to_string(),
            });
        }

        // Mutation phase: validated above, so it completes without a partial
        // attachment.
        self.detach_multi(scene, Some(link))?;
        for (env, group) in handles.iter().enumerate() {
            for handle in group.iter() {
                scene.env_mut(env)?.set_obstacle_enabled(*handle, false)?;
            }
        }
        let record = self.attachments.entry(link.to_string()).or_default();
        for (env, group) in handles.iter().enumerate() {
            record
                .disabled_objects
                .extend(group.iter().map(|handle| DisabledObject {
                    env: Some(env),
                    handle: *handle,
                }));
        }
        self.install_multi(position, &world_spheres, object_in_link)?;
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
    /// The restored obstacles are checked live before anything changes, so a
    /// scene that no longer holds one of them fails the call without leaving a
    /// half-restored attachment.
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for an unknown explicit link,
    /// [`AttachmentError::MultiEnvAttachment`] when the link carries an
    /// attachment created by [`AttachmentManager::attach_from_scene_multi`]
    /// (release it with [`AttachmentManager::detach_multi`]), and the
    /// [`SceneError`] of re-enabling a disabled obstacle.
    pub fn detach(
        &mut self,
        scene: &mut Scene,
        link: Option<&str>,
    ) -> Result<DetachOutcome, AttachmentError> {
        let Some(position) = self.attachment_position(link)? else {
            return Ok(DetachOutcome::default());
        };
        let name = self.links[position].name.clone();
        let Some(record) = self.attachments.get(&name) else {
            return Ok(DetachOutcome::default());
        };
        if record
            .disabled_objects
            .iter()
            .any(|object| object.env.is_some())
        {
            return Err(AttachmentError::MultiEnvAttachment { link: name });
        }
        for object in &record.disabled_objects {
            scene.is_obstacle_enabled(object.handle)?;
        }
        let record = self.restore_link(position);
        let mut restored_objects = Vec::new();
        for object in record.disabled_objects {
            scene.set_obstacle_enabled(object.handle, true)?;
            restored_objects.push(object.handle);
        }
        Ok(DetachOutcome {
            link: Some(name),
            restored_objects,
        })
    }

    /// [`AttachmentManager::detach`] for a multi-environment attachment.
    ///
    /// Restores the link's nominal spheres and inertial and re-enables each
    /// disabled world obstacle in the environment that owns its handle, which is
    /// recorded at attach time. A link with a single-scene attachment cannot be
    /// released here: one environment index cannot name the scene that holds the
    /// obstacle, so those calls return
    /// [`AttachmentError::MultiEnvAttachment`] and must use
    /// [`AttachmentManager::detach`]. The restored obstacles are checked live
    /// before anything changes, matching [`AttachmentManager::detach`].
    ///
    /// # Errors
    ///
    /// Returns [`AttachmentError::UnknownLink`] for an unknown explicit link,
    /// [`AttachmentError::MultiEnvAttachment`] when the link carries a
    /// single-scene attachment, [`SceneError::EnvIndex`] for a recorded
    /// environment that the scene no longer has, and the [`SceneError`] of
    /// re-enabling a disabled obstacle.
    pub fn detach_multi(
        &mut self,
        scene: &mut MultiEnvScene,
        link: Option<&str>,
    ) -> Result<DetachOutcome, AttachmentError> {
        let Some(position) = self.attachment_position(link)? else {
            return Ok(DetachOutcome::default());
        };
        let name = self.links[position].name.clone();
        let Some(record) = self.attachments.get(&name) else {
            return Ok(DetachOutcome::default());
        };
        if record
            .disabled_objects
            .iter()
            .any(|object| object.env.is_none())
        {
            return Err(AttachmentError::MultiEnvAttachment { link: name });
        }
        for object in &record.disabled_objects {
            let env = object.env.unwrap_or(0);
            scene.is_obstacle_enabled(env, object.handle)?;
        }
        let record = self.restore_link(position);
        let mut restored_objects = Vec::new();
        for object in record.disabled_objects {
            let env = object.env.unwrap_or(0);
            scene.set_obstacle_enabled(env, object.handle, true)?;
            restored_objects.push(object.handle);
        }
        Ok(DetachOutcome {
            link: Some(name),
            restored_objects,
        })
    }

    /// The link position an explicit or defaulted detach targets.
    fn attachment_position(&self, link: Option<&str>) -> Result<Option<usize>, AttachmentError> {
        match link {
            Some(name) => Ok(Some(self.position(name)?)),
            None => Ok(self
                .last_attached
                .as_deref()
                .and_then(|name| self.index.get(name).copied())),
        }
    }

    /// Restore a link's nominal spheres and drop its attachment record.
    fn restore_link(&mut self, position: usize) -> AttachmentRecord {
        let nominal = self.links[position].nominal_spheres.clone();
        self.links[position].current_spheres = nominal;
        self.links[position].env_spheres = None;
        self.last_attached = None;
        let name = self.links[position].name.clone();
        self.attachments.remove(&name).unwrap_or_default()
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
        self.validate_install(position, spheres)?;
        let current = self.link_frame_spheres(position, spheres, object_in_link)?;
        self.links[position].current_spheres = current;
        self.links[position].env_spheres = None;
        let name = self.links[position].name.clone();
        self.attachments.entry(name.clone()).or_default();
        self.last_attached = Some(name);
        Ok(spheres.len())
    }

    /// Install one link-frame sphere set per environment, and keep environment
    /// 0's set as the link's current spheres.
    fn install_multi(
        &mut self,
        position: usize,
        world_spheres: &[Vec<curobo_model::CollisionSphere>],
        object_in_link: Se3,
    ) -> Result<usize, AttachmentError> {
        let installee = world_spheres
            .first()
            .map(Vec::as_slice)
            .ok_or(AttachmentError::NoSpheres)?;
        let mut sets = Vec::with_capacity(world_spheres.len());
        for spheres in world_spheres {
            self.validate_install(position, spheres)?;
            sets.push(self.link_frame_spheres(position, spheres, object_in_link)?);
        }
        let state = &mut self.links[position];
        let current = sets.first().cloned().ok_or(AttachmentError::NoSpheres)?;
        state.current_spheres = current;
        state.env_spheres = Some(sets);
        let name = state.name.clone();
        self.attachments.entry(name.clone()).or_default();
        self.last_attached = Some(name);
        Ok(installee.len())
    }

    /// Check a sphere set against the link's slots without changing state.
    fn validate_install(
        &self,
        position: usize,
        spheres: &[curobo_model::CollisionSphere],
    ) -> Result<(), AttachmentError> {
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
        let state = &self.links[position];
        let capacity = state.nominal_spheres.len();
        if spheres.len() > capacity {
            return Err(AttachmentError::InsufficientSlots {
                link: state.name.clone(),
                capacity,
                requested: spheres.len(),
            });
        }
        Ok(())
    }

    /// Map one sphere set from the object frame into the link frame, padding the
    /// unused slots with inactive spheres.
    fn link_frame_spheres(
        &self,
        position: usize,
        spheres: &[curobo_model::CollisionSphere],
        object_in_link: Se3,
    ) -> Result<Vec<curobo_model::CollisionSphere>, AttachmentError> {
        let capacity = self.links[position].nominal_spheres.len();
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
        Ok(current)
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

/// Current world pose of one attachable obstacle.
///
/// The pose comes from the scene's shared attachable-pose helper, the one
/// [`MultiEnvScene::obstacle_pose`] also uses; only the attachment-owned error
/// type is mapped here.
fn obstacle_pose(scene: &Scene, handle: ObstacleHandle) -> Result<Se3, AttachmentError> {
    match scene.attachable_pose(handle) {
        Ok(pose) => Ok(pose),
        Err(SceneError::UnsupportedObstacle { kind }) => {
            Err(AttachmentError::UnsupportedObstacle { kind })
        }
        Err(error) => Err(error.into()),
    }
}

/// Validate one environment's attachment group before any state changes.
///
/// Every handle must be live in `scene`, of a category with an attachable pose,
/// and distinct: a repeated obstacle would contribute its geometry twice and
/// could be disabled twice.
fn validate_obstacle_group(
    scene: &Scene,
    handles: &[ObstacleHandle],
) -> Result<(), AttachmentError> {
    if handles.is_empty() {
        return Err(AttachmentError::NoSpheres);
    }
    for (index, handle) in handles.iter().enumerate() {
        scene.attachable_pose(*handle)?;
        if handles[..index].contains(handle) {
            return Err(AttachmentError::DuplicateObstacle { handle: *handle });
        }
    }
    Ok(())
}

/// Place the fitted sphere set at `placement`, in the object frame.
fn place_spheres(
    fitted: &SphereFitResult,
    placement: Se3,
) -> Result<Vec<curobo_model::CollisionSphere>, AttachmentError> {
    fitted
        .spheres
        .iter()
        .enumerate()
        .map(|(index, sphere)| {
            let local = Vec3::from_array(sphere.center)
                .map_err(|_| AttachmentError::NonFiniteSphere { index })?;
            Ok(curobo_model::CollisionSphere {
                center: placement.transform_point(local).to_array(),
                radius: sphere.radius,
            })
        })
        .collect()
}

/// Combine the selected scene obstacles into one mesh in `reference_pose`'s
/// frame.
///
/// Each obstacle contributes its own local geometry — the mesh vertices
/// unchanged, the cuboid corners in the cuboid frame — and is then expressed by
/// `reference_pose.inverse().compose(handle_pose)`. With the first obstacle's
/// own pose as reference that transform is the identity for the first obstacle
/// and `first_pose.inverse().compose(handle_pose)` for every later one, matching
/// Python `_obstacles_to_trimesh`.
///
/// The combined vertex set is bounded by `TriangleMesh`'s `u32` indices: at most
/// 4,294,967,296 vertices, which is far beyond any graspable scene group. Every
/// index conversion is checked, so an over-limit group is
/// [`AttachmentError::VertexIndexOverflow`] rather than a truncated index.
fn combined_mesh(
    scene: &Scene,
    handles: &[ObstacleHandle],
    reference_pose: Se3,
) -> Result<TriangleMesh, AttachmentError> {
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for handle in handles {
        let (local_vertices, local_triangles, pose) = match handle.obstacle_type() {
            ObstacleType::Cuboid => {
                let cuboid = scene.cuboid(*handle)?;
                let (vertices, triangles) = cuboid_local_mesh(cuboid);
                (vertices, triangles, cuboid.pose)
            }
            ObstacleType::Mesh => {
                let obstacle = scene.mesh(*handle)?;
                let (vertices, triangles) = local_mesh(&obstacle.mesh)?;
                (vertices, triangles, obstacle.pose)
            }
            kind => return Err(AttachmentError::UnsupportedObstacle { kind }),
        };
        let relative = reference_pose.inverse().compose(pose);
        let offset = vertex_index(vertices.len())?;
        vertices.extend(
            local_vertices
                .into_iter()
                .map(|vertex| relative.transform_point(vertex)),
        );
        for triangle in local_triangles {
            let mut shifted = [0u32; 3];
            for (slot, index) in shifted.iter_mut().zip(triangle) {
                *slot = index
                    .checked_add(offset)
                    .ok_or(AttachmentError::VertexIndexOverflow {
                        position: (index as usize).saturating_add(offset as usize),
                        maximum: MAX_VERTEX_INDEX,
                    })?;
            }
            triangles.push(shifted);
        }
    }
    Ok(TriangleMesh::from_triangles(vertices, triangles)?)
}

/// Largest vertex index a `TriangleMesh` `u32` index can hold.
const MAX_VERTEX_INDEX: usize = u32::MAX as usize;

/// Convert a vertex position to a `u32` index, or report the overflow.
fn vertex_index(position: usize) -> Result<u32, AttachmentError> {
    u32::try_from(position).map_err(|_| AttachmentError::VertexIndexOverflow {
        position,
        maximum: MAX_VERTEX_INDEX,
    })
}

/// Convert `base + delta` to a `u32` index, or report the overflow.
fn shifted_index(base: usize, delta: usize) -> Result<u32, AttachmentError> {
    let position = base
        .checked_add(delta)
        .ok_or(AttachmentError::VertexIndexOverflow {
            position: usize::MAX,
            maximum: MAX_VERTEX_INDEX,
        })?;
    vertex_index(position)
}

/// Corners and triangles of a cuboid in its own frame.
fn cuboid_local_mesh(cuboid: &crate::primitive::Cuboid) -> (Vec<Vec3>, Vec<[u32; 3]>) {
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
            Vec3::from_array([
                corner[0] * half[0],
                corner[1] * half[1],
                corner[2] * half[2],
            ])
            .expect("a validated cuboid has finite corners")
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

/// Copies of a mesh obstacle's triangles in the mesh frame.
fn local_mesh(mesh: &TriangleMesh) -> Result<(Vec<Vec3>, Vec<[u32; 3]>), AttachmentError> {
    let count = mesh.triangle_count();
    let mut vertices = Vec::with_capacity(count * 3);
    let mut triangles = Vec::with_capacity(count);
    for index in 0..count {
        let corners = mesh.triangle(index).expect("a triangle index is in range");
        vertices.extend(corners);
        // `TriangleMesh` indices are `u32`; a mesh above 4.3 billion vertices
        // cannot be re-indexed, so the conversion is checked rather than cast.
        let base = index
            .checked_mul(3)
            .ok_or(AttachmentError::VertexIndexOverflow {
                position: usize::MAX,
                maximum: MAX_VERTEX_INDEX,
            })?;
        triangles.push([
            vertex_index(base)?,
            shifted_index(base, 1)?,
            shifted_index(base, 2)?,
        ]);
    }
    Ok((vertices, triangles))
}

#[cfg(test)]
mod tests {
    use super::{AttachmentError, MAX_VERTEX_INDEX, shifted_index, vertex_index};

    #[test]
    fn vertex_index_overflow_is_a_typed_error() {
        // The last addressable index converts, one past it does not: building a
        // combined mesh above 2^32 vertices is impossible in a test, so the
        // checked helpers are exercised directly.
        assert_eq!(vertex_index(0).expect("index 0 converts"), 0);
        assert_eq!(
            vertex_index(MAX_VERTEX_INDEX).expect("the last index converts"),
            u32::MAX
        );

        // A 32-bit `usize` cannot express a value past `u32::MAX`, so this
        // half only runs where the counterexample exists.
        if let Some(past) = MAX_VERTEX_INDEX.checked_add(1) {
            match vertex_index(past) {
                Err(AttachmentError::VertexIndexOverflow {
                    position, maximum, ..
                }) => {
                    assert_eq!(position, past);
                    assert_eq!(maximum, MAX_VERTEX_INDEX);
                }
                other => panic!("expected a vertex-index overflow, found {other:?}"),
            }
        }

        // `base + delta` past the limit is caught before the conversion, and a
        // representable shift still converts.
        match shifted_index(MAX_VERTEX_INDEX, 1) {
            Err(AttachmentError::VertexIndexOverflow { .. }) => {}
            other => panic!("expected a shifted-index overflow, found {other:?}"),
        }
        assert_eq!(
            shifted_index(MAX_VERTEX_INDEX - 2, 2).expect("a representable shift converts"),
            u32::MAX
        );
    }
}
