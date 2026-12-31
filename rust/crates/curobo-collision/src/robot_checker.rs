// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot-scene collision checker facade.
//!
//! [`RobotCollisionChecker`] combines a [`Kinematics`] pass with the
//! sphere-based self-collision and scene-collision queries. It mirrors the
//! public `curobo.collision_checking.RobotCollisionChecker` surface:
//! forward kinematics from joint positions, scene and self collision
//! distances, a collision vector, joint-bound costs, collision validation,
//! sampling, point-to-robot distances, and world replacement.
//!
//! The world is stored as a [`MultiEnvScene`], so an `env_query_idx` selects
//! one environment per batch row and disabled obstacles are skipped by the
//! existing storage iterators. Obstacle layer filtering is applied when the
//! scene is built by the Python facade (the default sphere collision mask is
//! bit `1`, matching cuRobo's `default_sphere_collision_mask`).

use curobo_kinematics::{Kinematics, KinematicsState};
use curobo_types::{JointState, ShapeError, Tensor, TypeError};

use crate::collision::{
    SceneCollision, SceneCollisionCfg, SelfCollision, SelfCollisionCfg, SelfCollisionReduction,
    sphere_shape,
};
use crate::error::SceneError;
use crate::scene::MultiEnvScene;

/// Configuration of a [`RobotCollisionChecker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RobotCollisionCheckerCfg {
    /// Activation band of the scene collision cost, in meters.
    pub collision_activation_distance: f32,
    /// Weight applied to the self-collision cost.
    pub self_collision_weight: f32,
    /// Weight applied to the scene-collision cost.
    pub scene_collision_weight: f32,
    /// Sampling attempt factor used when filtering collision-free samples.
    pub rejection_ratio: usize,
    /// Per-axis pose weights used by [`RobotCollisionChecker::pose_distance`].
    pub pose_weight: [f32; 4],
}

impl Default for RobotCollisionCheckerCfg {
    fn default() -> Self {
        Self {
            collision_activation_distance: 0.2,
            self_collision_weight: 1.0,
            scene_collision_weight: 1.0,
            rejection_ratio: 10,
            pose_weight: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Failure while building, updating, or querying a [`RobotCollisionChecker`].
#[derive(Debug, thiserror::Error)]
pub enum RobotCheckerError {
    /// A collision or scene operation failed.
    #[error(transparent)]
    Scene(#[from] SceneError),
    /// A tensor or joint-state contract was violated.
    #[error(transparent)]
    Type(#[from] TypeError),
    /// A tensor shape could not be allocated.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// An argument value was outside its documented range.
    #[error("{what}: {detail}")]
    Value {
        /// Name of the offending argument.
        what: &'static str,
        /// Why the argument was rejected.
        detail: String,
    },
    /// A scene query was requested without a scene.
    #[error("scene collision is not configured for this checker")]
    NoScene,
}

impl RobotCheckerError {
    fn value(what: &'static str, detail: impl Into<String>) -> Self {
        Self::Value {
            what,
            detail: detail.into(),
        }
    }
}

/// Result type of the robot collision checker facade.
pub type RobotCheckerResult<T> = Result<T, RobotCheckerError>;

/// Reusable robot-self and robot-scene collision checker.
///
/// Construction copies the model and builds isolated self-collision and
/// scene-collision queries; an update replaces the owned scene without
/// touching the kinematics model. Query buffers are reallocated only when the
/// `[batch, horizon]` shape changes.
pub struct RobotCollisionChecker {
    kinematics: Kinematics,
    scenes: Option<MultiEnvScene>,
    self_collision: Option<SelfCollision>,
    scene_collision: Option<SceneCollision>,
    scene_constraint: Option<SceneCollision>,
    limits: Vec<(f32, f32)>,
    cfg: RobotCollisionCheckerCfg,
    primes: Vec<u32>,
    sampler_cursor: u64,
    batch: usize,
    horizon: usize,
}

impl RobotCollisionChecker {
    /// Build a checker over `kinematics` and an optional initial world.
    ///
    /// The self-collision and scene queries are created only when their
    /// corresponding Python configuration objects are present, so a checker
    /// with `self_collision_cost=None` reports zeros rather than inventing
    /// collision distances.
    ///
    /// # Errors
    ///
    /// Returns [`RobotCheckerError`] for a non-finite configuration value,
    /// an invalid rejection ratio, missing joint limits, or a collision query
    /// that rejects its configuration.
    pub fn new(
        kinematics: Kinematics,
        scenes: Option<MultiEnvScene>,
        cfg: RobotCollisionCheckerCfg,
        self_collision_enabled: bool,
        scene_collision_enabled: bool,
        scene_constraint_enabled: bool,
    ) -> RobotCheckerResult<Self> {
        if !cfg.collision_activation_distance.is_finite() || cfg.collision_activation_distance < 0.0
        {
            return Err(RobotCheckerError::value(
                "collision_activation_distance",
                "must be finite and non-negative",
            ));
        }
        if !cfg.self_collision_weight.is_finite() {
            return Err(RobotCheckerError::value(
                "self_collision_weight",
                "must be finite",
            ));
        }
        if !cfg.scene_collision_weight.is_finite() {
            return Err(RobotCheckerError::value(
                "scene_collision_weight",
                "must be finite",
            ));
        }
        if cfg.rejection_ratio == 0 {
            return Err(RobotCheckerError::value(
                "rejection_ratio",
                "must be at least 1",
            ));
        }
        if cfg.pose_weight.iter().any(|value| !value.is_finite()) {
            return Err(RobotCheckerError::value(
                "pose_weight",
                "must contain finite weights",
            ));
        }

        let dof = kinematics.dof();
        let limits: Vec<(f32, f32)> = kinematics
            .model()
            .joint_limits()
            .iter()
            .take(dof)
            .map(|limit| (limit.lower, limit.upper))
            .collect();
        if limits.len() != dof {
            return Err(RobotCheckerError::value(
                "joint_limits",
                format!(
                    "model has {} joint limits for {dof} active joints",
                    limits.len()
                ),
            ));
        }
        if limits
            .iter()
            .any(|(lower, upper)| !lower.is_finite() || !upper.is_finite() || lower > upper)
        {
            return Err(RobotCheckerError::value(
                "joint_limits",
                "limits must be finite with lower <= upper",
            ));
        }

        let self_collision = if self_collision_enabled {
            Some(SelfCollision::new(
                kinematics.model(),
                SelfCollisionCfg {
                    weight: cfg.self_collision_weight,
                    reduction: SelfCollisionReduction::Max,
                },
            )?)
        } else {
            None
        };
        let scene_collision = if scene_collision_enabled {
            Some(SceneCollision::new(SceneCollisionCfg {
                weight: cfg.scene_collision_weight,
                activation_distance: cfg.collision_activation_distance,
                sum_distance: false,
                overwrite_output: true,
            })?)
        } else {
            None
        };
        let scene_constraint = if scene_constraint_enabled {
            Some(SceneCollision::new(SceneCollisionCfg {
                weight: 1.0,
                activation_distance: 0.0,
                sum_distance: false,
                overwrite_output: true,
            })?)
        } else {
            None
        };
        let primes = first_primes(dof);
        Ok(Self {
            kinematics,
            scenes,
            self_collision,
            scene_collision,
            scene_constraint,
            limits,
            cfg,
            primes,
            sampler_cursor: 0,
            batch: 0,
            horizon: 0,
        })
    }

    /// Configuration this checker was built with.
    pub fn cfg(&self) -> &RobotCollisionCheckerCfg {
        &self.cfg
    }

    /// Active joint count of the wrapped kinematics model.
    pub fn dof(&self) -> usize {
        self.kinematics.dof()
    }

    /// Active joint names in joint-dimension order.
    pub fn joint_names(&self) -> &[String] {
        self.kinematics.joint_names()
    }

    /// Tool-frame names in tool-dimension order.
    pub fn tool_frames(&self) -> &[String] {
        self.kinematics.tool_frames()
    }

    /// Replace the owned world with `scenes`.
    pub fn update_world(&mut self, scenes: MultiEnvScene) {
        self.scenes = Some(scenes);
    }

    /// Clear collision scratch buffers without discarding the world.
    pub fn clear_scene_cache(&mut self) {
        self.batch = 0;
        self.horizon = 0;
    }

    /// Validate and remember a `[batch, horizon]` query shape.
    ///
    /// Query buffers are still resized on demand; this mirrors the Python
    /// `setup_batch_tensors` call and rejects zero-sized grids.
    pub fn setup_batch_tensors(&mut self, batch: usize, horizon: usize) -> RobotCheckerResult<()> {
        if batch == 0 || horizon == 0 {
            return Err(RobotCheckerError::value(
                "setup_batch_tensors",
                format!("batch and horizon must be positive, got [{batch}, {horizon}]"),
            ));
        }
        self.batch = batch;
        self.horizon = horizon;
        Ok(())
    }

    /// Forward kinematics for joint positions `[batch, horizon, dof]`.
    pub fn forward_joints(&self, q: &Tensor) -> RobotCheckerResult<KinematicsState> {
        let [_, _, dof] = self.joint_shape(q)?;
        let state =
            JointState::from_position(q.clone(), Some(self.kinematics.joint_names().to_vec()))?;
        let state = self.kinematics.forward(&state)?;
        debug_assert_eq!(dof, self.kinematics.dof());
        Ok(state)
    }

    /// Scene collision distance for robot spheres `[batch, horizon, spheres, 4]`.
    ///
    /// Returns `[batch, horizon, spheres]`, or zeros when no scene collision
    /// query is configured. `env_query_idx` names one environment per batch row
    /// and defaults to environment zero.
    pub fn get_collision_distance(
        &mut self,
        spheres: &Tensor,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Tensor> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        if self.scene_collision.is_none() {
            return Ok(Tensor::zeros(&[batch, horizon, count])?);
        }
        let env = self.env_indices(batch, env_query_idx)?;
        let scenes = self.scenes.as_ref().ok_or(RobotCheckerError::NoScene)?;
        let query = self
            .scene_collision
            .as_mut()
            .expect("scene collision was checked above");
        query.forward_multi_env(scenes, spheres, &env)?;
        Ok(query.distance().clone())
    }

    /// Scene collision constraint for robot spheres `[batch, horizon, spheres, 4]`.
    ///
    /// Uses a zero activation distance, matching the Python constraint cost.
    pub fn get_collision_constraint(
        &mut self,
        spheres: &Tensor,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Tensor> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        if self.scene_constraint.is_none() {
            return Ok(Tensor::zeros(&[batch, horizon, count])?);
        }
        let env = self.env_indices(batch, env_query_idx)?;
        let scenes = self.scenes.as_ref().ok_or(RobotCheckerError::NoScene)?;
        let query = self
            .scene_constraint
            .as_mut()
            .expect("scene constraint was checked above");
        query.forward_multi_env(scenes, spheres, &env)?;
        Ok(query.distance().clone())
    }

    /// Self-collision distance `[batch, horizon, 1]` for robot spheres.
    pub fn get_self_collision_distance(&mut self, spheres: &Tensor) -> RobotCheckerResult<Tensor> {
        let [batch, horizon, _] = sphere_shape(spheres, "robot spheres")?;
        let Some(query) = self.self_collision.as_mut() else {
            return Ok(Tensor::zeros(&[batch, horizon, 1])?);
        };
        query.forward(spheres)?;
        let values = query.distance().data().to_vec();
        Ok(Tensor::new(&[batch, horizon, 1], values)?)
    }

    /// Alias of [`RobotCollisionChecker::get_self_collision_distance`].
    pub fn get_self_collision(&mut self, spheres: &Tensor) -> RobotCheckerResult<Tensor> {
        self.get_self_collision_distance(spheres)
    }

    /// Scene distance and its gradient vector `(distance, gradient)`.
    ///
    /// The distance shape is `[batch, horizon, spheres]` and the gradient
    /// shape is `[batch, horizon, spheres, 4]`, matching the Python
    /// `get_collision_vector` buffers.
    pub fn get_collision_vector(
        &mut self,
        spheres: &Tensor,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<(Tensor, Tensor)> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        if self.scene_collision.is_none() {
            return Ok((
                Tensor::zeros(&[batch, horizon, count])?,
                Tensor::zeros(&[batch, horizon, count, 4])?,
            ));
        }
        let env = self.env_indices(batch, env_query_idx)?;
        let scenes = self.scenes.as_ref().ok_or(RobotCheckerError::NoScene)?;
        let query = self
            .scene_collision
            .as_mut()
            .expect("scene collision was checked above");
        query.forward_multi_env(scenes, spheres, &env)?;
        Ok((query.distance().clone(), query.gradient().clone()))
    }

    /// `(scene_distance, self_distance)` from joint positions.
    pub fn get_scene_self_collision_distance_from_joints(
        &mut self,
        q: &Tensor,
    ) -> RobotCheckerResult<(Tensor, Tensor)> {
        let state = self.forward_joints(q)?;
        let spheres = state.robot_spheres().clone();
        let world = self.get_collision_distance(&spheres, None)?;
        let self_distance = self.get_self_collision_distance(&spheres)?;
        Ok((world, self_distance))
    }

    /// `(scene_distance, self_distance)` from a joint trajectory.
    pub fn get_scene_self_collision_distance_from_joint_trajectory(
        &mut self,
        q: &Tensor,
    ) -> RobotCheckerResult<(Tensor, Tensor)> {
        self.get_scene_self_collision_distance_from_joints(q)
    }

    /// Joint limit cost `[batch, horizon, dof]`.
    ///
    /// The cost is `0.5 * delta^2` per joint, where `delta` is the signed
    /// distance outside `[lower, upper]`, matching `PositionCSpaceCost` with
    /// zero activation distance and unit position weight. Joint torque has zero
    /// weight in the Python configuration, so `q_tau` only validates its shape
    /// and finiteness.
    pub fn get_bound(&self, q: &Tensor, q_tau: Option<&Tensor>) -> RobotCheckerResult<Tensor> {
        let [batch, horizon, dof] = self.joint_shape(q)?;
        if let Some(torque) = q_tau {
            if torque.shape() != q.shape() {
                return Err(RobotCheckerError::value(
                    "q_tau",
                    format!(
                        "must have shape [{batch}, {horizon}, {dof}], got {:?}",
                        torque.shape()
                    ),
                ));
            }
            if !torque.is_finite() {
                return Err(RobotCheckerError::value("q_tau", "must be finite"));
            }
        }
        let data = q.data();
        let mut values = vec![0.0f32; data.len()];
        for state in 0..batch * horizon {
            for joint in 0..dof {
                let index = state * dof + joint;
                let (lower, upper) = self.limits[joint];
                let value = data[index];
                let delta = if value < lower {
                    value - lower
                } else if value > upper {
                    value - upper
                } else {
                    0.0
                };
                values[index] = 0.5 * delta * delta;
            }
        }
        Ok(Tensor::new(&[batch, horizon, dof], values)?)
    }

    /// Boolean validity mask `[batch, horizon]`.
    ///
    /// A configuration is valid when its joint-bound cost is zero and, when
    /// configured, both its self-collision cost and its scene constraint are
    /// zero. Disabled obstacles are skipped by the scene storage iteration.
    pub fn validate(
        &mut self,
        q: &Tensor,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Vec<bool>> {
        let [batch, horizon, dof] = self.joint_shape(q)?;
        let state = self.forward_joints(q)?;
        let spheres = state.robot_spheres().clone();
        let bound = self.get_bound(q, None)?;
        let mut valid = vec![true; batch * horizon];
        for (index, chunk) in bound.data().chunks(dof).enumerate() {
            if chunk.iter().any(|value| *value != 0.0) {
                valid[index] = false;
            }
        }
        if self.self_collision.is_some() {
            let self_distance = self.get_self_collision_distance(&spheres)?;
            for (index, value) in self_distance.data().iter().enumerate() {
                if *value > 0.0 {
                    valid[index] = false;
                }
            }
        }
        if self.scene_constraint.is_some() {
            let world = self.get_collision_constraint(&spheres, env_query_idx)?;
            let count = world.data().len() / (batch * horizon);
            for (state_index, valid_entry) in valid.iter_mut().enumerate().take(batch * horizon) {
                let start = state_index * count;
                let end = start + count;
                if world.data()[start..end].iter().any(|value| *value > 0.0) {
                    *valid_entry = false;
                }
            }
        }
        Ok(valid)
    }

    /// Alias of [`RobotCollisionChecker::validate`] for a trajectory grid.
    pub fn validate_trajectory(
        &mut self,
        q: &Tensor,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Vec<bool>> {
        self.validate(q, env_query_idx)
    }

    /// Sample joint configurations `[count, dof]` in row-major order.
    ///
    /// When `mask_valid` is true, candidates are filtered by [`Self::validate`]
    /// using `rejection_ratio` samples per requested row; extra rounds are
    /// drawn until `n` valid configurations are collected or the bounded
    /// attempt budget is exhausted.
    pub fn sample(
        &mut self,
        n: usize,
        mask_valid: bool,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Vec<f32>> {
        let dof = self.kinematics.dof();
        if n == 0 {
            return Ok(Vec::new());
        }
        if !mask_valid {
            return Ok(self.generate_configs(n)?.into_data());
        }
        let chunk = n.saturating_mul(self.cfg.rejection_ratio).max(1);
        let env = self.env_for_sample(env_query_idx, chunk)?;
        let mut collected: Vec<f32> = Vec::with_capacity(n * dof);
        for _ in 0..16 {
            if collected.len() >= n * dof {
                break;
            }
            let generated = self.generate_configs(chunk)?;
            let values = generated.data().to_vec();
            let shaped = Tensor::new(&[chunk, 1, dof], values)?;
            let mask = self.validate(&shaped, env.as_deref())?;
            for (row, ok) in mask.iter().enumerate() {
                if !*ok {
                    continue;
                }
                let start = row * dof;
                collected.extend_from_slice(&shaped.data()[start..start + dof]);
                if collected.len() >= n * dof {
                    break;
                }
            }
        }
        let keep = collected.len().min(n * dof);
        collected.truncate(keep);
        Ok(collected)
    }

    /// Sample trajectories `[batch, horizon, dof]` in row-major order.
    ///
    /// When `mask_valid` is true, each batch row is filled with collision-free
    /// configurations validated against that row's environment index.
    pub fn sample_trajectory(
        &mut self,
        batch: usize,
        horizon: usize,
        mask_valid: bool,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Vec<f32>> {
        let dof = self.kinematics.dof();
        if batch == 0 || horizon == 0 {
            return Err(RobotCheckerError::value(
                "sample_trajectory",
                format!("batch and horizon must be positive, got [{batch}, {horizon}]"),
            ));
        }
        if let Some(env) = env_query_idx
            && env.len() != batch
        {
            return Err(RobotCheckerError::value(
                "env_query_idx",
                format!("expected {batch} environment indices, got {}", env.len()),
            ));
        }
        if !mask_valid {
            return Ok(self.generate_configs(batch * horizon)?.into_data());
        }
        let chunk = horizon.saturating_mul(self.cfg.rejection_ratio).max(1);
        let mut values = Vec::with_capacity(batch * horizon * dof);
        for row in 0..batch {
            let row_env = env_query_idx.map(|env| [env[row]]);
            let mut collected: Vec<f32> = Vec::with_capacity(horizon * dof);
            for _ in 0..16 {
                if collected.len() >= horizon * dof {
                    break;
                }
                let generated = self.generate_configs(chunk)?;
                let shaped = Tensor::new(&[1, chunk, dof], generated.data().to_vec())?;
                let mask = self.validate(&shaped, row_env.as_ref().map(|env| env.as_slice()))?;
                for (candidate, ok) in mask.iter().enumerate() {
                    if !*ok {
                        continue;
                    }
                    let start = candidate * dof;
                    collected.extend_from_slice(&shaped.data()[start..start + dof]);
                    if collected.len() >= horizon * dof {
                        break;
                    }
                }
            }
            if collected.len() < horizon * dof {
                return Err(RobotCheckerError::value(
                    "sample_trajectory",
                    format!(
                        "could not sample {horizon} collision-free configurations for batch row {row}"
                    ),
                ));
            }
            values.extend_from_slice(&collected[..horizon * dof]);
        }
        Ok(values)
    }

    /// Weighted pose distance for matching position `[..., 3]` and quaternion
    /// `[..., 4]` tensors.
    ///
    /// The cost combines the Euclidean position error with the shortest
    /// quaternion angle, scaled by [`RobotCollisionCheckerCfg::pose_weight`].
    pub fn pose_distance(
        &self,
        desired_position: &Tensor,
        desired_quaternion: &Tensor,
        current_position: &Tensor,
        current_quaternion: &Tensor,
    ) -> RobotCheckerResult<Tensor> {
        if desired_position.rank() != current_position.rank()
            || desired_position.rank() == 0
            || desired_position.shape()[desired_position.rank() - 1] != 3
        {
            return Err(RobotCheckerError::value(
                "desired_position",
                format!(
                    "expected matching position shapes ending in 3, got {:?} and {:?}",
                    desired_position.shape(),
                    current_position.shape()
                ),
            ));
        }
        if desired_quaternion.rank() != current_quaternion.rank()
            || desired_quaternion.rank() == 0
            || desired_quaternion.shape()[desired_quaternion.rank() - 1] != 4
        {
            return Err(RobotCheckerError::value(
                "desired_quaternion",
                format!(
                    "expected matching quaternion shapes ending in 4, got {:?} and {:?}",
                    desired_quaternion.shape(),
                    current_quaternion.shape()
                ),
            ));
        }
        if desired_position.shape() != current_position.shape()
            || desired_quaternion.shape() != current_quaternion.shape()
        {
            return Err(RobotCheckerError::value(
                "pose_distance",
                "desired and current poses must have the same shape",
            ));
        }
        if !desired_position.is_finite()
            || !current_position.is_finite()
            || !desired_quaternion.is_finite()
            || !current_quaternion.is_finite()
        {
            return Err(RobotCheckerError::value(
                "pose_distance",
                "positions and quaternions must be finite",
            ));
        }
        let position_shape = desired_position.shape();
        let batch_shape = &position_shape[..position_shape.len() - 1];
        let count: usize = batch_shape.iter().product();
        let weights = self.cfg.pose_weight;
        let position_weight = (weights[0] + weights[1] + weights[2]) / 3.0;
        let rotation_weight = weights[3];
        let mut values = Vec::with_capacity(count);
        let dp = desired_position.data();
        let cp = current_position.data();
        let dq = desired_quaternion.data();
        let cq = current_quaternion.data();
        for row in 0..count {
            let p = row * 3;
            let q = row * 4;
            let dx = dp[p] - cp[p];
            let dy = dp[p + 1] - cp[p + 1];
            let dz = dp[p + 2] - cp[p + 2];
            let position_error = (dx * dx + dy * dy + dz * dz).sqrt();
            let desired_norm = (dq[q] * dq[q]
                + dq[q + 1] * dq[q + 1]
                + dq[q + 2] * dq[q + 2]
                + dq[q + 3] * dq[q + 3])
                .sqrt();
            let current_norm = (cq[q] * cq[q]
                + cq[q + 1] * cq[q + 1]
                + cq[q + 2] * cq[q + 2]
                + cq[q + 3] * cq[q + 3])
                .sqrt();
            let angle = if desired_norm > 0.0 && current_norm > 0.0 {
                let dot = (dq[q] * cq[q]
                    + dq[q + 1] * cq[q + 1]
                    + dq[q + 2] * cq[q + 2]
                    + dq[q + 3] * cq[q + 3])
                    .abs()
                    / (desired_norm * current_norm);
                let clamped = dot.clamp(-1.0, 1.0).min(1.0);
                2.0 * clamped.acos()
            } else {
                0.0
            };
            values.push(position_weight * position_error + rotation_weight * angle);
        }
        Ok(Tensor::new(batch_shape, values)?)
    }

    fn joint_shape(&self, q: &Tensor) -> RobotCheckerResult<[usize; 3]> {
        let shape = q.shape();
        if shape.len() != 3 {
            return Err(RobotCheckerError::value(
                "joint positions",
                format!("must have shape [batch, horizon, dof], got {:?}", shape),
            ));
        }
        if shape[2] != self.kinematics.dof() {
            return Err(RobotCheckerError::value(
                "joint positions",
                format!("expected dof {}, got {}", self.kinematics.dof(), shape[2]),
            ));
        }
        if shape[0] == 0 || shape[1] == 0 {
            return Err(RobotCheckerError::value(
                "joint positions",
                format!("batch and horizon must be positive, got {shape:?}"),
            ));
        }
        if !q.is_finite() {
            return Err(RobotCheckerError::value(
                "joint positions",
                "contains a non-finite value",
            ));
        }
        Ok([shape[0], shape[1], shape[2]])
    }

    fn env_indices(
        &self,
        batch: usize,
        env_query_idx: Option<&[u32]>,
    ) -> RobotCheckerResult<Vec<u32>> {
        match env_query_idx {
            None => Ok(vec![0; batch]),
            Some(indices) => {
                if indices.len() != batch {
                    return Err(RobotCheckerError::value(
                        "env_query_idx",
                        format!(
                            "expected [batch] with {batch} entries, got {}",
                            indices.len()
                        ),
                    ));
                }
                Ok(indices.to_vec())
            }
        }
    }

    fn env_for_sample(
        &self,
        env_query_idx: Option<&[u32]>,
        rows: usize,
    ) -> RobotCheckerResult<Option<Vec<u32>>> {
        match env_query_idx {
            None => Ok(None),
            Some(indices) if indices.len() == 1 => Ok(Some(vec![indices[0]; rows])),
            Some(indices) if indices.len() == rows => Ok(Some(indices.to_vec())),
            Some(indices) => Err(RobotCheckerError::value(
                "env_query_idx",
                format!(
                    "expected 1 or {rows} environment indices, got {}",
                    indices.len()
                ),
            )),
        }
    }

    fn generate_configs(&mut self, count: usize) -> RobotCheckerResult<Tensor> {
        let dof = self.kinematics.dof();
        let mut values = Vec::with_capacity(count * dof);
        for _ in 0..count {
            self.sampler_cursor = self.sampler_cursor.wrapping_add(1);
            let index = self.sampler_cursor;
            for joint in 0..dof {
                let unit = halton(index, self.primes[joint]);
                let (lower, upper) = self.limits[joint];
                values.push(lower + (upper - lower) * unit);
            }
        }
        Ok(Tensor::new(&[count, dof], values)?)
    }
}

/// First `count` primes, used as Halton bases for joint sampling.
fn first_primes(count: usize) -> Vec<u32> {
    let mut primes = Vec::with_capacity(count);
    let mut candidate = 2u32;
    while primes.len() < count {
        let mut is_prime = true;
        for &prime in &primes {
            if u64::from(prime) * u64::from(prime) > u64::from(candidate) {
                break;
            }
            if candidate.is_multiple_of(prime) {
                is_prime = false;
                break;
            }
        }
        if is_prime {
            primes.push(candidate);
        }
        candidate = candidate.saturating_add(1);
    }
    primes
}

/// Halton radical inverse of `index` in `base`, in `[0, 1)`.
fn halton(mut index: u64, base: u32) -> f32 {
    if index == 0 {
        return 0.0;
    }
    let base = u64::from(base);
    let mut fraction = 1.0f32;
    let mut result = 0.0f32;
    while index > 0 {
        fraction /= base as f32;
        result += fraction * (index % base) as f32;
        index /= base;
    }
    result
}
