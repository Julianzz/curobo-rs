// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Goal buffers for solvers.
//!
//! [`GoalManager`] mirrors the reusable part of `curobo/_src/solver/manager_goal.py`:
//! the first request allocates a [`GoalBuffer`] for a [`SolveSpec`], and later
//! requests update that buffer in place when the spec and the present goal kinds
//! are unchanged. A request that only shrinks the goal set reuses the buffer by
//! copying the new goals into the first slots and repeating the first goal for
//! the remaining slots, so a planner built for a larger goal set keeps its
//! buffers. A goal set that grows, or a different batch, seed count, or horizon,
//! or a goal kind appearing or disappearing, reallocates and reports `true` from
//! [`GoalManager::update_goal_buffer`].
//!
//! Goal tool poses are cloned into the buffer, matching the Python comment that
//! the goal manager owns the tensors so approach planning cannot overwrite the
//! caller's grasp poses. Padding matches links by frame name, not by tensor
//! index, so a reordered tool-frame list cannot silently pair the wrong goals.
//!
//! The Python `GoalRegistry` and `ToolRelativeTransformTarget` paths are not
//! modelled here: the Rust solvers pass goal poses and joint states directly, and
//! relative-transform targets arrive with the cost inputs of the task that owns
//! them.

use curobo_types::{GoalToolPose, Tensor};

use crate::error::OptimError;

/// Problem metadata a solver uses to size its goal and seed buffers.
///
/// Mirrors the sizing fields of `curobo/_src/solver/solve_state.py`: `multi_env`
/// is true when `num_envs != 1` and `batch_mode` when `batch_size > 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveSpec {
    batch_size: usize,
    num_envs: usize,
    num_goalset: usize,
    num_seeds: Option<usize>,
    tool_frames: Vec<String>,
}

impl SolveSpec {
    /// Builds a spec with one goal set and no seed count set yet.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] for a zero batch size or environment count.
    pub fn new(batch_size: usize, num_envs: usize) -> Result<Self, OptimError> {
        if batch_size == 0 {
            return Err(OptimError::Config {
                field: "solve batch_size",
                requirement: "positive",
                value: 0.0,
            });
        }
        if num_envs == 0 {
            return Err(OptimError::Config {
                field: "solve num_envs",
                requirement: "positive",
                value: 0.0,
            });
        }
        Ok(Self {
            batch_size,
            num_envs,
            num_goalset: 1,
            num_seeds: None,
            tool_frames: Vec::new(),
        })
    }

    /// Sets the seed count per problem.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] when `num_seeds` is zero.
    pub fn with_seeds(mut self, num_seeds: usize) -> Result<Self, OptimError> {
        if num_seeds == 0 {
            return Err(OptimError::Config {
                field: "solve num_seeds",
                requirement: "positive",
                value: 0.0,
            });
        }
        self.num_seeds = Some(num_seeds);
        Ok(self)
    }

    /// Sets the number of goals per problem.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] when `num_goalset` is zero.
    pub fn with_goalset(mut self, num_goalset: usize) -> Result<Self, OptimError> {
        if num_goalset == 0 {
            return Err(OptimError::Config {
                field: "solve num_goalset",
                requirement: "positive",
                value: 0.0,
            });
        }
        self.num_goalset = num_goalset;
        Ok(self)
    }

    /// Takes the goal-set count and tool frames from `poses`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when the pose batch differs from
    /// [`SolveSpec::batch_size`].
    pub fn with_goal_poses(mut self, poses: &GoalToolPose) -> Result<Self, OptimError> {
        if poses.batch_size() != self.batch_size {
            return Err(OptimError::Shape {
                what: "goal pose batch",
                expected: self.batch_size,
                found: poses.batch_size(),
            });
        }
        self.num_goalset = poses.num_goalset();
        self.tool_frames = poses.tool_frames().to_vec();
        Ok(self)
    }

    /// Sets the tracked tool frames.
    pub fn with_tool_frames(mut self, tool_frames: Vec<String>) -> Self {
        self.tool_frames = tool_frames;
        self
    }

    /// Number of problems.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Number of environments.
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Number of goals per problem.
    pub fn num_goalset(&self) -> usize {
        self.num_goalset
    }

    /// Seeds per problem, when set.
    pub fn num_seeds(&self) -> Option<usize> {
        self.num_seeds
    }

    /// Whether problems use different environments.
    pub fn multi_env(&self) -> bool {
        self.num_envs != 1
    }

    /// Whether there is more than one problem.
    pub fn batch_mode(&self) -> bool {
        self.batch_size > 1
    }

    /// Tracked tool frames.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Total optimization problems including seeds.
    pub fn ik_batch_size(&self) -> Option<usize> {
        self.num_seeds.map(|seeds| seeds * self.batch_size)
    }
}

/// A joint-space goal or start state: positions `[batch, dof]` and optional `dt` `[batch]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalState {
    /// Flattened `[batch, dof]` positions.
    pub position: Vec<f32>,
    /// Optional per-problem time since the state was observed.
    pub dt: Option<Vec<f32>>,
}

impl GoalState {
    /// Builds a state from flattened positions.
    pub fn from_position(position: Vec<f32>) -> Self {
        Self { position, dt: None }
    }

    /// Attaches per-problem timesteps.
    pub fn with_dt(mut self, dt: Vec<f32>) -> Self {
        self.dt = Some(dt);
        self
    }
}

/// Allocated goal tensors of one solve spec.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalBuffer {
    /// Spec the buffer was allocated for.
    pub spec: SolveSpec,
    /// Tool-pose goals, cloned from the caller.
    pub goal_tool_poses: Option<GoalToolPose>,
    /// Explicit joint goal.
    pub goal_js: Option<GoalState>,
    /// Start state.
    pub current_js: Option<GoalState>,
    /// Seed goal state used by trajectory seeds.
    pub seed_goal_js: Option<GoalState>,
    /// Time since the current state was observed, `[batch]`.
    pub current_state_dt: Option<Vec<f32>>,
}

/// One request's goal inputs.
#[derive(Debug, Clone, Default)]
pub struct GoalInputs {
    /// Tool-pose goals.
    pub goal_tool_poses: Option<GoalToolPose>,
    /// Explicit joint goal.
    pub goal_js: Option<GoalState>,
    /// Start state.
    pub current_js: Option<GoalState>,
    /// Seed goal state.
    pub seed_goal_js: Option<GoalState>,
    /// Explicit time since the current state was observed, `[batch]`.
    pub current_state_dt: Option<Vec<f32>>,
}

impl GoalInputs {
    /// Builds inputs with only tool-pose goals.
    pub fn from_poses(poses: GoalToolPose) -> Self {
        Self {
            goal_tool_poses: Some(poses),
            ..Self::default()
        }
    }
}

/// Stateful goal-buffer owner used by a solver.
#[derive(Debug, Clone, Default)]
pub struct GoalManager {
    spec: Option<SolveSpec>,
    buffer: Option<GoalBuffer>,
    col: Vec<usize>,
}

impl GoalManager {
    /// Builds an uninitialized manager; the first goal request allocates.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a goal buffer, replacing any previous one.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] when the spec has no seed count or a
    /// state's length is inconsistent, and [`OptimError::Shape`] for a pose
    /// batch or goal-set mismatch.
    pub fn create_goal_buffer(
        &mut self,
        spec: SolveSpec,
        inputs: GoalInputs,
    ) -> Result<&GoalBuffer, OptimError> {
        if spec.num_seeds.is_none() {
            return Err(OptimError::GoalState {
                what: "number of seeds is not set",
            });
        }
        if let Some(poses) = &inputs.goal_tool_poses {
            if poses.batch_size() != spec.batch_size {
                return Err(OptimError::Shape {
                    what: "goal pose batch",
                    expected: spec.batch_size,
                    found: poses.batch_size(),
                });
            }
            if poses.num_goalset() != spec.num_goalset {
                return Err(OptimError::GoalState {
                    what: "goal pose goal-set count does not match the solve spec",
                });
            }
        }
        let mut dof = None;
        for state in [
            inputs.goal_js.as_ref(),
            inputs.current_js.as_ref(),
            inputs.seed_goal_js.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let state_dof = validate_state(state, spec.batch_size)?;
            match dof {
                None => dof = Some(state_dof),
                Some(known) if known != state_dof => {
                    return Err(OptimError::GoalState {
                        what: "goal joint states disagree on the joint dimension",
                    });
                }
                Some(_) => {}
            }
        }
        let current_state_dt = inputs.current_state_dt.or_else(|| {
            inputs
                .current_js
                .as_ref()
                .and_then(|state| state.dt.clone())
        });
        if let Some(dt) = &current_state_dt
            && dt.len() != spec.batch_size
        {
            return Err(OptimError::Shape {
                what: "current_state_dt",
                expected: spec.batch_size,
                found: dt.len(),
            });
        }
        self.col = (0..spec.batch_size).collect();
        self.buffer = Some(GoalBuffer {
            spec: spec.clone(),
            goal_tool_poses: inputs.goal_tool_poses,
            goal_js: inputs.goal_js,
            current_js: inputs.current_js,
            seed_goal_js: inputs.seed_goal_js,
            current_state_dt,
        });
        self.spec = Some(spec);
        Ok(self.buffer.as_ref().expect("the buffer was just set"))
    }

    /// Updates the goal buffer, reallocating only when required.
    ///
    /// Returns the buffer and whether a new allocation replaced the previous
    /// one.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] or [`OptimError::Shape`] when an
    /// in-place update would change a tensor shape, which Python rejects through
    /// `copy_`; callers that need a different shape must let the goal kinds or
    /// spec change so the buffer reallocates.
    pub fn update_goal_buffer(
        &mut self,
        spec: SolveSpec,
        mut inputs: GoalInputs,
    ) -> Result<(&GoalBuffer, bool), OptimError> {
        let mut reallocate = match (&self.spec, &self.buffer) {
            (None, _) | (_, None) => true,
            (Some(_), Some(buffer)) => {
                (buffer.goal_js.is_none() && inputs.goal_js.is_some())
                    || (buffer.goal_tool_poses.is_none() && inputs.goal_tool_poses.is_some())
                    || (buffer.current_js.is_none() && inputs.current_js.is_some())
                    || (buffer.seed_goal_js.is_none() && inputs.seed_goal_js.is_some())
                    || match (&inputs.goal_tool_poses, &buffer.goal_tool_poses) {
                        (Some(poses), Some(current)) => poses.horizon() != current.horizon(),
                        _ => false,
                    }
            }
        };

        if !reallocate {
            let current_spec = self.spec.as_ref().expect("checked above");
            if current_spec != &spec {
                let buffer = self.buffer.as_ref().expect("checked above");
                match padded_goal_poses(&spec, buffer, inputs.goal_tool_poses.as_ref()) {
                    Some(padded) => inputs.goal_tool_poses = Some(padded),
                    None => reallocate = true,
                }
            }
        }

        if reallocate {
            self.create_goal_buffer(spec, inputs)?;
            return Ok((self.buffer.as_ref().expect("the buffer was just set"), true));
        }

        let buffer = self.buffer.as_mut().expect("checked above");
        let carried_dt = inputs
            .current_js
            .as_ref()
            .and_then(|state| state.dt.clone());
        if let Some(state) = inputs.current_js {
            copy_state(buffer, "current state", &state, GoalKind::Current)?;
        }
        if let Some(state) = inputs.goal_js {
            copy_state(buffer, "goal state", &state, GoalKind::Goal)?;
        }
        if let Some(poses) = inputs.goal_tool_poses {
            let current = buffer
                .goal_tool_poses
                .as_ref()
                .ok_or(OptimError::GoalState {
                    what: "goal link poses are not initialized in the goal buffer",
                })?;
            if !same_frames(poses.tool_frames(), current.tool_frames()) {
                return Err(OptimError::GoalState {
                    what: "goal link poses do not match the existing goal buffer",
                });
            }
            if poses.shape() != current.shape() {
                return Err(OptimError::Shape {
                    what: "goal link pose shape",
                    expected: current.position().data().len(),
                    found: poses.position().data().len(),
                });
            }
            buffer.goal_tool_poses = Some(poses);
        }
        if let Some(state) = inputs.seed_goal_js {
            copy_state(buffer, "seed goal state", &state, GoalKind::SeedGoal)?;
        }
        let effective_dt = inputs.current_state_dt.or(carried_dt);
        if let Some(dt) = effective_dt {
            if dt.len() != spec.batch_size {
                return Err(OptimError::Shape {
                    what: "current_state_dt",
                    expected: spec.batch_size,
                    found: dt.len(),
                });
            }
            buffer.current_state_dt = Some(dt);
        }
        Ok((buffer, false))
    }

    /// Updates only the tool-pose goals of an initialized buffer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] when the buffer is uninitialized, the
    /// frames differ, or the update would reallocate, matching
    /// `GoalManager.update_goal_tool_poses`.
    pub fn update_goal_tool_poses(
        &mut self,
        poses: GoalToolPose,
    ) -> Result<&GoalBuffer, OptimError> {
        let spec = self.spec.clone().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let buffer = self.buffer.as_ref().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        if let Some(current) = &buffer.goal_tool_poses {
            if !same_frames(poses.tool_frames(), current.tool_frames()) {
                return Err(OptimError::GoalState {
                    what: "goal link poses do not match the existing goal buffer",
                });
            }
            if poses.position().shape() != current.position().shape()
                || poses.quaternion().shape() != current.quaternion().shape()
            {
                return Err(OptimError::GoalState {
                    what: "shape of goal link poses does not match the existing goal buffer",
                });
            }
        }
        let (_, reallocated) = self.update_goal_buffer(
            spec,
            GoalInputs {
                goal_tool_poses: Some(poses),
                ..GoalInputs::default()
            },
        )?;
        if reallocated {
            return Err(OptimError::GoalState {
                what: "goal link poses do not match the existing goal buffer",
            });
        }
        Ok(self
            .buffer
            .as_ref()
            .expect("the buffer exists after the update"))
    }

    /// Updates only the start state of an initialized buffer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] when the buffer is uninitialized or the
    /// state shape does not match.
    pub fn update_current_state(&mut self, state: GoalState) -> Result<&GoalBuffer, OptimError> {
        let spec = self.spec.clone().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let buffer = self.buffer.as_ref().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let current = buffer.current_js.as_ref().ok_or(OptimError::GoalState {
            what: "current state is not initialized in the goal buffer",
        })?;
        if validate_state(&state, spec.batch_size)? != validate_state(current, spec.batch_size)? {
            return Err(OptimError::GoalState {
                what: "current state does not match the existing goal buffer",
            });
        }
        let (_, reallocated) = self.update_goal_buffer(
            spec,
            GoalInputs {
                current_js: Some(state),
                ..GoalInputs::default()
            },
        )?;
        if reallocated {
            return Err(OptimError::GoalState {
                what: "current state does not match the existing goal buffer",
            });
        }
        Ok(self
            .buffer
            .as_ref()
            .expect("the buffer exists after the update"))
    }

    /// Updates only the joint goal of an initialized buffer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] when the buffer is uninitialized or the
    /// state shape does not match.
    pub fn update_goal_state(&mut self, state: GoalState) -> Result<&GoalBuffer, OptimError> {
        let spec = self.spec.clone().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let buffer = self.buffer.as_ref().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let current = buffer.goal_js.as_ref().ok_or(OptimError::GoalState {
            what: "goal state is not initialized in the goal buffer",
        })?;
        if validate_state(&state, spec.batch_size)? != validate_state(current, spec.batch_size)? {
            return Err(OptimError::GoalState {
                what: "goal state does not match the existing goal buffer",
            });
        }
        let (_, reallocated) = self.update_goal_buffer(
            spec,
            GoalInputs {
                goal_js: Some(state),
                ..GoalInputs::default()
            },
        )?;
        if reallocated {
            return Err(OptimError::GoalState {
                what: "goal state does not match the existing goal buffer",
            });
        }
        Ok(self
            .buffer
            .as_ref()
            .expect("the buffer exists after the update"))
    }

    /// Updates only the per-seed trajectory timestep of the seed goal state.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] when the buffer, the seed goal state,
    /// or its `dt` is missing, and [`OptimError::Shape`] when `dt` has the wrong
    /// length.
    pub fn update_seed_goal_dt(&mut self, dt: &[f32]) -> Result<&GoalBuffer, OptimError> {
        let buffer = self.buffer.as_mut().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })?;
        let seed_goal = buffer.seed_goal_js.as_mut().ok_or(OptimError::GoalState {
            what: "seed_goal_js is None in the goal buffer",
        })?;
        let current_dt = seed_goal.dt.as_mut().ok_or(OptimError::GoalState {
            what: "dt is None in seed_goal_js in the goal buffer",
        })?;
        if dt.len() != current_dt.len() {
            return Err(OptimError::Shape {
                what: "seed goal dt",
                expected: current_dt.len(),
                found: dt.len(),
            });
        }
        current_dt.copy_from_slice(dt);
        Ok(self.buffer.as_ref().expect("the buffer exists"))
    }

    /// The allocated goal buffer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] before the first request.
    pub fn goal_buffer(&self) -> Result<&GoalBuffer, OptimError> {
        self.buffer.as_ref().ok_or(OptimError::GoalState {
            what: "goal buffer has not been initialized",
        })
    }

    /// The spec of the allocated buffer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::GoalState`] before the first request.
    pub fn solve_state(&self) -> Result<&SolveSpec, OptimError> {
        self.spec.as_ref().ok_or(OptimError::GoalState {
            what: "solve state has not been initialized",
        })
    }

    /// Batch-index helper column `0..batch_size`.
    pub fn batch_helper(&self) -> &[usize] {
        &self.col
    }

    /// Batch size of the current solve, or zero before the first request.
    pub fn get_batch_size(&self) -> usize {
        self.spec.as_ref().map_or(0, SolveSpec::batch_size)
    }

    /// Total IK problems including seeds, or zero before the first request.
    pub fn get_ik_batch_size(&self) -> usize {
        self.spec
            .as_ref()
            .and_then(SolveSpec::ik_batch_size)
            .unwrap_or(0)
    }
}

/// Which joint state slot a copy updates.
#[derive(Clone, Copy)]
enum GoalKind {
    Current,
    Goal,
    SeedGoal,
}

fn validate_state(state: &GoalState, batch_size: usize) -> Result<usize, OptimError> {
    if state.position.is_empty() || !state.position.len().is_multiple_of(batch_size) {
        return Err(OptimError::Shape {
            what: "goal state position",
            expected: batch_size,
            found: state.position.len(),
        });
    }
    if let Some(dt) = &state.dt
        && dt.len() != batch_size
    {
        return Err(OptimError::Shape {
            what: "goal state dt",
            expected: batch_size,
            found: dt.len(),
        });
    }
    Ok(state.position.len() / batch_size)
}

fn copy_state(
    buffer: &mut GoalBuffer,
    label: &'static str,
    state: &GoalState,
    kind: GoalKind,
) -> Result<(), OptimError> {
    let slot = match kind {
        GoalKind::Current => &mut buffer.current_js,
        GoalKind::Goal => &mut buffer.goal_js,
        GoalKind::SeedGoal => &mut buffer.seed_goal_js,
    };
    let target = slot.as_mut().ok_or(OptimError::GoalState { what: label })?;
    if target.position.len() != state.position.len() {
        return Err(OptimError::Shape {
            what: label,
            expected: target.position.len(),
            found: state.position.len(),
        });
    }
    if let (Some(target_dt), Some(dt)) = (&mut target.dt, &state.dt) {
        if target_dt.len() != dt.len() {
            return Err(OptimError::Shape {
                what: "goal state dt",
                expected: target_dt.len(),
                found: dt.len(),
            });
        }
        target_dt.copy_from_slice(dt);
    } else if target.dt.is_none() {
        target.dt = state.dt.clone();
    }
    target.position.copy_from_slice(&state.position);
    Ok(())
}

fn same_frames(left: &[String], right: &[String]) -> bool {
    let mut left = left.to_vec();
    let mut right = right.to_vec();
    left.sort();
    right.sort();
    left == right
}

/// Pads `poses` into the buffer's goal-set slots, matching links by frame name.
fn padded_goal_poses(
    spec: &SolveSpec,
    buffer: &GoalBuffer,
    poses: Option<&GoalToolPose>,
) -> Option<GoalToolPose> {
    let poses = poses?;
    let current = buffer.goal_tool_poses.as_ref()?;
    let current_spec = &buffer.spec;
    if poses.horizon() != current.horizon()
        || spec.batch_size != current_spec.batch_size
        || spec.num_seeds != current_spec.num_seeds
        || spec.num_seeds.is_none()
        || poses.batch_size() != spec.batch_size
        || poses.num_goalset() != spec.num_goalset
        || poses.num_goalset() > current.num_goalset()
        || !same_frames(poses.tool_frames(), current.tool_frames())
    {
        return None;
    }
    let (batch, horizon, links, goalset) = (
        current.batch_size(),
        current.horizon(),
        current.num_links(),
        current.num_goalset(),
    );
    let new_goals = poses.num_goalset();
    let mut position = Vec::with_capacity(batch * horizon * links * goalset * 3);
    let mut quaternion = Vec::with_capacity(batch * horizon * links * goalset * 4);
    for batch_index in 0..batch {
        for horizon_index in 0..horizon {
            for link_index in 0..links {
                let frame = &current.tool_frames()[link_index];
                let new_link = poses
                    .tool_frames()
                    .iter()
                    .position(|candidate| candidate == frame)?;
                for goal_index in 0..goalset {
                    let source_goal = if goal_index < new_goals {
                        goal_index
                    } else {
                        0
                    };
                    let offset = ((batch_index * horizon + horizon_index) * links + new_link)
                        * new_goals
                        + source_goal;
                    position
                        .extend_from_slice(&poses.position().data()[offset * 3..offset * 3 + 3]);
                    quaternion
                        .extend_from_slice(&poses.quaternion().data()[offset * 4..offset * 4 + 4]);
                }
            }
        }
    }
    let shape = [batch, horizon, links, goalset];
    let mut position_shape = shape.to_vec();
    position_shape.push(3);
    let mut quaternion_shape = shape.to_vec();
    quaternion_shape.push(4);
    GoalToolPose::new(
        current.tool_frames().to_vec(),
        Tensor::new(&position_shape, position).ok()?,
        Tensor::new(&quaternion_shape, quaternion).ok()?,
    )
    .ok()
}
