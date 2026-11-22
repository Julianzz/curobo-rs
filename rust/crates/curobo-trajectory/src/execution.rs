// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Step-wise execution over an interpolated joint trajectory.
//!
//! This mirrors `TrajectoryExecutionManager` in
//! `curobo/_src/trajectory/trajectory_execution_manager.py`: it keeps the state
//! trajectory a planner produced and the action buffer an MPC loop will reuse,
//! and exposes one command at a time up to `interpolation_steps` commands past
//! `command_start_idx`. The manager only indexes and copies caller values into
//! caller buffers; it performs no device call, no stream query, and no
//! synchronization, so a controller can compose it with its own stream policy.
//!
//! Rollout metrics are deliberately not stored here: they belong to the rollout
//! that produced them (`curobo-cost::RolloutMetrics`), and holding them would
//! make this crate depend on the cost pipeline for a field no execution method
//! reads. The Python class stores them only so `get_current_metrics` can return
//! what the caller already owns.

use crate::error::TrajectoryError;
use crate::state_buffer::{JointStateBuffer, require_shape};
use curobo_types::{JointState, RobotState, Tensor};

/// Indexed execution of one interpolated trajectory.
///
/// A manager holds at most one state trajectory, one action trajectory, and one
/// robot-state trajectory at a time, matching the Python lifetime where a new
/// solve replaces the previous buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajectoryExecutionManager {
    interpolation_steps: usize,
    command_start_idx: usize,
    command_end_idx: usize,
    current_command_idx: usize,
    state_trajectory: Option<JointState>,
    action_trajectory: Option<Tensor>,
    robot_state_trajectory: Option<RobotState>,
}

impl TrajectoryExecutionManager {
    /// Build a manager over an interpolation window.
    ///
    /// `command_end_idx` defaults to two interpolation windows past
    /// `command_start_idx`, the Python default that preserves the existing
    /// non-offset behavior.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for zero interpolation steps or
    /// an end index before the start index.
    pub fn new(
        interpolation_steps: usize,
        command_start_idx: usize,
        command_end_idx: Option<usize>,
    ) -> Result<Self, TrajectoryError> {
        if interpolation_steps == 0 {
            return Err(TrajectoryError::InvalidValue {
                what: "execution.interpolation_steps",
                detail: "must be at least one command per window".to_owned(),
            });
        }
        let command_end_idx =
            command_end_idx.unwrap_or_else(|| interpolation_steps.saturating_mul(2));
        if command_end_idx < command_start_idx {
            return Err(TrajectoryError::InvalidValue {
                what: "execution.command_end_idx",
                detail: format!(
                    "end index {command_end_idx} precedes start index {command_start_idx}"
                ),
            });
        }
        Ok(Self {
            interpolation_steps,
            command_start_idx,
            command_end_idx,
            current_command_idx: 0,
            state_trajectory: None,
            action_trajectory: None,
            robot_state_trajectory: None,
        })
    }

    /// First state-trajectory index exposed as a command.
    pub fn command_start_idx(&self) -> usize {
        self.command_start_idx
    }

    /// End index of the command sequence.
    pub fn command_end_idx(&self) -> usize {
        self.command_end_idx
    }

    /// Number of commands in one interpolation window.
    pub fn interpolation_steps(&self) -> usize {
        self.interpolation_steps
    }

    /// Commands already handed out since the last buffer update.
    pub fn current_command_idx(&self) -> usize {
        self.current_command_idx
    }

    /// Replace the state and action trajectories and reset the command index.
    ///
    /// The action trajectory is `[batch, actions, dof]` and the state
    /// trajectory is `[batch, states, dof]`; both must share the batch and joint
    /// dimensions. Buffers are taken by value, so no copy happens here.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for a non-rank-3 layout or a
    /// batch/joint mismatch between the two trajectories.
    pub fn update_state_action_buffers(
        &mut self,
        state_trajectory: JointState,
        action_trajectory: Tensor,
    ) -> Result<(), TrajectoryError> {
        require_rank_three(
            "execution.state_trajectory",
            state_trajectory.position().shape(),
        )?;
        require_rank_three("execution.action_trajectory", action_trajectory.shape())?;
        let state_shape = state_trajectory.position().shape();
        let action_shape = action_trajectory.shape();
        if state_shape[0] != action_shape[0] || state_shape[2] != action_shape[2] {
            return Err(TrajectoryError::InvalidValue {
                what: "execution.action_trajectory",
                detail: format!(
                    "expected batch {} and joint {} to match the state trajectory, got {:?}",
                    state_shape[0], state_shape[2], action_shape
                ),
            });
        }
        self.state_trajectory = Some(state_trajectory);
        self.action_trajectory = Some(action_trajectory);
        self.current_command_idx = 0;
        Ok(())
    }

    /// Replace the action trajectory, dropping the state trajectory and index.
    ///
    /// The Python `update_action_buffer` reads only the action buffer for the
    /// next window, so it clears the state trajectory as well.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for a non-rank-3 action buffer.
    pub fn update_action_buffer(
        &mut self,
        action_trajectory: Tensor,
    ) -> Result<(), TrajectoryError> {
        require_rank_three("execution.action_trajectory", action_trajectory.shape())?;
        self.action_trajectory = Some(action_trajectory);
        self.state_trajectory = None;
        self.current_command_idx = 0;
        Ok(())
    }

    /// Store the robot-state trajectory a caller wants to sequence.
    pub fn update_robot_state_trajectory(&mut self, robot_state_trajectory: RobotState) {
        self.robot_state_trajectory = Some(robot_state_trajectory);
    }

    /// Whether an action buffer is present.
    pub fn has_valid_action_buffer(&self) -> bool {
        self.action_trajectory.is_some()
    }

    /// Whether a robot-state trajectory is present.
    pub fn has_valid_robot_state_trajectory(&self) -> bool {
        self.robot_state_trajectory.is_some()
    }

    /// Whether another command remains in the current interpolation window.
    pub fn has_valid_next_command(&self) -> bool {
        self.has_valid_action_buffer() && self.current_command_idx < self.interpolation_steps
    }

    /// Borrowed action buffer `[batch, actions, dof]`.
    pub fn action_buffer(&self) -> Option<&Tensor> {
        self.action_trajectory.as_ref()
    }

    /// Borrowed robot-state trajectory.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] when no robot-state trajectory
    /// was stored.
    pub fn robot_state_sequence(&self) -> Result<&RobotState, TrajectoryError> {
        self.robot_state_trajectory
            .as_ref()
            .ok_or_else(|| missing_buffer("execution.robot_state_trajectory"))
    }

    /// Copy the next command into `out` and advance the command index.
    ///
    /// `out` is `[batch, dof]` with a time step exactly when the state
    /// trajectory carries one. The index advances only after a successful copy,
    /// so a failed call leaves the manager where it was.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] without an action buffer or a
    /// state trajectory, when the requested index is outside the horizon, when
    /// `out` lacks a required derivative, or when its time-step presence differs
    /// from the trajectory; and a shape failure for an `out` of the wrong shape.
    pub fn next_command_into(&mut self, out: &mut JointStateBuffer) -> Result<(), TrajectoryError> {
        if !self.has_valid_action_buffer() {
            return Err(missing_buffer("execution.action_trajectory"));
        }
        let trajectory = self
            .state_trajectory
            .as_ref()
            .ok_or_else(|| missing_buffer("execution.state_trajectory"))?;
        let horizon = self
            .command_start_idx
            .checked_add(self.current_command_idx)
            .ok_or_else(|| TrajectoryError::InvalidValue {
                what: "execution.command_idx",
                detail: "command index overflows usize".to_owned(),
            })?;
        copy_horizon(trajectory, horizon, out)?;
        self.current_command_idx += 1;
        Ok(())
    }

    /// Copy the command sequence `[start, end)` into `out`.
    ///
    /// The end index is clamped to the state horizon, matching Python slicing.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] without an action buffer or a
    /// state trajectory, for a start index past the horizon, or for a missing
    /// derivative or mismatched time step; and a shape failure when `out` is not
    /// `[batch, end - start, dof]`.
    pub fn command_sequence_into(&self, out: &mut JointStateBuffer) -> Result<(), TrajectoryError> {
        if !self.has_valid_action_buffer() {
            return Err(missing_buffer("execution.action_trajectory"));
        }
        let trajectory = self
            .state_trajectory
            .as_ref()
            .ok_or_else(|| missing_buffer("execution.state_trajectory"))?;
        let steps = horizon(trajectory)?.1;
        let end = self.command_end_idx.min(steps);
        if self.command_start_idx > end {
            return Err(TrajectoryError::InvalidValue {
                what: "execution.command_start_idx",
                detail: format!(
                    "start index {} is past the horizon {steps}",
                    self.command_start_idx
                ),
            });
        }
        copy_range(trajectory, self.command_start_idx, end, out)
    }

    /// Copy the action window shifted by one action into `out`.
    ///
    /// The window index is `current_command_idx / interpolation_steps`, and the
    /// last action repeats the previous one, as the Python `roll(-1)` plus
    /// last-row assignment produces.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] without an action buffer, when
    /// the action window is past the buffer, or for a non-rank-3 action buffer;
    /// and a shape failure when `out` does not match the action buffer.
    pub fn shifted_action_buffer_into(&self, out: &mut Tensor) -> Result<(), TrajectoryError> {
        let action = self
            .action_trajectory
            .as_ref()
            .ok_or_else(|| missing_buffer("execution.action_trajectory"))?;
        let shape = action.shape();
        require_rank_three("execution.action_trajectory", shape)?;
        require_shape("execution.shifted_action_buffer", shape, out.shape())?;
        let action_index = self.current_command_idx / self.interpolation_steps;
        if action_index >= shape[1] {
            return Err(TrajectoryError::InvalidValue {
                what: "execution.action_index",
                detail: format!("window {action_index} is outside {} actions", shape[1]),
            });
        }
        let dof = shape[2];
        let source = action.data();
        let target = out.data_mut();
        for batch in 0..shape[0] {
            for index in 0..shape[1] {
                let from = if shape[1] > 1 {
                    (index + 1).min(shape[1] - 1)
                } else {
                    0
                };
                let source_row = (batch * shape[1] + from) * dof;
                let target_row = (batch * shape[1] + index) * dof;
                target[target_row..target_row + dof]
                    .copy_from_slice(&source[source_row..source_row + dof]);
            }
        }
        Ok(())
    }

    /// Drop every buffer and reset the command index.
    pub fn reset(&mut self) {
        self.state_trajectory = None;
        self.action_trajectory = None;
        self.robot_state_trajectory = None;
        self.current_command_idx = 0;
    }
}

/// Typed failure for an operation that needs a buffer the manager lacks.
fn missing_buffer(what: &'static str) -> TrajectoryError {
    TrajectoryError::InvalidValue {
        what,
        detail: "no buffer is stored; update it before asking for a command".to_owned(),
    }
}

/// Require a `[batch, steps, dof]` layout.
fn require_rank_three(what: &'static str, shape: &[usize]) -> Result<(), TrajectoryError> {
    if shape.len() == 3 {
        return Ok(());
    }
    Err(TrajectoryError::InvalidValue {
        what,
        detail: format!("expected [batch, steps, dof], got {shape:?}"),
    })
}

/// Batch, horizon, and joint dimension of a state trajectory.
fn horizon(trajectory: &JointState) -> Result<(usize, usize, usize), TrajectoryError> {
    let shape = trajectory.position().shape();
    require_rank_three("execution.state_trajectory", shape)?;
    Ok((shape[0], shape[1], shape[2]))
}

/// The four derivative tensors a copy needs.
struct Derivatives<'a> {
    position: &'a Tensor,
    velocity: &'a Tensor,
    acceleration: &'a Tensor,
    jerk: &'a Tensor,
}

impl<'a> Derivatives<'a> {
    fn of(trajectory: &'a JointState) -> Result<Self, TrajectoryError> {
        Ok(Self {
            position: trajectory.position(),
            velocity: require_derivative(trajectory.velocity(), "velocity")?,
            acceleration: require_derivative(trajectory.acceleration(), "acceleration")?,
            jerk: require_derivative(trajectory.jerk(), "jerk")?,
        })
    }
}

/// Require a state trajectory to carry one derivative.
fn require_derivative<'a>(
    tensor: Option<&'a Tensor>,
    what: &'static str,
) -> Result<&'a Tensor, TrajectoryError> {
    tensor.ok_or_else(|| TrajectoryError::InvalidValue {
        what: "execution.state_trajectory",
        detail: format!("{what} must be present to copy a command"),
    })
}

/// Copy one horizon index of a `[batch, steps, dof]` state into `[batch, dof]`.
fn copy_horizon(
    trajectory: &JointState,
    index: usize,
    out: &mut JointStateBuffer,
) -> Result<(), TrajectoryError> {
    let (batch, steps, dof) = horizon(trajectory)?;
    if index >= steps {
        return Err(TrajectoryError::InvalidValue {
            what: "execution.command_idx",
            detail: format!("index {index} is outside a horizon of {steps}"),
        });
    }
    require_shape("execution.command", &[batch, dof], out.shape())?;
    copy_step(trajectory, index, 1, out, true)
}

/// Copy the horizon range `[start, end)` of a state into `[batch, end-start, dof]`.
fn copy_range(
    trajectory: &JointState,
    start: usize,
    end: usize,
    out: &mut JointStateBuffer,
) -> Result<(), TrajectoryError> {
    let (batch, steps, dof) = horizon(trajectory)?;
    if end > steps || start > end {
        return Err(TrajectoryError::InvalidValue {
            what: "execution.command_sequence",
            detail: format!("range [{start}, {end}) is outside a horizon of {steps}"),
        });
    }
    require_shape(
        "execution.command_sequence",
        &[batch, end - start, dof],
        out.shape(),
    )?;
    copy_step(trajectory, start, end - start, out, false)
}

/// Copy `count` steps starting at `start` into a buffer whose horizon is `count`.
fn copy_step(
    trajectory: &JointState,
    start: usize,
    count: usize,
    out: &mut JointStateBuffer,
    single: bool,
) -> Result<(), TrajectoryError> {
    let (batch, steps, dof) = horizon(trajectory)?;
    let source = Derivatives::of(trajectory)?;
    if out.dt().is_some() != trajectory.dt().is_some() {
        return Err(TrajectoryError::InvalidValue {
            what: "execution.command",
            detail: "the time step must be present exactly when the trajectory has one".to_owned(),
        });
    }
    if let (Some(dt), Some(buffer)) = (trajectory.dt(), out.dt_mut()) {
        require_shape("execution.command.dt", &[batch], dt.shape())?;
        buffer.data_mut().copy_from_slice(dt.data());
    }
    let (position, velocity, acceleration, jerk) = out.tensors_mut();
    let target = [
        position.data_mut(),
        velocity.data_mut(),
        acceleration.data_mut(),
        jerk.data_mut(),
    ];
    let sources = [
        &source.position,
        &source.velocity,
        &source.acceleration,
        &source.jerk,
    ];
    for (source, target) in sources.into_iter().zip(target) {
        for row in 0..batch {
            let source_offset = (row * steps + start) * dof;
            let target_offset = if single { row * dof } else { row * count * dof };
            let length = count * dof;
            target[target_offset..target_offset + length]
                .copy_from_slice(&source.data()[source_offset..source_offset + length]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_types::Tensor;

    fn state(batch: usize, steps: usize, dof: usize) -> JointState {
        let data: Vec<f32> = (0..batch * steps * dof).map(|value| value as f32).collect();
        JointState::new(
            Tensor::new(&[batch, steps, dof], data.clone()).unwrap(),
            Some(Tensor::new(&[batch, steps, dof], data.clone()).unwrap()),
            Some(Tensor::new(&[batch, steps, dof], data.clone()).unwrap()),
            Some(Tensor::new(&[batch, steps, dof], data).unwrap()),
            Some(Tensor::filled(&[batch], 0.02).unwrap()),
            None,
        )
        .unwrap()
    }

    fn actions(batch: usize, steps: usize, dof: usize) -> Tensor {
        Tensor::new(
            &[batch, steps, dof],
            (0..batch * steps * dof)
                .map(|value| 10.0 + value as f32)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn commands_advance_and_stop_at_the_window() {
        let mut manager = TrajectoryExecutionManager::new(2, 0, None).unwrap();
        manager
            .update_state_action_buffers(state(1, 6, 2), actions(1, 3, 2))
            .unwrap();
        assert!(manager.has_valid_next_command());
        let mut command = JointStateBuffer::zeros(&[1], 2, true).unwrap();
        manager.next_command_into(&mut command).unwrap();
        assert_eq!(command.position().data(), [0.0, 1.0]);
        manager.next_command_into(&mut command).unwrap();
        assert_eq!(command.position().data(), [2.0, 3.0]);
        assert!(!manager.has_valid_next_command());
        assert_eq!(manager.command_end_idx(), 4);
    }

    #[test]
    fn the_shifted_window_repeats_its_last_action() {
        let mut manager = TrajectoryExecutionManager::new(2, 0, None).unwrap();
        manager.update_action_buffer(actions(1, 3, 1)).unwrap();
        let mut shifted = Tensor::zeros(&[1, 3, 1]).unwrap();
        manager.shifted_action_buffer_into(&mut shifted).unwrap();
        assert_eq!(shifted.data(), [11.0, 12.0, 12.0]);
    }

    #[test]
    fn missing_buffers_are_typed_failures() {
        let manager = TrajectoryExecutionManager::new(1, 0, None).unwrap();
        let mut command = JointStateBuffer::zeros(&[1], 2, false).unwrap();
        assert!(manager.clone().next_command_into(&mut command).is_err());
        assert!(manager.robot_state_sequence().is_err());
        assert!(!manager.has_valid_next_command());
    }
}
