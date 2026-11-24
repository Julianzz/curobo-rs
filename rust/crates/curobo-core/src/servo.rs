// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-rate joint-target servo for active-joint command smoothing.
//!
//! Ports curobo._src.util.joint_target_servo.JointTargetServo: the servo tracks
//! one joint-space target, and each call to [`JointTargetServo::step`] produces
//! the next command for one fixed control tick by applying position feedback and
//! the joint's position, velocity, acceleration, and jerk limits already
//! accumulated in the command state. It is not a trajectory queue and it reads no
//! clock: the caller drives it at the rate set by [`JointTargetServo::servo_dt_s`].
//!
//! The Python servo returns a boolean mask for clamped joints. The port reports
//! the same clamp as a [`ServoEvent`] carrying the requested and applied values,
//! so a caller can log or escalate it without inspecting the command.
//!
//! States are batch rows in the servo's own joint order: `position[batch][joint]`.
//! A single-stream servo uses one row. Each step allocates its per-tick row
//! buffers, as the Python implementation allocates per-step tensors.

use thiserror::Error;

/// Smallest denominator used when scaling a candidate toward a limit.
const MIN_RATE: f32 = 1.0e-8;

/// A servo input or state was rejected.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ServoError {
    /// A scalar parameter was not positive.
    #[error("{name} must be positive, got {value}")]
    NonPositive {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// A scalar parameter was not finite.
    #[error("{name} must be finite, got {value}")]
    NonFiniteScalar {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// A limit table had the wrong length.
    #[error("{name} has {got} values; expected {expected}")]
    DimensionMismatch {
        /// Table or state name.
        name: String,
        /// Number of active joints.
        expected: usize,
        /// Number of values supplied.
        got: usize,
    },
    /// A required table or state was empty.
    #[error("{name} must not be empty")]
    Empty {
        /// Table or state name.
        name: String,
    },
    /// A joint's lower position limit exceeded its upper limit.
    #[error("joint {joint}: lower position limit {lower} exceeds upper limit {upper}")]
    InvertedPositionLimits {
        /// Joint name.
        joint: String,
        /// Lower limit.
        lower: f32,
        /// Upper limit.
        upper: f32,
    },
    /// A joint's symmetric motion limit was not positive.
    #[error("{name} for joint {joint} must be positive, got {value}")]
    NonPositiveLimit {
        /// Limit name.
        name: &'static str,
        /// Joint name.
        joint: String,
        /// Rejected value.
        value: f32,
    },
    /// A joint limit table contained a non-finite value.
    #[error("{name} for joint {joint} must be finite, got {value}")]
    NonFiniteLimit {
        /// Limit name.
        name: &'static str,
        /// Joint name.
        joint: String,
        /// Rejected value.
        value: f32,
    },
    /// A joint state contained a non-finite value.
    #[error("{name}[{batch}][{joint}] must be finite")]
    NonFinite {
        /// State name.
        name: String,
        /// Batch row.
        batch: usize,
        /// Joint index within the row.
        joint: usize,
    },
    /// The state's joint names did not match the servo's.
    #[error("joint names do not match the servo: expected {expected:?}, got {got:?}")]
    JointNamesMismatch {
        /// Servo joint names.
        expected: Vec<String>,
        /// Supplied joint names.
        got: Vec<String>,
    },
    /// A batch had the wrong number of rows.
    #[error("{name} has {got} rows; expected {expected}")]
    BatchMismatch {
        /// State name.
        name: String,
        /// Rows in the command state.
        expected: usize,
        /// Rows supplied.
        got: usize,
    },
    /// A required velocity was missing.
    #[error("{name} must be set")]
    MissingVelocity {
        /// Missing field.
        name: String,
    },
    /// No target had been set.
    #[error("no target: call set_target or reset first")]
    NoTarget,
    /// No command state had been initialized.
    #[error("no command state: call step or reset first")]
    NoCommandState,
}

/// Active-joint position and symmetric motion limits.
#[derive(Clone, Debug, PartialEq)]
pub struct ServoLimits {
    joint_names: Vec<String>,
    position_min: Vec<f32>,
    position_max: Vec<f32>,
    velocity_max: Vec<f32>,
    acceleration_max: Vec<f32>,
    jerk_max: Vec<f32>,
}

impl ServoLimits {
    /// Build limits from active-joint tables.
    ///
    /// `velocity`, `acceleration`, and `jerk` are `(lower, upper)` pairs; each
    /// becomes the symmetric magnitude `min(|lower|, |upper|)`, as the Python
    /// servo does.
    ///
    /// # Errors
    ///
    /// Rejects an empty joint list, a table whose length differs from the joint
    /// count, a non-finite value, inverted position limits, and a non-positive
    /// velocity, acceleration, or jerk magnitude.
    pub fn new(
        joint_names: Vec<String>,
        position_min: Vec<f32>,
        position_max: Vec<f32>,
        velocity: Vec<(f32, f32)>,
        acceleration: Vec<(f32, f32)>,
        jerk: Vec<(f32, f32)>,
    ) -> Result<Self, ServoError> {
        let dof = joint_names.len();
        if dof == 0 {
            return Err(ServoError::Empty {
                name: "joint_names".to_owned(),
            });
        }
        check_len("position_min", dof, position_min.len())?;
        check_len("position_max", dof, position_max.len())?;
        check_len("velocity", dof, velocity.len())?;
        check_len("acceleration", dof, acceleration.len())?;
        check_len("jerk", dof, jerk.len())?;
        for joint in 0..dof {
            let lower = position_min[joint];
            let upper = position_max[joint];
            for (name, value) in [("position_min", lower), ("position_max", upper)] {
                if !value.is_finite() {
                    return Err(ServoError::NonFiniteLimit {
                        name,
                        joint: joint_names[joint].clone(),
                        value,
                    });
                }
            }
            if lower > upper {
                return Err(ServoError::InvertedPositionLimits {
                    joint: joint_names[joint].clone(),
                    lower,
                    upper,
                });
            }
        }
        Ok(Self {
            velocity_max: symmetric_limits(&velocity, "velocity", &joint_names)?,
            acceleration_max: symmetric_limits(&acceleration, "acceleration", &joint_names)?,
            jerk_max: symmetric_limits(&jerk, "jerk", &joint_names)?,
            joint_names,
            position_min,
            position_max,
        })
    }

    /// Active joint names in servo order.
    #[must_use]
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Number of active joints.
    #[must_use]
    pub fn dof(&self) -> usize {
        self.joint_names.len()
    }

    /// Lower position limits per joint.
    #[must_use]
    pub fn position_min(&self) -> &[f32] {
        &self.position_min
    }

    /// Upper position limits per joint.
    #[must_use]
    pub fn position_max(&self) -> &[f32] {
        &self.position_max
    }

    /// Velocity magnitudes per joint.
    #[must_use]
    pub fn velocity_max(&self) -> &[f32] {
        &self.velocity_max
    }

    /// Acceleration magnitudes per joint.
    #[must_use]
    pub fn acceleration_max(&self) -> &[f32] {
        &self.acceleration_max
    }

    /// Jerk magnitudes per joint.
    #[must_use]
    pub fn jerk_max(&self) -> &[f32] {
        &self.jerk_max
    }
}

/// A joint state in servo order: `position[batch][joint]` plus optional velocity.
#[derive(Clone, Debug, PartialEq)]
pub struct ServoState {
    joint_names: Vec<String>,
    position: Vec<Vec<f32>>,
    velocity: Option<Vec<Vec<f32>>>,
}

impl ServoState {
    /// One command stream from a flat position vector.
    #[must_use]
    pub fn new(joint_names: Vec<String>, position: Vec<f32>) -> Self {
        Self {
            joint_names,
            position: vec![position],
            velocity: None,
        }
    }

    /// Several independent streams, one position vector per row.
    #[must_use]
    pub fn from_rows(joint_names: Vec<String>, position: Vec<Vec<f32>>) -> Self {
        Self {
            joint_names,
            position,
            velocity: None,
        }
    }

    /// Attach velocity rows.
    #[must_use]
    pub fn with_velocity(mut self, velocity: Vec<Vec<f32>>) -> Self {
        self.velocity = Some(velocity);
        self
    }

    /// Joint names in row order.
    #[must_use]
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Position rows.
    #[must_use]
    pub fn position(&self) -> &[Vec<f32>] {
        &self.position
    }

    /// Velocity rows, when supplied.
    #[must_use]
    pub fn velocity(&self) -> Option<&[Vec<f32>]> {
        self.velocity.as_deref()
    }
}

/// A limit-respecting joint command produced for one servo tick.
#[derive(Clone, Debug, PartialEq)]
pub struct ServoCommand {
    joint_names: Vec<String>,
    position: Vec<Vec<f32>>,
    velocity: Vec<Vec<f32>>,
    acceleration: Vec<Vec<f32>>,
    jerk: Vec<Vec<f32>>,
}

impl ServoCommand {
    /// Joint names in row order.
    #[must_use]
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Commanded position rows.
    #[must_use]
    pub fn position(&self) -> &[Vec<f32>] {
        &self.position
    }

    /// Commanded velocity rows.
    #[must_use]
    pub fn velocity(&self) -> &[Vec<f32>] {
        &self.velocity
    }

    /// Commanded acceleration rows.
    #[must_use]
    pub fn acceleration(&self) -> &[Vec<f32>] {
        &self.acceleration
    }

    /// Commanded jerk rows.
    #[must_use]
    pub fn jerk(&self) -> &[Vec<f32>] {
        &self.jerk
    }
}

/// A limit intervention performed while producing a command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ServoEvent {
    /// A command position crossed a joint limit and was clamped to it.
    ///
    /// The same event covers the initialization clamp, when the first step
    /// starts from a measured state outside the position limits.
    PositionClamped {
        /// Batch row.
        batch: usize,
        /// Joint index within the row.
        joint: usize,
        /// Position the step asked for.
        requested: f32,
        /// Position actually commanded.
        applied: f32,
    },
}

/// Result of one servo tick: the command and the limits it had to apply.
#[derive(Clone, Debug, PartialEq)]
pub struct ServoStep {
    command: ServoCommand,
    events: Vec<ServoEvent>,
}

impl ServoStep {
    /// Command produced for this tick.
    #[must_use]
    pub fn command(&self) -> &ServoCommand {
        &self.command
    }

    /// Limit interventions reported for this tick.
    #[must_use]
    pub fn events(&self) -> &[ServoEvent] {
        &self.events
    }
}

/// Fixed-rate servo that smooths one joint target into limited commands.
#[derive(Clone, Debug)]
pub struct JointTargetServo {
    limits: ServoLimits,
    servo_dt_s: f32,
    kp: f32,
    kd: f32,
    q_cmd: Option<Vec<Vec<f32>>>,
    qd_cmd: Option<Vec<Vec<f32>>>,
    qdd_cmd: Option<Vec<Vec<f32>>>,
    jerk_cmd: Option<Vec<Vec<f32>>>,
    q_target: Option<Vec<Vec<f32>>>,
    qd_target: Option<Vec<Vec<f32>>>,
    target_has_velocity: bool,
}

impl JointTargetServo {
    /// Servo with explicit tick duration and gains.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite or non-positive tick duration and non-finite gains.
    pub fn new(limits: ServoLimits, servo_dt_s: f32, kp: f32, kd: f32) -> Result<Self, ServoError> {
        if !servo_dt_s.is_finite() {
            return Err(ServoError::NonFiniteScalar {
                name: "servo_dt_s",
                value: servo_dt_s,
            });
        }
        if servo_dt_s <= 0.0 {
            return Err(ServoError::NonPositive {
                name: "servo_dt_s",
                value: servo_dt_s,
            });
        }
        for (name, value) in [("kp", kp), ("kd", kd)] {
            if !value.is_finite() {
                return Err(ServoError::NonFiniteScalar { name, value });
            }
        }
        Ok(Self {
            limits,
            servo_dt_s,
            kp,
            kd,
            q_cmd: None,
            qd_cmd: None,
            qdd_cmd: None,
            jerk_cmd: None,
            q_target: None,
            qd_target: None,
            target_has_velocity: false,
        })
    }

    /// Servo with the Python defaults: a 0.02 s tick, `kp = 8.0`, `kd = 0.1`.
    ///
    /// # Errors
    ///
    /// Same as [`JointTargetServo::new`]; the defaults are always valid.
    pub fn with_default_gains(limits: ServoLimits) -> Result<Self, ServoError> {
        Self::new(limits, 0.02, 8.0, 0.1)
    }

    /// Active-joint limits of this servo.
    #[must_use]
    pub fn limits(&self) -> &ServoLimits {
        &self.limits
    }

    /// Number of active joints.
    #[must_use]
    pub fn dof(&self) -> usize {
        self.limits.dof()
    }

    /// Fixed tick duration in seconds.
    #[must_use]
    pub fn servo_dt_s(&self) -> f32 {
        self.servo_dt_s
    }

    /// Position feedback gain.
    #[must_use]
    pub fn kp(&self) -> f32 {
        self.kp
    }

    /// Measured-velocity damping gain.
    #[must_use]
    pub fn kd(&self) -> f32 {
        self.kd
    }

    /// Number of command streams of the initialized command state.
    ///
    /// # Errors
    ///
    /// Returns [`ServoError::NoCommandState`] before any step or reset.
    pub fn batch_size(&self) -> Result<usize, ServoError> {
        self.q_cmd
            .as_ref()
            .map(Vec::len)
            .ok_or(ServoError::NoCommandState)
    }

    /// Replace the command state and hold it as the current target.
    ///
    /// # Errors
    ///
    /// Rejects joint names, shapes, or values that do not match this servo.
    pub fn reset(&mut self, command_state: &ServoState) -> Result<(), ServoError> {
        self.validate_state(command_state, "command_state")?;
        let position = command_state.position().to_vec();
        let velocity = match command_state.velocity() {
            Some(velocity) => velocity.to_vec(),
            None => zeros_like(&position),
        };
        self.q_cmd = Some(position.clone());
        self.qd_cmd = Some(velocity.clone());
        self.qdd_cmd = Some(zeros_like(&position));
        self.jerk_cmd = Some(zeros_like(&position));
        self.q_target = Some(position);
        self.qd_target = Some(velocity);
        self.target_has_velocity = command_state.velocity().is_some();
        Ok(())
    }

    /// Replace the target used by future steps without touching the command state.
    ///
    /// # Errors
    ///
    /// Rejects joint names, shapes, or values that do not match this servo or its
    /// initialized batch.
    pub fn set_target(&mut self, target_state: &ServoState) -> Result<(), ServoError> {
        self.validate_state(target_state, "target_state")?;
        let expected_batch = match (&self.q_cmd, &self.q_target) {
            (Some(command), _) => Some(command.len()),
            (None, Some(target)) => Some(target.len()),
            (None, None) => None,
        };
        if let Some(expected) = expected_batch {
            let got = target_state.position().len();
            if got != expected {
                return Err(ServoError::BatchMismatch {
                    name: "target_state.position".to_owned(),
                    expected,
                    got,
                });
            }
        }
        self.q_target = Some(target_state.position().to_vec());
        self.qd_target = Some(match target_state.velocity() {
            Some(velocity) => velocity.to_vec(),
            None => zeros_like(target_state.position()),
        });
        self.target_has_velocity = target_state.velocity().is_some();
        Ok(())
    }

    /// Copy of the current command state.
    ///
    /// # Errors
    ///
    /// Returns [`ServoError::NoCommandState`] before any step or reset.
    pub fn command_state(&self) -> Result<ServoCommand, ServoError> {
        Ok(ServoCommand {
            joint_names: self.limits.joint_names.clone(),
            position: self
                .q_cmd
                .as_ref()
                .ok_or(ServoError::NoCommandState)?
                .clone(),
            velocity: self
                .qd_cmd
                .as_ref()
                .ok_or(ServoError::NoCommandState)?
                .clone(),
            acceleration: self
                .qdd_cmd
                .as_ref()
                .ok_or(ServoError::NoCommandState)?
                .clone(),
            jerk: self
                .jerk_cmd
                .as_ref()
                .ok_or(ServoError::NoCommandState)?
                .clone(),
        })
    }

    /// Produce the next command for one fixed servo tick.
    ///
    /// The first call starts the command state from the measured state, clamped
    /// to the position limits; later calls continue from the previous command.
    ///
    /// # Errors
    ///
    /// Returns [`ServoError::NoTarget`] before a target is set, a typed mismatch
    /// error for states that do not belong to this servo, and
    /// [`ServoError::MissingVelocity`] when the measured velocity is absent.
    pub fn step(&mut self, measured_state: &ServoState) -> Result<ServoStep, ServoError> {
        let target = self.q_target.as_ref().ok_or(ServoError::NoTarget)?.clone();
        let target_velocity = self.qd_target.as_ref().ok_or(ServoError::NoTarget)?.clone();
        self.validate_state(measured_state, "measured_state")?;
        let measured_velocity =
            measured_state
                .velocity()
                .ok_or_else(|| ServoError::MissingVelocity {
                    name: "measured_state.velocity".to_owned(),
                })?;
        let expected_batch = match &self.q_cmd {
            Some(command) => command.len(),
            None => target.len(),
        };
        if measured_state.position().len() != expected_batch {
            return Err(ServoError::BatchMismatch {
                name: "measured_state.position".to_owned(),
                expected: expected_batch,
                got: measured_state.position().len(),
            });
        }
        if measured_velocity.len() != expected_batch {
            return Err(ServoError::BatchMismatch {
                name: "measured_state.velocity".to_owned(),
                expected: expected_batch,
                got: measured_velocity.len(),
            });
        }

        let dof = self.limits.dof();
        let dt = self.servo_dt_s;
        let (kp, kd) = (self.kp, self.kd);
        let target_has_velocity = self.target_has_velocity;
        let q_min = self.limits.position_min.clone();
        let q_max = self.limits.position_max.clone();
        let mut events = Vec::new();

        if self.q_cmd.is_none() {
            let mut command_position = Vec::with_capacity(expected_batch);
            for (batch, row) in measured_state.position().iter().enumerate() {
                command_position.push(clamp_to_limits(row, &q_min, &q_max, batch, &mut events));
            }
            self.qd_cmd = Some(measured_velocity.to_vec());
            self.qdd_cmd = Some(zeros_like(measured_state.position()));
            self.jerk_cmd = Some(zeros_like(measured_state.position()));
            self.q_cmd = Some(command_position);
        }

        let q_cmd = self.q_cmd.as_ref().ok_or(ServoError::NoCommandState)?;
        let qd_cmd = self.qd_cmd.as_ref().ok_or(ServoError::NoCommandState)?;
        let qdd_cmd = self.qdd_cmd.as_ref().ok_or(ServoError::NoCommandState)?;

        let mut next_position = Vec::with_capacity(expected_batch);
        let mut next_velocity = Vec::with_capacity(expected_batch);
        let mut next_acceleration = Vec::with_capacity(expected_batch);
        let mut next_jerk = Vec::with_capacity(expected_batch);
        for batch in 0..expected_batch {
            let measured_q = &measured_state.position()[batch];
            let measured_qd = &measured_velocity[batch];
            let previous_q = &q_cmd[batch];
            let previous_qd = &qd_cmd[batch];
            let previous_qdd = &qdd_cmd[batch];
            let target_q = &target[batch];
            let target_qd = &target_velocity[batch];

            let q_error: Vec<f32> = (0..dof)
                .map(|joint| target_q[joint] - measured_q[joint])
                .collect();
            let mut desired_qd: Vec<f32> = (0..dof)
                .map(|joint| target_qd[joint] + kp * q_error[joint] - kd * measured_qd[joint])
                .collect();
            if !target_has_velocity {
                let stop_speed: Vec<f32> = q_error
                    .iter()
                    .zip(&self.limits.acceleration_max)
                    .map(|(error, limit)| (2.0 * limit * error.abs()).max(0.0).sqrt())
                    .collect();
                scale_to_limit(&mut desired_qd, &stop_speed);
            }
            scale_to_limit(&mut desired_qd, &self.limits.velocity_max);
            let mut desired_qdd: Vec<f32> = (0..dof)
                .map(|joint| (desired_qd[joint] - previous_qd[joint]) / dt)
                .collect();
            scale_to_limit(&mut desired_qdd, &self.limits.acceleration_max);
            let mut limited_jerk: Vec<f32> = (0..dof)
                .map(|joint| (desired_qdd[joint] - previous_qdd[joint]) / dt)
                .collect();
            scale_to_limit(&mut limited_jerk, &self.limits.jerk_max);
            let limited_qdd: Vec<f32> = (0..dof)
                .map(|joint| previous_qdd[joint] + dt * limited_jerk[joint])
                .collect();
            let limited_qd: Vec<f32> = (0..dof)
                .map(|joint| previous_qd[joint] + dt * limited_qdd[joint])
                .collect();
            let candidate: Vec<f32> = (0..dof)
                .map(|joint| previous_q[joint] + dt * limited_qd[joint])
                .collect();
            let (limited_q, clamped) = limit_position(previous_q, &candidate, &q_min, &q_max);
            let mut row_velocity: Vec<f32> = (0..dof)
                .map(|joint| (limited_q[joint] - previous_q[joint]) / dt)
                .collect();
            let mut row_acceleration: Vec<f32> = (0..dof)
                .map(|joint| (row_velocity[joint] - previous_qd[joint]) / dt)
                .collect();
            let mut row_jerk: Vec<f32> = (0..dof)
                .map(|joint| (row_acceleration[joint] - previous_qdd[joint]) / dt)
                .collect();
            for joint in 0..dof {
                if clamped[joint] {
                    // A clamped joint stops: its derivatives describe no motion.
                    row_velocity[joint] = 0.0;
                    row_acceleration[joint] = 0.0;
                    row_jerk[joint] = 0.0;
                    events.push(ServoEvent::PositionClamped {
                        batch,
                        joint,
                        requested: candidate[joint],
                        applied: limited_q[joint],
                    });
                }
            }
            next_position.push(limited_q);
            next_velocity.push(row_velocity);
            next_acceleration.push(row_acceleration);
            next_jerk.push(row_jerk);
        }

        self.q_cmd = Some(next_position);
        self.qd_cmd = Some(next_velocity);
        self.qdd_cmd = Some(next_acceleration);
        self.jerk_cmd = Some(next_jerk);
        Ok(ServoStep {
            command: self.command_state()?,
            events,
        })
    }

    fn validate_state(&self, state: &ServoState, prefix: &str) -> Result<(), ServoError> {
        if state.joint_names() != self.limits.joint_names() {
            return Err(ServoError::JointNamesMismatch {
                expected: self.limits.joint_names.clone(),
                got: state.joint_names().to_vec(),
            });
        }
        let dof = self.limits.dof();
        check_rows(state.position(), dof, &format!("{prefix}.position"))?;
        if let Some(velocity) = state.velocity() {
            check_rows(velocity, dof, &format!("{prefix}.velocity"))?;
            if velocity.len() != state.position().len() {
                return Err(ServoError::BatchMismatch {
                    name: format!("{prefix}.velocity"),
                    expected: state.position().len(),
                    got: velocity.len(),
                });
            }
        }
        Ok(())
    }
}

fn check_len(name: &'static str, expected: usize, got: usize) -> Result<(), ServoError> {
    if got != expected {
        return Err(ServoError::DimensionMismatch {
            name: name.to_owned(),
            expected,
            got,
        });
    }
    Ok(())
}

fn symmetric_limits(
    pairs: &[(f32, f32)],
    name: &'static str,
    joint_names: &[String],
) -> Result<Vec<f32>, ServoError> {
    let mut limits = Vec::with_capacity(pairs.len());
    for (joint, (lower, upper)) in pairs.iter().enumerate() {
        for value in [*lower, *upper] {
            if !value.is_finite() {
                return Err(ServoError::NonFiniteLimit {
                    name,
                    joint: joint_names[joint].clone(),
                    value,
                });
            }
        }
        let limit = lower.abs().min(upper.abs());
        if limit <= 0.0 {
            return Err(ServoError::NonPositiveLimit {
                name,
                joint: joint_names[joint].clone(),
                value: limit,
            });
        }
        limits.push(limit);
    }
    Ok(limits)
}

fn check_rows(rows: &[Vec<f32>], dof: usize, name: &str) -> Result<(), ServoError> {
    if rows.is_empty() {
        return Err(ServoError::Empty {
            name: name.to_owned(),
        });
    }
    for (batch, row) in rows.iter().enumerate() {
        if row.len() != dof {
            return Err(ServoError::DimensionMismatch {
                name: name.to_owned(),
                expected: dof,
                got: row.len(),
            });
        }
        for (joint, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(ServoError::NonFinite {
                    name: name.to_owned(),
                    batch,
                    joint,
                });
            }
        }
    }
    Ok(())
}

fn zeros_like(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    rows.iter().map(|row| vec![0.0; row.len()]).collect()
}

/// Scale each value to stay inside the per-joint absolute limit.
fn scale_to_limit(values: &mut [f32], limits: &[f32]) {
    let mut scale = 1.0_f32;
    for (value, limit) in values.iter().zip(limits) {
        scale = scale.min(limit / value.abs().max(MIN_RATE));
    }
    let scale = scale.clamp(0.0, 1.0);
    for value in values.iter_mut() {
        *value *= scale;
    }
}

/// Limit a candidate position to the joint limits.
///
/// Returns the limited position and the joints whose candidate crossed a limit.
fn limit_position(
    previous: &[f32],
    candidate: &[f32],
    q_min: &[f32],
    q_max: &[f32],
) -> (Vec<f32>, Vec<bool>) {
    let mut scale = 1.0_f32;
    let mut clamped = Vec::with_capacity(previous.len());
    for (joint, value) in candidate.iter().enumerate() {
        let delta = value - previous[joint];
        let mut joint_clamped = false;
        if *value > q_max[joint] {
            scale = scale.min((q_max[joint] - previous[joint]) / delta.max(MIN_RATE));
            joint_clamped = true;
        }
        if *value < q_min[joint] {
            scale = scale.min((q_min[joint] - previous[joint]) / delta.min(-MIN_RATE));
            joint_clamped = true;
        }
        clamped.push(joint_clamped);
    }
    let scale = scale.clamp(0.0, 1.0);
    let limited = previous
        .iter()
        .enumerate()
        .map(|(joint, value)| value + scale * (candidate[joint] - value))
        .collect();
    (limited, clamped)
}

fn clamp_to_limits(
    measured: &[f32],
    q_min: &[f32],
    q_max: &[f32],
    batch: usize,
    events: &mut Vec<ServoEvent>,
) -> Vec<f32> {
    let mut clamped = Vec::with_capacity(measured.len());
    for (joint, value) in measured.iter().enumerate() {
        let limited = value.clamp(q_min[joint], q_max[joint]);
        if limited != *value {
            events.push(ServoEvent::PositionClamped {
                batch,
                joint,
                requested: *value,
                applied: limited,
            });
        }
        clamped.push(limited);
    }
    clamped
}
