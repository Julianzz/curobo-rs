// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the fixed-rate joint-target servo.
//!
//! Maps `curobo-core`'s [`ServoLimits`], [`ServoState`], [`ServoCommand`],
//! [`ServoStep`], and [`ServoEvent`] across the numpy boundary. Servo inputs
//! arrive as float32 numpy arrays and command/event outputs are exposed as
//! numpy arrays and read-only attributes, without importing torch.

use curobo_core::{
    JointTargetServo as CoreJointTargetServo, ServoCommand as CoreServoCommand,
    ServoEvent as CoreServoEvent, ServoLimits, ServoState, ServoStep as CoreServoStep,
};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::error::value_error;

fn rows_from_2d(array: PyReadonlyArray2<'_, f32>) -> Vec<Vec<f32>> {
    array
        .as_array()
        .rows()
        .into_iter()
        .map(|row| row.iter().copied().collect())
        .collect()
}

fn limit_pairs(rows: &[Vec<f32>]) -> Vec<(f32, f32)> {
    rows[0]
        .iter()
        .copied()
        .zip(rows[1].iter().copied())
        .collect()
}

fn limits_from_arrays(
    joint_names: Vec<String>,
    position: PyReadonlyArray2<'_, f32>,
    velocity: PyReadonlyArray2<'_, f32>,
    acceleration: PyReadonlyArray2<'_, f32>,
    jerk: PyReadonlyArray2<'_, f32>,
) -> PyResult<ServoLimits> {
    let position = rows_from_2d(position);
    let velocity = rows_from_2d(velocity);
    let acceleration = rows_from_2d(acceleration);
    let jerk = rows_from_2d(jerk);
    let dof = joint_names.len();
    for (name, rows) in [
        ("position", &position),
        ("velocity", &velocity),
        ("acceleration", &acceleration),
        ("jerk", &jerk),
    ] {
        if rows.len() != 2 {
            return Err(value_error(
                "joint servo limits",
                format!("joint_limits.{name} must have shape (2, {dof}), got {rows:?}"),
            ));
        }
        for row in rows {
            if row.len() != dof {
                return Err(value_error(
                    "joint servo limits",
                    format!(
                        "joint_limits.{name} must have shape (2, {dof}), got row width {}",
                        row.len()
                    ),
                ));
            }
        }
    }
    let limits = ServoLimits::new(
        joint_names,
        position[0].clone(),
        position[1].clone(),
        limit_pairs(&velocity),
        limit_pairs(&acceleration),
        limit_pairs(&jerk),
    )
    .map_err(|error| value_error("joint servo limits", error))?;
    Ok(limits)
}

fn state_from_arrays(
    joint_names: Vec<String>,
    position: PyReadonlyArray2<'_, f32>,
    velocity: Option<PyReadonlyArray2<'_, f32>>,
) -> ServoState {
    let state = ServoState::from_rows(joint_names, rows_from_2d(position));
    match velocity {
        Some(velocity) => state.with_velocity(rows_from_2d(velocity)),
        None => state,
    }
}

/// A limit intervention reported by one servo tick.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone)]
pub(crate) struct ServoEvent {
    kind: &'static str,
    batch: usize,
    joint: usize,
    requested: f32,
    applied: f32,
}

#[pymethods]
impl ServoEvent {
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    #[getter]
    fn batch(&self) -> usize {
        self.batch
    }

    #[getter]
    fn joint(&self) -> usize {
        self.joint
    }

    #[getter]
    fn requested(&self) -> f32 {
        self.requested
    }

    #[getter]
    fn applied(&self) -> f32 {
        self.applied
    }
}

impl ServoEvent {
    fn from_core(event: &CoreServoEvent) -> Self {
        match *event {
            CoreServoEvent::PositionClamped {
                batch,
                joint,
                requested,
                applied,
            } => Self {
                kind: "position_clamped",
                batch,
                joint,
                requested,
                applied,
            },
        }
    }
}

/// A limit-respecting joint command with numpy array fields.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone)]
pub(crate) struct ServoCommand {
    joint_names: Vec<String>,
    position: Vec<Vec<f32>>,
    velocity: Vec<Vec<f32>>,
    acceleration: Vec<Vec<f32>>,
    jerk: Vec<Vec<f32>>,
}

#[pymethods]
impl ServoCommand {
    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.joint_names.clone()
    }

    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(PyArray2::from_vec2(py, &self.position)?)
    }

    #[getter]
    fn velocity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(PyArray2::from_vec2(py, &self.velocity)?)
    }

    #[getter]
    fn acceleration<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(PyArray2::from_vec2(py, &self.acceleration)?)
    }

    #[getter]
    fn jerk<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(PyArray2::from_vec2(py, &self.jerk)?)
    }
}

impl ServoCommand {
    fn from_core(command: &CoreServoCommand) -> Self {
        Self {
            joint_names: command.joint_names().to_vec(),
            position: command.position().to_vec(),
            velocity: command.velocity().to_vec(),
            acceleration: command.acceleration().to_vec(),
            jerk: command.jerk().to_vec(),
        }
    }
}

/// Result of one servo tick: the command and the limit interventions.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone)]
pub(crate) struct ServoStep {
    command: ServoCommand,
    events: Vec<ServoEvent>,
}

#[pymethods]
impl ServoStep {
    #[getter]
    fn command(&self) -> ServoCommand {
        self.command.clone()
    }

    #[getter]
    fn events(&self) -> Vec<ServoEvent> {
        self.events.clone()
    }
}

impl ServoStep {
    fn from_core(step: &CoreServoStep) -> Self {
        Self {
            command: ServoCommand::from_core(step.command()),
            events: step.events().iter().map(ServoEvent::from_core).collect(),
        }
    }
}

/// Fixed-rate servo that smooths one joint target into limited commands.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct JointTargetServo {
    servo: CoreJointTargetServo,
}

#[pymethods]
impl JointTargetServo {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (joint_names, position, velocity, acceleration, jerk, servo_dt_s=0.02, kp=8.0, kd=0.1))]
    fn new(
        joint_names: Vec<String>,
        position: PyReadonlyArray2<'_, f32>,
        velocity: PyReadonlyArray2<'_, f32>,
        acceleration: PyReadonlyArray2<'_, f32>,
        jerk: PyReadonlyArray2<'_, f32>,
        servo_dt_s: f32,
        kp: f32,
        kd: f32,
    ) -> PyResult<Self> {
        let limits = limits_from_arrays(joint_names, position, velocity, acceleration, jerk)?;
        let servo = CoreJointTargetServo::new(limits, servo_dt_s, kp, kd)
            .map_err(|error| value_error("joint servo", error))?;
        Ok(Self { servo })
    }

    fn reset(
        &mut self,
        joint_names: Vec<String>,
        position: PyReadonlyArray2<'_, f32>,
        velocity: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<()> {
        let state = state_from_arrays(joint_names, position, velocity);
        self.servo
            .reset(&state)
            .map_err(|error| value_error("joint servo reset", error))
    }

    fn set_target(
        &mut self,
        joint_names: Vec<String>,
        position: PyReadonlyArray2<'_, f32>,
        velocity: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<()> {
        let state = state_from_arrays(joint_names, position, velocity);
        self.servo
            .set_target(&state)
            .map_err(|error| value_error("joint servo set_target", error))
    }

    fn command_state(&self) -> PyResult<ServoCommand> {
        self.servo
            .command_state()
            .map(|command| ServoCommand::from_core(&command))
            .map_err(|error| value_error("joint servo command_state", error))
    }

    fn step(
        &mut self,
        joint_names: Vec<String>,
        position: PyReadonlyArray2<'_, f32>,
        velocity: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<ServoStep> {
        let state = state_from_arrays(joint_names, position, velocity);
        self.servo
            .step(&state)
            .map(|step| ServoStep::from_core(&step))
            .map_err(|error| value_error("joint servo step", error))
    }

    fn batch_size(&self) -> PyResult<usize> {
        self.servo
            .batch_size()
            .map_err(|error| value_error("joint servo batch_size", error))
    }

    #[getter]
    fn dof(&self) -> usize {
        self.servo.dof()
    }

    #[getter]
    fn servo_dt_s(&self) -> f32 {
        self.servo.servo_dt_s()
    }

    #[getter]
    fn kp(&self) -> f32 {
        self.servo.kp()
    }

    #[getter]
    fn kd(&self) -> f32 {
        self.servo.kd()
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.servo.limits().joint_names().to_vec()
    }
}
