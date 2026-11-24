// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory kernel fixtures and the fixed-shape plan a caller captures.
//!
//! The six trajectory kernels share one [`TrajectoryShape`]: two lanes, a
//! twelve-point cubic polygon, three joints, nine native samples, and four
//! time-opt intervals. [`trajectory_fixtures`] builds each kernel's deterministic
//! launch from the tables `curobo-trajectory` computes on the host, so the
//! native reference, the portable device source, and the conformance suite read
//! one basis and indexing contract.
//!
//! [`TrajectoryPlan`] is the fixed-shape capture contract T46 wraps in a device
//! graph: [`TrajectoryPlan::capture`] pins the shape and
//! [`TrajectoryPlan::replay`] rejects a fixture whose control count changed or
//! whose inputs are non-finite with a typed [`KernelError`] instead of launching.

use curobo_trajectory::{
    QUADRATURE_NODES, SPEED_CONTROLS, TimeOptTables, TimingBasis, cubic_basis, span_coordinate,
    validate_control_count,
};

use crate::catalog::{CoreKernel, Subsystem};
use crate::cpu::Outputs;
use crate::device::KernelClient;
use crate::fixtures::{CoreShape, Fixture};
use crate::gpu::KernelError;

/// Lanes every trajectory fixture carries.
const BATCH: usize = 2;
/// Complete cubic control points of the shared polygon.
const CONTROLS: usize = 12;
/// Joint coordinates of the shared polygon.
const DOF: usize = 3;
/// Native samples and requested times of the shared shape.
const SAMPLES: usize = 9;
/// Uniform time-opt intervals of the shared shape.
const INTERVALS: usize = 4;

/// Uniform interval of the fixture's uniform-timing lane, in seconds.
const UNIFORM_DT: f32 = 0.02;

/// Extents of one trajectory kernel launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrajectoryShape {
    batch: usize,
    controls: usize,
    dof: usize,
    samples: usize,
    intervals: usize,
}

impl TrajectoryShape {
    /// Builds a shape from its extents.
    pub const fn new(
        batch: usize,
        controls: usize,
        dof: usize,
        samples: usize,
        intervals: usize,
    ) -> Self {
        Self {
            batch,
            controls,
            dof,
            samples,
            intervals,
        }
    }

    /// Number of trajectory lanes `B`.
    pub const fn batch(&self) -> usize {
        self.batch
    }

    /// Complete cubic control points `C`, boundary support included.
    pub const fn controls(&self) -> usize {
        self.controls
    }

    /// Joint coordinates `D`.
    pub const fn dof(&self) -> usize {
        self.dof
    }

    /// Native samples, constraint points, or requested times `N`.
    pub const fn samples(&self) -> usize {
        self.samples
    }

    /// Uniform time-opt intervals `G`.
    pub const fn intervals(&self) -> usize {
        self.intervals
    }

    /// Core fixture extents this shape describes.
    pub const fn core_shape(&self) -> CoreShape {
        CoreShape::trajectory(
            self.batch,
            self.dof,
            self.controls,
            self.samples,
            self.intervals,
        )
    }

    fn validate(&self) -> Result<(), KernelError> {
        if self.batch == 0 {
            return Err(KernelError::InvalidShape {
                reason: "a trajectory plan needs at least one lane",
            });
        }
        if self.dof == 0 {
            return Err(KernelError::InvalidShape {
                reason: "a trajectory plan needs at least one joint",
            });
        }
        if self.samples < 2 {
            return Err(KernelError::InvalidShape {
                reason: "a trajectory plan needs at least two samples",
            });
        }
        if self.intervals == 0 {
            return Err(KernelError::InvalidShape {
                reason: "a trajectory plan needs at least one time-opt interval",
            });
        }
        if validate_control_count(self.controls).is_err() {
            return Err(KernelError::InvalidShape {
                reason: "controls must be a complete cubic polygon of 12 to 1024 points",
            });
        }
        Ok(())
    }

    fn check(&self, found: CoreShape) -> Result<(), KernelError> {
        let extents = [
            ("batch", self.batch, found.batch),
            ("controls", self.controls, found.controls),
            ("dof", self.dof, found.dof),
            ("samples", self.samples, found.samples),
            ("intervals", self.intervals, found.intervals),
        ];
        for (what, expected, actual) in extents {
            if expected != actual {
                return Err(KernelError::ShapeChanged {
                    what,
                    expected,
                    found: actual,
                });
            }
        }
        Ok(())
    }
}

/// A trajectory kernel plan bound to one fixed shape.
///
/// The CubeCL client it wraps stays private to this crate, so a consumer names
/// no CubeCL type. T46 captures the launches this plan replays; the plan itself
/// only owns the capture-time shape check and the finite-input contract.
pub struct TrajectoryPlan {
    client: KernelClient,
    shape: TrajectoryShape,
}

impl TrajectoryPlan {
    /// Pins `shape` and takes ownership of `client`.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidShape`] for a shape the trajectory kernels
    /// cannot launch: no lane, no joint, fewer than two samples, no time-opt
    /// interval, or a control count outside the cubic polygon range.
    pub fn capture(client: KernelClient, shape: TrajectoryShape) -> Result<Self, KernelError> {
        shape.validate()?;
        Ok(Self { client, shape })
    }

    /// Shape captured by this plan.
    pub const fn shape(&self) -> TrajectoryShape {
        self.shape
    }

    /// Replays one trajectory fixture under the captured shape.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::NotTrajectory`] for a fixture of another
    /// subsystem, [`KernelError::ShapeChanged`] when any captured extent differs
    /// (the control count included), [`KernelError::NonFinite`] for a read
    /// binding that holds a non-finite value, and [`KernelError::Readback`] when
    /// a device output cannot be copied back.
    pub fn replay(&self, fixture: &Fixture) -> Result<Outputs, KernelError> {
        if fixture.kernel().subsystem() != Subsystem::Trajectory {
            return Err(KernelError::NotTrajectory {
                kernel: fixture.kernel().key(),
            });
        }
        self.shape.check(fixture.shape())?;
        for buffer in fixture.buffers() {
            if let Some(values) = buffer.data()
                && let Some(index) = values.iter().position(|value| !value.is_finite())
            {
                return Err(KernelError::NonFinite {
                    binding: buffer.name(),
                    index,
                });
            }
        }
        self.client.run(fixture)
    }
}

impl std::fmt::Debug for TrajectoryPlan {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TrajectoryPlan")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

/// The shared shape every trajectory fixture carries.
pub const fn trajectory_shape() -> TrajectoryShape {
    TrajectoryShape::new(BATCH, CONTROLS, DOF, SAMPLES, INTERVALS)
}

/// Conformance fixtures for every trajectory kernel.
///
/// The values are deterministic literals and the shared tables come from
/// `curobo-trajectory`, so a failure names the same index on every run.
pub fn trajectory_fixtures() -> Vec<Fixture> {
    let shape = trajectory_shape().core_shape();
    let controls = control_points();
    let (segments, local, basis) = evaluation_tables();
    let tables = time_tables();
    let (requested, seconds) = requested_times(&tables.time);
    vec![
        bspline_fixture(shape, &controls, &segments, &local, &basis),
        resample_fixture(shape),
        required_dt_fixture(shape),
        duration_fixture(shape, &tables.timing, &tables.weights),
        progress_fixture(
            shape,
            &tables.timing,
            &tables.time,
            &tables.polynomial,
            &tables.nodes,
            &tables.weights,
            &requested,
        ),
        interpolate_fixture(
            shape,
            InterpolateFixtureInputs {
                controls: &controls,
                timing: &tables.timing,
                time: &tables.time,
                polynomial: &tables.polynomial,
                nodes: &tables.nodes,
                weights: &tables.weights,
                seconds: &seconds,
            },
        ),
    ]
}

fn control_points() -> Vec<f32> {
    let mut controls = Vec::with_capacity(BATCH * CONTROLS * DOF);
    for lane in 0..BATCH {
        for control in 0..CONTROLS {
            let knot = control as f32;
            for joint in 0..DOF {
                controls.push(
                    0.10 * knot + 0.0001 * knot * knot * knot + 0.05 * joint as f32
                        - 0.02 * lane as f32,
                );
            }
        }
    }
    controls
}

fn evaluation_tables() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let progress = [0.0f32, 0.05, 0.15, 0.25, 0.35, 0.5, 0.61, 0.79, 1.0];
    let spans = CONTROLS - 3;
    let mut segments = Vec::with_capacity(SAMPLES);
    let mut local = Vec::with_capacity(SAMPLES);
    let mut basis = Vec::with_capacity(SAMPLES * 16);
    for value in &progress {
        let coordinate = span_coordinate(*value, spans);
        segments.push(coordinate.segment as f32);
        local.push(coordinate.local);
        let rows = cubic_basis(coordinate.local);
        for row in [rows.position, rows.velocity, rows.acceleration, rows.jerk] {
            basis.extend_from_slice(&row);
        }
    }
    (segments, local, basis)
}

struct TimeTables {
    timing: Vec<f32>,
    time: Vec<f32>,
    polynomial: Vec<f32>,
    nodes: Vec<f32>,
    weights: Vec<f32>,
}

fn time_tables() -> TimeTables {
    let tables = TimeOptTables::new(4, DOF, INTERVALS, false).expect("the time-opt tables build");
    let mut timing = Vec::with_capacity(BATCH * SPEED_CONTROLS);
    for lane in 0..BATCH {
        for control in 0..SPEED_CONTROLS {
            timing.push(1.0 + 0.20 * (control % 5) as f32 + 0.05 * lane as f32);
        }
    }
    let mut time = vec![0.0f32; BATCH * (INTERVALS + 1)];
    for lane in 0..BATCH {
        let mut elapsed = 0.0f32;
        for interval in 0..INTERVALS {
            let mut cell = 0.0f32;
            for node in 0..QUADRATURE_NODES {
                let row = interval * QUADRATURE_NODES + node;
                let first = tables.time_first()[row];
                let mut speed = 0.0f32;
                for slot in 0..4 {
                    speed += tables.time_basis()[row * 4 + slot]
                        * timing[lane * SPEED_CONTROLS + first + slot];
                }
                cell += tables.time_weights()[node] / speed.max(1.0e-20).sqrt();
            }
            elapsed += cell / INTERVALS as f32;
            time[lane * (INTERVALS + 1) + interval + 1] = elapsed;
        }
    }
    let basis = TimingBasis::new();
    let mut polynomial = vec![0.0f32; 29 * 4 * SPEED_CONTROLS];
    for (span, rows) in basis.polynomial().iter().enumerate() {
        for (power, row) in rows.iter().enumerate() {
            for (slot, value) in row.iter().enumerate() {
                polynomial[(span * 4 + power) * SPEED_CONTROLS + span + slot] = *value;
            }
        }
    }
    let nodes = tables.nodes().to_vec();
    let weights = tables.time_weights().to_vec();
    TimeTables {
        timing,
        time,
        polynomial,
        nodes,
        weights,
    }
}

fn requested_times(time: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut requested = Vec::with_capacity(BATCH * SAMPLES);
    for lane in 0..BATCH {
        let duration = time[lane * (INTERVALS + 1) + INTERVALS];
        for sample in 0..SAMPLES {
            requested.push(duration * sample as f32 / (SAMPLES - 1) as f32);
        }
    }
    let time_opt_shortest = (0..BATCH)
        .map(|lane| time[lane * (INTERVALS + 1) + INTERVALS])
        .fold(f32::INFINITY, f32::min);
    let shortest = time_opt_shortest.min(UNIFORM_DT * (CONTROLS - 3) as f32);
    let seconds = (0..SAMPLES)
        .map(|sample| shortest * sample as f32 / (SAMPLES - 1) as f32)
        .collect();
    (requested, seconds)
}

fn bspline_fixture(
    shape: CoreShape,
    controls: &[f32],
    segments: &[f32],
    local: &[f32],
    basis: &[f32],
) -> Fixture {
    Fixture::builder(CoreKernel::TrajectoryBsplineInterpolate, shape)
        .read("controls", controls.to_vec())
        .read("segments", segments.to_vec())
        .read("local", local.to_vec())
        .read("basis", basis.to_vec())
        .write("position", BATCH * SAMPLES * DOF)
        .write("velocity", BATCH * SAMPLES * DOF)
        .write("acceleration", BATCH * SAMPLES * DOF)
        .write("jerk", BATCH * SAMPLES * DOF)
        .build()
}

fn resample_fixture(shape: CoreShape) -> Fixture {
    let mut target = Vec::with_capacity(BATCH * SAMPLES * DOF);
    for lane in 0..BATCH {
        for sample in 0..SAMPLES {
            target.push(0.10 * sample as f32 + 0.01 * lane as f32);
            target.push(0.02 * sample as f32);
            let curvature = if lane == 0 {
                0.0
            } else {
                0.01 * sample as f32 * sample as f32 / SAMPLES as f32
            };
            target.push(curvature);
        }
    }
    let arc_progress = (0..SAMPLES)
        .map(|sample| sample as f32 / (SAMPLES - 1) as f32)
        .collect();
    Fixture::builder(CoreKernel::TrajectorySeedResample, shape)
        .read("target", target)
        .read("arc_progress", arc_progress)
        .write("arc_target", BATCH * SAMPLES * DOF)
        .build()
}

fn required_dt_fixture(shape: CoreShape) -> Fixture {
    let states = BATCH * SAMPLES * DOF;
    let mut velocity = Vec::with_capacity(states);
    let mut acceleration = Vec::with_capacity(states);
    let mut jerk = Vec::with_capacity(states);
    for index in 0..states {
        let value = ((index * 7) % 13) as f32 * 0.04 - 0.24;
        velocity.push(value);
        acceleration.push(value * 2.5);
        jerk.push(value * 6.0);
    }
    Fixture::builder(CoreKernel::TrajectorySeedRequiredDt, shape)
        .read("velocity", velocity)
        .read("acceleration", acceleration)
        .read("jerk", jerk)
        .read("max_velocity", vec![0.5, 0.4, 0.6])
        .read("max_acceleration", vec![2.0, 3.0, 2.5])
        .read("max_jerk", vec![10.0, 12.0, 9.0])
        .read("scalars", vec![0.1, 0.05])
        .write("required_dt", BATCH)
        .build()
}

fn duration_fixture(shape: CoreShape, timing: &[f32], weights: &[f32]) -> Fixture {
    let tables = TimeOptTables::new(4, DOF, INTERVALS, false).expect("the time-opt tables build");
    let mut time_basis = Vec::with_capacity(INTERVALS * QUADRATURE_NODES * 4);
    let mut time_first = Vec::with_capacity(INTERVALS * QUADRATURE_NODES);
    for interval in 0..INTERVALS {
        for node in 0..QUADRATURE_NODES {
            let row = interval * QUADRATURE_NODES + node;
            time_basis.extend_from_slice(&tables.time_basis()[row * 4..row * 4 + 4]);
            time_first.push(tables.time_first()[row] as f32);
        }
    }
    Fixture::builder(CoreKernel::TrajectoryTimeOptDuration, shape)
        .read("timing", timing.to_vec())
        .read("time_basis", time_basis)
        .read("time_first", time_first)
        .read("weights", weights.to_vec())
        .write("duration", BATCH)
        .build()
}
fn progress_fixture(
    shape: CoreShape,
    timing: &[f32],
    time: &[f32],
    polynomial: &[f32],
    nodes: &[f32],
    weights: &[f32],
    requested: &[f32],
) -> Fixture {
    Fixture::builder(CoreKernel::TrajectoryTimeOptProgress, shape)
        .read("time", time.to_vec())
        .read("timing", timing.to_vec())
        .read("polynomial", polynomial.to_vec())
        .read("nodes", nodes.to_vec())
        .read("weights", weights.to_vec())
        .read("requested", requested.to_vec())
        .write("rate", BATCH * SAMPLES * 4)
        .build()
}
/// Inputs of one trajectory interpolation fixture.
struct InterpolateFixtureInputs<'a> {
    controls: &'a [f32],
    timing: &'a [f32],
    time: &'a [f32],
    polynomial: &'a [f32],
    nodes: &'a [f32],
    weights: &'a [f32],
    seconds: &'a [f32],
}

fn interpolate_fixture(shape: CoreShape, inputs: InterpolateFixtureInputs<'_>) -> Fixture {
    let spans = CONTROLS - 3;
    let modes = [0.0f32, 1.0f32];
    let knot_dt = [UNIFORM_DT, UNIFORM_DT];
    let basis_solver = TimingBasis::new();
    let mut lane_segments = vec![0.0f32; BATCH * SAMPLES];
    let mut lane_local = vec![0.0f32; BATCH * SAMPLES];
    let mut lane_basis = vec![0.0f32; BATCH * SAMPLES * 16];
    for lane in 0..BATCH {
        for (sample, second) in inputs.seconds.iter().enumerate() {
            let progress = if modes[lane] < 0.5 {
                (second / (knot_dt[lane] * spans as f32)).clamp(0.0, 1.0)
            } else {
                basis_solver
                    .progress_at_time(
                        &inputs.time[lane * (INTERVALS + 1)..(lane + 1) * (INTERVALS + 1)],
                        &inputs.timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS],
                        *second,
                    )
                    .map_or(0.0, |value| value.progress)
            };
            let coordinate = span_coordinate(progress, spans);
            let table = lane * SAMPLES + sample;
            lane_segments[table] = coordinate.segment as f32;
            lane_local[table] = coordinate.local;
            let rows = cubic_basis(coordinate.local);
            for (row, values) in [rows.position, rows.velocity, rows.acceleration, rows.jerk]
                .into_iter()
                .enumerate()
            {
                for (slot, value) in values.iter().enumerate() {
                    lane_basis[table * 16 + row * 4 + slot] = *value;
                }
            }
        }
    }
    Fixture::builder(CoreKernel::TrajectoryInterpolate, shape)
        .read("controls", inputs.controls.to_vec())
        .read("modes", modes.to_vec())
        .read("knot_dt", knot_dt.to_vec())
        .read("timing", inputs.timing.to_vec())
        .read("time", inputs.time.to_vec())
        .read("polynomial", inputs.polynomial.to_vec())
        .read("nodes", inputs.nodes.to_vec())
        .read("weights", inputs.weights.to_vec())
        .read("segments", lane_segments)
        .read("local", lane_local)
        .read("basis", lane_basis)
        .read("seconds", inputs.seconds.to_vec())
        .write("position", BATCH * SAMPLES * DOF)
        .write("velocity", BATCH * SAMPLES * DOF)
        .write("acceleration", BATCH * SAMPLES * DOF)
        .write("jerk", BATCH * SAMPLES * DOF)
        .build()
}
