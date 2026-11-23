// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conformance of the trajectory kernels.
//!
//! The native CPU reference is the oracle. Each test anchors it against an
//! independent closed form (the shared basis table, an arc-length straight line,
//! the required-timestep ratios, a Gauss quadrature of the squared speed, a
//! time-to-progress integral, and finite differences of the dense positions), and
//! the portable route is compared against the same reference at the 2x parity
//! multiplier. CUDA is G3-blocked on this host and is reported, never claimed.

use std::time::Instant;

use curobo_gpu::BackendKind;
use curobo_kernels::{
    CoreKernel, Fixture, KernelError, KernelTiming, Support, TrajectoryPlan, TrajectoryShape,
    capability_matrix, client_for, fixtures, run_reference, time_reference, trajectory_fixtures,
    trajectory_shape,
};
use curobo_parity::{Backend as ParityBackend, EffectiveTolerance, Tolerance};
use curobo_trajectory::{CUBIC_SUPPORT, SPEED_CONTROLS, TimeOptTables, TimingBasis, cubic_basis};

const BASE_TOLERANCE: Tolerance = Tolerance {
    atol: 1.0e-4,
    rtol: 1.0e-4,
};
const CPU_MULTIPLIER: f32 = 1.0;
const PORTABLE_MULTIPLIER: f32 = 2.0;

fn tolerance(backend: ParityBackend) -> EffectiveTolerance {
    match backend {
        ParityBackend::Cpu | ParityBackend::Cuda => BASE_TOLERANCE.effective(CPU_MULTIPLIER),
        ParityBackend::Portable => BASE_TOLERANCE.effective(PORTABLE_MULTIPLIER),
    }
}

fn assert_close(what: &str, expected: &[f32], actual: &[f32], effective: EffectiveTolerance) {
    assert_eq!(expected.len(), actual.len(), "{what}: length mismatch");
    for (index, (want, got)) in expected.iter().zip(actual).enumerate() {
        assert!(
            want.is_finite() && got.is_finite(),
            "{what}[{index}]: non-finite expected {want} or actual {got}"
        );
        let allowed = effective.allowed(*want);
        assert!(
            (want - got).abs() <= allowed,
            "{what}[{index}]: expected {want}, got {got}, allowed {allowed}"
        );
    }
}

fn fixture(kernel: CoreKernel) -> Fixture {
    trajectory_fixtures()
        .into_iter()
        .find(|fixture| fixture.kernel() == kernel)
        .unwrap_or_else(|| panic!("no trajectory fixture for {}", kernel.key()))
}

fn run(fixture: &Fixture) -> Vec<Vec<f32>> {
    run_reference(fixture)
        .expect("the native trajectory reference runs")
        .all()
        .to_vec()
}

fn dot(weights: &[f32; CUBIC_SUPPORT], values: &[f32; CUBIC_SUPPORT]) -> f32 {
    weights
        .iter()
        .zip(values)
        .map(|(weight, value)| weight * value)
        .sum()
}

#[test]
fn trajectory_conformance_bspline_interpolate_matches_the_shared_basis_table() {
    let fixture = fixture(CoreKernel::TrajectoryBsplineInterpolate);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let controls = fixture.input(1).expect("controls binding");
    let local = fixture.input(3).expect("local binding");
    let basis = fixture.input(4).expect("basis binding");
    let (batch, controls_count, dof, samples) =
        (shape.batch, shape.controls, shape.dof, shape.samples);
    let spans = (controls_count - 3) as f32;

    for sample in 0..samples {
        let rows = cubic_basis(local[sample]);
        for (row, values) in [rows.position, rows.velocity, rows.acceleration, rows.jerk]
            .into_iter()
            .enumerate()
        {
            for slot in 0..CUBIC_SUPPORT {
                assert_eq!(
                    basis[sample * 16 + row * CUBIC_SUPPORT + slot],
                    values[slot],
                    "the fixture basis table is the shared cubic basis"
                );
            }
        }
    }

    let mut position = vec![0.0f32; batch * samples * dof];
    let mut velocity = vec![0.0f32; batch * samples * dof];
    let mut acceleration = vec![0.0f32; batch * samples * dof];
    let mut jerk = vec![0.0f32; batch * samples * dof];
    for lane in 0..batch {
        for (sample, local) in local.iter().enumerate() {
            let segment = fixture.input(2).expect("segments binding")[sample] as usize;
            let rows = cubic_basis(*local);
            for joint in 0..dof {
                let support = [0usize, 1, 2, 3].map(|offset| {
                    controls[(lane * controls_count + segment + offset) * dof + joint]
                });
                let anchor = support[0];
                let centered = [
                    support[0] - anchor,
                    support[1] - anchor,
                    support[2] - anchor,
                    support[3] - anchor,
                ];
                let index = lane * samples * dof + sample * dof + joint;
                position[index] = dot(&rows.position, &support);
                velocity[index] = dot(&rows.velocity, &centered) * spans;
                acceleration[index] = dot(&rows.acceleration, &centered) * spans * spans;
                jerk[index] = dot(&rows.jerk, &centered) * spans * spans * spans;
            }
        }
    }
    let effective = tolerance(ParityBackend::Cpu);
    assert_close("bspline position", &position, &outputs[0], effective);
    assert_close("bspline velocity", &velocity, &outputs[1], effective);
    assert_close(
        "bspline acceleration",
        &acceleration,
        &outputs[2],
        effective,
    );
    assert_close("bspline jerk", &jerk, &outputs[3], effective);
}

#[test]
fn trajectory_conformance_seed_resample_matches_arc_length_reparameterisation() {
    let fixture = fixture(CoreKernel::TrajectorySeedResample);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let target = fixture.input(1).expect("target binding");
    let arc_progress = fixture.input(2).expect("arc_progress binding");
    let (samples, dof) = (shape.samples, shape.dof);
    let effective = tolerance(ParityBackend::Cpu);

    let mut expected = vec![0.0f32; samples * dof];
    for (sample, progress) in arc_progress.iter().enumerate() {
        let coordinate = progress * (samples - 1) as f32;
        let low = (coordinate as usize).min(samples - 2);
        let alpha = coordinate - low as f32;
        for joint in 0..dof {
            let start = target[low * dof + joint];
            let end = target[(low + 1) * dof + joint];
            expected[sample * dof + joint] = start + alpha * (end - start);
        }
    }
    assert_close(
        "resampled straight lane",
        &expected,
        &outputs[0][..samples * dof],
        effective,
    );
    assert!(
        outputs[0][samples * dof..]
            .iter()
            .all(|value| value.is_finite()),
        "the curved lane stays finite"
    );
}

#[test]
fn trajectory_conformance_seed_required_dt_matches_the_closed_form() {
    let fixture = fixture(CoreKernel::TrajectorySeedRequiredDt);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let (batch, dof, samples) = (shape.batch, shape.dof, shape.samples);
    let velocity = fixture.input(1).expect("velocity binding");
    let acceleration = fixture.input(2).expect("acceleration binding");
    let jerk = fixture.input(3).expect("jerk binding");
    let max_velocity = fixture.input(4).expect("max_velocity binding");
    let max_acceleration = fixture.input(5).expect("max_acceleration binding");
    let max_jerk = fixture.input(6).expect("max_jerk binding");
    let scalars = fixture.input(7).expect("scalars binding");

    let mut expected = vec![0.0f32; batch];
    for (lane, slot) in expected.iter_mut().enumerate() {
        let mut velocity_score = 0.0f32;
        let mut acceleration_score = 0.0f32;
        let mut jerk_score = 0.0f32;
        for index in 0..samples * dof {
            let joint = index % dof;
            let state = lane * samples * dof + index;
            velocity_score = velocity_score.max((velocity[state] / max_velocity[joint]).abs());
            acceleration_score =
                acceleration_score.max((acceleration[state] / max_acceleration[joint]).abs());
            jerk_score = jerk_score.max((jerk[state] / max_jerk[joint]).abs());
        }
        let scale = velocity_score.max(acceleration_score.sqrt().max(jerk_score.cbrt()));
        *slot = scale * scalars[0] * (1.0 + scalars[1]);
    }
    assert_close(
        "required dt",
        &expected,
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn trajectory_conformance_timeopt_duration_matches_the_quadrature() {
    let fixture = fixture(CoreKernel::TrajectoryTimeOptDuration);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let timing = fixture.input(1).expect("timing binding");
    let tables = TimeOptTables::new(4, shape.dof, shape.intervals, false).expect("tables");
    let basis = TimingBasis::new();

    let mut expected = vec![0.0f32; shape.batch];
    for lane in 0..shape.batch {
        let controls = &timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS];
        let mut duration = 0.0f32;
        for interval in 0..shape.intervals {
            let mut cell = 0.0f32;
            for (node, weight) in tables.nodes().iter().zip(tables.time_weights().iter()) {
                let sample = (interval as f32 + 0.5 * (1.0 + node)) / shape.intervals as f32;
                let state = basis.state(sample, controls).expect("a timing state");
                cell += weight / state.squared_speed.max(1.0e-20).sqrt();
            }
            duration += cell / shape.intervals as f32;
        }
        expected[lane] = duration;
    }
    assert_close(
        "duration quadrature",
        &expected,
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn trajectory_conformance_timeopt_progress_matches_the_requested_time() {
    let fixture = fixture(CoreKernel::TrajectoryTimeOptProgress);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let time = fixture.input(1).expect("time binding");
    let timing = fixture.input(2).expect("timing binding");
    let requested = fixture.input(6).expect("requested binding");
    let basis = TimingBasis::new();
    let intervals = shape.intervals;

    for lane in 0..shape.batch {
        let time_lane = &time[lane * (intervals + 1)..(lane + 1) * (intervals + 1)];
        let timing_lane = &timing[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS];
        for sample in 0..shape.samples {
            let offset = (lane * shape.samples + sample) * 4;
            let progress = outputs[0][offset];
            assert!(
                (0.0..=1.0).contains(&progress),
                "progress {progress} outside [0, 1]"
            );
            let requested = requested[lane * shape.samples + sample];
            let residual = inversion_residual(
                time_lane,
                timing_lane,
                progress,
                requested,
                &basis,
                intervals,
            );
            let duration = time_lane[intervals];
            if requested <= 0.0 {
                assert_eq!(progress, 0.0, "a request at zero maps to progress zero");
            } else if requested >= duration {
                assert_eq!(progress, 1.0, "a request at the end maps to progress one");
            } else {
                assert!(
                    residual.abs() <= 2.0e-3,
                    "lane {lane} sample {sample}: progress {progress} leaves inversion residual {residual} for {requested}"
                );
            }
            assert!(outputs[0][offset + 1].is_finite(), "ds/dt is finite");
            assert!(outputs[0][offset + 2].is_finite(), "d2s/dt2 is finite");
            assert!(outputs[0][offset + 3].is_finite(), "d3s/dt3 is finite");
        }
    }
}

fn inversion_residual(
    time: &[f32],
    controls: &[f32],
    progress: f32,
    requested: f32,
    basis: &TimingBasis,
    intervals: usize,
) -> f32 {
    let duration = time[intervals];
    if duration <= 0.0 {
        return 0.0;
    }
    let target = requested.clamp(0.0, duration);
    let mut cell = 0usize;
    for (candidate, node) in time.iter().take(intervals).enumerate() {
        if *node <= target {
            cell = candidate;
        }
    }
    let tables = TimeOptTables::new(4, 3, intervals, false).expect("the time-opt tables build");
    let left = cell as f32 / intervals as f32;
    let mut elapsed = 0.0f32;
    for (node, weight) in tables.nodes().iter().zip(tables.time_weights().iter()) {
        let sample = left + (progress - left) * node;
        let state = basis.state(sample, controls).expect("a timing state");
        elapsed += weight / state.squared_speed.max(1.0e-20).sqrt();
    }
    time[cell] + (progress - left) * elapsed - target
}

#[test]
fn trajectory_conformance_interpolate_matches_finite_differences() {
    let fixture = fixture(CoreKernel::TrajectoryInterpolate);
    let shape = fixture.shape();
    let outputs = run(&fixture);
    let seconds = fixture.input(12).expect("seconds binding");
    let (batch, dof, samples) = (shape.batch, shape.dof, shape.samples);
    let dt = seconds[1] - seconds[0];

    assert!(dt > 0.0, "the fixture uses a positive sample interval");
    for lane in 0..batch {
        for sample in 1..samples - 1 {
            for joint in 0..dof {
                let index = |step: usize| lane * samples * dof + step * dof + joint;
                let finite_difference =
                    (outputs[0][index(sample + 1)] - outputs[0][index(sample - 1)]) / (2.0 * dt);
                assert!(
                    (finite_difference - outputs[1][index(sample)]).abs() <= 5.0e-2,
                    "lane {lane} sample {sample} joint {joint}: velocity {} vs finite difference {finite_difference}",
                    outputs[1][index(sample)]
                );
            }
        }
    }
    let effective = tolerance(ParityBackend::Cpu);
    let mut endpoint = vec![0.0f32; batch * dof];
    let controls = fixture.input(1).expect("controls binding");
    let local = fixture.input(10).expect("local binding");
    for lane in 0..batch {
        let rows = cubic_basis(local[lane * samples]);
        for joint in 0..dof {
            let support = [0usize, 1, 2, 3]
                .map(|offset| controls[(lane * shape.controls + offset) * dof + joint]);
            endpoint[lane * dof + joint] = dot(&rows.position, &support);
        }
    }
    let mut start = Vec::with_capacity(batch * dof);
    for lane in 0..batch {
        start.extend_from_slice(&outputs[0][lane * samples * dof..lane * samples * dof + dof]);
    }
    assert_close("interpolated start", &endpoint, &start, effective);
}

#[cfg(feature = "wgpu")]
#[test]
fn trajectory_conformance_wgpu_matches_the_reference_at_2x() {
    let client = client_for(BackendKind::CubeClWgpu)
        .expect("the portable route is required when the wgpu feature is compiled");
    let portable = tolerance(ParityBackend::Portable);
    let mut passed = 0usize;
    for fixture in trajectory_fixtures() {
        let expected = run_reference(&fixture).expect("the native reference runs");
        let actual = client.run(&fixture).expect("the portable kernel runs");
        assert!(
            !expected.all().is_empty(),
            "{} produced no reference output",
            fixture.kernel().key()
        );
        assert_eq!(
            expected.all().len(),
            actual.all().len(),
            "{} output count",
            fixture.kernel().key()
        );
        for (position, slot) in fixture.output_slots().enumerate() {
            assert_close(
                &format!(
                    "{}::{}",
                    fixture.kernel().key(),
                    fixture.buffers()[slot].name()
                ),
                &expected.all()[position],
                actual.get(position).expect("an output"),
                portable,
            );
        }
        passed += 1;
        println!(
            "PASS {} ({:?}) portable tolerance atol={} rtol={}",
            fixture.kernel().key(),
            fixture.kernel().subsystem(),
            portable.atol * portable.multiplier,
            portable.rtol * portable.multiplier,
        );
    }
    assert_eq!(
        passed,
        CoreKernel::TRAJECTORY.len(),
        "every trajectory kernel ran on wgpu"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn trajectory_conformance_timeopt_replay_is_deterministic() {
    let fixture = fixture(CoreKernel::TrajectoryTimeOptProgress);
    let first = run_reference(&fixture).expect("the first reference run");
    let second = run_reference(&fixture).expect("the second reference run");
    assert_eq!(
        first, second,
        "the native fixed-iteration solve is deterministic"
    );

    let client = client_for(BackendKind::CubeClWgpu).expect("the portable route is compiled");
    let plan = TrajectoryPlan::capture(client, trajectory_shape()).expect("the shape is valid");
    let first = plan.replay(&fixture).expect("the first replay");
    let second = plan.replay(&fixture).expect("the second replay");
    assert_eq!(
        first, second,
        "the portable fixed-iteration solve is deterministic"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn trajectory_conformance_control_count_change_is_a_typed_error() {
    let client = client_for(BackendKind::CubeClWgpu).expect("the portable route is compiled");
    let changed = TrajectoryShape::new(2, 13, 3, 9, 4);
    let plan = TrajectoryPlan::capture(client, changed).expect("the changed shape is valid");
    let error = plan
        .replay(&fixture(CoreKernel::TrajectoryBsplineInterpolate))
        .expect_err("a control count change is rejected");
    match error {
        KernelError::ShapeChanged {
            what,
            expected,
            found,
        } => {
            assert_eq!(what, "controls");
            assert_eq!(expected, 13);
            assert_eq!(found, 12);
        }
        other => panic!("expected a shape change, got {other:?}"),
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn trajectory_conformance_plan_rejects_a_non_trajectory_fixture() {
    let client = client_for(BackendKind::CubeClWgpu).expect("the portable route is compiled");
    let plan = TrajectoryPlan::capture(client, trajectory_shape()).expect("the shape is valid");
    let core = fixtures().remove(0);
    match plan.replay(&core) {
        Err(KernelError::NotTrajectory { .. }) => {}
        other => panic!("expected a non-trajectory rejection, got {other:?}"),
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn trajectory_conformance_nan_control_point_is_a_typed_error() {
    let shape = trajectory_shape().core_shape();
    let mut controls = vec![0.0f32; shape.batch * shape.controls * shape.dof];
    controls[0] = f32::NAN;
    let fixture = Fixture::builder(CoreKernel::TrajectoryBsplineInterpolate, shape)
        .read("controls", controls)
        .read("segments", vec![0.0; shape.samples])
        .read("local", vec![0.0; shape.samples])
        .read("basis", vec![0.0; shape.samples * 16])
        .write("position", shape.batch * shape.samples * shape.dof)
        .write("velocity", shape.batch * shape.samples * shape.dof)
        .write("acceleration", shape.batch * shape.samples * shape.dof)
        .write("jerk", shape.batch * shape.samples * shape.dof)
        .build();
    let client = client_for(BackendKind::CubeClWgpu).expect("the portable route is compiled");
    let plan = TrajectoryPlan::capture(client, trajectory_shape()).expect("the shape is valid");
    match plan.replay(&fixture) {
        Err(KernelError::NonFinite { binding, index }) => {
            assert_eq!(binding, "controls");
            assert_eq!(index, 0);
        }
        other => panic!("expected a non-finite rejection, got {other:?}"),
    }
}

#[test]
fn trajectory_conformance_capability_matrix_covers_every_backend() {
    let known = trajectory_fixtures();
    let matrix = capability_matrix(&known);
    assert_eq!(
        matrix.rows().len(),
        CoreKernel::TRAJECTORY.len() * 5,
        "every trajectory kernel has a row per backend kind"
    );
    for row in matrix.rows() {
        println!(
            "[matrix] {} {} {:?} bindings={} shared={}",
            row.kernel.key(),
            row.backend.name(),
            row.support,
            row.bindings,
            row.shared_bytes,
        );
        assert!(
            row.bindings <= 28,
            "{} declares {} bindings, over the wgpu limit",
            row.kernel.key(),
            row.bindings
        );
        assert!(
            row.shared_bytes <= 32_768,
            "{} requests {} shared bytes, over the portable limit",
            row.kernel.key(),
            row.shared_bytes
        );
    }
    for kernel in CoreKernel::TRAJECTORY {
        for backend in [BackendKind::NativeCpu, BackendKind::CubeClWgpu] {
            assert_eq!(
                matrix.support(kernel, backend),
                Some(&Support::Supported),
                "{} on {backend}",
                kernel.key()
            );
        }
        assert_eq!(
            matrix.support(kernel, BackendKind::CubeClCuda),
            Some(&Support::Unmeasured),
            "{} on cuda is G3-blocked",
            kernel.key()
        );
    }
    println!("[matrix] CUDA trajectory rows are G3-blocked: no CUDA device on this host");
}

#[test]
fn trajectory_conformance_per_kernel_timings_are_recorded() {
    for fixture in trajectory_fixtures() {
        let timing = time_reference(&fixture, 20).expect("the reference run is timed");
        assert!(timing.micros.is_finite() && timing.micros > 0.0);
        println!(
            "[timings] {} {} us ({} reps)",
            timing.backend, timing.micros, timing.reps,
        );
    }

    #[cfg(feature = "wgpu")]
    {
        let client = client_for(BackendKind::CubeClWgpu)
            .expect("the timing table needs the portable route it records");
        for fixture in trajectory_fixtures() {
            client.run(&fixture).expect("a warmup launch");
            let reps = 10usize;
            let start = Instant::now();
            for _ in 0..reps {
                client.run(&fixture).expect("a timed launch");
            }
            #[allow(clippy::cast_precision_loss)]
            let micros = start.elapsed().as_secs_f32() * 1.0e6 / reps as f32;
            let timing = KernelTiming {
                kernel: fixture.kernel(),
                backend: "cubecl-wgpu",
                micros,
                reps,
            };
            assert!(timing.micros.is_finite() && timing.micros > 0.0);
            println!(
                "[timings] {} {} us ({} reps)",
                timing.backend, timing.micros, timing.reps,
            );
        }
    }
}
