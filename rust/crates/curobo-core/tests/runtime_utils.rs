// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Focused tests for the runtime utilities: flags, logging, timing, configuration
//! IO, and the joint-target servo.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use curobo_core::{
    ConfigError, ConfigValue, CudaEventTimer, EventClock, Field, JointTargetServo, LogLevel,
    Logger, RecordingSink, RuntimeContext, RuntimeFlags, ServoError, ServoEvent, ServoLimits,
    ServoState, TimerError, load_config_file, load_config_str, merge_into, write_config_file,
};

const SAMPLE_CONFIG: &str =
    "robot: franka\ndof: 7\nscale: 1.5\nenabled: true\njoints: [a, b]\nnested: {limit: -2.9}\n";

/// Deterministic clock: every mark advances by a fixed number of seconds.
#[derive(Debug)]
struct StepClock {
    tick: AtomicU32,
    step_seconds: f32,
}

impl StepClock {
    fn new(step_seconds: f32) -> Self {
        Self {
            tick: AtomicU32::new(0),
            step_seconds,
        }
    }
}

impl EventClock for StepClock {
    type Mark = u32;

    fn mark(&mut self) -> u32 {
        self.tick.fetch_add(1, Ordering::Relaxed)
    }

    fn seconds(&self, start: &u32, end: &u32) -> f32 {
        (end - start) as f32 * self.step_seconds
    }
}

fn single_joint_limits(
    q_min: f32,
    q_max: f32,
    velocity: f32,
    acceleration: f32,
    jerk: f32,
) -> ServoLimits {
    ServoLimits::new(
        vec!["joint".to_owned()],
        vec![q_min],
        vec![q_max],
        vec![(velocity, velocity)],
        vec![(acceleration, acceleration)],
        vec![(jerk, jerk)],
    )
    .expect("test limits are valid")
}

fn state(position: Vec<f32>) -> ServoState {
    ServoState::new(vec!["joint".to_owned()], position)
}

fn home_state() -> ServoState {
    state(vec![0.0]).with_velocity(vec![vec![0.0]])
}

#[test]
fn runtime_utils_flags_match_python_defaults() {
    let flags = RuntimeFlags::default();
    assert!(flags.cuda_graphs);
    assert!(flags.cuda_streams);
    assert!(flags.cuda_event_timers);
    assert!(flags.skip_checks);
    assert!(flags.torch_jit);
    assert!(flags.torch_compile);
    assert!(!flags.cuda_graph_reset);
    assert!(!flags.torch_compile_slow);
    assert!(!flags.profiler);
    assert_eq!(flags.kernel_launch_sm_count, None);
    assert_eq!(flags.cache_dir, None);
    assert_eq!(flags.log_level(), LogLevel::Info);
    assert!(!flags.profiling_enabled());

    let mut debug_flags = flags.clone();
    debug_flags.debug = true;
    debug_flags.debug_timers = true;
    assert_eq!(debug_flags.log_level(), LogLevel::Debug);
    assert!(debug_flags.profiling_enabled());
    assert_eq!(
        flags.log_level(),
        LogLevel::Info,
        "flags are values; changing one copy must not change another"
    );
    let cached = RuntimeFlags {
        cache_dir: Some(std::path::PathBuf::from("/tmp/curobo-cache")),
        ..RuntimeFlags::default()
    };
    assert_eq!(
        cached.resolved_cache_dir(),
        Some(std::path::PathBuf::from("/tmp/curobo-cache")),
        "an explicit cache directory wins over the platform default"
    );
}

#[test]
fn runtime_utils_context_gates_timer_on_flags() {
    let disabled = RuntimeFlags {
        cuda_event_timers: false,
        ..RuntimeFlags::default()
    };
    let context = RuntimeContext::with_flags(disabled);
    let mut timer = context.event_timer(StepClock::new(1.0));
    assert!(!timer.is_enabled());
    timer.start();
    timer.checkpoint("solve").expect("checkpoint is accepted");
    assert_eq!(timer.stop(Some("total")).expect("stop succeeds"), 0.0);
    assert!(timer.intervals().is_empty());

    let context = RuntimeContext::default();
    assert!(context.event_timer(StepClock::new(1.0)).is_enabled());
}

#[test]
fn runtime_utils_logging_emits_structured_records() {
    let sink = Arc::new(RecordingSink::new());
    let logger = Logger::new(sink.clone());
    assert!(logger.info(
        "curobo.servo",
        "position clamped",
        [Field::integer("joint", 1), Field::float("requested", 5.0)]
    ));
    assert!(!logger.debug("curobo.servo", "diagnostic", []));

    let records = sink.records();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].level(), LogLevel::Info);
    assert_eq!(records[0].target(), "curobo.servo");
    assert_eq!(records[0].message(), "position clamped");
    assert_eq!(records[0].fields().len(), 2);
    assert_eq!(records[0].fields()[0].key(), "joint");
    let rendered = records[0].to_string();
    assert!(
        rendered.starts_with("level=INFO target=curobo.servo msg=\"position clamped\""),
        "rendered {rendered}"
    );
    assert!(rendered.contains("joint=1"), "rendered {rendered}");
    assert!(rendered.contains("requested=5.0"), "rendered {rendered}");
}

#[test]
fn runtime_utils_logging_threshold_selects_level() {
    let sink = Arc::new(RecordingSink::new());
    let logger = Logger::with_min_level(sink.clone(), LogLevel::Debug);
    assert!(logger.debug("curobo.test", "detail", []));
    assert_eq!(sink.len(), 1);
    let taken = sink.take();
    assert_eq!(taken[0].level(), LogLevel::Debug);
    assert!(sink.is_empty());
}

#[test]
fn runtime_utils_timer_reports_total_and_named_intervals() {
    let mut timer = CudaEventTimer::new(StepClock::new(0.25), true);
    timer.start();
    timer.checkpoint("solve").expect("checkpoint records");
    timer.checkpoint("refine").expect("checkpoint records");
    let total = timer.stop(Some("total")).expect("stop succeeds");
    assert!((total - 0.75).abs() < 1e-6, "total {total}");
    let intervals = timer.intervals();
    assert_eq!(intervals.len(), 3);
    assert!((intervals["solve"] - 0.25).abs() < 1e-6);
    assert!((intervals["refine"] - 0.25).abs() < 1e-6);
    assert!((intervals["total"] - 0.25).abs() < 1e-6);
}

#[test]
fn runtime_utils_timer_accumulates_repeated_checkpoints() {
    let mut timer = CudaEventTimer::new(StepClock::new(0.5), true);
    timer.start();
    timer.checkpoint("iteration").expect("checkpoint records");
    timer.checkpoint("iteration").expect("checkpoint records");
    timer.stop(None).expect("stop succeeds");
    assert!((timer.intervals()["iteration"] - 1.0).abs() < 1e-6);
}

#[test]
fn runtime_utils_timer_rejects_empty_names() {
    let mut timer = CudaEventTimer::new(StepClock::new(1.0), true);
    timer.start();
    assert_eq!(
        timer.checkpoint("").unwrap_err(),
        TimerError::EmptyCheckpoint
    );
    assert_eq!(
        timer.stop(Some("")).unwrap_err(),
        TimerError::EmptyFinalInterval
    );
}

#[test]
fn runtime_utils_timer_disabled_reports_zero() {
    let mut timer = CudaEventTimer::new(StepClock::new(1.0), false);
    timer.start();
    timer.checkpoint("solve").expect("checkpoint is accepted");
    assert_eq!(timer.stop(Some("total")).expect("stop succeeds"), 0.0);
    assert!(timer.intervals().is_empty());
}

#[test]
fn runtime_utils_config_loads_typed_values() {
    let value = load_config_str(SAMPLE_CONFIG).expect("sample config parses");
    assert_eq!(
        value.get("robot").and_then(ConfigValue::as_str),
        Some("franka")
    );
    assert_eq!(value.get("dof").and_then(ConfigValue::as_i64), Some(7));
    assert_eq!(value.get("scale").and_then(ConfigValue::as_f32), Some(1.5));
    assert_eq!(
        value.get("enabled").and_then(ConfigValue::as_bool),
        Some(true)
    );
    let joints = value
        .get("joints")
        .and_then(ConfigValue::as_list)
        .expect("joints is a list");
    assert_eq!(joints.len(), 2);
    assert_eq!(joints[1].as_str(), Some("b"));
    assert_eq!(
        value
            .get("nested")
            .and_then(|nested| nested.get("limit"))
            .and_then(ConfigValue::as_f32),
        Some(-2.9)
    );
}

#[test]
fn runtime_utils_config_reports_missing_file() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/absent_runtime_utils.yml");
    match load_config_file(&path) {
        Err(ConfigError::Io { path: reported, .. }) => {
            assert!(reported.contains("absent_runtime_utils.yml"), "{reported}");
        }
        other => panic!("expected ConfigError::Io, got {other:?}"),
    }
}

#[test]
fn runtime_utils_config_reports_parse_error() {
    match load_config_str("joints: [a, b") {
        Err(ConfigError::Parse { path, .. }) => assert_eq!(path, "<memory>"),
        other => panic!("expected ConfigError::Parse, got {other:?}"),
    }
}

#[test]
fn runtime_utils_config_round_trips_through_a_file() {
    let mut value = load_config_str(SAMPLE_CONFIG).expect("sample config parses");
    let overlay = load_config_str("scale: 2.5\nnested: {extra: 1}\n").expect("overlay parses");
    merge_into(&mut value, &overlay);
    assert_eq!(value.get("scale").and_then(ConfigValue::as_f32), Some(2.5));
    assert_eq!(
        value
            .get("nested")
            .and_then(|nested| nested.get("limit"))
            .and_then(ConfigValue::as_f32),
        Some(-2.9),
        "merging keeps base keys"
    );
    assert_eq!(
        value
            .get("nested")
            .and_then(|nested| nested.get("extra"))
            .and_then(ConfigValue::as_i64),
        Some(1)
    );

    let path = std::env::temp_dir().join(format!(
        "curobo-core-runtime-utils-{}.yml",
        std::process::id()
    ));
    write_config_file(&value, &path).expect("config writes");
    let reloaded = load_config_file(&path).expect("config reloads");
    std::fs::remove_file(&path).expect("temporary config is removed");
    assert_eq!(reloaded, value);
}

#[test]
fn runtime_utils_servo_clamps_target_beyond_limits() {
    let limits = single_joint_limits(-1.0, 1.0, 1000.0, 1000.0, 1000.0);
    let mut servo = JointTargetServo::new(limits, 1.0, 1.0, 0.0).expect("servo constructs");
    servo
        .reset(&home_state())
        .expect("reset initializes commands");
    servo
        .set_target(&state(vec![5.0]))
        .expect("target is stored without clamping");
    let step = servo.step(&home_state()).expect("step produces a command");
    assert!(
        (step.command().position()[0][0] - 1.0).abs() < 1e-6,
        "command {:?} must clamp at the upper limit",
        step.command().position()
    );
    assert_eq!(step.events().len(), 1);
    match step.events()[0] {
        ServoEvent::PositionClamped {
            batch,
            joint,
            requested,
            applied,
        } => {
            assert_eq!((batch, joint), (0, 0));
            assert!((requested - 5.0).abs() < 1e-6);
            assert!((applied - 1.0).abs() < 1e-6);
        }
    }
    assert_eq!(
        step.command().velocity()[0][0],
        0.0,
        "a clamped joint stops"
    );
}

#[test]
fn runtime_utils_servo_tracks_within_limits() {
    let limits = single_joint_limits(-2.0, 2.0, 1.0, 2.0, 100.0);
    let mut servo = JointTargetServo::new(limits, 0.1, 1.0, 0.0).expect("servo constructs");
    servo.reset(&home_state()).expect("reset");
    servo.set_target(&state(vec![1.0])).expect("target");

    let step = servo.step(&home_state()).expect("step");
    let command = step.command();
    assert!(step.events().is_empty(), "in-limit target needs no clamp");
    assert!(
        (command.position()[0][0] - 0.02).abs() < 1e-5,
        "{command:?}"
    );
    assert!((command.velocity()[0][0] - 0.2).abs() < 1e-5, "{command:?}");
    assert!(
        (command.acceleration()[0][0] - 2.0).abs() < 1e-4,
        "{command:?}"
    );
    assert!((command.jerk()[0][0] - 20.0).abs() < 1e-3, "{command:?}");

    let mut measured =
        state(vec![command.position()[0][0]]).with_velocity(vec![vec![command.velocity()[0][0]]]);
    let mut last = command.position()[0][0];
    for _ in 0..40 {
        let step = servo.step(&measured).expect("step");
        let command = step.command();
        let position = command.position()[0][0];
        assert!(
            step.events().is_empty(),
            "a reachable target needs no clamp"
        );
        assert!(
            position <= 1.0 + 1e-5,
            "position {position} passes the target"
        );
        assert!(command.velocity()[0][0].abs() <= 1.0 + 1e-5);
        last = position;
        measured = state(vec![position]).with_velocity(vec![vec![command.velocity()[0][0]]]);
    }
    assert!(
        (last - 1.0).abs() < 0.05,
        "command approaches the target, got {last}"
    );
}

#[test]
fn runtime_utils_servo_reports_clamp_per_batch_row() {
    let limits = single_joint_limits(-1.0, 1.0, 1000.0, 1000.0, 1000.0);
    let mut servo = JointTargetServo::new(limits, 1.0, 1.0, 0.0).expect("servo constructs");
    let home = ServoState::from_rows(vec!["joint".to_owned()], vec![vec![0.0], vec![0.0]])
        .with_velocity(vec![vec![0.0], vec![0.0]]);
    servo.reset(&home).expect("reset");
    servo
        .set_target(&ServoState::from_rows(
            vec!["joint".to_owned()],
            vec![vec![5.0], vec![-5.0]],
        ))
        .expect("target");
    let step = servo.step(&home).expect("step");
    assert!((step.command().position()[0][0] - 1.0).abs() < 1e-6);
    assert!((step.command().position()[1][0] + 1.0).abs() < 1e-6);
    let reported: Vec<(usize, f32, f32)> = step
        .events()
        .iter()
        .map(|event| match *event {
            ServoEvent::PositionClamped {
                batch,
                requested,
                applied,
                ..
            } => (batch, requested, applied),
        })
        .collect();
    assert_eq!(reported.len(), 2);
    assert_eq!(reported[0].0, 0);
    assert_eq!(reported[1].0, 1);
    assert!((reported[0].1 - 5.0).abs() < 1e-6);
    assert!((reported[0].2 - 1.0).abs() < 1e-6);
    assert!((reported[1].1 + 5.0).abs() < 1e-6);
    assert!((reported[1].2 + 1.0).abs() < 1e-6);
}

#[test]
fn runtime_utils_servo_reports_initial_clamp() {
    let limits = single_joint_limits(-1.0, 1.0, 1000.0, 1000.0, 1000.0);
    let mut servo = JointTargetServo::new(limits, 1.0, 1.0, 0.0).expect("servo constructs");
    servo
        .set_target(&state(vec![0.0]))
        .expect("a target may precede the first step");
    let measured = state(vec![3.0]).with_velocity(vec![vec![0.0]]);
    let step = servo.step(&measured).expect("step initializes commands");
    // The command starts clamped at the upper limit, then the feedback term pulls
    // it toward the zero target until the lower limit stops it.
    assert!(
        (step.command().position()[0][0] + 1.0).abs() < 1e-6,
        "command {:?}",
        step.command().position()
    );
    match step.events().first() {
        Some(ServoEvent::PositionClamped {
            requested, applied, ..
        }) => {
            assert!((requested - 3.0).abs() < 1e-6);
            assert!((applied - 1.0).abs() < 1e-6);
        }
        other => panic!("expected an initialization clamp event, got {other:?}"),
    }
    assert_eq!(servo.batch_size().expect("commands exist"), 1);
}

#[test]
fn runtime_utils_servo_rejects_invalid_inputs() {
    let limits = single_joint_limits(-1.0, 1.0, 1.0, 1.0, 1.0);
    let mut servo = JointTargetServo::with_default_gains(limits.clone()).expect("servo constructs");
    let measured = home_state();
    assert_eq!(servo.step(&measured).unwrap_err(), ServoError::NoTarget);

    match servo.set_target(&ServoState::new(vec!["other".to_owned()], vec![0.0])) {
        Err(ServoError::JointNamesMismatch { expected, got }) => {
            assert_eq!(expected, vec!["joint".to_owned()]);
            assert_eq!(got, vec!["other".to_owned()]);
        }
        other => panic!("expected a joint-name mismatch, got {other:?}"),
    }

    assert!(matches!(
        JointTargetServo::new(limits, 0.0, 8.0, 0.1),
        Err(ServoError::NonPositive {
            name: "servo_dt_s",
            ..
        })
    ));
    assert!(matches!(
        ServoLimits::new(
            vec!["joint".to_owned()],
            vec![1.0],
            vec![-1.0],
            vec![(1.0, 1.0)],
            vec![(1.0, 1.0)],
            vec![(1.0, 1.0)],
        ),
        Err(ServoError::InvertedPositionLimits { .. })
    ));
    assert!(matches!(
        ServoLimits::new(
            vec!["joint".to_owned()],
            vec![-1.0],
            vec![1.0],
            vec![(0.0, 0.0)],
            vec![(1.0, 1.0)],
            vec![(1.0, 1.0)],
        ),
        Err(ServoError::NonPositiveLimit { .. })
    ));
}
