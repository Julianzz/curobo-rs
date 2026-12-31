// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the benchmark report and its failure paths.

use curobo_bench::{
    config::{Backend, BenchmarkConfig, Limits, RunMode},
    corpus::{self, SUBSET_SIZE},
    error::BenchmarkError,
    report::{
        self, GateStatus, Measurement, PortableComparison, PortableMeasurements, PortableRoute,
        PortableSample, WGPU_BATCH_ADAPTER,
    },
};

fn config() -> BenchmarkConfig {
    BenchmarkConfig::fallback()
}

fn problems() -> corpus::ProblemSet {
    corpus::load(&config().subset).expect("the committed subset must validate")
}

#[test]
fn committed_subset_has_twenty_unique_checksummed_problems() {
    let set = problems();
    assert_eq!(set.problems.len(), SUBSET_SIZE);
    assert_eq!(set.subset_size, SUBSET_SIZE);
    let mut ids = std::collections::BTreeSet::new();
    for problem in &set.problems {
        assert!(ids.insert(problem.id.as_str()));
        assert_eq!(
            corpus::checksum(&problem.id, problem.seed, &problem.delta).expect("checksum"),
            problem.input_checksum
        );
    }
}

#[test]
fn tampered_checksum_is_rejected_at_the_input_boundary() {
    let mut set = problems();
    set.problems[0].input_checksum = "deadbeef".to_owned();
    let directory = tempfile::tempdir().expect("tempdir");
    let path = directory.path().join("subset.json");
    corpus::save(&set, &path).expect_err("save must validate before writing");
    assert!(!path.exists());
}

#[test]
fn unsupported_backend_returns_a_typed_error() {
    let error = Backend::parse("other").expect_err("unknown backends must be refused");
    assert!(matches!(error, BenchmarkError::UnsupportedBackend { .. }));
}

#[test]
fn missing_baseline_gate_is_blocked_not_passed() {
    let report = report::build(&config(), &problems(), Vec::new(), PortableRoute::Disabled);
    let gate = report
        .gates
        .iter()
        .find(|gate| gate.name == "baseline_present")
        .expect("baseline gate");
    assert_eq!(gate.status, GateStatus::Blocked);
    assert_eq!(report.status, GateStatus::Blocked);
}

#[test]
fn cold_mode_and_limits_survive_report_serialization() {
    let mut config = config();
    config.mode = RunMode::Cold;
    config.limits.ik_seeds = 7;
    let report = report::build(&config, &problems(), Vec::new(), PortableRoute::Disabled);
    let text = serde_json::to_string(&report).expect("serialize report");
    let decoded: report::PerformanceReport = serde_json::from_str(&text).expect("decode report");
    assert!(decoded.cold);
    assert_eq!(decoded.mode, "cold");
    assert_eq!(decoded.limits.ik_seeds, 7);
    assert_eq!(decoded.input_checksums.len(), SUBSET_SIZE);
}

#[test]
fn failed_samples_are_reported_instead_of_being_averaged_away() {
    let measurement = Measurement {
        adapter: "ik".to_owned(),
        problem_id: "local-fixture-00".to_owned(),
        backend: "native_cpu".to_owned(),
        mode: "warm".to_owned(),
        cold: false,
        samples: 4,
        failures: 1,
        failure_reasons: vec!["IK did not converge".to_owned()],
        min_ns: 10,
        median_ns: 20,
        max_ns: 30,
        input_checksum: problems().problems[0].input_checksum.clone(),
    };
    let report = report::build(
        &config(),
        &problems(),
        vec![measurement],
        PortableRoute::Disabled,
    );
    let gate = report
        .gates
        .iter()
        .find(|gate| gate.name == "failures_visible")
        .expect("failure gate");
    assert_eq!(gate.status, GateStatus::Fail);
    assert_eq!(report.status, GateStatus::Fail);
}

fn portable_pair(speedup_milli: u128, output_match: bool) -> PortableMeasurements {
    let comparison = |fixture: &str, rows: usize| PortableComparison {
        kernel: "self_collision_metric".to_owned(),
        fixture: fixture.to_owned(),
        batch_rows: rows,
        backend: "cubecl_wgpu".to_owned(),
        input_checksum: "checksum".to_owned(),
        cpu_ns: 2_000_000,
        portable_ns: 1_000_000,
        speedup_milli,
        samples: vec![PortableSample {
            index: 0,
            cpu_output_checksum: "cpu".to_owned(),
            portable_output_checksum: "portable".to_owned(),
            max_abs_diff: 0.0,
        }],
        output_match,
    };
    PortableMeasurements {
        gate: comparison("representative", 32_768),
        legacy: comparison("tiny", 2),
    }
}

fn measured(speedup_milli: u128, output_match: bool) -> PortableRoute {
    portable_pair(speedup_milli, output_match).into()
}

#[test]
fn portable_gate_keeps_the_two_times_threshold_and_output_check() {
    let passing = report::build(&config(), &problems(), Vec::new(), measured(2_000, true));
    let gate = passing
        .gates
        .iter()
        .find(|gate| gate.name == "portable_2x_cpu")
        .expect("portable gate");
    assert_eq!(gate.status, GateStatus::Pass);
    assert_eq!(
        passing
            .portable_legacy
            .as_ref()
            .map(|value| value.batch_rows),
        Some(2)
    );

    let below = report::build(&config(), &problems(), Vec::new(), measured(1_999, true));
    assert_eq!(
        below
            .gates
            .iter()
            .find(|gate| gate.name == "portable_2x_cpu")
            .expect("portable gate")
            .status,
        GateStatus::Fail
    );

    let mismatched = report::build(&config(), &problems(), Vec::new(), measured(2_000, false));
    assert_eq!(
        mismatched
            .gates
            .iter()
            .find(|gate| gate.name == "portable_2x_cpu")
            .expect("portable gate")
            .status,
        GateStatus::Fail
    );
}

#[test]
fn measured_portable_route_becomes_one_standard_measurement_row() {
    let report = report::build(&config(), &problems(), Vec::new(), measured(2_000, true));
    let rows: Vec<&Measurement> = report
        .measurements
        .iter()
        .filter(|measurement| measurement.adapter == WGPU_BATCH_ADAPTER)
        .collect();
    assert_eq!(rows.len(), 1, "exactly one wgpu batch row");
    let row = rows[0];
    assert_eq!(row.problem_id, "self_collision_20_problem_batch");
    assert_eq!(row.backend, "cubecl_wgpu");
    assert_eq!(row.mode, config().mode.name());
    assert_eq!(row.cold, config().mode.is_cold());
    assert_eq!(row.samples, 1);
    assert_eq!(row.failures, 0);
    assert_eq!(row.median_ns, 1_000_000);
    assert_eq!(row.min_ns, row.median_ns);
    assert_eq!(row.max_ns, row.median_ns);
    assert_eq!(row.input_checksum, "checksum");
    assert!(report.portable.is_some());
    assert!(
        !report.adapters.contains(&WGPU_BATCH_ADAPTER.to_owned()),
        "the batch row is not one of the CPU adapters"
    );
}

#[test]
fn disabled_portable_route_is_reported_as_configuration_and_not_as_absence() {
    let disabled = report::build(&config(), &problems(), Vec::new(), PortableRoute::Disabled);
    assert!(
        !disabled
            .measurements
            .iter()
            .any(|measurement| measurement.adapter == WGPU_BATCH_ADAPTER),
        "a disabled route produces no batch row"
    );
    assert!(disabled.portable.is_none());
    let gate = disabled
        .gates
        .iter()
        .find(|gate| gate.name == "portable_2x_cpu")
        .expect("portable gate");
    assert_eq!(gate.status, GateStatus::Blocked);
    assert!(
        gate.reason.contains("disabled by configuration"),
        "disabled route must not read as an unavailable host: {}",
        gate.reason
    );

    let unavailable = report::build(
        &config(),
        &problems(),
        Vec::new(),
        PortableRoute::Unavailable,
    );
    let gate = unavailable
        .gates
        .iter()
        .find(|gate| gate.name == "portable_2x_cpu")
        .expect("portable gate");
    assert_eq!(
        gate.reason, "no paired portable measurement was produced",
        "an attempted-but-empty route keeps its own reason"
    );
}

#[test]
fn adapter_list_and_stable_names_are_fixed() {
    let expected = [
        "fk",
        "ik",
        "collision",
        "trajopt",
        "planning",
        "plan_pose",
        "mpc",
        "mapping",
    ];
    let adapters = curobo_bench::adapters::Adapter::ALL;
    assert_eq!(adapters.len(), 8);
    assert_eq!(adapters.len(), expected.len());
    let names: Vec<&str> = adapters.iter().map(|adapter| adapter.name()).collect();
    assert_eq!(names, expected);
    assert!(names.contains(&"plan_pose"));
}

#[test]
fn limits_defaults_record_a_fixed_graph_policy() {
    let limits = Limits::default();
    assert_eq!(
        limits.graph_policy,
        curobo_bench::config::GraphPolicy::Eager
    );
    assert_eq!(limits.collision_cache, 8);
}
