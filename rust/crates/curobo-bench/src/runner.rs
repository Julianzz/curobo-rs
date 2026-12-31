// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Criterion-driven execution and report assembly.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use criterion::Criterion;

use crate::{
    adapters::{Adapter, AdapterRuntime},
    config::BenchmarkConfig,
    corpus::{self, BenchProblem},
    error::BenchmarkError,
    portable,
    report::{self, Measurement, PerformanceReport, PortableRoute},
};

/// Runs every adapter over the deterministic subset and builds the report.
pub fn run(config: &BenchmarkConfig) -> Result<PerformanceReport, BenchmarkError> {
    let problems = corpus::load(&config.subset)?;
    let mut criterion = Criterion::default()
        .sample_size(config.limits.samples)
        .warm_up_time(Duration::from_millis(50))
        .measurement_time(Duration::from_millis(80))
        .configure_from_args();
    let mut measurements = Vec::new();
    for adapter in Adapter::ALL {
        for problem in &problems.problems {
            let measurement = measure(config, adapter, problem, &mut criterion);
            measurements.push(measurement);
        }
    }
    criterion.final_summary();
    let portable = if config.portable {
        portable::compare(config).map_or(PortableRoute::Unavailable, PortableRoute::from)
    } else {
        // Skipping the portable route on a host without a GPU must be visible in
        // the report, not inferred: the gate stays blocked with its own reason.
        eprintln!("portable comparison skipped: CUROBO_BENCH_PORTABLE disabled it");
        PortableRoute::Disabled
    };
    Ok(report::build(config, &problems, measurements, portable))
}

fn measure(
    config: &BenchmarkConfig,
    adapter: Adapter,
    problem: &BenchProblem,
    criterion: &mut Criterion,
) -> Measurement {
    let samples = config.limits.samples;
    let mut times = Vec::with_capacity(samples);
    let mut failures = Vec::new();
    let id = format!("{}/{}", adapter.name(), problem.id);

    let mut warm = None;
    if !config.mode.is_cold() {
        match AdapterRuntime::new(adapter, config) {
            Ok(runtime) => warm = Some(runtime),
            Err(error) => failures.push(error.to_string()),
        }
    }

    for _ in 0..samples {
        let outcome = match warm.as_mut() {
            Some(runtime) => timed(|problem| runtime.run(problem), problem),
            None => timed(
                |problem| {
                    let mut runtime = AdapterRuntime::new(adapter, config)?;
                    runtime.run(problem)
                },
                problem,
            ),
        };
        match outcome {
            Ok(nanos) => times.push(nanos),
            Err(error) => failures.push(error.to_string()),
        }
    }

    criterion.bench_function(&id, |bencher| match warm.as_mut() {
        Some(runtime) => bencher.iter(|| black_box(runtime.run(problem))),
        None => bencher.iter(|| {
            let outcome =
                AdapterRuntime::new(adapter, config).and_then(|mut runtime| runtime.run(problem));
            black_box(outcome)
        }),
    });

    summarize(config, adapter, problem, times, failures)
}

fn timed(
    mut operation: impl FnMut(&BenchProblem) -> Result<(), BenchmarkError>,
    problem: &BenchProblem,
) -> Result<u128, BenchmarkError> {
    let start = Instant::now();
    operation(problem)?;
    Ok(start.elapsed().as_nanos())
}

fn summarize(
    config: &BenchmarkConfig,
    adapter: Adapter,
    problem: &BenchProblem,
    mut times: Vec<u128>,
    failure_reasons: Vec<String>,
) -> Measurement {
    times.sort_unstable();
    let median = times.get(times.len() / 2).copied().unwrap_or_default();
    let minimum = times.first().copied().unwrap_or_default();
    let maximum = times.last().copied().unwrap_or_default();
    Measurement {
        adapter: adapter.name().to_owned(),
        problem_id: problem.id.clone(),
        backend: config.backend.name().to_owned(),
        mode: config.mode.name().to_owned(),
        cold: config.mode.is_cold(),
        samples: times.len(),
        failures: failure_reasons.len(),
        failure_reasons,
        min_ns: as_u64(minimum),
        median_ns: as_u64(median),
        max_ns: as_u64(maximum),
        input_checksum: problem.input_checksum.clone(),
    }
}

fn as_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
