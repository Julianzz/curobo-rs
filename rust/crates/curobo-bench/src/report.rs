// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Machine-readable performance reports and gate classification.

mod gates;
mod types;

use std::{fs, path::Path};

pub use types::*;

use crate::{
    config::BenchmarkConfig,
    corpus::ProblemSet,
    error::BenchmarkError,
    report::gates::{aggregate, evaluate, exclusions, hardware_id, unique_adapters},
};

/// Adapter name of the paired wgpu batch row.
///
/// The row is a normal measurement so the accelerated batch number is visible
/// in `measurements`, but it is not one of the CPU adapters: it stays out of
/// [`PerformanceReport::adapters`] and out of the CUDA baseline ratio gate,
/// which compares CPU workloads on an RTX 5090.
pub const WGPU_BATCH_ADAPTER: &str = "wgpu_self_collision_batch";

/// Builds the final report from measurements and gate evidence.
pub fn build(
    config: &BenchmarkConfig,
    problems: &ProblemSet,
    measurements: Vec<Measurement>,
    portable: PortableRoute,
) -> PerformanceReport {
    let legacy = match &portable {
        PortableRoute::Measured(value) => Some(value.legacy.clone()),
        PortableRoute::Unavailable | PortableRoute::Disabled => None,
    };
    // The adapter list describes the eight CPU adapters, so it is taken before
    // the wgpu batch row joins the measurement list.
    let adapters = unique_adapters(&measurements);
    let mut measurements = measurements;
    if let Some(row) = wgpu_batch_row(config, &portable) {
        measurements.push(row);
    }
    let gate = portable.comparison().cloned();
    let gates = evaluate(config, &measurements, &portable);
    PerformanceReport {
        schema_version: 1,
        status: aggregate(&gates),
        hardware_id: hardware_id(),
        hardware_evidence: config.cuda_evidence.clone(),
        backend: config.backend.name().to_owned(),
        mode: config.mode.name().to_owned(),
        cold: config.mode.is_cold(),
        graph_policy: config.limits.graph_policy.name().to_owned(),
        adapters,
        limits: config.limits.clone(),
        corpus_source: problems.source.clone(),
        input_checksums: problems
            .problems
            .iter()
            .map(|problem| problem.input_checksum.clone())
            .collect(),
        measurements,
        portable: gate,
        portable_legacy: legacy,
        exclusions: exclusions(),
        gates,
        failure: None,
    }
}

/// Turns the paired wgpu batch result into one standard measurement row.
///
/// `PortableComparison` keeps a per-sample output checksum but not per-sample
/// timings, so only the paired median survived the route; `min_ns` and `max_ns`
/// are set to that median rather than inventing a spread. `samples` is the
/// number of timed repetitions the route actually ran, and `failures` stays 0
/// because the route either produced a full pair or produced nothing at all
/// (an output mismatch is the gate's `output_match` verdict, not a lost sample).
/// `backend` is the route's own name (`cubecl_wgpu`), not the CPU backend of
/// the neighbouring rows.
fn wgpu_batch_row(config: &BenchmarkConfig, route: &PortableRoute) -> Option<Measurement> {
    let comparison = route.comparison()?;
    Some(Measurement {
        adapter: WGPU_BATCH_ADAPTER.to_owned(),
        problem_id: "self_collision_20_problem_batch".to_owned(),
        backend: comparison.backend.clone(),
        mode: config.mode.name().to_owned(),
        cold: config.mode.is_cold(),
        samples: comparison.samples.len(),
        failures: 0,
        failure_reasons: Vec::new(),
        min_ns: comparison.portable_ns,
        median_ns: comparison.portable_ns,
        max_ns: comparison.portable_ns,
        input_checksum: comparison.input_checksum.clone(),
    })
}

/// Builds a blocked report for a run stopped before measurement.
pub fn error_report(config: &BenchmarkConfig, error: &BenchmarkError) -> PerformanceReport {
    PerformanceReport {
        schema_version: 1,
        status: GateStatus::Blocked,
        hardware_id: hardware_id(),
        hardware_evidence: config.cuda_evidence.clone(),
        backend: config.backend.name().to_owned(),
        mode: config.mode.name().to_owned(),
        cold: config.mode.is_cold(),
        graph_policy: config.limits.graph_policy.name().to_owned(),
        adapters: Vec::new(),
        limits: config.limits.clone(),
        corpus_source: "not-loaded".to_owned(),
        input_checksums: Vec::new(),
        measurements: Vec::new(),
        portable: None,
        portable_legacy: None,
        exclusions: exclusions(),
        gates: vec![GateResult {
            name: "run_completed".to_owned(),
            status: GateStatus::Blocked,
            reason: error.to_string(),
            evidence: error.to_string(),
        }],
        failure: Some(error.to_string()),
    }
}

/// Writes the report as pretty JSON.
pub fn write(path: &Path, report: &PerformanceReport) -> Result<(), BenchmarkError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| BenchmarkError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let text = serde_json::to_string_pretty(report).map_err(|source| BenchmarkError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    fs::write(path, format!("{text}\n")).map_err(|source| BenchmarkError::Io {
        path: path.to_path_buf(),
        source,
    })
}
