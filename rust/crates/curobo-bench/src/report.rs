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

/// Builds the final report from measurements and gate evidence.
pub fn build(
    config: &BenchmarkConfig,
    problems: &ProblemSet,
    measurements: Vec<Measurement>,
    portable: Option<PortableMeasurements>,
) -> PerformanceReport {
    let legacy = portable.as_ref().map(|value| value.legacy.clone());
    let gate = portable.map(|value| value.gate);
    let gates = evaluate(config, &measurements, &gate);
    PerformanceReport {
        schema_version: 1,
        status: aggregate(&gates),
        hardware_id: hardware_id(),
        hardware_evidence: config.cuda_evidence.clone(),
        backend: config.backend.name().to_owned(),
        mode: config.mode.name().to_owned(),
        cold: config.mode.is_cold(),
        graph_policy: config.limits.graph_policy.name().to_owned(),
        adapters: unique_adapters(&measurements),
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
