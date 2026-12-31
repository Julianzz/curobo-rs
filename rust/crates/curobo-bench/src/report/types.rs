// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serializable report and baseline contracts.

use serde::{Deserialize, Serialize};

use crate::config::Limits;

/// Result of one performance gate.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    /// The gate was measured and met.
    Pass,
    /// The gate was measured and missed.
    Fail,
    /// The gate could not be measured on this host.
    Blocked,
}

/// One gate result with its evidence.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct GateResult {
    /// Stable gate name.
    pub name: String,
    /// Gate classification.
    pub status: GateStatus,
    /// Why the gate received this status.
    pub reason: String,
    /// Command, path, or measurement supporting the status.
    pub evidence: String,
}

/// One adapter/problem measurement; failures are never averaged away.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Measurement {
    /// Adapter name.
    pub adapter: String,
    /// Problem identity.
    pub problem_id: String,
    /// Backend used for the measurement.
    pub backend: String,
    /// Cold or warm run.
    pub mode: String,
    /// Whether construction was inside the timed section.
    pub cold: bool,
    /// Completed samples.
    pub samples: usize,
    /// Failed samples.
    pub failures: usize,
    /// Typed reasons for failed samples.
    pub failure_reasons: Vec<String>,
    /// Fastest sample in nanoseconds.
    pub min_ns: u64,
    /// Median successful sample in nanoseconds.
    pub median_ns: u64,
    /// Slowest successful sample in nanoseconds.
    pub max_ns: u64,
    /// Checksum of the input problem.
    pub input_checksum: String,
}

/// Per-sample output evidence for one paired measurement.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PortableSample {
    /// Sample index.
    pub index: usize,
    /// SHA-256 of native output bytes.
    pub cpu_output_checksum: String,
    /// SHA-256 of portable output bytes.
    pub portable_output_checksum: String,
    /// Largest absolute CPU/portable output difference.
    pub max_abs_diff: f32,
}

/// Paired CPU and portable measurement on one fixed-shape fixture.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PortableComparison {
    /// Kernel fixture name.
    pub kernel: String,
    /// Fixture role in the gate.
    pub fixture: String,
    /// Number of batched FK rows in this fixture.
    pub batch_rows: usize,
    /// Backend used for the portable measurement.
    pub backend: String,
    /// Checksum of the exact fixture inputs.
    pub input_checksum: String,
    /// Warm native median in nanoseconds.
    pub cpu_ns: u64,
    /// Warm portable median in nanoseconds.
    pub portable_ns: u64,
    /// `cpu_ns / portable_ns` in thousandths.
    pub speedup_milli: u128,
    /// Every measured sample with output checksums.
    pub samples: Vec<PortableSample>,
    /// Whether every sample matched the CPU output within fixture tolerance.
    pub output_match: bool,
}

/// Both the gate workload and the retained legacy tiny-fixture measurement.
#[derive(Clone, Debug)]
pub struct PortableMeasurements {
    /// Representative workload used by `portable_2x_cpu`.
    pub gate: PortableComparison,
    /// Original tiny fixture, retained to show its true slow result.
    pub legacy: PortableComparison,
}

/// How the paired portable-kernel comparison resolved for one run.
///
/// The report needs to tell "the route was disabled by configuration" apart
/// from "the route ran and produced nothing": both leave `portable` empty and
/// block `portable_2x_cpu`, but only the second one is evidence about this host.
#[derive(Clone, Debug)]
pub enum PortableRoute {
    /// Paired CPU/portable measurements were produced for both fixtures.
    Measured(Box<PortableMeasurements>),
    /// The comparison was attempted but produced no measurement.
    Unavailable,
    /// The comparison was skipped because configuration disabled it.
    Disabled,
}

impl PortableRoute {
    /// Gate comparison, when the route produced one.
    pub fn comparison(&self) -> Option<&PortableComparison> {
        match self {
            Self::Measured(measurements) => Some(&measurements.gate),
            Self::Unavailable | Self::Disabled => None,
        }
    }
}

impl From<PortableMeasurements> for PortableRoute {
    fn from(measurements: PortableMeasurements) -> Self {
        Self::Measured(Box::new(measurements))
    }
}

/// Contract of the absent RTX 5090 baseline.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BaselineContract {
    /// Schema version.
    pub schema_version: u32,
    /// Hardware identity the numbers belong to.
    pub hardware_id: String,
    /// Backend that produced the numbers.
    pub backend: String,
    /// Graph policy held fixed by the producer.
    pub graph_policy: String,
    /// Checksums of the exact inputs.
    pub input_checksums: Vec<String>,
    /// Per-adapter reference timings.
    pub measurements: Vec<BaselineMeasurement>,
}

/// One baseline timing.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BaselineMeasurement {
    /// Adapter name.
    pub adapter: String,
    /// Problem identity.
    pub problem_id: String,
    /// Warm median in nanoseconds.
    pub median_ns: u64,
}

/// First recorded Metal baseline for the portable gate.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MetalBaseline {
    /// Schema version.
    pub schema_version: u32,
    /// Kernel fixture name.
    pub kernel: String,
    /// Warm median in nanoseconds.
    pub median_ns: u64,
}

/// Complete machine-readable report.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PerformanceReport {
    /// Report schema version.
    pub schema_version: u32,
    /// Aggregated gate status.
    pub status: GateStatus,
    /// Hardware identity supplied to the harness.
    pub hardware_id: String,
    /// Device discovery evidence.
    pub hardware_evidence: String,
    /// Backend named in the report.
    pub backend: String,
    /// Cold or warm run.
    pub mode: String,
    /// Whether construction was timed.
    pub cold: bool,
    /// Graph policy held fixed for all measurements.
    pub graph_policy: String,
    /// Adapter names present in the report.
    pub adapters: Vec<String>,
    /// Solver budgets.
    pub limits: Limits,
    /// Input source and subset provenance.
    pub corpus_source: String,
    /// Checksums of every input problem.
    pub input_checksums: Vec<String>,
    /// Per-problem measurements.
    pub measurements: Vec<Measurement>,
    /// Representative paired portable comparison used by the gate.
    pub portable: Option<PortableComparison>,
    /// Retained tiny-fixture comparison, never used to pass the gate.
    pub portable_legacy: Option<PortableComparison>,
    /// Explicitly excluded timing paths.
    pub exclusions: Vec<String>,
    /// Gate outcomes.
    pub gates: Vec<GateResult>,
    /// Reason the run stopped early, if any.
    pub failure: Option<String>,
}
