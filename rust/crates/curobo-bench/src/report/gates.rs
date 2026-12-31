// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Performance gate classification and evidence.

use std::{fs, path::Path};

use serde::de::DeserializeOwned;

use crate::{
    config::{Backend, BenchmarkConfig},
    report::{
        BaselineContract, GateResult, GateStatus, Measurement, MetalBaseline, PortableRoute,
        WGPU_BATCH_ADAPTER,
    },
};

pub(crate) fn evaluate(
    config: &BenchmarkConfig,
    measurements: &[Measurement],
    portable: &PortableRoute,
) -> Vec<GateResult> {
    vec![
        baseline_gate(config),
        cuda_gate(config, measurements),
        portable_gate(portable),
        metal_gate(config, portable),
        failure_gate(measurements),
    ]
}

pub(crate) fn aggregate(gates: &[GateResult]) -> GateStatus {
    if gates.iter().any(|gate| gate.status == GateStatus::Fail) {
        return GateStatus::Fail;
    }
    if gates.iter().any(|gate| gate.status == GateStatus::Blocked) {
        return GateStatus::Blocked;
    }
    GateStatus::Pass
}

pub(crate) fn unique_adapters(measurements: &[Measurement]) -> Vec<String> {
    let mut names = Vec::new();
    for measurement in measurements {
        if !names.contains(&measurement.adapter) {
            names.push(measurement.adapter.clone());
        }
    }
    names
}

pub(crate) fn exclusions() -> Vec<String> {
    vec![
        "negative_collision_buffer_ik corpus problems".to_owned(),
        "scene updates, I/O, and scoring inside timed sections".to_owned(),
        "profiled timing summaries".to_owned(),
        "CUDA graphs on non-CUDA backends".to_owned(),
    ]
}

pub(crate) fn hardware_id() -> String {
    std::env::var("CUROBO_BENCH_HARDWARE_ID").unwrap_or_else(|_| {
        format!(
            "unverified-{}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })
}

fn baseline_gate(config: &BenchmarkConfig) -> GateResult {
    match read_json::<BaselineContract>(&config.baseline) {
        Ok(baseline) => GateResult {
            name: "baseline_present".to_owned(),
            status: GateStatus::Pass,
            reason: "RTX 5090 baseline contract parsed".to_owned(),
            evidence: format!(
                "{}: {} measurements, checksums {}",
                config.baseline.display(),
                baseline.measurements.len(),
                baseline.input_checksums.len()
            ),
        },
        Err(reason) => GateResult {
            name: "baseline_present".to_owned(),
            status: GateStatus::Blocked,
            reason,
            evidence: format!(
                "missing or invalid baseline at {}",
                config.baseline.display()
            ),
        },
    }
}

fn cuda_gate(config: &BenchmarkConfig, measurements: &[Measurement]) -> GateResult {
    let name = "cuda_1_5x".to_owned();
    if config.backend != Backend::CubeClCuda {
        return GateResult {
            name,
            status: GateStatus::Blocked,
            reason: format!("backend {} is not CUDA", config.backend.name()),
            evidence: config.cuda_evidence.clone(),
        };
    }
    let Some(device) = config.cuda_device.as_deref() else {
        return GateResult {
            name,
            status: GateStatus::Blocked,
            reason: "no CUDA device discovered".to_owned(),
            evidence: config.cuda_evidence.clone(),
        };
    };
    if !device.to_ascii_lowercase().contains("5090") {
        return GateResult {
            name,
            status: GateStatus::Blocked,
            reason: format!("device `{device}` is not an RTX 5090"),
            evidence: config.cuda_evidence.clone(),
        };
    }
    let baseline = match read_json::<BaselineContract>(&config.baseline) {
        Ok(value) => value,
        Err(reason) => {
            return GateResult {
                name,
                status: GateStatus::Blocked,
                reason,
                evidence: config.baseline.display().to_string(),
            };
        }
    };
    let mut worst = 0_u128;
    // The paired wgpu batch row is a portable measurement on another device, so
    // the RTX 5090 CPU baseline has no reference for it and never will.
    let cpu_measurements = measurements
        .iter()
        .filter(|measurement| measurement.adapter != WGPU_BATCH_ADAPTER);
    for measurement in cpu_measurements {
        let reference = baseline.measurements.iter().find(|entry| {
            entry.adapter == measurement.adapter && entry.problem_id == measurement.problem_id
        });
        let Some(reference) = reference else {
            return GateResult {
                name,
                status: GateStatus::Blocked,
                reason: format!(
                    "baseline has no {} / {} measurement",
                    measurement.adapter, measurement.problem_id
                ),
                evidence: config.baseline.display().to_string(),
            };
        };
        worst = worst.max(ratio_milli(measurement.median_ns, reference.median_ns));
    }
    GateResult {
        name,
        status: if worst <= 1500 {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        reason: format!("worst warmed CUDA / RTX 5090 ratio was {worst} milli"),
        evidence: config.baseline.display().to_string(),
    }
}

fn portable_gate(portable: &PortableRoute) -> GateResult {
    match portable {
        PortableRoute::Measured(measurements) => {
            let value = &measurements.gate;
            GateResult {
                name: "portable_2x_cpu".to_owned(),
                status: if value.output_match && value.speedup_milli >= 2000 {
                    GateStatus::Pass
                } else {
                    GateStatus::Fail
                },
                reason: format!(
                    "{} {} rows speedup was {} milli; outputs_match={}",
                    value.fixture, value.batch_rows, value.speedup_milli, value.output_match
                ),
                evidence: format!(
                    "cpu_ns={} portable_ns={} input_checksum={}",
                    value.cpu_ns, value.portable_ns, value.input_checksum
                ),
            }
        }
        PortableRoute::Unavailable => GateResult {
            name: "portable_2x_cpu".to_owned(),
            status: GateStatus::Blocked,
            reason: "no paired portable measurement was produced".to_owned(),
            evidence: "portable backend did not run".to_owned(),
        },
        PortableRoute::Disabled => GateResult {
            name: "portable_2x_cpu".to_owned(),
            status: GateStatus::Blocked,
            reason: "portable comparison disabled by configuration (`CUROBO_BENCH_PORTABLE=0`)"
                .to_owned(),
            evidence: "portable route disabled; this host was not probed".to_owned(),
        },
    }
}

fn metal_gate(config: &BenchmarkConfig, portable: &PortableRoute) -> GateResult {
    let current = match portable.comparison() {
        Some(value) => value,
        None => {
            return GateResult {
                name: "metal_first_1_2x".to_owned(),
                status: GateStatus::Blocked,
                reason: "no portable measurement to compare".to_owned(),
                evidence: "portable backend did not run".to_owned(),
            };
        }
    };
    let baseline = match read_json::<MetalBaseline>(&config.metal_baseline) {
        Ok(value) => value,
        Err(reason) => {
            return GateResult {
                name: "metal_first_1_2x".to_owned(),
                status: GateStatus::Blocked,
                reason,
                evidence: format!(
                    "missing first Metal baseline at {}",
                    config.metal_baseline.display()
                ),
            };
        }
    };
    let ratio = ratio_milli(current.portable_ns, baseline.median_ns);
    GateResult {
        name: "metal_first_1_2x".to_owned(),
        status: if ratio <= 1200 {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        reason: format!(
            "{} portable / first Metal ratio was {ratio} milli",
            current.kernel
        ),
        evidence: format!(
            "portable_ns={} first_ns={}",
            current.portable_ns, baseline.median_ns
        ),
    }
}

fn failure_gate(measurements: &[Measurement]) -> GateResult {
    let failures = measurements
        .iter()
        .map(|value| value.failures)
        .sum::<usize>();
    GateResult {
        name: "failures_visible".to_owned(),
        status: if failures == 0 {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        reason: format!(
            "{failures} failed samples across {} measurements",
            measurements.len()
        ),
        evidence: measurements
            .iter()
            .filter(|value| value.failures > 0)
            .map(|value| format!("{}/{}", value.adapter, value.problem_id))
            .collect::<Vec<_>>()
            .join(","),
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("cannot parse {}: {error}", path.display()))
}

fn ratio_milli(value: u64, reference: u64) -> u128 {
    u128::from(value).saturating_mul(1000) / u128::from(reference.max(1))
}
