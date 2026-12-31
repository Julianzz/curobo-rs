// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Paired CPU and portable-kernel timing on identical fixed-shape inputs.

mod fixture;
mod timing;

use curobo_gpu::BackendKind;
use curobo_kernels::client_for;

use crate::{config::BenchmarkConfig, error::BenchmarkError, report::PortableMeasurements};

/// Measures both fixtures on CPU and wgpu; returns `None` and logs the blocker.
pub fn compare(config: &BenchmarkConfig) -> Option<PortableMeasurements> {
    match try_compare(config) {
        Ok(measurements) => Some(measurements),
        Err(error) => {
            eprintln!("portable comparison blocked: {error}");
            None
        }
    }
}

/// Typed paired measurements for the gate and the retained legacy fixture.
pub fn try_compare(config: &BenchmarkConfig) -> Result<PortableMeasurements, BenchmarkError> {
    // `cubecl-wgpu` panics inside its runtime when the host has no adapter for
    // the requested graphics API (observed on the GitHub ubuntu runner), and the
    // panic happens on a CubeCL worker thread, so `catch_unwind` around this
    // call would not keep the benchmark alive. Probe the adapters without
    // building a client first and turn a missing adapter into the typed blocker
    // the report already knows how to record.
    let probe = curobo_gpu::probe_portable_adapters();
    if probe.reports.is_empty() {
        return Err(BenchmarkError::Backend {
            reason: format!("no portable adapter was probed: {:?}", probe.failures),
        });
    }
    let client = client_for(BackendKind::CubeClWgpu).map_err(|error| BenchmarkError::Backend {
        reason: format!("{error:?}"),
    })?;
    let reps = config.limits.samples.max(3);
    let gate_fixture = fixture::gate(config)?;
    let gate = timing::measure(&client, &gate_fixture, reps)?;
    let legacy_fixture = fixture::legacy()?;
    let legacy = timing::measure(&client, &legacy_fixture, reps)?;
    Ok(PortableMeasurements { gate, legacy })
}
