// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Paired wall-clock timing with output evidence outside the timed section.

use std::time::Instant;

use curobo_kernels::{KernelClient, Outputs, PreparedReference};

use super::fixture::NamedFixture;
use crate::{
    corpus,
    error::BenchmarkError,
    report::{PortableComparison, PortableSample},
};

const ABS_TOLERANCE: f32 = 2.0e-5;
const REL_TOLERANCE: f32 = 2.0e-4;

/// Times both backends on the same fixture and records per-sample outputs.
pub fn measure(
    client: &KernelClient,
    named: &NamedFixture,
    reps: usize,
) -> Result<PortableComparison, BenchmarkError> {
    let mut cpu =
        PreparedReference::new(&named.fixture).map_err(|error| BenchmarkError::Backend {
            reason: format!("{error:?}"),
        })?;
    let portable = client.prepare(&named.fixture);
    cpu.run().map_err(|error| BenchmarkError::Backend {
        reason: format!("{error:?}"),
    })?;
    client
        .run_prepared(&portable)
        .map_err(|error| BenchmarkError::Backend {
            reason: format!("{error:?}"),
        })?;

    let mut cpu_times = Vec::with_capacity(reps);
    let mut portable_times = Vec::with_capacity(reps);
    let mut samples = Vec::with_capacity(reps);
    let mut output_match = true;

    for index in 0..reps {
        let start = Instant::now();
        let cpu_output = cpu.run().map_err(|error| BenchmarkError::Backend {
            reason: format!("{error:?}"),
        })?;
        cpu_times.push(start.elapsed().as_nanos());
        let start = Instant::now();
        let portable_output =
            client
                .run_prepared(&portable)
                .map_err(|error| BenchmarkError::Backend {
                    reason: format!("{error:?}"),
                })?;
        portable_times.push(start.elapsed().as_nanos());
        let (cpu_checksum, portable_checksum, max_abs_diff, matched) =
            output_evidence(&cpu_output, &portable_output)?;
        output_match &= matched;
        samples.push(PortableSample {
            index,
            cpu_output_checksum: cpu_checksum,
            portable_output_checksum: portable_checksum,
            max_abs_diff,
        });
    }

    cpu_times.sort_unstable();
    portable_times.sort_unstable();
    let cpu_ns = nanos(cpu_times[cpu_times.len() / 2]);
    let portable_ns = nanos(portable_times[portable_times.len() / 2]);
    let speedup_milli = u128::from(cpu_ns).saturating_mul(1000) / u128::from(portable_ns.max(1));
    Ok(PortableComparison {
        kernel: named.kernel.to_owned(),
        fixture: named.role.to_owned(),
        batch_rows: named.batch_rows,
        backend: "cubecl_wgpu".to_owned(),
        input_checksum: named.input_checksum.clone(),
        cpu_ns,
        portable_ns,
        speedup_milli,
        samples,
        output_match,
    })
}

fn output_evidence(
    cpu: &Outputs,
    portable: &Outputs,
) -> Result<(String, String, f32, bool), BenchmarkError> {
    let cpu_checksum = checksum(cpu)?;
    let portable_checksum = checksum(portable)?;
    let mut maximum = 0.0_f32;
    let mut matched = true;
    for (expected_binding, actual_binding) in cpu.all().iter().zip(portable.all()) {
        if expected_binding.len() != actual_binding.len() {
            return Err(BenchmarkError::Backend {
                reason: "portable output binding length differs from CPU".to_owned(),
            });
        }
        for (expected, actual) in expected_binding.iter().zip(actual_binding) {
            let difference = (*actual - *expected).abs();
            maximum = maximum.max(difference);
            let tolerance = ABS_TOLERANCE + REL_TOLERANCE * expected.abs();
            matched &= difference <= tolerance;
        }
    }
    Ok((cpu_checksum, portable_checksum, maximum, matched))
}

fn checksum(output: &Outputs) -> Result<String, BenchmarkError> {
    let mut bytes = Vec::new();
    for binding in output.all() {
        for value in binding {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    corpus::sha256_hex(&bytes)
}

fn nanos(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
