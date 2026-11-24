// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-shape fixtures used by the paired CPU/portable measurement.

use curobo_kernels::{CoreKernel, CoreShape, Fixture, fixtures};

use crate::{config::BenchmarkConfig, corpus, error::BenchmarkError};

/// States in the representative self-collision batch.
pub const GATE_BATCH_ROWS: usize = 32_768;

const SPHERES: usize = 16;
const PAIRS: usize = 512;
const CENTRES: [f32; SPHERES] = [
    -0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12, 0.16, -0.16, -0.10, -0.02, 0.02, 0.06, 0.10, 0.14,
    0.18,
];
const RADII: [f32; SPHERES] = [
    0.030, 0.032, 0.034, 0.036, 0.038, 0.040, 0.042, 0.044, 0.029, 0.033, 0.037, 0.041, 0.035,
    0.039, 0.043, 0.045,
];
const PAIR_PATTERN: [f32; 32] = [
    0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 1.0, 3.0, 2.0, 3.0, 2.0, 4.0, 3.0, 4.0, 3.0, 5.0, 4.0, 5.0, 4.0,
    6.0, 5.0, 6.0, 5.0, 7.0, 6.0, 7.0, 6.0, 8.0, 7.0, 8.0, 9.0, 10.0,
];

/// A fixture plus the checksum of its exact input vector.
pub struct NamedFixture {
    /// Fixture passed to both backends.
    pub fixture: Fixture,
    /// Kernel name.
    pub kernel: &'static str,
    /// Stable fixture role.
    pub role: &'static str,
    /// Number of work items in this fixture.
    pub batch_rows: usize,
    /// SHA-256 over the fixture's source identity and input values.
    pub input_checksum: String,
}

/// Builds the representative self-collision fixture from the 20-problem subset.
pub fn gate(config: &BenchmarkConfig) -> Result<NamedFixture, BenchmarkError> {
    let problems = corpus::load(&config.subset)?;
    let count = problems.problems.len();
    let mut spheres = Vec::with_capacity(GATE_BATCH_ROWS * SPHERES * 4);
    for row in 0..GATE_BATCH_ROWS {
        let problem = &problems.problems[row % count];
        for (sphere, centre) in CENTRES.iter().enumerate() {
            spheres.extend([
                *centre + problem.delta[0] * 0.2_f32,
                problem.delta[1] * 0.2_f32,
                problem.delta[2] * 0.2_f32,
                RADII[sphere] + problem.delta[3] * 0.05_f32,
            ]);
        }
    }
    let mut pairs = Vec::with_capacity(PAIRS * 2);
    for pair in 0..PAIRS * 2 {
        pairs.push(PAIR_PATTERN[pair % PAIR_PATTERN.len()]);
    }
    let scalars = [1.0_f32, 0.0_f32];
    let mut identity = format!(
        "self_collision_gate|{GATE_BATCH_ROWS}|{SPHERES}|{PAIRS}|{}",
        problems.source
    );
    for problem in &problems.problems {
        identity.push('|');
        identity.push_str(&problem.input_checksum);
    }
    let mut input_bytes = identity.into_bytes();
    append_f32(&mut input_bytes, &spheres);
    append_f32(&mut input_bytes, &pairs);
    append_f32(&mut input_bytes, &scalars);
    let input_checksum = corpus::sha256_hex(&input_bytes)?;
    let fixture = Fixture::builder(
        CoreKernel::SelfCollisionMetric,
        CoreShape::new(GATE_BATCH_ROWS, 6, SPHERES, SPHERES, PAIRS, 0),
    )
    .read("scalars", scalars.to_vec())
    .read("spheres", spheres)
    .read("pairs", pairs)
    .write("distance", GATE_BATCH_ROWS)
    .build();
    Ok(NamedFixture {
        fixture,
        kernel: "self_collision_metric",
        role: "self_collision_20_problem_batch",
        batch_rows: GATE_BATCH_ROWS,
        input_checksum,
    })
}

/// Returns the original tiny FK fixture so its true slow result stays visible.
pub fn legacy() -> Result<NamedFixture, BenchmarkError> {
    let fixture = fixtures()
        .into_iter()
        .find(|fixture| fixture.kernel() == CoreKernel::FkChain)
        .ok_or_else(|| BenchmarkError::Corpus {
            reason: "the legacy FK kernel fixture is missing".to_owned(),
        })?;
    let identity = format!("fk_chain_legacy|batch={}", fixture.shape().batch);
    let input_checksum = corpus::sha256_hex(identity.as_bytes())?;
    let batch_rows = fixture.shape().batch;
    Ok(NamedFixture {
        fixture,
        kernel: "fk_chain",
        role: "fk_chain_tiny_legacy",
        batch_rows,
        input_checksum,
    })
}

fn append_f32(target: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        target.extend_from_slice(&value.to_le_bytes());
    }
}
