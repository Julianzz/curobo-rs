// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic benchmark problem identities and checksums.

use std::{collections::BTreeSet, fmt::Write as _, fs, path::Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::BenchmarkError;

/// Number of problems in the committed subset.
pub const SUBSET_SIZE: usize = 20;

/// Number of eligible robometrics problems after the documented exclusions.
pub const EXPECTED_CORPUS_SIZE: usize = 2590;

/// One benchmark input.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct BenchProblem {
    /// Stable identity within its source corpus.
    pub id: String,
    /// Deterministic seed used by derived goals.
    pub seed: u64,
    /// Seven small joint-space offsets applied to the default posture.
    pub delta: [f32; 7],
    /// SHA-256 over `id|seed|delta`.
    pub input_checksum: String,
}

/// The committed subset and its provenance.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ProblemSet {
    /// Schema version of this document.
    pub schema_version: u32,
    /// Source of the problem identities.
    pub source: String,
    /// Full corpus size when the subset came from robometrics.
    pub corpus_count: Option<usize>,
    /// Number of selected problems.
    pub subset_size: usize,
    /// Human-readable selection rule.
    pub selection: String,
    /// Selected problems.
    pub problems: Vec<BenchProblem>,
}

/// Loads and validates the deterministic subset.
pub fn load(path: &Path) -> Result<ProblemSet, BenchmarkError> {
    let text = fs::read_to_string(path).map_err(|source| BenchmarkError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let set: ProblemSet = serde_json::from_str(&text).map_err(|source| BenchmarkError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    validate(&set, path)?;
    Ok(set)
}

/// Writes a validated subset to `path`.
pub fn save(set: &ProblemSet, path: &Path) -> Result<(), BenchmarkError> {
    validate(set, path)?;
    let text = serde_json::to_string_pretty(set).map_err(|source| BenchmarkError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    fs::write(path, format!("{text}\n")).map_err(|source| BenchmarkError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Builds a problem and its checksum from deterministic values.
pub fn problem(id: String, seed: u64, delta: [f32; 7]) -> Result<BenchProblem, BenchmarkError> {
    let input_checksum = checksum(&id, seed, &delta)?;
    Ok(BenchProblem {
        id,
        seed,
        delta,
        input_checksum,
    })
}

/// Recomputes the checksum of one problem.
pub fn checksum(id: &str, seed: u64, delta: &[f32; 7]) -> Result<String, BenchmarkError> {
    let values = delta
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    sha256_hex(format!("{id}|{seed}|{values}").as_bytes())
}

/// Hex-encoded SHA-256 of arbitrary bytes.
pub fn sha256_hex(bytes: &[u8]) -> Result<String, BenchmarkError> {
    let digest = Sha256::digest(bytes);
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(text, "{byte:02x}").map_err(|source| BenchmarkError::Corpus {
            reason: source.to_string(),
        })?;
    }
    Ok(text)
}

fn validate(set: &ProblemSet, path: &Path) -> Result<(), BenchmarkError> {
    if set.schema_version != 1
        || set.problems.len() != SUBSET_SIZE
        || set.subset_size != SUBSET_SIZE
    {
        return Err(BenchmarkError::Corpus {
            reason: format!("{} has an invalid schema or subset size", path.display()),
        });
    }
    if set
        .corpus_count
        .is_some_and(|count| count != EXPECTED_CORPUS_SIZE)
    {
        return Err(BenchmarkError::Corpus {
            reason: format!(
                "{} declares {} corpus problems, expected {EXPECTED_CORPUS_SIZE}",
                path.display(),
                set.corpus_count.unwrap_or_default()
            ),
        });
    }
    let mut ids = BTreeSet::new();
    for entry in &set.problems {
        if !ids.insert(entry.id.as_str()) {
            return Err(BenchmarkError::Corpus {
                reason: format!("{} repeats problem {}", path.display(), entry.id),
            });
        }
        if !entry.delta.iter().all(|value| value.is_finite()) {
            return Err(BenchmarkError::Corpus {
                reason: format!("{} has a non-finite delta", entry.id),
            });
        }
        let expected = checksum(&entry.id, entry.seed, &entry.delta)?;
        if expected != entry.input_checksum {
            return Err(BenchmarkError::Corpus {
                reason: format!("{} has a mismatched input checksum", entry.id),
            });
        }
    }
    Ok(())
}
