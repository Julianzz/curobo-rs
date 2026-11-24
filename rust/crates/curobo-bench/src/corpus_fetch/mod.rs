// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robometrics corpus fetch and deterministic subset generation.

mod load;
mod parse;

use std::{collections::BTreeMap, path::PathBuf};

use crate::{corpus, error::BenchmarkError};
use serde::Serialize;

/// One eligible corpus problem.
#[derive(Clone, Serialize)]
pub(crate) struct CorpusEntry {
    /// Stable identity.
    pub(crate) id: String,
    /// Source dataset.
    pub(crate) dataset: String,
    /// Scene name.
    pub(crate) scene: String,
    /// Problem index inside the scene.
    pub(crate) problem: usize,
}

/// Full corpus manifest written beside the subset.
#[derive(Serialize)]
pub(crate) struct CorpusManifest {
    /// Schema version.
    pub(crate) schema_version: u32,
    /// Dataset source.
    pub(crate) source: String,
    /// Repository URL.
    pub(crate) repo_url: String,
    /// SHA-256 of each source YAML.
    pub(crate) yaml_checksums: BTreeMap<String, String>,
    /// Eligible problem count.
    pub(crate) eligible_count: usize,
    /// Excluded problem count.
    pub(crate) excluded_count: usize,
    /// Eligible problems.
    pub(crate) problems: Vec<CorpusEntry>,
}

/// Parsed fetch options.
pub(crate) struct Options {
    /// New clone destination.
    pub(crate) destination: PathBuf,
    /// Output directory for generated manifests.
    pub(crate) output: PathBuf,
    /// Repository URL.
    pub(crate) repo: String,
    /// Expected eligible count.
    pub(crate) expected: usize,
}

/// Fetches the corpus and writes the full manifest and 20-problem subset.
pub fn fetch() -> Result<(), BenchmarkError> {
    let options = parse::parse_args()?;
    load::clone_repository(&options)?;
    let (manifest, subset) = load::collect(&options)?;
    load::write_json(&options.output.join("robometrics-corpus.json"), &manifest)?;
    corpus::save(&subset, &options.output.join("corpus-subset-20.json"))?;
    println!(
        "wrote {} problems and {} exclusions to {}",
        manifest.eligible_count,
        manifest.excluded_count,
        options.output.display()
    );
    Ok(())
}
