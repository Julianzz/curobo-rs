// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Corpus clone, YAML decoding, and deterministic subset selection.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use crate::{
    corpus::{self, ProblemSet, SUBSET_SIZE},
    error::BenchmarkError,
};
use serde::Serialize;
use yaml_rust2::{Yaml, YamlLoader};

use super::{CorpusEntry, CorpusManifest, Options};

pub(crate) fn clone_repository(options: &Options) -> Result<(), BenchmarkError> {
    if options.destination.exists() {
        return Err(BenchmarkError::Corpus {
            reason: format!(
                "destination {} already exists",
                options.destination.display()
            ),
        });
    }
    let status = Command::new("git")
        .env("GIT_MASTER", "1")
        .args(["clone", "--depth", "1", &options.repo])
        .arg(&options.destination)
        .status()
        .map_err(|source| BenchmarkError::Io {
            path: options.destination.clone(),
            source,
        })?;
    if !status.success() {
        return Err(BenchmarkError::Corpus {
            reason: format!("git clone exited with {status}"),
        });
    }
    Ok(())
}

pub(crate) fn collect(options: &Options) -> Result<(CorpusManifest, ProblemSet), BenchmarkError> {
    let mut entries = Vec::new();
    let mut excluded = 0_usize;
    let mut checksums = BTreeMap::new();
    for (dataset, filename) in [
        ("motion_benchmaker", "mb_set.yaml"),
        ("mpinets", "mpinets_set.yaml"),
    ] {
        let path = find_file(&options.destination, filename)?;
        let bytes = fs::read(&path).map_err(|source| BenchmarkError::Io {
            path: path.clone(),
            source,
        })?;
        let text = String::from_utf8(bytes.clone()).map_err(|source| BenchmarkError::Corpus {
            reason: format!("{} is not UTF-8: {source}", path.display()),
        })?;
        checksums.insert(filename.to_owned(), corpus::sha256_hex(&bytes)?);
        let documents =
            YamlLoader::load_from_str(&text).map_err(|source| BenchmarkError::Corpus {
                reason: format!("{} failed to parse: {source}", path.display()),
            })?;
        let document = documents.first().ok_or_else(|| BenchmarkError::Corpus {
            reason: format!("{} has no YAML document", path.display()),
        })?;
        let scenes = document.as_hash().ok_or_else(|| BenchmarkError::Corpus {
            reason: format!("{} is not a scene mapping", path.display()),
        })?;
        for (scene_key, problems) in scenes {
            let scene = scene_key.as_str().ok_or_else(|| BenchmarkError::Corpus {
                reason: format!("{} has a non-string scene name", path.display()),
            })?;
            let list = problems.as_vec().ok_or_else(|| BenchmarkError::Corpus {
                reason: format!("{} scene {scene} is not a problem list", path.display()),
            })?;
            for (index, problem) in list.iter().enumerate() {
                if collision_buffer(problem)? < 0.0_f32 {
                    excluded += 1;
                    continue;
                }
                entries.push(CorpusEntry {
                    id: format!("{dataset}|{scene}|{index}"),
                    dataset: dataset.to_owned(),
                    scene: scene.to_owned(),
                    problem: index,
                });
            }
        }
    }
    if entries.len() != options.expected {
        return Err(BenchmarkError::Corpus {
            reason: format!(
                "found {} eligible problems and {excluded} exclusions, expected {}",
                entries.len(),
                options.expected
            ),
        });
    }
    let manifest = CorpusManifest {
        schema_version: 1,
        source: "fishbotics/robometrics".to_owned(),
        repo_url: options.repo.clone(),
        yaml_checksums: checksums,
        eligible_count: entries.len(),
        excluded_count: excluded,
        problems: entries,
    };
    let subset = subset(&manifest)?;
    Ok((manifest, subset))
}

fn subset(manifest: &CorpusManifest) -> Result<ProblemSet, BenchmarkError> {
    let mut ranked = Vec::with_capacity(manifest.problems.len());
    for entry in &manifest.problems {
        ranked.push((corpus::sha256_hex(entry.id.as_bytes())?, entry));
    }
    ranked.sort_by(|left, right| left.0.cmp(&right.0));
    let mut problems = Vec::with_capacity(SUBSET_SIZE);
    for (digest, entry) in ranked.into_iter().take(SUBSET_SIZE) {
        let bytes = digest.as_bytes();
        let mut delta = [0.0_f32; 7];
        for (index, value) in delta.iter_mut().enumerate() {
            let signed = i16::from(bytes.get(index).copied().unwrap_or_default() % 17) - 8;
            *value = f32::from(signed) / 100.0_f32;
        }
        let seed = u64::try_from(entry.problem).map_err(|_| BenchmarkError::Corpus {
            reason: format!("problem index {} is not a u64", entry.problem),
        })?;
        problems.push(corpus::problem(entry.id.clone(), seed, delta)?);
    }
    Ok(ProblemSet {
        schema_version: 1,
        source: "robometrics".to_owned(),
        corpus_count: Some(manifest.eligible_count),
        subset_size: SUBSET_SIZE,
        selection: "first 20 SHA-256-sorted problem identities".to_owned(),
        problems,
    })
}

fn collision_buffer(problem: &Yaml) -> Result<f32, BenchmarkError> {
    let value = problem
        .as_hash()
        .and_then(|hash| hash.get(&Yaml::String("collision_buffer_ik".to_owned())))
        .ok_or_else(|| BenchmarkError::Corpus {
            reason: "a corpus problem has no collision_buffer_ik".to_owned(),
        })?;
    match value {
        Yaml::Integer(number) => {
            i16::try_from(*number)
                .map(f32::from)
                .map_err(|_| BenchmarkError::Corpus {
                    reason: "collision_buffer_ik is outside the benchmark range".to_owned(),
                })
        }
        Yaml::Real(text) | Yaml::String(text) => {
            text.parse::<f32>().map_err(|error| BenchmarkError::Corpus {
                reason: format!("collision_buffer_ik is not numeric: {error}"),
            })
        }
        _ => Err(BenchmarkError::Corpus {
            reason: "collision_buffer_ik has an unsupported YAML type".to_owned(),
        }),
    }
}

fn find_file(root: &Path, name: &str) -> Result<PathBuf, BenchmarkError> {
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let entries = fs::read_dir(&directory).map_err(|source| BenchmarkError::Io {
            path: directory.clone(),
            source,
        })?;
        for entry in entries {
            let entry = entry.map_err(|source| BenchmarkError::Io {
                path: directory.clone(),
                source,
            })?;
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().is_some_and(|value| value == name) {
                return Ok(path);
            }
        }
    }
    Err(BenchmarkError::Corpus {
        reason: format!("{name} was not found under {}", root.display()),
    })
}

pub(crate) fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), BenchmarkError> {
    let text = serde_json::to_string_pretty(value).map_err(|source| BenchmarkError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    fs::write(path, format!("{text}\n")).map_err(|source| BenchmarkError::Io {
        path: path.to_path_buf(),
        source,
    })
}
