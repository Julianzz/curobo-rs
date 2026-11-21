// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schema and validation of `rust/fixtures/golden/manifest.json`.
//!
//! The manifest is written only by `rust/tools/export_golden.py`; this crate
//! reads it and never rewrites it. Validation rejects a manifest whose fixture
//! list, checksums, block table, tensor declarations, or file paths disagree
//! with each other, so a comparison can never run against a self-inconsistent
//! oracle.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

use serde::Deserialize;

use crate::compare::{Backend, Tolerance};
use crate::error::ParityError;
use crate::hash::sha256_hex;

/// Manifest schema version this crate implements.
pub const SCHEMA_VERSION: u32 = 1;
/// Value of the manifest's `kind` field.
pub const MANIFEST_KIND: &str = "analytical-golden";
/// Manifest file name inside the golden fixture directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// Suite status that may carry fixtures.
pub const SUITE_READY: &str = "ready";
/// Suite status that must never carry fixtures.
pub const SUITE_BLOCKED: &str = "blocked";

/// Golden fixture manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    /// Schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Document kind; must equal [`MANIFEST_KIND`].
    pub kind: String,
    /// Exporter identity and checksum.
    pub generator: Generator,
    /// cuRobo revision the fixtures were exported from.
    pub curobo_source: SourceRevision,
    /// Source files pinned by the manifest.
    #[serde(default)]
    pub sources: Vec<SourceFile>,
    /// Python environment used by the exporter; kept verbatim.
    #[serde(default)]
    pub python_environment: serde_json::Value,
    /// Capability probe recorded at export time.
    #[serde(default)]
    pub environment: Option<Environment>,
    /// Robot the robot-specific fixtures were exported for.
    pub robot: String,
    /// Export seed.
    pub seed: u64,
    /// Dtype spelling the exporter used by default.
    pub default_dtype: String,
    /// Tolerance multiplier per backend name.
    pub backend_multipliers: BTreeMap<String, f32>,
    /// The comparison rule the fixtures were written for.
    pub comparison_rule: String,
    /// SHA-256 over the fixture name/path/checksum triplets.
    pub fixture_digest: String,
    /// Suite table, ready and blocked.
    pub suites: Vec<SuiteSpec>,
    /// Names of the blocked oracle suites.
    pub blocked_suites: Vec<String>,
    /// Fixture files, sorted by name.
    pub fixtures: Vec<FixtureSpec>,
}

/// Exporter identity.
#[derive(Clone, Debug, Deserialize)]
pub struct Generator {
    /// Repository-relative exporter path.
    pub path: String,
    /// Exporter version.
    pub version: String,
    /// SHA-256 of the exporter file.
    pub sha256: String,
}

/// cuRobo source revision the fixtures describe.
#[derive(Clone, Debug, Deserialize)]
pub struct SourceRevision {
    /// Git SHA of the source tree.
    pub git_sha: String,
    /// Whether tracked files were dirty at export time.
    pub tracked_dirty: bool,
    /// Package version derived from the source tree.
    pub package_version: String,
}

/// A source file pinned by the manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct SourceFile {
    /// Repository-relative path.
    pub path: String,
    /// SHA-256 of the file.
    pub sha256: String,
    /// File size in bytes.
    pub bytes: u64,
}

/// Capability probe recorded at export time.
#[derive(Clone, Debug, Deserialize)]
pub struct Environment {
    /// Whether a CUDA device was available.
    pub cuda_available: bool,
    /// Whether PyTorch imported.
    pub torch_importable: bool,
    /// Whether cuRobo imported.
    pub curobo_importable: bool,
    /// Gate that blocks the remaining suites.
    pub blocked_gate: String,
}

/// One suite of fixtures.
#[derive(Clone, Debug, Deserialize)]
pub struct SuiteSpec {
    /// Suite name.
    pub name: String,
    /// Suite kind (`analytical`, `python_oracle`).
    pub kind: String,
    /// Suite status (`ready`, `blocked`).
    pub status: String,
    /// Fixture names the suite contains; empty only when blocked.
    #[serde(default)]
    pub fixtures: Vec<String>,
    /// Behaviors the suite covers.
    #[serde(default)]
    pub covers: Vec<String>,
    /// Why a blocked suite cannot produce a fixture yet.
    #[serde(default)]
    pub reason: Option<String>,
    /// Capabilities a blocked suite requires.
    #[serde(default)]
    pub requires: Vec<String>,
    /// Python entry point a blocked suite would export from.
    #[serde(default)]
    pub python_api: Option<String>,
    /// Outputs a blocked suite would export.
    #[serde(default)]
    pub would_export: Vec<String>,
}

impl SuiteSpec {
    /// Whether the suite carries fixtures this harness can check.
    pub fn is_ready(&self) -> bool {
        self.status == SUITE_READY
    }
}

/// One fixture file and its declared tensors.
#[derive(Clone, Debug, Deserialize)]
pub struct FixtureSpec {
    /// Fixture name; unique across the manifest.
    pub name: String,
    /// Suite the fixture belongs to.
    pub suite: String,
    /// Path relative to the manifest directory.
    pub path: String,
    /// Whether the fixture describes a specific robot.
    #[serde(default)]
    pub robot_specific: bool,
    /// What the fixture records.
    #[serde(default)]
    pub description: String,
    /// How the fixture was generated.
    #[serde(default)]
    pub method: String,
    /// SHA-256 of the file.
    pub sha256: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Declared tensors.
    pub tensors: Vec<TensorSpec>,
    /// Comparison tolerance for this fixture.
    pub tolerance: Tolerance,
    /// Self-consistency checks the exporter recorded.
    #[serde(default)]
    pub checks: Vec<FixtureCheck>,
    /// Free-form metadata (robot, frames, ordering, seeds).
    #[serde(default)]
    pub meta: serde_json::Value,
}

/// One tensor declared by a fixture.
#[derive(Clone, Debug, Deserialize)]
pub struct TensorSpec {
    /// Tensor name; unique within the fixture.
    pub name: String,
    /// Manifest dtype spelling (`F32`, `I64`, `U8`).
    pub dtype: String,
    /// Row-major shape.
    pub shape: Vec<usize>,
    /// Byte count of the payload.
    pub bytes: u64,
}

/// A self-consistency check recorded by the exporter.
#[derive(Clone, Debug, Deserialize)]
pub struct FixtureCheck {
    /// Check name.
    pub name: String,
    /// Largest absolute error the check observed, when it measures one.
    #[serde(default)]
    pub max_abs_error: Option<f32>,
    /// Measured quantity for checks that report a value rather than an error.
    #[serde(default)]
    pub value: Option<f32>,
}

impl Manifest {
    /// Read and validate the manifest in `root`.
    pub fn load(root: &Path) -> Result<Self, ParityError> {
        let path = root.join(MANIFEST_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Err(ParityError::MissingManifest { path });
            }
            Err(source) => {
                return Err(ParityError::Io { path, source });
            }
        };
        let manifest: Self =
            serde_json::from_slice(&bytes).map_err(|error| ParityError::CorruptManifest {
                path: path.clone(),
                detail: error.to_string(),
            })?;
        manifest.validate(&path)?;
        Ok(manifest)
    }

    /// Reject a manifest whose fields disagree with each other.
    pub fn validate(&self, path: &Path) -> Result<(), ParityError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ParityError::SchemaMismatch {
                expected: SCHEMA_VERSION,
                found: self.schema_version,
            });
        }
        if self.kind != MANIFEST_KIND {
            return Err(corrupt(
                path,
                format!("kind must be `{MANIFEST_KIND}`, found `{}`", self.kind),
            ));
        }
        if self.robot.trim().is_empty() {
            return Err(corrupt(path, "robot must not be empty"));
        }
        for backend in Backend::ALL {
            let Some(multiplier) = self.backend_multipliers.get(backend.name()) else {
                return Err(corrupt(
                    path,
                    format!("backend_multipliers is missing `{}`", backend.name()),
                ));
            };
            if !multiplier.is_finite() || *multiplier <= 0.0 {
                return Err(corrupt(
                    path,
                    format!(
                        "backend_multipliers.{} must be finite and positive, found {multiplier}",
                        backend.name()
                    ),
                ));
            }
        }
        if self.fixtures.is_empty() {
            return Err(corrupt(path, "fixtures must not be empty"));
        }
        if self.suites.is_empty() {
            return Err(corrupt(path, "suites must not be empty"));
        }
        self.validate_suites(path)?;
        self.validate_fixtures(path)?;
        self.validate_block_table(path)?;
        let computed = self.compute_fixture_digest();
        if computed != self.fixture_digest {
            return Err(ParityError::DigestMismatch {
                expected: self.fixture_digest.clone(),
                found: computed,
            });
        }
        Ok(())
    }

    fn validate_suites(&self, path: &Path) -> Result<(), ParityError> {
        let mut names = BTreeSet::new();
        for suite in &self.suites {
            if suite.name.trim().is_empty() {
                return Err(corrupt(path, "suite name must not be empty"));
            }
            if !names.insert(suite.name.as_str()) {
                return Err(corrupt(path, format!("duplicate suite `{}`", suite.name)));
            }
            match suite.status.as_str() {
                SUITE_READY => {
                    if suite.fixtures.is_empty() {
                        return Err(corrupt(
                            path,
                            format!("ready suite `{}` has no fixtures", suite.name),
                        ));
                    }
                }
                SUITE_BLOCKED => {
                    if !suite.fixtures.is_empty() {
                        return Err(corrupt(
                            path,
                            format!(
                                "blocked suite `{}` declares fixtures: {:?}",
                                suite.name, suite.fixtures
                            ),
                        ));
                    }
                    if suite
                        .reason
                        .as_deref()
                        .is_none_or(|reason| reason.trim().is_empty())
                    {
                        return Err(corrupt(
                            path,
                            format!("blocked suite `{}` has no reason", suite.name),
                        ));
                    }
                }
                other => {
                    return Err(corrupt(
                        path,
                        format!("suite `{}` has unknown status `{other}`", suite.name),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_fixtures(&self, path: &Path) -> Result<(), ParityError> {
        let mut names = BTreeSet::new();
        let mut paths = BTreeSet::new();
        for fixture in &self.fixtures {
            if fixture.name.trim().is_empty() {
                return Err(corrupt(path, "fixture name must not be empty"));
            }
            if !names.insert(fixture.name.as_str()) {
                return Err(corrupt(
                    path,
                    format!("duplicate fixture `{}`", fixture.name),
                ));
            }
            if !paths.insert(fixture.path.as_str()) {
                return Err(corrupt(
                    path,
                    format!("duplicate fixture path `{}`", fixture.path),
                ));
            }
            if !is_relative_file_path(&fixture.path) {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` path `{}` must be relative and stay inside the manifest directory",
                        fixture.name, fixture.path
                    ),
                ));
            }
            if !is_sha256_hex(&fixture.sha256) {
                return Err(corrupt(
                    path,
                    format!("fixture `{}` has a malformed sha256", fixture.name),
                ));
            }
            fixture.tolerance.validate().map_err(|detail| {
                corrupt(
                    path,
                    format!("fixture `{}` tolerance: {detail}", fixture.name),
                )
            })?;
            if fixture.tensors.is_empty() {
                return Err(corrupt(
                    path,
                    format!("fixture `{}` declares no tensors", fixture.name),
                ));
            }
            let suite = self.suite(&fixture.suite).ok_or_else(|| {
                corrupt(
                    path,
                    format!(
                        "fixture `{}` names suite `{}`, which is not in the suite table",
                        fixture.name, fixture.suite
                    ),
                )
            })?;
            if !suite.is_ready() {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` belongs to non-ready suite `{}`",
                        fixture.name, suite.name
                    ),
                ));
            }
            if !suite.fixtures.iter().any(|name| name == &fixture.name) {
                return Err(corrupt(
                    path,
                    format!(
                        "suite `{}` does not list fixture `{}`",
                        suite.name, fixture.name
                    ),
                ));
            }
            self.validate_tensors(path, fixture)?;
        }
        for suite in self.suites.iter().filter(|suite| suite.is_ready()) {
            for fixture_name in &suite.fixtures {
                let Some(fixture) = self.fixture(fixture_name) else {
                    return Err(corrupt(
                        path,
                        format!(
                            "suite `{}` lists fixture `{fixture_name}`, which is not in the fixture table",
                            suite.name
                        ),
                    ));
                };
                if fixture.suite != suite.name {
                    return Err(corrupt(
                        path,
                        format!(
                            "fixture `{fixture_name}` is listed by suite `{}` but declares suite `{}`",
                            suite.name, fixture.suite
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_tensors(&self, path: &Path, fixture: &FixtureSpec) -> Result<(), ParityError> {
        let mut names = BTreeSet::new();
        for tensor in &fixture.tensors {
            if tensor.name.trim().is_empty() {
                return Err(corrupt(
                    path,
                    format!("fixture `{}` has an unnamed tensor", fixture.name),
                ));
            }
            if !names.insert(tensor.name.as_str()) {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` declares tensor `{}` twice",
                        fixture.name, tensor.name
                    ),
                ));
            }
            let Some(dtype) = crate::tensor::TensorDtype::from_manifest(&tensor.dtype) else {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` tensor `{}` has unsupported dtype `{}`",
                        fixture.name, tensor.name, tensor.dtype
                    ),
                ));
            };
            let Some(elements) = crate::tensor::element_count(&tensor.shape) else {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` tensor `{}` shape {:?} overflows",
                        fixture.name, tensor.name, tensor.shape
                    ),
                ));
            };
            let expected_bytes = elements as u64 * dtype.size_bytes() as u64;
            if tensor.bytes != expected_bytes {
                return Err(corrupt(
                    path,
                    format!(
                        "fixture `{}` tensor `{}` declares {} bytes for shape {:?} ({} expected)",
                        fixture.name, tensor.name, tensor.bytes, tensor.shape, expected_bytes
                    ),
                ));
            }
        }
        Ok(())
    }

    fn validate_block_table(&self, path: &Path) -> Result<(), ParityError> {
        let from_suites: BTreeSet<&str> = self
            .suites
            .iter()
            .filter(|suite| suite.status == SUITE_BLOCKED)
            .map(|suite| suite.name.as_str())
            .collect();
        let listed: BTreeSet<&str> = self.blocked_suites.iter().map(String::as_str).collect();
        if listed.len() != self.blocked_suites.len() {
            return Err(corrupt(path, "blocked_suites contains a duplicate"));
        }
        if listed != from_suites {
            return Err(corrupt(
                path,
                format!(
                    "blocked_suites {:?} does not match blocked suites in the suite table {:?}",
                    listed, from_suites
                ),
            ));
        }
        Ok(())
    }

    /// Recompute the digest over the fixture name/path/checksum triplets.
    pub fn compute_fixture_digest(&self) -> String {
        let mut entries: Vec<(&str, &str, &str)> = self
            .fixtures
            .iter()
            .map(|fixture| {
                (
                    fixture.name.as_str(),
                    fixture.path.as_str(),
                    fixture.sha256.as_str(),
                )
            })
            .collect();
        entries.sort_unstable();
        let canonical: Vec<[&str; 3]> = entries
            .iter()
            .map(|&(name, path, sha256)| [name, path, sha256])
            .collect();
        let json = serde_json::to_string(&canonical).expect("string arrays always serialize");
        sha256_hex(json.as_bytes())
    }

    /// Tolerance multiplier declared for `backend`.
    pub fn multiplier(&self, backend: Backend) -> Result<f32, ParityError> {
        self.backend_multipliers
            .get(backend.name())
            .copied()
            .ok_or_else(|| ParityError::MissingMultiplier {
                backend: backend.name().to_string(),
            })
    }

    /// Look up a fixture by name.
    pub fn fixture(&self, name: &str) -> Option<&FixtureSpec> {
        self.fixtures.iter().find(|fixture| fixture.name == name)
    }

    /// Look up a suite by name.
    pub fn suite(&self, name: &str) -> Option<&SuiteSpec> {
        self.suites.iter().find(|suite| suite.name == name)
    }

    /// Number of suites that can be checked today.
    pub fn ready_suite_count(&self) -> usize {
        self.suites.iter().filter(|suite| suite.is_ready()).count()
    }

    /// Comma-separated suite names for error messages.
    pub fn suite_names(&self) -> String {
        self.suites
            .iter()
            .map(|suite| suite.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn corrupt(path: &Path, detail: impl Into<String>) -> ParityError {
    ParityError::CorruptManifest {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn is_relative_file_path(value: &str) -> bool {
    let path = Path::new(value);
    !path.is_absolute()
        && !value.is_empty()
        && path.components().all(|component| {
            matches!(component, Component::Normal(_)) || component == Component::CurDir
        })
}
