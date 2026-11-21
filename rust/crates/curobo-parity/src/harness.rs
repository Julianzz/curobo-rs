// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opening a golden fixture set, resolving selectors, and running checks.
//!
//! [`GoldenSet::open`] verifies every fixture file against the manifest:
//! schema version, fixture digest, file size, SHA-256, safetensors header,
//! declared dtype/shape/byte count, no undeclared tensor, and no non-finite
//! stored value. It never writes to the fixture directory.
//!
//! A check either verifies the stored fixtures alone
//! ([`CheckMode::FixtureIntegrity`]) or compares caller-supplied Rust output to
//! them ([`CheckMode::Parity`]). Blocked oracle suites are named in every
//! report and can never be selected into a passing check.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::compare::{
    Backend, BlockedSuite, CheckMode, CheckReport, FixtureReport, ReportContext, SuiteCheck,
    blocked_report, check_report, compare_fixture, verified_tensor,
};
use crate::error::ParityError;
use crate::hash::sha256_hex;
use crate::manifest::{FixtureSpec, MANIFEST_FILE, Manifest, SuiteSpec};
use crate::tensor::{TensorDtype, TensorSet};

/// Actual tensors keyed by fixture name, as a backend produced them.
pub type FixtureActuals = BTreeMap<String, TensorSet>;

/// A fixture file that passed manifest validation and was decoded.
#[derive(Clone, Debug)]
pub struct LoadedFixture {
    /// Manifest entry that describes the file.
    pub spec: FixtureSpec,
    /// Absolute or root-joined path the fixture was read from.
    pub path: PathBuf,
    /// Decoded tensors in sorted name order.
    pub tensors: TensorSet,
}

/// A validated golden fixture set.
#[derive(Clone, Debug)]
pub struct GoldenSet {
    root: PathBuf,
    manifest_path: PathBuf,
    manifest: Manifest,
    fixtures: BTreeMap<String, LoadedFixture>,
}

/// Selector resolution result.
#[derive(Clone, Debug)]
pub struct Selection<'a> {
    /// Selector exactly as the caller passed it.
    pub selector: String,
    /// Ready suites selected, in manifest order.
    pub ready: Vec<&'a SuiteSpec>,
    /// Blocked suites selected, in manifest order.
    pub blocked: Vec<&'a SuiteSpec>,
    /// Fixtures of the selected ready suites, in manifest order.
    pub fixtures: Vec<&'a FixtureSpec>,
}

impl Selection<'_> {
    /// Whether the selector matched only blocked suites, which can never pass.
    pub fn is_blocked_only(&self) -> bool {
        self.ready.is_empty() && !self.blocked.is_empty()
    }
}

impl GoldenSet {
    /// Open and validate the fixture set under `root`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, ParityError> {
        let root = root.as_ref().to_path_buf();
        let manifest = Manifest::load(&root)?;
        let manifest_path = root.join(MANIFEST_FILE);
        let mut fixtures = BTreeMap::new();
        for spec in &manifest.fixtures {
            fixtures.insert(spec.name.clone(), load_fixture(&root, spec)?);
        }
        Ok(Self {
            root,
            manifest_path,
            manifest,
            fixtures,
        })
    }

    /// Directory the manifest was read from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Manifest file path.
    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Validated manifest.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Decoded fixture by name.
    pub fn fixture(&self, name: &str) -> Option<&LoadedFixture> {
        self.fixtures.get(name)
    }

    /// Decoded fixtures in sorted name order.
    pub fn fixtures(&self) -> impl ExactSizeIterator<Item = (&str, &LoadedFixture)> + '_ {
        self.fixtures
            .iter()
            .map(|(name, fixture)| (name.as_str(), fixture))
    }

    /// Resolve a suite name, fixture name, robot, or `all` into a selection.
    ///
    /// Exact matches on a ready suite, blocked suite, or fixture name win. When
    /// nothing matches exactly, the selector is matched case-insensitively
    /// against suite names, fixture names, the first path component, and the
    /// fixture's `meta.robot`. `all`, `analytical`, and `python_oracle` select
    /// whole groups.
    pub fn resolve(&self, selector: &str) -> Result<Selection<'_>, ParityError> {
        let trimmed = selector.trim();
        if trimmed.is_empty() {
            return Err(ParityError::Usage {
                detail: "suite selector must not be empty".to_string(),
            });
        }
        let needle = trimmed.to_ascii_lowercase();
        let mut ready: BTreeSet<&str> = BTreeSet::new();
        let mut blocked: BTreeSet<&str> = BTreeSet::new();
        if needle == "all" || needle == "*" {
            for suite in &self.manifest.suites {
                insert_suite(&mut ready, &mut blocked, suite);
            }
        } else if needle == "analytical" {
            for suite in self
                .manifest
                .suites
                .iter()
                .filter(|suite| suite.is_ready() && suite.kind == "analytical")
            {
                insert_suite(&mut ready, &mut blocked, suite);
            }
        } else if needle == "python_oracle" || needle == "blocked" {
            for suite in self
                .manifest
                .suites
                .iter()
                .filter(|suite| !suite.is_ready())
            {
                insert_suite(&mut ready, &mut blocked, suite);
            }
        } else {
            for suite in &self.manifest.suites {
                if suite.name.to_ascii_lowercase() == needle {
                    insert_suite(&mut ready, &mut blocked, suite);
                }
            }
            for fixture in &self.manifest.fixtures {
                if fixture.name.to_ascii_lowercase() == needle {
                    self.select_fixture_suite(&mut ready, &mut blocked, fixture);
                }
            }
            if ready.is_empty() && blocked.is_empty() {
                for suite in &self.manifest.suites {
                    if suite.name.to_ascii_lowercase().contains(&needle) {
                        insert_suite(&mut ready, &mut blocked, suite);
                    }
                }
                for fixture in &self.manifest.fixtures {
                    let robot = fixture
                        .meta
                        .get("robot")
                        .and_then(|value| value.as_str())
                        .map(str::to_ascii_lowercase);
                    let path_head = fixture
                        .path
                        .split('/')
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    if fixture.name.to_ascii_lowercase().contains(&needle)
                        || robot.as_deref() == Some(needle.as_str())
                        || path_head == needle
                    {
                        self.select_fixture_suite(&mut ready, &mut blocked, fixture);
                    }
                }
            }
        }
        if ready.is_empty() && blocked.is_empty() {
            return Err(ParityError::UnknownSuite {
                selector: trimmed.to_string(),
                available: self.manifest.suite_names(),
            });
        }
        let ready_suites: Vec<&SuiteSpec> = self
            .manifest
            .suites
            .iter()
            .filter(|suite| ready.contains(suite.name.as_str()))
            .collect();
        let blocked_suites: Vec<&SuiteSpec> = self
            .manifest
            .suites
            .iter()
            .filter(|suite| blocked.contains(suite.name.as_str()))
            .collect();
        let fixtures: Vec<&FixtureSpec> = self
            .manifest
            .fixtures
            .iter()
            .filter(|fixture| ready.contains(fixture.suite.as_str()))
            .collect();
        Ok(Selection {
            selector: trimmed.to_string(),
            ready: ready_suites,
            blocked: blocked_suites,
            fixtures,
        })
    }

    fn select_fixture_suite<'a>(
        &'a self,
        ready: &mut BTreeSet<&'a str>,
        blocked: &mut BTreeSet<&'a str>,
        fixture: &'a FixtureSpec,
    ) {
        if let Some(suite) = self.manifest.suite(&fixture.suite) {
            insert_suite(ready, blocked, suite);
        }
    }

    /// Verify the stored fixtures selected by `selector`; no actual tensors are
    /// compared.
    pub fn check(&self, selector: &str, backend: Backend) -> Result<CheckReport, ParityError> {
        self.check_with(selector, backend, None)
    }

    /// Compare caller-supplied actual tensors to the fixtures selected by
    /// `selector`.
    pub fn check_against(
        &self,
        selector: &str,
        backend: Backend,
        actuals: &FixtureActuals,
    ) -> Result<CheckReport, ParityError> {
        self.check_with(selector, backend, Some(actuals))
    }

    fn check_with(
        &self,
        selector: &str,
        backend: Backend,
        actuals: Option<&FixtureActuals>,
    ) -> Result<CheckReport, ParityError> {
        let selection = self.resolve(selector)?;
        let multiplier = self.manifest.multiplier(backend)?;
        let context = ReportContext {
            manifest_path: self.manifest_path.clone(),
            schema_version: self.manifest.schema_version,
            robot: &self.manifest.robot,
            fixture_digest: &self.manifest.fixture_digest,
            backend,
            multiplier,
            selector: &selection.selector,
        };
        if selection.is_blocked_only() {
            return Ok(blocked_report(&context, &selection.blocked));
        }
        let mode = if actuals.is_some() {
            CheckMode::Parity
        } else {
            CheckMode::FixtureIntegrity
        };
        let mut suites = Vec::new();
        for suite in &selection.ready {
            let mut fixtures = Vec::new();
            for fixture_name in &suite.fixtures {
                let loaded = self.fixtures.get(fixture_name).ok_or_else(|| {
                    ParityError::CorruptManifest {
                        path: self.manifest_path.clone(),
                        detail: format!(
                            "suite `{}` lists fixture `{fixture_name}`, which was not loaded",
                            suite.name
                        ),
                    }
                })?;
                let report = if let Some(actuals) = actuals {
                    compare_fixture(
                        &loaded.spec,
                        &loaded.tensors,
                        actuals.get(fixture_name),
                        multiplier,
                    )
                } else {
                    verify_fixture(&loaded.spec, &loaded.tensors, multiplier)
                };
                fixtures.push(report);
            }
            suites.push(SuiteCheck {
                name: suite.name.clone(),
                kind: suite.kind.clone(),
                status: suite.status.clone(),
                fixtures,
            });
        }
        Ok(check_report(
            &context,
            mode,
            suites,
            self.blocked_suites(),
            selection.ready.len() == self.manifest.ready_suite_count(),
        ))
    }

    /// Blocked suites as named, never-evaluated report entries.
    pub fn blocked_suites(&self) -> Vec<BlockedSuite> {
        self.manifest
            .suites
            .iter()
            .filter(|suite| !suite.is_ready())
            .map(|suite| BlockedSuite {
                name: suite.name.clone(),
                reason: suite.reason.clone().unwrap_or_default(),
                requires: suite.requires.clone(),
                evaluated: false,
            })
            .collect()
    }
}

fn insert_suite<'a>(
    ready: &mut BTreeSet<&'a str>,
    blocked: &mut BTreeSet<&'a str>,
    suite: &'a SuiteSpec,
) {
    if suite.is_ready() {
        ready.insert(suite.name.as_str());
    } else {
        blocked.insert(suite.name.as_str());
    }
}

fn verify_fixture(spec: &FixtureSpec, tensors: &TensorSet, multiplier: f32) -> FixtureReport {
    let tolerance = spec.tolerance.effective(multiplier);
    FixtureReport {
        fixture: spec.name.clone(),
        suite: spec.suite.clone(),
        path: spec.path.clone(),
        tensors: tensors
            .iter()
            .map(|(name, tensor)| verified_tensor(name, tensor, tolerance))
            .collect(),
    }
}

fn load_fixture(root: &Path, spec: &FixtureSpec) -> Result<LoadedFixture, ParityError> {
    let path = root.join(&spec.path);
    let bytes = std::fs::read(&path).map_err(|source| ParityError::Io {
        path: path.clone(),
        source,
    })?;
    let found_bytes = bytes.len() as u64;
    if found_bytes != spec.bytes {
        return Err(ParityError::SizeMismatch {
            fixture: spec.name.clone(),
            path,
            expected: spec.bytes,
            found: found_bytes,
        });
    }
    let found_sha256 = sha256_hex(&bytes);
    if found_sha256 != spec.sha256 {
        return Err(ParityError::ChecksumMismatch {
            fixture: spec.name.clone(),
            path,
            expected: spec.sha256.clone(),
            found: found_sha256,
        });
    }
    let tensors = TensorSet::from_safetensors_bytes(&path, &bytes)?;
    for declared in &spec.tensors {
        let Some(tensor) = tensors.get(&declared.name) else {
            return Err(ParityError::DeclaredTensorMissing {
                fixture: spec.name.clone(),
                tensor: declared.name.clone(),
                path,
            });
        };
        let declared_dtype = TensorDtype::from_manifest(&declared.dtype).ok_or_else(|| {
            ParityError::UnsupportedDtype {
                path: path.clone(),
                tensor: declared.name.clone(),
                dtype: declared.dtype.clone(),
            }
        })?;
        if tensor.dtype() != declared_dtype {
            return Err(ParityError::TensorDtypeMismatch {
                fixture: spec.name.clone(),
                tensor: declared.name.clone(),
                expected: declared.dtype.clone(),
                found: tensor.dtype().name().to_string(),
            });
        }
        if tensor.shape() != declared.shape.as_slice() {
            return Err(ParityError::TensorShapeMismatch {
                fixture: spec.name.clone(),
                tensor: declared.name.clone(),
                expected: declared.shape.clone(),
                found: tensor.shape().to_vec(),
            });
        }
        let found = tensor.len() as u64 * declared_dtype.size_bytes() as u64;
        if found != declared.bytes {
            return Err(ParityError::TensorBytesMismatch {
                fixture: spec.name.clone(),
                tensor: declared.name.clone(),
                expected: declared.bytes,
                found,
            });
        }
        if let Some(index) = tensor.first_non_finite() {
            return Err(ParityError::NonFiniteFixture {
                fixture: spec.name.clone(),
                tensor: declared.name.clone(),
                index,
            });
        }
    }
    for name in tensors.names() {
        if !spec.tensors.iter().any(|declared| declared.name == name) {
            return Err(ParityError::UndeclaredTensor {
                fixture: spec.name.clone(),
                tensor: name.to_string(),
                path,
            });
        }
    }
    Ok(LoadedFixture {
        spec: spec.clone(),
        path,
        tensors,
    })
}
