// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Case matrix schema and validation.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::DifferentialError;

/// Where the expected side of a case comes from.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleKind {
    /// Committed analytical golden fixture, compared through `curobo-parity`.
    Golden,
    /// Live C++ runtime oracle executable; blocked when it is not available.
    NativeCpp,
    /// Behavior is owned by another Rust integration test, named in `rust_test`.
    Delegated,
}

/// How completely the Rust side covers the native behavior.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Coverage {
    /// Both sides produce the same named tensors and are compared numerically.
    Full,
    /// The Rust side covers the same behavior through a different test shape.
    Partial,
    /// No equivalent Rust implementation exists yet.
    #[default]
    None,
}

/// One differential case.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct CaseSpec {
    /// Stable identifier, also used to name the case in the oracle protocol.
    pub id: String,
    /// Functional area, for grouping the report.
    pub module: String,
    /// Native test that defines the C++ behavior, relative to the repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cxx_test: Option<String>,
    /// Rust test that covers the same behavior, relative to the repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rust_test: Option<String>,
    /// Golden fixture name, when `oracle` is `Golden`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixture: Option<String>,
    /// Where the expected values come from.
    pub oracle: OracleKind,
    /// Absolute tolerance used by the comparison.
    pub atol: f32,
    /// Relative tolerance used by the comparison.
    pub rtol: f32,
    /// Public native entry point that defines the behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cxx_api: Option<String>,
    /// Public Rust entry point that implements the behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rust_api: Option<String>,
    /// Shared input contract for both sides, in prose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<String>,
    /// Named outputs and their shapes, in prose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    /// How completely the Rust side covers the native behavior.
    #[serde(default)]
    pub coverage: Coverage,
    /// Known semantic difference that the harness normalizes or reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub known_difference: Option<String>,
    /// Case priority for closing coverage gaps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    /// Source locations supporting the mapping or difference claim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    /// Why this case is in the matrix / any known gap.
    #[serde(default)]
    pub note: String,
}

/// The checked-in matrix.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct Matrix {
    /// Matrix schema version.
    pub schema_version: u32,
    /// Short description of what the matrix covers.
    pub description: String,
    /// Cases, in stable display order.
    pub cases: Vec<CaseSpec>,
}

impl Matrix {
    /// Load and validate a matrix file.
    pub fn load(path: &Path) -> Result<Self, DifferentialError> {
        let text = fs::read_to_string(path).map_err(|error| DifferentialError::Io {
            path: path.to_path_buf(),
            source: error,
        })?;
        let matrix: Self =
            serde_json::from_str(&text).map_err(|error| DifferentialError::Parse {
                path: path.to_path_buf(),
                source: error,
            })?;
        matrix.validate(path)?;
        Ok(matrix)
    }

    /// Verify structural invariants and referenced test files.
    pub fn validate(&self, path: &Path) -> Result<(), DifferentialError> {
        if self.schema_version != 1 {
            return Err(DifferentialError::Schema {
                path: path.to_path_buf(),
                message: format!(
                    "unsupported schema_version {}; expected 1",
                    self.schema_version
                ),
            });
        }
        let root = path
            .parent()
            .and_then(|parent| parent.parent())
            .and_then(|parent| parent.parent())
            .and_then(|parent| parent.parent())
            .and_then(|parent| parent.parent())
            .unwrap_or_else(|| Path::new("."));
        let mut ids = BTreeSet::new();
        for case in &self.cases {
            if case.id.is_empty() {
                return Err(DifferentialError::Schema {
                    path: path.to_path_buf(),
                    message: "a case has an empty id".to_owned(),
                });
            }
            if !ids.insert(case.id.as_str()) {
                return Err(DifferentialError::Schema {
                    path: path.to_path_buf(),
                    message: format!("duplicate case id `{}`", case.id),
                });
            }
            if !case.atol.is_finite()
                || case.atol < 0.0
                || !case.rtol.is_finite()
                || case.rtol < 0.0
            {
                return Err(DifferentialError::Schema {
                    path: path.to_path_buf(),
                    message: format!("case `{}` has an invalid tolerance", case.id),
                });
            }
            match case.oracle {
                OracleKind::Golden if case.fixture.is_none() => {
                    return Err(DifferentialError::Schema {
                        path: path.to_path_buf(),
                        message: format!("golden case `{}` has no fixture", case.id),
                    });
                }
                OracleKind::Delegated if case.rust_test.is_none() => {
                    return Err(DifferentialError::Schema {
                        path: path.to_path_buf(),
                        message: format!("delegated case `{}` has no rust_test", case.id),
                    });
                }
                _ => {}
            }
            for (field, value) in [
                ("cxx_test", case.cxx_test.as_deref()),
                ("rust_test", case.rust_test.as_deref()),
            ] {
                let Some(relative) = value else { continue };
                let resolved = if Path::new(relative).is_absolute() {
                    PathBuf::from(relative)
                } else {
                    root.join(relative)
                };
                if !resolved.is_file() {
                    return Err(DifferentialError::MissingTest {
                        case: case.id.clone(),
                        field: field.to_owned(),
                        path: resolved,
                    });
                }
            }
        }
        Ok(())
    }
}
