// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Comparison results and the report schema.

use std::path::PathBuf;

use curobo_parity::{EffectiveTolerance, TensorOutcome, TensorReport, TensorSet, compare_tensor};
use serde::Serialize;
use thiserror::Error;

use crate::{CaseSpec, OracleKind};

/// Failure modes of the differential harness itself.
#[derive(Debug, Error)]
pub enum DifferentialError {
    /// A file could not be read.
    #[error("io {path}: {source}")]
    Io {
        /// File that could not be read.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// JSON could not be decoded.
    #[error("parse {path}: {source}")]
    Parse {
        /// File that could not be parsed.
        path: PathBuf,
        /// Underlying error.
        source: serde_json::Error,
    },
    /// Matrix invariants were violated.
    #[error("schema {path}: {message}")]
    Schema {
        /// Matrix file.
        path: PathBuf,
        /// What was wrong.
        message: String,
    },
    /// A referenced test file does not exist.
    #[error("case {case}: {field} `{path}` does not exist")]
    MissingTest {
        /// Case identifier.
        case: String,
        /// Field that held the path.
        field: String,
        /// Missing path.
        path: PathBuf,
    },
    /// The native oracle failed to start or returned an invalid payload.
    #[error("native oracle: {0}")]
    Oracle(String),
    /// A tensor payload could not be constructed.
    #[error("tensor `{name}`: {message}")]
    Tensor {
        /// Tensor name.
        name: String,
        /// Why the payload was invalid.
        message: String,
    },
}

/// Outcome of one differential case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseStatus {
    /// Both sides were measured and agree within tolerance.
    Pass,
    /// Both sides were measured and disagree.
    Fail,
    /// The native oracle is unavailable; no parity claim is made.
    Blocked,
    /// Another Rust integration test owns this behavior.
    Delegated,
    /// The harness could not run this case.
    Error,
}

/// Per-case result.
#[derive(Clone, Debug, Serialize)]
pub struct CaseReport {
    /// Case identifier from the matrix.
    pub id: String,
    /// Full case metadata from the matrix, including APIs, inputs and coverage.
    pub spec: CaseSpec,
    /// Functional area.
    pub module: String,
    /// Where the expected side comes from.
    pub oracle: OracleKind,
    /// Outcome.
    pub status: CaseStatus,
    /// Per-tensor comparison detail, when tensors were compared.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensors: Vec<TensorReport>,
    /// Largest absolute error over compared tensors.
    pub max_abs_error: Option<f32>,
    /// Human-readable explanation, including blocked evidence.
    pub detail: String,
}

impl CaseReport {
    /// Whether the case produced a measured pass.
    pub fn passed(&self) -> bool {
        self.status == CaseStatus::Pass
    }

    /// Whether the case failed or errored.
    pub fn failed(&self) -> bool {
        matches!(self.status, CaseStatus::Fail | CaseStatus::Error)
    }
}

/// Totals of a matrix run.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Totals {
    /// Number of cases in the matrix.
    pub cases: usize,
    /// Measured passes.
    pub passed: usize,
    /// Measured failures or harness errors.
    pub failed: usize,
    /// Cases with an unavailable native oracle.
    pub blocked: usize,
    /// Cases delegated to another Rust test.
    pub delegated: usize,
    /// Tensor-level comparisons performed.
    pub tensors_compared: usize,
}

/// Complete result of a matrix run.
#[derive(Clone, Debug, Serialize)]
pub struct MatrixReport {
    /// Matrix file used for the run.
    pub matrix: String,
    /// Case results in matrix order.
    pub cases: Vec<CaseReport>,
    /// Aggregate counts.
    pub totals: Totals,
}

impl MatrixReport {
    /// Build a report from case results.
    pub fn new(matrix: String, cases: Vec<CaseReport>) -> Self {
        let mut totals = Totals {
            cases: cases.len(),
            ..Totals::default()
        };
        for case in &cases {
            match case.status {
                CaseStatus::Pass => totals.passed += 1,
                CaseStatus::Fail | CaseStatus::Error => totals.failed += 1,
                CaseStatus::Blocked => totals.blocked += 1,
                CaseStatus::Delegated => totals.delegated += 1,
            }
            totals.tensors_compared += case.tensors.len();
        }
        Self {
            matrix,
            cases,
            totals,
        }
    }

    /// Whether the run can be represented as a passing test.
    pub fn ok(&self) -> bool {
        self.totals.failed == 0
    }

    /// Render a concise text summary for the test log.
    pub fn render_text(&self) -> String {
        let mut out = String::new();
        for case in &self.cases {
            out.push_str(&format!(
                "{:<7} {:<28} {:<12} {:<8} {}\n",
                format!("{:?}", case.status).to_lowercase(),
                case.id,
                format!("{:?}", case.oracle),
                format!("{:?}", case.spec.coverage),
                case.detail
            ));
            for tensor in &case.tensors {
                let error = tensor
                    .max_abs_error()
                    .map(|value| format!(" max_abs_error={value:e}"))
                    .unwrap_or_default();
                let outcome = format!("{:?}", tensor.outcome);
                out.push_str(&format!(
                    "          tensor {:<24} {}{}\n",
                    tensor.name, outcome, error
                ));
            }
        }
        out.push_str(&format!(
            "totals: cases={} passed={} failed={} blocked={} delegated={} tensors={}\n",
            self.totals.cases,
            self.totals.passed,
            self.totals.failed,
            self.totals.blocked,
            self.totals.delegated,
            self.totals.tensors_compared
        ));
        out
    }
}

/// Compare two named tensor sets element-by-element.
///
/// Missing and unexpected tensors are reported explicitly, so a case that only
/// supplies part of the expected output cannot pass.
pub fn compare_tensors(
    expected: &TensorSet,
    actual: &TensorSet,
    atol: f32,
    rtol: f32,
    multiplier: f32,
) -> Vec<TensorReport> {
    let tolerance = EffectiveTolerance {
        atol,
        rtol,
        multiplier,
    };
    let mut reports = Vec::new();
    for (name, expected_tensor) in expected.iter() {
        match actual.get(name) {
            Some(actual_tensor) => reports.push(compare_tensor(
                name,
                expected_tensor,
                actual_tensor,
                tolerance,
            )),
            None => reports.push(TensorReport {
                name: name.to_owned(),
                dtype: expected_tensor.dtype(),
                shape: expected_tensor.shape().to_vec(),
                elements: expected_tensor.len(),
                tolerance,
                mismatched_elements: expected_tensor.len(),
                outcome: TensorOutcome::Missing,
            }),
        }
    }
    for (name, extra) in actual.iter() {
        if expected.get(name).is_none() {
            reports.push(TensorReport {
                name: name.to_owned(),
                dtype: extra.dtype(),
                shape: extra.shape().to_vec(),
                elements: extra.len(),
                tolerance,
                mismatched_elements: extra.len(),
                outcome: TensorOutcome::Unexpected,
            });
        }
    }
    reports
}

/// Largest absolute error across tensor reports, if any were measured.
pub fn worst_error(reports: &[TensorReport]) -> Option<f32> {
    reports
        .iter()
        .filter_map(TensorReport::max_abs_error)
        .fold(None, |acc, value| {
            Some(acc.map_or(value, |best: f32| best.max(value)))
        })
}
