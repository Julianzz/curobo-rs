// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tolerance-aware tensor comparison and the per-run parity report.
//!
//! The comparison rule is the one recorded in the fixture manifest:
//!
//! ```text
//! abs(actual - expected) <= multiplier * (atol + rtol * abs(expected))
//! ```
//!
//! `multiplier` is the per-backend allowance declared by the manifest (CPU and
//! CUDA use the fixture tolerance unchanged, the portable backends get 2x).
//! Integer tensors compare exactly: an iteration count or a mask index is not a
//! floating-point quantity. Any NaN or infinity on either side is a mismatch.

use std::fmt;
use std::fmt::Write as _;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::manifest::{FixtureSpec, SuiteSpec};
use crate::tensor::{Tensor, TensorData, TensorDtype, TensorSet};

/// Backend whose tolerance multiplier applies to a comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// Native Rust CPU reference; fixture tolerance is used unchanged.
    Cpu,
    /// NVIDIA CUDA backend; fixture tolerance is used unchanged.
    Cuda,
    /// Portable `cubecl-wgpu` / `cubecl-metal` backends; 2x fixture tolerance.
    Portable,
}

impl Backend {
    /// Backends the manifest must declare a multiplier for.
    pub const ALL: [Self; 3] = [Self::Cpu, Self::Cuda, Self::Portable];

    /// Manifest and CLI spelling of the backend.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Portable => "portable",
        }
    }

    /// Parse a CLI backend name, case-insensitively.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(Self::Cpu),
            "cuda" => Some(Self::Cuda),
            "portable" | "wgpu" | "metal" => Some(Self::Portable),
            _ => None,
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Absolute and relative tolerance recorded for one fixture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    /// Additive allowance, in the tensor's units.
    pub atol: f32,
    /// Allowance proportional to `abs(expected)`.
    pub rtol: f32,
}

impl Tolerance {
    /// Reject negative or non-finite tolerances.
    pub fn validate(&self) -> Result<(), String> {
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(format!(
                "atol must be finite and non-negative, found {}",
                self.atol
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(format!(
                "rtol must be finite and non-negative, found {}",
                self.rtol
            ));
        }
        Ok(())
    }

    /// Apply a backend multiplier to this fixture tolerance.
    pub fn effective(self, multiplier: f32) -> EffectiveTolerance {
        EffectiveTolerance {
            atol: self.atol,
            rtol: self.rtol,
            multiplier,
        }
    }
}

/// Fixture tolerance after the backend multiplier is applied.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct EffectiveTolerance {
    /// Fixture `atol`, unchanged by the backend.
    pub atol: f32,
    /// Fixture `rtol`, unchanged by the backend.
    pub rtol: f32,
    /// Backend multiplier from the manifest.
    pub multiplier: f32,
}

impl EffectiveTolerance {
    /// Largest absolute error allowed at `expected`.
    pub fn allowed(&self, expected: f32) -> f32 {
        self.multiplier * (self.atol + self.rtol * expected.abs())
    }
}

/// Whether a run validated fixtures only or compared actual Rust outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckMode {
    /// No actual tensors supplied: checksums, manifest agreement, and stored
    /// tensors were verified, but nothing was compared against Rust output.
    FixtureIntegrity,
    /// Actual tensors were compared to the stored fixtures.
    Parity,
}

impl CheckMode {
    /// One-line description for the text report.
    pub const fn description(self) -> &'static str {
        match self {
            Self::FixtureIntegrity => {
                "fixture-integrity (no actual tensors supplied; checksums, dtypes, shapes, and stored tensors were verified; parity not claimed)"
            }
            Self::Parity => "parity (actual tensors compared to the stored fixtures)",
        }
    }
}

/// Result of comparing one tensor.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TensorOutcome {
    /// Every element is within tolerance.
    Pass {
        /// Largest absolute error over the tensor.
        max_abs_error: f32,
        /// Largest relative error over elements with a non-zero expected value.
        max_rel_error: Option<f32>,
    },
    /// The stored fixture tensor was validated but no actual tensor was supplied.
    Verified,
    /// An element exceeded its allowance.
    Value {
        /// Largest absolute error over the tensor.
        max_abs_error: f32,
        /// Largest relative error over elements with a non-zero expected value.
        max_rel_error: Option<f32>,
        /// Flat index of the violating element with the largest absolute error.
        index: usize,
        /// Actual value at that index.
        actual: f32,
        /// Expected value at that index.
        expected: f32,
        /// `abs(actual - expected)` at that index.
        abs_error: f32,
        /// Allowance at that index.
        allowed: f32,
    },
    /// An integer tensor element differs; integer tensors compare exactly.
    Integer {
        /// Flat index of the first differing element.
        index: usize,
        /// Actual value at that index.
        actual: i64,
        /// Expected value at that index.
        expected: i64,
    },
    /// A NaN or infinity appeared on either side.
    NonFinite {
        /// Flat index of the first non-finite element.
        index: usize,
        /// Actual value, rendered because JSON cannot carry NaN/Infinity.
        actual: String,
        /// Expected value, rendered for the same reason.
        expected: String,
    },
    /// The shapes of the actual and expected tensors differ.
    ShapeMismatch {
        /// Shape declared by the fixture.
        expected: Vec<usize>,
        /// Shape supplied by the backend.
        actual: Vec<usize>,
    },
    /// The dtypes of the actual and expected tensors differ.
    DtypeMismatch {
        /// Dtype declared by the fixture.
        expected: TensorDtype,
        /// Dtype supplied by the backend.
        actual: TensorDtype,
    },
    /// The fixture declares a tensor the actual set does not supply.
    Missing,
    /// The actual set supplies a tensor the fixture does not declare.
    Unexpected,
}

/// Per-tensor comparison report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TensorReport {
    /// Tensor name as recorded in the fixture manifest.
    pub name: String,
    /// Dtype declared by the fixture.
    pub dtype: TensorDtype,
    /// Shape declared by the fixture.
    pub shape: Vec<usize>,
    /// Element count implied by the declared shape.
    pub elements: usize,
    /// Fixture tolerance scaled by the backend multiplier.
    pub tolerance: EffectiveTolerance,
    /// Number of elements outside tolerance (or integer mismatches).
    pub mismatched_elements: usize,
    /// What the comparison found.
    pub outcome: TensorOutcome,
}

impl TensorReport {
    /// Whether the tensor passed, or was verified without an actual tensor.
    pub fn passed(&self) -> bool {
        matches!(
            self.outcome,
            TensorOutcome::Pass { .. } | TensorOutcome::Verified
        )
    }

    /// Largest absolute error, when the comparison measured one.
    pub fn max_abs_error(&self) -> Option<f32> {
        match &self.outcome {
            TensorOutcome::Pass { max_abs_error, .. }
            | TensorOutcome::Value { max_abs_error, .. } => Some(*max_abs_error),
            _ => None,
        }
    }

    /// Largest relative error, when the comparison measured one.
    pub fn max_rel_error(&self) -> Option<f32> {
        match &self.outcome {
            TensorOutcome::Pass { max_rel_error, .. }
            | TensorOutcome::Value { max_rel_error, .. } => *max_rel_error,
            _ => None,
        }
    }
}

/// Comparison report for one fixture file.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FixtureReport {
    /// Fixture name.
    pub fixture: String,
    /// Suite the fixture belongs to.
    pub suite: String,
    /// Fixture path relative to the manifest directory.
    pub path: String,
    /// Per-tensor reports in sorted name order.
    pub tensors: Vec<TensorReport>,
}

impl FixtureReport {
    /// Whether every tensor in the fixture passed.
    pub fn passed(&self) -> bool {
        self.tensors.iter().all(TensorReport::passed)
    }

    /// Number of failing tensors.
    pub fn failed(&self) -> usize {
        self.tensors
            .iter()
            .filter(|report| !report.passed())
            .count()
    }
}

/// Comparison report for one suite.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SuiteCheck {
    /// Suite name.
    pub name: String,
    /// Suite kind as recorded by the manifest (`analytical`, `python_oracle`).
    pub kind: String,
    /// Suite status as recorded by the manifest (`ready`, `blocked`).
    pub status: String,
    /// Fixture reports in fixture-name order.
    pub fixtures: Vec<FixtureReport>,
}

/// Oracle suite the manifest records as blocked.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BlockedSuite {
    /// Suite name.
    pub name: String,
    /// Why the suite cannot produce a fixture yet.
    pub reason: String,
    /// Capabilities the suite requires.
    pub requires: Vec<String>,
    /// Always `false` for this run: blocked suites are named, never evaluated.
    pub evaluated: bool,
}

/// Run totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Totals {
    /// Fixtures selected and checked.
    pub fixtures: usize,
    /// Tensors compared or verified.
    pub tensors: usize,
    /// Tensors that passed or were verified.
    pub passed: usize,
    /// Tensors that failed.
    pub failed: usize,
    /// Blocked oracle suites named by the manifest.
    pub blocked_suites: usize,
}

/// Report produced by one `check` run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CheckReport {
    /// Manifest file that defined the fixtures.
    pub manifest: PathBuf,
    /// Manifest schema version.
    pub schema_version: u32,
    /// Robot the fixtures were exported for.
    pub robot: String,
    /// Digest over the fixture name/path/checksum triplets.
    pub fixture_digest: String,
    /// Backend whose multiplier applied.
    pub backend: Backend,
    /// Multiplier taken from the manifest.
    pub multiplier: f32,
    /// Whether actual tensors were compared.
    pub mode: CheckMode,
    /// Selector the caller passed.
    pub selector: String,
    /// Ready suites that were checked.
    pub suites: Vec<SuiteCheck>,
    /// Oracle suites the manifest records as blocked; never evaluated.
    pub blocked_suites: Vec<BlockedSuite>,
    /// Run totals.
    pub totals: Totals,
    /// True only when actual tensors were compared.
    pub parity_claimed: bool,
    /// True only when every ready suite was compared and no oracle suite is
    /// blocked; with the current manifest this is always `false`.
    pub full_parity: bool,
}

impl CheckReport {
    /// Whether at least one tensor was checked and none failed.
    ///
    /// A selector that matched only blocked suites checks zero tensors and is
    /// never a pass.
    pub fn passed(&self) -> bool {
        self.totals.tensors > 0 && self.totals.failed == 0
    }

    /// Number of failing tensors; the summary prints this as `diffs`.
    pub fn diffs(&self) -> usize {
        self.totals.failed
    }

    /// Render the human-readable report used by the CLI and tests.
    pub fn render_text(&self) -> String {
        let comparison = "abs(actual - expected) <= multiplier * (atol + rtol * abs(expected)); NaN/Inf mismatch; integers compare exactly";
        let mut out = String::new();
        out.push_str("curobo-parity check\n");
        let _ = writeln!(
            out,
            "manifest: {} (schema {}, robot {})",
            self.manifest.display(),
            self.schema_version,
            self.robot
        );
        let _ = writeln!(out, "fixture_digest: {}", self.fixture_digest);
        let _ = writeln!(
            out,
            "backend: {} (multiplier {})",
            self.backend, self.multiplier
        );
        let _ = writeln!(out, "mode: {}", self.mode.description());
        let _ = writeln!(out, "comparison: {comparison}");
        for suite in &self.suites {
            let tensors: usize = suite
                .fixtures
                .iter()
                .map(|fixture| fixture.tensors.len())
                .sum();
            let _ = writeln!(
                out,
                "suite {} (kind {}, status {}): {} fixture(s), {} tensor(s)",
                suite.name,
                suite.kind,
                suite.status,
                suite.fixtures.len(),
                tensors
            );
            for fixture in &suite.fixtures {
                let _ = writeln!(
                    out,
                    "  fixture {} [{}]: {} failed tensor(s)",
                    fixture.fixture,
                    fixture.path,
                    fixture.failed()
                );
                for tensor in &fixture.tensors {
                    let _ = writeln!(out, "    {tensor}");
                }
            }
        }
        if self.totals.fixtures == 0 {
            let _ = writeln!(
                out,
                "no fixture was checked: the selector matched blocked suites only"
            );
        }
        let blocked_names: Vec<&str> = self
            .blocked_suites
            .iter()
            .map(|suite| suite.name.as_str())
            .collect();
        let _ = writeln!(
            out,
            "blocked suites ({} not evaluated, not passed): {}",
            blocked_names.len(),
            blocked_names.join(", ")
        );
        let _ = writeln!(
            out,
            "summary: fixtures={} tensors={} passed={} failed={} diffs={}",
            self.totals.fixtures,
            self.totals.tensors,
            self.totals.passed,
            self.totals.failed,
            self.diffs()
        );
        let _ = writeln!(
            out,
            "parity_claimed={} full_parity={}",
            self.parity_claimed, self.full_parity
        );
        out
    }
}

impl fmt::Display for CheckReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.render_text())
    }
}

impl fmt::Display for TensorReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.passed() { "ok  " } else { "FAIL" };
        write!(
            formatter,
            "{status} {} shape={:?} dtype={} elems={}",
            self.name, self.shape, self.dtype, self.elements
        )?;
        if let TensorOutcome::Verified = self.outcome {
            return write!(
                formatter,
                " tol(atol={}, rtol={}, x{}) verified against the manifest",
                self.tolerance.atol, self.tolerance.rtol, self.tolerance.multiplier
            );
        }
        write!(
            formatter,
            " max_abs={} max_rel={} mismatches={} tol(atol={}, rtol={}, x{})",
            format_optional(self.max_abs_error()),
            format_optional(self.max_rel_error()),
            self.mismatched_elements,
            self.tolerance.atol,
            self.tolerance.rtol,
            self.tolerance.multiplier
        )?;
        match &self.outcome {
            TensorOutcome::Pass { .. } | TensorOutcome::Verified => Ok(()),
            TensorOutcome::Value {
                index,
                actual,
                expected,
                abs_error,
                allowed,
                ..
            } => write!(
                formatter,
                " at index {index}: actual={actual} expected={expected} abs_error={abs_error} allowed={allowed}"
            ),
            TensorOutcome::Integer {
                index,
                actual,
                expected,
            } => write!(
                formatter,
                " at index {index}: actual={actual} expected={expected} (integer tensors compare exactly)"
            ),
            TensorOutcome::NonFinite {
                index,
                actual,
                expected,
            } => write!(
                formatter,
                " at index {index}: actual={actual} expected={expected} (NaN/Inf mismatch)"
            ),
            TensorOutcome::ShapeMismatch { expected, actual } => {
                write!(
                    formatter,
                    " shape mismatch: expected {expected:?}, actual {actual:?}"
                )
            }
            TensorOutcome::DtypeMismatch { expected, actual } => {
                write!(
                    formatter,
                    " dtype mismatch: expected {expected}, actual {actual}"
                )
            }
            TensorOutcome::Missing => formatter.write_str(" missing from the actual tensor set"),
            TensorOutcome::Unexpected => formatter.write_str(" not declared by the fixture"),
        }
    }
}

fn format_optional(value: Option<f32>) -> String {
    match value {
        Some(value) => format!("{value}"),
        None => "n/a".to_string(),
    }
}

fn format_non_finite(value: f32) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_infinite() && value.is_sign_positive() {
        "inf".to_string()
    } else if value.is_infinite() {
        "-inf".to_string()
    } else {
        format!("{value}")
    }
}

fn base_report_parts(
    name: &str,
    dtype: TensorDtype,
    shape: &[usize],
    elements: usize,
    tolerance: EffectiveTolerance,
    outcome: TensorOutcome,
) -> TensorReport {
    TensorReport {
        name: name.to_string(),
        dtype,
        shape: shape.to_vec(),
        elements,
        tolerance,
        mismatched_elements: 0,
        outcome,
    }
}

fn base_report(
    name: &str,
    expected: &Tensor,
    tolerance: EffectiveTolerance,
    outcome: TensorOutcome,
) -> TensorReport {
    base_report_parts(
        name,
        expected.dtype(),
        expected.shape(),
        expected.len(),
        tolerance,
        outcome,
    )
}

/// Compare an actual tensor to its fixture tensor.
///
/// A dtype or shape mismatch is reported without comparing elements; a missing
/// or extra tensor is reported by the caller as [`TensorOutcome::Missing`] or
/// [`TensorOutcome::Unexpected`].
pub fn compare_tensor(
    name: &str,
    expected: &Tensor,
    actual: &Tensor,
    tolerance: EffectiveTolerance,
) -> TensorReport {
    if expected.dtype() != actual.dtype() {
        return base_report(
            name,
            expected,
            tolerance,
            TensorOutcome::DtypeMismatch {
                expected: expected.dtype(),
                actual: actual.dtype(),
            },
        );
    }
    if expected.shape() != actual.shape() {
        return base_report(
            name,
            expected,
            tolerance,
            TensorOutcome::ShapeMismatch {
                expected: expected.shape().to_vec(),
                actual: actual.shape().to_vec(),
            },
        );
    }
    match (expected.data(), actual.data()) {
        (TensorData::F32(expected_values), TensorData::F32(actual_values)) => {
            compare_f32(name, expected, expected_values, actual_values, tolerance)
        }
        (TensorData::I64(expected_values), TensorData::I64(actual_values)) => {
            compare_i64(name, expected, expected_values, actual_values, tolerance)
        }
        (TensorData::U8(expected_values), TensorData::U8(actual_values)) => {
            let expected_values: Vec<i64> = expected_values
                .iter()
                .map(|&value| i64::from(value))
                .collect();
            let actual_values: Vec<i64> = actual_values
                .iter()
                .map(|&value| i64::from(value))
                .collect();
            compare_i64(name, expected, &expected_values, &actual_values, tolerance)
        }
        (expected_data, actual_data) => base_report(
            name,
            expected,
            tolerance,
            TensorOutcome::DtypeMismatch {
                expected: expected_data.dtype(),
                actual: actual_data.dtype(),
            },
        ),
    }
}

fn compare_f32(
    name: &str,
    expected: &Tensor,
    expected_values: &[f32],
    actual_values: &[f32],
    tolerance: EffectiveTolerance,
) -> TensorReport {
    let mut max_abs_error = 0.0f32;
    let mut max_rel_error: Option<f32> = None;
    let mut mismatched = 0usize;
    let mut first_non_finite: Option<(usize, f32, f32)> = None;
    let mut worst_violation: Option<(usize, f32, f32, f32, f32)> = None;
    for (index, (&actual, &expected_value)) in
        actual_values.iter().zip(expected_values.iter()).enumerate()
    {
        if !actual.is_finite() || !expected_value.is_finite() {
            mismatched += 1;
            if first_non_finite.is_none() {
                first_non_finite = Some((index, actual, expected_value));
            }
            continue;
        }
        let abs_error = (actual - expected_value).abs();
        if abs_error > max_abs_error {
            max_abs_error = abs_error;
        }
        if expected_value != 0.0 {
            let rel_error = abs_error / expected_value.abs();
            if max_rel_error.is_none_or(|best| rel_error > best) {
                max_rel_error = Some(rel_error);
            }
        }
        let allowed = tolerance.allowed(expected_value);
        if abs_error > allowed {
            mismatched += 1;
            if worst_violation.is_none_or(|worst| abs_error > worst.3) {
                worst_violation = Some((index, actual, expected_value, abs_error, allowed));
            }
        }
    }
    let outcome = if let Some((index, actual, expected_value)) = first_non_finite {
        TensorOutcome::NonFinite {
            index,
            actual: format_non_finite(actual),
            expected: format_non_finite(expected_value),
        }
    } else if let Some((index, actual, expected_value, abs_error, allowed)) = worst_violation {
        TensorOutcome::Value {
            max_abs_error,
            max_rel_error,
            index,
            actual,
            expected: expected_value,
            abs_error,
            allowed,
        }
    } else {
        TensorOutcome::Pass {
            max_abs_error,
            max_rel_error,
        }
    };
    TensorReport {
        name: name.to_string(),
        dtype: TensorDtype::F32,
        shape: expected.shape().to_vec(),
        elements: expected.len(),
        tolerance,
        mismatched_elements: mismatched,
        outcome,
    }
}

fn compare_i64(
    name: &str,
    expected: &Tensor,
    expected_values: &[i64],
    actual_values: &[i64],
    tolerance: EffectiveTolerance,
) -> TensorReport {
    let mut mismatched = 0usize;
    let mut first_mismatch: Option<(usize, i64, i64)> = None;
    for (index, (&actual, &expected_value)) in
        actual_values.iter().zip(expected_values.iter()).enumerate()
    {
        if actual != expected_value {
            mismatched += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some((index, actual, expected_value));
            }
        }
    }
    let outcome = match first_mismatch {
        Some((index, actual, expected_value)) => TensorOutcome::Integer {
            index,
            actual,
            expected: expected_value,
        },
        None => TensorOutcome::Pass {
            max_abs_error: 0.0,
            max_rel_error: None,
        },
    };
    TensorReport {
        name: name.to_string(),
        dtype: expected.dtype(),
        shape: expected.shape().to_vec(),
        elements: expected.len(),
        tolerance,
        mismatched_elements: mismatched,
        outcome,
    }
}

/// Report a fixture tensor that was validated but not compared to an actual one.
pub(crate) fn verified_tensor(
    name: &str,
    expected: &Tensor,
    tolerance: EffectiveTolerance,
) -> TensorReport {
    base_report(name, expected, tolerance, TensorOutcome::Verified)
}

/// Report a fixture tensor the actual set does not supply.
pub(crate) fn missing_tensor(
    name: &str,
    expected: &Tensor,
    tolerance: EffectiveTolerance,
) -> TensorReport {
    base_report(name, expected, tolerance, TensorOutcome::Missing)
}

/// Report a tensor the actual set supplies but the fixture does not declare.
pub(crate) fn unexpected_tensor(
    name: &str,
    actual: &Tensor,
    tolerance: EffectiveTolerance,
) -> TensorReport {
    TensorReport {
        name: name.to_string(),
        dtype: actual.dtype(),
        shape: actual.shape().to_vec(),
        elements: actual.len(),
        tolerance,
        mismatched_elements: 1,
        outcome: TensorOutcome::Unexpected,
    }
}

/// Compare a whole fixture against an optional actual tensor set.
///
/// `actual == None` reports every declared tensor as
/// [`TensorOutcome::Missing`]; an integrity run uses
/// [`verified_tensor`] instead.
pub(crate) fn compare_fixture(
    spec: &FixtureSpec,
    expected: &TensorSet,
    actual: Option<&TensorSet>,
    multiplier: f32,
) -> FixtureReport {
    let tolerance = spec.tolerance.effective(multiplier);
    let mut tensors = Vec::new();
    for (name, tensor) in expected.iter() {
        let report = match actual {
            None => missing_tensor(name, tensor, tolerance),
            Some(actual) => match actual.get(name) {
                Some(actual) => compare_tensor(name, tensor, actual, tolerance),
                None => missing_tensor(name, tensor, tolerance),
            },
        };
        tensors.push(report);
    }
    if let Some(actual) = actual {
        for (name, tensor) in actual.iter() {
            if expected.get(name).is_none() {
                tensors.push(unexpected_tensor(name, tensor, tolerance));
            }
        }
    }
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    FixtureReport {
        fixture: spec.name.clone(),
        suite: spec.suite.clone(),
        path: spec.path.clone(),
        tensors,
    }
}

pub(crate) struct ReportContext<'a> {
    pub manifest_path: PathBuf,
    pub schema_version: u32,
    pub robot: &'a str,
    pub fixture_digest: &'a str,
    pub backend: Backend,
    pub multiplier: f32,
    pub selector: &'a str,
}

pub(crate) fn blocked_report(context: &ReportContext<'_>, blocked: &[&SuiteSpec]) -> CheckReport {
    CheckReport {
        manifest: context.manifest_path.clone(),
        schema_version: context.schema_version,
        robot: context.robot.to_string(),
        fixture_digest: context.fixture_digest.to_string(),
        backend: context.backend,
        multiplier: context.multiplier,
        mode: CheckMode::FixtureIntegrity,
        selector: context.selector.to_string(),
        suites: Vec::new(),
        blocked_suites: blocked
            .iter()
            .map(|suite| BlockedSuite {
                name: suite.name.clone(),
                reason: suite.reason.clone().unwrap_or_default(),
                requires: suite.requires.clone(),
                evaluated: false,
            })
            .collect(),
        totals: Totals {
            blocked_suites: blocked.len(),
            ..Totals::default()
        },
        parity_claimed: false,
        full_parity: false,
    }
}

pub(crate) fn check_report(
    context: &ReportContext<'_>,
    mode: CheckMode,
    suites: Vec<SuiteCheck>,
    blocked_suites: Vec<BlockedSuite>,
    all_ready_suites_selected: bool,
) -> CheckReport {
    let mut totals = Totals::default();
    for suite in &suites {
        for fixture in &suite.fixtures {
            totals.fixtures += 1;
            for tensor in &fixture.tensors {
                totals.tensors += 1;
                if tensor.passed() {
                    totals.passed += 1;
                } else {
                    totals.failed += 1;
                }
            }
        }
    }
    totals.blocked_suites = blocked_suites.len();
    let parity_claimed = mode == CheckMode::Parity;
    let full_parity = parity_claimed
        && totals.failed == 0
        && blocked_suites.is_empty()
        && all_ready_suites_selected;
    CheckReport {
        manifest: context.manifest_path.clone(),
        schema_version: context.schema_version,
        robot: context.robot.to_string(),
        fixture_digest: context.fixture_digest.to_string(),
        backend: context.backend,
        multiplier: context.multiplier,
        mode,
        selector: context.selector.to_string(),
        suites,
        blocked_suites,
        totals,
        parity_claimed,
        full_parity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn tolerance(multiplier: f32) -> EffectiveTolerance {
        Tolerance {
            atol: 1e-5,
            rtol: 1e-5,
        }
        .effective(multiplier)
    }

    fn scalar(value: f32) -> Tensor {
        Tensor::f32(vec![1], vec![value]).unwrap()
    }

    #[test]
    fn effective_tolerance_applies_the_multiplier() {
        let tolerance = tolerance(2.0);
        assert_eq!(tolerance.allowed(1.0), 2.0 * (1e-5 + 1e-5 * 1.0));
        assert_eq!(tolerance.allowed(-1.0), 2.0 * (1e-5 + 1e-5 * 1.0));
        assert_eq!(tolerance.allowed(0.0), 2.0 * 1e-5);
    }

    #[test]
    fn errors_well_inside_and_outside_the_allowance_are_classified() {
        let tolerance = tolerance(1.0);
        let expected = 2.0f32;
        let allowed = tolerance.allowed(expected);
        let inside = compare_tensor(
            "t",
            &scalar(expected),
            &scalar(expected + allowed * 0.5),
            tolerance,
        );
        assert!(inside.passed(), "{inside:?}");
        let outside = compare_tensor(
            "t",
            &scalar(expected),
            &scalar(expected + allowed * 2.0),
            tolerance,
        );
        assert!(!outside.passed());
        match outside.outcome {
            TensorOutcome::Value {
                allowed: reported, ..
            } => assert_eq!(reported, allowed),
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    #[test]
    fn integer_mismatch_reports_the_first_differing_index() {
        let expected = Tensor::i64(vec![3], vec![1, 2, 3]).unwrap();
        let actual = Tensor::i64(vec![3], vec![1, 5, 3]).unwrap();
        let report = compare_tensor("iterations", &expected, &actual, tolerance(1.0));
        assert!(!report.passed());
        assert_eq!(report.mismatched_elements, 1);
        match report.outcome {
            TensorOutcome::Integer {
                index,
                actual,
                expected,
            } => {
                assert_eq!(index, 1);
                assert_eq!(actual, 5);
                assert_eq!(expected, 2);
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    #[test]
    fn nan_and_infinity_are_mismatches_even_when_both_sides_agree() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let report = compare_tensor("t", &scalar(value), &scalar(value), tolerance(1.0));
            assert!(!report.passed(), "{value}");
            assert!(
                matches!(report.outcome, TensorOutcome::NonFinite { .. }),
                "{value}"
            );
        }
    }

    #[test]
    fn shape_mismatch_is_reported_without_element_comparison() {
        let expected = Tensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let actual = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let report = compare_tensor("t", &expected, &actual, tolerance(1.0));
        assert!(!report.passed());
        assert_eq!(report.max_abs_error(), None);
        assert!(matches!(
            report.outcome,
            TensorOutcome::ShapeMismatch { .. }
        ));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn comparison_matches_the_declared_rule(
            expected in -1000.0f32..1000.0f32,
            delta in -1.0f32..1.0f32,
        ) {
            let actual = expected + delta;
            prop_assume!(actual.is_finite() && expected.is_finite());
            let tolerance = tolerance(1.0);
            let report = compare_tensor("t", &scalar(expected), &scalar(actual), tolerance);
            let should_pass = (actual - expected).abs() <= tolerance.allowed(expected);
            prop_assert_eq!(report.passed(), should_pass);
        }
    }
}
