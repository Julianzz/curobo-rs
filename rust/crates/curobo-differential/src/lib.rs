// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential test matrix for the cuRobo Rust port.
//!
//! This crate does not replace the per-crate golden tests. It records one
//! explicit matrix that maps the native C++ runtime tests to the Rust tests
//! covering the same behavior, and it runs the cases that can be expressed as
//! named tensors on both sides:
//!
//! * `Golden` cases recompute the quantity in Rust and compare it with the
//!   committed analytical fixture through `curobo-parity`.
//! * `NativeCpp` cases compare Rust output with a live C++ runtime oracle. The
//!   oracle is a separate executable; when it is not built, the case is
//!   reported as `blocked` with an explicit reason, never as a pass.
//! * `Delegated` cases name the Rust integration test that owns the behavior.
//!   They are checked for presence and are reported as delegated, so the matrix
//!   cannot silently claim a pass it did not measure.
//!
//! The test entry point writes a machine-readable report (default:
//! `rust/target/differential-report.json`, override with
//! `CUROBO_DIFF_REPORT`). Set `CUROBO_DIFF_CPP_ORACLE` to the oracle executable
//! to enable the live C++ comparison.

#![warn(missing_docs)]

mod matrix;
mod native;
mod report;
pub mod rust_cases;

pub use matrix::{CaseSpec, Coverage, Matrix, OracleKind};
pub use native::{NativeOracle, NativeOutput, WireTensor};
pub use report::{
    CaseReport, CaseStatus, DifferentialError, MatrixReport, compare_tensors, worst_error,
};

use std::path::{Path, PathBuf};

/// Repository root derived from this crate's manifest location.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Default checked-in case matrix.
pub fn default_matrix_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("cases/matrix.json")
}
