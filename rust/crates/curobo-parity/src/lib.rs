// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden parity harness for the cuRobo Rust port.
//!
//! The harness loads the analytical fixture manifest written by
//! `rust/tools/export_golden.py`, validates every fixture checksum, dtype, and
//! shape against that manifest, and compares Rust outputs to the stored
//! tensors with the manifest's own tolerances:
//!
//! ```text
//! abs(actual - expected) <= multiplier * (atol + rtol * abs(expected))
//! ```
//!
//! The per-backend multiplier comes from the manifest (CPU and CUDA 1x,
//! portable backends 2x). NaN or infinity on either side is a mismatch, and
//! integer tensors compare exactly.
//!
//! Python-oracle suites the manifest records as blocked (`ik`, `mapper`,
//! `motion_planning`, `rrt`, `trajopt`) are always named and never counted as
//! passes; the crate has no Python runtime dependency and never writes to the
//! fixture directory.
//!
//! From `rust/`, check the Franka fixtures from the command line:
//!
//! ```text
//! cargo run -p curobo-parity -- check --suite franka
//! cargo run -p curobo-parity -- check --suite all --backend portable --json
//! ```
//!
//! From Rust, open a set once, then compare each backend's tensors:
//!
//! ```text
//! let golden = GoldenSet::open("fixtures/golden")?;
//! let actuals: FixtureActuals = backend_outputs;
//! let report = golden.check_against("franka", Backend::Cpu, &actuals)?;
//! assert!(report.passed());
//! ```

#![warn(missing_docs)]

pub mod cli;
mod compare;
mod error;
mod harness;
mod hash;
mod manifest;
mod tensor;

pub use compare::{
    Backend, BlockedSuite, CheckMode, CheckReport, EffectiveTolerance, FixtureReport, SuiteCheck,
    TensorOutcome, TensorReport, Tolerance, Totals, compare_tensor,
};
pub use error::ParityError;
pub use harness::{FixtureActuals, GoldenSet, LoadedFixture, Selection};
pub use manifest::{
    FixtureCheck, FixtureSpec, MANIFEST_FILE, MANIFEST_KIND, Manifest, SCHEMA_VERSION,
    SUITE_BLOCKED, SUITE_READY, SuiteSpec, TensorSpec,
};
pub use tensor::{Tensor, TensorData, TensorDtype, TensorSet};
