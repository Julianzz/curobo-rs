// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures of the benchmark harness.

use std::path::PathBuf;

/// Failure that stops a benchmark run and is reflected in the report.
#[derive(Debug, thiserror::Error)]
pub enum BenchmarkError {
    /// The requested backend has no benchmark adapter.
    #[error("unsupported backend `{name}`; only cpu and wgpu adapters are wired")]
    UnsupportedBackend {
        /// Backend text supplied by the caller.
        name: String,
    },

    /// No RTX 5090 runner was found, so the CUDA gate must remain blocked.
    #[error("CUDA runner unavailable: {reason}")]
    CudaRunnerUnavailable {
        /// Evidence from device discovery.
        reason: String,
    },

    /// A required performance baseline is absent.
    #[error("required baseline missing at {path:?}; gate recorded blocked")]
    BaselineMissing {
        /// Path that was checked.
        path: PathBuf,
    },

    /// A benchmark setting could not be parsed.
    #[error("invalid benchmark setting {key}: {reason}")]
    InvalidSetting {
        /// Environment variable or argument name.
        key: String,
        /// Why the value was rejected.
        reason: String,
    },

    /// The benchmark corpus or subset is invalid.
    #[error("benchmark corpus error: {reason}")]
    Corpus {
        /// Why the input was rejected.
        reason: String,
    },

    /// A file could not be read or written.
    #[error("I/O failure at {path:?}: {source}")]
    Io {
        /// Path involved in the failure.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// A JSON document could not be decoded or encoded.
    #[error("JSON failure at {path:?}: {source}")]
    Json {
        /// Path involved in the failure.
        path: PathBuf,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// One adapter invocation failed for a named problem.
    #[error("{adapter} benchmark failed for {problem}: {reason}")]
    Adapter {
        /// Adapter that failed.
        adapter: &'static str,
        /// Problem identity.
        problem: String,
        /// Typed component error rendered for the evidence log.
        reason: String,
    },

    /// A backend operation failed.
    #[error("backend failure: {reason}")]
    Backend {
        /// Typed backend error rendered for the evidence log.
        reason: String,
    },
}

impl BenchmarkError {
    /// Wraps a component error with the adapter and problem that produced it.
    pub fn adapter<E: std::fmt::Debug>(adapter: &'static str, problem: &str, error: E) -> Self {
        Self::Adapter {
            adapter,
            problem: problem.to_owned(),
            reason: format!("{error:?}"),
        }
    }
}
