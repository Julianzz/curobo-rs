// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harness settings parsed once at the process boundary.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

use serde::{Deserialize, Serialize};

use crate::error::BenchmarkError;

/// Compute backend named in the report.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Native Rust reference implementation.
    NativeCpu,
    /// CubeCL over WebGPU (Metal on macOS, Vulkan on Linux).
    CubeClWgpu,
    /// CubeCL over Metal.
    CubeClMetal,
    /// CubeCL over CUDA.
    CubeClCuda,
}

impl Backend {
    /// Parses the stable backend names used by the CLI and environment.
    pub fn parse(raw: &str) -> Result<Self, BenchmarkError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cpu" | "native_cpu" => Ok(Self::NativeCpu),
            "wgpu" | "cubecl_wgpu" => Ok(Self::CubeClWgpu),
            "metal" | "cubecl_metal" => Ok(Self::CubeClMetal),
            "cuda" | "cubecl_cuda" => Ok(Self::CubeClCuda),
            other => Err(BenchmarkError::UnsupportedBackend {
                name: other.to_owned(),
            }),
        }
    }

    /// Stable report name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NativeCpu => "native_cpu",
            Self::CubeClWgpu => "cubecl_wgpu",
            Self::CubeClMetal => "cubecl_metal",
            Self::CubeClCuda => "cubecl_cuda",
        }
    }

    /// Whether this backend needs an RTX 5090 runner.
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::CubeClCuda)
    }
}

/// Whether the timed workload reuses warmed instances.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    /// Construction is included in the measured operation.
    Cold,
    /// Construction happens before measurement and is excluded.
    Warm,
}

impl RunMode {
    /// Parses `cold` or `warm`.
    pub fn parse(raw: &str) -> Result<Self, BenchmarkError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cold" => Ok(Self::Cold),
            "warm" => Ok(Self::Warm),
            other => Err(BenchmarkError::InvalidSetting {
                key: "CUROBO_BENCH_MODE".to_owned(),
                reason: format!("expected cold or warm, found `{other}`"),
            }),
        }
    }

    /// Stable report name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warm => "warm",
        }
    }

    /// Whether construction belongs inside the timed section.
    pub const fn is_cold(self) -> bool {
        matches!(self, Self::Cold)
    }
}

/// Graph policy held fixed for every measurement in a report.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphPolicy {
    /// Host dispatch with no captured graph.
    Eager,
    /// Capture and replay through the backend graph driver.
    CaptureReplay,
}

impl GraphPolicy {
    /// Parses `eager` or `capture_replay`.
    pub fn parse(raw: &str) -> Result<Self, BenchmarkError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eager" => Ok(Self::Eager),
            "capture_replay" => Ok(Self::CaptureReplay),
            other => Err(BenchmarkError::InvalidSetting {
                key: "CUROBO_BENCH_GRAPH".to_owned(),
                reason: format!("expected eager or capture_replay, found `{other}`"),
            }),
        }
    }

    /// Stable report name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eager => "eager",
            Self::CaptureReplay => "capture_replay",
        }
    }
}

/// Solver and scene budgets recorded with every report.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Limits {
    /// Criterion samples per problem when the CLI does not override it.
    pub samples: usize,
    /// IK seed count.
    pub ik_seeds: usize,
    /// IK L-BFGS iteration cap.
    pub lbfgs_iterations: usize,
    /// Trajectory-optimization initial stage cap.
    pub trajopt_initial_iterations: usize,
    /// Trajectory-optimization refinement cap.
    pub trajopt_finetune_iterations: usize,
    /// MPC horizon.
    pub mpc_horizon: usize,
    /// MPC iterations per step.
    pub mpc_iterations: usize,
    /// Synthetic depth-image edge length.
    pub mapper_image: usize,
    /// Reserved cuboid obstacles.
    pub collision_cache: usize,
    /// Graph policy held fixed for the run.
    pub graph_policy: GraphPolicy,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            samples: 10,
            ik_seeds: 16,
            lbfgs_iterations: 32,
            trajopt_initial_iterations: 12,
            trajopt_finetune_iterations: 6,
            mpc_horizon: 4,
            mpc_iterations: 8,
            mapper_image: 16,
            collision_cache: 8,
            graph_policy: GraphPolicy::Eager,
        }
    }
}

/// Everything needed to reproduce one benchmark report.
#[derive(Clone, Debug)]
pub struct BenchmarkConfig {
    /// Backend named in the report.
    pub backend: Backend,
    /// Cold or warm execution.
    pub mode: RunMode,
    /// Franka artifact directory.
    pub artifact: PathBuf,
    /// Deterministic problem subset.
    pub subset: PathBuf,
    /// RTX 5090 baseline contract.
    pub baseline: PathBuf,
    /// First recorded Metal baseline.
    pub metal_baseline: PathBuf,
    /// Destination of the machine-readable report.
    pub report: PathBuf,
    /// Fixed solver budgets.
    pub limits: Limits,
    /// Device name reported by discovery, when any.
    pub cuda_device: Option<String>,
    /// Evidence text from device discovery.
    pub cuda_evidence: String,
    /// Whether the paired portable-kernel comparison runs (`CUROBO_BENCH_PORTABLE`).
    pub portable: bool,
}

impl BenchmarkConfig {
    /// Builds a configuration from environment variables.
    pub fn from_env() -> Result<Self, BenchmarkError> {
        let backend =
            Backend::parse(&env::var("CUROBO_BENCH_BACKEND").unwrap_or_else(|_| "cpu".to_owned()))?;
        let mode =
            RunMode::parse(&env::var("CUROBO_BENCH_MODE").unwrap_or_else(|_| "warm".to_owned()))?;
        let graph = GraphPolicy::parse(
            &env::var("CUROBO_BENCH_GRAPH").unwrap_or_else(|_| "eager".to_owned()),
        )?;
        let root = repo_root();
        let mut limits = Limits::default();
        if let Ok(raw) = env::var("CUROBO_BENCH_SAMPLES") {
            limits.samples = parse_usize("CUROBO_BENCH_SAMPLES", &raw)?;
        }
        limits.graph_policy = graph;
        let portable = parse_portable(env::var("CUROBO_BENCH_PORTABLE").ok().as_deref())?;
        let (cuda_device, cuda_evidence) = discover_cuda_device();
        if backend.is_cuda() && !is_rtx5090(cuda_device.as_deref()) {
            return Err(BenchmarkError::CudaRunnerUnavailable {
                reason: cuda_evidence,
            });
        }
        if matches!(backend, Backend::CubeClMetal) || backend.is_cuda() {
            return Err(BenchmarkError::UnsupportedBackend {
                name: backend.name().to_owned(),
            });
        }
        let report_name = format!("report-{}-{}.json", backend.name(), mode.name());
        Ok(Self {
            backend,
            mode,
            artifact: env_path(
                "CUROBO_BENCH_ARTIFACT",
                root.join("rust/fixtures/artifacts/franka"),
            ),
            subset: env_path(
                "CUROBO_BENCH_SUBSET",
                root.join("rust/fixtures/bench/corpus-subset-20.json"),
            ),
            baseline: env_path(
                "CUROBO_BENCH_BASELINE",
                root.join("rust/fixtures/bench/baseline-rtx5090.json"),
            ),
            metal_baseline: env_path(
                "CUROBO_BENCH_METAL_BASELINE",
                root.join("rust/fixtures/bench/metal-first.json"),
            ),
            report: env_path(
                "CUROBO_BENCH_REPORT",
                root.join("rust/target/curobo-bench").join(report_name),
            ),
            limits,
            cuda_device,
            cuda_evidence,
            portable,
        })
    }

    /// Writes a report even when the run was stopped by a gate.
    pub fn error_report_path(&self) -> &PathBuf {
        &self.report
    }

    /// Minimal configuration used when environment parsing itself failed.
    pub fn fallback() -> Self {
        let root = repo_root();
        let report_name = "report-config-error.json";
        Self {
            backend: Backend::NativeCpu,
            mode: RunMode::Warm,
            artifact: root.join("rust/fixtures/artifacts/franka"),
            subset: root.join("rust/fixtures/bench/corpus-subset-20.json"),
            baseline: root.join("rust/fixtures/bench/baseline-rtx5090.json"),
            metal_baseline: root.join("rust/fixtures/bench/metal-first.json"),
            report: env_path(
                "CUROBO_BENCH_REPORT",
                root.join("rust/target/curobo-bench").join(report_name),
            ),
            limits: Limits::default(),
            cuda_device: None,
            cuda_evidence: "configuration parsing failed before device discovery".to_owned(),
            portable: true,
        }
    }
}

/// Repository root inferred from this crate's manifest location.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn env_path(key: &str, fallback: PathBuf) -> PathBuf {
    env::var_os(key).map_or(fallback, PathBuf::from)
}

fn parse_bool(key: &str, raw: &str) -> Result<bool, BenchmarkError> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(BenchmarkError::InvalidSetting {
            key: key.to_owned(),
            reason: format!("expected a boolean, got {raw:?}"),
        }),
    }
}

/// Whether the portable comparison runs; unset keeps the historical default.
fn parse_portable(raw: Option<&str>) -> Result<bool, BenchmarkError> {
    match raw {
        None | Some("") => Ok(true),
        Some(value) => parse_bool("CUROBO_BENCH_PORTABLE", value),
    }
}

fn parse_usize(key: &str, raw: &str) -> Result<usize, BenchmarkError> {
    raw.parse::<usize>()
        .map_err(|error| BenchmarkError::InvalidSetting {
            key: key.to_owned(),
            reason: error.to_string(),
        })
}

fn discover_cuda_device() -> (Option<String>, String) {
    if let Ok(name) = env::var("CUROBO_BENCH_CUDA_DEVICE") {
        return (
            Some(name.clone()),
            format!("CUROBO_BENCH_CUDA_DEVICE={name}"),
        );
    }
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output();
    match output {
        Ok(result) if result.status.success() => {
            let name = String::from_utf8_lossy(&result.stdout).trim().to_owned();
            (Some(name.clone()), format!("nvidia-smi reported `{name}`"))
        }
        Ok(_) => (None, "nvidia-smi exited unsuccessfully".to_owned()),
        Err(error) => (None, format!("nvidia-smi unavailable: {error}")),
    }
}

fn is_rtx5090(device: Option<&str>) -> bool {
    device.is_some_and(|name| name.to_ascii_lowercase().contains("5090"))
}

#[cfg(test)]
mod tests {
    use super::parse_bool;

    #[test]
    fn portable_switch_accepts_booleans_and_rejects_garbage() {
        for value in ["1", "true", "YES", "on"] {
            assert!(parse_bool("CUROBO_BENCH_PORTABLE", value).expect("a boolean"));
        }
        for value in ["0", "false", "No", "off"] {
            assert!(!parse_bool("CUROBO_BENCH_PORTABLE", value).expect("a boolean"));
        }
        let error = parse_bool("CUROBO_BENCH_PORTABLE", "maybe").expect_err("garbage is rejected");
        assert!(
            error.to_string().contains("CUROBO_BENCH_PORTABLE"),
            "{error}"
        );
    }
}
