// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapter for the live C++ runtime oracle.
//!
//! The oracle is a separate executable built from `cpp_runtime/differential`.
//! It takes the same artifact as the Rust CLI and writes one JSON document to
//! stdout with the tensors for each requested case. Keeping the oracle out of
//! process means a missing CUDA toolkit or an unbuildable artifact cannot turn
//! into a silent pass: the harness records a blocked case with the executable
//! path and the reason.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use curobo_parity::{Tensor, TensorSet};
use serde::Deserialize;

use crate::{DifferentialError, repo_root};

/// Environment variable holding the oracle executable path.
pub const ORACLE_ENV: &str = "CUROBO_DIFF_CPP_ORACLE";
/// Environment variable holding the exported C++ artifact directory.
pub const ARTIFACT_ENV: &str = "CUROBO_DIFF_CPP_ARTIFACT";

/// Default oracle location when `CUROBO_DIFF_CPP_ORACLE` is not set.
pub fn default_oracle_path() -> PathBuf {
    repo_root().join("cpp_runtime/build/differential/curobo_differential_oracle")
}

/// Tensor payload as written by the native oracle.
#[derive(Clone, Debug, Deserialize)]
pub struct WireTensor {
    /// Manifest dtype spelling: `F32`, `I64`, or `U8`.
    pub dtype: String,
    /// Row-major shape.
    pub shape: Vec<usize>,
    /// Flat row-major payload. Fractional values are exact for `f32`.
    pub data: Vec<f64>,
}

impl WireTensor {
    /// Convert the wire payload into a parity tensor.
    pub fn into_tensor(&self, name: &str) -> Result<Tensor, DifferentialError> {
        let invalid = |message: String| DifferentialError::Tensor {
            name: name.to_owned(),
            message,
        };
        match self.dtype.as_str() {
            "F32" => Tensor::f32(
                self.shape.clone(),
                self.data.iter().map(|value| *value as f32).collect(),
            )
            .map_err(|error| invalid(error.to_string())),
            "I64" => Tensor::i64(
                self.shape.clone(),
                self.data.iter().map(|value| *value as i64).collect(),
            )
            .map_err(|error| invalid(error.to_string())),
            "U8" => Tensor::u8(
                self.shape.clone(),
                self.data.iter().map(|value| *value as u8).collect(),
            )
            .map_err(|error| invalid(error.to_string())),
            other => Err(invalid(format!("unsupported dtype `{other}`"))),
        }
    }
}

/// Tensor set produced by one native case.
#[derive(Clone, Debug, Deserialize)]
pub struct NativeOutput {
    /// Case identifier.
    pub id: String,
    /// Named tensors, in the same layout as the golden fixture.
    pub tensors: BTreeMap<String, WireTensor>,
}

impl NativeOutput {
    /// Convert the wire tensors into a comparable tensor set.
    pub fn tensor_set(&self) -> Result<TensorSet, DifferentialError> {
        let mut set = TensorSet::new();
        for (name, wire) in &self.tensors {
            set.insert(name.clone(), wire.into_tensor(name)?);
        }
        Ok(set)
    }
}

#[derive(Deserialize)]
struct OracleReport {
    cases: Vec<NativeOutput>,
}

/// Handle to a native oracle executable, or the reason it is unavailable.
#[derive(Clone, Debug)]
pub enum NativeOracle {
    /// An executable is available at this path.
    Available {
        /// Oracle executable.
        executable: PathBuf,
        /// Exported C++ artifact directory.
        artifact: PathBuf,
    },
    /// No executable or artifact was found.
    Unavailable {
        /// Why no native comparison can run.
        reason: String,
    },
}

impl NativeOracle {
    /// Discover the oracle from the environment or the documented build path.
    pub fn discover() -> Self {
        let executable = std::env::var_os(ORACLE_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(default_oracle_path);
        let artifact = std::env::var_os(ARTIFACT_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| repo_root().join("cpp_runtime/robot/artifacts/franka"));
        if !executable.is_file() {
            return Self::Unavailable {
                reason: format!(
                    "{ORACLE_ENV} is unset and the default oracle `{}` does not exist; \
                     build cpp_runtime/differential and set {ORACLE_ENV}",
                    executable.display()
                ),
            };
        }
        if !artifact.is_dir() {
            return Self::Unavailable {
                reason: format!(
                    "{ARTIFACT_ENV} is unset and the default C++ artifact `{}` does not exist; \
                     export a Franka artifact with cpp_runtime/robot/tools/export_robot.py",
                    artifact.display()
                ),
            };
        }
        Self::Available {
            executable,
            artifact,
        }
    }

    /// Run the oracle for the requested case ids.
    ///
    /// A missing CUDA device, a failed runtime load, or a rejected artifact is
    /// returned as an `Ok` with an empty result and a reason: the caller records
    /// a blocked case. A protocol error (invalid JSON) is returned as `Err`.
    pub fn run(
        &self,
        ids: &[String],
        inputs: Option<&Path>,
    ) -> Result<Result<Vec<NativeOutput>, String>, DifferentialError> {
        let Self::Available {
            executable,
            artifact,
        } = self
        else {
            return Ok(Err(match self {
                Self::Unavailable { reason } => reason.clone(),
                _ => unreachable!(),
            }));
        };
        let mut command = Command::new(executable);
        command
            .arg("--artifact")
            .arg(artifact)
            .arg("--ids")
            .arg(ids.join(","));
        if let Some(inputs) = inputs {
            command.arg("--inputs").arg(inputs);
        }
        let output = command
            .output()
            .map_err(|error| DifferentialError::Oracle(format!("failed to spawn: {error}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let tail = stderr.lines().rev().take(4).collect::<Vec<_>>().join(" | ");
            return Ok(Err(format!(
                "oracle exited {} ({}): {}",
                output.status,
                executable.display(),
                if tail.is_empty() { "no stderr" } else { &tail }
            )));
        }
        let text = String::from_utf8(output.stdout)
            .map_err(|error| DifferentialError::Oracle(format!("stdout is not UTF-8: {error}")))?;
        let report: OracleReport = serde_json::from_str(&text)
            .map_err(|error| DifferentialError::Oracle(format!("invalid oracle JSON: {error}")))?;
        Ok(Ok(report.cases))
    }

    /// Write the discoverability state to a file for CI evidence.
    pub fn write_evidence(&self, path: &Path) -> Result<(), DifferentialError> {
        let text = match self {
            Self::Available {
                executable,
                artifact,
            } => format!(
                "native oracle: available\nexecutable: {}\nartifact: {}\n",
                executable.display(),
                artifact.display()
            ),
            Self::Unavailable { reason } => {
                format!("native oracle: blocked\nreason: {reason}\n")
            }
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| DifferentialError::Io {
                path: parent.to_path_buf(),
                source: error,
            })?;
        }
        fs::write(path, text).map_err(|error| DifferentialError::Io {
            path: path.to_path_buf(),
            source: error,
        })
    }
}
