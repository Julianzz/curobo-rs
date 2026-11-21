// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while opening fixtures, loading actual tensors, or
//! resolving a suite selector.
//!
//! A comparison *mismatch* is not an error: it is reported in the
//! [`CheckReport`](crate::CheckReport) so every failing tensor is listed at
//! once. These variants cover the cases where no trustworthy comparison can be
//! produced at all.

use std::path::PathBuf;

use thiserror::Error;

/// A fixture set, tensor file, or selector could not be used for comparison.
#[derive(Debug, Error)]
pub enum ParityError {
    /// The directory does not contain the golden manifest.
    #[error("golden manifest not found: {}", path.display())]
    MissingManifest {
        /// Directory where `manifest.json` was expected.
        path: PathBuf,
    },
    /// A manifest, fixture, or actual tensor file could not be read.
    #[error("failed to read {}: {source}", path.display())]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// The manifest is not valid JSON or has missing/wrong-typed fields.
    #[error("corrupt manifest {}: {detail}", path.display())]
    CorruptManifest {
        /// Manifest file that failed to parse or validate.
        path: PathBuf,
        /// Parser message or violated schema rule.
        detail: String,
    },
    /// The manifest declares a schema version this crate does not implement.
    #[error("manifest schema version mismatch: expected {expected}, found {found}")]
    SchemaMismatch {
        /// Version implemented by this crate.
        expected: u32,
        /// Version declared by the manifest.
        found: u32,
    },
    /// The manifest's `fixture_digest` does not match its fixture list.
    #[error("fixture digest mismatch: manifest declares {expected}, computed {found}")]
    DigestMismatch {
        /// Digest declared by the manifest.
        expected: String,
        /// Digest recomputed from the fixture name/path/checksum triplets.
        found: String,
    },
    /// A fixture file does not hash to the value recorded in the manifest.
    #[error(
        "checksum mismatch for fixture `{fixture}` ({}): expected {expected}, found {found}",
        path.display()
    )]
    ChecksumMismatch {
        /// Fixture whose file changed.
        fixture: String,
        /// Fixture file on disk.
        path: PathBuf,
        /// SHA-256 recorded in the manifest.
        expected: String,
        /// SHA-256 of the bytes on disk.
        found: String,
    },
    /// A fixture file's length differs from the manifest.
    #[error(
        "size mismatch for fixture `{fixture}` ({}): manifest declares {expected} bytes, found {found}",
        path.display()
    )]
    SizeMismatch {
        /// Fixture whose file changed.
        fixture: String,
        /// Fixture file on disk.
        path: PathBuf,
        /// Byte count recorded in the manifest.
        expected: u64,
        /// Byte count on disk.
        found: u64,
    },
    /// A safetensors file has a corrupt header or truncated data.
    #[error("invalid safetensors {}: {detail}", path.display())]
    InvalidSafetensors {
        /// File that failed to parse.
        path: PathBuf,
        /// Parser message.
        detail: String,
    },
    /// A safetensors file stores a dtype this harness cannot compare.
    #[error("unsupported dtype `{dtype}` for tensor `{tensor}` in {}", path.display())]
    UnsupportedDtype {
        /// File that declares the dtype.
        path: PathBuf,
        /// Tensor that carries it.
        tensor: String,
        /// Dtype name as printed by the safetensors crate.
        dtype: String,
    },
    /// A tensor's declared shape cannot hold its stored bytes.
    #[error("tensor `{tensor}` in {} is inconsistent: {detail}", path.display())]
    TensorDecode {
        /// File that declares the tensor.
        path: PathBuf,
        /// Tensor that is inconsistent.
        tensor: String,
        /// What disagrees.
        detail: String,
    },
    /// A tensor shape overflows the element count.
    #[error("tensor shape {shape:?} overflows the element count")]
    TensorOverflow {
        /// Shape that overflowed `usize`.
        shape: Vec<usize>,
    },
    /// A tensor's shape does not match the number of values supplied.
    #[error("tensor shape {shape:?} holds {elements} {dtype} elements but {len} values were given")]
    TensorLayout {
        /// Shape passed to the constructor.
        shape: Vec<usize>,
        /// Element count implied by the shape.
        elements: usize,
        /// Values actually supplied.
        len: usize,
        /// Dtype of the supplied values.
        dtype: String,
    },
    /// A fixture declares a tensor that is absent from its file.
    #[error("fixture `{fixture}` declares tensor `{tensor}` that is not in {}", path.display())]
    DeclaredTensorMissing {
        /// Fixture whose file is incomplete.
        fixture: String,
        /// Tensor declared by the manifest.
        tensor: String,
        /// Fixture file that should contain it.
        path: PathBuf,
    },
    /// A fixture file stores a tensor the manifest does not declare.
    #[error("fixture `{fixture}` file {} contains undeclared tensor `{tensor}`", path.display())]
    UndeclaredTensor {
        /// Fixture whose file has an extra tensor.
        fixture: String,
        /// Tensor found in the file.
        tensor: String,
        /// Fixture file that contains it.
        path: PathBuf,
    },
    /// A fixture tensor's stored dtype differs from the manifest.
    #[error(
        "fixture `{fixture}` tensor `{tensor}` dtype mismatch: manifest declares {expected}, file stores {found}"
    )]
    TensorDtypeMismatch {
        /// Fixture that declares the tensor.
        fixture: String,
        /// Tensor whose dtype disagrees.
        tensor: String,
        /// Dtype declared by the manifest.
        expected: String,
        /// Dtype stored in the file.
        found: String,
    },
    /// A fixture tensor's stored shape differs from the manifest.
    #[error(
        "fixture `{fixture}` tensor `{tensor}` shape mismatch: manifest declares {expected:?}, file stores {found:?}"
    )]
    TensorShapeMismatch {
        /// Fixture that declares the tensor.
        fixture: String,
        /// Tensor whose shape disagrees.
        tensor: String,
        /// Shape declared by the manifest.
        expected: Vec<usize>,
        /// Shape stored in the file.
        found: Vec<usize>,
    },
    /// A fixture tensor's byte count differs from the manifest.
    #[error(
        "fixture `{fixture}` tensor `{tensor}` byte count mismatch: manifest declares {expected}, file stores {found}"
    )]
    TensorBytesMismatch {
        /// Fixture that declares the tensor.
        fixture: String,
        /// Tensor whose payload size disagrees.
        tensor: String,
        /// Byte count declared by the manifest.
        expected: u64,
        /// Byte count stored in the file.
        found: u64,
    },
    /// A fixture stores a non-finite float, so it cannot define an oracle.
    #[error("fixture `{fixture}` tensor `{tensor}` stores a non-finite value at index {index}")]
    NonFiniteFixture {
        /// Fixture whose tensor is non-finite.
        fixture: String,
        /// Tensor that carries the value.
        tensor: String,
        /// Flat index of the first non-finite element.
        index: usize,
    },
    /// An actual output file named by the caller does not exist.
    #[error("actual tensor file not found: {}", path.display())]
    MissingActualFile {
        /// Path the caller named.
        path: PathBuf,
    },
    /// A selector matched no suite, fixture, or robot in the manifest.
    #[error(
        "unknown suite, fixture, or robot selector `{selector}`; available suites: {available}"
    )]
    UnknownSuite {
        /// Selector the caller passed.
        selector: String,
        /// Suite names declared by the manifest.
        available: String,
    },
    /// The manifest declares no multiplier for the requested backend.
    #[error("manifest does not declare a tolerance multiplier for backend `{backend}`")]
    MissingMultiplier {
        /// Backend name without a multiplier.
        backend: String,
    },
    /// A report could not be encoded for `--json` output.
    #[error("failed to encode JSON report: {detail}")]
    Json {
        /// Serializer message.
        detail: String,
    },
    /// The caller passed arguments or options this CLI cannot use.
    #[error("{detail}")]
    Usage {
        /// What the caller should change.
        detail: String,
    },
}

impl ParityError {
    /// Whether the failure is a command-line usage problem.
    pub fn is_usage(&self) -> bool {
        matches!(
            self,
            Self::Usage { .. } | Self::UnknownSuite { .. } | Self::MissingManifest { .. }
        )
    }
}
