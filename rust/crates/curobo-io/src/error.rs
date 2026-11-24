// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while loading an export artifact.

use std::path::PathBuf;

use crate::manifest::{DType, ManifestKind};

/// An artifact directory could not be opened, validated, or read.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    /// A manifest or tensor file named by the artifact index is absent.
    #[error("artifact file not found: {}", .path.display())]
    MissingFile {
        /// Path that does not exist.
        path: PathBuf,
    },
    /// A manifest or the index is not valid JSON, or does not match its schema.
    #[error("corrupt manifest {file}: {detail}")]
    CorruptManifest {
        /// File name relative to the artifact directory.
        file: String,
        /// Parser message.
        detail: String,
    },
    /// A manifest declares a schema version this loader does not implement.
    #[error("{manifest} schema version mismatch: expected {expected}, found {found}")]
    SchemaMismatch {
        /// Manifest that carries the version.
        manifest: ManifestKind,
        /// Version implemented by this crate.
        expected: u32,
        /// Version declared by the artifact.
        found: u32,
    },
    /// A file does not hash to the value recorded in the artifact index.
    #[error("checksum mismatch for {file}: expected {expected}, found {found}")]
    ChecksumMismatch {
        /// File name relative to the artifact directory.
        file: String,
        /// SHA-256 recorded in the index.
        expected: String,
        /// SHA-256 of the bytes on disk.
        found: String,
    },
    /// A file's length differs from the length its manifest declares.
    #[error("size mismatch for {file}: manifest declares {expected} bytes, found {found}")]
    SizeMismatch {
        /// File name relative to the artifact directory.
        file: String,
        /// Byte count declared by the manifest.
        expected: u64,
        /// Byte count on disk.
        found: u64,
    },
    /// A tensor names a dtype this crate cannot decode.
    #[error("unsupported tensor dtype: {dtype}")]
    UnsupportedDtype {
        /// Dtype name from the manifest.
        dtype: String,
    },
    /// A typed accessor was used on a tensor of another dtype.
    #[error("dtype mismatch for tensor `{name}`: expected {expected}, found {found}")]
    DtypeMismatch {
        /// Tensor name.
        name: String,
        /// Dtype the accessor decodes.
        expected: DType,
        /// Dtype the manifest declares.
        found: DType,
    },
    /// A manifest does not declare a tensor the caller asked for.
    #[error("tensor `{name}` is not declared by the {manifest}")]
    UnknownTensor {
        /// Manifest that was searched.
        manifest: ManifestKind,
        /// Tensor name that is absent.
        name: String,
    },
    /// Two parts of the artifact describe the same data differently.
    #[error("inconsistent artifact metadata: {detail}")]
    Inconsistent {
        /// What disagrees.
        detail: String,
    },
    /// A file exists but could not be read.
    #[error("failed to read {}: {source}", .path.display())]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// A manifest or the index could not be encoded while writing an artifact.
    #[error("failed to encode {file}: {detail}")]
    Encode {
        /// File name relative to the artifact directory.
        file: String,
        /// Serializer message.
        detail: String,
    },
    /// A file could not be written.
    #[error("failed to write {}: {source}", .path.display())]
    Write {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
}
