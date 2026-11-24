// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Writing a validated artifact back out in the C++ export schema.
//!
//! [`ArtifactBundle::export`] is the inverse of [`ArtifactBundle::open`]. It
//! re-serializes the eight typed manifests that
//! `cpp_runtime/robot/tools/export_robot_aot.py` defines (keeping every field
//! this crate does not type in `extra`), copies each tensor payload byte for
//! byte, and recomputes every checksum of `artifact_fixture.json` in Rust.
//!
//! The output uses the same schema this crate and the C++ runtime read, so
//! deployment needs neither a Python export step nor a second native container
//! format. Every tensor is re-read and re-hashed before anything is written: a
//! source artifact tampered with after it was opened is refused instead of
//! copied.

use std::collections::BTreeMap;
use std::path::Path;

use crate::artifact::{ArtifactBundle, INDEX_FILE, sha256_hex};
use crate::error::ArtifactError;
use crate::manifest::{
    ArtifactIndex, ArtifactManifest, IndexManifestEntry, IndexTensorEntry, ManifestKind, ensure,
};

impl ArtifactBundle {
    /// Write this artifact to `destination` in the C++ export schema.
    ///
    /// Manifests are re-serialized from their typed form, tensors are copied
    /// byte for byte, and every checksum and byte count in the new index is
    /// recomputed from the bytes written. Every tensor is verified before the
    /// first byte is written. `destination` is created when it is absent, and
    /// files with matching names are overwritten. Open the result with
    /// [`ArtifactBundle::open`] to validate it.
    pub fn export(&self, destination: impl AsRef<Path>) -> Result<(), ArtifactError> {
        let payloads = self.verified_payloads()?;
        let root = destination.as_ref();
        std::fs::create_dir_all(root).map_err(|source| ArtifactError::Write {
            path: root.to_path_buf(),
            source,
        })?;

        let mut writer = BundleWriter::new(root);
        let manifests = self.manifests();
        writer.write_manifest(&manifests.kinematics)?;
        writer.write_manifest(&manifests.ik)?;
        writer.write_manifest(&manifests.rollout)?;
        writer.write_manifest(&manifests.trajopt)?;
        writer.write_manifest(&manifests.rrt)?;
        writer.write_manifest(&manifests.motion)?;
        writer.write_manifest(&manifests.mpc)?;
        writer.write_manifest(&manifests.mapper)?;
        for (file, bytes) in &payloads.files {
            writer.write_tensor(file, bytes)?;
        }

        let index = ArtifactIndex {
            kind: self.index().kind.clone(),
            fixture_version: self.index().fixture_version,
            robot: self.index().robot.clone(),
            manifests: writer.manifests,
            schema_versions: writer.schema_versions,
            files: writer.files,
            tensors: payloads.tensors,
            kernels: self.index().kernels.clone(),
            extra: self.index().extra.clone(),
        };
        write_file(root, INDEX_FILE, &encode_json(INDEX_FILE, &index)?)
    }

    /// Verified payloads of every tensor file this artifact declares.
    fn verified_payloads(&self) -> Result<TensorPayloads, ArtifactError> {
        let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut tensors = Vec::with_capacity(self.index().tensors.len());
        for entry in &self.index().tensors {
            let kind = ManifestKind::from_key(&entry.manifest).ok_or_else(|| {
                ArtifactError::Inconsistent {
                    detail: format!(
                        "artifact index lists tensor `{}` under unknown manifest `{}`",
                        entry.name, entry.manifest
                    ),
                }
            })?;
            let data = self.load_tensor(kind, &entry.name)?;
            match files.get(&entry.file) {
                Some(existing) => ensure(existing == data.bytes(), || {
                    format!(
                        "artifact index names `{}` for tensor `{}` but its payload differs",
                        entry.file, entry.name
                    )
                })?,
                None => {
                    files.insert(entry.file.clone(), data.bytes().to_vec());
                }
            }
            tensors.push(IndexTensorEntry {
                manifest: kind.key().to_owned(),
                name: entry.name.clone(),
                file: entry.file.clone(),
                dtype: entry.dtype,
                shape: entry.shape.clone(),
                bytes: entry.bytes,
                sha256: sha256_hex(data.bytes()),
            });
        }
        Ok(TensorPayloads { files, tensors })
    }
}

/// Tensor payloads of one artifact, verified and deduplicated by file.
struct TensorPayloads {
    files: BTreeMap<String, Vec<u8>>,
    tensors: Vec<IndexTensorEntry>,
}

/// Accumulates the files and checksums of one exported artifact.
struct BundleWriter<'a> {
    root: &'a Path,
    files: BTreeMap<String, String>,
    manifests: BTreeMap<String, IndexManifestEntry>,
    schema_versions: BTreeMap<String, u32>,
}

impl<'a> BundleWriter<'a> {
    fn new(root: &'a Path) -> Self {
        Self {
            root,
            files: BTreeMap::new(),
            manifests: BTreeMap::new(),
            schema_versions: BTreeMap::new(),
        }
    }

    fn write_manifest<M: ArtifactManifest>(&mut self, manifest: &M) -> Result<(), ArtifactError> {
        let kind = M::KIND;
        let version = manifest.schema_version();
        if version != kind.expected_schema_version() {
            return Err(ArtifactError::SchemaMismatch {
                manifest: kind,
                expected: kind.expected_schema_version(),
                found: version,
            });
        }
        let file = kind.file_name().to_owned();
        let bytes = encode_json(&file, manifest)?;
        write_file(self.root, &file, &bytes)?;
        let sha256 = sha256_hex(&bytes);
        self.schema_versions.insert(kind.key().to_owned(), version);
        self.manifests.insert(
            kind.key().to_owned(),
            IndexManifestEntry {
                file: file.clone(),
                schema_version: version,
                sha256: sha256.clone(),
            },
        );
        self.files.insert(file, sha256);
        Ok(())
    }

    fn write_tensor(&mut self, file: &str, bytes: &[u8]) -> Result<(), ArtifactError> {
        write_file(self.root, file, bytes)?;
        self.files.insert(file.to_owned(), sha256_hex(bytes));
        Ok(())
    }
}

fn encode_json<T: serde::Serialize>(file: &str, value: &T) -> Result<Vec<u8>, ArtifactError> {
    serde_json::to_vec_pretty(value).map_err(|error| ArtifactError::Encode {
        file: file.to_owned(),
        detail: error.to_string(),
    })
}

fn write_file(root: &Path, file: &str, bytes: &[u8]) -> Result<(), ArtifactError> {
    let path = root.join(file);
    std::fs::write(&path, bytes).map_err(|source| ArtifactError::Write { path, source })
}
