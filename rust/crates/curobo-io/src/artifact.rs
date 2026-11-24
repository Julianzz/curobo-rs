// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opening a validated export artifact and reading its tensors.
//!
//! A fixture artifact keeps one JSON index (`artifact_fixture.json`) that
//! records the SHA-256 of every manifest and tensor file. [`ArtifactBundle::open`]
//! parses the eight manifests, checks their schema versions and checksums, and
//! validates their dimensions; [`ArtifactBundle::load_tensor`] verifies a raw
//! tensor against its declared size and checksum before exposing it.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};

use crate::error::ArtifactError;
use crate::manifest::{
    ArtifactIndex, ArtifactManifest, DType, IkManifest, KinematicsManifest, ManifestKind,
    MapperManifest, MotionManifest, MpcManifest, RolloutManifest, RrtManifest, TensorSpec,
    TrajoptManifest, ensure,
};

/// Index file that names and checksums every other artifact file.
pub const INDEX_FILE: &str = "artifact_fixture.json";

/// The eight parsed and validated manifests of an opened artifact.
#[derive(Clone, Debug)]
pub struct Manifests {
    /// Forward kinematics, link/joint maps, and collision-sphere ownership.
    pub kinematics: KinematicsManifest,
    /// Multi-seed inverse kinematics settings and seeds.
    pub ik: IkManifest,
    /// Recursive Newton-Euler dynamics profiles.
    pub rollout: RolloutManifest,
    /// Trajectory optimization settings and B-spline bases.
    pub trajopt: TrajoptManifest,
    /// Bidirectional RRT capacities and samples.
    pub rrt: RrtManifest,
    /// Seed-path fitting bases for the composed planner.
    pub motion: MotionManifest,
    /// Model-predictive-control cost weights.
    pub mpc: MpcManifest,
    /// Volumetric mapper configuration and kernel table.
    pub mapper: MapperManifest,
}

impl Manifests {
    /// Tensor specs declared by `kind`.
    pub fn tensor_specs(&self, kind: ManifestKind) -> &BTreeMap<String, TensorSpec> {
        match kind {
            ManifestKind::Kinematics => &self.kinematics.tensors,
            ManifestKind::Ik => &self.ik.tensors,
            ManifestKind::Rollout => &self.rollout.tensors,
            ManifestKind::Trajopt => &self.trajopt.tensors,
            ManifestKind::Rrt => &self.rrt.tensors,
            ManifestKind::Motion => &self.motion.tensors,
            ManifestKind::Mpc => &self.mpc.tensors,
            ManifestKind::Mapper => &self.mapper.tensors,
        }
    }
}

/// An artifact directory whose index and manifests passed validation.
#[derive(Clone, Debug)]
pub struct ArtifactBundle {
    root: PathBuf,
    index: ArtifactIndex,
    manifests: Manifests,
}

impl ArtifactBundle {
    /// Open and validate the artifact rooted at `root`.
    ///
    /// Tensor files are read lazily; [`Self::load_tensor`] verifies each one.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, ArtifactError> {
        let root = root.as_ref();
        let index_bytes = read_file(&root.join(INDEX_FILE))?;
        let index: ArtifactIndex = parse_json(INDEX_FILE, &index_bytes)?;
        index.validate()?;
        let manifests = Manifests {
            kinematics: load_manifest(root, &index)?,
            ik: load_manifest(root, &index)?,
            rollout: load_manifest(root, &index)?,
            trajopt: load_manifest(root, &index)?,
            rrt: load_manifest(root, &index)?,
            motion: load_manifest(root, &index)?,
            mpc: load_manifest(root, &index)?,
            mapper: load_manifest(root, &index)?,
        };
        Ok(Self {
            root: root.to_path_buf(),
            index,
            manifests,
        })
    }

    /// Artifact directory this bundle was opened from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The checksummed artifact index.
    pub fn index(&self) -> &ArtifactIndex {
        &self.index
    }

    /// The eight validated manifests.
    pub fn manifests(&self) -> &Manifests {
        &self.manifests
    }

    /// Read one tensor declared by the `kind` manifest under `name`.
    ///
    /// The file must match both the manifest's `{file, dtype, shape, bytes}`
    /// record and the checksum the index records for it.
    pub fn load_tensor(&self, kind: ManifestKind, name: &str) -> Result<TensorData, ArtifactError> {
        let spec = self
            .manifests
            .tensor_specs(kind)
            .get(name)
            .ok_or_else(|| ArtifactError::UnknownTensor {
                manifest: kind,
                name: name.to_owned(),
            })?
            .clone();
        spec.validate()?;
        let entry =
            self.index
                .tensor_entry(kind, name)
                .ok_or_else(|| ArtifactError::Inconsistent {
                    detail: format!(
                        "artifact index has no tensor entry for `{name}` in the {kind}"
                    ),
                })?;
        ensure(
            entry.file == spec.file
                && entry.dtype == spec.dtype
                && entry.shape == spec.shape
                && entry.bytes == spec.bytes,
            || {
                format!(
                    "the {kind} declares tensor `{name}` as {} {:?} ({} bytes) but the artifact index records {} {:?} ({} bytes)",
                    spec.dtype, spec.shape, spec.bytes, entry.dtype, entry.shape, entry.bytes
                )
            },
        )?;
        let bytes = read_file(&self.root.join(&spec.file))?;
        if bytes.len() as u64 != spec.bytes {
            return Err(ArtifactError::SizeMismatch {
                file: spec.file.clone(),
                expected: spec.bytes,
                found: bytes.len() as u64,
            });
        }
        verify_checksum(&spec.file, &bytes, &entry.sha256)?;
        Ok(TensorData {
            name: name.to_owned(),
            spec,
            sha256: entry.sha256.to_ascii_lowercase(),
            bytes,
        })
    }

    /// Every tensor the `kind` manifest declares, in tensor-name order.
    pub fn load_declared_tensors(
        &self,
        kind: ManifestKind,
    ) -> Result<Vec<TensorData>, ArtifactError> {
        self.manifests
            .tensor_specs(kind)
            .keys()
            .map(|name| self.load_tensor(kind, name))
            .collect()
    }
}

/// A tensor file that was verified against its manifest and index entry.
#[derive(Clone, Debug)]
pub struct TensorData {
    name: String,
    spec: TensorSpec,
    sha256: String,
    bytes: Vec<u8>,
}

impl TensorData {
    /// Tensor name inside its manifest.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declared file, dtype, shape, and length.
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }

    /// Verified bytes, in the file's little-endian layout.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// SHA-256 recorded in the artifact index.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Number of elements implied by the declared shape.
    pub fn element_count(&self) -> u64 {
        self.spec.element_count()
    }

    /// Decode the payload as `T`, which must match the declared dtype.
    pub fn values<T: ArtifactElement>(&self) -> Result<Vec<T>, ArtifactError> {
        if T::DTYPE != self.spec.dtype {
            return Err(ArtifactError::DtypeMismatch {
                name: self.name.clone(),
                expected: T::DTYPE,
                found: self.spec.dtype,
            });
        }
        ensure(
            self.bytes.len() as u64 == self.spec.expected_bytes(),
            || {
                format!(
                    "tensor `{}` holds {} bytes but shape {:?} of {} needs {}",
                    self.name,
                    self.bytes.len(),
                    self.spec.shape,
                    self.spec.dtype,
                    self.spec.expected_bytes()
                )
            },
        )?;
        let width = self.spec.dtype.size_bytes() as usize;
        Ok(self
            .bytes
            .chunks_exact(width)
            .map(T::from_le_bytes)
            .collect())
    }
}

/// Element types a tensor payload can be decoded into.
pub trait ArtifactElement: Copy {
    /// Dtype this element decodes.
    const DTYPE: DType;

    /// Read one element from its little-endian bytes.
    ///
    /// Implementations may assume the slice holds exactly the element width;
    /// [`TensorData::values`] enforces that.
    fn from_le_bytes(bytes: &[u8]) -> Self;
}

impl ArtifactElement for f32 {
    const DTYPE: DType = DType::F32;

    fn from_le_bytes(bytes: &[u8]) -> Self {
        f32::from_le_bytes(bytes.try_into().expect("f32 element width"))
    }
}

impl ArtifactElement for i32 {
    const DTYPE: DType = DType::I32;

    fn from_le_bytes(bytes: &[u8]) -> Self {
        i32::from_le_bytes(bytes.try_into().expect("i32 element width"))
    }
}

impl ArtifactElement for i16 {
    const DTYPE: DType = DType::I16;

    fn from_le_bytes(bytes: &[u8]) -> Self {
        i16::from_le_bytes(bytes.try_into().expect("i16 element width"))
    }
}

impl ArtifactElement for i8 {
    const DTYPE: DType = DType::I8;

    fn from_le_bytes(bytes: &[u8]) -> Self {
        i8::from_le_bytes(bytes.try_into().expect("i8 element width"))
    }
}

impl ArtifactElement for u32 {
    const DTYPE: DType = DType::U32;

    fn from_le_bytes(bytes: &[u8]) -> Self {
        u32::from_le_bytes(bytes.try_into().expect("u32 element width"))
    }
}

fn load_manifest<M: ArtifactManifest>(
    root: &Path,
    index: &ArtifactIndex,
) -> Result<M, ArtifactError> {
    let kind = M::KIND;
    let entry = index.manifest_entry(kind)?;
    let bytes = read_file(&root.join(&entry.file))?;
    verify_checksum(&entry.file, &bytes, &entry.sha256)?;
    let manifest: M = parse_json(&entry.file, &bytes)?;
    if manifest.schema_version() != kind.expected_schema_version() {
        return Err(ArtifactError::SchemaMismatch {
            manifest: kind,
            expected: kind.expected_schema_version(),
            found: manifest.schema_version(),
        });
    }
    manifest.validate()?;
    Ok(manifest)
}

fn read_file(path: &Path) -> Result<Vec<u8>, ArtifactError> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
            Err(ArtifactError::MissingFile {
                path: path.to_path_buf(),
            })
        }
        Err(source) => Err(ArtifactError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn parse_json<T: DeserializeOwned>(file: &str, bytes: &[u8]) -> Result<T, ArtifactError> {
    serde_json::from_slice(bytes).map_err(|error| ArtifactError::CorruptManifest {
        file: file.to_owned(),
        detail: error.to_string(),
    })
}

fn verify_checksum(file: &str, bytes: &[u8], expected: &str) -> Result<(), ArtifactError> {
    let found = sha256_hex(bytes);
    if found.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(ArtifactError::ChecksumMismatch {
            file: file.to_owned(),
            expected: expected.to_owned(),
            found,
        })
    }
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(encoded, "{byte:02x}").expect("writing hex into a String cannot fail");
    }
    encoded
}
