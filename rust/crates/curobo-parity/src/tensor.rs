// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decoded tensors and safetensors loading.
//!
//! Fixture files and candidate Rust outputs are both read through the same
//! safetensors decoder, so a comparison never depends on how a tensor was
//! produced. Only the dtypes the T3 exporter writes (`F32`, `I64`, `U8`) are
//! accepted; any other dtype is a typed error, never a silent cast.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use safetensors::Dtype as SafeDtype;
use safetensors::tensor::SafeTensors;
use serde::Serialize;

use crate::error::ParityError;

/// Element dtype of a fixture or actual tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum TensorDtype {
    /// IEEE-754 binary32.
    F32,
    /// Signed 64-bit integer, used for iteration counts and indices.
    I64,
    /// Unsigned 8-bit integer, used for masks.
    U8,
}

impl TensorDtype {
    /// Every dtype the harness can compare.
    pub const ALL: [Self; 3] = [Self::F32, Self::I64, Self::U8];

    /// Manifest spelling of the dtype (`F32`, `I64`, `U8`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::U8 => "U8",
        }
    }

    /// Bytes occupied by one element.
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }

    /// Parse a manifest dtype string.
    pub fn from_manifest(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "I64" => Some(Self::I64),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    fn from_safetensors(dtype: SafeDtype) -> Option<Self> {
        match dtype {
            SafeDtype::F32 => Some(Self::F32),
            SafeDtype::I64 => Some(Self::I64),
            SafeDtype::U8 => Some(Self::U8),
            _ => None,
        }
    }

    fn safetensors(self) -> SafeDtype {
        match self {
            Self::F32 => SafeDtype::F32,
            Self::I64 => SafeDtype::I64,
            Self::U8 => SafeDtype::U8,
        }
    }
}

impl fmt::Display for TensorDtype {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Element payload of a tensor.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    /// Binary32 values.
    F32(Vec<f32>),
    /// Signed 64-bit values.
    I64(Vec<i64>),
    /// Unsigned 8-bit values.
    U8(Vec<u8>),
}

impl TensorData {
    /// Dtype of the payload.
    pub fn dtype(&self) -> TensorDtype {
        match self {
            Self::F32(_) => TensorDtype::F32,
            Self::I64(_) => TensorDtype::I64,
            Self::U8(_) => TensorDtype::U8,
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::I64(values) => values.len(),
            Self::U8(values) => values.len(),
        }
    }

    /// Whether the payload holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Element count implied by `shape`, or `None` when it overflows `usize`.
pub(crate) fn element_count(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
}

/// A row-major tensor with a declared dtype and shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    dtype: TensorDtype,
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    /// Build a binary32 tensor, rejecting a shape that does not match `data`.
    pub fn f32(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> Result<Self, ParityError> {
        Self::new(shape.into(), TensorData::F32(data))
    }

    /// Build a signed 64-bit tensor, rejecting a shape that does not match `data`.
    pub fn i64(shape: impl Into<Vec<usize>>, data: Vec<i64>) -> Result<Self, ParityError> {
        Self::new(shape.into(), TensorData::I64(data))
    }

    /// Build an unsigned 8-bit tensor, rejecting a shape that does not match `data`.
    pub fn u8(shape: impl Into<Vec<usize>>, data: Vec<u8>) -> Result<Self, ParityError> {
        Self::new(shape.into(), TensorData::U8(data))
    }

    fn new(shape: Vec<usize>, data: TensorData) -> Result<Self, ParityError> {
        let elements = element_count(&shape).ok_or_else(|| ParityError::TensorOverflow {
            shape: shape.clone(),
        })?;
        if elements != data.len() {
            return Err(ParityError::TensorLayout {
                shape,
                elements,
                len: data.len(),
                dtype: data.dtype().name().to_string(),
            });
        }
        Ok(Self {
            dtype: data.dtype(),
            shape,
            data,
        })
    }

    /// Element dtype.
    pub fn dtype(&self) -> TensorDtype {
        self.dtype
    }

    /// Row-major shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the tensor holds no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Element payload.
    pub fn data(&self) -> &TensorData {
        &self.data
    }

    /// Binary32 payload, or `None` for another dtype.
    pub fn f32_data(&self) -> Option<&[f32]> {
        match &self.data {
            TensorData::F32(values) => Some(values),
            _ => None,
        }
    }

    /// Signed 64-bit payload, or `None` for another dtype.
    pub fn i64_data(&self) -> Option<&[i64]> {
        match &self.data {
            TensorData::I64(values) => Some(values),
            _ => None,
        }
    }

    /// Unsigned 8-bit payload, or `None` for another dtype.
    pub fn u8_data(&self) -> Option<&[u8]> {
        match &self.data {
            TensorData::U8(values) => Some(values),
            _ => None,
        }
    }

    /// Flat index of the first non-finite binary32 value.
    pub fn first_non_finite(&self) -> Option<usize> {
        self.f32_data()
            .and_then(|values| values.iter().position(|value| !value.is_finite()))
    }

    /// Little-endian bytes in row-major element order, as safetensors stores them.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        match &self.data {
            TensorData::F32(values) => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            TensorData::I64(values) => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            TensorData::U8(values) => values.clone(),
        }
    }

    /// safetensors dtype matching this tensor.
    pub fn safetensors_dtype(&self) -> SafeDtype {
        self.dtype.safetensors()
    }
}

/// Name-keyed collection of tensors.
///
/// Names are held in a [`BTreeMap`] so iteration and reports are deterministic
/// regardless of the order a safetensors header happens to list them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorSet {
    tensors: BTreeMap<String, Tensor>,
}

impl TensorSet {
    /// Empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a tensor, returning any tensor previously stored under `name`.
    pub fn insert(&mut self, name: impl Into<String>, tensor: Tensor) -> Option<Tensor> {
        self.tensors.insert(name.into(), tensor)
    }

    /// Borrow the tensor stored under `name`.
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Remove the tensor stored under `name`.
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.tensors.remove(name)
    }

    /// Tensor names in sorted order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    /// Tensors in sorted name order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Tensor)> + '_ {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the set holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Read a safetensors file produced by a Rust backend or by the exporter.
    pub fn from_safetensors_file(path: &Path) -> Result<Self, ParityError> {
        let bytes = std::fs::read(path).map_err(|source| ParityError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_safetensors_bytes(path, &bytes)
    }

    pub(crate) fn from_safetensors_bytes(path: &Path, bytes: &[u8]) -> Result<Self, ParityError> {
        let parsed =
            SafeTensors::deserialize(bytes).map_err(|source| ParityError::InvalidSafetensors {
                path: path.to_path_buf(),
                detail: source.to_string(),
            })?;
        let mut tensors = BTreeMap::new();
        for (name, view) in parsed.tensors() {
            let dtype = TensorDtype::from_safetensors(view.dtype()).ok_or_else(|| {
                ParityError::UnsupportedDtype {
                    path: path.to_path_buf(),
                    tensor: name.clone(),
                    dtype: view.dtype().to_string(),
                }
            })?;
            let shape = view.shape().to_vec();
            let elements = element_count(&shape).ok_or_else(|| ParityError::TensorOverflow {
                shape: shape.clone(),
            })?;
            let expected_bytes = elements * dtype.size_bytes();
            if view.data().len() != expected_bytes {
                return Err(ParityError::TensorDecode {
                    path: path.to_path_buf(),
                    tensor: name.clone(),
                    detail: format!(
                        "shape {shape:?} implies {expected_bytes} bytes, stored {}",
                        view.data().len()
                    ),
                });
            }
            tensors.insert(name, decode(dtype, shape, view.data()));
        }
        Ok(Self { tensors })
    }
}

fn decode(dtype: TensorDtype, shape: Vec<usize>, bytes: &[u8]) -> Tensor {
    let data = match dtype {
        TensorDtype::F32 => TensorData::F32(
            bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        ),
        TensorDtype::I64 => TensorData::I64(
            bytes
                .chunks_exact(8)
                .map(|chunk| {
                    i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect(),
        ),
        TensorDtype::U8 => TensorData::U8(bytes.to_vec()),
    };
    Tensor { dtype, shape, data }
}
