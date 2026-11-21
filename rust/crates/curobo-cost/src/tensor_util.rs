// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shape, finiteness, and allocation helpers shared by the cost terms.

use curobo_types::Tensor;

use crate::error::CostError;

/// Check a tensor against an exact shape.
pub(crate) fn check_shape(
    what: &'static str,
    tensor: &Tensor,
    expected: &[usize],
) -> Result<(), CostError> {
    if tensor.shape() != expected {
        return Err(CostError::Shape {
            what,
            expected: expected.to_vec(),
            found: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

/// Check that a tensor contains only finite values.
pub(crate) fn require_finite(what: &'static str, tensor: &Tensor) -> Result<(), CostError> {
    if !tensor.is_finite() {
        return Err(CostError::NonFinite { what });
    }
    Ok(())
}

/// Allocate a zero tensor, mapping the shape failure to [`CostError`].
pub(crate) fn zeros(shape: &[usize]) -> Result<Tensor, CostError> {
    Ok(Tensor::zeros(shape)?)
}

/// Allocate a tensor from flat data, mapping the shape failure to [`CostError`].
pub(crate) fn from_vec(shape: &[usize], data: Vec<f32>) -> Result<Tensor, CostError> {
    Ok(Tensor::new(shape, data)?)
}

/// Validate a per-batch index vector.
pub(crate) fn check_indices(
    what: &'static str,
    indices: &[usize],
    batch: usize,
    rows: usize,
) -> Result<(), CostError> {
    if indices.len() != batch {
        return Err(CostError::Shape {
            what,
            expected: vec![batch],
            found: vec![indices.len()],
        });
    }
    if let Some(index) = indices.iter().find(|index| **index >= rows) {
        return Err(CostError::Invalid {
            what,
            detail: format!("index {index} is outside {rows} rows"),
        });
    }
    Ok(())
}
