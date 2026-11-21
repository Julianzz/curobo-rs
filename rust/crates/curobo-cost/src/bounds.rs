// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower and upper bounds of one joint-space quantity.

use crate::error::CostError;

/// Paired lower and upper bounds over a joint dimension.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    lower: Vec<f32>,
    upper: Vec<f32>,
}

impl Bounds {
    /// Build bounds from paired lower and upper values.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::ParameterLength`] for unequal lengths and
    /// [`CostError::Invalid`] for a non-finite pair or `lower > upper`.
    pub fn new(what: &'static str, lower: Vec<f32>, upper: Vec<f32>) -> Result<Self, CostError> {
        if lower.len() != upper.len() {
            return Err(CostError::ParameterLength {
                cost: what,
                what: "bounds",
                expected: lower.len(),
                found: upper.len(),
            });
        }
        for (index, (lower, upper)) in lower.iter().zip(upper.iter()).enumerate() {
            if !lower.is_finite() || !upper.is_finite() {
                return Err(CostError::Invalid {
                    what,
                    detail: format!("bound {index} is not finite"),
                });
            }
            if lower > upper {
                return Err(CostError::Invalid {
                    what,
                    detail: format!("bound {index} has lower {lower} > upper {upper}"),
                });
            }
        }
        Ok(Self { lower, upper })
    }

    /// Build symmetric bounds from per-joint magnitudes.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NegativeParameter`] for a negative magnitude.
    pub fn symmetric(what: &'static str, magnitude: &[f32]) -> Result<Self, CostError> {
        for &value in magnitude {
            if !value.is_finite() || value < 0.0 {
                return Err(CostError::NegativeParameter { what, value });
            }
        }
        Self::new(
            what,
            magnitude.iter().map(|value| -value).collect(),
            magnitude.to_vec(),
        )
    }

    /// Lower bounds, one per joint.
    pub fn lower(&self) -> &[f32] {
        &self.lower
    }

    /// Upper bounds, one per joint.
    pub fn upper(&self) -> &[f32] {
        &self.upper
    }

    /// Number of joints covered.
    pub fn len(&self) -> usize {
        self.lower.len()
    }

    /// Whether the bounds cover no joint.
    pub fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }
}
