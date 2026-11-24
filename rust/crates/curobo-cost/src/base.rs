// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared weight, output, and gradient contract of every cost term.

use curobo_types::Tensor;

use crate::error::CostError;

/// Common configuration of a cost term: its weights and output flags.
#[derive(Clone, Debug, PartialEq)]
pub struct BaseCostCfg {
    /// One weight per additive component of the term.
    pub weight: Vec<f32>,
    /// Emit cuRobo's binary collision encoding instead of a distance.
    pub convert_to_binary: bool,
    /// Scale the stored gradient by the incoming output cotangent.
    pub use_grad_input: bool,
}

impl BaseCostCfg {
    /// Validate `weight` as finite and nonnegative.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::InvalidWeight`] for a negative or non-finite entry.
    pub fn new(cost: &'static str, weight: &[f32]) -> Result<Self, CostError> {
        validate_weight(cost, weight)?;
        Ok(Self {
            weight: weight.to_vec(),
            convert_to_binary: false,
            use_grad_input: false,
        })
    }

    /// Set the binary-collision output flag.
    pub fn with_convert_to_binary(mut self, value: bool) -> Self {
        self.convert_to_binary = value;
        self
    }

    /// Set the incoming-cotangent flag.
    pub fn with_use_grad_input(mut self, value: bool) -> Self {
        self.use_grad_input = value;
        self
    }

    /// Whether any component has a nonzero weight.
    pub fn is_enabled(&self) -> bool {
        self.weight.iter().any(|weight| *weight != 0.0)
    }

    /// Validate the weight length and every entry.
    ///
    /// # Errors
    ///
    /// Returns CostError::WeightLength for the wrong entry count and
    /// CostError::InvalidWeight for a negative or non-finite entry.
    pub fn validate(&self, cost: &'static str, expected: usize) -> Result<(), CostError> {
        if self.weight.len() != expected {
            return Err(CostError::WeightLength {
                cost,
                expected,
                found: self.weight.len(),
            });
        }
        validate_weight(cost, &self.weight)
    }
}

/// Validate a weight vector as finite and nonnegative.
pub(crate) fn validate_weight(cost: &'static str, weight: &[f32]) -> Result<(), CostError> {
    for &value in weight {
        if !value.is_finite() || value < 0.0 {
            return Err(CostError::InvalidWeight { cost, value });
        }
    }
    Ok(())
}

/// Validate a term parameter vector as finite and nonnegative.
pub(crate) fn validate_nonnegative(what: &'static str, values: &[f32]) -> Result<(), CostError> {
    for &value in values {
        if !value.is_finite() || value < 0.0 {
            return Err(CostError::NegativeParameter { what, value });
        }
    }
    Ok(())
}

/// First-order derivatives of a cost with respect to its inputs.
///
/// Each field is present only when the term depends on that input; absent
/// tensors are not zero-filled so a consumer can never mistake an unconnected
/// variable for a connected one with a zero derivative.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CostGradient {
    /// Joint position, `[batch, horizon, dof]`.
    pub position: Option<Tensor>,
    /// Joint velocity, `[batch, horizon, dof]`.
    pub velocity: Option<Tensor>,
    /// Joint acceleration, `[batch, horizon, dof]`.
    pub acceleration: Option<Tensor>,
    /// Joint jerk, `[batch, horizon, dof]`.
    pub jerk: Option<Tensor>,
    /// Joint torque, `[batch, horizon, dof]`.
    pub torque: Option<Tensor>,
    /// Tool position, `[batch, horizon, links, 3]`.
    pub tool_position: Option<Tensor>,
    /// Tool quaternion cotangent in `wxyz` order, `[batch, horizon, links, 4]`.
    pub tool_quaternion: Option<Tensor>,
    /// Sphere center and radius, `[batch, horizon, spheres, 4]`.
    pub spheres: Option<Tensor>,
    /// Planar center of mass, `[batch, horizon, 2]`.
    pub center_of_mass: Option<Tensor>,
}

impl CostGradient {
    /// Whether every present tensor contains only finite values.
    pub fn is_finite(&self) -> bool {
        let tensors = [
            &self.position,
            &self.velocity,
            &self.acceleration,
            &self.jerk,
            &self.torque,
            &self.tool_position,
            &self.tool_quaternion,
            &self.spheres,
            &self.center_of_mass,
        ];
        tensors
            .into_iter()
            .all(|tensor| tensor.as_ref().is_none_or(Tensor::is_finite))
    }
}

/// Value and first-order derivatives of one cost evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CostOutput {
    /// Per-state cost, `[batch, horizon]`.
    pub value: Tensor,
    /// Derivatives with respect to the term's inputs.
    pub gradient: CostGradient,
}

impl CostOutput {
    /// Pair a value with its derivatives.
    pub fn new(value: Tensor, gradient: CostGradient) -> Self {
        Self { value, gradient }
    }

    /// Allocate a zero-filled value tensor and sphere gradient.
    pub fn zeros(value_shape: &[usize], spheres_shape: &[usize]) -> Result<Self, CostError> {
        Ok(Self {
            value: Tensor::zeros(value_shape)?,
            gradient: CostGradient {
                spheres: Some(Tensor::zeros(spheres_shape)?),
                ..CostGradient::default()
            },
        })
    }

    /// Allocate a zero-filled c-space value and its joint derivatives.
    pub fn zeros_position(shape: &[usize]) -> Result<Self, CostError> {
        Ok(Self {
            value: Tensor::zeros(&shape[..2])?,
            gradient: CostGradient {
                position: Some(Tensor::zeros(shape)?),
                torque: Some(Tensor::zeros(shape)?),
                ..CostGradient::default()
            },
        })
    }

    /// Apply cuRobo's binary collision encoding to the value.
    ///
    /// Collision terms clamp to one and then add one to every positive entry,
    /// which keeps a penetrating state distinguishable from a near-miss.
    pub fn into_binary(mut self) -> Self {
        let data = self.value.data_mut();
        for value in data.iter_mut() {
            *value = value.min(1.0);
            if *value > 0.0 {
                *value += 1.0;
            }
        }
        self
    }
}

/// Metadata every cost term exposes to a registration dump.
pub trait CostTerm {
    /// Canonical cost name, matching the Python cost manager key.
    fn name(&self) -> &'static str;
    /// Configured weight vector before any manager-side scaling.
    fn weight(&self) -> &[f32];
    /// Activation distance vector; empty when the term has none.
    fn activation_distance(&self) -> &[f32] {
        &[]
    }
    /// Whether any weight component is nonzero.
    fn is_enabled(&self) -> bool {
        self.weight().iter().any(|weight| *weight != 0.0)
    }
}
