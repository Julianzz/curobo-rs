// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while configuring or evaluating a cost term.

use curobo_types::TypeError;

/// Failure while validating a cost configuration or one of its inputs.
///
/// `CostError` is `Clone` and `PartialEq` so it can be carried inside the typed
/// trajectory-optimizer and motion-planner errors instead of a rendered string.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum CostError {
    /// A weight entry is negative or not finite.
    #[error("{cost}: weight {value} must be finite and nonnegative")]
    InvalidWeight {
        /// Cost term that rejected the weight.
        cost: &'static str,
        /// Offending weight entry.
        value: f32,
    },
    /// A weight vector does not have the length the term needs.
    #[error("{cost}: weight needs {expected} entries, found {found}")]
    WeightLength {
        /// Cost term that rejected the weight vector.
        cost: &'static str,
        /// Required entry count.
        expected: usize,
        /// Supplied entry count.
        found: usize,
    },
    /// A term-specific parameter vector has the wrong length.
    #[error("{cost}: {what} needs {expected} entries, found {found}")]
    ParameterLength {
        /// Cost term that rejected the parameter.
        cost: &'static str,
        /// Parameter name.
        what: &'static str,
        /// Required entry count.
        expected: usize,
        /// Supplied entry count.
        found: usize,
    },
    /// The cost type name is not one this crate evaluates.
    #[error("unknown cost type `{name}`")]
    UnknownCostType {
        /// Name the caller requested.
        name: String,
    },
    /// A pose or target names a tool frame the cost is not configured with.
    #[error("tool frame `{frame}` is not configured on this cost")]
    MissingToolFrame {
        /// Frame name the input referenced.
        frame: String,
    },
    /// A parameter is negative where the cost requires a nonnegative value.
    #[error("{what} must be nonnegative, found {value}")]
    NegativeParameter {
        /// Parameter name.
        what: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A tensor has the wrong shape for the documented contract.
    #[error("{what} expects shape {expected:?}, found {found:?}")]
    Shape {
        /// Tensor name.
        what: &'static str,
        /// Required shape.
        expected: Vec<usize>,
        /// Supplied shape.
        found: Vec<usize>,
    },
    /// A tensor contains a NaN or an infinity.
    #[error("{what} must contain only finite values")]
    NonFinite {
        /// Tensor name.
        what: &'static str,
    },
    /// A cost or convergence entry produced a NaN or an infinity.
    #[error("`{name}` produced a non-finite value")]
    NonFiniteEntry {
        /// Manager key or field name that produced the value.
        name: String,
    },
    /// A cost with this manager key is already registered.
    #[error("cost `{name}` is already registered")]
    DuplicateCost {
        /// Manager key the caller tried to register twice.
        name: String,
    },
    /// No cost is registered under this manager key.
    #[error("cost `{name}` is not registered")]
    UnknownCost {
        /// Manager key the caller requested.
        name: String,
    },
    /// A scalar argument is outside its documented domain.
    #[error("{what}: {detail}")]
    Invalid {
        /// Argument name.
        what: &'static str,
        /// Why the argument was rejected.
        detail: String,
    },
    /// A registration dump could not be serialized or written.
    #[error("cost registration: {0}")]
    Serialization(String),
    /// A shared value type rejected its input.
    #[error(transparent)]
    Type(#[from] TypeError),
    /// A collision query rejected its scene or spheres.
    #[error("collision query: {0}")]
    Collision(#[from] curobo_collision::SceneError),
}

impl From<curobo_types::ShapeError> for CostError {
    fn from(error: curobo_types::ShapeError) -> Self {
        Self::Type(TypeError::from(error))
    }
}
