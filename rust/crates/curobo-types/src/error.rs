// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while building or manipulating a value type.

use thiserror::Error;

use curobo_core::MathError;

/// A tensor layout does not satisfy the shape contract of its container.
///
/// Every variant names the offending tensor or field so a caller can tell a
/// mismatched derivative from a mismatched timing table without parsing text.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ShapeError {
    /// A tensor has the wrong number of dimensions.
    #[error("{what} must have rank {expected}, got shape {got:?}")]
    Rank {
        /// Name of the offending value.
        what: &'static str,
        /// Required rank.
        expected: usize,
        /// Actual shape.
        got: Vec<usize>,
    },
    /// A tensor is not the required shape.
    #[error("{what} must have shape {expected:?}, got {got:?}")]
    Mismatch {
        /// Name of the offending value.
        what: &'static str,
        /// Required shape.
        expected: Vec<usize>,
        /// Actual shape.
        got: Vec<usize>,
    },
    /// A tensor must end in a fixed number of components.
    #[error("{what} must end in {expected} components, got last dimension {got}")]
    LastDimension {
        /// Name of the offending value.
        what: &'static str,
        /// Required size of the last dimension.
        expected: usize,
        /// Actual size of the last dimension.
        got: usize,
    },
    /// The element buffer length does not match the declared shape.
    #[error("{what} shape {shape:?} requires {required} elements but {elements} were given")]
    ElementCount {
        /// Name of the offending value.
        what: &'static str,
        /// Declared shape.
        shape: Vec<usize>,
        /// Element count implied by `shape`.
        required: usize,
        /// Element count actually supplied.
        elements: usize,
    },
    /// A shape's element count does not fit in `usize`.
    #[error("{what} shape {shape:?} overflows the element count")]
    Overflow {
        /// Name of the offending value.
        what: &'static str,
        /// Declared shape.
        shape: Vec<usize>,
    },
    /// A shape contains a zero-length dimension.
    #[error("{what} has a zero-length dimension in shape {shape:?}")]
    EmptyDimension {
        /// Name of the offending value.
        what: &'static str,
        /// Declared shape.
        shape: Vec<usize>,
    },
    /// A dimension is smaller than the container allows.
    #[error("{what} axis {axis} needs at least {minimum} entries, got {got}")]
    TooSmall {
        /// Name of the offending value.
        what: &'static str,
        /// Axis that is too short.
        axis: usize,
        /// Smallest accepted size.
        minimum: usize,
        /// Actual size.
        got: usize,
    },
    /// An axis was requested on a tensor of lower rank.
    #[error("{what} axis {axis} is out of range for rank {rank}")]
    Axis {
        /// Name of the offending value.
        what: &'static str,
        /// Requested axis.
        axis: usize,
        /// Tensor rank.
        rank: usize,
    },
    /// An index along an axis is out of bounds.
    #[error("{what} index {index} is out of range for axis {axis} of extent {extent}")]
    Index {
        /// Name of the offending value.
        what: &'static str,
        /// Axis the index addresses.
        axis: usize,
        /// Rejected index.
        index: usize,
        /// Axis size.
        extent: usize,
    },
}

/// A joint or tool-frame name is missing, repeated, or unknown.
///
/// Names are part of the contract, not labels: a solver that reorders by name
/// must fail loudly when the requested order cannot be satisfied.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum NameError {
    /// An operation needs joint names but the state carries none.
    #[error("{what} requires joint names but none are set")]
    MissingJointNames {
        /// Operation that needs the names.
        what: &'static str,
    },
    /// The joint-name count does not match the joint dimension.
    #[error("expected {coordinates} joint names for the last dimension, got {names}")]
    JointCount {
        /// Number of names supplied.
        names: usize,
        /// Size of the joint dimension.
        coordinates: usize,
    },
    /// A joint name is the empty string.
    #[error("joint name at index {index} is empty")]
    EmptyJointName {
        /// Position of the empty name.
        index: usize,
    },
    /// A joint name appears more than once.
    #[error("duplicate joint name `{name}`")]
    DuplicateJoint {
        /// Repeated name.
        name: String,
    },
    /// A requested joint name is not present in the state.
    #[error("joint name `{name}` is not present in the state")]
    UnknownJoint {
        /// Missing name.
        name: String,
    },
    /// No tool frames were supplied.
    #[error("tool frames must not be empty")]
    NoToolFrames,
    /// The tool-frame count does not match the link dimension.
    #[error("expected {links} tool frames for the link dimension, got {frames}")]
    ToolFrameCount {
        /// Number of names supplied.
        frames: usize,
        /// Size of the link dimension.
        links: usize,
    },
    /// A tool frame is the empty string.
    #[error("tool frame at index {index} is empty")]
    EmptyToolFrame {
        /// Position of the empty name.
        index: usize,
    },
    /// A tool frame appears more than once.
    #[error("duplicate tool frame `{name}`")]
    DuplicateToolFrame {
        /// Repeated name.
        name: String,
    },
    /// A requested tool frame is not present in the pose.
    #[error("tool frame `{name}` is not present in the pose")]
    UnknownToolFrame {
        /// Missing name.
        name: String,
    },
}

/// Any failure raised while constructing or combining a value type.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum TypeError {
    /// A tensor layout violated its container's shape contract.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// A joint or tool-frame name violated its container's naming contract.
    #[error(transparent)]
    Name(#[from] NameError),
    /// Rotation or transform math rejected non-finite or degenerate input.
    #[error(transparent)]
    Math(#[from] MathError),
    /// A scalar argument was out of range or otherwise unusable.
    #[error("{what}: {detail}")]
    Value {
        /// Name of the offending argument.
        what: &'static str,
        /// Why the argument was rejected.
        detail: String,
    },
}

impl TypeError {
    /// Build a [`TypeError::Value`] from a static field name and detail text.
    pub fn value(what: &'static str, detail: impl Into<String>) -> Self {
        Self::Value {
            what,
            detail: detail.into(),
        }
    }
}
