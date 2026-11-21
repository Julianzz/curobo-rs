// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures raised while reading robot and task configurations.

use thiserror::Error;

/// A configuration file could not be turned into a typed model.
///
/// Every variant names the file, section, or object that failed so a caller can
/// report a bad config without parsing text. Variants are kept structural
/// (rather than one opaque message) because the loaders distinguish, for
/// example, a duplicate link name from a missing parent when reporting to the
/// user.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ConfigError {
    /// A file could not be read.
    #[error("failed to read {path}: {message}")]
    Io {
        /// Path that was read.
        path: String,
        /// Operating-system error text.
        message: String,
    },
    /// The YAML document is malformed.
    #[error("failed to parse YAML in {path}: {message}")]
    Yaml {
        /// Path of the document, `"<memory>"` for in-memory input.
        path: String,
        /// Parser error text.
        message: String,
    },
    /// The YAML document has no root value.
    #[error("{path} is empty")]
    EmptyDocument {
        /// Path of the document.
        path: String,
    },
    /// The XML document is malformed.
    #[error("failed to parse XML in {path}: {message}")]
    Xml {
        /// Path of the document, `"<memory>"` for in-memory input.
        path: String,
        /// Parser error text.
        message: String,
    },
    /// A required field is absent.
    #[error("missing required field {path}")]
    MissingField {
        /// Dotted path of the field.
        path: String,
    },
    /// A field has the wrong YAML type.
    #[error("field {path} must be {expected}, got {got}")]
    Type {
        /// Dotted path of the field.
        path: String,
        /// Expected YAML type.
        expected: &'static str,
        /// Actual YAML type.
        got: &'static str,
    },
    /// A field carries a value outside its accepted domain.
    #[error("field {path} has invalid value: {message}")]
    InvalidValue {
        /// Dotted path of the field.
        path: String,
        /// Why the value is rejected.
        message: String,
    },
    /// A mapping contains a key the schema does not define.
    #[error("unknown key {key} at {path}")]
    UnknownKey {
        /// Dotted path of the containing mapping.
        path: String,
        /// Rejected key.
        key: String,
    },
    /// Two links share a name.
    #[error("duplicate link name {link}")]
    DuplicateLink {
        /// Repeated link name.
        link: String,
    },
    /// Two joints share a name.
    #[error("duplicate joint name {joint}")]
    DuplicateJoint {
        /// Repeated joint name.
        joint: String,
    },
    /// A joint points at a link that is not declared.
    #[error("joint {joint} references link {link} that is not declared")]
    MissingLink {
        /// Joint that references the link.
        joint: String,
        /// Undeclared link.
        link: String,
    },
    /// Two joints claim the same child link.
    #[error("link {link} has two parent joints: {first} and {second}")]
    MultipleParents {
        /// Link with two parents.
        link: String,
        /// First parent joint encountered.
        first: String,
        /// Second parent joint encountered.
        second: String,
    },
    /// Every link has a parent, so the joint graph has no root.
    #[error("kinematic tree has no root link, so it must contain a cycle")]
    MissingRoot,
    /// More than one link has no parent.
    #[error("kinematic tree has multiple root links: {roots:?}")]
    MultipleRoots {
        /// Parentless links.
        roots: Vec<String>,
    },
    /// The joint graph contains a cycle.
    #[error("kinematic tree contains a cycle at link {link}")]
    CyclicTree {
        /// Link where the cycle was detected.
        link: String,
    },
    /// A joint uses a type the cuRobo kinematics model cannot represent.
    #[error("joint {joint} has unsupported type {kind}")]
    InvalidJointType {
        /// Joint name.
        joint: String,
        /// Declared URDF type.
        kind: String,
    },
    /// A revolute or prismatic joint has an axis that is not aligned with a
    /// single coordinate axis.
    #[error("joint {joint} has axis [{x}, {y}, {z}] that is not aligned with one axis")]
    InvalidJointAxis {
        /// Joint name.
        joint: String,
        /// Axis x component.
        x: f32,
        /// Axis y component.
        y: f32,
        /// Axis z component.
        z: f32,
    },
    /// A revolute or prismatic joint has no `<limit>` element.
    #[error("joint {joint} of type {kind} requires a <limit> element")]
    MissingJointLimit {
        /// Joint name.
        joint: String,
        /// Declared URDF type.
        kind: String,
    },
    /// Two parallel arrays that must describe the same joints have different
    /// lengths.
    #[error("{what} has {got} entries but {expected_name} has {expected}")]
    LengthMismatch {
        /// Name of the array that is wrong.
        what: &'static str,
        /// Name of the array it must match.
        expected_name: &'static str,
        /// Required length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// A configuration references a joint that the kinematic tree does not
    /// contain.
    #[error("{what} references unknown joint {joint}")]
    UnknownJoint {
        /// Section that references the joint.
        what: &'static str,
        /// Joint name.
        joint: String,
    },
    /// A task config names a solver that is not in the optimizer registry.
    #[error("unsupported solver type {solver_type}")]
    UnsupportedSolver {
        /// Solver type from the config.
        solver_type: String,
    },
    /// A task config asks for a solver whose settings are not modeled.
    #[error("task config for solver {solver_type} is not modeled")]
    UnmodeledSolver {
        /// Solver type from the config.
        solver_type: String,
    },
}
