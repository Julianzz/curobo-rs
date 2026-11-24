// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for the public viewer data and USDA contract.

use std::path::Path;

use thiserror::Error;

/// Errors produced while building viewer data or reading/writing USDA scenes.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ViewerError {
    /// The robot name is required by the viewer data contract.
    #[error("robot name must not be empty")]
    EmptyRobotName,
    /// A robot link or scene mesh referenced a missing path.
    #[error("mesh path is missing for {link}: {path}")]
    MissingMesh {
        /// Name of the prim that referenced the mesh.
        link: String,
        /// Path supplied by the caller.
        path: String,
    },
    /// The USDA file could not be written.
    #[error("failed to write USDA to {path}: {message}")]
    Io {
        /// Output path supplied by the caller.
        path: String,
        /// Operating-system error text.
        message: String,
    },
    /// A value violated the viewer data contract.
    #[error("invalid {what}: {detail}")]
    Invalid {
        /// Name of the offending field.
        what: &'static str,
        /// Why the value was rejected.
        detail: String,
    },
    /// A USDA document did not match the writer's schema.
    #[error("invalid USDA at line {line}: {detail}")]
    Parse {
        /// One-based line number in the USDA document.
        line: usize,
        /// Why the document was rejected.
        detail: String,
    },
}

impl ViewerError {
    pub(crate) fn invalid(what: &'static str, detail: impl Into<String>) -> Self {
        Self::Invalid {
            what,
            detail: detail.into(),
        }
    }

    pub(crate) fn io(path: &Path, message: impl Into<String>) -> Self {
        Self::Io {
            path: path.to_string_lossy().into_owned(),
            message: message.into(),
        }
    }

    pub(crate) fn parse(line: usize, detail: impl Into<String>) -> Self {
        Self::Parse {
            line,
            detail: detail.into(),
        }
    }
}
