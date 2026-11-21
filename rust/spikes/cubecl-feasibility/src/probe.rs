// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

/// A primitive this build cannot run on this backend, named as a value rather
/// than as a panic or a silent skip.
#[derive(Debug, Clone)]
pub struct CapabilityError {
    pub backend: &'static str,
    pub capability: &'static str,
    pub detail: String,
}

impl CapabilityError {
    pub fn new(backend: &'static str, capability: &'static str, detail: impl Into<String>) -> Self {
        Self {
            backend,
            capability,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CapabilityError{{backend={}, capability={}, detail={}}}",
            self.backend, self.capability, self.detail
        )
    }
}

pub enum Failure {
    Unsupported(CapabilityError),
    Failed(String),
}

pub enum Outcome {
    Pass(String),
    Unsupported(CapabilityError),
    Fail(String),
}

pub type Probe = Result<String, Failure>;

pub fn caps(backend: &'static str, capability: &'static str, detail: impl Into<String>) -> Failure {
    Failure::Unsupported(CapabilityError::new(backend, capability, detail))
}

pub fn failed(detail: impl Into<String>) -> Failure {
    Failure::Failed(detail.into())
}
