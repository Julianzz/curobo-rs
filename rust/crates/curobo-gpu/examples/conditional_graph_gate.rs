// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::ExitCode;

use curobo_gpu::{
    BackendKind, conditional_graph_gate_report, require_conditional_graph_capability,
};

fn main() -> ExitCode {
    let backend = BackendKind::NativeCpu;
    println!(
        "conditional_graph_gate: {}",
        conditional_graph_gate_report(backend, None)
    );
    match require_conditional_graph_capability(backend) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("conditional_graph_gate: {error}");
            ExitCode::from(2)
        }
    }
}
