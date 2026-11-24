// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Criterion entry point that always emits a machine-readable report.

use std::process;

use curobo_bench::{
    config::BenchmarkConfig,
    error::BenchmarkError,
    report::{self, GateStatus},
    runner,
};

fn main() {
    let config = match BenchmarkConfig::from_env() {
        Ok(value) => value,
        Err(error) => finish_with_error(BenchmarkConfig::fallback(), error),
    };
    match runner::run(&config) {
        Ok(performance) => {
            if let Err(error) = report::write(config.error_report_path(), &performance) {
                eprintln!("cannot write benchmark report: {error}");
                process::exit(2);
            }
            println!("report: {}", config.error_report_path().display());
            for gate in &performance.gates {
                println!("{}: {:?} - {}", gate.name, gate.status, gate.reason);
            }
            if performance.status != GateStatus::Pass {
                process::exit(2);
            }
        }
        Err(error) => finish_with_error(config, error),
    }
}

fn finish_with_error(config: BenchmarkConfig, error: BenchmarkError) -> ! {
    let performance = report::error_report(&config, &error);
    if let Err(write_error) = report::write(config.error_report_path(), &performance) {
        eprintln!("cannot write blocked benchmark report: {write_error}");
    }
    eprintln!("benchmark blocked: {error}");
    process::exit(2);
}
