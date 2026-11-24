// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line parsing for the corpus fetch binary.

use std::{env, path::PathBuf, process};

use crate::{config::repo_root, corpus::EXPECTED_CORPUS_SIZE, error::BenchmarkError};

use super::Options;

const DEFAULT_REPO: &str = "https://github.com/fishbotics/robometrics.git";

pub(crate) fn parse_args() -> Result<Options, BenchmarkError> {
    let mut args = env::args().skip(1);
    let mut options = Options {
        destination: PathBuf::new(),
        output: repo_root().join("rust/fixtures/bench"),
        repo: DEFAULT_REPO.to_owned(),
        expected: EXPECTED_CORPUS_SIZE,
    };
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--destination" => options.destination = PathBuf::from(required(&mut args, &argument)?),
            "--output" => options.output = PathBuf::from(required(&mut args, &argument)?),
            "--repo" => options.repo = required(&mut args, &argument)?,
            "--expected" => {
                let raw = required(&mut args, &argument)?;
                options.expected =
                    raw.parse::<usize>()
                        .map_err(|error| BenchmarkError::InvalidSetting {
                            key: argument.clone(),
                            reason: error.to_string(),
                        })?;
            }
            "--help" => {
                println!(
                    "fetch-robometrics --destination <new-dir> [--output <dir>] [--repo <url>] [--expected <n>]"
                );
                process::exit(0);
            }
            other => {
                return Err(BenchmarkError::InvalidSetting {
                    key: other.to_owned(),
                    reason: "unknown argument".to_owned(),
                });
            }
        }
    }
    if options.destination.as_os_str().is_empty() {
        return Err(BenchmarkError::InvalidSetting {
            key: "--destination".to_owned(),
            reason: "a non-existing clone directory is required".to_owned(),
        });
    }
    Ok(options)
}

fn required(args: &mut impl Iterator<Item = String>, key: &str) -> Result<String, BenchmarkError> {
    args.next().ok_or_else(|| BenchmarkError::InvalidSetting {
        key: key.to_owned(),
        reason: "a value is required".to_owned(),
    })
}
