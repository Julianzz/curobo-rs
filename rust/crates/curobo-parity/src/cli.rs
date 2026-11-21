// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line front end.
//!
//! `curobo-parity check --suite <name>` compares actual tensors to the stored
//! fixtures, or, when no `--actual`/`--actual-dir` is given, verifies the
//! fixtures themselves. `curobo-parity list` prints the suite table. Blocked
//! oracle suites are always named and never reported as passes.
//!
//! Exit codes: `0` pass, `1` diff or fixture-integrity failure, `2` usage or
//! load failure, `3` the selector matched only blocked suites.

use std::ffi::OsString;
use std::path::PathBuf;

use serde::Serialize;
use serde_json::json;

use crate::compare::{Backend, CheckReport};
use crate::error::ParityError;
use crate::harness::{FixtureActuals, GoldenSet, Selection};
use crate::manifest::MANIFEST_FILE;
use crate::tensor::TensorSet;

const COMPARISON_RULE: &str = "abs(actual - expected) <= multiplier * (atol + rtol * abs(expected)); NaN/Inf mismatch; integers compare exactly";

const USAGE: &str = "usage: curobo-parity check --suite <name> [--backend cpu|cuda|portable] [--manifest <dir>] [--actual <file>|--actual-dir <dir>] [--json]\n       curobo-parity list [--manifest <dir>] [--json]";

const HELP: &str = concat!(
    "curobo-parity ",
    env!("CARGO_PKG_VERSION"),
    "\nGolden parity harness for the cuRobo Rust port.\n\n",
    "USAGE:\n",
    "  curobo-parity check --suite <name> [options]\n",
    "  curobo-parity list [options]\n\n",
    "OPTIONS:\n",
    "  --suite <name>       Suite name, fixture name, robot name (`franka`), or `all`.\n",
    "  --backend <name>     cpu (default), cuda, or portable. The manifest supplies\n",
    "                       the tolerance multiplier (cpu 1x, cuda 1x, portable 2x).\n",
    "  --manifest <dir>     Directory holding manifest.json. Default: the first of\n",
    "                       $CUROBO_GOLDEN_DIR, ./fixtures/golden, ./rust/fixtures/golden,\n",
    "                       or the same paths under any parent of the working directory.\n",
    "  --actual <file>      safetensors file with actual Rust tensors; requires a\n",
    "                       selector that resolves to exactly one fixture.\n",
    "  --actual-dir <dir>   Directory of <fixture>.safetensors actual outputs.\n",
    "  --json               Print the machine-readable report.\n",
    "  -h, --help           Print this help.\n",
    "  -V, --version        Print the version.\n\n",
    "Without --actual or --actual-dir, `check` verifies the fixtures themselves\n",
    "(checksums, dtypes, shapes, stored values) and reports parity_claimed=false.\n\n",
    "Blocked Python-oracle suites are named in every report and are never passes.\n",
    "Exit codes: 0 pass, 1 diff or integrity failure, 2 usage/load failure,\n",
    "3 the selector matched only blocked suites.\n",
);

enum Command {
    Help,
    Version,
    Check(Options),
    List(Options),
}

#[derive(Default)]
struct Options {
    suite: Option<String>,
    backend: Option<Backend>,
    manifest: Option<PathBuf>,
    actual: Option<PathBuf>,
    actual_dir: Option<PathBuf>,
    json: bool,
}

/// Run the CLI over `args` (without the program name) and return its exit code.
pub fn run<I>(args: I) -> i32
where
    I: IntoIterator<Item = OsString>,
{
    match parse(args) {
        Ok(Command::Help) => {
            print!("{HELP}");
            0
        }
        Ok(Command::Version) => {
            println!("curobo-parity {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Ok(Command::Check(options)) => finish(execute_check(options)),
        Ok(Command::List(options)) => finish(execute_list(options)),
        Err(error) => {
            report_error(&error);
            2
        }
    }
}

fn finish(result: Result<i32, ParityError>) -> i32 {
    match result {
        Ok(code) => code,
        Err(error) => {
            report_error(&error);
            2
        }
    }
}

fn report_error(error: &ParityError) {
    eprintln!("error: {error}");
    if error.is_usage() {
        eprintln!("{USAGE}");
    }
}

fn parse<I>(args: I) -> Result<Command, ParityError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut args: Vec<String> = args
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    if args.is_empty() {
        return Err(ParityError::Usage {
            detail: "no command given".to_string(),
        });
    }
    let command = args.remove(0);
    if command == "-h"
        || command == "--help"
        || args.iter().any(|arg| arg == "-h" || arg == "--help")
    {
        return Ok(Command::Help);
    }
    if command == "-V" || command == "--version" {
        return Ok(Command::Version);
    }
    let is_check = match command.as_str() {
        "check" => true,
        "list" => false,
        other => {
            return Err(ParityError::Usage {
                detail: format!("unknown command `{other}`"),
            });
        }
    };
    let mut options = Options::default();
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = |index: &mut usize, flag: &str| -> Result<PathBuf, ParityError> {
            *index += 1;
            args.get(*index)
                .map(PathBuf::from)
                .ok_or_else(|| ParityError::Usage {
                    detail: format!("`{flag}` requires a value"),
                })
        };
        match flag {
            "--suite" => {
                index += 1;
                options.suite =
                    Some(args.get(index).cloned().ok_or_else(|| ParityError::Usage {
                        detail: "`--suite` requires a value".to_string(),
                    })?);
            }
            "--backend" => {
                index += 1;
                let raw = args.get(index).ok_or_else(|| ParityError::Usage {
                    detail: "`--backend` requires a value".to_string(),
                })?;
                options.backend = Some(Backend::parse(raw).ok_or_else(|| ParityError::Usage {
                    detail: format!("unknown backend `{raw}`; expected cpu, cuda, or portable"),
                })?);
            }
            "--manifest" => options.manifest = Some(value(&mut index, flag)?),
            "--actual" => options.actual = Some(value(&mut index, flag)?),
            "--actual-dir" => options.actual_dir = Some(value(&mut index, flag)?),
            "--json" => options.json = true,
            "-V" | "--version" => return Ok(Command::Version),
            other => {
                return Err(ParityError::Usage {
                    detail: format!("unknown option `{other}`"),
                });
            }
        }
        index += 1;
    }
    if is_check {
        if options.suite.is_none() {
            return Err(ParityError::Usage {
                detail: "check requires `--suite <name>`".to_string(),
            });
        }
        Ok(Command::Check(options))
    } else {
        if options.suite.is_some() {
            return Err(ParityError::Usage {
                detail: "`--suite` is only valid with `check`".to_string(),
            });
        }
        if options.actual.is_some() || options.actual_dir.is_some() {
            return Err(ParityError::Usage {
                detail: "`--actual`/`--actual-dir` are only valid with `check`".to_string(),
            });
        }
        if options.backend.is_some() {
            return Err(ParityError::Usage {
                detail: "`--backend` is only valid with `check`".to_string(),
            });
        }
        Ok(Command::List(options))
    }
}

fn execute_check(options: Options) -> Result<i32, ParityError> {
    let selector = options.suite.as_deref().ok_or_else(|| ParityError::Usage {
        detail: "check requires `--suite <name>`".to_string(),
    })?;
    let golden = GoldenSet::open(manifest_root(&options)?)?;
    let selection = golden.resolve(selector)?;
    if selection.is_blocked_only() {
        print_blocked(&selection, options.json)?;
        return Ok(3);
    }
    let backend = options.backend.unwrap_or(Backend::Cpu);
    let actuals = load_actuals(&options, &selection)?;
    let report = match &actuals {
        Some(actuals) => golden.check_against(&selection.selector, backend, actuals)?,
        None => golden.check(&selection.selector, backend)?,
    };
    print_report(&report, options.json)?;
    Ok(if report.passed() { 0 } else { 1 })
}

fn execute_list(options: Options) -> Result<i32, ParityError> {
    let golden = GoldenSet::open(manifest_root(&options)?)?;
    let manifest = golden.manifest();
    if options.json {
        let payload = json!({
            "manifest": golden.manifest_path().display().to_string(),
            "schema_version": manifest.schema_version,
            "kind": manifest.kind,
            "robot": manifest.robot,
            "seed": manifest.seed,
            "fixture_digest": manifest.fixture_digest,
            "backend_multipliers": manifest.backend_multipliers,
            "blocked_suites": manifest.blocked_suites,
            "suites": manifest
                .suites
                .iter()
                .map(|suite| json!({
                    "name": suite.name,
                    "kind": suite.kind,
                    "status": suite.status,
                    "fixtures": suite.fixtures,
                    "reason": suite.reason,
                }))
                .collect::<Vec<_>>(),
            "fixtures": manifest
                .fixtures
                .iter()
                .map(|fixture| json!({
                    "name": fixture.name,
                    "suite": fixture.suite,
                    "path": fixture.path,
                    "tensors": fixture.tensors.len(),
                    "atol": fixture.tolerance.atol,
                    "rtol": fixture.tolerance.rtol,
                }))
                .collect::<Vec<_>>(),
        });
        print_json(&payload)?;
        return Ok(0);
    }
    println!("curobo-parity list");
    println!(
        "manifest: {} (schema {}, robot {}, seed {})",
        golden.manifest_path().display(),
        manifest.schema_version,
        manifest.robot,
        manifest.seed
    );
    println!("fixture_digest: {}", manifest.fixture_digest);
    let multipliers: Vec<String> = Backend::ALL
        .iter()
        .map(|backend| format!("{backend}={}", manifest.backend_multipliers[backend.name()]))
        .collect();
    println!("backend multipliers: {}", multipliers.join(", "));
    for suite in &manifest.suites {
        let fixtures = if suite.fixtures.is_empty() {
            "-".to_string()
        } else {
            suite.fixtures.join(",")
        };
        println!(
            "suite {:<20} status={:<7} kind={:<13} fixtures={}",
            suite.name, suite.status, suite.kind, fixtures
        );
        if let Some(reason) = &suite.reason {
            println!("  reason: {reason}");
        }
    }
    Ok(0)
}

fn manifest_root(options: &Options) -> Result<PathBuf, ParityError> {
    if let Some(path) = &options.manifest {
        return Ok(path.clone());
    }
    if let Some(dir) = std::env::var_os("CUROBO_GOLDEN_DIR") {
        let candidate = PathBuf::from(dir);
        if candidate.join(MANIFEST_FILE).is_file() {
            return Ok(candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            for relative in ["fixtures/golden", "rust/fixtures/golden"] {
                let candidate = ancestor.join(relative);
                if candidate.join(MANIFEST_FILE).is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Err(ParityError::Usage {
        detail: "golden manifest not found; pass `--manifest <dir>` or set CUROBO_GOLDEN_DIR"
            .to_string(),
    })
}

fn load_actuals(
    options: &Options,
    selection: &Selection<'_>,
) -> Result<Option<FixtureActuals>, ParityError> {
    match (&options.actual, &options.actual_dir) {
        (None, None) => Ok(None),
        (Some(_), Some(_)) => Err(ParityError::Usage {
            detail: "use either `--actual` or `--actual-dir`, not both".to_string(),
        }),
        (Some(file), None) => {
            if selection.fixtures.len() != 1 {
                return Err(ParityError::Usage {
                    detail: format!(
                        "`--actual` needs a selector with exactly one fixture; `{}` matched {}",
                        selection.selector,
                        selection.fixtures.len()
                    ),
                });
            }
            if !file.is_file() {
                return Err(ParityError::MissingActualFile { path: file.clone() });
            }
            let mut actuals = FixtureActuals::new();
            actuals.insert(
                selection.fixtures[0].name.clone(),
                TensorSet::from_safetensors_file(file)?,
            );
            Ok(Some(actuals))
        }
        (None, Some(dir)) => {
            let mut actuals = FixtureActuals::new();
            for fixture in &selection.fixtures {
                let path = dir.join(format!("{}.safetensors", fixture.name));
                if !path.is_file() {
                    return Err(ParityError::MissingActualFile { path });
                }
                actuals.insert(
                    fixture.name.clone(),
                    TensorSet::from_safetensors_file(&path)?,
                );
            }
            Ok(Some(actuals))
        }
    }
}

fn print_report(report: &CheckReport, as_json: bool) -> Result<(), ParityError> {
    if as_json {
        print_json(report)
    } else {
        print!("{}", report.render_text());
        Ok(())
    }
}

fn print_blocked(selection: &Selection<'_>, as_json: bool) -> Result<(), ParityError> {
    if as_json {
        let payload = json!({
            "status": "blocked",
            "selector": selection.selector,
            "evaluated": false,
            "suites": selection
                .blocked
                .iter()
                .map(|suite| json!({
                    "name": suite.name,
                    "kind": suite.kind,
                    "reason": suite.reason,
                    "requires": suite.requires,
                }))
                .collect::<Vec<_>>(),
        });
        return print_json(&payload);
    }
    println!("curobo-parity check --suite {}", selection.selector);
    println!(
        "blocked suites ({} named, not evaluated, not passed):",
        selection.blocked.len()
    );
    for suite in &selection.blocked {
        println!(
            "  {}: {}",
            suite.name,
            suite.reason.as_deref().unwrap_or("no reason recorded")
        );
        if !suite.requires.is_empty() {
            println!("    requires: {}", suite.requires.join(", "));
        }
    }
    println!("comparison rule: {COMPARISON_RULE}");
    println!("diffs: not measured (blocked suite has no fixture)");
    Ok(())
}

fn print_json<T: Serialize>(value: &T) -> Result<(), ParityError> {
    let text = serde_json::to_string_pretty(value).map_err(|error| ParityError::Json {
        detail: error.to_string(),
    })?;
    println!("{text}");
    Ok(())
}
