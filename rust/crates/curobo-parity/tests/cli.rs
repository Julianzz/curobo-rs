// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "support/cli_helpers.rs"]
mod cli_helpers;
#[path = "support/common.rs"]
mod common;

use std::fs;
use std::process::{Command, Output};

use cli_helpers::write_actual_tensors;
use common::{golden_copy, golden_root, perturbation, staged_actuals};
use curobo_parity::GoldenSet;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_curobo-parity"))
}

fn check(selector: &str, root: &std::path::Path) -> Output {
    cli()
        .arg("check")
        .arg("--suite")
        .arg(selector)
        .arg("--manifest")
        .arg(root)
        .output()
        .unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn check_franka_reports_zero_diffs() {
    let root = golden_root();
    let output = check("franka", &root);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("mode: fixture-integrity"), "{text}");
    assert!(text.contains("suite fk_jacobian_franka"), "{text}");
    assert!(
        text.contains("summary: fixtures=1 tensors=8 passed=8 failed=0 diffs=0"),
        "{text}"
    );
    assert!(
        text.contains(
            "blocked suites (5 not evaluated, not passed): ik, mapper, motion_planning, rrt, trajopt"
        ),
        "{text}"
    );
    assert!(text.contains("parity_claimed=false"), "{text}");
    assert!(!text.contains("FAIL"), "{text}");
}

#[test]
fn check_all_json_reports_the_analytical_set() {
    let root = golden_root();
    let output = cli()
        .arg("check")
        .arg("--suite")
        .arg("all")
        .arg("--backend")
        .arg("portable")
        .arg("--manifest")
        .arg(&root)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(report["mode"], "fixture-integrity");
    assert_eq!(report["backend"], "portable");
    assert_eq!(report["multiplier"], 2.0);
    assert_eq!(report["parity_claimed"], false);
    assert_eq!(report["totals"]["fixtures"], 9);
    assert_eq!(report["totals"]["tensors"], 120);
    assert_eq!(report["totals"]["failed"], 0);
    assert_eq!(report["blocked_suites"].as_array().unwrap().len(), 5);
    assert!(
        report["suites"]
            .as_array()
            .unwrap()
            .iter()
            .all(|suite| { suite["status"] == "ready" })
    );
}

#[test]
fn perturbed_actual_exits_1_naming_tensor_and_tolerance() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_root();
    let golden = GoldenSet::open(&root).unwrap();
    let actuals = perturbation(&golden, "fk_jacobian_franka", "joint_lower", 0, 1e-3);
    let path = temp.path().join("fk_jacobian_franka.safetensors");
    write_actual_tensors(&path, actuals.get("fk_jacobian_franka").unwrap());
    let output = cli()
        .arg("check")
        .arg("--suite")
        .arg("franka")
        .arg("--manifest")
        .arg(&root)
        .arg("--actual")
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("mode: parity"), "{text}");
    assert!(text.contains("FAIL joint_lower"), "{text}");
    assert!(text.contains("shape=[7]"), "{text}");
    assert!(
        text.contains("tol(atol=0.00001, rtol=0.00001, x1)"),
        "{text}"
    );
    assert!(text.contains("allowed="), "{text}");
    assert!(text.contains("diffs=1"), "{text}");
    assert!(text.contains("parity_claimed=true"), "{text}");
}

#[test]
fn missing_tensor_exits_1_with_its_name() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_root();
    let golden = GoldenSet::open(&root).unwrap();
    let actuals = staged_actuals(&golden, "fk_jacobian_franka", |tensors| {
        tensors.remove("q");
    });
    let path = temp.path().join("fk_jacobian_franka.safetensors");
    write_actual_tensors(&path, actuals.get("fk_jacobian_franka").unwrap());
    let output = cli()
        .arg("check")
        .arg("--suite")
        .arg("franka")
        .arg("--manifest")
        .arg(&root)
        .arg("--actual")
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("FAIL q"), "{text}");
    assert!(
        text.contains("missing from the actual tensor set"),
        "{text}"
    );
    assert!(
        text.contains("tol(atol=0.00001, rtol=0.00001, x1)"),
        "{text}"
    );
}

#[test]
fn blocked_suite_exits_3_and_never_claims_zero_diffs() {
    let root = golden_root();
    let output = check("ik", &root);
    assert_eq!(output.status.code(), Some(3), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("blocked suites"), "{text}");
    assert!(text.contains("ik:"), "{text}");
    assert!(text.contains("not evaluated, not passed"), "{text}");
    assert!(!text.contains("diffs=0"), "{text}");
    assert!(!text.contains("parity_claimed=true"), "{text}");
}

#[test]
fn corrupted_fixture_exits_2_naming_the_fixture_and_checksum() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    let path = root.join("franka/fk_jacobian.safetensors");
    let mut bytes = fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&path, bytes).unwrap();
    let output = check("franka", &root);
    assert_eq!(output.status.code(), Some(2), "{}", stdout(&output));
    let message = stderr(&output);
    assert!(
        message.contains("checksum mismatch for fixture `fk_jacobian_franka`"),
        "{message}"
    );
}

#[test]
fn usage_errors_exit_2() {
    let root = golden_root();
    let missing_suite = cli().arg("check").output().unwrap();
    assert_eq!(missing_suite.status.code(), Some(2));
    assert!(stderr(&missing_suite).contains("check requires `--suite <name>`"));

    let unknown_selector = check("no_such_suite", &root);
    assert_eq!(unknown_selector.status.code(), Some(2));
    assert!(stderr(&unknown_selector).contains("unknown suite, fixture, or robot selector"));

    let unknown_backend = cli()
        .arg("check")
        .arg("--suite")
        .arg("franka")
        .arg("--backend")
        .arg("tensor-core")
        .arg("--manifest")
        .arg(&root)
        .output()
        .unwrap();
    assert_eq!(unknown_backend.status.code(), Some(2));
    assert!(stderr(&unknown_backend).contains("unknown backend"));

    let multi_fixture_actual = cli()
        .arg("check")
        .arg("--suite")
        .arg("synthetic_mapper")
        .arg("--manifest")
        .arg(&root)
        .arg("--actual")
        .arg("fixtures/golden/analytical/synthetic_icp.safetensors")
        .output()
        .unwrap();
    assert_eq!(multi_fixture_actual.status.code(), Some(2));
    assert!(stderr(&multi_fixture_actual).contains("exactly one fixture"));
}

#[test]
fn list_json_prints_the_suite_table_and_blocked_names() {
    let root = golden_root();
    let output = cli()
        .arg("list")
        .arg("--manifest")
        .arg(&root)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let listing: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(listing["suites"].as_array().unwrap().len(), 11);
    assert_eq!(listing["blocked_suites"].as_array().unwrap().len(), 5);
    assert_eq!(listing["backend_multipliers"]["portable"], 2.0);
    let ready = listing["suites"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|suite| suite["status"] == "ready")
        .count();
    assert_eq!(ready, 6);
}

#[test]
fn actual_dir_compares_every_fixture_in_a_multi_fixture_suite() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_root();
    let golden = GoldenSet::open(&root).unwrap();
    let selection = golden.resolve("synthetic_mapper").unwrap();
    assert_eq!(selection.fixtures.len(), 4);
    for fixture in &selection.fixtures {
        write_actual_tensors(
            &temp.path().join(format!("{}.safetensors", fixture.name)),
            &golden.fixture(&fixture.name).unwrap().tensors,
        );
    }
    let output = cli()
        .arg("check")
        .arg("--suite")
        .arg("synthetic_mapper")
        .arg("--manifest")
        .arg(&root)
        .arg("--actual-dir")
        .arg(temp.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("mode: parity"), "{text}");
    assert!(
        text.contains("summary: fixtures=4 tensors=29 passed=29 failed=0 diffs=0"),
        "{text}"
    );
    assert!(text.contains("parity_claimed=true"), "{text}");
}

#[test]
fn missing_actual_file_exits_2() {
    let root = golden_root();
    let output = cli()
        .arg("check")
        .arg("--suite")
        .arg("franka")
        .arg("--manifest")
        .arg(&root)
        .arg("--actual")
        .arg("/nonexistent/actual.safetensors")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("actual tensor file not found"));
}
#[test]
fn help_and_version_exit_0() {
    let help = cli().arg("--help").output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    let text = stdout(&help);
    assert!(text.contains("Golden parity harness"));
    assert!(text.contains("Exit codes: 0 pass, 1 diff or integrity failure"));
    let version = cli().arg("--version").output().unwrap();
    assert_eq!(version.status.code(), Some(0));
    assert!(stdout(&version).starts_with("curobo-parity 0.1.0"));
    let no_args = cli().output().unwrap();
    assert_eq!(no_args.status.code(), Some(2));
    assert!(stderr(&no_args).contains("no command given"));
}
