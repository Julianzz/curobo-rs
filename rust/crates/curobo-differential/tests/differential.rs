// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full Rust ↔ C++ differential matrix.
//!
//! Run from `rust/`:
//!
//! ```text
//! cargo test -p curobo-differential --test differential -- --nocapture
//! ```
//!
//! The test always checks the committed analytical baseline. Live C++ cases are
//! only measured when `CUROBO_DIFF_CPP_ORACLE` points at the executable built
//! from `cpp_runtime/differential`; otherwise they are reported as blocked with
//! the reason recorded in the report. No blocked case is counted as a pass.

use std::path::PathBuf;

use curobo_differential::rust_cases::rust_output;
use curobo_differential::{
    CaseReport, CaseStatus, Matrix, MatrixReport, NativeOracle, OracleKind, compare_tensors,
    default_matrix_path, repo_root, worst_error,
};
use curobo_parity::TensorSet;

fn report_path() -> PathBuf {
    std::env::var_os("CUROBO_DIFF_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("rust/target/differential-report.json"))
}

fn fixture_path(fixture: &str) -> PathBuf {
    repo_root()
        .join("rust/fixtures/golden")
        .join(match fixture {
            "se3_quaternion" | "primitive_sdf" | "bspline_basis" | "lbfgs_rosenbrock"
            | "synthetic_tsdf" => format!("analytical/{fixture}.safetensors"),
            "fk_jacobian_franka" => "franka/fk_jacobian.safetensors".to_owned(),
            other => format!("franka/{other}.safetensors"),
        })
}

fn expected_subset(fixture: &str, actual: &TensorSet) -> TensorSet {
    let path = fixture_path(fixture);
    let full = TensorSet::from_safetensors_file(&path)
        .unwrap_or_else(|error| panic!("fixture {} loads: {error}", path.display()));
    let mut subset = TensorSet::new();
    for name in actual.names() {
        let tensor = full
            .get(name)
            .unwrap_or_else(|| panic!("fixture {} has tensor `{name}`", path.display()));
        subset.insert(name, tensor.clone());
    }
    subset
}

/// Write the shared numeric inputs for native cases so both runtimes solve
/// exactly the same problem. The Franka FK fixture carries the joint states.
fn write_native_inputs(path: &PathBuf) {
    let fixture = fixture_path("fk_jacobian_franka");
    let set = TensorSet::from_safetensors_file(&fixture)
        .unwrap_or_else(|error| panic!("fixture {} loads: {error}", fixture.display()));
    let q = set
        .get("q")
        .and_then(curobo_parity::Tensor::f32_data)
        .expect("the FK fixture has the joint states");
    let value = serde_json::json!({ "q": q });
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("input directory is created");
    }
    std::fs::write(path, value.to_string()).expect("native inputs are written");
}

fn golden_case(
    spec: &curobo_differential::CaseSpec,
    id: &str,
    fixture: &str,
    atol: f32,
    rtol: f32,
    module: &str,
) -> CaseReport {
    let actual = rust_output(id).unwrap_or_else(|error| panic!("Rust case `{id}`: {error}"));
    let expected = expected_subset(fixture, &actual);
    let tensors = compare_tensors(&expected, &actual, atol, rtol, 1.0);
    let failed = tensors
        .iter()
        .any(|report| !curobo_parity::TensorReport::passed(report));
    CaseReport {
        id: id.to_owned(),
        spec: spec.clone(),
        module: module.to_owned(),
        oracle: OracleKind::Golden,
        status: if failed {
            CaseStatus::Fail
        } else {
            CaseStatus::Pass
        },
        max_abs_error: worst_error(&tensors),
        tensors,
        detail: format!(
            "compared {} tensors with the committed golden fixture",
            expected.len()
        ),
    }
}

fn native_case(
    spec: &curobo_differential::CaseSpec,
    oracle: &NativeOracle,
    outputs: &[curobo_differential::NativeOutput],
    runtime_block: Option<&str>,
) -> CaseReport {
    let id = spec.id.as_str();
    let module = spec.module.as_str();
    let atol = spec.atol;
    let rtol = spec.rtol;
    let unavailable = match oracle {
        NativeOracle::Unavailable { reason } => Some(reason.clone()),
        NativeOracle::Available { .. } => runtime_block.map(ToOwned::to_owned),
    };
    if let Some(reason) = unavailable {
        return CaseReport {
            id: id.to_owned(),
            spec: spec.clone(),
            module: module.to_owned(),
            oracle: OracleKind::NativeCpp,
            status: CaseStatus::Blocked,
            tensors: Vec::new(),
            max_abs_error: None,
            detail: reason,
        };
    }
    let Some(native) = outputs.iter().find(|output| output.id == id) else {
        return CaseReport {
            id: id.to_owned(),
            spec: spec.clone(),
            module: module.to_owned(),
            oracle: OracleKind::NativeCpp,
            status: CaseStatus::Blocked,
            tensors: Vec::new(),
            max_abs_error: None,
            detail: format!("oracle did not return case `{id}`"),
        };
    };
    let expected = native
        .tensor_set()
        .unwrap_or_else(|error| panic!("native case `{id}` payload: {error}"));
    let actual = rust_output(id).unwrap_or_else(|error| panic!("Rust case `{id}`: {error}"));
    let tensors = compare_tensors(&expected, &actual, atol, rtol, 1.0);
    let failed = tensors
        .iter()
        .any(|report| !curobo_parity::TensorReport::passed(report));
    CaseReport {
        id: id.to_owned(),
        spec: spec.clone(),
        module: module.to_owned(),
        oracle: OracleKind::NativeCpp,
        status: if failed {
            CaseStatus::Fail
        } else {
            CaseStatus::Pass
        },
        max_abs_error: worst_error(&tensors),
        tensors,
        detail: format!(
            "compared {} tensors against the live C++ runtime",
            expected.len()
        ),
    }
}

#[test]
fn differential_matrix_runs_and_reports_every_case() {
    let matrix_path = default_matrix_path();
    let matrix = Matrix::load(&matrix_path)
        .unwrap_or_else(|error| panic!("matrix {} is valid: {error}", matrix_path.display()));

    let oracle = NativeOracle::discover();
    let evidence = report_path().with_file_name("native-oracle-evidence.txt");
    oracle
        .write_evidence(&evidence)
        .unwrap_or_else(|error| panic!("native oracle evidence is written: {error}"));

    let native_ids: Vec<String> = matrix
        .cases
        .iter()
        .filter(|case| case.oracle == OracleKind::NativeCpp)
        .map(|case| case.id.clone())
        .collect();
    let inputs_path = report_path().with_file_name("differential-inputs.json");
    write_native_inputs(&inputs_path);
    let mut runtime_block: Option<String> = None;
    let native_outputs = if native_ids.is_empty() {
        Vec::new()
    } else {
        match oracle.run(&native_ids, Some(&inputs_path)) {
            Ok(Ok(outputs)) => outputs,
            Ok(Err(reason)) => {
                // The oracle is present but cannot run on this host. Keep the
                // reason so every native case can report it verbatim.
                runtime_block = Some(reason);
                Vec::new()
            }
            Err(error) => panic!("native oracle protocol: {error}"),
        }
    };

    let mut case_reports = Vec::new();
    for case in &matrix.cases {
        let report = match case.oracle {
            OracleKind::Golden => {
                let fixture = case.fixture.as_deref().expect("matrix validation");
                golden_case(case, &case.id, fixture, case.atol, case.rtol, &case.module)
            }
            OracleKind::NativeCpp => {
                native_case(case, &oracle, &native_outputs, runtime_block.as_deref())
            }
            OracleKind::Delegated => {
                let rust_test = case.rust_test.as_deref().expect("matrix validation");
                let cxx_test = case.cxx_test.as_deref().unwrap_or("(no native test)");
                CaseReport {
                    id: case.id.clone(),
                    spec: case.clone(),
                    module: case.module.clone(),
                    oracle: OracleKind::Delegated,
                    status: CaseStatus::Delegated,
                    tensors: Vec::new(),
                    max_abs_error: None,
                    detail: format!("{cxx_test} -> {rust_test}; {}", case.note),
                }
            }
        };
        case_reports.push(report);
    }

    let report = MatrixReport::new(matrix_path.display().to_string(), case_reports);
    let text = report.render_text();
    let json = serde_json::to_string_pretty(&report).expect("report serializes");
    let path = report_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("report directory is created");
    }
    std::fs::write(&path, format!("{json}\n")).expect("report is written");
    println!("{text}");
    println!("report: {}", path.display());
    println!("native oracle evidence: {}", evidence.display());

    assert!(report.ok(), "differential failures:\n{text}");
}
