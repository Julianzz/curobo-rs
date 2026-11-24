// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "support/common.rs"]
mod common;
#[path = "support/golden_helpers.rs"]
mod golden_helpers;

use std::fs;

use common::{golden_copy, golden_root, perturbation, staged_actuals};
use curobo_parity::{
    Backend, CheckMode, GoldenSet, MANIFEST_KIND, ParityError, SCHEMA_VERSION, Tensor,
    TensorOutcome,
};
use golden_helpers::{fixture_report, rewrite_manifest, tensor_report, tree_digest};

const FRANKA: &str = "fk_jacobian_franka";
const TOLERANCE_TEXT: &str = "tol(atol=0.00001, rtol=0.00001, x1)";

#[test]
fn manifest_matches_the_committed_contract() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let manifest = golden.manifest();
    assert_eq!(manifest.schema_version, SCHEMA_VERSION);
    assert_eq!(manifest.kind, MANIFEST_KIND);
    assert_eq!(manifest.robot, "franka");
    assert_eq!(manifest.fixtures.len(), 9);
    assert_eq!(
        manifest
            .fixtures
            .iter()
            .map(|fixture| fixture.tensors.len())
            .sum::<usize>(),
        120
    );
    assert_eq!(manifest.ready_suite_count(), 6);
    assert_eq!(
        manifest.blocked_suites,
        vec!["ik", "mapper", "motion_planning", "rrt", "trajopt"]
    );
    assert_eq!(manifest.multiplier(Backend::Cpu).unwrap(), 1.0);
    assert_eq!(manifest.multiplier(Backend::Cuda).unwrap(), 1.0);
    assert_eq!(manifest.multiplier(Backend::Portable).unwrap(), 2.0);
    assert_eq!(manifest.compute_fixture_digest(), manifest.fixture_digest);
    assert_eq!(golden.fixtures().len(), 9);
}

#[test]
fn franka_selector_resolves_to_the_franka_fixture() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let selection = golden.resolve("franka").unwrap();
    assert_eq!(selection.ready.len(), 1);
    assert_eq!(selection.ready[0].name, "fk_jacobian_franka");
    assert_eq!(selection.fixtures.len(), 1);
    assert_eq!(selection.fixtures[0].name, FRANKA);
    assert!(selection.blocked.is_empty());
    assert!(!selection.is_blocked_only());
}

#[test]
fn franka_integrity_check_reports_zero_diffs() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let report = golden.check("franka", Backend::Cpu).unwrap();
    assert_eq!(report.mode, CheckMode::FixtureIntegrity);
    assert!(!report.parity_claimed);
    assert!(!report.full_parity);
    assert_eq!(report.totals.fixtures, 1);
    assert_eq!(report.totals.tensors, 8);
    assert_eq!(report.totals.passed, 8);
    assert_eq!(report.totals.failed, 0);
    assert_eq!(report.diffs(), 0);
    assert_eq!(report.multiplier, 1.0);
    assert_eq!(report.blocked_suites.len(), 5);
    assert!(report.blocked_suites.iter().all(|suite| !suite.evaluated));
    let text = report.render_text();
    assert!(text.contains("summary: fixtures=1 tensors=8 passed=8 failed=0 diffs=0"));
    assert!(text.contains("mode: fixture-integrity"));
    assert!(text.contains(
        "blocked suites (5 not evaluated, not passed): ik, mapper, motion_planning, rrt, trajopt"
    ));
    assert!(text.contains("parity_claimed=false"));
}

#[test]
fn all_analytical_fixtures_verify_with_zero_diffs_on_every_backend() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    for backend in Backend::ALL {
        let report = golden.check("all", backend).unwrap();
        assert_eq!(report.totals.fixtures, 9, "{backend}");
        assert_eq!(report.totals.tensors, 120, "{backend}");
        assert_eq!(report.totals.failed, 0, "{backend}");
        assert_eq!(report.suites.len(), 6, "{backend}");
        assert_eq!(
            report.multiplier,
            golden.manifest().multiplier(backend).unwrap()
        );
        let blocked: Vec<&str> = report
            .blocked_suites
            .iter()
            .map(|suite| suite.name.as_str())
            .collect();
        assert_eq!(
            blocked,
            vec!["ik", "mapper", "motion_planning", "rrt", "trajopt"]
        );
        assert!(report.blocked_suites.iter().all(|suite| !suite.evaluated));
        assert!(!report.full_parity);
    }
    let portable = golden.check("all", Backend::Portable).unwrap();
    assert_eq!(portable.multiplier, 2.0);
}

#[test]
fn blocked_suites_are_named_and_never_pass() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    for name in ["ik", "mapper", "motion_planning", "rrt", "trajopt"] {
        let selection = golden.resolve(name).unwrap();
        assert!(selection.is_blocked_only(), "{name}");
        let report = golden.check(name, Backend::Cpu).unwrap();
        assert!(report.suites.is_empty(), "{name}");
        assert_eq!(report.totals.tensors, 0, "{name}");
        assert!(!report.passed(), "{name}");
        assert_eq!(report.blocked_suites.len(), 1, "{name}");
        assert_eq!(report.blocked_suites[0].name, name);
        assert!(!report.blocked_suites[0].evaluated, "{name}");
        assert!(!report.blocked_suites[0].reason.is_empty(), "{name}");
        assert!(!report.parity_claimed, "{name}");
        assert!(!report.full_parity, "{name}");
        let text = report.render_text();
        assert!(text.contains("not evaluated, not passed"), "{name}");
        assert!(text.contains(name), "{name}");
        assert!(
            text.contains("no fixture was checked: the selector matched blocked suites only"),
            "{name}"
        );
    }
}

#[test]
fn unknown_selector_lists_available_suites() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    match golden.resolve("no_such_suite").unwrap_err() {
        ParityError::UnknownSuite {
            selector,
            available,
        } => {
            assert_eq!(selector, "no_such_suite");
            assert!(available.contains("fk_jacobian_franka"));
            assert!(available.contains("trajopt"));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn perturbed_tensor_fails_with_name_shape_and_tolerance() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let actuals = perturbation(&golden, FRANKA, "joint_lower", 0, 1e-3);
    let report = golden
        .check_against("franka", Backend::Cpu, &actuals)
        .unwrap();
    assert!(report.parity_claimed);
    assert_eq!(report.totals.failed, 1);
    assert_eq!(report.diffs(), 1);
    let fixture = fixture_report(&report, FRANKA);
    assert_eq!(fixture.failed(), 1);
    let tensor = tensor_report(fixture, "joint_lower");
    assert_eq!(tensor.shape, vec![7]);
    assert_eq!(tensor.dtype, curobo_parity::TensorDtype::F32);
    assert!(!tensor.passed());
    match &tensor.outcome {
        TensorOutcome::Value {
            index,
            abs_error,
            allowed,
            max_abs_error,
            ..
        } => {
            assert_eq!(*index, 0);
            assert!(*abs_error > *allowed);
            assert!(*max_abs_error >= 0.0009);
        }
        other => panic!("unexpected outcome: {other:?}"),
    }
    assert!(tensor.max_abs_error().unwrap() >= 0.0009);
    assert_eq!(tensor.tolerance.atol, 1e-5);
    assert_eq!(tensor.tolerance.rtol, 1e-5);
    assert_eq!(tensor.tolerance.multiplier, 1.0);
    let text = report.render_text();
    assert!(text.contains("FAIL joint_lower"), "{text}");
    assert!(text.contains(TOLERANCE_TEXT), "{text}");
    assert!(text.contains("allowed="), "{text}");
    assert!(text.contains("diffs=1"), "{text}");
}

#[test]
fn missing_tensor_fails_with_its_name() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let actuals = staged_actuals(&golden, FRANKA, |tensors| {
        tensors.remove("q");
    });
    let report = golden
        .check_against("franka", Backend::Cpu, &actuals)
        .unwrap();
    assert_eq!(report.totals.failed, 1);
    let tensor = tensor_report(fixture_report(&report, FRANKA), "q");
    assert!(matches!(tensor.outcome, TensorOutcome::Missing));
    assert!(!tensor.passed());
    let text = report.render_text();
    assert!(text.contains("FAIL q"), "{text}");
    assert!(
        text.contains("missing from the actual tensor set"),
        "{text}"
    );
}

#[test]
fn undeclared_tensor_is_reported() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let actuals = staged_actuals(&golden, FRANKA, |tensors| {
        tensors.insert("surprise", Tensor::f32(vec![2], vec![1.0, 2.0]).unwrap());
    });
    let report = golden
        .check_against("franka", Backend::Cpu, &actuals)
        .unwrap();
    assert_eq!(report.totals.failed, 1);
    let tensor = tensor_report(fixture_report(&report, FRANKA), "surprise");
    assert!(matches!(tensor.outcome, TensorOutcome::Unexpected));
}

#[test]
fn shape_dtype_and_non_finite_mismatches_fail() {
    let golden = GoldenSet::open(golden_root()).unwrap();

    let resized = staged_actuals(&golden, FRANKA, |tensors| {
        let values = tensors.get("q").unwrap().f32_data().unwrap().to_vec();
        tensors.insert("q", Tensor::f32(vec![35], values).unwrap());
    });
    let report = golden
        .check_against("franka", Backend::Cpu, &resized)
        .unwrap();
    match &tensor_report(fixture_report(&report, FRANKA), "q").outcome {
        TensorOutcome::ShapeMismatch { expected, actual } => {
            assert_eq!(expected, &vec![5, 7]);
            assert_eq!(actual, &vec![35]);
        }
        other => panic!("unexpected outcome: {other:?}"),
    }

    let retyped = staged_actuals(&golden, "lbfgs_rosenbrock", |tensors| {
        tensors.insert(
            "quadratic_iterations",
            Tensor::f32(vec![1], vec![4.0]).unwrap(),
        );
    });
    let report = golden
        .check_against("lbfgs_rosenbrock", Backend::Cpu, &retyped)
        .unwrap();
    match &tensor_report(
        fixture_report(&report, "lbfgs_rosenbrock"),
        "quadratic_iterations",
    )
    .outcome
    {
        TensorOutcome::DtypeMismatch { expected, actual } => {
            assert_eq!(*expected, curobo_parity::TensorDtype::I64);
            assert_eq!(*actual, curobo_parity::TensorDtype::F32);
        }
        other => panic!("unexpected outcome: {other:?}"),
    }

    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let actuals = staged_actuals(&golden, FRANKA, |tensors| {
            let expected = tensors.get("q").unwrap();
            let mut values = expected.f32_data().unwrap().to_vec();
            values[0] = value;
            tensors.insert("q", Tensor::f32(expected.shape().to_vec(), values).unwrap());
        });
        let report = golden
            .check_against("franka", Backend::Cpu, &actuals)
            .unwrap();
        let tensor = tensor_report(fixture_report(&report, FRANKA), "q");
        match &tensor.outcome {
            TensorOutcome::NonFinite {
                index,
                actual,
                expected,
            } => {
                assert_eq!(*index, 0);
                assert_eq!(actual, &format_non_finite(value));
                assert_eq!(expected, "0");
            }
            other => panic!("unexpected outcome for {value}: {other:?}"),
        }
    }
}

#[test]
fn integer_tensors_compare_exactly() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let actuals = staged_actuals(&golden, "lbfgs_rosenbrock", |tensors| {
        let expected = tensors.get("quadratic_iterations").unwrap();
        let mut values = expected.i64_data().unwrap().to_vec();
        values[0] += 1;
        tensors.insert(
            "quadratic_iterations",
            Tensor::i64(expected.shape().to_vec(), values).unwrap(),
        );
    });
    let report = golden
        .check_against("lbfgs_rosenbrock", Backend::Cpu, &actuals)
        .unwrap();
    assert_eq!(report.totals.failed, 1);
    match &tensor_report(
        fixture_report(&report, "lbfgs_rosenbrock"),
        "quadratic_iterations",
    )
    .outcome
    {
        TensorOutcome::Integer { index, .. } => assert_eq!(*index, 0),
        other => panic!("unexpected outcome: {other:?}"),
    }
}

#[test]
fn portable_multiplier_accepts_what_cpu_rejects() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let expected = golden.fixture(FRANKA).unwrap().tensors.get("q").unwrap();
    let expected_value = expected.f32_data().unwrap()[1];
    assert_ne!(expected_value, 0.0);
    let allowed_cpu = 1e-5 + 1e-5 * expected_value.abs();
    let actuals = perturbation(&golden, FRANKA, "q", 1, allowed_cpu * 1.5);
    let cpu = golden
        .check_against("franka", Backend::Cpu, &actuals)
        .unwrap();
    assert_eq!(cpu.totals.failed, 1);
    assert_eq!(cpu.multiplier, 1.0);
    let portable = golden
        .check_against("franka", Backend::Portable, &actuals)
        .unwrap();
    assert_eq!(portable.totals.failed, 0);
    assert_eq!(portable.multiplier, 2.0);
}

#[test]
fn corrupted_fixture_checksum_is_rejected_by_name() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    let path = root.join("franka/fk_jacobian.safetensors");
    let mut bytes = fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&path, bytes).unwrap();
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::ChecksumMismatch {
            fixture,
            expected,
            found,
            ..
        } => {
            assert_eq!(fixture, FRANKA);
            assert_ne!(expected, found);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn truncated_fixture_is_rejected_by_size() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    let path = root.join("analytical/se3_quaternion.safetensors");
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::SizeMismatch { fixture, .. } => assert_eq!(fixture, "se3_quaternion"),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn tampered_fixture_digest_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    rewrite_manifest(&root, |manifest| {
        manifest["fixture_digest"] = serde_json::Value::String("0".repeat(64));
    });
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::DigestMismatch { expected, found } => {
            assert_eq!(expected, "0".repeat(64));
            assert_ne!(found, expected);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn blocked_table_inconsistency_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    rewrite_manifest(&root, |manifest| {
        let blocked = manifest["blocked_suites"].as_array_mut().unwrap();
        blocked.retain(|name| name.as_str() != Some("ik"));
    });
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::CorruptManifest { detail, .. } => {
            assert!(detail.contains("blocked_suites"), "{detail}");
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn manifest_tensor_shape_disagreement_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    rewrite_manifest(&root, |manifest| {
        let fixtures = manifest["fixtures"].as_array_mut().unwrap();
        let franka = fixtures
            .iter_mut()
            .find(|fixture| fixture["name"] == FRANKA)
            .unwrap();
        let tensors = franka["tensors"].as_array_mut().unwrap();
        let joint_lower = tensors
            .iter_mut()
            .find(|tensor| tensor["name"] == "joint_lower")
            .unwrap();
        joint_lower["shape"] = serde_json::json!([8]);
        joint_lower["bytes"] = serde_json::json!(32);
    });
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::TensorShapeMismatch {
            fixture, tensor, ..
        } => {
            assert_eq!(fixture, FRANKA);
            assert_eq!(tensor, "joint_lower");
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn checks_never_modify_the_fixture_tree() {
    let before = tree_digest(&golden_root());
    let golden = GoldenSet::open(golden_root()).unwrap();
    let integrity = golden.check("all", Backend::Cpu).unwrap();
    assert!(integrity.passed());
    let actuals = perturbation(&golden, FRANKA, "joint_lower", 0, 1e-3);
    let parity = golden
        .check_against("franka", Backend::Cpu, &actuals)
        .unwrap();
    assert!(!parity.passed());
    let after = tree_digest(&golden_root());
    assert_eq!(before, after);
}

fn format_non_finite(value: f32) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_sign_positive() {
        "inf".to_string()
    } else {
        "-inf".to_string()
    }
}

#[test]
fn group_selectors_cover_ready_and_blocked_suites() {
    let golden = GoldenSet::open(golden_root()).unwrap();
    let analytical = golden.resolve("analytical").unwrap();
    assert_eq!(analytical.ready.len(), 6);
    assert!(analytical.blocked.is_empty());
    assert_eq!(analytical.fixtures.len(), 9);
    let blocked = golden.resolve("python_oracle").unwrap();
    assert_eq!(blocked.ready.len(), 0);
    assert_eq!(blocked.blocked.len(), 5);
    assert!(blocked.fixtures.is_empty());
    let all = golden.resolve("all").unwrap();
    assert_eq!(all.ready.len(), 6);
    assert_eq!(all.blocked.len(), 5);
    let exact_fixture = golden.resolve("synthetic_icp").unwrap();
    assert_eq!(exact_fixture.ready.len(), 1);
    assert_eq!(exact_fixture.ready[0].name, "synthetic_mapper");
    assert_eq!(exact_fixture.fixtures.len(), 4);
}

#[test]
fn unsupported_actual_dtype_is_rejected() {
    use safetensors::Dtype;
    use safetensors::tensor::{TensorView, serialize_to_file};

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("i32.safetensors");
    let values = [1i32, 2i32];
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let view = TensorView::new(Dtype::I32, vec![2], &bytes).unwrap();
    serialize_to_file(vec![("values".to_string(), view)], None, &path).unwrap();
    match curobo_parity::TensorSet::from_safetensors_file(&path).unwrap_err() {
        ParityError::UnsupportedDtype { tensor, dtype, .. } => {
            assert_eq!(tensor, "values");
            assert_eq!(dtype, "I32");
        }
        other => panic!("unexpected error: {other}"),
    }
}
#[test]
fn newer_schema_version_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let root = golden_copy(&temp.path().join("golden"));
    rewrite_manifest(&root, |manifest| {
        manifest["schema_version"] = serde_json::json!(SCHEMA_VERSION + 1);
    });
    match GoldenSet::open(&root).unwrap_err() {
        ParityError::SchemaMismatch { expected, found } => {
            assert_eq!(expected, SCHEMA_VERSION);
            assert_eq!(found, SCHEMA_VERSION + 1);
        }
        other => panic!("unexpected error: {other}"),
    }
}
