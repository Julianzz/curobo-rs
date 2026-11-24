// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Round-trip tests for artifact export against the committed `franka` fixture:
//! open the fixture, write it back out, and read the result again.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use curobo_io::{ArtifactBundle, ArtifactError, INDEX_FILE, ManifestKind};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/artifacts/franka")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

fn export_fixture() -> tempfile::TempDir {
    let source = ArtifactBundle::open(fixture_dir()).expect("open the committed franka fixture");
    let dir = tempfile::tempdir().expect("create export directory");
    source.export(dir.path()).expect("export the fixture");
    dir
}

fn manifest_value(bundle: &ArtifactBundle, kind: ManifestKind) -> Value {
    let manifests = bundle.manifests();
    let value = match kind {
        ManifestKind::Kinematics => serde_json::to_value(&manifests.kinematics),
        ManifestKind::Ik => serde_json::to_value(&manifests.ik),
        ManifestKind::Rollout => serde_json::to_value(&manifests.rollout),
        ManifestKind::Trajopt => serde_json::to_value(&manifests.trajopt),
        ManifestKind::Rrt => serde_json::to_value(&manifests.rrt),
        ManifestKind::Motion => serde_json::to_value(&manifests.motion),
        ManifestKind::Mpc => serde_json::to_value(&manifests.mpc),
        ManifestKind::Mapper => serde_json::to_value(&manifests.mapper),
    };
    value.expect("a manifest serializes to JSON")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).expect("read json")).expect("parse json")
}

fn write_json(path: &Path, value: &Value) {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).expect("serialize json"),
    )
    .expect("write json");
}

fn reindex(root: &Path, kind: ManifestKind) {
    let file = kind.file_name();
    let sha256 = sha256_hex(&fs::read(root.join(file)).expect("read manifest"));
    let index_path = root.join(INDEX_FILE);
    let mut index = read_json(&index_path);
    index["files"][file] = Value::String(sha256.clone());
    index["manifests"][kind.key()]["sha256"] = Value::String(sha256);
    write_json(&index_path, &index);
}

fn assert_same_json_shape(expected: &Value, actual: &Value, path: &str) {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            let expected_keys: BTreeSet<&String> = expected.keys().collect();
            let actual_keys: BTreeSet<&String> = actual.keys().collect();
            assert_eq!(expected_keys, actual_keys, "object keys differ at `{path}`");
            for (key, value) in expected {
                assert_same_json_shape(value, &actual[key], &format!("{path}.{key}"));
            }
        }
        (Value::Array(expected), Value::Array(actual)) => {
            assert_eq!(
                expected.len(),
                actual.len(),
                "array length differs at `{path}`"
            );
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                assert_same_json_shape(expected, actual, &format!("{path}[{index}]"));
            }
        }
        (Value::Null, Value::Null)
        | (Value::Bool(_), Value::Bool(_))
        | (Value::Number(_), Value::Number(_))
        | (Value::String(_), Value::String(_)) => {}
        _ => panic!("value kind differs at `{path}`"),
    }
}

#[test]
fn artifact_roundtrip_preserves_manifests_tensors_and_checksums() {
    let source = ArtifactBundle::open(fixture_dir()).expect("open the committed franka fixture");
    let dir = export_fixture();
    let written = ArtifactBundle::open(dir.path()).expect("reopen the exported artifact");

    let manifests = written.manifests();
    assert_eq!(
        (
            manifests.kinematics.schema_version,
            manifests.ik.schema_version,
            manifests.rollout.schema_version,
            manifests.trajopt.schema_version,
        ),
        (1, 20, 1, 25)
    );
    assert_eq!(
        (
            manifests.rrt.schema_version,
            manifests.motion.schema_version,
            manifests.mpc.schema_version,
            manifests.mapper.schema_version,
        ),
        (9, 10, 2, 2)
    );

    let layout = source.manifests().trajopt.spline_layout;
    assert_eq!(manifests.trajopt.spline_layout, layout);
    assert_eq!(manifests.motion.spline_layout, layout);
    assert_eq!(
        manifests.motion.interpolation_steps,
        layout.interpolation_steps
    );

    for kind in ManifestKind::ALL {
        let source_entry = source
            .index()
            .manifest_entry(kind)
            .expect("indexed manifest");
        let entry = written
            .index()
            .manifest_entry(kind)
            .expect("exported index entry");
        assert_eq!(entry.file, kind.file_name(), "{kind}");
        assert_eq!(
            entry.schema_version,
            kind.expected_schema_version(),
            "{kind}"
        );
        assert_eq!(
            written.index().schema_versions[kind.key()],
            kind.expected_schema_version(),
            "{kind}"
        );
        assert_eq!(entry.schema_version, source_entry.schema_version, "{kind}");
        assert_eq!(
            manifest_value(&written, kind),
            manifest_value(&source, kind),
            "{kind} changed across export"
        );

        let source_json = read_json(&fixture_dir().join(kind.file_name()));
        let written_json = read_json(&dir.path().join(kind.file_name()));
        assert_same_json_shape(&source_json, &written_json, kind.file_name());
    }

    let mut tensor_count = 0;
    for kind in ManifestKind::ALL {
        let source_specs = source.manifests().tensor_specs(kind);
        let written_specs = written.manifests().tensor_specs(kind);
        let source_names: BTreeSet<&str> = source_specs.keys().map(String::as_str).collect();
        let written_names: BTreeSet<&str> = written_specs.keys().map(String::as_str).collect();
        assert_eq!(source_names, written_names, "{kind} tensor names");
        for name in &source_names {
            let expected = source.load_tensor(kind, name).expect("source tensor");
            let actual = written.load_tensor(kind, name).expect("exported tensor");
            assert_eq!(actual.spec(), expected.spec(), "{kind} `{name}` spec");
            assert_eq!(
                actual.sha256(),
                expected.sha256(),
                "{kind} `{name}` checksum"
            );
            assert_eq!(actual.bytes(), expected.bytes(), "{kind} `{name}` payload");
            assert_eq!(
                actual.element_count(),
                expected.element_count(),
                "{kind} `{name}` element count"
            );
            tensor_count += 1;
        }
    }
    assert_eq!(written.index().tensors.len(), source.index().tensors.len());
    assert_eq!(written.index().tensors.len(), tensor_count);

    let mut on_disk = BTreeSet::new();
    for entry in fs::read_dir(dir.path()).expect("read export directory") {
        let name = entry.expect("read directory entry").file_name();
        let name = name.to_str().expect("utf-8 file name").to_owned();
        if name != INDEX_FILE {
            on_disk.insert(name);
        }
    }
    let indexed: BTreeSet<String> = written.index().files.keys().cloned().collect();
    assert_eq!(on_disk, indexed, "every written file must be indexed");
    for (file, expected) in &written.index().files {
        let bytes = fs::read(dir.path().join(file)).expect("read indexed file");
        assert_eq!(expected, &sha256_hex(&bytes), "{file} checksum");
    }

    assert_same_json_shape(
        &read_json(&fixture_dir().join(INDEX_FILE)),
        &read_json(&dir.path().join(INDEX_FILE)),
        INDEX_FILE,
    );
    for key in ["provenance", "notes", "generator"] {
        assert!(
            written.index().extra.contains_key(key),
            "artifact index lost `{key}`"
        );
    }
    assert_eq!(written.index().robot, source.index().robot);
    assert_eq!(written.index().kind, source.index().kind);
    assert_eq!(
        written.index().fixture_version,
        source.index().fixture_version
    );
    let source_policy = source
        .index()
        .kernels
        .as_ref()
        .expect("fixture kernel policy");
    let written_policy = written
        .index()
        .kernels
        .as_ref()
        .expect("exported kernel policy");
    assert_eq!(
        (written_policy.cubin_count, written_policy.policy.as_str()),
        (source_policy.cubin_count, source_policy.policy.as_str())
    );
}

#[test]
fn artifact_roundtrip_schema_version_mismatch_is_typed_error() {
    let dir = export_fixture();
    let kind = ManifestKind::Ik;
    let path = dir.path().join(kind.file_name());
    let mut manifest = read_json(&path);
    manifest["schema_version"] = Value::from(19);
    write_json(&path, &manifest);
    reindex(dir.path(), kind);

    let error = ArtifactBundle::open(dir.path()).expect_err("open must reject schema version 19");
    match error {
        ArtifactError::SchemaMismatch {
            manifest,
            expected,
            found,
        } => {
            assert_eq!(manifest, kind);
            assert_eq!((expected, found), (20, 19));
        }
        other => panic!("expected SchemaMismatch, got {other:?}"),
    }
}

#[test]
fn artifact_roundtrip_truncated_tensor_is_typed_error() {
    let dir = export_fixture();
    let path = dir.path().join("default_joint_position.f32");
    let bytes = fs::read(&path).expect("read tensor");
    fs::write(&path, &bytes[..bytes.len() - 4]).expect("truncate tensor");

    let bundle = ArtifactBundle::open(dir.path()).expect("manifests still load");
    let error = bundle
        .load_tensor(ManifestKind::Ik, "default_joint_position")
        .expect_err("load must reject a truncated tensor");
    match error {
        ArtifactError::SizeMismatch {
            file,
            expected,
            found,
        } => {
            assert_eq!(file, "default_joint_position.f32");
            assert_eq!((expected, found), (28, 24));
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }
}

#[test]
fn artifact_roundtrip_export_rejects_tampered_tensor() {
    let dir = export_fixture();
    let path = dir.path().join("default_joint_position.f32");
    let mut bytes = fs::read(&path).expect("read tensor");
    bytes[0] ^= 0xff;
    fs::write(&path, &bytes).expect("tamper with tensor");

    let bundle = ArtifactBundle::open(dir.path()).expect("manifests still load");
    let out = tempfile::tempdir().expect("create export directory");
    let error = bundle
        .export(out.path())
        .expect_err("export must refuse a tampered tensor");
    match error {
        ArtifactError::ChecksumMismatch { file, .. } => {
            assert_eq!(file, "default_joint_position.f32");
        }
        other => panic!("expected ChecksumMismatch, got {other:?}"),
    }
    assert_eq!(
        fs::read_dir(out.path())
            .expect("read export directory")
            .count(),
        0,
        "a refused export must not write files"
    );
}
