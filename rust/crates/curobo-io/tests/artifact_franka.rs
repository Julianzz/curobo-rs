// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loader tests against the committed `franka` fixture artifact.

use std::fs;
use std::path::{Path, PathBuf};

use curobo_io::{ArtifactBundle, ArtifactError, DType, INDEX_FILE, ManifestKind, SplineLayout};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/artifacts/franka")
}

fn open_fixture() -> ArtifactBundle {
    ArtifactBundle::open(fixture_dir()).expect("the committed franka fixture must load")
}

struct CopiedFixture {
    dir: tempfile::TempDir,
}

impl CopiedFixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("create temporary artifact directory");
        copy_dir(&fixture_dir(), dir.path());
        Self { dir }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn mutate_json(&self, file: &str, mutate: impl FnOnce(&mut Value)) {
        let path = self.path().join(file);
        let mut value = read_json(&path);
        mutate(&mut value);
        write_json(&path, &value);
    }

    fn reindex_manifest(&self, kind: ManifestKind) {
        let file = kind.file_name();
        let sha256 = file_sha256(&self.path().join(file));
        self.mutate_json(INDEX_FILE, |index| {
            index["files"][file] = Value::String(sha256.clone());
            index["manifests"][kind.key()]["sha256"] = Value::String(sha256);
        });
    }
}

fn copy_dir(source: &Path, destination: &Path) {
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("read directory entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            fs::create_dir_all(&target).expect("create directory");
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy fixture file");
        }
    }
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

fn file_sha256(path: &Path) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(fs::read(path).expect("read hashed file")) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

#[test]
fn artifact_franka_manifests_validate_all_schema_versions() {
    let bundle = open_fixture();
    assert_eq!(bundle.index().robot, "franka");
    assert!(bundle.index().is_fixture());

    for kind in ManifestKind::ALL {
        let entry = bundle
            .index()
            .manifest_entry(kind)
            .expect("index names every manifest");
        assert_eq!(kind.file_name(), entry.file, "{kind}");
        assert_eq!(
            entry.schema_version,
            kind.expected_schema_version(),
            "{kind}"
        );
        assert_eq!(
            bundle.index().schema_versions[kind.key()],
            kind.expected_schema_version(),
            "{kind}"
        );
        assert!(fixture_dir().join(kind.file_name()).is_file(), "{kind}");
    }

    let manifests = bundle.manifests();
    assert_eq!(manifests.kinematics.schema_version, 1);
    assert_eq!(manifests.ik.schema_version, 20);
    assert_eq!(manifests.rollout.schema_version, 1);
    assert_eq!(manifests.trajopt.schema_version, 25);
    assert_eq!(manifests.rrt.schema_version, 9);
    assert_eq!(manifests.motion.schema_version, 10);
    assert_eq!(manifests.mpc.schema_version, 2);
    assert_eq!(manifests.mapper.schema_version, 2);
}

#[test]
fn artifact_franka_robot_names_and_dims() {
    let bundle = open_fixture();
    let manifests = bundle.manifests();

    let kinematics = &manifests.kinematics;
    assert_eq!(kinematics.base_link, "panda_link0");
    assert_eq!(
        kinematics
            .joint_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ]
    );
    assert_eq!(
        kinematics
            .tool_frames
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["panda_hand"]
    );
    assert_eq!(kinematics.num_dof, 7);
    assert_eq!(kinematics.num_links, 13);
    assert_eq!(kinematics.num_tool_frames, 1);
    assert_eq!(kinematics.link_names.len(), 13);
    assert_eq!(kinematics.link_names[12], "attached_object");
    assert_eq!(kinematics.tensors["fixed_transforms"].shape, vec![13, 3, 4]);
    assert_eq!(kinematics.tensors["joint_map"].dtype, DType::I16);
    assert_eq!(kinematics.tensors["joint_map_type"].dtype, DType::I8);
    assert_eq!(
        kinematics.tensors["joint_link_influence_words"].dtype,
        DType::I32
    );

    let ik = &manifests.ik;
    assert_eq!(ik.num_dof, 7);
    assert_eq!(ik.num_links, 13);
    assert_eq!(ik.num_spheres, 65);
    assert_eq!(ik.num_self_collision_pairs, 818);
    assert_eq!(ik.num_seed_samples, 2000);
    assert_eq!(ik.max_seeds, 64);
    assert_eq!(ik.scene_capacities.mesh, 16);
    assert_eq!(ik.tensors["seed_positions"].shape, vec![2000, 7]);

    let rollout = &manifests.rollout;
    assert_eq!(rollout.num_dof, 7);
    assert_eq!(rollout.num_links, 7);
    assert_eq!(rollout.num_original_links, 13);
    assert_eq!(rollout.num_levels, 1);
    assert_eq!(rollout.profiles.len(), 3);
    assert_eq!(rollout.tensors["original_link_inertias"].shape, vec![13, 8]);

    let trajopt = &manifests.trajopt;
    assert_eq!(trajopt.num_dof, 7);
    assert_eq!(trajopt.num_knots, 16);
    assert_eq!(trajopt.num_spheres, 65);
    assert_eq!(trajopt.max_seeds, 8);

    let rrt = &manifests.rrt;
    assert_eq!(rrt.num_dof, 7);
    assert_eq!(rrt.max_path_nodes, 68);
    assert_eq!(rrt.sample_buffer_size, 2000);
    assert_eq!(rrt.shortcut_path_capacity, 16);
    assert_eq!(rrt.shortcut_edge_capacity, 105);

    let motion = &manifests.motion;
    assert_eq!(motion.num_dof, 7);
    assert_eq!(motion.max_rrt_path_nodes, 68);
    assert_eq!(motion.max_trajopt_seeds, 8);
    assert!(
        motion
            .grasp_contact_link_names
            .iter()
            .any(|name| name == "panda_hand")
    );

    let mpc = &manifests.mpc;
    assert_eq!(mpc.weights.len(), 19);
    assert_eq!(mpc.layout["self_collision_weight"], [18, 1]);
    assert_eq!(mpc.tensors["mpc_cost_weights"].shape, vec![19]);

    assert!(
        manifests
            .mapper
            .kernels
            .contains_key("allocate_visible_blocks_from_keys_kernel")
    );
    assert!(manifests.mapper.pba.contains_key("kernel_flood_z"));
}

#[test]
fn artifact_franka_tensors_load_with_checksums() {
    let bundle = open_fixture();
    let mut loaded = 0;
    for kind in ManifestKind::ALL {
        for (name, spec) in bundle.manifests().tensor_specs(kind) {
            let data = bundle
                .load_tensor(kind, name)
                .unwrap_or_else(|error| panic!("{kind} tensor `{name}`: {error}"));
            assert_eq!(data.name(), name);
            assert_eq!(data.spec(), spec);
            assert_eq!(data.bytes().len() as u64, spec.bytes, "{kind}/{name}");
            assert_eq!(data.element_count(), spec.element_count(), "{kind}/{name}");
            let entry = bundle
                .index()
                .tensor_entry(kind, name)
                .expect("the index names every declared tensor");
            assert_eq!(entry.dtype, spec.dtype, "{kind}/{name}");
            assert_eq!(entry.shape, spec.shape, "{kind}/{name}");
            assert_eq!(entry.bytes, spec.bytes, "{kind}/{name}");
            assert_eq!(data.sha256(), entry.sha256.to_ascii_lowercase());
            loaded += 1;
        }
        let declared = bundle.load_declared_tensors(kind).expect("load manifest");
        assert_eq!(declared.len(), bundle.manifests().tensor_specs(kind).len());
    }
    assert_eq!(loaded, 102);
    assert_eq!(bundle.index().tensors.len(), loaded);
}

#[test]
fn artifact_franka_tensor_values_decode() {
    let bundle = open_fixture();

    let joints = bundle
        .load_tensor(ManifestKind::Ik, "default_joint_position")
        .expect("load default joint position");
    assert_eq!(
        joints.values::<f32>().expect("decode float32"),
        vec![0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
    );

    let transforms = bundle
        .load_tensor(ManifestKind::Kinematics, "fixed_transforms")
        .expect("load fixed transforms");
    let transforms = transforms.values::<f32>().expect("decode float32");
    assert_eq!(
        &transforms[..12],
        &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    );

    let joint_map = bundle
        .load_tensor(ManifestKind::Kinematics, "joint_map")
        .expect("load joint map");
    assert_eq!(
        joint_map.values::<i16>().expect("decode int16"),
        vec![-1, 0, 1, 2, 3, 4, 5, 6, -1, -1, -1, -1, -1]
    );
    assert!(matches!(
        joint_map.values::<f32>(),
        Err(ArtifactError::DtypeMismatch {
            expected: DType::F32,
            found: DType::I16,
            ..
        })
    ));

    let map_type = bundle
        .load_tensor(ManifestKind::Kinematics, "joint_map_type")
        .expect("load joint map type");
    assert_eq!(
        map_type.values::<i8>().expect("decode int8"),
        vec![-1, 5, 5, 5, 5, 5, 5, 5, -1, -1, -1, -1, -1]
    );

    let mask = bundle
        .load_tensor(ManifestKind::Ik, "sphere_collision_mask")
        .expect("load sphere collision mask");
    let mask = mask.values::<u32>().expect("decode uint32");
    assert_eq!(mask.len(), 65);
    assert!(mask.iter().all(|flag| *flag == 1));

    let weights = bundle
        .load_tensor(ManifestKind::Mpc, "mpc_cost_weights")
        .expect("load mpc weights");
    assert_eq!(
        weights.values::<f32>().expect("decode float32"),
        vec![
            1000.0, 1000.0, 1000.0, 100.0, 0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 10000.0, 10.0,
            0.0, 0.0, 1000.0, 0.0, 10000.0, 100000.0,
        ]
    );
}

#[test]
fn artifact_franka_spline_layout_matches() {
    let bundle = open_fixture();
    let expected = SplineLayout {
        num_knots: 16,
        degree: 3,
        native_horizon: 81,
        padding: 4,
        interpolation_steps: 4,
        reference_intervals: 72,
    };
    assert_eq!(SplineLayout::from_knots(16, 3, 4), Some(expected));
    expected
        .validate()
        .expect("layout follows the spline geometry");

    let trajopt = &bundle.manifests().trajopt;
    assert_eq!(trajopt.spline_layout, expected);
    assert_eq!(trajopt.spline_degree, 3);
    assert_eq!(trajopt.num_knots, 16);
    assert_eq!(trajopt.trajectory_steps, 81);

    let motion = &bundle.manifests().motion;
    assert_eq!(motion.spline_layout, expected);
    assert_eq!(motion.num_knots, 16);
    assert_eq!(motion.interpolation_steps, 4);
    assert_eq!(motion.trajectory_steps, 81);
    assert_eq!(motion.tensors["arc_progress"].shape, vec![81]);
    assert_eq!(motion.tensors["basis_position"].shape, vec![81, 15]);
    assert_eq!(motion.tensors["fit_matrix"].shape, vec![15, 81]);
}

#[test]
fn artifact_franka_kernel_metadata_accepts_fixture_entries() {
    let bundle = open_fixture();
    let manifests = bundle.manifests();

    let policy = bundle
        .index()
        .kernels
        .as_ref()
        .expect("index records a kernel policy");
    assert_eq!(policy.cubin_count, 0);
    assert_eq!(policy.policy, "fixture");

    let kinematics_kernel = &manifests.kinematics.kernel;
    assert!(kinematics_kernel.is_fixture());
    assert_eq!(kinematics_kernel.cubin(), None);
    assert_eq!(kinematics_kernel.source, "fixture_no_cubin");
    assert!(
        kinematics_kernel
            .symbol
            .contains("kinematics_forward_spheres_jacobian_kernel")
    );

    assert_eq!(manifests.ik.kernels.len(), 19);
    assert_eq!(manifests.trajopt.kernels.len(), 35);
    assert_eq!(manifests.rrt.kernels.len(), 22);
    assert_eq!(manifests.motion.kernels.len(), 2);
    assert_eq!(manifests.mapper.kernels.len(), 41);
    assert_eq!(manifests.mapper.pba.len(), 3);

    let rollout_kernels = manifests
        .rollout
        .profiles
        .values()
        .flat_map(|profile| profile.kernels.values());
    let kernels = manifests
        .ik
        .kernels
        .values()
        .chain(manifests.trajopt.kernels.values())
        .chain(manifests.rrt.kernels.values())
        .chain(manifests.motion.kernels.values())
        .chain(manifests.mapper.kernels.values())
        .chain(manifests.mapper.pba.values())
        .chain(rollout_kernels);
    let mut inspected = 0;
    for kernel in kernels {
        assert!(kernel.is_fixture(), "{}", kernel.symbol);
        assert_eq!(kernel.cubin(), None, "{}", kernel.symbol);
        assert!(!kernel.symbol.is_empty());
        inspected += 1;
    }
    assert_eq!(inspected, 19 + 35 + 22 + 2 + 41 + 3 + 6);
}

#[test]
fn artifact_franka_missing_manifest_is_typed_error() {
    let fixture = CopiedFixture::new();
    let missing = fixture.path().join(ManifestKind::Kinematics.file_name());
    fs::remove_file(&missing).expect("remove manifest");

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    match error {
        ArtifactError::MissingFile { path } => assert_eq!(path, missing),
        other => panic!("expected MissingFile, got {other:?}"),
    }
}

#[test]
fn artifact_franka_missing_tensor_file_is_typed_error() {
    let fixture = CopiedFixture::new();
    let missing = fixture.path().join("default_joint_position.f32");
    fs::remove_file(&missing).expect("remove tensor");

    let bundle = ArtifactBundle::open(fixture.path()).expect("open reads no tensor");
    let error = bundle
        .load_tensor(ManifestKind::Ik, "default_joint_position")
        .expect_err("load must fail");
    match error {
        ArtifactError::MissingFile { path } => assert_eq!(path, missing),
        other => panic!("expected MissingFile, got {other:?}"),
    }
}

#[test]
fn artifact_franka_corrupt_manifest_is_typed_error() {
    let fixture = CopiedFixture::new();
    fs::write(
        fixture.path().join(ManifestKind::Kinematics.file_name()),
        b"{ \"schema_version\": ",
    )
    .expect("corrupt manifest");
    fixture.reindex_manifest(ManifestKind::Kinematics);

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    match error {
        ArtifactError::CorruptManifest { file, .. } => {
            assert_eq!(file, ManifestKind::Kinematics.file_name());
        }
        other => panic!("expected CorruptManifest, got {other:?}"),
    }
}

#[test]
fn artifact_franka_schema_version_mismatch_is_typed_error() {
    let fixture = CopiedFixture::new();
    fixture.mutate_json(ManifestKind::Ik.file_name(), |manifest| {
        manifest["schema_version"] = Value::from(19);
    });
    fixture.reindex_manifest(ManifestKind::Ik);

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    match error {
        ArtifactError::SchemaMismatch {
            manifest,
            expected,
            found,
        } => {
            assert_eq!(manifest, ManifestKind::Ik);
            assert_eq!((expected, found), (20, 19));
        }
        other => panic!("expected SchemaMismatch, got {other:?}"),
    }
}

#[test]
fn artifact_franka_index_schema_version_mismatch_is_typed_error() {
    let fixture = CopiedFixture::new();
    fixture.mutate_json(INDEX_FILE, |index| {
        index["schema_versions"]["trajopt"] = Value::from(24);
        index["manifests"]["trajopt"]["schema_version"] = Value::from(24);
    });

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    match error {
        ArtifactError::SchemaMismatch {
            manifest,
            expected,
            found,
        } => {
            assert_eq!(manifest, ManifestKind::Trajopt);
            assert_eq!((expected, found), (25, 24));
        }
        other => panic!("expected SchemaMismatch, got {other:?}"),
    }
}

#[test]
fn artifact_franka_checksum_mismatch_is_typed_error() {
    let manifest_fixture = CopiedFixture::new();
    let mut bytes = fs::read(
        manifest_fixture
            .path()
            .join(ManifestKind::Motion.file_name()),
    )
    .expect("read motion manifest");
    bytes[0] ^= 0x01;
    fs::write(
        manifest_fixture
            .path()
            .join(ManifestKind::Motion.file_name()),
        bytes,
    )
    .expect("flip manifest byte");
    let error = ArtifactBundle::open(manifest_fixture.path()).expect_err("open must fail");
    match error {
        ArtifactError::ChecksumMismatch {
            file,
            expected,
            found,
        } => {
            assert_eq!(file, ManifestKind::Motion.file_name());
            assert_ne!(expected, found);
        }
        other => panic!("expected ChecksumMismatch, got {other:?}"),
    }

    let tensor_fixture = CopiedFixture::new();
    let bundle = ArtifactBundle::open(tensor_fixture.path()).expect("open fixture");
    let tensor_path = tensor_fixture.path().join("rrt_samples.f32");
    let mut bytes = fs::read(&tensor_path).expect("read tensor");
    bytes[0] ^= 0x01;
    fs::write(&tensor_path, bytes).expect("flip tensor byte");
    let error = bundle
        .load_tensor(ManifestKind::Rrt, "samples")
        .expect_err("load must fail");
    match error {
        ArtifactError::ChecksumMismatch {
            file,
            expected,
            found,
        } => {
            assert_eq!(file, "rrt_samples.f32");
            assert_ne!(expected, found);
        }
        other => panic!("expected ChecksumMismatch, got {other:?}"),
    }
}

#[test]
fn artifact_franka_size_mismatch_is_typed_error() {
    let fixture = CopiedFixture::new();
    let bundle = ArtifactBundle::open(fixture.path()).expect("open fixture");
    let tensor_path = fixture.path().join("default_joint_position.f32");
    let bytes = fs::read(&tensor_path).expect("read tensor");
    fs::write(&tensor_path, &bytes[..bytes.len() - 4]).expect("truncate tensor");

    let error = bundle
        .load_tensor(ManifestKind::Ik, "default_joint_position")
        .expect_err("load must fail");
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
fn artifact_franka_inconsistent_layout_is_typed_error() {
    let fixture = CopiedFixture::new();
    fixture.mutate_json(ManifestKind::Trajopt.file_name(), |manifest| {
        manifest["spline_layout"]["native_horizon"] = Value::from(80);
    });
    fixture.reindex_manifest(ManifestKind::Trajopt);

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    assert!(
        matches!(error, ArtifactError::Inconsistent { .. }),
        "expected Inconsistent, got {error:?}"
    );
}

#[test]
fn artifact_franka_path_norm_scalars_parse_as_f32() {
    let bundle = open_fixture();
    let motion = &bundle.manifests().motion;
    let diagonal: f32 = motion.path_diagonal_scale;
    let trace: f32 = motion.path_normal_trace;
    assert_eq!(diagonal, 1.917_589_f32);
    assert_eq!(trace, 28.763_834_f32);
}

#[test]
fn artifact_franka_manifest_shape_overflow_is_typed_error() {
    let fixture = CopiedFixture::new();
    fixture.mutate_json(ManifestKind::Kinematics.file_name(), |manifest| {
        manifest["tensors"]["overflowing"] = serde_json::json!({
            "file": "overflowing.f32",
            "dtype": "float32",
            "shape": [u64::MAX, 2],
            "bytes": 16,
        });
    });
    fixture.reindex_manifest(ManifestKind::Kinematics);

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    assert!(
        matches!(error, ArtifactError::Inconsistent { .. }),
        "expected Inconsistent, got {error:?}"
    );
}

#[test]
fn artifact_franka_index_shape_overflow_is_typed_error() {
    let fixture = CopiedFixture::new();
    fixture.mutate_json(INDEX_FILE, |index| {
        index["tensors"][0]["shape"] = serde_json::json!([u64::MAX, 2]);
    });

    let error = ArtifactBundle::open(fixture.path()).expect_err("open must fail");
    assert!(
        matches!(error, ArtifactError::Inconsistent { .. }),
        "expected Inconsistent, got {error:?}"
    );
}
