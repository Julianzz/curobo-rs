// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

use curobo_parity::{
    CheckReport, FixtureActuals, FixtureReport, GoldenSet, Tensor, TensorReport, TensorSet,
};
use safetensors::tensor::{TensorView, serialize_to_file};

pub fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden")
}

pub fn copy_dir(source: &Path, target: &Path) {
    fs::create_dir_all(target).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        let destination = target.join(entry.file_name());
        if path.is_dir() {
            copy_dir(&path, &destination);
        } else {
            fs::copy(&path, &destination).unwrap();
        }
    }
}

pub fn golden_copy(target: &Path) -> PathBuf {
    copy_dir(&golden_root(), target);
    target.to_path_buf()
}

pub fn write_actual_tensors(path: &Path, tensors: &TensorSet) {
    let owned: Vec<(String, Vec<u8>, Vec<usize>, safetensors::Dtype)> = tensors
        .iter()
        .map(|(name, tensor)| {
            (
                name.to_string(),
                tensor.to_le_bytes(),
                tensor.shape().to_vec(),
                tensor.safetensors_dtype(),
            )
        })
        .collect();
    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, data, shape, dtype)| {
            (
                name.clone(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    serialize_to_file(views, None, path).unwrap();
}

pub fn staged_actuals(
    golden: &GoldenSet,
    fixture: &str,
    mutate: impl FnOnce(&mut TensorSet),
) -> FixtureActuals {
    let mut tensors = golden.fixture(fixture).unwrap().tensors.clone();
    mutate(&mut tensors);
    let mut actuals = FixtureActuals::new();
    actuals.insert(fixture.to_string(), tensors);
    actuals
}

pub fn perturbation(
    golden: &GoldenSet,
    fixture: &str,
    tensor: &str,
    index: usize,
    delta: f32,
) -> FixtureActuals {
    staged_actuals(golden, fixture, |tensors| {
        let expected = tensors.get(tensor).unwrap();
        let mut values = expected.f32_data().unwrap().to_vec();
        values[index] += delta;
        tensors.insert(
            tensor,
            Tensor::f32(expected.shape().to_vec(), values).unwrap(),
        );
    })
}

pub fn fixture_report<'a>(report: &'a CheckReport, fixture: &str) -> &'a FixtureReport {
    report
        .suites
        .iter()
        .flat_map(|suite| suite.fixtures.iter())
        .find(|candidate| candidate.fixture == fixture)
        .unwrap()
}

pub fn tensor_report<'a>(report: &'a FixtureReport, name: &str) -> &'a TensorReport {
    report
        .tensors
        .iter()
        .find(|candidate| candidate.name == name)
        .unwrap()
}

pub fn rewrite_manifest(root: &Path, mutate: impl FnOnce(&mut serde_json::Value)) {
    let path = root.join("manifest.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    mutate(&mut value);
    fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
}

pub fn tree_digest(root: &Path) -> String {
    use sha2::{Digest, Sha256};
    let mut files = Vec::new();
    collect_files(root, root, &mut files);
    files.sort();
    let mut hasher = Sha256::new();
    for (relative, path) in files {
        hasher.update(relative.as_bytes());
        hasher.update(fs::read(&path).unwrap());
    }
    hex(&hasher.finalize())
}

fn collect_files(root: &Path, directory: &Path, files: &mut Vec<(String, PathBuf)>) {
    for entry in fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, files);
        } else {
            let relative = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            files.push((relative, path));
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(text, "{byte:02x}");
    }
    text
}
