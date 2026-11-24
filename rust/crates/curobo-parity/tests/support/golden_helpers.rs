// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};

use curobo_parity::{CheckReport, FixtureReport, TensorReport};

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
