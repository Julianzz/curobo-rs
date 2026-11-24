// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};

use curobo_parity::{FixtureActuals, GoldenSet, Tensor, TensorSet};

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
