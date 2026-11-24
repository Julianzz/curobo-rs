// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use curobo_parity::TensorSet;
use safetensors::tensor::{TensorView, serialize_to_file};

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
