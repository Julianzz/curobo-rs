// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_perception::{Mapper as PerceptionMapper, MapperConfig};
use pyo3::prelude::*;

use crate::error::value_error;

#[pyclass(module = "curobo_py._native")]
pub(crate) struct Mapper {
    mapper: PerceptionMapper,
}

#[pymethods]
impl Mapper {
    #[new]
    fn new(grid_shape: [u32; 3]) -> PyResult<Self> {
        let mapper = PerceptionMapper::new(MapperConfig::new(grid_shape))
            .map_err(|error| value_error("construct mapper", error))?;
        Ok(Self { mapper })
    }

    #[getter]
    fn integrated_frames(&self) -> u32 {
        self.mapper.integrated_frames()
    }

    fn compute_esdf(&mut self) -> Vec<f32> {
        self.mapper.compute_esdf().to_vec()
    }

    fn checkpoint(&self) -> Vec<u8> {
        self.mapper.checkpoint_bytes()
    }

    fn restore(&mut self, bytes: Vec<u8>) -> PyResult<()> {
        self.mapper
            .import_checkpoint_bytes(&bytes)
            .map_err(|error| value_error("restore mapper checkpoint", error))
    }

    fn reset(&mut self) {
        self.mapper.reset();
    }
}
