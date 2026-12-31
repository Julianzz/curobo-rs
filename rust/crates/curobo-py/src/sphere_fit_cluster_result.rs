// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only Python view of [`curobo_collision::ClusterFitResult`].
//!
//! The Rust result owns its vectors, so this view stays valid after the fitter
//! that produced it runs another call. Every property is a getter: there is no
//! setter, and a caller cannot construct this type directly, so the reported
//! assignment and radii always describe the fit that produced them.

use curobo_collision::ClusterFitResult as CoreResult;
use pyo3::prelude::*;

use crate::error::value_error;

/// Spheres fitted to supplied cells, in the caller's point frame.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ClusterFitResult {
    pub(crate) inner: CoreResult,
}

impl ClusterFitResult {
    pub(crate) fn from_core(inner: CoreResult) -> Self {
        Self { inner }
    }
}

fn rotation_from_rows(context: &str, rows: &[Vec<f32>]) -> PyResult<Option<[[f32; 3]; 3]>> {
    if rows.is_empty() {
        return Ok(None);
    }
    if rows.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 rotation rows, got {}", rows.len()),
        ));
    }
    let mut rotation = [[0.0f32; 3]; 3];
    for (index, row) in rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("rotation row {index} must have 3 values, got {}", row.len()),
            ));
        }
        rotation[index] = [row[0], row[1], row[2]];
    }
    Ok(Some(rotation))
}

#[pymethods]
impl ClusterFitResult {
    /// One slot per requested sphere as `[x, y, z, radius]`; radius `-1.0`
    /// disables a slot that received no cell.
    #[getter]
    fn spheres(&self) -> Vec<Vec<f32>> {
        self.inner
            .spheres
            .iter()
            .map(|sphere| sphere.to_vec())
            .collect()
    }

    /// Number of enabled slots.
    #[getter]
    fn active_count(&self) -> usize {
        self.inner.active_count
    }

    /// Cells assigned to each slot, in slot order.
    #[getter]
    fn group_cell_counts(&self) -> Vec<usize> {
        self.inner.group_cell_counts.clone()
    }

    /// Slot index of every input cell, in input order.
    #[getter]
    fn cell_groups(&self) -> Vec<usize> {
        self.inner.cell_groups.clone()
    }

    /// Whether the supplied cells are fully enclosed by the reported spheres.
    ///
    /// `voxel_size` and `voxel_rotation` must be the values the fit received;
    /// `voxel_rotation` is a 3x3 row-major matrix of cube-axis columns, or
    /// `None` for identity (axis-aligned) cells.
    #[pyo3(signature = (cells, voxel_size, voxel_rotation=None))]
    fn cells_are_contained(
        &self,
        cells: &Bound<'_, PyAny>,
        voxel_size: f32,
        voxel_rotation: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let rows =
            crate::marshal::extract_f32_rows(cells, "ClusterFitResult.cells_are_contained.cells")?;
        let points = crate::marshal::require_columns(
            "ClusterFitResult.cells_are_contained.cells",
            &rows,
            3,
        )?;
        let cells: Vec<[f32; 3]> = points
            .into_iter()
            .map(|row| [row[0], row[1], row[2]])
            .collect();
        let rotation = match voxel_rotation {
            Some(value) => {
                let rows = crate::marshal::extract_f32_rows(
                    value,
                    "ClusterFitResult.cells_are_contained.voxel_rotation",
                )?;
                rotation_from_rows("ClusterFitResult.cells_are_contained.voxel_rotation", &rows)?
            }
            None => None,
        };
        Ok(self.inner.cells_are_contained(&cells, voxel_size, rotation))
    }

    fn __repr__(&self) -> String {
        format!(
            "ClusterFitResult(active_count={}, spheres={})",
            self.inner.active_count,
            self.inner.spheres.len()
        )
    }
}
