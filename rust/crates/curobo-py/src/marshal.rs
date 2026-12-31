// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared list-only argument marshalling for `curobo-py`.
//!
//! The thin bindings accept plain Python sequences so a caller never needs
//! NumPy: a list of lists, a tuple of tuples, or anything that exposes
//! `tolist()` (a NumPy array, for example) is read into owned Rust data. A
//! wrong Python type is reported as `TypeError`; a sequence of the right type
//! holding values that fail the contract stays a `ValueError`.

use pyo3::prelude::*;

use crate::error::{type_error, value_error};

/// Python type name of `value`, for error text.
pub(crate) fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Read a one-dimensional numeric sequence into `f32` values.
pub(crate) fn extract_f32_vec(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(values) = value.extract::<Vec<f32>>() {
        return Ok(values);
    }
    let list = value.call_method0("tolist").map_err(|_| {
        type_error(
            context,
            format!(
                "expected a numeric sequence (list, tuple, or array), got {}",
                type_name(value)
            ),
        )
    })?;
    list.extract::<Vec<f32>>()
        .map_err(|error| value_error(context, error))
}

/// Read a two-dimensional numeric sequence into `f32` rows.
pub(crate) fn extract_f32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<f32>>> {
    if let Ok(rows) = value.extract::<Vec<Vec<f32>>>() {
        return Ok(rows);
    }
    let list = value.call_method0("tolist").map_err(|_| {
        type_error(
            context,
            format!(
                "expected a 2D numeric sequence (list of lists or array), got {}",
                type_name(value)
            ),
        )
    })?;
    list.extract::<Vec<Vec<f32>>>()
        .map_err(|error| value_error(context, error))
}

/// Read a two-dimensional unsigned integer sequence into `u32` rows.
pub(crate) fn extract_u32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<u32>>> {
    if let Ok(rows) = value.extract::<Vec<Vec<u32>>>() {
        return Ok(rows);
    }
    let list = match value.call_method0("tolist") {
        Ok(list) => list,
        Err(_) => {
            // A flat sequence of indices is still a valid face list.
            return match value.extract::<Vec<u32>>() {
                Ok(values) => Ok(vec![values]),
                Err(_) => Err(type_error(
                    context,
                    format!(
                        "expected a 2D integer sequence (list of lists or array), got {}",
                        type_name(value)
                    ),
                )),
            };
        }
    };
    let rows = list
        .extract::<Vec<Vec<i64>>>()
        .map_err(|error| value_error(context, error))?;
    let mut converted = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for value in row {
            if !(0..=i64::from(u32::MAX)).contains(&value) {
                return Err(value_error(
                    context,
                    format!("row {index} has an out-of-range index {value}"),
                ));
            }
            values.push(value as u32);
        }
        converted.push(values);
    }
    Ok(converted)
}

/// Require an exact column count per row.
pub(crate) fn require_columns(
    context: &str,
    rows: &[Vec<f32>],
    columns: usize,
) -> PyResult<Vec<Vec<f32>>> {
    for (index, row) in rows.iter().enumerate() {
        if row.len() != columns {
            return Err(value_error(
                context,
                format!("row {index} must have {columns} values, got {}", row.len()),
            ));
        }
    }
    Ok(rows.to_vec())
}
