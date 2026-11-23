// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable depth range, flying-pixel, and bilateral filtering.

use crate::error::{PerceptionError, Result};
use crate::observation::checked_frame_len;

const WEIGHT_EPSILON: f32 = 1e-8;

#[derive(Debug, Clone, Copy)]
struct Shape {
    height: usize,
    width: usize,
}

#[derive(Debug, Clone, Copy)]
struct Axis {
    row_step: isize,
    col_step: isize,
}

const HORIZONTAL: Axis = Axis {
    row_step: 0,
    col_step: 1,
};
const VERTICAL: Axis = Axis {
    row_step: 1,
    col_step: 0,
};

#[derive(Debug, Clone, Copy)]
struct Plan {
    radius: Option<usize>,
    separable: bool,
    flying_tolerance: Option<f32>,
}

/// Settings for [`DepthFilter`], matching `FilterDepthConfig` in
/// `curobo/_src/perception/filter_depth.py`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterDepthConfig {
    /// Minimum accepted depth in metres.
    pub depth_minimum_distance: f32,
    /// Maximum accepted depth in metres.
    pub depth_maximum_distance: f32,
    /// Flying-pixel threshold in `[0, 1]`; `None` disables that check.
    pub flying_pixel_threshold: Option<f32>,
    /// Odd bilateral kernel width; `None` disables bilateral smoothing.
    /// Widths below seven use the fused path, seven or more use the separable path.
    pub bilateral_kernel_size: Option<usize>,
    /// Spatial sigma in pixels for the bilateral weights.
    pub bilateral_sigma_spatial: f32,
    /// Depth sigma in metres for the bilateral weights.
    pub bilateral_sigma_depth: f32,
}

impl Default for FilterDepthConfig {
    fn default() -> Self {
        Self {
            depth_minimum_distance: 0.1,
            depth_maximum_distance: 10.0,
            flying_pixel_threshold: Some(0.5),
            bilateral_kernel_size: Some(5),
            bilateral_sigma_spatial: 2.0,
            bilateral_sigma_depth: 0.05,
        }
    }
}

impl FilterDepthConfig {
    fn plan(&self) -> Result<Plan> {
        let min = self.depth_minimum_distance;
        let max = self.depth_maximum_distance;
        if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= min {
            return Err(PerceptionError::InvalidDepthRange);
        }
        if !self.bilateral_sigma_spatial.is_finite()
            || self.bilateral_sigma_spatial <= 0.0
            || !self.bilateral_sigma_depth.is_finite()
            || self.bilateral_sigma_depth <= 0.0
        {
            return Err(PerceptionError::InvalidConfig);
        }
        let radius = match self.bilateral_kernel_size {
            None => None,
            Some(size) => {
                if size == 0 || size % 2 == 0 {
                    return Err(PerceptionError::InvalidConfig);
                }
                Some(size / 2)
            }
        };
        let flying_tolerance = match self.flying_pixel_threshold {
            None => None,
            Some(threshold) => {
                if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                    return Err(PerceptionError::InvalidConfig);
                }
                let tolerance = 0.08_f32 * (0.005_f32 / 0.08_f32).powf(threshold);
                if !tolerance.is_finite() {
                    return Err(PerceptionError::InvalidConfig);
                }
                Some(tolerance)
            }
        };
        Ok(Plan {
            radius,
            separable: radius.is_some_and(|value| value >= 3),
            flying_tolerance,
        })
    }
}

/// Filtered depth and its valid-pixel mask, both views into reusable buffers.
#[derive(Debug)]
pub struct FilteredDepth<'a> {
    depth: &'a [f32],
    mask: &'a [u8],
}

impl<'a> FilteredDepth<'a> {
    /// Filtered depth in the same shape as the input. Invalid pixels are zero.
    pub fn depth(&self) -> &'a [f32] {
        self.depth
    }

    /// `1` for accepted depth pixels and `0` for rejected pixels.
    pub fn mask(&self) -> &'a [u8] {
        self.mask
    }
}

/// Construct-once depth filter with reusable output and scratch buffers.
///
/// An all-zero depth image is entirely rejected: every mask entry is `0` and every
/// filtered depth value is `0.0`.
#[derive(Debug)]
pub struct DepthFilter {
    config: FilterDepthConfig,
    shape: Shape,
    batch: usize,
    frame_len: usize,
    plan: Plan,
    filtered: Vec<f32>,
    mask: Vec<u8>,
    horizontal: Vec<f32>,
    vertical: Vec<f32>,
}

impl DepthFilter {
    /// Allocates buffers for `batch` images of `height x width` pixels.
    pub fn new(
        height: usize,
        width: usize,
        batch: usize,
        config: FilterDepthConfig,
    ) -> Result<Self> {
        let frame_len = checked_frame_len(height, width)?;
        if batch == 0 {
            return Err(PerceptionError::InvalidShape);
        }
        let total = frame_len
            .checked_mul(batch)
            .ok_or(PerceptionError::InvalidImageSize)?;
        let plan = config.plan()?;
        let (horizontal, vertical) = if plan.separable {
            (vec![0.0; total], vec![0.0; total])
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            config,
            shape: Shape { height, width },
            batch,
            frame_len,
            plan,
            filtered: vec![0.0; total],
            mask: vec![0; total],
            horizontal,
            vertical,
        })
    }

    /// Configuration used by this filter.
    pub fn config(&self) -> FilterDepthConfig {
        self.config
    }

    /// Image height accepted by [`Self::filter`].
    pub fn height(&self) -> usize {
        self.shape.height
    }

    /// Image width accepted by [`Self::filter`].
    pub fn width(&self) -> usize {
        self.shape.width
    }

    /// Number of batched images accepted by [`Self::filter`].
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Filters a packed `(batch * height * width)` depth array into reusable views.
    pub fn filter(&mut self, depth: &[f32]) -> Result<FilteredDepth<'_>> {
        if depth.len() != self.frame_len * self.batch {
            return Err(PerceptionError::InvalidShape);
        }
        for batch_index in 0..self.batch {
            let start = batch_index * self.frame_len;
            let end = start + self.frame_len;
            let source = &depth[start..end];
            let valid = &mut self.mask[start..end];
            if self.plan.separable {
                range_and_flying(
                    source,
                    &mut self.horizontal[start..end],
                    valid,
                    self.shape,
                    &self.config,
                    self.plan.flying_tolerance,
                );
                bilateral_1d(
                    &self.horizontal[start..end],
                    &mut self.vertical[start..end],
                    self.shape,
                    self.plan.radius.unwrap_or(0),
                    self.config.bilateral_sigma_spatial,
                    self.config.bilateral_sigma_depth,
                    HORIZONTAL,
                );
                bilateral_1d(
                    &self.vertical[start..end],
                    &mut self.filtered[start..end],
                    self.shape,
                    self.plan.radius.unwrap_or(0),
                    self.config.bilateral_sigma_spatial,
                    self.config.bilateral_sigma_depth,
                    VERTICAL,
                );
            } else {
                range_and_flying(
                    source,
                    &mut self.filtered[start..end],
                    &mut *valid,
                    self.shape,
                    &self.config,
                    self.plan.flying_tolerance,
                );
                if let Some(radius) = self.plan.radius {
                    bilateral_2d(
                        source,
                        &mut self.filtered[start..end],
                        &*valid,
                        self.shape,
                        radius,
                        &self.config,
                    );
                }
            }
        }
        Ok(FilteredDepth {
            depth: &self.filtered,
            mask: &self.mask,
        })
    }
}

fn in_range(value: f32, min: f32, max: f32) -> bool {
    (min..=max).contains(&value)
}

fn clamped_neighbor(
    source: &[f32],
    shape: Shape,
    row: usize,
    col: usize,
    di: isize,
    dj: isize,
) -> f32 {
    let last_row = shape.height as isize - 1;
    let last_col = shape.width as isize - 1;
    let neighbor_row = (row as isize + di).clamp(0, last_row) as usize;
    let neighbor_col = (col as isize + dj).clamp(0, last_col) as usize;
    source[neighbor_row * shape.width + neighbor_col]
}

fn range_and_flying(
    source: &[f32],
    output: &mut [f32],
    mask: &mut [u8],
    shape: Shape,
    config: &FilterDepthConfig,
    tolerance: Option<f32>,
) {
    let min = config.depth_minimum_distance;
    let max = config.depth_maximum_distance;
    for (row, source_row) in source.chunks_exact(shape.width).enumerate() {
        let start = row * shape.width;
        let output_row = &mut output[start..start + shape.width];
        let mask_row = &mut mask[start..start + shape.width];
        for (col, &depth) in source_row.iter().enumerate() {
            if !in_range(depth, min, max) {
                output_row[col] = 0.0;
                mask_row[col] = 0;
                continue;
            }
            let mut accepted = true;
            if let Some(tolerance) = tolerance {
                let mut max_difference = 0.0_f32;
                for (di, dj) in [(0_isize, -1_isize), (0, 1), (-1, 0), (1, 0)] {
                    let neighbor = clamped_neighbor(source, shape, row, col, di, dj);
                    let neighbor = if in_range(neighbor, min, max) {
                        neighbor
                    } else {
                        depth
                    };
                    max_difference = max_difference.max((depth - neighbor).abs());
                }
                accepted = max_difference <= tolerance * depth;
            }
            output_row[col] = if accepted { depth } else { 0.0 };
            mask_row[col] = u8::from(accepted);
        }
    }
}

fn bilateral_2d(
    source: &[f32],
    output: &mut [f32],
    mask: &[u8],
    shape: Shape,
    radius: usize,
    config: &FilterDepthConfig,
) {
    let radius = radius as isize;
    let min_depth = config.depth_minimum_distance;
    let max_depth = config.depth_maximum_distance;
    let spatial_norm = 2.0 * config.bilateral_sigma_spatial * config.bilateral_sigma_spatial;
    let depth_norm = 2.0 * config.bilateral_sigma_depth * config.bilateral_sigma_depth;
    for (row, source_row) in source.chunks_exact(shape.width).enumerate() {
        let start = row * shape.width;
        let output_row = &mut output[start..start + shape.width];
        let mask_row = &mask[start..start + shape.width];
        for (col, &center) in source_row.iter().enumerate() {
            // The mask already rejected out-of-range and flying-pixel centers; never
            // let the smoothing pass resurrect them.
            if mask_row[col] == 0 || !center.is_finite() {
                output_row[col] = 0.0;
                continue;
            }
            let mut weight_sum = 0.0_f32;
            let mut value_sum = 0.0_f32;
            for di in -radius..=radius {
                for dj in -radius..=radius {
                    let neighbor_row = row as isize + di;
                    let neighbor_col = col as isize + dj;
                    if neighbor_row < 0
                        || neighbor_row >= shape.height as isize
                        || neighbor_col < 0
                        || neighbor_col >= shape.width as isize
                    {
                        continue;
                    }
                    let neighbor =
                        source[neighbor_row as usize * shape.width + neighbor_col as usize];
                    // Match `filter_depth_fused_kernel`: out-of-range neighbors do not
                    // contribute to the bilateral weights.
                    if !in_range(neighbor, min_depth, max_depth) {
                        continue;
                    }
                    let offset = di * di + dj * dj;
                    let spatial = (-(offset as f32) / spatial_norm).exp();
                    let difference = neighbor - center;
                    let range = (-(difference * difference) / depth_norm).exp();
                    let weight = spatial * range;
                    weight_sum += weight;
                    value_sum += weight * neighbor;
                }
            }
            output_row[col] = if weight_sum > WEIGHT_EPSILON {
                value_sum / weight_sum
            } else {
                center
            };
        }
    }
}

fn bilateral_1d(
    source: &[f32],
    output: &mut [f32],
    shape: Shape,
    radius: usize,
    sigma_spatial: f32,
    sigma_depth: f32,
    axis: Axis,
) {
    let radius = radius as isize;
    let spatial_norm = 2.0 * sigma_spatial * sigma_spatial;
    let depth_norm = 2.0 * sigma_depth * sigma_depth;
    for (row, source_row) in source.chunks_exact(shape.width).enumerate() {
        let start = row * shape.width;
        let output_row = &mut output[start..start + shape.width];
        for (col, &center) in source_row.iter().enumerate() {
            if !center.is_finite() || center <= 0.0 {
                output_row[col] = 0.0;
                continue;
            }
            let mut weight_sum = 0.0_f32;
            let mut value_sum = 0.0_f32;
            for offset in -radius..=radius {
                let neighbor_row = row as isize + offset * axis.row_step;
                let neighbor_col = col as isize + offset * axis.col_step;
                if neighbor_row < 0
                    || neighbor_row >= shape.height as isize
                    || neighbor_col < 0
                    || neighbor_col >= shape.width as isize
                {
                    continue;
                }
                let neighbor = source[neighbor_row as usize * shape.width + neighbor_col as usize];
                if !neighbor.is_finite() || neighbor <= 0.0 {
                    continue;
                }
                let spatial = (-((offset * offset) as f32) / spatial_norm).exp();
                let difference = neighbor - center;
                let range = (-(difference * difference) / depth_norm).exp();
                let weight = spatial * range;
                weight_sum += weight;
                value_sum += weight * neighbor;
            }
            output_row[col] = if weight_sum > WEIGHT_EPSILON {
                value_sum / weight_sum
            } else {
                center
            };
        }
    }
}
