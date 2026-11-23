// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block-sparse TSDF depth and normal rendering with visualization colormaps.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/renderer.py`:
//! `BlockSparseTSDFRenderer.render` (the `raycast_block_sparse_kernel` path) and
//! the `depth_to_colormap` / `normals_to_colormap` helpers. Every pixel sphere
//! traces the shared [`TsdfSampler`] into the pre-allocated [`RaycastBuffers`], so
//! a repeated render writes only into existing buffers.
//!
//! Python's `render_color`, `render_color_only`, and `render_shaded` sample an
//! integrated color grid that this crate does not carry (see the note in
//! `extractor_voxels`). Colors here come from
//! [`crate::TextureProjector`] instead: a consumer composes `render` with the
//! colormaps below, or textures an extracted mesh from RGB observations.
//!
//! Python-oracle parity is G3-blocked in this workspace (no CUDA host, no Warp);
//! the fixtures in `tests/render_texture_golden.rs` pin analytic images.

use crate::error::{PerceptionError, Result};
use crate::raycast_tsdf::{PixelRaycastSettings, RaycastBuffers, RaycastHits, TsdfSampler};
use crate::storage::BlockSparseStorage;

/// Default nearest rendered ray distance in metres.
pub const RENDER_DEPTH_MINIMUM_M: f32 = 0.2;
/// Default farthest rendered ray distance in metres.
pub const RENDER_DEPTH_MAXIMUM_M: f32 = 15.0;
/// Default minimum TSDF weight that counts as observed.
pub const RENDER_MINIMUM_TSDF_WEIGHT: f32 = 0.2;

/// Depth and observation limits for one render pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Nearest ray distance in metres.
    pub depth_minimum_distance: f32,
    /// Farthest ray distance in metres.
    pub depth_maximum_distance: f32,
    /// Minimum dynamic TSDF weight that counts as observed.
    pub minimum_tsdf_weight: f32,
}

impl RenderConfig {
    /// Renderer defaults: `0.2 m` to `15 m` with weight `0.2`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self) -> Result<()> {
        if !self.depth_minimum_distance.is_finite()
            || !self.depth_maximum_distance.is_finite()
            || self.depth_minimum_distance <= 0.0
            || self.depth_maximum_distance <= self.depth_minimum_distance
        {
            return Err(PerceptionError::InvalidDepthRange);
        }
        if !self.minimum_tsdf_weight.is_finite() || self.minimum_tsdf_weight <= 0.0 {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(())
    }
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            depth_minimum_distance: RENDER_DEPTH_MINIMUM_M,
            depth_maximum_distance: RENDER_DEPTH_MAXIMUM_M,
            minimum_tsdf_weight: RENDER_MINIMUM_TSDF_WEIGHT,
        }
    }
}

/// Renders depth, normals, and a hit mask from block-sparse TSDF storage.
///
/// One renderer per storage instance: the raycast buffers grow to the largest
/// requested image and are then reused, so steady-state renders allocate
/// nothing.
#[derive(Debug)]
pub struct TsdfRenderer {
    config: RenderConfig,
    buffers: RaycastBuffers,
    pixel_capacity: usize,
}

impl TsdfRenderer {
    /// Builds a renderer with no pixel buffers reserved yet.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidDepthRange`] or
    /// [`PerceptionError::InvalidConfig`] for settings outside the render
    /// contract.
    pub fn new(config: RenderConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            buffers: RaycastBuffers::new(0),
            pixel_capacity: 0,
        })
    }

    /// Render limits of this instance.
    #[must_use]
    pub fn config(&self) -> &RenderConfig {
        &self.config
    }

    /// Reserves buffers for `pixels` rows so the next render allocates nothing.
    pub fn reserve(&mut self, pixels: usize) {
        self.buffers.reserve(pixels);
        self.pixel_capacity = self.pixel_capacity.max(pixels);
    }

    /// Rows the raycast buffers can currently hold.
    #[must_use]
    pub fn pixel_capacity(&self) -> usize {
        self.pixel_capacity
    }

    /// Renders one camera into the reusable buffers.
    ///
    /// Row order is `py * width + px`; `depths` holds the camera-frame `z` of each
    /// hit, and rows without a hit are cleared, so the returned mask is
    /// authoritative.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidImageSize`],
    /// [`PerceptionError::InvalidIntrinsics`], [`PerceptionError::InvalidPose`], or
    /// [`PerceptionError::InvalidDepthRange`] for inputs outside the camera
    /// contract.
    pub fn render<'a>(
        &'a mut self,
        storage: &BlockSparseStorage,
        intrinsics: [f32; 9],
        pose: [f32; 7],
        image_shape: (usize, usize),
    ) -> Result<RaycastHits<'a>> {
        let settings = PixelRaycastSettings {
            height: image_shape.0,
            width: image_shape.1,
            intrinsics,
            pose,
            depth_minimum_distance: self.config.depth_minimum_distance,
            depth_maximum_distance: self.config.depth_maximum_distance,
        };
        let sampler = TsdfSampler::new(storage, self.config.minimum_tsdf_weight);
        let pixels = image_shape.0 * image_shape.1;
        let hits = sampler.raycast_pixels(&settings, &mut self.buffers)?;
        self.pixel_capacity = self.pixel_capacity.max(pixels);
        Ok(hits)
    }
}

/// Writes the Python `depth_to_colormap` turbo ramp into `out`.
///
/// `out` must be one row per pixel; invalid pixels receive `[0, 0, 0]`.
///
/// # Errors
///
/// Returns [`PerceptionError::InvalidShape`] when `out` does not match
/// `depths` and [`PerceptionError::InvalidDepthRange`] for a non-finite or
/// reversed colormap range.
pub fn depth_to_colormap(
    depths: &[f32],
    mask: &[u8],
    depth_minimum_distance: f32,
    depth_maximum_distance: f32,
    out: &mut [[u8; 3]],
) -> Result<()> {
    if out.len() != depths.len() || mask.len() != depths.len() {
        return Err(PerceptionError::InvalidShape);
    }
    if !depth_minimum_distance.is_finite()
        || !depth_maximum_distance.is_finite()
        || depth_maximum_distance <= depth_minimum_distance
    {
        return Err(PerceptionError::InvalidDepthRange);
    }
    let span = depth_maximum_distance - depth_minimum_distance;
    for ((slot, &depth), &valid) in out.iter_mut().zip(depths).zip(mask) {
        if valid == 0 {
            *slot = [0, 0, 0];
            continue;
        }
        let t = ((depth - depth_minimum_distance) / span).clamp(0.0, 1.0);
        *slot = turbo(t);
    }
    Ok(())
}

/// Writes the Python `normals_to_colormap` mapping into `out`.
///
/// Each normal axis maps `[-1, 1]` onto `[0, 255]`; invalid pixels receive
/// `[128, 128, 128]`.
///
/// # Errors
///
/// Returns [`PerceptionError::InvalidShape`] when `out`, `mask`, and `normals`
/// disagree on their row count.
pub fn normals_to_colormap(normals: &[[f32; 3]], mask: &[u8], out: &mut [[u8; 3]]) -> Result<()> {
    if out.len() != normals.len() || mask.len() != normals.len() {
        return Err(PerceptionError::InvalidShape);
    }
    for ((slot, normal), &valid) in out.iter_mut().zip(normals).zip(mask) {
        if valid == 0 {
            *slot = [128, 128, 128];
            continue;
        }
        *slot = [channel(normal[0]), channel(normal[1]), channel(normal[2])];
    }
    Ok(())
}

fn channel(value: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = (((value.clamp(-1.0, 1.0) + 1.0) * 0.5) * 255.0) as u8;
    scaled
}

/// Polynomial turbo ramp from the Python `depth_to_colormap`.
fn turbo(t: f32) -> [u8; 3] {
    let r = 0.135_721_38
        + t * (4.615_392_6
            + t * (-42.660_323 + t * (132.131_08 + t * (-152.942_4 + t * 59.286_38))));
    let g = 0.091_402_61
        + t * (2.194_188_4
            + t * (4.842_966_6 + t * (-14.185_033 + t * (4.277_298_6 + t * 2.829_566))));
    let b = 0.106_673_3
        + t * (12.641_946 + t * (-60.582_05 + t * (110.362_77 + t * (-89.903_11 + t * 27.348_25))));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    [
        (r.clamp(0.0, 1.0) * 255.0) as u8,
        (g.clamp(0.0, 1.0) * 255.0) as u8,
        (b.clamp(0.0, 1.0) * 255.0) as u8,
    ]
}
