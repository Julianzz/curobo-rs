// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projective texture mapping from RGB observations onto meshes and point sets.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/projector_texture.py`
//! (`ProjectiveTextureProjector.project_mesh`, `texture_occupied_voxels`) and the
//! `project_mesh_uvs_kernel` / `texture_depth_z_visible` helpers in
//! `.../kernel/builder/builder_mesh.py`.
//!
//! Selection keeps the Python rules:
//!
//! * A view is usable for a surface when the sample lands inside the image, sits
//!   within the projection depth range, and its camera-frame depth agrees with
//!   that view's visibility depth within the tolerance (an explicit value, or the
//!   adaptive `max(2 * voxel_size, 0.01 * depth)`).
//! * A triangle takes the visible view whose direction best opposes the face
//!   normal (`dot(face_normal, camera - center) > 0`, largest first). If that
//!   view cannot cover all of its three vertices, the next-best view is tried.
//! * A single point takes the nearest view that sees it.
//!
//! Unlike Python, no UV atlas is built: this crate has no texture-image channel
//! and its mesh carries per-vertex colors, so each vertex samples the pixel of
//! its own projection in the chosen view. The resulting colors match what the
//! Python atlas lookup would return for the same view.
//!
//! Python-oracle parity is G3-blocked in this workspace (no CUDA host, no Warp);
//! the fixtures in `tests/render_texture_golden.rs` pin analytic projections.

use crate::error::{PerceptionError, Result};
use crate::extractor_mesh::MeshView;
use crate::tsdf_geometry::RigidTransform;

/// Default nearest projected camera-frame depth in metres.
pub const TEXTURE_DEPTH_MINIMUM_M: f32 = 0.2;
/// Default farthest projected camera-frame depth in metres.
pub const TEXTURE_DEPTH_MAXIMUM_M: f32 = 15.0;
/// Adaptive tolerance floor in voxels (`2 * voxel_size`).
pub const TEXTURE_VOXEL_TOLERANCE_SCALE: f32 = 2.0;
/// Adaptive tolerance range fraction (`0.01 * depth`).
pub const TEXTURE_RANGE_TOLERANCE_SCALE: f32 = 0.01;

/// Projection limits and the depth-agreement tolerance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureProjectionConfig {
    /// Nearest camera-frame depth accepted for a projection, in metres.
    pub depth_minimum_distance: f32,
    /// Farthest camera-frame depth accepted for a projection, in metres.
    pub depth_maximum_distance: f32,
    /// Fixed visibility tolerance in metres, or `None` for the adaptive policy.
    pub depth_tolerance_m: Option<f32>,
    /// TSDF voxel size used by the adaptive tolerance.
    pub voxel_size: f32,
}

impl TextureProjectionConfig {
    /// Projector defaults: `0.2 m` to `15 m`, adaptive tolerance, `5 mm` voxels.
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
        if let Some(tolerance) = self.depth_tolerance_m
            && (!tolerance.is_finite() || tolerance < 0.0)
        {
            return Err(PerceptionError::InvalidConfig);
        }
        if !self.voxel_size.is_finite() || self.voxel_size <= 0.0 {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(())
    }

    /// Visibility tolerance in metres for a projection at `projected_z`.
    #[must_use]
    pub fn tolerance(&self, projected_z: f32) -> f32 {
        match self.depth_tolerance_m {
            Some(tolerance) => tolerance,
            None => (TEXTURE_VOXEL_TOLERANCE_SCALE * self.voxel_size)
                .max(TEXTURE_RANGE_TOLERANCE_SCALE * projected_z),
        }
    }
}

impl Default for TextureProjectionConfig {
    fn default() -> Self {
        Self {
            depth_minimum_distance: TEXTURE_DEPTH_MINIMUM_M,
            depth_maximum_distance: TEXTURE_DEPTH_MAXIMUM_M,
            depth_tolerance_m: None,
            voxel_size: crate::mapper_capacity::DEFAULT_VOXEL_SIZE_M,
        }
    }
}

/// One RGB observation with the depth image that gates its visibility.
///
/// `colors` and `visibility_depth` are row-major `height * width` images; a
/// non-positive visibility depth marks a pixel that saw no surface.
#[derive(Debug, Clone, Copy)]
pub struct TextureView<'a> {
    colors: &'a [[u8; 3]],
    visibility_depth: &'a [f32],
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    pose: [f32; 7],
}

impl<'a> TextureView<'a> {
    /// Validates one view's images, intrinsics, and camera pose.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidShape`] when the images do not match
    /// `height * width`, [`PerceptionError::InvalidImageSize`] for a zero
    /// dimension, [`PerceptionError::InvalidIntrinsics`] for non-positive focal
    /// lengths, and [`PerceptionError::InvalidPose`] for a non-finite or
    /// zero-length quaternion.
    pub fn new(
        colors: &'a [[u8; 3]],
        visibility_depth: &'a [f32],
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        pose: [f32; 7],
    ) -> Result<Self> {
        if height == 0 || width == 0 {
            return Err(PerceptionError::InvalidImageSize);
        }
        if colors.len() != height * width || visibility_depth.len() != height * width {
            return Err(PerceptionError::InvalidShape);
        }
        let [fx, _, cx, _, fy, cy, _, _, _] = intrinsics;
        if [fx, fy, cx, cy].into_iter().any(|value| !value.is_finite()) || fx <= 0.0 || fy <= 0.0 {
            return Err(PerceptionError::InvalidIntrinsics);
        }
        let [tx, ty, tz, qw, qx, qy, qz] = pose;
        let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        if [tx, ty, tz].into_iter().any(|value| !value.is_finite())
            || !norm.is_finite()
            || norm <= 0.0
        {
            return Err(PerceptionError::InvalidPose);
        }
        Ok(Self {
            colors,
            visibility_depth,
            height,
            width,
            intrinsics,
            pose,
        })
    }

    /// RGB pixels in row-major `[height * width, 3]`.
    #[must_use]
    pub fn colors(&self) -> &'a [[u8; 3]] {
        self.colors
    }

    /// Per-pixel visibility depth in the camera frame.
    #[must_use]
    pub fn visibility_depth(&self) -> &'a [f32] {
        self.visibility_depth
    }

    /// Image height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Image width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Row-major `[fx, 0, cx, 0, fy, cy, 0, 0, 1]` intrinsics.
    #[must_use]
    pub fn intrinsics(&self) -> [f32; 9] {
        self.intrinsics
    }

    /// Camera-to-world pose as `[x, y, z, qw, qx, qy, qz]`.
    #[must_use]
    pub fn pose(&self) -> [f32; 7] {
        self.pose
    }

    fn transform(&self) -> RigidTransform {
        RigidTransform::from_pose(self.pose)
    }

    /// Pixel `(px, py)` and camera-frame depth of a camera-frame point, or `None`
    /// when it falls outside the image plane or behind the camera.
    fn pixel(&self, camera_point: [f32; 3]) -> Option<(usize, usize, f32)> {
        let z = camera_point[2];
        if !z.is_finite() || z <= 0.0 {
            return None;
        }
        let [fx, _, cx, _, fy, cy, _, _, _] = self.intrinsics;
        let u = fx * camera_point[0] / z + cx;
        let v = fy * camera_point[1] / z + cy;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        if u < 0.0 || u >= self.width as f32 || v < 0.0 || v >= self.height as f32 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some((u.floor() as usize, v.floor() as usize, z))
    }

    fn depth_at(&self, px: usize, py: usize) -> f32 {
        self.visibility_depth[py * self.width + px]
    }

    fn color_at(&self, px: usize, py: usize) -> [u8; 3] {
        self.colors[py * self.width + px]
    }

    /// Visible pixel of a world point when the depth agrees with this view.
    fn visible_pixel(
        &self,
        world: [f32; 3],
        config: &TextureProjectionConfig,
    ) -> Option<(usize, usize, f32)> {
        let camera_point = self.transform().to_local(world);
        let (px, py, z) = self.pixel(camera_point)?;
        if z <= config.depth_minimum_distance || z > config.depth_maximum_distance {
            return None;
        }
        if !depth_visible(z, self.depth_at(px, py), config.tolerance(z)) {
            return None;
        }
        Some((px, py, z))
    }
}

/// Per-sample colors and their visibility mask.
#[derive(Debug, Clone, Copy)]
pub struct ProjectedTexture<'a> {
    colors: &'a [[u8; 3]],
    valid: &'a [u8],
}

impl<'a> ProjectedTexture<'a> {
    /// Sampled colors, `[len(), 3]`; `[0, 0, 0]` where nothing was visible.
    #[must_use]
    pub fn colors(&self) -> &'a [[u8; 3]] {
        self.colors
    }

    /// `1` where a view saw the sample, `0` otherwise.
    #[must_use]
    pub fn valid(&self) -> &'a [u8] {
        self.valid
    }

    /// Number of samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.colors.len()
    }

    /// Returns true when there was nothing to project.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    /// Number of samples a view actually saw.
    #[must_use]
    pub fn visible_count(&self) -> usize {
        self.valid.iter().filter(|&&flag| flag != 0).count()
    }
}

/// Projects RGB observations onto meshes and world points.
///
/// The projector owns its output buffers, so consecutive calls reuse their
/// capacity instead of reallocating.
#[derive(Debug)]
pub struct TextureProjector {
    config: TextureProjectionConfig,
    colors: Vec<[u8; 3]>,
    valid: Vec<u8>,
    candidates: Vec<(f32, usize)>,
}

impl TextureProjector {
    /// Builds a projector with empty output buffers.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidDepthRange`],
    /// [`PerceptionError::InvalidConfig`] for settings outside the projection
    /// contract.
    pub fn new(config: TextureProjectionConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            colors: Vec::new(),
            valid: Vec::new(),
            candidates: Vec::new(),
        })
    }

    /// Projection limits and tolerance policy of this instance.
    #[must_use]
    pub fn config(&self) -> &TextureProjectionConfig {
        &self.config
    }

    /// Colors the vertices of `mesh` from the views that see them.
    ///
    /// A vertex keeps its mesh color when no view covers its triangle. The
    /// returned buffers are reused by the next projection call.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidConfig`] when `views` is empty; view
    /// contents are validated when each [`TextureView`] is built.
    pub fn project_mesh_vertices<'a>(
        &'a mut self,
        mesh: &MeshView<'_>,
        views: &[TextureView<'_>],
    ) -> Result<ProjectedTexture<'a>> {
        if views.is_empty() {
            return Err(PerceptionError::InvalidConfig);
        }
        let count = mesh.vertices().len();
        self.colors.clear();
        self.colors.extend_from_slice(mesh.colors());
        self.valid.clear();
        self.valid.resize(count, 0);
        if count == 0 {
            return Ok(self.view(count));
        }
        let triangles = mesh.triangles();
        let vertices = mesh.vertices();
        for triangle in triangles {
            let [i0, i1, i2] = [
                triangle[0] as usize,
                triangle[1] as usize,
                triangle[2] as usize,
            ];
            let (Some(&v0), Some(&v1), Some(&v2)) =
                (vertices.get(i0), vertices.get(i1), vertices.get(i2))
            else {
                return Err(PerceptionError::InvalidShape);
            };
            let center = [
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0,
            ];
            let edge1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let edge2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let face_normal = [
                edge1[1] * edge2[2] - edge1[2] * edge2[1],
                edge1[2] * edge2[0] - edge1[0] * edge2[2],
                edge1[0] * edge2[1] - edge1[1] * edge2[0],
            ];
            self.candidates.clear();
            for (view_index, view) in views.iter().enumerate() {
                if view.visible_pixel(center, &self.config).is_none() {
                    continue;
                }
                let camera_position = view.transform().to_world([0.0; 3]);
                let viewing = [
                    camera_position[0] - center[0],
                    camera_position[1] - center[1],
                    camera_position[2] - center[2],
                ];
                let length_sq =
                    viewing[0] * viewing[0] + viewing[1] * viewing[1] + viewing[2] * viewing[2];
                if length_sq <= 1.0e-20 {
                    continue;
                }
                let length = length_sq.sqrt();
                let score = (face_normal[0] * viewing[0]
                    + face_normal[1] * viewing[1]
                    + face_normal[2] * viewing[2])
                    / length;
                if score > 0.0 {
                    self.candidates.push((score, view_index));
                }
            }
            self.candidates
                .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for candidate in 0..self.candidates.len() {
                let view = &views[self.candidates[candidate].1];
                let Some(sampled) = sample_triangle(view, &self.config, [v0, v1, v2]) else {
                    continue;
                };
                for (slot, color) in [i0, i1, i2].into_iter().zip(sampled) {
                    self.colors[slot] = color;
                    self.valid[slot] = 1;
                }
                break;
            }
        }
        Ok(self.view(count))
    }

    /// Colors world points from the nearest view that sees each one.
    ///
    /// This is the port's `texture_occupied_voxels`: pass
    /// `OccupiedVoxels::centers()` as `points`.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidConfig`] when `views` is empty; view
    /// contents are validated when each [`TextureView`] is built.
    pub fn project_points<'a>(
        &'a mut self,
        points: &[[f32; 3]],
        views: &[TextureView<'_>],
    ) -> Result<ProjectedTexture<'a>> {
        if views.is_empty() {
            return Err(PerceptionError::InvalidConfig);
        }
        let count = points.len();
        self.colors.clear();
        self.colors.resize(count, [0, 0, 0]);
        self.valid.clear();
        self.valid.resize(count, 0);
        for (slot, point) in points.iter().enumerate() {
            let mut best_depth = f32::INFINITY;
            for view in views {
                let Some((px, py, z)) = view.visible_pixel(*point, &self.config) else {
                    continue;
                };
                if z < best_depth {
                    best_depth = z;
                    self.colors[slot] = view.color_at(px, py);
                    self.valid[slot] = 1;
                }
            }
        }
        Ok(self.view(count))
    }

    fn view(&self, count: usize) -> ProjectedTexture<'_> {
        ProjectedTexture {
            colors: &self.colors[..count],
            valid: &self.valid[..count],
        }
    }
}

fn depth_visible(projected_z: f32, visibility_depth: f32, tolerance: f32) -> bool {
    projected_z.is_finite()
        && visibility_depth.is_finite()
        && projected_z > 0.0
        && visibility_depth > 0.0
        && (projected_z - visibility_depth).abs() <= tolerance
}

/// Samples all three vertices of one triangle in one view, or `None` when any of
/// them is outside the image, out of range, or occluded.
fn sample_triangle(
    view: &TextureView<'_>,
    config: &TextureProjectionConfig,
    vertices: [[f32; 3]; 3],
) -> Option<[[u8; 3]; 3]> {
    let mut colors = [[0_u8; 3]; 3];
    for (slot, vertex) in vertices.iter().enumerate() {
        let (px, py, _) = view.visible_pixel(*vertex, config)?;
        colors[slot] = view.color_at(px, py);
    }
    Some(colors)
}
