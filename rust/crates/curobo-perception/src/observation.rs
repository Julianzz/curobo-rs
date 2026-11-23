// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Camera and LiDAR observations built from caller-owned arrays.
//!
//! [`CameraObservation`] and [`LidarObservation`] own a copy of their arrays so a
//! frame can be stored. Recurring frames use [`CameraObservation::update_depth`] /
//! [`LidarObservation::update_points`] to rewrite the existing buffer, or the
//! borrowed [`CameraObservationView`] / [`LidarObservationView`] to read the
//! caller's array directly. Neither recurring path allocates.

use crate::error::{PerceptionError, Result};

/// Validated camera contract shared by owned and borrowed observations.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CameraParams {
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    pose: [f32; 7],
    depth_to_meter: f32,
}

impl CameraParams {
    fn for_frame(
        frame_len: usize,
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        pose: [f32; 7],
        depth_to_meter: f32,
    ) -> Result<Self> {
        let expected = checked_frame_len(height, width)?;
        if frame_len != expected {
            return Err(PerceptionError::InvalidShape);
        }
        validate_intrinsics(intrinsics)?;
        validate_pose(pose)?;
        if !depth_to_meter.is_finite() || depth_to_meter <= 0.0 {
            return Err(PerceptionError::InvalidIntrinsics);
        }
        Ok(Self {
            height,
            width,
            intrinsics,
            pose,
            depth_to_meter,
        })
    }

    fn frame_len(&self) -> usize {
        self.height * self.width
    }

    fn check_depth(&self, depth: &[f32]) -> Result<()> {
        if depth.len() != self.frame_len() {
            return Err(PerceptionError::InvalidShape);
        }
        Ok(())
    }

    fn project_depth(&self, depth: &[f32], points: &mut [f32]) -> Result<()> {
        project_depth_into(
            depth,
            self.width,
            self.intrinsics,
            self.depth_to_meter,
            points,
        )
    }

    fn project_depth_to_robot(&self, depth: &[f32], points: &mut [f32]) -> Result<()> {
        self.project_depth(depth, points)?;
        transform_points(points, self.pose)
    }
}

/// A depth camera observation that owns a row-major depth image, a 3x3 pinhole
/// intrinsics matrix, and a camera-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
#[derive(Debug, Clone)]
pub struct CameraObservation {
    depth: Vec<f32>,
    params: CameraParams,
}

impl CameraObservation {
    /// Copies a row-major `(height * width)` depth image and its camera contract.
    ///
    /// Focal lengths must be finite and positive; the depth scale must be finite and
    /// positive. A zero focal length is rejected with
    /// [`PerceptionError::InvalidIntrinsics`].
    ///
    /// This constructor allocates once for the owned image. For recurring frames,
    /// prefer [`Self::update_depth`] or [`Self::view`].
    pub fn new(
        depth: &[f32],
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        pose: [f32; 7],
        depth_to_meter: f32,
    ) -> Result<Self> {
        let params =
            CameraParams::for_frame(depth.len(), height, width, intrinsics, pose, depth_to_meter)?;
        Ok(Self {
            depth: depth.to_vec(),
            params,
        })
    }

    /// Rewrites the owned depth image in place for a new frame.
    ///
    /// `depth` must have exactly `height * width` values; the existing buffer is
    /// overwritten, so no allocation occurs.
    pub fn update_depth(&mut self, depth: &[f32]) -> Result<()> {
        self.params.check_depth(depth)?;
        self.depth.copy_from_slice(depth);
        Ok(())
    }

    /// Updates the camera-to-robot pose without reallocating.
    pub fn update_pose(&mut self, pose: [f32; 7]) -> Result<()> {
        validate_pose(pose)?;
        self.params.pose = pose;
        Ok(())
    }

    /// Borrowed, allocation-free view of this observation.
    pub fn view(&self) -> CameraObservationView<'_> {
        CameraObservationView {
            depth: &self.depth,
            params: self.params,
        }
    }

    /// Row-major depth image, length `height * width`.
    pub fn depth(&self) -> &[f32] {
        &self.depth
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.params.height
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.params.width
    }

    /// Row-major 3x3 pinhole intrinsics `[fx, 0, cx, 0, fy, cy, 0, 0, 1]`.
    pub fn intrinsics(&self) -> [f32; 9] {
        self.params.intrinsics
    }

    /// Camera-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&self) -> [f32; 7] {
        self.params.pose
    }

    /// Multiplicative conversion from stored depth values to metres.
    pub fn depth_to_meter(&self) -> f32 {
        self.params.depth_to_meter
    }

    /// Back-projects depth into camera-frame points `[x, y, z] * (height * width)`.
    ///
    /// Stored depth zero maps to the camera origin, matching the synthetic depth
    /// fixture's convention. The output slice is caller-owned and reused.
    pub fn project_depth(&self, points: &mut [f32]) -> Result<()> {
        self.params.project_depth(&self.depth, points)
    }

    /// Back-projects depth and transforms the points into the robot frame.
    pub fn project_depth_to_robot(&self, points: &mut [f32]) -> Result<()> {
        self.params.project_depth_to_robot(&self.depth, points)
    }
}

/// A borrowed camera frame that never copies its depth image.
///
/// Construct it once per frame over a caller-owned depth buffer; the observation
/// itself and its projections do not allocate.
#[derive(Debug, Clone, Copy)]
pub struct CameraObservationView<'a> {
    depth: &'a [f32],
    params: CameraParams,
}

impl<'a> CameraObservationView<'a> {
    /// Validates a borrowed row-major `(height * width)` depth image.
    ///
    /// Applies the same validation and typed errors as [`CameraObservation::new`]
    /// without copying the image.
    pub fn new(
        depth: &'a [f32],
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        pose: [f32; 7],
        depth_to_meter: f32,
    ) -> Result<Self> {
        let params =
            CameraParams::for_frame(depth.len(), height, width, intrinsics, pose, depth_to_meter)?;
        Ok(Self { depth, params })
    }

    /// Row-major depth image, length `height * width`.
    pub fn depth(&self) -> &'a [f32] {
        self.depth
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.params.height
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.params.width
    }

    /// Row-major 3x3 pinhole intrinsics `[fx, 0, cx, 0, fy, cy, 0, 0, 1]`.
    pub fn intrinsics(&self) -> [f32; 9] {
        self.params.intrinsics
    }

    /// Camera-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&self) -> [f32; 7] {
        self.params.pose
    }

    /// Multiplicative conversion from stored depth values to metres.
    pub fn depth_to_meter(&self) -> f32 {
        self.params.depth_to_meter
    }

    /// Back-projects the borrowed depth into caller-owned camera-frame points.
    pub fn project_depth(&self, points: &mut [f32]) -> Result<()> {
        self.params.project_depth(self.depth, points)
    }

    /// Back-projects the borrowed depth and transforms it into the robot frame.
    pub fn project_depth_to_robot(&self, points: &mut [f32]) -> Result<()> {
        self.params.project_depth_to_robot(self.depth, points)
    }
}

/// A LiDAR observation that owns a `[x, y, z]` point array and a sensor-to-robot pose.
#[derive(Debug, Clone)]
pub struct LidarObservation {
    points: Vec<f32>,
    pose: [f32; 7],
}

impl LidarObservation {
    /// Copies a flat point array whose length is a multiple of three.
    ///
    /// This constructor allocates once for the owned points. For recurring frames,
    /// prefer [`Self::update_points`] or [`Self::view`].
    pub fn new(points: &[f32], pose: [f32; 7]) -> Result<Self> {
        validate_points(points)?;
        validate_pose(pose)?;
        Ok(Self {
            points: points.to_vec(),
            pose,
        })
    }

    /// Rewrites the owned point array in place for a new frame.
    ///
    /// `points` must have the same length as the allocated array; no allocation
    /// occurs.
    pub fn update_points(&mut self, points: &[f32]) -> Result<()> {
        validate_points(points)?;
        if points.len() != self.points.len() {
            return Err(PerceptionError::InvalidShape);
        }
        self.points.copy_from_slice(points);
        Ok(())
    }

    /// Updates the sensor-to-robot pose without reallocating.
    pub fn update_pose(&mut self, pose: [f32; 7]) -> Result<()> {
        validate_pose(pose)?;
        self.pose = pose;
        Ok(())
    }

    /// Borrowed, allocation-free view of this observation.
    pub fn view(&self) -> LidarObservationView<'_> {
        LidarObservationView {
            points: &self.points,
            pose: self.pose,
        }
    }

    /// Flat sensor-frame points `[x, y, z]`.
    pub fn points(&self) -> &[f32] {
        &self.points
    }

    /// Sensor-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&self) -> [f32; 7] {
        self.pose
    }
}

/// A borrowed LiDAR frame that never copies its point array.
#[derive(Debug, Clone, Copy)]
pub struct LidarObservationView<'a> {
    points: &'a [f32],
    pose: [f32; 7],
}

impl<'a> LidarObservationView<'a> {
    /// Validates a borrowed flat point array whose length is a multiple of three.
    pub fn new(points: &'a [f32], pose: [f32; 7]) -> Result<Self> {
        validate_points(points)?;
        validate_pose(pose)?;
        Ok(Self { points, pose })
    }

    /// Flat sensor-frame points `[x, y, z]`.
    pub fn points(&self) -> &'a [f32] {
        self.points
    }

    /// Sensor-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&self) -> [f32; 7] {
        self.pose
    }
}

/// A borrowed LiDAR range image covering a full azimuth sweep.
///
/// Values are row-major `height * width` ranges in metres. Row 0 sits at
/// `elevation_range_rad[1]`, the last row at `elevation_range_rad[0]`, and the
/// azimuth of column 0 is `-pi`. A single-row image has no elevation axis and
/// is integrated as a horizontal ring, matching the Python LiDAR kernels.
#[derive(Debug, Clone, Copy)]
pub struct LidarRangeImage<'a> {
    ranges: &'a [f32],
    height: usize,
    width: usize,
    pose: [f32; 7],
    valid_range_m: [f32; 2],
    elevation_range_rad: [f32; 2],
}

impl<'a> LidarRangeImage<'a> {
    /// Validates a borrowed range image and its sensor contract.
    ///
    /// # Errors
    ///
    /// - [`PerceptionError::InvalidImageSize`] for a zero height or width.
    /// - [`PerceptionError::InvalidShape`] when `ranges` is not `height * width` long.
    /// - [`PerceptionError::InvalidPose`] for a non-finite pose or zero quaternion.
    /// - [`PerceptionError::InvalidConfig`] when the range or elevation limits are
    ///   non-finite, unordered, or the minimum range is negative.
    pub fn new(
        ranges: &'a [f32],
        height: usize,
        width: usize,
        pose: [f32; 7],
        valid_range_m: [f32; 2],
        elevation_range_rad: [f32; 2],
    ) -> Result<Self> {
        let expected = checked_frame_len(height, width)?;
        if ranges.len() != expected {
            return Err(PerceptionError::InvalidShape);
        }
        validate_pose(pose)?;
        let [min_range, max_range] = valid_range_m;
        if !min_range.is_finite()
            || !max_range.is_finite()
            || min_range < 0.0
            || max_range < min_range
        {
            return Err(PerceptionError::InvalidConfig);
        }
        let [min_elevation, max_elevation] = elevation_range_rad;
        if !min_elevation.is_finite() || !max_elevation.is_finite() || max_elevation < min_elevation
        {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(Self {
            ranges,
            height,
            width,
            pose,
            valid_range_m,
            elevation_range_rad,
        })
    }

    /// Range at a flat row-major index; `index` must be below `height * width`.
    pub fn range(&self, index: usize) -> f32 {
        self.ranges[index]
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Sensor-to-robot pose `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&self) -> [f32; 7] {
        self.pose
    }

    /// Inclusive `[minimum, maximum]` accepted range in metres.
    pub fn valid_range(&self) -> [f32; 2] {
        self.valid_range_m
    }

    /// Inclusive `[minimum, maximum]` elevation in radians.
    pub fn elevation_range(&self) -> [f32; 2] {
        self.elevation_range_rad
    }

    /// Returns true when `value` lies inside the sensor's valid range.
    pub fn range_valid(&self, value: f32) -> bool {
        value >= self.valid_range_m[0] && value <= self.valid_range_m[1]
    }
}

pub(crate) fn checked_frame_len(height: usize, width: usize) -> Result<usize> {
    if height == 0 || width == 0 {
        return Err(PerceptionError::InvalidImageSize);
    }
    height
        .checked_mul(width)
        .ok_or(PerceptionError::InvalidImageSize)
}

pub(crate) fn validate_intrinsics(intrinsics: [f32; 9]) -> Result<()> {
    let [fx, _, cx, _, fy, cy, _, _, _] = intrinsics;
    if !fx.is_finite() || !fy.is_finite() || fx <= 0.0 || fy <= 0.0 {
        return Err(PerceptionError::InvalidIntrinsics);
    }
    if !cx.is_finite() || !cy.is_finite() {
        return Err(PerceptionError::InvalidIntrinsics);
    }
    Ok(())
}

fn validate_points(points: &[f32]) -> Result<()> {
    if points.is_empty() || !points.len().is_multiple_of(3) {
        return Err(PerceptionError::InvalidShape);
    }
    Ok(())
}

pub(crate) fn validate_pose(pose: [f32; 7]) -> Result<()> {
    if !pose.iter().all(|value| value.is_finite()) {
        return Err(PerceptionError::InvalidPose);
    }
    let [_, _, _, w, x, y, z] = pose;
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(PerceptionError::InvalidPose);
    }
    Ok(())
}

pub(crate) fn project_depth_into(
    depth: &[f32],
    width: usize,
    intrinsics: [f32; 9],
    depth_to_meter: f32,
    points: &mut [f32],
) -> Result<()> {
    if points.len() != 3 * depth.len() {
        return Err(PerceptionError::InvalidShape);
    }
    let [fx, _, cx, _, fy, cy, _, _, _] = intrinsics;
    for (index, &stored) in depth.iter().enumerate() {
        let depth = stored * depth_to_meter;
        let u = (index % width) as f32;
        let v = (index / width) as f32;
        let base = 3 * index;
        points[base] = (u - cx) * depth / fx;
        points[base + 1] = (v - cy) * depth / fy;
        points[base + 2] = depth;
    }
    Ok(())
}

pub(crate) fn transform_points(points: &mut [f32], pose: [f32; 7]) -> Result<()> {
    validate_pose(pose)?;
    let [tx, ty, tz, qw, qx, qy, qz] = pose;
    let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    let (w, x, y, z) = (qw / norm, qx / norm, qy / norm, qz / norm);
    for point in points.chunks_exact_mut(3) {
        let vx = point[0];
        let vy = point[1];
        let vz = point[2];
        let cross_x = 2.0 * (y * vz - z * vy);
        let cross_y = 2.0 * (z * vx - x * vz);
        let cross_z = 2.0 * (x * vy - y * vx);
        point[0] = vx + w * cross_x + y * cross_z - z * cross_y + tx;
        point[1] = vy + w * cross_y + z * cross_x - x * cross_z + ty;
        point[2] = vz + w * cross_z + x * cross_y - y * cross_x + tz;
    }
    Ok(())
}
