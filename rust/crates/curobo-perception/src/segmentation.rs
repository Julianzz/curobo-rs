// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collision-sphere segmentation for camera depth images and LiDAR points.

use crate::error::{PerceptionError, Result};
use crate::observation::{
    CameraObservation, CameraObservationView, LidarObservation, LidarObservationView,
    checked_frame_len, project_depth_into, transform_points, validate_intrinsics,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObservationKind {
    Camera,
    Lidar,
}

#[derive(Debug, Clone, Copy)]
struct MaskCfg {
    kind: ObservationKind,
    distance_threshold: f32,
}

struct CameraFrame<'a> {
    depth: &'a [f32],
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    pose: [f32; 7],
    depth_to_meter: f32,
}

/// A robot mask and a view of the source array with robot samples zeroed.
#[derive(Debug)]
pub struct RobotMask<'a> {
    mask: &'a [u8],
    filtered: &'a [f32],
}

impl<'a> RobotMask<'a> {
    /// `1` where the sample lies inside a collision sphere, `0` otherwise.
    pub fn mask(&self) -> &'a [u8] {
        self.mask
    }

    /// Depth image or point array with robot samples replaced by zero.
    pub fn filtered(&self) -> &'a [f32] {
        self.filtered
    }
}

/// Construct-once segmenter that consumes collision spheres as `[x, y, z, radius]`.
#[derive(Debug)]
pub struct RobotSegmenter {
    intrinsics: [f32; 9],
    distance_threshold: f32,
    height: usize,
    width: usize,
    points: Vec<f32>,
    camera_mask: Vec<u8>,
    camera_filtered: Vec<f32>,
    lidar_mask: Vec<u8>,
    lidar_filtered: Vec<f32>,
}

impl RobotSegmenter {
    /// Allocates camera buffers for `height x width` depth images.
    pub fn new(
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        distance_threshold: f32,
    ) -> Result<Self> {
        Self::with_lidar_capacity(height, width, intrinsics, distance_threshold, 0)
    }

    /// Allocates camera and LiDAR buffers; LiDAR observations may use at most `max_lidar_points`.
    pub fn with_lidar_capacity(
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
        distance_threshold: f32,
        max_lidar_points: usize,
    ) -> Result<Self> {
        validate_intrinsics(intrinsics)?;
        let frame_len = checked_frame_len(height, width)?;
        if !distance_threshold.is_finite() || distance_threshold < 0.0 {
            return Err(PerceptionError::InvalidConfig);
        }
        let point_count = frame_len.max(max_lidar_points);
        let point_len = point_count
            .checked_mul(3)
            .ok_or(PerceptionError::InvalidImageSize)?;
        Ok(Self {
            intrinsics,
            distance_threshold,
            height,
            width,
            points: vec![0.0; point_len],
            camera_mask: vec![0; frame_len],
            camera_filtered: vec![0.0; frame_len],
            lidar_mask: vec![0; max_lidar_points],
            lidar_filtered: vec![0.0; max_lidar_points * 3],
        })
    }

    /// Segments one camera depth image using spheres expressed in the robot frame.
    pub fn segment_camera(
        &mut self,
        observation: &CameraObservation,
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        self.segment_camera_frame(
            CameraFrame {
                depth: observation.depth(),
                height: observation.height(),
                width: observation.width(),
                intrinsics: observation.intrinsics(),
                pose: observation.pose(),
                depth_to_meter: observation.depth_to_meter(),
            },
            spheres,
        )
    }

    /// Segments one borrowed camera frame without copying its depth image.
    pub fn segment_camera_view(
        &mut self,
        observation: &CameraObservationView<'_>,
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        self.segment_camera_frame(
            CameraFrame {
                depth: observation.depth(),
                height: observation.height(),
                width: observation.width(),
                intrinsics: observation.intrinsics(),
                pose: observation.pose(),
                depth_to_meter: observation.depth_to_meter(),
            },
            spheres,
        )
    }

    fn segment_camera_frame(
        &mut self,
        frame: CameraFrame<'_>,
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        if frame.height != self.height
            || frame.width != self.width
            || frame.intrinsics != self.intrinsics
        {
            return Err(PerceptionError::InvalidShape);
        }
        project_depth_into(
            frame.depth,
            frame.width,
            frame.intrinsics,
            frame.depth_to_meter,
            &mut self.points,
        )?;
        transform_points(&mut self.points, frame.pose)?;
        mask_points(
            &self.points,
            spheres,
            frame.depth,
            1,
            MaskCfg {
                kind: ObservationKind::Camera,
                distance_threshold: self.distance_threshold,
            },
            &mut self.camera_mask,
            &mut self.camera_filtered,
        )?;
        Ok(RobotMask {
            mask: &self.camera_mask,
            filtered: &self.camera_filtered,
        })
    }

    /// Segments one LiDAR observation using spheres expressed in the robot frame.
    pub fn segment_lidar(
        &mut self,
        observation: &LidarObservation,
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        self.segment_lidar_points(observation.points(), observation.pose(), spheres)
    }

    /// Segments one borrowed LiDAR frame without copying its point array.
    pub fn segment_lidar_view(
        &mut self,
        observation: &LidarObservationView<'_>,
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        self.segment_lidar_points(observation.points(), observation.pose(), spheres)
    }

    fn segment_lidar_points(
        &mut self,
        values: &[f32],
        pose: [f32; 7],
        spheres: &[f32],
    ) -> Result<RobotMask<'_>> {
        if values.len() > self.lidar_filtered.len() {
            return Err(PerceptionError::InvalidShape);
        }
        self.points[..values.len()].copy_from_slice(values);
        transform_points(&mut self.points[..values.len()], pose)?;
        mask_points(
            &self.points[..values.len()],
            spheres,
            values,
            3,
            MaskCfg {
                kind: ObservationKind::Lidar,
                distance_threshold: self.distance_threshold,
            },
            &mut self.lidar_mask,
            &mut self.lidar_filtered,
        )?;
        Ok(RobotMask {
            mask: &self.lidar_mask,
            filtered: &self.lidar_filtered,
        })
    }
}

fn mask_points(
    points: &[f32],
    spheres: &[f32],
    values: &[f32],
    stride: usize,
    cfg: MaskCfg,
    mask: &mut [u8],
    filtered: &mut [f32],
) -> Result<()> {
    if spheres.is_empty()
        || !spheres.len().is_multiple_of(4)
        || !values.len().is_multiple_of(stride)
    {
        return Err(PerceptionError::InvalidShape);
    }
    if mask.len() * stride != values.len() || filtered.len() != values.len() {
        return Err(PerceptionError::InvalidShape);
    }
    for sphere in spheres.chunks_exact(4) {
        if !sphere.iter().all(|value| value.is_finite()) || sphere[3] < 0.0 {
            return Err(PerceptionError::InvalidSpheres);
        }
    }
    let count = values.len() / stride;
    if points.len() < 3 * count {
        return Err(PerceptionError::InvalidShape);
    }
    for index in 0..count {
        let base = 3 * index;
        let (px, py, pz) = (points[base], points[base + 1], points[base + 2]);
        let mut best_signed_distance = f32::NEG_INFINITY;
        for sphere in spheres.chunks_exact(4) {
            let dx = px - sphere[0];
            let dy = py - sphere[1];
            let dz = pz - sphere[2];
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            best_signed_distance = best_signed_distance.max(sphere[3] - distance);
        }
        let occupied = match cfg.kind {
            ObservationKind::Camera => values[index] > 0.0,
            ObservationKind::Lidar => true,
        };
        let is_robot = occupied && best_signed_distance > -cfg.distance_threshold;
        mask[index] = u8::from(is_robot);
        let value_start = index * stride;
        for offset in 0..stride {
            filtered[value_start + offset] = if is_robot {
                0.0
            } else {
                values[value_start + offset]
            };
        }
    }
    Ok(())
}
