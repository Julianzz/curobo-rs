// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier 1 depth checks against `synthetic_depth.safetensors`.
//!
//! Oracle: `rust/tools/export_golden.py` generates the fixture by closed-form
//! float64 ray casting. `rust/fixtures/golden/manifest.json` pins it at
//! `atol=2e-6`, `rtol=1e-6` with CPU multiplier 1.0; the task's acceptance uses
//! the looser 1e-4 threshold applied below. The Python-oracle mapper suite is
//! G3-blocked because no CUDA host is available in this workspace.

use std::path::{Path, PathBuf};

use curobo_perception::{
    CameraObservation, DepthFilter, FilterDepthConfig, LidarObservation, PerceptionError,
    RobotSegmenter,
};
use safetensors::tensor::SafeTensors;

const HEIGHT: usize = 48;
const WIDTH: usize = 64;
const PIXELS: usize = HEIGHT * WIDTH;
const TOL: f32 = 1e-4;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../rust/fixtures/golden")
}

struct Fixture {
    depth: Vec<f32>,
    valid: Vec<u8>,
    world_points: Vec<f32>,
    intrinsics: [f32; 9],
    pose: [f32; 7],
}

fn f32_tensor(parsed: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let view = parsed.tensor(name).expect("fixture tensor exists");
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name} is float32");
    view.data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect()
}

fn load_fixture() -> Fixture {
    let bytes = std::fs::read(golden_dir().join("analytical/synthetic_depth.safetensors"))
        .expect("the committed synthetic_depth fixture is readable");
    let parsed = SafeTensors::deserialize(&bytes).expect("the fixture is valid safetensors");
    let valid_view = parsed.tensor("valid_mask").expect("valid_mask exists");
    assert_eq!(
        valid_view.dtype(),
        safetensors::Dtype::U8,
        "valid_mask is uint8"
    );
    let intrinsics = f32_tensor(&parsed, "intrinsics");
    let pose = f32_tensor(&parsed, "camera_pose");
    assert_eq!(intrinsics.len(), 9);
    assert_eq!(pose.len(), 7);
    Fixture {
        depth: f32_tensor(&parsed, "depth"),
        valid: valid_view.data().to_vec(),
        world_points: f32_tensor(&parsed, "world_points"),
        intrinsics: intrinsics.try_into().expect("intrinsics has nine values"),
        pose: pose.try_into().expect("pose has seven values"),
    }
}

fn pass_through_config() -> FilterDepthConfig {
    FilterDepthConfig {
        depth_minimum_distance: 0.05,
        depth_maximum_distance: 1.5,
        flying_pixel_threshold: None,
        bilateral_kernel_size: None,
        bilateral_sigma_spatial: 1.0,
        bilateral_sigma_depth: 1.0,
    }
}

#[test]
fn depth_golden_fixture_pass_through_and_reprojection() {
    let fixture = load_fixture();
    let mut filter = DepthFilter::new(HEIGHT, WIDTH, 1, pass_through_config()).unwrap();
    let result = filter.filter(&fixture.depth).unwrap();
    assert_eq!(result.depth().len(), PIXELS);
    assert_eq!(result.mask().len(), PIXELS);
    for index in 0..PIXELS {
        assert_eq!(
            result.mask()[index],
            fixture.valid[index],
            "mask differs at pixel {index}"
        );
        if fixture.valid[index] == 1 {
            assert!(
                (result.depth()[index] - fixture.depth[index]).abs() <= TOL,
                "depth differs at pixel {index}"
            );
        } else {
            assert_eq!(result.depth()[index], 0.0, "invalid pixel is zeroed");
        }
    }

    let observation = CameraObservation::new(
        &fixture.depth,
        HEIGHT,
        WIDTH,
        fixture.intrinsics,
        fixture.pose,
        1.0,
    )
    .unwrap();
    let mut points = vec![0.0_f32; 3 * PIXELS];
    observation.project_depth_to_robot(&mut points).unwrap();
    for index in 0..PIXELS {
        if fixture.valid[index] == 0 {
            continue;
        }
        for axis in 0..3 {
            let actual = points[3 * index + axis];
            let expected = fixture.world_points[3 * index + axis];
            assert!(
                (actual - expected).abs() <= TOL,
                "world point differs at pixel {index}, axis {axis}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn depth_golden_zero_focal_length_is_typed_error() {
    let fixture = load_fixture();
    let mut intrinsics = fixture.intrinsics;
    intrinsics[0] = 0.0;
    assert_eq!(
        CameraObservation::new(&fixture.depth, HEIGHT, WIDTH, intrinsics, fixture.pose, 1.0,)
            .unwrap_err(),
        PerceptionError::InvalidIntrinsics
    );
    assert_eq!(
        RobotSegmenter::new(HEIGHT, WIDTH, intrinsics, 0.01).unwrap_err(),
        PerceptionError::InvalidIntrinsics
    );
}

#[test]
fn depth_golden_all_zero_depth_mask() {
    let zeros = vec![0.0_f32; PIXELS];
    let mut filter = DepthFilter::new(HEIGHT, WIDTH, 1, FilterDepthConfig::default()).unwrap();
    let result = filter.filter(&zeros).unwrap();
    assert!(result.mask().iter().all(|&value| value == 0));
    assert!(result.depth().iter().all(|&value| value == 0.0));
}

fn smooth_pass(
    source: &[f32],
    output: &mut [f32],
    radius: usize,
    sigma_spatial: f32,
    sigma_depth: f32,
    axis: Option<bool>,
) {
    let height = HEIGHT;
    let width = WIDTH;
    let spatial_norm = 2.0 * sigma_spatial * sigma_spatial;
    let depth_norm = 2.0 * sigma_depth * sigma_depth;
    for row in 0..height {
        for col in 0..width {
            let center = source[row * width + col];
            let mut weight_sum = 0.0_f32;
            let mut value_sum = 0.0_f32;
            for offset in -(radius as isize)..=(radius as isize) {
                let (near_row, near_col) = match axis {
                    None => (row as isize + offset, col as isize + offset),
                    Some(true) => (row as isize, col as isize + offset),
                    Some(false) => (row as isize + offset, col as isize),
                };
                if axis.is_none() {
                    for second in -(radius as isize)..=(radius as isize) {
                        let neighbor_row = row as isize + offset;
                        let neighbor_col = col as isize + second;
                        if neighbor_row < 0
                            || neighbor_row >= height as isize
                            || neighbor_col < 0
                            || neighbor_col >= width as isize
                        {
                            continue;
                        }
                        let neighbor =
                            source[neighbor_row as usize * width + neighbor_col as usize];
                        let spatial =
                            (-((offset * offset + second * second) as f32) / spatial_norm).exp();
                        let difference = neighbor - center;
                        let range = (-(difference * difference) / depth_norm).exp();
                        let weight = spatial * range;
                        weight_sum += weight;
                        value_sum += weight * neighbor;
                    }
                    continue;
                }
                if near_row < 0
                    || near_row >= height as isize
                    || near_col < 0
                    || near_col >= width as isize
                {
                    continue;
                }
                let neighbor = source[near_row as usize * width + near_col as usize];
                let spatial = (-((offset * offset) as f32) / spatial_norm).exp();
                let difference = neighbor - center;
                let range = (-(difference * difference) / depth_norm).exp();
                let weight = spatial * range;
                weight_sum += weight;
                value_sum += weight * neighbor;
            }
            output[row * width + col] = if weight_sum > 1e-8 {
                value_sum / weight_sum
            } else {
                center
            };
        }
    }
}

fn reference_smooth(source: &[f32], radius: usize, separable: bool) -> Vec<f32> {
    let sigma_spatial = 1.5_f32;
    let sigma_depth = 0.5_f32;
    if separable {
        let mut horizontal = vec![0.0; source.len()];
        let mut vertical = vec![0.0; source.len()];
        smooth_pass(
            source,
            &mut horizontal,
            radius,
            sigma_spatial,
            sigma_depth,
            Some(true),
        );
        smooth_pass(
            &horizontal,
            &mut vertical,
            radius,
            sigma_spatial,
            sigma_depth,
            Some(false),
        );
        vertical
    } else {
        let mut output = vec![0.0; source.len()];
        smooth_pass(
            source,
            &mut output,
            radius,
            sigma_spatial,
            sigma_depth,
            None,
        );
        output
    }
}

#[test]
fn depth_golden_fused_and_separable_bilateral() {
    let mut source = vec![1.0_f32; PIXELS];
    source[24 * WIDTH + 32] = 1.5;
    let base = pass_through_config();
    let mut fused = DepthFilter::new(
        HEIGHT,
        WIDTH,
        1,
        FilterDepthConfig {
            bilateral_kernel_size: Some(5),
            bilateral_sigma_spatial: 1.5,
            bilateral_sigma_depth: 0.5,
            ..base
        },
    )
    .unwrap();
    let fused_result = fused.filter(&source).unwrap();
    assert!(fused_result.mask().iter().all(|&value| value == 1));
    let fused_expected = reference_smooth(&source, 2, false);
    for (index, expected) in fused_expected.iter().enumerate() {
        assert!(
            (fused_result.depth()[index] - expected).abs() <= TOL,
            "fused bilateral differs at pixel {index}"
        );
    }

    let mut separable = DepthFilter::new(
        HEIGHT,
        WIDTH,
        1,
        FilterDepthConfig {
            bilateral_kernel_size: Some(7),
            bilateral_sigma_spatial: 1.5,
            bilateral_sigma_depth: 0.5,
            ..base
        },
    )
    .unwrap();
    let separable_result = separable.filter(&source).unwrap();
    let separable_expected = reference_smooth(&source, 3, true);
    for (index, expected) in separable_expected.iter().enumerate() {
        assert!(
            (separable_result.depth()[index] - expected).abs() <= TOL,
            "separable bilateral differs at pixel {index}"
        );
    }
    assert!(
        separable_result.depth()[24 * WIDTH + 32] < source[24 * WIDTH + 32],
        "the spike is smoothed"
    );
}

#[test]
fn depth_golden_fused_rejects_invalid_centers_and_weights() {
    let config = FilterDepthConfig {
        flying_pixel_threshold: Some(0.5),
        bilateral_kernel_size: Some(5),
        bilateral_sigma_spatial: 2.0,
        bilateral_sigma_depth: 0.05,
        ..pass_through_config()
    };
    let mut filter = DepthFilter::new(HEIGHT, WIDTH, 1, config).unwrap();

    {
        let mut source = vec![1.0_f32; PIXELS];
        let out_of_range = 10 * WIDTH + 10;
        source[out_of_range] = 2.0;
        let result = filter.filter(&source).unwrap();
        assert_eq!(result.mask()[out_of_range], 0);
        assert_eq!(result.depth()[out_of_range], 0.0);
        for index in 0..PIXELS {
            if index == out_of_range {
                continue;
            }
            assert_eq!(result.mask()[index], 1, "pixel {index} stays valid");
            assert!(
                (result.depth()[index] - 1.0).abs() <= TOL,
                "out-of-range sample leaked into pixel {index}: {}",
                result.depth()[index]
            );
        }
    }

    {
        let mut source = vec![1.0_f32; PIXELS];
        let flying = 20 * WIDTH + 20;
        source[flying] = 1.2;
        let result = filter.filter(&source).unwrap();
        assert_eq!(result.mask()[flying], 0);
        assert_eq!(result.depth()[flying], 0.0);
    }
}

#[test]
fn depth_golden_robot_segmentation_camera_and_lidar() {
    let fixture = load_fixture();
    let observation = CameraObservation::new(
        &fixture.depth,
        HEIGHT,
        WIDTH,
        fixture.intrinsics,
        fixture.pose,
        1.0,
    )
    .unwrap();
    let mut points = vec![0.0_f32; 3 * PIXELS];
    observation.project_depth_to_robot(&mut points).unwrap();
    let target_index = (0..PIXELS)
        .find(|&index| fixture.valid[index] == 1 && index / WIDTH == HEIGHT / 2)
        .expect("a valid middle-row pixel exists");
    let target_base = 3 * target_index;
    let spheres = vec![
        points[target_base],
        points[target_base + 1],
        points[target_base + 2],
        0.05,
    ];
    let far_index = (0..PIXELS)
        .find(|&index| {
            fixture.valid[index] == 1
                && ((points[3 * index] - points[target_base]).powi(2)
                    + (points[3 * index + 1] - points[target_base + 1]).powi(2)
                    + (points[3 * index + 2] - points[target_base + 2]).powi(2))
                .sqrt()
                    > 0.3
        })
        .expect("a distant valid pixel exists");

    let mut segmenter =
        RobotSegmenter::with_lidar_capacity(HEIGHT, WIDTH, fixture.intrinsics, 0.01, PIXELS)
            .unwrap();
    let camera = segmenter.segment_camera(&observation, &spheres).unwrap();
    assert_eq!(camera.mask()[target_index], 1);
    assert_eq!(camera.filtered()[target_index], 0.0);
    assert_eq!(camera.mask()[far_index], 0);
    assert_eq!(camera.filtered()[far_index], fixture.depth[far_index]);

    let lidar = LidarObservation::new(&points, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap();
    let segmented = segmenter.segment_lidar(&lidar, &spheres).unwrap();
    assert_eq!(segmented.mask()[target_index], 1);
    assert_eq!(segmented.filtered()[3 * target_index], 0.0);
    assert_eq!(segmented.mask()[far_index], 0);
    assert_eq!(segmented.filtered()[3 * far_index], points[3 * far_index]);
}

#[test]
fn depth_golden_output_buffers_are_reused() {
    let fixture = load_fixture();
    let mut filter = DepthFilter::new(HEIGHT, WIDTH, 1, pass_through_config()).unwrap();
    let first = filter.filter(&fixture.depth).unwrap();
    let depth_ptr = first.depth().as_ptr();
    let mask_ptr = first.mask().as_ptr();
    let second = filter.filter(&fixture.depth).unwrap();
    assert_eq!(second.depth().as_ptr(), depth_ptr);
    assert_eq!(second.mask().as_ptr(), mask_ptr);
}
