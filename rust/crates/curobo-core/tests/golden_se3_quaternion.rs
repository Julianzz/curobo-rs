// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use curobo_core::{Mat3, Quat, Se3, Vec3};
use curobo_parity::TensorSet;

const TOLERANCE: f32 = 1.0e-6;
const POSE_WIDTH: usize = 7;

fn load() -> TensorSet {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/golden/analytical/se3_quaternion.safetensors");
    TensorSet::from_safetensors_file(&path).expect("se3_quaternion fixture loads")
}

fn tensor<'a>(set: &'a TensorSet, name: &str) -> &'a [f32] {
    set.get(name)
        .unwrap_or_else(|| panic!("missing fixture tensor {name}"))
        .f32_data()
        .unwrap_or_else(|| panic!("fixture tensor {name} is not f32"))
}

fn chunks<const N: usize>(values: &[f32]) -> Vec<[f32; N]> {
    values
        .chunks_exact(N)
        .map(|chunk| {
            let mut row = [0.0f32; N];
            row.copy_from_slice(chunk);
            row
        })
        .collect()
}

fn quaternions(values: &[f32]) -> Vec<Quat> {
    chunks::<4>(values)
        .into_iter()
        .map(|chunk| Quat::from_array(chunk).expect("finite quaternion"))
        .collect()
}

fn poses(values: &[f32]) -> Vec<Se3> {
    chunks::<POSE_WIDTH>(values)
        .into_iter()
        .map(|chunk| {
            Se3::from_position_quaternion(
                Vec3::from_array([chunk[0], chunk[1], chunk[2]]).expect("finite position"),
                Quat::from_array([chunk[3], chunk[4], chunk[5], chunk[6]])
                    .expect("finite quaternion"),
            )
            .expect("finite pose")
        })
        .collect()
}

fn assert_golden(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    let mut worst = 0.0f32;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= TOLERANCE,
            "{what}[{index}]: actual {actual} vs expected {expected} (abs error {error} > {TOLERANCE})"
        );
        worst = worst.max(error);
    }
    println!("{what}: max abs error {worst:e}");
}

#[test]
fn normalization_matches_the_golden_values() {
    let fixture = load();
    let raw = quaternions(tensor(&fixture, "quat_nonunit"));
    let expected = tensor(&fixture, "normalized");
    for (index, quat) in raw.iter().enumerate() {
        let normalized = quat.normalize().expect("usable norm");
        assert_golden(
            &normalized.to_array(),
            &expected[index * 4..(index + 1) * 4],
            &format!("normalized[{index}]"),
        );
    }
}

#[test]
fn hamilton_product_matches_the_golden_values() {
    let fixture = load();
    let left = quaternions(tensor(&fixture, "quat_a"));
    let right = quaternions(tensor(&fixture, "quat_b"));
    let expected = tensor(&fixture, "product");
    for (index, (left, right)) in left.iter().zip(&right).enumerate() {
        assert_golden(
            &(*left * *right).to_array(),
            &expected[index * 4..(index + 1) * 4],
            &format!("product[{index}]"),
        );
    }
}

#[test]
fn pose_to_matrix_matches_the_golden_matrices() {
    let fixture = load();
    let poses = poses(tensor(&fixture, "pose_a"));
    let expected = tensor(&fixture, "matrix");
    let expected_rotation = tensor(&fixture, "matrix_rot");
    for (index, pose) in poses.iter().enumerate() {
        let matrix: Vec<f32> = pose.to_matrix().into_iter().flatten().collect();
        assert_golden(
            &matrix,
            &expected[index * 16..(index + 1) * 16],
            &format!("matrix[{index}]"),
        );
        let rotation: Vec<f32> = pose.rotation().to_rows().into_iter().flatten().collect();
        assert_golden(
            &rotation,
            &expected_rotation[index * 9..(index + 1) * 9],
            &format!("matrix_rot[{index}]"),
        );
    }
}

#[test]
fn matrix_to_quaternion_matches_the_golden_values() {
    let fixture = load();
    let matrices = chunks::<9>(tensor(&fixture, "matrix_rot"));
    let expected = tensor(&fixture, "quat_from_matrix");
    for (index, rows) in matrices.iter().enumerate() {
        let matrix = Mat3::new([
            [rows[0], rows[1], rows[2]],
            [rows[3], rows[4], rows[5]],
            [rows[6], rows[7], rows[8]],
        ])
        .expect("finite matrix");
        let quaternion = matrix.to_quat().expect("rotation matrix");
        assert_golden(
            &quaternion.to_array(),
            &expected[index * 4..(index + 1) * 4],
            &format!("quat_from_matrix[{index}]"),
        );
    }
}

#[test]
fn pose_composition_matches_the_golden_values() {
    let fixture = load();
    let left = poses(tensor(&fixture, "pose_a"));
    let right = poses(tensor(&fixture, "pose_b"));
    let expected = tensor(&fixture, "pose_compose");
    for (index, (left, right)) in left.iter().zip(&right).enumerate() {
        let composed = left.compose(*right);
        let mut actual = composed.translation().to_array().to_vec();
        actual.extend(composed.quaternion().expect("rotation").to_array());
        assert_golden(
            &actual,
            &expected[index * POSE_WIDTH..(index + 1) * POSE_WIDTH],
            &format!("pose_compose[{index}]"),
        );
    }
}

#[test]
fn pose_inverse_matches_the_golden_values() {
    let fixture = load();
    let poses = poses(tensor(&fixture, "pose_a"));
    let expected = tensor(&fixture, "pose_inverse_a");
    for (index, pose) in poses.iter().enumerate() {
        let inverse = pose.inverse();
        let mut actual = inverse.translation().to_array().to_vec();
        actual.extend(inverse.quaternion().expect("rotation").to_array());
        assert_golden(
            &actual,
            &expected[index * POSE_WIDTH..(index + 1) * POSE_WIDTH],
            &format!("pose_inverse_a[{index}]"),
        );
    }
}

#[test]
fn point_transform_matches_the_golden_matrix() {
    let fixture = load();
    let poses = poses(tensor(&fixture, "pose_a"));
    let matrices = chunks::<16>(tensor(&fixture, "matrix"));
    let point = Vec3::new(0.31, -0.22, 0.57).expect("finite point");
    let p = point.to_array();
    for (index, pose) in poses.iter().enumerate() {
        let m = matrices[index];
        let expected = [
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
        ];
        assert_golden(
            &pose.transform_point(point).to_array(),
            &expected,
            &format!("transform_point[{index}]"),
        );
        let expected_vector = [
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2],
        ];
        assert_golden(
            &pose.transform_vector(point).to_array(),
            &expected_vector,
            &format!("transform_vector[{index}]"),
        );
    }
}

#[test]
fn quaternion_layout_is_wxyz() {
    let fixture = load();
    let poses = poses(tensor(&fixture, "pose_a"));
    let golden_quaternions = quaternions(tensor(&fixture, "quat_a"));
    let golden_rotations = tensor(&fixture, "matrix_rot");
    assert_eq!(Quat::IDENTITY.to_array(), [1.0, 0.0, 0.0, 0.0]);
    for (index, (pose, expected)) in poses.iter().zip(&golden_quaternions).enumerate() {
        let quaternion = pose.quaternion().expect("rotation");
        assert_golden(
            &quaternion.to_array(),
            &expected.to_array(),
            &format!("pose_a[{index}] quaternion"),
        );
        assert!((quaternion.w() - expected.w()).abs() <= TOLERANCE);
        for (actual, expected) in
            quaternion
                .vector()
                .to_array()
                .iter()
                .zip([expected.x(), expected.y(), expected.z()])
        {
            assert!((actual - expected).abs() <= TOLERANCE);
        }
        let rotation = pose.rotation();
        let rows = &golden_rotations[index * 9..(index + 1) * 9];
        assert_golden(
            &rotation.row(0).to_array(),
            &rows[0..3],
            &format!("rotation_row_x[{index}]"),
        );
        assert_golden(
            &rotation.column(0).to_array(),
            &[rows[0], rows[3], rows[6]],
            &format!("rotation_column_x[{index}]"),
        );
    }
}

#[test]
fn rotation_blocks_are_proper_rotations() {
    let fixture = load();
    for (index, rows) in chunks::<9>(tensor(&fixture, "matrix_rot"))
        .iter()
        .enumerate()
    {
        let matrix = Mat3::new([
            [rows[0], rows[1], rows[2]],
            [rows[3], rows[4], rows[5]],
            [rows[6], rows[7], rows[8]],
        ])
        .expect("finite matrix");
        matrix
            .validate_rotation()
            .unwrap_or_else(|error| panic!("matrix_rot[{index}] is not a rotation: {error}"));
    }
}
