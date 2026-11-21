// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_core::{Mat3, Quat, Se3, Vec3};
use proptest::prelude::*;

const TOLERANCE: f32 = 1.0e-5;

fn quat_strategy() -> impl Strategy<Value = Quat> {
    (-2.0f32..2.0, -2.0f32..2.0, -2.0f32..2.0, -2.0f32..2.0)
        .prop_filter_map("a quaternion with a usable norm", |(w, x, y, z)| {
            Quat::new(w, x, y, z).ok()?.normalize().ok()
        })
}

fn vec3_strategy() -> impl Strategy<Value = Vec3> {
    (-5.0f32..5.0, -5.0f32..5.0, -5.0f32..5.0)
        .prop_map(|(x, y, z)| Vec3::new(x, y, z).expect("finite components"))
}

fn se3_strategy() -> impl Strategy<Value = Se3> {
    (vec3_strategy(), quat_strategy()).prop_map(|(position, quaternion)| {
        Se3::from_position_quaternion(position, quaternion).expect("finite pose")
    })
}

fn assert_vec_close(actual: Vec3, expected: Vec3) {
    for (index, (actual, expected)) in actual
        .to_array()
        .iter()
        .zip(expected.to_array())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "component {index}: {actual} vs {expected}"
        );
    }
}

fn assert_quat_close(actual: Quat, expected: Quat) {
    for (index, (actual, expected)) in actual
        .to_array()
        .iter()
        .zip(expected.to_array())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "component {index}: {actual} vs {expected}"
        );
    }
}

fn assert_mat3_close(actual: Mat3, expected: Mat3) {
    for (row, (actual, expected)) in actual.to_rows().iter().zip(expected.to_rows()).enumerate() {
        for (column, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= TOLERANCE,
                "entry [{row}][{column}]: {actual} vs {expected}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn normalization_is_idempotent_and_canonical(quat in quat_strategy()) {
        let normalized = quat.normalize().expect("usable norm");
        prop_assert!((normalized.norm() - 1.0).abs() <= TOLERANCE);
        prop_assert!(normalized.w() >= 0.0);
        let again = normalized.normalize().expect("usable norm");
        prop_assert!(again.to_array().iter().zip(normalized.to_array()).all(|(a, b)| (a - b).abs() <= TOLERANCE));
    }

    #[test]
    fn hamilton_product_matches_the_matrix_product(
        left in quat_strategy(),
        right in quat_strategy(),
    ) {
        let product = (left * right).to_mat3().expect("product is not zero");
        let expected = left.to_mat3().expect("unit") * right.to_mat3().expect("unit");
        for (row, (actual, expected)) in product.to_rows().iter().zip(expected.to_rows()).enumerate() {
            for (column, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                prop_assert!(
                    (actual - expected).abs() <= TOLERANCE,
                    "entry [{}][{}]: {} vs {}", row, column, actual, expected
                );
            }
        }
    }

    #[test]
    fn inverse_is_the_transposed_rotation(quat in quat_strategy()) {
        let inverse = quat.inverse().expect("unit quaternion");
        let rotation = quat.to_mat3().expect("unit");
        let inverse_rotation = inverse.to_mat3().expect("unit");
        for (actual, expected) in inverse_rotation.to_rows().iter().zip(rotation.transpose().to_rows()) {
            for (actual, expected) in actual.iter().zip(expected) {
                prop_assert!((actual - expected).abs() <= TOLERANCE);
            }
        }
        let identity = (quat * inverse).normalize().expect("unit quaternion");
        prop_assert!(identity.to_array().iter().zip(Quat::IDENTITY.to_array()).all(|(a, b)| (a - b).abs() <= TOLERANCE));
    }

    #[test]
    fn composition_is_associative(
        first in se3_strategy(),
        second in se3_strategy(),
        third in se3_strategy(),
        point in vec3_strategy(),
    ) {
        let left = first.compose(second).compose(third);
        let right = first.compose(second.compose(third));
        assert_vec_close(left.translation(), right.translation());
        assert_mat3_close(left.rotation(), right.rotation());
        assert_vec_close(left.transform_point(point), right.transform_point(point));
    }

    #[test]
    fn inverse_round_trips_points_and_vectors(
        transform in se3_strategy(),
        point in vec3_strategy(),
        vector in vec3_strategy(),
    ) {
        let inverse = transform.inverse();
        assert_vec_close(
            inverse.transform_point(transform.transform_point(point)),
            point,
        );
        assert_vec_close(
            inverse.transform_vector(transform.transform_vector(vector)),
            vector,
        );
        assert_mat3_close(transform.compose(inverse).rotation(), Mat3::IDENTITY);
        assert_vec_close(transform.compose(inverse).translation(), Vec3::ZERO);
    }

    #[test]
    fn matrix_round_trip_preserves_the_transform(transform in se3_strategy()) {
        let round_trip = Se3::from_matrix(transform.to_matrix()).expect("rigid matrix");
        assert_mat3_close(round_trip.rotation(), transform.rotation());
        assert_vec_close(round_trip.translation(), transform.translation());
        assert_quat_close(
            round_trip.quaternion().expect("rotation"),
            transform.quaternion().expect("rotation"),
        );
    }

    #[test]
    fn quaternion_matrix_round_trip_preserves_the_rotation(quat in quat_strategy()) {
        let matrix = quat.to_mat3().expect("unit");
        assert_quat_close(matrix.to_quat().expect("rotation"), quat);
    }
}
