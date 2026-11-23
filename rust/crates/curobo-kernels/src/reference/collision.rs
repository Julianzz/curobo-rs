// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Self-collision reference, mirroring
//! `curobolib/kernels/geometry/self_collision` and
//! `curobo-collision/src/collision.rs`.

use curobo_gpu::{GpuError, KernelContext};

use super::math::vec4;
use super::{extents, read_vec, scalars, write_vec};

/// Sphere-pair metric `(r_i + r_j)^2 - |c_i - c_j|^2`, zero for an inactive sphere.
///
/// A positive metric means the pair overlaps; an inactive sphere (negative
/// radius) never contributes, exactly as the collision table marks a disabled
/// sphere.
pub(crate) fn pair_metric(first: [f32; 4], second: [f32; 4]) -> f32 {
    if first[3] < 0.0 || second[3] < 0.0 {
        return 0.0;
    }
    let radius = first[3] + second[3];
    let dx = first[0] - second[0];
    let dy = first[1] - second[1];
    let dz = first[2] - second[2];
    radius * radius - (dx * dx + dy * dy + dz * dz)
}

/// Reduces the pair metric per state: mode `0` is the most penetrating pair
/// (`SELF_COLLISION_MAX`), mode `1` accumulates every penetrating pair
/// (`SELF_COLLISION_SUM`). Both report `0.5 * weight * metric`, the value the
/// collision query publishes as its distance.
pub fn self_collision_metric(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, spheres, pairs) = (params.batch, params.spheres, params.pairs);
    let scalar_values = scalars(context, 1)?.to_vec();
    let weight = scalar_values[0];
    let mode = scalar_values[1];
    let sphere_data = read_vec(context, 2, batch * spheres * 4)?;
    let pair_data = read_vec(context, 3, pairs * 2)?;
    let mut out = vec![0.0f32; batch];

    for (row, slot) in out.iter_mut().enumerate().take(batch) {
        let mut maximum = 0.0f32;
        let mut total = 0.0f32;
        for pair in 0..pairs {
            let first = pair_data[pair * 2] as usize;
            let second = pair_data[pair * 2 + 1] as usize;
            if first >= spheres || second >= spheres {
                return Err(GpuError::InvalidKernel {
                    key: context.key(),
                    reason: "a sphere pair names a sphere outside the sphere set",
                });
            }
            let metric = pair_metric(
                vec4(&sphere_data, (row * spheres + first) * 4),
                vec4(&sphere_data, (row * spheres + second) * 4),
            );
            if metric > 0.0 {
                maximum = maximum.max(metric);
                total += metric;
            }
        }
        let metric = if mode < 0.5 { maximum } else { total };
        *slot = 0.5 * weight * metric;
    }
    write_vec(context, 4, &out)
}
