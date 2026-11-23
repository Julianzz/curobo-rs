// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kinematics references: forward kinematics, the geometric Jacobian, and the
//! collision sphere write, mirroring `curobolib/kernels/kinematics`.

use curobo_gpu::{GpuError, KernelContext};

use super::math::{axis_angle, cross, quat_mul, rotate, vec3};
use super::{extents, read_vec, scratch_vec, write_vec};

fn signed(values: &[f32], index: usize) -> i32 {
    values[index] as i32
}

fn vec7(values: &[f32], offset: usize) -> [f32; 7] {
    [
        values[offset],
        values[offset + 1],
        values[offset + 2],
        values[offset + 3],
        values[offset + 4],
        values[offset + 5],
        values[offset + 6],
    ]
}

/// Composes a parent pose with a child pose.
fn compose(parent: [f32; 7], child: [f32; 7]) -> [f32; 7] {
    let parent_quaternion = [parent[0], parent[1], parent[2], parent[3]];
    let quaternion = quat_mul(parent_quaternion, [child[0], child[1], child[2], child[3]]);
    let offset = rotate(parent_quaternion, [child[4], child[5], child[6]]);
    [
        quaternion[0],
        quaternion[1],
        quaternion[2],
        quaternion[3],
        parent[4] + offset[0],
        parent[5] + offset[1],
        parent[6] + offset[2],
    ]
}

/// Forward kinematics of a joint tree: `kinematics_forward_kernel.cuh`.
///
/// A link pose is its parent pose composed with `fixed_pose * joint_motion`,
/// and links are stored in tree order, so a parent is written before any child
/// reads it. A link whose `joint_of_link` is negative does not move.
pub fn fk_chain(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, links) = (params.batch, params.dof, params.links);
    let q = read_vec(context, 1, batch * dof)?;
    let fixed_pose = read_vec(context, 2, links * 7)?;
    let parent = read_vec(context, 3, links)?;
    let joint_of_link = read_vec(context, 4, links)?;
    let axis = read_vec(context, 5, links * 3)?;
    let mut out = scratch_vec(context, 6, batch * links * 7)?;

    for row in 0..batch {
        let state = row * dof;
        let base = row * links * 7;
        for link in 0..links {
            let fixed = vec7(&fixed_pose, link * 7);
            let joint = signed(&joint_of_link, link);
            let motion = if joint < 0 {
                [1.0f32, 0.0, 0.0, 0.0]
            } else {
                axis_angle(vec3(&axis, link * 3), q[state + joint as usize])
            };
            let quaternion = quat_mul([fixed[0], fixed[1], fixed[2], fixed[3]], motion);
            let local = [
                quaternion[0],
                quaternion[1],
                quaternion[2],
                quaternion[3],
                fixed[4],
                fixed[5],
                fixed[6],
            ];
            let base_link = signed(&parent, link);
            let world = if base_link < 0 {
                local
            } else {
                compose(vec7(&out, base + base_link as usize * 7), local)
            };
            out[base + link * 7..base + link * 7 + 7].copy_from_slice(&world);
        }
    }
    write_vec(context, 6, &out)
}

/// Geometric Jacobian of one tool link, rows `[linear; angular]`, `[B, 6, D]`.
///
/// Joint `j` sits at its link's origin, and its world axis is the parent link
/// rotation applied to the joint axis, exactly the column the fused kinematics
/// kernel accumulates for the same link.
pub fn joint_jacobian(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof, links) = (params.batch, params.dof, params.links);
    let link_pose = read_vec(context, 1, batch * links * 7)?;
    let parent = read_vec(context, 2, links)?;
    let joint_of_link = read_vec(context, 3, links)?;
    let axis = read_vec(context, 4, links * 3)?;
    let tool_link = read_vec(context, 5, 1)?;
    let mut out = vec![0.0f32; batch * 6 * dof];

    let tool = tool_link[0] as usize;
    if tool >= links {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "the tool link index is outside the link set",
        });
    }
    for row in 0..batch {
        let base = row * links * 7;
        let tool_pose = vec7(&link_pose, base + tool * 7);
        let tool_position = [tool_pose[4], tool_pose[5], tool_pose[6]];
        for joint in 0..dof {
            let link = (0..links).find(|link| {
                let joint_index = signed(&joint_of_link, *link);
                joint_index >= 0 && joint_index as usize == joint
            });
            let Some(link) = link else {
                continue;
            };
            let parent_rotation = {
                let parent_link = signed(&parent, link);
                if parent_link < 0 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    let pose = vec7(&link_pose, base + parent_link as usize * 7);
                    [pose[0], pose[1], pose[2], pose[3]]
                }
            };
            let world_axis = rotate(parent_rotation, vec3(&axis, link * 3));
            let origin = vec7(&link_pose, base + link * 7);
            let lever = [
                tool_position[0] - origin[4],
                tool_position[1] - origin[5],
                tool_position[2] - origin[6],
            ];
            let linear = cross(world_axis, lever);
            let start = row * 6 * dof + joint;
            out[start] = linear[0];
            out[start + dof] = linear[1];
            out[start + 2 * dof] = linear[2];
            out[start + 3 * dof] = world_axis[0];
            out[start + 4 * dof] = world_axis[1];
            out[start + 5 * dof] = world_axis[2];
        }
    }
    write_vec(context, 6, &out)
}

/// World collision spheres `[B, S, 4]`: centre plus radius.
pub fn sphere_positions(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, links, spheres) = (params.batch, params.links, params.spheres);
    let link_pose = read_vec(context, 1, batch * links * 7)?;
    let sphere_link = read_vec(context, 2, spheres)?;
    let sphere_offset = read_vec(context, 3, spheres * 3)?;
    let sphere_radius = read_vec(context, 4, spheres)?;
    let mut out = vec![0.0f32; batch * spheres * 4];

    for row in 0..batch {
        for sphere in 0..spheres {
            let link = sphere_link[sphere] as usize;
            if link >= links {
                return Err(GpuError::InvalidKernel {
                    key: context.key(),
                    reason: "a sphere names a link outside the link set",
                });
            }
            let pose = vec7(&link_pose, row * links * 7 + link * 7);
            let quaternion = [pose[0], pose[1], pose[2], pose[3]];
            let offset = rotate(quaternion, vec3(&sphere_offset, sphere * 3));
            let write = (row * spheres + sphere) * 4;
            out[write] = pose[4] + offset[0];
            out[write + 1] = pose[5] + offset[1];
            out[write + 2] = pose[6] + offset[2];
            out[write + 3] = sphere_radius[sphere];
        }
    }
    write_vec(context, 5, &out)
}
