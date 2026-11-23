// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host reference implementations, one per [`CoreKernel`](crate::CoreKernel).
//!
//! These are the native CPU oracle: [`curobo_gpu::CpuBackend`] executes them for
//! a launch and the conformance suite compares the portable device result
//! against them. Each module names the Python kernel whose arithmetic it mirrors.
//!
//! A reference kernel copies its bindings into owned vectors before computing.
//! [`curobo_gpu::KernelContext`] lends a read binding through `&self` and a write
//! binding through `&mut self`, so holding a read view across a write borrow is
//! not expressible; the copies keep the backend contract exactly as it is, at
//! the cost of one allocation per binding per launch in the oracle path only.

pub mod collision;
pub mod cost;
pub mod dynamics;
pub mod kinematics;
pub mod mapper;
pub mod math;
pub mod optimizer;
pub mod solver;
pub mod trajectory;

use curobo_gpu::{GpuError, KernelContext, ReferenceKernel};

use crate::catalog::{CoreKernel, KernelParams};

/// Looks up the host reference of one kernel.
pub fn reference_for(kernel: CoreKernel) -> Option<ReferenceKernel> {
    Some(match kernel {
        CoreKernel::FkChain => kinematics::fk_chain,
        CoreKernel::JointJacobian => kinematics::joint_jacobian,
        CoreKernel::SpherePositions => kinematics::sphere_positions,
        CoreKernel::SpatialMotionTransform => dynamics::spatial_motion_transform,
        CoreKernel::SpatialForceTransform => dynamics::spatial_force_transform,
        CoreKernel::SpatialInertiaAccumulate => dynamics::spatial_inertia_accumulate,
        CoreKernel::SelfCollisionMetric => collision::self_collision_metric,
        CoreKernel::ToolPoseCost => cost::tool_pose_cost,
        CoreKernel::CspaceBoundCost => cost::cspace_bound_cost,
        CoreKernel::DotReduce => optimizer::dot_reduce,
        CoreKernel::LbfgsTwoLoop => optimizer::lbfgs_two_loop,
        CoreKernel::IkResultErrors => solver::ik_result_errors,
        CoreKernel::TrajectoryBsplineInterpolate => trajectory::bspline_interpolate,
        CoreKernel::TrajectorySeedResample => trajectory::seed_resample,
        CoreKernel::TrajectorySeedRequiredDt => trajectory::seed_required_dt,
        CoreKernel::TrajectoryTimeOptDuration => trajectory::timeopt_duration,
        CoreKernel::TrajectoryTimeOptProgress => trajectory::timeopt_progress,
        CoreKernel::TrajectoryInterpolate => trajectory::interpolate,
        CoreKernel::MapperHashProbe => mapper::hash_probe,
        CoreKernel::MapperHashAllocate => mapper::hash_allocate,
        CoreKernel::MapperTsdfIntegrate => mapper::tsdf_integrate,
        CoreKernel::MapperLidarIntegrate => mapper::lidar_integrate,
        CoreKernel::MapperEsdfSiteInit => mapper::esdf_site_init,
        CoreKernel::MapperEsdfJfaPass => mapper::esdf_jfa_pass,
        CoreKernel::MapperEsdfResolve => mapper::esdf_resolve,
        CoreKernel::MapperEsdfSmoothAxis => mapper::esdf_smooth_axis,
        CoreKernel::MapperExtractCompact => mapper::extract_compact,
        CoreKernel::MapperMarchingCubes => mapper::marching_cubes,
        CoreKernel::MapperRaycast => mapper::raycast,
    })
}

/// Decodes the leading `params` binding.
pub(crate) fn extents(context: &KernelContext<'_>) -> Result<KernelParams, GpuError> {
    let params = context.read(0)?;
    KernelParams::decode(params).ok_or(GpuError::InvalidKernel {
        key: context.key(),
        reason: "the core kernel params buffer is malformed",
    })
}

/// Copies the read binding at `slot`, rejecting a buffer shorter than `needed`.
pub(crate) fn read_vec(
    context: &KernelContext<'_>,
    slot: usize,
    needed: usize,
) -> Result<Vec<f32>, GpuError> {
    let values = context.read(slot)?;
    if values.len() < needed {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "a core kernel read binding is shorter than its declared shape",
        });
    }
    Ok(values[..needed].to_vec())
}

/// Writes `values` into the write binding at `slot`.
pub(crate) fn write_vec(
    context: &mut KernelContext<'_>,
    slot: usize,
    values: &[f32],
) -> Result<(), GpuError> {
    let out = context.read_mut(slot)?;
    if out.len() < values.len() {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "a core kernel write binding is shorter than its declared shape",
        });
    }
    out[..values.len()].copy_from_slice(values);
    Ok(())
}

/// Copies the read-write binding at `slot` used as kernel scratch space.
pub(crate) fn scratch_vec(
    context: &mut KernelContext<'_>,
    slot: usize,
    needed: usize,
) -> Result<Vec<f32>, GpuError> {
    let values = context.read_mut(slot)?;
    if values.len() < needed {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "a core kernel scratch binding is shorter than its declared shape",
        });
    }
    Ok(values[..needed].to_vec())
}

/// Reads the `f32` scalar parameter binding at `slot`.
pub(crate) fn scalars<'a>(
    context: &'a KernelContext<'_>,
    slot: usize,
) -> Result<&'a [f32], GpuError> {
    let values = context.read(slot)?;
    if values.is_empty() {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "a scalar parameter binding is empty",
        });
    }
    Ok(values)
}
