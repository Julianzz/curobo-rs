// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The portable CubeCL sources of the core kernels and the client-side launcher.
//!
//! This module is private to the crate: no CubeCL type it uses appears in the
//! public API, which exposes the opaque [`crate::KernelClient`] instead. One
//! `#[cube(launch)]` function implements each [`CoreKernel`](crate::CoreKernel);
//! the source is runtime-generic, and the only route this crate wires is
//! `cubecl-wgpu` (T47 owns the Metal/Vulkan wiring, T46 the CUDA graph path).
//! The launcher allocates a device buffer per binding, launches the kernel once
//! with the fixture's fixed shape, and reads every write binding back.
//!
//! A kernel indexes its bindings through the extents in the leading `params`
//! binding, so that binding must describe the buffer counts declared with the
//! launch: the backend enforces the declared counts, and a `params` payload that
//! contradicts them is a caller error the conformance fixtures never produce.
//! A reference kernel rejects the same contradiction with a typed error, so a
//! silent divergence cannot pass the conformance suite.

mod collision;
mod cost;
mod dynamics;
mod kinematics;
pub(crate) mod launch;
mod mapper;
mod math;
mod optimizer;
mod solver;
mod trajectory;

use cubecl::client::Client;
use cubecl::prelude::{CubeCount, CubeDim};
use cubecl::server::Handle;
use curobo_gpu::KernelKey;

use crate::catalog::{CoreKernel, reduction_rounds};
use crate::cpu::Outputs;
use crate::fixtures::Fixture;

/// A portable kernel launch or readback failure.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// A write binding could not be read back to the host.
    #[error("kernel {kernel} binding {binding} could not be read back: {reason}")]
    Readback {
        /// Kernel whose output was read.
        kernel: KernelKey,
        /// Declared binding name.
        binding: &'static str,
        /// Runtime failure text.
        reason: String,
    },
    /// The fixture is not one of the trajectory kernels.
    #[error("kernel {kernel} is not a trajectory kernel")]
    NotTrajectory {
        /// Kernel the fixture names.
        kernel: KernelKey,
    },
    /// The requested trajectory shape is not usable.
    #[error("trajectory shape is invalid: {reason}")]
    InvalidShape {
        /// Why the shape cannot describe a trajectory launch.
        reason: &'static str,
    },
    /// A trajectory extent changed after the plan captured its shape.
    #[error("trajectory {what} was captured as {expected} but is now {found}")]
    ShapeChanged {
        /// Extent that changed.
        what: &'static str,
        /// Extent the plan captured.
        expected: usize,
        /// Extent the fixture carries.
        found: usize,
    },
    /// A trajectory input binding holds a non-finite value.
    #[error("trajectory binding {binding} holds a non-finite value at index {index}")]
    NonFinite {
        /// Declared binding name.
        binding: &'static str,
        /// Index of the first non-finite value.
        index: usize,
    },
    /// A mapper hash table could not place every requested block.
    #[error(
        "mapper hash {reason} ran out after {allocated} blocks; {failures} keys were not placed"
    )]
    HashCapacity {
        /// Capacity that ran out: `"pool"` or `"probe chain"`.
        reason: &'static str,
        /// Blocks the table held when the launch finished.
        allocated: usize,
        /// Keys the launch could not place.
        failures: usize,
    },
    /// A mapper result binding is missing or shorter than the kernel contract.
    #[error("mapper output {what} is missing or short")]
    MapperShape {
        /// Output that could not be decoded.
        what: &'static str,
    },
}

/// Runs `fixture` on a CubeCL client and returns its write bindings.
///
/// Crate-private: the public entry point is [`crate::KernelClient::run`].
///
/// # Errors
///
/// Returns [`KernelError::Readback`] when the runtime cannot copy an output back.
pub(crate) fn run_on_client(client: &Client, fixture: &Fixture) -> Result<Outputs, KernelError> {
    let handles: Vec<Handle> = fixture
        .buffers()
        .iter()
        .map(|binding| match binding.data() {
            Some(values) => launch::upload(client, values),
            None => launch::upload(client, &vec![0.0f32; binding.count()]),
        })
        .collect();
    let work = fixture.work();
    let grid = work.grid()[0];
    let units = work.workgroup()[0];
    let block = fixture.workgroup_units();
    let rounds = reduction_rounds(block);
    let arg = |index: usize| launch::buffer(&handles[index], fixture.count(index));

    match fixture.kernel() {
        CoreKernel::FkChain => kinematics::fk_chain::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
        ),
        CoreKernel::JointJacobian => kinematics::joint_jacobian::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
        ),
        CoreKernel::SpherePositions => kinematics::sphere_positions::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
        ),
        CoreKernel::SpatialMotionTransform => dynamics::spatial_motion_transform::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
        ),
        CoreKernel::SpatialForceTransform => dynamics::spatial_force_transform::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
        ),
        CoreKernel::SpatialInertiaAccumulate => dynamics::spatial_inertia_accumulate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
        ),
        CoreKernel::SelfCollisionMetric => collision::self_collision_metric::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            block,
            rounds,
        ),
        CoreKernel::ToolPoseCost => cost::tool_pose_cost::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
            arg(9),
        ),
        CoreKernel::CspaceBoundCost => cost::cspace_bound_cost::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
        ),
        CoreKernel::DotReduce => optimizer::dot_reduce::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            block,
            rounds,
        ),
        CoreKernel::LbfgsTwoLoop => optimizer::lbfgs_two_loop::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
        ),
        CoreKernel::IkResultErrors => solver::ik_result_errors::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
        ),
        CoreKernel::TrajectoryBsplineInterpolate => trajectory::bspline_interpolate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
            block,
        ),
        CoreKernel::TrajectorySeedResample => trajectory::seed_resample::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            fixture.shape().samples,
            2 * fixture.shape().samples,
            block,
        ),
        CoreKernel::TrajectorySeedRequiredDt => trajectory::seed_required_dt::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
            block,
            rounds,
            3 * block,
        ),
        CoreKernel::TrajectoryTimeOptDuration => trajectory::timeopt_duration::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            block,
            rounds,
        ),
        CoreKernel::TrajectoryTimeOptProgress => trajectory::timeopt_progress::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            block,
            fixture.shape().intervals,
        ),
        CoreKernel::TrajectoryInterpolate => trajectory::interpolate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
            arg(9),
            arg(11),
            arg(12),
            arg(13),
            arg(14),
            arg(15),
            arg(16),
            block,
            fixture.shape().intervals,
        ),
        CoreKernel::MapperHashProbe => mapper::hash_probe::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
        ),
        CoreKernel::MapperHashAllocate => mapper::hash_allocate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
        ),
        CoreKernel::MapperTsdfIntegrate => mapper::tsdf_integrate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
        ),
        CoreKernel::MapperLidarIntegrate => mapper::lidar_integrate::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
        ),
        CoreKernel::MapperEsdfSiteInit => mapper::esdf_site_init::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
        ),
        CoreKernel::MapperEsdfJfaPass => mapper::esdf_jfa_pass::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
        ),
        CoreKernel::MapperEsdfResolve => mapper::esdf_resolve::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
        ),
        CoreKernel::MapperEsdfSmoothAxis => mapper::esdf_smooth_axis::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
        ),
        CoreKernel::MapperExtractCompact => mapper::extract_compact::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            crate::catalog::COMPACT_CAPACITY,
            rounds,
        ),
        CoreKernel::MapperMarchingCubes => mapper::marching_cubes::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
            arg(6),
            arg(7),
            arg(8),
        ),
        CoreKernel::MapperRaycast => mapper::raycast::launch(
            client,
            CubeCount::new_1d(grid),
            CubeDim::new_1d(units),
            arg(0),
            arg(1),
            arg(2),
            arg(3),
            arg(4),
            arg(5),
        ),
    }

    let mut values = Vec::new();
    for slot in fixture.output_slots() {
        let binding = fixture.buffers()[slot].name();
        let values_for_slot =
            launch::read(client, &handles[slot]).map_err(|reason| KernelError::Readback {
                kernel: fixture.kernel().key(),
                binding,
                reason,
            })?;
        values.push(values_for_slot);
    }
    Ok(Outputs::from_values(values))
}
