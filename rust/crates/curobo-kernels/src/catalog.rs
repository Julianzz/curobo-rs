// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel catalogue: names, subsystems, capability requirements, and the
//! capability matrix each portable backend is checked against.

use curobo_gpu::{
    BackendKind, Capability, CapabilityError, CapabilitySet, DeviceProperties, KernelKey, WorkShape,
};
use curobo_trajectory::QUADRATURE_NODES;

use crate::fixtures::{CoreShape, Fixture};

/// Extents every kernel reads from the leading `params` binding.
///
/// The slot layout is fixed so one buffer shape serves every kernel; a kernel
/// reads only the slots it needs. Slots are `f32` because the backend contract
/// stores `f32` only, and every extent is an exact small integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelParams {
    /// Batch rows `B`.
    pub batch: usize,
    /// Active joints or variable dimension `D`.
    pub dof: usize,
    /// Links in the kinematic tree `L`.
    pub links: usize,
    /// Collision spheres `S`.
    pub spheres: usize,
    /// Sphere or joint pairs `P`.
    pub pairs: usize,
    /// Optimizer history entries `H`.
    pub history: usize,
    /// Tool frames `T`.
    pub tools: usize,
    /// Reserved slot, always `0`.
    pub reserved: usize,
    /// Complete cubic control points `C` of a trajectory kernel.
    pub controls: usize,
    /// Native samples, constraint points, or requested times `N`.
    pub samples: usize,
    /// Uniform time-opt intervals `G`.
    pub intervals: usize,
    /// Mapping image width or lattice count on the slowest axis `W`.
    pub width: usize,
    /// Mapping image height or lattice count on the middle axis `H`.
    pub height: usize,
    /// Mapping lattice count on the fastest axis `D`.
    pub depth: usize,
    /// Hash-table capacity `C`.
    pub capacity: usize,
    /// Voxels, pixels, cubes, or rays the mapper launch covers `V`.
    pub voxels: usize,
    /// Distinct block coordinates `N`.
    pub blocks: usize,
}

impl KernelParams {
    /// Element count of the encoded buffer.
    pub const SLOTS: usize = 17;

    /// Encodes the extents in binding order.
    pub fn encode(self) -> [f32; Self::SLOTS] {
        [
            self.batch as f32,
            self.dof as f32,
            self.links as f32,
            self.spheres as f32,
            self.pairs as f32,
            self.history as f32,
            self.tools as f32,
            self.reserved as f32,
            self.controls as f32,
            self.samples as f32,
            self.intervals as f32,
            self.width as f32,
            self.height as f32,
            self.depth as f32,
            self.capacity as f32,
            self.voxels as f32,
            self.blocks as f32,
        ]
    }

    /// Decodes the extents from a buffer a kernel read.
    ///
    /// # Errors
    ///
    /// Returns `None` when the buffer is shorter than [`Self::SLOTS`] or a slot
    /// is not a non-negative exact integer below `2^24`.
    pub fn decode(values: &[f32]) -> Option<Self> {
        if values.len() < Self::SLOTS {
            return None;
        }
        let slot = |index: usize| -> Option<usize> {
            let value = values[index];
            let rounded = value.round();
            if !value.is_finite() || rounded != value || !(0.0..16_777_216.0).contains(&rounded) {
                return None;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Some(rounded as usize)
        };
        Some(Self {
            batch: slot(0)?,
            dof: slot(1)?,
            links: slot(2)?,
            spheres: slot(3)?,
            pairs: slot(4)?,
            history: slot(5)?,
            tools: slot(6)?,
            reserved: slot(7)?,
            controls: slot(8)?,
            samples: slot(9)?,
            intervals: slot(10)?,
            width: slot(11)?,
            height: slot(12)?,
            depth: slot(13)?,
            capacity: slot(14)?,
            voxels: slot(15)?,
            blocks: slot(16)?,
        })
    }
}

/// Subsystem a core kernel belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Subsystem {
    /// Forward kinematics, Jacobians, and collision sphere positions.
    Kinematics,
    /// Spatial algebra primitives the inverse-dynamics kernels compose.
    Dynamics,
    /// Sphere-pair collision metrics.
    Collision,
    /// Cost terms for IK and trajectory optimization.
    Cost,
    /// Optimizer reductions and the L-BFGS direction.
    Optimizer,
    /// IK result post-processing.
    Solver,
    /// Cubic B-spline evaluation, seed fitting, time-opt reductions, and dense
    /// trajectory interpolation.
    Trajectory,
    /// Block-sparse mapping: hashing and allocation, TSDF and LiDAR fusion,
    /// JFA/ESDF fields, sparse extraction, marching cubes, and raycasting.
    Mapper,
}

impl Subsystem {
    /// Stable name used in reports.
    pub const fn name(self) -> &'static str {
        match self {
            Subsystem::Kinematics => "kinematics",
            Subsystem::Dynamics => "dynamics",
            Subsystem::Collision => "collision",
            Subsystem::Cost => "cost",
            Subsystem::Optimizer => "optimizer",
            Subsystem::Solver => "solver",
            Subsystem::Trajectory => "trajectory",
            Subsystem::Mapper => "mapper",
        }
    }
}

/// One device kernel of the core planning path.
///
/// Each variant has a host reference in [`crate::reference`] and one CubeCL
/// source in [`crate::gpu`]. The variant documentation names the Python kernel
/// or Warp function the semantics mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CoreKernel {
    /// Forward kinematics of a joint tree: `kinematics_forward_kernel.cuh`.
    FkChain,
    /// Geometric Jacobian of one tool link: `kinematics_forward_kernel.cuh`.
    JointJacobian,
    /// World-space collision spheres written from link poses.
    SpherePositions,
    /// Spatial motion transform `X v`: `common/spatial_algebra.cuh`.
    SpatialMotionTransform,
    /// Spatial force transform `X^T f`: `common/spatial_algebra.cuh`.
    SpatialForceTransform,
    /// Composite inertia accumulation `I_parent += X^T I_child X`:
    /// `dynamics/rnea_helpers.cuh`.
    SpatialInertiaAccumulate,
    /// Self-collision pair metric reduced per state:
    /// `geometry/self_collision/*.cuh`.
    SelfCollisionMetric,
    /// Tool-pose position and rotation cost: `cost/wp_pose_metric.py`.
    ToolPoseCost,
    /// Joint-space bound hinge plus target term: `cost/warp_bound_util.py`.
    CspaceBoundCost,
    /// Dot product per batch row, the L-BFGS inner reduction.
    DotReduce,
    /// L-BFGS two-loop inverse-Hessian direction:
    /// `optimization/lbfgs/*.cuh`.
    LbfgsTwoLoop,
    /// IK seed pose errors and the success mask:
    /// `solver/processor_ik_result.py`.
    IkResultErrors,
    /// Complete cubic polygon evaluation at normalized progress:
    /// `trajectory/bspline/bspline_kernel.cuh`.
    TrajectoryBsplineInterpolate,
    /// Arc-length resampling of a dense graph path:
    /// `trajectory/seed_fitter/seed_fitter_kernel.cuh`.
    TrajectorySeedResample,
    /// Required-timestep reduction of one lane's native derivatives:
    /// `trajectory/seed_fitter/seed_fitter_kernel.cuh`.
    TrajectorySeedRequiredDt,
    /// Duration quadrature over the time-opt interval tables:
    /// `trajectory/timeopt/timeopt_io_kernel.cuh`.
    TrajectoryTimeOptDuration,
    /// Fixed-iteration inversion of the integrated time table:
    /// `trajectory/timeopt/timeopt_path_helpers.cuh`.
    TrajectoryTimeOptProgress,
    /// Dense physical-time interpolation of a spline:
    /// `trajectory_interpolation_warp.py`.
    TrajectoryInterpolate,
    /// Spatial hash of block coordinates and the collision depth of each key:
    /// `builder_hash.spatial_hash`.
    MapperHashProbe,
    /// Deterministic block-table allocation with linear probing, pool reuse, and
    /// a capacity report: `builder_hash.hash_insert`.
    MapperHashAllocate,
    /// One camera frame fused into per-voxel TSDF sums: `wp_tsdf_integrate`.
    MapperTsdfIntegrate,
    /// One LiDAR range image fused into per-voxel TSDF sums:
    /// `wp_tsdf_integrate` (range-image path).
    MapperLidarIntegrate,
    /// ESDF site seeds from an observed TSDF band: `seed_esdf_sites_gather_kernel`.
    MapperEsdfSiteInit,
    /// One jump-flooding propagation pass at step `2^k`:
    /// `esdf/kernel/wp_jfa.py`.
    MapperEsdfJfaPass,
    /// Distance and sign of the nearest site: `compute_esdf_from_min_tsdf_kernel`.
    MapperEsdfResolve,
    /// One separable `[1, 2, 1]` Gaussian pass over the ESDF field:
    /// `smooth_esdf`.
    MapperEsdfSmoothAxis,
    /// Order-preserving sparse compaction of a per-voxel selection:
    /// `wp_mc_filter.py`.
    MapperExtractCompact,
    /// Marching-cubes isosurface of one dense cube lattice:
    /// `mesh_extractor.py` and `wp_mc_common.py`.
    MapperMarchingCubes,
    /// First TSDF zero crossing along a ray: `wp_raycast_pose_refine.py`.
    MapperRaycast,
}

impl CoreKernel {
    /// Every core kernel from T43, in catalogue order.
    pub const ALL: [CoreKernel; 12] = [
        CoreKernel::FkChain,
        CoreKernel::JointJacobian,
        CoreKernel::SpherePositions,
        CoreKernel::SpatialMotionTransform,
        CoreKernel::SpatialForceTransform,
        CoreKernel::SpatialInertiaAccumulate,
        CoreKernel::SelfCollisionMetric,
        CoreKernel::ToolPoseCost,
        CoreKernel::CspaceBoundCost,
        CoreKernel::DotReduce,
        CoreKernel::LbfgsTwoLoop,
        CoreKernel::IkResultErrors,
    ];

    /// Every trajectory kernel from T44, in catalogue order.
    pub const TRAJECTORY: [CoreKernel; 6] = [
        CoreKernel::TrajectoryBsplineInterpolate,
        CoreKernel::TrajectorySeedResample,
        CoreKernel::TrajectorySeedRequiredDt,
        CoreKernel::TrajectoryTimeOptDuration,
        CoreKernel::TrajectoryTimeOptProgress,
        CoreKernel::TrajectoryInterpolate,
    ];

    /// Every mapper kernel from T45, in catalogue order.
    pub const MAPPER: [CoreKernel; 11] = [
        CoreKernel::MapperHashProbe,
        CoreKernel::MapperHashAllocate,
        CoreKernel::MapperTsdfIntegrate,
        CoreKernel::MapperLidarIntegrate,
        CoreKernel::MapperEsdfSiteInit,
        CoreKernel::MapperEsdfJfaPass,
        CoreKernel::MapperEsdfResolve,
        CoreKernel::MapperEsdfSmoothAxis,
        CoreKernel::MapperExtractCompact,
        CoreKernel::MapperMarchingCubes,
        CoreKernel::MapperRaycast,
    ];

    /// Stable registration key.
    pub const fn key(self) -> KernelKey {
        KernelKey::new(match self {
            CoreKernel::FkChain => "core.fk_chain",
            CoreKernel::JointJacobian => "core.joint_jacobian",
            CoreKernel::SpherePositions => "core.sphere_positions",
            CoreKernel::SpatialMotionTransform => "core.spatial_motion_transform",
            CoreKernel::SpatialForceTransform => "core.spatial_force_transform",
            CoreKernel::SpatialInertiaAccumulate => "core.spatial_inertia_accumulate",
            CoreKernel::SelfCollisionMetric => "core.self_collision_metric",
            CoreKernel::ToolPoseCost => "core.tool_pose_cost",
            CoreKernel::CspaceBoundCost => "core.cspace_bound_cost",
            CoreKernel::DotReduce => "core.dot_reduce",
            CoreKernel::LbfgsTwoLoop => "core.lbfgs_two_loop",
            CoreKernel::IkResultErrors => "core.ik_result_errors",
            CoreKernel::TrajectoryBsplineInterpolate => "trajectory.bspline_interpolate",
            CoreKernel::TrajectorySeedResample => "trajectory.seed_resample",
            CoreKernel::TrajectorySeedRequiredDt => "trajectory.seed_required_dt",
            CoreKernel::TrajectoryTimeOptDuration => "trajectory.timeopt_duration",
            CoreKernel::TrajectoryTimeOptProgress => "trajectory.timeopt_progress",
            CoreKernel::TrajectoryInterpolate => "trajectory.interpolate",
            CoreKernel::MapperHashProbe => "mapper.hash_probe",
            CoreKernel::MapperHashAllocate => "mapper.hash_allocate",
            CoreKernel::MapperTsdfIntegrate => "mapper.tsdf_integrate",
            CoreKernel::MapperLidarIntegrate => "mapper.lidar_integrate",
            CoreKernel::MapperEsdfSiteInit => "mapper.esdf_site_init",
            CoreKernel::MapperEsdfJfaPass => "mapper.esdf_jfa_pass",
            CoreKernel::MapperEsdfResolve => "mapper.esdf_resolve",
            CoreKernel::MapperEsdfSmoothAxis => "mapper.esdf_smooth_axis",
            CoreKernel::MapperExtractCompact => "mapper.extract_compact",
            CoreKernel::MapperMarchingCubes => "mapper.marching_cubes",
            CoreKernel::MapperRaycast => "mapper.raycast",
        })
    }

    /// Subsystem this kernel serves.
    pub const fn subsystem(self) -> Subsystem {
        match self {
            CoreKernel::FkChain | CoreKernel::JointJacobian | CoreKernel::SpherePositions => {
                Subsystem::Kinematics
            }
            CoreKernel::SpatialMotionTransform
            | CoreKernel::SpatialForceTransform
            | CoreKernel::SpatialInertiaAccumulate => Subsystem::Dynamics,
            CoreKernel::SelfCollisionMetric => Subsystem::Collision,
            CoreKernel::ToolPoseCost | CoreKernel::CspaceBoundCost => Subsystem::Cost,
            CoreKernel::DotReduce | CoreKernel::LbfgsTwoLoop => Subsystem::Optimizer,
            CoreKernel::IkResultErrors => Subsystem::Solver,
            CoreKernel::TrajectoryBsplineInterpolate
            | CoreKernel::TrajectorySeedResample
            | CoreKernel::TrajectorySeedRequiredDt
            | CoreKernel::TrajectoryTimeOptDuration
            | CoreKernel::TrajectoryTimeOptProgress
            | CoreKernel::TrajectoryInterpolate => Subsystem::Trajectory,
            CoreKernel::MapperHashProbe
            | CoreKernel::MapperHashAllocate
            | CoreKernel::MapperTsdfIntegrate
            | CoreKernel::MapperLidarIntegrate
            | CoreKernel::MapperEsdfSiteInit
            | CoreKernel::MapperEsdfJfaPass
            | CoreKernel::MapperEsdfResolve
            | CoreKernel::MapperEsdfSmoothAxis
            | CoreKernel::MapperExtractCompact
            | CoreKernel::MapperMarchingCubes
            | CoreKernel::MapperRaycast => Subsystem::Mapper,
        }
    }

    /// Capabilities the adapter must advertise before the kernel is registered.
    ///
    /// The kernels that reduce through workgroup shared memory require
    /// [`Capability::SharedMemory`]; none needs a device-wide atomic, so all of
    /// them run on every backend that has shared memory.
    pub fn required_capabilities(self) -> CapabilitySet {
        match self {
            CoreKernel::SelfCollisionMetric
            | CoreKernel::DotReduce
            | CoreKernel::LbfgsTwoLoop
            | CoreKernel::TrajectorySeedResample
            | CoreKernel::TrajectorySeedRequiredDt
            | CoreKernel::TrajectoryTimeOptDuration => {
                CapabilitySet::of(&[Capability::KernelLaunch, Capability::SharedMemory])
            }
            // The compaction kernel scans its selection in one workgroup, so it
            // needs workgroup shared memory. Every other mapper kernel owns
            // disjoint output elements and needs no device feature.
            CoreKernel::MapperExtractCompact => {
                CapabilitySet::of(&[Capability::KernelLaunch, Capability::SharedMemory])
            }
            _ => CapabilitySet::of(&[Capability::KernelLaunch]),
        }
    }

    /// Threads per workgroup the kernel dispatch uses for `shape`.
    pub(crate) fn workgroup_units(self, shape: CoreShape) -> usize {
        match self {
            CoreKernel::SelfCollisionMetric => reduction_block(shape.pairs),
            CoreKernel::DotReduce => reduction_block(shape.dof),
            CoreKernel::TrajectoryBsplineInterpolate
            | CoreKernel::TrajectorySeedRequiredDt
            | CoreKernel::TrajectoryInterpolate => reduction_block(shape.samples * shape.dof),
            CoreKernel::TrajectorySeedResample | CoreKernel::TrajectoryTimeOptProgress => {
                reduction_block(shape.samples)
            }
            CoreKernel::TrajectoryTimeOptDuration => {
                reduction_block(shape.intervals * QUADRATURE_NODES)
            }
            CoreKernel::MapperExtractCompact => COMPACT_CAPACITY,
            _ => 1,
        }
    }
}

/// Depth of the `alpha` scratch the two-loop kernel keeps in shared memory.
pub const LBFGS_ALPHA_CAPACITY: usize = 32;

/// Workgroup width of the sparse compaction scan, and the largest selection it
/// compacts in one launch.
///
/// The scan is a shared-memory Hillis-Steele prefix over this many lanes, the
/// portable form the T2 spike measured on every backend; a selection wider than
/// this is a shape error rather than a silent truncation.
pub const COMPACT_CAPACITY: usize = 64;

/// Power-of-two shared-memory block for a reduction, capped at one warp.
pub(crate) const fn reduction_block(width: usize) -> usize {
    let mut block = 1usize;
    while block < width && block < 32 {
        block *= 2;
    }
    block
}

/// Rounds a tree reduction of `block` lanes needs.
pub(crate) const fn reduction_rounds(block: usize) -> usize {
    block.trailing_zeros() as usize
}

/// A planning-path kernel family this task does not cover, with its owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UncoveredKernel {
    /// Kernel family name.
    pub name: &'static str,
    /// Subsystem it belongs to.
    pub subsystem: Subsystem,
    /// Plan todo that ports it, or `"host"` when the device path intentionally
    /// keeps the CPU solver for that family.
    pub owner: &'static str,
}

/// Kernel families outside this task, reported so the capability matrix covers
/// the whole planning surface rather than the covered kernels alone.
pub const fn uncovered_kernels() -> &'static [UncoveredKernel] {
    &[
        UncoveredKernel {
            name: "timeopt_interior_point",
            subsystem: Subsystem::Trajectory,
            owner: "host",
        },
        UncoveredKernel {
            name: "dispatch_graph",
            subsystem: Subsystem::Optimizer,
            owner: "T46",
        },
    ]
}

/// Whether one backend can run one kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Support {
    /// The adapter advertises every required capability and every limit fits.
    Supported,
    /// A required capability is missing, or a device limit is exceeded.
    Refused(CapabilityError),
    /// The adapter's limits are not declared on this host (no CUDA device).
    Unmeasured,
}

/// One row of the capability matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityRow {
    /// Kernel the row describes.
    pub kernel: CoreKernel,
    /// Backend the row was evaluated for.
    pub backend: BackendKind,
    /// Support decision on that backend.
    pub support: Support,
    /// Bindings the kernel declares for the conformance shape.
    pub bindings: usize,
    /// Dispatch shape of the conformance launch.
    pub work: WorkShape,
    /// Shared memory the launch requests.
    pub shared_bytes: usize,
}

/// The capability matrix of the core kernel catalogue over every backend kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityMatrix {
    rows: Vec<CapabilityRow>,
}

impl CapabilityMatrix {
    /// Every row, in kernel-then-backend order.
    pub fn rows(&self) -> &[CapabilityRow] {
        &self.rows
    }

    /// Rows that are not [`Support::Supported`].
    pub fn refused(&self) -> impl Iterator<Item = &CapabilityRow> {
        self.rows
            .iter()
            .filter(|row| !matches!(row.support, Support::Supported))
    }

    /// Support of one kernel on one backend.
    pub fn support(&self, kernel: CoreKernel, backend: BackendKind) -> Option<&Support> {
        self.rows
            .iter()
            .find(|row| row.kernel == kernel && row.backend == backend)
            .map(|row| &row.support)
    }
}

/// Capabilities each backend family is documented to advertise.
///
/// The native row is exactly the set [`crate::cpu::oracle_backend`] advertises,
/// so a capability the scalar oracle does not provide is refused rather than
/// assumed. The portable rows mirror the measured adapter table in
/// `rust/spikes/cubecl-feasibility/REPORT.md` (T2). The CUDA row is unused on an
/// unmeasured host: [`curobo_gpu::DeviceProperties::declared`] returns `None` for
/// it, so the matrix reports `Unmeasured` before this set is consulted.
pub fn backend_capabilities(kind: BackendKind) -> CapabilitySet {
    let capabilities: &[Capability] = match kind {
        BackendKind::NativeCpu => &[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::DispatchGraph,
            Capability::SharedMemory,
        ],
        BackendKind::CubeClCpu => &[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::F32AtomicAdd,
            Capability::F32AtomicMinMax,
            Capability::F16Storage,
            Capability::SharedMemory,
        ],
        BackendKind::CubeClWgpu => &[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::DispatchGraph,
            Capability::F32AtomicAdd,
            Capability::F16Storage,
            Capability::SharedMemory,
            Capability::WarpShuffle,
        ],
        BackendKind::CubeClMetal => &[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::F32AtomicAdd,
            Capability::F16Storage,
            Capability::SharedMemory,
            Capability::WarpShuffle,
        ],
        BackendKind::CubeClCuda => &[
            Capability::KernelLaunch,
            Capability::HostTransfer,
            Capability::DispatchGraph,
            Capability::HardwareGraphCapture,
            Capability::F32AtomicAdd,
            Capability::F32AtomicMinMax,
            Capability::F16Storage,
            Capability::SharedMemory,
            Capability::WarpShuffle,
        ],
    };
    CapabilitySet::of(capabilities)
}

/// Evaluates the capability matrix over the given conformance fixtures.
///
/// A fixture supplies the concrete [`WorkShape`] each row is checked at, so a
/// backend refusal is a real limit check rather than a guess.
pub fn capability_matrix(fixtures: &[Fixture]) -> CapabilityMatrix {
    let mut rows = Vec::with_capacity(fixtures.len() * 5);
    for fixture in fixtures {
        let spec = fixture.spec();
        for backend in [
            BackendKind::NativeCpu,
            BackendKind::CubeClWgpu,
            BackendKind::CubeClMetal,
            BackendKind::CubeClCpu,
            BackendKind::CubeClCuda,
        ] {
            let support = match DeviceProperties::declared(backend) {
                None => Support::Unmeasured,
                Some(properties) => {
                    if let Some(capability) =
                        backend_capabilities(backend).missing(spec.required_capabilities())
                    {
                        Support::Refused(CapabilityError::Missing {
                            backend,
                            capability,
                        })
                    } else {
                        match properties.check(
                            spec.bindings().len(),
                            spec.work(),
                            spec.shared_bytes_requested(),
                        ) {
                            Ok(()) => Support::Supported,
                            Err(error) => Support::Refused(error),
                        }
                    }
                }
            };
            rows.push(CapabilityRow {
                kernel: fixture.kernel(),
                backend,
                support,
                bindings: spec.bindings().len(),
                work: spec.work(),
                shared_bytes: spec.shared_bytes_requested(),
            });
        }
    }
    CapabilityMatrix { rows }
}
