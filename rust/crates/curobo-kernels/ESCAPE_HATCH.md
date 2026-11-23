# curobo-kernels escape hatches (T43 core, T44 trajectory, T45 mapper)

This file records every kernel of `curobo-kernels` that does **not** run its
portable CubeCL source on a backend, with the reason, the platform it applies
to, and the test that covers the direct path. The policy comes from the
approved plan (T43-T45):

- a portable backend that cannot run a kernel returns a typed
  `CapabilityError`; it never silently falls back to a slower path;
- a direct CUDA kernel is allowed only behind the `cuda` feature, and only with
  a conformance test and an entry here;
- no hand-written WGSL or MSL is allowed in the required path.

## Escape hatches used by T43, T44, and T45

None. All twenty-nine kernels are one runtime-generic `#[cube]` source, and each
has a native CPU reference that the `CpuBackend` executes. The only route this
crate wires and measures is `cubecl-wgpu`; the Metal/Vulkan adapters are T47 and
the CUDA graph path is T46, and neither is measured here. There is no direct CUDA
kernel, no hand-written shader, and no backend-specific kernel source.

| kernel | portable source | direct CUDA kernel | hand-written WGSL/MSL |
| --- | --- | --- | --- |
| `core.fk_chain` | yes | no | no |
| `core.joint_jacobian` | yes | no | no |
| `core.sphere_positions` | yes | no | no |
| `core.spatial_motion_transform` | yes | no | no |
| `core.spatial_force_transform` | yes | no | no |
| `core.spatial_inertia_accumulate` | yes | no | no |
| `core.self_collision_metric` | yes | no | no |
| `core.tool_pose_cost` | yes | no | no |
| `core.cspace_bound_cost` | yes | no | no |
| `core.dot_reduce` | yes | no | no |
| `core.lbfgs_two_loop` | yes | no | no |
| `core.ik_result_errors` | yes | no | no |
| `trajectory.bspline_interpolate` | yes | no | no |
| `trajectory.seed_resample` | yes | no | no |
| `trajectory.seed_required_dt` | yes | no | no |
| `trajectory.timeopt_duration` | yes | no | no |
| `trajectory.timeopt_progress` | yes | no | no |
| `trajectory.interpolate` | yes | no | no |
| `mapper.hash_probe` | yes | no | no |
| `mapper.hash_allocate` | yes | no | no |
| `mapper.tsdf_integrate` | yes | no | no |
| `mapper.lidar_integrate` | yes | no | no |
| `mapper.esdf_site_init` | yes | no | no |
| `mapper.esdf_jfa_pass` | yes | no | no |
| `mapper.esdf_resolve` | yes | no | no |
| `mapper.esdf_smooth_axis` | yes | no | no |
| `mapper.extract_compact` | yes | no | no |
| `mapper.marching_cubes` | yes | no | no |
| `mapper.raycast` | yes | no | no |

The conformance tests are `core_conformance`, `trajectory_conformance`, and
`mapper_conformance` in `rust/crates/curobo-kernels/tests/`; each runs the native
CPU reference and the `cubecl-wgpu` portable route for every kernel of its family
and prints the PASS table with per-kernel timings.

## Why the mapper family needs no hatch

The plan allowed an escape hatch for mesh BVH traversal and for sparse
compaction if the T2 feasibility spike showed CubeCL could not express them. The
spike measured both as portable on cpu, wgpu, and metal
(`rust/spikes/cubecl-feasibility/REPORT.md`): `bvh_traversal` matched a host BVH
query on 128 rays to one f32 ulp including a one-triangle tree, and
`scan_compaction` reproduced a two-pass block count plus Hillis-Steele exclusive
prefix exactly, in input order. T45 therefore keeps both on the portable path:

- `mapper.extract_compact` is the shared-memory Hillis-Steele scan the spike
  validated, over `COMPACT_CAPACITY` lanes in one workgroup;
- the mesh-family kernels read their lookup data (marching-cubes triangle table,
  triangle counts, corner offsets, edge endpoints) from a `tables` binding, so a
  mesh kernel needs no BVH at all: the lattice it walks is dense and uniform.

Two further mapper decisions are determinism requirements rather than escape
hatches, recorded here so they are not mistaken for stubs:

- `mapper.hash_allocate` runs one lane (`CUBE_POS == 0 && UNIT_POS == 0`). Pool
  indices come from probe order, and the CPU table and the Python kernel both
  define them in request order; a parallel claim with `f32` atomics would make
  the index assignment scheduling-dependent, and the allocation contract would
  stop matching.
- `mapper.marching_cubes` writes its twelve per-cube edge crossings into a
  read-write scratch binding and reads them back by table index. CubeCL 0.11.4
  has no portable local array value, and a scratch binding is the form the
  trajectory kernels already use.

## What is refused instead of escaped

A kernel declares the capabilities it needs, and registration on a backend that
does not advertise them returns `CapabilityError::Missing { backend,
capability }` through `GpuError::Capability`:

- six core/trajectory kernels and `mapper.extract_compact` declare
  `Capability::SharedMemory`; the core and mapper suites exercise the refusal by
  registering such a kernel on a `CpuBackend` narrowed to launch and transfer.
- `mapper.extract_compact` also exceeds the `cubecl-cpu` adapter's
  `max_units_per_cube = 10` with its 64-lane scan, so the capability matrix
  reports `Support::Refused(CapabilityError::WorkgroupLimit { backend:
  CubeClCpu, requested: [64, 1, 1], limit: [10, 10, 10] })` for that one row.
  `Fixture::check_capabilities` returns the same typed error to a caller that
  checks before launching, and the mapper suite asserts both. The kernel still
  runs on the native CPU reference, `cubecl-wgpu`, and `cubecl-metal`.

Runtime features are separate from capabilities: a build without the `wgpu`
feature answers `GpuError::BackendUnavailable { kind: CubeClWgpu }` from
`client_for`, which every suite asserts under `--no-default-features`. The crate
declares only the `wgpu` feature because no other runtime has an adapter here;
T46/T47 add theirs when they wire those adapters.

## Scope boundaries (not escape hatches)

The plan's T43 reference list also names `optimization/line_search/*.cuh` and
`curobo/_src/geom/collision/wp_*.py`. The twelve-kernel core catalog ports the
L-BFGS reduction and direction plus the sphere-pair collision metric; the
line-search selection and the Warp scene-collision kernels are not in this
catalog because their host implementations belong to T19 (line search) and T11
(collision), and this task does not re-implement them on the device. Likewise,
dynamics ships the spatial-algebra primitives the RNEA/CRBA kernels compose; the
full RNEA composition lives in `curobo-kinematics` (T10). These are component and
scope boundaries, recorded here so the catalog is read for exactly what it
covers.

The T44 time-opt family ports the table-driven duration quadrature and the
fixed-iteration time-table inversion. The interior-point control update
(`fused_assemble`, `fused_factor`, `fused_search`, `fused_accept` in
`timeopt/timeopt_solver_kernel.cuh`) stays on the CPU `TimeOptSolver` path: its
host implementation in `curobo-trajectory` is private, so a device port would
have to rebuild the algorithm instead of sharing the oracle the task requires.
The capability matrix reports that family as `timeopt_interior_point` with owner
`host`.

Three mapper boundaries are narrower than the `curobo-perception` crate and are
named rather than approximated:

- `mapper.esdf_site_init` seeds a site wherever the field it is given is
  observed and inside a band (`weight >= minimum_tsdf_weight` and
  `|sdf| <= band`). `EsdfIntegrator::seed` additionally probes six half-voxel
  neighbours and searches neighbouring blocks for static surfaces; that search
  reads block-sparse storage, so it stays on the host that owns the storage and
  hands the device a field. Propagation, resolution, and smoothing — the
  algorithmic path — are device kernels.
- `mapper.raycast` marches the dense field it is given; the block-sparse
  `TsdfSampler::raycast` skips whole unallocated blocks and falls back to
  `+truncation` for unknown trilinear corners. The conformance suite pins the
  device form on an analytic plane, where the trilinear field and the secant
  refinement are exact.
- The mapper field layout is flat with the slowest axis first
  (`index = (x * height + y) * depth + z`), the `EsdfIntegrator` layout. A site
  is four `f32` values (x, y, z, valid) because the backend binds `f32` only and
  the CPU table's 30-bit packed site word is not exact in `f32`.

## Conditions that would require a real escape hatch

The following would need a direct CUDA kernel (behind the `cuda` feature, with a
conformance test and an entry above), and none of them is present in T43, T44,
or T45:

- a reduction that must accumulate with `f32` atomic min/max across workgroups,
  which wgpu and Metal cannot do (T2 report);
- a kernel exceeding the portable binding limit (28 on wgpu, 30 on Metal) after
  argument packing, which the capability matrix checks for every fixture;
- data-dependent control flow inside a captured dispatch graph, which no backend
  supports in CubeCL 0.11.4 (T46/T59 own that decision).

Mesh BVH traversal and sparse compaction are no longer on this list: the T2
spike measured both as portable, and T45 keeps them there.

## Parity status

`cubecl-wgpu` is measured on this host. `cubecl-metal` and `cubecl-cuda` are
unmeasured: the Metal adapter is T47's wiring and CUDA is **G3-blocked** because
no CUDA device is present. `DeviceProperties::declared(BackendKind::CubeClCuda)`
returns `None`, and the capability matrix reports every CUDA row as
`Support::Unmeasured`. No Metal or CUDA result is claimed anywhere in these
tasks.
