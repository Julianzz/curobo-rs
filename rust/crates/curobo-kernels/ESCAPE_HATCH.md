# curobo-kernels escape hatches (T43 core, T44 trajectory)

This file records every kernel of `curobo-kernels` that does **not** run its
portable CubeCL source on a backend, with the reason, the platform it applies
to, and the test that covers the direct path. The policy comes from the
approved plan (T43-T45):

- a portable backend that cannot run a kernel returns a typed
  `CapabilityError`; it never silently falls back to a slower path;
- a direct CUDA kernel is allowed only behind the `cuda` feature, and only with
  a conformance test and an entry here;
- no hand-written WGSL or MSL is allowed in the required path.

## Escape hatches used by T43 and T44

None. All eighteen kernels are one runtime-generic `#[cube]` source, and each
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

The conformance tests are `core_conformance` and `trajectory_conformance` in
`rust/crates/curobo-kernels/tests/`; each runs the native CPU reference and the
`cubecl-wgpu` portable route for every kernel of its family and prints the PASS
table.

## What is refused instead of escaped

Six kernels reduce through workgroup shared memory and therefore declare
`Capability::SharedMemory`: `core.self_collision_metric`, `core.dot_reduce`,
`core.lbfgs_two_loop`, `trajectory.seed_resample`,
`trajectory.seed_required_dt`, and `trajectory.timeopt_duration`. Registration on
a backend that does not advertise the capability returns
`CapabilityError::Missing { backend, capability }` through
`GpuError::Capability`. The core suite exercises that refusal by registering a
reduction kernel on a `CpuBackend` narrowed to launch and transfer.

A kernel that needs a capability no portable adapter has — a device-wide
`f32` atomic min/max, for example, which the T2 spike measured as absent on both
`cubecl-wgpu` and `cubecl-metal` — would be refused the same way rather than
escaped. No T43 or T44 kernel needs one.

Runtime features are separate from capabilities: a build without the `wgpu`
feature answers `GpuError::BackendUnavailable { kind: CubeClWgpu }` from
`client_for`, which the suite asserts under `--no-default-features`. The crate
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

## Conditions that would require a real escape hatch

The following would need a direct CUDA kernel (behind the `cuda` feature, with a
conformance test and an entry above), and none of them is present in T43 or T44:

- a reduction that must accumulate with `f32` atomic min/max across workgroups,
  which wgpu and Metal cannot do (T2 report);
- a kernel exceeding the portable binding limit (28 on wgpu, 30 on Metal) after
  argument packing, which the capability matrix checks for every fixture;
- data-dependent control flow inside a captured dispatch graph, which no backend
  supports in CubeCL 0.11.4 (T46/T59 own that decision);
- mesh BVH traversal or sparse compaction, which T45 owns if the spike's
  portable forms prove insufficient.

## Parity status

`cubecl-wgpu` is measured on this host. `cubecl-metal` and `cubecl-cuda` are
unmeasured: the Metal adapter is T47's wiring and CUDA is **G3-blocked** because
no CUDA device is present. `DeviceProperties::declared(BackendKind::CubeClCuda)`
returns `None`, and the capability matrix reports every CUDA row as
`Support::Unmeasured`. No Metal or CUDA result is claimed anywhere in these
tasks.
