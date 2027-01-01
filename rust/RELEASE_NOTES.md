<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# cuRobo Rust port - release notes

## 0.1.0

The workspace publishes version `0.1.0`, edition 2024, Rust 1.95+, Apache-2.0.
Crate metadata (description, repository, homepage, documentation, keywords and
categories) is inherited from `rust/Cargo.toml`.

### Supported backends

- `native-cpu`: shipped reference backend. Always available and used by the
  static CI jobs and the examples' numerical path.
- `cubecl-wgpu`: Vulkan on Linux and Metal on macOS. Linux CI uses the
  `lavapipe` software ICD and records the adapter limits reported by
  `cargo test -p curobo-gpu wgpu_capabilities`.
- `cubecl-metal`: direct Apple route, compiled on macOS. The gated Metal job
  requires a runner labelled `["self-hosted","macos","arm64","metal"]` and
  exercises both `cubecl-wgpu` on Metal and `cubecl-metal`.
- `cubecl-cuda`: available behind the `cuda` feature, never in the default
  build. The gated CUDA job requires an NVIDIA runner labelled
  `["self-hosted","linux","cuda","nvidia"]` and runs the CUDA graph contract
  tests. Without such a runner the job records `CUDA_RUNNER_UNAVAILABLE`.

Hardware graph capture exists only on CUDA and HIP CubeCL routes. Native CPU and
`cubecl-metal` requests are refused with a typed `CapabilityError`; the CubeCL
wgpu path uses software capture.

### Packaging and license audit

- `cargo deny check licenses` allows permissive licenses plus one reviewed
  exception: `buildid =1.1.0`, a transitive dependency of `cubecl-runtime 0.11.4`,
  is MPL-2.0. Copyleft licenses such as `GPL-3.0-only` remain rejected and print
  their SPDX name.
- `cargo package --list --allow-dirty -p curobo-gpu` lists the crate manifest,
  `src/`, `examples/`, `tests/` and generated cargo VCS metadata; build and
  cache directories are not packaged.
- The C++ runtime remains the semantic reference. Consumers migrate through
  the versioned JSON/tensor artifact contract; there is no C ABI crate.

### Known gaps

- Tier 2 bitwise trajectory parity remains blocked by gate G3: there is no RTX
  5090 runner and no trajectory-output comparison. What *is* measured on an A100
  (curobo f492df22 / torch 2.7.1+cu126 / warp 1.20.1): Python timings
  (`fixtures/bench/measured/python-f492df2-a100-0-cuda-warm.json`, seven suites,
  0 failed samples); behaviour parity on the same 20-problem corpus
  (`fixtures/bench/parity/`, 20/20 success on both sides for IK, planning and
  trajopt, worst endpoint difference 2.2e-4 m); and component-level golden
  (`fixtures/golden/oracle/franka_kinematics.json`, FK pose, Jacobian and 65
  collision spheres within the exporter's 1e-5 contract, worst observed 1.8e-7).
- CUDA absolute benchmarks and the Metal-first baseline have no hardware
  measurements; the benchmark report records those gates as blocked.
- Waypoint planning keeps the host loop across CUDA graph replays; the
  conditional CUDA graph path is not shipped.
- Only the committed Franka fixture is supported by the examples. Mapping and
  collision examples use synthetic in-memory inputs.
- The Python facade now binds `ClusterSphereFitter`/`cluster_fit_mesh`,
  `MotionPlanner::check_samples_feasibility(_with_env)` and the named scene
  accessors, with a typed exception split (RuntimeError for state, ValueError
  for requests, TypeError for marshalling) instead of one blanket ValueError.
- Cluster sphere fit, obstacle-frame attachment, and sample feasibility carry
  Tier 1 analytical/self-consistency evidence only; their Python-oracle and CUDA
  parity remain blocked under gate G3.
- The trajectory optimizer descends with a workspace-ized bounded L-BFGS-B over
  a knot-space analytic adjoint and covers five cost groups (c-space bounds,
  terminal target, scene collision, self collision, terminal tool pose), with
  retiming wired and deterministic multi-seed ranking. The five-component STATE
  c-space cost is implemented and FD-checked but ships opt-in (`cspace_state`)
  because the upstream l2 weights assume action-space derivatives and dominate
  the pose/collision terms at port scale (measured in section 7.2). Multi-env
  MPC now exists as a Rust-only controller vector (`BatchMpcController` in
  `curobo-solver`: one fully isolated `MpcController` per environment, capacity
  `BATCH_MPC_CAPACITY_LIMIT = 1024`, per-environment outcomes from `step_all`);
  shared-lane weights, per-frame weights, and a CUDA graph seed are still
  missing, Python does not expose a batched MPC facade yet, and a
  `return_seeds`-style surface that returns the best N trajectories rather than
  only the winner remains unimplemented, so trajectory quality parity with the
  upstream batched pipeline is still unmeasured.
- Timing is not uniform across request shapes: a `plan_pose` request that fits
  the allocation-free values path reports uniform timing, while attempts >= 2 or
  a goal rewrite go through the retimed path; `MotionPlannerResult` exposes
  duration/dt without a timing-kind field. Consumers comparing durations across
  shapes must not assume one schedule.
- Multi-seed ranking is allocation-free at `num_seeds == 1`; with more seeds the
  per-seed summary allocates and the planner's warmed zero-allocation contract
  does not apply.
- A Metal or CUDA job without a configured matching runner records an explicit
  blocked artifact. It does not silently pass and does not block CPU-only PRs.
