# cuRobo Rust port

This directory contains the Rust port of cuRobo. The shipped examples use only Rust crates in this workspace. They do not import the Python package, load the C++ runtime, or start a Python process.

The examples read the committed fixture artifact at `fixtures/artifacts/franka`. The artifact index is checked, its eight manifests are schema validated, and every tensor used by an example is checksum verified before it is decoded. The fixture contains no CUDA kernels and is for contract tests and examples, not for deployment.

The detailed architecture document — layering, every crate's public surface, the
request-to-trajectory call chain, the artifact and backend contracts, and the
validation matrix — is [`RUST_ARCHITECTURE.md`](RUST_ARCHITECTURE.md). A worked,
function-by-function trace of one planning request is
[`RUST_PLANNING_WALKTHROUGH.md`](RUST_PLANNING_WALKTHROUGH.md). The prioritized
follow-up plan is [`ROADMAP.md`](ROADMAP.md), and its executable form — task
cards, commands, dependencies and decision gates — is
[`EXECUTION_PLAN.md`](EXECUTION_PLAN.md). The measured differences against
the upstream Python implementation — interface coverage, algorithm and backend
gaps, tolerances and how to reproduce each claim — are in
[`PARITY.md`](PARITY.md).

## Build and run

Use Rust 1.95 or newer. Run the commands from this `rust/` directory:

```bash
cargo run -p curobo-cli -- fk --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- ik --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- collision --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- plan-pose --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- plan-waypoints --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- mpc --robot franka --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli -- map --robot franka --artifact rust/fixtures/artifacts/franka
```

The same commands are also exposed as examples. They share the CLI implementation, so the output grammar and error handling are identical:

```bash
cargo run -p curobo-cli --example fk -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example ik -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example collision -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example plan_pose -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example plan_waypoints -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example mpc -- --artifact rust/fixtures/artifacts/franka
cargo run -p curobo-cli --example mapping -- --artifact rust/fixtures/artifacts/franka
```

Artifact paths are resolved relative to the current directory or to the repository root. `--artifact` is mandatory. A missing path, an unknown robot, or an unknown command exits with code 2 and prints a usage error that names the problem. A failed backend capability check exits with code 1 and prints the typed `CapabilityError`.

From the repository root, the equivalent invocation is:

```bash
cargo run --manifest-path rust/Cargo.toml -p curobo-cli -- fk --robot franka --artifact rust/fixtures/artifacts/franka
```

## Backends

`--backend cpu` selects the native CPU reference and is the default. `--backend wgpu` selects `cubecl-wgpu`, which uses Metal on macOS and Vulkan on Linux. `--backend metal` selects `cubecl-metal` on Apple hardware. `--backend cuda` selects `cubecl-cuda`, which is not compiled into the default build.

Every command negotiates kernel launch and host transfer capabilities before it runs. A backend that is not compiled in, is conformance only, or lacks a required capability returns a typed `CapabilityError`. The examples never fall back to another backend silently. The compute in these examples uses the Rust CPU implementations, so choosing `metal` or `wgpu` validates the backend contract but does not change the numerical path.

## What each example shows

| Command | Public Rust surface |
| --- | --- |
| `fk` | `ArtifactBundle`, `KinematicsModel`, `Kinematics::forward`, joint order from the artifact |
| `ik` | `IkSolver`, `GoalToolPose`, FK-generated reachable target, typed solve result |
| `collision` | `Scene`, `Cuboid`, `SceneCollision`, world-frame collision sphere tensor |
| `plan-pose` | `MotionPlanner::plan_pose`, warmup, trimmed trajectory and duration |
| `plan-waypoints` | `MotionPlanner::plan_pose_waypoints`, three tool-pose goals |
| `mpc` | `MpcController`, current state and goal updates, one optimized action sequence |
| `map` | `Mapper`, in-memory `CameraObservation`, TSDF, ESDF, surface voxels, and mesh |

All geometry uses meters, radians, seconds, `f32`, and `wxyz` quaternions. Joint order comes from the artifact and is checked against the checked-in Franka model. The examples contain no `f64`, fixed sleeps, or polling loops.

## Artifact and migration contract

The committed artifact mirrors the C++ export schema: JSON manifests plus raw little-endian tensors. It declares schema versions for kinematics, IK, rollout, trajopt, RRT, motion, MPC, and mapper. `curobo_io::ArtifactBundle::open` validates the index, manifests, checksums, shapes, and declared sizes.

C++ consumers migrate through this versioned artifact contract. This port has no C ABI crate and no opaque-handle compatibility layer. The C++ runtime remains the native semantic reference. A real CUDA exported artifact requires a CUDA host and is outside the fixture-only examples.

The viewer deliverable is a data and USDA contract in `curobo-viewer`. It writes scene data that a USDA reader can consume. It is not a byte-for-byte replacement for `viser`, and the examples do not start an interactive viewer.

## Differential tests

`curobo-differential` is the single Rust ↔ C++ differential matrix. It records
the native `cpp_runtime` test coverage, compares shared tensors against the
committed analytical fixtures, and compares live C++ runtime output when an
oracle executable and exported artifact are supplied. See
[the crate README](crates/curobo-differential/README.md) for the commands and
the current measured results.

```bash
cargo test -p curobo-differential --test differential -- --nocapture
```

## Known gaps

- Python-oracle and CUDA parity are blocked under gate G3 because this workspace has no CUDA host. The examples claim Tier 1 self-consistency only.
- Hardware graph capture is unavailable on native CPU and `cubecl-metal`; those requests are refused with `CapabilityError`. The conditional CUDA graph path tracked by T59 is not shipped. Waypoint planning keeps the host loop across replays.
- Only the committed Franka fixture is supported by these examples. Other artifacts need a matching model and example configuration.
- Mapping uses a synthetic depth image in memory. Collision uses a synthetic cuboid. No camera, simulator, or hardware I/O is included.
- The optional PyO3 layer is not part of the shipped examples.
- The migration guide is `docs/guides/rust_migration.rst`. Build the docs with `make -C docs html`.

## CI and release packaging

`.github/workflows/rust-ci.yml` runs format, license, clippy, workspace tests,
docs, a benchmark smoke, and a package-content check on every pull request on
CPU-only runners. Linux exercises `cubecl-wgpu` through the lavapipe Vulkan ICD
and uploads the adapter limits. Metal and CUDA jobs are gated by repository
variables (`METAL_RUNNER_*`, `CUDA_RUNNER_*`); without a configured runner they
write `METAL_RUNNER_UNAVAILABLE` / `CUDA_RUNNER_UNAVAILABLE` blocked evidence
instead of reporting a pass. See [release notes](RELEASE_NOTES.md) for backend
support and remaining gaps.

```bash
cargo deny check licenses
cargo package --list --allow-dirty -p curobo-gpu
```
