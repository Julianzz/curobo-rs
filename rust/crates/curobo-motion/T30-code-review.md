# T30 composed motion planner - honest self-review

Date: 2026-11-22
Worktree: `/Users/liuzhenzhong/robot/benchmark/curobo-wt/curobo-rust-port-wave5`
Base HEAD: `288ac87`. No commit was made; no independent gate was run.

## Scope actually delivered

- `rust/crates/curobo-motion/src/planner.rs` (new): `MotionPlanner` facade with
  `plan_pose`, `plan_cspace`, `plan_pose_waypoints`, `plan_grasp`, `warmup`,
  `reset_seed`, `reset_shape`, `reset_cuda_graph`, `update_world`,
  `enable_link_collision`, `update_link_inertial(s)`, `update_tool_criteria`,
  `destroy`, `is_destroyed`, plus `MotionPlannerConfig`, `MotionPlannerResult`,
  `MotionPlannerStatus`, `AttemptKind`, `PlannerTelemetry` and typed errors.
- `rust/crates/curobo-motion/src/lib.rs:11-16`: public re-exports.
- `rust/crates/curobo-solver/src/trajopt.rs:412-447`: minimal accessors so the
  planner reuses the *owned* IK solver (`ik`, `ik_mut`), reads the shared scene,
  replaces tool criteria, and resets the IK seed window; `scene` became
  `Arc<Scene>` so the graph validator and solver share one world.
- `rust/crates/curobo-motion/tests/planner_golden.rs` (new): 7 golden tests
  covering the acceptance points, including 20 pose problems, analytical
  two-link plans, direct+RRT fallback, unreachable pose, exhausted attempts,
  waypoints/grasp/telemetry, and 1,000-call reuse.

## Prioritized findings (including limitations)

- **P2 - CUDA graph parity is not exercised.** `reset_cuda_graph()` at
  `planner.rs:905-909` clears cached RRT nodes; the host has no CUDA device, so
  no capture/replay was measured. The method is documented as CPU-backend
  semantics, and CUDA parity is G3-blocked (not claimed passed).
- **P2 - `reset_shape()` is intentionally a no-op.** `planner.rs:902-903`: this
  backend keeps no per-shape cache. The public API is preserved, but callers
  expecting cache invalidation on a future GPU backend need that backend to
  implement it.
- **P2 - graph edge validation is deliberately simple.** `BoundsValidator` at
  `planner.rs:282-345` checks joint bounds and scene sphere clearance; it does
  not run full self-collision sphere pairs. Direct TrajOpt attempts use the
  full cost path, and RRT waypoints are refined through
  `TrajOptSolver::solve_cspace` (`planner.rs:629-645`) before acceptance, but
  Python-oracle equivalence of the fallback path is G3-blocked.
- **P2 - `destroy()` marks the planner unusable and clears link overrides**
  (`planner.rs:988-993`) but does not eagerly drop the solver; memory is
  released when the `MotionPlanner` is dropped. This matches the Rust ownership
  model and the "destroy" API contract without a lifetime hazard.
- **P2 - grasp planning is a two-goal tool-pose sequence.** `plan_grasp()` at
  `planner.rs:865-874` delegates to `plan_pose_waypoints(&[approach, grasp])`.
  It covers approach-to-grasp planning but not attachment, gripper timing, or
  retract phases; those belong to the application/attachment layer and are not
  fabricated here.

No P0 or P1 defect was found in the delivered code after the fixes below.

## Fixes made during self-review

- Replaced the temporary `scene: Option<Scene>` in `trajopt.rs` with
  `Arc<Scene>` so the planner's graph validator and the solver see the same
  world without a duplicate/cloned scene.
- Removed two `redundant_locals` / `clone_on_copy` clippy findings in
  `planner.rs` and `planner_golden.rs` (the `Copy` type `LinkInertial`).
- Ran `cargo fmt --all` after fmt diffs, then re-ran all checks cleanly.

## Skill and rule coverage

- `motion-planning` skill (physical MuJoCo/SO-101/YAM grasping workflow):
  reviewed, **not applicable** to this Rust library-port task; no camera,
  MJCF, or physical robot is involved.
- `sdf`, `urdf`, `visual-servoing`, `mujoco-*`, `iteration` skills: not
  applicable (no model files, servo loop, or simulator work in T30).
- `AGENTS.md` / `.agent/design_principles.mdc`: composition over inheritance,
  one solver owned by the planner, no planner construction in request loops,
  no locked-joint planner cache.
- `.agent/tests.mdc`: no `f64` or `as_f64`; `rg` over `curobo-motion` is empty.
- `.agent/file_naming.mdc`: applies to internal `_src/` Python modules;
  `planner.rs` is a public Rust API module and `planner_golden.rs` matches the
  existing `*_golden.rs` test convention.
- No sleeps, polling, Python/C++ runtime dependency, or independent gate.

## Overfit coverage

- The golden fixture uses an analytical 2-link planar arm and derives target
  poses from FK, so the solver cannot pass by returning a memorized constant;
  `planner_golden_analytical_two_link_plans` checks joint values.
- `planner_golden_twenty_pose_problems` uses 20 distinct FK-derived poses, with
  seals on success masks, cost, duration, and status.
- `planner_golden_direct_and_graph_fallback_both_run` forces `max_attempts=2`
  and asserts both `Direct` and `GraphFallback` attempts are recorded.
- `planner_golden_unreachable_pose_returns_false` uses an out-of-reach target
  and asserts `Unreachable`/no success rather than a panic.
- `planner_golden_exhausted_attempts_return_result` asserts a documented result
  with `ExhaustedAttempts` and the exact attempt count.
- `planner_golden_reuse_and_state_updates` asserts 1,000 repeated calls keep one
  constructed solver, advance `calls`/`reused_calls` by exactly 1,000, and keep
  the `ik_solver()` address unchanged. A process-wide counting allocator was
  rejected because it cannot be isolated per test; the explicit reuse counters
  are the documented substitute required by the task.
- Negative checks avoid pinning prose; they assert typed status, counts,
  success masks, joint values, and solver identity.

## Verification commands and outputs

All commands were run from `rust/` with `RUSTUP_TOOLCHAIN=1.95`. Full output is
in `/Users/liuzhenzhong/robot/benchmark/curobo/.omo/evidence/task-30-planner.log`.

| Command | Result |
| --- | --- |
| `cargo test -p curobo-motion --test planner_golden` | 7 passed, 0 failed, EXIT=0 |
| `cargo test -p curobo-motion` | 7 integration tests passed, 0 unit/doc tests, EXIT=0 |
| `cargo clippy -p curobo-motion --all-targets -- -D warnings` | finished with no warnings, EXIT=0 |
| `cargo fmt --all -- --check` | no diffs, EXIT=0 |
| `cargo check --workspace --all-targets` | finished, EXIT=0 |

## Blocked gates

- Python-oracle planner suite: G3-blocked (no CUDA host); not run, not claimed.
- CUDA graph/planner parity: G3-blocked (no CUDA device); not run, not claimed.

## Cleanup

No temporary files, debug prints, or generated artifacts were left in the
worktree. `git status --short` shows only the intended source/test/lockfile
changes. No commit was created.
