<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MotionPlannerCfg.create to Rust configuration mapping (T5)

Mapping spike for `MotionPlannerCfg.create` and its nested solver and graph-planner
configuration factories. This document is the input to T9/T10 (config dataclasses), T16/T17
(IK and TrajOpt bindings), T23/T24 (motion planner and batch planner bindings), and T25
(MPC binding).

This task is documentation-only. It implements no binding, adds no Rust field, and claims
no executable behavior parity. Every row names the Rust source path that exists today, the
Rust field or type that a later todo must add, or the planned Python error for an
unsupported parameter.

## How to read the status column

| Status | Meaning | Checker rule |
| --- | --- | --- |
| `MAPPED` | The parameter's resolved value has an existing Rust field or type at the cited path. This is a mapping target, not a behavior-parity claim. | At least one backticked `curobo_<crate>::Type[.field]` or `curobo_<crate>::Type::method` token in the Rust target column must resolve in `rust/crates/curobo-<crate>/src`; the row must cite an existing `rust/crates/...rs:line`. |
| `NEW_RUST_FIELD` | No existing Rust field carries this parameter. The row names the host Rust type and the planned new field or method; T9/T10/T16/T17/T23/T24/T25 adds it. The row also states what remains constructible today. | The host type must exist and the named field or method must be absent today; a stale row whose field now exists fails the checker. The row must cite an existing `rust/crates/...rs:line`. |
| `UNSUPPORTED` | The parameter cannot be honored in phases 0-5. The row gives one of the four allowed plan categories (`CUDA_ONLY`, `OPTIONAL_DEP_BEHAVIOR`, `RUST_BLOCKED_ALGORITHM`, `OUT_OF_SCOPE_INTERNALS`) and the planned Python error. Default values that reference examples rely on are explicitly noted as accepted. | The row must carry a bracketed allowed category and `Planned error: <ExceptionType>: ...`. |

`MAPPED` includes YAML-path parameters that resolve into a `curobo_model::TaskCfg` section:
`TaskCfg` parses all 14 task YAML files (14 configs are checked by
`rust/crates/curobo-model/tests/config_all.rs:381`), but a `TaskCfg` parse is not a claim
that the solver already consumes every parsed field. Each such row records the remaining
consumer gap and its owner todo.

## Sources read for this mapping

Python (relative to the repository root):

- `curobo/_src/motion/motion_planner_cfg.py:109-477` — `MotionPlannerCfg` dataclass (11 fields) and `create` (43 named parameters, no `**kwargs`).
- `curobo/_src/solver/solver_ik_cfg.py:32-347` — `IKSolverCfg` (26 dataclass fields and `create` with 35 named parameters).
- `curobo/_src/solver/solver_trajopt_cfg.py:37-365` — `TrajOptSolverCfg` (`create` with 31 named parameters).
- `curobo/_src/solver/solver_mpc_cfg.py:33-327` — `MPCSolverCfg` (`create` with 36 named parameters plus `**kwargs`).
- `curobo/_src/solver/solver_core_cfg.py:37-365` — `SolverCoreCfg` (8 fields) and `create_solver_core_cfg`.
- `curobo/_src/graph_planner/graph_planner_prm_cfg.py:27-196` — `PRMGraphPlannerCfg` and `create` (13 named parameters).
- `curobo/_src/graph_planner/rrt/config_rrt_graph_planner.py:22-83` — `RRTGraphPlannerCfg` and `create` (11 named parameters).
- `curobo/_src/graph_planner/config_graph_planner_resources.py:27-108` — `GraphPlannerResourcesCfg` and `create` (11 named parameters).
- `curobo/_src/graph_planner/rrt/planner_bi_rrt.py:69-173` — `BiRRTConfig` (16 dataclass fields).
- `curobo/_src/graph_planner/rrt/rrt_projection_sample.py:61-121` — `RRTSampleProjectionConfig` (8 fields).
- `curobo/_src/geom/collision/collision_scene.py:43-64` — Python `SceneCollisionCfg` (5 fields).
- `curobo/_src/rollout/rollout_robot_cfg.py:22-162` — `RobotRolloutCfg`.
- `curobo/_src/transition/robot_state_transition_cfg.py:15-127` — `RobotStateTransitionCfg`.
- `curobo/_src/rollout/cost_manager/cost_manager_robot_cfg.py:37-126` — `RobotCostManagerCfg`.
- `curobo/_src/types/device_cfg.py:16-68` — `DeviceCfg`; `curobo/_src/types/robot.py:22-157` — `RobotCfg`.
- `curobo/_src/types/spline_layout.py:17-28` — `num_knots` validation `[12, 1024]`.
- `curobo/_src/optim/optim_factory.py:47-117` — optimizer registry.

Rust (relative to the repository root):

- `rust/crates/curobo-motion/src/planner.rs:73-102` — `MotionPlannerConfig` (14 fields); `planner.rs:509-580` — `MotionPlanner::new` builds `GraphPlannerConfig` and the owned `TrajOptSolver`.
- `rust/crates/curobo-motion/src/batch.rs:117-157` — `BatchMotionPlanner` per-slot planners.
- `rust/crates/curobo-solver/src/config.rs:18-60` — `IkSolverCfg` (22 fields).
- `rust/crates/curobo-solver/src/trajopt.rs:104-127` — `TrajOptConfig` (11 fields).
- `rust/crates/curobo-solver/src/mpc.rs:138-155` — `MpcConfig` (8 fields); `mpc.rs:472-490` — cold/warm start.
- `rust/crates/curobo-model/src/task.rs:570-583` — `TaskCfg` (6 section fields); `task.rs:452-487` — `OptimizerCfg`, `GraphPlannerCfg`; `task.rs:492-505` — `GraphPlannerResourcesCfg`; `task.rs:538-559` — `TransitionModelCfg`; `task.rs:196-203` — `RolloutCfg`; `task.rs:93-111` — `CSpaceCostCfg`.
- `rust/crates/curobo-model/src/robot.rs:306-355` — `KinematicsCfg`; `robot.rs:527-590` — `RobotCfg`; `rust/crates/curobo-model/src/model.rs:142-157` — `KinematicsModel::from_robot_file`.
- `rust/crates/curobo-collision/src/scene.rs:22-70` — `Scene`; `storage.rs:71-100` — `SceneCapacity`; `collision.rs:867-879` — Rust `SceneCollisionCfg` (a different type from the Python `SceneCollisionCfg`).
- `rust/crates/curobo-graph/src/lib.rs:140-179` — `GraphPlannerConfig` (19 fields); `lib.rs:960-1010` — `PrmPlanner`.
- `rust/crates/curobo-types/src/device_cfg.rs:157-163` — `DeviceCfg`; `rust/crates/curobo-core/src/runtime.rs:21-57` — `RuntimeFlags`.
- `rust/crates/curobo-kinematics/src/dynamics.rs:349` — `Dynamics`; `rust/crates/curobo-trajectory/src/timeopt.rs:78-99,199-206` — `TimeOptConfig`, `TimeOptLimits`.

## 1. MotionPlannerCfg.create parameters (43)

`curobo/_src/motion/motion_planner_cfg.py:109-166` defines 43 named parameters and no
`**kwargs`. The block below is parsed by the T5 AST checker, which extracts the parameter
list directly from the Python source and compares the exact ordered name set.

<!-- check:motion_planner_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142` reads the robot YAML and URDF; dicts parse via `RobotCfg::parse` (`rust/crates/curobo-model/src/robot.rs:540`); relative names resolve through T12 content helpers. A Python RobotCfg instance is converted by T9 before binding. |
| 2 | `ik_optimizer_configs` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.optimizer_configs` | `rust/crates/curobo-solver/src/config.rs:18` has no optimizer-stage list; fixed LM and L-BFGS stage budgets are `config.rs:58-60`. Default `["ik/lbfgs_ik.yml"]` parses as one `TaskCfg.optimizer` (`rust/crates/curobo-model/src/task.rs:574`). Stage 1 maps the single L-BFGS IK stage; particle/MPPI IK optimizers raise NotImplementedError with `[RUST_BLOCKED_ALGORITHM]` when requested (T10/T16). |
| 3 | `ik_transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580` parses `ik/transition_ik.yml` into `TransitionModelCfg` (`task.rs:538`, 9 fields). Mapping parsed weights into `IkSolverCfg` is owned by T16. |
| 4 | `metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572` parses `metrics_base.yml` into `RolloutCfg` (`task.rs:196`). The validation/metrics consumer wiring is owned by T17/T23. |
| 5 | `trajopt_optimizer_configs` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.optimizer_configs` | `rust/crates/curobo-solver/src/trajopt.rs:104` has only `initial_max_iters`/`finetune_max_iters` caps, no optimizer-stage list. Default `["trajopt/lbfgs_bspline_trajopt.yml"]` parses via `TaskCfg.optimizer` (`task.rs:574`); `particle_trajopt` has no Rust optimizer and raises NotImplementedError with `[RUST_BLOCKED_ALGORITHM]` if requested (T17). |
| 6 | `trajopt_transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580` parses `trajopt/transition_bspline_trajopt.yml`; `TransitionModelCfg` (`task.rs:538`) carries control space, `n_knots`, horizon, and interpolation steps. Mapping into `TrajOptConfig` is owned by T17. |
| 7 | `graph_planner_config` | MAPPED | `curobo_model::TaskCfg.graph_planner` | `rust/crates/curobo-model/src/task.rs:576` parses `graph_planner/exact_graph_planner.yml` into `GraphPlannerCfg` (`task.rs:461`). Rust `GraphPlannerConfig` also carries PRM fields (`rust/crates/curobo-graph/src/lib.rs:174-178`); reconciling the YAML keys and PRM selection is owned by T23. |
| 8 | `graph_planner_resources_config` | MAPPED | `curobo_model::TaskCfg.graph_planner_resources` | `rust/crates/curobo-model/src/task.rs:578` parses `graph_planner/resources.yml` into `GraphPlannerResourcesCfg` (`task.rs:492`, 5 fields). `sampler_seed` also feeds `MotionPlannerConfig.graph_sampler_seed` (`rust/crates/curobo-motion/src/planner.rs:95`). |
| 9 | `graph_planner_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572` parses the rollout YAML. Graph edge validation in Rust uses `MotionPlannerConfig.edge_validation_steps` and `collision_margin` (`rust/crates/curobo-motion/src/planner.rs:97-99`); T23 wires the rollout policy. |
| 10 | `graph_planner_transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580` parses `graph_planner/transition_graph_planner.yml`. The Python RRT path disables inverse dynamics (`curobo/_src/graph_planner/rrt/config_rrt_graph_planner.py:66`); Rust graph validation is geometric and has no torque check. |
| 11 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22` builds `Scene` programmatically with a `SceneCapacity`; no scene YAML parser exists in Rust. The planned constructor maps `curobo/content/configs/scene/*.yml` (and dicts) into `Scene`; the list form for multi-env belongs to T19/T23. |
| 12 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`; dict keys `cuboid`, `mesh`, `capsule`, `cylinder`, `sphere`, `voxel` map to fields at `storage.rs:73-85`. `None` maps to `SceneCapacity::default()` (`storage.rs:88-100`, cuboid 8 and mesh 2). |
| 13 | `self_collision_check` | MAPPED | `curobo_solver::IkSolverCfg.self_collision_check` | `rust/crates/curobo-solver/src/config.rs:50`. `TrajOptConfig` (`rust/crates/curobo-solver/src/trajopt.rs:104`) has no self-collision flag; T17 adds one. Graph validation side is owned by T23. |
| 14 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157-163` (device and four dtype fields). T6 policy: Python default is `cpu` and maps to `DeviceCfg::cpu()`; `cuda*` strings raise RuntimeError (no silent fallback); only float32 is accepted. |
| 15 | `num_ik_seeds` | MAPPED | `curobo_solver::IkSolverCfg.num_seeds` | `rust/crates/curobo-solver/src/config.rs:24`. Python resolves `None` to 16 when `max_batch_size > 1`, else 32 (`curobo/_src/motion/motion_planner_cfg.py:316-317`); Rust default is 32. |
| 16 | `num_trajopt_seeds` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.num_seeds` | `rust/crates/curobo-solver/src/trajopt.rs:104` has no seed count; the solver optimizes one linear control seed (`trajopt.rs:542-611`). Python resolves `None` to 2 when `max_batch_size > 1`, else 4 (`motion_planner_cfg.py:318-319`). Owner T17/T23; default accepted. |
| 17 | `position_tolerance` | MAPPED | `curobo_solver::IkSolverCfg.position_tolerance` | `rust/crates/curobo-solver/src/config.rs:26`. `TrajOptConfig` has no tolerance field (`trajopt.rs:104`); T17 adds one. |
| 18 | `orientation_tolerance` | MAPPED | `curobo_solver::IkSolverCfg.orientation_tolerance` | `rust/crates/curobo-solver/src/config.rs:28`. `TrajOptConfig` tolerance field is a T17 gap, as for row 17. |
| 19 | `use_cuda_graph` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.use_cuda_graph` | `rust/crates/curobo-motion/src/planner.rs:73`. Accepted and stored; phases 0-5 perform no CUDA graph capture, so default `True` stays constructible with no error. The runtime toggle `curobo_core::RuntimeFlags.cuda_graphs` (`rust/crates/curobo-core/src/runtime.rs:21`) is a separate stage-1 no-effect flag; real graph replay is T46 (stage 6). Owner T23/T36. |
| 20 | `random_seed` | MAPPED | `curobo_solver::IkSolverCfg.random_seed` | `rust/crates/curobo-solver/src/config.rs:62`. `TrajOptConfig` has no `random_seed` (`trajopt.rs:104`); T17 adds one. |
| 21 | `optimizer_collision_activation_distance` | MAPPED | `curobo_solver::IkSolverCfg.collision_activation_distance` | `rust/crates/curobo-solver/src/config.rs:48` (Rust default 0.0, Python default 0.0025; T9/T16 set it explicitly). TrajOpt cost activation differs from `TrajOptConfig.collision_margin` (`trajopt.rs:124`); T17 adds the activation-distance field. |
| 22 | `store_debug` | UNSUPPORTED | n/a (no Rust field) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: MotionPlannerCfg.create(store_debug=True) is not implemented in the stage-1 Rust runtime (debug state capture). Default `False` is accepted. Python disables CUDA graphs when True (`curobo/_src/solver/solver_core_cfg.py:60-64`). |
| 23 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. The default class is accepted and parsed by `TaskCfg`; custom Python config classes cannot cross the Rust boundary (IS-10). |
| 24 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default class accepted; custom classes raise per IS-10. |
| 25 | `max_batch_size` | MAPPED | `curobo_solver::IkSolverCfg.max_batch_size` | `rust/crates/curobo-solver/src/config.rs:20`. `TrajOptConfig` has no batch bound; T17 adds one. Batch slot capacity is the `capacity` argument of `curobo_motion::BatchMotionPlanner::new` (`rust/crates/curobo-motion/src/batch.rs:129`); T24 owns it. |
| 26 | `multi_env` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.multi_env` | `rust/crates/curobo-motion/src/planner.rs:73`. Python requires robot sphere envs >= `max_batch_size` (`motion_planner_cfg.py:332-338`) and skips graph seeding when True. Rust isolates per-slot planners in `curobo_motion::BatchMotionPlanner` (`rust/crates/curobo-motion/src/batch.rs:117`); T24 owns the batch semantics, T23 the single-planner rejection. Default `False` accepted. |
| 27 | `max_goalset` | MAPPED | `curobo_solver::IkSolverCfg.max_goalset` | `rust/crates/curobo-solver/src/config.rs:22`. `TrajOptConfig` goal-set bound is a T17 gap. |
| 28 | `interpolation_dt` | MAPPED | `curobo_solver::TrajOptConfig.max_dt` | `rust/crates/curobo-solver/src/trajopt.rs:116` caps the dense interpolation step; this is the closest existing field to the Python requested dense step (`solver_trajopt_cfg.py` validates `interpolation_dt > 0`). Exact equivalence and named dense-dt behavior are owned by T17. |
| 29 | `interpolation_buffer_size` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.interpolation_buffer_size` | `rust/crates/curobo-solver/src/trajopt.rs:104` has no dense buffer capacity; results own their tensors and `solve_cspace_values` writes caller buffers. Python `None` sizes to `max(1024, dense_horizon)` (`curobo/_src/solver/solver_trajopt_cfg.py:336-343`). Owner T17/T23; default accepted. |
| 30 | `ik_position_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.position_rank_weight` | `rust/crates/curobo-solver/src/config.rs:38`. Python `None` normalizes to `1 / position_tolerance` (`curobo/_src/solver/solver_ik_cfg.py:258-259`); finite non-negative validation at `solver_ik_cfg.py:270`. |
| 31 | `ik_orientation_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.orientation_rank_weight` | `rust/crates/curobo-solver/src/config.rs:40`. Python `None` normalizes to `1 / orientation_tolerance` (`solver_ik_cfg.py:262-263`). |
| 32 | `ik_cspace_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.cspace_rank_weight` | `rust/crates/curobo-solver/src/config.rs:42`. Python factory default 5.0 is forwarded to `IKSolverCfg.create` whose default is 1.0; the Rust field comment (`config.rs:8-14`) documents that the scalar already carries the effective 0.001 per-joint weight. T16 confirms scaling. |
| 33 | `graph_planner_algorithm` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.graph_planner_algorithm` | `rust/crates/curobo-motion/src/planner.rs:73`; Python accepts `"prm"` or `"rrt"` (`curobo/_src/motion/motion_planner_cfg.py:42-48,321`), while Rust `MotionPlanner::new` always builds `BidirectionalRrt` (`planner.rs:518-560`). `PrmPlanner` exists in `rust/crates/curobo-graph/src/lib.rs:960`. Owner T23; default `"prm"` accepted. |
| 34 | `rrt_planner_config` | MAPPED | `curobo_graph::GraphPlannerConfig` | `rust/crates/curobo-graph/src/lib.rs:140`. `BiRRTConfig` fields map to existing `GraphPlannerConfig` fields (section 6.4); seven fields need new Rust fields and `sample_projection` is UNSUPPORTED. Owner T23; default `None` maps to `BiRRTConfig()` defaults. |
| 35 | `fit_graph_seed_to_bspline` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.fit_graph_seed_to_bspline` | `rust/crates/curobo-motion/src/planner.rs:73`. Rust `TrajOptConfig` uses dense `trajectory_steps` (`rust/crates/curobo-solver/src/trajopt.rs:112`), not B-spline control fitting; T23 adds the policy or documents the limited behavior. Default `True` accepted. |
| 36 | `always_run_trajopt` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.always_run_trajopt` | `rust/crates/curobo-motion/src/planner.rs:73`. Existing `MotionPlannerConfig.stop_on_success` (`planner.rs:83`) is a different policy; T23 adds the retime-first seed policy. Default `True` accepted. |
| 37 | `run_trajopt_on_graph_seed` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.run_trajopt_on_graph_seed` | `rust/crates/curobo-motion/src/planner.rs:73`. T23 adds the policy; default `True` accepted. |
| 38 | `enable_trajopt` | NEW_RUST_FIELD | `curobo_motion::MotionPlannerConfig.enable_trajopt` | `rust/crates/curobo-motion/src/planner.rs:73`. T23 adds the retime/validate-only branch; default `True` accepted. |
| 39 | `ik_metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572` parses an override rollout YAML; `None` falls back to `metrics_rollout` (`motion_planner_cfg.py:385-387`). A distinct IK-only runtime rollout slot is not in `IkSolverCfg`; T16 adds one if separate metrics validation is required. |
| 40 | `trajopt_metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572` parses an override rollout YAML; distinct TrajOpt-only runtime slot is absent; T17/T23 add one if separate metrics validation is required. |
| 41 | `enable_timeopt` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.enable_timeopt` | `rust/crates/curobo-solver/src/trajopt.rs:104`; Rust TrajOpt currently emits a uniform-dt plan (`plan_for`, `trajopt.rs:980`) and does not call the fixed-path time-opt solver (`rust/crates/curobo-trajectory/src/timeopt.rs:78`). T17/T18 wire it or document the gap. Default `True` accepted. |
| 42 | `num_knots` | MAPPED | `curobo_model::TransitionModelCfg.n_knots` | `rust/crates/curobo-model/src/task.rs:548`. Python validates an int in `[12, 1024]` (`curobo/_src/types/spline_layout.py:17-28`) and sets the transition model `n_knots`; `None` preserves the default 16. `TrajOptConfig` has `trajectory_steps` (`trajopt.rs:112`) but no knot count; T17 maps it. |
| 43 | `enable_inverse_dynamics` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.enable_inverse_dynamics` | `rust/crates/curobo-solver/src/trajopt.rs:104`. Rust has `Dynamics` (`rust/crates/curobo-kinematics/src/dynamics.rs:349`) and torque limits in timeopt (`rust/crates/curobo-trajectory/src/timeopt.rs:199`), but IK/TrajOpt configs have no flag. Python toggles transition-model `compute_inverse_dynamics` when False (`motion_planner_cfg.py:374-384`). Owner T16/T17; default `True` accepted. |
<!-- check:motion_planner_create:end -->

### 1.1 Reverse map: Rust MotionPlannerConfig (14 fields)

| Rust field (`rust/crates/curobo-motion/src/planner.rs`) | Line | Fed by |
| --- | --- | --- |
| `trajopt` | 75 | Composed `TrajOptConfig` from `trajopt_*` parameters and nested `TrajOptSolverCfg.create`. |
| `max_attempts` | 77 | Per-call `plan_pose(...max_attempts)` policy, not a `create` parameter. |
| `outer_iterations` | 79 | Per-call refinement policy, not a `create` parameter. |
| `graph_attempt_after` | 81 | Per-call `enable_graph_attempt` policy, not a `create` parameter. |
| `stop_on_success` | 83 | Per-call attempt policy, not a `create` parameter. |
| `graph_samples_per_iteration` | 85 | Graph planner YAML/RRT config (`new_nodes_per_iteration` / `samples_per_iteration`). |
| `graph_max_iterations` | 87 | Graph planner YAML/RRT config (`max_path_finding_iterations` / `max_iterations`). |
| `graph_max_nodes_per_tree` | 89 | `rrt_planner_config.max_nodes_per_tree` or graph planner `max_nodes`. |
| `graph_cspace_resolution` | 91 | `rrt_planner_config.cspace_resolution`. |
| `graph_fixed_steer_steps` | 93 | `rrt_planner_config.fixed_steer_steps`. |
| `graph_sampler_seed` | 95 | `graph_planner_resources_config` `sampler_seed` / PRM `graph_path_finder_seed`. |
| `edge_validation_steps` | 97 | Internal edge resolution, no Python `create` parameter. |
| `collision_margin` | 99 | Validation clearance; derived from rollout/collision configuration, no direct `create` parameter. |
| `return_seeds` | 101 | Solve-time IK seed return count, no `create` parameter. |

## 2. Nested IKSolverCfg.create parameters (35)

`curobo/_src/solver/solver_ik_cfg.py:143-186` defines 35 named parameters and no
`**kwargs`.

<!-- check:ik_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`; same handling as MotionPlanner row 1. |
| 2 | `optimizer_configs` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.optimizer_configs` | `rust/crates/curobo-solver/src/config.rs:18`. Default list contains `ik/particle_ik.yml` and `ik/lbfgs_ik.yml`; the two stages map onto Rust seed LM (`lm_iterations`, `config.rs:58`) and collision-aware L-BFGS (`lbfgs_iterations`, `config.rs:60`). Other optimizer names raise NotImplementedError with `[RUST_BLOCKED_ALGORITHM]` (T16). |
| 3 | `metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 4 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 5 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser, same as MotionPlanner row 11 (T19/T23). |
| 6 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`; `None` -> default (`storage.rs:88-100`). |
| 7 | `self_collision_check` | MAPPED | `curobo_solver::IkSolverCfg.self_collision_check` | `rust/crates/curobo-solver/src/config.rs:50`. |
| 8 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy maps cpu default to `DeviceCfg::cpu()` and rejects cuda*. |
| 9 | `num_seeds` | MAPPED | `curobo_solver::IkSolverCfg.num_seeds` | `rust/crates/curobo-solver/src/config.rs:24`. |
| 10 | `position_tolerance` | MAPPED | `curobo_solver::IkSolverCfg.position_tolerance` | `rust/crates/curobo-solver/src/config.rs:26`. |
| 11 | `orientation_tolerance` | MAPPED | `curobo_solver::IkSolverCfg.orientation_tolerance` | `rust/crates/curobo-solver/src/config.rs:28`. |
| 12 | `use_cuda_graph` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.use_cuda_graph` | `rust/crates/curobo-solver/src/config.rs:18`. Accepted and stored; no CUDA graph capture in phases 0-5; default `True` accepted. Runtime flag `curobo_core::RuntimeFlags.cuda_graphs` (`runtime.rs:21`) is separate and no-effect in stage 1. Owner T16/T46. |
| 13 | `random_seed` | MAPPED | `curobo_solver::IkSolverCfg.random_seed` | `rust/crates/curobo-solver/src/config.rs:62`. |
| 14 | `optimizer_collision_activation_distance` | MAPPED | `curobo_solver::IkSolverCfg.collision_activation_distance` | `rust/crates/curobo-solver/src/config.rs:48` (Rust default 0.0; set explicitly by T16). |
| 15 | `store_debug` | UNSUPPORTED | n/a (no Rust field) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: IKSolverCfg.create(store_debug=True) debug state capture is not implemented in the stage-1 Rust runtime. Default `False` accepted. |
| 16 | `override_optimizer_num_iters` | MAPPED | `curobo_solver::IkSolverCfg.lbfgs_iterations` | `rust/crates/curobo-solver/src/config.rs:60`. The `lbfgs` key maps to `lbfgs_iterations` and the `particle` key to `lm_iterations` (`config.rs:58`); non-default overrides for optimizers absent from Rust raise NotImplementedError with `[RUST_BLOCKED_ALGORITHM]` (T16). |
| 17 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 18 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
| 19 | `override_iters_for_multi_link_ik` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.override_iters_for_multi_link_ik` | `rust/crates/curobo-solver/src/config.rs:18` has no multi-link iteration override. Owner T16; default `None` accepted. |
| 20 | `optimization_dt` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.optimization_dt` | `rust/crates/curobo-solver/src/config.rs:18` has no velocity-aware IK dt clamping. Owner T16; default `None` (standard global IK) accepted. |
| 21 | `load_collision_spheres` | NEW_RUST_FIELD | `curobo_model::KinematicsCfg.load_collision_spheres` | `rust/crates/curobo-model/src/robot.rs:306`; Rust robot loading always builds collision spheres. Owner T9/T15; default `True` matches current behavior. |
| 22 | `velocity_regularization_weight` | MAPPED | `curobo_model::CSpaceCostCfg.squared_l2_regularization_weight` | `rust/crates/curobo-model/src/task.rs:103`; Python writes element 0 of this list in the optimizer rollout cspace config (`curobo/_src/solver/solver_ik_cfg.py:288-296`). Parsed by `TaskCfg`; runtime optimizer wiring is T16. |
| 23 | `acceleration_regularization_weight` | MAPPED | `curobo_model::CSpaceCostCfg.squared_l2_regularization_weight` | `rust/crates/curobo-model/src/task.rs:103`; element 1 of the same list (`solver_ik_cfg.py:288-296`); runtime wiring T16. |
| 24 | `success_requires_convergence` | MAPPED | `curobo_solver::IkSolverCfg.success_requires_convergence` | `rust/crates/curobo-solver/src/config.rs:56`. |
| 25 | `seed_position_weight` | MAPPED | `curobo_solver::IkSolverCfg.seed_pose_weight` | `rust/crates/curobo-solver/src/config.rs:32`; Rust stores `[position, rotation]`; Python scalar maps to element 0 (T16). |
| 26 | `seed_orientation_weight` | MAPPED | `curobo_solver::IkSolverCfg.seed_pose_weight` | `rust/crates/curobo-solver/src/config.rs:32`; Python scalar maps to element 1 (T16). |
| 27 | `seed_velocity_weight` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.seed_velocity_weight` | `rust/crates/curobo-solver/src/config.rs:18`; no velocity regularization in the seed LM stage. Owner T16; default 0.0 accepted. |
| 28 | `seed_acceleration_weight` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.seed_acceleration_weight` | `rust/crates/curobo-solver/src/config.rs:18`; no acceleration regularization in the seed LM stage. Owner T16; default 0.0 accepted. |
| 29 | `seed_solver_num_seeds` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.seed_solver_num_seeds` | `rust/crates/curobo-solver/src/config.rs:18`; Rust has a single `num_seeds` (`config.rs:24`) while Python has a separate seed-LM count (factory default 32, dataclass default 64). Owner T16. |
| 30 | `max_batch_size` | MAPPED | `curobo_solver::IkSolverCfg.max_batch_size` | `rust/crates/curobo-solver/src/config.rs:20`. |
| 31 | `multi_env` | NEW_RUST_FIELD | `curobo_solver::IkSolverCfg.multi_env` | `rust/crates/curobo-solver/src/config.rs:18`; no per-batch collision environment sizing in `IkSolverCfg`. Rust `BatchMotionPlanner` isolates one planner per slot (`rust/crates/curobo-motion/src/batch.rs:117`). Owner T16/T24; default `False` accepted. |
| 32 | `max_goalset` | MAPPED | `curobo_solver::IkSolverCfg.max_goalset` | `rust/crates/curobo-solver/src/config.rs:22`. |
| 33 | `position_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.position_rank_weight` | `rust/crates/curobo-solver/src/config.rs:38`; Python `None` -> `1 / position_tolerance` (`solver_ik_cfg.py:258-259`), finite non-negative check at `solver_ik_cfg.py:270`. |
| 34 | `orientation_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.orientation_rank_weight` | `rust/crates/curobo-solver/src/config.rs:40`; Python `None` -> `1 / orientation_tolerance` (`solver_ik_cfg.py:262-263`). |
| 35 | `cspace_rank_weight` | MAPPED | `curobo_solver::IkSolverCfg.cspace_rank_weight` | `rust/crates/curobo-solver/src/config.rs:42`; effective-weight comment at `config.rs:8-14`; T16 confirms scaling. |
<!-- check:ik_create:end -->

## 3. Nested TrajOptSolverCfg.create parameters (31)

`curobo/_src/solver/solver_trajopt_cfg.py:154-191` defines 31 named parameters and no
`**kwargs`.

<!-- check:trajopt_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`. |
| 2 | `optimizer_configs` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.optimizer_configs` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no optimizer-stage list. Default `["trajopt/lbfgs_bspline_trajopt.yml"]`; `particle_trajopt` has no Rust optimizer, raises NotImplementedError with `[RUST_BLOCKED_ALGORITHM]` if requested (T17). |
| 3 | `metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 4 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 5 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser (T19/T23). |
| 6 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`. |
| 7 | `self_collision_check` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.self_collision_check` | `rust/crates/curobo-solver/src/trajopt.rs:104`; `TrajOptConfig` has no self-collision toggle. Owner T17; default `True` accepted. |
| 8 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy. |
| 9 | `num_seeds` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.num_seeds` | `rust/crates/curobo-solver/src/trajopt.rs:104`; single linear seed path (`trajopt.rs:542-611`). Owner T17; default 4 accepted. |
| 10 | `position_tolerance` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.position_tolerance` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no tolerance field. Owner T17; default 0.005 accepted. |
| 11 | `orientation_tolerance` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.orientation_tolerance` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no tolerance field. Owner T17; default 0.05 accepted. |
| 12 | `use_cuda_graph` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.use_cuda_graph` | `rust/crates/curobo-solver/src/trajopt.rs:104`; accepted and stored no-op in phases 0-5. Owner T17/T46; default `True` accepted. |
| 13 | `random_seed` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.random_seed` | `rust/crates/curobo-solver/src/trajopt.rs:104`. Owner T17; default 123 accepted. |
| 14 | `optimizer_collision_activation_distance` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.optimizer_collision_activation_distance` | `rust/crates/curobo-solver/src/trajopt.rs:104`; distinct from validation `collision_margin` (`trajopt.rs:124`). Owner T17; default 0.0025 accepted. |
| 15 | `store_debug` | UNSUPPORTED | n/a (no Rust field) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: TrajOptSolverCfg.create(store_debug=True) debug state capture is not implemented in the stage-1 Rust runtime. Default `False` accepted. |
| 16 | `minimum_trajectory_dt` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.minimum_trajectory_dt` | `rust/crates/curobo-solver/src/trajopt.rs:104`; Rust has `knot_dt`/`max_dt` (`trajopt.rs:114-116`) but no lower dt bound. Owner T17; default 0.002 accepted. |
| 17 | `maximum_trajectory_dt` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.maximum_trajectory_dt` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no upper trajectory dt bound. Owner T17; default 0.2 accepted. |
| 18 | `load_collision_spheres` | NEW_RUST_FIELD | `curobo_model::KinematicsCfg.load_collision_spheres` | `rust/crates/curobo-model/src/robot.rs:306`; robot loading always builds spheres. Owner T9/T15; default `True` matches current behavior. |
| 19 | `override_optimizer_num_iters` | MAPPED | `curobo_solver::TrajOptConfig.initial_max_iters` | `rust/crates/curobo-solver/src/trajopt.rs:106`; the `lbfgs` key feeds `initial_max_iters` when not set explicitly (`curobo/_src/solver/solver_trajopt_cfg.py:329-334`). Other optimizer names have no Rust stage. |
| 20 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 21 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
| 22 | `max_batch_size` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.max_batch_size` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no batch bound. Owner T17; default 1 accepted. |
| 23 | `multi_env` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.multi_env` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no multi-env flag. Owner T17/T24; default `False` accepted. |
| 24 | `max_goalset` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.max_goalset` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no goal-set bound. Owner T17; default 1 accepted. |
| 25 | `interpolation_dt` | MAPPED | `curobo_solver::TrajOptConfig.max_dt` | `rust/crates/curobo-solver/src/trajopt.rs:116` caps the dense interpolation step; Python validates `interpolation_dt > 0` (`solver_trajopt_cfg.py:255-256`). Exact named dense-dt behavior is T17. |
| 26 | `interpolation_buffer_size` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.interpolation_buffer_size` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no dense buffer capacity config; Python `None` -> `max(1024, dense_horizon)` (`solver_trajopt_cfg.py:336-343`). Owner T17/T23; default accepted. |
| 27 | `enable_timeopt` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.enable_timeopt` | `rust/crates/curobo-solver/src/trajopt.rs:104`; Rust TrajOpt emits a uniform-dt plan (`plan_for`, `trajopt.rs:980`) and does not run fixed-path timeopt (`rust/crates/curobo-trajectory/src/timeopt.rs:78`). Owner T17/T18; default `True` accepted. |
| 28 | `initial_max_iters` | MAPPED | `curobo_solver::TrajOptConfig.initial_max_iters` | `rust/crates/curobo-solver/src/trajopt.rs:106`; Python validates a positive int and falls back to the optimizer override or 100 (`solver_trajopt_cfg.py:329-334`). |
| 29 | `initial_check_interval` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.initial_check_interval` | `rust/crates/curobo-solver/src/trajopt.rs:104`; no success-check interval in the Rust descent loop (`trajopt.rs:562-575`). Owner T17; default 50 accepted. |
| 30 | `num_knots` | MAPPED | `curobo_model::TransitionModelCfg.n_knots` | `rust/crates/curobo-model/src/task.rs:548`; Python validates `[12, 1024]` (`curobo/_src/types/spline_layout.py:17-28`) and sets transition `n_knots`. `TrajOptConfig` has `trajectory_steps` (`trajopt.rs:112`) but no knot count; T17 maps it. |
| 31 | `enable_inverse_dynamics` | NEW_RUST_FIELD | `curobo_solver::TrajOptConfig.enable_inverse_dynamics` | `rust/crates/curobo-solver/src/trajopt.rs:104`; Rust `Dynamics` (`rust/crates/curobo-kinematics/src/dynamics.rs:349`) and timeopt effort limits (`rust/crates/curobo-trajectory/src/timeopt.rs:199`) exist, but TrajOpt has no flag or torque constraint. Owner T17; default `True` accepted. |
<!-- check:trajopt_create:end -->

## 4. Nested MPCSolverCfg.create parameters (36 explicit plus `**kwargs`)

`curobo/_src/solver/solver_mpc_cfg.py:129-178` defines 36 named parameters plus
`**kwargs`. Python forwards `**kwargs` to the `MPCSolverCfg` dataclass, so only advanced
dataclass fields are valid keys and an unknown key fails like a dataclass constructor.

<!-- check:mpc_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`. |
| 2 | `optimizer_configs` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.optimizer_configs` | `rust/crates/curobo-solver/src/mpc.rs:138`; Rust MPC uses fixed projected-gradient iterations (`mpc.rs:138-155`). Default `["mpc/lbfgs_mpc.yml"]`; T25 owns mapping or rejecting other optimizer names with `[RUST_BLOCKED_ALGORITHM]`. |
| 3 | `metrics_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 4 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 5 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser (T19/T25). |
| 6 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`. |
| 7 | `self_collision_check` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.self_collision_check` | `rust/crates/curobo-solver/src/mpc.rs:138`; T25 records collision/self-collision weight gaps in `MpcConfig`. Owner T25; default `True` accepted. |
| 8 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy. |
| 9 | `position_tolerance` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.position_tolerance` | `rust/crates/curobo-solver/src/mpc.rs:138`; no tolerance field. Owner T25; default 0.005 accepted. |
| 10 | `orientation_tolerance` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.orientation_tolerance` | `rust/crates/curobo-solver/src/mpc.rs:138`; no tolerance field. Owner T25; default 0.05 accepted. |
| 11 | `use_cuda_graph` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.use_cuda_graph` | `rust/crates/curobo-solver/src/mpc.rs:138`; accepted and stored no-op in phases 0-5. Owner T25/T46; default `True` accepted. |
| 12 | `random_seed` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.random_seed` | `rust/crates/curobo-solver/src/mpc.rs:138`. Owner T25; default 123 accepted. |
| 13 | `optimizer_collision_activation_distance` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.optimizer_collision_activation_distance` | `rust/crates/curobo-solver/src/mpc.rs:138`; no collision activation band. Owner T25; default 0.01 accepted. |
| 14 | `store_debug` | UNSUPPORTED | n/a (no Rust field) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: MPCSolverCfg.create(store_debug=True) debug state capture is not implemented in the stage-1 Rust runtime. Default `False` accepted. |
| 15 | `override_optimizer_num_iters` | MAPPED | `curobo_solver::MpcConfig.iterations` | `rust/crates/curobo-solver/src/mpc.rs:142`; the `lbfgs` key maps to `iterations`; other names have no Rust stage. |
| 16 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 17 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
| 18 | `optimization_dt` | MAPPED | `curobo_solver::MpcConfig.dt` | `rust/crates/curobo-solver/src/mpc.rs:144`. Python writes `optimization_dt` into transition `base_dt`/`max_dt` (`curobo/_src/solver/solver_mpc_cfg.py:262-263`); exact horizon/dt mapping is T25. |
| 19 | `interpolation_steps` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.interpolation_steps` | `rust/crates/curobo-solver/src/mpc.rs:138`; no interpolation-step field. Python requires exactly 4 (`solver_mpc_cfg.py:238-242`). Owner T25; default 4 accepted. |
| 20 | `use_deceleration_on_failure` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.use_deceleration_on_failure` | `rust/crates/curobo-solver/src/mpc.rs:138`; T25 lists the missing safe-deceleration trajectory. Owner T25; default `True` accepted. |
| 21 | `deceleration_time` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.deceleration_time` | `rust/crates/curobo-solver/src/mpc.rs:138`. Owner T25; default `None` accepted. |
| 22 | `deceleration_profile` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.deceleration_profile` | `rust/crates/curobo-solver/src/mpc.rs:138`; Python documents `"exponential"`. Owner T25; default `"exponential"` accepted. |
| 23 | `max_deceleration_time` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.max_deceleration_time` | `rust/crates/curobo-solver/src/mpc.rs:138`. Owner T25; default 2.0 accepted. |
| 24 | `load_collision_spheres` | NEW_RUST_FIELD | `curobo_model::KinematicsCfg.load_collision_spheres` | `rust/crates/curobo-model/src/robot.rs:306`; robot loading always builds spheres. Owner T9/T15; default `True` matches current behavior. |
| 25 | `num_control_points` | MAPPED | `curobo_model::TransitionModelCfg.n_knots` | `rust/crates/curobo-model/src/task.rs:548`; Python writes `n_knots` when not `None` (`solver_mpc_cfg.py:266-267`). |
| 26 | `squared_l2_regularization_weight` | MAPPED | `curobo_model::CSpaceCostCfg.squared_l2_regularization_weight` | `rust/crates/curobo-model/src/task.rs:103`; Python writes the optimizer cspace list (`solver_mpc_cfg.py:270-273`). Parsed by `TaskCfg`; `MpcConfig` has no regularization weights (T25). |
| 27 | `warm_start_optimization_num_iters` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.warm_start_optimization_num_iters` | `rust/crates/curobo-solver/src/mpc.rs:138`; Rust cold and warm start share `cfg.iterations` (`mpc.rs:472-490`). Owner T25; default 200 accepted. |
| 28 | `cold_start_optimization_num_iters` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.cold_start_optimization_num_iters` | `rust/crates/curobo-solver/src/mpc.rs:138`; shared `iterations` today. Owner T25; default 300 accepted. |
| 29 | `max_batch_size` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.max_batch_size` | `rust/crates/curobo-solver/src/mpc.rs:138`; no batch bound. Owner T25; default 1 accepted. |
| 30 | `multi_env` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.multi_env` | `rust/crates/curobo-solver/src/mpc.rs:138`; no multi-env flag. Owner T25; default `False` accepted. |
| 31 | `max_goalset` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.max_goalset` | `rust/crates/curobo-solver/src/mpc.rs:138`; no goal-set bound. Owner T25; default 1 accepted. |
| 32 | `use_graph_seed` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.use_graph_seed` | `rust/crates/curobo-solver/src/mpc.rs:138`; Rust `MpcController` has no graph seeding or graph-seed warmup. Python validates the boolean and requires `num_seeds == 1` when True (`curobo/_src/solver/solver_mpc_cfg.py:245-248`). Owner T25; default `False` accepted. |
| 33 | `graph_planner_resources_config` | MAPPED | `curobo_model::TaskCfg.graph_planner_resources` | `rust/crates/curobo-model/src/task.rs:578`; used only when `use_graph_seed` is true. |
| 34 | `graph_planner_rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`; used only when `use_graph_seed` is true. |
| 35 | `graph_planner_transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`; used only when `use_graph_seed` is true. |
| 36 | `rrt_planner_config` | MAPPED | `curobo_graph::GraphPlannerConfig` | `rust/crates/curobo-graph/src/lib.rs:140`; `BiRRTConfig` mapping per section 6.4; used only when `use_graph_seed` is true. |
| 37 | `**kwargs` | NEW_RUST_FIELD | `curobo_solver::MpcConfig.num_seeds` | `rust/crates/curobo-solver/src/mpc.rs:138`; accepts advanced `MPCSolverCfg` dataclass fields not explicit above (`num_seeds`, `non_terminal_tool_pose_weight_factor`). Unknown keys must raise TypeError like the Python dataclass (T10/T25). |
<!-- check:mpc_create:end -->

## 5. Graph planner configurations

### 5.1 PRMGraphPlannerCfg.create parameters (13)

`curobo/_src/graph_planner/graph_planner_prm_cfg.py:118-135` defines 13 named parameters
and no `**kwargs`.

<!-- check:prm_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`. |
| 2 | `graph_planner_config` | MAPPED | `curobo_model::TaskCfg.graph_planner` | `rust/crates/curobo-model/src/task.rs:576` parses `exact_graph_planner.yml` into `GraphPlannerCfg` (`task.rs:461`); Rust `GraphPlannerConfig` exposes `prm_samples`, `prm_connection_radius`, `prm_max_neighbors` (`rust/crates/curobo-graph/src/lib.rs:174-178`). Reconciling YAML keys with PRM fields is T23. |
| 3 | `resources_config` | MAPPED | `curobo_model::TaskCfg.graph_planner_resources` | `rust/crates/curobo-model/src/task.rs:578`. |
| 4 | `rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 5 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 6 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser (T19/T23). |
| 7 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`. |
| 8 | `self_collision_check` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.self_collision_check` | `rust/crates/curobo-graph/src/lib.rs:140`; the Rust graph edge validator has no self-collision flag (feasibility is collision-margin based). Owner T23; default `True` accepted. |
| 9 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy. |
| 10 | `use_cuda_graph_for_rollout` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.use_cuda_graph_for_rollout` | `rust/crates/curobo-graph/src/lib.rs:140`; accepted and stored no-op in phases 0-5. Owner T23/T46; default `True` accepted. |
| 11 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 12 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
| 13 | `graph_path_finder_seed` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.graph_path_finder_seed` | `rust/crates/curobo-graph/src/lib.rs:140`; Python keeps this seed separate from the resource `sampler_seed`; Rust exposes one `sampler_seed` (`lib.rs:166`). Owner T23; default 42 accepted. |
<!-- check:prm_create:end -->

### 5.2 RRTGraphPlannerCfg.create parameters (11)

`curobo/_src/graph_planner/rrt/config_rrt_graph_planner.py:30-45` defines 11 named
parameters and no `**kwargs`.

<!-- check:rrt_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`. |
| 2 | `planner` | MAPPED | `curobo_graph::GraphPlannerConfig` | `rust/crates/curobo-graph/src/lib.rs:140`; `BiRRTConfig` fields map per section 5.4; `None` maps to `BiRRTConfig()` defaults. Gaps in section 5.4 are T23. |
| 3 | `resources_config` | MAPPED | `curobo_model::TaskCfg.graph_planner_resources` | `rust/crates/curobo-model/src/task.rs:578`. |
| 4 | `rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 5 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 6 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser (T19/T23). |
| 7 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`. |
| 8 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy. |
| 9 | `use_cuda_graph_for_rollout` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.use_cuda_graph_for_rollout` | `rust/crates/curobo-graph/src/lib.rs:140`; accepted and stored no-op in phases 0-5. Owner T23/T46; default `True` accepted. |
| 10 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 11 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
<!-- check:rrt_create:end -->

### 5.3 GraphPlannerResourcesCfg.create parameters (11)

`curobo/_src/graph_planner/config_graph_planner_resources.py:39-54` defines 11 named
parameters and no `**kwargs`.

<!-- check:resources_create:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `robot` | MAPPED | `curobo_model::KinematicsModel::from_robot_file` -> `curobo_kinematics::Kinematics` | `rust/crates/curobo-model/src/model.rs:142`. |
| 2 | `resources_config` | MAPPED | `curobo_model::TaskCfg.graph_planner_resources` | `rust/crates/curobo-model/src/task.rs:578` parses `resources.yml` into `GraphPlannerResourcesCfg` (`task.rs:492`). |
| 3 | `rollout` | MAPPED | `curobo_model::TaskCfg.rollout` | `rust/crates/curobo-model/src/task.rs:572`. |
| 4 | `transition_model` | MAPPED | `curobo_model::TaskCfg.transition_model_cfg` | `rust/crates/curobo-model/src/task.rs:580`. |
| 5 | `scene_model` | NEW_RUST_FIELD | `curobo_collision::Scene::from_config` | `rust/crates/curobo-collision/src/scene.rs:22`; planned scene YAML parser (T19/T23). |
| 6 | `collision_cache` | MAPPED | `curobo_collision::SceneCapacity` | `rust/crates/curobo-collision/src/storage.rs:71`. |
| 7 | `device_cfg` | MAPPED | `curobo_types::DeviceCfg` | `rust/crates/curobo-types/src/device_cfg.rs:157`; T6 policy. |
| 8 | `use_cuda_graph_for_rollout` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.use_cuda_graph_for_rollout` | `rust/crates/curobo-graph/src/lib.rs:140`; accepted and stored no-op in phases 0-5. Owner T23/T46; default `True` accepted. |
| 9 | `transition_model_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom transition_model_config_instance_type classes are not supported; use the default RobotStateTransitionCfg. Default accepted (IS-10). |
| 10 | `cost_manager_config_instance_type` | UNSUPPORTED | n/a (custom Python class) | [OUT_OF_SCOPE_INTERNALS] Planned error: NotImplementedError: custom cost_manager_config_instance_type classes are not supported; use the default RobotCostManagerCfg. Default accepted (IS-10). |
| 11 | `parameter_overrides` | MAPPED | `curobo_model::GraphPlannerResourcesCfg` | `rust/crates/curobo-model/src/task.rs:492`; overrides the five resource fields (`feasibility_buffer_size`, `steer_buffer_size`, `cspace_similarity_threshold`, `sample_rejection_ratio`, `sampler_seed`, `task.rs:494-502`) before resolution. T23 applies the overrides after YAML parsing. |
<!-- check:resources_create:end -->

### 5.4 BiRRTConfig fields (16)

`curobo/_src/graph_planner/rrt/planner_bi_rrt.py:69-95` defines the 16 `BiRRTConfig`
dataclass fields. `MotionPlanner::new` currently derives a `GraphPlannerConfig` from
`MotionPlannerConfig` graph fields (`rust/crates/curobo-motion/src/planner.rs:518-545`);
the Rust fields below are the targets for a direct `BiRRTConfig` mapping (T23).

<!-- check:birrt_fields:begin -->
| # | Parameter | Status | Rust target | Evidence / planned error |
| --- | --- | --- | --- | --- |
| 1 | `samples_per_iteration` | MAPPED | `curobo_graph::GraphPlannerConfig.samples_per_iteration` | `rust/crates/curobo-graph/src/lib.rs:150`. |
| 2 | `max_iterations` | MAPPED | `curobo_graph::GraphPlannerConfig.max_iterations` | `rust/crates/curobo-graph/src/lib.rs:152`. |
| 3 | `failure_extension_iterations` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.failure_extension_iterations` | `rust/crates/curobo-graph/src/lib.rs:140`; Rust growth budget is `max_iterations` only (`lib.rs:152`). Python validates node capacity against `max_iterations + failure_extension_iterations` (`curobo/_src/graph_planner/rrt/planner_bi_rrt.py:135-143`); T23 adds the growth budget or rejects a non-default value, and the default 20 must not be silently dropped. |
| 4 | `max_nodes_per_tree` | MAPPED | `curobo_graph::GraphPlannerConfig.max_nodes_per_tree` | `rust/crates/curobo-graph/src/lib.rs:154`. |
| 5 | `max_batched_lanes` | MAPPED | `curobo_graph::GraphPlannerConfig.max_batched_lanes` | `rust/crates/curobo-graph/src/lib.rs:156`. |
| 6 | `max_extension_distance` | MAPPED | `curobo_graph::GraphPlannerConfig.max_extension_distance` | `rust/crates/curobo-graph/src/lib.rs:162`. |
| 7 | `cspace_resolution` | MAPPED | `curobo_graph::GraphPlannerConfig.cspace_resolution` | `rust/crates/curobo-graph/src/lib.rs:158`. |
| 8 | `fixed_steer_steps` | MAPPED | `curobo_graph::GraphPlannerConfig.fixed_steer_steps` | `rust/crates/curobo-graph/src/lib.rs:160`. |
| 9 | `frontier_sample_scale` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.frontier_sample_scale` | `rust/crates/curobo-graph/src/lib.rs:140`; no frontier sampling scale. Owner T23; default 0.7 accepted. |
| 10 | `profile_cuda_events` | UNSUPPORTED | n/a (no Rust field) | [CUDA_ONLY] Planned error: NotImplementedError: rrt_planner_config.profile_cuda_events=True needs CUDA event profiling, which is not available in phases 0-5. Default `False` accepted. |
| 11 | `profile_cuda_event_phase` | UNSUPPORTED | n/a (no Rust field) | [CUDA_ONLY] Planned error: NotImplementedError: rrt_planner_config.profile_cuda_event_phase is only used with profile_cuda_events=True, which is unavailable in phases 0-5. Default `"step_total"` accepted. |
| 12 | `measure_shortcut_time` | UNSUPPORTED | n/a (no Rust field) | [CUDA_ONLY] Planned error: NotImplementedError: rrt_planner_config.measure_shortcut_time=True times shortcut search with torch.cuda.Event and is unavailable in phases 0-5. The Python source requires `runtime.cuda_event_timers` and creates CUDA events (`planner_bi_rrt.py:1622-1628`); default `False` accepted. |
| 13 | `shortcut_path` | MAPPED | `curobo_graph::GraphPlannerConfig.shortcut_path` | `rust/crates/curobo-graph/src/lib.rs:168`. |
| 14 | `shortcut_path_capacity` | MAPPED | `curobo_graph::GraphPlannerConfig.shortcut_path_capacity` | `rust/crates/curobo-graph/src/lib.rs:170`. |
| 15 | `shortcut_state_capacity` | NEW_RUST_FIELD | `curobo_graph::GraphPlannerConfig.shortcut_state_capacity` | `rust/crates/curobo-graph/src/lib.rs:140`; no separate state capacity. Owner T23; default `None` accepted. |
| 16 | `sample_projection` | UNSUPPORTED | n/a (no Rust field) | [RUST_BLOCKED_ALGORITHM] Planned error: NotImplementedError: rrt_planner_config.sample_projection invalid-proposal projection is not implemented in curobo-graph. Default `None` accepted; the eight `RRTSampleProjectionConfig` fields (`curobo/_src/graph_planner/rrt/rrt_projection_sample.py:61-75`) are unmapped. |
<!-- check:birrt_fields:end -->

### 5.5 GraphPlannerConfig (19 fields) reverse map

| Rust field (`rust/crates/curobo-graph/src/lib.rs`) | Line | Fed by |
| --- | --- | --- |
| `num_dof` | 142 | Kinematics model joint count (`planner.rs:518`). |
| `lower` | 144 | Kinematics joint lower limits. |
| `upper` | 146 | Kinematics joint upper limits. |
| `distance_weight` | 148 | All ones in `MotionPlanner::new`. |
| `samples_per_iteration` | 150 | `BiRRTConfig.samples_per_iteration` or `MotionPlannerConfig.graph_samples_per_iteration`. |
| `max_iterations` | 152 | `BiRRTConfig.max_iterations` or `MotionPlannerConfig.graph_max_iterations`. |
| `max_nodes_per_tree` | 154 | `BiRRTConfig.max_nodes_per_tree` or `MotionPlannerConfig.graph_max_nodes_per_tree`. |
| `max_batched_lanes` | 156 | `BiRRTConfig.max_batched_lanes` (1 in single-planner construction). |
| `cspace_resolution` | 158 | `BiRRTConfig.cspace_resolution` or `MotionPlannerConfig.graph_cspace_resolution`. |
| `fixed_steer_steps` | 160 | `BiRRTConfig.fixed_steer_steps` or `MotionPlannerConfig.graph_fixed_steer_steps`. |
| `max_extension_distance` | 162 | `BiRRTConfig.max_extension_distance` or derived from resolution times steps. |
| `similarity_threshold` | 164 | Derived (resolution times 0.25) in `MotionPlanner::new`; no Python create parameter. |
| `sampler_seed` | 166 | `BiRRTConfig` has no seed; resources `sampler_seed` or `MotionPlannerConfig.graph_sampler_seed`. |
| `shortcut_path` | 168 | `BiRRTConfig.shortcut_path` (false in `MotionPlanner::new`). |
| `shortcut_path_capacity` | 170 | `BiRRTConfig.shortcut_path_capacity`. |
| `max_path_nodes` | 172 | `BiRRTConfig.max_nodes_per_tree` in `MotionPlanner::new`. |
| `prm_samples` | 174 | PRM configuration (no Typed YAML field today; fixed 128 in `MotionPlanner::new`). |
| `prm_connection_radius` | 176 | PRM configuration (derived from resolution in `MotionPlanner::new`). |
| `prm_max_neighbors` | 178 | PRM configuration (fixed 12 in `MotionPlanner::new`). |

## 6. Supporting config structs

These structs are reached through the `create` factories above. Their Rust counterparts are
`curobo_model::TaskCfg` sections, `curobo_types::DeviceCfg`, `curobo_collision::SceneCapacity`,
or planned fields in the same solver configs. They are summarized by field count rather than
repeated row by row.

| Python struct | Fields | Rust target | Status / notes |
| --- | --- | --- | --- |
| `SolverCoreCfg` (`solver_core_cfg.py:37-51`) | 8 | `curobo_model::TaskCfg` sections plus new solver fields | `metrics_rollout_config`, `optimizer_rollout_configs`, `optimizer_configs` have no Rust fields on `IkSolverCfg`/`TrajOptConfig`; `scene_collision_cfg` maps to `Scene`/`SceneCapacity`; `device_cfg` maps to `curobo_types::DeviceCfg`; `use_cuda_graph`, `random_seed`, `store_debug` follow rows 19/20/22 of section 1. T9/T16/T17. |
| `SceneCollisionCfg` (`collision_scene.py:43-52`) | 5 | `curobo_types::DeviceCfg`, `curobo_collision::SceneCapacity`, `curobo_collision::Scene` | `device_cfg` and `cache` map to existing Rust types; `scene_model` needs `curobo_collision::Scene::from_config`; `num_envs` and `max_distance` are not in Rust `Scene` or `SceneCollisionCfg` (`rust/crates/curobo-collision/src/collision.rs:867` is a query-cost config with weight/activation/sum/overwrite fields, not this struct). T19. |
| `RobotCostManagerCfg` (`cost_manager_robot_cfg.py:37-85`) | 9 | `curobo_model::CostCfg`/`ConstraintCfg`/`ConvergenceCfg` via `TaskCfg.rollout` | 8 cost slots plus `class_type`; `class_type` maps to a concrete Rust manager, not a config field. Custom `cost_manager_config_instance_type` classes are UNSUPPORTED (section 1 row 24). |
| `RobotRolloutCfg` (`rollout_robot_cfg.py:22-63`) | 11 | `curobo_model::RolloutCfg` and `TaskCfg` sections | `device_cfg` -> `DeviceCfg`; transition/cost/constraint/convergence/scene configs parse via `TaskCfg` (`task.rs:570-583`); `sampler_seed` needs a Rust rollout field (not in `TaskCfg`). T16/T17. |
| `RobotStateTransitionCfg` (`robot_state_transition_cfg.py:52-78`) | 17 | `curobo_model::TransitionModelCfg` (`task.rs:538`, 9 fields) | Rust parses control space, dt params, horizon, interpolation steps, n_knots, state filter, teleport mode, vel_scale, return_full_act_buffer; Python fields `robot_config`, `device_cfg`, `batch_size`, `state_finite_difference_mode`, `filter_robot_command`, `compute_jacobian`, `class_type`, `compute_inverse_dynamics` need new parser/config fields or are Python-side only. `TimeTrajCfg` (3 fields) maps to `DtTrajParams` (`task.rs:507`, 3 fields); `SplineLayout` (3 fields) maps to the transition knot fields. T9/T15. |
| `DeviceCfg` (`device_cfg.py:16-24`) | 5 | `curobo_types::DeviceCfg` (`device_cfg.rs:157-163`) | Same five fields; T6 approved divergence makes the Python default `cpu` and maps `device` to `DeviceCfg::cpu()` or `Device::parse`; only float32 accepted in stage 1. |
| `RobotCfg` (`robot.py:22-32`) | 3 | `curobo_model::RobotCfg` (`robot.rs:527`) | `kinematics` -> `RobotCfg.kinematics: KinematicsCfg`; `dynamics` -> `RobotCfg.dynamics: Option<DynamicsCfg>`; `device_cfg` is a Python-side field (Rust `DeviceCfg` exists separately). |
| `TaskCfg` sections (Rust `task.rs:570-583`) | 6 | `curobo_model::TaskCfg` | `rollout` (`RolloutCfg`), `optimizer` (`OptimizerCfg` with `SolverType` LBFGS/MPPI/etc.), `graph_planner` (`GraphPlannerCfg`), `graph_planner_resources` (`GraphPlannerResourcesCfg`), `transition_model_cfg` (`TransitionModelCfg`), `scene_collision_checker_cfg` (`SceneCollisionCheckerCfg`). `config_all.rs:381` verifies all 14 task YAML files parse. |
| Rust `SceneCollisionCfg` (`collision.rs:867`) | 4 | `curobo_collision::SceneCollisionCfg` | Query-cost configuration (`weight`, `activation_distance`, `sum_distance`, `overwrite_output`), different from the Python `SceneCollisionCfg`. Not a target for any `MotionPlannerCfg.create` parameter. |

## 7. Automated mapping check

The T5 check is a temporary AST script recorded verbatim in
`.omo/evidence/rust-python-api-parity/task-5-rust-python-api-parity.log` (T5 adds no
product helper). It reads the live Python sources with `ast` and never imports `curobo`,
`torch`, or any built extension:

1. Extracts the exact named parameter list (and `**kwargs` presence) from each factory in
   the Python sources and the dataclass fields of `BiRRTConfig`.
2. Parses every `<!-- check:<name>:begin --> ... <!-- check:<name>:end -->` block above as a
   5-column table and compares exact ordered name sets, reporting any missing, duplicate, or
   unexpected parameter by name.
3. Requires every row status to be `MAPPED`, `NEW_RUST_FIELD`, or `UNSUPPORTED`; rejects an
   unknown or empty status.
4. For `MAPPED`, resolves each backticked `curobo_*` token in the Rust target column against
   the Rust crate sources and verifies every cited `rust/crates/...rs:line` exists.
5. For `NEW_RUST_FIELD`, verifies the host Rust type exists and the named field or method is
   absent today (a stale row fails); verifies cited Rust evidence lines exist.
6. For `UNSUPPORTED`, requires one of the four allowed categories and a `Planned error:`
   exception type.

The QA mutation test removes one row from a temporary copy of this document; the checker
must exit non-zero naming the removed parameter, and must return to exit 0 after the real
document is restored.
