# cuRobo Python API gap matrix (T2)

Triage matrix for every T1 public symbol and member (23 `curobo` modules, 125 `__all__` symbols, 1968 members) plus the 8 `curobo.content` helpers and `curobo.__version__`. The machine-readable source is [api_gap_matrix.json](api_gap_matrix.json); `tests/check_gap_matrix.py` validates live against `tests/api_surface.json` and the Rust sources.

This document is a gating/triage report: **it claims no behavior parity**. Phase 0-5 proofs are signature/config-shape presence plus each closing todo's behavior tests. Live Python-cuRobo parity and CUDA behavior remain stage-6 gated.

## Status definitions

| Status | Meaning | Checker obligation |
| --- | --- | --- |
| `BOUND_TESTED` | Rust source at the cited path provides the capability for this member; the closing todo binds it and proves it with a behavior test. T2 claims no behavior parity beyond that future test. | existing rust_path under rust/crates + rust_symbol verified in that file; valid closing todo |
| `RUST_CAPABLE_UNBOUND` | Rust source at the cited path provides the supporting primitive/capability, but the Python member is facade glue or an adapter with no 1:1 Rust API yet; the closing todo adds the binding + behavior test. | existing rust_path under rust/crates + rust_symbol verified in that file; valid closing todo |
| `RUST_MISSING` | No supporting Rust implementation exists today; the closing todo adds the Rust field/method/facade or registers a blocked probe. Host or planned path names the gap location. | valid closing todo; host/planned path (or null); no symbol claim |
| `DIVERGENT` | Rust implementation exists but differs semantically from the Python member; the closing todo reconciles explicitly or registers a probe and must not claim parity. | existing rust_path under rust/crates + rust_symbol verified in that file; valid closing todo |
| `OPTIONAL_DEP` | Behavior is bound only with an optional Python dependency/backend; the no-dependency path is behavior-tested to raise ImportError/NotImplementedError. Optional packages are never required. | existing rust_path under rust/crates + rust_symbol verified in that file; valid closing todo |
| `EXPLICITLY_UNSUPPORTED` | Registered unsupported entry: invoking the probe raises the documented error. Every row carries one of the four allowed categories and a probe id from the probe registry (T3 consumes these rows). | allowed category + registered probe id with matching category; valid closing todo |

## Overall counts

| Metric | Value |
| --- | --- |
| `t1_total_all_symbols` | 125 |
| `t1_total_member_count` | 1968 |
| `content_symbols` | 8 |
| `version_symbols` | 1 |
| `total_symbol_rows` | 134 |
| `total_member_rows` | 1968 |
| `total_rows` | 2102 |
| `bound_tested` | 419 |
| `explicitly_unsupported` | 48 |

Per-status totals: `BOUND_TESTED`=419, `RUST_CAPABLE_UNBOUND`=1280, `RUST_MISSING`=325, `DIVERGENT`=7, `OPTIONAL_DEP`=23, `EXPLICITLY_UNSUPPORTED`=48.

## Per-module triage counts

| Module | T1 file | Symbols | Members | Rows | BOUND_TESTED | RUST_CAPABLE_UNBOUND | RUST_MISSING | DIVERGENT | OPTIONAL_DEP | EXPLICITLY_UNSUPPORTED | Closing todos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| curobo.batch_motion_planner | curobo/batch_motion_planner.py | 2 | 50 | 52 | 5 | 28 | 19 | 0 | 0 | 0 | T10,T24 |
| curobo.collision_checking | curobo/collision_checking.py | 2 | 44 | 46 | 0 | 25 | 21 | 0 | 0 | 0 | T20 |
| curobo.config_io | curobo/config_io.py | 11 | 0 | 11 | 3 | 8 | 0 | 0 | 0 | 0 | T36 |
| curobo.inverse_kinematics | curobo/inverse_kinematics.py | 3 | 103 | 106 | 34 | 51 | 20 | 0 | 0 | 1 | T9,T16 |
| curobo.kinematics | curobo/kinematics.py | 3 | 59 | 62 | 14 | 38 | 10 | 0 | 0 | 0 | T9,T15 |
| curobo.logging | curobo/logging.py | 5 | 0 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | T36 |
| curobo.model_predictive_control | curobo/model_predictive_control.py | 3 | 128 | 131 | 10 | 92 | 28 | 0 | 0 | 1 | T10,T25 |
| curobo.motion_planner | curobo/motion_planner.py | 3 | 86 | 89 | 14 | 69 | 6 | 0 | 0 | 0 | T10,T23 |
| curobo.motion_retargeter | curobo/motion_retargeter.py | 5 | 68 | 73 | 28 | 21 | 19 | 3 | 0 | 2 | T10,T26 |
| curobo.optim | curobo/optim.py | 11 | 415 | 426 | 115 | 243 | 67 | 0 | 0 | 1 | T33,T34 |
| curobo.perception | curobo/perception.py | 14 | 205 | 219 | 28 | 119 | 32 | 3 | 1 | 36 | T11,T27,T28,T29 |
| curobo.profiling | curobo/profiling.py | 1 | 4 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | T36 |
| curobo.robot_builder | curobo/robot_builder.py | 2 | 30 | 32 | 2 | 9 | 19 | 0 | 2 | 0 | T30 |
| curobo.robot_parser | curobo/robot_parser.py | 1 | 17 | 18 | 1 | 13 | 4 | 0 | 0 | 0 | T31 |
| curobo.rollout | curobo/rollout.py | 2 | 42 | 44 | 12 | 31 | 1 | 0 | 0 | 0 | T35 |
| curobo.runtime | curobo/runtime.py | 16 | 0 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | T36 |
| curobo.scene | curobo/scene.py | 9 | 193 | 202 | 3 | 169 | 12 | 0 | 16 | 2 | T19 |
| curobo.servo | curobo/servo.py | 1 | 21 | 22 | 11 | 5 | 6 | 0 | 0 | 0 | T21 |
| curobo.sphere_fit | curobo/sphere_fit.py | 5 | 20 | 25 | 4 | 20 | 1 | 0 | 0 | 0 | T22 |
| curobo.trajectory_optimizer | curobo/trajectory_optimizer.py | 3 | 128 | 131 | 11 | 89 | 30 | 0 | 0 | 1 | T9,T17 |
| curobo.trajectory_timeopt | curobo/trajectory_timeopt.py | 3 | 34 | 37 | 6 | 27 | 4 | 0 | 0 | 0 | T11,T18 |
| curobo.types | curobo/types.py | 18 | 321 | 339 | 93 | 221 | 18 | 0 | 3 | 4 | T6,T7,T8 |
| curobo.viewer | curobo/viewer.py | 2 | 0 | 2 | 0 | 0 | 0 | 1 | 1 | 0 | T32 |
| curobo.content | curobo/content/__init__.py | 8 | 0 | 8 | 0 | 0 | 8 | 0 | 0 | 0 | T12 |
| curobo | curobo/_version.py | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | T13 |

## Per-config field/parameter counts

| Config | Python refs | Factory / field source | Python count | Rust config | Rust fields | Rust path | BOUND_TESTED | RUST_CAPABLE_UNBOUND | RUST_MISSING | DIVERGENT | OPTIONAL_DEP | EXPLICITLY_UNSUPPORTED | Todo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| motion_planner_cfg_create | curobo.motion_planner.MotionPlannerCfg<br>curobo.batch_motion_planner.MotionPlannerCfg | create | 43 | MotionPlannerConfig | 16 | rust/crates/curobo-motion/src/planner.rs | 26 | 0 | 14 | 0 | 0 | 3 | T10 |
| ik_solver_cfg_create | curobo.inverse_kinematics.InverseKinematicsCfg | create | 35 | IkSolverCfg | 22 | rust/crates/curobo-solver/src/config.rs | 22 | 0 | 10 | 0 | 0 | 3 | T9 |
| trajopt_solver_cfg_create | curobo.trajectory_optimizer.TrajectoryOptimizerCfg | create | 31 | TrajOptConfig | 17 | rust/crates/curobo-solver/src/trajopt.rs | 9 | 0 | 19 | 0 | 0 | 3 | T9 |
| mpc_solver_cfg_create | curobo.model_predictive_control.ModelPredictiveControlCfg | create (36 named + 1 **kwargs) | 37 | MpcConfig | 10 | rust/crates/curobo-solver/src/mpc.rs | 13 | 0 | 21 | 0 | 0 | 3 | T10 |
| motion_retargeter_cfg_create | curobo.motion_retargeter.MotionRetargeterCfg | create | 24 | RetargetConfig | 6 | rust/crates/curobo-retarget/src/lib.rs | 4 | 3 | 16 | 0 | 0 | 1 | T10 |
| mapper_cfg_fields | curobo.perception.MapperCfg | dataclass fields | 48 | MapperConfig | 7 | rust/crates/curobo-perception/src/mapper.rs | 16 | 9 | 9 | 3 | 0 | 11 | T11 |

- **motion_planner_cfg_create**: 43 Python params vs 16 Rust `MotionPlannerConfig` fields. T5 mapping: 43 create params vs 16 MotionPlannerConfig fields. MAPPED entries bind to existing fields/types; NEW_RUST_FIELD entries are RUST_MISSING and the owning todo adds them.
- **ik_solver_cfg_create**: 35 Python params vs 22 Rust `IkSolverCfg` fields. 35 IKSolverCfg.create params vs 22 IkSolverCfg fields (public name InverseKinematicsCfg, class __name__ IKSolverCfg).
- **trajopt_solver_cfg_create**: 31 Python params vs 17 Rust `TrajOptConfig` fields. 31 TrajOptSolverCfg.create params vs 17 TrajOptConfig fields (public name TrajectoryOptimizerCfg, class __name__ TrajOptSolverCfg).
- **mpc_solver_cfg_create**: 37 Python params vs 10 Rust `MpcConfig` fields. MPCSolverCfg.create: 36 explicit named parameters + **kwargs (37 T1 parameter entries) vs 10 MpcConfig fields; **kwargs accepts only documented MPCSolverCfg dataclass fields, unknown keys raise TypeError.
- **motion_retargeter_cfg_create**: 24 Python params vs 6 Rust `RetargetConfig` fields. 24 MotionRetargeterCfg.create params vs 6 RetargetConfig fields; curobo-retarget implements single-axis mapping only, so IK/MPC-mode fields are RUST_MISSING (T10/T26) and use_mpc is a registered RUST_BLOCKED_ALGORITHM probe.
- **mapper_cfg_fields**: 48 Python fields vs 7 Rust `MapperConfig` fields. MapperCfg 48 dataclass fields vs MapperConfig 7 top-level fields (nested StorageConfig 9, IntegratorConfig 5, EsdfConfig 6, MeshExtractionConfig 4). Feature/instance channels and per-kernel profiling are registered unsupported; only gather seeding + JFA EDTSolvers are ported (divergent defaults recorded).

## Per-module missing methods (RUST_MISSING method rows)

| Module | Symbol | Count | Missing methods |
| --- | --- | --- | --- |
| curobo.batch_motion_planner | BatchMotionPlanner | 13 | warmup, prepare_pose_waypoints, plan_pose_waypoints, plan_grasp, compute_kinematics, clear_scene_cache, enable_link_collision, disable_link_collision, update_tool_pose_criteria, update_tool_relative_transform_criteria, update_tool_velocity_limit_criteria, update_link_inertial, update_links_inertial |
| curobo.collision_checking | RobotCollisionChecker | 8 | load_from_config, setup_batch_tensors, sample, validate, sample_trajectory, validate_trajectory, pose_distance, get_point_robot_distance |
| curobo.collision_checking | RobotCollisionCheckerCfg | 1 | load_from_config |
| curobo.inverse_kinematics | InverseKinematics | 11 | sample_configs, update_link_inertial, update_links_inertial, debug_dump, enable_tool_pose_tracking, disable_tool_pose_tracking, enable_joint_position_tracking, disable_joint_position_tracking, reset_shape, reset_cuda_graph, destroy |
| curobo.kinematics | Kinematics | 4 | get_robot_link_meshes, get_robot_as_mesh, get_link_mesh, update_kinematics_config |
| curobo.model_predictive_control | ModelPredictiveControl | 8 | update_tool_relative_transform_target, update_seed_trajectory_from_goal_state, warmup_graph_seed, update_goal_tool_poses_with_graph_seed, prepare_safe_deceleration_trajectory, set_default_goal_from_current_state, reset_robot, reset_robot_id |
| curobo.motion_retargeter | MotionRetargeter | 1 | reset |
| curobo.perception | Mapper | 10 | clear_region, clear_blocks, clear_instance_slot, extract_textured_mesh, extract_occupied_points, get_matching_feature_voxels, save_blocks, load_blocks, import_blocks, update_static_obstacles |
| curobo.perception | RobotSegmenter | 1 | from_robot_file |
| curobo.perception | RenderedFeatures | 1 | features |
| curobo.robot_builder | RobotBuilder | 7 | fit_collision_spheres, refit_link_spheres, compute_collision_matrix, add_collision_ignore, remove_collision_ignore, save, save_xrdf |
| curobo.robot_builder | RobotDebugger | 6 | from_xrdf, check_default_joint_configuration_collision, check_collision_at_config, sample_collision_checks, find_never_colliding_pairs, print_collision_matrix_stats |
| curobo.robot_parser | UrdfRobotParser | 4 | get_parent_transform, add_absolute_path_to_link_meshes, get_link_geometry, get_link_mesh |
| curobo.scene | Scene | 9 | create_obb_world, create_mesh_scene, create_collision_support_world, create_merged_mesh_world, get_obb_world, get_mesh_world, get_collision_check_world, get_cache_dict, remove_absolute_paths |
| curobo.scene | SceneData | 1 | set_obstacle_layers |
| curobo.scene | Mesh | 2 | update_material, from_pointcloud |
| curobo.trajectory_optimizer | TrajectoryOptimizer | 11 | sample_configs, update_tool_relative_transform_criteria, update_tool_velocity_limit_criteria, debug_dump, enable_tool_pose_tracking, disable_tool_pose_tracking, enable_joint_position_tracking, disable_joint_position_tracking, reset_shape, reset_cuda_graph, destroy |
| curobo.types | ContentPath | 1 | get_robot_configuration_path |

Key triage findings:

- **MPCSolver 8 missing**: update_tool_relative_transform_target, update_seed_trajectory_from_goal_state, warmup_graph_seed, update_goal_tool_poses_with_graph_seed, prepare_safe_deceleration_trajectory, set_default_goal_from_current_state, reset_robot, reset_robot_id (T25 closes; MpcConfig has 10 fields vs 37 create params incl. **kwargs).
- **TrajOptSolver gaps**: sample_configs, update_tool_relative_transform_criteria, update_tool_velocity_limit_criteria, debug_dump, enable_tool_pose_tracking, disable_tool_pose_tracking, enable_joint_position_tracking, disable_joint_position_tracking, reset_shape, reset_cuda_graph, destroy (T17 closes; TrajOptConfig has 11 fields vs 31 create params).
- **Mapper ~12 missing (triage: 10 RUST_MISSING methods)**: clear_region, clear_blocks, clear_instance_slot, extract_textured_mesh, extract_occupied_points, get_matching_feature_voxels, save_blocks, load_blocks, import_blocks, update_static_obstacles (T28 adds or registers allowed probes; render/render_* wrappers over TsdfRenderer and extract_matching_feature_voxels are mapped separately).
- **RobotBuilder fit/refit/matrix/save gaps**: fit_collision_spheres, refit_link_spheres, compute_collision_matrix, add_collision_ignore, remove_collision_ignore, save, save_xrdf (T30 adds authoring methods/accessors; RobotDebugger gaps: from_xrdf, check_default_joint_configuration_collision, check_collision_at_config, sample_collision_checks, find_never_colliding_pairs, print_collision_matrix_stats).
- **Retargeter algorithm divergence**: curobo-retarget maps single-axis link rotations to joints (RetargetConfig.mappings); it is not Python global/local IK or MPC retargeting. `solve_frame`/`solve_sequence` are DIVERGENT, `MotionRetargeterCfg.use_mpc=True` is EXPLICITLY_UNSUPPORTED RUST_BLOCKED_ALGORITHM (probe.retarget.mpc_mode), and the axis-mapping path stays clearly labelled (T26).
- **Missing facades**: RobotCollisionChecker (T20 -> robot_checker.rs), TrajectoryTimeOpt (T18 -> timeopt_facade.rs), UrdfRobotParser (T31 -> robot_parser.rs); all three have existing primitives but no Rust facade type.
- **optim Rollout protocol mismatch**: Python optim classes consume a Rollout object with evaluate_action/compute_metrics_*; curobo-optim::Rollout is a step-cost trait. T33 bridges the numpy Rollout protocol/Rosenbrock templates and rejects custom Python Rollout objects via probe.optim.custom_rollout (IS-10).
- **UsdWriter surface**: Rust curobo-viewer::UsdWriter exposes new/to_usda/write_file (USDA text); Python UsdWriter is a usd-core stage/animation wrapper (surface listed in module notes). T32 maps USDA methods and registers usd-core-only methods EXPLICITLY_UNSUPPORTED OPTIONAL_DEP_BEHAVIOR (probe.viewer.usd_core_methods), never requiring usd-core; ViserVisualizer is an OPTIONAL_DEP lazy wrapper raising ImportError only when viser is missing.

## Blocked algorithm names

| Algorithm | Family | Status | Category | Owner | Reason | Rust evidence | Probe |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `TNC` | scipy.optimize.minimize | blocked | RUST_BLOCKED_ALGORITHM | T34 | TNC is listed in curobo-optim::BLOCKED_SCIPY_METHODS; T34 raises NotImplementedError naming the algorithm without importing scipy and never substitutes another method. | rust/crates/curobo-optim/src/scipy_opt.rs:BLOCKED_SCIPY_METHODS | probe.optim.scipy.TNC |
| `COBYQA` | scipy.optimize.minimize | blocked | RUST_BLOCKED_ALGORITHM | T34 | COBYQA is listed in curobo-optim::BLOCKED_SCIPY_METHODS; T34 raises NotImplementedError naming the algorithm without importing scipy and never substitutes another method. | rust/crates/curobo-optim/src/scipy_opt.rs:BLOCKED_SCIPY_METHODS | probe.optim.scipy.COBYQA |
| `trust-constr` | scipy.optimize.minimize | blocked | RUST_BLOCKED_ALGORITHM | T34 | trust-constr is listed in curobo-optim::BLOCKED_SCIPY_METHODS; T34 raises NotImplementedError naming the algorithm without importing scipy and never substitutes another method. | rust/crates/curobo-optim/src/scipy_opt.rs:BLOCKED_SCIPY_METHODS | probe.optim.scipy.trust_constr |
| `NAdam` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | NAdam is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.NAdam |
| `RAdam` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | RAdam is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.RAdam |
| `ASGD` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | ASGD is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.ASGD |
| `Adafactor` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | Adafactor is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.Adafactor |
| `SparseAdam` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | SparseAdam is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.SparseAdam |
| `Muon` | torch.optim | blocked | RUST_BLOCKED_ALGORITHM | T34 | Muon is listed in curobo-optim::BLOCKED_TORCH_OPTIMIZERS; T34 raises NotImplementedError naming the algorithm without importing torch and never substitutes another optimizer. | rust/crates/curobo-optim/src/torch_optim.rs:BLOCKED_TORCH_OPTIMIZERS | probe.optim.torch.Muon |
| `timeopt_interior_point` | cuRobo GPU kernel catalog: trajectory time-opt interior point | host_owned | CUDA_ONLY | host (T18) | Kernel catalog marks the family host-owned (not a GPU kernel); the host CPU TimeOptSolver::retime implements fixed-path interior-point timing in curobo-trajectory, so T18 binds CPU behavior and no CUDA kernel parity is claimed. | rust/crates/curobo-kernels/src/catalog.rs:444-449; rust/crates/curobo-kernels/ESCAPE_HATCH.md:130; rust/crates/curobo-kernels/tests/core_conformance.rs:609 | n/a |
| `dispatch_graph` | cuRobo GPU kernel catalog: CUDA graph dispatch | stage6_blocked | CUDA_ONLY | T46 (stage 6) | Kernel catalog assigns dispatch_graph to T46 (CUDA graph stage); phases 0-5 provide no CUDA graph capture/replay and claim no CUDA graph parity (reset_cuda_graph is a tested no-op on CPU/native). | rust/crates/curobo-kernels/src/catalog.rs:444-449; rust/crates/curobo-kernels/tests/core_conformance.rs:610 | n/a |

## Missing facades, divergence and surface mismatches

| Surface | Module | Status / todo | Host Rust path | Planned Rust path | Note |
| --- | --- | --- | --- | --- | --- |
| RobotCollisionChecker | curobo.collision_checking | missing facade / T20 | rust/crates/curobo-collision/src/collision.rs | rust/crates/curobo-collision/src/robot_checker.rs | No Rust RobotCollisionChecker facade; T20 adds robot_checker.rs + binding and tests sample/validate/trajectory validation. |
| TrajectoryTimeOpt | curobo.trajectory_timeopt | missing facade / T18 | rust/crates/curobo-trajectory/src/timeopt.rs | rust/crates/curobo-trajectory/src/timeopt_facade.rs | No Python-facing TrajectoryTimeOpt facade type; T18 adds timeopt_facade.rs exported from lib.rs and binds timeopt/sample/reset_cuda_graph. |
| UrdfRobotParser | curobo.robot_parser | missing facade / T31 | rust/crates/curobo-model/src/urdf.rs | rust/crates/curobo-py/src/robot_parser.rs | No Rust RobotParser facade type; T31 binds UrdfRobotParser over UrdfModel without yourdfpy/lxml. |
| motion_retargeter_cfg_create | curobo.motion_retargeter | partial / T10 | rust/crates/curobo-retarget/src/lib.rs | n/a | 24 MotionRetargeterCfg.create params vs 6 RetargetConfig fields; curobo-retarget implements single-axis mapping only, so IK/MPC-mode fields are RUST_MISSING (T10/T26) and use_mpc is a registered RUST_BLOCKED_ALGORITHM probe. |
| mapper_cfg_fields | curobo.perception | partial / T11 | rust/crates/curobo-perception/src/mapper.rs | n/a | MapperCfg 48 dataclass fields vs MapperConfig 7 top-level fields (nested StorageConfig 9, IntegratorConfig 5, EsdfConfig 6, MeshExtractionConfig 4). Feature/instance channels and per-kernel profiling are registered unsupported; only gather seeding + JFA EDTSolvers are ported (divergent defaults recorded). |
| custom_python_rollout | extension seam | unsupported seam / T33 | n/a | n/a | Rust optim uses a step-cost Rollout trait; numpy Rollout protocol + Rosenbrock templates are supported; custom Python Rollout objects raise NotImplementedError. |
| custom_torch_optim_class | extension seam | unsupported seam / T34 | n/a | n/a | torch_optim_class custom Python objects raise NotImplementedError; supported torch optimizer names map to native Rust optimizers. |
| usd_core_methods | extension seam | unsupported seam / T32 | n/a | n/a | UsdWriter binds Rust USDA new/to_usda/write_file; usd-core stage/animation methods raise NotImplementedError and usd-core is never required. Python UsdWriter surface: __init__/create_stage/add_subroot/load_stage_from_file/load_stage/get_pose/get_obstacles_from_stage/add_world_to_stage/get_prim_from_obstacle/add_cuboid_to_stage/add_cylinder_to_stage/add_sphere_to_stage/add_mesh_to_stage/get_obstacle_from_prim/write_stage_to_file/create_animation/create_obstacle_animation/create_linkpose_robot_animation/add_material/save/write_trajectory_animation/load_robot/write_trajectory_animation_with_robot_usd/create_grid_usd/load_robot_usd/get_robot_prims/update_robot_joint_state. |

## Core-CPU reference flows (must never be marked unsupported)

| Flow | Description | Required rows | Statuses | Closing todos |
| --- | --- | --- | --- | --- |
| fk | Kinematics.compute_kinematics + KinematicsCfg.from_robot_yaml_file | 3 | BOUND_TESTED | T9,T15 |
| ik | InverseKinematics.solve_pose + cfg factory | 3 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T9,T16 |
| trajopt | TrajectoryOptimizer.solve_cspace + cfg factory | 2 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T9,T17 |
| motion_planner | MotionPlanner warmup/plan_pose/plan_pose_waypoints/plan_cspace/update_world/reset_seed/destroy | 8 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T10,T23 |
| batch | BatchMotionPlanner warmup/plan_pose/plan_cspace/destroy | 4 | BOUND_TESTED, RUST_MISSING | T24 |
| mpc | ModelPredictiveControl setup/goal/state/optimize loop + cfg factory | 6 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T10,T25 |
| retargeter | MotionRetargeter solve_frame/solve_sequence + cfg factory (axis mapping labelled, no IK/MPC parity claim) | 3 | DIVERGENT, RUST_CAPABLE_UNBOUND | T10,T26 |
| servo | JointTargetServo reset/set_target/step/command_state | 4 | BOUND_TESTED | T21 |
| sphere_fit | fit_spheres_to_mesh/estimate_sphere_count + SphereFitResult | 3 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T22 |
| mapper | Mapper integrate/compute_esdf/extract_mesh/reset + MapperCfg | 5 | BOUND_TESTED | T11,T28 |
| robot_builder | RobotBuilder build/save/save_xrdf/fit_collision_spheres | 4 | BOUND_TESTED, RUST_MISSING | T30 |
| robot_parser | UrdfRobotParser link-name/URDF-string/actuated-joint queries | 3 | BOUND_TESTED, RUST_CAPABLE_UNBOUND | T31 |
| optim | MPPI/LBFGSOpt/ScipyOpt/TorchOpt optimize + adapter names | 6 | BOUND_TESTED | T33,T34 |
| rollout | RosenbrockRollout action/metrics + RosenbrockCfg.create | 3 | RUST_CAPABLE_UNBOUND | T35 |
| thin | config_io load/write + logging + CudaEventTimer + runtime flag | 5 | BOUND_TESTED | T36 |

## Explicitly unsupported registry (probes)

| Probe id | Category | Target | Expected exception | Todo | Referenced by |
| --- | --- | --- | --- | --- | --- |
| `probe.types.autograd_requires_grad` | OPTIONAL_DEP_BEHAVIOR | types.{Pose,ToolPose,GoalToolPose,ToolRelativeTransformTarget}.requires_grad_ | NotImplementedError | T7 | curobo.motion_retargeter.GoalToolPose.requires_grad_, curobo.types.Pose.requires_grad_, curobo.types.ToolPose.requires_grad_, curobo.types.GoalToolPose.requires_grad_ (+1 more) |
| `probe.configs.store_debug` | OUT_OF_SCOPE_INTERNALS | MotionPlannerCfg/IKSolverCfg/TrajOptSolverCfg/MPCSolverCfg store_debug=True | NotImplementedError | T10 | curobo.inverse_kinematics.InverseKinematicsCfg.store_debug, curobo.model_predictive_control.ModelPredictiveControlCfg.store_debug, curobo.trajectory_optimizer.TrajectoryOptimizerCfg.store_debug, config:motion_planner_cfg_create.store_debug (+3 more) |
| `probe.configs.custom_transition_model_class` | OUT_OF_SCOPE_INTERNALS | create(transition_model_config_instance_type=<custom class>) | NotImplementedError | T9 | config:motion_planner_cfg_create.transition_model_config_instance_type, config:ik_solver_cfg_create.transition_model_config_instance_type, config:trajopt_solver_cfg_create.transition_model_config_instance_type, config:mpc_solver_cfg_create.transition_model_config_instance_type |
| `probe.configs.custom_cost_manager_class` | OUT_OF_SCOPE_INTERNALS | create(cost_manager_config_instance_type=<custom class>) | NotImplementedError | T9 | config:motion_planner_cfg_create.cost_manager_config_instance_type, config:ik_solver_cfg_create.cost_manager_config_instance_type, config:trajopt_solver_cfg_create.cost_manager_config_instance_type, config:mpc_solver_cfg_create.cost_manager_config_instance_type |
| `probe.retarget.mpc_mode` | RUST_BLOCKED_ALGORITHM | MotionRetargeterCfg.use_mpc=True | NotImplementedError | T10 | curobo.motion_retargeter.MotionRetargeterCfg.use_mpc, config:motion_retargeter_cfg_create.use_mpc |
| `probe.perception.sdf_pose_detector` | RUST_BLOCKED_ALGORITHM | SDFPoseDetector | NotImplementedError | T29 | curobo.perception.SDFPoseDetector.<symbol>, curobo.perception.SDFPoseDetector.detect, curobo.perception.SDFPoseDetector.detect_from_points, curobo.perception.SDFPoseDetector.robot_mesh (+2 more) |
| `probe.perception.sdf_detector_cfg` | RUST_BLOCKED_ALGORITHM | SDFDetectorCfg | NotImplementedError | T29 | curobo.perception.SDFDetectorCfg.<symbol>, curobo.perception.SDFDetectorCfg.max_iterations, curobo.perception.SDFDetectorCfg.inner_iterations, curobo.perception.SDFDetectorCfg.convergence_threshold (+14 more) |
| `probe.perception.mapper_features` | RUST_BLOCKED_ALGORITHM | MapperCfg feature/instance fields and Mapper.render_features | NotImplementedError | T28 | curobo.perception.Mapper.render_features, curobo.perception.MapperCfg.lidar_feature_grid_height, curobo.perception.MapperCfg.lidar_feature_grid_width, curobo.perception.MapperCfg.feature_dim (+17 more) |
| `probe.perception.mapper_kernel_profiling` | CUDA_ONLY | MapperCfg.profile_integration_kernel_timings=True | NotImplementedError | T11 | curobo.perception.MapperCfg.profile_integration_kernel_timings, config:mapper_cfg_fields.profile_integration_kernel_timings |
| `probe.scene.mesh_to_gpu` | CUDA_ONLY | scene.Mesh.to_gpu | RuntimeError | T19 | curobo.scene.Mesh.to_gpu |
| `probe.scene.scenedata_to_warp` | OUT_OF_SCOPE_INTERNALS | scene.SceneData.to_warp | NotImplementedError | T19 | curobo.scene.SceneData.to_warp |
| `probe.optim.torch_optim_class_custom` | OUT_OF_SCOPE_INTERNALS | optim.TorchOptCfg.torch_optim_class=<custom object> | NotImplementedError | T34 | curobo.optim.TorchOptCfg.torch_optim_class, seam:custom_torch_optim_class |
| `probe.optim.scipy.TNC` | RUST_BLOCKED_ALGORITHM | optim.ScipyOptCfg.scipy_minimize_method=TNC | NotImplementedError | T34 | blocked:TNC |
| `probe.optim.scipy.COBYQA` | RUST_BLOCKED_ALGORITHM | optim.ScipyOptCfg.scipy_minimize_method=COBYQA | NotImplementedError | T34 | blocked:COBYQA |
| `probe.optim.scipy.trust_constr` | RUST_BLOCKED_ALGORITHM | optim.ScipyOptCfg.scipy_minimize_method=trust-constr | NotImplementedError | T34 | blocked:trust-constr |
| `probe.optim.torch.NAdam` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=NAdam | NotImplementedError | T34 | blocked:NAdam |
| `probe.optim.torch.RAdam` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=RAdam | NotImplementedError | T34 | blocked:RAdam |
| `probe.optim.torch.ASGD` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=ASGD | NotImplementedError | T34 | blocked:ASGD |
| `probe.optim.torch.Adafactor` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=Adafactor | NotImplementedError | T34 | blocked:Adafactor |
| `probe.optim.torch.SparseAdam` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=SparseAdam | NotImplementedError | T34 | blocked:SparseAdam |
| `probe.optim.torch.Muon` | RUST_BLOCKED_ALGORITHM | optim.TorchOptCfg.torch_optim_name=Muon | NotImplementedError | T34 | blocked:Muon |
| `probe.optim.custom_rollout` | OUT_OF_SCOPE_INTERNALS | optim solver rollout_fn=<custom Python Rollout object> | NotImplementedError | T33 | seam:custom_python_rollout |
| `probe.viewer.usd_core_methods` | OPTIONAL_DEP_BEHAVIOR | viewer.UsdWriter usd-core stage/animation methods | NotImplementedError | T32 | seam:usd_core_methods |

## Module notes

- **curobo.batch_motion_planner** (PARTIAL): BatchMotionPlanner is backed by curobo-motion::BatchMotionPlanner per-slot planners + BatchProblem::plan; warmup/waypoints/grasp/per-env criteria gaps are T24.
- **curobo.collision_checking** (PARTIAL): No RobotCollisionChecker facade type exists in Rust; SceneCollision/SelfCollision/Kinematics primitives exist; T20 adds robot_checker.rs and binds sampling/validation/pose/point-distance methods.
- **curobo.config_io** (PRESENT): YAML load/merge/write are backed by curobo-core::config_io; path helpers are facade utilities tested in T36.
- **curobo.inverse_kinematics** (PARTIAL): solve_pose/solve_goalset/get_unique_solution/update_world are backed by curobo-solver::IkSolver; tracking toggles, sampling, inertial updates, reset/destroy wrapper state and debug_dump are T16 gaps.
- **curobo.kinematics** (PARTIAL): FK/Jacobian/spheres/link poses are backed by curobo-kinematics::Kinematics; update_kinematics_config copy semantics and mesh-returning getters are T15 gaps.
- **curobo.logging** (PRESENT): Logging helpers are backed by curobo-core::logging::Logger; T36 binds and tests emission/exception behavior without torch.
- **curobo.model_predictive_control** (PARTIAL): ModelPredictiveControl / ModelPredictiveControlCfg / ModelPredictiveControlResult are partially supported by curobo-solver::MpcController + MpcConfig.
- **curobo.motion_planner** (PARTIAL): MotionPlanner is backed by curobo-motion::MotionPlanner (plan_pose/waypoints/cspace/grasp/warmup/update_world/destroy) + AttachmentManager; MotionPlannerCfg.create 43 params map per T5 config_mappings.
- **curobo.motion_retargeter** (DIVERGENT): curobo-retarget implements single-axis link rotation mapping (RetargetConfig.mappings), not Python global/local IK or MPC retargeting; T26 labels the axis-mapping path and registers other modes unsupported (use_mpc probe).
- **curobo.optim** (PARTIAL): MPPI/EvolutionStrategies/LBFGSOpt/MultiStageOptimizer and ScipyOpt/TorchOpt adapters are backed by curobo-optim; T33/T34 bind the Python interface and blocked algorithm registry.
- **curobo.perception** (PARTIAL): Perception covers depth filtering, segmentation, semantic filtering, pose refinement and TSDF/ESDF mapping; SDF pose detection is absent and mapper feature/instance channels are disabled in Rust.
- **curobo.profiling** (PRESENT): CudaEventTimer uses the Rust host EventClock; T36 binds start/checkpoint/stop/intervals without torch/CUDA claims.
- **curobo.robot_builder** (PARTIAL): RobotBuilder/RobotDebugger are partial over curobo-model::RobotBuilder/RobotDebugger; T30 adds fit/refit, collision matrix, ignore-pair editing, save (YAML), save_xrdf, accessors and debugger checks.
- **curobo.robot_parser** (PARTIAL): No Rust RobotParser facade type exists; curobo-model::UrdfModel parses URDF/joints/links; T31 adds robot_parser.rs and binds UrdfRobotParser without yourdfpy/lxml.
- **curobo.rollout** (PARTIAL): RosenbrockCfg/RosenbrockRollout are backed by curobo-optim::RosenbrockConfig/RosenbrockRollout; T35 bridges the numpy Rollout protocol; rust/crates/curobo-rollout remains an unused empty scaffold.
- **curobo.runtime** (PRESENT): The 16 public runtime flags map to RuntimeFlags defaults; T36 binds the module-global snapshot + assignment test; CUDA/torch flags are no-effect in stage 1 (no graph/compile claims).
- **curobo.scene** (PARTIAL): Scene/obstacle primitives are backed by curobo-collision::Scene + primitives + MultiEnvScene; trimesh mesh conversion helpers are optional-dep; SceneData.to_warp is an out-of-scope internal probe; mesh/support world converters are gaps.
- **curobo.servo** (PRESENT): JointTargetServo is backed by curobo-core::JointTargetServo/ServoLimits/ServoCommand/ServoState; T21 binds numpy states/events and tests limits.
- **curobo.sphere_fit** (PARTIAL): Sphere fit functions/metrics are backed by curobo-collision::sphere_fit + sphere_fit_morphit; SphereFitType.SURFACE has no Rust fitter (T22 maps or records the gap).
- **curobo.trajectory_optimizer** (PARTIAL): TrajectoryOptimizer is backed by curobo-solver::TrajOptSolver + TrajOptConfig, with method gaps closed by T17.
- **curobo.trajectory_timeopt** (PARTIAL): No TrajectoryTimeOpt facade type exists in Rust; TimeOptSolver::retime + TimeOptConfig/TimeOptOutput exist; T18 adds timeopt_facade.rs and binds timeopt/sample/reset_cuda_graph + 16 cfg fields (T11).
- **curobo.types** (PARTIAL): Rust curobo-types/curobo-cost/curobo-perception/curobo-trajectory types back the geometry, state, criteria, observation, spline and timing dataclasses; autograd requires_grad_ rows are registered OPTIONAL_DEP_BEHAVIOR probes; ContentPath has no Rust type (T8/T12).
- **curobo.viewer** (PARTIAL): UsdWriter is bound to Rust curobo-viewer USDA text (new/to_usda/write_file); Python's usd-core stage/animation method surface differs and usd-core-only methods are registered EXPLICITLY_UNSUPPORTED OPTIONAL_DEP_BEHAVIOR (T32). ViserVisualizer is a lazy Python wrapper that raises ImportError only when viser is missing.
- **curobo.content** (ABSENT_IN_RUST): No Rust content-path helper exists; T12 implements the 8 curobo_py.content helpers in Python with bundled configs + external asset resolution order; assets are never bundled.
- **curobo** (PRESENT): curobo_py.__version__ = wheel version 0.1.0 (T13 approved override vs cuRobo dynamic version); legacy version() stays bound to _native::version.

## Verification

Run from the repository root with the T4 `.venv-py` environment:

```bash
.venv-py/bin/python rust/crates/curobo-py/tests/check_gap_matrix.py
```

The checker exits non-zero on: T1 symbol/member drift or duplicate/missing rows; unknown todo ids; missing module rows or wrong Markdown module counts; unsupported rows missing an allowed category/probe or mismatching probe category; BOUND/RUST_CAPABLE/DIVERGENT/OPTIONAL_DEP rows whose Rust path/symbol is missing; or a core-CPU reference flow row marked EXPLICITLY_UNSUPPORTED. It also recomputes config field/param counts against live `api_surface.json` and Rust struct definitions.
