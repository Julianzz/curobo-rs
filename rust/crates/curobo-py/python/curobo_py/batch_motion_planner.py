# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch motion planner configuration and facade for curobo_py.

The module re-exports ``MotionPlannerCfg`` and provides
``BatchMotionPlanner``: a fixed-capacity facade over the Rust
``curobo_motion::BatchMotionPlanner``. Each configured slot owns one isolated
``MotionPlanner`` (and its single IK solver) constructed once at
initialization, so a failed or mutated problem can never pollute another
problem's state. No solver or planner is constructed per request, and no CUDA
graph behavior is claimed on the stage-1 CPU backend.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import not_implemented_error, runtime_error, value_error
from .inverse_kinematics import (
    _relative_criteria_payload,
    _tool_pose_criteria_payload,
    _vector_payload,
    _velocity_limit_payload,
)
from .kinematics import Kinematics, _bool, _finite_float, _integer
from .motion_planner import (
    GraspPlanResult,
    MotionPlannerCfg,
    _grasp_axis_vector,
    _link_name_list,
    _planner_graph_parameters,
    _resolve_graph_planner_algorithm,
    _validate_planning_tuning,
    _validate_pose_tolerance_value,
)
from .trajectory_optimizer import (
    TrajOptSolverResult,
    _goal_arrays,
    _state_position_and_names,
    _trajopt_native_parameters,
    _trajopt_robot_config_json,
    scene_capacity_counts,
)
from .types import (
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
)

__all__ = ["BatchMotionPlanner", "MotionPlannerCfg"]


def _scene_object(scene_model: Any) -> Any:
    if isinstance(scene_model, dict):
        from .scene import Scene

        return Scene.create(copy.deepcopy(scene_model))
    return scene_model


def _initial_batch_scene_model(config: MotionPlannerCfg, capacity: int) -> Any:
    scene_cfg = config.scene_collision_cfg
    if scene_cfg is None:
        return None
    scene_model = scene_cfg.scene_model
    if scene_model is None:
        return None
    if isinstance(scene_model, list):
        if len(scene_model) != capacity:
            raise value_error(
                "BatchMotionPlanner.scene_model",
                f"scene list length {len(scene_model)} must equal batch size {capacity}",
            )
        return scene_model
    return scene_model


def _validate_success_ratio(value: Any, context: str) -> float:
    ratio = _finite_float(value, context)
    if ratio < 0.0 or ratio > 1.0:
        raise value_error(context, f"success_ratio must be in [0, 1], got {ratio}")
    return ratio


def _native_rows(raw: Dict[str, Any], context: str) -> List[Dict[str, Any]]:
    rows = raw.get("rows")
    if not isinstance(rows, list):
        raise value_error(context, "native batch result is missing rows")
    normalized: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        shape = tuple(int(value) for value in row["positions_shape"])
        positions = np.ascontiguousarray(row["positions"], dtype=np.float32).reshape(shape)
        success = bool(row["success"])
        steps = int(shape[1]) if len(shape) == 3 else 0
        error = row.get("error")
        if success and not bool(np.isfinite(positions).all()):
            success = False
            error = "non-finite trajectory"
        if success and steps <= 0:
            success = False
            error = "empty trajectory"
        normalized.append(
            {
                "success": success,
                "status": str(row["status"]),
                "positions": positions,
                "steps": steps if success else 0,
                "joint_names": list(row["joint_names"]),
                "cost": float(row["cost"]),
                "duration": float(row["duration"]),
                "dt": float(row["dt"]),
                "attempts": list(row["attempts"]),
                "error": error,
                "index": index,
            }
        )
    return normalized


class _BatchSceneCollisionView:
    """Read-only view of the batch planner's per-environment collision scenes."""

    def __init__(self, planner: "BatchMotionPlanner", scene_model: Any = None) -> None:
        self._planner = planner
        self._scene_model = scene_model
        self._env_models: Dict[int, Any] = {}

    @property
    def scene_model(self) -> Any:
        return self._scene_model

    def clear_cache(self) -> None:
        self._planner.clear_scene_cache()
        self._scene_model = None
        self._env_models.clear()

    def load_collision_model(self, scene_cfg: Any, env_idx: int = 0) -> None:
        self._planner.update_world(scene_cfg, env_idx)
        self._env_models[int(env_idx)] = scene_cfg
        self._scene_model = scene_cfg

    def update_obstacle_pose(self, name: str, pose: Any) -> None:
        raise not_implemented_error(
            "BatchMotionPlanner.scene_collision_checker.update_obstacle_pose",
            "[RUST_BLOCKED_ALGORITHM] per-obstacle pose updates are not supported in "
            "stage 1; call update_world with an updated SceneCfg",
        )


class _BatchSolverView:
    """Read-only view of the single solver family owned by the batch planner."""

    def __init__(self, planner: "BatchMotionPlanner") -> None:
        self._planner = planner

    @property
    def joint_names(self) -> List[str]:
        return self._planner.joint_names

    @property
    def tool_frames(self) -> List[str]:
        return self._planner.tool_frames

    @property
    def action_dim(self) -> int:
        return self._planner.action_dim

    @property
    def kinematics(self) -> Kinematics:
        return self._planner.kinematics

    @property
    def default_joint_state(self) -> JointState:
        return self._planner.default_joint_state

    def reset_seed(self) -> None:
        self._planner.reset_seed()

    def reset_shape(self) -> None:
        return None

    def reset_cuda_graph(self) -> None:
        return None

    def destroy(self) -> None:
        self._planner.destroy()


class _BatchGraphView:
    """View of the bounded graph planner configuration used by each slot."""

    def __init__(self, planner: "BatchMotionPlanner") -> None:
        self._planner = planner

    @property
    def algorithm(self) -> str:
        return self._planner.config.graph_planner_algorithm

    def reset_buffer(self) -> None:
        self._planner.reset_seed()

    def reset_seed(self) -> None:
        self._planner.reset_seed()


class _BatchAttachmentManagerView:
    """Accessor over each slot's model ``AttachmentManager``.

    Mutating calls apply to every slot so the batch keeps one shared payload
    model; read calls report the first slot, which all slots update in lockstep.
    """

    def __init__(self, planner: "BatchMotionPlanner") -> None:
        self._planner = planner

    def _native_call(self, name: str, *args: Any) -> Any:
        self._planner._ensure_alive()
        return getattr(self._planner._native, name)(*args)

    def link_capacity(self, link: str) -> int:
        return int(self._native_call("attachment_link_capacity", link))

    def link_spheres(self, link: str) -> np.ndarray:
        return np.ascontiguousarray(
            self._native_call("attachment_link_spheres", link), dtype=np.float32
        )

    def nominal_spheres(self, link: str) -> np.ndarray:
        return np.ascontiguousarray(
            self._native_call("attachment_nominal_spheres", link), dtype=np.float32
        )

    def is_attached(self, link: str) -> bool:
        return bool(self._native_call("attachment_is_attached", link))

    @property
    def attached_link(self) -> Optional[str]:
        return self._native_call("attachment_attached_link")

    def link_inertial(self, link: str) -> Tuple[float, np.ndarray, np.ndarray]:
        mass, com, inertia = self._native_call("attachment_link_inertial", link)
        return (
            float(mass),
            np.ascontiguousarray(com, dtype=np.float32),
            np.ascontiguousarray(inertia, dtype=np.float32),
        )

    def attach(
        self,
        link_name: str,
        spheres: Any,
        object_in_link: Optional[Any] = None,
    ) -> int:
        array = np.ascontiguousarray(as_numpy(spheres, name="spheres"), dtype=np.float32)
        transform = None if object_in_link is None else list(object_in_link)
        return int(self._native_call("attachment_attach", link_name, array, transform))

    def detach(self, link_name: Optional[str] = None) -> Optional[str]:
        return self._native_call("attachment_detach", link_name)

    def attach_payload_inertial(
        self,
        link_name: str,
        mass: float,
        com: Any,
        inertia: Any,
        object_in_link: Optional[Any] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        com_values = _vector_payload(
            com, "AttachmentManager.attach_payload_inertial.com", 3
        )
        inertia_values = _vector_payload(
            inertia, "AttachmentManager.attach_payload_inertial.inertia", 6
        )
        transform = None if object_in_link is None else list(object_in_link)
        result_mass, result_com, result_inertia = self._native_call(
            "attachment_attach_payload_inertial",
            link_name,
            _finite_float(
                mass, "AttachmentManager.attach_payload_inertial.mass", nonnegative=True
            ),
            com_values,
            inertia_values,
            transform,
        )
        return (
            float(result_mass),
            np.ascontiguousarray(result_com, dtype=np.float32),
            np.ascontiguousarray(result_inertia, dtype=np.float32),
        )

    def attach_from_scene(self, *args: Any, **kwargs: Any) -> None:
        raise not_implemented_error(
            "AttachmentManager.attach_from_scene",
            "[RUST_BLOCKED_ALGORITHM] scene-backed sphere fitting is not wired to the "
            "single native scene in stage 1; fit spheres and call attach(...) instead",
        )


class BatchMotionPlanner:
    """Fixed-capacity batch motion planner with one isolated slot per problem."""

    def __init__(self, config: MotionPlannerCfg) -> None:
        if not isinstance(config, MotionPlannerCfg):
            raise value_error(
                "BatchMotionPlanner.config",
                f"expected a MotionPlannerCfg, got {type(config).__name__}",
            )
        _resolve_graph_planner_algorithm(config.graph_planner_algorithm)
        capacity = _integer(
            config.ik_solver_config.max_batch_size,
            "BatchMotionPlanner.batch_size",
            minimum=1,
        )
        initial_scene = _initial_batch_scene_model(config, capacity)
        self._destroyed = True
        self._capacity = capacity
        self.config = config
        self.device_cfg = config.device_cfg
        self._kinematics: Optional[Kinematics] = None
        self.scene_collision_checker = _BatchSceneCollisionView(self, initial_scene)
        self.ik_solver = _BatchSolverView(self)
        self.trajopt_solver = _BatchSolverView(self)
        self.graph_planner = _BatchGraphView(self)
        self.graph_seed_fitter = None
        robot_json = _trajopt_robot_config_json(config.trajopt_solver_config)
        (
            trajectory_steps,
            knot_dt,
            max_dt,
            initial_max_iters,
            finetune_max_iters,
            outer_iterations,
            collision_margin,
        ) = _trajopt_native_parameters(config.trajopt_solver_config)
        graph = _planner_graph_parameters(config)
        layout = config.trajopt_solver_config.spline_layout
        self._native = _native.NativeBatchMotionPlanner(
            robot_json,
            int(trajectory_steps),
            float(knot_dt),
            float(max_dt),
            int(initial_max_iters),
            int(finetune_max_iters),
            int(outer_iterations),
            float(collision_margin),
            2,
            1,
            int(graph["samples_per_iteration"]),
            int(graph["max_iterations"]),
            int(graph["max_nodes_per_tree"]),
            float(graph["cspace_resolution"]),
            int(graph["fixed_steer_steps"]),
            int(graph["sampler_seed"]),
            8,
            int(config.trajopt_solver_config.num_seeds),
            int(layout.native_horizon),
            int(layout.padding),
            int(capacity),
            *scene_capacity_counts(config.trajopt_solver_config),
        )
        self._destroyed = False
        self._attachment_manager = _BatchAttachmentManagerView(self)
        if initial_scene is not None:
            if isinstance(initial_scene, list):
                for env_idx, scene_model in enumerate(initial_scene):
                    self.update_world(_scene_object(scene_model), env_idx)
            else:
                scene = _scene_object(initial_scene)
                for env_idx in range(self._capacity):
                    self.update_world(scene, env_idx)
            self.scene_collision_checker._scene_model = initial_scene

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise runtime_error("BatchMotionPlanner", "native handle has been destroyed")

    def _get_kinematics(self) -> Kinematics:
        if self._kinematics is None:
            self._kinematics = Kinematics(
                self.config.trajopt_solver_config.robot_config.kinematics
            )
        return self._kinematics

    def _telemetry_snapshot(self, env_idx: int = 0) -> Dict[str, Any]:
        self._ensure_alive()
        return dict(self._native.telemetry(int(env_idx)))

    @property
    def native_horizon(self) -> int:
        """Number of native trajectory states for this planner's fixed spline."""
        self._ensure_alive()
        return int(self.config.native_horizon)

    @property
    def batch_size(self) -> int:
        """Fixed configured batch capacity (maximum problems per request)."""
        self._ensure_alive()
        return int(self._capacity)

    @property
    def attachment_manager(self) -> _BatchAttachmentManagerView:
        """Attachment manager applied across the batch model."""
        self._ensure_alive()
        return self._attachment_manager

    @property
    def joint_names(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.joint_names)

    @property
    def action_dim(self) -> int:
        self._ensure_alive()
        return int(self._native.dof)

    @property
    def tool_frames(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.tool_frames)

    @property
    def default_joint_state(self) -> JointState:
        self._ensure_alive()
        return JointState.from_position(
            np.ascontiguousarray(
                self._get_kinematics().default_joint_position, dtype=np.float32
            ),
            joint_names=self.joint_names,
        )

    @property
    def kinematics(self) -> Kinematics:
        self._ensure_alive()
        return self._get_kinematics()

    def compute_kinematics(self, state: JointState) -> Any:
        self._ensure_alive()
        return self._get_kinematics().compute_kinematics(state)

    def warmup(
        self,
        enable_graph: bool = True,
        num_warmup_iterations: int = 5,
    ) -> bool:
        """Warm every slot with a representative pose request."""
        self._ensure_alive()
        enable_graph = _bool(enable_graph, "BatchMotionPlanner.warmup.enable_graph")
        iterations = _integer(
            num_warmup_iterations,
            "BatchMotionPlanner.warmup.num_warmup_iterations",
            minimum=1,
        )
        current_state = self.default_joint_state.clone().unsqueeze(0)
        start_positions, names = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.warmup.current_state",
        )
        goal_positions = start_positions.copy()
        goal_positions[0, 0] += 0.2
        goal_state = JointState.from_position(goal_positions, joint_names=names)
        tool_poses = self.compute_kinematics(goal_state).tool_poses
        if tool_poses is None:
            raise value_error(
                "BatchMotionPlanner.warmup", "kinematics returned no tool poses"
            )
        goal = tool_poses.as_goal()
        frames, position, quaternion = _goal_arrays(
            goal, self.tool_frames, "BatchMotionPlanner.warmup.goal"
        )
        self._native.warmup(
            np.ascontiguousarray(start_positions, dtype=np.float32),
            names,
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            iterations,
            enable_graph,
        )
        return True

    def prepare_pose_waypoints(
        self, waypoints: GoalToolPose, current_state: JointState
    ) -> GoalToolPose:
        """Resample each batch row's ordered waypoints onto the native grid."""
        self._ensure_alive()
        frames, position, quaternion = _goal_arrays(
            waypoints, self.tool_frames, "BatchMotionPlanner.prepare_pose_waypoints.waypoints"
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.prepare_pose_waypoints.current_state",
        )
        batch = int(position.shape[0])
        if current_positions.shape[0] != batch:
            raise value_error(
                "BatchMotionPlanner.prepare_pose_waypoints",
                f"waypoint batch size {batch} does not match current_state batch size "
                f"{current_positions.shape[0]}",
            )
        if batch < 1 or batch > self._capacity:
            raise value_error(
                "BatchMotionPlanner.prepare_pose_waypoints",
                f"batch size {batch} is outside [1, {self._capacity}]",
            )
        if int(position.shape[3]) != 1:
            raise value_error(
                "BatchMotionPlanner.prepare_pose_waypoints",
                "waypoints require goalset size one",
            )
        horizon = int(position.shape[1])
        if not 1 <= horizon <= 256:
            raise value_error(
                "BatchMotionPlanner.prepare_pose_waypoints",
                "waypoints require 1 to 256 ordered targets",
            )
        intervals = int(self.native_horizon) - 2 * int(
            self.config.trajopt_solver_config.spline_layout.padding
        ) - 1
        if horizon > intervals:
            raise value_error(
                "BatchMotionPlanner.prepare_pose_waypoints",
                f"{horizon} waypoints exceed the {intervals} reference intervals of "
                "this spline; increase num_knots",
            )
        raw = self._native.prepare_pose_waypoints(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
        )
        return GoalToolPose(
            tool_frames=list(raw["tool_frames"]),
            position=np.ascontiguousarray(raw["position"], dtype=np.float32).reshape(
                tuple(raw["position_shape"])
            ),
            quaternion=np.ascontiguousarray(
                raw["quaternion"], dtype=np.float32
            ).reshape(tuple(raw["quaternion_shape"])),
        )

    def plan_pose_waypoints(
        self,
        waypoints: GoalToolPose,
        current_state: JointState,
        *,
        path_tolerance: Tuple[float, float],
        final_tolerance: Tuple[float, float],
        max_attempts: int = 1,
        finetune_attempts: int = 1,
        track_orientation: bool = True,
        outer_iterations: int = 4,
    ) -> Optional[TrajOptSolverResult]:
        """Plan rest-to-rest Cartesian paths per batch row."""
        self._ensure_alive()
        path = _validate_pose_tolerance_value(
            path_tolerance, "BatchMotionPlanner.plan_pose_waypoints.path_tolerance"
        )
        final = _validate_pose_tolerance_value(
            final_tolerance, "BatchMotionPlanner.plan_pose_waypoints.final_tolerance"
        )
        max_attempts = _integer(
            max_attempts,
            "BatchMotionPlanner.plan_pose_waypoints.max_attempts",
            minimum=1,
        )
        _validate_planning_tuning(
            finetune_attempts,
            outer_iterations,
            "BatchMotionPlanner.plan_pose_waypoints",
        )
        track_orientation = _bool(
            track_orientation,
            "BatchMotionPlanner.plan_pose_waypoints.track_orientation",
        )
        frames, position, quaternion = _goal_arrays(
            waypoints, self.tool_frames, "BatchMotionPlanner.plan_pose_waypoints.waypoints"
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.plan_pose_waypoints.current_state",
        )
        batch = int(position.shape[0])
        if current_positions.shape[0] != batch:
            raise value_error(
                "BatchMotionPlanner.plan_pose_waypoints",
                f"waypoint batch size {batch} does not match current_state batch size "
                f"{current_positions.shape[0]}",
            )
        if batch < 1 or batch > self._capacity:
            raise value_error(
                "BatchMotionPlanner.plan_pose_waypoints",
                f"batch size {batch} is outside [1, {self._capacity}]",
            )
        if int(position.shape[3]) != 1:
            raise value_error(
                "BatchMotionPlanner.plan_pose_waypoints",
                "waypoints require goalset size one",
            )
        horizon = int(position.shape[1])
        if not 1 <= horizon <= 256:
            raise value_error(
                "BatchMotionPlanner.plan_pose_waypoints",
                "waypoints require 1 to 256 ordered targets",
            )
        intervals = int(self.native_horizon) - 2 * int(
            self.config.trajopt_solver_config.spline_layout.padding
        ) - 1
        if horizon > intervals:
            raise value_error(
                "BatchMotionPlanner.plan_pose_waypoints",
                f"{horizon} waypoints exceed the {intervals} reference intervals of "
                "this spline; increase num_knots",
            )
        raw = self._native.plan_pose_waypoints(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            max_attempts,
            path,
            final,
            track_orientation,
        )
        rows = _native_rows(raw, "BatchMotionPlanner.plan_pose_waypoints")
        if not any(row["success"] for row in rows) and all(
            row["status"] in ("Unreachable", "Failed") for row in rows
        ):
            return None
        indices = np.asarray(
            self.config.trajopt_solver_config.spline_layout.waypoint_indices(horizon),
            dtype=np.int64,
        )
        waypoint_indices = np.ascontiguousarray(
            np.broadcast_to(indices[None, :], (batch, indices.size)), dtype=np.int64
        )
        goal_position = np.ascontiguousarray(
            position[:, -1:, :, :, :], dtype=np.float32
        )
        goal_quaternion = np.ascontiguousarray(
            quaternion[:, -1:, :, :, :], dtype=np.float32
        )
        return self._build_batch_result(
            rows,
            method="pose",
            trajectory_source="waypoints",
            goal_pose=(goal_position, goal_quaternion),
            waypoint_indices=waypoint_indices,
        )

    def plan_pose(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: JointState,
        use_implicit_goal: bool = True,
        max_attempts: int = 1,
        success_ratio: float = 1.0,
        enable_graph_attempt: int = 0,
        finetune_attempts: int = 1,
        outer_iterations: int = 2,
        time_optimal_iters: Optional[int] = 25,
        finetune_iters: Optional[int] = 25,
        finetune_dt_scale: float = 0.6,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> Optional[TrajOptSolverResult]:
        """Plan one pose problem per submitted batch row."""
        self._ensure_alive()
        _bool(use_implicit_goal, "BatchMotionPlanner.plan_pose.use_implicit_goal")
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "BatchMotionPlanner.plan_pose.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust motion planner",
            )
        max_attempts = _integer(
            max_attempts, "BatchMotionPlanner.plan_pose.max_attempts", minimum=1
        )
        _validate_success_ratio(
            success_ratio, "BatchMotionPlanner.plan_pose.success_ratio"
        )
        enable_graph_attempt = _integer(
            enable_graph_attempt,
            "BatchMotionPlanner.plan_pose.enable_graph_attempt",
            minimum=0,
        )
        _validate_planning_tuning(
            finetune_attempts, outer_iterations, "BatchMotionPlanner.plan_pose"
        )
        if time_optimal_iters is not None:
            _integer(
                time_optimal_iters,
                "BatchMotionPlanner.plan_pose.time_optimal_iters",
                minimum=1,
            )
        if finetune_iters is not None:
            _integer(
                finetune_iters,
                "BatchMotionPlanner.plan_pose.finetune_iters",
                minimum=1,
            )
        _finite_float(
            finetune_dt_scale,
            "BatchMotionPlanner.plan_pose.finetune_dt_scale",
            positive=True,
        )
        frames, position, quaternion = _goal_arrays(
            goal_tool_poses,
            self.tool_frames,
            "BatchMotionPlanner.plan_pose.goal_tool_poses",
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.plan_pose.current_state",
        )
        batch = int(position.shape[0])
        if current_positions.shape[0] != batch:
            raise value_error(
                "BatchMotionPlanner.plan_pose",
                f"goal batch size {batch} does not match current_state batch size "
                f"{current_positions.shape[0]}",
            )
        if batch < 1 or batch > self._capacity:
            raise value_error(
                "BatchMotionPlanner.plan_pose",
                f"batch size {batch} is outside [1, {self._capacity}]",
            )
        if position.shape[1] != 1:
            position = np.ascontiguousarray(
                position[:, -1:, :, :, :], dtype=np.float32
            )
            quaternion = np.ascontiguousarray(
                quaternion[:, -1:, :, :, :], dtype=np.float32
            )
        raw = self._native.plan_pose(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            max_attempts,
            enable_graph_attempt,
        )
        rows = _native_rows(raw, "BatchMotionPlanner.plan_pose")
        if not any(row["success"] for row in rows) and all(
            row["status"] in ("Unreachable", "Failed") for row in rows
        ):
            return None
        return self._build_batch_result(
            rows,
            method="pose",
            trajectory_source="trajopt",
            goal_pose=(position, quaternion),
        )

    def plan_cspace(
        self,
        goal_states: JointState,
        current_state: JointState,
        max_attempts: int = 1,
        success_ratio: float = 1.0,
        enable_graph_attempt: int = 0,
        finetune_attempts: int = 1,
    ) -> Optional[TrajOptSolverResult]:
        """Plan one joint-space problem per submitted batch row."""
        self._ensure_alive()
        max_attempts = _integer(
            max_attempts, "BatchMotionPlanner.plan_cspace.max_attempts", minimum=1
        )
        _validate_success_ratio(
            success_ratio, "BatchMotionPlanner.plan_cspace.success_ratio"
        )
        enable_graph_attempt = _integer(
            enable_graph_attempt,
            "BatchMotionPlanner.plan_cspace.enable_graph_attempt",
            minimum=0,
        )
        if isinstance(finetune_attempts, bool) or not isinstance(
            finetune_attempts, (int, np.integer)
        ):
            raise value_error(
                "BatchMotionPlanner.plan_cspace.finetune_attempts",
                f"expected an integer, got {finetune_attempts!r}",
            )
        if int(finetune_attempts) < 0:
            raise value_error(
                "BatchMotionPlanner.plan_cspace.finetune_attempts",
                "finetune_attempts must be nonnegative",
            )
        goal_positions, _ = _state_position_and_names(
            goal_states,
            self.joint_names,
            "BatchMotionPlanner.plan_cspace.goal_states",
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.plan_cspace.current_state",
        )
        batch = int(goal_positions.shape[0])
        if current_positions.shape[0] != batch:
            raise value_error(
                "BatchMotionPlanner.plan_cspace",
                f"goal batch size {batch} does not match current_state batch size "
                f"{current_positions.shape[0]}",
            )
        if batch < 1 or batch > self._capacity:
            raise value_error(
                "BatchMotionPlanner.plan_cspace",
                f"batch size {batch} is outside [1, {self._capacity}]",
            )
        raw = self._native.plan_cspace(
            np.ascontiguousarray(goal_positions, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            self.joint_names,
            max_attempts,
            enable_graph_attempt,
        )
        rows = _native_rows(raw, "BatchMotionPlanner.plan_cspace")
        return self._build_batch_result(
            rows,
            method="cspace",
            trajectory_source="trajopt",
            goal_state_positions=goal_positions,
        )

    def plan_grasp(
        self,
        grasp_poses: GoalToolPose,
        current_state: JointState,
        grasp_approach_axis: str = "z",
        grasp_approach_offset: float = -0.15,
        grasp_approach_in_tool_frame: bool = True,
        grasp_lift_axis: str = "z",
        grasp_lift_offset: float = -0.15,
        grasp_lift_in_tool_frame: bool = True,
        plan_approach_to_grasp: bool = True,
        plan_grasp_to_lift: bool = True,
        disable_collision_links: Optional[List[str]] = None,
        use_trajopt_for_goalset_selection: bool = False,
        use_double_pass_trajopt_for_constrained_phases: bool = False,
        *,
        grasp_path_tolerance: Tuple[float, float] = (0.02, math.radians(10.0)),
        lift_path_tolerance: Tuple[float, float] = (0.02, math.radians(10.0)),
    ) -> GraspPlanResult:
        """Plan grasp motions for a batch: goalset -> approach -> grasp -> lift."""
        self._ensure_alive()
        started = time.perf_counter()
        approach_axis = _grasp_axis_vector(
            grasp_approach_axis, "BatchMotionPlanner.plan_grasp.grasp_approach_axis"
        )
        lift_axis = _grasp_axis_vector(
            grasp_lift_axis, "BatchMotionPlanner.plan_grasp.grasp_lift_axis"
        )
        approach_offset_value = _finite_float(
            grasp_approach_offset, "BatchMotionPlanner.plan_grasp.grasp_approach_offset"
        )
        lift_offset_value = _finite_float(
            grasp_lift_offset, "BatchMotionPlanner.plan_grasp.grasp_lift_offset"
        )
        grasp_approach_in_tool_frame = _bool(
            grasp_approach_in_tool_frame,
            "BatchMotionPlanner.plan_grasp.grasp_approach_in_tool_frame",
        )
        grasp_lift_in_tool_frame = _bool(
            grasp_lift_in_tool_frame,
            "BatchMotionPlanner.plan_grasp.grasp_lift_in_tool_frame",
        )
        plan_approach_to_grasp = _bool(
            plan_approach_to_grasp,
            "BatchMotionPlanner.plan_grasp.plan_approach_to_grasp",
        )
        plan_grasp_to_lift = _bool(
            plan_grasp_to_lift,
            "BatchMotionPlanner.plan_grasp.plan_grasp_to_lift",
        )
        use_trajopt_for_goalset_selection = _bool(
            use_trajopt_for_goalset_selection,
            "BatchMotionPlanner.plan_grasp.use_trajopt_for_goalset_selection",
        )
        use_double_pass = _bool(
            use_double_pass_trajopt_for_constrained_phases,
            "BatchMotionPlanner.plan_grasp.use_double_pass_trajopt_for_constrained_phases",
        )
        grasp_tolerance = _validate_pose_tolerance_value(
            grasp_path_tolerance, "BatchMotionPlanner.plan_grasp.grasp_path_tolerance"
        )
        lift_tolerance = _validate_pose_tolerance_value(
            lift_path_tolerance, "BatchMotionPlanner.plan_grasp.lift_path_tolerance"
        )
        frames, position, quaternion = _goal_arrays(
            grasp_poses, self.tool_frames, "BatchMotionPlanner.plan_grasp.grasp_poses"
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "BatchMotionPlanner.plan_grasp.current_state",
        )
        batch = int(position.shape[0])
        if current_positions.shape[0] != batch:
            raise value_error(
                "BatchMotionPlanner.plan_grasp",
                f"grasp batch size {batch} does not match current_state batch size "
                f"{current_positions.shape[0]}",
            )
        if batch < 1 or batch > self._capacity:
            raise value_error(
                "BatchMotionPlanner.plan_grasp",
                f"batch size {batch} is outside [1, {self._capacity}]",
            )
        if int(position.shape[1]) != 1:
            raise value_error(
                "BatchMotionPlanner.plan_grasp",
                f"grasp_poses require horizon 1, got {int(position.shape[1])}",
            )
        goalset_size = int(position.shape[3])
        if goalset_size > int(self.config.trajopt_solver_config.max_goalset):
            raise value_error(
                "BatchMotionPlanner.plan_grasp",
                f"num_goalset={goalset_size} exceeds "
                f"config.max_goalset={self.config.trajopt_solver_config.max_goalset}",
            )
        if disable_collision_links is None:
            kinematics_config = getattr(
                self.config.trajopt_solver_config.robot_config.kinematics,
                "kinematics_config",
                None,
            )
            default_links = getattr(
                kinematics_config, "grasp_contact_link_names", None
            )
            disabled_links = [] if default_links is None else list(default_links)
        else:
            if not isinstance(disable_collision_links, (list, tuple)):
                raise value_error(
                    "BatchMotionPlanner.plan_grasp.disable_collision_links",
                    f"expected a list of link names, got "
                    f"{type(disable_collision_links).__name__}",
                )
            disabled_links = list(disable_collision_links)
            for link in disabled_links:
                if not isinstance(link, str) or not link:
                    raise value_error(
                        "BatchMotionPlanner.plan_grasp.disable_collision_links",
                        f"link names must be non-empty strings, got {link!r}",
                    )
        result = GraspPlanResult()
        result.success = np.zeros(batch, dtype=bool)
        result.approach_success = np.zeros(batch, dtype=bool)
        result.grasp_success = np.zeros(batch, dtype=bool)
        result.lift_success = np.zeros(batch, dtype=bool)

        def finish() -> GraspPlanResult:
            result.planning_time = time.perf_counter() - started
            return result

        try:
            if disabled_links:
                self.disable_link_collision(disabled_links)
            if use_trajopt_for_goalset_selection:
                goalset_result = self._select_goalset_with_trajopt(
                    frames, position, quaternion, current_positions
                )
            else:
                goalset_result = self._select_goalset_with_ik(
                    frames, position, quaternion, current_positions
                )
            result.goalset_result = goalset_result
            if goalset_result is None:
                result.status = "Goalset planning returned None."
                return finish()
            goalset_ok = np.asarray(goalset_result.success, dtype=bool).reshape(
                batch, -1
            )[:, 0]
            if not bool(goalset_ok.any()):
                result.status = "No grasp in goal set was reachable."
                return finish()
            goalset_index = np.asarray(
                goalset_result.goalset_index, dtype=np.int64
            ).reshape(batch, -1)[:, 0]
            result.goalset_index = goalset_index.copy()

            selected_index = goalset_index.copy()
            selected_index[~goalset_ok] = 0
            rows = np.arange(batch)
            links = len(frames)
            selected_positions = np.zeros((batch, 1, links, 1, 3), dtype=np.float32)
            selected_quaternions = np.zeros((batch, 1, links, 1, 4), dtype=np.float32)
            for link_index in range(links):
                selected_positions[:, 0, link_index, 0, :] = position[
                    rows, 0, link_index, selected_index, :
                ]
                selected_quaternions[:, 0, link_index, 0, :] = quaternion[
                    rows, 0, link_index, selected_index, :
                ]
            selected_grasp = GoalToolPose(
                tool_frames=list(frames),
                position=selected_positions,
                quaternion=selected_quaternions,
            )

            approach_offset_pose = Pose.from_list(
                [approach_offset_value * value for value in approach_axis]
                + [1.0, 0.0, 0.0, 0.0]
            )
            approach_tool_pose = _offset_goal_pose(
                selected_grasp,
                approach_offset_pose,
                grasp_approach_in_tool_frame,
                "BatchMotionPlanner.plan_grasp.approach",
            )
            result._approach_attempted = True
            approach_result = self.plan_pose(
                approach_tool_pose,
                JointState.from_position(
                    np.ascontiguousarray(current_positions, dtype=np.float32),
                    joint_names=self.joint_names,
                ),
            )
            if approach_result is None or not bool(
                np.asarray(approach_result.success).any()
            ):
                result.status = "Planning to approach pose failed."
                return finish()
            approach_ok = goalset_ok & np.asarray(
                approach_result.success, dtype=bool
            ).reshape(batch, -1)[:, 0]
            result.approach_success = approach_ok.copy()
            _store_phase_result(result, "approach", approach_result)
            result.status = "Planning to approach pose succeeded."
            if not plan_approach_to_grasp:
                result.success = approach_ok.copy()
                result.status = "Planning to approach pose completed."
                return finish()

            final_tolerance = (
                float(self.config.trajopt_solver_config.position_tolerance),
                float(self.config.trajopt_solver_config.orientation_tolerance),
            )
            grasp_start = _batch_trajectory_end_positions(
                approach_result,
                current_positions,
                approach_ok,
                "BatchMotionPlanner.plan_grasp.approach_result",
            )
            grasp_tool_pose = _fallback_goal_for_failed(
                self,
                selected_grasp,
                grasp_start,
                approach_ok,
                "BatchMotionPlanner.plan_grasp.grasp_goal",
            )
            result._grasp_attempted = True
            grasp_result = self.plan_pose_waypoints(
                grasp_tool_pose,
                JointState.from_position(
                    np.ascontiguousarray(grasp_start, dtype=np.float32),
                    joint_names=self.joint_names,
                ),
                path_tolerance=grasp_tolerance,
                final_tolerance=final_tolerance,
                max_attempts=2,
                finetune_attempts=1 if use_double_pass else 0,
                track_orientation=True,
                outer_iterations=1,
            )
            if grasp_result is None or not bool(
                np.asarray(grasp_result.success).any()
            ):
                result.status = "Planning to grasp pose failed."
                return finish()
            grasp_ok = approach_ok & np.asarray(
                grasp_result.success, dtype=bool
            ).reshape(batch, -1)[:, 0]
            result.grasp_success = grasp_ok.copy()
            result.success = grasp_ok.copy()
            _store_phase_result(result, "grasp", grasp_result)
            result.status = "Planning to grasp pose succeeded."
            if not plan_grasp_to_lift:
                result.status = "Planning to grasp pose completed."
                return finish()

            lift_offset_pose = Pose.from_list(
                [lift_offset_value * value for value in lift_axis]
                + [1.0, 0.0, 0.0, 0.0]
            )
            lift_tool_pose = _offset_goal_pose(
                selected_grasp,
                lift_offset_pose,
                grasp_lift_in_tool_frame,
                "BatchMotionPlanner.plan_grasp.lift",
            )
            lift_start = _batch_trajectory_end_positions(
                grasp_result,
                grasp_start,
                grasp_ok,
                "BatchMotionPlanner.plan_grasp.grasp_result",
            )
            lift_tool_pose = _fallback_goal_for_failed(
                self,
                lift_tool_pose,
                lift_start,
                grasp_ok,
                "BatchMotionPlanner.plan_grasp.lift_goal",
            )
            result._lift_attempted = True
            lift_result = self.plan_pose_waypoints(
                lift_tool_pose,
                JointState.from_position(
                    np.ascontiguousarray(lift_start, dtype=np.float32),
                    joint_names=self.joint_names,
                ),
                path_tolerance=lift_tolerance,
                final_tolerance=final_tolerance,
                max_attempts=2,
                finetune_attempts=1 if use_double_pass else 0,
                track_orientation=True,
                outer_iterations=1,
            )
            if lift_result is None or not bool(np.asarray(lift_result.success).any()):
                result.status = "Planning to lift pose failed."
                result.success[:] = False
                return finish()
            lift_ok = grasp_ok & np.asarray(lift_result.success, dtype=bool).reshape(
                batch, -1
            )[:, 0]
            result.lift_success = lift_ok.copy()
            result.success = lift_ok.copy()
            _store_phase_result(result, "lift", lift_result)
            result.status = "Planning to lift pose succeeded."
            return finish()
        finally:
            if disabled_links:
                self.enable_link_collision(disabled_links)

    def _select_goalset_with_ik(
        self,
        frames: List[str],
        position: np.ndarray,
        quaternion: np.ndarray,
        current_positions: np.ndarray,
    ) -> TrajOptSolverResult:
        batch = int(position.shape[0])
        dof = int(current_positions.shape[1])
        goalset_size = int(position.shape[3])
        success = np.zeros(batch, dtype=bool)
        goalset_index = np.zeros(batch, dtype=np.int64)
        solutions = np.zeros((batch, dof), dtype=np.float32)
        for index in range(goalset_size):
            if bool(success.all()):
                break
            slice_goal = GoalToolPose(
                tool_frames=list(frames),
                position=np.ascontiguousarray(
                    position[:, :, :, index : index + 1, :], dtype=np.float32
                ),
                quaternion=np.ascontiguousarray(
                    quaternion[:, :, :, index : index + 1, :], dtype=np.float32
                ),
            )
            raw = self._native.select_grasp_goalset(
                list(slice_goal.tool_frames),
                np.ascontiguousarray(slice_goal.position, dtype=np.float32),
                np.ascontiguousarray(slice_goal.quaternion, dtype=np.float32),
                np.ascontiguousarray(current_positions, dtype=np.float32),
                self.joint_names,
            )
            raw_success = np.asarray(raw["success"], dtype=bool).reshape(batch)
            solution_shape = tuple(int(value) for value in raw["solution_shape"])
            raw_solution = np.ascontiguousarray(raw["solution"], dtype=np.float32).reshape(
                solution_shape
            )
            newly = raw_success & ~success
            if bool(newly.any()):
                success[newly] = True
                goalset_index[newly] = index
                solutions[newly] = raw_solution[newly]
        return self._make_goalset_result(success, goalset_index, solutions)

    def _select_goalset_with_trajopt(
        self,
        frames: List[str],
        position: np.ndarray,
        quaternion: np.ndarray,
        current_positions: np.ndarray,
    ) -> TrajOptSolverResult:
        batch = int(position.shape[0])
        dof = int(current_positions.shape[1])
        goalset_size = int(position.shape[3])
        success = np.zeros(batch, dtype=bool)
        goalset_index = np.zeros(batch, dtype=np.int64)
        solutions = np.zeros((batch, dof), dtype=np.float32)
        start_state = JointState.from_position(
            np.ascontiguousarray(current_positions, dtype=np.float32),
            joint_names=self.joint_names,
        )
        for index in range(goalset_size):
            if bool(success.all()):
                break
            slice_goal = GoalToolPose(
                tool_frames=list(frames),
                position=np.ascontiguousarray(
                    position[:, :, :, index : index + 1, :], dtype=np.float32
                ),
                quaternion=np.ascontiguousarray(
                    quaternion[:, :, :, index : index + 1, :], dtype=np.float32
                ),
            )
            planned = self.plan_pose(slice_goal, start_state)
            if planned is None or planned.success is None:
                continue
            planned_success = np.asarray(planned.success, dtype=bool).reshape(
                batch, -1
            )[:, 0]
            newly = planned_success & ~success
            if not bool(newly.any()):
                continue
            if (
                planned.js_solution is None
                or planned.interpolated_last_tstep is None
            ):
                raise value_error(
                    "BatchMotionPlanner.plan_grasp",
                    "goalset trajopt result is missing trajectory endpoints",
                )
            positions = np.asarray(planned.js_solution.position, dtype=np.float32)
            last = np.asarray(planned.interpolated_last_tstep, dtype=np.int64).reshape(
                batch, -1
            )[:, 0]
            for row in np.nonzero(newly)[0]:
                steps = int(last[int(row)])
                if steps <= 0:
                    continue
                solutions[int(row)] = positions[int(row), 0, steps - 1, :]
                success[int(row)] = True
                goalset_index[int(row)] = index
        return self._make_goalset_result(success, goalset_index, solutions)

    def _make_goalset_result(
        self,
        success: np.ndarray,
        goalset_index: np.ndarray,
        solutions: np.ndarray,
    ) -> TrajOptSolverResult:
        batch = int(success.shape[0])
        success_mask = success.reshape(batch, 1).astype(bool)
        any_success = bool(success_mask.any())
        solution_tensor = None
        js_solution = None
        if any_success:
            solution_tensor = np.ascontiguousarray(
                solutions.reshape(batch, 1, 1, solutions.shape[1]), dtype=np.float32
            )
            js_solution = JointState.from_position(
                np.ascontiguousarray(solutions, dtype=np.float32),
                joint_names=self.joint_names,
            )
        return TrajOptSolverResult(
            success=success_mask,
            solution=solution_tensor,
            js_solution=js_solution,
            goalset_index=np.ascontiguousarray(
                goalset_index.reshape(batch, 1), dtype=np.int64
            ),
            batch_size=batch,
            num_seeds=1,
            position_tolerance=float(
                self.config.trajopt_solver_config.position_tolerance
            ),
            orientation_tolerance=float(
                self.config.trajopt_solver_config.orientation_tolerance
            ),
            feasible=success_mask.copy(),
        )

    def _build_batch_result(
        self,
        rows: List[Dict[str, Any]],
        *,
        method: str,
        trajectory_source: str,
        goal_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        goal_state_positions: Optional[np.ndarray] = None,
        waypoint_indices: Optional[np.ndarray] = None,
    ) -> TrajOptSolverResult:
        batch = len(rows)
        names = list(rows[0]["joint_names"]) if rows else self.joint_names
        dof = len(names)
        success = np.array(
            [[bool(row["success"])] for row in rows], dtype=bool
        ).reshape(batch, 1)
        cost = np.array([[float(row["cost"])] for row in rows], dtype=np.float32).reshape(
            batch, 1
        )
        valid_steps = [int(row["steps"]) if row["success"] else 0 for row in rows]
        any_success = bool(success.any())
        debug_info: Dict[str, Any] = {
            "method": method,
            "status": [row["status"] for row in rows],
            "attempts": [list(row["attempts"]) for row in rows],
            "valid_steps": valid_steps,
            "total_steps": [int(row["positions"].shape[1]) for row in rows],
            "errors": [row["error"] for row in rows],
        }
        solution: Optional[np.ndarray] = None
        js_solution: Optional[JointState] = None
        interpolated: Optional[JointState] = None
        last_tstep: Optional[np.ndarray] = None
        position_error: Optional[np.ndarray] = None
        rotation_error: Optional[np.ndarray] = None
        cspace_error: Optional[np.ndarray] = None
        if any_success:
            steps_limit = max(valid_steps)
            if steps_limit <= 0:
                raise value_error(
                    "BatchMotionPlanner",
                    "successful native result has no valid trajectory horizon",
                )
            positions = np.zeros((batch, 1, steps_limit, dof), dtype=np.float32)
            dt_array = np.zeros((batch, 1), dtype=np.float32)
            last_tstep = np.zeros((batch, 1), dtype=np.int64)
            for index, row in enumerate(rows):
                steps = valid_steps[index]
                if steps <= 0:
                    continue
                row_positions = row["positions"].reshape(-1, dof)[:steps]
                positions[index, 0, :steps, :] = row_positions
                dt_value = float(row["dt"])
                if not math.isfinite(dt_value) or dt_value <= 0.0:
                    raise value_error(
                        "BatchMotionPlanner",
                        f"row {index} returned an invalid dt {dt_value}",
                    )
                dt_array[index, 0] = dt_value
                last_tstep[index, 0] = steps
            solution = positions.copy()
            js_solution = JointState(
                position=positions.copy(),
                joint_names=names,
                dt=dt_array.copy(),
                device_cfg=self.config.device_cfg,
            )
            interpolated = JointState(
                position=positions.copy(),
                joint_names=names,
                dt=dt_array.copy(),
                device_cfg=self.config.device_cfg,
            )
            if goal_pose is not None:
                position_error, rotation_error = self._batch_pose_endpoint_errors(
                    positions, goal_pose[0], goal_pose[1], last_tstep, success
                )
            elif goal_state_positions is not None:
                (
                    position_error,
                    rotation_error,
                    cspace_error,
                ) = self._batch_cspace_endpoint_errors(
                    positions, goal_state_positions, last_tstep, success
                )
        return TrajOptSolverResult(
            success=success,
            solution=solution,
            js_solution=js_solution,
            position_error=position_error,
            rotation_error=rotation_error,
            cspace_error=cspace_error,
            goalset_index=None,
            solve_time=0.0,
            total_time=0.0,
            debug_info=debug_info,
            optimized_seeds=None if solution is None else solution.copy(),
            metrics=None,
            position_tolerance=float(
                self.config.trajopt_solver_config.position_tolerance
            ),
            orientation_tolerance=float(
                self.config.trajopt_solver_config.orientation_tolerance
            ),
            seed_rank=np.zeros((batch, 1), dtype=np.int64),
            seed_cost=cost.copy(),
            batch_size=batch,
            num_seeds=1,
            total_cost_reshaped=cost.copy(),
            solution_state=None,
            feasible=success.copy(),
            interpolated_trajectory=interpolated,
            interpolated_last_tstep=last_tstep,
            interpolated_metrics=None,
            maximum_trajectory_dt=float(
                self.config.trajopt_solver_config.maximum_trajectory_dt
            ),
            minimum_trajectory_dt=float(
                self.config.trajopt_solver_config.minimum_trajectory_dt
            ),
            trajectory_source=trajectory_source,
            timeopt_duration=None,
            timeopt_time=0.0,
            path_position_error=None,
            path_rotation_error=None,
            waypoint_indices=waypoint_indices,
            spline_trajectory=None,
        )

    def _final_tool_pose(
        self, joint_position: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        state = JointState.from_position(
            np.ascontiguousarray(joint_position, dtype=np.float32),
            joint_names=self.joint_names,
        )
        kinematics_state = self._get_kinematics().compute_kinematics(state)
        poses = kinematics_state.tool_poses
        position = np.asarray(
            as_numpy(poses.position, name="BatchMotionPlanner.tool_poses.position"),
            dtype=np.float32,
        )
        quaternion = np.asarray(
            as_numpy(poses.quaternion, name="BatchMotionPlanner.tool_poses.quaternion"),
            dtype=np.float32,
        )
        return position[0, 0, :, :], quaternion[0, 0, :, :]

    @staticmethod
    def _rotation_errors(
        tool_quaternion: np.ndarray, goal_quaternion: np.ndarray
    ) -> np.ndarray:
        tool_norm = np.sqrt(np.sum(tool_quaternion * tool_quaternion, axis=-1))
        goal_norm = np.sqrt(np.sum(goal_quaternion * goal_quaternion, axis=-1))
        tool_unit = tool_quaternion / np.maximum(
            tool_norm[..., None], np.float32(1.0e-12)
        )
        goal_unit = goal_quaternion / np.maximum(
            goal_norm[..., None], np.float32(1.0e-12)
        )
        dot = np.abs(np.sum(tool_unit[:, None, :] * goal_unit, axis=-1))
        dot = np.clip(dot, np.float32(0.0), np.float32(1.0))
        return 2.0 * np.arccos(dot)

    def _batch_pose_endpoint_errors(
        self,
        positions: np.ndarray,
        goal_position: np.ndarray,
        goal_quaternion: np.ndarray,
        last_tstep: np.ndarray,
        success: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        batch = int(positions.shape[0])
        position_error = np.full((batch, 1), np.nan, dtype=np.float32)
        rotation_error = np.full((batch, 1), np.nan, dtype=np.float32)
        for index in range(batch):
            if not bool(success[index, 0]):
                continue
            steps = int(last_tstep[index, 0])
            if steps <= 0:
                continue
            tool_position, tool_quaternion = self._final_tool_pose(
                positions[index, 0, steps - 1, :]
            )
            target_position = goal_position[index, 0]
            target_quaternion = goal_quaternion[index, 0]
            position_distance = np.linalg.norm(
                tool_position[:, None, :] - target_position, axis=-1
            )
            rotation_distance = self._rotation_errors(
                tool_quaternion, target_quaternion
            )
            position_error[index, 0] = float(np.max(np.min(position_distance, axis=1)))
            rotation_error[index, 0] = float(np.max(np.min(rotation_distance, axis=1)))
        return position_error, rotation_error

    def _batch_cspace_endpoint_errors(
        self,
        positions: np.ndarray,
        goal_positions: np.ndarray,
        last_tstep: np.ndarray,
        success: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = int(positions.shape[0])
        position_error = np.full((batch, 1), np.nan, dtype=np.float32)
        rotation_error = np.full((batch, 1), np.nan, dtype=np.float32)
        cspace_error = np.full((batch, 1), np.nan, dtype=np.float32)
        for index in range(batch):
            if not bool(success[index, 0]):
                continue
            steps = int(last_tstep[index, 0])
            if steps <= 0:
                continue
            final_position = positions[index, 0, steps - 1, :]
            goal_position = goal_positions[index]
            tool_position, tool_quaternion = self._final_tool_pose(final_position)
            goal_tool_position, goal_tool_quaternion = self._final_tool_pose(
                goal_position
            )
            position_distance = np.linalg.norm(
                tool_position - goal_tool_position, axis=-1
            )
            rotation_distance = self._rotation_errors(
                tool_quaternion, goal_tool_quaternion[:, None, :]
            )
            position_error[index, 0] = float(np.max(position_distance))
            rotation_error[index, 0] = float(np.max(rotation_distance[:, 0]))
            cspace_error[index, 0] = float(
                np.max(np.abs(final_position - goal_position))
            )
        return position_error, rotation_error, cspace_error

    def update_world(self, scene_cfg: Any, env_idx: int = 0) -> None:
        """Replace one environment's collision world.

        The scene must fit the configured ``scene_capacity`` budget (the Rust
        extension attribute ``trajopt_solver_config.scene_capacity``, or the
        Rust default of 64 cuboids / 16 meshes / 64 spheres); a larger world
        raises ``ValueError`` and leaves the previous world active.
        """
        """Update one fixed collision environment (default slot 0)."""
        self._ensure_alive()
        if scene_cfg is None:
            raise value_error(
                "BatchMotionPlanner.update_world.scene_cfg",
                "scene_cfg must be a Scene/SceneCfg, got None",
            )
        index = _integer(env_idx, "BatchMotionPlanner.update_world.env_idx", minimum=0)
        if index >= self._capacity:
            raise value_error(
                "BatchMotionPlanner.update_world.env_idx",
                f"environment index {index} is outside [0, {self._capacity})",
            )
        self._native.update_world(scene_cfg, index)
        self.scene_collision_checker._env_models[index] = scene_cfg
        self.scene_collision_checker._scene_model = scene_cfg
        return None

    def clear_scene_cache(self) -> None:
        """Clear fixed world storage across every slot."""
        self._ensure_alive()
        self._native.clear_scene_cache()
        self.scene_collision_checker._scene_model = None
        self.scene_collision_checker._env_models.clear()
        return None

    def reset_seed(self) -> None:
        """Reset seed streams across every slot."""
        self._ensure_alive()
        self._native.reset_seed()
        return None

    def enable_link_collision(self, enable_collision_links: List[str]) -> None:
        self._ensure_alive()
        links = _link_name_list(
            enable_collision_links, "BatchMotionPlanner.enable_link_collision"
        )
        for link in links:
            self._native.enable_link_collision(link, True)
        return None

    def disable_link_collision(self, disable_collision_links: List[str]) -> None:
        self._ensure_alive()
        links = _link_name_list(
            disable_collision_links, "BatchMotionPlanner.disable_link_collision"
        )
        for link in links:
            self._native.enable_link_collision(link, False)
        return None

    def update_link_inertial(
        self,
        link_name: str,
        mass: Optional[float] = None,
        com: Optional[Any] = None,
        inertia: Optional[Any] = None,
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_name, str) or not link_name.strip():
            raise value_error(
                "BatchMotionPlanner.update_link_inertial.link_name",
                f"expected a non-empty string, got {link_name!r}",
            )
        mass_value = None
        if mass is not None:
            mass_value = _finite_float(
                mass, "BatchMotionPlanner.update_link_inertial.mass"
            )
        com_value = None
        if com is not None:
            com_value = _vector_payload(
                com, "BatchMotionPlanner.update_link_inertial.com", 3
            )
        inertia_value = None
        if inertia is not None:
            inertia_value = _vector_payload(
                inertia, "BatchMotionPlanner.update_link_inertial.inertia", 6
            )
        self._native.update_link_inertial(
            link_name, mass_value, com_value, inertia_value
        )
        return None

    def update_links_inertial(
        self, link_properties: Dict[str, Dict[str, Any]]
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_properties, dict):
            raise value_error(
                "BatchMotionPlanner.update_links_inertial.link_properties",
                f"expected a mapping, got {type(link_properties).__name__}",
            )
        if not link_properties:
            raise value_error(
                "BatchMotionPlanner.update_links_inertial.link_properties",
                "link_properties cannot be empty",
            )
        payload = []
        for link_name, properties in link_properties.items():
            if not isinstance(link_name, str) or not link_name.strip():
                raise value_error(
                    "BatchMotionPlanner.update_links_inertial.link_properties",
                    f"link names must be non-empty strings, got {link_name!r}",
                )
            if not isinstance(properties, dict):
                raise value_error(
                    "BatchMotionPlanner.update_links_inertial.link_properties",
                    f"properties for link '{link_name}' must be a mapping, got "
                    f"{type(properties).__name__}",
                )
            if not properties:
                raise value_error(
                    "BatchMotionPlanner.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            unknown = sorted(set(properties) - {"mass", "com", "inertia"})
            if unknown:
                raise value_error(
                    "BatchMotionPlanner.update_links_inertial.link_properties",
                    f"unknown inertial properties {unknown} for link '{link_name}'",
                )
            mass_val = properties.get("mass")
            mass_value = (
                None
                if mass_val is None
                else _finite_float(
                    mass_val,
                    f"BatchMotionPlanner.update_links_inertial['{link_name}'].mass",
                )
            )
            com_val = properties.get("com")
            com_value = (
                None
                if com_val is None
                else _vector_payload(
                    com_val,
                    f"BatchMotionPlanner.update_links_inertial['{link_name}'].com",
                    3,
                )
            )
            inertia_val = properties.get("inertia")
            inertia_value = (
                None
                if inertia_val is None
                else _vector_payload(
                    inertia_val,
                    f"BatchMotionPlanner.update_links_inertial['{link_name}'].inertia",
                    6,
                )
            )
            if mass_value is None and com_value is None and inertia_value is None:
                raise value_error(
                    "BatchMotionPlanner.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            payload.append((link_name, mass_value, com_value, inertia_value))
        self._native.update_links_inertial(payload)
        return None

    def update_tool_pose_criteria(
        self, tool_pose_criteria: Dict[str, ToolPoseCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(tool_pose_criteria, dict):
            raise value_error(
                "BatchMotionPlanner.update_tool_pose_criteria",
                f"expected a mapping of frame to ToolPoseCriteria, got "
                f"{type(tool_pose_criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, criteria in tool_pose_criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "BatchMotionPlanner.update_tool_pose_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(criteria, ToolPoseCriteria):
                raise value_error(
                    "BatchMotionPlanner.update_tool_pose_criteria",
                    f"criteria for '{frame}' must be a ToolPoseCriteria, got "
                    f"{type(criteria).__name__}",
                )
            frames.append(frame)
            payloads.append(_tool_pose_criteria_payload(criteria))
        self._native.update_tool_pose_criteria(frames, payloads)
        return None

    def update_tool_relative_transform_criteria(
        self, criteria: Dict[str, ToolRelativeTransformCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(criteria, dict):
            raise value_error(
                "BatchMotionPlanner.update_tool_relative_transform_criteria",
                f"expected a mapping of frame to ToolRelativeTransformCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "BatchMotionPlanner.update_tool_relative_transform_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolRelativeTransformCriteria):
                raise value_error(
                    "BatchMotionPlanner.update_tool_relative_transform_criteria",
                    f"criteria for '{frame}' must be a ToolRelativeTransformCriteria, "
                    f"got {type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_relative_criteria_payload(item))
        self._native.update_tool_relative_transform_criteria(frames, payloads)
        return None

    def update_tool_velocity_limit_criteria(
        self, criteria: Dict[str, ToolVelocityLimitCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(criteria, dict):
            raise value_error(
                "BatchMotionPlanner.update_tool_velocity_limit_criteria",
                f"expected a mapping of frame to ToolVelocityLimitCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "BatchMotionPlanner.update_tool_velocity_limit_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolVelocityLimitCriteria):
                raise value_error(
                    "BatchMotionPlanner.update_tool_velocity_limit_criteria",
                    f"criteria for '{frame}' must be a ToolVelocityLimitCriteria, got "
                    f"{type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_velocity_limit_payload(item))
        self._native.update_tool_velocity_limit_criteria(frames, payloads)
        return None

    def destroy(self) -> None:
        if not self._destroyed:
            self._native.destroy()
            self._destroyed = True
        return None

    def __enter__(self) -> "BatchMotionPlanner":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.destroy()
        return False


def _offset_goal_pose(
    goal: GoalToolPose,
    offset_pose: Pose,
    in_tool_frame: bool,
    context: str,
) -> GoalToolPose:
    position = np.asarray(goal.position, dtype=np.float32)
    quaternion = np.asarray(goal.quaternion, dtype=np.float32)
    batch = int(position.shape[0])
    links = len(goal.tool_frames)
    out_position = np.zeros_like(position)
    out_quaternion = np.zeros_like(quaternion)
    for batch_index in range(batch):
        for link_index in range(links):
            pose = Pose(
                position=np.ascontiguousarray(
                    position[batch_index, 0, link_index, 0, :], dtype=np.float32
                ),
                quaternion=np.ascontiguousarray(
                    quaternion[batch_index, 0, link_index, 0, :], dtype=np.float32
                ),
            )
            transformed = pose.multiply(offset_pose) if in_tool_frame else offset_pose.multiply(pose)
            transformed_position = np.asarray(
                as_numpy(transformed.position, name=f"{context}.position"),
                dtype=np.float32,
            ).reshape(-1, 3)[0]
            transformed_quaternion = np.asarray(
                as_numpy(transformed.quaternion, name=f"{context}.quaternion"),
                dtype=np.float32,
            ).reshape(-1, 4)[0]
            out_position[batch_index, 0, link_index, 0, :] = transformed_position
            out_quaternion[batch_index, 0, link_index, 0, :] = transformed_quaternion
    return GoalToolPose(
        tool_frames=list(goal.tool_frames),
        position=out_position,
        quaternion=out_quaternion,
    )


def _store_phase_result(
    result: GraspPlanResult, phase: str, plan_result: TrajOptSolverResult
) -> None:
    trajectory = (
        plan_result.js_solution.clone()
        if plan_result.js_solution is not None
        else None
    )
    setattr(result, phase + "_trajectory", trajectory)
    setattr(
        result,
        phase + "_trajectory_dt",
        trajectory.dt if trajectory is not None else None,
    )
    setattr(
        result,
        phase + "_interpolated_trajectory",
        plan_result.interpolated_trajectory.clone()
        if plan_result.interpolated_trajectory is not None
        else None,
    )
    setattr(
        result,
        phase + "_interpolated_last_tstep",
        None
        if plan_result.interpolated_last_tstep is None
        else np.asarray(plan_result.interpolated_last_tstep).copy(),
    )


def _batch_trajectory_end_positions(
    plan_result: TrajOptSolverResult,
    fallback: np.ndarray,
    ok_mask: np.ndarray,
    context: str,
) -> np.ndarray:
    ends = np.ascontiguousarray(fallback, dtype=np.float32).copy()
    if not bool(np.asarray(ok_mask, dtype=bool).any()):
        return ends
    trajectory = plan_result.js_solution or plan_result.interpolated_trajectory
    if trajectory is None:
        raise value_error(context, "planning result has no trajectory")
    positions = np.asarray(trajectory.position, dtype=np.float32)
    if positions.ndim < 4:
        raise value_error(context, "trajectory has no batch horizon")
    last_tstep = plan_result.interpolated_last_tstep
    if last_tstep is not None:
        last_array = np.asarray(last_tstep, dtype=np.int64).reshape(positions.shape[0], -1)
    else:
        last_array = None
    for index in range(positions.shape[0]):
        if not bool(ok_mask[index]):
            continue
        steps = (
            int(last_array[index, 0])
            if last_array is not None
            else int(positions.shape[-2])
        )
        if steps <= 0 or steps > positions.shape[-2]:
            raise value_error(context, f"row {index} has invalid trajectory steps")
        ends[index] = positions[index, 0, steps - 1, :]
    return ends


def _fallback_goal_for_failed(
    planner: BatchMotionPlanner,
    goal: GoalToolPose,
    state_positions: np.ndarray,
    ok_mask: np.ndarray,
    context: str,
) -> GoalToolPose:
    ok = np.asarray(ok_mask, dtype=bool)
    if bool(ok.all()):
        return goal
    state = JointState.from_position(
        np.ascontiguousarray(state_positions, dtype=np.float32),
        joint_names=planner.joint_names,
    )
    tool_poses = planner.compute_kinematics(state).tool_poses
    if tool_poses is None:
        raise value_error(context, "kinematics returned no tool poses")
    fk_position = np.asarray(
        as_numpy(tool_poses.position, name=f"{context}.position"), dtype=np.float32
    )
    fk_quaternion = np.asarray(
        as_numpy(tool_poses.quaternion, name=f"{context}.quaternion"), dtype=np.float32
    )
    batch = int(np.asarray(goal.position).shape[0])
    links = len(goal.tool_frames)
    fk_position = fk_position.reshape(batch, 1, links, 1, 3)
    fk_quaternion = fk_quaternion.reshape(batch, 1, links, 1, 4)
    position = np.array(goal.position, dtype=np.float32, copy=True)
    quaternion = np.array(goal.quaternion, dtype=np.float32, copy=True)
    failed = ~ok
    position[failed] = fk_position[failed]
    quaternion[failed] = fk_quaternion[failed]
    return GoalToolPose(
        tool_frames=list(goal.tool_frames), position=position, quaternion=quaternion
    )
