# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-scene collision checking facade over the Rust collision checker."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import import_error, not_implemented_error, value_error
from .config_io import load_yaml
from .content import get_scene_configs_path
from .kinematics import (
    Kinematics,
    KinematicsCfg,
    RobotCfg,
    _loader_config_json,
)
from .scene import (
    SceneCfg,
    SceneData,
    _mesh_arrays,
    _obstacle_kind,
    _obstacle_pose,
    _scene_obstacles,
    _voxel_spec,
)
from .types import DeviceCfg, JointState, KinematicsState, Pose

__all__ = ["RobotCollisionChecker", "RobotCollisionCheckerCfg"]

_DEFAULT_CAPACITY: Dict[str, int] = {
    "cuboid": 8,
    "mesh": 2,
    "capsule": 8,
    "cylinder": 8,
    "sphere": 8,
    "voxel": 8,
}
_CAPACITY_KINDS = ("cuboid", "mesh", "capsule", "cylinder", "sphere", "voxel")


class _SceneSnapshot:
    def __init__(
        self,
        worlds: List[List[Dict[str, Any]]],
        capacities: Dict[str, int],
        voxels_per_grid: int,
    ) -> None:
        self.worlds = worlds
        self.capacities = {kind: int(capacities[kind]) for kind in _CAPACITY_KINDS}
        self.voxels_per_grid = int(voxels_per_grid)

    @property
    def num_envs(self) -> int:
        return len(self.worlds)


class _SceneCollisionCost:
    def __init__(
        self,
        activation_distance: float,
        max_distance: float,
        weight: float = 1.0,
        use_grad_input: bool = False,
        sum_distance: bool = False,
        num_spheres: int = 0,
        scene_collision_checker: Optional[Any] = None,
    ) -> None:
        self.activation_distance = float(activation_distance)
        self.max_distance = float(max_distance)
        self.weight = float(weight)
        self.use_grad_input = bool(use_grad_input)
        self.sum_distance = bool(sum_distance)
        self.num_spheres = int(num_spheres)
        self.scene_collision_checker = scene_collision_checker


class _SelfCollisionCost:
    def __init__(
        self,
        weight: float = 1.0,
        self_collision_kin_config: Optional[Any] = None,
    ) -> None:
        self.weight = float(weight)
        self.self_collision_kin_config = self_collision_kin_config
        self.sum_collisions = False
        self.per_sphere_max_collisions = False
        self.store_pair_distance = False


class _CSpaceCost:
    def __init__(self, joint_limits: Any, dof: int) -> None:
        self.joint_limits = joint_limits
        self.dof = int(dof)
        self.activation_distance = [0.0, 0.0]
        self.weight = [1.0, 0.0]


class _SampleBuffer:
    def __init__(
        self,
        ndims: int,
        up_bounds: Any,
        low_bounds: Any,
        seed: int = 123,
        store_buffer: int = 2000,
    ) -> None:
        self.ndims = int(ndims)
        self.up_bounds = np.ascontiguousarray(up_bounds, dtype=np.float32)
        self.low_bounds = np.ascontiguousarray(low_bounds, dtype=np.float32)
        self.seed = int(seed)
        self.store_buffer = int(store_buffer)


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if not _is_integer(value):
        raise value_error(context, f"expected an integer, got {value!r}")
    number = int(value)
    if number < minimum:
        raise value_error(context, f"must be at least {minimum}, got {value!r}")
    return number


def _bool(value: Any, context: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise value_error(context, f"expected a bool, got {value!r}")
    return bool(value)


def _finite_non_negative(value: Any, context: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise value_error(context, f"expected a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise value_error(context, f"expected a finite non-negative value, got {value!r}")
    return number


def _pose_weight(value: Any) -> List[float]:
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise value_error("pose_weight", f"expected 4 finite weights, got {value!r}")
    values = list(value)
    if len(values) != 4:
        raise value_error("pose_weight", f"expected 4 values, got {len(values)}")
    weights = []
    for index, item in enumerate(values):
        weights.append(_finite_non_negative(item, f"pose_weight[{index}]"))
    return weights


def _load_scene_cfg(scene_model: Any) -> SceneCfg:
    if isinstance(scene_model, SceneCfg):
        return scene_model
    if isinstance(scene_model, dict):
        return SceneCfg.create(scene_model)
    if isinstance(scene_model, str):
        path = scene_model
        if not os.path.isabs(path):
            candidate = get_scene_configs_path() / path
            if candidate.is_file():
                path = str(candidate)
            elif os.path.isfile(path):
                path = os.path.abspath(path)
            else:
                raise FileNotFoundError(
                    f"Scene configuration file not found: '{scene_model}'"
                )
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Scene configuration file not found: '{path}'")
        data = load_yaml(path)
        if not isinstance(data, dict):
            raise value_error(
                "RobotCollisionCheckerCfg.load_from_config.scene_model",
                f"scene configuration at '{path}' must be a mapping, got {type(data).__name__}",
            )
        if "scene_cfg" in data and isinstance(data["scene_cfg"], dict):
            data = data["scene_cfg"]
        return SceneCfg.create(data)
    raise value_error(
        "RobotCollisionCheckerCfg.load_from_config.scene_model",
        f"expected a Scene, mapping, or YAML path, got {type(scene_model).__name__}",
    )


def _resolved_scene_cfgs(scene_model: Any) -> List[SceneCfg]:
    if isinstance(scene_model, (list, tuple)):
        if not scene_model:
            raise value_error(
                "RobotCollisionCheckerCfg.load_from_config.scene_model",
                "scene_model list must not be empty",
            )
        return [_load_scene_cfg(item) for item in scene_model]
    return [_load_scene_cfg(scene_model)]


def _build_world_specs(
    scene_cfg: SceneCfg,
    native_env: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int]:
    specs: List[Dict[str, Any]] = []
    counts = {kind: 0 for kind in _CAPACITY_KINDS}
    voxels_per_grid = 0
    seen_names: set[str] = set()
    for obstacle in _scene_obstacles(scene_cfg):
        kind = _obstacle_kind(obstacle)
        name = obstacle.name
        if not isinstance(name, str) or not name:
            raise value_error("scene obstacle", f"expected a non-empty name, got {name!r}")
        if name in seen_names:
            raise value_error("scene obstacle", f"duplicate obstacle name '{name}'")
        seen_names.add(name)
        pose = [float(value) for value in _obstacle_pose(obstacle)]
        enabled = True
        layers = 1
        if native_env is not None:
            enabled = bool(native_env.is_enabled(name))
            layers = int(native_env.layers(name))
        spec: Dict[str, Any] = {
            "kind": kind,
            "name": name,
            "pose": pose,
            "enabled": enabled,
            "layers": layers,
        }
        if kind == "cuboid":
            dims = as_numpy(obstacle.dims, name="Cuboid.dims")
            if dims.size != 3:
                raise value_error("Cuboid.dims", f"expected 3 values, got {dims.size}")
            spec["dims"] = [float(value) for value in dims.reshape(-1)]
        elif kind == "sphere":
            spec["radius"] = float(obstacle.radius)
        elif kind == "capsule":
            spec["radius"] = float(obstacle.radius)
            base = as_numpy(obstacle.base, name="Capsule.base")
            tip = as_numpy(obstacle.tip, name="Capsule.tip")
            if base.size != 3 or tip.size != 3:
                raise value_error("Capsule", "base and tip must each have 3 values")
            spec["base"] = [float(value) for value in base.reshape(-1)]
            spec["tip"] = [float(value) for value in tip.reshape(-1)]
        elif kind == "cylinder":
            spec["radius"] = float(obstacle.radius)
            spec["height"] = float(obstacle.height)
        elif kind == "mesh":
            if obstacle.file_path is not None:
                path = str(obstacle.file_path)
                if not path.lower().endswith(".obj"):
                    raise import_error(
                        "Mesh.file_path",
                        f"loading {path!r} requires trimesh; only OBJ mesh files are supported",
                    )
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                spec["file_path"] = path
            elif obstacle.vertices is not None and obstacle.faces is not None:
                vertices, faces = _mesh_arrays(obstacle.vertices, obstacle.faces)
                spec["vertices"] = np.array(vertices, dtype=np.float32, copy=True)
                spec["faces"] = np.array(faces, dtype=np.uint32, copy=True)
            elif obstacle.file_string is not None:
                raise not_implemented_error(
                    "Mesh.file_string",
                    "loading a mesh from file_string is not implemented",
                )
            else:
                raise value_error(
                    "Mesh",
                    "Mesh requires vertices and faces, or an OBJ file_path",
                )
        else:
            voxel_counts, voxel_size, feature = _voxel_spec(obstacle)
            spec["dims"] = [int(value) for value in voxel_counts]
            spec["voxel_size"] = float(voxel_size)
            spec["feature"] = np.array(feature, dtype=np.float32, copy=True)
            voxels_per_grid = max(voxels_per_grid, int(feature.size))
        specs.append(spec)
        counts[kind] += 1
    return specs, counts, voxels_per_grid


def _capacities_for(
    counts: Dict[str, int],
    base_capacities: Optional[Dict[str, int]] = None,
    cuboid_request: Optional[int] = None,
    mesh_request: Optional[int] = None,
) -> Dict[str, int]:
    capacities: Dict[str, int] = {}
    for kind in _CAPACITY_KINDS:
        if base_capacities is None:
            capacity = max(int(counts.get(kind, 0)), _DEFAULT_CAPACITY[kind])
        else:
            capacity = max(int(counts.get(kind, 0)), int(base_capacities.get(kind, 0)))
        if kind == "cuboid" and cuboid_request is not None:
            capacity = max(capacity, int(cuboid_request))
        if kind == "mesh" and mesh_request is not None:
            capacity = max(capacity, int(mesh_request))
        capacities[kind] = capacity
    return capacities


def _snapshot_scene_input(
    scene_model: Any,
    *,
    base_capacities: Optional[Dict[str, int]] = None,
    cuboid_request: Optional[int] = None,
    mesh_request: Optional[int] = None,
) -> _SceneSnapshot:
    if isinstance(scene_model, _SceneSnapshot):
        return scene_model
    if isinstance(scene_model, SceneData):
        data_scene = scene_model.scene_model
        data_capacities = dict(getattr(scene_model, "_capacities", {}))
        base_caps = {
            kind: max(
                int(data_capacities.get(kind, 0)),
                int(base_capacities.get(kind, 0)) if base_capacities else 0,
            )
            for kind in _CAPACITY_KINDS
        }
        voxels_per_grid = int(getattr(scene_model, "_voxels_per_grid", 0))
        if isinstance(data_scene, (list, tuple)):
            scene_cfgs = list(data_scene)
        elif isinstance(data_scene, SceneCfg):
            scene_cfgs = [data_scene]
        elif data_scene is None:
            scene_cfgs = []
        else:
            raise value_error(
                "RobotCollisionChecker.update_world",
                f"SceneData.scene_model must be a Scene or list of Scenes, got {type(data_scene).__name__}",
            )
        worlds: List[List[Dict[str, Any]]] = []
        combined_counts = {kind: 0 for kind in _CAPACITY_KINDS}
        for env_idx, scene_cfg in enumerate(scene_cfgs):
            native_env = None
            try:
                native_env = scene_model._native_env(env_idx)
            except (AttributeError, IndexError):
                native_env = None
            specs, counts, env_voxels = _build_world_specs(scene_cfg, native_env)
            worlds.append(specs)
            voxels_per_grid = max(voxels_per_grid, env_voxels)
            for kind in _CAPACITY_KINDS:
                combined_counts[kind] = max(combined_counts[kind], counts[kind])
        if not worlds:
            worlds = [[]]
        capacities = _capacities_for(combined_counts, base_caps) if base_capacities is not None else {
            kind: int(base_caps[kind]) for kind in _CAPACITY_KINDS
        }
        return _SceneSnapshot(worlds, capacities, voxels_per_grid)
    scene_cfgs = _resolved_scene_cfgs(scene_model)
    worlds = []
    combined_counts = {kind: 0 for kind in _CAPACITY_KINDS}
    voxels_per_grid = 0
    for scene_cfg in scene_cfgs:
        specs, counts, env_voxels = _build_world_specs(scene_cfg)
        worlds.append(specs)
        voxels_per_grid = max(voxels_per_grid, env_voxels)
        for kind in _CAPACITY_KINDS:
            combined_counts[kind] = max(combined_counts[kind], counts[kind])
    capacities = _capacities_for(
        combined_counts,
        base_capacities,
        cuboid_request=cuboid_request,
        mesh_request=mesh_request,
    )
    return _SceneSnapshot(worlds, capacities, voxels_per_grid)


def _normalize_env_query_idx(env_query_idx: Any) -> Optional[List[int]]:
    if env_query_idx is None:
        return None
    try:
        array = np.asarray(env_query_idx)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error("env_query_idx", f"could not convert to an array: {error}") from error
    if array.ndim != 1:
        raise value_error(
            "env_query_idx", f"expected a 1D index array, got shape {array.shape}"
        )
    if array.dtype.kind not in ("i", "u"):
        raise value_error(
            "env_query_idx", f"expected integer indices, got dtype {array.dtype}"
        )
    values: List[int] = []
    for item in array.tolist():
        value = int(item)
        if value < 0 or value >= 2**32:
            raise value_error(
                "env_query_idx", f"environment index must be in [0, 2**32), got {value}"
            )
        values.append(value)
    return values


def _normalize_joints(q: Any, context: str, dof: int) -> np.ndarray:
    array = as_numpy(q, name=context)
    if array.ndim != 3:
        raise value_error(
            context, f"must have shape [batch, horizon, dof], got {array.shape}"
        )
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise value_error(context, f"batch and horizon must be positive, got {array.shape}")
    if int(array.shape[2]) != int(dof):
        raise value_error(context, f"expected dof {dof}, got {array.shape[2]}")
    return np.ascontiguousarray(array, dtype=np.float32)


def _as_spheres(x_sph: Any, context: str) -> np.ndarray:
    if not isinstance(x_sph, (np.ndarray, list, tuple)):
        spheres = getattr(x_sph, "robot_spheres", None)
        if spheres is not None:
            x_sph = spheres
    array = as_numpy(x_sph, name=context)
    if array.ndim != 4 or int(array.shape[-1]) != 4:
        raise value_error(
            context, f"must have shape [batch, horizon, num_spheres, 4], got {array.shape}"
        )
    return np.ascontiguousarray(array, dtype=np.float32)


@dataclass
class RobotSceneCollisionCfg:
    """Configuration for robot-scene collision checking."""

    kinematics: Any
    sampler: Any
    bound_scale: Any
    cspace_cost: Any
    self_collision_cost: Any = None
    collision_cost: Any = None
    collision_constraint: Any = None
    scene_model: Any = None
    rejection_ratio: int = 10
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    contact_distance: float = 0.0

    @staticmethod
    def load_from_config(
        robot_config: Union[RobotCfg, str] = "franka.yml",
        scene_model: Union[None, str, Dict, SceneCfg, List[SceneCfg], List[str]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
        num_envs: int = 1,
        n_meshes: int = 50,
        n_cuboids: int = 50,
        collision_activation_distance: float = 0.2,
        self_collision_activation_distance: float = 0.0,
        max_collision_distance: float = 1.0,
        scene_collision_checker: Optional[Any] = None,
        pose_weight: List[float] = [1, 1, 1, 1],
    ) -> "RobotSceneCollisionCfg":
        """Build a checker configuration from robot and scene specifications."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "RobotCollisionCheckerCfg.load_from_config.device_cfg",
                f"expected DeviceCfg, got {type(device_cfg).__name__}",
            )
        _integer(num_envs, "RobotCollisionCheckerCfg.load_from_config.num_envs", minimum=1)
        mesh_limit = _integer(
            n_meshes, "RobotCollisionCheckerCfg.load_from_config.n_meshes"
        )
        cuboid_limit = _integer(
            n_cuboids, "RobotCollisionCheckerCfg.load_from_config.n_cuboids"
        )
        activation = _finite_non_negative(
            collision_activation_distance,
            "RobotCollisionCheckerCfg.load_from_config.collision_activation_distance",
        )
        self_activation = _finite_non_negative(
            self_collision_activation_distance,
            "RobotCollisionCheckerCfg.load_from_config.self_collision_activation_distance",
        )
        max_distance = _finite_non_negative(
            max_collision_distance,
            "RobotCollisionCheckerCfg.load_from_config.max_collision_distance",
        )
        weights = _pose_weight(pose_weight)

        if isinstance(robot_config, RobotCfg):
            kinematics_cfg = robot_config.kinematics
        elif isinstance(robot_config, (str, dict)):
            kinematics_cfg = KinematicsCfg.from_robot_yaml_file(
                robot_config, device_cfg=device_cfg
            )
        else:
            raise value_error(
                "RobotCollisionCheckerCfg.load_from_config.robot_config",
                f"expected RobotCfg, path/name, or mapping, got {type(robot_config).__name__}",
            )
        kinematics = Kinematics(kinematics_cfg)

        snapshot: Optional[_SceneSnapshot] = None
        if scene_collision_checker is not None:
            if isinstance(
                scene_collision_checker,
                (_SceneSnapshot, SceneCfg, SceneData, dict, str, list, tuple),
            ):
                snapshot = _snapshot_scene_input(
                    scene_collision_checker,
                    cuboid_request=cuboid_limit,
                    mesh_request=mesh_limit,
                )
            else:
                raise not_implemented_error(
                    "RobotCollisionCheckerCfg.load_from_config.scene_collision_checker",
                    "external scene collision checker objects are not supported; pass "
                    "scene_model or a Scene/SceneData",
                )
        elif scene_model is not None:
            snapshot = _snapshot_scene_input(
                scene_model, cuboid_request=cuboid_limit, mesh_request=mesh_limit
            )

        joint_limits = kinematics_cfg.get_joint_limits()
        lower = np.asarray(joint_limits.position[0], dtype=np.float32).reshape(-1)
        upper = np.asarray(joint_limits.position[1], dtype=np.float32).reshape(-1)
        dof = int(kinematics.dof)
        if lower.size != dof or upper.size != dof:
            raise value_error(
                "RobotCollisionCheckerCfg.load_from_config.robot_config",
                f"joint limits size does not match dof {dof}",
            )
        bound_scale = ((upper - lower) / np.float32(2.0)).astype(np.float32).reshape(1, dof)
        cspace_cost = _CSpaceCost(joint_limits, dof)
        self_collision_cost = _SelfCollisionCost(
            weight=1.0,
            self_collision_kin_config=kinematics.get_self_collision_config(),
        )
        collision_cost = None
        collision_constraint = None
        if snapshot is not None:
            collision_cost = _SceneCollisionCost(
                activation_distance=activation,
                max_distance=max_distance,
                weight=1.0,
                use_grad_input=False,
                sum_distance=False,
                num_spheres=int(kinematics.total_spheres),
                scene_collision_checker=snapshot,
            )
            collision_constraint = _SceneCollisionCost(
                activation_distance=0.0,
                max_distance=max_distance,
                weight=1.0,
                use_grad_input=True,
                sum_distance=False,
                num_spheres=int(kinematics.total_spheres),
                scene_collision_checker=snapshot,
            )
        contact_distance = 0.5 * activation if activation > 0.0 else 0.0
        sampler = _SampleBuffer(dof, upper, lower, seed=123, store_buffer=2000)
        config = RobotSceneCollisionCfg(
            kinematics=kinematics,
            sampler=sampler,
            bound_scale=bound_scale,
            cspace_cost=cspace_cost,
            self_collision_cost=self_collision_cost,
            collision_cost=collision_cost,
            collision_constraint=collision_constraint,
            scene_model=snapshot,
            rejection_ratio=10,
            device_cfg=device_cfg,
            contact_distance=float(contact_distance),
        )
        config._pose_weight = list(weights)
        config._self_collision_activation_distance = float(self_activation)
        config._max_collision_distance = float(max_distance)
        config._n_meshes = mesh_limit
        config._n_cuboids = cuboid_limit
        return config


@dataclass
class RobotSceneCollision(RobotSceneCollisionCfg):
    """Robot-scene collision checker backed by the Rust collision facade."""

    def __init__(self, config: RobotSceneCollisionCfg) -> None:
        if not isinstance(config, RobotSceneCollisionCfg):
            raise value_error(
                "RobotCollisionChecker.config",
                f"expected a RobotCollisionCheckerCfg, got {type(config).__name__}",
            )
        RobotSceneCollisionCfg.__init__(
            self,
            kinematics=config.kinematics,
            sampler=config.sampler,
            bound_scale=config.bound_scale,
            cspace_cost=config.cspace_cost,
            self_collision_cost=config.self_collision_cost,
            collision_cost=config.collision_cost,
            collision_constraint=config.collision_constraint,
            scene_model=config.scene_model,
            rejection_ratio=config.rejection_ratio,
            device_cfg=config.device_cfg,
            contact_distance=config.contact_distance,
        )
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "RobotCollisionChecker.device_cfg",
                f"expected DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        if not isinstance(self.kinematics, Kinematics):
            raise value_error(
                "RobotCollisionChecker.kinematics",
                f"expected a Kinematics, got {type(self.kinematics).__name__}",
            )
        loader = getattr(self.kinematics.config, "generator_config", None)
        if loader is None:
            raise value_error(
                "RobotCollisionChecker.kinematics",
                "Kinematics must be constructed from a generator_config to build the checker",
            )
        config_json = _loader_config_json(loader)
        rejection_ratio = _integer(
            self.rejection_ratio, "RobotCollisionChecker.rejection_ratio", minimum=1
        )
        self_collision_enabled = self.self_collision_cost is not None
        scene_collision_enabled = self.collision_cost is not None
        scene_constraint_enabled = self.collision_constraint is not None
        activation = (
            float(getattr(self.collision_cost, "activation_distance", 0.2))
            if self.collision_cost is not None
            else 0.2
        )
        _finite_non_negative(activation, "RobotCollisionChecker.collision_cost.activation_distance")
        weights = _pose_weight(getattr(config, "_pose_weight", [1, 1, 1, 1]))
        self._native = _native.NativeRobotCollisionChecker(
            config_json,
            activation,
            self_collision_enabled,
            scene_collision_enabled,
            scene_constraint_enabled,
            rejection_ratio,
            weights,
        )
        self._joint_names = list(self.kinematics.joint_names)
        self._tool_frames = list(self.kinematics.tool_frames)
        self._dof = int(self.kinematics.dof)
        self._pose_weight = list(weights)
        snapshot: Optional[_SceneSnapshot] = None
        if isinstance(self.scene_model, _SceneSnapshot):
            snapshot = self.scene_model
        elif self.scene_model is not None:
            snapshot = _snapshot_scene_input(
                self.scene_model,
                cuboid_request=int(getattr(config, "_n_cuboids", 50)),
                mesh_request=int(getattr(config, "_n_meshes", 50)),
            )
        else:
            snapshot = None
        self._scene_snapshot = snapshot
        if snapshot is not None:
            self._apply_snapshot(snapshot)
            self._scene_capacities = dict(snapshot.capacities)
            self._scene_voxels_per_grid = int(snapshot.voxels_per_grid)
            self.scene_model = snapshot
        else:
            self._scene_capacities = {
                kind: _DEFAULT_CAPACITY[kind] for kind in _CAPACITY_KINDS
            }
            self._scene_voxels_per_grid = 0

    def _apply_snapshot(self, snapshot: _SceneSnapshot) -> None:
        capacities = snapshot.capacities
        self._native.update_world(
            snapshot.worlds,
            int(capacities["cuboid"]),
            int(capacities["mesh"]),
            int(capacities["capsule"]),
            int(capacities["cylinder"]),
            int(capacities["sphere"]),
            int(capacities["voxel"]),
            int(snapshot.voxels_per_grid),
        )

    def setup_batch_tensors(self, batch_size: int, horizon: int) -> None:
        """Reserve query tensors for a batch and horizon."""
        batch = _integer(batch_size, "RobotCollisionChecker.setup_batch_tensors.batch_size", minimum=1)
        h = _integer(horizon, "RobotCollisionChecker.setup_batch_tensors.horizon", minimum=1)
        self._native.setup_batch_tensors(batch, h)

    def get_kinematics(self, joint_position: Any) -> KinematicsState:
        """Compute forward kinematics for `[batch, horizon, dof]` joint positions."""
        q = _normalize_joints(
            joint_position, "RobotCollisionChecker.get_kinematics.joint_position", self._dof
        )
        joint_state = JointState.from_position(q, joint_names=self._joint_names)
        return self.kinematics.compute_kinematics(joint_state)

    def update_world(self, scene_cfg: Any) -> None:
        """Replace the checker's owned scene snapshot."""
        base_capacities = getattr(self, "_scene_capacities", None)
        snapshot = _snapshot_scene_input(scene_cfg, base_capacities=base_capacities)
        self._apply_snapshot(snapshot)
        self._scene_snapshot = snapshot
        self._scene_capacities = dict(snapshot.capacities)
        self._scene_voxels_per_grid = int(snapshot.voxels_per_grid)
        self.scene_model = snapshot

    def clear_scene_cache(self) -> None:
        """Clear collision scratch buffers without discarding obstacles."""
        self._native.clear_scene_cache()

    def get_collision_distance(
        self, x_sph: Any, env_query_idx: Optional[Any] = None
    ) -> np.ndarray:
        """Scene collision distance for robot spheres or a KinematicsState."""
        spheres = _as_spheres(x_sph, "RobotCollisionChecker.get_collision_distance.x_sph")
        env = _normalize_env_query_idx(env_query_idx)
        return self._native.get_collision_distance(spheres, env)

    def get_collision_constraint(
        self, x_sph: Any, env_query_idx: Optional[Any] = None
    ) -> np.ndarray:
        """Scene collision constraint value for robot spheres."""
        spheres = _as_spheres(
            x_sph, "RobotCollisionChecker.get_collision_constraint.x_sph"
        )
        env = _normalize_env_query_idx(env_query_idx)
        return self._native.get_collision_constraint(spheres, env)

    def get_self_collision_distance(self, x_sph: Any) -> np.ndarray:
        """Self-collision distance `[batch, horizon, 1]` for robot spheres."""
        spheres = _as_spheres(
            x_sph, "RobotCollisionChecker.get_self_collision_distance.x_sph"
        )
        return self._native.get_self_collision_distance(spheres)

    def get_self_collision(self, x_sph: Any) -> np.ndarray:
        """Self-collision cost `[batch, horizon, 1]` for robot spheres."""
        spheres = _as_spheres(x_sph, "RobotCollisionChecker.get_self_collision.x_sph")
        return self._native.get_self_collision(spheres)

    def get_collision_vector(
        self, x_sph: Any, env_query_idx: Optional[Any] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the scene collision distance and gradient vector."""
        spheres = _as_spheres(x_sph, "RobotCollisionChecker.get_collision_vector.x_sph")
        env = _normalize_env_query_idx(env_query_idx)
        distance, gradient = self._native.get_collision_vector(spheres, env)
        return distance, gradient

    def get_scene_self_collision_distance_from_joints(
        self, q: Any, env_query_idx: Optional[Any] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(scene_distance, self_distance)` for joint positions."""
        joints = _normalize_joints(
            q, "RobotCollisionChecker.get_scene_self_collision_distance_from_joints.q", self._dof
        )
        env = _normalize_env_query_idx(env_query_idx)
        world, self_distance = (
            self._native.get_scene_self_collision_distance_from_joints(joints, env)
        )
        return world, self_distance

    def get_scene_self_collision_distance_from_joint_trajectory(
        self, q: Any, env_query_idx: Optional[Any] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(scene_distance, self_distance)` for a joint trajectory."""
        joints = _normalize_joints(
            q,
            "RobotCollisionChecker.get_scene_self_collision_distance_from_joint_trajectory.q",
            self._dof,
        )
        env = _normalize_env_query_idx(env_query_idx)
        world, self_distance = (
            self._native.get_scene_self_collision_distance_from_joint_trajectory(joints, env)
        )
        return world, self_distance

    def get_bound(self, q: Any, q_tau: Optional[Any] = None) -> np.ndarray:
        """Joint bound violation cost `[batch, horizon, dof]`."""
        joints = _normalize_joints(q, "RobotCollisionChecker.get_bound.q", self._dof)
        torque = None
        if q_tau is not None:
            torque = _normalize_joints(
                q_tau, "RobotCollisionChecker.get_bound.q_tau", self._dof
            )
            if torque.shape != joints.shape:
                raise value_error(
                    "RobotCollisionChecker.get_bound.q_tau",
                    f"must match q shape {joints.shape}, got {torque.shape}",
                )
        return self._native.get_bound(joints, torque)

    def sample(
        self,
        n: int,
        mask_valid: bool = True,
        env_query_idx: Optional[Any] = None,
    ) -> np.ndarray:
        """Sample `n` bounded joint configurations, optionally collision-free."""
        count = _integer(n, "RobotCollisionChecker.sample.n", minimum=0)
        mask = _bool(mask_valid, "RobotCollisionChecker.sample.mask_valid")
        env = _normalize_env_query_idx(env_query_idx)
        return self._native.sample(count, mask, env)

    def validate(self, q: Any, env_query_idx: Optional[Any] = None) -> np.ndarray:
        """Validate joint configurations `[batch, horizon, dof]`."""
        joints = _normalize_joints(q, "RobotCollisionChecker.validate.q", self._dof)
        env = _normalize_env_query_idx(env_query_idx)
        return self._native.validate(joints, env)

    def sample_trajectory(
        self,
        batch: int,
        horizon: int,
        mask_valid: bool = True,
        env_query_idx: Optional[Any] = None,
    ) -> np.ndarray:
        """Sample `[batch, horizon, dof]` bounded joint trajectories."""
        batch_size = _integer(
            batch, "RobotCollisionChecker.sample_trajectory.batch", minimum=1
        )
        steps = _integer(
            horizon, "RobotCollisionChecker.sample_trajectory.horizon", minimum=1
        )
        mask = _bool(mask_valid, "RobotCollisionChecker.sample_trajectory.mask_valid")
        env = _normalize_env_query_idx(env_query_idx)
        return self._native.sample_trajectory(batch_size, steps, mask, env)

    def validate_trajectory(
        self, q: Any, env_query_idx: Optional[Any] = None
    ) -> np.ndarray:
        """Validate a joint trajectory `[batch, horizon, dof]`."""
        return self.validate(q, env_query_idx)

    def pose_distance(
        self, x_des: Pose, x_current: Pose, resize: bool = False
    ) -> np.ndarray:
        """Weighted linear and angular distance between two poses."""
        if not isinstance(x_des, Pose) or not isinstance(x_current, Pose):
            raise value_error(
                "RobotCollisionChecker.pose_distance",
                "x_des and x_current must be Pose instances",
            )
        if (
            x_des.position is None
            or x_des.quaternion is None
            or x_current.position is None
            or x_current.quaternion is None
        ):
            raise value_error(
                "RobotCollisionChecker.pose_distance",
                "position and quaternion are required for both poses",
            )
        resize = _bool(resize, "RobotCollisionChecker.pose_distance.resize")
        pos_des = as_numpy(x_des.position, name="pose_distance.x_des.position")
        quat_des = as_numpy(x_des.quaternion, name="pose_distance.x_des.quaternion")
        pos_cur = as_numpy(x_current.position, name="pose_distance.x_current.position")
        quat_cur = as_numpy(x_current.quaternion, name="pose_distance.x_current.quaternion")
        unsqueeze = False
        if pos_cur.ndim == 2:
            pos_cur = pos_cur[:, None, :]
            quat_cur = quat_cur[:, None, :]
            unsqueeze = True
            if pos_des.ndim == 2:
                pos_des = pos_des[:, None, :]
                quat_des = quat_des[:, None, :]
        try:
            delta = pos_des - pos_cur
        except ValueError as error:
            raise value_error(
                "RobotCollisionChecker.pose_distance",
                f"pose position shapes {pos_des.shape} and {pos_cur.shape} do not broadcast: {error}",
            ) from error
        position_error = np.linalg.norm(delta, axis=-1).astype(np.float32)
        des_norm = np.linalg.norm(quat_des, axis=-1, keepdims=True)
        cur_norm = np.linalg.norm(quat_cur, axis=-1, keepdims=True)
        if np.any(des_norm == 0.0) or np.any(cur_norm == 0.0):
            raise value_error(
                "RobotCollisionChecker.pose_distance",
                "quaternion norm must be non-zero",
            )
        dot = np.clip(
            np.abs(np.sum((quat_des / des_norm) * (quat_cur / cur_norm), axis=-1)),
            -1.0,
            1.0,
        )
        angular_error = (np.float32(2.0) * np.arccos(dot)).astype(np.float32)
        weights = self._pose_weight
        position_weight = float(np.float32((weights[0] + weights[1] + weights[2]) / 3.0))
        rotation_weight = float(weights[3])
        distance = (
            np.float32(position_weight) * position_error
            + np.float32(rotation_weight) * angular_error
        ).astype(np.float32)
        if unsqueeze and resize:
            if distance.ndim == 2 and distance.shape[1] == 1:
                distance = distance[:, 0]
        return np.ascontiguousarray(distance, dtype=np.float32)

    def get_point_robot_distance(self, points: Any, q: Any) -> np.ndarray:
        """Distance from robot spheres to points, positive inside a sphere."""
        joints = _normalize_joints(
            q, "RobotCollisionChecker.get_point_robot_distance.q", self._dof
        )
        point_array = as_numpy(points, name="RobotCollisionChecker.get_point_robot_distance.points")
        squeeze = False
        if point_array.ndim == 2:
            if int(point_array.shape[-1]) != 3:
                raise value_error(
                    "RobotCollisionChecker.get_point_robot_distance.points",
                    f"expected [n_points, 3], got {point_array.shape}",
                )
            squeeze = True
            point_array = point_array[None, :, :]
        elif point_array.ndim == 3:
            if int(point_array.shape[-1]) != 3:
                raise value_error(
                    "RobotCollisionChecker.get_point_robot_distance.points",
                    f"expected [batch, n_points, 3], got {point_array.shape}",
                )
        else:
            raise value_error(
                "RobotCollisionChecker.get_point_robot_distance.points",
                f"expected rank 2 or 3 point array, got {point_array.shape}",
            )
        state = self.get_kinematics(joints)
        spheres = as_numpy(
            state.robot_spheres,
            name="RobotCollisionChecker.get_point_robot_distance.spheres",
        )
        sphere_flat = spheres.reshape(spheres.shape[0], -1, 4)
        if sphere_flat.shape[0] != 1 and sphere_flat.shape[0] != point_array.shape[0]:
            raise value_error(
                "RobotCollisionChecker.get_point_robot_distance",
                "robot_spheres batch must be 1 or match points batch: "
                f"got {sphere_flat.shape[0]} vs {point_array.shape[0]}",
            )
        centers = sphere_flat[:, None, :, :3]
        radii = sphere_flat[:, None, :, 3]
        diff = point_array[:, :, None, :] - centers
        signed = radii - np.linalg.norm(diff, axis=-1)
        distance = np.max(signed, axis=-1).astype(np.float32)
        if squeeze and distance.shape[0] == 1:
            distance = distance[0]
        return np.ascontiguousarray(distance, dtype=np.float32)

    def get_active_js(self, full_js: JointState) -> JointState:
        """Select active joints from a full joint state."""
        if not isinstance(full_js, JointState):
            raise value_error(
                "RobotCollisionChecker.get_active_js.full_js",
                f"expected a JointState, got {type(full_js).__name__}",
            )
        if full_js.joint_names is None:
            raise value_error(
                "RobotCollisionChecker.get_active_js.full_js", "joint_names are required"
            )
        return full_js.reorder(self._joint_names)

    @property
    def tool_frames(self) -> List[str]:
        """Tool-frame names of the wrapped robot model."""
        return list(self._tool_frames)


RobotCollisionCheckerCfg = RobotSceneCollisionCfg
RobotCollisionChecker = RobotSceneCollision
