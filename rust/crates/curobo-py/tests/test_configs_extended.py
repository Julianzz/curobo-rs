# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for T11 extended configuration types."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import api_contract
from curobo_py import _configs
from curobo_py import perception, trajectory_timeopt
from curobo_py._configs import RobotCostManagerCfg, SceneCollisionCfg
from curobo_py.perception import FilterDepthConfig, MapperCfg
from curobo_py.trajectory_timeopt import TrajectoryTimeOptCfg
from curobo_py.types import DeviceCfg

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)

EXPECTED_MAPPER_UNSUPPORTED_FIELDS = {
    "color_grid_size",
    "static_obstacle_color",
    "texture_num_cameras",
    "texture_camera_image_height",
    "texture_camera_image_width",
    "lidar_feature_grid_height",
    "lidar_feature_grid_width",
    "max_visible_blocks_per_lidar_integration",
    "max_support_pixels_per_block_lidar",
    "feature_dim",
    "feature_block_grid_size",
    "instance_grid_size",
    "feature_grid_height",
    "feature_grid_width",
    "max_support_pixels_per_block_camera",
    "feature_channels_per_thread",
    "max_feature_tile_channels",
    "feature_integration_kernel",
    "profile_integration_kernel_timings",
    "accumulator_w_max",
}

FILTER_DEPTH_DEFAULTS = {
    "depth_minimum_distance": 0.1,
    "depth_maximum_distance": 10.0,
    "flying_pixel_threshold": 0.5,
    "bilateral_kernel_size": 5,
    "bilateral_sigma_spatial": 2.0,
    "bilateral_sigma_depth": 0.05,
}


def _literal_matches(value: Any, python_type: str) -> bool:
    if python_type == "NoneType":
        return value is None
    if python_type == "bool":
        return type(value) is bool
    if python_type == "int":
        return type(value) is int
    if python_type == "float":
        return type(value) is float
    if python_type == "str":
        return type(value) is str
    if python_type == "list":
        return type(value) is list
    if python_type == "tuple":
        return type(value) is tuple
    if python_type == "dict":
        return type(value) is dict
    return True


def _decode_literal(desc: dict[str, Any]) -> Any:
    python_type = desc.get("python_type")
    value = desc.get("value")
    if python_type == "tuple" and isinstance(value, list):
        return tuple(value)
    if python_type == "list" and isinstance(value, tuple):
        return list(value)
    return value


def _override_literals() -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rule in api_contract.APPROVED_OVERRIDES:
        if rule.get("kind") != "literal_default":
            continue
        for name, literal in rule["approved_literals"].items():
            result[(rule["module_short"], rule["symbol"], name)] = literal
    return result


OVERRIDE_LITERALS = _override_literals()


def _expected_field_default(
    module_short: str, symbol: str, field_name: str, desc: dict[str, Any]
) -> tuple[Any, str]:
    override = OVERRIDE_LITERALS.get((module_short, symbol, field_name))
    if override is not None:
        return _decode_literal(override), override["python_type"]
    return _decode_literal(desc), desc["python_type"]


def _mapper_probe_kwargs(entry: dict[str, Any]) -> dict[str, Any]:
    return dict(entry.get("probe_kwargs", {}))


class TestT1Surface(unittest.TestCase):
    def _assert_t1_dataclass(self, module_name: str, cls: type) -> dict[str, Any]:
        symbol = cls.__name__
        record = SURFACE["symbols"][f"{module_name}.{symbol}"]
        module_short = module_name.split(".", 1)[1]
        self.assertEqual(record["kind"], "class")
        self.assertTrue(dataclasses.is_dataclass(cls))
        dc_record = record["dataclass"]
        params = getattr(cls, "__dataclass_params__", None)
        self.assertIsNotNone(params)
        self.assertEqual(bool(params.frozen), bool(dc_record["frozen"]))
        self.assertEqual(bool(params.kw_only), bool(dc_record["kw_only"]))

        fields = list(dataclasses.fields(cls))
        expected_fields = list(dc_record["fields"])
        self.assertEqual(len(fields), len(expected_fields), symbol)
        self.assertEqual(
            [field.name for field in fields],
            [field["name"] for field in expected_fields],
            symbol,
        )
        for field, expected in zip(fields, expected_fields):
            name = expected["name"]
            self.assertEqual(bool(field.kw_only), bool(expected.get("kw_only", False)), name)
            self.assertEqual(bool(field.init), bool(expected.get("init", True)), name)
            has_default = (
                field.default is not dataclasses.MISSING
                or field.default_factory is not dataclasses.MISSING
            )
            self.assertEqual(not has_default, bool(expected["required"]), name)
            if expected["required"]:
                continue
            self.assertIs(field.default_factory, dataclasses.MISSING, name)
            value, python_type = _expected_field_default(
                module_short, symbol, name, expected["default"]
            )
            self.assertTrue(
                _literal_matches(field.default, python_type),
                f"{name}: expected {python_type}, got {type(field.default).__name__}",
            )
            self.assertEqual(field.default, value, name)

        signature = inspect.signature(cls)
        actual_params = list(signature.parameters.values())
        expected_params = list(record["constructor"]["parameters"])
        self.assertEqual(
            [param.name for param in actual_params],
            [param["name"] for param in expected_params],
            symbol,
        )
        for actual, expected in zip(actual_params, expected_params):
            name = expected["name"]
            self.assertEqual(actual.kind.name, expected["kind"], name)
            if not expected["has_default"]:
                self.assertIs(actual.default, inspect.Parameter.empty, name)
                continue
            value, python_type = _expected_field_default(
                module_short, symbol, name, expected["default"]
            )
            self.assertTrue(_literal_matches(actual.default, python_type), name)
            self.assertEqual(actual.default, value, name)
        return record

    def test_field_counts_match_t1(self) -> None:
        self.assertEqual(len(dataclasses.fields(TrajectoryTimeOptCfg)), 16)
        self.assertEqual(len(dataclasses.fields(MapperCfg)), 48)
        self.assertEqual(len(dataclasses.fields(FilterDepthConfig)), 6)

    def test_trajectory_timeopt_cfg_matches_t1(self) -> None:
        record = self._assert_t1_dataclass("curobo.trajectory_timeopt", TrajectoryTimeOptCfg)
        self.assertTrue(record["dataclass"]["frozen"])

    def test_mapper_cfg_matches_t1(self) -> None:
        record = self._assert_t1_dataclass("curobo.perception", MapperCfg)
        self.assertFalse(record["dataclass"]["frozen"])
        member_names = set(record["members"])
        for name in (
            "grid_shape",
            "max_blocks",
            "hash_capacity",
            "get_actual_extent",
            "voxel_to_world",
            "world_to_voxel",
            "get_grid_bounds",
        ):
            self.assertIn(name, member_names)
            self.assertTrue(hasattr(MapperCfg, name), name)
        self.assertIsInstance(MapperCfg.grid_shape, property)
        self.assertIsInstance(MapperCfg.max_blocks, property)
        self.assertIsInstance(MapperCfg.hash_capacity, property)
        for name in ("get_actual_extent", "voxel_to_world", "world_to_voxel", "get_grid_bounds"):
            actual = list(inspect.signature(getattr(MapperCfg, name)).parameters)
            if record["members"][name].get("implicit_parameter") == "self":
                self.assertEqual(actual[0], "self", name)
                actual = actual[1:]
            expected = record["members"][name]["parameters"]
            self.assertEqual(actual, [param["name"] for param in expected], name)

    def test_filter_depth_config_defaults_and_visibility(self) -> None:
        fields = list(dataclasses.fields(FilterDepthConfig))
        self.assertEqual(
            [field.name for field in fields], list(FILTER_DEPTH_DEFAULTS)
        )
        for field in fields:
            self.assertEqual(field.default, FILTER_DEPTH_DEFAULTS[field.name], field.name)
            self.assertEqual(
                type(field.default), type(FILTER_DEPTH_DEFAULTS[field.name]), field.name
            )
        self.assertNotIn("FilterDepthConfig", perception.__all__)
        self.assertIs(perception.FilterDepthConfig, FilterDepthConfig)


class TestTrajectoryTimeOptCfg(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        robot = SimpleNamespace(name="robot")
        cfg = TrajectoryTimeOptCfg(robot=robot)
        self.assertIs(cfg.robot, robot)
        self.assertEqual(cfg.batch_size, 1)
        self.assertEqual(cfg.n_knots, 16)
        self.assertEqual(cfg.timing_controls, 32)
        self.assertEqual(cfg.num_intervals, 511)
        self.assertEqual(cfg.max_iterations, 10)
        self.assertEqual(cfg.limit_scale, 0.95)
        self.assertEqual(cfg.jerk_limit_scale, 0.95)
        self.assertIsNone(cfg.velocity_limits)
        self.assertIsNone(cfg.acceleration_limits)
        self.assertIsNone(cfg.jerk_limits)
        self.assertIsNone(cfg.torque_lower)
        self.assertIsNone(cfg.torque_upper)
        self.assertEqual(cfg.gravity, (0.0, 0.0, -9.81))
        self.assertIs(cfg.use_cuda_graph, True)
        self.assertIs(cfg.enable_inverse_dynamics, True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.batch_size = 2  # type: ignore[misc]

    def test_valid_explicit_limits(self) -> None:
        cfg = TrajectoryTimeOptCfg(
            robot=SimpleNamespace(),
            velocity_limits=np.array([1.0, 2.0], dtype=np.float32),
            acceleration_limits=[3.0, 4.0],
            jerk_limits=np.array([10.0, 20.0], dtype=np.float32),
            torque_lower=np.array([-1.0, -2.0], dtype=np.float32),
            torque_upper=np.array([1.0, 2.0], dtype=np.float32),
            gravity=(0.0, 0.0, -9.8),
            use_cuda_graph=False,
            enable_inverse_dynamics=False,
        )
        self.assertEqual(cfg.gravity, (0.0, 0.0, -9.8))
        self.assertFalse(cfg.use_cuda_graph)
        self.assertFalse(cfg.enable_inverse_dynamics)

    def test_missing_required_and_unknown_kwargs(self) -> None:
        with self.assertRaises(TypeError):
            TrajectoryTimeOptCfg()  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            TrajectoryTimeOptCfg(robot=SimpleNamespace(), bogus=1)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            TrajectoryTimeOptCfg(robot=None)

    def test_malformed_values_raise_value_error(self) -> None:
        base = {"robot": SimpleNamespace()}
        invalid_cases = [
            {"batch_size": 0},
            {"batch_size": True},
            {"n_knots": 1},
            {"n_knots": 1025},
            {"n_knots": 16.0},
            {"timing_controls": 16},
            {"num_intervals": 0},
            {"num_intervals": 4097},
            {"max_iterations": 0},
            {"limit_scale": 0.0},
            {"limit_scale": 1.01},
            {"limit_scale": float("nan")},
            {"limit_scale": True},
            {"jerk_limit_scale": 0.0},
            {"gravity": (0.0, 0.0)},
            {"gravity": (0.0, 0.0, float("nan"))},
            {"gravity": "down"},
            {"use_cuda_graph": 1},
            {"enable_inverse_dynamics": 1},
            {"velocity_limits": [0.0, 1.0]},
            {"velocity_limits": [float("nan"), 1.0]},
            {"velocity_limits": [[1.0]]},
            {"acceleration_limits": [-1.0]},
            {"jerk_limits": "fast"},
            {"torque_lower": [-1.0], "torque_upper": [1.0, 2.0]},
            {"torque_lower": [2.0], "torque_upper": [1.0]},
            {"torque_upper": [float("inf")]},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TrajectoryTimeOptCfg(**base, **kwargs)

    def test_field_mapping_covers_all_fields(self) -> None:
        field_names = [field.name for field in dataclasses.fields(TrajectoryTimeOptCfg)]
        mapping = trajectory_timeopt._TRAJECTORY_TIMEOPT_CFG_FIELD_MAP
        self.assertEqual(set(mapping), set(field_names))
        self.assertEqual(len(mapping), 16)
        for field_name, target in mapping.items():
            self.assertIsInstance(target, str, field_name)
            self.assertTrue(target.strip(), field_name)


class TestMapperCfg(unittest.TestCase):
    def test_happy_path_defaults_and_geometry(self) -> None:
        cfg = MapperCfg(
            extent_meters_xyz=(2.0, 2.0, 2.0),
            image_height=480,
            image_width=640,
        )
        self.assertEqual(cfg.extent_meters_xyz, (2.0, 2.0, 2.0))
        self.assertEqual(cfg.voxel_size, 0.005)
        self.assertEqual(cfg.esdf_voxel_size, 0.05)
        self.assertIsNone(cfg.extent_esdf_meters_xyz)
        self.assertIsInstance(cfg.grid_center, np.ndarray)
        self.assertEqual(cfg.grid_center.dtype, np.float32)
        self.assertTrue(np.array_equal(cfg.grid_center, np.zeros(3, dtype=np.float32)))
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.image_height, 480)
        self.assertEqual(cfg.image_width, 640)
        self.assertEqual(cfg.grid_shape, (400, 400, 400))
        self.assertEqual(cfg.max_blocks, 135000)
        self.assertEqual(cfg.hash_capacity, 270000)
        self.assertEqual(cfg.max_visible_blocks_per_integration, 135000)
        self.assertEqual(cfg.get_actual_extent(), (2.0, 2.0, 2.0))
        world = cfg.voxel_to_world(1, 2, 3)
        self.assertEqual(cfg.world_to_voxel(*world), (1, 2, 3))
        self.assertEqual(cfg.world_to_voxel(10.0, 0.0, 0.0), (-1, -1, -1))
        min_corner, max_corner = cfg.get_grid_bounds()
        for value in (*min_corner, *max_corner):
            self.assertAlmostEqual(value, -1.0 if value < 0 else 1.0, places=5)

    def test_override_and_optional_controls(self) -> None:
        cfg = MapperCfg(
            extent_meters_xyz=[1.0, 1.0, 1.0],
            image_height=8,
            image_width=8,
            grid_center=(1.0, 2.0, 3.0),
            max_blocks_override=1000,
            max_visible_blocks_per_integration=500,
            lidar_num_sensors=1,
            lidar_image_height=4,
            lidar_image_width=4,
            seeding_method="scatter",
            edt_solver="jfa",
            enable_static=True,
        )
        self.assertEqual(cfg.max_blocks, 1000)
        self.assertEqual(cfg.max_visible_blocks_per_integration, 500)
        self.assertEqual(cfg.hash_capacity, 2000)
        self.assertEqual(cfg.grid_center.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(cfg.seeding_method, "scatter")
        self.assertEqual(cfg.edt_solver, "jfa")

    def test_missing_required_field_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            MapperCfg(image_height=8, image_width=8)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            MapperCfg(
                extent_meters_xyz=(1.0, 1.0, 1.0),
                image_height=8,
                image_width=8,
                unknown_field=1,
            )  # type: ignore[call-arg]

    def test_missing_image_dimensions_and_invalid_extent_raise_value_error(self) -> None:
        for kwargs in (
            {"extent_meters_xyz": (1.0, 1.0, 1.0)},
            {"extent_meters_xyz": (1.0, 1.0, 1.0), "image_height": 8},
            {"extent_meters_xyz": (1.0, 1.0, 1.0), "image_width": 8},
            {"extent_meters_xyz": (0.0, 1.0, 1.0), "image_height": 8, "image_width": 8},
            {"extent_meters_xyz": (-1.0, 1.0, 1.0), "image_height": 8, "image_width": 8},
            {"extent_meters_xyz": (1.0, 1.0), "image_height": 8, "image_width": 8},
            {"extent_meters_xyz": "big", "image_height": 8, "image_width": 8},
            {
                "extent_meters_xyz": (1.0, float("nan"), 1.0),
                "image_height": 8,
                "image_width": 8,
            },
            {"extent_meters_xyz": (1.0, 1.0, 1.0), "image_height": 0, "image_width": 8},
            {"extent_meters_xyz": (1.0, 1.0, 1.0), "image_height": 8, "image_width": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MapperCfg(**kwargs)

    def test_validation_errors(self) -> None:
        base = {
            "extent_meters_xyz": (1.0, 1.0, 1.0),
            "image_height": 8,
            "image_width": 8,
        }
        value_error_cases = [
            {"voxel_size": 0.0},
            {"voxel_size": "small"},
            {"esdf_voxel_size": -0.1},
            {"extent_esdf_meters_xyz": (0.0, 1.0, 1.0)},
            {"grid_center": [1.0, 2.0]},
            {"grid_center": [1.0, 2.0, float("nan")]},
            {"truncation_distance": 0.0},
            {"minimum_tsdf_weight": 0.0},
            {"depth_minimum_distance": 10.0, "depth_maximum_distance": 10.0},
            {"depth_maximum_distance": 0.05},
            {"decay_factor": 1.1},
            {"frustum_decay_factor": -0.1},
            {"block_size": 3},
            {"block_size": 64},
            {"block_size": True},
            {"hash_load_factor": 0.0},
            {"hash_load_factor": 1.5},
            {"roughness": 0.0},
            {"seeding_method": "unknown"},
            {"edt_solver": "unknown"},
            {"enable_static": 1},
            {"num_cameras": 0},
            {"max_blocks_override": 0},
            {"max_blocks_override": 33_554_431},
            {"max_blocks_override": True},
            {"lidar_num_sensors": -1},
            {"lidar_num_sensors": 1},
            {"lidar_num_sensors": 0, "lidar_image_height": 4},
            {
                "lidar_num_sensors": 1,
                "lidar_image_height": 4,
                "lidar_image_width": 0,
            },
            {"lidar_linear_interpolation_max_allowable_difference_vox": 0.0},
            {"lidar_nearest_interpolation_max_allowable_dist_to_ray_vox": -1.0},
            {"max_visible_blocks_per_integration": 0},
            {"max_visible_blocks_per_integration": 10**9},
            {"device": "bogus"},
        ]
        for kwargs in value_error_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MapperCfg(**base, **kwargs)
        with self.assertRaises(RuntimeError):
            MapperCfg(**base, device="cuda:0")

    def test_unsupported_fields_raise_and_are_registered(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.perception"
            and entry.get("symbol") == "MapperCfg"
            and entry.get("field") is not None
        ]
        registered_fields = {entry["field"] for entry in entries}
        self.assertEqual(registered_fields, EXPECTED_MAPPER_UNSUPPORTED_FIELDS)
        self.assertEqual(len(entries), len(registered_fields))
        field_names = {field.name for field in dataclasses.fields(MapperCfg)}
        mapping = perception._MAPPER_CFG_FIELD_MAP
        self.assertEqual(set(mapping) | registered_fields, field_names)
        self.assertFalse(set(mapping) & registered_fields)
        for field_name, target in mapping.items():
            self.assertIsInstance(target, str, field_name)
            self.assertTrue(target.strip(), field_name)
        for entry in entries:
            field = entry["field"]
            with self.subTest(field=field):
                self.assertIn(entry["category"], api_contract.ALLOWED_CATEGORIES)
                self.assertEqual(entry["probe"], "config_field_construct")
                self.assertEqual(entry["expected_error"], "NotImplementedError")
                self.assertIn("value", entry)
                kwargs = _mapper_probe_kwargs(entry)
                kwargs[field] = entry["value"]
                with self.assertRaises(NotImplementedError):
                    MapperCfg(**kwargs)
        valid = MapperCfg(
            extent_meters_xyz=(1.0, 1.0, 1.0), image_height=8, image_width=8
        )
        self.assertEqual(valid.feature_dim, 0)
        self.assertFalse(valid.profile_integration_kernel_timings)


class TestFilterDepthConfig(unittest.TestCase):
    def test_happy_path_and_overrides(self) -> None:
        cfg = FilterDepthConfig()
        for name, expected in FILTER_DEPTH_DEFAULTS.items():
            self.assertEqual(getattr(cfg, name), expected, name)
        custom = FilterDepthConfig(
            depth_minimum_distance=0.2,
            depth_maximum_distance=5.0,
            flying_pixel_threshold=None,
            bilateral_kernel_size=None,
            bilateral_sigma_spatial=3.0,
            bilateral_sigma_depth=0.2,
        )
        self.assertIsNone(custom.flying_pixel_threshold)
        self.assertIsNone(custom.bilateral_kernel_size)
        self.assertEqual(custom.bilateral_sigma_spatial, 3.0)
        self.assertEqual(custom.bilateral_sigma_depth, 0.2)

    def test_validation_and_unknown_kwargs(self) -> None:
        invalid_cases = [
            {"depth_minimum_distance": 0.0},
            {"depth_maximum_distance": 0.1, "depth_minimum_distance": 0.1},
            {"depth_maximum_distance": -1.0},
            {"flying_pixel_threshold": 1.5},
            {"flying_pixel_threshold": -0.1},
            {"flying_pixel_threshold": True},
            {"bilateral_kernel_size": 4},
            {"bilateral_kernel_size": 0},
            {"bilateral_kernel_size": True},
            {"bilateral_sigma_spatial": 0.0},
            {"bilateral_sigma_depth": float("nan")},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FilterDepthConfig(**kwargs)
        with self.assertRaises(TypeError):
            FilterDepthConfig(unknown=1)  # type: ignore[call-arg]

    def test_mapping_covers_all_fields(self) -> None:
        field_names = [field.name for field in dataclasses.fields(FilterDepthConfig)]
        mapping = perception._FILTER_DEPTH_CONFIG_FIELD_MAP
        self.assertEqual(set(mapping), set(field_names))
        self.assertEqual(len(mapping), 6)
        for field_name, target in mapping.items():
            self.assertIsInstance(target, str, field_name)
            self.assertTrue(target.strip(), field_name)


class TestInternalConfigs(unittest.TestCase):
    def test_scene_collision_cfg_defaults_and_validation(self) -> None:
        cfg = SceneCollisionCfg()
        self.assertIsInstance(cfg.device_cfg, DeviceCfg)
        self.assertEqual(cfg.device_cfg.device, "cpu")
        self.assertIsNone(cfg.scene_model)
        self.assertEqual(cfg.num_envs, 1)
        self.assertEqual(cfg.max_distance, 0.1)
        self.assertIsNone(cfg.cache)
        self.assertEqual(
            set(_configs._SCENE_COLLISION_CFG_FIELD_MAP),
            {field.name for field in dataclasses.fields(SceneCollisionCfg)},
        )
        for target in _configs._SCENE_COLLISION_CFG_FIELD_MAP.values():
            self.assertTrue(target.strip())

        batched = SceneCollisionCfg(
            scene_model=[{"name": "a"}, {"name": "b"}],
            cache={"cuboid": 4, "mesh": 2},
        )
        self.assertEqual(batched.num_envs, 2)
        self.assertEqual(batched.cache, {"cuboid": 4, "mesh": 2})
        for kwargs in (
            {"device_cfg": "cpu"},
            {"scene_model": []},
            {"num_envs": 0},
            {"num_envs": True},
            {"max_distance": -0.1},
            {"max_distance": float("nan")},
            {"max_distance": True},
            {"cache": "large"},
            {"cache": {"unknown": 1}},
            {"cache": {"cuboid": -1}},
            {"cache": {"cuboid": True}},
            {"cache": {"cuboid": 1.5}},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SceneCollisionCfg(**kwargs)
        with self.assertRaises(TypeError):
            SceneCollisionCfg(unknown=1)  # type: ignore[call-arg]

    def test_scene_collision_cfg_accepts_sphere_cache_key(self) -> None:
        t5_cache_keys = (
            "cuboid",
            "mesh",
            "capsule",
            "cylinder",
            "sphere",
            "voxel",
        )
        for key in t5_cache_keys:
            self.assertIn(key, _configs._SCENE_CACHE_KEYS)
        cfg = SceneCollisionCfg(cache={"sphere": 4})
        self.assertEqual(cfg.cache, {"sphere": 4})
        full = {
            "cuboid": 1,
            "mesh": 1,
            "capsule": 1,
            "cylinder": 1,
            "sphere": 1,
            "voxel": 1,
        }
        self.assertEqual(SceneCollisionCfg(cache=full).cache, full)
        for invalid in ({"sphere": -1}, {"sphere": True}, {"sphere": 1.5}):
            with self.subTest(cache=invalid):
                with self.assertRaises(ValueError):
                    SceneCollisionCfg(cache=invalid)
        with self.assertRaises(ValueError):
            SceneCollisionCfg(cache={"spheres": 1})

    def test_robot_cost_manager_cfg_defaults_and_validation(self) -> None:
        cfg = RobotCostManagerCfg()
        self.assertIsNone(cfg.class_type)
        for name in (
            "self_collision_cfg",
            "scene_collision_cfg",
            "cspace_cfg",
            "start_cspace_dist_cfg",
            "target_cspace_dist_cfg",
            "tool_pose_cfg",
            "tool_relative_transform_cfg",
            "tool_velocity_limit_cfg",
        ):
            self.assertIsNone(getattr(cfg, name), name)
        self.assertEqual(
            set(_configs._ROBOT_COST_MANAGER_CFG_FIELD_MAP),
            {field.name for field in dataclasses.fields(RobotCostManagerCfg)},
        )
        for target in _configs._ROBOT_COST_MANAGER_CFG_FIELD_MAP.values():
            self.assertTrue(target.strip())

        custom = RobotCostManagerCfg(
            class_type=RobotCostManagerCfg,
            self_collision_cfg={"weight": 1.0},
            scene_collision_cfg=SimpleNamespace(weight=[1.0]),
        )
        self.assertIs(custom.class_type, RobotCostManagerCfg)
        with self.assertRaises(ValueError):
            RobotCostManagerCfg(class_type=42)
        with self.assertRaises(ValueError):
            RobotCostManagerCfg(self_collision_cfg=3)
        with self.assertRaises(TypeError):
            RobotCostManagerCfg(unknown=1)  # type: ignore[call-arg]

    def test_internal_types_are_not_public_and_cost_module_absent(self) -> None:
        import curobo_py

        for public_all in (
            curobo_py.__all__,
            perception.__all__,
            trajectory_timeopt.__all__,
        ):
            self.assertNotIn("SceneCollisionCfg", public_all)
            self.assertNotIn("RobotCostManagerCfg", public_all)
            self.assertNotIn("FilterDepthConfig", public_all)
        self.assertFalse(hasattr(curobo_py, "SceneCollisionCfg"))
        self.assertFalse(hasattr(curobo_py, "RobotCostManagerCfg"))
        self.assertIsNone(importlib.util.find_spec("curobo_py.cost"))
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("curobo_py.cost")
        self.assertIn("from curobo_py._configs import", _configs.__doc__ or "")


class TestImportBoundary(unittest.TestCase):
    def test_no_torch_or_pyyaml_imported(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("yaml", sys.modules)
        script = (
            "import sys\n"
            "import curobo_py.trajectory_timeopt\n"
            "import curobo_py.perception\n"
            "import curobo_py._configs\n"
            "bad = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.') "
            "or n == 'yaml' or n.startswith('yaml.'))\n"
            "assert not bad, bad\n"
            "print('IMPORT_BOUNDARY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("IMPORT_BOUNDARY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
