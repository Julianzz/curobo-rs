# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from curobo_py import config_io, content
from curobo_py import inverse_kinematics as ik_module
from curobo_py import kinematics as kinematics_module
from curobo_py import trajectory_optimizer as traj_module
from curobo_py.inverse_kinematics import (
    IKSolverCfg,
    InverseKinematicsCfg,
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
)
from curobo_py.kinematics import (
    JointLimits,
    KinematicsCfg,
    KinematicsLoaderCfg,
    RobotCfg,
)
from curobo_py.trajectory_optimizer import (
    TrajInterpolationType,
    TrajOptSolverCfg,
    TrajectoryOptimizerCfg,
)
from curobo_py.types import ContentPath, ControlSpace, DeviceCfg

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)


@contextlib.contextmanager
def _assets_env():
    root = REPO_ROOT / "curobo" / "content"
    saved = os.environ.get("CUROBO_CONTENT_ROOT")
    os.environ["CUROBO_CONTENT_ROOT"] = str(root)
    try:
        yield root
    finally:
        if saved is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = saved


def _franka_dict() -> dict:
    return config_io.load_yaml(str(content.get_robot_path("franka.yml")))


def _load_task(relative: str) -> dict:
    return config_io.load_yaml(str(content.get_task_configs_path() / relative))


def _load_scene(relative: str) -> dict:
    return config_io.load_yaml(str(content.get_scene_configs_path() / relative))


def _assert_close(test: unittest.TestCase, actual: float, expected: float) -> None:
    test.assertAlmostEqual(float(actual), float(expected), places=5)


class T1SurfaceTests(unittest.TestCase):
    def test_config_classes_match_t1_surface(self) -> None:
        cases = [
            (kinematics_module, "curobo.kinematics", "KinematicsCfg", KinematicsCfg),
            (
                ik_module,
                "curobo.inverse_kinematics",
                "InverseKinematicsCfg",
                InverseKinematicsCfg,
            ),
            (
                traj_module,
                "curobo.trajectory_optimizer",
                "TrajectoryOptimizerCfg",
                TrajectoryOptimizerCfg,
            ),
        ]
        for module, expected_module, public_name, cls in cases:
            with self.subTest(symbol=public_name):
                self.assertIn(public_name, module.__all__)
                record = SURFACE["symbols"][f"{expected_module}.{public_name}"]
                self.assertEqual(cls.__name__, record["class_name"])
                self.assertTrue(dataclasses.is_dataclass(cls))
                self.assertEqual(
                    [field.name for field in dataclasses.fields(cls)],
                    [field["name"] for field in record["dataclass"]["fields"]],
                )
                self.assertEqual(len(dataclasses.fields(cls)), record["dataclass"]["field_count"])
                for field, expected in zip(
                    dataclasses.fields(cls), record["dataclass"]["fields"]
                ):
                    actual_required = (
                        field.default is dataclasses.MISSING
                        and field.default_factory is dataclasses.MISSING
                    )
                    self.assertEqual(actual_required, bool(expected["required"]))
                    self.assertEqual(
                        bool(field.kw_only), bool(expected.get("kw_only", False))
                    )
                    default = expected.get("default")
                    if default is not None and default.get("kind") == "literal":
                        self.assertEqual(
                            field.default, default.get("value"), msg=f"{public_name}.{field.name}"
                        )
                if "create" in record["members"]:
                    expected_params = record["members"]["create"]["parameters"]
                    actual_params = list(inspect.signature(cls.create).parameters.values())
                    self.assertEqual(
                        [
                            (p.name, p.kind.name, p.default is inspect.Parameter.empty)
                            for p in actual_params
                        ],
                        [
                            (p["name"], p["kind"], not p["has_default"])
                            for p in expected_params
                        ],
                    )
                for name, member in record["members"].items():
                    if member.get("is_dataclass_field"):
                        self.assertIn(name, {f.name for f in dataclasses.fields(cls)})
                        continue
                    raw = inspect.getattr_static(cls, name)
                    if member["kind"] == "staticmethod":
                        self.assertIsInstance(raw, staticmethod)
                        params = list(
                            inspect.signature(raw.__func__).parameters.values()
                        )
                        self.assertEqual(
                            [p.name for p in params],
                            [p["name"] for p in member["parameters"]],
                        )
                    elif member["kind"] == "method":
                        self.assertTrue(inspect.isfunction(raw))
                        params = list(inspect.signature(raw).parameters.values())[1:]
                        self.assertEqual(
                            [p.name for p in params],
                            [p["name"] for p in member["parameters"]],
                        )
                    elif member["kind"] == "property":
                        self.assertIsInstance(raw, property)
                        params = list(
                            inspect.signature(raw.fget).parameters.values()
                        )[1:]
                        self.assertEqual(
                            [p.name for p in params],
                            [p["name"] for p in member["parameters"]],
                        )
                    else:
                        self.assertEqual(raw.__class__.__name__, member["kind"])

    def test_config_aliases_and_absence_of_kinematics_create(self) -> None:
        self.assertIs(InverseKinematicsCfg, IKSolverCfg)
        self.assertEqual(IKSolverCfg.__name__, "IKSolverCfg")
        self.assertIs(TrajectoryOptimizerCfg, TrajOptSolverCfg)
        self.assertEqual(TrajOptSolverCfg.__name__, "TrajOptSolverCfg")
        self.assertFalse(hasattr(KinematicsCfg, "create"))
        self.assertEqual(
            list(ik_module.__all__),
            ["InverseKinematics", "InverseKinematicsCfg", "InverseKinematicsResult"],
        )
        self.assertEqual(
            list(traj_module.__all__),
            [
                "TrajectoryOptimizer",
                "TrajectoryOptimizerCfg",
                "TrajectoryOptimizerResult",
            ],
        )
        self.assertEqual(
            list(kinematics_module.__all__),
            ["Kinematics", "KinematicsCfg", "KinematicsState"],
        )

    def test_counts_match_t1(self) -> None:
        ik_record = SURFACE["symbols"][
            "curobo.inverse_kinematics.InverseKinematicsCfg"
        ]
        traj_record = SURFACE["symbols"][
            "curobo.trajectory_optimizer.TrajectoryOptimizerCfg"
        ]
        self.assertEqual(len(dataclasses.fields(IKSolverCfg)), 25)
        self.assertEqual(
            len(ik_record["members"]["create"]["parameters"]), 35
        )
        self.assertEqual(len(inspect.signature(IKSolverCfg.create).parameters), 35)
        self.assertEqual(len(dataclasses.fields(TrajOptSolverCfg)), 20)
        self.assertEqual(
            len(traj_record["members"]["create"]["parameters"]), 31
        )
        self.assertEqual(len(inspect.signature(TrajOptSolverCfg.create).parameters), 31)
        kin_record = SURFACE["symbols"]["curobo.kinematics.KinematicsCfg"]
        self.assertEqual(len(dataclasses.fields(KinematicsCfg)), 6)
        factories = {
            name
            for name, member in kin_record["members"].items()
            if member["kind"] == "staticmethod"
        }
        self.assertEqual(len(factories), 6)

    def test_mapping_tables_cover_t1_and_unsupported_entries(self) -> None:
        allowed_statuses = {
            "BOUND_TESTED",
            "RUST_CAPABLE_UNBOUND",
            "RUST_MISSING",
            "DIVERGENT",
            "OPTIONAL_DEP",
            "EXPLICITLY_UNSUPPORTED",
        }
        allowed_categories = set(REGISTRY["allowed_categories"])
        cases = [
            (
                "curobo.inverse_kinematics.InverseKinematicsCfg",
                IKSolverCfg,
                ik_module.IK_FIELD_MAP,
                ik_module.IK_CREATE_PARAM_MAP,
                ik_module.IK_MEMBER_MAP,
            ),
            (
                "curobo.trajectory_optimizer.TrajectoryOptimizerCfg",
                TrajOptSolverCfg,
                traj_module.TRAJOPT_FIELD_MAP,
                traj_module.TRAJOPT_CREATE_PARAM_MAP,
                traj_module.TRAJOPT_MEMBER_MAP,
            ),
        ]
        for qualified, cls, field_map, param_map, member_map in cases:
            with self.subTest(symbol=qualified):
                record = SURFACE["symbols"][qualified]
                fields = [f["name"] for f in record["dataclass"]["fields"]]
                self.assertEqual(list(field_map), fields)
                self.assertEqual(
                    list(param_map),
                    [p["name"] for p in record["members"]["create"]["parameters"]],
                )
                self.assertEqual(
                    list(member_map),
                    [name for name in record["members"] if name not in fields],
                )
                for mapping in (field_map, param_map, member_map):
                    for name, entry in mapping.items():
                        self.assertIn(entry["status"], allowed_statuses, msg=name)
                        if entry["status"] == "EXPLICITLY_UNSUPPORTED":
                            self.assertIn(entry["category"], allowed_categories)
                            self.assertTrue(entry["probe"].startswith("probe."))
                            self.assertIsNone(entry["rust_target"])
                        else:
                            self.assertTrue(
                                isinstance(entry["rust_target"], str)
                                and entry["rust_target"]
                            )
        kin_record = SURFACE["symbols"]["curobo.kinematics.KinematicsCfg"]
        kin_fields = [f["name"] for f in kin_record["dataclass"]["fields"]]
        self.assertEqual(list(kinematics_module.KINEMATICS_CFG_FIELD_MAP), kin_fields)
        kin_members = set(kinematics_module.KINEMATICS_CFG_FACTORY_MAP) | set(
            kinematics_module.KINEMATICS_CFG_MEMBER_MAP
        )
        self.assertEqual(
            kin_members, set(kin_record["members"]) - set(kin_fields)
        )
        expected_unsupported_probes = {
            "store_debug": "probe.configs.store_debug",
            "transition_model_config_instance_type": "probe.configs.custom_transition_model_class",
            "cost_manager_config_instance_type": "probe.configs.custom_cost_manager_class",
        }
        for param_map in (ik_module.IK_CREATE_PARAM_MAP, traj_module.TRAJOPT_CREATE_PARAM_MAP):
            for name, probe in expected_unsupported_probes.items():
                entry = param_map[name]
                self.assertEqual(entry["status"], "EXPLICITLY_UNSUPPORTED")
                self.assertEqual(entry["category"], "OUT_OF_SCOPE_INTERNALS")
                self.assertEqual(entry["probe"], probe)

    def test_registry_contains_store_debug_probes(self) -> None:
        entries = {
            (entry["module"], entry["symbol"], entry.get("member")): entry
            for entry in REGISTRY["unsupported"]
        }
        for module, symbol in (
            ("curobo_py.inverse_kinematics", "InverseKinematicsCfg"),
            ("curobo_py.trajectory_optimizer", "TrajectoryOptimizerCfg"),
        ):
            entry = entries[(module, symbol, "store_debug")]
            self.assertEqual(entry["category"], "OUT_OF_SCOPE_INTERNALS")
            self.assertEqual(entry["probe"], "config_create_unsupported")
            self.assertEqual(entry["expected_error"], "NotImplementedError")
            self.assertIs(entry["value"], True)


class KinematicsCfgTests(unittest.TestCase):
    def test_from_robot_yaml_file_resolves_franka(self) -> None:
        cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
        self.assertIsInstance(cfg, KinematicsCfg)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertEqual(cfg.tool_frames, ["panda_hand"])
        self.assertEqual(cfg.dof, 7)
        self.assertEqual(
            cfg.cspace.joint_names,
            [f"panda_joint{index}" for index in range(1, 8)],
        )
        self.assertEqual(
            cfg.kinematics_config.non_fixed_joint_names,
            [f"panda_joint{index}" for index in range(1, 8)]
            + ["panda_finger_joint1", "panda_finger_joint2"],
        )
        self.assertEqual(cfg.kinematics_config.base_link, "panda_link0")
        self.assertEqual(
            cfg.kinematics_config.urdf_path,
            "robot/franka_description/franka_panda.urdf",
        )
        self.assertIsInstance(cfg.generator_config, KinematicsLoaderCfg)
        self.assertEqual(cfg.generator_config.base_link, "panda_link0")
        self.assertEqual(
            set(cfg.kinematics_config.lock_jointstate),
            {"panda_finger_joint1", "panda_finger_joint2"},
        )
        _assert_close(self, cfg.kinematics_config.lock_jointstate["panda_finger_joint1"], 0.04)
        _assert_close(self, cfg.kinematics_config.lock_jointstate["panda_finger_joint2"], 0.04)
        self.assertIsNotNone(cfg.self_collision_config)
        self.assertIsNotNone(cfg.kinematics_parser)
        self.assertEqual(cfg.kinematics_parser.urdf_path, cfg.kinematics_config.urdf_path)
        self.assertEqual(cfg.cspace.default_joint_position.shape, (7,))
        self.assertEqual(
            cfg.cspace.default_joint_position.dtype, np.float32
        )

    def test_from_robot_yaml_file_dict_and_absolute_path(self) -> None:
        data = _franka_dict()
        original = copy.deepcopy(data)
        cfg = KinematicsCfg.from_robot_yaml_file(data)
        self.assertEqual(data, original)
        self.assertEqual(cfg.tool_frames, ["panda_hand"])
        absolute = str(content.get_robot_path("franka.yml"))
        cfg_abs = KinematicsCfg.from_robot_yaml_file(absolute)
        self.assertEqual(cfg_abs.dof, 7)
        cfg_override = KinematicsCfg.from_robot_yaml_file(
            "franka.yml", tool_frames=["panda_link7"], base_link="panda_link0"
        )
        self.assertEqual(cfg_override.tool_frames, ["panda_link7"])
        with self.assertRaises(TypeError):
            KinematicsCfg.from_robot_yaml_file("franka.yml", bogus_key=1)
        with self.assertRaises(ValueError):
            KinematicsCfg.from_robot_yaml_file("franka.yml", tool_frames="panda_hand")
        with self.assertRaises(ValueError):
            KinematicsCfg.from_content_path("franka.yml")

    def test_from_config_file_and_data_dict(self) -> None:
        path = str(content.get_robot_path("franka.yml"))
        cfg_file = KinematicsCfg.from_config_file(path)
        self.assertEqual(cfg_file.dof, 7)
        cfg_file_name = KinematicsCfg.from_config_file("franka.yml")
        self.assertEqual(cfg_file_name.tool_frames, ["panda_hand"])
        loaded = _franka_dict()
        cfg_dict = KinematicsCfg.from_data_dict(loaded, tool_frames=["panda_link7"])
        self.assertEqual(cfg_dict.tool_frames, ["panda_link7"])
        self.assertEqual(cfg_dict.dof, 7)
        nested = copy.deepcopy(loaded["robot_cfg"]["kinematics"])
        self.assertEqual(KinematicsCfg.from_data_dict(nested).dof, 7)
        with self.assertRaises(ValueError):
            KinematicsCfg.from_data_dict("not-a-dict")
        with self.assertRaises(TypeError):
            KinematicsCfg.from_data_dict({"base_link": "x", "unknown": 1})
        with self.assertRaises(ValueError):
            KinematicsCfg.from_config("not-a-config")

    def test_from_config_and_assets(self) -> None:
        with _assets_env():
            loader = KinematicsLoaderCfg(
                base_link="panda_link0",
                tool_frames=["panda_hand"],
                urdf_path="robot/franka_description/franka_panda.urdf",
                cspace={
                    "joint_names": ["panda_joint1", "panda_joint2"],
                    "default_joint_position": [0.0, 0.0],
                },
            )
            cfg = KinematicsCfg.from_config(loader)
            self.assertEqual(cfg.dof, 2)
            self.assertEqual(cfg.generator_config, loader)
            limits = cfg.get_joint_limits()
            self.assertIsInstance(limits, JointLimits)
            self.assertEqual(limits.joint_names, ["panda_joint1", "panda_joint2"])
            self.assertEqual(limits.position.shape, (2, 2))
            _assert_close(self, limits.position[0, 0], -2.8973)
            _assert_close(self, limits.position[1, 0], 2.8973)
            _assert_close(self, limits.velocity[0, 0], -2.175)
            _assert_close(self, limits.acceleration[1, 0], 10.0)
            _assert_close(self, limits.jerk[1, 0], 500.0)
            franka = KinematicsCfg.from_robot_yaml_file("franka.yml")
            franka_limits = franka.get_joint_limits()
            self.assertEqual(franka_limits.position.shape, (2, 7))
            _assert_close(self, franka_limits.acceleration[1, 0], 15.0)
            self.assertIs(franka.get_joint_limits(), franka_limits)
            basic = KinematicsCfg.from_basic_urdf(
                "robot/franka_description/franka_panda.urdf",
                "panda_link0",
                ["panda_hand"],
            )
            self.assertEqual(basic.dof, 9)
            self.assertEqual(
                basic.cspace.joint_names,
                [f"panda_joint{index}" for index in range(1, 8)]
                + ["panda_finger_joint1", "panda_finger_joint2"],
            )
            self.assertEqual(basic.get_joint_limits().position.shape, (2, 9))
            content_path = ContentPath(robot_config_file="franka.yml")
            cfg_content = KinematicsCfg.from_content_path(content_path)
            self.assertEqual(cfg_content.dof, 7)
            self.assertEqual(cfg_content.tool_frames, ["panda_hand"])

    def test_invalid_kinematics_inputs(self) -> None:
        with self.assertRaises(FileNotFoundError) as caught:
            KinematicsCfg.from_robot_yaml_file("does_not_exist.yml")
        self.assertIn("Available robots", str(caught.exception))
        with self.assertRaises(FileNotFoundError):
            KinematicsCfg.from_robot_yaml_file("/absolute/missing/robot.yml")
        with self.assertRaises(NotImplementedError):
            KinematicsCfg.from_robot_yaml_file("ur10e.xrdf")
        with self.assertRaises(ValueError):
            KinematicsCfg.from_robot_yaml_file(123)
        with self.assertRaises(ValueError):
            KinematicsCfg.from_basic_urdf("", "base", ["tool"])
        with self.assertRaises(ValueError):
            KinematicsCfg.from_basic_urdf("u.urdf", "base", "tool")
        with self.assertRaises(ValueError):
            KinematicsCfg.from_basic_urdf("u.urdf", "base", ["tool"], device_cfg={})
        with self.assertRaises(ValueError):
            KinematicsCfg(device_cfg={}, tool_frames=["a"], kinematics_config=None)
        with self.assertRaises(ValueError):
            KinematicsCfg(
                device_cfg=DeviceCfg(), tool_frames=[], kinematics_config=None
            )
        valid = KinematicsCfg.from_robot_yaml_file("franka.yml")
        with self.assertRaises(ValueError):
            KinematicsCfg(
                device_cfg=DeviceCfg(),
                tool_frames=["panda_hand"],
                kinematics_config=None,
            )
        self.assertEqual(valid.dof, 7)

    def test_joint_limits_error_without_assets(self) -> None:
        loader = KinematicsLoaderCfg(
            base_link="panda_link0",
            tool_frames=["panda_hand"],
            urdf_path="missing/missing.urdf",
            cspace={
                "joint_names": ["panda_joint1"],
                "default_joint_position": [0.0],
            },
        )
        cfg = KinematicsCfg.from_config(loader)
        with self.assertRaises(FileNotFoundError):
            cfg.get_joint_limits()


class IKSolverCfgTests(unittest.TestCase):
    def test_create_defaults(self) -> None:
        cfg = InverseKinematicsCfg.create(robot="franka.yml")
        self.assertIsInstance(cfg, IKSolverCfg)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertTrue(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 123)
        self.assertFalse(cfg.store_debug)
        self.assertIsNone(cfg.scene_collision_cfg)
        self.assertEqual(cfg.max_batch_size, 1)
        self.assertFalse(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 1)
        self.assertEqual(cfg.num_seeds, 32)
        _assert_close(self, cfg.position_tolerance, 0.005)
        _assert_close(self, cfg.orientation_tolerance, 0.05)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.0025)
        _assert_close(self, cfg.non_terminal_tool_pose_weight_factor, 0.0)
        self.assertTrue(cfg.success_requires_convergence)
        self.assertIsNone(cfg.override_iters_for_multi_link_ik)
        self.assertTrue(cfg.use_lm_seed)
        self.assertTrue(cfg.exit_early)
        _assert_close(self, cfg.exit_early_batch_success_threshold, 1.0)
        self.assertIsNone(cfg.optimization_dt)
        _assert_close(self, cfg.seed_position_weight, 1.0)
        _assert_close(self, cfg.seed_orientation_weight, 1.0)
        _assert_close(self, cfg.seed_velocity_weight, 0.0)
        _assert_close(self, cfg.seed_acceleration_weight, 0.0)
        self.assertEqual(cfg.seed_solver_num_seeds, 32)
        self.assertTrue(cfg.self_collision_check)
        _assert_close(self, cfg.position_rank_weight, 200.0)
        _assert_close(self, cfg.orientation_rank_weight, 20.0)
        _assert_close(self, cfg.cspace_rank_weight, 1.0)
        self.assertEqual(cfg.robot_config.kinematics.dof, 7)
        self.assertEqual(cfg.robot_config.kinematics.tool_frames, ["panda_hand"])
        self.assertEqual(
            [(opt.solver_name, opt.num_iters) for opt in cfg.optimizer_configs],
            [("mppi", 4), ("lbfgs", 80)],
        )
        self.assertEqual(len(cfg.optimizer_rollout_configs), 2)
        for rollout in cfg.optimizer_rollout_configs:
            self.assertIs(rollout.transition_model_cfg, cfg.core_cfg.transition_model_cfg)
            self.assertIs(rollout.robot_config, cfg.robot_config)
        metrics_tm = cfg.metrics_rollout_config.transition_model_cfg
        self.assertEqual(metrics_tm.control_space, ControlSpace.POSITION)
        self.assertEqual(metrics_tm.native_horizon, 1)
        self.assertIsNone(cfg.core_cfg.collision_cache)

    def test_create_parameter_mapping(self) -> None:
        robot_data = _franka_dict()
        transition = _load_task("ik/transition_ik.yml")
        metrics = _load_task("metrics_base.yml")
        optimizer = _load_task("ik/lbfgs_ik.yml")
        scene = _load_scene("collision_table.yml")
        cfg = IKSolverCfg.create(
            robot=robot_data,
            optimizer_configs=[optimizer],
            metrics_rollout=metrics,
            transition_model=transition,
            scene_model=scene,
            collision_cache={"cuboid": 4, "mesh": 1},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="metal"),
            num_seeds=7,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=7,
            optimizer_collision_activation_distance=0.01,
            store_debug=False,
            override_optimizer_num_iters={"lbfgs": 160},
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            override_iters_for_multi_link_ik=5,
            optimization_dt=0.02,
            load_collision_spheres=False,
            velocity_regularization_weight=2.5,
            acceleration_regularization_weight=3.5,
            success_requires_convergence=False,
            seed_position_weight=2.0,
            seed_orientation_weight=3.0,
            seed_velocity_weight=0.4,
            seed_acceleration_weight=0.5,
            seed_solver_num_seeds=11,
            max_batch_size=4,
            multi_env=True,
            max_goalset=3,
            position_rank_weight=5.0,
            orientation_rank_weight=0.5,
            cspace_rank_weight=0.25,
        )
        self.assertEqual(cfg.device_cfg.device, "metal")
        self.assertFalse(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 7)
        self.assertFalse(cfg.store_debug)
        self.assertEqual(cfg.num_seeds, 7)
        _assert_close(self, cfg.position_tolerance, 0.01)
        _assert_close(self, cfg.orientation_tolerance, 0.1)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.01)
        self.assertFalse(cfg.self_collision_check)
        self.assertEqual(cfg.override_iters_for_multi_link_ik, 5)
        _assert_close(self, cfg.optimization_dt, 0.02)
        self.assertFalse(cfg.success_requires_convergence)
        _assert_close(self, cfg.seed_position_weight, 2.0)
        _assert_close(self, cfg.seed_orientation_weight, 3.0)
        _assert_close(self, cfg.seed_velocity_weight, 0.4)
        _assert_close(self, cfg.seed_acceleration_weight, 0.5)
        self.assertEqual(cfg.seed_solver_num_seeds, 11)
        self.assertEqual(cfg.max_batch_size, 4)
        self.assertTrue(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 3)
        _assert_close(self, cfg.position_rank_weight, 5.0)
        _assert_close(self, cfg.orientation_rank_weight, 0.5)
        _assert_close(self, cfg.cspace_rank_weight, 0.25)
        self.assertEqual(cfg.optimizer_configs[0].num_iters, 160)
        generator = cfg.robot_config.kinematics.generator_config
        self.assertEqual(generator.num_envs, 4)
        self.assertFalse(generator.load_collision_spheres)
        self.assertIsNone(generator.collision_spheres)
        self.assertEqual(generator.collision_link_names, [])
        self.assertIsNone(generator.extra_collision_spheres)
        self.assertEqual(cfg.scene_collision_cfg.cache, {"cuboid": 4, "mesh": 1})
        self.assertEqual(cfg.scene_collision_cfg.scene_model, scene)
        for rollout in cfg.optimizer_rollout_configs:
            self.assertEqual(
                rollout.data["cost_cfg"]["cspace_cfg"][
                    "squared_l2_regularization_weight"
                ],
                [2.5, 3.5],
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["scene_collision_cfg"][
                    "activation_distance"
                ],
                0.01,
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["self_collision_cfg"]["weight"], 0.0
            )
        self.assertEqual(
            cfg.metrics_rollout_config.data["constraint_cfg"]["self_collision_cfg"][
                "weight"
            ],
            0.0,
        )

    def test_create_accepts_robot_variants_and_computes_rank_weights(self) -> None:
        absolute = str(content.get_robot_path("franka.yml"))
        for robot in ("franka.yml", absolute, _franka_dict(), RobotCfg.create(_franka_dict())):
            cfg = IKSolverCfg.create(
                robot=robot, position_tolerance=0.01, orientation_tolerance=0.1
            )
            _assert_close(self, cfg.position_rank_weight, 100.0)
            _assert_close(self, cfg.orientation_rank_weight, 10.0)
        cfg = IKSolverCfg.create(
            robot="franka.yml",
            position_rank_weight=0.0,
            orientation_rank_weight=0.0,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
        )
        _assert_close(self, cfg.position_rank_weight, 0.0)
        _assert_close(self, cfg.orientation_rank_weight, 0.0)
        self.assertEqual(cfg.seed_solver_num_seeds, 32)

    def test_create_rejects_invalid_and_unsupported_inputs(self) -> None:
        invalid_values = [
            {"position_tolerance": 0.0},
            {"position_tolerance": -0.1},
            {"position_tolerance": float("nan")},
            {"orientation_tolerance": 0.0},
            {"orientation_tolerance": float("inf")},
            {"num_seeds": 0},
            {"num_seeds": True},
            {"max_batch_size": 0},
            {"max_goalset": 0},
            {"self_collision_check": 1},
            {"use_cuda_graph": "false"},
            {"random_seed": -1},
            {"optimizer_collision_activation_distance": -0.1},
            {"override_iters_for_multi_link_ik": 0},
            {"optimization_dt": 0.0},
            {"seed_position_weight": -1.0},
            {"seed_orientation_weight": float("nan")},
            {"seed_velocity_weight": -0.5},
            {"seed_acceleration_weight": float("inf")},
            {"seed_solver_num_seeds": 0},
            {"position_rank_weight": -1.0},
            {"orientation_rank_weight": float("nan")},
            {"cspace_rank_weight": -0.1},
            {"velocity_regularization_weight": -1.0},
            {"acceleration_regularization_weight": float("nan")},
            {"device_cfg": {}, "self_collision_check": True},
            {"collision_cache": {"cuboid": -1}},
            {"collision_cache": "cuboid"},
            {"scene_model": 5},
            {"optimizer_configs": []},
            {"optimizer_configs": "ik/lbfgs_ik.yml"},
            {"override_optimizer_num_iters": {"lbfgs": 90}},
            {"override_optimizer_num_iters": {"lbfgs": 0}},
            {"override_optimizer_num_iters": {"unknown": 5}},
            {"override_optimizer_num_iters": []},
            {"metrics_rollout": {"no_rollout": {}}},
            {"transition_model": {"no_transition": {}}},
            {"optimizer_configs": [{"optimizer": {}, "rollout": {}}]},
            {"optimizer_configs": [{"optimizer": {"solver_type": "lbfgs"}}]},
            {"transition_model": {"transition_model_cfg": {"control_space": "BOGUS"}}},
        ]
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError, FileNotFoundError)):
                    IKSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(NotImplementedError):
            IKSolverCfg.create(robot="franka.yml", store_debug=True)
        class CustomTransition(RobotStateTransitionCfg):
            pass
        class CustomCost(RobotCostManagerCfg):
            pass
        for kwargs in (
            {"transition_model_config_instance_type": CustomTransition},
            {"transition_model_config_instance_type": object},
            {"cost_manager_config_instance_type": CustomCost},
            {"cost_manager_config_instance_type": object},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError):
                    IKSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(TypeError):
            IKSolverCfg.create(robot="franka.yml", unknown_parameter=1)
        with self.assertRaises(TypeError):
            IKSolverCfg.create()
        with self.assertRaises(FileNotFoundError):
            IKSolverCfg.create(robot="unknown_robot.yml")
        with self.assertRaises(ValueError):
            IKSolverCfg.create(robot={"bad": 1})
        with self.assertRaises(ValueError):
            IKSolverCfg.create(robot=123)
        with self.assertRaises(FileNotFoundError):
            IKSolverCfg.create(robot="franka.yml", scene_model="missing_scene.yml")
        with self.assertRaises(FileNotFoundError):
            IKSolverCfg.create(robot="franka.yml", optimizer_configs=["missing.yml"])

    def test_create_supports_scene_model_file_and_override_paths(self) -> None:
        cfg = IKSolverCfg.create(
            robot="franka.yml",
            scene_model="collision_table.yml",
            optimizer_configs=[
                str(content.get_task_configs_path() / "ik/lbfgs_ik.yml")
            ],
            metrics_rollout=str(content.get_task_configs_path() / "metrics_base.yml"),
            transition_model=str(
                content.get_task_configs_path() / "ik/transition_ik.yml"
            ),
        )
        self.assertIsNotNone(cfg.scene_collision_cfg)
        self.assertIn("cuboid", cfg.scene_collision_cfg.scene_model)
        self.assertEqual(len(cfg.optimizer_configs), 1)
        self.assertEqual(cfg.optimizer_configs[0].solver_name, "lbfgs")


class TrajOptSolverCfgTests(unittest.TestCase):
    def test_create_defaults(self) -> None:
        cfg = TrajectoryOptimizerCfg.create(robot="franka.yml")
        self.assertIsInstance(cfg, TrajOptSolverCfg)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertTrue(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 123)
        self.assertFalse(cfg.store_debug)
        self.assertIsNone(cfg.scene_collision_cfg)
        self.assertEqual(cfg.max_batch_size, 1)
        self.assertFalse(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 1)
        self.assertEqual(cfg.num_seeds, 4)
        _assert_close(self, cfg.position_tolerance, 0.005)
        _assert_close(self, cfg.orientation_tolerance, 0.05)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.0025)
        _assert_close(self, cfg.non_terminal_tool_pose_weight_factor, 0.0)
        self.assertTrue(cfg.self_collision_check)
        _assert_close(self, cfg.minimum_trajectory_dt, 0.002)
        _assert_close(self, cfg.maximum_trajectory_dt, 0.2)
        _assert_close(self, cfg.interpolation_dt, 0.025)
        self.assertEqual(cfg.interpolation_type, TrajInterpolationType.BSPLINE_KNOTS_CUDA)
        self.assertEqual(cfg.interpolation_buffer_size, 1024)
        self.assertTrue(cfg.enable_timeopt)
        self.assertTrue(cfg.enable_inverse_dynamics)
        self.assertEqual(cfg.initial_max_iters, 100)
        self.assertEqual(cfg.initial_check_interval, 50)
        self.assertEqual(cfg.spline_layout.num_knots, 16)
        self.assertEqual(cfg.spline_layout.control_space, ControlSpace.BSPLINE_3)
        self.assertEqual(cfg.num_knots, 16)
        self.assertEqual(cfg.native_horizon, 81)
        self.assertEqual(cfg.minimum_interpolation_buffer_size, 661)
        self.assertEqual(len(cfg.optimizer_configs), 1)
        self.assertEqual(cfg.optimizer_configs[0].solver_name, "lbfgs")
        self.assertEqual(cfg.optimizer_configs[0].num_iters, 50)
        self.assertTrue(cfg.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics)

    def test_create_parameter_mapping(self) -> None:
        robot_data = _franka_dict()
        optimizer = _load_task("trajopt/lbfgs_bspline_trajopt.yml")
        metrics = _load_task("metrics_base.yml")
        transition = _load_task("trajopt/transition_bspline_trajopt.yml")
        scene = _load_scene("collision_table.yml")
        cfg = TrajOptSolverCfg.create(
            robot=robot_data,
            optimizer_configs=[optimizer],
            metrics_rollout=metrics,
            transition_model=transition,
            scene_model=scene,
            collision_cache={"cuboid": 2},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="wgpu"),
            num_seeds=2,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=9,
            optimizer_collision_activation_distance=0.02,
            store_debug=False,
            minimum_trajectory_dt=0.001,
            maximum_trajectory_dt=0.3,
            load_collision_spheres=False,
            override_optimizer_num_iters={"lbfgs": 150},
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            max_batch_size=2,
            multi_env=True,
            max_goalset=2,
            interpolation_dt=0.05,
            interpolation_buffer_size=2048,
            enable_timeopt=False,
            initial_max_iters=None,
            initial_check_interval=10,
            num_knots=20,
            enable_inverse_dynamics=False,
        )
        self.assertEqual(cfg.device_cfg.device, "wgpu")
        self.assertFalse(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 9)
        self.assertFalse(cfg.store_debug)
        self.assertEqual(cfg.num_seeds, 2)
        _assert_close(self, cfg.position_tolerance, 0.01)
        _assert_close(self, cfg.orientation_tolerance, 0.1)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.02)
        self.assertFalse(cfg.self_collision_check)
        _assert_close(self, cfg.minimum_trajectory_dt, 0.001)
        _assert_close(self, cfg.maximum_trajectory_dt, 0.3)
        _assert_close(self, cfg.interpolation_dt, 0.05)
        self.assertEqual(cfg.interpolation_buffer_size, 2048)
        self.assertFalse(cfg.enable_timeopt)
        self.assertFalse(cfg.enable_inverse_dynamics)
        self.assertEqual(cfg.initial_max_iters, 150)
        self.assertEqual(cfg.initial_check_interval, 10)
        self.assertEqual(cfg.num_knots, 20)
        self.assertEqual(cfg.native_horizon, 97)
        self.assertEqual(cfg.max_batch_size, 2)
        self.assertTrue(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 2)
        self.assertEqual(cfg.optimizer_configs[0].num_iters, 150)
        self.assertEqual(cfg.robot_config.kinematics.generator_config.num_envs, 2)
        self.assertFalse(cfg.robot_config.kinematics.generator_config.load_collision_spheres)
        self.assertFalse(
            cfg.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
        )
        for rollout in cfg.optimizer_rollout_configs:
            self.assertFalse(rollout.transition_model_cfg.compute_inverse_dynamics)
            self.assertEqual(
                rollout.data["constraint_cfg"]["scene_collision_cfg"][
                    "activation_distance"
                ],
                0.02,
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["self_collision_cfg"]["weight"], 0.0
            )
        self.assertEqual(cfg.scene_collision_cfg.cache, {"cuboid": 2})
        self.assertEqual(cfg.scene_collision_cfg.scene_model, scene)

    def test_create_transition_variants_and_buffer(self) -> None:
        position_transition = _load_task("ik/transition_ik.yml")
        cfg_pos = TrajOptSolverCfg.create(
            robot="franka.yml", transition_model=position_transition
        )
        self.assertEqual(cfg_pos.interpolation_type, TrajInterpolationType.LINEAR_CUDA)
        self.assertEqual(cfg_pos.native_horizon, 1)
        self.assertEqual(cfg_pos.minimum_interpolation_buffer_size, 1)
        self.assertEqual(cfg_pos.interpolation_buffer_size, 1024)
        cfg_seed = TrajOptSolverCfg.create(
            robot="franka.yml",
            override_optimizer_num_iters={"lbfgs": 100},
            initial_max_iters=None,
        )
        self.assertEqual(cfg_seed.initial_max_iters, 100)
        cfg_explicit = TrajOptSolverCfg.create(
            robot="franka.yml",
            override_optimizer_num_iters={"lbfgs": 150},
            initial_max_iters=75,
        )
        self.assertEqual(cfg_explicit.initial_max_iters, 75)
        self.assertEqual(cfg_explicit.optimizer_configs[0].num_iters, 150)
        cfg_buffer = TrajOptSolverCfg.create(
            robot="franka.yml",
            maximum_trajectory_dt=0.5,
            interpolation_dt=0.01,
        )
        expected = max(
            1024, cfg_buffer.spline_layout.dense_horizon(0.5, 0.01)
        )
        self.assertEqual(cfg_buffer.interpolation_buffer_size, expected)
        cfg_scene = TrajOptSolverCfg.create(
            robot="franka.yml", scene_model="collision_table.yml"
        )
        self.assertIn("cuboid", cfg_scene.scene_collision_cfg.scene_model)

    def test_create_rejects_invalid_and_unsupported_inputs(self) -> None:
        invalid_values = [
            {"interpolation_dt": 0.0},
            {"interpolation_dt": -0.1},
            {"interpolation_dt": float("nan")},
            {"interpolation_buffer_size": 0},
            {"interpolation_buffer_size": -5},
            {"minimum_trajectory_dt": 0.0},
            {"maximum_trajectory_dt": 0.0},
            {"minimum_trajectory_dt": 0.3, "maximum_trajectory_dt": 0.2},
            {"initial_check_interval": 0},
            {"initial_max_iters": 0},
            {"initial_max_iters": True},
            {"num_knots": 11},
            {"num_knots": 1025},
            {"num_knots": True},
            {"num_knots": 20, "transition_model": _load_task("ik/transition_ik.yml")},
            {"num_seeds": 0},
            {"position_tolerance": 0.0},
            {"orientation_tolerance": float("inf")},
            {"self_collision_check": "yes"},
            {"use_cuda_graph": 0},
            {"random_seed": -1},
            {"optimizer_collision_activation_distance": -0.01},
            {"max_batch_size": 0},
            {"max_goalset": 0},
            {"device_cfg": {}},
            {"collision_cache": {"cuboid": -1}},
            {"scene_model": 5},
            {"optimizer_configs": []},
            {"override_optimizer_num_iters": {"lbfgs": 90}},
            {"override_optimizer_num_iters": []},
            {"transition_model": {"transition_model_cfg": {"control_space": "BOGUS"}}},
            {
                "transition_model": {
                    "transition_model_cfg": {
                        "control_space": "BSPLINE_3",
                        "dt_traj_params": {
                            "base_dt": 0.1,
                            "base_ratio": 1.0,
                            "max_dt": 0.1,
                        },
                        "n_knots": 8,
                        "interpolation_steps": 4,
                    }
                }
            },
            {
                "transition_model": {
                    "transition_model_cfg": {
                        "control_space": "BSPLINE_3",
                        "dt_traj_params": {
                            "base_dt": 0.1,
                            "base_ratio": 1.0,
                            "max_dt": 0.1,
                        },
                        "n_knots": 16,
                        "interpolation_steps": 4,
                        "teleport_mode": True,
                    }
                }
            },
        ]
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError, FileNotFoundError)):
                    TrajOptSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(NotImplementedError):
            TrajOptSolverCfg.create(robot="franka.yml", store_debug=True)
        class CustomTransition(RobotStateTransitionCfg):
            pass
        class CustomCost(RobotCostManagerCfg):
            pass
        for kwargs in (
            {"transition_model_config_instance_type": CustomTransition},
            {"transition_model_config_instance_type": object},
            {"cost_manager_config_instance_type": CustomCost},
            {"cost_manager_config_instance_type": object},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError):
                    TrajOptSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(TypeError):
            TrajOptSolverCfg.create(robot="franka.yml", unknown_parameter=1)
        with self.assertRaises(TypeError):
            TrajOptSolverCfg.create()
        with self.assertRaises(FileNotFoundError):
            TrajOptSolverCfg.create(robot="unknown_robot.yml")
        with self.assertRaises(ValueError):
            TrajOptSolverCfg.create(robot={"bad": 1})

    def test_direct_dataclass_field_overrides(self) -> None:
        cfg = TrajOptSolverCfg.create(robot="franka.yml")
        replaced = dataclasses.replace(
            cfg,
            non_terminal_tool_pose_weight_factor=0.25,
            interpolation_type=TrajInterpolationType.LINEAR_CUDA,
        )
        _assert_close(self, replaced.non_terminal_tool_pose_weight_factor, 0.25)
        self.assertEqual(
            replaced.interpolation_type, TrajInterpolationType.LINEAR_CUDA
        )
        ik_cfg = IKSolverCfg.create(robot="franka.yml")
        ik_replaced = dataclasses.replace(
            ik_cfg,
            non_terminal_tool_pose_weight_factor=0.5,
            use_lm_seed=False,
            exit_early=False,
            exit_early_batch_success_threshold=0.5,
        )
        _assert_close(self, ik_replaced.non_terminal_tool_pose_weight_factor, 0.5)
        self.assertFalse(ik_replaced.use_lm_seed)
        self.assertFalse(ik_replaced.exit_early)
        _assert_close(self, ik_replaced.exit_early_batch_success_threshold, 0.5)


class IsolationTests(unittest.TestCase):
    def test_robot_resolution_happens_at_call_time(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "copied_franka.yml"
            target.write_bytes(content.get_robot_path("franka.yml").read_bytes())
            with mock.patch.object(
                kinematics_module, "get_robot_path", return_value=target
            ) as resolver:
                cfg = IKSolverCfg.create(robot="copied_franka.yml")
                resolver.assert_called_once_with("copied_franka.yml")
                self.assertEqual(cfg.robot_config.config_path, str(target))
                self.assertEqual(cfg.robot_config.kinematics.tool_frames, ["panda_hand"])

    def test_import_and_create_do_not_import_torch_or_yaml(self) -> None:
        script = """
import sys, os
os.environ.pop('CUROBO_CONTENT_ROOT', None)
from curobo_py import inverse_kinematics, kinematics, trajectory_optimizer
ik = inverse_kinematics.IKSolverCfg.create(robot='franka.yml')
traj = trajectory_optimizer.TrajOptSolverCfg.create(robot='franka.yml')
kin = kinematics.KinematicsCfg.from_robot_yaml_file('franka.yml')
assert ik.robot_config.kinematics.dof == 7
assert traj.num_knots == 16
assert kin.tool_frames == ['panda_hand']
assert 'torch' not in sys.modules, 'torch imported'
assert 'yaml' not in sys.modules, 'yaml imported'
print('NO_TORCH_OR_YAML_OK')
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("NO_TORCH_OR_YAML_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
