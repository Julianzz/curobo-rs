# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.kinematics."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import struct
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np

from curobo_py import kinematics as kinematics_module
from curobo_py.kinematics import (
    JointLimits,
    Kinematics,
    KinematicsCfg,
    KinematicsParams,
    KinematicsState,
)
from curobo_py.types import DeviceCfg, JointState

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
GOLDEN_FIXTURE = REPO_ROOT / "rust" / "fixtures" / "golden" / "franka" / "fk_jacobian.safetensors"


def _literal_matches(value: Any, python_type: str) -> bool:
    if python_type == "NoneType":
        return value is None
    if python_type == "bool":
        return isinstance(value, bool)
    if python_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if python_type == "float":
        return isinstance(value, float)
    if python_type == "str":
        return isinstance(value, str)
    if python_type == "list":
        return isinstance(value, list)
    if python_type == "tuple":
        return isinstance(value, tuple)
    if python_type == "dict":
        return isinstance(value, dict)
    return True


def _assert_parameter_list(
    test: unittest.TestCase,
    label: str,
    function: Any,
    expected: list[dict[str, Any]],
    implicit: str | None,
) -> None:
    actual = list(inspect.signature(function).parameters.values())
    if implicit:
        test.assertEqual(actual[0].name, implicit, label)
        actual = actual[1:]
    test.assertEqual([param.name for param in actual], [item["name"] for item in expected], label)
    for expected_param, actual_param in zip(expected, actual):
        name = f"{label}.{expected_param['name']}"
        test.assertEqual(actual_param.kind.name, expected_param["kind"], name)
        if not expected_param["has_default"]:
            test.assertIs(actual_param.default, inspect.Parameter.empty, name)
            continue
        default_desc = expected_param["default"]
        if default_desc and default_desc.get("kind") == "literal":
            test.assertTrue(
                _literal_matches(actual_param.default, default_desc["python_type"]),
                name,
            )
            test.assertEqual(actual_param.default, default_desc["value"], name)


def _load_safetensors(path: Path) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    header_length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_length].decode("utf-8"))
    data = raw[8 + header_length :]
    tensors: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise AssertionError(f"fixture tensor {name} has unexpected dtype {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = (
            np.frombuffer(data[start:end], dtype="<f4")
            .astype(np.float32)
            .reshape(tuple(info["shape"]))
        )
    return tensors


class _ContentTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._previous_content_root = os.environ.get("CUROBO_CONTENT_ROOT")
        os.environ["CUROBO_CONTENT_ROOT"] = str(CONTENT_ROOT)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_content_root is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = cls._previous_content_root


class T1SurfaceTests(unittest.TestCase):
    def test_module_all_and_members_match_t1(self) -> None:
        surface_module = SURFACE["modules"]["curobo.kinematics"]
        self.assertEqual(list(kinematics_module.__all__), surface_module["all"])
        for public_name in surface_module["all"]:
            record = SURFACE["symbols"][f"curobo.kinematics.{public_name}"]
            cls = getattr(kinematics_module, public_name)
            self.assertEqual(cls.__name__, record["class_name"])
            self.assertEqual(dataclasses.is_dataclass(cls), bool(record["is_dataclass"]))
            if "constructor" in record:
                constructor = record["constructor"]
                if constructor.get("signature"):
                    implicit = constructor.get("implicit_parameter")
                    if dataclasses.is_dataclass(cls) and implicit is None:
                        implicit = "self"
                    _assert_parameter_list(
                        self,
                        f"{public_name}.__init__",
                        cls.__init__,
                        constructor["parameters"],
                        implicit,
                    )
            dataclass_fields = (
                {field.name for field in dataclasses.fields(cls)}
                if dataclasses.is_dataclass(cls)
                else set()
            )
            init_names: set[str] = set()
            for value in cls.__dict__.values():
                if inspect.isfunction(value):
                    init_names.update(value.__code__.co_names)
            for member_name, member in record["members"].items():
                kind = member["kind"]
                if kind == "attribute":
                    self.assertTrue(
                        member_name in dataclass_fields or member_name in init_names,
                        f"{public_name}.{member_name}",
                    )
                    continue
                raw = inspect.getattr_static(cls, member_name)
                if kind == "property":
                    self.assertIsInstance(raw, property, member_name)
                    _assert_parameter_list(
                        self,
                        f"{public_name}.{member_name}",
                        raw.fget,
                        member["parameters"],
                        member.get("implicit_parameter"),
                    )
                    continue
                self.assertIn(kind, ("method", "staticmethod"))
                self.assertEqual(
                    kind == "staticmethod", isinstance(raw, staticmethod), member_name
                )
                function = raw.__func__ if isinstance(raw, staticmethod) else raw
                _assert_parameter_list(
                    self,
                    f"{public_name}.{member_name}",
                    function,
                    member["parameters"],
                    member.get("implicit_parameter"),
                )


class KinematicsTests(_ContentTestCase):
    def _franka_cfg(self, **kwargs: Any) -> KinematicsCfg:
        return KinematicsCfg.from_robot_yaml_file("franka.yml", **kwargs)

    def test_metadata_and_model_properties(self) -> None:
        cfg = self._franka_cfg()
        kin = Kinematics(cfg, compute_jacobian=True, compute_spheres=True)
        active_names = [f"panda_joint{index}" for index in range(1, 8)]
        self.assertEqual(kin.tool_frames, ["panda_hand"])
        self.assertEqual(kin.joint_names, active_names)
        self.assertEqual(kin.get_dof(), 7)
        self.assertEqual(kin.dof, 7)
        self.assertEqual(kin.base_link, "panda_link0")
        self.assertIs(kin.config, cfg)
        self.assertIs(kin.device_cfg, cfg.device_cfg)
        self.assertIsInstance(kin.device_cfg, DeviceCfg)
        self.assertTrue(kin.compute_jacobian)
        self.assertTrue(kin.compute_spheres)
        self.assertFalse(kin.compute_com)
        self.assertIs(kin.kinematics_config, cfg.kinematics_config)
        self.assertEqual(
            kin.all_articulated_joint_names,
            active_names + ["panda_finger_joint1", "panda_finger_joint2"],
        )
        self.assertGreater(kin.total_spheres, 0)
        self.assertEqual(kin.robot_spheres.shape, (kin.total_spheres, 4))
        self.assertEqual(kin.robot_spheres.dtype, np.float32)
        self.assertEqual(cfg.kinematics_config.total_spheres, kin.total_spheres)
        self.assertIn("panda_hand", cfg.kinematics_config.link_name_to_idx_map)
        self.assertEqual(
            kin.default_joint_position.shape, (7,)
        )
        self.assertEqual(kin.default_joint_position.dtype, np.float32)
        default_state = kin.default_joint_state
        self.assertEqual(default_state.joint_names, active_names)
        np.testing.assert_allclose(
            default_state.position, kin.default_joint_position, atol=1e-7
        )
        locked = kin.lock_jointstate
        self.assertIsInstance(locked, JointState)
        self.assertEqual(
            locked.joint_names, ["panda_finger_joint1", "panda_finger_joint2"]
        )
        np.testing.assert_allclose(locked.position, np.float32([0.04, 0.04]), atol=1e-6)
        limits = kin.get_joint_limits()
        self.assertIsInstance(limits, JointLimits)
        self.assertEqual(limits.position.shape, (2, 7))
        self.assertIs(limits, cfg.get_joint_limits())
        self_collision = kin.get_self_collision_config()
        self.assertIs(self_collision, cfg.self_collision_config)
        self.assertEqual(self_collision.num_spheres, kin.total_spheres)
        self.assertEqual(self_collision.sphere_padding.shape, (kin.total_spheres,))
        self.assertEqual(self_collision.collision_pairs.shape[1], 2)
        with self.assertRaises(NotImplementedError):
            Kinematics(cfg, compute_com=True)

    def test_compute_kinematics_shapes_and_wxyz(self) -> None:
        kin = Kinematics(self._franka_cfg(), compute_jacobian=True)
        state = kin.compute_kinematics(kin.default_joint_state)
        self.assertIsInstance(state, KinematicsState)
        self.assertEqual(state.tool_poses.tool_frames, ["panda_hand"])
        self.assertEqual(tuple(state.tool_poses.position.shape), (1, 1, 1, 3))
        self.assertEqual(tuple(state.tool_poses.quaternion.shape), (1, 1, 1, 4))
        self.assertEqual(tuple(state.tool_jacobians.shape), (1, 1, 1, 6, 7))
        self.assertEqual(tuple(state.robot_spheres.shape), (1, 1, kin.total_spheres, 4))
        self.assertEqual(state.tool_poses.position.dtype, np.float32)
        self.assertEqual(state.tool_jacobians.dtype, np.float32)
        self.assertEqual(state.robot_spheres.dtype, np.float32)
        norm = np.linalg.norm(state.tool_poses.quaternion, axis=-1)
        np.testing.assert_allclose(norm, np.ones_like(norm), atol=1e-6)
        self.assertIs(state.get_link_spheres(), state.robot_spheres)
        self.assertEqual(state.tool_frames, ["panda_hand"])
        self.assertIsNone(state.robot_com)
        self.assertIsNone(state.robot_collision_geometry)
        self.assertEqual(len(state), 1)
        cloned = state.clone()
        self.assertIsNot(cloned.robot_spheres, state.robot_spheres)
        np.testing.assert_allclose(cloned.robot_spheres, state.robot_spheres)
        detached = state.detach()
        np.testing.assert_allclose(detached.tool_jacobians, state.tool_jacobians)
        first = state[0]
        self.assertIsInstance(first, KinematicsState)

        grid = np.stack(
            [
                np.stack([kin.default_joint_position, np.zeros(7, dtype=np.float32)]),
                np.stack([np.full(7, 0.1, dtype=np.float32), kin.default_joint_position]),
            ]
        )
        grid_state = kin.compute_kinematics(
            JointState.from_position(grid, joint_names=kin.joint_names)
        )
        self.assertEqual(tuple(grid_state.tool_poses.position.shape), (2, 2, 1, 3))
        self.assertEqual(tuple(grid_state.tool_poses.quaternion.shape), (2, 2, 1, 4))
        self.assertEqual(tuple(grid_state.tool_jacobians.shape), (2, 2, 1, 6, 7))
        self.assertEqual(
            tuple(grid_state.robot_spheres.shape), (2, 2, kin.total_spheres, 4)
        )
        self.assertEqual(len(grid_state), 2)
        norms = np.linalg.norm(grid_state.tool_poses.quaternion, axis=-1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-6)

        default_only = Kinematics(self._franka_cfg())
        simple_state = default_only.compute_kinematics(default_only.default_joint_state)
        self.assertIsNone(simple_state.tool_jacobians)
        no_spheres = Kinematics(self._franka_cfg(), compute_spheres=False)
        self.assertIsNone(no_spheres.compute_kinematics(no_spheres.default_joint_state).robot_spheres)

    def test_multi_link_poses_and_reorder_by_names(self) -> None:
        frames = ["panda_hand", "panda_link7", "panda_link6"]
        kin = Kinematics(self._franka_cfg(tool_frames=frames), compute_jacobian=True)
        self.assertEqual(kin.tool_frames, frames)
        q = np.stack(
            [kin.default_joint_position, np.zeros(7, dtype=np.float32)]
        ).astype(np.float32)
        state = kin.compute_kinematics(
            JointState.from_position(q, joint_names=kin.joint_names)
        )
        self.assertEqual(tuple(state.tool_poses.position.shape), (2, 1, 3, 3))
        self.assertEqual(tuple(state.tool_poses.quaternion.shape), (2, 1, 3, 4))
        self.assertEqual(tuple(state.tool_jacobians.shape), (2, 1, 3, 6, 7))
        self.assertFalse(
            np.allclose(state.tool_poses.position[0, 0, 0], state.tool_poses.position[0, 0, 1])
        )
        self.assertFalse(
            np.allclose(state.tool_poses.position[0, 0, 1], state.tool_poses.position[0, 0, 2])
        )

        ordered = state.tool_poses.reorder_links(["panda_link6", "panda_hand"])
        self.assertEqual(ordered.tool_frames, ["panda_link6", "panda_hand"])
        np.testing.assert_allclose(
            ordered.position[:, :, 0, :], state.tool_poses.position[:, :, 2, :]
        )
        np.testing.assert_allclose(
            ordered.quaternion[:, :, 1, :], state.tool_poses.quaternion[:, :, 0, :]
        )

        poses = kin.get_link_poses(q, ["panda_link6", "panda_hand"])
        self.assertEqual(tuple(poses.position.shape), (2, 2, 3))
        self.assertEqual(tuple(poses.quaternion.shape), (2, 2, 4))
        np.testing.assert_allclose(poses.position[:, 0, :], state.tool_poses.position[:, 0, 2, :])
        np.testing.assert_allclose(poses.position[:, 1, :], state.tool_poses.position[:, 0, 0, :])

        permuted_q = q[:, ::-1].copy()
        permuted_names = list(reversed(kin.joint_names))
        permuted = JointState.from_position(permuted_q, joint_names=permuted_names)
        with self.assertRaises(ValueError):
            kin.compute_kinematics(permuted)
        reordered = permuted.reorder(kin.joint_names)
        np.testing.assert_allclose(reordered.position, q)
        reordered_state = kin.compute_kinematics(reordered)
        np.testing.assert_allclose(
            reordered_state.tool_poses.position, state.tool_poses.position, atol=1e-6
        )

    def test_link_transforms_and_robot_spheres(self) -> None:
        kin = Kinematics(self._franka_cfg(tool_frames=["panda_hand", "panda_link7"]))
        all_transforms = kin.get_all_link_transforms()
        link_names = list(kin.kinematics_config.link_name_to_idx_map)
        self.assertEqual(tuple(all_transforms.position.shape), (len(link_names), 3))
        self.assertEqual(tuple(all_transforms.quaternion.shape), (len(link_names), 4))
        hand_index = kin.kinematics_config.link_name_to_idx_map["panda_hand"]
        single = kin.get_link_transform("panda_hand")
        self.assertEqual(tuple(single.position.shape), (1, 3))
        self.assertEqual(tuple(single.quaternion.shape), (1, 4))
        np.testing.assert_allclose(single.position[0], all_transforms.position[hand_index])
        np.testing.assert_allclose(
            single.quaternion[0], all_transforms.quaternion[hand_index]
        )
        base_index = kin.kinematics_config.link_name_to_idx_map["panda_link0"]
        np.testing.assert_allclose(
            all_transforms.position[base_index], np.zeros(3, dtype=np.float32), atol=1e-6
        )
        with self.assertRaises(ValueError):
            kin.get_link_transform("no_such_link")
        with self.assertRaises(ValueError):
            kin.get_link_poses(np.zeros((1, 7), dtype=np.float32), ["no_such_link"])

        q = kin.default_joint_position.reshape(1, 7)
        spheres = kin.get_robot_as_spheres(q)
        self.assertEqual(len(spheres), 1)
        state = kin.compute_kinematics(
            JointState.from_position(q, joint_names=kin.joint_names)
        )
        world = state.robot_spheres[0, 0]
        valid_count = int(np.count_nonzero(world[:, 3] > 0.0))
        self.assertEqual(len(spheres[0]), valid_count)
        self.assertLess(valid_count, kin.total_spheres)
        for sphere in spheres[0]:
            self.assertTrue(sphere.name.startswith("curobo/robot_sphere_"))
            self.assertEqual(len(sphere.pose), 7)
            self.assertGreater(sphere.radius, 0.0)
        all_spheres = kin.get_robot_as_spheres(q, filter_valid=False)
        self.assertEqual(len(all_spheres[0]), kin.total_spheres)
        for index in (0, kin.total_spheres // 2, kin.total_spheres - 1):
            sphere = all_spheres[0][index]
            np.testing.assert_allclose(
                np.asarray(sphere.pose[:3], dtype=np.float32), world[index, :3], atol=1e-6
            )
            self.assertAlmostEqual(sphere.radius, float(world[index, 3]), places=6)
        with self.assertRaises(ValueError):
            kin.get_robot_as_spheres(np.zeros(7, dtype=np.float32))
        with self.assertRaises(ValueError):
            kin.get_robot_as_spheres(np.zeros((1, 6), dtype=np.float32))

    def test_full_active_and_mimic_joint_states(self) -> None:
        kin = Kinematics(self._franka_cfg())
        active = JointState.from_position(
            np.asarray([[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]], dtype=np.float32),
            joint_names=kin.joint_names,
        )
        full = kin.get_full_js(active)
        self.assertEqual(full.joint_names, kin.all_articulated_joint_names)
        self.assertEqual(tuple(full.position.shape), (1, 9))
        np.testing.assert_allclose(full.position[:, :7], active.position)
        np.testing.assert_allclose(
            full.position[:, 7:], np.full((1, 2), 0.04, dtype=np.float32), atol=1e-6
        )
        active_again = kin.get_active_js(full)
        self.assertEqual(active_again.joint_names, kin.joint_names)
        np.testing.assert_allclose(active_again.position, active.position)

        full_input = JointState.from_position(
            np.zeros((1, 9), dtype=np.float32), joint_names=kin.all_articulated_joint_names
        )
        with self.assertRaises(ValueError):
            kin.get_full_js(full_input)
        with self.assertRaises(ValueError):
            kin.get_active_js(
                JointState.from_position(
                    np.zeros((1, 3), dtype=np.float32),
                    joint_names=["panda_joint1", "panda_joint2", "panda_joint3"],
                )
            )

        self.assertIsNone(kin.get_mimic_js(active))
        kin.kinematics_config.mimic_joints = {
            "panda_joint1": [
                {
                    "joint_name": "panda_finger_joint1",
                    "joint_offset": [2.0, 0.5],
                }
            ]
        }
        mimic = kin.get_mimic_js(active)
        self.assertIsNotNone(mimic)
        self.assertEqual(mimic.joint_names, kin.joint_names + ["panda_finger_joint1"])
        np.testing.assert_allclose(
            mimic.position[:, -1], np.float32(2.0 * 0.0 + 0.5), atol=1e-6
        )
        active_shifted = JointState.from_position(
            np.asarray([[0.3, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]], dtype=np.float32),
            joint_names=kin.joint_names,
        )
        mimic_shifted = kin.get_mimic_js(active_shifted)
        np.testing.assert_allclose(mimic_shifted.position[:, -1], np.float32(1.1), atol=1e-6)

    def test_update_kinematics_config_copies_locked_values_in_place(self) -> None:
        cfg = self._franka_cfg()
        kin = Kinematics(cfg, compute_jacobian=True)
        params = kin.kinematics_config
        cspace = params.cspace
        default_array = cspace.default_joint_position
        lock_dict = params.lock_jointstate
        default_array_id = id(default_array)
        lock_dict_id = id(lock_dict)
        before = kin.compute_kinematics(kin.default_joint_state)
        transforms_before = kin.get_all_link_transforms().position.copy()
        left_index = params.link_name_to_idx_map["panda_leftfinger"]
        right_index = params.link_name_to_idx_map["panda_rightfinger"]

        updated_cfg = self._franka_cfg(
            lock_joints={"panda_finger_joint1": 0.02, "panda_finger_joint2": 0.02}
        )
        kin.update_kinematics_config(updated_cfg.kinematics_config)
        self.assertIs(kin.kinematics_config, params)
        self.assertIs(kin.kinematics_config.cspace, cspace)
        self.assertEqual(id(kin.kinematics_config.cspace.default_joint_position), default_array_id)
        self.assertEqual(id(kin.kinematics_config.lock_jointstate), lock_dict_id)
        np.testing.assert_allclose(
            kin.kinematics_config.cspace.default_joint_position, default_array
        )
        np.testing.assert_allclose(
            list(kin.kinematics_config.lock_jointstate.values()),
            [0.02, 0.02],
            atol=1e-6,
        )
        locked = kin.lock_jointstate
        np.testing.assert_allclose(locked.position, np.float32([0.02, 0.02]), atol=1e-6)
        after = kin.compute_kinematics(kin.default_joint_state)
        self.assertEqual(after.tool_poses.position.shape, before.tool_poses.position.shape)
        self.assertEqual(after.tool_jacobians.shape, before.tool_jacobians.shape)
        self.assertEqual(after.robot_spheres.shape, before.robot_spheres.shape)
        transforms_after = kin.get_all_link_transforms().position
        self.assertEqual(transforms_after.shape, transforms_before.shape)
        self.assertFalse(np.allclose(transforms_after[left_index], transforms_before[left_index]))
        self.assertFalse(np.allclose(transforms_after[right_index], transforms_before[right_index]))
        fresh = Kinematics(updated_cfg)
        np.testing.assert_allclose(
            transforms_after,
            fresh.get_all_link_transforms().position,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            kin.get_all_link_transforms().quaternion,
            fresh.get_all_link_transforms().quaternion,
            atol=1e-6,
        )

        locked_after = kin.lock_jointstate.position.copy()
        layout_change = self._franka_cfg(lock_joints={"panda_finger_joint1": 0.02})
        with self.assertRaises(ValueError):
            kin.update_kinematics_config(layout_change.kinematics_config)
        np.testing.assert_allclose(kin.lock_jointstate.position, locked_after)
        np.testing.assert_allclose(
            kin.get_all_link_transforms().position, transforms_after
        )
        with self.assertRaises(ValueError):
            kin.update_kinematics_config(object())  # type: ignore[arg-type]

    def test_invalid_inputs_raise_value_error(self) -> None:
        cfg = self._franka_cfg()
        kin = Kinematics(cfg)
        with self.assertRaises(ValueError):
            Kinematics("not-a-config")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            kin.update_batch_size(0, 1)
        with self.assertRaises(ValueError):
            kin.update_batch_size(1, 0)
        with self.assertRaises(ValueError):
            kin.compute_kinematics("not-a-state")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            kin.compute_kinematics(
                JointState.from_position(
                    np.zeros((1, 8), dtype=np.float32),
                    joint_names=kin.joint_names + ["extra_joint"],
                )
            )
        with self.assertRaises(ValueError):
            kin.compute_kinematics(
                JointState.from_position(
                    np.full((1, 7), np.nan, dtype=np.float32),
                    joint_names=kin.joint_names,
                )
            )
        with self.assertRaises(ValueError):
            kin.compute_kinematics(
                JointState.from_position(
                    np.zeros((1, 7), dtype=np.float32),
                    joint_names=list(reversed(kin.joint_names)),
                )
            )
        with self.assertRaises(ValueError):
            kin.get_robot_as_spheres(np.zeros((1, 7), dtype=np.float32), filter_valid=1)  # type: ignore[arg-type]
        kin.update_batch_size(2, 3, force_update=False, reset_buffers=True)
        batch_q = np.stack([kin.default_joint_position, kin.default_joint_position])
        zeros = np.zeros((2,), dtype=np.int32)
        state = kin.compute_kinematics(
            JointState.from_position(batch_q, joint_names=kin.joint_names),
            idxs_env=zeros,
        )
        self.assertEqual(tuple(state.tool_poses.position.shape), (2, 1, 1, 3))
        with self.assertRaises(NotImplementedError):
            kin.compute_kinematics(
                kin.default_joint_state, idxs_env=np.ones((1,), dtype=np.int32)
            )
        with self.assertRaises(ValueError):
            kin.compute_kinematics(
                kin.default_joint_state, idxs_env=np.zeros((1,), dtype=np.float32)
            )
        for call in (
            lambda: kin.get_robot_link_meshes(),
            lambda: kin.get_robot_as_mesh(np.zeros((1, 7), dtype=np.float32)),
            lambda: kin.get_link_mesh("panda_hand"),
        ):
            with self.assertRaises(NotImplementedError):
                call()

    def test_kinematics_params_copy_rejects_layout_change(self) -> None:
        params = self._franka_cfg().kinematics_config
        updated = self._franka_cfg(
            lock_joints={"panda_finger_joint1": 0.01, "panda_finger_joint2": 0.01}
        ).kinematics_config
        self.assertIsInstance(params, KinematicsParams)
        params.copy_(updated)
        np.testing.assert_allclose(
            list(params.lock_jointstate.values()), [0.01, 0.01], atol=1e-6
        )
        other = self._franka_cfg(lock_joints={"panda_finger_joint1": 0.01}).kinematics_config
        with self.assertRaises(ValueError):
            params.copy_(other)


class GoldenParityTests(_ContentTestCase):
    def test_fk_and_jacobian_match_golden_franka_fixture(self) -> None:
        self.assertTrue(GOLDEN_FIXTURE.is_file(), str(GOLDEN_FIXTURE))
        tensors = _load_safetensors(GOLDEN_FIXTURE)
        manifest = json.loads(
            (GOLDEN_FIXTURE.parents[1] / "manifest.json").read_text(encoding="utf-8")
        )
        fixture = next(
            entry for entry in manifest["fixtures"] if entry["name"] == "fk_jacobian_franka"
        )
        meta = fixture["meta"]
        atol = float(fixture["tolerance"]["atol"])
        rtol = float(fixture["tolerance"]["rtol"])
        self.assertEqual(atol, 1e-5)
        self.assertEqual(rtol, 1e-5)

        cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
        kin = Kinematics(cfg, compute_jacobian=True, compute_spheres=True)
        self.assertEqual(kin.joint_names, meta["joint_names"])
        self.assertEqual(kin.tool_frames, [meta["tool_frame"]])
        self.assertEqual(kin.base_link, meta["base_link"])

        q = tensors["q"]
        state = kin.compute_kinematics(
            JointState.from_position(q, joint_names=kin.joint_names)
        )
        position = state.tool_poses.position[:, 0, 0, :]
        quaternion = state.tool_poses.quaternion[:, 0, 0, :]
        expected_pose = tensors["tool_pose"]
        np.testing.assert_allclose(position, expected_pose[:, :3], atol=atol, rtol=rtol)
        direct = np.abs(quaternion - expected_pose[:, 3:7])
        flipped = np.abs(quaternion + expected_pose[:, 3:7])
        np.testing.assert_allclose(
            np.minimum(direct, flipped), 0.0, atol=atol
        )
        jacobian = state.tool_jacobians[:, 0, 0, :, :]
        np.testing.assert_allclose(
            jacobian, tensors["jacobian"], atol=atol, rtol=rtol
        )


if __name__ == "__main__":
    unittest.main()
