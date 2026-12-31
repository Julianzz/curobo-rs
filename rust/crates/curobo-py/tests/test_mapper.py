# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.perception T28 mapper bindings."""

from __future__ import annotations

import dataclasses
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from curobo_py import perception
from curobo_py.perception import (
    MatchedVoxels,
    Mapper,
    MapperCfg,
    OccupiedPoints,
    OccupiedVoxels,
    RenderedFeatures,
    SemanticFilter,
)
from curobo_py.scene import Mesh, VoxelGrid
from curobo_py.types import CameraObservation, LidarObservation, Pose

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
T28_SYMBOLS = ("Mapper", "OccupiedVoxels", "OccupiedPoints", "MatchedVoxels", "RenderedFeatures")

INTRINSICS = np.array(
    [[40.0, 0.0, 7.5], [0.0, 40.0, 7.5], [0.0, 0.0, 1.0]], dtype=np.float32
)
IDENTITY_POSE = Pose(
    position=np.array([0.0, 0.0, -1.5], dtype=np.float32),
    quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
)


def make_cfg(**overrides: Any) -> MapperCfg:
    values: dict[str, Any] = {
        "extent_meters_xyz": (1.6, 1.6, 1.6),
        "voxel_size": 0.1,
        "esdf_voxel_size": 0.2,
        "extent_esdf_meters_xyz": (1.6, 1.6, 1.6),
        "truncation_distance": 0.2,
        "minimum_tsdf_weight": 0.1,
        "depth_minimum_distance": 0.1,
        "depth_maximum_distance": 10.0,
        "block_size": 4,
        "hash_load_factor": 0.5,
        "max_blocks_override": 64,
        "image_height": 16,
        "image_width": 16,
        "device": "cpu",
    }
    values.update(overrides)
    return MapperCfg(**values)


def frame(
    depth_value: float = 1.5,
    shape: tuple[int, int, int] = (1, 16, 16),
    intrinsics: Any = INTRINSICS,
    pose: Any = IDENTITY_POSE,
    depth_to_meter: float = 1.0,
) -> CameraObservation:
    return CameraObservation(
        depth_image=np.full(shape, depth_value, dtype=np.float32),
        intrinsics=intrinsics,
        pose=pose,
        depth_to_meter=depth_to_meter,
    )


def mapped_mapper(**overrides: Any) -> Mapper:
    mapper = Mapper(make_cfg(**overrides))
    mapper.integrate(camera_observation=frame())
    return mapper


def literal_matches(value: Any, python_type: str) -> bool:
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
    if python_type == "tuple":
        return isinstance(value, tuple)
    if python_type == "list":
        return isinstance(value, list)
    return True


class TestT1Surface(unittest.TestCase):
    def test_module_exports_t28_symbols(self) -> None:
        for name in T28_SYMBOLS:
            self.assertIn(name, perception.__all__, name)
            self.assertTrue(inspect.isclass(getattr(perception, name)), name)

    def test_class_members_match_t1(self) -> None:
        for symbol in T28_SYMBOLS:
            record = SURFACE["symbols"][f"curobo.perception.{symbol}"]
            cls = getattr(perception, symbol)
            self.assertEqual(
                dataclasses.is_dataclass(cls), bool(record["dataclass"]), symbol
            )
            constructor = record["constructor"]
            actual_params = list(inspect.signature(cls).parameters.values())
            expected_params = constructor["parameters"]
            self.assertEqual(
                [param.name for param in actual_params],
                [param["name"] for param in expected_params],
                symbol,
            )
            for actual, expected in zip(actual_params, expected_params):
                self.assertEqual(
                    actual.default is inspect.Parameter.empty,
                    not expected["has_default"],
                    f"{symbol}.{expected['name']}",
                )
                default = expected.get("default")
                if isinstance(default, dict) and default.get("kind") == "literal":
                    expected_value = default["value"]
                    if default["python_type"] == "tuple" and isinstance(expected_value, list):
                        expected_value = tuple(expected_value)
                    self.assertTrue(
                        literal_matches(actual.default, default["python_type"])
                        and actual.default == expected_value,
                        f"{symbol}.{expected['name']} default {actual.default!r}",
                    )
            for member_name, member in record["members"].items():
                kind = member["kind"]
                if member.get("is_dataclass_field"):
                    self.assertIn(
                        member_name,
                        {field.name for field in dataclasses.fields(cls)},
                        f"{symbol}.{member_name}",
                    )
                    continue
                if kind == "property":
                    self.assertIsInstance(
                        inspect.getattr_static(cls, member_name),
                        property,
                        f"{symbol}.{member_name}",
                    )
                elif kind == "classmethod":
                    self.assertIsInstance(
                        inspect.getattr_static(cls, member_name),
                        classmethod,
                        f"{symbol}.{member_name}",
                    )
                elif kind in ("method", "staticmethod"):
                    self.assertTrue(callable(getattr(cls, member_name)), f"{symbol}.{member_name}")
                    function = getattr(cls, member_name)
                    actual = list(inspect.signature(function).parameters.values())
                    if member.get("implicit_parameter") == "self":
                        self.assertEqual(actual[0].name, "self", f"{symbol}.{member_name}")
                        actual = actual[1:]
                    expected = member.get("parameters", [])
                    self.assertEqual(
                        [param.name for param in actual],
                        [param["name"] for param in expected],
                        f"{symbol}.{member_name}",
                    )
                    for actual_param, expected_param in zip(actual, expected):
                        self.assertEqual(
                            actual_param.default is inspect.Parameter.empty,
                            not expected_param["has_default"],
                            f"{symbol}.{member_name}.{expected_param['name']}",
                        )
                        default = expected_param.get("default")
                        if (
                            isinstance(default, dict)
                            and default.get("kind") == "literal"
                        ):
                            expected_value = default["value"]
                            if (
                                default["python_type"] == "tuple"
                                and isinstance(expected_value, list)
                            ):
                                expected_value = tuple(expected_value)
                            self.assertTrue(
                                literal_matches(actual_param.default, default["python_type"])
                                and actual_param.default == expected_value,
                                f"{symbol}.{member_name}.{expected_param['name']}",
                            )
                elif kind == "attribute":
                    instance = Mapper(make_cfg())
                    self.assertTrue(hasattr(instance, member_name), f"{symbol}.{member_name}")


class TestMapperCore(unittest.TestCase):
    def test_integrate_esdf_mesh_checkpoint_roundtrip_and_reset(self) -> None:
        cfg = make_cfg()
        mapper = Mapper(cfg)
        mapper.integrate(camera_observation=frame())
        stats = mapper.get_stats()
        self.assertEqual(stats["frame_count"], 1)
        self.assertGreater(stats["active_blocks"], 0)
        self.assertGreater(stats["num_allocated"], 0)
        self.assertGreater(stats["memory_mb"], 0.0)
        self.assertIs(mapper.config, cfg)
        self.assertEqual(mapper.integrator.integrated_frames, 1)
        self.assertIs(mapper.integrator.tsdf, mapper.tsdf)
        self.assertEqual(mapper.tsdf.active_blocks, stats["active_blocks"])
        self.assertEqual(mapper.tsdf.grid_shape, (16, 16, 16))
        self.assertAlmostEqual(mapper.memory_usage_mb(), stats["memory_mb"], places=6)

        esdf = mapper.compute_esdf()
        self.assertIsInstance(esdf, VoxelGrid)
        self.assertEqual(list(esdf.dims), [1.6, 1.6, 1.6])
        self.assertAlmostEqual(esdf.voxel_size, 0.2, places=6)
        self.assertEqual(esdf.feature_tensor.shape, (8, 8, 8))
        self.assertTrue(np.isfinite(esdf.feature_tensor).all())
        self.assertLess(float(np.min(esdf.feature_tensor)), 0.5)
        self.assertLess(float(np.max(esdf.feature_tensor)), 1.0e3)
        self.assertEqual(list(esdf.pose), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

        shifted = mapper.compute_esdf(esdf_origin=(0.2, 0.0, 0.0))
        np.testing.assert_allclose(
            np.asarray(shifted.pose, dtype=np.float32),
            np.array([0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        self.assertTrue(np.isfinite(shifted.feature_tensor).all())

        mesh = mapper.extract_mesh()
        self.assertIsInstance(mesh, Mesh)
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        self.assertEqual(vertices.ndim, 2)
        self.assertEqual(vertices.shape[1], 3)
        self.assertGreater(vertices.shape[0], 0)
        self.assertEqual(faces.shape, (vertices.shape[0] // 3, 3))
        self.assertTrue(np.isfinite(vertices).all())
        self.assertEqual(np.asarray(mesh.vertex_normals).shape, vertices.shape)
        self.assertEqual(np.asarray(mesh.vertex_colors).shape, vertices.shape)

        checkpoint = mapper._native_mapper.checkpoint_bytes()
        self.assertIsInstance(checkpoint, bytes)
        self.assertGreater(len(checkpoint), 0)
        native_restored = Mapper(make_cfg())
        imported_blocks = native_restored._native_mapper.import_checkpoint_bytes(
            checkpoint, None
        )
        self.assertEqual(imported_blocks, stats["active_blocks"])
        self.assertEqual(native_restored._native_mapper.checkpoint_bytes(), checkpoint)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "scene.blocks"
            mapper.save_blocks(checkpoint_path)
            loaded = Mapper.load_blocks(checkpoint_path, make_cfg())
            self.assertEqual(
                loaded.get_stats()["active_blocks"], stats["active_blocks"]
            )
            self.assertEqual(loaded._native_mapper.checkpoint_bytes(), checkpoint)
            loaded_mesh = loaded.extract_mesh()
            self.assertEqual(
                np.asarray(loaded_mesh.vertices).shape, vertices.shape
            )
            empty = Mapper(make_cfg())
            self.assertEqual(empty.import_blocks(str(checkpoint_path)), stats["active_blocks"])
            weighted = Mapper(make_cfg())
            self.assertEqual(
                weighted.import_blocks(checkpoint_path, import_weight=2.0),
                stats["active_blocks"],
            )
            self.assertGreater(weighted.extract_mesh().vertices.shape[0], 0)
            with self.assertRaises(ValueError):
                Mapper(make_cfg()).import_blocks(
                    checkpoint_path, import_weight=0.01
                )
            with self.assertRaises(ValueError):
                loaded.import_blocks(checkpoint_path)
            corrupt_path = Path(temp_dir) / "corrupt.blocks"
            corrupt_path.write_bytes(checkpoint[:-1] + bytes([checkpoint[-1] ^ 0xFF]))
            with self.assertRaises(ValueError):
                Mapper(make_cfg()).import_blocks(corrupt_path)
            with self.assertRaises(FileNotFoundError):
                Mapper(make_cfg()).import_blocks(Path(temp_dir) / "missing.blocks")

        mapper.reset()
        cleared = mapper.get_stats()
        self.assertEqual(cleared["active_blocks"], 0)
        self.assertEqual(cleared["num_allocated"], 0)
        self.assertEqual(cleared["frame_count"], 0)
        self.assertEqual(len(mapper.extract_occupied_voxels()), 0)
        self.assertEqual(int(mapper.extract_occupied_points(sample_budget=8).count[0]), 0)
        with self.assertRaises(ValueError):
            mapper.extract_mesh()
        mapper.integrate(camera_observation=frame())
        self.assertEqual(mapper.get_stats()["frame_count"], 1)
        self.assertGreater(mapper.get_stats()["active_blocks"], 0)

    def test_clear_region_and_clear_blocks_keep_allocations(self) -> None:
        mapper = mapped_mapper()
        before_blocks = mapper.get_stats()["active_blocks"]
        voxels = mapper.extract_occupied_voxels(surface_only=True)
        self.assertGreater(len(voxels), 0)
        pool_indices = [int(value) for value in np.unique(voxels.block_idx_per_voxel)]
        self.assertEqual(mapper.clear_blocks([]), 0)
        self.assertEqual(mapper.clear_blocks([pool_indices[0]]), 1)
        after_block_clear = mapper.extract_occupied_voxels(surface_only=True)
        self.assertLess(len(after_block_clear), len(voxels))
        self.assertEqual(mapper.get_stats()["active_blocks"], before_blocks)

        cleared = mapper.clear_region([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        self.assertGreater(cleared, 0)
        self.assertEqual(len(mapper.extract_occupied_voxels(surface_only=False)), 0)
        self.assertEqual(mapper.get_stats()["active_blocks"], before_blocks)

        with self.assertRaises(ValueError):
            mapper.clear_region([0.0, 0.0], [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            mapper.clear_region([0.0, float("nan"), 0.0], [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            mapper.clear_blocks([-1])
        with self.assertRaises(ValueError):
            mapper.clear_blocks([0, 9999])
        with self.assertRaises(ValueError):
            mapper.clear_blocks([0.5])

    def test_extract_occupied_voxels_and_points(self) -> None:
        mapper = mapped_mapper()
        surface = mapper.extract_occupied_voxels(surface_only=True)
        occupied = mapper.extract_occupied_voxels(surface_only=False)
        self.assertGreater(len(surface), 0)
        self.assertGreaterEqual(len(occupied), len(surface))
        self.assertEqual(surface.centers.shape, (len(surface), 3))
        self.assertEqual(surface.block_idx_per_voxel.shape, (len(surface),))
        self.assertEqual(surface.centers.dtype, np.float32)
        self.assertEqual(surface.block_idx_per_voxel.dtype, np.int32)
        self.assertTrue(np.isfinite(surface.centers).all())
        self.assertIsNone(surface.texture_colors)
        self.assertIsNone(surface.texture_valid)
        self.assertEqual(surface.subvoxel_factor, 1)
        self.assertEqual(surface.block_data.num_allocated, mapper.get_stats()["num_allocated"])
        self.assertEqual(surface.block_data.feature_dim, 0)
        self.assertFalse(surface.block_data.has_features)
        self.assertFalse(surface.block_data.has_instances)
        for method in (
            surface.instance_state_uint16,
            surface.instance_slots_uint8,
            surface.instance_confidence_uint8,
            surface.colors_uint8,
            surface.features,
        ):
            with self.assertRaises(NotImplementedError):
                method()

        points = mapper.extract_occupied_points(sample_budget=32)
        self.assertIsInstance(points, OccupiedPoints)
        self.assertEqual(points.positions.shape, (32, 3))
        self.assertEqual(points.source_voxels.shape, (32, 2))
        self.assertEqual(points.count.shape, (1,))
        self.assertEqual(points.count.dtype, np.int32)
        accepted = int(points.count[0])
        self.assertGreater(accepted, 0)
        self.assertLessEqual(accepted, 32)
        self.assertTrue(np.isfinite(points.positions[:accepted]).all())
        self.assertTrue((points.source_voxels[:accepted, 0] >= 0).all())
        local = points.source_voxels[:accepted, 1]
        self.assertTrue((local >= 0).all())
        self.assertTrue((local < int(make_cfg().block_size) ** 3).all())
        repeat = mapper.extract_occupied_points(sample_budget=32, seed=0)
        self.assertEqual(int(repeat.count[0]), accepted)
        self.assertEqual(repeat.positions.tobytes(), points.positions.tobytes())

        selection = np.ones((64, 64), dtype=np.uint8)
        selected = mapper.extract_occupied_points(sample_budget=16, voxel_selection=selection)
        self.assertGreater(int(selected.count[0]), 0)
        empty_selection = np.zeros((64, 64), dtype=np.uint8)
        self.assertEqual(
            int(
                mapper.extract_occupied_points(
                    sample_budget=16, voxel_selection=empty_selection
                ).count[0]
            ),
            0,
        )
        for method in (points.colors_uint8, points.features, points.instance_state_uint16):
            with self.assertRaises(NotImplementedError):
                method()

        with self.assertRaises(ValueError):
            mapper.extract_occupied_points(sample_budget=0)
        with self.assertRaises(ValueError):
            mapper.extract_occupied_points(seed=-1)
        with self.assertRaises(ValueError):
            mapper.extract_occupied_points(
                sample_budget=16, voxel_selection=np.ones((2, 2), dtype=np.uint8)
            )
        with self.assertRaises(NotImplementedError):
            mapper.extract_occupied_points(instance_slot=0)
        with self.assertRaises(ValueError):
            mapper.extract_occupied_points(instance_slot=256)
        with self.assertRaises(NotImplementedError):
            mapper.extract_occupied_voxels(subvoxel_factor=2)
        with self.assertRaises(NotImplementedError):
            mapper.extract_occupied_voxels(max_points=4)
        with self.assertRaises(NotImplementedError):
            mapper.extract_occupied_voxels(texture_observations=[])
        with self.assertRaises(ValueError):
            mapper.extract_occupied_voxels(camera_min_distance=0.5)
        with self.assertRaises(ValueError):
            mapper.extract_occupied_voxels(sdf_threshold=-0.1)
        with self.assertRaises(ValueError):
            mapper.extract_occupied_voxels(surface_only=1)

    def test_matched_voxels_container_semantics(self) -> None:
        block_data = SimpleNamespace(num_allocated=4)
        voxels = OccupiedVoxels(
            centers=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32
            ),
            block_idx_per_voxel=np.array([1, 3, 0], dtype=np.int32),
            block_data=block_data,
        )
        matched = MatchedVoxels(
            voxels=voxels,
            block_pool_idx=np.array([1, 3], dtype=np.int32),
            block_scores=np.array([0.9, 0.2], dtype=np.float32),
        )
        self.assertEqual(len(matched), 3)
        scores = matched.scores_per_voxel()
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(scores.shape, (3,))
        np.testing.assert_allclose(scores[:2], np.array([0.9, 0.2], dtype=np.float32))
        self.assertTrue(bool(np.isnan(scores[2])))

        single = MatchedVoxels(
            voxels=voxels,
            block_pool_idx=np.array([1], dtype=np.int32),
            block_scores=np.array([0.5], dtype=np.float32),
        )
        default_scores = single.scores_per_voxel()
        self.assertAlmostEqual(float(default_scores[0]), 0.5, places=6)
        self.assertTrue(bool(np.isnan(default_scores[1])))
        filled = single.scores_per_voxel(fill_value=-1.0)
        self.assertEqual(float(filled[1]), -1.0)

        with self.assertRaises(ValueError):
            single.scores_per_voxel(fill_value=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MatchedVoxels(
                voxels=voxels,
                block_pool_idx=np.array([1.0], dtype=np.float32),
                block_scores=np.array([0.5], dtype=np.float32),
            ).scores_per_voxel()
        with self.assertRaises(ValueError):
            MatchedVoxels(
                voxels=voxels,
                block_pool_idx=np.array([1], dtype=np.int32),
                block_scores=np.array([0.5, 0.1], dtype=np.float32),
            ).scores_per_voxel()
        with self.assertRaises(ValueError):
            MatchedVoxels(
                voxels=voxels,
                block_pool_idx=np.array([9], dtype=np.int32),
                block_scores=np.array([0.5], dtype=np.float32),
            ).scores_per_voxel()

        mapper = mapped_mapper()
        with self.assertRaises(NotImplementedError):
            mapper.extract_matching_feature_voxels(
                np.ones(4, dtype=np.float32), 2
            )
        with self.assertRaises(NotImplementedError):
            mapper.get_matching_feature_voxels(np.ones(4, dtype=np.float32), 2)

    def test_render_depth_normals_colormaps_and_shaded(self) -> None:
        mapper = mapped_mapper()
        depth, normals, valid = mapper.render(INTRINSICS, IDENTITY_POSE, (16, 16))
        self.assertEqual(depth.shape, (16, 16))
        self.assertEqual(normals.shape, (16, 16, 3))
        self.assertEqual(valid.shape, (16, 16))
        self.assertEqual(valid.dtype, np.bool_)
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.isfinite(depth).all())
        self.assertTrue(np.isfinite(normals).all())
        self.assertTrue(bool(valid.any()))
        self.assertTrue((depth[valid] > 0.0).all())
        np.testing.assert_allclose(
            mapper.render_depth(INTRINSICS, IDENTITY_POSE, (16, 16)), depth
        )

        colormap = mapper.render_depth_colormap(INTRINSICS, IDENTITY_POSE, (16, 16))
        self.assertEqual(colormap.shape, (16, 16, 3))
        self.assertEqual(colormap.dtype, np.uint8)
        self.assertTrue((colormap[~valid] == 0).all())
        self.assertGreater(int(colormap[valid].sum()), 0)
        normal_colormap = mapper.render_normal_colormap(
            INTRINSICS, IDENTITY_POSE, (16, 16)
        )
        self.assertEqual(normal_colormap.shape, (16, 16, 3))
        self.assertEqual(normal_colormap.dtype, np.uint8)
        self.assertTrue((normal_colormap[~valid] == 128).all())

        shaded = mapper.render_shaded(
            INTRINSICS, IDENTITY_POSE, (16, 16), ambient=0.3, use_color=False
        )
        self.assertEqual(shaded.shape, (16, 16, 3))
        self.assertEqual(shaded.dtype, np.uint8)
        self.assertTrue((shaded[~valid] == 0).all())
        self.assertTrue((shaded[valid] > 0).all())
        flat_default = mapper.render_shaded(
            INTRINSICS, IDENTITY_POSE, (16, 16), use_color=False
        )
        self.assertTrue((flat_default[valid] == 255).all())

        batched_pose = Pose(
            position=np.array([[0.0, 0.0, -1.5], [0.0, 0.0, -1.5]], dtype=np.float32),
            quaternion=np.array(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32
            ),
        )
        batched_intrinsics = np.stack([INTRINSICS, INTRINSICS], axis=0)
        b_depth, b_normals, b_valid = mapper.render(
            batched_intrinsics, batched_pose, (16, 16)
        )
        self.assertEqual(b_depth.shape, (2, 16, 16))
        self.assertEqual(b_normals.shape, (2, 16, 16, 3))
        self.assertEqual(b_valid.shape, (2, 16, 16))
        self.assertEqual(b_valid.dtype, np.bool_)
        b_colormap = mapper.render_depth_colormap(
            batched_intrinsics, batched_pose, (16, 16)
        )
        self.assertEqual(b_colormap.shape, (2, 16, 16, 3))
        vector_intrinsics = np.array([40.0, 40.0, 7.5, 7.5], dtype=np.float32)
        vector_depth, _, _ = mapper.render(vector_intrinsics, IDENTITY_POSE, (16, 16))
        np.testing.assert_allclose(vector_depth, depth)

        with self.assertRaises(ValueError):
            mapper.render(np.zeros((2, 2), dtype=np.float32), IDENTITY_POSE, (16, 16))
        with self.assertRaises(ValueError):
            mapper.render(
                np.array(
                    [[0.0, 0.0, 7.5], [0.0, 40.0, 7.5], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                ),
                IDENTITY_POSE,
                (16, 16),
            )
        with self.assertRaises(ValueError):
            mapper.render(None, IDENTITY_POSE, (16, 16))
        with self.assertRaises(ValueError):
            mapper.render(INTRINSICS, None, (16, 16))
        with self.assertRaises(ValueError):
            mapper.render(INTRINSICS, IDENTITY_POSE, (0, 16))
        with self.assertRaises(ValueError):
            mapper.render(batched_intrinsics, IDENTITY_POSE, (16, 16))

    def test_stats_modes_and_unsupported_feature_paths(self) -> None:
        mapper = mapped_mapper()
        default_stats = mapper.get_stats()
        self.assertIn("holes", default_stats)
        cheap = mapper.get_stats(scan_pool=False)
        self.assertNotIn("holes", cheap)
        self.assertEqual(
            cheap["active_blocks"],
            cheap["num_allocated"] - cheap["free_count"],
        )
        hashed = mapper.get_stats(scan_pool=True, scan_hash=True)
        for key in ("hash_empty", "hash_tomb", "hash_occ", "hash_load_pct"):
            self.assertIn(key, hashed)
        self.assertEqual(
            hashed["hash_empty"] + hashed["hash_tomb"] + hashed["hash_occ"],
            128,
        )
        with self.assertRaises(ValueError):
            mapper.get_stats(scan_pool=1)  # type: ignore[arg-type]

        with self.assertRaises(NotImplementedError):
            mapper.clear_instance_slot(0)
        with self.assertRaises(NotImplementedError):
            mapper.update_static_obstacles(None)
        with self.assertRaises(NotImplementedError):
            mapper.extract_textured_mesh([])
        with self.assertRaises(NotImplementedError):
            mapper.render_features(INTRINSICS, IDENTITY_POSE, (16, 16))
        with self.assertRaises(NotImplementedError):
            mapper.render_color(INTRINSICS, IDENTITY_POSE, (16, 16))
        with self.assertRaises(NotImplementedError):
            mapper.render_color_only(INTRINSICS, IDENTITY_POSE, (16, 16))
        with self.assertRaises(NotImplementedError):
            mapper.render_shaded(INTRINSICS, IDENTITY_POSE, (16, 16))
        with self.assertRaises(NotImplementedError):
            Mapper(make_cfg(seeding_method="scatter"))
        with self.assertRaises(NotImplementedError):
            RenderedFeatures(
                *([None] * 19)
            )
        with self.assertRaises(NotImplementedError):
            RenderedFeatures.features(object())

    def test_semantic_filter_and_invalid_config_failures(self) -> None:
        mapper = mapped_mapper()
        semantic = SemanticFilter(target=np.array([1.0, 0.0], dtype=np.float32), min_similarity=0.5)
        for call in (
            lambda: mapper.compute_esdf(semantic_filter=semantic),
            lambda: mapper.extract_mesh(semantic_filter=semantic),
            lambda: mapper.extract_occupied_voxels(semantic_filter=semantic),
            lambda: mapper.extract_occupied_points(semantic_filter=semantic),
            lambda: mapper.render(INTRINSICS, IDENTITY_POSE, (16, 16), semantic_filter=semantic),
            lambda: mapper.render_depth_colormap(
                INTRINSICS, IDENTITY_POSE, (16, 16), semantic_filter=semantic
            ),
            lambda: mapper.render_normal_colormap(
                INTRINSICS, IDENTITY_POSE, (16, 16), semantic_filter=semantic
            ),
        ):
            with self.assertRaises(NotImplementedError):
                call()
        with self.assertRaises(ValueError):
            mapper.compute_esdf(esdf_origin=[0.0, 0.0])
        with self.assertRaises(ValueError):
            mapper.compute_esdf(esdf_origin=[0.0, float("nan"), 0.0])
        with self.assertRaises(ValueError):
            mapper.compute_esdf(esdf_voxel_size=0.0)
        with self.assertRaises(ValueError):
            mapper.extract_mesh(refine_iterations=-1)
        with self.assertRaises(ValueError):
            mapper.extract_mesh(refine_iterations=65)
        with self.assertRaises(ValueError):
            mapper.compute_esdf(semantic_filter="bad")  # type: ignore[arg-type]

        self.assertEqual(mapper.compute_esdf(esdf_voxel_size=0.4).voxel_size, 0.4)
        self.assertEqual(mapper.compute_esdf().voxel_size, 0.4)
        mapper.reset()
        self.assertEqual(mapper.compute_esdf().voxel_size, 0.4)

        with self.assertRaises(ValueError):
            Mapper("not-a-config")  # type: ignore[arg-type]
        huge_cfg = make_cfg(
            extent_meters_xyz=(100000.0, 0.8, 0.8),
            voxel_size=0.1,
            esdf_voxel_size=0.2,
            extent_esdf_meters_xyz=(0.8, 0.8, 0.8),
            block_size=8,
            max_blocks_override=8,
        )
        with self.assertRaises(ValueError):
            Mapper(huge_cfg)


class TestMapperIntegration(unittest.TestCase):
    def test_integrate_argument_forms_and_camera_failures(self) -> None:
        mapper = Mapper(make_cfg())
        mapper.integrate(frame())
        self.assertEqual(mapper.get_stats()["frame_count"], 1)
        mapper.integrate(observation=frame())
        self.assertEqual(mapper.get_stats()["frame_count"], 2)
        with self.assertRaises(TypeError):
            mapper.integrate(frame(), frame())
        with self.assertRaises(TypeError):
            mapper.integrate(frame(), camera_observation=frame())
        with self.assertRaises(TypeError):
            mapper.integrate()
        with self.assertRaises(TypeError):
            mapper.integrate(observation=object())
        with self.assertRaises(TypeError):
            mapper.integrate(observation=frame(), camera_observation=frame())
        with self.assertRaises(TypeError):
            mapper.integrate(observation=frame(), lidar_observation=frame())

        with self.assertRaises(ValueError):
            mapper.integrate(
                camera_observation=CameraObservation(
                    depth_image=np.ones((16, 16), dtype=np.float32),
                    intrinsics=INTRINSICS,
                    pose=IDENTITY_POSE,
                    depth_to_meter=1.0,
                )
            )
        with self.assertRaises(ValueError):
            mapper.integrate(camera_observation=frame(shape=(2, 16, 16)))
        bad_depth = np.full((1, 16, 16), 1.5, dtype=np.float32)
        bad_depth[0, 0, 0] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            mapper.integrate(
                camera_observation=CameraObservation(
                    depth_image=bad_depth,
                    intrinsics=INTRINSICS,
                    pose=IDENTITY_POSE,
                    depth_to_meter=1.0,
                )
            )
        with self.assertRaises(ValueError):
            CameraObservation(
                depth_image=frame().depth_image,
                intrinsics=INTRINSICS,
                pose=IDENTITY_POSE,
                depth_to_meter=0.0,
            )
        zero_rgb = CameraObservation(
            depth_image=frame().depth_image,
            intrinsics=INTRINSICS,
            pose=IDENTITY_POSE,
            depth_to_meter=1.0,
            rgb_image=np.zeros((1, 16, 16, 3), dtype=np.float32),
        )
        mapper.integrate(camera_observation=zero_rgb)
        colored = CameraObservation(
            depth_image=frame().depth_image,
            intrinsics=INTRINSICS,
            pose=IDENTITY_POSE,
            depth_to_meter=1.0,
            rgb_image=np.ones((1, 16, 16, 3), dtype=np.float32),
        )
        with self.assertRaises(NotImplementedError):
            mapper.integrate(camera_observation=colored)
        feature_obs = frame()
        feature_obs.feature_grid = np.zeros((1, 8, 8, 1), dtype=np.float16)
        with self.assertRaises(NotImplementedError):
            mapper.integrate(camera_observation=feature_obs)
        instance_obs = frame()
        instance_obs.instance_image = np.zeros((1, 16, 16), dtype=np.float32)
        with self.assertRaises(NotImplementedError):
            mapper.integrate(camera_observation=instance_obs)
        with self.assertRaises(ValueError):
            mapper.integrate(
                camera_observation=frame(
                    intrinsics=np.array(
                        [[0.0, 0.0, 7.5], [0.0, 40.0, 7.5], [0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    )
                )
            )
        with self.assertRaises(ValueError):
            mapper.integrate(
                camera_observation=CameraObservation(
                    depth_image=frame().depth_image,
                    intrinsics=None,
                    pose=IDENTITY_POSE,
                    depth_to_meter=1.0,
                )
            )

    def test_lidar_integration_and_combined_frame(self) -> None:
        zero_pose = Pose(
            position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        lidar = LidarObservation(
            range_image=np.ones((1, 1, 32), dtype=np.float32),
            pose=zero_pose,
            valid_range_m=np.array([0.1, 10.0], dtype=np.float32),
            elevation_range_rad=np.array([0.0, 0.0], dtype=np.float32),
        )
        cfg = make_cfg(
            lidar_num_sensors=1,
            lidar_image_height=1,
            lidar_image_width=32,
        )
        mapper = Mapper(cfg)
        mapper.integrate(lidar_observation=lidar)
        self.assertEqual(mapper.get_stats()["frame_count"], 1)
        self.assertGreater(mapper.get_stats()["active_blocks"], 0)

        combined = Mapper(cfg)
        combined.integrate(camera_observation=frame(), lidar_observation=lidar)
        self.assertEqual(combined.get_stats()["frame_count"], 1)
        self.assertGreater(combined.get_stats()["active_blocks"], 0)

        camera_only = Mapper(make_cfg())
        with self.assertRaises(ValueError):
            camera_only.integrate(lidar_observation=lidar)
        with self.assertRaises(NotImplementedError):
            Mapper(cfg).integrate(
                lidar_observation=LidarObservation(
                    range_image=np.ones((1, 1, 32), dtype=np.float32),
                    pose=zero_pose,
                    valid_range_m=np.array([[0.1, 10.0]], dtype=np.float32),
                    elevation_range_rad=np.array([[0.0, 0.0]], dtype=np.float32),
                    rgb_image=np.ones((1, 1, 32, 3), dtype=np.float32),
                )
            )
        with self.assertRaises(ValueError):
            Mapper(cfg).integrate(
                lidar_observation=LidarObservation(
                    range_image=np.ones((1, 1, 32), dtype=np.float32),
                    pose=zero_pose,
                    valid_range_m=None,
                    elevation_range_rad=np.array([[0.0, 0.0]], dtype=np.float32),
                )
            )


if __name__ == "__main__":
    unittest.main()
