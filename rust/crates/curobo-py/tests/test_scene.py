# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for the curobo_py.scene module."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from curobo_py import _native
from curobo_py.scene import (
    Capsule,
    Cuboid,
    Cylinder,
    Material,
    Mesh,
    Obstacle,
    Scene,
    SceneCfg,
    SceneData,
    Sphere,
    VoxelGrid,
)
from curobo_py.types import DeviceCfg, Pose

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)

IDENTITY_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def quad_mesh() -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32
    )
    return vertices, faces


def voxel_feature(nx: int = 2, ny: int = 2, nz: int = 2, value: float = 0.5) -> np.ndarray:
    return np.full((nx, ny, nz), value, dtype=np.float32)


def sample_obstacles() -> List[Obstacle]:
    vertices, faces = quad_mesh()
    return [
        Cuboid(
            name="table",
            pose=[0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0],
            dims=[2.0, 2.0, 0.1],
        ),
        Sphere(name="ball", pose=[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], radius=0.2),
        Capsule(
            name="capsule",
            pose=IDENTITY_POSE,
            radius=0.1,
            base=[0.0, 0.0, 0.0],
            tip=[0.0, 0.0, 0.5],
        ),
        Cylinder(
            name="cylinder",
            pose=IDENTITY_POSE,
            radius=0.2,
            height=0.5,
        ),
        Mesh(name="mesh", pose=IDENTITY_POSE, vertices=vertices, faces=faces),
        VoxelGrid(
            name="voxel",
            pose=IDENTITY_POSE,
            dims=[0.2, 0.2, 0.2],
            voxel_size=0.1,
            feature_tensor=voxel_feature(),
            xyzr_tensor=np.zeros((8, 4), dtype=np.float32),
        ),
    ]


class SceneT1SurfaceTest(unittest.TestCase):
    def test_public_symbols_match_t1(self) -> None:
        record = SURFACE["modules"]["curobo.scene"]
        self.assertEqual(set(Scene.__all__ if hasattr(Scene, "__all__") else []) or set(), set())
        module_all = set(
            name for name in record["all"]
        )
        self.assertEqual(set(record["all"]), {
            "Scene",
            "SceneData",
            "Obstacle",
            "Cuboid",
            "Sphere",
            "Capsule",
            "Cylinder",
            "Mesh",
            "VoxelGrid",
        })
        import curobo_py.scene as module

        self.assertEqual(set(module.__all__), module_all)
        self.assertIs(module.Scene, Scene)
        self.assertIs(Scene, SceneCfg)
        self.assertEqual(Scene.__name__, "SceneCfg")

    def test_dataclass_fields_match_t1_for_all_symbols(self) -> None:
        import curobo_py.scene as module

        for public_name in SURFACE["modules"]["curobo.scene"]["all"]:
            cls = getattr(module, public_name)
            record = SURFACE["symbols"][f"curobo.scene.{public_name}"]
            self.assertTrue(dataclasses.is_dataclass(cls), public_name)
            expected_fields = [f["name"] for f in record["dataclass"]["fields"]]
            actual_fields = [f.name for f in dataclasses.fields(cls)]
            self.assertEqual(actual_fields, expected_fields, public_name)
            members = record["members"]
            for member_name, member in members.items():
                if member.get("is_dataclass_field"):
                    self.assertIn(member_name, actual_fields, f"{public_name}.{member_name}")
                else:
                    self.assertTrue(hasattr(cls, member_name), f"{public_name}.{member_name}")
            for field_name in expected_fields:
                field = next(
                    f for f in dataclasses.fields(cls) if f.name == field_name
                )
                expected = next(
                    f
                    for f in record["dataclass"]["fields"]
                    if f["name"] == field_name
                )
                if expected["required"]:
                    self.assertIs(field.default, dataclasses.MISSING)
                else:
                    self.assertTrue(
                        field.default is not dataclasses.MISSING
                        or field.default_factory is not dataclasses.MISSING,
                        f"{public_name}.{field_name}",
                    )

    def test_unsupported_registry_entries_are_valid_and_probed(self) -> None:
        import curobo_py.scene as module

        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.scene"
        ]
        self.assertTrue(entries)
        allowed = set(REGISTRY["allowed_categories"])
        seen_targets = set()
        for entry in entries:
            self.assertIn(entry["category"], allowed)
            self.assertIn(entry["probe"], {
                "instance_method_call",
                "class_method_call",
                "scene_trimesh_unsupported",
            })
            self.assertTrue(entry["reason"])
            self.assertTrue(entry["plan_ref"])
            key = (entry["symbol"], entry.get("member"), entry.get("field"))
            self.assertNotIn(key, seen_targets)
            seen_targets.add(key)
            symbol = getattr(module, entry["symbol"])
            self.assertTrue(hasattr(symbol, entry["member"]))
            if entry["probe"] in ("instance_method_call",):
                kwargs = dict(entry.get("probe_kwargs", {}))
                instance = symbol(*entry.get("probe_args", []), **kwargs)
                method = getattr(instance, entry["member"])
                with self.assertRaisesRegex(
                    self._exception_type(entry["expected_error"]),
                    ".*",
                ):
                    method(
                        *entry.get("member_args", []),
                        **entry.get("member_kwargs", {}),
                    )
            elif entry["probe"] == "class_method_call":
                method = getattr(symbol, entry["member"])
                with self.assertRaisesRegex(
                    self._exception_type(entry["expected_error"]),
                    ".*",
                ):
                    method(
                        *entry.get("member_args", []),
                        **entry.get("member_kwargs", {}),
                    )

    @staticmethod
    def _exception_type(name: str) -> type[BaseException]:
        return {
            "ImportError": ImportError,
            "NotImplementedError": NotImplementedError,
            "RuntimeError": RuntimeError,
            "ValueError": ValueError,
        }[name]

    def test_defaults_and_inheritance(self) -> None:
        self.assertIsInstance(Scene(), SceneCfg)
        scene = Scene()
        self.assertEqual(scene.sphere, [])
        self.assertEqual(scene.cuboid, [])
        self.assertEqual(scene.capsule, [])
        self.assertEqual(scene.cylinder, [])
        self.assertEqual(scene.mesh, [])
        self.assertEqual(scene.voxel, [])
        self.assertEqual(scene.objects, [])
        self.assertEqual(len(scene), 0)
        material = Material()
        self.assertEqual(material.metallic, 0.0)
        self.assertEqual(material.roughness, 0.4)
        obstacle = Obstacle(name="base")
        self.assertEqual(obstacle.name, "base")
        self.assertIsNone(obstacle.pose)
        self.assertIsNone(obstacle.scale)
        self.assertIsNone(obstacle.color)
        self.assertIsNone(obstacle.texture_id)
        self.assertIsNone(obstacle.texture)
        self.assertIsInstance(obstacle.material, Material)
        self.assertEqual(obstacle.device_cfg, DeviceCfg())
        cuboid = Cuboid(name="box", pose=IDENTITY_POSE)
        self.assertEqual(cuboid.dims, [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            Cuboid(name="no-pose")
        sphere = Sphere(name="ball", position=[1.0, 2.0, 3.0], radius=0.5)
        self.assertEqual(sphere.pose, [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(sphere.position, [1.0, 2.0, 3.0])
        capsule = Capsule(name="capsule")
        self.assertEqual(capsule.radius, 0.0)
        self.assertEqual(capsule.base, [0.0, 0.0, 0.0])
        self.assertEqual(capsule.tip, [0.0, 0.0, 0.0])
        cylinder = Cylinder(name="cylinder")
        self.assertEqual(cylinder.radius, 0.0)
        self.assertEqual(cylinder.height, 0.0)
        mesh = Mesh(name="mesh")
        for field_name in (
            "file_path",
            "file_string",
            "urdf_path",
            "vertices",
            "faces",
            "vertex_colors",
            "vertex_normals",
            "texture_uvs",
            "texture_image",
            "face_colors",
        ):
            self.assertIsNone(getattr(mesh, field_name), field_name)
        voxel = VoxelGrid(name="voxel")
        self.assertEqual(voxel.dims, [0.0, 0.0, 0.0])
        self.assertEqual(voxel.voxel_size, 0.02)
        self.assertIsNone(voxel.feature_tensor)
        self.assertIsNone(voxel.xyzr_tensor)
        self.assertEqual(voxel.feature_dtype, "float32")
        data = SceneData()
        self.assertEqual(data.num_envs, 1)
        self.assertEqual(data.device_cfg, DeviceCfg())
        self.assertIsNone(data.scene_model)
        for field_name in ("cuboids", "capsules", "cylinders", "meshes", "voxels"):
            self.assertIsNone(getattr(data, field_name))
        self.assertFalse(data.has_cuboids())
        self.assertFalse(data.has_voxels())
        self.assertEqual(
            data.get_active_types(),
            {
                "cuboid": False,
                "capsule": False,
                "cylinder": False,
                "mesh": False,
                "voxel": False,
            },
        )


class SceneConfigTest(unittest.TestCase):
    def test_sequence_add_get_remove_and_clone(self) -> None:
        scene = Scene()
        obstacles = sample_obstacles()
        self.assertEqual(len(obstacles), 6)
        for obstacle in obstacles:
            self.assertIsNone(scene.add_obstacle(obstacle))
        self.assertEqual(len(scene), 6)
        self.assertEqual(list(scene), obstacles)
        self.assertIs(scene[0], obstacles[0])
        self.assertIs(scene[-1], obstacles[-1])
        for obstacle in obstacles:
            self.assertIs(scene.get_obstacle(obstacle.name), obstacle)
        self.assertIsNone(scene.get_obstacle("missing"))
        self.assertEqual(
            scene.get_cache_dict(),
            {
                "obb": 1,
                "capsule": 1,
                "cylinder": 1,
                "mesh": 1,
            },
        )
        clone = scene.clone()
        self.assertIsInstance(clone, Scene)
        self.assertIsNot(clone, scene)
        self.assertEqual(len(clone), 6)
        self.assertIsNot(clone.cuboid, scene.cuboid)
        self.assertIsNot(clone.objects, scene.objects)
        self.assertEqual(clone.cuboid[0], scene.cuboid[0])
        for name in ("table", "ball", "capsule", "cylinder", "mesh", "voxel"):
            before = len(scene)
            scene.remove_obstacle(name)
            self.assertEqual(len(scene), before - 1)
            self.assertIsNone(scene.get_obstacle(name))
        self.assertEqual(len(scene), 0)
        scene.remove_obstacle("missing")
        with self.assertRaises(ValueError):
            scene.add_obstacle(object())  # type: ignore[arg-type]

    def test_create_from_mapping(self) -> None:
        vertices, faces = quad_mesh()
        data = {
            "cuboid": {
                "floor": {"pose": [0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0], "dims": [2.0, 2.0, 0.1]}
            },
            "sphere": {
                "ball": {"pose": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "radius": 0.1}
            },
            "capsule": {
                "cap": {"pose": IDENTITY_POSE, "radius": 0.1, "base": [0, 0, 0], "tip": [0, 0, 0.5]}
            },
            "cylinder": {
                "cyl": {"pose": IDENTITY_POSE, "radius": 0.2, "height": 0.5}
            },
            "mesh": {
                "mesh": {
                    "pose": IDENTITY_POSE,
                    "vertices": vertices.tolist(),
                    "faces": faces.tolist(),
                }
            },
            "voxel": {
                "voxel": {
                    "pose": IDENTITY_POSE,
                    "dims": [0.2, 0.2, 0.2],
                    "voxel_size": 0.1,
                    "feature_tensor": voxel_feature().tolist(),
                }
            },
        }
        scene = Scene.create(data)
        self.assertEqual(len(scene), 6)
        for name in ("floor", "ball", "cap", "cyl", "mesh", "voxel"):
            self.assertIsNotNone(scene.get_obstacle(name), name)
        self.assertEqual(scene.get_obstacle("floor").dims, [2.0, 2.0, 0.1])
        self.assertEqual(scene.get_obstacle("ball").radius, 0.1)
        self.assertEqual(scene.get_obstacle("voxel").voxel_size, 0.1)
        with self.assertRaises(ValueError):
            Scene.create([])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Scene.create({"cuboid": []})
        with self.assertRaises(ValueError):
            Scene.create({"cuboid": {"box": []}})

    def test_colors_material_and_name_paths(self) -> None:
        scene = Scene()
        first = Sphere(name="/leading", pose=IDENTITY_POSE, radius=0.1)
        second = Cuboid(name="box", pose=IDENTITY_POSE, dims=[0.1, 0.1, 0.1])
        scene.add_obstacle(first)
        scene.add_obstacle(second)
        np.random.seed(7)
        scene.randomize_color(r=[0.0, 0.2], g=[0.2, 0.4], b=[0.4, 0.6])
        for obstacle in scene.objects:
            color = obstacle.color
            self.assertEqual(len(color), 4)
            self.assertEqual(color[3], 1.0)
            self.assertTrue(0.0 <= color[0] <= 0.2)
            self.assertTrue(0.2 <= color[1] <= 0.4)
            self.assertTrue(0.4 <= color[2] <= 0.6)
        scene.add_color([1.0, 0.0, 0.0, 0.5])
        for obstacle in scene.objects:
            self.assertEqual(obstacle.color, [1.0, 0.0, 0.0, 0.5])
        material = Material(metallic=0.5, roughness=0.2)
        scene.add_material(material)
        for obstacle in scene.objects:
            self.assertIs(obstacle.material, material)
        scene.remove_absolute_paths()
        self.assertIsNotNone(scene.get_obstacle("leading"))
        self.assertIsNone(scene.get_obstacle("/leading"))

    def test_trimesh_scene_methods_raise_import_error(self) -> None:
        scene = Scene(sphere=[Sphere(name="s", pose=IDENTITY_POSE, radius=0.1)])
        cases = [
            lambda: Scene.create_obb_world(scene),
            lambda: Scene.create_mesh_scene(scene),
            lambda: Scene.create_collision_support_world(scene),
            lambda: Scene.get_scene_graph(scene),
            lambda: Scene.create_merged_mesh_world(scene),
            lambda: scene.get_obb_world(),
            lambda: scene.get_mesh_world(),
            lambda: scene.get_mesh_world(merge_meshes=True),
            lambda: scene.get_collision_check_world(),
            lambda: scene.save_scene_as_mesh("/tmp/never-written.stl"),
        ]
        for case in cases:
            with self.assertRaisesRegex(ImportError, "trimesh"):
                case()


class ObstacleBehaviorTest(unittest.TestCase):
    def test_base_obstacle_methods_raise_not_implemented(self) -> None:
        obstacle = Obstacle(name="base", pose=IDENTITY_POSE)
        with self.assertRaises(NotImplementedError):
            obstacle.get_trimesh_mesh()
        with self.assertRaises(NotImplementedError):
            obstacle.save_as_mesh("/tmp/never-written.stl")
        with self.assertRaises(NotImplementedError):
            obstacle.get_cuboid()
        with self.assertRaises(NotImplementedError):
            obstacle.get_mesh()
        with self.assertRaises(NotImplementedError):
            obstacle.get_sphere()
        with self.assertRaises(NotImplementedError):
            obstacle.get_bounding_spheres()
        with self.assertRaises(ValueError):
            Obstacle(name="base").get_transform_matrix()

    def test_transform_matrix_and_subclass_trimesh_methods(self) -> None:
        quarter_turn = math.sqrt(0.5)
        cuboid = Cuboid(
            name="box",
            pose=[1.0, 2.0, 3.0, quarter_turn, 0.0, 0.0, quarter_turn],
            dims=[1.0, 2.0, 3.0],
        )
        matrix = cuboid.get_transform_matrix()
        self.assertEqual(matrix.shape, (4, 4))
        self.assertEqual(matrix.dtype, np.float32)
        np.testing.assert_allclose(matrix[:3, 3], [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)

        for obstacle in (
            Cuboid(name="c", pose=IDENTITY_POSE, dims=[1.0, 1.0, 1.0]),
            Sphere(name="s", pose=IDENTITY_POSE, radius=0.1),
            Capsule(name="cap", pose=IDENTITY_POSE, radius=0.1, base=[0, 0, 0], tip=[0, 0, 1]),
            Cylinder(name="cyl", pose=IDENTITY_POSE, radius=0.1, height=1.0),
            Mesh(name="m", pose=IDENTITY_POSE, vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]]),
        ):
            for call in (
                lambda o=obstacle: o.get_trimesh_mesh(),
                lambda o=obstacle: o.save_as_mesh("/tmp/never-written.stl"),
                lambda o=obstacle: o.get_cuboid(),
                lambda o=obstacle: o.get_mesh(),
                lambda o=obstacle: o.get_sphere(),
                lambda o=obstacle: o.get_bounding_spheres(),
            ):
                with self.assertRaisesRegex(ImportError, "trimesh"):
                    call()

    def test_mesh_numpy_duck_typed_and_helpers(self) -> None:
        vertices, faces = quad_mesh()
        mesh = Mesh(name="numpy", pose=IDENTITY_POSE, vertices=vertices, faces=faces)
        data_vertices, data_faces = mesh.get_mesh_data()
        self.assertEqual(data_vertices.shape, (4, 3))
        self.assertEqual(data_faces.shape, (4, 3))

        class DuckMesh:
            pass

        duck = DuckMesh()
        duck.vertices = vertices
        duck.faces = faces
        for candidate in (
            Mesh(name="duck", pose=IDENTITY_POSE, vertices=duck),
            Mesh(name="dict", pose=IDENTITY_POSE, vertices={"vertices": vertices, "faces": faces}),
            Mesh(name="pair", pose=IDENTITY_POSE, vertices=(vertices, faces)),
        ):
            self.assertTrue(
                np.array_equal(np.asarray(candidate.vertices), vertices), candidate.name
            )
            self.assertTrue(
                np.array_equal(np.asarray(candidate.faces), faces), candidate.name
            )
        scaled = Mesh(
            name="scaled",
            pose=IDENTITY_POSE,
            vertices=[[1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            faces=[[0, 1, 2]],
            scale=[2.0, 3.0, 4.0],
        )
        self.assertIsNone(scaled.scale)
        np.testing.assert_allclose(
            np.asarray(scaled.vertices),
            [[2.0, 6.0, 12.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        )

        triangulated = Mesh.from_polygon_faces(
            "quad",
            vertices.tolist(),
            [0, 1, 2, 3],
            [4],
        )
        self.assertEqual(triangulated.faces, [[0, 1, 2], [0, 2, 3]])
        mixed = Mesh.from_polygon_faces(
            "mixed",
            vertices.tolist(),
            [0, 1, 2, 0, 2, 3],
            [3, 3],
        )
        self.assertEqual(mixed.faces, [[0, 1, 2], [0, 2, 3]])
        with self.assertRaises(ValueError):
            Mesh.from_polygon_faces("bad", vertices.tolist(), [0, 1, 2], [2])
        with self.assertRaises(ValueError):
            Mesh.from_polygon_faces("bad", vertices.tolist(), [0, 1, 2], [5])

        pointcloud = np.array(
            [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]],
            dtype=np.float32,
        )
        cloud_mesh = Mesh.from_pointcloud(pointcloud, pitch=0.05)
        self.assertGreater(len(cloud_mesh.vertices), 0)
        self.assertGreater(len(cloud_mesh.faces), 0)
        empty_mesh = Mesh.from_pointcloud(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(empty_mesh.vertices, [[0, 0, 0]])
        self.assertIs(mesh.to_cpu(), mesh)
        with self.assertRaises(NotImplementedError):
            mesh.to_gpu()
        with self.assertRaises(ValueError):
            Mesh(name="bad", pose=IDENTITY_POSE, vertices=vertices, faces=[[0, 1]])
        with self.assertRaises(ValueError):
            Mesh(name="bad", pose=IDENTITY_POSE, vertices=vertices, faces=[[0, 1, 9]])
        with self.assertRaises(ValueError):
            Mesh(name="bad", pose=IDENTITY_POSE, vertices=vertices, faces=[[0, 1]])

    def test_mesh_file_loading_and_methods(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            obj_path = Path(directory) / "tetra.obj"
            obj_path.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
                encoding="utf-8",
            )
            mesh = Mesh(name="file", pose=IDENTITY_POSE, file_path=str(obj_path))
            vertices, faces = mesh.get_mesh_data()
            self.assertEqual(vertices.shape, (4, 3))
            self.assertEqual(faces.shape, (4, 3))
            loaded = Mesh(name="loaded", pose=IDENTITY_POSE, file_path=str(obj_path))
            with self.assertRaisesRegex(ImportError, "trimesh"):
                loaded.update_material()
            data = SceneData.from_scene_cfg(
                Scene(mesh=[loaded]),
                DeviceCfg(),
            )
            self.assertTrue(data.check_obstacle_exists("loaded"))
            with self.assertRaisesRegex(ImportError, "trimesh"):
                Mesh(
                    name="stl",
                    pose=IDENTITY_POSE,
                    file_path=str(Path(directory) / "missing.stl"),
                ).get_mesh_data()
            missing = Mesh(
                name="missing", pose=IDENTITY_POSE, file_path=str(Path(directory) / "missing.obj")
            )
            with self.assertRaises(FileNotFoundError):
                Mesh.get_mesh_data(missing)

    def test_mesh_missing_geometry_errors(self) -> None:
        with self.assertRaises(ValueError):
            Mesh(name="empty", pose=IDENTITY_POSE).get_mesh_data()
        with self.assertRaises(NotImplementedError):
            Mesh(name="string", pose=IDENTITY_POSE, file_string="v 0 0 0").get_mesh_data()
        scene = Scene(mesh=[Mesh(name="empty", pose=IDENTITY_POSE)])
        with self.assertRaisesRegex(ValueError, "vertices and faces|OBJ"):
            SceneData.from_scene_cfg(scene, DeviceCfg())

    def test_voxel_grid_helpers(self) -> None:
        grid = VoxelGrid(
            name="grid",
            pose=[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
            dims=[0.2, 0.4, 0.6],
            voxel_size=0.1,
            feature_tensor=voxel_feature(2, 4, 6, value=-1.0),
        )
        shape, low, high = grid.get_grid_shape()
        self.assertEqual(shape, [2, 4, 6])
        self.assertEqual(low, [-0.1, -0.2, -0.3])
        self.assertEqual(high, [0.1, 0.2, 0.3])
        xyzr = grid.create_xyzr_tensor()
        self.assertIsInstance(xyzr, np.ndarray)
        self.assertEqual(xyzr.shape, (48, 4))
        self.assertEqual(xyzr.dtype, np.float32)
        self.assertTrue(np.all(xyzr[:, 3] == 0.0))
        self.assertAlmostEqual(float(xyzr[0, 0]), -0.05, places=5)
        transformed = grid.create_xyzr_tensor(transform_to_origin=True)
        self.assertEqual(transformed.shape, (48, 4))
        np.testing.assert_allclose(transformed[0, :3], xyzr[0, :3] + [1.0, 2.0, 3.0], atol=1e-5)
        with self.assertRaises(ImportError):
            grid.create_xyzr_tensor(
                device_cfg=DeviceCfg(tensor_backend="torch")
            )
        grid.xyzr_tensor = grid.create_xyzr_tensor()
        occupied = grid.get_occupied_voxels(feature_threshold=-2.0)
        self.assertEqual(occupied.shape, (48, 4))
        self.assertTrue(np.all(occupied[:, 3] == -1.0))
        self.assertEqual(grid.get_occupied_voxels(feature_threshold=0.0).shape, (0, 4))
        with self.assertRaises(ValueError):
            VoxelGrid(name="empty", dims=[0.2, 0.2, 0.2], voxel_size=0.1).get_occupied_voxels()
        cloned = grid.clone()
        self.assertIsNot(cloned, grid)
        self.assertEqual(cloned.name, grid.name)
        self.assertEqual(cloned.pose, grid.pose)
        self.assertEqual(cloned.dims, grid.dims)
        self.assertEqual(cloned.voxel_size, grid.voxel_size)
        self.assertIsNot(cloned.feature_tensor, grid.feature_tensor)
        self.assertIsNot(cloned.xyzr_tensor, grid.xyzr_tensor)
        self.assertEqual(cloned.feature_dtype, "float32")
        with self.assertRaises(ValueError):
            VoxelGrid(name="bad", dims=[0.2, 0.2, 0.2], voxel_size=0.0).get_grid_shape()
        with self.assertRaises(NotImplementedError):
            VoxelGrid(
                name="half",
                dims=[0.2, 0.2, 0.2],
                voxel_size=0.1,
                feature_tensor=np.zeros((2, 2, 2), dtype=np.float16),
            )
        for call in (
            lambda: grid.get_trimesh_mesh(),
            lambda: grid.get_cuboid(),
            lambda: grid.get_mesh(),
            lambda: grid.get_sphere(),
            lambda: grid.get_bounding_spheres(),
            lambda: grid.save_as_mesh("/tmp/never-written.stl"),
        ):
            with self.assertRaises(NotImplementedError):
                call()


class NativeSceneTest(unittest.TestCase):
    def _populated(self) -> _native.NativeScene:
        native = _native.NativeScene(
            cuboid=1, sphere=1, capsule=1, cylinder=1, mesh=1, voxel=1, voxels_per_grid=8
        )
        vertices, faces = quad_mesh()
        native.add_cuboid("cuboid", [0, 0, -0.5, 1, 0, 0, 0], [2, 2, 0.1])
        native.add_sphere("sphere", [1, 0, 0, 1, 0, 0, 0], 0.2)
        native.add_capsule("capsule", IDENTITY_POSE, 0.1, [0, 0, 0], [0, 0, 0.5])
        native.add_cylinder("cylinder", IDENTITY_POSE, 0.2, 0.5)
        native.add_mesh("mesh", IDENTITY_POSE, vertices, faces)
        native.add_voxel_grid(
            "voxel",
            IDENTITY_POSE,
            [2, 2, 2],
            0.1,
            voxel_feature().reshape(-1),
        )
        return native

    def test_add_names_pose_enable_layers_clear_clone(self) -> None:
        native = self._populated()
        self.assertEqual(len(native), 6)
        self.assertEqual(
            native.names(),
            ["cuboid", "sphere", "capsule", "cylinder", "mesh", "voxel"],
        )
        self.assertEqual(native.kind_of("sphere"), "sphere")
        self.assertEqual(native.count_kind("mesh"), 1)
        self.assertEqual(native.names_of_kind("voxel"), ["voxel"])
        self.assertAlmostEqual(native.signed_distance("cuboid", [0, 0, 0]), 0.45, places=5)
        native.update_pose("sphere", [2, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(native.pose("sphere"), [2, 0, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(native.signed_distance("sphere", [0, 0, 0]), 1.8, places=5)
        native.set_enabled("cuboid", False)
        self.assertFalse(native.is_enabled("cuboid"))
        single = _native.NativeScene(cuboid=1)
        single.add_cuboid("only", [0, 0, 0, 1, 0, 0, 0], [1, 1, 1])
        single.set_enabled("only", False)
        self.assertTrue(math.isinf(single.min_distance([0, 0, 0])))
        native.set_enabled("cuboid", True)
        self.assertAlmostEqual(native.signed_distance("cuboid", [0, 0, 0]), 0.45, places=5)
        native.set_layers("sphere", 7)
        self.assertEqual(native.layers("sphere"), 7)
        clone = native.clone()
        self.assertEqual(clone.names(), native.names())
        self.assertEqual(clone.layers("sphere"), 7)
        clone.update_pose("sphere", [3, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(native.pose("sphere"), [2, 0, 0, 1, 0, 0, 0])
        snapshot = native.snapshot()
        snapshot.clear()
        self.assertEqual(len(snapshot), 0)
        self.assertEqual(len(native), 6)
        native.clear()
        self.assertEqual(len(native), 0)
        native.add_cuboid("fresh", IDENTITY_POSE, [1, 1, 1])
        self.assertEqual(len(native), 1)
        native.remove("fresh")
        native.add_sphere("fresh", IDENTITY_POSE, 0.1)
        self.assertEqual(native.layers("fresh"), 1)

    def test_errors_duplicate_unknown_overflow_stale(self) -> None:
        native = self._populated()
        with self.assertRaisesRegex(ValueError, "already exists"):
            native.add_sphere("sphere", IDENTITY_POSE, 0.1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            native.add_sphere("second", IDENTITY_POSE, 0.1)
        with self.assertRaisesRegex(ValueError, "not found"):
            native.update_pose("missing", IDENTITY_POSE)
        with self.assertRaisesRegex(ValueError, "not found"):
            native.set_enabled("missing", False)
        with self.assertRaisesRegex(ValueError, "not found"):
            native.set_layers("missing", 1)
        with self.assertRaisesRegex(ValueError, "not found"):
            native.remove("missing")
        with self.assertRaisesRegex(ValueError, "2\\*\\*32|4294967296"):
            native.set_layers("sphere", 2**32)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            native.add_sphere("", IDENTITY_POSE, 0.1)
        token = native.handle("sphere")
        self.assertEqual(native.obstacle_name(token), "sphere")
        distance = native.signed_distance_token(token, [1, 0, 0])
        self.assertLess(distance, 0.0)
        native.remove("sphere")
        # A stale handle is live scene state, not a caller-supplied value, so the
        # category split raises RuntimeError; the context text is unchanged.
        with self.assertRaisesRegex(RuntimeError, "stale"):
            native.obstacle_name(token)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            native.signed_distance_token(token, [1, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            native.remove_handle(token)
        native.clear()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            native.obstacle_name(token)

    def test_mesh_file_and_voxel_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            obj_path = Path(directory) / "tri.obj"
            obj_path.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8"
            )
            native = _native.NativeScene(cuboid=0, mesh=1)
            native.add_mesh_file("tri", IDENTITY_POSE, str(obj_path))
            self.assertEqual(native.names(), ["tri"])
            self.assertLess(native.signed_distance("tri", [0.2, 0.2, 0.0]), 0.1)
            with self.assertRaises(FileNotFoundError):
                _native.NativeScene(cuboid=0, mesh=1).add_mesh_file(
                    "missing", IDENTITY_POSE, str(Path(directory) / "missing.obj")
                )
        native = _native.NativeScene(voxel=1, voxels_per_grid=8)
        with self.assertRaisesRegex(ValueError, "feature count|expects"):
            native.add_voxel_grid("v", IDENTITY_POSE, [2, 2, 2], 0.1, [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "positive"):
            native.add_voxel_grid("v", IDENTITY_POSE, [0, 2, 2], 0.1, [0.0] * 8)
        native.add_voxel_grid("v", IDENTITY_POSE, [2, 2, 2], 0.1, [0.5] * 8)
        self.assertEqual(native.count_kind("voxel"), 1)


class SceneDataTest(unittest.TestCase):
    def test_full_scene_roundtrip_and_snapshot(self) -> None:
        scene = Scene()
        for obstacle in sample_obstacles():
            scene.add_obstacle(obstacle)
        data = SceneData.from_scene_cfg(scene, DeviceCfg())
        self.assertIs(data.scene_model, scene)
        self.assertEqual(
            data.get_obstacle_names(),
            ["table", "capsule", "cylinder", "mesh", "voxel", "ball"],
        )
        for name in data.get_obstacle_names():
            self.assertTrue(data.check_obstacle_exists(name), name)
        self.assertFalse(data.check_obstacle_exists("missing"))
        self.assertEqual(
            data.get_active_types(),
            {
                "cuboid": True,
                "capsule": True,
                "cylinder": True,
                "mesh": True,
                "voxel": True,
            },
        )
        self.assertIsNotNone(data.cuboids)
        self.assertIsNotNone(data.capsules)
        self.assertIsNotNone(data.cylinders)
        self.assertIsNotNone(data.meshes)
        self.assertIsNotNone(data.voxels)
        self.assertEqual(len(data.get_valid_data()), 5)
        self.assertTrue(data.has_cuboids())
        self.assertTrue(data.has_meshes())
        native = data._native_env(0)
        self.assertEqual(native.kind_of("ball"), "sphere")
        snapshot = data._snapshot_native()
        scene.remove_obstacle("table")
        del scene
        self.assertIn("table", snapshot.names())
        self.assertEqual(snapshot.count_kind("cuboid"), 1)
        self.assertAlmostEqual(
            snapshot.signed_distance("table", [0, 0, 0]), 0.45, places=5
        )
        self.assertGreater(data._native_env(0).signed_distance("ball", [0, 0, 0]), 0.0)

        native.update_pose("ball", [2, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(
            data._native_env(0).pose("ball"), [2, 0, 0, 1, 0, 0, 0]
        )
        data.enable_obstacle("ball", False)
        self.assertFalse(data._native_env(0).is_enabled("ball"))
        data.set_obstacle_layers("ball", 9)
        self.assertEqual(data._native_env(0).layers("ball"), 9)
        clone = data.clone()
        self.assertIsNot(clone, data)
        self.assertIsNot(clone._native_env(0), data._native_env(0))
        clone.update_obstacle_pose("ball", Pose.from_list([3, 0, 0, 1, 0, 0, 0]))
        np.testing.assert_allclose(
            data._native_env(0).pose("ball"), [2, 0, 0, 1, 0, 0, 0]
        )
        self.assertEqual(clone.get_obstacle_names(), data.get_obstacle_names())
        self.assertEqual(clone._native_env(0).layers("ball"), 9)
        clone.clear()
        self.assertEqual(clone.get_obstacle_names(), [])
        self.assertNotEqual(data.get_obstacle_names(), [])

    def test_add_remove_mutate_for_all_six_kinds(self) -> None:
        scene = Scene()
        for obstacle in sample_obstacles():
            scene.add_obstacle(obstacle)
        data = SceneData.from_scene_cfg(scene, DeviceCfg())
        data.clear()
        self.assertEqual(len(data._native_env(0)), 0)
        obstacles = sample_obstacles()
        for obstacle in obstacles:
            index = data.add_obstacle(obstacle)
            self.assertEqual(index, 0, obstacle.name)
        with self.assertRaisesRegex(ValueError, "already exists"):
            data.add_obstacle(obstacles[0])
        with self.assertRaisesRegex(ValueError, "capacity"):
            data.add_obstacle(
                Cuboid(name="other", pose=IDENTITY_POSE, dims=[1, 1, 1])
            )
        for obstacle in obstacles:
            self.assertTrue(data.check_obstacle_exists(obstacle.name))
            pose = [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]
            data.update_obstacle_pose(obstacle.name, Pose.from_list(pose))
            np.testing.assert_allclose(
                data._native_env(0).pose(obstacle.name), pose, atol=1e-6
            )
            data.enable_obstacle(obstacle.name, False)
            self.assertFalse(data._native_env(0).is_enabled(obstacle.name))
            data.enable_obstacle(obstacle.name, True)
            self.assertTrue(data._native_env(0).is_enabled(obstacle.name))
            data.set_obstacle_layers(obstacle.name, 3)
            self.assertEqual(data._native_env(0).layers(obstacle.name), 3)
        for obstacle in obstacles:
            data.remove_obstacle(obstacle.name)
            self.assertFalse(data.check_obstacle_exists(obstacle.name))
        self.assertEqual(data.get_obstacle_names(), [])
        data.clear()
        with self.assertRaisesRegex(ValueError, "not found"):
            data.update_obstacle_pose("missing", Pose.from_list(IDENTITY_POSE))
        with self.assertRaisesRegex(ValueError, "not found"):
            data.enable_obstacle("missing", True)
        with self.assertRaisesRegex(ValueError, "not found"):
            data.set_obstacle_layers("missing", 1)
        with self.assertRaisesRegex(ValueError, "not found"):
            data.remove_obstacle("missing")
        with self.assertRaisesRegex(ValueError, "collision layers"):
            data.set_obstacle_layers("table", -1)
        with self.assertRaisesRegex(ValueError, "bool"):
            data.enable_obstacle("table", 1)  # type: ignore[arg-type]

    def test_capacity_overflow_and_failed_load_preserve_old_scene(self) -> None:
        one = Scene(cuboid=[Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1])])
        data = SceneData.from_scene_cfg(one, DeviceCfg())
        two = Scene(
            cuboid=[
                Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1]),
                Cuboid(name="b", pose=IDENTITY_POSE, dims=[1, 1, 1]),
            ]
        )
        with self.assertRaisesRegex(ValueError, "capacity"):
            data.load_from_scene_cfg(two)
        self.assertEqual(data.get_obstacle_names(), ["a"])
        self.assertEqual(data._native_env(0).count_kind("cuboid"), 1)
        duplicate = Scene(
            cuboid=[
                Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1]),
                Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1]),
            ]
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            SceneData.from_scene_cfg(duplicate, DeviceCfg())
        with self.assertRaisesRegex(ValueError, "capacity"):
            SceneData.from_scene_cfg(
                one,
                DeviceCfg(),
                cuboid_cache=0,
            )
        cache = SceneData.create_cache(
            num_envs=1,
            device_cfg=DeviceCfg(),
            cuboid_cache=1,
            mesh_cache=0,
            voxel_cache={"layers": 1, "dims": [0.2, 0.2, 0.2], "voxel_size": 0.1},
        )
        self.assertIsNotNone(cache.cuboids)
        self.assertIsNone(cache.meshes)
        self.assertIsNotNone(cache.voxels)
        self.assertEqual(cache._voxels_per_grid, 8)
        cache.add_obstacle(Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1]))
        with self.assertRaisesRegex(ValueError, "capacity"):
            cache.add_obstacle(Cuboid(name="b", pose=IDENTITY_POSE, dims=[1, 1, 1]))
        with self.assertRaisesRegex(ValueError, "cache not initialized"):
            cache.add_obstacle(Sphere(name="s", pose=IDENTITY_POSE, radius=0.1))
        cache.clear()
        self.assertEqual(cache.get_obstacle_names(), [])
        with self.assertRaisesRegex(ImportError, "warp"):
            cache.to_warp()

    def test_load_from_scene_cfg_into_existing_storage(self) -> None:
        data = SceneData.create_cache(
            num_envs=2,
            device_cfg=DeviceCfg(),
            cuboid_cache=2,
            capsule_cache=1,
            cylinder_cache=1,
            mesh_cache=1,
        )
        scene = Scene(
            cuboid=[Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1])],
            capsule=[Capsule(name="cap", pose=IDENTITY_POSE, radius=0.1)],
        )
        data.load_from_scene_cfg(scene, env_idx=1, store_reference=True)
        self.assertIs(data.scene_model, scene)
        self.assertEqual(data.get_obstacle_names(0), [])
        self.assertEqual(data.get_obstacle_names(1), ["a", "cap"])
        with self.assertRaisesRegex(ValueError, "outside"):
            data.get_obstacle_names(2)
        with self.assertRaisesRegex(ValueError, "outside"):
            data.load_from_scene_cfg(scene, env_idx=-1)
        data.clear(env_idx=1)
        self.assertEqual(data.get_obstacle_names(1), [])
        with self.assertRaisesRegex(ValueError, "outside"):
            data.clear(env_idx=5)

    def test_from_scene_cfg_env_selection_and_batch(self) -> None:
        scene = Scene(
            sphere=[
                Sphere(name="s1", pose=IDENTITY_POSE, radius=0.1),
                Sphere(name="s2", pose=[1, 0, 0, 1, 0, 0, 0], radius=0.1),
            ]
        )
        data = SceneData.from_scene_cfg(scene, DeviceCfg(), num_envs=2, env_idx=1)
        self.assertEqual(data.num_envs, 2)
        self.assertEqual(data.get_obstacle_names(0), [])
        self.assertEqual(data.get_obstacle_names(1), ["s1", "s2"])
        with self.assertRaisesRegex(ValueError, "outside"):
            SceneData.from_scene_cfg(scene, DeviceCfg(), num_envs=2, env_idx=2)

        first = Scene(cuboid=[Cuboid(name="a", pose=IDENTITY_POSE, dims=[1, 1, 1])])
        second = Scene(
            cuboid=[Cuboid(name="b", pose=IDENTITY_POSE, dims=[1, 1, 1])],
            sphere=[Sphere(name="s", pose=IDENTITY_POSE, radius=0.2)],
        )
        batch = SceneData.from_batch_scene_cfg([first, second], DeviceCfg())
        self.assertEqual(batch.num_envs, 2)
        self.assertEqual(batch.get_obstacle_names(0), ["a"])
        self.assertEqual(batch.get_obstacle_names(1), ["b", "s"])
        self.assertIsInstance(batch.scene_model, list)
        batch.update_obstacle_pose(
            "b", Pose.from_list([2, 2, 2, 1, 0, 0, 0]), env_idx=1
        )
        np.testing.assert_allclose(
            batch._native_env(1).pose("b"), [2, 2, 2, 1, 0, 0, 0]
        )
        with self.assertRaisesRegex(ValueError, "non-empty"):
            SceneData.from_batch_scene_cfg([], DeviceCfg())
        with self.assertRaisesRegex(ValueError, "capacity"):
            SceneData.from_batch_scene_cfg([first, second], DeviceCfg(), cuboid_cache=0)

    def test_constructor_validation_and_lists(self) -> None:
        cuboid = Cuboid(name="c", pose=IDENTITY_POSE, dims=[1, 1, 1])
        data = SceneData(cuboids=[cuboid], num_envs=1, device_cfg=DeviceCfg())
        self.assertEqual(data.get_obstacle_names(), ["c"])
        self.assertEqual(data._native_env(0).kind_of("c"), "cuboid")
        self.assertIsNotNone(data.cuboids)
        for kwargs in (
            {"num_envs": 0},
            {"num_envs": True},
            {"device_cfg": "cpu"},
            {"cuboids": "bad"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SceneData(**kwargs)
        with self.assertRaises(ValueError):
            SceneData.create_cache(0, DeviceCfg())
        with self.assertRaises(ValueError):
            SceneData.create_cache(
                1, DeviceCfg(), voxel_cache={"layers": 0}
            )

    def test_scene_data_methods_bound_signatures(self) -> None:
        for name in (
            "get_valid_data",
            "create_cache",
            "from_scene_cfg",
            "from_batch_scene_cfg",
            "add_obstacle",
            "set_obstacle_layers",
            "update_obstacle_pose",
            "enable_obstacle",
            "get_obstacle_names",
            "check_obstacle_exists",
            "clear",
            "load_from_scene_cfg",
            "has_cuboids",
            "has_capsules",
            "has_cylinders",
            "has_meshes",
            "has_voxels",
            "get_active_types",
            "to_warp",
        ):
            self.assertTrue(callable(getattr(SceneData, name)), name)
        self.assertIsInstance(inspect.getattr_static(SceneData, "create_cache"), classmethod)
        self.assertIsInstance(inspect.getattr_static(SceneData, "from_scene_cfg"), classmethod)
        self.assertIsInstance(
            inspect.getattr_static(SceneData, "from_batch_scene_cfg"), classmethod
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
