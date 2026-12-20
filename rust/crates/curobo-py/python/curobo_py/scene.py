# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scene configuration, obstacle types, and fixed-capacity scene data.

The obstacle dataclasses keep cuRobo's public constructor and field layout while
storing geometry as numpy arrays or sequences. ``SceneData`` owns one native
``curobo_collision::Scene`` per environment through ``curobo_py._native``, with
fixed per-type capacities and a name-to-handle index; every mutation is applied
to an owned snapshot so later edits to a Python ``Scene`` cannot affect it.
``trimesh``, ``warp`` and ``torch`` are never imported by this module.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _native
from ._compat import as_numpy, normalize_dtype, to_backend
from ._errors import import_error, not_implemented_error, value_error
from .sphere_fit import SphereFitType
from .types import DeviceCfg, Pose

__all__ = [
    "Scene",
    "SceneData",
    "Obstacle",
    "Cuboid",
    "Sphere",
    "Capsule",
    "Cylinder",
    "Mesh",
    "VoxelGrid",
]

_TRIMESH = (
    "trimesh is an optional dependency and is not imported by curobo_py; "
    "the operation requires a trimesh mesh"
)


def _type_name(value: Any) -> str:
    return type(value).__name__


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise value_error(context, f"expected a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(context, f"expected a finite number, got {value!r}")
    return number


def _positive_float(value: Any, context: str) -> float:
    number = _finite_float(value, context)
    if number <= 0.0:
        raise value_error(context, f"must be positive, got {value!r}")
    return number


def _non_negative_float(value: Any, context: str) -> float:
    number = _finite_float(value, context)
    if number < 0.0:
        raise value_error(context, f"must be non-negative, got {value!r}")
    return number


def _non_negative_int(value: Any, context: str) -> int:
    if not _is_integer(value):
        raise value_error(context, f"expected an integer, got {value!r}")
    number = int(value)
    if number < 0:
        raise value_error(context, f"must be non-negative, got {value!r}")
    return number


def _positive_int(value: Any, context: str) -> int:
    number = _non_negative_int(value, context)
    if number == 0:
        raise value_error(context, f"must be positive, got {value!r}")
    return number


def _vec_values(value: Any, context: str, length: int) -> List[float]:
    array = as_numpy(value, name=context)
    if array.size != length:
        raise value_error(
            context, f"expected {length} values, got shape {tuple(array.shape)}"
        )
    return [float(entry) for entry in array.reshape(-1).tolist()]


def _pose_values(value: Any, context: str) -> List[float]:
    if isinstance(value, Pose):
        if value.position is None or value.quaternion is None:
            raise value_error(context, "Pose requires position and quaternion")
        values = value.tolist()
    else:
        array = as_numpy(value, name=context)
        if array.size != 7:
            raise value_error(
                context, f"expected 7 values, got shape {tuple(array.shape)}"
            )
        values = [float(entry) for entry in array.reshape(-1).tolist()]
    if len(values) != 7:
        raise value_error(
            context, f"expected a single pose with 7 values, got {len(values)}"
        )
    return [float(entry) for entry in values]


def _resolve_asset_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    try:
        from .content import get_assets_path
    except ImportError:
        return path
    try:
        assets = get_assets_path()
    except FileNotFoundError:
        return path
    return str(assets / path)


def _as_index_array(value: Any, context: str) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        try:
            value = value.numpy()
        except (TypeError, RuntimeError) as error:
            raise value_error(context, f"could not convert faces to numpy: {error}") from error
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(context, f"could not convert faces to an array: {error}") from error
    if array.dtype.kind not in ("i", "u"):
        raise value_error(
            context, f"expected an integer array, got dtype {array.dtype}"
        )
    if array.ndim == 1:
        if array.size % 3 != 0:
            raise value_error(
                context, f"flat face index list length must be a multiple of 3, got {array.size}"
            )
        array = array.reshape(-1, 3)
    elif array.ndim != 2 or array.shape[1] != 3:
        raise value_error(
            context, f"must have shape (M, 3), got {tuple(array.shape)}"
        )
    if array.shape[0] < 1:
        raise value_error(context, "must contain at least one triangle")
    return np.ascontiguousarray(array, dtype=np.uint32)


def _mesh_arrays(
    vertices: Any, faces: Any
) -> Tuple[np.ndarray, np.ndarray]:
    if faces is None:
        if hasattr(vertices, "vertices") and hasattr(vertices, "faces"):
            mesh = vertices
            vertices = mesh.vertices
            faces = mesh.faces
        elif isinstance(vertices, dict) and "vertices" in vertices and "faces" in vertices:
            faces = vertices["faces"]
            vertices = vertices["vertices"]
        elif (
            isinstance(vertices, tuple)
            and len(vertices) == 2
            and not isinstance(vertices[0], (int, float, np.integer, np.floating))
        ):
            vertices, faces = vertices
    if vertices is None or faces is None:
        raise value_error("Mesh", "requires vertices and faces")
    vertex_array = as_numpy(vertices, name="Mesh.vertices")
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise value_error(
            "Mesh.vertices",
            f"must have shape (N, 3), got {tuple(vertex_array.shape)}",
        )
    if vertex_array.shape[0] < 1:
        raise value_error("Mesh.vertices", "must contain at least 1 vertex")
    face_array = _as_index_array(faces, "Mesh.faces")
    if int(face_array.min()) < 0 or int(face_array.max()) >= vertex_array.shape[0]:
        raise value_error(
            "Mesh.faces",
            f"triangle indices must be in [0, {vertex_array.shape[0]})",
        )
    return vertex_array, face_array


def _voxel_spec(grid: "VoxelGrid") -> Tuple[List[int], float, np.ndarray]:
    dims = _vec_values(grid.dims, "VoxelGrid.dims", 3)
    if any(value <= 0.0 for value in dims):
        raise value_error("VoxelGrid.dims", f"dimensions must be positive, got {grid.dims!r}")
    voxel_size = _positive_float(grid.voxel_size, "VoxelGrid.voxel_size")
    counts = [int(round(value / voxel_size)) for value in dims]
    if any(count <= 0 for count in counts):
        raise value_error(
            "VoxelGrid.dims",
            f"dimensions {dims!r} with voxel_size {voxel_size!r} give empty grid counts {counts}",
        )
    if grid.feature_tensor is None:
        raise value_error(
            "VoxelGrid.feature_tensor", "must be set before adding to a scene"
        )
    feature = as_numpy(grid.feature_tensor, name="VoxelGrid.feature_tensor").reshape(-1)
    expected = counts[0] * counts[1] * counts[2]
    if feature.size != expected:
        raise value_error(
            "VoxelGrid.feature_tensor",
            f"expected {expected} values for grid {counts}, got {feature.size}",
        )
    return counts, voxel_size, feature


def _require_name(name: Any, context: str) -> str:
    if not isinstance(name, str) or not name:
        raise value_error(context, f"expected a non-empty string name, got {name!r}")
    return name


class _ObstacleStore:
    """Capacity marker for one obstacle category of a ``SceneData``."""

    def __init__(
        self, kind: str, capacity: int, *, voxels_per_grid: int = 0
    ) -> None:
        self.kind = kind
        self.capacity = int(capacity)
        self.voxels_per_grid = int(voxels_per_grid)

    def copy(self) -> "_ObstacleStore":
        return _ObstacleStore(
            self.kind, self.capacity, voxels_per_grid=self.voxels_per_grid
        )


@dataclass
class Material:
    """Material properties of an obstacle, useful for rendering."""

    metallic: float = 0.0
    roughness: float = 0.4


@dataclass
class Obstacle:
    """Base class for all obstacles."""

    #: Unique name of obstacle.
    name: str
    #: Pose of obstacle as [x, y, z, qw, qx, qy, qz].
    pose: Optional[List[float]] = None
    #: Scale obstacle; only used by mesh-like obstacles.
    scale: Optional[List[float]] = None
    #: Color of obstacle used by visualization.
    color: Optional[List[float]] = None
    #: Texture name for the obstacle.
    texture_id: Optional[str] = None
    #: Texture to apply to obstacle in visualization.
    texture: Optional[str] = None
    #: Material properties to apply in visualization.
    material: Material = field(default_factory=Material)
    #: Device and floating point precision configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh mesh; subclasses implement this when trimesh exists."""
        raise NotImplementedError("Obstacle subclass must implement get_trimesh_mesh")

    def save_as_mesh(self, file_path: str, transform_with_pose: bool = False) -> Any:
        """Save obstacle as a mesh file; requires trimesh for mesh export."""
        self.get_trimesh_mesh(
            process=not (
                getattr(self, "texture_uvs", None) is not None
                and getattr(self, "texture_image", None) is not None
            ),
            transform_with_pose=transform_with_pose,
        )
        return None

    def get_cuboid(self) -> "Cuboid":
        """Return an oriented bounding box; requires trimesh geometry."""
        self.get_trimesh_mesh()
        raise NotImplementedError("Obstacle.get_cuboid requires trimesh geometry")

    def get_mesh(self, process: bool = True) -> "Mesh":
        """Return the obstacle as a mesh; requires trimesh geometry."""
        self.get_trimesh_mesh(process=process)
        raise NotImplementedError("Obstacle.get_mesh requires trimesh geometry")

    def get_transform_matrix(self) -> np.ndarray:
        """Return the 4x4 homogeneous transform matrix for this obstacle pose."""
        matrix = Pose.from_list(_pose_values(self.pose, "Obstacle.pose")).get_numpy_matrix()
        return np.ascontiguousarray(matrix.reshape(4, 4), dtype=np.float32)

    def get_sphere(self, n: int = 1) -> "Sphere":
        """Fit one sphere using the obstacle's oriented bounding box."""
        obb = self.get_cuboid()
        return Sphere(
            name="m_sphere",
            pose=obb.pose,
            position=obb.pose[:3],
            radius=min(obb.dims),
            device_cfg=self.device_cfg,
        )

    def get_bounding_spheres(
        self,
        num_spheres: Optional[int] = None,
        surface_radius: float = 0.002,
        fit_type: SphereFitType = SphereFitType.MORPHIT,
        pre_transform_pose: Optional[Pose] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> List["Sphere"]:
        """Fit bounding spheres from a mesh; requires trimesh geometry."""
        self.get_trimesh_mesh()
        raise NotImplementedError("Obstacle.get_bounding_spheres requires trimesh geometry")


@dataclass
class Cuboid(Obstacle):
    """Represent obstacle as an oriented cuboid."""

    #: Dimensions of cuboid in meters [x_length, y_length, z_length].
    dims: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def __post_init__(self) -> None:
        """Post initialization checks that a pose was set."""
        if self.pose is None:
            raise value_error("Cuboid", "Cuboid Obstacle requires Pose")

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh box; trimesh is not required by curobo_py."""
        raise import_error("Cuboid.get_trimesh_mesh", _TRIMESH)


@dataclass
class Sphere(Obstacle):
    """Obstacle represented as a sphere."""

    #: Radius of sphere in meters.
    radius: float = 0.0
    #: Position is deprecated, use pose instead.
    position: Optional[List[float]] = None

    def __post_init__(self) -> None:
        """Synchronize the deprecated position with the pose translation."""
        if self.position is not None:
            position = [float(value) for value in self.position]
            self.pose = position + [1.0, 0.0, 0.0, 0.0]
        if self.pose is not None:
            pose = [float(value) for value in self.pose]
            self.position = pose[:3]

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh icosphere; trimesh is not required by curobo_py."""
        raise import_error("Sphere.get_trimesh_mesh", _TRIMESH)

    def get_cuboid(self) -> Cuboid:
        """Return an oriented bounding box; requires trimesh geometry."""
        self.get_trimesh_mesh()
        raise NotImplementedError("Sphere.get_cuboid requires trimesh geometry")


@dataclass
class Capsule(Obstacle):
    """Obstacle represented as a capsule."""

    #: Radius of capsule in meters.
    radius: float = 0.0
    #: Base of capsule in meters [x, y, z].
    base: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: Tip of capsule in meters [x, y, z].
    tip: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh capsule; trimesh is not required by curobo_py."""
        raise import_error("Capsule.get_trimesh_mesh", _TRIMESH)


@dataclass
class Cylinder(Obstacle):
    """Obstacle represented as a finite cylinder."""

    #: Radius of cylinder in meters.
    radius: float = 0.0
    #: Height of cylinder in meters.
    height: float = 0.0

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh cylinder; trimesh is not required by curobo_py."""
        raise import_error("Cylinder.get_trimesh_mesh", _TRIMESH)


@dataclass
class Mesh(Obstacle):
    """Obstacle represented as a mesh from a file, arrays or duck-typed mesh."""

    #: Path to mesh file.
    file_path: Optional[str] = None
    #: Full mesh as a string; loading from this is not implemented.
    file_string: Optional[str] = None
    #: Path to a URDF file.
    urdf_path: Optional[str] = None
    #: Vertices of mesh.
    vertices: Optional[Any] = None
    #: Faces of mesh.
    faces: Optional[Any] = None
    #: Vertex colors of mesh in [0, 1].
    vertex_colors: Optional[List[List[float]]] = None
    #: Vertex normals of mesh.
    vertex_normals: Optional[List[List[float]]] = None
    #: Per-vertex UV coordinates for textured visualization/export.
    texture_uvs: Optional[Any] = None
    #: Texture image for texture_uvs.
    texture_image: Optional[Any] = None
    #: Face colors of mesh in [0, 1].
    face_colors: Optional[List[List[float]]] = None

    def __post_init__(self) -> None:
        """Resolve asset paths, duck-type mesh inputs, and apply scale."""
        if self.file_path is not None:
            self.file_path = _resolve_asset_path(str(self.file_path))
        if self.urdf_path is not None:
            self.urdf_path = _resolve_asset_path(str(self.urdf_path))
        if self.faces is None and self.vertices is not None:
            if hasattr(self.vertices, "vertices") and hasattr(self.vertices, "faces"):
                mesh = self.vertices
                self.vertices = mesh.vertices
                self.faces = mesh.faces
            elif isinstance(self.vertices, dict) and "vertices" in self.vertices and "faces" in self.vertices:
                self.faces = self.vertices["faces"]
                self.vertices = self.vertices["vertices"]
            elif (
                isinstance(self.vertices, tuple)
                and len(self.vertices) == 2
                and not isinstance(
                    self.vertices[0], (int, float, np.integer, np.floating)
                )
            ):
                vertices, faces = self.vertices
                self.vertices = vertices
                self.faces = faces
        if self.scale is not None and self.vertices is not None:
            scale = np.ravel(as_numpy(self.scale, name="Mesh.scale")).astype(
                np.float32, copy=False
            )
            vertices = as_numpy(self.vertices, name="Mesh.vertices")
            self.vertices = (scale * vertices).astype(np.float32, copy=False)
            self.scale = None
        if self.vertices is not None and self.faces is not None:
            _mesh_arrays(self.vertices, self.faces)

    @classmethod
    def from_polygon_faces(
        cls,
        name: str,
        vertices: List[List[float]],
        faces: List[int],
        face_counts: List[int],
        pose: Optional[List[float]] = None,
        scale: Optional[List[float]] = None,
        color: Optional[List[float]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
        **kwargs: Any,
    ) -> "Mesh":
        """Create a mesh from flat polygon face data."""
        triangle_faces = _triangulate_faces(vertices, faces, face_counts)
        return cls(
            name=name,
            pose=pose,
            scale=scale,
            color=color,
            vertices=vertices,
            faces=triangle_faces,
            device_cfg=device_cfg,
            **kwargs,
        )

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ) -> Any:
        """Create a trimesh mesh; trimesh is not required by curobo_py."""
        raise import_error("Mesh.get_trimesh_mesh", _TRIMESH)

    def to_cpu(self) -> "Mesh":
        """Return this mesh on CPU storage (numpy arrays are already on CPU)."""
        return self

    def to_gpu(self) -> "Mesh":
        """GPU mesh storage is not available in stage 1."""
        raise not_implemented_error(
            "Mesh.to_gpu", "GPU tensors are not supported in stage 1; use numpy arrays"
        )

    def update_material(self) -> None:
        """Load color material from a mesh file; requires trimesh."""
        if (
            self.color is None
            and self.vertex_colors is None
            and self.face_colors is None
            and self.file_path is not None
        ):
            raise import_error("Mesh.update_material", _TRIMESH)
        return None

    def get_mesh_data(self, process: bool = True) -> Tuple[Any, Any]:
        """Return mesh vertices and triangle faces."""
        if self.file_path is not None:
            path = str(self.file_path)
            if not path.lower().endswith(".obj"):
                raise import_error(
                    "Mesh.get_mesh_data",
                    f"loading {path!r} requires trimesh; only OBJ mesh files are supported",
                )
            return _load_obj_arrays(path)
        if self.vertices is not None and self.faces is not None:
            return self.vertices, self.faces
        if self.file_string is not None:
            raise not_implemented_error(
                "Mesh.get_mesh_data", "loading from file_string is not supported"
            )
        raise value_error("Mesh.get_mesh_data", "No Mesh object found")

    @staticmethod
    def from_pointcloud(
        pointcloud: np.ndarray,
        pitch: float = 0.02,
        name: str = "world_pc",
        pose: List[float] = [0, 0, 0, 1, 0, 0, 0],
        filter_close_points: float = 0.0,
    ) -> "Mesh":
        """Create a mesh from a pointcloud via voxel surface extraction."""
        pitch_value = _positive_float(pitch, "Mesh.from_pointcloud.pitch")
        filter_value = _non_negative_float(
            filter_close_points, "Mesh.from_pointcloud.filter_close_points"
        )
        points = as_numpy(pointcloud, name="Mesh.from_pointcloud.pointcloud")
        if points.ndim != 2 or points.shape[1] != 3:
            raise value_error(
                "Mesh.from_pointcloud.pointcloud",
                f"must have shape (N, 3), got {tuple(points.shape)}",
            )
        if filter_value > 0.0:
            distances = np.linalg.norm(points, axis=-1)
            points = points[distances > filter_value]
        if len(points) == 0:
            return Mesh(name, pose=pose, vertices=[[0, 0, 0]], faces=[0, 0, 0])

        pts = np.asarray(points, dtype=np.float32)
        origin = pts.min(axis=0) - np.float32(pitch_value)
        ijk = np.floor((pts - origin) / np.float32(pitch_value)).astype(np.int64)
        grid_shape = ijk.max(axis=0) + 3
        occupied = np.zeros(grid_shape, dtype=bool)
        occupied[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        face_templates = np.array(
            [
                [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]],
                [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]],
                [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]],
                [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
                [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]],
            ],
            dtype=np.int64,
        )
        verts_list: List[np.ndarray] = []
        faces_list: List[np.ndarray] = []
        vertex_index = 0
        axis_shifts = [
            (0, 1, 0, 1),
            (0, -1, 0, 1),
            (1, 1, 2, 3),
            (1, -1, 2, 3),
            (2, 1, 4, 5),
            (2, -1, 4, 5),
        ]
        for axis, direction, neg_tpl, pos_tpl in axis_shifts:
            shifted = np.roll(occupied, -direction, axis=axis)
            boundary = occupied & ~shifted
            tpl = face_templates[pos_tpl if direction > 0 else neg_tpl]
            coords = np.argwhere(boundary)
            if len(coords) == 0:
                continue
            quad_verts = coords[:, None, :] + tpl[None, :, :]
            quad_verts = quad_verts.reshape(-1, 3).astype(np.float32) * np.float32(
                pitch_value
            ) + origin.astype(np.float32)
            count = len(coords)
            indices = np.arange(count) * 4 + vertex_index
            tri_faces = np.column_stack(
                [
                    indices,
                    indices + 1,
                    indices + 2,
                    indices,
                    indices + 2,
                    indices + 3,
                ]
            ).reshape(-1, 3)
            verts_list.append(quad_verts)
            faces_list.append(tri_faces)
            vertex_index += count * 4

        if not verts_list:
            return Mesh(name, pose=pose, vertices=[[0, 0, 0]], faces=[0, 0, 0])
        all_verts = np.concatenate(verts_list, axis=0)
        all_faces = np.concatenate(faces_list, axis=0)
        return Mesh(
            name,
            pose=pose,
            vertices=all_verts.tolist(),
            faces=all_faces.flatten().tolist(),
        )


@dataclass
class VoxelGrid(Obstacle):
    """Voxel grid representation of an obstacle containing ESDF features."""

    #: Dimensions of voxel grid in meters [x_length, y_length, z_length].
    dims: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: Voxel size in meters.
    voxel_size: float = 0.02
    #: Feature tensor of voxel grid, typically ESDF.
    feature_tensor: Optional[Any] = None
    #: XYZR tensor of voxel grid.
    xyzr_tensor: Optional[Any] = None
    #: Data type of feature tensor.
    feature_dtype: Any = "float32"

    def __post_init__(self) -> None:
        """Normalize the feature dtype and infer it from feature_tensor."""
        if self.feature_tensor is not None:
            dtype = getattr(self.feature_tensor, "dtype", self.feature_dtype)
            self.feature_dtype = normalize_dtype(
                dtype, context="VoxelGrid.feature_dtype"
            )
        elif self.feature_dtype is not None:
            self.feature_dtype = normalize_dtype(
                self.feature_dtype, context="VoxelGrid.feature_dtype"
            )

    def get_grid_shape(self) -> Tuple[List[int], List[float], List[float]]:
        """Return voxel counts, grid lower corner and grid upper corner."""
        bounds = [float(value) for value in self.dims]
        if len(bounds) != 3:
            raise value_error("VoxelGrid.dims", f"expected 3 values, got {self.dims!r}")
        voxel_size = _positive_float(self.voxel_size, "VoxelGrid.voxel_size")
        grid_shape = [round(value / voxel_size) for value in bounds]
        low = [-bounds[0] / 2.0, -bounds[1] / 2.0, -bounds[2] / 2.0]
        high = [bounds[0] / 2.0, bounds[1] / 2.0, bounds[2] / 2.0]
        return grid_shape, low, high

    def create_xyzr_tensor(
        self, transform_to_origin: bool = False, device_cfg: DeviceCfg = DeviceCfg()
    ) -> Any:
        """Create an XYZR tensor of voxel centers with r set to zero."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "device_cfg",
                f"expected a DeviceCfg instance, got {_type_name(device_cfg)}",
            )
        trange, _, _ = self.get_grid_shape()
        if any(count <= 0 for count in trange):
            return to_backend(
                np.zeros((0, 4), dtype=np.float32),
                backend=device_cfg.tensor_backend,
                device=device_cfg.device,
                dtype=device_cfg.dtype,
                name="VoxelGrid.create_xyzr_tensor",
            )
        voxel_size = float(self.voxel_size)
        dims = [float(value) for value in self.dims]
        inv_voxel_size = 1.0 / voxel_size
        axes = []
        for axis in range(3):
            values = np.linspace(1.0, trange[axis], trange[axis], dtype=np.float32)
            values = values - np.float32(
                round(0.5 * dims[axis] * inv_voxel_size)
            )
            values = values * np.float32(voxel_size) - np.float32(0.5 * voxel_size)
            axes.append(values.astype(np.float32))
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        xyz = np.stack([grid_x, grid_y, grid_z], axis=-1).reshape(-1, 3).astype(
            np.float32
        )
        if transform_to_origin:
            pose = Pose.from_list(self.pose, device_cfg=device_cfg)
            xyz = np.ascontiguousarray(
                pose.transform_points(xyz), dtype=np.float32
            ).reshape(-1, 3)
        zeros = np.zeros((xyz.shape[0], 1), dtype=np.float32)
        xyzr = np.concatenate([xyz, zeros], axis=1).astype(np.float32)
        return to_backend(
            xyzr,
            backend=device_cfg.tensor_backend,
            device=device_cfg.device,
            dtype=device_cfg.dtype,
            name="VoxelGrid.create_xyzr_tensor",
        )

    def get_occupied_voxels(self, feature_threshold: Optional[float] = None) -> Any:
        """Return voxels whose feature exceeds the threshold."""
        if self.xyzr_tensor is None or self.feature_tensor is None:
            raise value_error(
                "VoxelGrid.get_occupied_voxels",
                "Feature tensor or xyzr tensor is empty",
            )
        if feature_threshold is None:
            threshold = -0.5 * float(self.voxel_size)
        else:
            threshold = _finite_float(
                feature_threshold, "VoxelGrid.get_occupied_voxels.feature_threshold"
            )
        xyzr = as_numpy(self.xyzr_tensor, name="VoxelGrid.xyzr_tensor")
        if xyzr.ndim != 2 or xyzr.shape[1] != 4:
            raise value_error(
                "VoxelGrid.xyzr_tensor",
                f"must have shape (N, 4), got {tuple(xyzr.shape)}",
            )
        features = as_numpy(self.feature_tensor, name="VoxelGrid.feature_tensor").reshape(-1)
        if features.size != xyzr.shape[0]:
            raise value_error(
                "VoxelGrid.feature_tensor",
                f"expected {xyzr.shape[0]} feature values, got {features.size}",
            )
        occupied = xyzr.copy()
        occupied[:, 3] = features
        return occupied[features > np.float32(threshold)]

    def clone(self) -> "VoxelGrid":
        """Clone voxel grid data."""
        pose = None
        if self.pose is not None:
            pose = [float(value) for value in self.pose]
        dims = [float(value) for value in self.dims]
        feature_tensor = None
        if self.feature_tensor is not None:
            if hasattr(self.feature_tensor, "copy"):
                feature_tensor = self.feature_tensor.copy()
            else:
                feature_tensor = list(self.feature_tensor)
        xyzr_tensor = None
        if self.xyzr_tensor is not None:
            if hasattr(self.xyzr_tensor, "copy"):
                xyzr_tensor = self.xyzr_tensor.copy()
            else:
                xyzr_tensor = list(self.xyzr_tensor)
        return VoxelGrid(
            name=self.name,
            pose=pose,
            dims=dims,
            feature_tensor=feature_tensor,
            xyzr_tensor=xyzr_tensor,
            feature_dtype=self.feature_dtype,
            voxel_size=self.voxel_size,
        )


@dataclass
class SceneCfg(Sequence):
    """Representation of a scene world containing typed obstacle lists."""

    #: List of Sphere obstacles.
    sphere: Optional[List[Sphere]] = None
    #: List of Cuboid obstacles.
    cuboid: Optional[List[Cuboid]] = None
    #: List of Capsule obstacles.
    capsule: Optional[List[Capsule]] = None
    #: List of Cylinder obstacles.
    cylinder: Optional[List[Cylinder]] = None
    #: List of Mesh obstacles.
    mesh: Optional[List[Mesh]] = None
    #: List of ESDF voxel grid obstacles.
    voxel: Optional[List[VoxelGrid]] = None
    #: List of all obstacles in world.
    objects: Optional[List[Obstacle]] = None

    def __post_init__(self) -> None:
        """Initialize typed obstacle lists and the combined object list."""
        if self.sphere is None:
            self.sphere = []
        if self.cuboid is None:
            self.cuboid = []
        if self.capsule is None:
            self.capsule = []
        if self.mesh is None:
            self.mesh = []
        if self.cylinder is None:
            self.cylinder = []
        if self.voxel is None:
            self.voxel = []
        if self.objects is None:
            self.objects = (
                self.sphere
                + self.cuboid
                + self.capsule
                + self.mesh
                + self.cylinder
                + self.voxel
            )

    def __len__(self) -> int:
        """Get number of obstacles."""
        return len(self.objects)

    def __getitem__(self, idx: int) -> Obstacle:
        """Get obstacle at index."""
        return self.objects[idx]

    def clone(self) -> "SceneCfg":
        """Clone world configuration with copied typed lists."""
        return SceneCfg(
            cuboid=self.cuboid.copy() if self.cuboid is not None else None,
            sphere=self.sphere.copy() if self.sphere is not None else None,
            mesh=self.mesh.copy() if self.mesh is not None else None,
            capsule=self.capsule.copy() if self.capsule is not None else None,
            cylinder=self.cylinder.copy() if self.cylinder is not None else None,
            voxel=self.voxel.copy() if self.voxel is not None else None,
        )

    @staticmethod
    def create(data_dict: Dict[str, Any]) -> "SceneCfg":
        """Create a scene from a mapping of obstacle type to named parameters."""
        if not isinstance(data_dict, dict):
            raise value_error(
                "Scene.create",
                f"expected a mapping, got {_type_name(data_dict)}",
            )
        builders = {
            "cuboid": Cuboid,
            "sphere": Sphere,
            "mesh": Mesh,
            "capsule": Capsule,
            "cylinder": Cylinder,
            "voxel": VoxelGrid,
        }
        parts: Dict[str, List[Obstacle]] = {}
        for key, cls in builders.items():
            if key not in data_dict:
                continue
            entries = data_dict[key]
            if not isinstance(entries, dict):
                raise value_error(
                    f"Scene.create.{key}",
                    f"expected a mapping of obstacle name to parameters, got {_type_name(entries)}",
                )
            obstacles: List[Obstacle] = []
            for name, params in entries.items():
                if not isinstance(name, str) or not name:
                    raise value_error(
                        f"Scene.create.{key}",
                        f"obstacle names must be non-empty strings, got {name!r}",
                    )
                if not isinstance(params, dict):
                    raise value_error(
                        f"Scene.create.{key}.{name}",
                        f"expected a parameter mapping, got {_type_name(params)}",
                    )
                obstacles.append(cls(name=name, **params))
            parts[key] = obstacles
        return SceneCfg(
            cuboid=parts.get("cuboid"),
            sphere=parts.get("sphere"),
            capsule=parts.get("capsule"),
            cylinder=parts.get("cylinder"),
            mesh=parts.get("mesh"),
            voxel=parts.get("voxel"),
        )

    @staticmethod
    def create_obb_world(current_world: "SceneCfg") -> "SceneCfg":
        """Approximate all obstacles to oriented bounding boxes; requires trimesh."""
        raise import_error("Scene.create_obb_world", _TRIMESH)

    @staticmethod
    def create_mesh_scene(
        current_world: "SceneCfg", process: bool = False
    ) -> "SceneCfg":
        """Convert all obstacles to meshes; requires trimesh."""
        raise import_error("Scene.create_mesh_scene", _TRIMESH)

    @staticmethod
    def create_collision_support_world(
        current_world: "SceneCfg", process: bool = True
    ) -> "SceneCfg":
        """Convert obstacles to collision-supported types; requires trimesh."""
        raise import_error("Scene.create_collision_support_world", _TRIMESH)

    @staticmethod
    def get_scene_graph(
        current_world: "SceneCfg", process_color: bool = True
    ) -> Any:
        """Return a trimesh scene graph of the world; requires trimesh."""
        raise import_error("Scene.get_scene_graph", _TRIMESH)

    @staticmethod
    def create_merged_mesh_world(
        current_world: "SceneCfg",
        process: bool = True,
        process_color: bool = True,
    ) -> "SceneCfg":
        """Merge all obstacles into one mesh; requires trimesh."""
        raise import_error("Scene.create_merged_mesh_world", _TRIMESH)

    def get_obb_world(self) -> "SceneCfg":
        """Get world with all obstacles as oriented bounding boxes; requires trimesh."""
        raise import_error("Scene.get_obb_world", _TRIMESH)

    def get_mesh_world(
        self, merge_meshes: bool = False, process: bool = False
    ) -> "SceneCfg":
        """Get world with all obstacles as meshes; requires trimesh."""
        raise import_error("Scene.get_mesh_world", _TRIMESH)

    def get_collision_check_world(self, mesh_process: bool = False) -> "SceneCfg":
        """Get world converted to supported collision types; requires trimesh."""
        raise import_error("Scene.get_collision_check_world", _TRIMESH)

    def save_scene_as_mesh(
        self,
        file_path: str,
        save_as_scene_graph: bool = False,
        process_color: bool = True,
    ) -> None:
        """Save world as a mesh file; requires trimesh."""
        raise import_error("Scene.save_scene_as_mesh", _TRIMESH)

    def get_cache_dict(self) -> Dict[str, int]:
        """Return obstacle counts used for cache sizing."""
        return {
            "obb": len(self.cuboid),
            "capsule": len(self.capsule),
            "cylinder": len(self.cylinder),
            "mesh": len(self.mesh),
        }

    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Add an obstacle to the appropriate typed list and combined list."""
        if isinstance(obstacle, Mesh):
            self.mesh.append(obstacle)
        elif isinstance(obstacle, Cuboid):
            self.cuboid.append(obstacle)
        elif isinstance(obstacle, Sphere):
            self.sphere.append(obstacle)
        elif isinstance(obstacle, Cylinder):
            self.cylinder.append(obstacle)
        elif isinstance(obstacle, Capsule):
            self.capsule.append(obstacle)
        elif isinstance(obstacle, VoxelGrid):
            self.voxel.append(obstacle)
        else:
            raise value_error(
                "Scene.add_obstacle",
                f"Obstacle type not supported: {_type_name(obstacle)}",
            )
        self.objects.append(obstacle)

    def randomize_color(
        self, r: List[float] = [0, 1], g: List[float] = [0, 1], b: List[float] = [0, 1]
    ) -> None:
        """Randomize obstacle colors within the supplied channel ranges."""
        count = len(self.objects)
        r_values = np.random.uniform(r[0], r[1], count)
        g_values = np.random.uniform(g[0], g[1], count)
        b_values = np.random.uniform(b[0], b[1], count)
        for index, obstacle in enumerate(self.objects):
            obstacle.color = [
                float(r_values[index]),
                float(g_values[index]),
                float(b_values[index]),
                1.0,
            ]

    def add_color(self, rgba: List[float] = [0.0, 0.0, 0.0, 1.0]) -> None:
        """Set the color of all obstacles."""
        for obstacle in self.objects:
            obstacle.color = list(rgba)

    def add_material(self, material: Material = Material()) -> None:
        """Set the material of all obstacles."""
        for obstacle in self.objects:
            obstacle.material = material

    def get_obstacle(self, name: str) -> Optional[Obstacle]:
        """Get an obstacle by name, or ``None`` when no obstacle matches."""
        for obstacle in self.objects:
            if obstacle.name == name:
                return obstacle
        return None

    def remove_obstacle(self, name: str) -> None:
        """Remove the first named obstacle from the combined and typed lists."""
        for index in range(len(self.objects)):
            if self.objects[index].name == name:
                obstacle = self.objects.pop(index)
                for typed_obstacles in (
                    self.sphere,
                    self.cuboid,
                    self.capsule,
                    self.mesh,
                    self.cylinder,
                    self.voxel,
                ):
                    if typed_obstacles is self.objects:
                        continue
                    for typed_index, candidate in enumerate(typed_obstacles):
                        if candidate is obstacle:
                            del typed_obstacles[typed_index]
                            break
                return

    def remove_absolute_paths(self) -> None:
        """Strip a leading slash from obstacle names."""
        for obstacle in self.objects:
            if obstacle.name.startswith("/"):
                obstacle.name = obstacle.name[1:]


# Public cuRobo name for the scene dataclass.
Scene = SceneCfg


def _triangulate_faces(
    vertices: Any, faces: Any, face_counts: Any
) -> List[List[int]]:
    vertex_array = as_numpy(vertices, name="Mesh.from_polygon_faces.vertices")
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise value_error(
            "Mesh.from_polygon_faces.vertices",
            f"must have shape (N, 3), got {tuple(vertex_array.shape)}",
        )
    flat_faces = list(faces)
    counts = list(face_counts)
    if len(flat_faces) == 0:
        return []
    if len(counts) == 0 or sum(int(count) for count in counts) != len(flat_faces):
        raise value_error(
            "Mesh.from_polygon_faces",
            "Face index buffer length does not match face counts: "
            f"{len(flat_faces)} indices for {sum(int(count) for count in counts)} counted vertices",
        )
    vertex_count = vertex_array.shape[0]
    parts: List[Tuple[str, int]] = []
    triangles: List[List[int]] = []
    quads: List[List[int]] = []
    offset = 0
    for count in counts:
        if not _is_integer(count) or int(count) not in (3, 4):
            raise value_error(
                "Mesh.from_polygon_faces",
                f"Unsupported mesh face with {count} vertices; only triangles and quads are supported",
            )
        size = int(count)
        face = [int(value) for value in flat_faces[offset : offset + size]]
        offset += size
        if any(value < 0 or value >= vertex_count for value in face):
            raise value_error(
                "Mesh.from_polygon_faces", "Mesh face index is out of bounds"
            )
        if size == 3:
            parts.append(("triangle", len(triangles)))
            triangles.append(face)
        else:
            parts.append(("quad", len(quads)))
            quads.append(face)

    def _normal(vector: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length == 0.0:
            return np.full(3, np.nan, dtype=np.float32)
        return (vector / length).astype(np.float32)

    quad_triangles: List[List[List[int]]] = []
    for quad in quads:
        v0, v1, v2, v3 = (
            vertex_array[quad[0]],
            vertex_array[quad[1]],
            vertex_array[quad[2]],
            vertex_array[quad[3]],
        )
        n_a1 = _normal(np.cross(v1 - v0, v2 - v0))
        n_a2 = _normal(np.cross(v2 - v0, v3 - v0))
        n_b1 = _normal(np.cross(v3 - v1, v0 - v1))
        n_b2 = _normal(np.cross(v2 - v1, v3 - v1))
        if np.dot(n_a1, n_a2) > np.dot(n_b1, n_b2):
            quad_triangles.append(
                [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
            )
        else:
            quad_triangles.append(
                [[quad[1], quad[3], quad[0]], [quad[1], quad[2], quad[3]]]
            )

    output: List[List[int]] = []
    for kind, index in parts:
        if kind == "triangle":
            output.append(triangles[index])
        else:
            output.extend(quad_triangles[index])
    return output


def _load_obj_arrays(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    vertices: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r", encoding="utf-8") as mesh_file:
        for line_number, raw_line in enumerate(mesh_file, start=1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if parts[0] == "v":
                if len(parts) < 4:
                    raise value_error(
                        "Mesh.get_mesh_data",
                        f"OBJ vertex on line {line_number} has fewer than 3 coordinates",
                    )
                try:
                    vertices.append([float(value) for value in parts[1:4]])
                except ValueError as error:
                    raise value_error(
                        "Mesh.get_mesh_data",
                        f"OBJ vertex on line {line_number} is not numeric: {error}",
                    ) from error
            elif parts[0] == "f":
                if len(parts) < 4:
                    raise value_error(
                        "Mesh.get_mesh_data",
                        f"OBJ face on line {line_number} has fewer than 3 vertices",
                    )
                indices: List[int] = []
                for token in parts[1:]:
                    vertex_token = token.split("/", 1)[0]
                    try:
                        value = int(vertex_token)
                    except ValueError as error:
                        raise value_error(
                            "Mesh.get_mesh_data",
                            f"OBJ face on line {line_number} has an invalid vertex index",
                        ) from error
                    if value > 0:
                        index = value - 1
                    else:
                        index = len(vertices) + value
                    indices.append(index)
                for offset in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[offset], indices[offset + 1]])
    if not vertices or not faces:
        raise value_error("Mesh.get_mesh_data", f"OBJ file {path!r} has no triangles")
    vertex_array = np.ascontiguousarray(vertices, dtype=np.float32)
    face_array = np.ascontiguousarray(faces, dtype=np.uint32)
    if int(face_array.min()) < 0 or int(face_array.max()) >= vertex_array.shape[0]:
        raise value_error("Mesh.get_mesh_data", "OBJ face index is out of bounds")
    return vertex_array, face_array


def _obstacle_kind(obstacle: Any) -> str:
    if isinstance(obstacle, Mesh):
        return "mesh"
    if isinstance(obstacle, Cuboid):
        return "cuboid"
    if isinstance(obstacle, Sphere):
        return "sphere"
    if isinstance(obstacle, Cylinder):
        return "cylinder"
    if isinstance(obstacle, Capsule):
        return "capsule"
    if isinstance(obstacle, VoxelGrid):
        return "voxel"
    raise value_error(
        "SceneData.add_obstacle",
        f"Unsupported obstacle type: {_type_name(obstacle)}",
    )


def _obstacle_pose(obstacle: Obstacle) -> List[float]:
    if isinstance(obstacle, Sphere) and obstacle.pose is None and obstacle.position is not None:
        return _pose_values(
            [float(value) for value in obstacle.position] + [1.0, 0.0, 0.0, 0.0],
            f"{_type_name(obstacle)}.pose",
        )
    return _pose_values(obstacle.pose, f"{_type_name(obstacle)}.pose")


def _add_obstacle_to_native(native: Any, obstacle: Obstacle) -> str:
    kind = _obstacle_kind(obstacle)
    name = _require_name(obstacle.name, f"{_type_name(obstacle)}.name")
    pose = _obstacle_pose(obstacle)
    if kind == "cuboid":
        assert isinstance(obstacle, Cuboid)
        dims = _vec_values(obstacle.dims, "Cuboid.dims", 3)
        native.add_cuboid(name, pose, dims)
    elif kind == "sphere":
        assert isinstance(obstacle, Sphere)
        radius = _non_negative_float(obstacle.radius, "Sphere.radius")
        native.add_sphere(name, pose, radius)
    elif kind == "capsule":
        assert isinstance(obstacle, Capsule)
        radius = _non_negative_float(obstacle.radius, "Capsule.radius")
        base = _vec_values(obstacle.base, "Capsule.base", 3)
        tip = _vec_values(obstacle.tip, "Capsule.tip", 3)
        native.add_capsule(name, pose, radius, base, tip)
    elif kind == "cylinder":
        assert isinstance(obstacle, Cylinder)
        radius = _non_negative_float(obstacle.radius, "Cylinder.radius")
        height = _non_negative_float(obstacle.height, "Cylinder.height")
        native.add_cylinder(name, pose, radius, height)
    elif kind == "mesh":
        assert isinstance(obstacle, Mesh)
        if obstacle.file_path is not None:
            path = str(obstacle.file_path)
            if not path.lower().endswith(".obj"):
                raise import_error(
                    "Mesh.file_path",
                    f"loading {path!r} requires trimesh; only OBJ mesh files are supported",
                )
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            native.add_mesh_file(name, pose, path)
        elif obstacle.vertices is not None and obstacle.faces is not None:
            vertices, faces = _mesh_arrays(obstacle.vertices, obstacle.faces)
            native.add_mesh(name, pose, vertices, faces)
        elif obstacle.file_string is not None:
            raise not_implemented_error(
                "Mesh.file_string", "loading a mesh from file_string is not implemented"
            )
        else:
            raise value_error(
                "Mesh",
                "Mesh requires vertices and faces, or an OBJ file_path",
            )
    else:
        assert isinstance(obstacle, VoxelGrid)
        counts, voxel_size, feature = _voxel_spec(obstacle)
        native.add_voxel_grid(name, pose, counts, voxel_size, feature)
    return kind


def _scene_obstacles(scene: "SceneCfg") -> List[Obstacle]:
    if not isinstance(scene, SceneCfg):
        raise value_error(
            "SceneData",
            f"expected a Scene, got {_type_name(scene)}",
        )
    obstacles: List[Obstacle] = []
    for attr, cls in (
        ("cuboid", Cuboid),
        ("capsule", Capsule),
        ("cylinder", Cylinder),
        ("mesh", Mesh),
        ("voxel", VoxelGrid),
        ("sphere", Sphere),
    ):
        entries = getattr(scene, attr)
        if entries is None:
            continue
        for entry in entries:
            if not isinstance(entry, cls):
                raise value_error(
                    f"Scene.{attr}",
                    f"expected {cls.__name__} obstacle, got {_type_name(entry)}",
                )
            obstacles.append(entry)
    return obstacles


def _validate_cache_count(value: Any, context: str) -> Optional[int]:
    if value is None:
        return None
    return _non_negative_int(value, context)


def _validate_voxel_cache(
    voxel_cache: Any, *, required: bool
) -> Optional[Tuple[int, List[float], float, int]]:
    if voxel_cache is None:
        if required:
            return None
        return None
    if not isinstance(voxel_cache, dict):
        raise value_error(
            "voxel_cache", f"expected a dict or None, got {_type_name(voxel_cache)}"
        )
    layers = voxel_cache.get("layers", 1)
    layers = _positive_int(layers, "voxel_cache.layers")
    dims = voxel_cache.get("dims", [1.0, 1.0, 1.0])
    dims_values = _vec_values(dims, "voxel_cache.dims", 3)
    if any(value <= 0.0 for value in dims_values):
        raise value_error("voxel_cache.dims", "dimensions must be positive")
    voxel_size = _positive_float(voxel_cache.get("voxel_size", 0.02), "voxel_cache.voxel_size")
    counts = [max(1, int(round(value / voxel_size))) for value in dims_values]
    voxels_per_grid = counts[0] * counts[1] * counts[2]
    return layers, dims_values, voxel_size, voxels_per_grid


@dataclass
class SceneData:
    """Aggregate fixed-capacity scene storage for all obstacle types."""

    #: Cuboid tensor storage.
    cuboids: Optional[Any] = None
    #: Capsule tensor storage.
    capsules: Optional[Any] = None
    #: Cylinder tensor storage.
    cylinders: Optional[Any] = None
    #: Mesh tensor storage.
    meshes: Optional[Any] = None
    #: Voxel grid tensor storage.
    voxels: Optional[Any] = None
    #: Number of parallel environments.
    num_envs: int = 1
    #: Device configuration for tensor creation.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    #: CPU reference to scene configuration (for reference updates).
    scene_model: Optional[Union[SceneCfg, List[SceneCfg]]] = None

    def __post_init__(self) -> None:
        """Validate fields and allocate one native scene per environment."""
        if not _is_integer(self.num_envs) or int(self.num_envs) < 1:
            raise value_error(
                "SceneData.num_envs",
                f"num_envs must be a positive integer, got {self.num_envs!r}",
            )
        self.num_envs = int(self.num_envs)
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "SceneData.device_cfg",
                f"expected DeviceCfg, got {_type_name(self.device_cfg)}",
            )
        initial_obstacles: List[Obstacle] = []
        field_kinds = (
            ("cuboids", "cuboid", Cuboid),
            ("capsules", "capsule", Capsule),
            ("cylinders", "cylinder", Cylinder),
            ("meshes", "mesh", Mesh),
            ("voxels", "voxel", VoxelGrid),
        )
        for attr, kind, cls in field_kinds:
            raw = getattr(self, attr)
            if raw is None:
                store = None
            elif isinstance(raw, _ObstacleStore):
                if raw.kind != kind:
                    raise value_error(
                        f"SceneData.{attr}",
                        f"expected a {kind} store, got a {raw.kind} store",
                    )
                store = raw
            elif isinstance(raw, (list, tuple)):
                store = _ObstacleStore(kind, len(raw))
                for item in raw:
                    if not isinstance(item, cls):
                        raise value_error(
                            f"SceneData.{attr}",
                            f"expected a {cls.__name__} obstacle, got {_type_name(item)}",
                        )
                initial_obstacles.extend(raw)
                if kind == "voxel" and raw:
                    store.voxels_per_grid = max(
                        _voxel_spec(item)[2].size for item in raw
                    )
            else:
                raise value_error(
                    f"SceneData.{attr}",
                    f"expected an obstacle list, store or None, got {_type_name(raw)}",
                )
            setattr(self, attr, store)

        sphere_store = getattr(self, "_pending_sphere_store", None)
        if hasattr(self, "_pending_sphere_store"):
            del self._pending_sphere_store
        self._spheres_store: Optional[_ObstacleStore] = sphere_store
        pending_voxels = int(getattr(self, "_pending_voxels_per_grid", 0))
        if hasattr(self, "_pending_voxels_per_grid"):
            del self._pending_voxels_per_grid
        self._capacities = {
            "cuboid": self.cuboids.capacity if self.cuboids is not None else 0,
            "capsule": self.capsules.capacity if self.capsules is not None else 0,
            "cylinder": self.cylinders.capacity if self.cylinders is not None else 0,
            "mesh": self.meshes.capacity if self.meshes is not None else 0,
            "voxel": self.voxels.capacity if self.voxels is not None else 0,
            "sphere": self._spheres_store.capacity if self._spheres_store is not None else 0,
        }
        self._voxels_per_grid = max(
            pending_voxels,
            self.voxels.voxels_per_grid if self.voxels is not None else 0,
        )
        self._native_envs = [self._new_native_scene() for _ in range(self.num_envs)]
        for obstacle in initial_obstacles:
            self.add_obstacle(obstacle, env_idx=0)

    def _new_native_scene(self) -> Any:
        return _native.NativeScene(
            cuboid=self._capacities["cuboid"],
            mesh=self._capacities["mesh"],
            capsule=self._capacities["capsule"],
            cylinder=self._capacities["cylinder"],
            sphere=self._capacities["sphere"],
            voxel=self._capacities["voxel"],
            voxels_per_grid=self._voxels_per_grid,
        )

    @classmethod
    def _from_parts(
        cls,
        *,
        cuboids: Optional[_ObstacleStore],
        capsules: Optional[_ObstacleStore],
        cylinders: Optional[_ObstacleStore],
        meshes: Optional[_ObstacleStore],
        voxels: Optional[_ObstacleStore],
        num_envs: int,
        device_cfg: DeviceCfg,
        scene_model: Optional[Union[SceneCfg, List[SceneCfg]]],
        sphere_store: Optional[_ObstacleStore],
        voxels_per_grid: int,
    ) -> "SceneData":
        obj = cls.__new__(cls)
        obj.cuboids = cuboids
        obj.capsules = capsules
        obj.cylinders = cylinders
        obj.meshes = meshes
        obj.voxels = voxels
        obj.num_envs = num_envs
        obj.device_cfg = device_cfg
        obj.scene_model = scene_model
        obj._pending_sphere_store = sphere_store
        obj._pending_voxels_per_grid = voxels_per_grid
        obj.__post_init__()
        return obj

    def _native_env(self, env_idx: int) -> Any:
        if not _is_integer(env_idx) or not 0 <= int(env_idx) < self.num_envs:
            raise value_error(
                "SceneData.env_idx",
                f"environment index {env_idx!r} is outside [0, {self.num_envs})",
            )
        return self._native_envs[int(env_idx)]

    def _store_for_kind(self, kind: str) -> Optional[_ObstacleStore]:
        return {
            "cuboid": self.cuboids,
            "capsule": self.capsules,
            "cylinder": self.cylinders,
            "mesh": self.meshes,
            "voxel": self.voxels,
            "sphere": self._spheres_store,
        }[kind]

    def _snapshot_native(self, env_idx: int = 0) -> Any:
        """Return an owned ``NativeScene`` snapshot of one environment."""
        return self._native_env(env_idx).snapshot()

    def get_valid_data(self) -> List[Any]:
        """Return initialized type-specific obstacle storage."""
        valid_data = []
        if self.cuboids is not None:
            valid_data.append(self.cuboids)
        if self.capsules is not None:
            valid_data.append(self.capsules)
        if self.cylinders is not None:
            valid_data.append(self.cylinders)
        if self.meshes is not None:
            valid_data.append(self.meshes)
        if self.voxels is not None:
            valid_data.append(self.voxels)
        return valid_data

    @classmethod
    def create_cache(
        cls,
        num_envs: int,
        device_cfg: DeviceCfg,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> "SceneData":
        """Create an empty scene with caches for the requested obstacle types."""
        num_envs_value = _positive_int(num_envs, "SceneData.create_cache.num_envs")
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "SceneData.create_cache.device_cfg",
                f"expected DeviceCfg, got {_type_name(device_cfg)}",
            )
        _non_negative_float(
            mesh_max_dist, "SceneData.create_cache.mesh_max_dist"
        )
        cuboid_cap = _validate_cache_count(
            cuboid_cache, "SceneData.create_cache.cuboid_cache"
        )
        capsule_cap = _validate_cache_count(
            capsule_cache, "SceneData.create_cache.capsule_cache"
        )
        cylinder_cap = _validate_cache_count(
            cylinder_cache, "SceneData.create_cache.cylinder_cache"
        )
        mesh_cap = _validate_cache_count(
            mesh_cache, "SceneData.create_cache.mesh_cache"
        )
        voxel_store = None
        voxels_per_grid = 0
        voxel_spec = _validate_voxel_cache(voxel_cache, required=False)
        if voxel_spec is not None:
            layers, _, _, voxels_per_grid = voxel_spec
            voxel_store = _ObstacleStore(
                "voxel", layers, voxels_per_grid=voxels_per_grid
            )
        data = cls._from_parts(
            cuboids=_ObstacleStore("cuboid", cuboid_cap)
            if cuboid_cap is not None and cuboid_cap > 0
            else None,
            capsules=_ObstacleStore("capsule", capsule_cap)
            if capsule_cap is not None and capsule_cap > 0
            else None,
            cylinders=_ObstacleStore("cylinder", cylinder_cap)
            if cylinder_cap is not None and cylinder_cap > 0
            else None,
            meshes=_ObstacleStore("mesh", mesh_cap)
            if mesh_cap is not None and mesh_cap > 0
            else None,
            voxels=voxel_store,
            num_envs=num_envs_value,
            device_cfg=device_cfg,
            scene_model=None,
            sphere_store=None,
            voxels_per_grid=voxels_per_grid,
        )
        return data

    @classmethod
    def from_scene_cfg(
        cls,
        scene_cfg: SceneCfg,
        device_cfg: DeviceCfg,
        num_envs: int = 1,
        env_idx: int = 0,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> "SceneData":
        """Create scene data from one scene configuration."""
        if not isinstance(scene_cfg, SceneCfg):
            raise value_error(
                "SceneData.from_scene_cfg.scene_cfg",
                f"expected a Scene, got {_type_name(scene_cfg)}",
            )
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "SceneData.from_scene_cfg.device_cfg",
                f"expected DeviceCfg, got {_type_name(device_cfg)}",
            )
        num_envs_value = _positive_int(
            num_envs, "SceneData.from_scene_cfg.num_envs"
        )
        if not _is_integer(env_idx) or not 0 <= int(env_idx) < num_envs_value:
            raise value_error(
                "SceneData.from_scene_cfg.env_idx",
                f"environment index {env_idx!r} is outside [0, {num_envs_value})",
            )
        _non_negative_float(
            mesh_max_dist, "SceneData.from_scene_cfg.mesh_max_dist"
        )
        cuboid_cap = _validate_cache_count(
            cuboid_cache, "SceneData.from_scene_cfg.cuboid_cache"
        )
        capsule_cap = _validate_cache_count(
            capsule_cache, "SceneData.from_scene_cfg.capsule_cache"
        )
        cylinder_cap = _validate_cache_count(
            cylinder_cache, "SceneData.from_scene_cfg.cylinder_cache"
        )
        mesh_cap = _validate_cache_count(
            mesh_cache, "SceneData.from_scene_cfg.mesh_cache"
        )

        def _store(
            kind: str,
            count: int,
            cache: Optional[int],
            cache_name: str,
        ) -> Optional[_ObstacleStore]:
            if cache is None:
                capacity = count
            else:
                capacity = cache
            if count > capacity:
                raise value_error(
                    cache_name,
                    f"{count} {kind} obstacles exceed capacity {capacity}",
                )
            if capacity == 0:
                return None
            return _ObstacleStore(kind, capacity)

        cuboids = _store("cuboid", len(scene_cfg.cuboid), cuboid_cap, "cuboid_cache")
        capsules = _store(
            "capsule", len(scene_cfg.capsule), capsule_cap, "capsule_cache"
        )
        cylinders = _store(
            "cylinder", len(scene_cfg.cylinder), cylinder_cap, "cylinder_cache"
        )
        meshes = _store("mesh", len(scene_cfg.mesh), mesh_cap, "mesh_cache")
        sphere_count = len(scene_cfg.sphere)
        sphere_store = (
            _ObstacleStore("sphere", sphere_count) if sphere_count > 0 else None
        )
        voxels = None
        voxels_per_grid = 0
        voxel_count = len(scene_cfg.voxel)
        if voxel_count > 0:
            voxels = _ObstacleStore("voxel", voxel_count)
            voxels_per_grid = max(
                _voxel_spec(item)[2].size for item in scene_cfg.voxel
            )
            voxels.voxels_per_grid = voxels_per_grid
        else:
            voxel_spec = _validate_voxel_cache(voxel_cache, required=False)
            if voxel_spec is not None:
                layers, _, _, voxels_per_grid = voxel_spec
                voxels = _ObstacleStore(
                    "voxel", layers, voxels_per_grid=voxels_per_grid
                )
        data = cls._from_parts(
            cuboids=cuboids,
            capsules=capsules,
            cylinders=cylinders,
            meshes=meshes,
            voxels=voxels,
            num_envs=num_envs_value,
            device_cfg=device_cfg,
            scene_model=None,
            sphere_store=sphere_store,
            voxels_per_grid=voxels_per_grid,
        )
        data.load_from_scene_cfg(
            scene_cfg, env_idx=int(env_idx), store_reference=True
        )
        return data

    @classmethod
    def from_batch_scene_cfg(
        cls,
        scene_cfg_list: List[SceneCfg],
        device_cfg: DeviceCfg,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> "SceneData":
        """Create scene data from one configuration per environment."""
        if not isinstance(scene_cfg_list, (list, tuple)) or not scene_cfg_list:
            raise value_error(
                "SceneData.from_batch_scene_cfg.scene_cfg_list",
                "expected a non-empty list of Scene configurations",
            )
        for scene in scene_cfg_list:
            if not isinstance(scene, SceneCfg):
                raise value_error(
                    "SceneData.from_batch_scene_cfg.scene_cfg_list",
                    f"expected a Scene, got {_type_name(scene)}",
                )
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "SceneData.from_batch_scene_cfg.device_cfg",
                f"expected DeviceCfg, got {_type_name(device_cfg)}",
            )
        _non_negative_float(
            mesh_max_dist, "SceneData.from_batch_scene_cfg.mesh_max_dist"
        )
        num_envs = len(scene_cfg_list)
        cuboid_cap = _validate_cache_count(
            cuboid_cache, "SceneData.from_batch_scene_cfg.cuboid_cache"
        )
        capsule_cap = _validate_cache_count(
            capsule_cache, "SceneData.from_batch_scene_cfg.capsule_cache"
        )
        cylinder_cap = _validate_cache_count(
            cylinder_cache, "SceneData.from_batch_scene_cfg.cylinder_cache"
        )
        mesh_cap = _validate_cache_count(
            mesh_cache, "SceneData.from_batch_scene_cfg.mesh_cache"
        )

        def _capacity(
            kind: str,
            counts: List[int],
            cache: Optional[int],
            cache_name: str,
        ) -> int:
            maximum = max(counts) if counts else 0
            capacity = maximum if cache is None else cache
            if maximum > capacity:
                raise value_error(
                    cache_name,
                    f"{maximum} {kind} obstacles exceed capacity {capacity}",
                )
            return capacity

        cuboid_capacity = _capacity(
            "cuboid",
            [len(scene.cuboid) for scene in scene_cfg_list],
            cuboid_cap,
            "cuboid_cache",
        )
        capsule_capacity = _capacity(
            "capsule",
            [len(scene.capsule) for scene in scene_cfg_list],
            capsule_cap,
            "capsule_cache",
        )
        cylinder_capacity = _capacity(
            "cylinder",
            [len(scene.cylinder) for scene in scene_cfg_list],
            cylinder_cap,
            "cylinder_cache",
        )
        mesh_capacity = _capacity(
            "mesh",
            [len(scene.mesh) for scene in scene_cfg_list],
            mesh_cap,
            "mesh_cache",
        )
        sphere_capacity = max(
            (len(scene.sphere) for scene in scene_cfg_list), default=0
        )
        voxel_capacity = max(
            (len(scene.voxel) for scene in scene_cfg_list), default=0
        )
        voxels_per_grid = 0
        if voxel_capacity > 0:
            for scene in scene_cfg_list:
                for item in scene.voxel:
                    voxels_per_grid = max(
                        voxels_per_grid, _voxel_spec(item)[2].size
                    )
        voxels = None
        if voxel_capacity > 0:
            voxels = _ObstacleStore(
                "voxel", voxel_capacity, voxels_per_grid=voxels_per_grid
            )
        else:
            voxel_spec = _validate_voxel_cache(voxel_cache, required=False)
            if voxel_spec is not None:
                layers, _, _, voxels_per_grid = voxel_spec
                voxels = _ObstacleStore(
                    "voxel", layers, voxels_per_grid=voxels_per_grid
                )
        data = cls._from_parts(
            cuboids=_ObstacleStore("cuboid", cuboid_capacity)
            if cuboid_capacity > 0
            else None,
            capsules=_ObstacleStore("capsule", capsule_capacity)
            if capsule_capacity > 0
            else None,
            cylinders=_ObstacleStore("cylinder", cylinder_capacity)
            if cylinder_capacity > 0
            else None,
            meshes=_ObstacleStore("mesh", mesh_capacity)
            if mesh_capacity > 0
            else None,
            voxels=voxels,
            num_envs=num_envs,
            device_cfg=device_cfg,
            scene_model=None,
            sphere_store=_ObstacleStore("sphere", sphere_capacity)
            if sphere_capacity > 0
            else None,
            voxels_per_grid=voxels_per_grid,
        )
        for index, scene in enumerate(scene_cfg_list):
            data._load_scene_into_env(scene, index)
        data.scene_model = list(scene_cfg_list)
        return data

    def add_obstacle(self, obstacle: Obstacle, env_idx: int = 0) -> int:
        """Add an obstacle to one environment and return its type-local index."""
        kind = _obstacle_kind(obstacle)
        if self._store_for_kind(kind) is None:
            raise value_error(
                "SceneData.add_obstacle",
                f"{kind} cache not initialized",
            )
        env = self._native_env(env_idx)
        index = int(env.count_kind(kind))
        _add_obstacle_to_native(env, obstacle)
        return index

    def remove_obstacle(self, name: str, env_idx: int = 0) -> None:
        """Remove one obstacle by name from an environment."""
        env = self._native_env(env_idx)
        env.remove(_require_name(name, "SceneData.remove_obstacle.name"))

    def set_obstacle_layers(self, name: str, layers: int, env_idx: int = 0) -> None:
        """Set uint32 collision-layer membership for one obstacle."""
        if not _is_integer(layers) or not 0 <= int(layers) < 2**32:
            raise value_error(
                "SceneData.set_obstacle_layers.layers",
                f"collision layers must be an integer in [0, 2**32), got {layers!r}",
            )
        env = self._native_env(env_idx)
        env.set_layers(_require_name(name, "SceneData.set_obstacle_layers.name"), int(layers))

    def update_obstacle_pose(
        self, name: str, pose: Pose, env_idx: int = 0
    ) -> None:
        """Update the world pose of a named obstacle without reallocating."""
        env = self._native_env(env_idx)
        env.update_pose(
            _require_name(name, "SceneData.update_obstacle_pose.name"),
            _pose_values(pose, "SceneData.update_obstacle_pose.pose"),
        )

    def enable_obstacle(
        self, name: str, enabled: bool = True, env_idx: int = 0
    ) -> None:
        """Enable or disable one obstacle for collision queries."""
        if not isinstance(enabled, (bool, np.bool_)):
            raise value_error(
                "SceneData.enable_obstacle.enabled",
                f"expected a bool, got {enabled!r}",
            )
        env = self._native_env(env_idx)
        env.set_enabled(
            _require_name(name, "SceneData.enable_obstacle.name"), bool(enabled)
        )

    def get_obstacle_names(self, env_idx: int = 0) -> List[str]:
        """Return the names of all obstacles in an environment."""
        return list(self._native_env(env_idx).names())

    def check_obstacle_exists(self, name: str, env_idx: int = 0) -> bool:
        """Return whether an obstacle with the given name exists."""
        return bool(
            self._native_env(env_idx).contains(
                _require_name(name, "SceneData.check_obstacle_exists.name")
            )
        )

    def clear(self, env_idx: Optional[int] = None) -> None:
        """Clear obstacles from one environment or all environments."""
        if env_idx is None:
            for env in self._native_envs:
                env.clear()
            return
        self._native_env(env_idx).clear()

    def _load_scene_into_env(self, scene_cfg: SceneCfg, env_idx: int) -> None:
        if not isinstance(scene_cfg, SceneCfg):
            raise value_error(
                "SceneData.load_from_scene_cfg.scene_cfg",
                f"expected a Scene, got {_type_name(scene_cfg)}",
            )
        env = self._native_env(env_idx)
        obstacles = _scene_obstacles(scene_cfg)
        # Validate the complete replacement on an owned snapshot before clearing
        # the live environment so an invalid obstacle or overflow is not lossy.
        validation = self._new_native_scene()
        for obstacle in obstacles:
            _add_obstacle_to_native(validation, obstacle)
        env.clear()
        for obstacle in obstacles:
            _add_obstacle_to_native(env, obstacle)

    def load_from_scene_cfg(
        self,
        scene_cfg: SceneCfg,
        env_idx: int = 0,
        store_reference: bool = True,
    ) -> None:
        """Replace one environment's obstacles from a scene configuration."""
        self._load_scene_into_env(scene_cfg, env_idx)
        if store_reference:
            self.scene_model = scene_cfg

    def has_cuboids(self) -> bool:
        """Check if cuboid storage is available."""
        return self.cuboids is not None

    def has_capsules(self) -> bool:
        """Check if capsule storage is available."""
        return self.capsules is not None

    def has_cylinders(self) -> bool:
        """Check if cylinder storage is available."""
        return self.cylinders is not None

    def has_meshes(self) -> bool:
        """Check if mesh storage is available."""
        return self.meshes is not None

    def has_voxels(self) -> bool:
        """Check if voxel storage is available."""
        return self.voxels is not None

    def get_active_types(self) -> dict:
        """Return a mapping of obstacle type availability flags."""
        return {
            "cuboid": self.has_cuboids(),
            "capsule": self.has_capsules(),
            "cylinder": self.has_cylinders(),
            "mesh": self.has_meshes(),
            "voxel": self.has_voxels(),
        }

    def clone(self) -> "SceneData":
        """Return an independent copy of this scene data."""
        obj = self.__class__.__new__(self.__class__)
        obj.cuboids = self.cuboids.copy() if self.cuboids is not None else None
        obj.capsules = self.capsules.copy() if self.capsules is not None else None
        obj.cylinders = self.cylinders.copy() if self.cylinders is not None else None
        obj.meshes = self.meshes.copy() if self.meshes is not None else None
        obj.voxels = self.voxels.copy() if self.voxels is not None else None
        obj.num_envs = self.num_envs
        obj.device_cfg = self.device_cfg
        if isinstance(self.scene_model, SceneCfg):
            obj.scene_model = self.scene_model.clone()
        elif isinstance(self.scene_model, list):
            obj.scene_model = [
                scene.clone() if isinstance(scene, SceneCfg) else scene
                for scene in self.scene_model
            ]
        else:
            obj.scene_model = self.scene_model
        obj._spheres_store = (
            self._spheres_store.copy() if self._spheres_store is not None else None
        )
        obj._capacities = dict(self._capacities)
        obj._voxels_per_grid = self._voxels_per_grid
        obj._native_envs = [env.clone() for env in self._native_envs]
        return obj

    def to_warp(self, mesh_max_dist: Optional[float] = None) -> Any:
        """Warp struct conversion is not available without warp."""
        raise import_error(
            "SceneData.to_warp",
            "Warp kernel storage is not available in curobo_py; warp is an optional "
            "dependency and is never imported",
        )
