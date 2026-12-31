# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: voxel mapping through curobo_py.perception."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from curobo_py.perception import Mapper, MapperCfg
from curobo_py.scene import Mesh, VoxelGrid
from curobo_py.types import CameraObservation, Pose

INTRINSICS = np.array(
    [[40.0, 0.0, 7.5], [0.0, 40.0, 7.5], [0.0, 0.0, 1.0]], dtype=np.float32
)
IDENTITY_POSE = Pose(
    position=np.array([0.0, 0.0, -1.5], dtype=np.float32),
    quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
)


def _cfg() -> MapperCfg:
    return MapperCfg(
        extent_meters_xyz=(1.6, 1.6, 1.6),
        voxel_size=0.1,
        esdf_voxel_size=0.2,
        extent_esdf_meters_xyz=(1.6, 1.6, 1.6),
        truncation_distance=0.2,
        minimum_tsdf_weight=0.1,
        depth_minimum_distance=0.1,
        depth_maximum_distance=10.0,
        block_size=4,
        hash_load_factor=0.5,
        max_blocks_override=64,
        image_height=16,
        image_width=16,
        device="cpu",
    )


def _frame() -> CameraObservation:
    return CameraObservation(
        depth_image=np.full((1, 16, 16), 1.5, dtype=np.float32),
        intrinsics=INTRINSICS,
        pose=IDENTITY_POSE,
        depth_to_meter=1.0,
    )


def main() -> None:
    """Integrate a depth frame, extract ESDF/mesh, round-trip blocks, and reset."""
    mapper = Mapper(_cfg())
    mapper.integrate(camera_observation=_frame())
    stats = mapper.get_stats()
    assert stats["frame_count"] == 1
    assert stats["active_blocks"] > 0
    assert mapper.memory_usage_mb() > 0.0

    esdf = mapper.compute_esdf()
    assert isinstance(esdf, VoxelGrid)
    assert list(esdf.dims) == [1.6, 1.6, 1.6]
    assert abs(float(esdf.voxel_size) - 0.2) <= 1e-6
    assert esdf.feature_tensor.shape == (8, 8, 8)
    assert bool(np.isfinite(esdf.feature_tensor).all())

    mesh = mapper.extract_mesh()
    assert isinstance(mesh, Mesh)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.shape == (vertices.shape[0] // 3, 3)
    assert len(mapper.extract_occupied_voxels()) > 0

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "scene.blocks"
        mapper.save_blocks(checkpoint_path)
        loaded = Mapper.load_blocks(checkpoint_path, _cfg())
        assert loaded.get_stats()["active_blocks"] == stats["active_blocks"]
        loaded_mesh = loaded.extract_mesh()
        assert np.asarray(loaded_mesh.vertices).shape == vertices.shape

    mapper.reset()
    cleared = mapper.get_stats()
    assert cleared["active_blocks"] == 0
    assert cleared["num_allocated"] == 0
    assert cleared["frame_count"] == 0
    assert len(mapper.extract_occupied_voxels()) == 0
    try:
        mapper.extract_mesh()
    except ValueError:
        pass
    else:
        raise AssertionError("reset mapper must not expose a mesh")
    print("PASS migration flow: mapper")


if __name__ == "__main__":
    main()
