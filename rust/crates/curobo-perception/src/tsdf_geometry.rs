// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Center-origin world, voxel, and block coordinates for the block-sparse mapper.
//!
//! Rust counterpart of
//! `curobo/_src/perception/mapper/kernel/builder/builder_coord.py`. The grid
//! center (`origin` in Python) is the center of the bounded voxel grid, block
//! keys are centered on the grid's block midpoint, and voxel indices are
//! zero-based. The local voxel index is `lz * block_size ** 2 + ly * block_size + lx`,
//! matching the Python kernels and [`BlockSparseStorage::voxels`].
//!
//! [`BlockSparseStorage::voxels`]: crate::BlockSparseStorage::voxels

use crate::block_hash::is_valid_block_coord;
use crate::storage::StorageConfig;

/// One mapper storage's bounded, center-origin coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoxelGeometry {
    grid: [u32; 3],
    center: [f32; 3],
    voxel_size: f32,
    block_size: i32,
    block_offset: [i32; 3],
}

impl VoxelGeometry {
    /// Builds the frame described by `config`; coordinates are ordered `(x, y, z)`.
    #[must_use]
    pub fn from_config(config: &StorageConfig) -> Self {
        let block_size = config.block_size;
        let blocks = [
            axis_blocks(config.grid_shape[2], block_size),
            axis_blocks(config.grid_shape[1], block_size),
            axis_blocks(config.grid_shape[0], block_size),
        ];
        #[allow(clippy::cast_possible_wrap)]
        let block_size = block_size as i32;
        Self {
            grid: config.grid_shape,
            center: config.grid_center,
            voxel_size: config.voxel_size,
            block_size,
            block_offset: [blocks[0] / 2, blocks[1] / 2, blocks[2] / 2],
        }
    }

    /// Voxels in one block (`block_size ** 3`).
    #[must_use]
    pub fn block_voxels(&self) -> usize {
        (self.block_size as usize).pow(3)
    }

    /// Block edge length in voxels.
    #[must_use]
    pub fn block_size(&self) -> i32 {
        self.block_size
    }

    /// Centred block offset added to a zero-based block coordinate
    /// (`blocks / 2` per axis).
    #[must_use]
    pub fn block_offset(&self) -> [i32; 3] {
        self.block_offset
    }

    /// Grid block index to centred block key (`block - offset` per axis).
    #[must_use]
    pub fn grid_to_block_key(&self, block_grid: [i32; 3]) -> [i32; 3] {
        [
            block_grid[0] - self.block_offset[0],
            block_grid[1] - self.block_offset[1],
            block_grid[2] - self.block_offset[2],
        ]
    }

    /// Voxel edge length in metres.
    #[must_use]
    pub fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    /// Block edge length in metres.
    #[must_use]
    pub fn block_extent(&self) -> f32 {
        self.block_size as f32 * self.voxel_size
    }

    /// Continuous (fractional, zero-based) voxel coordinate of a world point.
    #[must_use]
    pub fn world_to_continuous_voxel(&self, world: [f32; 3]) -> [f32; 3] {
        let half = self.grid_half();
        [
            (world[0] - self.center[0]) / self.voxel_size + half[0],
            (world[1] - self.center[1]) / self.voxel_size + half[1],
            (world[2] - self.center[2]) / self.voxel_size + half[2],
        ]
    }

    /// World coordinate of a voxel center.
    #[must_use]
    pub fn voxel_center(&self, voxel: [i32; 3]) -> [f32; 3] {
        let half = self.grid_half();
        [
            (voxel[0] as f32 + 0.5 - half[0]) * self.voxel_size + self.center[0],
            (voxel[1] as f32 + 0.5 - half[1]) * self.voxel_size + self.center[1],
            (voxel[2] as f32 + 0.5 - half[2]) * self.voxel_size + self.center[2],
        ]
    }

    /// Block key and local voxel index holding `world`, or `None` outside the grid.
    ///
    /// A point on a grid boundary belongs to the next block, matching
    /// `world_to_block_and_local` in the Python kernels.
    #[must_use]
    pub fn world_to_block_and_local(&self, world: [f32; 3]) -> Option<([i32; 3], usize)> {
        let (key, local) = self.world_to_block_and_continuous_local(world)?;
        let mut index = [0_i32; 3];
        for (axis, slot) in index.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = local[axis].floor() as i32;
            }
        }
        #[allow(clippy::cast_sign_loss)]
        let local_index = (index[2] * self.block_size * self.block_size
            + index[1] * self.block_size
            + index[0]) as usize;
        debug_assert!(local_index < self.block_voxels());
        Some((key, local_index))
    }

    /// Block key and within-block continuous voxel coordinates of `world`.
    ///
    /// The local coordinates are `[0, block_size)` per axis and keep the
    /// fractional offset that the control-grid and trilinear samplers need.
    #[must_use]
    pub fn world_to_block_and_continuous_local(
        &self,
        world: [f32; 3],
    ) -> Option<([i32; 3], [f32; 3])> {
        let continuous = self.world_to_continuous_voxel(world);
        let extents = [self.grid[2], self.grid[1], self.grid[0]];
        let mut key = [0_i32; 3];
        let mut local = [0.0_f32; 3];
        for axis in 0..3 {
            let floored = continuous[axis].floor();
            if !(floored >= 0.0 && floored < extents[axis] as f32) {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            let index = floored as i32;
            let block = index.div_euclid(self.block_size);
            key[axis] = block - self.block_offset[axis];
            local[axis] = continuous[axis] - (block * self.block_size) as f32;
        }
        if !is_valid_block_coord(key) {
            return None;
        }
        Some((key, local))
    }

    /// World coordinate of local voxel `local` inside the block addressed by `key`.
    #[must_use]
    pub fn block_local_to_world(&self, key: [i32; 3], local: usize) -> [f32; 3] {
        let block_size = self.block_size as usize;
        let lx = local % block_size;
        let ly = (local / block_size) % block_size;
        let lz = local / (block_size * block_size);
        let grid = [
            key[0] + self.block_offset[0],
            key[1] + self.block_offset[1],
            key[2] + self.block_offset[2],
        ];
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let voxel = [
            grid[0] * self.block_size + lx as i32,
            grid[1] * self.block_size + ly as i32,
            grid[2] * self.block_size + lz as i32,
        ];
        self.voxel_center(voxel)
    }

    /// World coordinate of the block center used by the frustum decay test.
    ///
    /// Python's `mark_blocks_in_frustum_kernel` places this point at
    /// `block * block_size + block_size / 2` without the half-voxel offset of
    /// [`Self::voxel_center`], so the two differ by half a voxel for blocks
    /// larger than one voxel and this is kept separate.
    #[must_use]
    pub fn block_center(&self, key: [i32; 3]) -> [f32; 3] {
        let half_block = self.block_size as f32 * 0.5;
        let grid_half = self.grid_half();
        let mut world = [0.0_f32; 3];
        for (axis, value) in world.iter_mut().enumerate() {
            let grid = (key[axis] + self.block_offset[axis]) as f32 * self.block_size as f32;
            let centred = grid + half_block - grid_half[axis];
            *value = self.center[axis] + centred * self.voxel_size;
        }
        world
    }

    /// Radius of the sphere circumscribing one block (`0.866 * block_extent`).
    #[must_use]
    pub fn block_radius(&self) -> f32 {
        0.866 * self.block_extent()
    }

    fn grid_half(&self) -> [f32; 3] {
        [
            self.grid[2] as f32 * 0.5,
            self.grid[1] as f32 * 0.5,
            self.grid[0] as f32 * 0.5,
        ]
    }
}

fn axis_blocks(extent: u32, block_size: u32) -> i32 {
    #[allow(clippy::cast_possible_wrap)]
    let blocks = extent.div_ceil(block_size) as i32;
    blocks
}

/// A rigid transform from a validated `[x, y, z, qw, qx, qy, qz]` pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RigidTransform {
    translation: [f32; 3],
    rotation: [f32; 4],
}

impl RigidTransform {
    /// Builds a transform from an already validated pose and normalizes the quaternion.
    pub(crate) fn from_pose(pose: [f32; 7]) -> Self {
        let [tx, ty, tz, qw, qx, qy, qz] = pose;
        let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        let scale = if norm > 0.0 { 1.0 / norm } else { 1.0 };
        Self {
            translation: [tx, ty, tz],
            rotation: [qw * scale, qx * scale, qy * scale, qz * scale],
        }
    }

    /// Rotates a vector by the transform's rotation.
    pub(crate) fn rotate(&self, vector: [f32; 3]) -> [f32; 3] {
        let [w, x, y, z] = self.rotation;
        rotate_quaternion(w, x, y, z, vector)
    }

    /// Rotates a vector by the inverse of the transform's rotation.
    pub(crate) fn rotate_inverse(&self, vector: [f32; 3]) -> [f32; 3] {
        let [w, x, y, z] = self.rotation;
        rotate_quaternion(w, -x, -y, -z, vector)
    }

    /// Maps a sensor-frame point into the world frame.
    pub(crate) fn to_world(self, local: [f32; 3]) -> [f32; 3] {
        let rotated = self.rotate(local);
        [
            rotated[0] + self.translation[0],
            rotated[1] + self.translation[1],
            rotated[2] + self.translation[2],
        ]
    }

    /// Maps a world point into the sensor frame.
    pub(crate) fn to_local(self, world: [f32; 3]) -> [f32; 3] {
        self.rotate_inverse([
            world[0] - self.translation[0],
            world[1] - self.translation[1],
            world[2] - self.translation[2],
        ])
    }
}

fn rotate_quaternion(w: f32, x: f32, y: f32, z: f32, vector: [f32; 3]) -> [f32; 3] {
    let [vx, vy, vz] = vector;
    let cross = [
        2.0 * (y * vz - z * vy),
        2.0 * (z * vx - x * vz),
        2.0 * (x * vy - y * vx),
    ];
    [
        vx + w * cross[0] + y * cross[2] - z * cross[1],
        vy + w * cross[1] + z * cross[0] - x * cross[2],
        vz + w * cross[2] + x * cross[1] - y * cross[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::StorageConfig;

    fn config() -> StorageConfig {
        let mut config = StorageConfig::new([16, 16, 16]);
        config.voxel_size = 0.1;
        config.block_size = 4;
        config.max_blocks = 64;
        config
    }

    #[test]
    fn voxel_centers_round_trip_through_world_coordinates() {
        let geometry = VoxelGeometry::from_config(&config());
        let center = geometry.voxel_center([8, 8, 8]);
        assert!((center[0] - 0.05).abs() < 1e-6);
        let voxel = geometry.world_to_continuous_voxel(center);
        assert!((voxel[0] - 8.5).abs() < 1e-5);
        let (key, local) = geometry.world_to_block_and_local(center).expect("in grid");
        assert_eq!(key, [0, 0, 0]);
        assert_eq!(local, 0);
        let restored = geometry.block_local_to_world(key, local);
        assert!((restored[0] - center[0]).abs() < 1e-6);
    }

    #[test]
    fn block_local_world_matches_python_indexing() {
        let geometry = VoxelGeometry::from_config(&config());
        // Voxel (13, 8, 8) sits in block (1, 0, 0) at local lx=1, ly=0, lz=0.
        let world = geometry.voxel_center([13, 8, 8]);
        let (key, local) = geometry.world_to_block_and_local(world).expect("in grid");
        assert_eq!(key, [1, 0, 0]);
        assert_eq!(local, 1);
    }

    #[test]
    fn block_center_matches_python_frustum_convention() {
        let geometry = VoxelGeometry::from_config(&config());
        // Grid block index = key + blocks / 2; Python centres it at
        // gx = grid * 4 + 2 - 8.
        assert!((geometry.block_center([0, 0, 0])[0] - 0.2).abs() < 1e-6);
        assert!((geometry.block_center([1, 0, 0])[0] - 0.6).abs() < 1e-6);
        assert!((geometry.block_center([-2, 0, 0])[0] - (-0.6)).abs() < 1e-6);
    }

    #[test]
    fn rotation_is_its_own_inverse() {
        let transform = RigidTransform::from_pose([0.1, -0.2, 0.3, 0.5, 0.5, 0.5, 0.5]);
        let point = [0.3, -0.4, 0.7];
        let round_trip = transform.to_local(transform.to_world(point));
        for axis in 0..3 {
            assert!((round_trip[axis] - point[axis]).abs() < 1e-5);
        }
    }
}
