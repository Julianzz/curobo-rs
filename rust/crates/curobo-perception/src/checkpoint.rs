// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned block-checkpoint metadata and codec for block-sparse storage.
//!
//! This is the Rust counterpart of `curobo/_src/perception/mapper/checkpoint_blocks.py`:
//! the same metadata fields, the same "compact active blocks, empty target only"
//! import contract, and the same coordinate uniqueness/grid validation. The byte
//! encoding is Rust-native (little-endian, one header, then per-block payloads)
//! rather than a torch archive, so a Python checkpoint file is not readable here;
//! Python-oracle checkpoint parity is G3-blocked, and a hostile or damaged file is
//! detected by magic, version, exact length, and a checksum before any state change.
//!
//! Checkpoint layout:
//!
//! ```text
//! magic "CUROBOBL" | version u16 | flags u16 | block_size u32 | num_blocks u32
//! grid_shape [u32; 3] | voxel_size f32 | truncation_distance f32
//! grid_center [f32; 3] | feature_dim u32 | color_grid_size u32
//! feature_block_grid_size u32 | instance_grid_size u32 | checksum u64
//! then num_blocks x { coords [i32; 3], dynamic [f32; 2] x block_voxels,
//!                     static f32 x block_voxels when has_static }
//! ```
//!
//! The checksum is FNV-1a over every byte before it.

use core::mem::size_of;

use crate::error::{MapperError, MapperResult};
use crate::mapper_capacity::is_supported_block_size;
use crate::storage::{BlockSparseStorage, StorageConfig};

/// Format tag written into every Rust block checkpoint.
pub const CHECKPOINT_FORMAT: &str = "curobo.rust.mapper_blocks";
/// Schema version of [`CHECKPOINT_FORMAT`].
pub const CHECKPOINT_VERSION: u16 = 1;

const MAGIC: [u8; 8] = *b"CUROBOBL";
const CHECKSUM_LEN: usize = 8;
const HEADER_BYTES: usize = 68;
const CHECKPOINT_OVERHEAD: usize = HEADER_BYTES + CHECKSUM_LEN;
const FLAG_HAS_DYNAMIC: u16 = 1 << 0;
const FLAG_HAS_STATIC: u16 = 1 << 1;
const KNOWN_FLAGS: u16 = FLAG_HAS_DYNAMIC | FLAG_HAS_STATIC;
const FEATURE_DIM: u32 = 0;
const COLOR_GRID_SIZE: u32 = 1;
const FEATURE_BLOCK_GRID_SIZE: u32 = 1;
const INSTANCE_GRID_SIZE: u32 = 0;
const FLOAT_TOLERANCE: f32 = 1.0e-6;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Metadata that describes one block checkpoint.
///
/// Field names and semantics mirror `checkpoint_blocks.build_block_metadata` so the
/// TSDF/ESDF/export stages can read one contract. `grid_shape` is `(nz, ny, nx)`.
///
/// The feature and instance channels are pinned to their disabled values
/// (`0`, `1`, `1`, `0`): this storage does not allocate them, and a checkpoint that
/// declares them enabled is rejected rather than silently dropped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckpointMeta {
    /// Voxel edge length in metres.
    pub voxel_size: f32,
    /// Voxels per block edge.
    pub block_size: u32,
    /// TSDF truncation distance in metres.
    pub truncation_distance: f32,
    /// World coordinate of the grid center in metres.
    pub grid_center: [f32; 3],
    /// Grid dimensions as `(nz, ny, nx)` voxels.
    pub grid_shape: [u32; 3],
    /// The dynamic TSDF channel is present.
    pub has_dynamic: bool,
    /// The static primitive-SDF channel is present.
    pub has_static: bool,
    /// Per-block feature dimensionality; always 0 here.
    pub feature_dim: u32,
    /// Feature control points per block edge; always 1 here.
    pub feature_block_grid_size: u32,
    /// RGB control points per block edge; always 1 here.
    pub color_grid_size: u32,
    /// Categorical instance cells per block edge; always 0 here.
    pub instance_grid_size: u32,
}

impl CheckpointMeta {
    fn from_config(config: &StorageConfig) -> Self {
        Self {
            voxel_size: config.voxel_size,
            block_size: config.block_size,
            truncation_distance: config.truncation_distance,
            grid_center: config.grid_center,
            grid_shape: config.grid_shape,
            has_dynamic: true,
            has_static: config.enable_static,
            feature_dim: FEATURE_DIM,
            feature_block_grid_size: FEATURE_BLOCK_GRID_SIZE,
            color_grid_size: COLOR_GRID_SIZE,
            instance_grid_size: INSTANCE_GRID_SIZE,
        }
    }

    fn flags(self) -> u16 {
        let mut flags = 0;
        if self.has_dynamic {
            flags |= FLAG_HAS_DYNAMIC;
        }
        if self.has_static {
            flags |= FLAG_HAS_STATIC;
        }
        flags
    }

    fn compatible_with(self, target: Self) -> bool {
        let close = |left: f32, right: f32| (left - right).abs() <= FLOAT_TOLERANCE;
        self.block_size == target.block_size
            && close(self.voxel_size, target.voxel_size)
            && close(self.truncation_distance, target.truncation_distance)
            && self
                .grid_center
                .iter()
                .zip(target.grid_center)
                .all(|(&left, right)| close(left, right))
            && self.grid_shape == target.grid_shape
            && self.has_dynamic == target.has_dynamic
            && self.has_static == target.has_static
            && self.feature_dim == target.feature_dim
            && self.feature_block_grid_size == target.feature_block_grid_size
            && self.color_grid_size == target.color_grid_size
            && self.instance_grid_size == target.instance_grid_size
    }

    fn validate(self) -> MapperResult<()> {
        let positive = |value: f32| value > 0.0 && value.is_finite();
        if !is_supported_block_size(self.block_size) {
            return Err(MapperError::CorruptCheckpoint);
        }
        if !positive(self.voxel_size) || !positive(self.truncation_distance) {
            return Err(MapperError::CorruptCheckpoint);
        }
        if self.grid_shape.contains(&0)
            || !self.has_dynamic
            || self.feature_dim != FEATURE_DIM
            || self.color_grid_size != COLOR_GRID_SIZE
            || self.feature_block_grid_size != FEATURE_BLOCK_GRID_SIZE
            || self.instance_grid_size != INSTANCE_GRID_SIZE
        {
            return Err(MapperError::CheckpointMismatch);
        }
        Ok(())
    }

    fn block_payload_bytes(self) -> Option<usize> {
        let voxels = usize::try_from(self.block_size).ok()?.checked_pow(3)?;
        let dynamic = voxels.checked_mul(size_of::<[f32; 2]>())?;
        let static_bytes = if self.has_static {
            voxels.checked_mul(size_of::<f32>())?
        } else {
            0
        };
        size_of::<[i32; 3]>()
            .checked_add(dynamic)?
            .checked_add(static_bytes)
    }
}

impl BlockSparseStorage {
    /// Returns the checkpoint metadata for this storage instance.
    #[must_use]
    pub fn checkpoint_meta(&self) -> CheckpointMeta {
        CheckpointMeta::from_config(self.config())
    }

    /// Serializes every active block and its payload into a checkpoint.
    ///
    /// Blocks are written in pool order, matching the compact order of the Python
    /// exporter; inactive pool entries and tombstones are omitted.
    #[must_use]
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let meta = self.checkpoint_meta();
        let block_voxels = self.config().block_voxels();
        let pools: Vec<u32> = self.active_pool_indices().collect();
        let mut coords = Vec::with_capacity(pools.len());
        let mut dynamic = Vec::with_capacity(pools.len() * block_voxels);
        let mut static_sdf = if meta.has_static {
            Vec::with_capacity(pools.len() * block_voxels)
        } else {
            Vec::new()
        };
        for &pool_idx in &pools {
            coords.push(self.active_coords(pool_idx));
            dynamic.extend_from_slice(self.dynamic_block(pool_idx));
            if meta.has_static {
                static_sdf.extend_from_slice(self.static_block(pool_idx));
            }
        }
        encode_checkpoint(&meta, &coords, &dynamic, &static_sdf)
    }

    /// Restores a checkpoint into this storage instance.
    ///
    /// The target must be empty; the checkpoint must describe the same voxel size,
    /// truncation distance, block size, grid, and channels. A successful restore
    /// compacts blocks into pool indices `0..n`, rebuilds the hash table, and
    /// recomputes the per-block dynamic weight sums and static voxel counts.
    ///
    /// # Errors
    ///
    /// - [`MapperError::CorruptCheckpoint`] for bad magic/version/length/checksum,
    ///   duplicate coordinates, or coordinates outside the layout or grid.
    /// - [`MapperError::CheckpointMismatch`] when the metadata or block count does
    ///   not fit the target.
    /// - [`MapperError::TargetNotEmpty`] when this instance already holds blocks.
    /// - [`MapperError::HashTableFull`] when the rebuilt keys cannot all be placed.
    pub fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> MapperResult<()> {
        let (meta, coords, dynamic, static_sdf) = decode_checkpoint(bytes)?;
        meta.validate()?;
        if !meta.compatible_with(self.checkpoint_meta()) {
            return Err(MapperError::CheckpointMismatch);
        }
        self.install_blocks(&coords, &dynamic, &static_sdf)
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn encode_checkpoint(
    meta: &CheckpointMeta,
    coords: &[[i32; 3]],
    dynamic: &[[f32; 2]],
    static_sdf: &[f32],
) -> Vec<u8> {
    let block_voxels = usize::try_from(meta.block_size)
        .map(|size| size.pow(3))
        .unwrap_or(0);
    debug_assert_eq!(dynamic.len(), coords.len() * block_voxels);
    debug_assert!(!meta.has_static || static_sdf.len() == coords.len() * block_voxels);
    let mut out = Vec::with_capacity(CHECKPOINT_OVERHEAD + coords.len() * block_voxels);
    out.extend_from_slice(&MAGIC);
    push_u16(&mut out, CHECKPOINT_VERSION);
    push_u16(&mut out, meta.flags());
    push_u32(&mut out, meta.block_size);
    push_u32(&mut out, u32::try_from(coords.len()).unwrap_or(u32::MAX));
    for extent in meta.grid_shape {
        push_u32(&mut out, extent);
    }
    push_f32(&mut out, meta.voxel_size);
    push_f32(&mut out, meta.truncation_distance);
    for value in meta.grid_center {
        push_f32(&mut out, value);
    }
    push_u32(&mut out, meta.feature_dim);
    push_u32(&mut out, meta.color_grid_size);
    push_u32(&mut out, meta.feature_block_grid_size);
    push_u32(&mut out, meta.instance_grid_size);
    debug_assert_eq!(out.len(), HEADER_BYTES);
    for (block_idx, &coord) in coords.iter().enumerate() {
        for value in coord {
            push_i32(&mut out, value);
        }
        let start = block_idx * block_voxels;
        let end = start + block_voxels;
        for voxel in &dynamic[start..end] {
            push_f32(&mut out, voxel[0]);
            push_f32(&mut out, voxel[1]);
        }
        if meta.has_static {
            for &value in &static_sdf[start..end] {
                push_f32(&mut out, value);
            }
        }
    }
    let checksum = fnv1a(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, len: usize) -> MapperResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(MapperError::CorruptCheckpoint)?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(MapperError::CorruptCheckpoint)?;
        self.offset = end;
        Ok(slice)
    }

    fn u16(&mut self) -> MapperResult<u16> {
        let bytes: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| MapperError::CorruptCheckpoint)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn u32(&mut self) -> MapperResult<u32> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| MapperError::CorruptCheckpoint)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn i32(&mut self) -> MapperResult<i32> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| MapperError::CorruptCheckpoint)?;
        Ok(i32::from_le_bytes(bytes))
    }

    fn f32(&mut self) -> MapperResult<f32> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| MapperError::CorruptCheckpoint)?;
        Ok(f32::from_le_bytes(bytes))
    }
}

/// Checkpoint payload: metadata, voxel coordinates, colors and distances.
type CheckpointPayload = (CheckpointMeta, Vec<[i32; 3]>, Vec<[f32; 2]>, Vec<f32>);

fn decode_checkpoint(bytes: &[u8]) -> MapperResult<CheckpointPayload> {
    if bytes.len() < CHECKPOINT_OVERHEAD {
        return Err(MapperError::CorruptCheckpoint);
    }
    let stored_checksum = {
        let tail = &bytes[bytes.len() - CHECKSUM_LEN..];
        let mut raw = [0_u8; 8];
        raw.copy_from_slice(tail);
        u64::from_le_bytes(raw)
    };
    if fnv1a(&bytes[..bytes.len() - CHECKSUM_LEN]) != stored_checksum {
        return Err(MapperError::CorruptCheckpoint);
    }

    let mut reader = Reader::new(bytes);
    if reader.take(MAGIC.len())? != MAGIC {
        return Err(MapperError::CorruptCheckpoint);
    }
    let version = reader.u16()?;
    if version != CHECKPOINT_VERSION {
        return Err(MapperError::CorruptCheckpoint);
    }
    let flags = reader.u16()?;
    if flags & !KNOWN_FLAGS != 0 {
        return Err(MapperError::CorruptCheckpoint);
    }
    let block_size = reader.u32()?;
    let num_blocks = reader.u32()?;
    let grid_shape = [reader.u32()?, reader.u32()?, reader.u32()?];
    let voxel_size = reader.f32()?;
    let truncation_distance = reader.f32()?;
    let grid_center = [reader.f32()?, reader.f32()?, reader.f32()?];
    let feature_dim = reader.u32()?;
    let color_grid_size = reader.u32()?;
    let feature_block_grid_size = reader.u32()?;
    let instance_grid_size = reader.u32()?;
    debug_assert_eq!(reader.offset, HEADER_BYTES);

    let meta = CheckpointMeta {
        voxel_size,
        block_size,
        truncation_distance,
        grid_center,
        grid_shape,
        has_dynamic: flags & FLAG_HAS_DYNAMIC != 0,
        has_static: flags & FLAG_HAS_STATIC != 0,
        feature_dim,
        color_grid_size,
        feature_block_grid_size,
        instance_grid_size,
    };

    let per_block = meta
        .block_payload_bytes()
        .ok_or(MapperError::CorruptCheckpoint)?;
    let payload_len = usize::try_from(num_blocks)
        .ok()
        .and_then(|count| count.checked_mul(per_block))
        .ok_or(MapperError::CorruptCheckpoint)?;
    if CHECKPOINT_OVERHEAD
        .checked_add(payload_len)
        .ok_or(MapperError::CorruptCheckpoint)?
        != bytes.len()
    {
        return Err(MapperError::CorruptCheckpoint);
    }

    let block_voxels = usize::try_from(block_size)
        .ok()
        .and_then(|size| size.checked_pow(3))
        .ok_or(MapperError::CorruptCheckpoint)?;
    let count = usize::try_from(num_blocks).map_err(|_| MapperError::CorruptCheckpoint)?;
    let mut coords = Vec::with_capacity(count);
    let mut dynamic = Vec::with_capacity(count * block_voxels);
    let mut static_sdf = if meta.has_static {
        Vec::with_capacity(count * block_voxels)
    } else {
        Vec::new()
    };
    for _ in 0..count {
        coords.push([reader.i32()?, reader.i32()?, reader.i32()?]);
        for _ in 0..block_voxels {
            dynamic.push([reader.f32()?, reader.f32()?]);
        }
        if meta.has_static {
            for _ in 0..block_voxels {
                static_sdf.push(reader.f32()?);
            }
        }
    }
    Ok((meta, coords, dynamic, static_sdf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::StorageConfig;

    fn small_config() -> StorageConfig {
        let mut config = StorageConfig::new([8, 8, 8]);
        config.max_blocks = 4;
        config
    }

    #[test]
    fn storage_golden_checkpoint_minimal_round_trip() {
        let config = small_config();
        let meta = CheckpointMeta::from_config(&config);
        let block_voxels = config.block_voxels();
        let coords = [[0, 0, 0]];
        let mut dynamic = vec![[0.0_f32, 0.0]; block_voxels];
        dynamic[0] = [0.5, 1.0];
        let bytes = encode_checkpoint(&meta, &coords, &dynamic, &[]);

        let (decoded_meta, decoded_coords, decoded_dynamic, decoded_static) =
            decode_checkpoint(&bytes).expect("decode");
        assert_eq!(decoded_meta, meta);
        assert_eq!(decoded_coords, coords);
        assert_eq!(decoded_dynamic, dynamic);
        assert!(decoded_static.is_empty());

        let mut target = BlockSparseStorage::new(config).unwrap();
        target
            .restore_checkpoint_bytes(&bytes)
            .expect("restore minimal checkpoint");
        assert_eq!(target.find_block([0, 0, 0]), Some(0));
        assert_eq!(target.voxels(0).unwrap(), &dynamic[..]);
        assert!((target.block_weight_sum(0).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn storage_golden_checkpoint_rejects_duplicate_coords() {
        let config = small_config();
        let meta = CheckpointMeta::from_config(&config);
        let block_voxels = config.block_voxels();
        let coords = [[0, 0, 0], [0, 0, 0]];
        let dynamic = vec![[1.0_f32, 2.0]; 2 * block_voxels];
        let bytes = encode_checkpoint(&meta, &coords, &dynamic, &[]);
        let mut target = BlockSparseStorage::new(config).unwrap();
        assert_eq!(
            target.restore_checkpoint_bytes(&bytes),
            Err(MapperError::CorruptCheckpoint)
        );
        assert!(
            target.is_empty(),
            "a rejected payload leaves the target empty"
        );
    }

    #[test]
    fn storage_golden_checkpoint_rejects_out_of_grid_coords() {
        let config = small_config();
        let meta = CheckpointMeta::from_config(&config);
        let block_voxels = config.block_voxels();
        // The grid is one block per axis, so [1, 0, 0] is outside it while still
        // inside the packed hash layout.
        let coords = [[1, 0, 0]];
        let dynamic = vec![[1.0_f32, 2.0]; block_voxels];
        let bytes = encode_checkpoint(&meta, &coords, &dynamic, &[]);
        let mut target = BlockSparseStorage::new(config).unwrap();
        assert_eq!(
            target.restore_checkpoint_bytes(&bytes),
            Err(MapperError::CorruptCheckpoint)
        );
    }

    #[test]
    fn storage_golden_checkpoint_rejects_metadata_mismatch() {
        let config = small_config();
        let mut meta = CheckpointMeta::from_config(&config);
        meta.voxel_size = 0.01;
        let block_voxels = config.block_voxels();
        let coords = [[0, 0, 0]];
        let dynamic = vec![[1.0_f32, 2.0]; block_voxels];
        let bytes = encode_checkpoint(&meta, &coords, &dynamic, &[]);
        let mut target = BlockSparseStorage::new(config).unwrap();
        assert_eq!(
            target.restore_checkpoint_bytes(&bytes),
            Err(MapperError::CheckpointMismatch)
        );
    }

    #[test]
    fn storage_golden_checkpoint_rejects_unknown_flag_and_bad_checksum() {
        let config = small_config();
        let meta = CheckpointMeta::from_config(&config);
        let block_voxels = config.block_voxels();
        let coords = [[0, 0, 0]];
        let dynamic = vec![[1.0_f32, 2.0]; block_voxels];
        let bytes = encode_checkpoint(&meta, &coords, &dynamic, &[]);

        let mut unknown_flag = bytes.clone();
        unknown_flag[10..12].copy_from_slice(&(0x8000_u16).to_le_bytes());
        let mut target = BlockSparseStorage::new(config).unwrap();
        assert_eq!(
            target.restore_checkpoint_bytes(&unknown_flag),
            Err(MapperError::CorruptCheckpoint)
        );

        let mut flipped = bytes;
        flipped[HEADER_BYTES] ^= 0xFF;
        assert_eq!(
            target.restore_checkpoint_bytes(&flipped),
            Err(MapperError::CorruptCheckpoint)
        );
    }
}
