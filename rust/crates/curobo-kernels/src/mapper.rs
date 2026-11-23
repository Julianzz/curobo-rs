// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mapper fixtures and the typed hash-allocation result.
//!
//! The mapper family of [`CoreKernel::MAPPER`](crate::CoreKernel::MAPPER) has one
//! deterministic fixture per kernel, built here rather than in
//! [`crate::fixtures`] because a mapper launch indexes a voxel grid, a depth or
//! range image, a block-key list, or a cube lattice instead of a planning batch.
//! Every value is a literal, so a failing comparison names the same index on
//! every run.
//!
//! # Field layouts
//!
//! A dense mapper field is flat with the slowest axis first, the layout of
//! `curobo_perception::EsdfIntegrator`: `index = (x * height + y) * depth + z`.
//! A lattice corner field is the same layout over the corner counts, and a cube
//! at `(i, j, k)` reads the eight corners `(i + ox, j + oy, k + oz)`.
//!
//! The TSDF and site fields are `f32` because the backend contract stores `f32`
//! only. A site is therefore four values — `x`, `y`, `z`, and a validity flag —
//! instead of the CPU table's packed `i32` word: the 30-bit pack is not exact in
//! `f32`, and the CPU word stays the internal representation of
//! `curobo-perception`.
//!
//! # Hash allocation
//!
//! [`hash_allocation`] decodes a `mapper.hash_allocate` result on either route
//! and turns an exhausted pool or probe chain into
//! [`KernelError::HashCapacity`](crate::KernelError::HashCapacity). The device
//! hash mixes in 32-bit wrapping arithmetic because WGSL has no 64-bit integer,
//! so a block's slot index is not comparable with the CPU table's 64-bit mix;
//! the allocation contract — pool indices, reuse of an existing key, and the
//! failure report — is, and the conformance suite anchors that contract against
//! `curobo_perception::BlockSparseStorage`.

use curobo_perception::{
    MC_CORNER_OFFSETS, MC_EDGE_CORNERS, MC_TRIANGLE_COUNTS, MC_TRIANGLE_TABLE,
};

use crate::catalog::{COMPACT_CAPACITY, CoreKernel};
use crate::cpu::Outputs;
use crate::fixtures::{CoreShape, Fixture};
use crate::gpu::KernelError;

/// Values one hash entry holds: `x`, `y`, `z`, and the pool index (`-1` when the
/// slot is vacant).
pub const HASH_ENTRY_WORDS: usize = 4;

/// Words per marching-cubes configuration in the lookup table.
pub const MC_TABLE_WORDS: usize = 16;

/// Triangles one marching-cubes configuration can emit.
pub const MC_TRIANGLES_MAX: usize = 5;

/// Vertices one marching-cubes triangle holds.
pub const MC_VERTICES_PER_TRIANGLE: usize = 3;

/// Floats of the marching-cubes table binding: triangle table, triangle counts,
/// corner offsets, and edge endpoints.
pub const MC_TABLE_LEN: usize = 256 * MC_TABLE_WORDS + 256 + 8 * 3 + 12 * 2;

/// First index of the triangle-count section of the table binding.
pub const MC_COUNT_OFFSET: usize = 256 * MC_TABLE_WORDS;

/// First index of the corner-offset section of the table binding.
pub const MC_CORNER_OFFSET: usize = MC_COUNT_OFFSET + 256;

/// First index of the edge-endpoint section of the table binding.
pub const MC_EDGE_OFFSET: usize = MC_CORNER_OFFSET + 8 * 3;

/// Number of block keys every hash fixture carries.
pub const HASH_BLOCKS: usize = 6;

/// Outcome of one `mapper.hash_allocate` launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashAllocation {
    /// Pool index per requested block, in request order.
    pub pool: Vec<u32>,
    /// `1` when the key was already in the table and `0` when it was inserted.
    pub reused: Vec<u8>,
    /// Blocks the table holds after the launch.
    pub allocated: usize,
    /// Keys the run could not place.
    pub failed: usize,
}

/// Decodes a `mapper.hash_allocate` result.
///
/// # Errors
///
/// Returns [`KernelError::HashCapacity`] when the launch could not place every
/// key, naming whether the pool or the probe chain ran out. Returns
/// [`KernelError::MapperShape`] when a binding is missing or too short, which a
/// fixture built by [`mapper_fixtures`] never produces.
pub fn hash_allocation(outputs: &Outputs) -> Result<HashAllocation, KernelError> {
    let read = |slot: usize| {
        outputs.all().get(slot).ok_or(KernelError::MapperShape {
            what: "hash allocation output",
        })
    };
    let pool = read(0)?;
    let reused = read(1)?;
    let stats = read(3)?;
    if stats.len() < 4 {
        return Err(KernelError::MapperShape {
            what: "hash allocation stats",
        });
    }
    if pool.len() != reused.len() {
        return Err(KernelError::MapperShape {
            what: "hash allocation request count",
        });
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = |value: f32| value.max(0.0) as usize;
    let (allocated, pool_failures, table_failures) =
        (count(stats[0]), count(stats[1]), count(stats[2]));
    let failed = pool_failures + table_failures;
    if failed > 0 {
        return Err(KernelError::HashCapacity {
            reason: if pool_failures > 0 {
                "pool"
            } else {
                "probe chain"
            },
            allocated,
            failures: failed,
        });
    }
    let mut indices = Vec::with_capacity(pool.len());
    for value in pool {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = value.round().max(0.0) as u32;
        indices.push(index);
    }
    let reused_flags = reused.iter().map(|&value| u8::from(value > 0.5)).collect();
    Ok(HashAllocation {
        pool: indices,
        reused: reused_flags,
        allocated,
        failed,
    })
}

/// The requested block keys, in fixture order.
pub const POOL: [f32; HASH_BLOCKS * 3] = [
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, -1.0, 0.0, 1.0,
];

/// Encodes the marching-cubes lookup data the extraction kernel reads.
///
/// The tables are `curobo-perception`'s, so the device mesh and the crate's
/// `extract_mesh_block` share one topology definition by construction.
pub fn marching_cubes_table() -> Vec<f32> {
    let mut table = Vec::with_capacity(MC_TABLE_LEN);
    for row in MC_TRIANGLE_TABLE.iter() {
        table.extend(row.iter().map(|&edge| f32::from(edge)));
    }
    table.extend(MC_TRIANGLE_COUNTS.iter().map(|&count| f32::from(count)));
    for corner in MC_CORNER_OFFSETS.iter() {
        table.extend(corner.iter().map(|&offset| offset as f32));
    }
    for edge in MC_EDGE_CORNERS.iter() {
        table.extend(edge.iter().map(|&corner| corner as f32));
    }
    table
}

/// One fixed-shape fixture per mapper kernel.
pub fn mapper_fixtures() -> Vec<Fixture> {
    vec![
        hash_probe_fixture(),
        hash_allocate_fixture(8, HASH_BLOCKS, 8),
        tsdf_fixture(),
        lidar_fixture(),
        esdf_site_fixture(),
        esdf_jfa_fixture(),
        esdf_resolve_fixture(),
        esdf_smooth_fixture(),
        compact_fixture(),
        marching_cubes_fixture(),
        raycast_fixture(),
    ]
}

fn hash_probe_fixture() -> Fixture {
    Fixture::builder(
        CoreKernel::MapperHashProbe,
        CoreShape::mapper(HASH_BLOCKS, 0, 0, 0, 0, 8, HASH_BLOCKS),
    )
    .read("blocks", POOL.to_vec())
    .write("slot", HASH_BLOCKS)
    .write("depth", HASH_BLOCKS)
    .build()
}

fn hash_allocate_fixture(pool_capacity: usize, blocks: usize, capacity: usize) -> Fixture {
    Fixture::builder(
        CoreKernel::MapperHashAllocate,
        CoreShape::mapper(1, 0, 0, 0, 0, capacity, blocks),
    )
    .read("blocks", POOL[..blocks * 3].to_vec())
    .read("scalars", vec![pool_capacity as f32])
    .write("pool", blocks)
    .write("reused", blocks)
    .write("entries", capacity * HASH_ENTRY_WORDS)
    .write("stats", 4)
    .build()
}

/// A `mapper.hash_allocate` fixture that cannot hold every key.
///
/// Used by the conformance suite to check the typed capacity error: the pool
/// admits one block fewer than the request, and the probe chain has room.
pub fn hash_exhaustion_fixture(pool_capacity: usize) -> Fixture {
    hash_allocate_fixture(pool_capacity, HASH_BLOCKS, 8)
}

fn tsdf_fixture() -> Fixture {
    let voxels = vec![
        0.0, 0.0, 0.5, 0.1, 0.1, 0.5, -0.2, 0.2, 0.4, 0.3, -0.1, 0.6, 0.05, 0.05, 2.0, 0.0, 0.0,
        0.05, 1.0, 0.0, 0.5, 0.2, 0.0, 0.5,
    ];
    let depth = vec![
        0.45, 0.5, 0.55, 0.6, 0.5, 0.52, 0.48, 0.51, 0.6, 0.55, 0.5, 0.45, 0.4, 0.42, 0.44, 0.46,
    ];
    Fixture::builder(
        CoreKernel::MapperTsdfIntegrate,
        CoreShape::mapper(8, 8, 4, 4, 0, 0, 0),
    )
    .read("voxel", voxels)
    .read("depth", depth)
    .read(
        "intrinsics",
        vec![4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0],
    )
    .read("pose", vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    .read("scalars", vec![0.4, 0.1, 10.0, 0.1, 1.0])
    .write("sdf_weight", 8)
    .write("weight", 8)
    .build()
}

fn lidar_fixture() -> Fixture {
    let voxels = vec![
        3.0, 0.0, 0.0, 2.0, 0.1, 0.2, 10.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0,
    ];
    let ranges = vec![
        3.0, 3.02, 3.04, 3.0, 3.01, 3.03, 3.0, 3.02, 3.05, 3.01, 3.03, 3.0, 3.02, 3.04, 3.01, 3.0,
        3.02, 3.03, 3.04, 3.0, 3.01, 3.02, 3.03, 3.04, 3.0, 3.01, 3.02, 3.03, 3.04, 3.0, 3.01,
        3.02,
    ];
    Fixture::builder(
        CoreKernel::MapperLidarIntegrate,
        CoreShape::mapper(6, 6, 8, 4, 0, 0, 0),
    )
    .read("voxel", voxels)
    .read("range", ranges)
    .read("pose", vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    .read("scalars", vec![0.3, 0.5, 10.0, -0.5, 0.5, 0.2, 0.1, 1.0])
    .write("sdf_weight", 6)
    .write("weight", 6)
    .build()
}

/// The 4x4x4 plane `sdf = x - 1.5` the ESDF fixtures share.
pub fn plane_field(nx: usize, ny: usize, nz: usize) -> Vec<f32> {
    let mut field = Vec::with_capacity(nx * ny * nz);
    for x in 0..nx {
        for _y in 0..ny {
            for _z in 0..nz {
                field.push(x as f32 - 1.5);
            }
        }
    }
    field
}

fn esdf_site_fixture() -> Fixture {
    let mut weight = vec![1.0f32; 64];
    weight[63] = 0.0;
    Fixture::builder(
        CoreKernel::MapperEsdfSiteInit,
        CoreShape::mapper(64, 64, 4, 4, 4, 0, 0),
    )
    .read("sdf", plane_field(4, 4, 4))
    .read("weight", weight)
    .read("scalars", vec![0.1, 0.6])
    .write("site", 64 * 4)
    .build()
}

fn esdf_jfa_fixture() -> Fixture {
    Fixture::builder(
        CoreKernel::MapperEsdfJfaPass,
        CoreShape::mapper(64, 64, 4, 4, 4, 0, 0),
    )
    .read("site", seeded_sites(4, 4, 4))
    .read("scalars", vec![1.0])
    .write("site", 64 * 4)
    .build()
}

/// Site field with one seed at the first and one at the last voxel.
pub fn seeded_sites(nx: usize, ny: usize, nz: usize) -> Vec<f32> {
    let mut site = vec![0.0f32; nx * ny * nz * 4];
    let first = 0;
    let last = nx * ny * nz - 1;
    for index in [first, last] {
        let z = index % nz;
        let y = (index / nz) % ny;
        let x = index / (nz * ny);
        site[index * 4] = x as f32;
        site[index * 4 + 1] = y as f32;
        site[index * 4 + 2] = z as f32;
        site[index * 4 + 3] = 1.0;
    }
    site
}

fn esdf_resolve_fixture() -> Fixture {
    Fixture::builder(
        CoreKernel::MapperEsdfResolve,
        CoreShape::mapper(64, 64, 4, 4, 4, 0, 0),
    )
    .read("site", seeded_sites(4, 4, 4))
    .read("sdf", plane_field(4, 4, 4))
    .read("scalars", vec![0.05, 1.0e9, 1.0e4])
    .write("distance", 64)
    .build()
}

fn esdf_smooth_fixture() -> Fixture {
    let mut field = Vec::with_capacity(64);
    for x in 0..4 {
        for y in 0..4 {
            for _z in 0..4 {
                field.push(x as f32 * 0.5 + y as f32 * 0.25 - 1.0);
            }
        }
    }
    let mut weight = vec![1.0f32; 64];
    weight[5] = 0.0;
    Fixture::builder(
        CoreKernel::MapperEsdfSmoothAxis,
        CoreShape::mapper(64, 64, 4, 4, 4, 0, 0),
    )
    .read("field", field)
    .read("weight", weight)
    .read("scalars", vec![2.0, 0.1, 0.0, 1.0e9])
    .write("out", 64)
    .build()
}

/// Selection flags of the compaction fixture.
pub const COMPACT_FLAGS: [f32; COMPACT_CAPACITY] = [
    1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

fn compact_fixture() -> Fixture {
    Fixture::builder(
        CoreKernel::MapperExtractCompact,
        CoreShape::mapper(1, 16, 0, 0, 0, 0, 0),
    )
    .read("flags", COMPACT_FLAGS.to_vec())
    .write("indices", COMPACT_CAPACITY)
    .write("stats", 1)
    .build()
}

fn marching_cubes_fixture() -> Fixture {
    let mut positions = Vec::with_capacity(64 * 3);
    let mut sdf = Vec::with_capacity(64);
    let mut observed = Vec::with_capacity(64);
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                positions.extend([x as f32 * 0.1, y as f32 * 0.1, z as f32 * 0.1]);
                sdf.push(x as f32 * 0.1 - 0.15);
                observed.push(1.0f32);
            }
        }
    }
    Fixture::builder(
        CoreKernel::MapperMarchingCubes,
        CoreShape::mapper(27, 27, 4, 4, 4, 0, 0),
    )
    .read("corner_pos", positions)
    .read("corner_sdf", sdf)
    .read("corner_observed", observed)
    .read("tables", marching_cubes_table())
    .read("scalars", vec![0.0, 1.0e-6])
    .scratch("edges", 27 * 12 * 3)
    .write("tri_count", 27)
    .write(
        "triangles",
        27 * MC_TRIANGLES_MAX * MC_VERTICES_PER_TRIANGLE * 3,
    )
    .build()
}

fn raycast_fixture() -> Fixture {
    let mut field = Vec::with_capacity(64);
    for x in 0..4 {
        for _y in 0..4 {
            for _z in 0..4 {
                field.push(x as f32 - 1.5);
            }
        }
    }
    let rays = vec![
        3.0, 0.0, 0.0, -1.0, 0.0, 0.0, 3.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        3.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    Fixture::builder(
        CoreKernel::MapperRaycast,
        CoreShape::mapper(4, 4, 4, 4, 4, 0, 0),
    )
    .read("sdf", field)
    .read("rays", rays)
    .read("scalars", vec![1.0, 0.5, 64.0, 0.05, 16.0])
    .write("hit_t", 4)
    .write("hit", 4)
    .build()
}
