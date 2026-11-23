// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block-sparse marching-cubes mesh extraction and triangle compaction.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/mesh_extractor.py`
//! (`extract_mesh_block_sparse`), the kernels in
//! `curobo/_src/perception/mapper/marching_cubes/kernel/wp_mc_common.py` and
//! `.../kernel/builder/builder_mesh.py`, and `wp_mc_filter.py`
//! (`filter_triangles`).
//!
//! The port keeps the Python pipeline's shape: active blocks are scanned in pool
//! order, every block contributes its `block_size ** 3` cubes, a cube becomes a
//! surface cube when all eight corners are observed and the corner SDFs straddle
//! the isosurface, and each surface cube emits its lookup-table triangles as
//! three independent vertices (a triangle soup with identity indices). Cube
//! corners that leave a block are sampled from the neighbouring block, so a
//! surface crossing a block boundary stays closed.
//!
//! Two differences from the Warp kernels are deliberate and documented rather
//! than faked:
//!
//! * Vertex normals are the central-difference gradient of the observed trilinear
//!   sampler, one-sided where a neighbour probe leaves the grid, so a grid face
//!   never biases a normal with the truncation fill. Python reads
//!   `compute_gradient_nearest` instead; both approximate the same surface
//!   gradient from nearest-neighbour distances.
//! * Vertex colors are [`UNCOLORED_VERTEX`]. This crate carries no RGB channel
//!   (see the note in `extractor_voxels`), and Python's `sample_rgb` reads one.
//!   [`crate::TextureProjector`] fills real colors from RGB observations.
//!
//! Output ordering is deterministic: pool order, then the block-local cube index
//! with `x` fastest, then lookup-table order. Python's atomics produce an
//! arbitrary ordering, so the two agree on content, not on order.
//!
//! Python-oracle parity is G3-blocked in this workspace (no CUDA host, no Warp),
//! so extraction here is pinned by the analytic fixtures in
//! `tests/mesh_golden.rs` and never claims oracle equality.

use crate::error::{MapperError, MapperResult, PerceptionError, Result};
use crate::mapper_capacity::DEFAULT_MINIMUM_TSDF_WEIGHT;
use crate::raycast_tsdf::{SdfSample, TsdfSampler};
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::VoxelGeometry;

/// Largest Newton-Raphson vertex-refinement budget accepted by
/// [`MeshExtractionConfig`].
///
/// Python passes the count straight to a Warp loop; the port bounds it because a
/// hostile or accidental value would otherwise stall one extraction call.
pub const MAX_MESH_REFINE_ITERATIONS: u32 = 64;

/// Relative triangle-area floor used by [`filter_triangles`]
/// (`voxel_size * 1e-6`, squared before comparison).
pub const TRIANGLE_RELATIVE_AREA_EPSILON: f32 = 1.0e-6;

/// Vertex color emitted for a mesh extracted without an RGB source.
///
/// The crate has no integrated color channel, so extraction leaves every vertex
/// black; [`crate::TextureProjector::project_mesh_vertices`] replaces it with
/// colors sampled from RGB observations.
pub const UNCOLORED_VERTEX: [u8; 3] = [0, 0, 0];

/// Edge endpoints as cube-corner pairs (standard marching-cubes numbering).
pub const EDGE_CORNERS: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// Cube corner offsets in `(x, y, z)` voxel steps.
pub const CORNER_OFFSETS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// Edge-crossing fraction guard (`|s0 - s1| < 1e-10`).
pub const EDGE_PARALLEL_EPSILON: f32 = 1.0e-10;
/// Refinement stop when the vertex already sits on the isosurface.
const REFINE_ZERO_EPSILON: f32 = 1.0e-6;
/// Refinement stop when the sample is unobserved (the Python `100.0` gate).
const REFINE_SDF_LIMIT: f32 = 100.0;
/// Refinement stop when the gradient vanishes.
const REFINE_GRADIENT_MIN: f32 = 1.0e-4;
/// Normal fallback when the gradient is undefined or vanishes, matching
/// [`TsdfSampler::gradient`].
const DEFAULT_NORMAL: [f32; 3] = [0.0, 0.0, 1.0];

/// Isosurface extraction settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshExtractionConfig {
    /// Isosurface level subtracted from every sampled SDF; `0.0` extracts the
    /// zero crossing.
    pub level: f32,
    /// Keep only cubes whose corners come within the storage truncation distance
    /// of the isosurface (Python's `surface_only`).
    pub surface_only: bool,
    /// Minimum dynamic TSDF weight that counts as observed.
    pub minimum_tsdf_weight: f32,
    /// Newton-Raphson vertex refinement iterations; `0` keeps the linear edge
    /// crossing.
    pub refine_iterations: u32,
}

impl MeshExtractionConfig {
    /// Settings matching the Python defaults: zero level, no surface band, the
    /// mapper minimum weight, and plain edge interpolation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self) -> MapperResult<()> {
        if !self.level.is_finite() {
            return Err(MapperError::InvalidConfig);
        }
        if !self.minimum_tsdf_weight.is_finite() || self.minimum_tsdf_weight <= 0.0 {
            return Err(MapperError::InvalidConfig);
        }
        if self.refine_iterations > MAX_MESH_REFINE_ITERATIONS {
            return Err(MapperError::InvalidConfig);
        }
        Ok(())
    }

    fn surface_band(&self, storage: &BlockSparseStorage) -> f32 {
        if self.surface_only {
            storage.config().truncation_distance
        } else {
            0.0
        }
    }
}

impl Default for MeshExtractionConfig {
    fn default() -> Self {
        Self {
            level: 0.0,
            surface_only: false,
            minimum_tsdf_weight: DEFAULT_MINIMUM_TSDF_WEIGHT,
            refine_iterations: 0,
        }
    }
}

/// What one extraction pass scanned.
///
/// `blocks_skipped` counts inactive pool slots (freed blocks leave holes below
/// the pool high-water mark); they are skipped exactly like Python's
/// `block_to_hash_slot < 0` test and reported here instead of disappearing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeshExtractionStats {
    /// Blocks whose cubes were scanned.
    pub blocks_scanned: u32,
    /// Inactive pool slots skipped while scanning all allocated indices.
    pub blocks_skipped: u32,
    /// Cubes that contain an isosurface crossing.
    pub surface_cubes: u32,
    /// Triangles emitted into the soup.
    pub triangles: u32,
}

/// Borrowed triangle-soup mesh: three vertices per triangle, identity indices.
#[derive(Debug, Clone, Copy)]
pub struct MeshView<'a> {
    vertices: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    colors: &'a [[u8; 3]],
    triangles: &'a [[u32; 3]],
    stats: MeshExtractionStats,
}

impl<'a> MeshView<'a> {
    /// Number of triangles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.triangles.len()
    }

    /// Returns true when the isosurface produced no geometry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Triangle-soup vertices, `[3 * len(), 3]`, in metres.
    #[must_use]
    pub fn vertices(&self) -> &'a [[f32; 3]] {
        self.vertices
    }

    /// Unit vertex normals, `[3 * len(), 3]`.
    #[must_use]
    pub fn normals(&self) -> &'a [[f32; 3]] {
        self.normals
    }

    /// Vertex colors, `[3 * len(), 3]`; [`UNCOLORED_VERTEX`] before texturing.
    #[must_use]
    pub fn colors(&self) -> &'a [[u8; 3]] {
        self.colors
    }

    /// Identity triangle indices into [`Self::vertices`].
    #[must_use]
    pub fn triangles(&self) -> &'a [[u32; 3]] {
        self.triangles
    }

    /// Scan statistics of the pass that produced this mesh.
    #[must_use]
    pub fn stats(&self) -> MeshExtractionStats {
        self.stats
    }

    /// Returns true when every triangle index addresses one of its vertices.
    #[must_use]
    pub fn indices_in_range(&self) -> bool {
        let count = u32::try_from(self.vertices.len()).unwrap_or(u32::MAX);
        self.triangles
            .iter()
            .all(|triangle| triangle.iter().all(|&index| index < count))
    }
}

/// Reusable extraction buffers.
///
/// Capacity is grown by [`Self::reserve_triangles`] and preserved across calls,
/// so a steady-state extraction allocates nothing.
#[derive(Debug, Default)]
pub struct MeshExtractionWorkspace {
    active_blocks: Vec<u32>,
    surface_blocks: Vec<u32>,
    surface_cubes: Vec<u32>,
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[u8; 3]>,
    triangles: Vec<[u32; 3]>,
}

impl MeshExtractionWorkspace {
    /// Allocates empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Empties every buffer without releasing capacity.
    pub fn clear(&mut self) {
        self.active_blocks.clear();
        self.surface_blocks.clear();
        self.surface_cubes.clear();
        self.vertices.clear();
        self.normals.clear();
        self.colors.clear();
        self.triangles.clear();
    }

    /// Triangle capacity currently held by the workspace.
    #[must_use]
    pub fn triangle_capacity(&self) -> usize {
        self.triangles.capacity()
    }

    /// Reserves room for `triangles` triangles and their three vertices each.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::Capacity`] when the vertex count would exceed the
    /// `u32` index space or the allocator refuses the reservation.
    pub fn reserve_triangles(&mut self, triangles: usize) -> MapperResult<()> {
        let vertices = triangles.checked_mul(3).ok_or(MapperError::Capacity)?;
        if u32::try_from(vertices).is_err() {
            return Err(MapperError::Capacity);
        }
        self.vertices
            .try_reserve(vertices)
            .map_err(|_| MapperError::Capacity)?;
        self.normals
            .try_reserve(vertices)
            .map_err(|_| MapperError::Capacity)?;
        self.colors
            .try_reserve(vertices)
            .map_err(|_| MapperError::Capacity)?;
        self.triangles
            .try_reserve(triangles)
            .map_err(|_| MapperError::Capacity)?;
        Ok(())
    }
}

/// Extracts the isosurface of every active block into `workspace`.
///
/// An empty or fully unobserved map yields an empty mesh, not an error.
///
/// # Errors
///
/// Returns [`MapperError::InvalidConfig`] for settings outside the documented
/// range and [`MapperError::Capacity`] when the indexed vertex space or the
/// allocator cannot hold the result.
pub fn extract_mesh<'a>(
    storage: &BlockSparseStorage,
    config: &MeshExtractionConfig,
    workspace: &'a mut MeshExtractionWorkspace,
) -> MapperResult<MeshView<'a>> {
    extract(storage, config, workspace, None)
}

/// Extracts the isosurface of one pool block into `workspace`.
///
/// # Errors
///
/// Returns [`MapperError::InvalidIndex`] when `pool_idx` names no live block of
/// `storage` — it was never allocated, has been released, or lies past the pool
/// high-water mark — in addition to the errors of [`extract_mesh`].
pub fn extract_mesh_block<'a>(
    storage: &BlockSparseStorage,
    pool_idx: u32,
    config: &MeshExtractionConfig,
    workspace: &'a mut MeshExtractionWorkspace,
) -> MapperResult<MeshView<'a>> {
    extract(storage, config, workspace, Some(pool_idx))
}

/// Filters a triangle list down to its non-degenerate triangles and compacts it.
///
/// A triangle is kept when all three indices address `vertices`, the three
/// indices differ, and its squared area exceeds
/// `(voxel_size * `[`TRIANGLE_RELATIVE_AREA_EPSILON`]`) ** 2`. `flip_winding`
/// swaps the second and third index of every kept triangle, matching the Python
/// filter's `flip_winding=True` default; vertex order inside `vertices` is not
/// changed, so a filtered mesh keeps the vertices its dropped triangles used.
///
/// `out` is cleared and refilled; its capacity is reused across calls.
///
/// # Errors
///
/// Returns [`PerceptionError::InvalidConfig`] for a non-finite or non-positive
/// `voxel_size` and [`PerceptionError::InvalidShape`] when a triangle index is
/// outside `vertices`; nothing is written in either case.
pub fn filter_triangles(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    voxel_size: f32,
    flip_winding: bool,
    out: &mut Vec<[u32; 3]>,
) -> Result<usize> {
    if !voxel_size.is_finite() || voxel_size <= 0.0 {
        return Err(PerceptionError::InvalidConfig);
    }
    let vertex_count = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    if triangles
        .iter()
        .any(|triangle| triangle.iter().any(|&index| index >= vertex_count))
    {
        return Err(PerceptionError::InvalidShape);
    }
    let min_area_sq = (voxel_size * TRIANGLE_RELATIVE_AREA_EPSILON).powi(2);
    out.clear();
    out.try_reserve(triangles.len())
        .map_err(|_| PerceptionError::InvalidShape)?;
    for triangle in triangles {
        let [v0, v1, v2] = *triangle;
        if v0 == v1 || v1 == v2 || v0 == v2 {
            continue;
        }
        if triangle_area_sq(vertices, [v0, v1, v2]) <= min_area_sq {
            continue;
        }
        if flip_winding {
            out.push([v0, v2, v1]);
        } else {
            out.push([v0, v1, v2]);
        }
    }
    Ok(out.len())
}

fn triangle_area_sq(vertices: &[[f32; 3]], [v0, v1, v2]: [u32; 3]) -> f32 {
    let p0 = vertices[v0 as usize];
    let p1 = vertices[v1 as usize];
    let p2 = vertices[v2 as usize];
    let edge1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let edge2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cross = [
        edge1[1] * edge2[2] - edge1[2] * edge2[1],
        edge1[2] * edge2[0] - edge1[0] * edge2[2],
        edge1[0] * edge2[1] - edge1[1] * edge2[0],
    ];
    cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]
}

fn extract<'a>(
    storage: &BlockSparseStorage,
    config: &MeshExtractionConfig,
    workspace: &'a mut MeshExtractionWorkspace,
    explicit_block: Option<u32>,
) -> MapperResult<MeshView<'a>> {
    config.validate()?;
    workspace.clear();
    let geometry = VoxelGeometry::from_config(storage.config());
    let sampler = TsdfSampler::new(storage, config.minimum_tsdf_weight);
    let band = config.surface_band(storage);
    let mut stats = MeshExtractionStats::default();

    match explicit_block {
        Some(pool_idx) => {
            // A corrupt index argument is this entry point's contract, not the
            // storage contract, so it gets the index-specific variant.
            if storage.block_coords(pool_idx).is_err() {
                return Err(MapperError::InvalidIndex);
            }
            workspace.active_blocks.push(pool_idx);
        }
        None => {
            for pool_idx in 0..storage.num_allocated() {
                match storage.block_coords(pool_idx) {
                    Ok(_) => workspace.active_blocks.push(pool_idx),
                    Err(_) => stats.blocks_skipped = stats.blocks_skipped.saturating_add(1),
                }
            }
        }
    }
    let block_count = workspace.active_blocks.len();
    stats.blocks_scanned = u32::try_from(block_count).unwrap_or(u32::MAX);
    if block_count == 0 {
        return finish(workspace, stats);
    }

    // Count phase: record every surface cube and the exact triangle total so the
    // fill phase can allocate once and never truncate.
    let mut triangle_total = 0_usize;
    for block_slot in 0..block_count {
        let pool_idx = workspace.active_blocks[block_slot];
        let geometry_base = block_voxel_base(&geometry, storage, pool_idx)?;
        for cube_idx in 0..geometry.block_voxels() {
            let corners = sample_cube(
                &sampler,
                storage,
                &geometry,
                geometry_base,
                cube_idx,
                config.level,
            );
            if !is_surface_cube(&corners, band) {
                continue;
            }
            workspace.surface_blocks.push(pool_idx);
            workspace
                .surface_cubes
                .push(u32::try_from(cube_idx).unwrap_or(u32::MAX));
            triangle_total += usize::from(TRIANGLE_COUNTS[cube_config(&corners)]);
        }
    }
    stats.surface_cubes = u32::try_from(workspace.surface_blocks.len()).unwrap_or(u32::MAX);
    workspace.reserve_triangles(triangle_total)?;

    // Fill phase: regenerate the corner samples for each surface cube and emit
    // its triangles with identity indices.
    for surface_slot in 0..workspace.surface_blocks.len() {
        let pool_idx = workspace.surface_blocks[surface_slot];
        let cube_idx = workspace.surface_cubes[surface_slot] as usize;
        let geometry_base = block_voxel_base(&geometry, storage, pool_idx)?;
        let corners = sample_cube(
            &sampler,
            storage,
            &geometry,
            geometry_base,
            cube_idx,
            config.level,
        );
        let config_index = cube_config(&corners);
        let positions = cube_positions(&geometry, geometry_base, cube_idx);
        let table = &TRIANGLE_TABLE[config_index];
        for triangle in table.chunks_exact(3) {
            let [e0, e1, e2] = [triangle[0], triangle[1], triangle[2]];
            if e0 < 0 {
                break;
            }
            // Winding matches `generate_mesh_kernel`: e0, e2, e1.
            if workspace.triangles.len() >= triangle_total {
                return Err(MapperError::Capacity);
            }
            for edge in [e0, e2, e1] {
                let mut vertex = interpolate_edge(
                    edge as usize,
                    &positions,
                    &[
                        corners[0].sdf,
                        corners[1].sdf,
                        corners[2].sdf,
                        corners[3].sdf,
                        corners[4].sdf,
                        corners[5].sdf,
                        corners[6].sdf,
                        corners[7].sdf,
                    ],
                );
                if config.refine_iterations > 0 {
                    vertex = refine_vertex(
                        &sampler,
                        vertex,
                        config.level,
                        config.refine_iterations,
                        geometry.voxel_size(),
                    );
                }
                if workspace.vertices.len() >= workspace.vertices.capacity() {
                    return Err(MapperError::Capacity);
                }
                workspace.vertices.push(vertex);
                workspace.normals.push(unit_normal(mesh_gradient(
                    &sampler,
                    vertex,
                    geometry.voxel_size(),
                )));
                workspace.colors.push(UNCOLORED_VERTEX);
            }
            let base =
                u32::try_from(workspace.vertices.len() - 3).map_err(|_| MapperError::Capacity)?;
            workspace.triangles.push([base, base + 1, base + 2]);
        }
    }

    if workspace.triangles.len() != triangle_total {
        return Err(MapperError::Capacity);
    }
    stats.triangles = u32::try_from(workspace.triangles.len()).unwrap_or(u32::MAX);
    finish(workspace, stats)
}

fn finish<'a>(
    workspace: &'a mut MeshExtractionWorkspace,
    stats: MeshExtractionStats,
) -> MapperResult<MeshView<'a>> {
    workspace.active_blocks.clear();
    workspace.surface_blocks.clear();
    workspace.surface_cubes.clear();
    let buffers: &'a MeshExtractionWorkspace = workspace;
    Ok(MeshView {
        vertices: &buffers.vertices,
        normals: &buffers.normals,
        colors: &buffers.colors,
        triangles: &buffers.triangles,
        stats,
    })
}

/// Grid voxel index of the block's local `(0, 0, 0)` corner.
///
/// # Errors
///
/// Returns [`MapperError::UnknownBlock`] when `pool_idx` is not active, which the
/// scan above has already excluded; the call propagates rather than defaulting to
/// a silently wrong origin.
fn block_voxel_base(
    geometry: &VoxelGeometry,
    storage: &BlockSparseStorage,
    pool_idx: u32,
) -> MapperResult<[i32; 3]> {
    let key = storage.block_coords(pool_idx)?;
    let block_size = geometry.block_size();
    let offsets = geometry.block_offset();
    Ok([
        (key[0] + offsets[0]) * block_size,
        (key[1] + offsets[1]) * block_size,
        (key[2] + offsets[2]) * block_size,
    ])
}

/// Samples the eight corners of one cube, crossing into neighbouring blocks.
fn sample_cube(
    sampler: &TsdfSampler<'_>,
    storage: &BlockSparseStorage,
    geometry: &VoxelGeometry,
    base: [i32; 3],
    cube_idx: usize,
    level: f32,
) -> [SdfSample; 8] {
    let block_size = geometry.block_size() as usize;
    let local = [
        cube_idx % block_size,
        (cube_idx / block_size) % block_size,
        cube_idx / (block_size * block_size),
    ];
    let mut corners = [SdfSample::INVALID; 8];
    for (slot, offset) in CORNER_OFFSETS.iter().enumerate() {
        let voxel = [
            base[0] + local[0] as i32 + offset[0],
            base[1] + local[1] as i32 + offset[1],
            base[2] + local[2] as i32 + offset[2],
        ];
        corners[slot] = sample_voxel(sampler, storage, geometry, voxel, level);
    }
    corners
}

/// Samples one voxel centre by pool + local index, matching `get_block_sdf`.
fn sample_voxel(
    sampler: &TsdfSampler<'_>,
    storage: &BlockSparseStorage,
    geometry: &VoxelGeometry,
    voxel: [i32; 3],
    level: f32,
) -> SdfSample {
    let block_size = geometry.block_size();
    let size = block_size as usize;
    let mut block_grid = [0_i32; 3];
    let mut index = [0_usize; 3];
    for axis in 0..3 {
        block_grid[axis] = voxel[axis].div_euclid(block_size);
        let within = voxel[axis] - block_grid[axis] * block_size;
        index[axis] = within as usize;
    }
    let key = geometry.grid_to_block_key(block_grid);
    let Some(pool_idx) = storage.find_block(key) else {
        return SdfSample::INVALID;
    };
    let local = index[2] * size * size + index[1] * size + index[0];
    let sample = sampler.sample_pool_voxel(pool_idx, local);
    if sample.is_valid() {
        SdfSample {
            sdf: sample.sdf - level,
            support: sample.support,
        }
    } else {
        SdfSample::INVALID
    }
}

/// Python's `is_surface_cube_combined`: all corners observed and the SDFs straddle.
fn is_surface_cube(corners: &[SdfSample; 8], surface_band: f32) -> bool {
    if corners.iter().any(|corner| !corner.is_valid()) {
        return false;
    }
    let has_positive = corners.iter().any(|corner| corner.sdf > 0.0);
    let has_negative = corners.iter().any(|corner| corner.sdf < 0.0);
    if !(has_positive && has_negative) {
        return false;
    }
    if surface_band > 0.0 && !corners.iter().any(|corner| corner.sdf.abs() < surface_band) {
        return false;
    }
    true
}

fn cube_config(corners: &[SdfSample; 8]) -> usize {
    let mut config = 0_usize;
    for (bit, corner) in corners.iter().enumerate() {
        if corner.sdf < 0.0 {
            config |= 1 << bit;
        }
    }
    config
}

/// World positions of the eight cube corners (`p0` .. `p7`).
fn cube_positions(geometry: &VoxelGeometry, base: [i32; 3], cube_idx: usize) -> [[f32; 3]; 8] {
    let block_size = geometry.block_size() as usize;
    let local = [
        (cube_idx % block_size) as i32,
        ((cube_idx / block_size) % block_size) as i32,
        (cube_idx / (block_size * block_size)) as i32,
    ];
    let mut positions = [[0.0_f32; 3]; 8];
    for (slot, offset) in CORNER_OFFSETS.iter().enumerate() {
        positions[slot] = geometry.voxel_center([
            base[0] + local[0] + offset[0],
            base[1] + local[1] + offset[1],
            base[2] + local[2] + offset[2],
        ]);
    }
    positions
}

/// Python's `interpolate_edge_vertex` written for one edge index.
fn interpolate_edge(edge: usize, positions: &[[f32; 3]; 8], sdf: &[f32; 8]) -> [f32; 3] {
    let [start, end] = EDGE_CORNERS[edge];
    let p0 = positions[start];
    let p1 = positions[end];
    let s0 = sdf[start];
    let s1 = sdf[end];
    if (s0 - s1).abs() < EDGE_PARALLEL_EPSILON {
        return p0;
    }
    let t = (-s0 / (s1 - s0)).clamp(0.0, 1.0);
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}

/// Python's `refine_vertex_mesh`: Newton steps toward the trilinear zero crossing.
///
/// A vertex emitted by this module already lies on the trilinear isosurface along
/// its cube edge, so the step length is below [`REFINE_ZERO_EPSILON`] and the
/// vertex stays put — the same fixed point the Warp kernel reaches with the same
/// sampler. Refinement only moves vertices whose sampled isosurface differs from
/// the edge interpolation.
fn refine_vertex(
    sampler: &TsdfSampler<'_>,
    vertex: [f32; 3],
    level: f32,
    iterations: u32,
    voxel_size: f32,
) -> [f32; 3] {
    let mut position = vertex;
    for _ in 0..iterations {
        let sample = sampler.sample_observed(position);
        if !sample.is_observed() {
            break;
        }
        let sdf_value = sample.sdf - level;
        if sdf_value.abs() < REFINE_ZERO_EPSILON || sdf_value > REFINE_SDF_LIMIT {
            break;
        }
        let Some(gradient) = mesh_gradient(sampler, position, voxel_size) else {
            break;
        };
        let magnitude =
            (gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2])
                .sqrt();
        if magnitude < REFINE_GRADIENT_MIN {
            break;
        }
        let step = (sdf_value / magnitude).clamp(-voxel_size * 0.5, voxel_size * 0.5);
        for axis in 0..3 {
            position[axis] -= step * (gradient[axis] / magnitude);
        }
    }
    position
}

/// Central-difference gradient of the observed trilinear sampler.
///
/// Returns `None` when the vertex itself is unobserved or a whole axis has no
/// observed probe, which Python's `compute_gradient` turns into a normal wound
/// from truncation-filled corners.
fn mesh_gradient(
    sampler: &TsdfSampler<'_>,
    position: [f32; 3],
    voxel_size: f32,
) -> Option<[f32; 3]> {
    let center = sampler.sample_observed(position);
    if !center.is_observed() {
        return None;
    }
    let mut gradient = [0.0_f32; 3];
    for (axis, slot) in gradient.iter_mut().enumerate() {
        let mut forward = position;
        forward[axis] += voxel_size;
        let mut backward = position;
        backward[axis] -= voxel_size;
        let forward = sampler.sample_observed(forward);
        let backward = sampler.sample_observed(backward);
        *slot = match (forward.is_observed(), backward.is_observed()) {
            (true, true) => (forward.sdf - backward.sdf) / (2.0 * voxel_size),
            (true, false) => (forward.sdf - center.sdf) / voxel_size,
            (false, true) => (center.sdf - backward.sdf) / voxel_size,
            (false, false) => return None,
        };
    }
    Some(gradient)
}

fn unit_normal(gradient: Option<[f32; 3]>) -> [f32; 3] {
    let Some(gradient) = gradient else {
        return DEFAULT_NORMAL;
    };
    let magnitude =
        (gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2]).sqrt();
    if magnitude < REFINE_GRADIENT_MIN {
        return DEFAULT_NORMAL;
    }
    [
        gradient[0] / magnitude,
        gradient[1] / magnitude,
        gradient[2] / magnitude,
    ]
}

/// Per-configuration triangle list: five triangles of three edge indices,
/// padded with `-1` (Python `TRIANGLE_TABLE`).
pub const TRIANGLE_TABLE: [[i8; 16]; 256] = [
    [
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
    [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
    [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
    [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
    [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
    [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
    [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
    [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
    [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
    [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
    [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
    [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
    [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
    [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
    [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
    [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
    [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
    [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
    [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
    [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
    [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
    [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
    [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
    [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
    [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
    [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
    [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
    [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
    [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
    [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
    [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
    [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
    [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
    [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
    [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
    [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
    [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
    [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
    [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
    [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
    [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
    [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
    [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
    [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
    [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
    [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
    [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
    [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
    [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
    [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
    [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
    [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
    [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
    [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
    [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
    [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
    [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
    [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
    [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
    [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
    [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
    [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
    [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
    [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
    [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
    [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
    [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
    [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
    [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
    [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
    [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
    [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
    [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
    [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
    [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
    [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
    [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
    [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
    [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
    [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
    [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
    [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
    [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
    [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
    [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
    [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
    [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
    [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
    [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
    [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
    [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
    [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
    [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
    [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
    [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
    [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
    [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
];

/// Triangles emitted per cube configuration (Python `NUM_TRIANGLES_TABLE`).
pub const TRIANGLE_COUNTS: [u8; 256] = [
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 2, 1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3, 2, 3, 3, 2, 3, 4, 4, 3, 3, 4, 4, 3, 4, 5, 5, 2,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 4,
    2, 3, 3, 4, 3, 4, 2, 3, 3, 4, 4, 5, 4, 5, 3, 2, 3, 4, 4, 3, 4, 5, 3, 2, 4, 5, 5, 4, 5, 2, 4, 1,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3, 2, 3, 3, 4, 3, 4, 4, 5, 3, 2, 4, 3, 4, 3, 5, 2,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 4, 3, 4, 4, 3, 4, 5, 5, 4, 4, 3, 5, 2, 5, 4, 2, 1,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 2, 3, 3, 2, 3, 4, 4, 5, 4, 5, 5, 2, 4, 3, 5, 4, 3, 2, 4, 1,
    3, 4, 4, 5, 4, 5, 3, 4, 4, 5, 5, 2, 3, 4, 2, 1, 2, 3, 3, 2, 3, 4, 2, 1, 3, 2, 4, 1, 2, 1, 1, 0,
];
