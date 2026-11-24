// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dense ESDF over block-sparse TSDF storage: site seeding, `1+JFA+2`
//! propagation, distance/sign recovery, and separable Gaussian smoothing.
//!
//! Rust counterpart of `curobo/_src/perception/mapper/integrator_esdf.py`
//! (`BlockSparseESDFIntegrator.compute_esdf`), the `gather` seeding kernel
//! `seed_esdf_sites_gather_kernel` plus `_seed_source_at_voxel` in
//! `kernel/builder/builder_esdf.py`, the distance kernel
//! `compute_esdf_from_min_tsdf_kernel`, and
//! `esdf/kernel/wp_jfa.py` with `esdf/edt_jump_flooding.py`.
//!
//! # Pipeline
//!
//! 1. **Seed** ([`EsdfIntegrator::seed`]): one ESDF voxel is one site. Its
//!    center and six face centers at `±voxel_size / 2` are probed against the
//!    TSDF; a static surface (`source = 2`) outranks a sensor surface or
//!    truncation-band sample (`source = 1`), and the winning source is packed
//!    into one 10-bit-per-axis site word. A coincidence keeps static ownership
//!    in a one-bit-per-voxel mask, which only the sign search reads.
//! 2. **Propagate** ([`EsdfIntegrator::propagate`]): the `1+JFA+2` schedule of
//!    [`jfa_steps`] over 18-connected neighbours (six face plus twelve edge
//!    steps, corners skipped), in place.
//! 3. **Distance** ([`EsdfIntegrator::compute_distance`]): distance to the
//!    propagated site in metres, with the sign taken from query-local TSDF.
//!    Only static-owned sites may run the short static seed-line search that
//!    recovers the sign outside a clipped static band.
//! 4. **Smooth** ([`smooth_esdf`], [`EsdfIntegrator::smooth`]): separable
//!    `[1, 2, 1]` passes, fastest axis first, with the weight mask applied on
//!    the slowest pass.
//!
//! # Layout and conventions
//!
//! [`EsdfConfig::grid_shape`] is `(nx, ny, nz)`, **X slowest and Z fastest**, so
//! the flat index is `x * ny * nz + y * nz + z`. That is the Python ESDF field
//! order (`esdf_grid_shape`, shared with the collision kernels), and it is the
//! opposite of [`crate::StorageConfig::grid_shape`], which is the TSDF order
//! `(nz, ny, nx)`, Z slowest. Both grids are centered on their origin, so world
//! positions are `origin + (index + 0.5 - extent / 2) * voxel_size`.
//!
//! The field is `f32`, matching the crate's numeric convention; Python stores
//! the same field in float16, so values agree to float16 storage rounding, and
//! the sentinel [`ESDF_UNOBSERVED_DISTANCE`] is the documented `1e4`.
//!
//! # Deviations and open paths
//!
//! * Only the `gather` seeding specialisation is ported: it is the Python
//!   default, has fixed launch dimensions (CUDA-graph safe), and is the path
//!   the mapper uses for planning. The `scatter` specialisation, which seeds a
//!   one-voxel band from every allocated TSDF voxel and is not graph safe, is
//!   not ported.
//! * Out-of-grid samples are rejected with the documented centred-grid rule
//!   (`VoxelGeometry::world_to_block_and_local`). Python truncates the
//!   continuous coordinate instead, which can keep a point less than half a
//!   voxel below the low grid edge; the two agree everywhere inside the grid.
//! * One integrator owns its site, mask, distance, scratch, and weight buffers,
//!   so construction allocates and every later frame reuses them
//!   ([`EsdfIntegrator::compute`] allocates nothing).
//!
//! Python-oracle parity for the mapper suite needs torch and warp on a CUDA
//! host, so it is G3-blocked and is never claimed here.

use crate::error::{MapperError, MapperResult};
use crate::mapper_capacity::{DEFAULT_ESDF_VOXEL_SIZE_M, DEFAULT_MINIMUM_TSDF_WEIGHT};
use crate::storage::BlockSparseStorage;
use crate::tsdf_geometry::VoxelGeometry;

/// Distance stored for an ESDF voxel that has no site
/// (`compute_esdf_from_min_tsdf_kernel` writes `float16(1e4)`).
pub const ESDF_UNOBSERVED_DISTANCE: f32 = 1.0e4;

/// Magnitude above which a value counts as unobserved: the smoothing kernels
/// skip it (`1e9` in `gaussian_smooth_1d_*_kernel`) and the distance kernel
/// treats a sample at or above it as "no surface" (`1e9` in
/// `compute_esdf_from_min_tsdf_kernel`).
pub const ESDF_SMOOTHING_LIMIT: f32 = 1.0e9;

/// Largest supported ESDF grid edge: sites pack three 10-bit coordinates into
/// one `i32` (`pack_site_coords`).
pub const MAX_ESDF_GRID_AXIS: u32 = 1024;

/// Combined SDF value meaning "no observation and no obstacle"
/// (`SDF_INFINITY` in `wp_tsdf_sample.py`).
const SDF_INFINITY: f32 = 1.0e10;

/// Surface half-width of a seed site in TSDF voxels (`_seed_source_at_voxel`).
const SEED_SURFACE_BAND: f32 = 0.9;

/// Truncation-band offset in TSDF voxels (`_seed_source_at_voxel`).
const SEED_TRUNCATION_BAND: f32 = 1.1;

/// Fraction of the truncation distance probed first by the sign search
/// (`_sign_search_bounds`).
const SIGN_PROBE_FRACTION: f32 = 0.5;

/// Bits per packed site axis.
const SITE_BITS: u32 = 10;

/// Mask of one packed site axis.
const SITE_MASK: i32 = 0x3FF;

/// Packs ESDF voxel coordinates into one site word (`pack_site_coords`).
///
/// Bit layout: `| 2 unused | 10 bits Z | 10 bits Y | 10 bits X |`. Coordinates
/// must be non-negative and below [`MAX_ESDF_GRID_AXIS`].
#[must_use]
pub fn pack_site(voxel: [i32; 3]) -> i32 {
    (voxel[0] & SITE_MASK)
        | ((voxel[1] & SITE_MASK) << SITE_BITS)
        | ((voxel[2] & SITE_MASK) << (2 * SITE_BITS))
}

/// Unpacks one site word, or `None` for the empty-site sentinel (`-1`).
#[must_use]
pub fn unpack_site(packed: i32) -> Option<[i32; 3]> {
    if packed < 0 {
        return None;
    }
    Some([
        packed & SITE_MASK,
        (packed >> SITE_BITS) & SITE_MASK,
        (packed >> (2 * SITE_BITS)) & SITE_MASK,
    ])
}

/// Number of `JFA` passes for `grid_shape`: `ceil(log2(axis))` of the longest
/// axis, zero for a single-voxel axis (`compute_num_passes`).
#[must_use]
pub fn jfa_pass_count(grid_shape: [u32; 3]) -> u32 {
    grid_shape
        .iter()
        .map(|&axis| {
            if axis > 1 {
                u32::BITS - (axis - 1).leading_zeros()
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0)
}

/// The `1+JFA+2` step sequence: a `1` prefix, one pass per power of two from
/// `2^(passes-1)` down to `1`, then the `2, 1` suffix
/// (`JumpFloodingEDT._step_sequence`).
#[derive(Debug, Clone)]
pub struct JfaSteps {
    index: u32,
    pass_count: u32,
}

impl Iterator for JfaSteps {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        let index = self.index;
        if index > self.pass_count + 2 {
            return None;
        }
        self.index = index + 1;
        if index == 0 {
            return Some(1);
        }
        if index <= self.pass_count {
            return Some(1 << (self.pass_count - index));
        }
        if index == self.pass_count + 1 {
            return Some(2);
        }
        Some(1)
    }
}

/// Builds the `1+JFA+2` step sequence for `grid_shape`.
#[must_use]
pub fn jfa_steps(grid_shape: [u32; 3]) -> JfaSteps {
    JfaSteps {
        index: 0,
        pass_count: jfa_pass_count(grid_shape),
    }
}

/// Configuration for one [`EsdfIntegrator`].
///
/// Defaults follow the mapper capacity defaults: an
/// [`DEFAULT_ESDF_VOXEL_SIZE_M`] voxel, the mapper's minimum TSDF weight, a
/// one-voxel sign-search reach, and no smoothing (the Python integrator does not
/// smooth inside `compute_esdf`; callers opt in with `smooth_esdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EsdfConfig {
    /// ESDF grid dimensions `(nx, ny, nz)`, X slowest and Z fastest.
    pub grid_shape: [u32; 3],
    /// World coordinate of the ESDF grid center in metres.
    pub origin: [f32; 3],
    /// ESDF voxel edge length in metres.
    pub voxel_size: f32,
    /// Minimum dynamic TSDF weight that counts as observed.
    pub minimum_tsdf_weight: f32,
    /// Static sign-search reach in ESDF voxels; `0.0` keeps the sign query-local
    /// (`adjacent_skip_steps`).
    pub adjacent_skip_steps: f32,
    /// Smoothing passes applied by [`EsdfIntegrator::compute`], rounded up to an
    /// even count. Zero disables smoothing.
    pub smoothing_iterations: u32,
}

impl EsdfConfig {
    /// Builds a configuration with the mapper capacity defaults for `grid_shape`.
    #[must_use]
    pub fn new(grid_shape: [u32; 3]) -> Self {
        Self {
            grid_shape,
            origin: [0.0; 3],
            voxel_size: DEFAULT_ESDF_VOXEL_SIZE_M,
            minimum_tsdf_weight: DEFAULT_MINIMUM_TSDF_WEIGHT,
            adjacent_skip_steps: 1.0,
            smoothing_iterations: 0,
        }
    }

    /// Voxels in the grid.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] when the shape has a zero axis or
    /// its voxel count overflows `i32` (the packed site index is `i32`).
    pub fn n_voxels(&self) -> MapperResult<usize> {
        let n_voxels = self
            .grid_shape
            .iter()
            .try_fold(1_usize, |product, &axis| {
                usize::try_from(axis)
                    .ok()
                    .and_then(|axis| product.checked_mul(axis))
            })
            .ok_or(MapperError::InvalidConfig)?;
        if n_voxels == 0 || n_voxels > i32::MAX as usize {
            return Err(MapperError::InvalidConfig);
        }
        Ok(n_voxels)
    }

    fn validate(&self) -> MapperResult<usize> {
        if self
            .grid_shape
            .iter()
            .any(|&axis| axis == 0 || axis > MAX_ESDF_GRID_AXIS)
        {
            return Err(MapperError::InvalidConfig);
        }
        let positive = |value: f32| value > 0.0 && value.is_finite();
        if !positive(self.voxel_size) || !positive(self.minimum_tsdf_weight) {
            return Err(MapperError::InvalidConfig);
        }
        if !(self.adjacent_skip_steps.is_finite() && self.adjacent_skip_steps >= 0.0) {
            return Err(MapperError::InvalidConfig);
        }
        if self.origin.iter().any(|value| !value.is_finite()) {
            return Err(MapperError::InvalidConfig);
        }
        self.n_voxels()
    }
}

/// Seeding outcome of one ESDF pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EsdfStats {
    /// Voxels that became a site.
    pub sites: u32,
    /// Sites owned by the static channel; only these carry static sign ownership.
    pub static_sites: u32,
}

/// Dense ESDF over one block-sparse TSDF.
///
/// Construct once per grid geometry and reuse it for every frame: the site,
/// mask, distance, scratch, and weight buffers are allocated in [`Self::new`]
/// and never resized.
#[derive(Debug)]
pub struct EsdfIntegrator {
    config: EsdfConfig,
    shape: [usize; 3],
    site_index: Vec<i32>,
    static_site_mask: Vec<u32>,
    dist_field: Vec<f32>,
    scratch: Vec<f32>,
    weights: Vec<f32>,
}

/// Inputs for one static sign search along a seed-to-query line.
struct StaticSignProbe {
    site: [i32; 3],
    query: [f32; 3],
    distance: f32,
    tsdf_voxel: f32,
    truncation: f32,
    skip_steps: f32,
    esdf_voxel: f32,
}

impl EsdfIntegrator {
    /// Allocates the ESDF buffers described by `config`.
    ///
    /// # Errors
    ///
    /// Returns [`MapperError::InvalidConfig`] for a zero-overflowing or
    /// over-[`MAX_ESDF_GRID_AXIS`] shape, a non-positive voxel size or minimum
    /// weight, a negative or non-finite sign-search reach, or a non-finite
    /// origin.
    pub fn new(config: EsdfConfig) -> MapperResult<Self> {
        let n_voxels = config.validate()?;
        let shape = [
            config.grid_shape[0] as usize,
            config.grid_shape[1] as usize,
            config.grid_shape[2] as usize,
        ];
        Ok(Self {
            config,
            shape,
            site_index: vec![-1; n_voxels],
            static_site_mask: vec![0; n_voxels.div_ceil(32)],
            dist_field: vec![ESDF_UNOBSERVED_DISTANCE; n_voxels],
            scratch: vec![0.0; n_voxels],
            weights: vec![0.0; n_voxels],
        })
    }

    /// Returns the configuration this instance was built from.
    #[must_use]
    pub fn config(&self) -> &EsdfConfig {
        &self.config
    }

    /// Returns the ESDF grid shape `(nx, ny, nz)`.
    #[must_use]
    pub fn grid_shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Flat index of an in-grid voxel.
    #[must_use]
    pub fn voxel_index(&self, voxel: [i32; 3]) -> Option<usize> {
        let x = usize::try_from(voxel[0]).ok()?;
        let y = usize::try_from(voxel[1]).ok()?;
        let z = usize::try_from(voxel[2]).ok()?;
        if x >= self.shape[0] || y >= self.shape[1] || z >= self.shape[2] {
            return None;
        }
        Some(self.flat(x, y, z))
    }

    /// World coordinate of the center of an in-grid voxel.
    #[must_use]
    pub fn voxel_world(&self, voxel: [i32; 3]) -> Option<[f32; 3]> {
        self.voxel_index(voxel)?;
        Some(self.voxel_center(
            usize::try_from(voxel[0]).ok()?,
            usize::try_from(voxel[1]).ok()?,
            usize::try_from(voxel[2]).ok()?,
        ))
    }

    /// Returns the packed site index, `-1` where no site was seeded or
    /// propagated.
    #[must_use]
    pub fn site_index(&self) -> &[i32] {
        &self.site_index
    }

    /// Returns the nearest seeded site of an in-grid voxel after propagation.
    #[must_use]
    pub fn nearest_site(&self, voxel: [i32; 3]) -> Option<[i32; 3]> {
        unpack_site(*self.site_index.get(self.voxel_index(voxel)?)?)
    }

    /// Returns the packed static-ownership mask (one bit per ESDF voxel).
    #[must_use]
    pub fn static_site_mask(&self) -> &[u32] {
        &self.static_site_mask
    }

    /// Signed distance field in metres, in `(nx, ny, nz)` order with X slowest.
    ///
    /// [`ESDF_UNOBSERVED_DISTANCE`] marks a voxel whose site was never seeded.
    #[must_use]
    pub fn dist_field(&self) -> &[f32] {
        &self.dist_field
    }

    /// Dynamic TSDF weight sampled at each ESDF voxel by
    /// [`Self::compute_distance`]; the smoothing mask reads `weight <
    /// minimum_tsdf_weight`. A voxel without a site records `0.0`, so the
    /// unobserved sentinel is never averaged into the field.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Seeds sites from the TSDF (`seed_esdf_sites_gather_kernel`).
    ///
    /// Clears the site index and the static mask, then walks every ESDF voxel
    /// once, so the pass allocates nothing and has fixed work per frame.
    pub fn seed(&mut self, storage: &BlockSparseStorage) -> EsdfStats {
        self.site_index.fill(-1);
        self.static_site_mask.fill(0);
        let geometry = VoxelGeometry::from_config(storage.config());
        let has_static = storage.config().enable_static;
        let min_weight = self.config.minimum_tsdf_weight;
        let half_step = self.config.voxel_size * 0.5;
        let mut sites = 0_u32;
        let mut static_sites = 0_u32;
        for x in 0..self.shape[0] {
            for y in 0..self.shape[1] {
                for z in 0..self.shape[2] {
                    let center = self.voxel_center(x, y, z);
                    let mut source = 0_u8;
                    for sample in 0..7_usize {
                        let mut position = center;
                        if sample > 0 {
                            let axis = (sample - 1) / 2;
                            let direction = if sample % 2 == 0 { -1.0 } else { 1.0 };
                            position[axis] += direction * half_step;
                        }
                        source = source.max(seed_source(storage, &geometry, position, min_weight));
                        if source == 2 || (source == 1 && !has_static) {
                            break;
                        }
                    }
                    if source == 0 {
                        continue;
                    }
                    let tid = self.flat(x, y, z);
                    self.site_index[tid] = pack_site([cast_axis(x), cast_axis(y), cast_axis(z)]);
                    sites += 1;
                    if source == 2 {
                        self.static_site_mask[tid / 32] |= 1 << (tid % 32);
                        static_sites += 1;
                    }
                }
            }
        }
        EsdfStats {
            sites,
            static_sites,
        }
    }

    /// Runs the `1+JFA+2` propagation in place over 18-connected neighbours.
    pub fn propagate(&mut self) {
        for step in jfa_steps(self.config.grid_shape) {
            self.propagate_pass(step);
        }
    }

    /// Fills [`Self::dist_field`] with distances to the propagated site and
    /// signs them from query-local TSDF (`compute_esdf_from_min_tsdf_kernel`).
    ///
    /// A voxel with no site keeps [`ESDF_UNOBSERVED_DISTANCE`]. A query outside
    /// TSDF coverage, or one whose static seed search finds no surface, keeps the
    /// unsigned distance.
    pub fn compute_distance(&mut self, storage: &BlockSparseStorage) {
        let geometry = VoxelGeometry::from_config(storage.config());
        let storage_config = storage.config();
        let has_static = storage_config.enable_static;
        let min_weight = self.config.minimum_tsdf_weight;
        let skip_steps = self.config.adjacent_skip_steps;
        let esdf_voxel = self.config.voxel_size;
        let tsdf_voxel = storage_config.voxel_size;
        let truncation = storage_config.truncation_distance;
        for x in 0..self.shape[0] {
            for y in 0..self.shape[1] {
                for z in 0..self.shape[2] {
                    let tid = self.flat(x, y, z);
                    let Some(site) = unpack_site(self.site_index[tid]) else {
                        self.dist_field[tid] = ESDF_UNOBSERVED_DISTANCE;
                        self.weights[tid] = 0.0;
                        continue;
                    };
                    let delta = [
                        x as f32 - site[0] as f32,
                        y as f32 - site[1] as f32,
                        z as f32 - site[2] as f32,
                    ];
                    let dist_voxels =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let distance = dist_voxels * esdf_voxel;
                    let query = self.voxel_center(x, y, z);
                    let sample = sample_sdf(storage, &geometry, query, min_weight);
                    self.weights[tid] = sample.weight;
                    let mut tsdf_sdf = sample.combined;
                    // Sensor signs stay query-local; only static-owned sites may
                    // search for the surface outside a clipped static band.
                    if has_static
                        && tsdf_sdf >= 0.0
                        && dist_voxels > 0.0
                        && skip_steps > 0.0
                        && sample.in_grid
                        && self.is_static_site(site)
                    {
                        let mut static_sdf = sample.static_sdf;
                        if static_sdf > ESDF_SMOOTHING_LIMIT {
                            static_sdf = self.search_static_sign(
                                storage,
                                &geometry,
                                StaticSignProbe {
                                    site,
                                    query,
                                    distance,
                                    tsdf_voxel,
                                    truncation,
                                    skip_steps,
                                    esdf_voxel,
                                },
                            );
                        }
                        tsdf_sdf = tsdf_sdf.min(static_sdf);
                    }
                    self.dist_field[tid] = if tsdf_sdf > ESDF_SMOOTHING_LIMIT {
                        distance
                    } else if tsdf_sdf < 0.0 {
                        -distance
                    } else {
                        distance
                    };
                }
            }
        }
    }

    /// Smooths [`Self::dist_field`] in place with the separable
    /// `[1, 2, 1]` Gaussian passes of [`smooth_esdf`].
    ///
    /// The mask reads the weights sampled by [`Self::compute_distance`].
    pub fn smooth(&mut self, iterations: u32) {
        separable_smooth(
            &mut self.dist_field,
            &mut self.scratch,
            &self.weights,
            self.shape,
            self.config.minimum_tsdf_weight,
            iterations,
        );
    }

    /// Runs seed, propagation, distance, and the configured smoothing.
    ///
    /// Allocates nothing once the instance exists.
    pub fn compute(&mut self, storage: &BlockSparseStorage) -> &[f32] {
        self.seed(storage);
        self.propagate();
        self.compute_distance(storage);
        if self.config.smoothing_iterations > 0 {
            self.smooth(self.config.smoothing_iterations);
        }
        &self.dist_field
    }

    fn flat(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.shape[1] + y) * self.shape[2] + z
    }

    fn voxel_center(&self, x: usize, y: usize, z: usize) -> [f32; 3] {
        let half = [
            self.shape[0] as f32 * 0.5,
            self.shape[1] as f32 * 0.5,
            self.shape[2] as f32 * 0.5,
        ];
        let voxel = self.config.voxel_size;
        [
            self.config.origin[0] + (x as f32 + 0.5 - half[0]) * voxel,
            self.config.origin[1] + (y as f32 + 0.5 - half[1]) * voxel,
            self.config.origin[2] + (z as f32 + 0.5 - half[2]) * voxel,
        ]
    }

    fn is_static_site(&self, site: [i32; 3]) -> bool {
        let Some(tid) = self.voxel_index(site) else {
            return false;
        };
        (self.static_site_mask[tid / 32] >> (tid % 32)) & 1 != 0
    }

    fn propagate_pass(&mut self, step: u32) {
        let [nx, ny, nz] = self.shape;
        let offset = cast_axis(step as usize);
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let tid = self.flat(x, y, z);
                    let center = [cast_axis(x), cast_axis(y), cast_axis(z)];
                    let mut best = unpack_site(self.site_index[tid]);
                    let mut best_dist = best.map_or(u32::MAX, |site| {
                        site_distance(center[0], center[1], center[2], site)
                    });
                    for dx in -1_i32..=1 {
                        for dy in -1_i32..=1 {
                            for dz in -1_i32..=1 {
                                // 18-connected: six face and twelve edge neighbours.
                                if (dx == 0 && dy == 0 && dz == 0)
                                    || (dx != 0 && dy != 0 && dz != 0)
                                {
                                    continue;
                                }
                                let next = [
                                    center[0] + dx * offset,
                                    center[1] + dy * offset,
                                    center[2] + dz * offset,
                                ];
                                let (Ok(nx_i), Ok(ny_i), Ok(nz_i)) = (
                                    usize::try_from(next[0]),
                                    usize::try_from(next[1]),
                                    usize::try_from(next[2]),
                                ) else {
                                    continue;
                                };
                                if nx_i >= nx || ny_i >= ny || nz_i >= nz {
                                    continue;
                                }
                                let Some(candidate) =
                                    unpack_site(self.site_index[self.flat(nx_i, ny_i, nz_i)])
                                else {
                                    continue;
                                };
                                let candidate_dist =
                                    site_distance(center[0], center[1], center[2], candidate);
                                if candidate_dist < best_dist {
                                    best_dist = candidate_dist;
                                    best = Some(candidate);
                                }
                            }
                        }
                    }
                    self.site_index[tid] = best.map_or(-1, pack_site);
                }
            }
        }
    }

    /// Short static seed-line search (`_sign_search_bounds` +
    /// `_line_sign_sample_coords` in `compute_esdf_from_min_tsdf_kernel`).
    fn search_static_sign(
        &self,
        storage: &BlockSparseStorage,
        geometry: &VoxelGeometry,
        probe: StaticSignProbe,
    ) -> f32 {
        let seed = self.voxel_center(
            probe.site[0] as usize,
            probe.site[1] as usize,
            probe.site[2] as usize,
        );
        let direction = [
            (probe.query[0] - seed[0]) / probe.distance,
            (probe.query[1] - seed[1]) / probe.distance,
            (probe.query[2] - seed[2]) / probe.distance,
        ];
        // A half-truncation probe is a fast candidate; the fallback stays local
        // and covers the seed quantization uncertainty.
        let uncertainty = 3.0_f32.sqrt() * (probe.esdf_voxel + probe.tsdf_voxel);
        let search_distance = probe
            .distance
            .min((probe.skip_steps * probe.esdf_voxel).max(uncertainty));
        let mut band_probe = probe.distance.min(probe.truncation * SIGN_PROBE_FRACTION);
        if band_probe >= probe.distance || band_probe <= search_distance + probe.tsdf_voxel * 0.5 {
            band_probe = search_distance;
        }
        let extra_probe = i32::from(band_probe > search_distance);
        let step_size = probe.tsdf_voxel * 0.5;
        let steps_covering_search =
            cast_axis(((search_distance + uncertainty) / step_size).ceil() as usize);
        let num_steps = steps_covering_search + 1;
        let mut static_sdf = SDF_INFINITY;
        for step in 0..(num_steps + extra_probe) {
            let offset = if step == 0 {
                band_probe
            } else {
                (search_distance - (step - extra_probe) as f32 * step_size).max(-uncertainty)
            };
            let position = [
                seed[0] + direction[0] * offset,
                seed[1] + direction[1] * offset,
                seed[2] + direction[2] * offset,
            ];
            let sample = sample_sdf(storage, geometry, position, self.config.minimum_tsdf_weight);
            static_sdf = sample.static_sdf;
            if static_sdf < ESDF_SMOOTHING_LIMIT {
                break;
            }
        }
        static_sdf
    }
}

/// Integer axis cast used by the packed site index and the JFA scan.
fn cast_axis(value: usize) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

/// Squared voxel distance from `voxel` to `site`.
fn site_distance(x: i32, y: i32, z: i32, site: [i32; 3]) -> u32 {
    let dx = x - site[0];
    let dy = y - site[1];
    let dz = z - site[2];
    let squared = dx * dx + dy * dy + dz * dz;
    u32::try_from(squared).unwrap_or(u32::MAX)
}

/// TSDF sample at one world position (`wp_tsdf_sample.py`).
#[derive(Debug, Clone, Copy)]
struct SdfSample {
    /// Dynamic-channel SDF, or [`SDF_INFINITY`] below the minimum weight.
    dynamic: f32,
    /// `min(dynamic, static)`: the union of both channels.
    combined: f32,
    /// Accumulated dynamic weight (`0.0` when unobserved).
    weight: f32,
    /// Static-channel value, `+inf` for "no obstacle", [`SDF_INFINITY`] when the
    /// channel is disabled.
    static_sdf: f32,
    /// Whether the position maps into the bounded TSDF grid.
    in_grid: bool,
}

/// Samples the dynamic and static channels at `world` (`wp_tsdf_sample.py`).
///
/// An out-of-grid position or a position without a live block reports an
/// unobserved sample instead of failing.
fn sample_sdf(
    storage: &BlockSparseStorage,
    geometry: &VoxelGeometry,
    world: [f32; 3],
    min_weight: f32,
) -> SdfSample {
    let missing = SdfSample {
        dynamic: SDF_INFINITY,
        combined: SDF_INFINITY,
        weight: 0.0,
        static_sdf: SDF_INFINITY,
        in_grid: false,
    };
    let Some((key, local)) = geometry.world_to_block_and_local(world) else {
        return missing;
    };
    let missing = SdfSample {
        in_grid: true,
        ..missing
    };
    let Some(pool) = storage.find_block(key) else {
        return missing;
    };
    let Ok(voxels) = storage.voxels(pool) else {
        return missing;
    };
    let [sdf_weight, weight] = voxels[local];
    let dynamic = if weight > min_weight {
        sdf_weight / weight
    } else {
        SDF_INFINITY
    };
    let static_sdf = storage
        .static_voxels(pool)
        .map_or(SDF_INFINITY, |values| values[local]);
    SdfSample {
        dynamic,
        combined: dynamic.min(static_sdf),
        weight,
        static_sdf,
        in_grid: true,
    }
}

/// Seed source at one world position: `2` static surface, `1` sensor surface or
/// truncation band, `0` neither (`_seed_source_at_voxel`).
fn seed_source(
    storage: &BlockSparseStorage,
    geometry: &VoxelGeometry,
    world: [f32; 3],
    min_weight: f32,
) -> u8 {
    let sample = sample_sdf(storage, geometry, world, min_weight);
    let config = storage.config();
    if sample.static_sdf.abs() <= SEED_SURFACE_BAND * config.voxel_size {
        return 2;
    }
    if sample.dynamic.abs() <= SEED_SURFACE_BAND * config.voxel_size {
        return 1;
    }
    if sample.dynamic < -(config.truncation_distance - SEED_TRUNCATION_BAND * config.voxel_size) {
        return 1;
    }
    0
}

/// Applies the separable `[1, 2, 1]` Gaussian smoothing of `smooth_esdf`.
///
/// `field`, `scratch`, and `weights` share the `grid_shape` layout of
/// [`EsdfConfig::grid_shape`] (X slowest). Passes run fastest axis first and the
/// `weight < minimum_tsdf_weight` mask is applied on the slowest pass, so an
/// unobserved voxel is never averaged into its neighbours' result. Iterations
/// are rounded up to an even count, which returns the result to `field` without
/// a copy.
///
/// # Errors
///
/// Returns [`MapperError::InvalidConfig`] when a zero axis or a slice length
/// disagrees with `grid_shape`.
pub fn smooth_esdf(
    field: &mut [f32],
    scratch: &mut [f32],
    weights: &[f32],
    grid_shape: [usize; 3],
    minimum_tsdf_weight: f32,
    iterations: u32,
) -> MapperResult<()> {
    let n_voxels = grid_shape
        .iter()
        .try_fold(1_usize, |product, &axis| product.checked_mul(axis))
        .ok_or(MapperError::InvalidConfig)?;
    if n_voxels == 0
        || field.len() != n_voxels
        || scratch.len() != n_voxels
        || weights.len() != n_voxels
    {
        return Err(MapperError::InvalidConfig);
    }
    separable_smooth(
        field,
        scratch,
        weights,
        grid_shape,
        minimum_tsdf_weight,
        iterations,
    );
    Ok(())
}

/// In-place smoothing after the caller validated the buffer lengths.
fn separable_smooth(
    field: &mut [f32],
    scratch: &mut [f32],
    weights: &[f32],
    shape: [usize; 3],
    minimum_tsdf_weight: f32,
    iterations: u32,
) {
    if iterations == 0 {
        return;
    }
    // Odd counts are rounded up so the ping-pong ends in `field`: Python forces
    // an even count for the same reason (no copy, CUDA-graph safe).
    let iterations = if iterations % 2 == 1 {
        iterations + 1
    } else {
        iterations
    };
    // Fastest axis (Python's `_x` pass, ESDF Z) → middle axis (`_y`, ESDF Y) →
    // slowest axis (`_z`, ESDF X) with the weight mask.
    let axes = [2_usize, 1, 0];
    let mask = (weights, minimum_tsdf_weight);
    for _ in 0..iterations / 2 {
        smooth_axis(field, scratch, shape, axes[0], None);
        smooth_axis(scratch, field, shape, axes[1], None);
        smooth_axis(field, scratch, shape, axes[2], Some(mask));
        smooth_axis(scratch, field, shape, axes[0], None);
        smooth_axis(field, scratch, shape, axes[1], None);
        smooth_axis(scratch, field, shape, axes[2], Some(mask));
    }
}

/// One `[1, 2, 1]` pass along `axis` of `shape`, `src` into `dst`.
fn smooth_axis(
    src: &[f32],
    dst: &mut [f32],
    shape: [usize; 3],
    axis: usize,
    mask: Option<(&[f32], f32)>,
) {
    let stride: usize = shape[axis + 1..].iter().product();
    let mut coord = [0_usize; 3];
    for x in 0..shape[0] {
        coord[0] = x;
        for y in 0..shape[1] {
            coord[1] = y;
            for z in 0..shape[2] {
                coord[2] = z;
                let index = (x * shape[1] + y) * shape[2] + z;
                if let Some((weights, minimum)) = mask
                    && weights[index] < minimum
                {
                    dst[index] = src[index];
                    continue;
                }
                let center = src[index];
                if !(-ESDF_SMOOTHING_LIMIT..=ESDF_SMOOTHING_LIMIT).contains(&center) {
                    dst[index] = center;
                    continue;
                }
                let mut weighted_sum = 2.0 * center;
                let mut total_weight = 2.0;
                if coord[axis] > 0 {
                    let value = src[index - stride];
                    if (-ESDF_SMOOTHING_LIMIT..ESDF_SMOOTHING_LIMIT).contains(&value) {
                        weighted_sum += value;
                        total_weight += 1.0;
                    }
                }
                if coord[axis] + 1 < shape[axis] {
                    let value = src[index + stride];
                    if (-ESDF_SMOOTHING_LIMIT..ESDF_SMOOTHING_LIMIT).contains(&value) {
                        weighted_sum += value;
                        total_weight += 1.0;
                    }
                }
                dst[index] = weighted_sum / total_weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_words_round_trip() {
        for voxel in [[0, 0, 0], [1, 2, 3], [1023, 1023, 1023], [17, 511, 640]] {
            let packed = pack_site(voxel);
            assert!(
                packed >= 0,
                "{voxel:?} must not collide with the empty sentinel"
            );
            assert_eq!(unpack_site(packed), Some(voxel));
        }
        assert_eq!(unpack_site(-1), None);
    }

    #[test]
    fn jfa_pass_count_matches_the_python_formula() {
        assert_eq!(jfa_pass_count([16, 16, 16]), 4);
        assert_eq!(jfa_pass_count([17, 4, 1]), 5);
        assert_eq!(jfa_pass_count([1, 1, 1]), 0);
    }

    #[test]
    fn jfa_steps_are_the_documented_one_jfa_two_sequence() {
        assert_eq!(
            jfa_steps([16, 16, 16]).collect::<Vec<_>>(),
            vec![1, 8, 4, 2, 1, 2, 1]
        );
        assert_eq!(jfa_steps([1, 1, 1]).collect::<Vec<_>>(), vec![1, 2, 1]);
        assert_eq!(
            jfa_steps([4, 1, 1]).collect::<Vec<_>>(),
            vec![1, 2, 1, 2, 1]
        );
    }

    #[test]
    fn config_rejects_axis_overflow() {
        let mut config = EsdfConfig::new([1025, 1, 1]);
        assert_eq!(config.validate(), Err(MapperError::InvalidConfig));
        config.grid_shape = [1024, 1024, 1024];
        // The packed site index is `i32`, so the Python guard is voxel count, not
        // per-axis volume: 1024^3 fits and 1025^3 would not.
        assert_eq!(config.n_voxels(), Ok(1_073_741_824));
        config.grid_shape = [8, 8, 8];
        assert_eq!(config.n_voxels(), Ok(512));
    }
}
