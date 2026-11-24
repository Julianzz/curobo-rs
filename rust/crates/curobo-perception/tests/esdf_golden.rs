// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for the ESDF pipeline: site seeding, `1+JFA+2` propagation,
//! distance/sign recovery, and separable Gaussian smoothing.
//!
//! Oracle status: the Python mapper suite (`integrator_esdf.py`,
//! `kernel/builder/builder_esdf.py`, `esdf/kernel/wp_jfa.py`,
//! `esdf/edt_jump_flooding.py`, and `tests/_src/perception/mapper/test_esdf_sign.py`)
//! needs torch and warp on a CUDA host, so Python-oracle parity is G3-blocked and
//! is never claimed here. Every pinned number below is derived by hand from those
//! kernels:
//!
//! - seed source: static surface if `|static_sdf| <= 0.9 * tsdf_voxel`, otherwise
//!   sensor surface if `|dynamic_sdf| <= 0.9 * tsdf_voxel`, otherwise a
//!   truncation-band site if `dynamic_sdf < -(truncation - 1.1 * tsdf_voxel)`;
//! - propagation: the `1+JFA+2` step sequence `[1, 8, 4, 2, 1, 2, 1]` for a 16^3
//!   grid over 18-connected neighbours;
//! - distance: `sqrt(sum(delta^2)) * esdf_voxel` to the propagated site, negated
//!   where the query-local combined TSDF sample is below zero, kept unsigned
//!   where that sample is unobserved (`1e10`);
//! - the empty-site sentinel is `1e4` and smoothing is the `[1, 2, 1]` separable
//!   kernel whose unobserved mask is applied on the slowest (ESDF X) pass.
//!
//! The fixtures are a plane built by hand into the block-sparse TSDF, so the
//! nearest-site distance is known exactly: every seeded row lies at or below the
//! plane, which makes the free-space distance equal the analytic plane distance.
//! Sites themselves are the only rows whose distance is zero, and the solid side
//! is checked against the exact Euclidean distance transform of the seeded set
//! (brute force over every site) rather than against the plane, because the
//! Python `gather` seeding deliberately dilates the band around the surface.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_perception::{
    BlockSparseStorage, ESDF_UNOBSERVED_DISTANCE, EsdfConfig, EsdfIntegrator, EsdfStats,
    StorageConfig, jfa_steps, smooth_esdf, unpack_site,
};

const GRID: usize = 16;
const BLOCK: usize = 4;
const BLOCKS: usize = GRID / BLOCK;
const BLOCK_OFFSET: i32 = (BLOCKS / 2) as i32;
const TSDF_VOXEL: f32 = 0.1;
const TRUNCATION: f32 = 0.2;
/// Plane through the TSDF voxel center of row `z = 7`.
const SURFACE_Z: f32 = -0.05;
/// Tolerance of every comparison against the hand-derived oracle.
const TOLERANCE: f32 = 1e-4;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

impl CountingAllocator {
    fn record() {
        let _ = COUNTING.try_with(|counting| {
            if counting.get() {
                let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
            }
        });
    }
}

// SAFETY: UB category 13 (library contract). Every method below delegates allocation
// to `System`, which upholds `GlobalAlloc`'s alignment, lifetime and thread-safety
// contract; the extra counters are thread-local and cannot race with other threads.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: UB category 13. `GlobalAlloc` callers guarantee a valid, nonzero `Layout`;
    // `System::alloc` returns an aligned block or null and this call never dereferences
    // the pointer. `record` only mutates thread-local counters.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: UB category 13. `layout` is the nonzero layout guaranteed by the
        // `GlobalAlloc::alloc` caller; forwarding it to `System` preserves alignment
        // and allocation ownership, and the result is returned without dereference.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: UB category 13. `GlobalAlloc` callers guarantee a valid, nonzero `Layout`;
    // `System::alloc_zeroed` returns an aligned block whose requested bytes are zeroed,
    // or null. `record` only mutates thread-local counters.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: UB category 13. `layout` is the nonzero layout guaranteed by the
        // `GlobalAlloc::alloc_zeroed` caller; `System` zero-initializes the requested
        // bytes and returns an aligned block or null, without any dereference here.
        unsafe { System.alloc_zeroed(layout) }
    }

    // SAFETY: UB category 12. The `GlobalAlloc` caller guarantees `ptr` came from this
    // allocator with the same `layout`; `System::dealloc` frees exactly that live block
    // and the pointer is never used again by the counting wrapper.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: UB category 12. `ptr` and `layout` are the original pair from a live
        // allocation made by this allocator, as required by `GlobalAlloc::dealloc`;
        // `System::dealloc` frees that block exactly once.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocations<T>(body: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    COUNTING.with(|counting| counting.set(true));
    let value = body();
    COUNTING.with(|counting| counting.set(false));
    (value, ALLOCATIONS.with(Cell::get))
}

fn esdf_config() -> EsdfConfig {
    let mut config = EsdfConfig::new([GRID as u32; 3]);
    config.voxel_size = TSDF_VOXEL;
    config.minimum_tsdf_weight = 0.1;
    config.adjacent_skip_steps = 1.0;
    config.smoothing_iterations = 0;
    config
}

fn new_storage(enable_static: bool) -> BlockSparseStorage {
    let mut config = StorageConfig::new([GRID as u32; 3]);
    config.voxel_size = TSDF_VOXEL;
    config.block_size = BLOCK as u32;
    config.truncation_distance = TRUNCATION;
    config.max_blocks = (BLOCKS * BLOCKS * BLOCKS) as u32;
    config.enable_static = enable_static;
    BlockSparseStorage::new(config).expect("fixture storage config is valid")
}

fn voxel_world(index: [usize; 3]) -> [f32; 3] {
    let half = GRID as f32 * 0.5;
    [
        (index[0] as f32 + 0.5 - half) * TSDF_VOXEL,
        (index[1] as f32 + 0.5 - half) * TSDF_VOXEL,
        (index[2] as f32 + 0.5 - half) * TSDF_VOXEL,
    ]
}

fn plane_sdf(index: [usize; 3], surface_z: f32) -> f32 {
    voxel_world(index)[2] - surface_z
}

fn field_of(field: &[f32], voxel: [usize; 3]) -> f32 {
    field[(voxel[0] * GRID + voxel[1]) * GRID + voxel[2]]
}

/// Dynamic plane: `[sum(sdf * w), sum(w)] = [sdf, 1]` inside the truncation band.
///
/// The stored rows are `z = 5..=9` (`|sdf| <= 0.2`): row 7 is the surface, rows
/// 5..=6 are the truncation band, and the gather probes seed ESDF rows 4..=7.
fn dynamic_plane(surface_z: f32, flip_sign: bool) -> BlockSparseStorage {
    let mut storage = new_storage(false);
    for bx in 0..BLOCKS {
        for by in 0..BLOCKS {
            for bz in 0..BLOCKS {
                let key = [
                    bx as i32 - BLOCK_OFFSET,
                    by as i32 - BLOCK_OFFSET,
                    bz as i32 - BLOCK_OFFSET,
                ];
                let pool = storage
                    .allocate_block(key)
                    .expect("fixture block fits the pool");
                for lx in 0..BLOCK {
                    for ly in 0..BLOCK {
                        for lz in 0..BLOCK {
                            let voxel = [bx * BLOCK + lx, by * BLOCK + ly, bz * BLOCK + lz];
                            let sdf = plane_sdf(voxel, surface_z);
                            if sdf.abs() > TRUNCATION {
                                continue;
                            }
                            let sample = if flip_sign { -sdf } else { sdf };
                            let local = (lz * BLOCK + ly) * BLOCK + lx;
                            storage.voxels_mut(pool).expect("fixture block is live")[local] =
                                [sample, 1.0];
                        }
                    }
                }
            }
        }
    }
    storage
}

/// Static plane: the primitive SDF channel only, clipped to `|sdf| <= band`.
///
/// A band of `0.15` stores rows `z = 6..=8` (`sdf` -0.1, 0.0, +0.1) while leaving
/// row 5 (`|sdf| = 0.2`) unclipped, so the negative side of the band is present
/// and the seed-line search has a surface to find.
fn static_plane(surface_z: f32, band: f32) -> BlockSparseStorage {
    let mut storage = new_storage(true);
    for bx in 0..BLOCKS {
        for by in 0..BLOCKS {
            for bz in 0..BLOCKS {
                let key = [
                    bx as i32 - BLOCK_OFFSET,
                    by as i32 - BLOCK_OFFSET,
                    bz as i32 - BLOCK_OFFSET,
                ];
                let pool = storage
                    .allocate_block(key)
                    .expect("fixture block fits the pool");
                for lx in 0..BLOCK {
                    for ly in 0..BLOCK {
                        for lz in 0..BLOCK {
                            let voxel = [bx * BLOCK + lx, by * BLOCK + ly, bz * BLOCK + lz];
                            let sdf = plane_sdf(voxel, surface_z);
                            if sdf.abs() > band {
                                continue;
                            }
                            let local = (lz * BLOCK + ly) * BLOCK + lx;
                            storage
                                .set_static_voxel(pool, local, sdf)
                                .expect("fixture block is live with the static channel on");
                        }
                    }
                }
            }
        }
    }
    storage
}

fn seeded_sites(integrator: &EsdfIntegrator) -> Vec<[i32; 3]> {
    let mut sites: Vec<[i32; 3]> = integrator
        .site_index()
        .iter()
        .filter_map(|&site| unpack_site(site))
        .collect();
    sites.sort_unstable();
    sites.dedup();
    sites
}

fn exact_distance(sites: &[[i32; 3]], voxel: [i32; 3]) -> f32 {
    let squared = sites
        .iter()
        .map(|site| {
            let delta = [
                (voxel[0] - site[0]) as f32,
                (voxel[1] - site[1]) as f32,
                (voxel[2] - site[2]) as f32,
            ];
            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]
        })
        .fold(f32::INFINITY, f32::min);
    squared.sqrt() * TSDF_VOXEL
}

fn assert_near(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < TOLERANCE,
        "{what}: expected {expected}, got {actual}"
    );
}

fn compute_plane(flip_sign: bool) -> Vec<f32> {
    let storage = dynamic_plane(SURFACE_Z, flip_sign);
    let mut integrator = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    integrator.compute(&storage).to_vec()
}

#[test]
fn esdf_golden_dynamic_plane_matches_exact_edt_and_plane_sign() {
    let storage = dynamic_plane(SURFACE_Z, false);
    let mut integrator = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    let stats = integrator.seed(&storage);
    assert!(stats.sites > 0, "the plane must seed sites");
    assert_eq!(
        stats.static_sites, 0,
        "a dynamic-only fixture owns no static site"
    );
    let sites = seeded_sites(&integrator);
    assert_eq!(
        sites.len(),
        4 * GRID * GRID,
        "rows z = 4..=7 seed: one surface row plus the truncation band"
    );

    integrator.propagate();
    integrator.compute_distance(&storage);
    let field = integrator.dist_field();

    for x in 0..GRID {
        for y in 0..GRID {
            for z in 0..GRID {
                let voxel = [x, y, z];
                let value = field_of(field, voxel);
                let magnitude = exact_distance(&sites, [x as i32, y as i32, z as i32]);
                assert_near(
                    value.abs(),
                    magnitude,
                    &format!("nearest-site distance at {voxel:?}"),
                );
                if (4..=6).contains(&z) {
                    assert!(
                        value <= 0.0,
                        "seeded solid-side row {voxel:?} must be signed non-positive, got {value}"
                    );
                } else if z == 7 {
                    assert_near(value, 0.0, "site row keeps a zero distance");
                } else {
                    assert!(
                        value > 0.0,
                        "free-side row {voxel:?} must stay positive, got {value}"
                    );
                }
                if z >= 8 {
                    assert_near(
                        value,
                        voxel_world(voxel)[2] - SURFACE_Z,
                        &format!("analytic plane distance at {voxel:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn esdf_golden_sign_flip_is_detected() {
    let reference = compute_plane(false);
    let flipped = compute_plane(true);
    let mut reference_violations = 0;
    let mut flipped_violations = 0;
    for x in 0..GRID {
        for y in 0..GRID {
            for z in 8..=9 {
                let voxel = [x, y, z];
                if field_of(&reference, voxel) <= 0.0 {
                    reference_violations += 1;
                }
                if field_of(&flipped, voxel) <= 0.0 {
                    flipped_violations += 1;
                }
            }
        }
    }
    assert_eq!(
        reference_violations, 0,
        "the covered free-space rows are positive on the reference field"
    );
    assert_eq!(
        flipped_violations,
        2 * GRID * GRID,
        "flipping the stored TSDF sign must fail the same positive-sign assertion"
    );
}

#[test]
fn esdf_golden_static_band_sign_search_recovers_the_sign() {
    let storage = static_plane(SURFACE_Z, 0.15);
    let mut integrator = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    let stats = integrator.seed(&storage);
    assert_eq!(
        stats,
        EsdfStats {
            sites: (GRID * GRID * 2) as u32,
            static_sites: (GRID * GRID * 2) as u32,
        },
        "the gathered static surface seeds ESDF rows z = 6..=7 with static ownership"
    );
    let sites = seeded_sites(&integrator);
    integrator.propagate();
    integrator.compute_distance(&storage);
    let field = integrator.dist_field();

    for x in 0..GRID {
        for y in 0..GRID {
            for z in 0..GRID {
                let voxel = [x, y, z];
                let value = field_of(field, voxel);
                assert_near(
                    value.abs(),
                    exact_distance(&sites, [x as i32, y as i32, z as i32]),
                    &format!("nearest-site distance at {voxel:?}"),
                );
                if z <= 7 {
                    assert!(
                        value <= 0.0,
                        "solid-side row {voxel:?} must be signed non-positive, got {value}"
                    );
                } else {
                    assert!(
                        value > 0.0,
                        "free-side row {voxel:?} must stay positive, got {value}"
                    );
                }
            }
        }
    }

    // Row z = 5 lies outside the clipped static band (`|sdf| = 0.2 > 0.15`), so its
    // sign comes from the static seed-line search and not from the local sample.
    for x in 0..GRID {
        for y in 0..GRID {
            assert!(
                field_of(field, [x, y, 5]) < 0.0,
                "the seed-line search must recover the interior sign at ({x}, {y}, 5)"
            );
        }
    }
}

#[test]
fn esdf_golden_empty_site_set_keeps_the_documented_sentinel() {
    let storage = new_storage(false);
    let mut integrator = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    let stats = integrator.seed(&storage);
    assert_eq!(
        stats,
        EsdfStats {
            sites: 0,
            static_sites: 0,
        },
        "an empty storage seeds no site"
    );
    integrator.compute(&storage);
    assert!(
        integrator
            .dist_field()
            .iter()
            .all(|&value| value == ESDF_UNOBSERVED_DISTANCE),
        "every voxel keeps the documented 1e4 sentinel"
    );
    assert!(
        integrator.weights().iter().all(|&weight| weight == 0.0),
        "no voxel is observed without a block"
    );
    integrator.smooth(2);
    assert!(
        integrator
            .dist_field()
            .iter()
            .all(|&value| value == ESDF_UNOBSERVED_DISTANCE),
        "smoothing preserves a uniform sentinel field"
    );
}

#[test]
fn esdf_golden_smoothing_matches_the_hand_computed_kernel() {
    // Two iterations of [1, 2, 1] / 4 along each axis equal one [1, 4, 6, 4, 1] / 16
    // pass: 6 / 16 = 0.375, 4 / 16 = 0.25, 1 / 16 = 0.0625. The spike sits two
    // voxels clear of every face, so no boundary pass renormalizes a nonzero cell.
    const SIDE: usize = 9;
    const SHAPE: [usize; 3] = [SIDE, SIDE, SIDE];
    let mut field = vec![0.0_f32; SIDE * SIDE * SIDE];
    let mut scratch = vec![0.0_f32; field.len()];
    let weights = vec![1.0_f32; field.len()];
    let at =
        |field: &[f32], voxel: [usize; 3]| field[(voxel[0] * SIDE + voxel[1]) * SIDE + voxel[2]];
    field[(4 * SIDE + 4) * SIDE + 4] = 4.0;

    smooth_esdf(&mut field, &mut scratch, &weights, SHAPE, 0.1, 2).expect("buffers match the grid");

    assert_near(
        at(&field, [4, 4, 4]),
        4.0 * 0.375 * 0.375 * 0.375,
        "kernel center",
    );
    assert_near(
        at(&field, [5, 4, 4]),
        4.0 * 0.25 * 0.375 * 0.375,
        "one step on X",
    );
    assert_near(
        at(&field, [6, 4, 4]),
        4.0 * 0.0625 * 0.375 * 0.375,
        "two steps on X",
    );
    assert_near(
        at(&field, [5, 5, 5]),
        4.0 * 0.25 * 0.25 * 0.25,
        "one step on each axis",
    );
    assert_near(
        field.iter().sum::<f32>(),
        4.0,
        "an unmasked interior kernel conserves the field",
    );
}

#[test]
fn esdf_golden_smoothing_mask_skips_the_slowest_pass() {
    const SIDE: usize = 9;
    const SHAPE: [usize; 3] = [SIDE, SIDE, SIDE];
    let at =
        |field: &[f32], voxel: [usize; 3]| field[(voxel[0] * SIDE + voxel[1]) * SIDE + voxel[2]];
    let spike = (4 * SIDE + 4) * SIDE + 4;
    let mut masked = vec![0.0_f32; SIDE * SIDE * SIDE];
    let mut scratch = vec![0.0_f32; masked.len()];
    let observed = vec![1.0_f32; masked.len()];
    let unobserved = vec![0.0_f32; masked.len()];
    masked[spike] = 4.0;

    smooth_esdf(&mut masked, &mut scratch, &unobserved, SHAPE, 0.1, 2)
        .expect("buffers match the grid");

    // With every weight below the threshold the slowest (ESDF X) pass copies, so
    // only the fastest and middle axes smooth: 0.375 * 0.375 at the spike and no
    // spread along X.
    assert_near(
        at(&masked, [4, 4, 4]),
        4.0 * 0.375 * 0.375,
        "spike after two triples",
    );
    assert_near(
        at(&masked, [4, 5, 4]),
        4.0 * 0.375 * 0.25,
        "middle-axis step",
    );
    assert_eq!(
        at(&masked, [3, 4, 4]),
        0.0,
        "the masked slowest pass leaves no X spread"
    );

    let mut unmasked = vec![0.0_f32; SIDE * SIDE * SIDE];
    unmasked[spike] = 4.0;
    smooth_esdf(&mut unmasked, &mut scratch, &observed, SHAPE, 0.1, 2)
        .expect("buffers match the grid");
    assert!(
        at(&unmasked, [3, 4, 4]) > TOLERANCE,
        "an observed field does spread along X"
    );
    assert!(
        (at(&masked, [4, 4, 4]) - at(&unmasked, [4, 4, 4])).abs() > TOLERANCE,
        "the mask changes the result, so it is applied"
    );
}

#[test]
fn esdf_golden_smoothing_skips_values_above_the_limit() {
    const SHAPE: [usize; 3] = [4, 4, 4];
    let mut field = vec![0.0_f32; 64];
    let mut scratch = vec![0.0_f32; 64];
    let weights = vec![1.0_f32; 64];
    let spike = (2 * 4 + 2) * 4 + 2;
    field[spike] = 1.0e10;

    smooth_esdf(&mut field, &mut scratch, &weights, SHAPE, 0.1, 2).expect("buffers match the grid");

    assert_eq!(field[spike], 1.0e10, "a value above 1e9 is never averaged");
    assert!(
        field
            .iter()
            .enumerate()
            .all(|(index, &value)| index == spike || value == 0.0),
        "an above-limit value never leaks into its neighbours"
    );
}

#[test]
fn esdf_golden_integrator_smoothing_matches_the_separable_profile() {
    let storage = dynamic_plane(SURFACE_Z, false);
    let mut plain = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    let unsmoothed = plain.compute(&storage).to_vec();

    let mut config = esdf_config();
    config.smoothing_iterations = 2;
    let mut smoothed = EsdfIntegrator::new(config).expect("fixture esdf config is valid");
    let field = smoothed.compute(&storage);

    // The field depends on z only, so the fastest and middle passes are identities
    // and the masked slowest pass is one too: two iterations reduce to the
    // [1, 2, 1] / 4 kernel applied twice along z, i.e. [1, 4, 6, 4, 1] / 16.
    for x in 0..GRID {
        for y in 0..GRID {
            for z in 2..GRID - 2 {
                let expected = (unsmoothed[(x * GRID + y) * GRID + z - 2]
                    + 4.0 * unsmoothed[(x * GRID + y) * GRID + z - 1]
                    + 6.0 * unsmoothed[(x * GRID + y) * GRID + z]
                    + 4.0 * unsmoothed[(x * GRID + y) * GRID + z + 1]
                    + unsmoothed[(x * GRID + y) * GRID + z + 2])
                    / 16.0;
                assert_near(
                    field[(x * GRID + y) * GRID + z],
                    expected,
                    &format!("smoothed column at ({x}, {y}, {z})"),
                );
            }
        }
    }
    // Literal transcription for the site row: (0 + 4 * 0 + 6 * 0 + 4 * 0.1 + 0.2) / 16.
    assert_near(
        field_of(field, [0, 0, 7]),
        0.6 / 16.0,
        "two-iteration [1, 4, 6, 4, 1] average at the site row",
    );

    let mut odd_config = esdf_config();
    odd_config.smoothing_iterations = 1;
    let mut odd = EsdfIntegrator::new(odd_config).expect("fixture esdf config is valid");
    assert_eq!(
        odd.compute(&storage),
        field,
        "an odd iteration count rounds up to the same even result"
    );
}

#[test]
fn esdf_golden_jfa_schedule_is_the_documented_sequence() {
    assert_eq!(
        jfa_steps([GRID as u32; 3]).collect::<Vec<_>>(),
        vec![1, 8, 4, 2, 1, 2, 1],
        "1 + JFA (log2 16 = 4 passes) + 2"
    );
}

#[test]
fn esdf_golden_compute_allocates_nothing_after_warmup() {
    let storage = dynamic_plane(SURFACE_Z, false);
    let mut integrator = EsdfIntegrator::new(esdf_config()).expect("fixture esdf config is valid");
    integrator.compute(&storage);
    let (_, allocations) = measure_allocations(|| integrator.compute(&storage));
    assert_eq!(allocations, 0, "a reuse pass must not allocate");
}
