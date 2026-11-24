// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for voxel/point extraction, semantic filtering, feature
//! sampling, raycasting, and raycast pose refinement.
//!
//! Oracle status: the Python mapper suite (`wp_voxel_extraction.py`,
//! `extractor_points.py`, `filter_semantic.py`, `pose_refiner.py`, and the CUDA
//! LM kernels) needs torch, warp, and a CUDA host, so Python-oracle parity is
//! G3-blocked and is never claimed here. Every pinned number is a literal
//! transcription of the kernel predicate hand-computed for the synthetic maps
//! below (grid `8^3`, voxel `0.1 m`, block `4`, grid center at the origin, so
//! block key `[0, 0, 0]` holds grid voxels `4..=7` and its centers start at
//! `0.05 m`):
//!
//! - surface extraction keeps `weight >= minimum_tsdf_weight` and
//!   `|sdf| <= sdf_threshold` (inclusive), while occupied `surface_only` keeps
//!   `|sdf| < sdf_threshold` (strict), so an `sdf` of exactly `-0.1` separates
//!   the two;
//! - voxels with `weight = 0.05` are unobserved under the `0.1` minimum;
//! - `sdf <= 0` selects the interior voxels;
//! - a zero crossing between two observed voxels of opposite sign samples at
//!   `t = sdf_a / (sdf_a - sdf_b)` and is owned by the voxel with `t > 0.5`;
//! - feature nodes map voxel `lx` to `floor(clamp((lx - 0.5 + 0.5 - 0.5) * 1/3,
//!   0, 1) + 0.5)`, so for `feature_grid = 2` over `block_size = 4` the x node
//!   is 0 for `lx < 2` and 1 for `lx >= 2`;
//! - a `16^3` grid filled with `sdf = x - 0.1` has 256 x-crossings, so a point
//!   budget of 512 must be fully accepted at `block_size` 1, 2, 4, the default 8,
//!   and 16, where a block holds 1, 8, 64, 512 and 4096 voxels: below the group
//!   size one 64-slot window spans many blocks, above it a block spans several
//!   windows, and both regimes must count and sample the same flat range.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;

use curobo_perception::{
    BlockFeatureField, BlockSparseStorage, DEFAULT_BLOCK_SIZE, ExtractionWorkspace, MapperError,
    PerceptionError, PixelRaycastSettings, PointQuery, PoseRefineStatus, PoseRefinerConfig,
    RaycastBuffers, RaycastPoseRefiner, SdfSample, SemanticFilter, SemanticMasks, SemanticMode,
    StorageConfig, SurfacePoints, TsdfSampler, VoxelGeometry, VoxelQuery,
};

const TOLERANCE: f32 = 1.0e-5;
const SURFACE_THRESHOLD: f32 = 0.1;
const MINIMUM_WEIGHT: f32 = 0.1;
const CROSSING_X: f32 = 0.083_333_33;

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

fn storage_config() -> StorageConfig {
    let mut config = StorageConfig::new([8, 8, 8]);
    config.voxel_size = 0.1;
    config.block_size = 4;
    config.truncation_distance = 0.2;
    config.max_blocks = 8;
    config
}

fn storage_with(config: StorageConfig) -> BlockSparseStorage {
    BlockSparseStorage::new(config).expect("valid storage config")
}

fn geometry() -> VoxelGeometry {
    VoxelGeometry::from_config(&storage_config())
}

fn write_voxel(
    storage: &mut BlockSparseStorage,
    key: [i32; 3],
    local: usize,
    sdf: f32,
    weight: f32,
) {
    let pool = storage.allocate_block(key).expect("allocates block");
    storage.voxels_mut(pool).expect("active block")[local] = [sdf * weight, weight];
}

fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lz * 16 + ly * 4 + lx
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < TOLERANCE,
        "{what}: expected {expected}, got {actual}"
    );
}

fn assert_center(actual: [f32; 3], expected: [f32; 3], what: &str) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis], what);
    }
}

/// Two adjacent blocks along x with a graded plane in each.
///
/// Block `[0, 0, 0]` per-x values: `-0.025` (w 2), `+0.05` (w 4), `+0.02`
/// (w 0.05, unobserved), `-0.1` (w 1). Block `[1, 0, 0]`: `-0.03`, `+0.02`,
/// `+0.15`, `+0.15`, all with weight 1. The asymmetric `-0.025`/`+0.05` pair
/// puts the zero crossing at `t = 1/3`, so the sampled surface point sits
/// strictly inside the voxel instead of on its face.
fn plane_map() -> BlockSparseStorage {
    let mut storage = storage_with(storage_config());
    let block_a = [(-0.025, 2.0), (0.05, 4.0), (0.02, 0.05), (-0.1, 1.0)];
    let block_b = [(-0.03, 1.0), (0.02, 1.0), (0.15, 1.0), (0.15, 1.0)];
    for ly in 0..4 {
        for lz in 0..4 {
            for (lx, &(sdf, weight)) in block_a.iter().enumerate() {
                write_voxel(
                    &mut storage,
                    [0, 0, 0],
                    local_index(lx, ly, lz),
                    sdf,
                    weight,
                );
            }
            for (lx, &(sdf, weight)) in block_b.iter().enumerate() {
                write_voxel(
                    &mut storage,
                    [1, 0, 0],
                    local_index(lx, ly, lz),
                    sdf,
                    weight,
                );
            }
        }
    }
    storage.refresh_weight_sums();
    storage
}

/// The whole `8^3` grid as `sdf = world_x - 0.1`, so every ray from `+x` hits
/// the plane at `x = 0.1` with normals along `+x`.
fn full_plane_map() -> BlockSparseStorage {
    let mut storage = storage_with(storage_config());
    let geometry = geometry();
    for key_x in -1..=0 {
        for key_y in -1..=0 {
            for key_z in -1..=0 {
                let key = [key_x, key_y, key_z];
                for local in 0..64 {
                    let center = geometry.block_local_to_world(key, local);
                    write_voxel(&mut storage, key, local, center[0] - 0.1, 1.0);
                }
            }
        }
    }
    storage.refresh_weight_sums();
    storage
}

#[test]
fn extraction_golden_surface_voxels_match_counts_and_values() {
    let storage = plane_map();
    let mut workspace = ExtractionWorkspace::new(storage.config(), 256).expect("workspace");
    let surface = workspace
        .extract_surface_voxels(&storage, SURFACE_THRESHOLD, MINIMUM_WEIGHT)
        .expect("surface extraction");

    assert_eq!(surface.len(), 80, "48 from block A plus 32 from block B");
    assert_center(surface.centers()[0], [0.05, 0.05, 0.05], "first center");
    assert_center(surface.centers()[1], [0.15, 0.05, 0.05], "second center");
    assert_center(surface.centers()[2], [0.35, 0.05, 0.05], "third center");
    assert_close(surface.sdf_values()[0], -0.025, "first sdf");
    assert_close(surface.sdf_values()[1], 0.05, "second sdf");
    assert_close(surface.sdf_values()[2], -0.1, "inclusive threshold sdf");
    assert_center(surface.centers()[48], [0.45, 0.05, 0.05], "block B first");
    assert_close(surface.sdf_values()[48], -0.03, "block B first sdf");
    assert!(
        surface
            .sdf_values()
            .iter()
            .all(|value| value.abs() <= SURFACE_THRESHOLD),
        "no voxel beyond the threshold"
    );
}

#[test]
fn extraction_golden_occupied_modes_separate_strict_and_interior() {
    let storage = plane_map();
    let mut workspace = ExtractionWorkspace::new(storage.config(), 256).expect("workspace");

    let surface_only = workspace
        .extract_occupied_voxels(
            &storage,
            VoxelQuery::surface(SURFACE_THRESHOLD, MINIMUM_WEIGHT),
        )
        .expect("surface-only occupancy");
    assert_eq!(
        surface_only.len(),
        64,
        "the strict |sdf| < 0.1 gate drops the two -0.1 voxel rows"
    );

    let interior = workspace
        .extract_occupied_voxels(
            &storage,
            VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT),
        )
        .expect("interior occupancy");
    assert_eq!(interior.len(), 48, "A lx0/lx3 (32) plus B lx0 (16)");
    let near = |value: f32, expected: f32| (value - expected).abs() < TOLERANCE;
    let count_at = |expected: f32| {
        interior
            .centers()
            .iter()
            .filter(|center| near(center[0], expected))
            .count()
    };
    assert_eq!(count_at(0.05), 16, "A lx0 voxels");
    assert_eq!(count_at(0.35), 16, "A lx3 voxels");
    assert_eq!(count_at(0.45), 16, "B lx0 voxels");
    assert_eq!(
        interior.pool_idx_per_voxel()[0],
        0,
        "first interior voxel is block A"
    );
    let pools: BTreeSet<u32> = interior.pool_idx_per_voxel().iter().copied().collect();
    assert_eq!(pools.into_iter().collect::<Vec<_>>(), vec![0, 1]);
}

#[test]
fn extraction_golden_capacity_and_empty_map_are_explicit() {
    let storage = plane_map();
    let mut small = ExtractionWorkspace::new(storage.config(), 4).expect("workspace");
    assert!(matches!(
        small.extract_surface_voxels(&storage, SURFACE_THRESHOLD, MINIMUM_WEIGHT),
        Err(MapperError::Capacity)
    ));
    small.reserve(256);
    let surface = small
        .extract_surface_voxels(&storage, SURFACE_THRESHOLD, MINIMUM_WEIGHT)
        .expect("fits after reserve");
    assert_eq!(surface.len(), 80);

    let empty = storage_with(storage_config());
    let mut workspace = ExtractionWorkspace::new(empty.config(), 64).expect("workspace");
    assert_eq!(
        workspace
            .extract_surface_voxels(&empty, SURFACE_THRESHOLD, MINIMUM_WEIGHT)
            .expect("empty surface")
            .len(),
        0
    );
    assert_eq!(
        workspace
            .extract_occupied_voxels(
                &empty,
                VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT)
            )
            .expect("empty occupancy")
            .len(),
        0
    );
    let points = workspace
        .extract_surface_points(
            &empty,
            &PointQuery {
                budget: 32,
                minimum_tsdf_weight: MINIMUM_WEIGHT,
                seed: 1,
                selection: None,
                semantic: None,
            },
        )
        .expect("empty points");
    assert_eq!(points.len(), 0);

    let features = BlockFeatureField::new(empty.config(), 1, 2).expect("field");
    let matched = workspace
        .extract_matching_feature_voxels(
            &empty,
            &features,
            &[1.0, 0.0],
            3,
            None,
            VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT),
        )
        .expect("empty matching");
    assert_eq!(matched.voxels().len(), 0);
    assert!(matched.block_pool().is_empty());
    assert!(matched.block_scores().is_empty());

    assert!(matches!(
        workspace.extract_occupied_voxels_masked(
            &empty,
            &[0_u8; 2],
            VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT)
        ),
        Err(MapperError::InvalidConfig)
    ));
    assert!(empty.is_empty());
}

#[test]
fn extraction_golden_matching_voxels_rank_blocks_by_cosine() {
    let mut storage = plane_map();
    for ly in 0..4 {
        for lz in 0..4 {
            for lx in 0..4 {
                write_voxel(&mut storage, [0, 1, 0], local_index(lx, ly, lz), -0.05, 1.0);
            }
        }
    }
    storage.refresh_weight_sums();

    let mut features = BlockFeatureField::new(storage.config(), 2, 3).expect("field");
    for pool_idx in 0..3 {
        let vector = match pool_idx {
            0 => [1.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            _ => [0.6, 0.8, 0.0],
        };
        for node in 0..features.nodes() {
            features
                .accumulate_node(pool_idx, node, &vector, 1.0)
                .expect("accumulates");
        }
    }

    let mut workspace = ExtractionWorkspace::new(storage.config(), 256).expect("workspace");
    let query = VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT);
    let matched = workspace
        .extract_matching_feature_voxels(&storage, &features, &[1.0, 0.0, 0.0], 2, None, query)
        .expect("matching extraction");

    assert_eq!(
        matched.block_pool(),
        &[0, 2],
        "block A (1.0) then block C (0.6)"
    );
    assert_close(matched.block_scores()[0], 1.0, "block A cosine");
    assert_close(matched.block_scores()[1], 0.6, "block C cosine");
    assert_eq!(
        matched.voxels().len(),
        96,
        "A contributes 32 interior voxels and C contributes all 64"
    );
    let pools: BTreeSet<u32> = matched
        .voxels()
        .pool_idx_per_voxel()
        .iter()
        .copied()
        .collect();
    assert_eq!(pools.into_iter().collect::<Vec<_>>(), vec![0, 2]);

    let strict = workspace
        .extract_matching_feature_voxels(&storage, &features, &[1.0, 0.0, 0.0], 2, Some(0.9), query)
        .expect("score-cut extraction");
    assert_eq!(strict.block_pool(), &[0], "block C falls below 0.9");
    assert_eq!(strict.voxels().len(), 32);

    assert!(matches!(
        workspace.extract_matching_feature_voxels(&storage, &features, &[1.0, 0.0], 1, None, query),
        Err(MapperError::InvalidConfig)
    ));
    assert!(matches!(
        workspace.extract_matching_feature_voxels(
            &storage,
            &features,
            &[1.0, 0.0, 0.0],
            0,
            None,
            query
        ),
        Err(MapperError::InvalidConfig)
    ));
}

fn semantic_map() -> (BlockSparseStorage, BlockFeatureField) {
    let mut storage = storage_with(storage_config());
    for local in 0..64 {
        write_voxel(&mut storage, [0, 0, 0], local, -0.05, 1.0);
    }
    storage.refresh_weight_sums();
    let mut features = BlockFeatureField::new(storage.config(), 2, 2).expect("field");
    for node in 0..features.nodes() {
        let vector = if node == 7 { [0.0, 1.0] } else { [1.0, 0.0] };
        features
            .accumulate_node(0, node, &vector, 1.0)
            .expect("accumulates");
    }
    (storage, features)
}

fn semantic_plane(storage: &mut BlockSparseStorage) -> BlockFeatureField {
    let mut features = BlockFeatureField::new(storage.config(), 2, 2).expect("field");
    let keep_vector = [1.0, 0.0];
    let other = [0.0, 1.0];
    for node in 0..features.nodes() {
        let vector = if node == 0 { keep_vector } else { other };
        for pool_idx in 0..3 {
            features
                .accumulate_node(pool_idx, node, &vector, 1.0)
                .expect("accumulates");
        }
    }
    features
}

#[test]
fn extraction_golden_semantic_filter_selects_nodes_and_modes() {
    let (storage, features) = semantic_map();
    let mut masks = SemanticMasks::new(&features);
    let target = [1.0_f32, 0.0];
    let filter = SemanticFilter::from_similarity(&target, 0.9);
    masks
        .prepare(&filter, &features, &storage)
        .expect("prepares");
    assert!(masks.is_prepared());

    let kept_nodes = (0..features.nodes())
        .filter(|&node| masks.keeps_node(0, node))
        .count();
    assert_eq!(kept_nodes, 7, "every node but node 7 matches");
    // `feature_grid = 2` over `block_size = 4` folds two voxels onto each axis
    // node, so node 7 owns the eight voxels with `lx`, `ly`, `lz` all >= 2.
    let kept_voxels = (0..64).filter(|&local| masks.keeps_voxel(0, local)).count();
    assert_eq!(kept_voxels, 56, "node 7 owns the 2 x 2 x 2 corner voxels");
    assert!(masks.keeps_voxel(0, local_index(0, 0, 0)));
    assert!(!masks.keeps_voxel(0, local_index(3, 3, 3)));

    let exclude = SemanticFilter::from_similarity(&target, 0.9).with_mode(SemanticMode::Exclude);
    masks
        .prepare(&exclude, &features, &storage)
        .expect("prepares");
    assert!(masks.keeps_voxel(0, local_index(3, 3, 3)));
    assert!(!masks.keeps_voxel(0, local_index(0, 0, 0)));
    let kept_excluded = (0..64).filter(|&local| masks.keeps_voxel(0, local)).count();
    assert_eq!(kept_excluded, 8, "exclude keeps only the node-7 corner");

    let argmax_target = [0.1_f32, 0.9];
    masks
        .prepare(
            &SemanticFilter::from_argmax(&argmax_target),
            &features,
            &storage,
        )
        .expect("prepares");
    let kept_argmax = (0..64).filter(|&local| masks.keeps_voxel(0, local)).count();
    assert_eq!(kept_argmax, 8, "only node 7 has argmax channel 1");

    let empty_target = [0.0_f32, 0.0];
    assert_eq!(
        masks.prepare(
            &SemanticFilter::from_similarity(&empty_target, 0.5),
            &features,
            &storage
        ),
        Err(MapperError::InvalidConfig),
        "cosine matching needs a nonzero target"
    );
    let no_criterion = SemanticFilter {
        target: &target,
        mode: SemanticMode::Only,
        min_similarity: None,
        require_argmax: false,
    };
    assert_eq!(
        masks.prepare(&no_criterion, &features, &storage),
        Err(MapperError::InvalidConfig)
    );

    let mut storage = plane_map();
    let features = semantic_plane(&mut storage);
    masks
        .prepare(&filter, &features, &storage)
        .expect("prepares");
    let mut workspace = ExtractionWorkspace::new(storage.config(), 64).expect("workspace");
    let points = workspace
        .extract_surface_points(
            &storage,
            &PointQuery {
                budget: 32,
                minimum_tsdf_weight: MINIMUM_WEIGHT,
                seed: 5,
                selection: None,
                semantic: Some(&masks),
            },
        )
        .expect("semantic points");
    assert_eq!(
        points.len(),
        32,
        "only the four crossings owned by node-0 voxels survive"
    );
    let owners: BTreeSet<u32> = points.sources().iter().map(|source| source[1]).collect();
    assert_eq!(
        owners,
        BTreeSet::from([0, 4, 16, 20]),
        "owners are the lx = 0 voxels with ly, lz in 0..=1"
    );
}

#[test]
fn extraction_golden_feature_sampling_normalizes_by_node_weight() {
    let (storage, mut features) = semantic_map();
    features
        .accumulate_node(0, 7, &[0.0, 2.0], 2.0)
        .expect("accumulates");
    let geometry = geometry();
    let key = [0, 0, 0];
    let corner = geometry.block_local_to_world(key, local_index(3, 3, 3));
    let mut out = [0.0_f32; 2];
    let dim = features
        .sample_node(&geometry, 0, key, corner, &mut out)
        .expect("samples");
    assert_eq!(dim, 2);
    assert_close(out[0], 0.0, "node 7 channel 0");
    assert_close(out[1], 5.0 / 3.0, "node 7 channel 1 mean over weight 3");
    let interior = geometry.block_local_to_world(key, local_index(0, 0, 0));
    features
        .sample_node(&geometry, 0, key, interior, &mut out)
        .expect("samples");
    assert_close(out[0], 1.0, "node 0 channel 0");
    assert_close(out[1], 0.0, "node 0 channel 1");
    let mut block = [0.0_f32; 2];
    let weight_sum = features.block_vector(0, &mut block).expect("block vector");
    assert_close(weight_sum, 10.0, "seven unit nodes plus the weight-3 node");
    assert_eq!(features.feature_dim(), 2);
    assert_eq!(features.nodes(), 8);
    assert_eq!(
        features.accumulate_node(0, 8, &[0.0, 0.0], 1.0),
        Err(MapperError::InvalidConfig)
    );
    assert!(!storage.is_empty());
}

fn lower_block_selection(storage: &BlockSparseStorage) -> Vec<u8> {
    let block_voxels = storage.config().block_voxels();
    let mut selection = vec![0_u8; storage.config().max_blocks as usize * block_voxels];
    for (local, slot) in selection[..block_voxels].iter_mut().enumerate() {
        if local % 4 <= 1 {
            *slot = 1;
        }
    }
    selection
}

/// A `16^3` grid fully filled with `sdf = world_x - 0.1` at `block_size`.
///
/// Every block-axis edge voxel is observed, so the plane's 256 crossings along x
/// are the only edges and they span the whole block grid. `max_blocks` is sized
/// for the exact block count, so `block_size = 1` (one voxel per block) also fits.
fn plane_map_at(block_size: u32) -> BlockSparseStorage {
    let mut config = StorageConfig::new([16, 16, 16]);
    config.block_size = block_size;
    config.voxel_size = 0.1;
    config.truncation_distance = 0.4;
    let blocks_per_axis = 16_usize.div_ceil(block_size as usize);
    config.max_blocks = u32::try_from(blocks_per_axis.pow(3)).expect("block count fits u32");
    let mut storage = storage_with(config);
    let geometry = VoxelGeometry::from_config(&config);
    let blocks = blocks_per_axis as i32;
    let offset = blocks / 2;
    for key_x in -offset..=(blocks - 1 - offset) {
        for key_y in -offset..=(blocks - 1 - offset) {
            for key_z in -offset..=(blocks - 1 - offset) {
                for local in 0..config.block_voxels() {
                    let center = geometry.block_local_to_world([key_x, key_y, key_z], local);
                    write_voxel(
                        &mut storage,
                        [key_x, key_y, key_z],
                        local,
                        center[0] - 0.1,
                        1.0,
                    );
                }
            }
        }
    }
    storage.refresh_weight_sums();
    storage
}

#[test]
fn extraction_golden_surface_points_land_on_crossings() {
    let storage = plane_map();
    let selection = lower_block_selection(&storage);
    let mut workspace = ExtractionWorkspace::new(storage.config(), 64).expect("workspace");
    let query = PointQuery {
        budget: 32,
        minimum_tsdf_weight: MINIMUM_WEIGHT,
        seed: 7,
        selection: Some(&selection),
        semantic: None,
    };
    let points: SurfacePoints<'_> = workspace
        .extract_surface_points(&storage, &query)
        .expect("point extraction");
    let sampler = TsdfSampler::new(&storage, MINIMUM_WEIGHT);

    assert_eq!(
        points.len(),
        32,
        "no refill: every proposal is accepted here"
    );
    for (index, position) in points.positions().iter().enumerate() {
        assert_close(position[0], CROSSING_X, "crossing plane along x");
        assert!(
            (0.0..=0.4).contains(&position[1]) && (0.0..=0.4).contains(&position[2]),
            "points stay inside block A"
        );
        let observed: SdfSample = sampler.sample_observed(*position);
        assert!(observed.is_observed());
        assert!(
            observed.sdf.abs() < 0.05,
            "sampled on the zero crossing, got {}",
            observed.sdf
        );
        let source = points.sources()[index];
        assert_eq!(source[0], 0, "samples come from block A");
        assert_eq!(source[1] % 4, 0, "owner voxel is the lx = 0 face");
    }

    let first = *points.positions().first().expect("non-empty");
    let repeat = workspace
        .extract_surface_points(&storage, &query)
        .expect("repeat extraction");
    assert_eq!(
        repeat.positions().first(),
        Some(&first),
        "same seed, same point"
    );
    let other = workspace
        .extract_surface_points(&storage, &PointQuery { seed: 8, ..query })
        .expect("other seed");
    assert_ne!(
        other.positions().first(),
        Some(&first),
        "a new seed re-draws the samples"
    );

    let none_selected = vec![0_u8; selection.len()];
    let empty = workspace
        .extract_surface_points(
            &storage,
            &PointQuery {
                selection: Some(&none_selected),
                ..query
            },
        )
        .expect("empty selection");
    assert_eq!(empty.len(), 0);

    assert!(matches!(
        workspace.extract_surface_points(
            &storage,
            &PointQuery {
                budget: 65,
                ..query
            },
        ),
        Err(MapperError::Capacity)
    ));
    assert!(matches!(
        workspace.extract_surface_points(&storage, &PointQuery { budget: 0, ..query }),
        Err(MapperError::InvalidConfig)
    ));
}

#[test]
fn extraction_golden_surface_points_honor_budget_at_default_block_size() {
    assert_eq!(
        DEFAULT_BLOCK_SIZE, 8,
        "the golden below must cover the mapper default"
    );
    let budget = 512;
    for block_size in [1, 2, 4, DEFAULT_BLOCK_SIZE, 16] {
        let storage = plane_map_at(block_size);
        let expected_blocks = ((16_usize).div_ceil(block_size as usize)).pow(3);
        assert_eq!(storage.active_blocks() as usize, expected_blocks);
        let mut workspace = ExtractionWorkspace::new(storage.config(), budget).expect("workspace");
        let query = PointQuery {
            budget,
            minimum_tsdf_weight: MINIMUM_WEIGHT,
            seed: 13,
            selection: None,
            semantic: None,
        };
        let points = workspace
            .extract_surface_points(&storage, &query)
            .expect("point extraction");
        assert_eq!(
            points.len(),
            budget,
            "block_size {block_size} ({} voxels per block) must honor the requested budget, got {}",
            storage.config().block_voxels(),
            points.len()
        );
        for position in points.positions() {
            assert_close(position[0], 0.1, "points sit on the plane");
        }
        let repeat = workspace
            .extract_surface_points(&storage, &query)
            .expect("repeat extraction");
        assert_eq!(repeat.len(), budget, "same seed, same accepted count");
    }
}

const RAYCAST_INTRINSICS: [f32; 9] = [8.0, 0.0, 2.0, 0.0, 8.0, 2.0, 0.0, 0.0, 1.0];
const TRUTH_POSE: [f32; 7] = [0.9, 0.05, 0.05, 0.707_106_77, 0.0, -0.707_106_77, 0.0];

fn raycast_settings(height: usize, width: usize) -> PixelRaycastSettings {
    PixelRaycastSettings {
        height,
        width,
        intrinsics: RAYCAST_INTRINSICS,
        pose: TRUTH_POSE,
        depth_minimum_distance: 0.1,
        depth_maximum_distance: 2.0,
    }
}

#[test]
fn extraction_golden_raycast_hits_the_plane_and_empty_maps_miss() {
    let storage = full_plane_map();
    let sampler = TsdfSampler::new(&storage, MINIMUM_WEIGHT);
    let camera = [TRUTH_POSE[0], TRUTH_POSE[1], TRUTH_POSE[2]];
    let direction = [-1.0_f32, 0.0, 0.0];
    let hit = sampler
        .raycast(camera, direction, 0.1, 2.0)
        .expect("plane is in front of the camera");
    assert_close(hit.position[0], 0.1, "hit x");
    assert!(
        (0.7..=0.9).contains(&hit.distance),
        "march distance {}, expected about 0.8",
        hit.distance
    );
    assert!(hit.normal[0] > 0.9, "normal points toward increasing SDF");

    let empty = storage_with(storage_config());
    let empty_sampler = TsdfSampler::new(&empty, MINIMUM_WEIGHT);
    assert!(empty_sampler.raycast(camera, direction, 0.1, 2.0).is_none());

    let mut buffers = RaycastBuffers::new(16);
    let hits = sampler
        .raycast_pixels(&raycast_settings(4, 4), &mut buffers)
        .expect("pixel raycast");
    assert_eq!(hits.hit_count(), 16, "every pixel sees the plane");
    assert!(hits.mask().iter().all(|&mask| mask == 1));
    for &depth in hits.depths() {
        assert!(
            (depth - 0.8).abs() < 0.01,
            "camera-frame depth {depth} near 0.8"
        );
    }

    let mut empty_buffers = RaycastBuffers::new(16);
    let misses = empty_sampler
        .raycast_pixels(&raycast_settings(4, 4), &mut empty_buffers)
        .expect("empty pixel raycast");
    assert_eq!(misses.hit_count(), 0);
    assert!(misses.mask().iter().all(|&mask| mask == 0));
    assert!(matches!(
        sampler.raycast_pixels(
            &PixelRaycastSettings {
                intrinsics: [0.0, 0.0, 2.0, 0.0, 8.0, 2.0, 0.0, 0.0, 1.0],
                ..raycast_settings(4, 4)
            },
            &mut buffers
        ),
        Err(PerceptionError::InvalidIntrinsics)
    ));
}

#[test]
fn extraction_golden_pose_refinement_improves_the_initial_guess() {
    let storage = full_plane_map();
    let sampler = TsdfSampler::new(&storage, MINIMUM_WEIGHT);
    let mut buffers = RaycastBuffers::new(16);
    let hits = sampler
        .raycast_pixels(&raycast_settings(4, 4), &mut buffers)
        .expect("depth render");
    let depth = hits.depths().to_vec();

    let refiner = RaycastPoseRefiner::new(PoseRefinerConfig {
        n_points: 16,
        minimum_valid_depth_pixels: 4,
        max_iterations: 40,
        inner_iterations: 2,
        minimum_tsdf_weight: MINIMUM_WEIGHT,
        ..PoseRefinerConfig::default()
    })
    .expect("refiner");

    let perturbed = [
        TRUTH_POSE[0] + 0.04,
        TRUTH_POSE[1],
        TRUTH_POSE[2],
        TRUTH_POSE[3],
        TRUTH_POSE[4],
        TRUTH_POSE[5],
        TRUTH_POSE[6],
    ];
    let refinement = refiner
        .refine(&storage, &depth, 4, 4, RAYCAST_INTRINSICS, perturbed)
        .expect("refines");
    assert_eq!(refinement.status, PoseRefineStatus::Success);
    assert!(refinement.iterations > 0);
    assert!(refinement.lm_steps >= refinement.iterations);
    assert!(refinement.accepted_steps > 0);
    assert!(refinement.rms_error.is_finite());
    let initial_error = (perturbed[0] - TRUTH_POSE[0]).abs();
    let refined_error = (refinement.pose[0] - TRUTH_POSE[0]).abs();
    assert!(
        refined_error < initial_error,
        "refined x error {refined_error} must beat the initial {initial_error}"
    );

    let too_few = refiner
        .refine(
            &storage,
            &[f32::NAN; 16],
            4,
            4,
            RAYCAST_INTRINSICS,
            perturbed,
        )
        .expect("too few pixels is a status");
    assert_eq!(too_few.status, PoseRefineStatus::TooFewDepthPixels);
    assert_eq!(too_few.iterations, 0);
    assert_eq!(too_few.lm_steps, 0);
    assert_eq!(too_few.pose, perturbed);
    assert!(too_few.rms_error.is_infinite());

    let empty = storage_with(storage_config());
    let no_surface = refiner
        .refine(&empty, &depth, 4, 4, RAYCAST_INTRINSICS, perturbed)
        .expect("empty map is a status");
    assert_eq!(no_surface.status, PoseRefineStatus::TooFewCorrespondences);
    assert_eq!(no_surface.iterations, 0);
    assert_eq!(no_surface.lm_steps, 0);
    assert_eq!(no_surface.valid_count, 0);
    assert_eq!(no_surface.pose[..3], perturbed[..3]);
    let norm = no_surface.pose[3..]
        .iter()
        .fold(0.0_f32, |sum, &value| sum + value * value)
        .sqrt();
    assert!(
        (norm - 1.0).abs() < 1.0e-6,
        "returned quaternion is normalized"
    );
}

#[test]
fn extraction_golden_repeated_frames_do_not_allocate() {
    let mut storage = plane_map();
    for ly in 0..4 {
        for lz in 0..4 {
            for lx in 0..4 {
                write_voxel(&mut storage, [0, 1, 0], local_index(lx, ly, lz), -0.05, 1.0);
            }
        }
    }
    storage.refresh_weight_sums();
    let mut features = BlockFeatureField::new(storage.config(), 2, 3).expect("field");
    for pool_idx in 0..3 {
        for node in 0..features.nodes() {
            features
                .accumulate_node(pool_idx, node, &[1.0, 0.0, 0.0], 1.0)
                .expect("accumulates");
        }
    }
    let mut masks = SemanticMasks::new(&features);
    masks
        .prepare(
            &SemanticFilter::from_similarity(&[1.0, 0.0, 0.0], 0.5),
            &features,
            &storage,
        )
        .expect("prepares");
    let selection = lower_block_selection(&storage);
    let mut workspace = ExtractionWorkspace::new(storage.config(), 256).expect("workspace");
    let mut buffers = RaycastBuffers::new(16);
    let mut depth = vec![0.0_f32; 16];
    let settings = raycast_settings(4, 4);
    let query = VoxelQuery::occupied(SURFACE_THRESHOLD, MINIMUM_WEIGHT);
    let point_query = PointQuery {
        budget: 32,
        minimum_tsdf_weight: MINIMUM_WEIGHT,
        seed: 11,
        selection: Some(&selection),
        semantic: None,
    };
    let refiner = RaycastPoseRefiner::new(PoseRefinerConfig {
        n_points: 16,
        minimum_valid_depth_pixels: 4,
        max_iterations: 4,
        inner_iterations: 2,
        minimum_tsdf_weight: MINIMUM_WEIGHT,
        ..PoseRefinerConfig::default()
    })
    .expect("refiner");
    let sampler = TsdfSampler::new(&storage, MINIMUM_WEIGHT);

    let mut run = |workspace: &mut ExtractionWorkspace, buffers: &mut RaycastBuffers| {
        workspace
            .extract_surface_voxels(&storage, SURFACE_THRESHOLD, MINIMUM_WEIGHT)
            .expect("surface");
        workspace
            .extract_occupied_voxels(&storage, query)
            .expect("occupied");
        workspace
            .extract_matching_feature_voxels(&storage, &features, &[1.0, 0.0, 0.0], 2, None, query)
            .expect("matching");
        workspace
            .extract_surface_points(&storage, &point_query)
            .expect("points");
        let hits = sampler
            .raycast_pixels(&settings, buffers)
            .expect("raycast pixels");
        depth.copy_from_slice(hits.depths());
        refiner
            .refine(&storage, &depth, 4, 4, RAYCAST_INTRINSICS, TRUTH_POSE)
            .expect("refines");
        assert!(masks.is_prepared());
    };

    run(&mut workspace, &mut buffers);
    COUNTING.with(|counting| counting.set(true));
    ALLOCATIONS.with(|count| count.set(0));
    run(&mut workspace, &mut buffers);
    COUNTING.with(|counting| counting.set(false));
    ALLOCATIONS.with(|count| {
        assert_eq!(
            count.get(),
            0,
            "repeated extraction frames must not allocate"
        );
    });
}
