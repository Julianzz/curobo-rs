// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conformance of the mapper kernels.
//!
//! Most tests anchor the native CPU reference on an independent oracle: the
//! `curobo-perception` stage the kernel mirrors, a closed-form field, or the
//! brute-force nearest site. The `cubecl-wgpu` route is then compared against
//! that reference at the portable tolerance, the multiplier policy of the parity
//! harness. CUDA is **G3-blocked** on this host: no test here claims a CUDA
//! result.

use std::time::Instant;

use curobo_gpu::{
    Backend, BackendKind, Capability, CapabilityError, CapabilitySet, CpuBackend, GpuError,
};
use curobo_kernels::{
    COMPACT_CAPACITY, CoreKernel, CoreShape, Fixture, KernelError, Support, capability_matrix,
    client_for, hash_allocation, mapper_fixtures, run_reference, time_reference,
};
use curobo_parity::{Backend as ParityBackend, EffectiveTolerance, Tolerance};
use curobo_perception::{
    BlockSparseStorage, CameraObservationView, ESDF_UNOBSERVED_DISTANCE, IntegratorConfig,
    LidarRangeImage, MeshExtractionConfig, MeshExtractionWorkspace, StorageConfig, TsdfIntegrator,
    UNCOLORED_VERTEX, VoxelGeometry, extract_mesh_block, jfa_steps, smooth_esdf,
};

const BASE_TOLERANCE: Tolerance = Tolerance {
    atol: 1.0e-5,
    rtol: 1.0e-4,
};
const CPU_MULTIPLIER: f32 = 1.0;
const PORTABLE_MULTIPLIER: f32 = 2.0;

fn tolerance(backend: ParityBackend) -> EffectiveTolerance {
    match backend {
        ParityBackend::Cpu | ParityBackend::Cuda => BASE_TOLERANCE.effective(CPU_MULTIPLIER),
        ParityBackend::Portable => BASE_TOLERANCE.effective(PORTABLE_MULTIPLIER),
    }
}

fn assert_close(what: &str, expected: &[f32], actual: &[f32], effective: EffectiveTolerance) {
    assert_eq!(expected.len(), actual.len(), "{what}: length mismatch");
    for (index, (want, got)) in expected.iter().zip(actual).enumerate() {
        assert!(
            want.is_finite() && got.is_finite(),
            "{what}[{index}]: non-finite expected {want} or actual {got}"
        );
        let allowed = effective.allowed(*want);
        assert!(
            (want - got).abs() <= allowed,
            "{what}[{index}]: expected {want}, got {got}, allowed {allowed}"
        );
    }
}

fn fixture(kernel: CoreKernel) -> Fixture {
    mapper_fixtures()
        .into_iter()
        .find(|fixture| fixture.kernel() == kernel)
        .unwrap_or_else(|| panic!("no mapper fixture for {}", kernel.key()))
}

fn run(fixture: &Fixture) -> Vec<Vec<f32>> {
    run_reference(fixture)
        .expect("the native CPU reference runs")
        .all()
        .to_vec()
}

fn outputs(fixture: &Fixture) -> curobo_kernels::Outputs {
    run_reference(fixture).expect("the native CPU reference runs")
}

fn storage() -> BlockSparseStorage {
    let mut config = StorageConfig::new([16, 16, 16]);
    config.voxel_size = 0.1;
    config.block_size = 4;
    config.truncation_distance = 0.4;
    config.max_blocks = 64;
    BlockSparseStorage::new(config).expect("a valid storage")
}

fn depth_frame() -> (Vec<f32>, [f32; 9], [f32; 7]) {
    let depth: Vec<f32> = (0..16).map(|index| 0.8 + 0.05 * index as f32).collect();
    let intrinsics = [6.0, 0.0, 2.0, 0.0, 6.0, 2.0, 0.0, 0.0, 1.0];
    let pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    (depth, intrinsics, pose)
}

fn camera_fixture(
    positions: Vec<f32>,
    depth: &[f32],
    intrinsics: [f32; 9],
    pose: [f32; 7],
) -> Fixture {
    let voxels = positions.len() / 3;
    Fixture::builder(
        CoreKernel::MapperTsdfIntegrate,
        CoreShape::mapper(voxels, voxels, 4, 4, 0, 0, 0),
    )
    .read("voxel", positions)
    .read("depth", depth.to_vec())
    .read("intrinsics", intrinsics.to_vec())
    .read("pose", pose.to_vec())
    .read("scalars", vec![0.4, 0.1, 10.0, 0.1, 1.0])
    .write("sdf_weight", voxels)
    .write("weight", voxels)
    .build()
}

#[test]
fn mapper_conformance_hash_probe_is_a_capacity_bounded_spatial_hash() {
    let fixture = fixture(CoreKernel::MapperHashProbe);
    let outputs = run(&fixture);
    let capacity = fixture.shape().capacity as f32;
    let slots = &outputs[0];
    let collisions = &outputs[1];
    let blocks = fixture.input(1).expect("blocks binding");
    assert_eq!(slots.len(), blocks.len() / 3);
    for (index, slot) in slots.iter().enumerate() {
        assert!(
            *slot >= 0.0 && *slot < capacity,
            "hash slot {index} is {slot}, outside [0, {capacity})"
        );
        let earlier = (0..index).filter(|&other| slots[other] == *slot).count();
        assert_eq!(
            collisions[index], earlier as f32,
            "collision depth of block {index}"
        );
    }
    let repeated = &slots[..4];
    assert_eq!(
        repeated[0], repeated[3],
        "a repeated block key hashes to the same slot"
    );
    assert_eq!(collisions[3], 1.0, "the repeated key is a collision");
}

#[test]
fn mapper_conformance_hash_allocate_matches_the_block_table() {
    let fixture = fixture(CoreKernel::MapperHashAllocate);
    let allocation = hash_allocation(&outputs(&fixture)).expect("every key fits");
    let blocks = fixture.input(1).expect("blocks binding");
    let mut storage = storage();
    let mut expected_pool = Vec::new();
    let mut expected_reused = Vec::new();
    for index in 0..blocks.len() / 3 {
        let coords = [
            blocks[index * 3] as i32,
            blocks[index * 3 + 1] as i32,
            blocks[index * 3 + 2] as i32,
        ];
        let already = storage.find_block(coords).is_some();
        let pool = storage
            .allocate_block(coords)
            .expect("the block table holds every key");
        expected_pool.push(pool);
        expected_reused.push(u8::from(already));
    }
    assert_eq!(allocation.pool, expected_pool, "pool index per block");
    assert_eq!(allocation.reused, expected_reused, "reuse flags");
    assert_eq!(allocation.allocated, storage.num_allocated() as usize);
    assert_eq!(allocation.failed, 0);
}

#[test]
fn mapper_conformance_hash_allocation_exhaustion_is_a_typed_error() {
    let exhausted = curobo_kernels::mapper::hash_exhaustion_fixture(2);
    let error =
        hash_allocation(&outputs(&exhausted)).expect_err("two pool blocks cannot hold six keys");
    match error {
        KernelError::HashCapacity {
            reason,
            allocated,
            failures,
        } => {
            assert_eq!(reason, "pool");
            assert_eq!(allocated, 2);
            assert_eq!(failures, 3);
        }
        other => panic!("expected a typed hash capacity error, got {other:?}"),
    }
}

#[test]
fn mapper_conformance_tsdf_integration_matches_the_integrator() {
    let (depth, intrinsics, pose) = depth_frame();
    let mut storage = storage();
    let config = *storage.config();
    let mut integrator = TsdfIntegrator::new(
        &config,
        IntegratorConfig {
            depth_min: 0.1,
            depth_max: 10.0,
            ..IntegratorConfig::new()
        },
    )
    .expect("an integrator");
    let view = CameraObservationView::new(&depth, 4, 4, intrinsics, pose, 1.0)
        .expect("a camera observation");
    integrator
        .integrate_camera(&mut storage, &view)
        .expect("the frame integrates");
    assert!(
        storage.num_allocated() > 0,
        "the golden frame must allocate blocks"
    );

    let geometry = VoxelGeometry::from_config(&config);
    let mut positions = Vec::new();
    let mut expected = Vec::new();
    for pool in 0..storage.num_allocated() {
        let Ok(coords) = storage.block_coords(pool) else {
            continue;
        };
        let voxels = storage.voxels(pool).expect("an active block");
        for (local, voxel) in voxels.iter().enumerate() {
            positions.extend(geometry.block_local_to_world(coords, local));
            expected.push(*voxel);
        }
    }
    let fixture = camera_fixture(positions, &depth, intrinsics, pose);
    let outputs = run(&fixture);
    let sdf_weight: Vec<f32> = expected.iter().map(|voxel| voxel[0]).collect();
    let weight: Vec<f32> = expected.iter().map(|voxel| voxel[1]).collect();
    assert_close(
        "tsdf sdf_weight",
        &sdf_weight,
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "tsdf weight",
        &weight,
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn mapper_conformance_lidar_integration_matches_the_integrator() {
    let width = 8;
    let height = 4;
    let ranges: Vec<f32> = (0..width * height)
        .map(|index| 1.0 + 0.002 * index as f32)
        .collect();
    let pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let valid_range = [0.5, 10.0];
    let elevation = [-0.5, 0.5];
    let image = LidarRangeImage::new(&ranges, height, width, pose, valid_range, elevation)
        .expect("a LiDAR observation");
    let mut storage = storage();
    let config = *storage.config();
    let mut integrator =
        TsdfIntegrator::new(&config, IntegratorConfig::new()).expect("an integrator");
    integrator
        .integrate_lidar(&mut storage, &image)
        .expect("the range image integrates");
    assert!(
        storage.num_allocated() > 0,
        "the golden range image must allocate blocks"
    );

    let geometry = VoxelGeometry::from_config(&config);
    let mut positions = Vec::new();
    let mut expected = Vec::new();
    for pool in 0..storage.num_allocated() {
        let Ok(coords) = storage.block_coords(pool) else {
            continue;
        };
        let voxels = storage.voxels(pool).expect("an active block");
        for (local, voxel) in voxels.iter().enumerate() {
            positions.extend(geometry.block_local_to_world(coords, local));
            expected.push(*voxel);
        }
    }
    let voxels = positions.len() / 3;
    let fixture = Fixture::builder(
        CoreKernel::MapperLidarIntegrate,
        CoreShape::mapper(voxels, voxels, width, height, 0, 0, 0),
    )
    .read("voxel", positions)
    .read("range", ranges.clone())
    .read("pose", pose.to_vec())
    .read(
        "scalars",
        vec![
            config.truncation_distance,
            valid_range[0],
            valid_range[1],
            elevation[0],
            elevation[1],
            2.0 * config.voxel_size,
            0.5 * config.voxel_size,
            1.0,
        ],
    )
    .write("sdf_weight", voxels)
    .write("weight", voxels)
    .build();
    let outputs = run(&fixture);
    let sdf_weight: Vec<f32> = expected.iter().map(|voxel| voxel[0]).collect();
    let weight: Vec<f32> = expected.iter().map(|voxel| voxel[1]).collect();
    assert_close(
        "lidar sdf_weight",
        &sdf_weight,
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "lidar weight",
        &weight,
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn mapper_conformance_esdf_sites_follow_the_band_rule() {
    let outputs = run(&fixture(CoreKernel::MapperEsdfSiteInit));
    let site = &outputs[0];
    for index in 0..64 {
        let (x, _, _) = (index / 16, (index / 4) % 4, index % 4);
        let seeded = site[index * 4 + 3] > 0.5;
        let expected = x == 1 || x == 2;
        assert_eq!(seeded, expected, "site at voxel {index}");
        if seeded {
            assert_eq!(site[index * 4], x as f32);
        }
    }
}

fn brute_force_sites(shape: [usize; 3], sites: &[[i32; 3]]) -> Vec<Option<[i32; 3]>> {
    let mut out = Vec::new();
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                let mut best: Option<([i32; 3], i32)> = None;
                for site in sites {
                    let dx = x as i32 - site[0];
                    let dy = y as i32 - site[1];
                    let dz = z as i32 - site[2];
                    let distance = dx * dx + dy * dy + dz * dz;
                    if best.is_none_or(|(_, current)| distance < current) {
                        best = Some((*site, distance));
                    }
                }
                out.push(best.map(|(site, _)| site));
            }
        }
    }
    out
}

#[test]
fn mapper_conformance_esdf_jfa_reaches_the_nearest_site() {
    let shape = [4usize, 4, 4];
    let seeds = [[0, 0, 0], [3, 3, 3]];
    let expected = brute_force_sites(shape, &seeds);
    let mut fixture = fixture(CoreKernel::MapperEsdfJfaPass);
    for step in jfa_steps([4, 4, 4]) {
        let outputs = run(&fixture);
        fixture = Fixture::builder(CoreKernel::MapperEsdfJfaPass, fixture.shape())
            .read("site", outputs[0].clone())
            .read("scalars", vec![step as f32])
            .write("site", 64 * 4)
            .build();
    }
    let outputs = run(&fixture);
    let site = &outputs[0];
    for (index, want) in expected.iter().enumerate() {
        let Some(want) = want else {
            assert!(site[index * 4 + 3] <= 0.5, "voxel {index} has no site");
            continue;
        };
        assert!(site[index * 4 + 3] > 0.5, "voxel {index} kept no site");
        assert_eq!(
            (
                site[index * 4] as i32,
                site[index * 4 + 1] as i32,
                site[index * 4 + 2] as i32
            ),
            (want[0], want[1], want[2]),
            "nearest site at voxel {index}"
        );
    }
}

#[test]
fn mapper_conformance_esdf_resolve_sets_distance_and_sign() {
    let mut jfa = fixture(CoreKernel::MapperEsdfJfaPass);
    for step in jfa_steps([4, 4, 4]) {
        let propagated = run(&jfa);
        jfa = Fixture::builder(CoreKernel::MapperEsdfJfaPass, jfa.shape())
            .read("site", propagated[0].clone())
            .read("scalars", vec![step as f32])
            .write("site", 64 * 4)
            .build();
    }
    let site = run(&jfa).remove(0);
    let sdf = curobo_kernels::mapper::plane_field(4, 4, 4);
    let resolve = Fixture::builder(CoreKernel::MapperEsdfResolve, jfa.shape())
        .read("site", site)
        .read("sdf", sdf)
        .read("scalars", vec![0.05, 1.0e9, 1.0e4])
        .write("distance", 64)
        .build();
    let distance = run(&resolve).remove(0);
    for x in 0..4usize {
        for y in 0..4usize {
            for z in 0..4usize {
                let index = (x * 4 + y) * 4 + z;
                let near_first = (x * x + y * y + z * z) as i32;
                let last = [3i32, 3, 3];
                let dx = x as i32 - last[0];
                let dy = y as i32 - last[1];
                let dz = z as i32 - last[2];
                let near_last = dx * dx + dy * dy + dz * dz;
                let nearest = near_first.min(near_last);
                let magnitude = (nearest as f32).sqrt() * 0.05;
                let sdf = x as f32 - 1.5;
                let expected = if sdf < 0.0 { -magnitude } else { magnitude };
                assert!(
                    (distance[index] - expected).abs() <= 1.0e-5,
                    "esdf voxel ({x},{y},{z}): expected {expected}, got {}",
                    distance[index]
                );
            }
        }
    }
    assert!(ESDF_UNOBSERVED_DISTANCE > distance.iter().cloned().fold(0.0, f32::max));
}
#[test]
fn mapper_conformance_esdf_smooth_matches_the_crate() {
    let base = fixture(CoreKernel::MapperEsdfSmoothAxis);
    let field = base.input(1).expect("field binding").to_vec();
    let weight = base.input(2).expect("weight binding").to_vec();
    let mut expected = field.clone();
    let mut scratch = vec![0.0f32; 64];
    smooth_esdf(&mut expected, &mut scratch, &weight, [4, 4, 4], 0.1, 2).expect("a smooth field");

    let mut actual = field;
    for (axis, masked) in [2.0f32, 1.0, 0.0, 2.0, 1.0, 0.0]
        .into_iter()
        .map(|axis| (axis, f32::from(u8::from(axis == 0.0))))
    {
        let pass = Fixture::builder(CoreKernel::MapperEsdfSmoothAxis, base.shape())
            .read("field", actual.clone())
            .read("weight", weight.clone())
            .read("scalars", vec![axis, 0.1, masked, 1.0e9])
            .write("out", 64)
            .build();
        actual = run(&pass).remove(0);
    }
    assert_close(
        "esdf smoothing",
        &expected,
        &actual,
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn mapper_conformance_extract_compact_preserves_order() {
    let outputs = run(&fixture(CoreKernel::MapperExtractCompact));
    let expected: Vec<f32> = vec![0.0, 2.0, 3.0, 6.0, 8.0, 9.0, 10.0, 13.0, 15.0];
    assert_close(
        "compacted indices",
        &expected,
        &outputs[0][..expected.len()],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "compaction total",
        &[expected.len() as f32],
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
    assert!(
        outputs[0][expected.len()..]
            .iter()
            .all(|&value| value == 0.0),
        "the tail of the compacted list stays zero"
    );
}

#[test]
fn mapper_conformance_marching_cubes_matches_the_block_extractor() {
    let mut storage = storage();
    let config = *storage.config();
    let pool = storage.allocate_block([0, 0, 0]).expect("a block");
    let block_voxels = config.block_voxels();
    for local in 0..block_voxels {
        let lx = local % 4;
        let sdf = 0.1 * lx as f32 - 0.15;
        let voxel = storage.voxels_mut(pool).expect("an active block");
        voxel[local] = [sdf, 1.0];
    }
    let mut workspace = MeshExtractionWorkspace::new();
    let view = extract_mesh_block(&storage, pool, &MeshExtractionConfig::new(), &mut workspace)
        .expect("the block extracts");
    assert!(!view.is_empty(), "the synthetic field has a surface");
    assert_eq!(view.colors()[0], UNCOLORED_VERTEX);

    let geometry = VoxelGeometry::from_config(&config);
    let offsets = geometry.block_offset();
    let base = [(offsets[0]) * 4, (offsets[1]) * 4, (offsets[2]) * 4];
    let mut positions = Vec::new();
    let mut sdf = Vec::new();
    let mut observed = Vec::new();
    for x in 0..5i32 {
        for y in 0..5i32 {
            for z in 0..5i32 {
                positions.extend(geometry.voxel_center([base[0] + x, base[1] + y, base[2] + z]));
                if x < 4 && y < 4 && z < 4 {
                    sdf.push(0.1 * x as f32 - 0.15);
                    observed.push(1.0f32);
                } else {
                    sdf.push(0.0);
                    observed.push(0.0);
                }
            }
        }
    }
    let cubes = 64;
    let fixture = Fixture::builder(
        CoreKernel::MapperMarchingCubes,
        CoreShape::mapper(cubes, cubes, 5, 5, 5, 0, 0),
    )
    .read("corner_pos", positions)
    .read("corner_sdf", sdf)
    .read("corner_observed", observed)
    .read("tables", curobo_kernels::mapper::marching_cubes_table())
    .read("scalars", vec![0.0, 1.0e-6])
    .scratch("edges", cubes * 12 * 3)
    .write("tri_count", cubes)
    .write("triangles", cubes * 5 * 3 * 3)
    .build();
    let outputs = run(&fixture);
    let counts = &outputs[0];
    let triangles = &outputs[1];
    let total: f32 = counts.iter().sum();
    assert_eq!(
        total as usize,
        view.triangles().len(),
        "the two extractors emit the same triangle count"
    );
    let mut emitted = 0usize;
    for (cube, &count) in counts.iter().enumerate() {
        for triangle in 0..count as usize {
            for vertex in 0..3 {
                let target = ((cube * 5 + triangle) * 3 + vertex) * 3;
                let expected = view.vertices()[emitted];
                emitted += 1;
                assert_close(
                    &format!("marching cube {cube} triangle {triangle} vertex {vertex}"),
                    &expected,
                    &triangles[target..target + 3],
                    tolerance(ParityBackend::Cpu),
                );
            }
        }
    }
}

#[test]
fn mapper_conformance_raycast_hits_the_analytic_plane() {
    let outputs = run(&fixture(CoreKernel::MapperRaycast));
    let hit_t = &outputs[0];
    let hit = &outputs[1];
    assert_eq!(hit, &[1.0, 1.0, 0.0, 0.0]);
    assert!(
        (hit_t[0] - 1.5).abs() <= 1.0e-5,
        "plane crossing {}",
        hit_t[0]
    );
    assert!(
        (hit_t[1] - 1.5).abs() <= 1.0e-5,
        "plane crossing {}",
        hit_t[1]
    );
    assert_eq!(hit_t[2], -1.0);
    assert_eq!(hit_t[3], -1.0);
}

#[test]
fn mapper_conformance_capability_matrix_covers_every_backend() {
    let fixtures = mapper_fixtures();
    let matrix = capability_matrix(&fixtures);
    assert_eq!(matrix.rows().len(), CoreKernel::MAPPER.len() * 5);
    for row in matrix.rows() {
        println!(
            "[matrix] {} {} {:?} bindings={} shared={}",
            row.kernel.key(),
            row.backend.name(),
            row.support,
            row.bindings,
            row.shared_bytes,
        );
        assert!(
            row.bindings <= 28,
            "{} declares {} bindings, over the wgpu limit",
            row.kernel.key(),
            row.bindings
        );
        assert!(
            row.shared_bytes <= 32_768,
            "{} requests {} shared bytes",
            row.kernel.key(),
            row.shared_bytes
        );
    }
    for kernel in CoreKernel::MAPPER {
        for backend in [
            BackendKind::NativeCpu,
            BackendKind::CubeClWgpu,
            BackendKind::CubeClMetal,
        ] {
            assert_eq!(
                matrix.support(kernel, backend),
                Some(&Support::Supported),
                "{} on {backend}",
                kernel.key()
            );
        }
        assert_eq!(
            matrix.support(kernel, BackendKind::CubeClCuda),
            Some(&Support::Unmeasured),
            "{} on cuda is G3-blocked",
            kernel.key()
        );
    }
    assert_eq!(
        matrix.support(CoreKernel::MapperExtractCompact, BackendKind::CubeClCpu),
        Some(&Support::Refused(CapabilityError::WorkgroupLimit {
            backend: BackendKind::CubeClCpu,
            requested: [COMPACT_CAPACITY as u32, 1, 1],
            limit: [10, 10, 10],
        })),
        "the cubecl-cpu adapter caps a workgroup at ten units, so the scan is refused"
    );
    for kernel in CoreKernel::MAPPER {
        if kernel != CoreKernel::MapperExtractCompact {
            assert_eq!(
                matrix.support(kernel, BackendKind::CubeClCpu),
                Some(&Support::Supported),
                "{} on cubecl-cpu",
                kernel.key()
            );
        }
    }
    let refused = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, Support::Refused(_)))
        .count();
    assert_eq!(
        refused, 1,
        "only the compaction scan is refused, and only by the cubecl-cpu adapter"
    );
    assert_eq!(
        fixture(CoreKernel::MapperExtractCompact).check_capabilities(BackendKind::CubeClCpu),
        Err(GpuError::Capability(CapabilityError::WorkgroupLimit {
            backend: BackendKind::CubeClCpu,
            requested: [COMPACT_CAPACITY as u32, 1, 1],
            limit: [10, 10, 10],
        })),
        "a caller that checks first gets the typed refusal instead of a failed launch"
    );
}

#[test]
fn mapper_conformance_compaction_refuses_a_backend_without_shared_memory() {
    let compact = fixture(CoreKernel::MapperExtractCompact);
    let narrowed = CapabilitySet::of(&[Capability::KernelLaunch, Capability::HostTransfer]);
    let mut backend = CpuBackend::with_capabilities(narrowed);
    let error = backend
        .register_kernel(compact.spec())
        .expect_err("the compaction scan needs workgroup shared memory");
    assert_eq!(
        error,
        GpuError::Capability(CapabilityError::Missing {
            backend: BackendKind::NativeCpu,
            capability: Capability::SharedMemory,
        })
    );
    assert_eq!(
        compact.check_capabilities(BackendKind::CubeClCuda),
        Err(GpuError::BackendUnavailable {
            kind: BackendKind::CubeClCuda,
        }),
        "no CUDA device declares properties on this host"
    );
}

#[test]
#[cfg(feature = "wgpu")]
fn mapper_conformance_wgpu_matches_the_reference_at_2x() {
    let client = client_for(BackendKind::CubeClWgpu)
        .expect("the portable route is required when the wgpu feature is compiled");
    let portable = tolerance(ParityBackend::Portable);
    let mut passed = 0usize;
    for fixture in mapper_fixtures() {
        fixture
            .check_capabilities(BackendKind::CubeClWgpu)
            .expect("the portable backend supports every mapper kernel");
        let expected = run_reference(&fixture).expect("the native reference runs");
        let actual = client.run(&fixture).expect("the portable kernel runs");
        assert!(!expected.all().is_empty());
        assert_eq!(expected.all().len(), actual.all().len());
        for (position, slot) in fixture.output_slots().enumerate() {
            assert_close(
                &format!(
                    "{}::{}",
                    fixture.kernel().key(),
                    fixture.buffers()[slot].name()
                ),
                &expected.all()[position],
                actual.get(position).expect("an output"),
                portable,
            );
        }
        passed += 1;
        println!(
            "PASS {} ({:?}) portable tolerance atol={} rtol={}",
            fixture.kernel().key(),
            fixture.kernel().subsystem(),
            portable.atol * portable.multiplier,
            portable.rtol * portable.multiplier,
        );
    }
    assert_eq!(
        passed,
        CoreKernel::MAPPER.len(),
        "every mapper kernel ran on wgpu"
    );
}

#[test]
#[cfg(feature = "wgpu")]
fn mapper_conformance_wgpu_hash_exhaustion_is_a_typed_error() {
    let client = client_for(BackendKind::CubeClWgpu).expect("the portable route");
    let exhausted = curobo_kernels::mapper::hash_exhaustion_fixture(2);
    let outputs = client.run(&exhausted).expect("the portable kernel runs");
    assert!(matches!(
        hash_allocation(&outputs),
        Err(KernelError::HashCapacity { .. })
    ));
}

#[test]
#[cfg(not(feature = "wgpu"))]
fn mapper_conformance_missing_runtime_is_a_typed_error() {
    assert!(matches!(
        client_for(BackendKind::CubeClWgpu),
        Err(GpuError::BackendUnavailable {
            kind: BackendKind::CubeClWgpu,
        })
    ));
}

#[test]
fn mapper_conformance_timings_are_recorded() {
    for fixture in mapper_fixtures() {
        let timing = time_reference(&fixture, 10).expect("the reference run is timed");
        assert!(timing.micros.is_finite() && timing.micros > 0.0);
        println!(
            "[timings] {} {} us ({} reps)",
            timing.backend, timing.micros, timing.reps
        );
    }

    #[cfg(feature = "wgpu")]
    {
        let client = client_for(BackendKind::CubeClWgpu).expect("the timing table needs wgpu");
        for fixture in mapper_fixtures() {
            client.run(&fixture).expect("a warmup launch");
            let reps = 10usize;
            let start = Instant::now();
            for _ in 0..reps {
                client.run(&fixture).expect("a timed launch");
            }
            assert!(start.elapsed().as_secs_f32() > 0.0);
            println!(
                "[timings] cubecl-wgpu {} {} us ({reps} reps)",
                fixture.kernel().key(),
                start.elapsed().as_secs_f32() * 1.0e6 / reps as f32,
            );
        }
    }
}
