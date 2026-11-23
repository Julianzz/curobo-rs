// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conformance of the core kernels.
//!
//! The native CPU reference is the oracle: every test here either anchors that
//! reference against an independent closed form or another `curobo-*` crate, or
//! compares the `cubecl-wgpu` result against it. The CPU and CUDA routes use the
//! fixture tolerance unchanged and the portable routes get 2x, the multiplier
//! policy of the parity harness.

use std::time::Instant;

use curobo_core::{Quat, Se3, Vec3};
use curobo_gpu::{
    Backend, BackendKind, BufferLayout, Capability, CapabilityError, CapabilitySet, CpuBackend,
    GpuError,
};
use curobo_kernels::{
    CoreKernel, CoreShape, Fixture, KernelTiming, Support, capability_matrix, client_for, fixtures,
    run_reference, time_reference, uncovered_kernels,
};
use curobo_kinematics::{
    SpatialForce, SpatialMotion, accumulate_transformed_inertia, transform_force, transform_motion,
};
use curobo_optim::LbfgsHistory;
use curobo_parity::{Backend as ParityBackend, EffectiveTolerance, Tolerance};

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
    fixtures()
        .into_iter()
        .find(|fixture| fixture.kernel() == kernel)
        .unwrap_or_else(|| panic!("no fixture for {}", kernel.key()))
}

fn run(fixture: &Fixture) -> Vec<Vec<f32>> {
    run_reference(fixture)
        .expect("the native CPU reference runs")
        .all()
        .to_vec()
}

fn pose(values: &[f32], offset: usize) -> Se3 {
    Se3::from_position_quaternion(
        Vec3::new(values[offset + 4], values[offset + 5], values[offset + 6]).expect("a vector"),
        Quat::new(
            values[offset],
            values[offset + 1],
            values[offset + 2],
            values[offset + 3],
        )
        .expect("a unit quaternion"),
    )
    .expect("a transform")
}

fn vector(values: &[f32], offset: usize) -> Vec3 {
    Vec3::new(values[offset], values[offset + 1], values[offset + 2]).expect("a vector")
}

#[test]
fn fk_chain_matches_composed_se3_oracles() {
    let kernel = fixture(CoreKernel::FkChain);
    let shape = kernel.shape();
    let poses = run(&kernel).remove(0);
    let q = kernel.input(1).expect("q binding");
    let fixed = kernel.input(2).expect("fixed_pose binding");
    let parent = kernel.input(3).expect("parent binding");
    let joint_of_link = kernel.input(4).expect("joint_of_link binding");
    let axis = kernel.input(5).expect("axis binding");

    for row in 0..shape.batch {
        let mut world: Vec<Se3> = Vec::with_capacity(shape.links);
        for link in 0..shape.links {
            let joint = joint_of_link[link] as i32;
            let rotation = if joint < 0 {
                Quat::new(1.0, 0.0, 0.0, 0.0).expect("identity")
            } else {
                let angle = q[row * shape.dof + joint as usize];
                let half = 0.5 * angle;
                let scale = half.sin();
                Quat::new(
                    half.cos(),
                    scale * axis[link * 3],
                    scale * axis[link * 3 + 1],
                    scale * axis[link * 3 + 2],
                )
                .expect("a unit quaternion")
            };
            let local = pose(fixed, link * 7).compose(
                Se3::from_position_quaternion(
                    Vec3::new(0.0, 0.0, 0.0).expect("a vector"),
                    rotation,
                )
                .expect("a transform"),
            );
            let world_pose = {
                let base = parent[link] as i32;
                if base < 0 {
                    local
                } else {
                    world[base as usize].compose(local)
                }
            };
            world.push(world_pose);

            let offset = row * shape.links * 7 + link * 7;
            assert_close(
                &format!("fk row {row} link {link} translation"),
                &world_pose.translation().to_array(),
                &poses[offset + 4..offset + 7],
                tolerance(ParityBackend::Cpu),
            );
            let expected = world_pose.quaternion().expect("a quaternion").to_array();
            let actual = [
                poses[offset],
                poses[offset + 1],
                poses[offset + 2],
                poses[offset + 3],
            ];
            let dot: f32 = expected.iter().zip(actual).map(|(a, b)| a * b).sum();
            assert!(
                (dot.abs() - 1.0).abs() <= 1.0e-5,
                "fk row {row} link {link} quaternion dot {dot}"
            );
        }
    }
}

fn fk_with_q(q: &[f32], shape: CoreShape) -> Vec<f32> {
    let kernel = fixture(CoreKernel::FkChain);
    let controlled = Fixture::builder(CoreKernel::FkChain, shape)
        .read("q", q.to_vec())
        .read("fixed_pose", kernel.input(2).expect("fixed_pose").to_vec())
        .read("parent", kernel.input(3).expect("parent").to_vec())
        .read(
            "joint_of_link",
            kernel.input(4).expect("joint_of_link").to_vec(),
        )
        .read("axis", kernel.input(5).expect("axis").to_vec())
        .write("link_pose", shape.batch * shape.links * 7)
        .build();
    run(&controlled).remove(0)
}

#[test]
fn jacobian_matches_finite_differences_of_fk() {
    let kernel = fixture(CoreKernel::FkChain);
    let shape = kernel.shape();
    let q = kernel.input(1).expect("q binding").to_vec();
    let poses = fk_with_q(&q, shape);
    let jacobian_fixture = Fixture::builder(CoreKernel::JointJacobian, shape)
        .read("link_pose", poses)
        .read("parent", kernel.input(3).expect("parent").to_vec())
        .read(
            "joint_of_link",
            kernel.input(4).expect("joint_of_link").to_vec(),
        )
        .read("axis", kernel.input(5).expect("axis").to_vec())
        .read("tool_link", vec![3.0])
        .write("jacobian", shape.batch * 6 * shape.dof)
        .build();
    let jacobian = run(&jacobian_fixture).remove(0);

    let epsilon = 0.01f32;
    let tolerance = 20.0 * epsilon * epsilon;
    for joint in 0..shape.dof {
        for row in 0..shape.batch {
            let state = row * shape.dof + joint;
            let mut plus = q.clone();
            plus[state] += epsilon;
            let mut minus = q.clone();
            minus[state] -= epsilon;
            let forward = fk_with_q(&plus, shape);
            let backward = fk_with_q(&minus, shape);
            let tool = row * shape.links + 3;
            for axis in 0..3 {
                let numeric = (forward[tool * 7 + 4 + axis] - backward[tool * 7 + 4 + axis])
                    / (2.0 * epsilon);
                let analytic = jacobian[(row * 6 + axis) * shape.dof + joint];
                assert!(
                    (numeric - analytic).abs() <= tolerance,
                    "jacobian row {row} axis {axis} joint {joint}: numeric {numeric}, analytic {analytic}"
                );
            }
        }
    }
}

#[test]
fn sphere_positions_place_offsets_in_the_link_frame() {
    let fk = fixture(CoreKernel::FkChain);
    let shape = fk.shape();
    let poses = run(&fk).remove(0);
    let base = fixture(CoreKernel::SpherePositions);
    let spheres_fixture = Fixture::builder(CoreKernel::SpherePositions, shape)
        .read("link_pose", poses.clone())
        .read("sphere_link", base.input(2).expect("sphere_link").to_vec())
        .read(
            "sphere_offset",
            base.input(3).expect("sphere_offset").to_vec(),
        )
        .read(
            "sphere_radius",
            base.input(4).expect("sphere_radius").to_vec(),
        )
        .write("spheres", shape.batch * shape.spheres * 4)
        .build();
    let spheres = run(&spheres_fixture).remove(0);
    let links = base.input(2).expect("sphere_link");
    let offsets = base.input(3).expect("sphere_offset");
    let radii = base.input(4).expect("sphere_radius");

    for row in 0..shape.batch {
        for sphere in 0..shape.spheres {
            let link = links[sphere] as usize;
            let link_pose = pose(&poses, row * shape.links * 7 + link * 7);
            let expected = link_pose.transform_point(vector(offsets, sphere * 3));
            let offset = (row * shape.spheres + sphere) * 4;
            assert_close(
                &format!("sphere row {row} sphere {sphere}"),
                &expected.to_array(),
                &spheres[offset..offset + 3],
                tolerance(ParityBackend::Cpu),
            );
            assert_eq!(spheres[offset + 3], radii[sphere]);
        }
    }
}

#[test]
fn spatial_transforms_match_the_kinematics_crate() {
    for kernel in [
        CoreKernel::SpatialMotionTransform,
        CoreKernel::SpatialForceTransform,
    ] {
        let fixture = fixture(kernel);
        let out = run(&fixture).remove(0);
        let transforms = fixture.input(1).expect("transform binding");
        let values = fixture.input(2).expect("motion or force binding");
        for row in 0..fixture.shape().batch {
            let source: [f32; 6] = values[row * 6..row * 6 + 6].try_into().expect("six values");
            let expected = if kernel == CoreKernel::SpatialMotionTransform {
                transform_motion(pose(transforms, row * 7), SpatialMotion::from_array(source))
                    .to_array()
            } else {
                transform_force(pose(transforms, row * 7), SpatialForce::from_array(source))
                    .to_array()
            };
            assert_close(
                &format!("{kernel:?} row {row}"),
                &expected,
                &out[row * 6..row * 6 + 6],
                tolerance(ParityBackend::Cpu),
            );
        }
    }
}

#[test]
fn inertia_accumulation_matches_the_kinematics_crate() {
    let fixture = fixture(CoreKernel::SpatialInertiaAccumulate);
    let out = run(&fixture).remove(0);
    let transforms = fixture.input(1).expect("transform binding");
    let child = fixture.input(2).expect("child binding");
    for row in 0..fixture.shape().batch {
        let mut matrix = [[0.0f32; 6]; 6];
        for row_index in 0..6 {
            matrix[row_index]
                .copy_from_slice(&child[row * 36 + row_index * 6..row * 36 + row_index * 6 + 6]);
        }
        let mut parent = [[0.0f32; 6]; 6];
        accumulate_transformed_inertia(pose(transforms, row * 7), &matrix, &mut parent);
        let mut expected = Vec::with_capacity(36);
        for rows in parent.iter() {
            expected.extend_from_slice(rows);
        }
        assert_close(
            &format!("inertia row {row}"),
            &expected,
            &out[row * 36..row * 36 + 36],
            tolerance(ParityBackend::Cpu),
        );
    }
}

#[test]
fn self_collision_metric_reduces_the_analytic_pair_values() {
    let max = run(&fixture(CoreKernel::SelfCollisionMetric)).remove(0);
    assert_close(
        "self collision max",
        &[0.000_8, 0.000_8],
        &max,
        tolerance(ParityBackend::Cpu),
    );

    let base = fixture(CoreKernel::SelfCollisionMetric);
    let sum_fixture = Fixture::builder(CoreKernel::SelfCollisionMetric, base.shape())
        .read("scalars", vec![1.0, 1.0])
        .read("spheres", base.input(2).expect("spheres").to_vec())
        .read("pairs", base.input(3).expect("pairs").to_vec())
        .write("distance", base.shape().batch)
        .build();
    let sum = run(&sum_fixture).remove(0);
    assert_close(
        "self collision sum",
        &[0.003_2, 0.003_2],
        &sum,
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn tool_pose_cost_matches_the_closed_form_metrics() {
    let half = 0.1f32;
    let shape = CoreShape::new(2, 0, 0, 0, 0, 0);
    let fixture = Fixture::builder(CoreKernel::ToolPoseCost, shape)
        .read("position", vec![0.5, 0.1, 0.4, 0.6, 0.1, 0.4])
        .read(
            "quaternion",
            vec![1.0, 0.0, 0.0, 0.0, half.cos(), 0.0, 0.0, half.sin()],
        )
        .read("goal_position", vec![0.5, 0.1, 0.4])
        .read("goal_quaternion", vec![1.0, 0.0, 0.0, 0.0])
        .read("metric", vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        .read("scalars", vec![1.0, 0.5, 0.0, 0.0])
        .write("value", 2)
        .write("position_distance", 2)
        .write("rotation_distance", 2)
        .build();
    let outputs = run(&fixture);
    let residual = 2.0 * half.sin();
    assert_close(
        "tool pose value",
        &[0.0, 0.5 * 0.01 + 0.5 * residual * residual],
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "tool pose position distance",
        &[0.0, 0.1],
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "tool pose rotation distance",
        &[0.0, residual],
        &outputs[2],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn cspace_bound_cost_matches_the_hinge_formula() {
    let outputs = run(&fixture(CoreKernel::CspaceBoundCost));
    assert_close(
        "cspace value",
        &[0.46, 0.65],
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "cspace gradient",
        &[1.0, -0.5, 0.3, -0.7, 0.9, 0.0],
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn dot_reduce_matches_the_host_sums() {
    let outputs = run(&fixture(CoreKernel::DotReduce));
    assert_close(
        "dot",
        &[-0.33, -0.8],
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn lbfgs_two_loop_matches_the_optimizer_history() {
    let fixture = fixture(CoreKernel::LbfgsTwoLoop);
    let outputs = run(&fixture);
    let shape = fixture.shape();
    let dof = shape.dof;
    let mut history =
        LbfgsHistory::with_scaling(dof, shape.history, false, 1.0e-8).expect("an L-BFGS history");
    let s = fixture.input(2).expect("s binding");
    let y = fixture.input(3).expect("y binding");
    for pair in 0..shape.history {
        assert!(
            history
                .push_pair(
                    &s[pair * dof..(pair + 1) * dof],
                    &y[pair * dof..(pair + 1) * dof],
                )
                .expect("a valid curvature pair")
        );
    }
    let expected = history
        .direction(fixture.input(1).expect("gradient binding"))
        .expect("a direction");
    assert_close(
        "lbfgs direction",
        &expected,
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
}

#[test]
fn ik_result_errors_match_the_solver_comparison() {
    let outputs = run(&fixture(CoreKernel::IkResultErrors));
    assert_close(
        "ik position error",
        &[0.0, 0.05, 0.1],
        &outputs[0],
        tolerance(ParityBackend::Cpu),
    );
    let second = 2.0 * 0.05 / (0.99f32 * 0.99 + 0.05 * 0.05).sqrt();
    assert_close(
        "ik rotation error",
        &[0.0, second, 1.6],
        &outputs[1],
        tolerance(ParityBackend::Cpu),
    );
    assert_close(
        "ik success",
        &[1.0, 0.0, 0.0],
        &outputs[2],
        tolerance(ParityBackend::Cpu),
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn core_conformance_wgpu_matches_the_reference_at_2x() {
    let client = client_for(BackendKind::CubeClWgpu)
        .expect("the portable route is required when the wgpu feature is compiled");
    let portable = tolerance(ParityBackend::Portable);
    let mut passed = 0usize;
    for fixture in fixtures() {
        let expected = run_reference(&fixture).expect("the native reference runs");
        let actual = client.run(&fixture).expect("the portable kernel runs");
        assert!(
            !expected.all().is_empty(),
            "{} produced no reference output",
            fixture.kernel().key()
        );
        assert_eq!(
            expected.all().len(),
            actual.all().len(),
            "{} output count",
            fixture.kernel().key()
        );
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
    assert_eq!(passed, CoreKernel::ALL.len(), "every kernel ran on wgpu");
    assert_eq!(passed, 12, "the catalogue is twelve kernels");
}

#[test]
fn core_conformance_capability_matrix_covers_every_backend() {
    let known = fixtures();
    let matrix = capability_matrix(&known);
    assert_eq!(
        matrix.rows().len(),
        CoreKernel::ALL.len() * 5,
        "every kernel has a row per backend kind"
    );
    for row in matrix.rows() {
        println!(
            "[matrix] {} {} {:?} bindings={} shared={}",
            row.kernel.key(),
            row.backend.name(),
            row.support,
            row.bindings,
            row.shared_bytes,
        );
    }
    for kernel in uncovered_kernels() {
        println!(
            "[matrix] uncovered {} ({:?}) owner={}",
            kernel.name, kernel.subsystem, kernel.owner,
        );
    }
    for kernel in CoreKernel::ALL {
        for backend in [BackendKind::NativeCpu, BackendKind::CubeClWgpu] {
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
    for row in matrix.rows() {
        assert!(
            row.bindings <= 28,
            "{} declares {} bindings, over the wgpu limit",
            row.kernel.key(),
            row.bindings
        );
        assert!(
            row.shared_bytes <= 32_768,
            "{} requests {} shared bytes, over the portable limit",
            row.kernel.key(),
            row.shared_bytes
        );
    }
    assert!(
        !curobo_kernels::catalog::backend_capabilities(BackendKind::CubeClWgpu)
            .contains(Capability::F32AtomicMinMax)
    );
    let supported = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, Support::Supported))
        .count();
    let unmeasured = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, Support::Unmeasured))
        .count();
    let refused = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, Support::Refused(_)))
        .count();
    assert_eq!(supported, 48, "twelve kernels on four runnable backends");
    assert_eq!(unmeasured, 12, "twelve kernels on the blocked CUDA host");
    assert_eq!(refused, 0, "no covered kernel is refused");
    for backend in [
        BackendKind::NativeCpu,
        BackendKind::CubeClWgpu,
        BackendKind::CubeClMetal,
        BackendKind::CubeClCpu,
    ] {
        let rows = matrix
            .rows()
            .iter()
            .filter(|row| row.backend == backend && matches!(row.support, Support::Supported))
            .count();
        assert_eq!(rows, CoreKernel::ALL.len(), "{backend} runs every kernel");
    }

    let owners: Vec<(&str, &str)> = uncovered_kernels()
        .iter()
        .map(|kernel| (kernel.name, kernel.owner))
        .collect();
    assert_eq!(
        owners,
        vec![
            ("bspline_eval", "T44"),
            ("seed_fitter", "T44"),
            ("timeopt_reduce", "T44"),
            ("tsdf_integrate", "T45"),
            ("esdf_jfa", "T45"),
            ("marching_cubes", "T45"),
            ("dispatch_graph", "T46"),
        ],
        "the uncovered families keep their plan owners"
    );
}

#[test]
fn core_conformance_disabled_capability_is_a_typed_error() {
    let narrowed = CapabilitySet::of(&[
        Capability::KernelLaunch,
        Capability::HostTransfer,
        Capability::DispatchGraph,
    ]);
    let mut backend = CpuBackend::with_capabilities(narrowed);
    let error = backend
        .register_kernel(fixture(CoreKernel::DotReduce).spec())
        .expect_err("shared memory is missing");
    assert_eq!(
        error,
        GpuError::Capability(CapabilityError::Missing {
            backend: BackendKind::NativeCpu,
            capability: Capability::SharedMemory,
        })
    );
}

#[test]
fn core_conformance_buffer_size_mismatch_is_a_typed_error() {
    let declared = fixture(CoreKernel::FkChain);
    let mut backend = CpuBackend::new();
    let stream = backend.create_stream().expect("a stream");
    let kernel = backend.register_kernel(declared.spec()).expect("a kernel");
    let mut buffers = Vec::new();
    for (position, binding) in declared.buffers().iter().enumerate() {
        let count = if position == 1 {
            binding.count() - 1
        } else {
            binding.count()
        };
        let id = backend
            .allocate(BufferLayout::flat_f32(count).expect("a layout"))
            .expect("a buffer");
        if let Some(values) = binding.data() {
            backend
                .upload(stream, id, &values[..values.len().min(count)])
                .expect("an upload inside the buffer");
        }
        buffers.push(id);
    }
    let error = backend
        .launch(stream, kernel, &buffers)
        .expect_err("a short binding is rejected");
    match error {
        GpuError::ShapeMismatch {
            key,
            binding,
            expected,
            found,
            ..
        } => {
            assert_eq!(key, CoreKernel::FkChain.key());
            assert_eq!(binding, 1);
            assert_eq!(found, expected - 1);
        }
        other => panic!("expected a shape mismatch, got {other:?}"),
    }
}

#[cfg(not(feature = "wgpu"))]
#[test]
fn core_conformance_missing_runtime_is_a_typed_error() {
    assert!(matches!(
        client_for(BackendKind::CubeClWgpu),
        Err(GpuError::BackendUnavailable {
            kind: BackendKind::CubeClWgpu,
        })
    ));
}

#[test]
fn per_kernel_timings_are_recorded() {
    for fixture in fixtures() {
        let timing = time_reference(&fixture, 20).expect("the reference run is timed");
        assert!(timing.micros.is_finite() && timing.micros > 0.0);
        println!(
            "[timings] {} {} us ({} reps)",
            timing.backend, timing.micros, timing.reps,
        );
    }

    #[cfg(feature = "wgpu")]
    {
        let client = client_for(BackendKind::CubeClWgpu)
            .expect("the timing table needs the portable route it records");
        for fixture in fixtures() {
            client.run(&fixture).expect("a warmup launch");
            let reps = 10usize;
            let start = Instant::now();
            for _ in 0..reps {
                client.run(&fixture).expect("a timed launch");
            }
            #[allow(clippy::cast_precision_loss)]
            let micros = start.elapsed().as_secs_f32() * 1.0e6 / reps as f32;
            let timing = KernelTiming {
                kernel: fixture.kernel(),
                backend: "cubecl-wgpu",
                micros,
                reps,
            };
            assert!(timing.micros.is_finite() && timing.micros > 0.0);
            println!(
                "[timings] {} {} us ({} reps)",
                timing.backend, timing.micros, timing.reps,
            );
        }
    }
}
