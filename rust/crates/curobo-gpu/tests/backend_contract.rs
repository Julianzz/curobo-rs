// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// allow: SIZE_OK - one contract suite for one seam; splitting it would duplicate the
// reference kernels, buffer fixtures, and pipeline the cases share.

use curobo_gpu::{
    Backend, BackendAvailability, BackendKind, BackendPolicy, BackendRequest, BackendRole,
    BindingSpec, BufferId, BufferLayout, Capability, CapabilityError, CapabilitySet, CpuBackend,
    DeviceProperties, DispatchGraph, DispatchOp, GpuError, KernelContext, KernelHandle, KernelKey,
    KernelSpec, StreamId, WorkShape, select_backend,
};

mod backend_contract {
    use super::*;

    const COUNT: usize = 8;

    fn kernel_add_one(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
        let input = context.read(0)?.to_vec();
        let output = context.read_mut(1)?;
        for (slot, value) in output.iter_mut().zip(input) {
            *slot = value + 1.0;
        }
        Ok(())
    }

    fn kernel_scale_two(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
        let input = context.read(0)?.to_vec();
        let output = context.read_mut(1)?;
        for (slot, value) in output.iter_mut().zip(input) {
            *slot = value * 2.0;
        }
        Ok(())
    }

    fn kernel_sum(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
        let first = context.read(0)?.to_vec();
        let second = context.read(1)?.to_vec();
        let output = context.read_mut(2)?;
        for (slot, (left, right)) in output.iter_mut().zip(first.iter().zip(second)) {
            *slot = left + right;
        }
        Ok(())
    }

    fn kernel_writes_read_binding(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
        let output = context.read_mut(0)?;
        output[0] = 1.0;
        Ok(())
    }

    fn add_one_spec() -> KernelSpec {
        KernelSpec::new(KernelKey::new("add_one"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read("input", COUNT))
            .bind(BindingSpec::write("output", COUNT))
            .require(Capability::KernelLaunch)
            .reference(kernel_add_one)
    }

    fn scale_two_spec() -> KernelSpec {
        KernelSpec::new(KernelKey::new("scale_two"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read("input", COUNT))
            .bind(BindingSpec::write("output", COUNT))
            .reference(kernel_scale_two)
    }

    fn sum_spec() -> KernelSpec {
        KernelSpec::new(KernelKey::new("sum"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read("first", COUNT))
            .bind(BindingSpec::read("second", COUNT))
            .bind(BindingSpec::write("output", COUNT))
            .reference(kernel_sum)
    }

    struct Pipeline {
        backend: CpuBackend,
        stream: StreamId,
        input: BufferId,
        hidden: BufferId,
        scaled: BufferId,
        output: BufferId,
        add_one: KernelHandle,
        scale_two: KernelHandle,
        sum: KernelHandle,
    }

    fn pipeline() -> Pipeline {
        let mut backend = CpuBackend::new();
        let add_one = backend.register_kernel(add_one_spec()).unwrap();
        let scale_two = backend.register_kernel(scale_two_spec()).unwrap();
        let sum = backend.register_kernel(sum_spec()).unwrap();
        let layout = BufferLayout::flat_f32(COUNT).unwrap();
        let input = backend.allocate(layout.clone()).unwrap();
        let hidden = backend.allocate(layout.clone()).unwrap();
        let scaled = backend.allocate(layout.clone()).unwrap();
        let output = backend.allocate(layout).unwrap();
        let stream = backend.create_stream().unwrap();
        backend
            .upload(stream, input, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
            .unwrap();
        Pipeline {
            backend,
            stream,
            input,
            hidden,
            scaled,
            output,
            add_one,
            scale_two,
            sum,
        }
    }

    fn ops(pipeline: &Pipeline) -> Vec<DispatchOp> {
        vec![
            DispatchOp::new(pipeline.add_one, vec![pipeline.input, pipeline.hidden]),
            DispatchOp::new(pipeline.scale_two, vec![pipeline.hidden, pipeline.scaled]),
            DispatchOp::new(
                pipeline.sum,
                vec![pipeline.hidden, pipeline.scaled, pipeline.output],
            ),
        ]
    }

    impl Pipeline {
        fn capture(&mut self) -> DispatchGraph {
            let ops = ops(self);
            DispatchGraph::capture(&mut self.backend, self.stream, &ops).unwrap()
        }
    }

    fn run_direct(pipeline: &mut Pipeline) {
        for op in ops(pipeline) {
            pipeline
                .backend
                .launch(pipeline.stream, op.kernel(), op.buffers())
                .unwrap();
        }
    }

    fn download(backend: &mut CpuBackend, stream: StreamId, buffer: BufferId) -> Vec<f32> {
        let mut out = vec![0.0f32; COUNT];
        backend.download(stream, buffer, &mut out).unwrap();
        out
    }

    #[test]
    fn buffer_ownership_is_backend_scoped() {
        let mut owner = CpuBackend::new();
        let mut other = CpuBackend::new();
        let owner_stream = owner.create_stream().unwrap();
        let other_stream = other.create_stream().unwrap();
        let buffer = owner
            .allocate(BufferLayout::flat_f32(COUNT).unwrap())
            .unwrap();
        let kernel = owner.register_kernel(add_one_spec()).unwrap();

        let mut out = vec![0.0f32; COUNT];
        assert!(matches!(
            other.upload(other_stream, buffer, &[0.0; COUNT]),
            Err(GpuError::ForeignResource { resource: "buffer" })
        ));
        assert!(matches!(
            other.download(other_stream, buffer, &mut out),
            Err(GpuError::ForeignResource { resource: "buffer" })
        ));
        assert!(matches!(
            other.free(buffer),
            Err(GpuError::ForeignResource { resource: "buffer" })
        ));
        assert!(matches!(
            other.resize(buffer, BufferLayout::flat_f32(4).unwrap()),
            Err(GpuError::ForeignResource { resource: "buffer" })
        ));
        assert!(matches!(
            owner.ensure_stream(other_stream),
            Err(GpuError::ForeignResource { resource: "stream" })
        ));
        assert!(matches!(
            other.launch(other_stream, kernel, &[]),
            Err(GpuError::ForeignResource { resource: "kernel" })
        ));

        owner.free(buffer).unwrap();
        assert!(matches!(
            owner.download(owner_stream, buffer, &mut out),
            Err(GpuError::UnknownBuffer { .. })
        ));
        owner.destroy_stream(owner_stream).unwrap();
        assert!(matches!(
            owner.synchronize(owner_stream),
            Err(GpuError::UnknownStream { .. })
        ));
    }

    #[test]
    fn buffer_capacity_is_fixed_at_allocation() {
        let mut backend = CpuBackend::new();
        let buffer = backend
            .allocate(BufferLayout::flat_f32(COUNT).unwrap())
            .unwrap();
        assert!(matches!(
            backend.resize(buffer, BufferLayout::flat_f32(COUNT * 2).unwrap()),
            Err(GpuError::CapacityExceeded {
                requested: 16,
                capacity: 8
            })
        ));
        backend
            .resize(buffer, BufferLayout::f32(&[4, 2]).unwrap())
            .unwrap();
        assert_eq!(
            backend.buffer_layout(buffer).unwrap().shape(),
            &[4, 2],
            "resize reinterprets the layout inside the reserved capacity"
        );
        let stream = backend.create_stream().unwrap();
        assert!(matches!(
            backend.upload(stream, buffer, &[0.0; 4]),
            Err(GpuError::HostTransferLength {
                operation: "upload",
                expected: 8,
                found: 4
            })
        ));
        assert!(matches!(
            BufferLayout::f32(&[2, 0]),
            Err(GpuError::InvalidLayout { .. })
        ));
    }

    #[test]
    fn missing_capability_is_a_typed_error() {
        let mut backend = CpuBackend::new();
        let spec = KernelSpec::new(KernelKey::new("atomic_minmax"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read_write("accumulator", COUNT))
            .require(Capability::F32AtomicMinMax);
        let error = backend.register_kernel(spec).unwrap_err();
        assert!(matches!(
            error,
            GpuError::Capability(CapabilityError::Missing {
                backend: BackendKind::NativeCpu,
                capability: Capability::F32AtomicMinMax,
            })
        ));

        let mut limited = CpuBackend::with_capabilities(CapabilitySet::EMPTY);
        let stream = limited.create_stream().unwrap();
        let error = DispatchGraph::capture(&mut limited, stream, &[]).unwrap_err();
        assert!(matches!(
            error,
            GpuError::Capability(CapabilityError::Missing {
                capability: Capability::DispatchGraph,
                ..
            })
        ));
    }

    #[test]
    fn graph_replay_matches_direct_dispatch() {
        let mut pipeline = pipeline();
        run_direct(&mut pipeline);
        let direct = download(&mut pipeline.backend, pipeline.stream, pipeline.output);

        let graph = pipeline.capture();
        graph.replay(&mut pipeline.backend).unwrap();
        let replayed = download(&mut pipeline.backend, pipeline.stream, pipeline.output);

        assert_eq!(direct, replayed);
        assert_eq!(
            direct,
            vec![3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0],
            "hidden = i + 1, scaled = 2 * hidden, output = 3 * (i + 1)"
        );
    }

    #[test]
    fn dispatch_order_is_the_capture_order() {
        let mut pipeline = pipeline();
        let expected = vec![
            KernelKey::new("add_one"),
            KernelKey::new("scale_two"),
            KernelKey::new("sum"),
        ];
        let graph = pipeline.capture();
        assert_eq!(graph.len(), 3);
        assert!(!graph.is_empty());
        assert_eq!(graph.kernel_keys().collect::<Vec<_>>(), expected);

        pipeline.backend.clear_launch_log();
        graph.replay(&mut pipeline.backend).unwrap();
        assert_eq!(pipeline.backend.launch_log(), expected.as_slice());
    }

    #[test]
    fn replaying_twice_preserves_kernel_order() {
        let mut pipeline = pipeline();
        let graph = pipeline.capture();
        pipeline.backend.clear_launch_log();
        graph.replay(&mut pipeline.backend).unwrap();
        graph.replay(&mut pipeline.backend).unwrap();

        let add_one = KernelKey::new("add_one");
        let scale_two = KernelKey::new("scale_two");
        let sum = KernelKey::new("sum");
        assert_eq!(
            pipeline.backend.launch_log(),
            [add_one, scale_two, sum, add_one, scale_two, sum]
        );
        let values = download(&mut pipeline.backend, pipeline.stream, pipeline.output);
        assert_eq!(values, vec![3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]);
    }

    #[test]
    fn shape_change_after_capture_is_rejected() {
        let mut pipeline = pipeline();
        let graph = pipeline.capture();
        pipeline
            .backend
            .resize(pipeline.output, BufferLayout::f32(&[4, 2]).unwrap())
            .unwrap();

        let error = graph.replay(&mut pipeline.backend).unwrap_err();
        match error {
            GpuError::CaptureShapeChanged {
                buffer,
                captured,
                current,
            } => {
                assert_eq!(buffer, pipeline.output);
                assert_eq!(captured, vec![8]);
                assert_eq!(current, vec![4, 2]);
            }
            other => panic!("expected CaptureShapeChanged, got {other:?}"),
        }

        pipeline
            .backend
            .resize(pipeline.output, BufferLayout::flat_f32(COUNT).unwrap())
            .unwrap();
        graph.replay(&mut pipeline.backend).unwrap();
    }

    #[test]
    fn foreign_graph_replay_is_rejected() {
        let mut owner = pipeline();
        let graph = owner.capture();
        let mut other = CpuBackend::new();
        assert!(matches!(
            graph.replay(&mut other),
            Err(GpuError::ForeignGraph { .. })
        ));
    }

    #[test]
    fn kernel_registration_and_launch_validation() {
        let mut backend = CpuBackend::new();
        let add_one = backend.register_kernel(add_one_spec()).unwrap();
        assert!(matches!(
            backend.register_kernel(add_one_spec()),
            Err(GpuError::DuplicateKernel { key }) if key == KernelKey::new("add_one")
        ));

        let empty = KernelSpec::new(KernelKey::new("empty"), WorkShape::linear(COUNT));
        assert!(matches!(
            backend.register_kernel(empty),
            Err(GpuError::InvalidWorkShape { .. })
        ));
        let zero_binding = KernelSpec::new(KernelKey::new("zero"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read("input", 0));
        assert!(matches!(
            backend.register_kernel(zero_binding),
            Err(GpuError::InvalidKernel { .. })
        ));
        let zero_workgroup = KernelSpec::new(
            KernelKey::new("zero_shape"),
            WorkShape::new([1, 1, 1], [0, 1, 1]),
        )
        .bind(BindingSpec::read("input", COUNT));
        assert!(matches!(
            backend.register_kernel(zero_workgroup),
            Err(GpuError::InvalidWorkShape { .. })
        ));

        let stream = backend.create_stream().unwrap();
        let layout = BufferLayout::flat_f32(COUNT).unwrap();
        let first = backend.allocate(layout.clone()).unwrap();
        let second = backend.allocate(layout).unwrap();
        let short = backend
            .allocate(BufferLayout::flat_f32(4).unwrap())
            .unwrap();

        assert!(matches!(
            backend.launch(stream, add_one, &[first]),
            Err(GpuError::ArityMismatch {
                declared: 2,
                given: 1,
                ..
            })
        ));
        assert!(matches!(
            backend.launch(stream, add_one, &[first, short]),
            Err(GpuError::ShapeMismatch {
                binding: 1,
                expected: 8,
                found: 4,
                ..
            })
        ));
        assert!(matches!(
            backend.launch(stream, add_one, &[first, first]),
            Err(GpuError::AliasedBinding { index: 1, .. })
        ));

        let illegal = KernelSpec::new(KernelKey::new("illegal_write"), WorkShape::linear(COUNT))
            .bind(BindingSpec::read("input", COUNT))
            .reference(kernel_writes_read_binding);
        let illegal = backend.register_kernel(illegal).unwrap();
        assert!(matches!(
            backend.launch(stream, illegal, &[first]),
            Err(GpuError::BindingAccess {
                index: 0,
                access: curobo_gpu::Access::Read,
                ..
            })
        ));
        backend.launch(stream, add_one, &[second, first]).unwrap();
    }

    #[test]
    fn production_selection_never_chooses_cubecl_cpu() {
        assert_eq!(BackendKind::CubeClCpu.role(), BackendRole::Conformance);
        let available = BackendAvailability::new(&[BackendKind::NativeCpu, BackendKind::CubeClCpu]);
        let selection = select_backend(
            BackendRequest {
                preferred: None,
                policy: BackendPolicy::Production,
            },
            &available,
        )
        .unwrap();
        assert_eq!(selection.kind, BackendKind::NativeCpu);
        assert_eq!(selection.role, BackendRole::Production);

        let error = select_backend(
            BackendRequest {
                preferred: Some(BackendKind::CubeClCpu),
                policy: BackendPolicy::Production,
            },
            &available,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            GpuError::Capability(CapabilityError::ConformanceOnly {
                backend: BackendKind::CubeClCpu,
                policy: BackendPolicy::Production,
            })
        ));

        let conformance_only = BackendAvailability::new(&[BackendKind::CubeClCpu]);
        assert!(matches!(
            select_backend(
                BackendRequest {
                    preferred: None,
                    policy: BackendPolicy::Production,
                },
                &conformance_only,
            ),
            Err(GpuError::NoBackendAvailable {
                policy: BackendPolicy::Production
            })
        ));
        let conformance = select_backend(
            BackendRequest {
                preferred: None,
                policy: BackendPolicy::Conformance,
            },
            &conformance_only,
        )
        .unwrap();
        assert_eq!(conformance.kind, BackendKind::CubeClCpu);
        assert_eq!(conformance.role, BackendRole::Conformance);
    }

    #[test]
    fn selection_negotiates_in_preference_order_without_fallback() {
        let portable = BackendAvailability::new(&[
            BackendKind::NativeCpu,
            BackendKind::CubeClWgpu,
            BackendKind::CubeClMetal,
        ]);
        let selection = select_backend(
            BackendRequest {
                preferred: None,
                policy: BackendPolicy::Production,
            },
            &portable,
        )
        .unwrap();
        assert_eq!(selection.kind, BackendKind::CubeClWgpu);

        let preferred = select_backend(
            BackendRequest {
                preferred: Some(BackendKind::CubeClMetal),
                policy: BackendPolicy::Production,
            },
            &portable,
        )
        .unwrap();
        assert_eq!(preferred.kind, BackendKind::CubeClMetal);

        let cpu_only = BackendAvailability::new(&[BackendKind::NativeCpu]);
        let error = select_backend(
            BackendRequest {
                preferred: Some(BackendKind::CubeClCuda),
                policy: BackendPolicy::Production,
            },
            &cpu_only,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            GpuError::BackendUnavailable {
                kind: BackendKind::CubeClCuda
            }
        ));
        let fallback = select_backend(
            BackendRequest {
                preferred: None,
                policy: BackendPolicy::Production,
            },
            &cpu_only,
        )
        .unwrap();
        assert_eq!(fallback.kind, BackendKind::NativeCpu);
    }

    #[test]
    fn capacity_defaults_match_the_measured_adapters() {
        let cubecl_cpu = DeviceProperties::declared(BackendKind::CubeClCpu).unwrap();
        assert_eq!(cubecl_cpu.max_units_per_cube, 10);
        assert_eq!(cubecl_cpu.max_cube_dim, [10, 10, 10]);
        assert_eq!(cubecl_cpu.max_bindings, u32::MAX);
        assert_eq!(cubecl_cpu.max_shared_memory_bytes, 65_536);
        assert_eq!(cubecl_cpu.plane_size, (1, 1));

        let wgpu = DeviceProperties::declared(BackendKind::CubeClWgpu).unwrap();
        assert_eq!(wgpu.max_units_per_cube, 1024);
        assert_eq!(wgpu.max_cube_dim, [1024, 1024, 1024]);
        assert_eq!(wgpu.max_cube_count, [65_535, 65_535, 65_535]);
        assert_eq!(wgpu.max_bindings, 28);
        assert_eq!(wgpu.max_shared_memory_bytes, 32_768);
        assert_eq!(wgpu.plane_size, (32, 32));
        assert_eq!(wgpu.max_vector_size, 4);

        let metal = DeviceProperties::declared(BackendKind::CubeClMetal).unwrap();
        assert_eq!(metal.max_units_per_cube, 1024);
        assert_eq!(metal.max_bindings, 30);
        assert_eq!(metal.max_shared_memory_bytes, 32_768);
        assert_eq!(metal.plane_size, (32, 32));
        assert_eq!(metal.max_vector_size, 4);

        assert!(DeviceProperties::declared(BackendKind::CubeClCuda).is_none());
        assert_eq!(
            DeviceProperties::declared(BackendKind::NativeCpu),
            Some(DeviceProperties::NATIVE_CPU)
        );

        let one_cube = WorkShape::new([1, 1, 1], [32, 1, 1]);
        assert!(wgpu.check(28, one_cube, 32_768).is_ok());
        assert!(matches!(
            wgpu.check(29, one_cube, 0),
            Err(CapabilityError::BindingLimit {
                requested: 29,
                limit: 28,
                ..
            })
        ));
        assert!(matches!(
            wgpu.check(1, WorkShape::new([1, 1, 1], [16, 16, 16]), 0),
            Err(CapabilityError::UnitsLimit {
                requested: 4096,
                limit: 1024,
                ..
            })
        ));
        assert!(matches!(
            wgpu.check(1, WorkShape::new([65_536, 1, 1], [32, 1, 1]), 0),
            Err(CapabilityError::GridLimit {
                requested: [65_536, 1, 1],
                limit: [65_535, 65_535, 65_535],
                ..
            })
        ));
        assert!(matches!(
            wgpu.check(1, one_cube, 33_000),
            Err(CapabilityError::SharedMemoryLimit {
                requested: 33_000,
                limit: 32_768,
                ..
            })
        ));
        assert!(matches!(
            cubecl_cpu.check(1, WorkShape::new([1, 1, 1], [11, 1, 1]), 0),
            Err(CapabilityError::WorkgroupLimit {
                requested: [11, 1, 1],
                limit: [10, 10, 10],
                ..
            })
        ));
        assert!(
            DeviceProperties::NATIVE_CPU
                .check(100, WorkShape::linear(COUNT), 1_000_000)
                .is_ok()
        );
    }

    #[test]
    fn g3_blocked_cuda_and_python_oracle_parity_are_not_claimed() {
        assert!(DeviceProperties::declared(BackendKind::CubeClCuda).is_none());
        assert_eq!(
            BackendAvailability::compiled().contains(BackendKind::CubeClCuda),
            cfg!(feature = "cuda")
        );
        let error = select_backend(
            BackendRequest {
                preferred: Some(BackendKind::CubeClCuda),
                policy: BackendPolicy::Production,
            },
            &BackendAvailability::new(&[BackendKind::NativeCpu]),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            GpuError::BackendUnavailable {
                kind: BackendKind::CubeClCuda
            }
        ));
    }
}
