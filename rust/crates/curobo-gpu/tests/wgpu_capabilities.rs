// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapter negotiation and the portable routes this host has.
//!
//! The suite runs one core fixture on every route the build compiled in and
//! compares the outputs, and it checks that each report states what the route's
//! own runtime negotiates. macOS exercises both routes (`cubecl-wgpu` on Metal
//! and `cubecl-metal`); Linux exercises `cubecl-wgpu` on Vulkan.
//!
//! Every device test holds one process-wide lock, so the two routes never
//! share a GPU at once.

mod wgpu_capabilities {
    use std::sync::{Mutex, MutexGuard};

    use cubecl::client::Client;
    use cubecl::prelude::*;
    use cubecl_runtime::runtime::Runtime;
    use curobo_gpu::{
        AdapterApi, AdapterProbe, AdapterReport, BackendKind, Capability, CapabilityError,
        WorkShape, probe_portable_adapters,
    };

    const LEN: usize = 256;
    const BIAS: f32 = 0.25;
    const TOLERANCE: f32 = 1e-6;

    static GPU: Mutex<()> = Mutex::new(());

    fn gpu_lock() -> MutexGuard<'static, ()> {
        GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Skips the calling test on a host that exposes no portable adapter.
    ///
    /// `cubecl-wgpu` and `cubecl-metal` panic with `Unable to acquire wgpu device`
    /// when the host has no driver for them, which would report a runner without
    /// a Vulkan/Metal driver as a broken capability contract. Every test that
    /// needs a report therefore returns before it builds a client, and prints one
    /// line so the skip is visible in the log and can never be mistaken for a
    /// silent pass. A host that does have an adapter runs the test with every
    /// assertion intact.
    fn without_portable_adapter() -> bool {
        if probe_portable_adapters().reports.is_empty() {
            println!("blocked: no portable adapter on this host");
            return true;
        }
        false
    }

    #[cube(launch)]
    fn core_step(x: &[f32], scale: &[f32], out: &mut [f32], bias: f32) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            out[i] = x[i] * scale[i] + bias;
        }
    }

    fn inputs() -> Vec<f32> {
        (0..LEN).map(|i| 0.125 + (i as f32) * 0.00390625).collect()
    }

    fn scales() -> Vec<f32> {
        (0..LEN).map(|i| 0.5 + ((i % 7) as f32) * 0.25).collect()
    }

    fn host_expected() -> Vec<f32> {
        inputs()
            .iter()
            .zip(scales())
            .map(|(x, w)| x * w + BIAS)
            .collect()
    }

    fn run_core_step(client: &Client) -> Vec<f32> {
        let input = client.create_from_slice(f32::as_bytes(&inputs()));
        let scale = client.create_from_slice(f32::as_bytes(&scales()));
        let output = client.create_from_slice(f32::as_bytes(&vec![0.0f32; LEN]));
        let units = 64u32;
        let cubes = u32::try_from(LEN.div_ceil(units as usize)).unwrap_or(u32::MAX);
        // SAFETY: each handle holds exactly `LEN` f32 values, the kernel indexes
        // only inside the declared length, and this thread owns every handle.
        unsafe {
            core_step::launch(
                client,
                CubeCount::new_1d(cubes.max(1)),
                CubeDim::new_1d(units),
                BufferArg::from_raw_parts(input, LEN),
                BufferArg::from_raw_parts(scale, LEN),
                BufferArg::from_raw_parts(output.clone(), LEN),
                BIAS,
            );
        }
        let bytes = client
            .read_one(output)
            .expect("the fixture output reads back");
        f32::from_bytes(&bytes).to_vec()
    }

    fn assert_agrees(route: &str, found: &[f32]) {
        assert_eq!(found.len(), LEN, "{route} writes every element");
        for (index, (value, expected)) in found.iter().zip(host_expected()).enumerate() {
            let tolerance = TOLERANCE * expected.abs().max(1.0);
            assert!(
                (value - expected).abs() <= tolerance,
                "{route} element {index}: {value} differs from the host reference {expected}"
            );
        }
    }

    fn route_report(probe: &AdapterProbe, kind: BackendKind) -> AdapterReport {
        probe
            .reports_for(kind)
            .next()
            .cloned()
            .unwrap_or_else(|| panic!("{kind} must report an adapter: {probe:?}"))
    }

    fn any_report(probe: &AdapterProbe) -> AdapterReport {
        probe
            .reports
            .first()
            .cloned()
            .expect("the host must report a portable adapter")
    }

    #[test]
    fn wgpu_capabilities_report_one_adapter_per_route() {
        if without_portable_adapter() {
            return;
        }
        let probe = probe_portable_adapters();
        assert!(
            probe.failures.is_empty(),
            "every compiled route must probe: {:?}",
            probe.failures
        );
        assert!(
            !probe.reports.is_empty(),
            "the host must report a portable adapter"
        );

        for report in &probe.reports {
            assert!(
                report.limits.max_storage_buffers_per_stage >= 1,
                "{report} states its storage-buffer count"
            );
            assert!(
                report.limits.max_bindings >= 1,
                "{report} states the bindings a kernel may use"
            );
            assert!(
                report.limits.max_shared_memory_bytes > 0,
                "{report} states its workgroup storage"
            );
            assert!(
                report.limits.max_cube_dim.iter().all(|axis| *axis > 0),
                "{report} states its workgroup dimensions"
            );
            assert!(
                report.limits.max_storage_buffer_binding_size > 0,
                "{report} states its binding byte budget"
            );
            let capabilities = report.capabilities();
            assert!(capabilities.contains(Capability::KernelLaunch), "{report}");
            assert!(capabilities.contains(Capability::HostTransfer), "{report}");
            assert!(capabilities.contains(Capability::SharedMemory), "{report}");
            println!(
                "capability report: {report}; limits={:?}; features={:?}",
                report.limits, report.features
            );
        }

        #[cfg(target_vendor = "apple")]
        {
            let wgpu = route_report(&probe, BackendKind::CubeClWgpu);
            let metal = route_report(&probe, BackendKind::CubeClMetal);
            assert_eq!(wgpu.api, AdapterApi::Metal);
            assert_eq!(metal.api, AdapterApi::Metal);
            assert!(
                metal.features.f32_atomic_add,
                "the direct Metal route states device-wide f32 atomic add"
            );
            assert!(
                metal.features.f16_storage,
                "the direct Metal route states f16 storage"
            );
            assert!(
                !metal.features.f32_atomic_min_max,
                "Metal states no native float atomic min/max"
            );
            assert_eq!(
                metal.features.subgroup,
                Some([32, 32]),
                "Apple Silicon planes are 32 threads wide"
            );
            assert_eq!(
                wgpu.features.subgroup, metal.features.subgroup,
                "both macOS routes reach the same GPU, so they report the same plane"
            );
            assert_eq!(
                wgpu.features.f16_storage, metal.features.f16_storage,
                "both macOS routes state f16 storage or neither does"
            );
            assert_eq!(
                wgpu.features.f32_atomic_add, metal.features.f32_atomic_add,
                "both macOS routes state f32 atomic add or neither does"
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_capabilities_agree_with_the_wgpu_runtime_negotiation() {
        if without_portable_adapter() {
            return;
        }
        let _gpu = gpu_lock();
        let probe = probe_portable_adapters();
        let report = route_report(&probe, BackendKind::CubeClWgpu);
        let client = <cubecl_wgpu::WgpuRuntime>::client(&Default::default());
        let hardware = &client.properties().hardware;

        assert_eq!(
            report.limits.max_units_per_cube,
            hardware.max_units_per_cube
        );
        assert_eq!(
            report.limits.max_cube_dim,
            [
                hardware.max_cube_dim.0,
                hardware.max_cube_dim.1,
                hardware.max_cube_dim.2
            ]
        );
        assert_eq!(
            report.limits.max_cube_count,
            [
                hardware.max_cube_count.0,
                hardware.max_cube_count.1,
                hardware.max_cube_count.2
            ]
        );
        assert_eq!(
            report.limits.max_shared_memory_bytes,
            u32::try_from(hardware.max_shared_memory_size).unwrap_or(u32::MAX)
        );
        assert_eq!(report.limits.max_bindings, hardware.max_bindings);
        assert_eq!(
            report.limits.max_vector_size,
            u32::try_from(hardware.max_vector_size).unwrap_or(u32::MAX)
        );
        if report.features.subgroup.is_some() {
            assert_eq!(
                report.device_properties().plane_size,
                (hardware.plane_size_min, hardware.plane_size_max),
                "a reported plane must be the plane the runtime negotiated"
            );
        }
        let expected_atomic = client
            .features()
            .atomic_type_usage(cubecl::ir::Type::atomic(cubecl::ir::ElemType::Float(
                cubecl::ir::FloatKind::F32,
            )))
            .contains(cubecl::features::AtomicUsage::Add);
        assert_eq!(
            report.features.f32_atomic_add, expected_atomic,
            "the report must state the runtime's own f32 atomic answer"
        );
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn wgpu_capabilities_agree_with_the_metal_runtime_negotiation() {
        if without_portable_adapter() {
            return;
        }
        let _gpu = gpu_lock();
        let probe = probe_portable_adapters();
        let report = route_report(&probe, BackendKind::CubeClMetal);
        let client = <cubecl_metal::MetalRuntime>::client(&Default::default());
        let properties = client.properties();
        let hardware = &properties.hardware;

        assert_eq!(
            report.limits.max_units_per_cube,
            hardware.max_units_per_cube
        );
        assert_eq!(
            report.limits.max_cube_dim,
            [
                hardware.max_cube_dim.0,
                hardware.max_cube_dim.1,
                hardware.max_cube_dim.2
            ]
        );
        assert_eq!(
            report.limits.max_shared_memory_bytes,
            u32::try_from(hardware.max_shared_memory_size).unwrap_or(u32::MAX)
        );
        assert_eq!(report.limits.max_bindings, hardware.max_bindings);
        assert_eq!(
            report.limits.max_vector_size,
            u32::try_from(hardware.max_vector_size).unwrap_or(u32::MAX)
        );
        assert_eq!(
            report.limits.max_storage_buffer_binding_size,
            properties.memory.max_page_size
        );
        assert_eq!(report.name, properties.identity.name);
    }

    #[cfg(all(feature = "wgpu", feature = "metal", target_vendor = "apple"))]
    #[test]
    fn wgpu_capabilities_routes_agree_on_the_core_fixture() {
        if without_portable_adapter() {
            return;
        }
        let _gpu = gpu_lock();
        let probe = probe_portable_adapters();
        assert!(probe.reports_for(BackendKind::CubeClWgpu).next().is_some());
        assert!(probe.reports_for(BackendKind::CubeClMetal).next().is_some());

        let wgpu = <cubecl_wgpu::WgpuRuntime>::client(&Default::default());
        let on_wgpu = run_core_step(&wgpu);
        let metal = <cubecl_metal::MetalRuntime>::client(&Default::default());
        let on_metal = run_core_step(&metal);

        assert_agrees("cubecl-wgpu on Metal", &on_wgpu);
        assert_agrees("cubecl-metal", &on_metal);
        for (index, (left, right)) in on_wgpu.iter().zip(&on_metal).enumerate() {
            let tolerance = TOLERANCE * left.abs().max(1.0);
            assert!(
                (left - right).abs() <= tolerance,
                "element {index}: the two macOS routes disagree ({left} vs {right})"
            );
        }
    }

    #[test]
    fn wgpu_capabilities_keep_the_graph_contract_per_route() {
        if without_portable_adapter() {
            return;
        }
        let probe = probe_portable_adapters();
        #[cfg(target_vendor = "apple")]
        {
            let wgpu = route_report(&probe, BackendKind::CubeClWgpu);
            let metal = route_report(&probe, BackendKind::CubeClMetal);

            assert!(
                wgpu.capabilities()
                    .contains(Capability::HardwareGraphCapture),
                "the wgpu route records a software graph"
            );
            assert!(
                wgpu.negotiate(&[Capability::HardwareGraphCapture]).is_ok(),
                "the wgpu route grants graph capture"
            );

            match metal.negotiate(&[Capability::HardwareGraphCapture]) {
                Err(CapabilityError::Missing {
                    backend,
                    capability,
                }) => {
                    assert_eq!(backend, BackendKind::CubeClMetal);
                    assert_eq!(capability, Capability::HardwareGraphCapture);
                }
                other => panic!("Metal must refuse graph capture with a typed error: {other:?}"),
            }
            assert!(
                metal
                    .negotiate(&[
                        Capability::KernelLaunch,
                        Capability::HostTransfer,
                        Capability::SharedMemory,
                        Capability::F32AtomicAdd,
                    ])
                    .is_ok(),
                "Metal still passes every non-graph capability"
            );
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let report = any_report(&probe);
            assert!(
                report
                    .capabilities()
                    .contains(Capability::HardwareGraphCapture),
                "{report} records the wgpu software graph"
            );
        }
    }

    #[test]
    fn wgpu_capabilities_reduced_limits_return_typed_errors() {
        if without_portable_adapter() {
            return;
        }
        let probe = probe_portable_adapters();
        let report = any_report(&probe);

        let work = WorkShape::new([1, 1, 1], [32, 1, 1]);
        report
            .check(3, work, 4_096)
            .expect("the adapter's own limits accept a three-binding kernel");

        let mut reduced = report.clone();
        reduced.limits.max_shared_memory_bytes = 4_096;
        reduced.limits.max_storage_buffers_per_stage = 2;
        reduced.limits.max_bindings = 1;
        reduced
            .check(1, work, 4_096)
            .expect("a kernel inside the reduced limits runs");

        match reduced.check(3, work, 4_096) {
            Err(CapabilityError::BindingLimit {
                backend,
                requested,
                limit,
            }) => {
                assert_eq!(backend, report.backend);
                assert_eq!((requested, limit), (3, 1));
            }
            other => panic!("reduced storage buffers must be a typed error: {other:?}"),
        }
        match reduced.check(1, work, 8_192) {
            Err(CapabilityError::SharedMemoryLimit {
                backend,
                requested,
                limit,
            }) => {
                assert_eq!(backend, report.backend);
                assert_eq!((requested, limit), (8_192, 4_096));
            }
            other => panic!("reduced workgroup storage must be a typed error: {other:?}"),
        }

        let mut narrow = report.clone();
        narrow.limits.max_units_per_cube = 32;
        match narrow.check(1, WorkShape::linear(128), 0) {
            Err(CapabilityError::UnitsLimit {
                backend,
                requested,
                limit,
            }) => {
                assert_eq!(backend, report.backend);
                assert_eq!((requested, limit), (64, 32));
            }
            other => panic!("a workgroup over the reduced thread limit must be typed: {other:?}"),
        }
    }

    #[test]
    fn wgpu_capabilities_without_subgroups_take_the_documented_path() {
        if without_portable_adapter() {
            return;
        }
        let probe = probe_portable_adapters();
        let report = any_report(&probe);

        assert!(
            report.features.subgroup.is_some(),
            "this host reports a subgroup, so the stripped report below is the constrained case"
        );
        assert!(
            report
                .negotiate(&[Capability::WarpShuffle])
                .is_ok_and(|granted| granted.contains(Capability::WarpShuffle))
        );

        let mut stripped = report.clone();
        stripped.features.subgroup = None;
        assert!(
            !stripped.capabilities().contains(Capability::WarpShuffle),
            "an adapter without a plane must not claim warp shuffle"
        );
        assert_eq!(
            stripped.device_properties().plane_size,
            (1, 1),
            "the fallback plane is one lane, never an assumed width"
        );
        match stripped.negotiate(&[Capability::WarpShuffle]) {
            Err(CapabilityError::Missing {
                backend,
                capability,
            }) => {
                assert_eq!(backend, report.backend);
                assert_eq!(capability, Capability::WarpShuffle);
            }
            other => panic!("a plane-free adapter must refuse plane ops: {other:?}"),
        }
        assert!(
            stripped
                .negotiate(&[Capability::KernelLaunch, Capability::SharedMemory])
                .is_ok(),
            "the shared-memory reduction path stays available without a plane"
        );
    }

    /// The Linux half of the same contract, run by T51's lavapipe job.
    #[cfg(target_os = "linux")]
    #[test]
    fn wgpu_capabilities_linux_vulkan_route_uses_the_same_contract() {
        if without_portable_adapter() {
            return;
        }
        let _gpu = gpu_lock();
        let probe = probe_portable_adapters();
        assert!(
            probe.failures.is_empty(),
            "the Vulkan route must probe: {:?}",
            probe.failures
        );
        let report = route_report(&probe, BackendKind::CubeClWgpu);
        assert_eq!(report.api, AdapterApi::Vulkan);
        assert!(report.limits.max_storage_buffers_per_stage >= 1);
        assert!(report.limits.max_shared_memory_bytes > 0);
        // CI pins `VK_ICD_FILENAMES` to the lavapipe ICD; keep that exact
        // assertion there. A developer host may expose a hardware Vulkan
        // driver instead, which negotiates the same contract and is valid.
        if std::env::var_os("VK_ICD_FILENAMES").is_some() {
            assert!(report.name.to_lowercase().contains("lavapipe"), "{report}");
        } else {
            assert!(
                !report.name.trim().is_empty(),
                "the adapter must be named: {report}"
            );
        }

        let client = <cubecl_wgpu::WgpuRuntime>::client(&Default::default());
        let hardware = &client.properties().hardware;
        assert_eq!(
            report.limits.max_units_per_cube,
            hardware.max_units_per_cube
        );
        assert_eq!(report.limits.max_bindings, hardware.max_bindings);
        assert_agrees("cubecl-wgpu on Vulkan", &run_core_step(&client));
    }
}
