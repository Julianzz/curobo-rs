// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod primitives;
mod probe;

use std::time::Instant;

use cubecl::features::AtomicUsage;
use cubecl::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_metal::MetalRuntime;
use cubecl_runtime::client::Client;
use cubecl_runtime::runtime::Runtime;
use cubecl_wgpu::WgpuRuntime;
use half::f16;

use probe::{CapabilityError, Outcome, Probe};

const CUBECL_PIN: &str = "0.11.4";

fn main() {
    let backend = parse_backend();
    let code = match backend.as_deref() {
        Some("cpu") => run_all::<CpuRuntime>("cpu"),
        Some("wgpu") => run_all::<WgpuRuntime>("wgpu"),
        Some("metal") => run_all::<MetalRuntime>("metal"),
        Some("cuda") => run_cuda(),
        _ => {
            eprintln!("usage: cubecl-feasibility --backend cpu|wgpu|metal|cuda");
            3
        }
    };
    std::process::exit(code);
}

fn parse_backend() -> Option<String> {
    let mut args = std::env::args().skip(1);
    let mut backend = None;
    while let Some(arg) = args.next() {
        if arg == "--backend" {
            backend = args.next();
        } else if let Some(value) = arg.strip_prefix("--backend=") {
            backend = Some(value.to_string());
        }
    }
    backend
}

fn run_all<R: Runtime>(backend: &'static str) -> i32 {
    println!("== backend={backend} cubecl_pin={CUBECL_PIN} ==");
    let client = R::client(&Default::default());
    print_limits(backend, &client);

    let mut passed = 0usize;
    let mut unsupported = 0usize;
    let mut failed = 0usize;

    let mut report = |name: &str, outcome: Outcome| match outcome {
        Outcome::Pass(detail) => {
            passed += 1;
            println!("[{backend}] {name}: PASS {detail}");
        }
        Outcome::Unsupported(err) => {
            unsupported += 1;
            println!("[{backend}] {name}: UNSUPPORTED {err}");
        }
        Outcome::Fail(detail) => {
            failed += 1;
            println!("[{backend}] {name}: FAIL {detail}");
        }
    };

    let mut timed = |name: &str, f: &mut dyn FnMut() -> Probe| {
        let start = Instant::now();
        let result = f();
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        match result {
            Ok(detail) => report(name, Outcome::Pass(format!("{detail} [{ms:.3} ms]"))),
            Err(probe::Failure::Unsupported(err)) => report(name, Outcome::Unsupported(err)),
            Err(probe::Failure::Failed(detail)) => report(name, Outcome::Fail(detail)),
        }
    };

    let item = "atomic_add_f32";
    timed(item, &mut || primitives::atomic::run(&client, backend));
    timed("shared_reduce", &mut || primitives::reduce::run_shared(&client));
    timed("tile_reduce", &mut || primitives::reduce::run_tile(&client));
    timed("f16_storage", &mut || primitives::f16_storage::run(&client, backend));
    timed("bvh_traversal", &mut || primitives::bvh::run(&client));
    timed("scan_compaction", &mut || primitives::scan::run(&client));
    timed("graph_capture", &mut || primitives::graph::run(&client, backend));

    let probe_client = R::client(&Default::default());
    let outcome = primitives::graph::run_conditional(&probe_client, backend);
    report("conditional_graph", outcome);

    println!(
        "summary backend={backend} pass={passed} fail={failed} unsupported={unsupported} exit={}",
        if failed == 0 { 0 } else { 1 }
    );
    if failed == 0 { 0 } else { 1 }
}

#[cfg(feature = "cuda")]
fn run_cuda() -> i32 {
    use cubecl_cuda::CudaRuntime;
    let devices = <CudaRuntime as Runtime>::enumerate_devices(0);
    if devices.is_empty() {
        let err = CapabilityError::new(
            "cuda",
            "cuda_device",
            "CudaRuntime::enumerate_devices(0) found no device (libcuda is not loadable on this host)",
        );
        println!("[cuda] backend: UNSUPPORTED {err}");
        println!("[cuda] summary backend=cuda pass=0 fail=0 unsupported=1 exit=2");
        return 2;
    }
    run_all::<CudaRuntime>("cuda")
}

#[cfg(not(feature = "cuda"))]
fn run_cuda() -> i32 {
    let err = CapabilityError::new(
        "cuda",
        "cuda_runtime",
        "this build does not link cubecl-cuda; rebuild with --features cuda",
    );
    println!("[cuda] backend: UNSUPPORTED {err}");
    println!("[cuda] summary backend=cuda pass=0 fail=0 unsupported=1 exit=2");
    2
}

fn print_limits(backend: &str, client: &Client) {
    let p = client.properties();
    let hw = &p.hardware;
    let f32_atomic = p.atomic_type_usage(Type::atomic(f32::elem_type_native().with_vector_size(1)));
    println!(
        "[{backend}] adapter name={} runtime={} fingerprint={}",
        p.identity.name,
        client.name(),
        p.identity.fingerprint
    );
    println!(
        "[{backend}] limits max_units_per_cube={} max_cube_dim=({},{},{}) max_cube_count=({},{},{}) max_bindings={} max_shared_memory_bytes={} plane=({}..{})",
        hw.max_units_per_cube,
        hw.max_cube_dim.0, hw.max_cube_dim.1, hw.max_cube_dim.2,
        hw.max_cube_count.0, hw.max_cube_count.1, hw.max_cube_count.2,
        hw.max_bindings,
        hw.max_shared_memory_size,
        hw.plane_size_min,
        hw.plane_size_max
    );
    println!(
        "[{backend}] memory max_page_size={} alignment={} max_vector_size={} cpu_cores={:?} sms={:?}",
        p.memory.max_page_size,
        p.memory.alignment,
        hw.max_vector_size,
        hw.num_cpu_cores,
        hw.num_streaming_multiprocessors
    );
    println!(
        "[{backend}] features f16={} f32_atomic_add={} f32_atomic_minmax={}",
        p.features.supports_type(f16::elem_type_native()),
        f32_atomic.contains(AtomicUsage::Add),
        f32_atomic.contains(AtomicUsage::MinMax)
    );
}
