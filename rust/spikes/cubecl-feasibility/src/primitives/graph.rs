// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::client::Client;

use crate::probe::{CapabilityError, Failure, Outcome, Probe, caps, failed};
use crate::primitives::{empty_f32, pow2_at_most, read_f32, units};

#[cube(launch)]
fn add_const(input: &[f32], out: &mut [f32], c: f32) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        out[i] = input[i] + c;
    }
}

#[cube(launch)]
fn mul_const(input: &[f32], out: &mut [f32], c: f32) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        out[i] = input[i] * c;
    }
}

#[cube(launch)]
fn add_arrays(a: &[f32], b: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = a[i] + b[i];
    }
}

struct Buffers {
    a: Handle,
    b: Handle,
    c: Handle,
    d: Handle,
    e: Handle,
}

impl Buffers {
    fn new(client: &Client, n: usize) -> Self {
        Self {
            a: empty_f32(client, n),
            b: empty_f32(client, n),
            c: empty_f32(client, n),
            d: empty_f32(client, n),
            e: empty_f32(client, n),
        }
    }
}

fn launch_sequence(client: &Client, buf: &Buffers, n: usize) {
    let dim = pow2_at_most(units(client).min(64)).min(n).max(1);
    let cubes = n.div_ceil(dim) as u32;
    let count = CubeCount::new_1d(cubes);
    let cd = CubeDim::new_1d(dim as u32);
    // SAFETY: UB category 13 (CubeCL binding contract). The handle was created by this
    // client with exactly the element count passed here, and the launch indexes the binding
    // only within that declared length; cloning the handle keeps the allocation alive.
    let arg = |h: &Handle| unsafe { BufferArg::from_raw_parts(h.clone(), n) };

    add_const::launch(client, count.clone(), cd.clone(), arg(&buf.a), arg(&buf.b), 1.0f32);
    mul_const::launch(client, count.clone(), cd.clone(), arg(&buf.a), arg(&buf.c), 2.0f32);
    add_const::launch(client, count.clone(), cd.clone(), arg(&buf.b), arg(&buf.d), 0.5f32);
    add_arrays::launch(client, count, cd, arg(&buf.c), arg(&buf.d), arg(&buf.e));
}

fn expected(input: &[f32]) -> Vec<f32> {
    input
        .iter()
        .map(|x| {
            let c = 2.0 * x;
            let b = x + 1.0;
            let d = b + 0.5;
            c + d
        })
        .collect()
}

fn write_input(client: &Client, handle: &Handle, data: &[f32]) {
    client.write(handle, cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec()));
}

fn run_direct(client: &Client, n: usize, data: &[f32]) -> Result<Vec<f32>, Failure> {
    let buf = Buffers::new(client, n);
    write_input(client, &buf.a, data);
    launch_sequence(client, &buf, n);
    read_f32(client, &buf.e)
}

fn capture(client: &Client, backend: &'static str, n: usize, data: &[f32]) -> Result<(Buffers, cubecl_runtime::client::Graph), crate::probe::Failure> {
    let buf = Buffers::new(client, n);
    write_input(client, &buf.a, data);

    client
        .graph_prepare()
        .map_err(|e| caps(backend, "graph_capture", format!("graph_prepare refused: {e}")))?;
    launch_sequence(client, &buf, n);
    client.read_one(buf.e.clone()).map_err(|e| failed(format!("graph warmup read failed: {e}")))?;
    client
        .start_capture()
        .map_err(|e| caps(backend, "graph_capture", format!("start_capture refused: {e}")))?;
    launch_sequence(client, &buf, n);
    let graph = client.stop_capture().map_err(|e| failed(format!("stop_capture failed: {e}")))?;
    if client.is_capturing() {
        return Err(failed("client still reports capturing after stop_capture"));
    }
    Ok((buf, graph))
}

pub fn run(client: &Client, backend: &'static str) -> Probe {
    let n = 1024usize;
    let first: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 5.0).collect();

    let (buf, graph) = capture(client, backend, n, &first)?;

    // The warmup run and the recording both consumed the input, and a recording may not
    // execute at all: replay first, against the exact buffer addresses the graph captured.
    write_input(client, &buf.a, &first);
    // SAFETY: UB category 13 (graph capture contract). This replay uses the client and
    // buffers captured by the graph with unchanged shapes; no host read overlaps the replay,
    // so the captured bindings stay live and valid for the whole replay.
    unsafe { graph.replay() }.map_err(|e| failed(format!("replay refused: {e}")))?;
    let replayed = read_f32(client, &buf.e)?;
    let direct = run_direct(client, n, &first)?;
    let want = expected(&first);
    for i in 0..n {
        if replayed[i] != want[i] || direct[i] != want[i] {
            return Err(failed(format!(
                "replay/direct mismatch at {i}: replay {}, direct {}, expected {}",
                replayed[i], direct[i], want[i]
            )));
        }
    }

    let second: Vec<f32> = (0..n).map(|i| 1.5 + (i as f32) * 0.02).collect();
    write_input(client, &buf.a, &second);
    // SAFETY: UB category 13 (graph capture contract). This replay uses the client and
    // buffers captured by the graph with unchanged shapes; no host read overlaps the replay,
    // so the captured bindings stay live and valid for the whole replay.
    unsafe { graph.replay() }.map_err(|e| failed(format!("replay refused: {e}")))?;
    let refreshed = read_f32(client, &buf.e)?;
    let direct_second = run_direct(client, n, &second)?;
    for i in 0..n {
        if refreshed[i] != direct_second[i] {
            return Err(failed(format!(
                "refreshed-input replay mismatch at {i}: {} vs {}",
                refreshed[i], direct_second[i]
            )));
        }
    }

    let direct_buf = Buffers::new(client, n);
    let mut direct_ms = 0.0f32;
    for _ in 0..5 {
        let start = Instant::now();
        launch_sequence(client, &direct_buf, n);
        client.read_one(direct_buf.e.clone()).map_err(|e| failed(format!("{e}")))?;
        direct_ms += start.elapsed().as_secs_f32() * 1000.0;
    }
    let mut replay_ms = 0.0f32;
    for _ in 0..5 {
        let start = Instant::now();
        // SAFETY: UB category 13 (graph capture contract). This replay uses the client and
        // buffers captured by the graph with unchanged shapes; no host read overlaps the replay,
        // so the captured bindings stay live and valid for the whole replay.
        unsafe { graph.replay() }.map_err(|e| failed(format!("replay refused: {e}")))?;
        client.read_one(buf.e.clone()).map_err(|e| failed(format!("{e}")))?;
        replay_ms += start.elapsed().as_secs_f32() * 1000.0;
    }
    drop(graph);

    let wide_n = 2 * n;
    let wide_data: Vec<f32> = (0..wide_n).map(|i| (i as f32) * 0.003 - 2.0).collect();
    let (wide_buf, wide_graph) = capture(client, backend, wide_n, &wide_data)?;
    // SAFETY: UB category 13 (graph capture contract). This replay uses the client and
    // buffers captured by the graph with unchanged shapes; no host read overlaps the replay,
    // so the captured bindings stay live and valid for the whole replay.
    unsafe { wide_graph.replay() }.map_err(|e| failed(format!("wide replay refused: {e}")))?;
    let wide_replay = read_f32(client, &wide_buf.e)?;
    let wide_direct = run_direct(client, wide_n, &wide_data)?;
    let wide_want = expected(&wide_data);
    for i in 0..wide_n {
        if wide_replay[i] != wide_want[i] || wide_direct[i] != wide_want[i] {
            return Err(failed(format!(
                "re-captured {wide_n}-element graph mismatch at {i}: replay {}, direct {}, expected {}",
                wide_replay[i], wide_direct[i], wide_want[i]
            )));
        }
    }
    drop(wide_graph);

    if client.is_capturing() {
        return Err(failed("client reports capturing after the second graph"));
    }

    Ok(format!(
        "interleaved 4-kernel sequence captured and replayed bit-exactly at n={n} and re-captured at n={wide_n} (no rebinding API: a shape change needs a new capture); replay {:.3} ms vs direct {:.3} ms per iteration, incl. one read",
        replay_ms / 5.0,
        direct_ms / 5.0
    ))
}

pub fn run_conditional(client: &Client, backend: &'static str) -> Outcome {
    let n = 4usize;
    let buf = Buffers::new(client, n);
    write_input(client, &buf.a, &[1.0, 2.0, 3.0, 4.0]);

    if let Err(err) = client.graph_prepare() {
        return Outcome::Unsupported(CapabilityError::new(
            backend,
            "conditional_graph",
            format!("this backend has no graph capture at all ({err}), so no conditional graph node can exist"),
        ));
    }
    launch_sequence(client, &buf, n);
    let _ = client.read_one(buf.e.clone());
    if let Err(err) = client.start_capture() {
        return Outcome::Unsupported(CapabilityError::new(
            backend,
            "conditional_graph",
            format!("graph capture is refused ({err}), so no conditional graph node can exist"),
        ));
    }

    launch_sequence(client, &buf, n);
    // A conditional graph node would select a branch from device data. The only way to select a
    // branch from inside this runtime is a host read of the intermediate buffer, and the capture
    // window is exactly where host reads are refused (or, on a hardware graph, where they abort
    // the driver capture). Probe that directly instead of assuming it.
    let mid_window_read = client.read_one(buf.c.clone());
    let stopped = client.stop_capture();
    if client.is_capturing() {
        return Outcome::Fail(format!(
            "capture still open after the conditional probe (read {:?}, stop {:?})",
            mid_window_read.is_ok(),
            stopped.is_ok()
        ));
    }
    let detail = match (&mid_window_read, &stopped) {
        (Err(read_err), _) => format!(
            "a host read inside the capture window is refused ({read_err}), and Graph exposes only replay(): a data-dependent branch has no graph-level form"
        ),
        (Ok(_), Err(stop_err)) => format!(
            "a host read inside the window succeeded but doomed the recording ({stop_err}), and Graph exposes only replay(): a data-dependent branch has no graph-level form"
        ),
        (Ok(_), Ok(_)) => "a host read inside the window succeeded and the window sealed, but Graph exposes only replay(): a data-dependent branch has no graph-level form".to_string(),
    };
    Outcome::Unsupported(CapabilityError::new(backend, "conditional_graph", detail))
}
