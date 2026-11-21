# T2 — CubeCL 0.11.4 feasibility spike (cuRobo Rust port)

Standalone crate: `rust/spikes/cubecl-feasibility`. It is its own Cargo workspace, so a
failure here cannot perturb the product workspace, and every `cubecl-*` crate is pinned
with `=` to the release the port targets.

The spike answers one question per primitive: **can this GPU-shaped operation be written
once in `#[cube]` and produce the analytically expected result on every local backend?**
It returns `Probe` values (`PASS` / `UNSUPPORTED` with a typed `CapabilityError` /
`FAIL`), never panics, so an unsupported capability is a recorded answer rather than a
crashed run.

## Versions and host

| item | value |
| --- | --- |
| host | macOS 25.5.0 (Darwin), Apple M1 Max, arm64 |
| rustc / cargo | 1.95.0 / 1.95.0 (edition 2024) |
| cubecl, cubecl-runtime, cubecl-cpu, cubecl-wgpu, cubecl-metal | 0.11.4 (exact pins, `Cargo.lock` committed) |
| cubecl-cuda | 0.11.4, optional behind `--features cuda` |
| half | 2.5 |

## Adapter limits as reported by the runtime

| | cpu | wgpu | metal |
| --- | --- | --- | --- |
| adapter | Apple M1 Max | Apple M1 Max | Apple M1 Max |
| runtime / fingerprint | `cpu` / `cpu_aarch64_load-128_f16-per-operation` | `wgpu<wgsl>` / `spirv_0_0` | `metal` / `msl_Apple M1 Max` |
| max_units_per_cube | **10** | 1024 | 1024 |
| max_cube_dim | (10,10,10) | (1024,1024,1024) | (1024,1024,1024) |
| max_cube_count | u32::MAX each | (65535,65535,65535) | u32::MAX each |
| max_bindings | u32::MAX | **28** | **30** |
| max_shared_memory_size | 65536 B | 32768 B | 32768 B |
| plane (warp) size | **1..1 (none)** | 32..32 | 32..32 |
| max_vector_size | usize::MAX | 4 | 4 |
| f16 | yes | yes | yes |
| f32 atomic Add | yes | yes | yes |
| f32 atomic MinMax | yes | **no** | **no** |

Four of these are port constraints, not trivia:

- **`max_bindings` 28/30** caps how many buffers one kernel may bind on the portable
  backends; cuRobo kernels that pack dozens of tensors need argument packing or splits.
- **`max_shared_memory_size` 32 KiB** on both GPU routes is half the CPU's 64 KiB; tile
  sizes must be sized from `DeviceProperties`, never hardcoded.
- **no plane/warp on cpu** (`plane=(1..1)`): any shuffle-based reduction must also have a
  shared-memory path, which is what this spike exercises.
- **no f32 atomic min/max on wgpu/metal**: a kernel that needs a device-wide min/max
  accumulator must be restructured (two-phase reduce + combine) on those backends.

## Per-primitive results

Measured on the three local backends with the commands in *Reproduction*. Each timing is
the wall time of the whole probe **including that kernel's first-launch compilation** on
that backend (no warmup), so it is cost-of-first-use, not steady-state throughput.

| primitive | cpu | wgpu | metal | cuda |
| --- | --- | --- | --- | --- |
| `atomic_add_f32` — 4096 f32 `fetch_add` x 4 launches | PASS 52.6 ms | PASS 42.4 ms | PASS 82.4 ms | blocked |
| `shared_reduce` — workgroup tree reduce in `Shared<[f32]>` | PASS 24.2 ms | PASS 11.6 ms | PASS 30.6 ms | blocked |
| `tile_reduce` — 2-D tile reduce + cross-row combine | PASS 46.7 ms | PASS 17.4 ms | PASS 22.6 ms | blocked |
| `f16_storage` — f32 -> f16 store, exact vs host rounding, f16 -> f32 read | PASS 32.6 ms | PASS 13.6 ms | PASS 20.4 ms | blocked |
| `bvh_traversal` — stackless DFS over a 256-triangle BVH, 128 point queries | PASS 109.4 ms | PASS 140.8 ms | PASS 168.9 ms | blocked |
| `scan_compaction` — two-pass block counts + Hillis-Steele exclusive prefix | PASS 63.1 ms | PASS 25.6 ms | PASS 40.4 ms | blocked |
| `graph_capture` — 4-kernel sequence capture/replay, replay == direct | UNSUPPORTED | **PASS** 34.2 ms (replay 0.63 ms vs direct 0.85 ms per iteration incl. one read) | UNSUPPORTED | blocked |
| `conditional_graph` — data-dependent branch inside a graph | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | blocked |

Totals: cpu `pass=6 fail=0 unsupported=2 exit=0`, wgpu `pass=7 fail=0 unsupported=1 exit=0`,
metal `pass=6 fail=0 unsupported=2 exit=0`, cuda `exit=2` with a `CapabilityError`.

What each PASS actually asserts (all comparisons are against a host-side reference, not
against the GPU's own output):

- **atomic**: the sum after 4 x 4096 increments of `1.0` is exactly 16384 — no lost
  updates, and the accumulator survives across launches.
- **shared_reduce**: per-cube sums match host `f32` sums within 2.1e-7 relative.
- **tile_reduce**: per-tile sums match exactly (`tdy=4, tdx=32` on both GPU routes) and
  the serial combine of the 32 partials matches the host total.
- **f16_storage**: every stored `f16` equals `f16::from_f32` of the input (bit-exact), the
  buffer really is 2 bytes/value, and widening back to `f32` is exact.
- **bvh**: max absolute distance deviation 5.96e-8 (one f32 ulp at these magnitudes) and
  zero nearest-triangle mismatches on 128 queries, plus a degenerate 1-triangle tree.
  Leaves name a contiguous range of a **reordered** triangle array; the kernel's triangle
  id is mapped back through the permutation before comparing.
- **scan**: pass-1 block counts equal the host counts, the compacted total is exact, and
  the compacted stream is in input order.
- **graph_capture**: a 4-kernel sequence (add, mul, add, add-arrays) is captured and
  replayed to bit-exact equality with a direct run on the same input; after rewriting the
  input buffer at the same address, replay again equals a fresh direct run (proving the
  graph replays against live buffers, not baked values); a second graph captured at
  `n=2048` also matches.

## Portability findings (the part that changes the plan)

1. **`while` loops over `Shared` memory do not compile on cubecl-cpu 0.11.4.** A
   tree-reduction written as `while stride > 0 { if tid < stride { tile[tid] += tile[tid+stride] } sync_cube(); stride /= 2 }`
   fails the LLVM module verifier with
   `Expected operand type llvm.ptr, but found builtin.integer` — a compile-time refusal, not
   a wrong result. The identical kernel written as `for r in 0..rounds` over a comptime
   round count (which unrolls) passes on all three backends. Every reduction in this spike
   is therefore written as a comptime `for`; the port's shared-memory kernels must follow
   the same rule, or CPU stops being a usable reference backend.
2. **Boolean equality is not portable to the metal emitter.** `if chosen == false` in a
   kernel fails metal compilation with
   `Encountered unsupported operation v364 = cmp.bool_equal ... <(cube.bool, cube.bool) -> (cube.bool)>`.
   Rewriting it as `if !chosen` fixes it and keeps the other two backends identical.
3. **Graph capture in 0.11.4 exists on wgpu, CUDA and HIP only.** `GraphDriver` is
   implemented in `cubecl-cuda` and `cubecl-hip`; `cubecl-wgpu` has its own software
   capture; `cubecl-cpu` and `cubecl-metal` fall through to the default
   `Server::begin_capture`, which returns
   `graph capture is not supported by this backend`. This contradicts the working
   assumption that the Metal route would get hardware graph capture, and it means replay
   cannot be a correctness requirement on the Metal backend.
4. **There is no conditional/branch node in the graph API.** `Graph` exposes only
   `replay()`. The only way to select a branch from device data is a host read of an
   intermediate buffer — and the capture window refuses host reads by design
   (`read: a wgpu capture window records dispatches only, so this operation cannot be part
   of a graph`), while on a hardware graph such a read would abort the driver capture.
   Data-dependent control flow must therefore be host-looped replays (the plan's v1
   assumption) or a direct-CUDA escape hatch, not a graph node.
5. **No rebinding API: a shape change needs a new capture.** A graph replays against the
   exact device pointers and shapes recorded with it. Capturing a second graph at `n=2048`
   works; the only handled "shape change" is re-capture, so the port must key graphs by
   (kernel sequence, shape, buffer set) and treat a mismatch as a new capture, never a
   replay.

## Go / no-go

**GO for the kernel layer on cpu, wgpu and metal.** All six compute primitives — f32
atomic add, shared-memory workgroup reduction, 2-D tile reduction, f16 storage, BVH
traversal with per-node pruning, and two-pass sparse compaction — produce the analytically
expected results from one `#[cube]` source on all three backends, with the two syntactic
portability rules above (comptime `for` loops for shared memory, `!` instead of `== false`)
as permanent constraints on how kernels are written.

**CONDITIONAL on the graph layer, and this is what gate G1 must settle on real hardware.**

- wgpu (software graph) satisfies "capture, replay, replay equals direct, refreshed inputs
  replay correctly, shape change needs a new capture". Measured replay is ~1.35x faster
  than direct dispatch for this 4-kernel/1024-element sequence, which is far too small a
  workload to generalize from.
- cpu and metal have **no** capture at all in 0.11.4, so the port needs a first-class
  per-backend `CapabilityError` fallback for replay rather than assuming it exists.
- cuda cannot be answered here: this host has no device (`enumerate_devices(0)` is empty
  and `libcuda` is not loadable). Per source, `GraphDriver for Cuda` exists, but replay
  equality, capture of an interleaved multi-kernel sequence, and the reported
  state-corruption risk must be measured on a CUDA host before the port depends on it.
- Data-dependent control flow inside a graph is not available on any backend: keep the
  host-loop policy from the plan.

**What would flip this to NO-GO**: a CUDA host where an interleaved capture/replay sequence
corrupts state (CubeCL #1612 class), or a required product kernel that cannot be expressed
without f32 atomic min/max, more than 28 bindings, or a `while`-shaped shared-memory loop
on CPU.

## Reproduction

```bash
cd rust/spikes/cubecl-feasibility
cargo run --bin cubecl-feasibility -- --backend cpu     # exit 0, pass=6 unsupported=2
cargo run --bin cubecl-feasibility -- --backend wgpu    # exit 0, pass=7 unsupported=1
cargo run --bin cubecl-feasibility -- --backend metal   # exit 0, pass=6 unsupported=2
cargo run --bin cubecl-feasibility -- --backend cuda    # exit 2, CapabilityError cuda_runtime
cargo run --features cuda --bin cubecl-feasibility -- --backend cuda
                                                        # exit 2, CapabilityError cuda_device
```

Any `FAIL` line makes the process exit 1; missing capabilities never do.

## Caveats on these numbers

- Timings include first-launch compilation per kernel, on a debug (`dev`) profile; they
  say nothing about steady-state throughput. They exist to show the probe ran, not to
  benchmark the adapters.
- The measured scene sizes are deliberately small (256 triangles, 128 queries, 512-4096
  elements). This is a capability spike, not a performance spike.
- CUDA is entirely unmeasured: no device on this host. Every CUDA cell above is `blocked`,
  never `PASS`.
