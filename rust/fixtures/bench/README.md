# Benchmark fixture contracts

`corpus-subset-20.json` is a deterministic 20-problem input manifest. It is
currently sourced from local fixtures (`source: local-deterministic-fixtures`);
it is not a robometrics subset. Running `fetch-robometrics` replaces it with a
real robometrics selection and records `corpus_count: 2590`.

`baseline-rtx5090.json` is intentionally absent. It must be produced on an RTX
5090 host from the same inputs, exclusions, graph policy, and warmed timings as
the Rust report. Until then the `baseline_present` and `cuda_1_5x` gates are
`blocked`; this crate does not fabricate a baseline.

`metal-first.json` is intentionally absent. The first Metal measurement must be
recorded there before the `metal_first_1_2x` gate can be evaluated.

## Portable performance workload

`portable_2x_cpu` uses a 32,768-state self-collision fixture derived from the
committed 20 problems (16 spheres and 512 pairs per state). Native CPU and
wgpu run the identical fixture with prepared buffers; checksums and maximum
absolute output differences are recorded for every sample. The tiny 2-row FK
fixture remains in `portable_legacy` with its true slow result and is never
used to pass the gate. The threshold stays at 2.0x.

A produced pair also adds one ordinary `Measurement` row, `adapter =
wgpu_self_collision_batch`, `problem_id = self_collision_20_problem_batch`,
`backend = cubecl_wgpu`, so the accelerated batch number sits next to the CPU
workloads instead of only inside `portable`. It is not one of the eight CPU
adapters and is deliberately absent from the report's `adapters` list and from
the CUDA ratio gate; only its paired median is known, so its `min_ns`/`max_ns`
equal `median_ns` rather than claiming a spread. When the route is skipped,
`CUROBO_BENCH_PORTABLE=0` is named in the blocked `portable_2x_cpu` reason; an
attempted-but-empty route keeps the separate "no paired portable measurement
was produced" reason.

## RTX 5090 baseline schema

```json
{
  "schema_version": 1,
  "hardware_id": "rtx5090-runner-01",
  "backend": "cubecl_cuda",
  "graph_policy": "capture_replay",
  "input_checksums": ["..."],
  "measurements": [
    {"adapter": "ik", "problem_id": "...", "median_ns": 1234567}
  ]
}
```

## First Metal baseline schema

```json
{"schema_version": 1, "kernel": "fk_chain", "median_ns": 12345}
```

## Commands

```bash
cargo bench -p curobo-bench -- --save-baseline warm
cargo run -p curobo-bench --bin fetch-robometrics -- \
  --destination /tmp/robometrics-fetch
```

The benchmark exits 2 whenever a gate is `blocked` or `fail`. The report path is
printed on stdout and defaults to `rust/target/curobo-bench/report-<backend>-<mode>.json`.

## CI baseline comparison

`.github/workflows/rust-bench-baseline.yml` turns the report into a baseline
check on the fork (`Julianzz/curobo-rs`).

* **CPU job** runs on a GitHub-hosted runner with
  `CUROBO_BENCH_PORTABLE=0` (no Vulkan adapter there, so the portable gate stays
  `blocked` instead of aborting the run), then compares every workload median
  with the most recent *successful* run of the same workflow. The baseline is
  therefore measured on the same runner class, not on an unrelated machine. The
  first successful run only records a reference; the comparison is printed in
  the job summary and the report is kept as the `curobo-bench-report` artifact.
* **GPU job** is skipped unless the repository variables
  `CUROBO_GPU_BENCH_ENABLED=true` and `CUROBO_GPU_RUNNER_LABELS` (a JSON label
  array such as `["self-hosted","gpu-bench"]`) are set. It records the skip in
  the summary; it never looks like a pass.
* Missing fixtures (`baseline-rtx5090.json`, `metal-first.json`) are not
  created by this workflow, so `baseline_present`, `cuda_1_5x` and
  `metal_first_1_2x` stay `blocked` and are repeated in the comparison output.
* `workflow_dispatch` takes `samples`, `regression_threshold` and `reference`.
  Set `reference: true` for the first run after an **algorithm change** (for
  example the bounded L-BFGS-B rewrite): the old baseline measured a different
  algorithm, so a ratio against it is meaningless and the run would fail on a
  deliberate change. The reference run only records the new baseline; later
  runs compare against it normally.
* Compare
  reports locally with:

```bash
python3 rust/tools/compare_bench_reports.py old.json new.json --threshold 2.0
```

Failure conditions are a workload median above `baseline × threshold` or new
failing samples; a workload missing from either report is reported as
incomparable rather than counted as a pass.

## Nightly oracle

`rust/tools/oracle_nightly.sh` is the repeatable form of the manual A100 run:
it refuses (exit 3, exact reason) unless `torch.cuda.is_available()` is true and
`curobo` is importable from `--curobo-src`, then runs `probe_python.py` (timing)
and `parity_python_dump.py` (behaviour) with that interpreter, filing
`<impl>-<sha7>-<hw>-<backend>-<mode>.json` under `--out-dir` (default
`measured/`); the behaviour document goes under `parity/` next to it. Names come from `git rev-parse --short HEAD`, a device label
derived from the nvidia-smi/torch name plus the device index, and the document's
own `backend`/`mode`; no row, SHA, or host label is ever rewritten. It exits
non-zero when any probe does, and prints a summary of rows, failed samples, and
gate statuses. `--skip-parity` records only the timing document; asking for the behaviour
stage without a `parity_python_dump.py` next to the script is a configuration
error (exit 2), never a silent downgrade.

`.github/workflows/oracle-nightly.yml` runs it weekly and on dispatch, but only
when the repository variable `ORACLE_RUNNER_LABELS` is a JSON label array
(`ORACLE_PYTHON` / `ORACLE_CURobo_SRC` name the runner's interpreter and
checkout). Without that runner the `probe` job is skipped and the summary says
`ORACLE_BLOCKED` with the reason — a skipped job is never a pass. The workflow
uploads the produced JSON as the `oracle-documents` artifact, renders the table
with `render_bench_table.py`, refuses any `baseline-*.json`, and **commits
nothing**: a file reaches `measured/` only when a human moves it there from an
authorized run.

## Where measured results live

Cross-implementation runs are filed one per run under `measured/`, named
`<impl>-<sha7>-<hw>-<backend>-<mode>.json`; the convention, the superset
document (a normal `PerformanceReport` plus `implementation`,
`probe_repeat_policy`, `host_fingerprint`), and the draft-07 schema are
documented in `measured/README.md` and `measured/schema.json`. That directory
holds one measurement (`python-f492df2-a100-0-cuda-warm.json`); the behaviour
parity documents live under `parity/` (see `parity/README.md`). A file without
a real run must never be added.

## Measured cross-implementation comparison (2026-12)

The same 20-problem corpus is reported in two tables that answer two different
questions. **Algorithm quality** asks whether the two implementations solve the
same problems to the same endpoints; it is independent of hardware speed.
**Throughput** asks how long each call takes; it compares different algorithms
on different backends and can only be read as a trend.

### Algorithm quality (same inputs, not hardware speed)

Measured 2027-01-01 on `rust/fixtures/bench/parity/` (behaviour) and
`rust/fixtures/golden/oracle/` (component golden), A100-SXM4-80GB with
`curobo f492df22`, torch 2.7.1+cu126, warp 1.20.1. Differences are between
the two sides; tolerances are the committed contracts.

| metric | Rust CPU | Python CUDA A100 | difference / contract |
| --- | --- | --- | --- |
| FK tool pose (20 goal states) | — | — | `8.8e-8 m`, quaternion `1.2e-7` (`1e-3`) |
| FK + Jacobian + 65 spheres (5 fixed configs) | — | — | worst `1.8e-7`, tolerance `1e-5` |
| IK success | 20/20 | 20/20 | must agree |
| IK endpoint residual | ~`1e-7 m` / `0` | ~`1e-7 m` / `1.2e-3 rad` | diff `6.8e-7 m` / `1.22e-3 rad` (`5e-3` / `5e-2`) |
| planning success and endpoint | 20/20 | 20/20 | diff `2.16e-4 m` / `4.39e-4` (`5e-2` / `1e-1`) |
| trajopt success and endpoint | 20/20 | 20/20 | diff `2.16e-4 m` / `4.39e-4` (`1e-1` / `2e-1`) |

The residual and endpoint differences are the distance between two different
optimizers converging to the same goal, not bitwise equality; bitwise
trajectory parity remains blocked (see `rust/PARITY.md` §6 and §6.1).

### Throughput (medians in milliseconds; different algorithms)

Same robot (`franka.yml`), same 20-problem corpus, warm medians; `native_cpu` on
both Rust hosts, CUDA on the A100 host. The Python column is the SHA-matched
reference (`curobo f492df22`, torch 2.7.1+cu126, warp 1.20.1) on `cuda:0` of an
A100-SXM4-80GB with its default `use_cuda_graph=True`. Times are `median of
per-problem medians` in milliseconds; Rust workloads are the `curobo-bench`
adapters, the Python workloads the equivalent public calls.

Repetition counts and solver budgets are **not** stated here by hand: the
report written next to the numbers carries a `limits` block, and that block is
authoritative for the run that produced the table (defaults today:
`CUROBO_BENCH_SAMPLES=10` repetitions per problem, `ik_seeds = 16`,
`lbfgs_iterations = 32`, `initial_max_iters = 12`, `trajopt_finetune_iterations
= 6`). The Python probe did not repeat all workloads equally either: it used
`{warm: 3, fk: 30, ik: 10, plan: 8}` repetitions. Read a row's budget from the
`limits` block of the report it came from, not from this prose.

| workload | Rust CPU, x86 host | Rust CPU, M1 Max | Python CUDA, A100 |
| --- | --- | --- | --- |
| `fk` | 0.006 | 0.002 | 0.195 |
| `ik` | 1.774 | 0.627 | 2.397 |
| `collision` (1 cuboid scene) | 0.012 | 0.005 | not probed |
| `trajopt` | 0.143 | 0.081 | 12.667 |
| `plan_cspace` (= `planning`) | 0.245 | 0.136 | 10.961 |
| `plan_pose` | not probed | 1.50 * | 12.964 |
| `rrt` | not probed | not probed | 14.033 |
| `mpc` | 0.006 | 0.003 | not probed |
| `mapping` / `mapper` | 0.077 | 0.023 | 0.606 |

The Python column is now backed by a committed measured file:
`measured/python-f492df2-a100-0-cuda-warm.json` (curobo `f492df2`, torch
2.7.1+cu126, warp 1.20.1, `{warm:3, fk:30, ik:10, plan:8}`, 140 rows, 0 failed
samples). Regenerate or merge columns with
`python3 rust/tools/render_bench_table.py rust/fixtures/bench/measured/*.json
rust/target/curobo-bench/report-native_cpu-warm.json`.

`*` marks a local-only run: the `plan_pose` M1 Max figure is this repo's own
adapter executed on that host (added 2026-12, `CUROBO_BENCH_SAMPLES=10`). **The
producing report is not committed** — there is no `measured/` file for it, and
no other column was re-measured for that adapter — so it is not reproducible
evidence.

The Rust rows above are pasted by hand from `render_bench_table.py`, which
reads one report per host (the `measured/` convention, e.g.
`measured/report-native_cpu-warm-x86.json` plus
`measured/report-native_cpu-warm-m1max.json`) and prints each workload as the
median of its per-problem medians with the hardware id and gate statuses:

```bash
python3 rust/tools/render_bench_table.py \
  measured/report-native_cpu-warm-x86.json measured/report-native_cpu-warm-m1max.json
```

Interpretation, in the order it matters:

* **What each side actually runs.** `plan_cspace` in the Python reference is the
  production GPU pipeline: `num_seeds` batched seeds, a linear or graph seed fit,
  an optional pre-optimization seed evaluation through the metrics rollout, then
  `TrajOptSolver.solve_cspace` with the shipped YAML (`num_iters = 50`,
  `inner_iters = 25`, approx-Wolfe line search at three scales, history 26,
  `fixed_iters`), a five-group rollout cost (scene collision with sweep and speed
  metric at weight 1e5, self collision 1e4, c-space weights
  `[1e4, 1e4, 100, 50, 100]` plus velocity/acceleration/jerk/energy
  regularization, tool pose 1e6/1e5), B-spline controls with retiming, and host
  readback of `success`/`solve_time`/errors plus the interpolated plan. The Rust
  `TrajOptSolver::solve_cspace` is a deterministic relaxation: one linear control
  seed, then a loop that evaluates a three-group cost (c-space, tool pose, scene
  collision) and moves each interior control by `alpha = 0.1 * step / horizon`
  toward the goal - no batched seeds, no self-collision, no retiming, energy or
  jerk terms, no gradient-based path optimizer, and no host readback because
  `native_cpu` tensors already live in host memory. The `trajopt` and `planning`
  rows therefore compare *different algorithms*, not one algorithm on two
  machines; trajectory quality parity for the Rust relaxation is still
  unmeasured (Tier 2 remains `blocked`).
* A single planning request is launch-bound for the GPU reference: every call
  runs several Warp kernels plus a synchronize, so the Rust CPU reference answers
  faster on `fk`, `trajopt` and `plan_cspace` (38x, 62x, 44x on the same x86
  host). `ik` is close (1.17x) because its work is dominated by the optimizer,
  not by launch count.
* At batch scale the accelerated route wins. `portable_2x_cpu` on this host:
  32,768 self-collision states take 191.3 ms on `native_cpu` and 0.95 ms through
  `cubecl_wgpu` (200.6x), outputs equal to `max_abs_diff = 2.3e-10`; on the M1
  Max the same fixture is 52.1 ms vs 1.75 ms (29.8x). The capability probe
  confirms the route really ran on the GPU:
  `NVIDIA A100-SXM4-80GB (cubecl-wgpu, vulkan)`, `max_units_per_cube = 1024`,
  `max_shared_memory_bytes = 49152`, `subgroup = [32, 32]`.
* The comparison is not iteration-equal. The Rust bench defaults are listed
  above (`trajopt_finetune_iterations = 6`, not 25) and are recorded in each
  report's `limits` block, which is the authoritative statement of the budgets;
  the Python reference uses its shipped optimizer YAML, whose L-BFGS only
  accepts `num_iters` that are multiples of `inner_iters` (80 for IK, 25 for
  trajopt), so an equal-budget run is not expressible through the public
  arguments.
* A single request is host- and launch-bound, not arithmetic-bound. Measured on
  the same A100: an empty `add_` plus `synchronize` costs 60 us and one async
  launch 27 us; one `plan_cspace` issues **8,671** kernel events (profiled:
  ~1,261 device-to-device copies, 772 elementwise kernels, 344 reductions,
  168 FK-spheres kernels, 150 L-BFGS steps). With `use_cuda_graph=False` the
  eager path takes 310.5 ms; the captured route replays the same call in
  11.5 ms, and cuRobo's own `solve_time` for that call reads 0.004 ms, so the
  remaining wall time is host-side dispatch. Batch scaling makes the fixed cost
  visible on its own: IK takes 2.42 ms for 1 problem and 3.04 ms for 64.
* The Python reference has no usable CPU backend here (`q is not on cuda: cpu`),
  and the Rust port has no CUDA compute path, so this compares Rust-CPU against
  Python-CUDA. The `cuda_1_5x` and `baseline_present` gates stay `blocked`: there
  is still no RTX 5090 baseline fixture.
