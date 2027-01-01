# `measured/` — cross-implementation benchmark results

One file per real run. Nothing in this directory may be hand-written, averaged,
interpolated, or invented: a file here is only ever the stdout/JSON of an
actual run on an actual host.

## File naming

```
<implementation>-<sha7>-<hw>-<backend>-<mode>.json
```

| part | meaning | example |
| --- | --- | --- |
| `<implementation>` | `rust` or `python` | `rust` |
| `<sha7>` | first 7 characters of the measured revision's `git rev-parse HEAD` | `f492df2` |
| `<hw>` | short host label, from `CUROBO_HOST_HW` / `CUROBO_BENCH_HARDWARE_ID` | `a100-0`, `m1max` |
| `<backend>` | the report's `backend` value | `native_cpu`, `cubecl_cuda` |
| `<mode>` | the report's `mode` value | `warm`, `cold` |

Examples: `rust-f492df2-m1max-native_cpu-warm.json`,
`python-f492df2-a100-0-cubecl_cuda-warm.json`.

## How a new file arrives

A file gets here only by being copied from the JSON a real authorized run wrote
— the nightly oracle uploads it as the `oracle-documents` artifact and CI
commits nothing — and it is then never edited, averaged, or renamed to a SHA it
was not measured at.

## Content: a `PerformanceReport` superset

The document is the ordinary `cargo bench -p curobo-bench` report
(`crates/curobo-bench/src/report/types.rs`, `PerformanceReport`) plus three
keys that only a cross-implementation run can fill:

```json
{
  "schema_version": 1,
  "...": "every PerformanceReport key: status, hardware_id, hardware_evidence, backend, mode, cold, graph_policy, adapters, limits, corpus_source, input_checksums, measurements, portable, portable_legacy, exclusions, gates, failure",
  "implementation": "python",
  "probe_repeat_policy": {"warm": 3, "fk": 30, "ik": 10, "plan": 8},
  "host_fingerprint": {
    "gpu": "NVIDIA A100-SXM4-80GB",
    "driver": "CUDA Toolkit 13.4, Driver 13.2",
    "cpus": "x86_64",
    "os": "Linux"
  }
}
```

* `implementation` is `"rust"` or `"python"` and must match the file name.
* `probe_repeat_policy` records how many times each **workload** was repeated.
  It is an object of `workload -> repetitions` (`warm`, `fk`, `ik`, `plan`, ...),
  so it can express the Python probe's unequal policy instead of pretending
  every workload ran equally often. Keys are workloads, never adapter names:
  adapters share a budget through a fixed map (`fk -> fk`, `ik -> ik`,
  `planning`/`plan_pose`/`trajopt -> plan`, `mapper`/`mpc`/`mapping`/`collision`
  and any other CPU work -> `warm`), and an adapter outside that map falls back
  to its own name so an unusual producer still yields a meaningful policy.
  Both producers emit this namespace: `probe_python.py` uses
  `ADAPTER_WORKLOAD`, `bench_reproduce.py` derives the policy from each row's
  adapter through the same map.
* `host_fingerprint` has `gpu`, `driver`, `cpus`, and `os`, all strings; extra
  keys are allowed.

`measured/schema.json` is a draft-07 schema for this shape. Extra keys are
ignored by readers: `BaselineContract`
(`crates/curobo-bench/src/report/types.rs`) reads only `schema_version`,
`hardware_id`, `backend`, `graph_policy`, `input_checksums`, and
`measurements[].{adapter,problem_id,median_ns}`, so a superset file is still
valid baseline material and the three probe keys never leak into gate
decisions.

## Producers

Rust, from the repository root (writes the file and prints the workload table):

```bash
python3 rust/tools/bench_reproduce.py --hw m1max --backend cpu --mode warm \
  --samples 10 --portable 0
```

The underlying single step, when you want to name the output yourself:

```bash
CUROBO_BENCH_BACKEND=cpu CUROBO_BENCH_MODE=warm CUROBO_BENCH_SAMPLES=10 \
CUROBO_BENCH_PORTABLE=0 CUROBO_BENCH_HARDWARE_ID=m1max \
CUROBO_BENCH_REPORT=/tmp/report-native_cpu-warm.json \
  cargo bench -p curobo-bench -- --test
```

Python, on the authorized CUDA host only:

```bash
python3 rust/tools/probe_python.py --out measured/python-f492df2-a100-0-cubecl_cuda-warm.json \
  --device cuda:0 --repeats-json '{"warm": 3, "fk": 30, "ik": 10, "plan": 8}'
```

`probe_python.py` exits 3 with a message instead of writing a file when
`torch.cuda.is_available()` is false, when the pinned `curobo` package is not
importable, or when the requested device is absent. A missing file is the
correct outcome on a host that cannot produce the numbers.

Consumers: `rust/tools/render_bench_table.py` (accepts this directory and
prints one column per file) and `rust/tools/compare_bench_reports.py`.

## Contents

`python-f492df2-a100-0-cuda-warm.json` — the Python reference, measured on
`cuda:0` of an `NVIDIA A100-SXM4-80GB` with curobo `f492df22`, torch
2.7.1+cu126 and warp 1.20.1, repeat policy `{warm:3, fk:30, ik:10, plan:8}`.
140 rows, 0 failed samples, all seven suites (`fk`, `ik`, `mapper`, `planning`,
`plan_pose`, `rrt`, `trajopt`). It is a timing document: no trajectory outputs
were compared, so numeric parity remains a separate, still-blocked claim.

The RTX 5090 and Metal baselines remain absent; a fabricated file would be
indistinguishable from a measured one in every later comparison.
