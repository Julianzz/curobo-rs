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
