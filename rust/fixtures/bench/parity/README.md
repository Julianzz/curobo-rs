# Behaviour parity: Rust CPU vs Python CUDA

Both documents are the output of the parity probes on the same 20-problem
corpus (`rust/fixtures/bench/corpus-subset-20.json`, Franka, tool frame
`panda_hand`) and speak the identical JSON contract:

| file | producer | host |
| --- | --- | --- |
| `rust-parity-20.json` | `cargo run -p curobo-bench --bin parity_dump -- --out ...` | this repo, `native_cpu` |
| `python-f492df2-a100-0-cuda.json` | `python rust/tools/parity_python_dump.py --device cuda:0 --out ...` | A100-SXM4-80GB, `curobo f492df22`, torch 2.7.1+cu126, warp 1.20.1, `use_cuda_graph=True` |
| `comparison.md` | `python rust/tools/compare_parity.py RUST PYTHON --summary comparison.md` | — |

What is recorded per problem: the FK tool pose of the goal, the IK success and
its endpoint residual (position in metres, rotation in radians) to the
requested tool pose, and the FK tool pose at the end of the planned and
optimized trajectories. `null` means the solve failed on that side.

## Result (2027-01-01)

Success flags agree on all 20 problems for all three solvers (20/20 IK,
20/20 planning, 20/20 trajopt on both sides). Worst differences against the
explicit tolerances in `rust/tools/compare_parity.py`:

| check | worst | tolerance | verdict |
| --- | --- | --- | --- |
| fk position | 8.76e-08 m | 1e-3 | ok |
| fk quaternion | 1.19e-07 | 1e-3 | ok |
| ik residual position | 6.81e-07 m | 5e-3 | ok |
| ik residual rotation | 1.22e-03 rad | 5e-2 | ok |
| planning endpoint position | 2.16e-04 m | 5e-2 | ok |
| planning endpoint quaternion | 4.39e-04 | 1e-1 | ok |
| trajopt endpoint position | 2.16e-04 m | 1e-1 | ok |
| trajopt endpoint quaternion | 4.39e-04 | 2e-1 | ok |

Reading: the kinematics agreement is float32 roundoff; the trajectory
endpoints agree to ~0.2 mm / 0.0004 in quaternion component, which is the
distance between two different optimizers (L-BFGS-B vs multi-stage L-BFGS)
converging to the same goal, not bitwise equality. Both sides record the same
endpoint for planning and trajopt on every problem because the planner was
configured to always run trajopt.

## Regenerate

```bash
# Rust side (this repo)
cargo run -p curobo-bench --bin parity_dump -- --out rust-parity-20.json
# Python side on an authorized CUDA host with a curobo checkout
PYTHONPATH=/path/to/curobo python rust/tools/parity_python_dump.py \
    --device cuda:0 --corpus rust/fixtures/bench/corpus-subset-20.json \
    --out python-f492df2-a100-0-cuda.json
# compare (exit 0 within tolerance, 1 outside, 2 usage/schema)
python3 rust/tools/compare_parity.py rust-parity-20.json \
    python-f492df2-a100-0-cuda.json --summary comparison.md
```

`rust/tools/oracle_nightly.sh` runs both probes on an authorized CUDA host and
files the Python document under `measured/../parity/` (see
`rust/fixtures/bench/README.md`, "Nightly oracle"). A probe exits 3 without
writing a file when CUDA or `curobo` is unavailable, so a host without a GPU
can never fabricate a document.
