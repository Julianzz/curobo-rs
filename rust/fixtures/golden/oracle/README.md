# Oracle component fixtures

Tensors exported from the **real upstream Python cuRobo CUDA runtime** for
fixed inputs, compared against the Rust CPU pass by a committed test. This is
the primary evidence for "the same algorithm on the same model", as opposed to
end-to-end trajectories (whose optimizers legitimately differ) or millisecond
tables (which compare different algorithms and backends).

## `franka_kinematics.json`

- **Producer**: `rust/tools/export_oracle_components.py`, run on an authorized
  CUDA host with `curobo` importable (`PYTHONPATH` pointing at the checkout).
- **What it records** (per fixed configuration): tool pose,
  tool Jacobian (`[1, 1, tools, 6, dof]`, linear xyz before angular xyz), and
  collision spheres (`[1, 1, 65, 4]`, `x y z r`). The last four Franka sphere
  slots carry `r = -100` in the upstream buffer and the Rust model reproduces
  them.
- **Consumer**:
  `rust/crates/curobo-kinematics/tests/oracle_components.rs`
  (`cargo test -p curobo-kinematics --test oracle_components`). It asserts the
  joint order, tool frames, dof and sphere count, then compares each component
  element-wise; quaternions compare up to sign.
- **Tolerance** (`tolerance` in the document): `1e-5` absolute per component,
  written by the exporter and read by the test — a cross-backend float32
  contract, not a fit to the observed error.
- **Observed worst errors** at `96b6cbf`+this fixture (A100 CUDA f32 vs Rust
  CPU f32): position `5.96e-8`, quaternion `1.19e-7`, Jacobian `1.84e-7`,
  sphere `1.19e-7` — float32 roundoff, ~50× inside the recorded tolerance.
- **Provenance**: `torch 2.7.1+cu126`, `warp 1.20.1`, `curobo`
  `v0.8.0-no-tag` from the pinned `f492df22` source tree (the tree carries no
  git metadata, so `curobo_sha` is recorded as `unknown` rather than guessed).
- **Not exported**: `robot_com`. The Rust `KinematicsState` has no
  `robot_com` field, so there is nothing to assert; this is recorded in the
  document's `notes`.

## Regenerate

```bash
# on the CUDA host, from a curobo checkout
PYTHONPATH=/path/to/curobo python rust/tools/export_oracle_components.py \
    --out franka_kinematics.json --device cuda:0
```

The exporter exits `3` without writing a file when `torch`, CUDA, the device or
`curobo` are unavailable, so a host without a GPU can never produce a fixture.
The document carries `q` and `joint_names` verbatim, so the Rust side does not
need the Python runtime to rerun the comparison.
