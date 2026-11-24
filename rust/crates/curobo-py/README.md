# curobo-py

Optional PyO3 bindings for the cuRobo Rust port. This crate is not a Python
runtime dependency of any core Rust crate: the default Cargo build has no
Python symbols, and `maturin` activates the `python` feature through
`[tool.maturin]` in this crate's `pyproject.toml`.

## Build and import

```bash
uv venv .venv-py
source .venv-py/bin/activate
maturin develop -m rust/crates/curobo-py/Cargo.toml
python -c "import curobo_py; print(curobo_py.version())"
```

Building this crate with Cargo alone (`cargo build -p curobo-py`, the workspace
default) produces a shared library with no Python module initializer. Importing
that library as `curobo_py` raises `ImportError`; use `maturin` for a Python
extension or pass `--features python` to Cargo.

## API

- `Robot(robot_yaml, assets_root)` loads one robot model and constructs one IK
  solver. `joint_names`, `tool_frames`, `forward(joint_positions)`,
  `solve_ik(frame, pose, seed=None)`, and `update_scene(scene)` operate on that
  instance. Construct it once and reuse it.
- `forward` returns `{tool_frame: [x, y, z, qw, qx, qy, qz]}` in the configured
  robot base frame. Quaternions are `wxyz`. All numerical lists are converted to
  32-bit floats at the boundary.
- `solve_ik` returns an `IkSolution` with `success`, `positions`, `joint_names`,
  `position_error` (meters), and `rotation_error` (radians).
- `Scene()` accumulates collision obstacles with `add_cuboid(name, pose,
  dimensions)` and `add_sphere(name, pose, radius)`. Pass it to
  `Robot.update_scene` or `Planner(robot, scene)`; the whole world is replaced.
- `Planner(robot, scene=None)` constructs one motion planner. Use
  `update_scene(scene)` to replace its world after construction without rebuilding
  it. `plan_cspace(start, goal)` returns a `PlannerSolution` with `success`,
  `status`, `positions`, and `joint_names`. Construct one planner per compatible
  robot/task configuration and reuse it.
- `Mapper(grid_shape)` exposes `integrated_frames`, `compute_esdf`, `checkpoint`,
  `restore`, and `reset` for map lifecycle migration.
- `version()` returns the crate version.

Invalid joint counts, non-finite values, bad tool frames, malformed obstacles,
and solver errors are raised as Python `ValueError` with the Rust error text.
No internal GPU or CubeCL types are re-exported.

## Parity status

Python cuRobo oracle parity for IK and planning requires CUDA, torch, and
regenerated golden fixtures. That environment is unavailable here, so gate G3
remains blocked. The smoke script verifies self-consistency only: FK at a known
configuration supplies the IK target; it does not claim Python-oracle equality.
