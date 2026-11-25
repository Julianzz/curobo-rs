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

## MuJoCo replay example

The optional example at `examples/mujoco_replay.py` plans a short joint-space
grasp trajectory: `Robot.solve_ik` computes approach, grasp, and lift
waypoints against a table plus target box; `curobo_py.Planner` connects them
with collision-aware joint-space segments. The example builds a kinematic MJCF
from the Piper URDF and its collision STL meshes, writes each waypoint into
MuJoCo by named joint access, and compares the `link6` site against
`Robot.forward`.

Prerequisites: `mujoco` Python package and the built `curobo_py` extension in
the same environment. From the repository root:

```bash
uv pip install --index-url https://pypi.org/simple mujoco
env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/.venv PATH=$PWD/.venv/bin:$PATH \
  maturin develop -m rust/crates/curobo-py/Cargo.toml
.venv/bin/python rust/crates/curobo-py/examples/mujoco_replay.py
```

To open the MuJoCo viewer on macOS, run the same example with `mjpython` and
`--viewer`:

```bash
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_replay.py --viewer
```

Close the MuJoCo window to exit. The viewer requires `mjpython` on macOS;
plain `python` exits with an error after the numerical check.

The `--index-url` and `CONDA_PREFIX` workarounds are only needed when the
default package mirror or shell environment conflicts; otherwise use the
plain `uv pip install mujoco` and `maturin develop` commands above.

Expected acceptance output is `PASS`. The example prints stage-wise IK errors,
planned steps per segment, total waypoints, maximum position error, minimum
absolute quaternion dot product, and final MuJoCo/expected tool positions. The
reference run shows `6 joints`, `home->approach:29 approach->grasp:29
grasp->lift:29`, 158 total waypoints after joint-space densification,
`max_position_error_m < 2e-7`, and `min_abs_quaternion_dot > 0.999999`.

The MJCF is generated from the six active Piper joints plus the two prismatic
gripper joints (`joint7`/`joint8`) driven by position actuators. The arm is
kinematically prescribed; the box is a free-joint dynamic body on the table.
The grasp uses a downward tool orientation with `joint6` at zero, so the
fingers straddle the box along Y without the previous 90 degree wrist twist.
The wrist approaches and lifts at z=0.23 m and reaches z=0.14 m at grasp. The
box is 0.044 m wide and centred at y=0.00165 m. The fingers open to 0.055 m and
close toward 0.02 m; flat rubber fingertip pads contact the box sides and make
the contact easy to see. The closed gripper collision spheres are omitted from
`examples/piper.yml` so six-arm IK and planning can reach this pose.
When a URDF visual mesh is a `.dae`, the generator uses the collision STL and
its collision origin instead; applying the visual yaw to the collision mesh
would rotate the `link6` base plate twice and detach it from the fingers.
IK and planning still use the six arm joints and the `link6` tool frame. The
planned tool path is drawn as coloured capsules (approach orange, grasp red,
lift green), with a cyan sphere at the trajectory start and a magenta sphere on
top of the target box, connected by a thin line to the wrist grasp waypoint.
The box remains free and stationary on the table until both pads touch it at
`contact_step=87`; the lift starts at `first_lift_step=114` and the box reaches
about z=0.076 m. The lift is friction-only: there is no weld or grasp equality.
The box is light (density 100), the pad friction is high, and the table/box
contacts use `implicitfast` with stiff, well-damped contact parameters so the
box rests at z=0.0296 m instead of sinking through the table. `box_lifted` and
`box_z_before_contact` are printed as evidence. By default
it uses `examples/piper.yml`, the sibling `RoboTwin/assets/embodiments/piper`
URDF and meshes, the built-in Piper home configuration, and simple visual
table/box geometry matching the planner scene. Pass `--assets-root` and
`--urdf` when the Piper assets live elsewhere; `--joint-state` overrides the
built-in home with little-endian f32 positions for exactly the active joint
count. A planning failure, missing named joint/site, non-divisible trajectory,
or tolerance violation exits non-zero.

This example claims Tier 1 self-consistency only. It does not claim Python
cuRobo oracle parity or MuJoCo dynamic equivalence; those remain blocked under
gate G3.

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
