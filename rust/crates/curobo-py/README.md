# curobo-py

Optional PyO3 bindings for the cuRobo Rust port. This crate is not a Python
runtime dependency of any core Rust crate: the default Cargo build has no
Python symbols, and `maturin` activates the `python` feature through
`[tool.maturin]` in this crate's `pyproject.toml`.

## Build and import

This crate is a mixed maturin project: the native extension is the
`curobo_py._native` module (built from `rust/crates/curobo-py/src`) and the
Python package in `rust/crates/curobo-py/python/curobo_py/` exposes the legacy
top-level API plus the module API. The package needs only `numpy>=2,<3` and
supports CPython 3.10 through 3.12 on macOS arm64 and Linux x86_64.

Create and activate a Python 3.10 to 3.12 virtual environment (for example
with `uv venv .venv-py`), then run these commands from the repository root:

```bash
maturin develop -m rust/crates/curobo-py/Cargo.toml
python -c "import curobo_py; print(curobo_py.version())"
python -c "import curobo_py._native"
python -c "from curobo_py.content import list_available_robots; assert 'franka' in list_available_robots()"
```

Run the API contract and migration checks with:

```bash
python rust/crates/curobo-py/tests/api_contract.py
python rust/crates/curobo-py/tests/test_migration.py
```

See the [curobo_py API guide](../../../docs/guides/rust_python_api.rst) for
per-module alignment status, known differences, and migration steps, and the
[API gap matrix](docs/api_gap_matrix.md) for the per-symbol triage counts.

Building this crate with Cargo alone (`cargo build -p curobo-py`, the workspace
default) produces a shared library with no Python module initializer. Importing
that library as `curobo_py._native` raises `ImportError` (`PyInit__native` is
missing); use `maturin` for a Python extension or pass `--features python` to
Cargo.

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
the contact easy to see. The planner uses `examples/piper_fingers.yml`, which adds a 4 mm fingertip
collision sphere for each finger while keeping the finger joints locked; the
approach is planned against the box, while the grasp/lift segments use a free
scene to allow the fingertips to contact it.
When a URDF visual mesh is a `.dae`, the generator uses the collision STL and
its collision origin instead; applying the visual yaw to the collision mesh
would rotate the `link6` base plate twice and detach it from the fingers.
IK and planning still use the six arm joints and the `link6` tool frame. The
planned tool path is drawn as coloured capsules (approach orange, grasp red,
lift green), with a cyan sphere at the trajectory start and a magenta sphere on
top of the target box, connected by a thin line to the wrist grasp waypoint.
The box remains free and stationary on the table until both pads touch it at
`contact_step=90`; the lift starts at `first_lift_step=114` and the box reaches
about z=0.076 m. The lift is friction-only: there is no weld or grasp equality.
The pad backs are placed at local z=0.001 so the 6 mm pads sit on the finger
STL inner faces instead of floating about 5 mm away.
The box is light (density 100), the pad friction is high, and the table/box
contacts use `implicitfast` with stiff, well-damped contact parameters so the
box rests at z=0.0296 m instead of sinking through the table. `box_lifted` and
`box_z_before_contact` are printed as evidence. By default
it uses `examples/piper_fingers.yml`, the sibling `RoboTwin/assets/embodiments/piper`
URDF and meshes, the built-in Piper home configuration, and simple visual
table/box geometry matching the planner scene. Pass `--assets-root` and
`--urdf` when the Piper assets live elsewhere; `--joint-state` overrides the
built-in home with little-endian f32 positions for exactly the active joint
count. A planning failure, missing named joint/site, non-divisible trajectory,
or tolerance violation exits non-zero.

This example claims Tier 1 self-consistency only. It does not claim Python
cuRobo oracle parity or MuJoCo dynamic equivalence; those remain blocked under
gate G3.

## MuJoCo stacking example

The optional example at `examples/mujoco_stack.py` stacks three boxes. The
bottom box is the target at `y=-0.08`; the middle box starts at `y=+0.08` and
the top box at `y=+0.16`. Two pick-and-place cycles move the middle box onto
the bottom box, then the top box onto the middle box. `Robot.solve_ik` produces
approach, grasp, lift, transfer, place, and retreat waypoints for each cycle;
`curobo_py.Planner.plan_cspace` connects 13 segments (12 cycle segments plus the
return home). Between cycles the example replaces the planner and IK scene so
the already-placed middle box is an obstacle at its stacked pose. The example
prints each planned segment, the densified waypoint count, the exact IK error,
and all three final box poses.

```bash
.venv/bin/python rust/crates/curobo-py/examples/mujoco_stack.py
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_stack.py --viewer
```

Expected acceptance output is `PASS`; the reference run reports 13 planned
segments, 1582 waypoints, `contact_step_mid=91`, `first_lift_mid=189`,
`contact_step_top=843`, `first_lift_top=937`,
`mid_box_final=[0.346917, -0.079949, 0.059999]`,
`top_box_final=[0.344564, -0.079992, 0.099999]`, and
`base_box_final=[0.34002, -0.079951, 0.02]`. The two carried boxes end at
`stack_mid_z=0.06` and `stack_top_z=0.10` (`stacked=True`), and the bottom box
stays in place. Arm tracking is `max_position_error_m=0.00323` with
`min_abs_quaternion_dot=0.99998`.

The planner uses the table plus all three boxes as collision obstacles. The
MuJoCo replay is now dynamic: six joint position actuators (`kp=2000`, `kv=100`,
force limit 1500 N) track the cuRobo joint trajectory, and the two finger
actuators have a 10 N force limit. The stack uses flat 24 x 40 x 4 mm compliant
rubber pads, 46 g boxes (density 600), and pad/box friction 1.0 with soft pad
contact (`solref=0.01`, `solimp=0.9 0.95 0.001`). Transport is **pure friction**:
there is no weld, equality, or attach constraint. The single-block
`mujoco_replay.py` example remains independently friction-only.

## MuJoCo pyramid example

The optional example at `examples/mujoco_pyramid.py` builds a six-box 3-2-1
pyramid. The bottom layer is pre-placed at `y=-0.05, 0, +0.05`; three carry
cycles move the second-layer boxes from `y=-0.12` and `y=+0.12`, then the top
box from `y=+0.20`, onto the stack. Every cycle plans six cspace segments and
returns to the home configuration before the next pick, so the arm never sweeps
low across an already-placed box. The example updates both the IK and planner
scenes after each placement, making the placed boxes obstacles for the next
cycle.

```bash
.venv/bin/python rust/crates/curobo-py/examples/mujoco_pyramid.py
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_pyramid.py --viewer
```

The reference run reports `planned_segments=21`, `waypoints=1775`,
`contact_step_mid_left=89`, `first_lift_mid_left=183`,
`contact_step_mid_right=574`, `first_lift_mid_right=667`,
`contact_step_top=1078`, `first_lift_top=1175`, and final box positions
`mid_left=[0.340638, -0.027762, 0.06]`,
`mid_right=[0.340153, 0.027202, 0.06]`, and
`top=[0.33633, -0.000115, 0.099997]`. The three base boxes remain within the
12 mm acceptance band, and the run prints `placed=True`, `base_stayed=True`,
`lifted=True`, and `grasp_mode=friction-only`. Arm tracking is
`max_position_error_m=0.0032` with `min_abs_quaternion_dot=0.999986`.

The pyramid uses the same dynamic arm, flat compliant pads, 46 g boxes, friction
1.0, and 10 N finger force limit as the three-box example. Its grasp orientation
turns the parallel jaws 90 degrees in the horizontal plane, so the fingers
close along X, not Y; that keeps them clear of the adjacent second-layer box
while placing the next block. Pass `--trace` to print stage-wise tracking error
and active box coordinates. This is still a Tier 1 self-consistency example,
not Python-oracle or sim-to-real parity.

## MuJoCo cup rack example

The optional example at `examples/mujoco_cup_rack.py` picks a cup from the table
and hangs it on a rack. The cup is a small cylinder with a side U-shaped handle;
the rack is a base, a vertical post, and a horizontal peg. The robot grasps the
cup body, lifts it beside the rack, moves it along the peg axis so the handle
opening surrounds the peg, then releases it. The cup then hangs from the peg by
its handle, with no weld, equality, or attach constraint.

```bash
.venv/bin/python rust/crates/curobo-py/examples/mujoco_cup_rack.py
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_cup_rack.py --viewer
```

The reference run reports `planned_segments=7`, `waypoints=686`,
`contact_step=78`, `first_lift_step=173`, `cup_final=[0.372197, 0.022266,
0.070243]`, `max_cup_z=0.111416`, `handle_on_peg=True`, `cup_on_table=False`,
`cup_hanging=True`, and `grasp_mode=friction-only`. Arm tracking is
`max_position_error_m=0.00268` with `min_abs_quaternion_dot=0.999981`.

The cup body is a 24 mm-radius, 80 mm-tall cylinder with a widened U-shaped
handle. The rack post is 240 mm tall and the horizontal peg is 180 mm long at
`x=0.376`, `z=0.11`; the cup is inserted along the peg axis after being aligned
at the same height. The cup source is
`(0.30, -0.10, 0.04)` and the commanded hanging pose is `(0.34, 0, 0.12)`.
`cup_on_table=False` distinguishes a real hanging result from a cup that merely
fell beside the rack. Pass `--trace` for stage-wise cup coordinates and
`--snapshot out.ppm` to render the settled scene. This is a Tier 1
self-consistency example, not Python-oracle or sim-to-real parity.

## MuJoCo portable bottle pour example

The optional example at `examples/mujoco_pour.py` uses the Piper arm to grasp a
dynamic portable bottle, lift it upright above a cup, tilt it 25 degrees, and
pour. The cup has a static bottom and wall segments; the bottle remains a free
body held by the gripper through the pour. The bottle has a cylindrical body, a
shoulder, a neck, and a screw cap, with no spout and no handle. The approach
segment plans against a bottle-body cuboid so the arm cannot cut through the
bottle; the grasp segment switches to a free-scene planner so the pads can
contact the mid-body. This example defaults to `examples/piper_fingers.yml`,
which adds a 4 mm fingertip collision sphere for `link7`/`link8` while keeping
`joint7`/`joint8` locked. All MuJoCo examples now default to this config;
`examples/piper.yml` remains as the legacy six-link planner model for
comparison. The current no-aid side run reports 11 planned segments, 1068
waypoints, a pad contact at `contact_step=113`, but `kettle_lifted=False` and
`FAIL`: the stock pads touch the bottle but the bottle slips during the wrist
rotation, so it does not pour. This is the physical limitation the removed
side pads and soft constraint were compensating for.

The grab is a 45-degree side grasp (平拿): the gripper approaches from the side
and its jaws close perpendicular to the upright bottle, then the bottle is
lifted upright and only tilts during the pour. At the source pose the bottle
centre is `(0.26, 0, 0.06)`; the side grasp target is
`(0.26, -0.078, 0.138)`. At the cup the corresponding tool target is
`(0.30, 0.06, 0.21)`. Only the stock fingertip pads are used; there are no
dedicated side-grasp pads and no weld/equality constraint.

A true 90-degree side grasp at table height is not reachable with the Piper
joint limits: joint2 is limited to `[0, 3.14]` and the side-grasp IK/planner
fails. The accepted 45-degree side variant is the runnable configuration.

```bash
.venv/bin/python rust/crates/curobo-py/examples/mujoco_pour.py
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_pour.py --viewer
```

The water is a **kinematic visual stream**, not an SPH or fluid solve: particles
are spawned at the bottle mouth during the pour and settled into the cup at the
end for visualization and count. The bottle, arm, gripper, cup geometry, and
table remain in the MuJoCo scene. The bottle is dynamic; there is no weld or
equality attaching it to the gripper. The example uses the stock fingertip pads
rather than full finger collision meshes. The final bottle position is
`[0.234721, 0.080261, 0.060387]`, resting on the table; because the side grasp
slips, the water is not physically poured in this no-aid version. Arm tracking
is `max_position_error_m=0.00166` and `min_abs_quaternion_dot=0.999989`. Pass
`--snapshot out.ppm` for the settled scene or `--trace` for the water count and
coordinates. This is a Tier 1
self-consistency prototype, not a fluid or sim-to-real validation.

## MuJoCo block push example

The optional example at `examples/mujoco_push.py` pushes a 44 mm block from
`(0.34, -0.12)` to the marked target `(0.40, 0.05)` on the table. It uses
`examples/piper_fingers.yml`, so the fingertip collision spheres participate in
the approach/planning; the push contact itself is executed in the free scene. The approach
and pre-push segments are planned against a block cuboid; the push segment uses
a free planner scene and a closed gripper to make contact and move the block.
There is no weld or attachment.

```bash
.venv/bin/python rust/crates/curobo-py/examples/mujoco_push.py
.venv/bin/mjpython rust/crates/curobo-py/examples/mujoco_push.py --viewer
```

The reference run reports 4 planned segments, 219 waypoints,
`box_final=[0.410009, 0.068441, 0.019998]`, `target_error_m=0.02098`,
`max_position_error_m=0.01268`, `min_abs_quaternion_dot=0.999855`, and `PASS`.
Pass `--snapshot out.ppm` for the settled scene.

This example enables MuJoCo collision meshes for the two finger links via
`build_mjcf(collision_meshes=True, collision_mesh_links=("link7", "link8"))`.
The collision geoms use the URDF collision STL, while the visual geoms remain
non-colliding; adjacent parent/child body pairs and `link7`/`link8` are excluded
from each other to avoid joint self-contact. The other examples keep the
default visual-only mesh behavior, because full-arm mesh collision made the
old plans numerically unstable; the planner still uses the 4 mm fingertip
spheres from `piper_fingers.yml`.

### Friction grasp implementation

A standalone visual walkthrough is at
[`docs/friction-grasp.html`](docs/friction-grasp.html).

The three-box example is a dynamic, pure-friction replay. cuRobo produces the
joint-space reference; MuJoCo integrates the arm, gripper, boxes, and contacts.
There is no weld, equality, or attach constraint in this example.

**Planning.** Each cycle solves IK for approach, grasp, lift, transfer, place,
and retreat, then connects the poses with `Planner.plan_cspace`. The two cycles
share one planner; between cycles `Robot.update_scene` and
`Planner.update_scene` replace the world so the already-placed middle box is an
obstacle at its stacked pose. The reference run has 13 planned segments and
1582 densified waypoints.

**Dynamic arm.** `build_mjcf(arm_actuators=True)` adds one position actuator per
arm joint. `step_actuated` writes `data.ctrl` for those actuators and calls
`mj_step`; it never writes `qpos/qvel` directly. The arm therefore has finite
stiffness, gravity, inertia, and tracking error. The reference run tracks the
planned tool pose to 3.23 mm with a minimum quaternion dot product of 0.99998.

**Gripper and contact.** The finger actuators use `kp=1000` with a 10 N force
limit. The closing target ramps down by 2 mm per row, stops 4 mm past first
contact, and is held through lift, transfer, and place; it opens only in the
release rows. `grasp_contact` requires both `link7_pad` and `link8_pad` to
touch the active box before the grasp is latched. The reference contact/lift
indices are `91/189` for the middle box and `843/937` for the top box.

**Contact parameters.**

| Component | Value |
| --- | --- |
| Pad geometry | flat 24 x 40 x 4 mm, local `z=0.001`, one per finger |
| Pad material | `friction=1.0`, `solref=0.01`, `solimp=0.9 0.95 0.001` |
| Box material | density 600 (~46 g/box), `friction=1.0` |
| Table | `friction=0.8` |
| Arm actuators | `kp=2000`, `kv=100`, force limit 1500 N |
| Finger actuators | `kp=1000`, force limit 10 N |

**Why the grasp holds.** The pads close on the two vertical box faces. The
finger position error produces a normal force, and the friction cone satisfies
`f_max = mu * N`. With `mu=1`, `N` in the few-newton range, and a box weight of
about 0.46 N, the vertical friction margin is roughly an order of magnitude.
The soft pad contact and the slow lift/transfer steps (0.005 and 0.002 joint
increments) keep the contact manifold from being lost during acceleration.

**What was replaced.** The earlier kinematic replay wrote joint `qpos/qvel`
directly, which made the arm effectively infinitely stiff and produced
unrealistic contact impulses. The earlier demo also used a contact-gated weld,
which is not a friction grasp. Capsule and sphere pad shapes remain available
through `build_mjcf(pad_shape=...)`, but the stack default is the flat compliant
pad because it matches the real Piper finger geometry and avoids the capsule
end-cap pressing on the box top.

**Realism limits.** The pad dimensions, stiffness, friction, box density, and
actuator gains are plausible engineering values, not measurements from the
physical cell. There is no sensor noise, communication delay, pad wear, or
perception error in this example. It demonstrates a friction grasp in this
dynamic model; it is not a claim of sim-to-real equivalence. Tier 1
self-consistency only; Python-oracle parity and MuJoCo dynamic equivalence
remain blocked under G3.

## Interactive Piper control page

The optional example at `examples/piper_control.py` serves a browser control
page for the Piper arm. The page shows a server-rendered MuJoCo view and lets
the operator choose a tool target pose with the mouse. Each target change runs
`Robot.solve_ik` and `Planner.plan_cspace` against the table and pillars; the
resulting tool path is drawn as cyan dots, and the planned joint trajectory can
be replayed in the view.

```bash
.venv-py/bin/python rust/crates/curobo-py/examples/piper_control.py --open
```

The page is served at `http://127.0.0.1:8765/` (the `--open` flag launches the
default browser). Mouse controls:

| Input | Action |
| --- | --- |
| Left drag | Drag the target on the current horizontal work plane |
| Click / drag a pillar | Select a cylindrical obstacle, drag it on the tabletop |
| Right drag | Orbit the camera |
| Shift + right drag | Change the tool yaw and forward tilt |
| Shift + wheel | Raise or lower the work plane |
| Wheel | Zoom the camera |
| Space / Escape | Execute the plan / stop |

The HUD also exposes height, pitch, yaw sliders, three orientation presets
(down, 45 degrees, horizontal), a render-resolution selector, the selected
obstacle, the IK and planning status, and buttons to plan, execute, stop,
return to the built-in home configuration, or reset the view. Button labels and
status text are in Chinese. The target, camera, and obstacle positions update
continuously while dragging. Selected obstacles turn yellow, and moving one
rebuilds the planner scene and replans the current target.

The scene contains three cylindrical pillars on the tabletop. Each pillar is
rendered as a cylinder and modeled in cuRobo as a cuboid with a square
footprint equal to the cylinder diameter, so the collision model is slightly
conservative. Pillars and the work plane are kinematic; the page still replays
the planned joint path without simulating contacts.

The control page uses `examples/piper_gripper_center.yml`, which adds a fixed
`gripper_center` link 0.11 m along `link6` +Z (the midpoint between the two
finger pads) and makes it the tool frame. Target poses and the drawn tool path
therefore refer to the gripper center rather than the wrist flange. The plane
defaults to `z=0.10 m`; with a straight-down tool orientation the wrist sits
0.11 m above the target, so low targets are reachable and pitching the tool
extends the workspace upward. The other MuJoCo examples still use
`piper_fingers.yml` with the `link6` tool frame.

Frames are rendered offscreen as PNG images and streamed over HTTP; no CUDA,
browser GPU, or additional Python packages are required beyond `numpy`,
`mujoco`, and the built `curobo_py` extension. The stream targets 24 fps at the
default 720 x 480 size, and the page can switch the render size to 960 x 640 or
1200 x 800 at runtime. Start with another size via `--width 960 --height 640`;
sizes are limited to 1200 x 800. The replay is kinematic: the page writes planned
joint positions into MuJoCo and does not simulate contacts, so it previews the
planner result rather than validating it physically. The planner scene contains
the table and the three pillars; extend `_collision_scene()` to plan around more
geometry.

Options: `--host`, `--port`, `--open`, `--width`, `--height`, `--assets-root`,
`--urdf`, and `--robot-yaml` (defaults to `piper_gripper_center.yml`).

## API

The legacy top-level list API stays available:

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

The module API mirrors the public `curobo` layout. Import `curobo_py.<module>`
for the matching classes, configs, and helpers, and `curobo_py.content` for the
eight bundled configuration helpers. `curobo_py.__version__` is the wheel
version (0.1.0). `DeviceCfg` defaults to CPU and NumPy float32, autograd is not
supported, and CUDA behavior stays stage 6 work under gate G3. The optional
`curobo` shim under `shim/` is a separate distribution that forwards imports to
`curobo_py` and is mutually exclusive with `nvidia-curobo`.

Invalid joint counts, non-finite values, bad tool frames, malformed obstacles,
and solver errors are raised as Python `ValueError` with the Rust error text.
No internal GPU or CubeCL types are re-exported.

## Parity status

API alignment is checked by the contract test and the per-module gap matrix.
Python cuRobo oracle parity for IK and planning requires CUDA, torch, and
regenerated golden fixtures on a matched-SHA host. That environment is
unavailable here, so stage 6 and gate G3 remain blocked. The smoke script and
migration flows verify self-consistency only: FK at a known configuration
supplies the IK target; they do not claim Python-oracle equality.
