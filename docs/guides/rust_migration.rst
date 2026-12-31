Rust migration
==============

The Rust port is a separate implementation of the cuRobo motion stack. It is
not a wrapper around the Python package or the C++ runtime. The examples under
``rust/crates/curobo-cli`` use Rust crates only. They take parameters from the
committed fixture artifact and check the artifact index, manifests, checksums,
and tensor shapes before use.

This guide describes the public surface that is present today. Tasks that are
still open are listed under `Known gaps`_ and are not part of this contract.

For the Python-facing ``curobo_py`` package, including per-module API alignment
status, known differences, and migration steps from ``curobo`` or the C++
runtime, see :doc:`rust_python_api`.

Python to Rust mapping
----------------------

.. list-table::
   :widths: 34 36 30
   :header-rows: 1

   * - Python entry point
     - Rust crate and type
     - Runnable example
   * - ``Kinematics``
     - ``curobo_kinematics::Kinematics``
     - ``fk``
   * - ``InverseKinematics.solve_pose()``
     - ``curobo_solver::IkSolver::solve_pose``
     - ``ik``
   * - ``Scene`` and scene collision costs
     - ``curobo_collision::Scene``,
       ``curobo_collision::SceneCollision``
     - ``collision``
   * - ``MotionPlanner.plan_pose()``
     - ``curobo_motion::MotionPlanner::plan_pose``
     - ``plan-pose``
   * - ``MotionPlanner.plan_pose_waypoints()``
     - ``curobo_motion::MotionPlanner::plan_pose_waypoints``
     - ``plan-waypoints``
   * - ``ModelPredictiveControl``
     - ``curobo_solver::MpcController``
     - ``mpc``
   * - ``Mapper`` and in-memory camera observations
     - ``curobo_perception::Mapper``,
       ``curobo_perception::CameraObservation``
     - ``map``
   * - ``export_robot_aot.py`` artifact schema
     - ``curobo_io::ArtifactBundle``
     - every example opens the artifact
   * - ``viser`` visualization
     - ``curobo_viewer`` scene data and USDA
     - no example starts a viewer

The Rust ``MotionPlanner`` owns its IK solver. Applications that need a path
should plan with ``MotionPlanner`` instead of constructing a second standalone
IK solver. Construct each planner once, warm it, and reuse it. The examples
follow that pattern.

Units, dtype, and ordering match cuRobo: meters, radians, seconds, ``f32``,
``wxyz`` quaternions, and joint order read from the model. The artifact's
kinematics manifest records the same joint order, and every example checks the
two before solving.

Artifact steps
--------------

The committed artifact at ``rust/fixtures/artifacts/franka`` is a schema
fixture. It has the eight export manifests and their tensors, but its kernel
entries are markers with no cubin, fatbin, or PTX payload. Use it for examples
and contract tests, not as a deployment artifact.

A production artifact is exported on a CUDA host with the repository's Python
and C++ export tools. Once an artifact directory exists, the Rust path is:

#. Open it with ``ArtifactBundle::open``. This parses the index, validates all
   eight schema versions, and verifies manifest checksums.
#. Load the tensors a task needs with ``ArtifactBundle::load_tensor``. Each
   tensor is checked against its declared dtype, shape, byte count, and
   checksum.
#. Build the matching model once and check its joint names against the artifact
   kinematics manifest.
#. Construct the solver or mapper once, warm it with representative inputs, and
   reuse it. Serialize world updates against active solves.

The CLI and examples accept artifact paths relative to the current directory or
to the repository root. From ``rust/``, the FK command is:

.. code-block:: bash

   cargo run -p curobo-cli -- fk --robot franka --artifact rust/fixtures/artifacts/franka

The same artifact is used by the example binaries:

.. code-block:: bash

   cargo run -p curobo-cli --example ik -- --artifact rust/fixtures/artifacts/franka
   cargo run -p curobo-cli --example mapping -- --artifact rust/fixtures/artifacts/franka --backend metal

``--artifact`` is required. A missing path or an unsupported robot is a usage
error with exit code 2. Backend failures are typed ``CapabilityError`` values
with exit code 1. There is no silent backend fallback.

C++ migration path
------------------

Artifact compatibility is the only migration path from the C++ runtime. The
Rust port has no C ABI crate and does not expose opaque C++ handles. Existing
C++ consumers should migrate through the versioned JSON and tensor artifact
contract, then use the Rust APIs listed above. The C++ runtime stays the native
semantic reference for that contract.

The artifact schema is versioned per subsystem. The loader refuses a manifest
whose schema version does not match the version it implements, so an artifact
cannot be silently misread after an exporter change.

Viewer contract
---------------

``curobo-viewer`` builds ordered scene data for robots, spheres, obstacles, and
trajectory frames, then writes USDA text. USDA is the interchange format
between the Rust port and a viewer. This is a data contract, not a byte-for-byte
replacement for ``viser``. It does not reproduce ``viser`` server behavior,
web assets, or interactive state. The shipped examples do not start a viewer.

Verification and known gaps
---------------------------

The examples are Tier 1 checks: self-contained inputs, typed failures, and
results checked against the task's own contract. They do not claim Python or
CUDA parity. That comparison is blocked under gate G3 because this workspace
has no CUDA host.

- ``native-cpu`` is the shipped reference backend. ``cubecl-wgpu`` uses Metal on
  macOS and Vulkan on Linux. ``cubecl-metal`` is available on Apple hardware.
  CUDA is not compiled into the default build.
- Hardware graph capture is unavailable on native CPU and ``cubecl-metal``.
  Those requests return ``CapabilityError``.
- The CUDA conditional graph path tracked by T59 is not shipped. Waypoint
  planning uses the host loop across replays.
- The shipped examples cover the Franka fixture only. Mapping uses a synthetic
  depth image and collision uses a synthetic cuboid.
- Benchmarks, CI packaging, and the optional PyO3 layer are separate tasks.
  This guide does not claim them.
