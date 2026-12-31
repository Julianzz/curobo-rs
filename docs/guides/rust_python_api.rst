.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Use the curobo_py Python API
============================

``curobo_py`` is the Python package for the cuRobo Rust port. It mirrors the
public ``curobo`` module layout so an application can change its import path
and run with Python and NumPy alone. The package does not import or require
torch, Warp, or a CUDA driver.

This guide covers the API alignment status per module, the intentional
differences from ``curobo`` and the C++ runtime, and the steps to migrate an
application. The claims here are API alignment and the behavior tests owned by
each module's closing task. Live Python-cuRobo behavior parity and CUDA
behavior are stage 6 work, and stage 6 stays blocked until a matched-SHA
CUDA/torch oracle is available (gate G3).

Build, install, and import
--------------------------

The crate is a mixed maturin project. The native extension is
``curobo_py._native`` and the Python package in
``rust/crates/curobo-py/python/curobo_py/`` exposes the public modules. Create
and activate a Python 3.10 to 3.12 virtual environment, then run these
commands from the repository root:

.. code-block:: bash

   maturin develop -m rust/crates/curobo-py/Cargo.toml
   python -c "import curobo_py; print(curobo_py.version())"
   python -c "import curobo_py._native"
   python -c "from curobo_py.content import list_available_robots; assert 'franka' in list_available_robots()"

Calling Cargo directly (``cargo build -p curobo-py``) builds a shared library
without the Python module initializer. Use maturin for a Python extension, or
pass ``--features python`` to Cargo.

API alignment status per module
-------------------------------

The status and counts come from the T2 gap matrix at
``rust/crates/curobo-py/docs/api_gap_matrix.md`` and its machine-readable
companion ``rust/crates/curobo-py/docs/api_gap_matrix.json``. The
``BOUND_TESTED`` and ``EXPLICITLY_UNSUPPORTED`` columns are the per-module
triage counts from that matrix. ``BOUND_TESTED`` rows have a Rust source path
and a behavior test owned by the closing task; ``EXPLICITLY_UNSUPPORTED`` rows
raise a registered probe error with one of four categories: CUDA only,
optional dependency behavior, blocked Rust algorithm, or out-of-scope
internals. The matrix also records the remaining ``RUST_CAPABLE_UNBOUND``,
``RUST_MISSING``, ``DIVERGENT``, and ``OPTIONAL_DEP`` counts.

The status labels mean:

- ``PRESENT``: the module surface is backed by the Rust port.
- ``PARTIAL``: part of the surface is bound and the closing tasks cover the
  rest through bindings or registered unsupported probes.
- ``DIVERGENT``: a Rust implementation exists but differs in behavior from the
  Python class, as with single-axis motion retargeting.
- ``ABSENT_IN_RUST``: no Rust type exists and the Python helpers provide the
  surface over bundled configuration files.

.. list-table::
   :widths: 34 16 14 22 16
   :header-rows: 1

   * - Module
     - Status
     - BOUND_TESTED
     - EXPLICITLY_UNSUPPORTED
     - Closing tasks
   * - ``curobo.batch_motion_planner``
     - PARTIAL
     - 5
     - 0
     - T10, T24
   * - ``curobo.collision_checking``
     - PARTIAL
     - 0
     - 0
     - T20
   * - ``curobo.config_io``
     - PRESENT
     - 3
     - 0
     - T36
   * - ``curobo.inverse_kinematics``
     - PARTIAL
     - 34
     - 1
     - T9, T16
   * - ``curobo.kinematics``
     - PARTIAL
     - 14
     - 0
     - T9, T15
   * - ``curobo.logging``
     - PRESENT
     - 3
     - 0
     - T36
   * - ``curobo.model_predictive_control``
     - PARTIAL
     - 10
     - 1
     - T10, T25
   * - ``curobo.motion_planner``
     - PARTIAL
     - 14
     - 0
     - T10, T23
   * - ``curobo.motion_retargeter``
     - DIVERGENT
     - 28
     - 2
     - T10, T26
   * - ``curobo.optim``
     - PARTIAL
     - 115
     - 1
     - T33, T34
   * - ``curobo.perception``
     - PARTIAL
     - 28
     - 36
     - T11, T27, T28, T29
   * - ``curobo.profiling``
     - PRESENT
     - 5
     - 0
     - T36
   * - ``curobo.robot_builder``
     - PARTIAL
     - 2
     - 0
     - T30
   * - ``curobo.robot_parser``
     - PARTIAL
     - 1
     - 0
     - T31
   * - ``curobo.rollout``
     - PARTIAL
     - 12
     - 0
     - T35
   * - ``curobo.runtime``
     - PRESENT
     - 16
     - 0
     - T36
   * - ``curobo.scene``
     - PARTIAL
     - 3
     - 2
     - T19
   * - ``curobo.servo``
     - PRESENT
     - 11
     - 0
     - T21
   * - ``curobo.sphere_fit``
     - PARTIAL
     - 4
     - 0
     - T22
   * - ``curobo.trajectory_optimizer``
     - PARTIAL
     - 11
     - 1
     - T9, T17
   * - ``curobo.trajectory_timeopt``
     - PARTIAL
     - 6
     - 0
     - T11, T18
   * - ``curobo.types``
     - PARTIAL
     - 93
     - 4
     - T6, T7, T8
   * - ``curobo.viewer``
     - PARTIAL
     - 0
     - 0
     - T32
   * - ``curobo.content`` (8 helpers)
     - ABSENT_IN_RUST
     - 0
     - 0
     - T12
   * - ``curobo`` (``__version__``)
     - PRESENT
     - 1
     - 0
     - T13

Each module is importable as ``curobo_py.<module>`` with the matching public
names, and ``curobo_py.content`` exposes the eight content helpers
(``get_content_root``, ``get_assets_path``, ``get_configs_path``,
``get_robot_configs_path``, ``get_task_configs_path``,
``get_scene_configs_path``, ``list_available_robots``, and ``get_robot_path``).
``curobo_py.__version__`` is the wheel version (0.1.0 for this package) while
the legacy ``version()`` call keeps its existing return.

Known differences
-----------------

NumPy first, no autograd
^^^^^^^^^^^^^^^^^^^^^^^^

``DeviceCfg`` defaults to ``device="cpu"``, ``dtype="float32"``,
``collision_geometry_dtype="float32"``, ``collision_gradient_dtype="float32"``,
``collision_distance_dtype="float32"``, and ``tensor_backend="numpy"``. Inputs
may be NumPy arrays or Python sequences, and outputs are ``numpy.float32``.
Torch tensors are accepted or returned only when the caller asks for them with
``tensor_backend="torch"`` or ``.to_torch()``; ``curobo_py`` never imports torch
on its own. ``.to_numpy()`` and ``.to_torch()`` keep values unchanged.

There is no autograd support. ``requires_grad_`` on ``Pose``, ``ToolPose``,
``GoalToolPose``, and ``ToolRelativeTransformTarget`` raises
``NotImplementedError`` and never strips gradients. Any ``cuda*`` device label
raises ``RuntimeError`` on a build without a CUDA backend, with no silent
fallback to the CPU reference path.

CUDA stage 6 is pending
^^^^^^^^^^^^^^^^^^^^^^^

The default wheel compiles no CUDA backend. CUDA graph capture and replay,
CUDA-only kernels, zero-copy CUDA tensors, and Python-oracle CUDA parity are
stage 6 work (gate G3). That gate stays blocked until a SHA-matched CUDA/torch
oracle host is available, so no CUDA behavior or performance claim is made
here. Until stage 6 closes, CUDA deployers can rely only on API compatibility
and CPU reference semantics. On the Rust side, hardware graph capture on native
CPU and ``cubecl-metal`` returns a typed ``CapabilityError``.

USD export uses USDA text
^^^^^^^^^^^^^^^^^^^^^^^^^

``curobo_py.viewer.UsdWriter`` binds the Rust ``curobo-viewer`` USDA text
writer and exposes ``new``, ``to_usda``, and ``write_file`` over
``ViewerScene`` data. ``usd-core`` stage and animation methods such as
``create_stage``, ``create_animation``, and ``write_trajectory_animation``
raise ``NotImplementedError`` with a reason that names the missing usd-core
behavior. ``usd-core`` is never imported or required. ``ViserVisualizer`` is a
lazy wrapper that raises ``ImportError`` naming viser only when viser is
missing.

The compatibility shim is mutually exclusive with nvidia-curobo
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The optional pure-Python ``curobo`` shim lives under
``rust/crates/curobo-py/shim`` and forwards the 23 ``curobo.*`` modules plus
``curobo.content`` (24 modules total) and ``__version__`` to ``curobo_py``. It
is a separate distribution and is not part of the core ``curobo-py`` wheel.
Both the shim and ``nvidia-curobo`` provide the ``curobo`` package name, so
they cannot be installed in the same environment. Importing ``curobo`` while
``nvidia-curobo`` is installed raises ``ImportError`` naming the conflicting
distribution and its version. The shim also raises ``ImportError`` naming
``curobo-py`` when the core package is unavailable.

Blocked optimizer names
^^^^^^^^^^^^^^^^^^^^^^^

These SciPy minimize methods raise ``NotImplementedError`` naming the
algorithm, without importing SciPy and without substituting another method:

- ``TNC``
- ``COBYQA``
- ``trust-constr``

These torch optimizer names raise ``NotImplementedError`` naming the
algorithm, without importing torch and without substituting another optimizer:

- ``NAdam``
- ``RAdam``
- ``ASGD``
- ``Adafactor``
- ``SparseAdam``
- ``Muon``

Supported names map to native Rust optimizers in ``curobo-optim``.

Extension seams
^^^^^^^^^^^^^^^

The extension contract is explicit. Supported seams are the NumPy ``Rollout``
protocol, the Rosenbrock template rollouts, and the documented config-instance
classes (the default ``RobotStateTransitionCfg`` and ``RobotCostManagerCfg``).
They work and have behavior tests.

Unsupported seams raise a clear error and never fall back silently. A custom
Python ``Rollout`` object, a custom ``torch_optim_class`` object, a custom
``transition_model_config_instance_type`` or
``cost_manager_config_instance_type`` class, a ``store_debug=True`` request,
``SceneData.to_warp``, and private ``curobo._src`` imports raise
``NotImplementedError`` or ``ImportError`` with the reason. The full probe
registry is in the gap matrix.

Clean installs and offline use
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The core wheel ships ``curobo_py``, the native extension, and the 27 bundled
configuration files under ``curobo_py/content/configs``. It installs into a
clean virtual environment without a repository checkout, requires only
``numpy>=2,<3``, and supports CPython 3.10 through 3.12 on macOS arm64 and
Linux x86_64. Unsupported platform, interpreter, or NumPy bounds fail at
install or import instead of being ignored.

Large assets (about 83 MB of URDFs and meshes) are not bundled. Asset
resolution checks an explicit assets path, then an installed ``nvidia-curobo``
distribution found through package metadata, then ``CUROBO_CONTENT_ROOT``
(which must contain an ``assets`` directory). If none resolves, the error names
both ``CUROBO_CONTENT_ROOT`` and ``nvidia-curobo``. Relative robot and scene
names resolve from the bundled configuration directory.

For an offline install, build the wheel on a connected machine and copy the
wheel plus a ``numpy`` wheel into a local wheelhouse. Install from that
wheelhouse with ``uv pip install --offline`` or ``pip install --no-index
--find-links``. The repository tests
``rust/crates/curobo-py/tests/test_wheel_install.py`` and
``rust/crates/curobo-py/tests/wheel_install/clean_venv_install.py`` cover the
wheel contents, config hashes, the numpy-only and core-plus-shim installs, and
the blocked record written when optional packages cannot be resolved.

Migrate from curobo or the C++ runtime
--------------------------------------

1. Pick the install path. For new code, import ``curobo_py.<module>``
   directly. To keep existing ``from curobo... import ...`` lines unchanged,
   install the optional shim in a separate environment from
   ``nvidia-curobo`` and install ``curobo-py`` beside it.
2. Replace imports and tensor handling. Change ``curobo`` to ``curobo_py``,
   build ``JointState`` from measured positions and joint names, and read joint
   order and tool frame names from the model. Keep poses in ``xyz`` plus
   ``wxyz`` order and use float32 NumPy arrays by default.
3. Remove autograd and Torch-only work. Replace ``requires_grad_`` and backward
   passes with explicit optimization or planning calls. Set
   ``tensor_backend="torch"`` only where torch is already imported and needed,
   and convert explicitly with ``.to_torch()`` and ``.to_numpy()``.
4. Check the known differences. Replace ``usd-core`` stage and animation
   calls with the ``UsdWriter`` USDA text methods, replace the blocked optimizer
   names with a supported native optimizer, and call ``.to_numpy()`` instead
   of private ``curobo._src`` internals.
5. For C++ runtime consumers, the artifact contract is the migration path.
   There is no C ABI crate and no opaque C++ handle layer. Export the versioned
   JSON and tensor artifact with the existing Python or C++ exporter, then use
   the Rust crates or ``curobo_py`` on the consumer side. See
   :doc:`rust_migration` for the artifact loading steps and the crate mapping.
6. Run the contract and migration checks. The migration suite runs 15 flows
   without torch: ``fk``, ``ik``, ``trajopt``, ``motion_planner``, ``batch``,
   ``mpc``, ``retargeter``, ``servo``, ``sphere_fit``, ``mapper``,
   ``robot_builder``, ``robot_parser``, ``optim``, ``rollout``, and
   ``config_io_logging_profiling_runtime``.

.. code-block:: bash

   python rust/crates/curobo-py/tests/api_contract.py --self-test
   python rust/crates/curobo-py/tests/api_contract.py
   python rust/crates/curobo-py/tests/test_migration.py
   python rust/crates/curobo-py/tests/migration/motion_planner.py

The contract run prints per-module coverage and a global failure count. The
migration runner prints ``PASS migration flow: <name>`` for each flow. Both
exit non-zero on a mismatch.
