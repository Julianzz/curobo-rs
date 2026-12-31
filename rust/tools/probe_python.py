#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the Python side of the cross-implementation benchmark probe.

This script is the producer of `measured/<impl>-<sha7>-<hw>-<backend>-<mode>.json`
for the Python reference. It recreates the probe that produced
`.omo/evidence/remote-a100-2026-12/bench_py.log`: the same suites (`ik`,
`mapper`, `motion_planning`, `rrt`, `trajopt`), the same unequal repeat policy
(`{warm: 3, fk: 30, ik: 10, plan: 8}`), and the same pinned versions
(`curobo f492df22`, torch 2.7.1+cu126, warp 1.20.1).

It never fabricates a number. Without a CUDA device, without an importable
`curobo`, or with an absent requested device, it exits 3 and writes no file:

* `torch.cuda.is_available()` false  -> exit 3, "no CUDA device on this host"
* `import curobo` fails              -> exit 3, "curobo package not importable"
* requested `--device` absent        -> exit 3, "device cuda:N not present"

Workload -> repeat-policy key:

    fk  -> "fk"      ik -> "ik"     mapper -> "warm"
    planning (plan_cspace) -> "plan"    plan_pose -> "plan"
    rrt -> "warm"    trajopt -> "plan"

Every row is a per-problem wall-clock sample set: `samples` counts successful
repetitions, `failures` counts the rest, and `min_ns`/`median_ns`/`max_ns` come
from successful repetitions only (0 when none succeeded), exactly like the Rust
harness (`runner.rs::summarize`).

Usage:
    probe_python.py --out measured/python-f492df2-a100-0-cubecl_cuda-warm.json \
        --device cuda:0 --repeats-json '{"warm": 3, "fk": 30, "ik": 10, "plan": 8}'
    probe_python.py --self-test

Exit codes: 0 measured or self-test passed, 1 refused to write a malformed
document or unreadable corpus, 2 usage, 3 this host cannot produce the numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn

SCHEMA_VERSION = 1
DEFAULT_REPEATS = {"warm": 3, "fk": 30, "ik": 10, "plan": 8}
DEFAULT_CONFIG = {"num_seeds": 16, "always_run_trajopt": True, "use_cuda_graph": True}
# Adapter -> workload key. `probe_repeat_policy` is keyed by these workload
# names (`warm`, `fk`, `ik`, `plan`), never by adapter: several adapters share
# one workload budget, and an adapter outside this table falls back to its own
# name so an unknown producer still yields a meaningful policy.
ADAPTER_WORKLOAD = {
    "fk": "fk",
    "ik": "ik",
    "collision": "warm",
    "trajopt": "plan",
    "planning": "plan",
    "plan_pose": "plan",
    "rrt": "warm",
    "mapper": "warm",
    "mpc": "warm",
    "mapping": "warm",
    "wgpu_self_collision_batch": "warm",
}

# Adapters this probe actually measures, in report order.
PROBE_ADAPTERS = ("fk", "ik", "mapper", "planning", "plan_pose", "rrt", "trajopt")

# Every workload key the probe needs in `--repeats-json`.
PROBE_WORKLOADS = ("fk", "ik", "warm", "plan")
PINNED = {
    "curobo": "f492df22",
    "torch": "2.7.1+cu126",
    "warp": "1.20.1",
}
REQUIRED_REPORT_KEYS = (
    "schema_version",
    "status",
    "hardware_id",
    "hardware_evidence",
    "backend",
    "mode",
    "cold",
    "graph_policy",
    "adapters",
    "limits",
    "corpus_source",
    "input_checksums",
    "measurements",
    "portable",
    "portable_legacy",
    "exclusions",
    "gates",
    "failure",
)
REQUIRED_MEASUREMENT_KEYS = (
    "adapter",
    "problem_id",
    "backend",
    "mode",
    "cold",
    "samples",
    "failures",
    "failure_reasons",
    "min_ns",
    "median_ns",
    "max_ns",
    "input_checksum",
)


def validate_document(document: dict) -> list[str]:
    """Structural check against measured/schema.json; returns problems."""
    problems: list[str] = []
    for key in REQUIRED_REPORT_KEYS:
        if key not in document:
            problems.append(f"missing report key `{key}`")
    if document.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if document.get("implementation") not in {"rust", "python"}:
        problems.append("implementation must be `rust` or `python`")
    if document.get("status") not in {"pass", "fail", "blocked"}:
        problems.append("status must be pass/fail/blocked")
    repeat_policy = document.get("probe_repeat_policy")
    if not isinstance(repeat_policy, dict) or not repeat_policy:
        problems.append("probe_repeat_policy must be a non-empty object")
    else:
        for name, repeats in repeat_policy.items():
            if not isinstance(repeats, int) or repeats < 1:
                problems.append(f"probe_repeat_policy[{name}] must be an integer >= 1")
    fingerprint = document.get("host_fingerprint")
    if not isinstance(fingerprint, dict):
        problems.append("host_fingerprint must be an object")
    else:
        for key in ("gpu", "driver", "cpus", "os"):
            if key not in fingerprint:
                problems.append(f"host_fingerprint missing `{key}`")
    measurements = document.get("measurements")
    if not isinstance(measurements, list):
        problems.append("measurements must be an array")
        return problems
    for index, row in enumerate(measurements):
        if not isinstance(row, dict):
            problems.append(f"measurements[{index}] must be an object")
            continue
        for key in REQUIRED_MEASUREMENT_KEYS:
            if key not in row:
                problems.append(f"measurements[{index}] missing `{key}`")
        for key in ("min_ns", "median_ns", "max_ns", "samples", "failures"):
            value = row.get(key)
            if not isinstance(value, int) or value < 0:
                problems.append(f"measurements[{index}].{key} must be an integer >= 0")
        if not isinstance(row.get("cold"), bool):
            problems.append(f"measurements[{index}].cold must be a boolean")
        if not row.get("adapter") or not row.get("problem_id"):
            problems.append(f"measurements[{index}] needs adapter and problem_id")
    return problems


def abort(code: int, message: str) -> NoReturn:
    """Print a typed failure and exit with its documented code."""
    print(message, file=sys.stderr)
    raise SystemExit(code)


def _nvidia_smi(field: str) -> str:
    """One nvidia-smi query field, or a typed placeholder when absent."""
    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi unavailable"
    text = output.stdout.strip()
    return text.splitlines()[0] if text else "nvidia-smi unavailable"


def host_fingerprint(device_name: str, cuda_version: str) -> dict:
    """Host identity for the measured document."""
    driver = _nvidia_smi("driver_version")
    toolkit = f"CUDA toolkit {cuda_version}" if cuda_version else "CUDA version unknown"
    return {
        "gpu": device_name,
        "driver": f"{toolkit}; driver {driver}",
        "cpus": f"{platform.machine()} ({platform.processor() or 'unknown'})",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
    }


def read_corpus(path: Path) -> dict:
    """Load the committed 20-problem subset."""
    try:
        corpus = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        abort(1, f"cannot read corpus {path}: {error}")
    problems = corpus.get("problems")
    if not isinstance(problems, list) or not problems:
        abort(1, f"{path}: no problems")
    return corpus


def summarise(
    adapter: str,
    problem_id: str,
    input_checksum: str,
    times: list[int],
    failures: list[str],
    repeats: int,
) -> dict:
    """One Measurement row from successful nanosecond samples."""
    times = sorted(times)
    median = times[len(times) // 2] if times else 0
    return {
        "adapter": adapter,
        "problem_id": problem_id,
        "backend": "cubecl_cuda",
        "mode": "warm",
        "cold": False,
        "samples": len(times),
        "failures": len(failures),
        "failure_reasons": failures,
        "min_ns": times[0] if times else 0,
        "median_ns": median,
        "max_ns": times[-1] if times else 0,
        "input_checksum": input_checksum,
        "repeat_target": repeats,
    }


class ProbeRuntime:
    """Warm curobo objects, constructed once outside every timed section."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = dict(DEFAULT_CONFIG)
        if args.config:
            try:
                overrides = json.loads(args.config)
            except json.JSONDecodeError as error:
                abort(2, f"--config is not JSON: {error}")
            unknown = set(overrides) - set(DEFAULT_CONFIG)
            if unknown:
                abort(2, f"unsupported --config keys: {sorted(unknown)}")
            self.config.update(overrides)

        self.torch = self._import_torch()
        if not self.torch.cuda.is_available():
            abort(3, "no CUDA device on this host")
        if self.args.device not in {
            f"cuda:{index}" for index in range(self.torch.cuda.device_count())
        }:
            abort(3, f"device {self.args.device} not present")
        self.device = self.args.device
        self.device_name = self.torch.cuda.get_device_name(self.args.device)

        self.curobo = self._import_curobo()
        self.warp_version = self._warp_version()
        self.runtime = self._build()

    def _import_torch(self):
        try:
            import torch
        except ImportError as error:  # pragma: no cover - host dependent
            abort(3, f"torch is not importable: {error}")
        return torch

    def _import_curobo(self):
        try:  # pragma: no cover - host dependent
            import curobo
        except Exception as error:  # noqa: BLE001 - the message is the product
            abort(
                3,
                "curobo package not importable (pinned f492df22, torch 2.7.1+cu126): "
                f"{error}",
            )
        return curobo

    def _warp_version(self) -> str:  # pragma: no cover - host dependent
        try:
            import warp as wp

            return getattr(wp, "__version__", "unknown")
        except ImportError:
            return "warp not installed"

    def _build(self) -> dict:  # pragma: no cover - host dependent
        """Construct every solver once; the timed section only calls them."""
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.trajectory_optimizer import TrajectoryOptimizer, TrajectoryOptimizerCfg

        robot = self.args.robot
        self.torch.manual_seed(123)

        ik = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=robot,
                num_seeds=int(self.config["num_seeds"]),
                use_cuda_graph=bool(self.config["use_cuda_graph"]),
                device_cfg=self._device_cfg(),
            )
        )
        planner = MotionPlanner(
            MotionPlannerCfg.create(
                robot=robot,
                graph_planner_algorithm="prm",
                always_run_trajopt=bool(self.config["always_run_trajopt"]),
                use_cuda_graph=bool(self.config["use_cuda_graph"]),
                device_cfg=self._device_cfg(),
            )
        )
        planner.warmup(enable_graph=True, num_warmup_iterations=5)
        rrt_planner = MotionPlanner(
            MotionPlannerCfg.create(
                robot=robot,
                graph_planner_algorithm="rrt",
                always_run_trajopt=bool(self.config["always_run_trajopt"]),
                use_cuda_graph=bool(self.config["use_cuda_graph"]),
                device_cfg=self._device_cfg(),
            )
        )
        rrt_planner.warmup(enable_graph=True, num_warmup_iterations=5)
        trajopt = TrajectoryOptimizer(
            TrajectoryOptimizerCfg.create(
                robot=robot,
                num_seeds=int(self.config["num_seeds"]),
                use_cuda_graph=bool(self.config["use_cuda_graph"]),
                device_cfg=self._device_cfg(),
            )
        )
        mapper = self._build_mapper()
        return {
            "ik": ik,
            "planner": planner,
            "rrt": rrt_planner,
            "trajopt": trajopt,
            "mapper": mapper,
            "joint_names": planner.joint_names,
            "default_position": planner.default_joint_state.position.reshape(-1).clone(),
            "tool_frames": planner.tool_frames,
        }

    def _device_cfg(self):  # pragma: no cover - host dependent
        from curobo.types import DeviceCfg

        return DeviceCfg(device=self.device)

    def _build_mapper(self):  # pragma: no cover - host dependent
        from curobo.perception import Mapper, MapperCfg

        image = int(self.args.mapper_image)
        config = MapperCfg(
            voxel_size=0.02,
            esdf_voxel_size=0.02,
            extent_meters_xyz=(2.0, 2.0, 2.0),
            extent_esdf_meters_xyz=(2.0, 2.0, 2.0),
            grid_center=self.torch.zeros(3, device=self.device),
            truncation_distance=0.08,
            depth_minimum_distance=0.05,
            depth_maximum_distance=2.0,
            minimum_tsdf_weight=1.0,
            decay_factor=0.3,
            num_cameras=1,
            image_height=image,
            image_width=image,
            device=self.device,
            block_size=2,
        )
        return Mapper(config)

    def states(self, delta: list[float]):  # pragma: no cover - host dependent
        """Start and goal joint states for one corpus problem."""
        from curobo.types import JointState

        base = self.runtime["default_position"].reshape(1, -1)
        goal = base.clone()
        for index, value in enumerate(delta):
            if index < goal.shape[1]:
                goal[0, index] += float(value)
        start_state = JointState.from_position(base, joint_names=self.runtime["joint_names"])
        goal_state = JointState.from_position(goal, joint_names=self.runtime["joint_names"])
        return start_state, goal_state

    def call_fk(self, start_state, goal_state):  # pragma: no cover
        self.runtime["planner"].compute_kinematics(start_state)
        return True, "fk"

    def call_ik(self, start_state, goal_state):  # pragma: no cover
        goal_pose = self.runtime["planner"].compute_kinematics(goal_state).tool_poses.as_goal()
        result = self.runtime["ik"].solve_pose(
            goal_pose, current_state=start_state, return_seeds=1
        )
        return (result is not None and bool(result.success.any())), "IK did not converge"

    def call_plan_cspace(self, start_state, goal_state):  # pragma: no cover
        result = self.runtime["planner"].plan_cspace(
            goal_state, start_state, max_attempts=1
        )
        return (result is not None and bool(result.success.any())), "plan_cspace found no path"

    def call_plan_pose(self, start_state, goal_state):  # pragma: no cover
        goal_pose = self.runtime["planner"].compute_kinematics(goal_state).tool_poses.as_goal()
        result = self.runtime["planner"].plan_pose(goal_pose, start_state, max_attempts=1)
        return (result is not None and bool(result.success.any())), "plan_pose found no path"

    def call_rrt(self, start_state, goal_state):  # pragma: no cover
        goal_pose = self.runtime["rrt"].compute_kinematics(goal_state).tool_poses.as_goal()
        result = self.runtime["rrt"].plan_pose(
            goal_pose, start_state, max_attempts=1, enable_graph_attempt=0
        )
        return (result is not None and bool(result.success.any())), "RRT found no path"

    def call_trajopt(self, start_state, goal_state):  # pragma: no cover
        result = self.runtime["trajopt"].solve_cspace(goal_state, start_state)
        success = getattr(result, "success", None)
        ok = result is not None and bool(success.any()) if success is not None else False
        return ok, "trajopt found no path"

    def call_mapper(self, start_state, goal_state):  # pragma: no cover
        from curobo.types import CameraObservation, Pose

        image = int(self.args.mapper_image)
        # `Mapper.integrate` expects (num_cameras, H, W), not a batch dimension.
        depth = self.torch.full(
            (1, image, image), 0.6, dtype=self.torch.float32, device=self.device
        )
        camera = Pose.from_list([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            device_cfg=self._device_cfg())
        focal = float(image)
        intrinsics = self.torch.tensor(
            [[[focal, 0.0, image / 2.0], [0.0, focal, image / 2.0], [0.0, 0.0, 1.0]]],
            dtype=self.torch.float32,
            device=self.device,
        )
        rgb = self.torch.zeros((1, image, image, 3), dtype=self.torch.uint8, device=self.device)
        observation = CameraObservation(
            name="bench_probe",
            depth_image=depth,
            rgb_image=rgb,
            intrinsics=intrinsics,
            resolution=[image, image],
            pose=camera,
            timestamp=self.torch.zeros(1, device=self.device),
        )
        self.runtime["mapper"].integrate(observation)
        return True, "mapper integration failed"

    def call(self, adapter: str, start_state, goal_state):
        """One adapter call; returns (ok, reason). Never swallows a failure."""
        calls = {
            "fk": self.call_fk,
            "ik": self.call_ik,
            "planning": self.call_plan_cspace,
            "plan_pose": self.call_plan_pose,
            "rrt": self.call_rrt,
            "trajopt": self.call_trajopt,
            "mapper": self.call_mapper,
        }
        try:
            return calls[adapter](start_state, goal_state)
        except Exception as error:  # noqa: BLE001 - recorded as a failed sample
            return False, f"{type(error).__name__}: {error}"


def measure(runtime: ProbeRuntime, corpus: dict, repeats: dict) -> list[dict]:
    """Run every adapter over every committed problem."""
    rows = []
    for problem in corpus["problems"]:
        start_state, goal_state = runtime.states(problem.get("delta", []))
        for adapter in PROBE_ADAPTERS:
            repeat = repeats[ADAPTER_WORKLOAD[adapter]]
            times, failures = [], []
            for _ in range(repeat):
                started = time.perf_counter_ns()
                ok, reason = runtime.call(adapter, start_state, goal_state)
                elapsed = time.perf_counter_ns() - started
                if ok:
                    times.append(elapsed)
                else:
                    failures.append(reason)
            rows.append(
                summarise(
                    adapter,
                    problem["id"],
                    problem.get("input_checksum", ""),
                    times,
                    failures,
                    repeat,
                )
            )
    return rows


def build_document(
    runtime: ProbeRuntime,
    corpus: dict,
    rows: list[dict],
    repeats: dict,
    out_path: Path,
) -> dict:
    """Assemble the PerformanceReport superset for the probe."""
    adapters = []
    for row in rows:
        if row["adapter"] not in adapters:
            adapters.append(row["adapter"])
    failures = sum(row["failures"] for row in rows)
    status = "pass" if failures == 0 else "fail"
    config = runtime.config
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "hardware_id": runtime.args.hardware_id or runtime.device_name.replace(" ", "-"),
        "hardware_evidence": (
            f"{runtime.device_name}; curobo {PINNED['curobo']}; warp {runtime.warp_version}; "
            f"torch {runtime.torch.__version__}; "
            f"cuda_graph={config['use_cuda_graph']}"
        ),
        "backend": "cubecl_cuda",
        "mode": "warm",
        "cold": False,
        "graph_policy": "capture_replay" if config["use_cuda_graph"] else "eager",
        "adapters": adapters,
        "limits": {
            "samples": max(repeats.values()),
            "ik_seeds": int(config["num_seeds"]),
            "lbfgs_iterations": 32,
            "trajopt_initial_iterations": 50,
            "trajopt_finetune_iterations": 25,
            "mpc_horizon": 0,
            "mpc_iterations": 0,
            "mapper_image": int(runtime.args.mapper_image),
            "collision_cache": 8,
            "graph_policy": "capture_replay" if config["use_cuda_graph"] else "eager",
        },
        "corpus_source": str(runtime.args.corpus),
        "input_checksums": [p.get("input_checksum", "") for p in corpus["problems"]],
        "measurements": rows,
        "portable": None,
        "portable_legacy": None,
        "exclusions": [
            "probe warm-up and object construction outside timed sections",
            "profiler-derived kernel event counts are evidence logs, not measurements",
            "mapper rows time integrate() only; ESDF extraction is not a probe workload",
        ],
        "gates": [
            {
                "name": "failures_visible",
                "status": "pass" if failures == 0 else "fail",
                "reason": f"{failures} failed samples across {len(rows)} measurements",
                "evidence": ",".join(
                    f"{row['adapter']}/{row['problem_id']}"
                    for row in rows
                    if row["failures"]
                ),
            }
        ],
        "failure": None,
        "implementation": "python",
        "probe_repeat_policy": dict(repeats),
        "host_fingerprint": host_fingerprint(
            runtime.device_name, getattr(runtime.torch.version, "cuda", "") or ""
        ),
        "pinned_versions": PINNED,
        "config_overrides": dict(config),
        "source": f"rust/tools/probe_python.py -> {out_path.name}",
    }


def self_test() -> int:
    """Check the emitted document shape without a GPU."""
    synthetic_rows = [
        {
            "adapter": adapter,
            "problem_id": "synthetic-fixture",
            "backend": "cubecl_cuda",
            "mode": "warm",
            "cold": False,
            "samples": 3,
            "failures": 0,
            "failure_reasons": [],
            "min_ns": 1000,
            "median_ns": 1200,
            "max_ns": 1400,
            "input_checksum": "selftest",
            "repeat_target": 3,
        }
        for adapter in ("fk", "ik")
    ]
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "hardware_id": "self-test",
        "hardware_evidence": "synthetic",
        "backend": "cubecl_cuda",
        "mode": "warm",
        "cold": False,
        "graph_policy": "capture_replay",
        "adapters": ["fk", "ik"],
        "limits": {
            "samples": 3,
            "ik_seeds": 16,
            "lbfgs_iterations": 32,
            "trajopt_initial_iterations": 50,
            "trajopt_finetune_iterations": 25,
            "mpc_horizon": 0,
            "mpc_iterations": 0,
            "mapper_image": 16,
            "collision_cache": 8,
            "graph_policy": "capture_replay",
        },
        "corpus_source": "self-test",
        "input_checksums": ["selftest"],
        "measurements": synthetic_rows,
        "portable": None,
        "portable_legacy": None,
        "exclusions": [],
        "gates": [],
        "failure": None,
        "implementation": "python",
        "probe_repeat_policy": dict(DEFAULT_REPEATS),
        "host_fingerprint": {
            "gpu": "self-test",
            "driver": "self-test",
            "cpus": "self-test",
            "os": "self-test",
        },
    }
    problems = validate_document(document)
    if problems:
        print("self-test FAILED:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1
    # A document with a missing required key and a negative timing must fail,
    # otherwise the check above proves nothing.
    broken = dict(document)
    broken.pop("host_fingerprint", None)
    broken["measurements"] = [{**synthetic_rows[0], "median_ns": -1}]
    if not validate_document(broken):
        print("self-test FAILED: validator accepted a malformed document", file=sys.stderr)
        return 1
    print("self-test ok: schema shape validated, no GPU required, no file written")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", type=Path, help="measured/ destination JSON")
    parser.add_argument("--device", default="cuda:0", help="CUDA device, for example cuda:0")
    parser.add_argument(
        "--repeats-json",
        default=json.dumps(DEFAULT_REPEATS),
        help="repeat policy per workload, for example '{\"warm\": 3, \"fk\": 30}'",
    )
    parser.add_argument(
        "--config",
        default="",
        help="JSON overrides for num_seeds, always_run_trajopt, use_cuda_graph",
    )
    parser.add_argument("--robot", default="franka.yml", help="curobo robot config name")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("rust/fixtures/bench/corpus-subset-20.json"),
        help="committed problem subset",
    )
    parser.add_argument("--hardware-id", default="", help="override the report hardware_id")
    parser.add_argument("--mapper-image", type=int, default=16, help="mapper probe image edge")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="validate the report shape and exit 0 without a GPU",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if args.out is None:
        parser.error("--out is required unless --self-test is given")
    if args.mapper_image < 1:
        parser.error("--mapper-image must be positive")
    try:
        repeats = json.loads(args.repeats_json)
    except json.JSONDecodeError as error:
        parser.error(f"--repeats-json is not JSON: {error}")
    if not isinstance(repeats, dict) or not repeats:
        parser.error("--repeats-json must be a non-empty object")
    for name, count in repeats.items():
        if not isinstance(count, int) or count < 1:
            parser.error(f"repeat for `{name}` must be an integer >= 1")
    missing = set(PROBE_WORKLOADS) - set(repeats)
    if missing:
        parser.error(f"--repeats-json is missing keys: {sorted(missing)}")

    corpus = read_corpus(args.corpus)
    runtime = ProbeRuntime(args)

    rows = measure(runtime, corpus, repeats)
    document = build_document(runtime, corpus, rows, repeats, args.out)
    problems = validate_document(document)
    if problems:
        print("refusing to write a malformed document:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for adapter in document["adapters"]:
        samples = [row["median_ns"] for row in rows if row["adapter"] == adapter]
        median_ms = statistics.median(samples) / 1e6
        failures = sum(row["failures"] for row in rows if row["adapter"] == adapter)
        print(f"{adapter:>12}  {median_ms:.4f} ms  failures={failures}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
