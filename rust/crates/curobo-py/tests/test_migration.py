# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runner for the curobo_py example migration suite (T38)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
MIGRATION_DIR = TESTS_DIR / "migration"
EXAMPLES_DIR = TESTS_DIR.parent / "examples"
BLOCKED_FILE = MIGRATION_DIR / "blocked.json"

FLOWS: Tuple[Tuple[str, str], ...] = (
    ("fk", "fk.py"),
    ("ik", "ik.py"),
    ("trajopt", "trajopt.py"),
    ("motion_planner", "motion_planner.py"),
    ("batch", "batch.py"),
    ("mpc", "mpc.py"),
    ("retargeter", "retargeter.py"),
    ("servo", "servo.py"),
    ("sphere_fit", "sphere_fit.py"),
    ("mapper", "mapper.py"),
    ("robot_builder", "robot_builder.py"),
    ("robot_parser", "robot_parser.py"),
    ("optim", "optim.py"),
    ("rollout", "rollout.py"),
    ("config_io_logging_profiling_runtime", "config_io_logging_profiling_runtime.py"),
)
ALLOWED_BLOCKED_CATEGORIES = {"torch_cuda", "hardware_asset"}
EXPECTED_BLOCKED_TOKENS = ("torch", "cuda", "mujoco", "hardware", "display", "asset")


def _flow_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["CUROBO_CONTENT_ROOT"] = str(CONTENT_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run(
    command: List[str],
    *,
    env: Dict[str, str],
    timeout: int = 600,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class MigrationFlowTests(unittest.TestCase):
    def test_flow_registry_covers_explicit_list(self) -> None:
        expected = [
            "fk",
            "ik",
            "trajopt",
            "motion_planner",
            "batch",
            "mpc",
            "retargeter",
            "servo",
            "sphere_fit",
            "mapper",
            "robot_builder",
            "robot_parser",
            "optim",
            "rollout",
            "config_io_logging_profiling_runtime",
        ]
        self.assertEqual([flow for flow, _ in FLOWS], expected)
        self.assertEqual(len(set(expected)), len(expected))
        self.assertTrue(MIGRATION_DIR.is_dir(), str(MIGRATION_DIR))
        self.assertTrue(CONTENT_ROOT.is_dir(), str(CONTENT_ROOT))
        for flow, filename in FLOWS:
            script = MIGRATION_DIR / filename
            self.assertTrue(script.is_file(), f"{flow}: missing {script}")
            self.assertGreater(script.stat().st_size, 0, flow)

    def test_every_flow_script_passes_without_torch(self) -> None:
        failures: List[str] = []
        for flow, filename in FLOWS:
            script = MIGRATION_DIR / filename
            proc = _run([sys.executable, str(script)], env=_flow_env())
            output = f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            if proc.returncode != 0:
                failures.append(
                    f"flow {flow} ({filename}) exited {proc.returncode}\n{output}"
                )
                continue
            marker = f"PASS migration flow: {flow}"
            if marker not in proc.stdout:
                failures.append(
                    f"flow {flow} ({filename}) did not print {marker!r}\n{output}"
                )
        if failures:
            self.fail("migration flows failed:\n" + "\n".join(failures))

    def test_flow_scripts_call_current_api(self) -> None:
        for flow, filename in FLOWS:
            source = (MIGRATION_DIR / filename).read_text(encoding="utf-8")
            self.assertIn("curobo_py", source, flow)
            self.assertIn(f"PASS migration flow: {flow}", source, flow)
            self.assertNotIn("import torch", source, flow)
            self.assertNotIn("from torch", source, flow)

    def test_py_compile_all_examples(self) -> None:
        examples = sorted(EXAMPLES_DIR.glob("*.py"))
        self.assertTrue(examples, f"no example scripts under {EXAMPLES_DIR}")
        names = [path.name for path in examples]
        self.assertIn("mujoco_replay.py", names)
        self.assertIn("mujoco_stack.py", names)
        with tempfile.TemporaryDirectory() as cache_dir:
            env = _flow_env()
            env["PYTHONPYCACHEPREFIX"] = cache_dir
            for example in examples:
                proc = _run(
                    [sys.executable, "-m", "py_compile", str(example)],
                    env=env,
                    timeout=60,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"py_compile failed for {example.name}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
                )

    def test_documented_lightweight_smoke_invocations(self) -> None:
        env = _flow_env()
        version = _run(
            [sys.executable, "-c", "import curobo_py; print(curobo_py.version())"],
            env=env,
            timeout=120,
        )
        self.assertEqual(
            version.returncode,
            0,
            f"version smoke failed\nstdout:\n{version.stdout}\nstderr:\n{version.stderr}",
        )
        self.assertTrue(version.stdout.strip(), "version smoke printed nothing")

        native = _run(
            [sys.executable, "-c", "import curobo_py._native"],
            env=env,
            timeout=120,
        )
        self.assertEqual(
            native.returncode,
            0,
            f"native import smoke failed\nstdout:\n{native.stdout}\nstderr:\n{native.stderr}",
        )

    def test_blocked_list_contains_only_torch_cuda_or_hardware_items(self) -> None:
        data = json.loads(BLOCKED_FILE.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(set(data["allowed_categories"]), ALLOWED_BLOCKED_CATEGORIES)
        entries = data["flows"]
        self.assertIsInstance(entries, list)
        self.assertGreater(len(entries), 0)
        runnable = {flow for flow, _ in FLOWS}
        runnable.update(filename for _, filename in FLOWS)
        runnable.update(Path(filename).stem for _, filename in FLOWS)
        names: set[str] = set()
        for entry in entries:
            self.assertEqual(set(entry), {"name", "category", "reason"})
            name = entry["name"]
            category = entry["category"]
            reason = entry["reason"]
            self.assertIsInstance(name, str)
            self.assertTrue(name.strip())
            self.assertNotIn(name, names)
            names.add(name)
            self.assertIn(
                category,
                ALLOWED_BLOCKED_CATEGORIES,
                f"{name}: category {category!r} is not torch/CUDA/hardware",
            )
            self.assertIsInstance(reason, str)
            self.assertTrue(reason.strip(), name)
            self.assertNotIn(name, runnable, f"{name} must not block a runnable flow")
            lowered = f"{name} {reason}".lower()
            self.assertTrue(
                any(token in lowered for token in EXPECTED_BLOCKED_TOKENS),
                f"{name}: reason does not identify a torch/CUDA/hardware blocker",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
