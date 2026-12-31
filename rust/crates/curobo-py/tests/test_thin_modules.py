# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for the four thin curobo_py modules."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from curobo_py import _native
from curobo_py import config_io as curobo_config_io
from curobo_py import logging as curobo_logging
from curobo_py import profiling as curobo_profiling
from curobo_py import runtime as curobo_runtime
from curobo_py.profiling import CudaEventTimer

import curobo_py.config_io as config_io_module
import curobo_py.logging as logging_module
import curobo_py.profiling as profiling_module
import curobo_py.runtime as runtime_module

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads((TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8"))

THIN_MODULES = ("runtime", "config_io", "logging", "profiling")

EXPECTED_RUNTIME_FLAGS = [
    "cache_dir",
    "cuda_event_timers",
    "cuda_graph_reset",
    "cuda_graphs",
    "cuda_streams",
    "debug",
    "debug_cuda_compile",
    "debug_cuda_graphs",
    "debug_nan",
    "debug_timers",
    "debug_trajopt",
    "profiler",
    "skip_checks",
    "torch_compile",
    "torch_compile_slow",
    "torch_jit",
]

EXPECTED_RUNTIME_DEFAULTS = {
    "cache_dir": str(Path.home() / ".cache" / "curobo"),
    "cuda_event_timers": True,
    "cuda_graph_reset": False,
    "cuda_graphs": True,
    "cuda_streams": True,
    "debug": False,
    "debug_cuda_compile": False,
    "debug_cuda_graphs": False,
    "debug_nan": False,
    "debug_timers": False,
    "debug_trajopt": False,
    "profiler": False,
    "skip_checks": True,
    "torch_compile": True,
    "torch_compile_slow": False,
    "torch_jit": True,
}

EXPECTED_CUDA_NO_EFFECT = [
    "cuda_event_timers",
    "cuda_graph_reset",
    "cuda_graphs",
    "cuda_streams",
    "debug_cuda_compile",
    "debug_cuda_graphs",
]

BOUND_SYMBOL_TESTS = {
    "runtime": {
        "cache_dir": "test_runtime_defaults_match_t1",
        "cuda_event_timers": "test_cuda_flags_recorded_no_effect",
        "cuda_graph_reset": "test_cuda_flags_recorded_no_effect",
        "cuda_graphs": "test_cuda_flags_recorded_no_effect",
        "cuda_streams": "test_cuda_flags_recorded_no_effect",
        "debug": "test_runtime_assignment_observed_by_next_snapshot",
        "debug_cuda_compile": "test_cuda_flags_recorded_no_effect",
        "debug_cuda_graphs": "test_cuda_flags_recorded_no_effect",
        "debug_nan": "test_runtime_assignment_observed_by_next_snapshot",
        "debug_timers": "test_runtime_assignment_observed_by_next_snapshot",
        "debug_trajopt": "test_runtime_assignment_observed_by_next_snapshot",
        "profiler": "test_runtime_assignment_observed_by_next_snapshot",
        "skip_checks": "test_runtime_assignment_observed_by_next_snapshot",
        "torch_compile": "test_runtime_assignment_observed_by_next_snapshot",
        "torch_compile_slow": "test_runtime_assignment_observed_by_next_snapshot",
        "torch_jit": "test_runtime_assignment_observed_by_next_snapshot",
    },
    "config_io": {
        "copy_file_to_path": "test_config_io_path_helpers",
        "file_exists": "test_config_io_path_helpers",
        "get_filename": "test_config_io_path_helpers",
        "get_files_from_dir": "test_config_io_path_helpers",
        "get_path_of_dir": "test_config_io_path_helpers",
        "is_file_xrdf": "test_config_io_path_helpers",
        "join_path": "test_config_io_path_helpers",
        "load_yaml": "test_config_io_yaml_roundtrip",
        "merge_dict_a_into_b": "test_config_io_merge",
        "resolve_config": "test_config_io_yaml_roundtrip",
        "write_yaml": "test_config_io_yaml_roundtrip",
    },
    "logging": {
        "log_and_raise": "test_log_and_raise",
        "log_debug": "test_logging_levels_and_emission",
        "log_info": "test_logging_levels_and_emission",
        "log_warn": "test_logging_levels_and_emission",
        "setup_logger": "test_logging_levels_and_emission",
    },
    "profiling": {
        "CudaEventTimer": "test_timer_start_checkpoint_stop",
    },
}


@contextlib.contextmanager
def _capture_stderr():
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        yield buffer


def _snapshot_runtime_flags():
    return {name: getattr(runtime_module, name) for name in EXPECTED_RUNTIME_FLAGS}


def _restore_runtime_flags(values):
    for name, value in values.items():
        setattr(runtime_module, name, value)


def _check_parameters(test, expected_specs, actual_params, description):
    expected_names = [spec["name"] for spec in expected_specs]
    actual_names = [param.name for param in actual_params]
    test.assertEqual(actual_names, expected_names, description)
    test.assertEqual(
        [param.kind.name for param in actual_params],
        [spec["kind"] for spec in expected_specs],
        description,
    )
    for spec, param in zip(expected_specs, actual_params):
        if not spec["has_default"]:
            test.assertIs(param.default, inspect.Parameter.empty, description)
            continue
        test.assertIsNot(param.default, inspect.Parameter.empty, description)
        default = spec["default"]
        if default["kind"] == "literal":
            test.assertIs(type(param.default), type(default["value"]), description)
            test.assertEqual(param.default, default["value"], description)
        elif default["source"] == "ValueError":
            test.assertIs(param.default, ValueError, description)


class TestT1Surface(unittest.TestCase):
    def test_module_all_matches_t1(self):
        self.assertEqual(curobo_runtime.__all__, EXPECTED_RUNTIME_FLAGS)
        for short in THIN_MODULES:
            module_obj = sys.modules[f"curobo_py.{short}"]
            expected = SURFACE["modules"][f"curobo.{short}"]["all"]
            self.assertEqual(list(module_obj.__all__), expected, short)

    def test_every_symbol_and_signature_matches_t1(self):
        for short in THIN_MODULES:
            module_obj = sys.modules[f"curobo_py.{short}"]
            for name in SURFACE["modules"][f"curobo.{short}"]["all"]:
                record = SURFACE["symbols"][f"curobo.{short}.{name}"]
                self.assertTrue(hasattr(module_obj, name), f"{short}.{name}")
                obj = getattr(module_obj, name)
                if record["kind"] in ("function", "factory_function"):
                    params = list(inspect.signature(obj).parameters.values())
                    _check_parameters(self, record["parameters"], params, f"{short}.{name}")
                elif record["kind"] == "constant":
                    self.assertFalse(inspect.isclass(obj) or inspect.isroutine(obj))
                    value_desc = record.get("value") or {}
                    if value_desc.get("kind") == "literal":
                        self.assertIs(type(obj), type(value_desc["value"]))
                        self.assertEqual(obj, value_desc["value"])
                elif record["kind"] == "class":
                    self.assertIsInstance(obj, type)
                    constructor = record["constructor"]
                    actual = list(inspect.signature(obj).parameters.values())
                    _check_parameters(self, constructor["parameters"], actual, f"{short}.{name}")
                    for member_name, member in record["members"].items():
                        self.assertIn(member_name, dir(obj))
                        raw = inspect.getattr_static(obj, member_name)
                        if member["kind"] == "property":
                            self.assertIsInstance(raw, property)
                            self.assertEqual(raw.fset is not None, bool(member.get("has_setter")))
                            getter_params = list(inspect.signature(raw.fget).parameters.values())[1:]
                            _check_parameters(
                                self,
                                member["parameters"],
                                getter_params,
                                f"{short}.{name}.{member_name}",
                            )
                        else:
                            method = getattr(obj, member_name)
                            params = list(inspect.signature(method).parameters.values())[1:]
                            _check_parameters(
                                self,
                                member["parameters"],
                                params,
                                f"{short}.{name}.{member_name}",
                            )

    def test_all_symbols_are_bound_not_registered_unsupported(self):
        for entry in REGISTRY.get("unsupported", []):
            target = ""
            if isinstance(entry, dict):
                target = str(entry.get("symbol") or entry.get("target") or entry.get("module") or "")
            for short in THIN_MODULES:
                self.assertFalse(
                    target == f"curobo.{short}" or target.startswith(f"curobo.{short}."),
                    f"thin module symbol unexpectedly registered unsupported: {entry}",
                )
        for short, symbols in BOUND_SYMBOL_TESTS.items():
            expected = set(SURFACE["modules"][f"curobo.{short}"]["all"])
            self.assertEqual(set(symbols), expected, short)
            for test_name in symbols.values():
                self.assertTrue(hasattr(TestThinModules, test_name), test_name)

    def test_no_private_or_extra_runtime_flags_exposed(self):
        self.assertEqual(set(curobo_runtime.__all__), set(EXPECTED_RUNTIME_FLAGS))
        self.assertNotIn("kernel_launch_sm_count", curobo_runtime.__all__)
        self.assertFalse(hasattr(curobo_runtime, "kernel_launch_sm_count"))
        self.assertNotIn("kernel_launch_sm_count", dir(curobo_runtime))
        snapshot = _native.runtime_snapshot()
        self.assertNotIn("kernel_launch_sm_count", snapshot["flags"])
        with self.assertRaises(AttributeError):
            curobo_runtime.kernel_launch_sm_count = 32


class TestThinModules(unittest.TestCase):
    def setUp(self):
        self._initial_flags = _snapshot_runtime_flags()
        self.addCleanup(_restore_runtime_flags, self._initial_flags)
        self._initial_logging = (
            logging_module._default_level,
            logging_module._root_configured,
            dict(logging_module._logger_levels),
        )
        self.addCleanup(self._restore_logging, self._initial_logging)

    @staticmethod
    def _restore_logging(state):
        default_level, root_configured, levels = state
        logging_module._default_level = default_level
        logging_module._root_configured = root_configured
        logging_module._logger_levels.clear()
        logging_module._logger_levels.update(levels)

    def test_runtime_defaults_match_t1(self):
        snapshot = _native.runtime_snapshot()
        self.assertEqual(list(snapshot["flags"]), EXPECTED_RUNTIME_FLAGS)
        self.assertEqual(snapshot["flags"], EXPECTED_RUNTIME_DEFAULTS)
        self.assertEqual(_snapshot_runtime_flags(), EXPECTED_RUNTIME_DEFAULTS)
        self.assertEqual(snapshot["log_level"], "INFO")
        self.assertIs(snapshot["profiling_enabled"], False)
        self.assertEqual(snapshot["cuda_no_effect"], EXPECTED_CUDA_NO_EFFECT)
        for short in THIN_MODULES:
            self.assertEqual(
                list(sys.modules[f"curobo_py.{short}"].__all__),
                SURFACE["modules"][f"curobo.{short}"]["all"],
            )

    def test_runtime_assignment_observed_by_next_snapshot(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            curobo_runtime.debug = True
            curobo_runtime.cache_dir = first_dir
            snapshot = _native.runtime_snapshot()
            self.assertIs(snapshot["flags"]["debug"], True)
            self.assertEqual(snapshot["flags"]["cache_dir"], first_dir)
            self.assertEqual(snapshot["log_level"], "DEBUG")

            curobo_runtime.debug = False
            curobo_runtime.cache_dir = second_dir
            next_snapshot = _native.runtime_snapshot()
            self.assertIs(next_snapshot["flags"]["debug"], False)
            self.assertEqual(next_snapshot["flags"]["cache_dir"], second_dir)
            self.assertEqual(next_snapshot["log_level"], "INFO")
            self.assertIsNot(next_snapshot["flags"], snapshot["flags"])

            next_snapshot["flags"]["debug"] = True
            self.assertIs(curobo_runtime.debug, False)
            self.assertIs(_native.runtime_snapshot()["flags"]["debug"], False)

            for name in ("debug_nan", "debug_timers", "debug_trajopt", "profiler",
                         "skip_checks", "torch_compile", "torch_compile_slow", "torch_jit"):
                original = getattr(curobo_runtime, name)
                setattr(curobo_runtime, name, not original)
                self.assertIs(_native.runtime_snapshot()["flags"][name], not original, name)
                setattr(curobo_runtime, name, original)

    def test_runtime_malformed_values_rejected(self):
        for name in ("debug", "debug_nan", "profiler"):
            with self.assertRaises(ValueError):
                setattr(curobo_runtime, name, 1)
            with self.assertRaises(ValueError):
                setattr(curobo_runtime, name, "yes")
            self.assertIs(getattr(curobo_runtime, name), False)
        with self.assertRaises(ValueError):
            curobo_runtime.cache_dir = Path("/tmp/curobo")
        with self.assertRaises(ValueError):
            curobo_runtime.cache_dir = 7
        with self.assertRaises(AttributeError):
            curobo_runtime.not_a_flag = True
        with self.assertRaises(AttributeError):
            getattr(curobo_runtime, "not_a_flag")

        values = runtime_module._flag_values
        original = values["debug"]
        try:
            values["debug"] = "not-a-bool"
            with self.assertRaises(ValueError):
                _native.runtime_snapshot()
        finally:
            values["debug"] = original

    def test_cuda_flags_recorded_no_effect(self):
        baseline = _native.runtime_snapshot()
        for name in EXPECTED_CUDA_NO_EFFECT:
            original = getattr(curobo_runtime, name)
            try:
                setattr(curobo_runtime, name, not original)
                snapshot = _native.runtime_snapshot()
                self.assertIs(snapshot["flags"][name], not original)
                self.assertEqual(snapshot["log_level"], baseline["log_level"])
                self.assertEqual(snapshot["profiling_enabled"], baseline["profiling_enabled"])
                self.assertEqual(snapshot["cuda_no_effect"], EXPECTED_CUDA_NO_EFFECT)

                previous_event_timers = curobo_runtime.cuda_event_timers
                try:
                    curobo_runtime.cuda_event_timers = False
                    timer = CudaEventTimer().start()
                    time.sleep(0.005)
                    timer.checkpoint("mid")
                    time.sleep(0.005)
                    elapsed = timer.stop(final_interval="tail")
                    self.assertTrue(math.isfinite(elapsed) and elapsed > 0.0)
                    self.assertEqual(set(timer.intervals), {"mid", "tail"})
                finally:
                    curobo_runtime.cuda_event_timers = previous_event_timers
            finally:
                setattr(curobo_runtime, name, original)
        self.assertEqual(_native.runtime_snapshot()["flags"], EXPECTED_RUNTIME_DEFAULTS)

    def test_logging_levels_and_emission(self):
        with _capture_stderr() as captured:
            curobo_logging.setup_logger("info", "thin_test")
            curobo_logging.log_info("hello %s", "thin_test", "world")
            curobo_logging.log_debug("hidden debug", "thin_test")
            curobo_logging.log_warn("careful")
        text = captured.getvalue()
        self.assertIn('msg="hello world"', text)
        self.assertIn('logger="thin_test"', text)
        self.assertIn('level=INFO', text)
        self.assertIn('msg="careful"', text)
        self.assertIn('level=WARN', text)
        self.assertNotIn("hidden debug", text)

        with _capture_stderr() as captured:
            curobo_logging.setup_logger("debug", "thin_test")
            curobo_logging.log_debug("visible debug", "thin_test")
        self.assertIn('msg="visible debug"', captured.getvalue())

        with _capture_stderr() as captured:
            curobo_logging.setup_logger("error", "thin_test")
            curobo_logging.log_warn("suppressed warn", "thin_test")
        self.assertEqual(captured.getvalue(), "")

        with _capture_stderr() as captured:
            curobo_logging.setup_logger("debug", "quiet")
            curobo_logging.log_debug("visible quiet", "quiet")
            curobo_logging.log_debug("below root", "other")
        text = captured.getvalue()
        self.assertIn('msg="visible quiet"', text)
        self.assertNotIn("below root", text)

    def test_logging_default_level_and_errors(self):
        curobo_logging.setup_logger()
        with _capture_stderr() as captured:
            curobo_logging.log_info("below default", "unconfigured")
            curobo_logging.log_warn("default warn", "unconfigured")
        text = captured.getvalue()
        self.assertNotIn("below default", text)
        self.assertIn("default warn", text)
        with self.assertRaises(ValueError):
            curobo_logging.setup_logger("bogus")
        with _capture_stderr() as captured:
            with self.assertRaises(TypeError):
                curobo_logging.log_info("x", "thin_test", bogus=1)
        self.assertEqual(captured.getvalue(), "")

    def test_log_and_raise(self):
        curobo_logging.setup_logger("error", "thin_test")
        with _capture_stderr() as captured:
            with self.assertRaises(ValueError) as raised:
                curobo_logging.log_and_raise("boom %d", "thin_test", True, False, 2, 7)
        self.assertEqual(str(raised.exception), "boom %d")
        self.assertIn('msg="boom 7"', captured.getvalue())
        self.assertIn("level=ERROR", captured.getvalue())

        with _capture_stderr() as captured:
            with self.assertRaises(RuntimeError):
                curobo_logging.log_and_raise("stop", exception_type=RuntimeError)
        self.assertIn('msg="stop"', captured.getvalue())

    def test_config_io_yaml_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "config.yml")
            data = {
                "robot": "franka",
                "flags": [True, False],
                "nested": {"gain": 0.5, "offset": -2.25, "label": "hello"},
                "count": 7,
                "none": None,
            }
            curobo_config_io.write_yaml(data, path)
            loaded = curobo_config_io.load_yaml(path)
            self.assertEqual(loaded, data)
            self.assertEqual(curobo_config_io.resolve_config(path), data)
            self.assertIs(curobo_config_io.load_yaml(data), data)
            sentinel = {"already": "resolved"}
            self.assertIs(curobo_config_io.resolve_config(sentinel), sentinel)

            bad_path = os.path.join(temp_dir, "bad.yml")
            with open(bad_path, "w", encoding="utf-8") as handle:
                handle.write("a: [1, 2\n")
            with self.assertRaises(ValueError) as invalid:
                curobo_config_io.load_yaml(bad_path)
            self.assertIn("invalid YAML", str(invalid.exception))

            missing_path = os.path.join(temp_dir, "missing.yml")
            with self.assertRaises(FileNotFoundError):
                curobo_config_io.load_yaml(missing_path)
            with self.assertRaises(FileNotFoundError):
                curobo_config_io.resolve_config(missing_path)

            with self.assertRaises(ValueError):
                curobo_config_io.write_yaml({1: "non-string key"}, path)
            with self.assertRaises(ValueError):
                curobo_config_io.write_yaml({"bad": object()}, path)
            self.assertEqual(curobo_config_io.load_yaml(path), data)

    def test_config_io_merge(self):
        base = {"a": {"x": 1, "y": 2}, "z": 0}
        overlay = {"a": {"x": 9}, "z": 5, "new": 3}
        result = curobo_config_io.merge_dict_a_into_b(overlay, base)
        self.assertIs(result, base)
        self.assertEqual(base, {"a": {"x": 9, "y": 2}, "z": 5, "new": 3})
        with self.assertRaises(KeyError):
            curobo_config_io.merge_dict_a_into_b({"missing": {"x": 1}}, {})

    def test_config_io_path_helpers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertEqual(curobo_config_io.join_path("/a", "b"), "/a/b")
            self.assertEqual(curobo_config_io.join_path(Path("/a"), Path("b")), "/a/b")
            self.assertEqual(curobo_config_io.join_path("/a", "/b"), "/b")
            self.assertEqual(curobo_config_io.get_filename("/a/b/c.yml"), "c.yml")
            self.assertEqual(curobo_config_io.get_filename("/a/b/c.yml", True), "c")
            self.assertEqual(curobo_config_io.get_path_of_dir("/a/b/c.yml"), "/a/b")
            self.assertTrue(curobo_config_io.is_file_xrdf("robot.xrdf"))
            self.assertTrue(curobo_config_io.is_file_xrdf("ROBOT.XRDF"))
            self.assertFalse(curobo_config_io.is_file_xrdf("robot.yml"))
            self.assertTrue(curobo_config_io.file_exists(temp_dir))
            self.assertFalse(curobo_config_io.file_exists(os.path.join(temp_dir, "nope")))
            self.assertFalse(curobo_config_io.file_exists(None))

            for name in ("b.yml", "a.yml", "skip.txt", "a.yaml"):
                with open(os.path.join(temp_dir, name), "w", encoding="utf-8") as handle:
                    handle.write("x: 1\n")
            self.assertEqual(
                curobo_config_io.get_files_from_dir(temp_dir, [".yml", ".yaml"], "a"),
                ["a.yaml", "a.yml"],
            )

            source = os.path.join(temp_dir, "source.txt")
            with open(source, "w", encoding="utf-8") as handle:
                handle.write("payload")
            destination_dir = os.path.join(temp_dir, "copied")
            copied = curobo_config_io.copy_file_to_path(source, destination_dir)
            self.assertEqual(copied, os.path.join(destination_dir, "source.txt"))
            with open(copied, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "payload")
            with open(copied, "w", encoding="utf-8") as handle:
                handle.write("changed")
            self.assertEqual(curobo_config_io.copy_file_to_path(source, destination_dir), copied)
            with open(copied, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "changed")

    def test_timer_start_checkpoint_stop(self):
        timer = CudaEventTimer()
        self.assertIs(timer.start(), timer)
        time.sleep(0.005)
        self.assertIs(timer.checkpoint("first"), timer)
        time.sleep(0.005)
        elapsed = timer.stop(final_interval="tail")
        self.assertIsInstance(elapsed, float)
        self.assertTrue(math.isfinite(elapsed))
        self.assertGreater(elapsed, 0.0)
        intervals = timer.intervals
        self.assertEqual(set(intervals), {"first", "tail"})
        for value in intervals.values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, elapsed + 1e-4)
        self.assertAlmostEqual(intervals["first"] + intervals["tail"], elapsed, delta=1e-3)
        self.assertIsNot(intervals, timer.intervals)
        intervals["first"] = -1.0
        self.assertGreaterEqual(timer.intervals["first"], 0.0)

        timer.start()
        time.sleep(0.004)
        timer.checkpoint("loop")
        time.sleep(0.004)
        timer.checkpoint("loop")
        time.sleep(0.004)
        timer.stop()
        self.assertEqual(set(timer.intervals), {"loop"})
        self.assertGreater(timer.intervals["loop"], 0.0)
        self.assertTrue(math.isfinite(timer.intervals["loop"]))

        fresh = CudaEventTimer()
        self.assertEqual(fresh.stop(), 0.0)
        self.assertEqual(fresh.intervals, {})

    def test_timer_errors_and_cuda_streams(self):
        timer = CudaEventTimer().start()
        with self.assertRaises(ValueError):
            timer.checkpoint("")
        with self.assertRaises(ValueError):
            timer.checkpoint(None)
        with self.assertRaises(ValueError):
            timer.stop(final_interval="")
        stream = object()
        with self.assertRaises(RuntimeError) as error:
            CudaEventTimer().start(stream=stream)
        self.assertIn("CUDA streams", str(error.exception))
        with self.assertRaises(RuntimeError):
            timer.checkpoint("x", stream=stream)
        with self.assertRaises(RuntimeError):
            timer.stop(stream=stream)

    def test_no_torch_or_pyyaml_imported(self):
        self.assertNotIn("yaml", sys.modules)
        script = (
            "import tempfile, os\n"
            "import curobo_py._native as native\n"
            "from curobo_py import runtime, config_io, logging as clog, profiling\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    p = os.path.join(d, 'x.yml')\n"
            "    config_io.write_yaml({'a': 1, 'b': [0.5, True]}, p)\n"
            "    assert config_io.load_yaml(p) == {'a': 1, 'b': [0.5, True]}\n"
            "assert native.runtime_snapshot()['flags']['debug'] is runtime.debug\n"
            "clog.setup_logger('warning')\n"
            "t = profiling.CudaEventTimer().start()\n"
            "t.checkpoint('x')\n"
            "t.stop()\n"
            "import sys\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
            "assert 'yaml' not in sys.modules, 'yaml was imported'\n"
            "print('NO_OPTIONAL_IMPORTS_OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("NO_OPTIONAL_IMPORTS_OK", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
