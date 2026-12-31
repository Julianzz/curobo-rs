# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: ConfigIO/Logging/Profiling/Runtime through curobo_py thin modules."""

from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

from curobo_py import _native
from curobo_py import config_io, logging as curobo_logging, profiling, runtime

EXPECTED_FLAGS = [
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


def _exercise_config_io() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "config.yml")
        data: Dict[str, Any] = {
            "robot": "franka",
            "flags": [True, False],
            "nested": {"gain": 0.5, "offset": -2.25, "label": "hello"},
            "count": 7,
            "none": None,
        }
        config_io.write_yaml(data, path)
        assert config_io.load_yaml(path) == data
        assert config_io.resolve_config(path) == data
        assert config_io.load_yaml(data) is data

        base = {"a": {"x": 1, "y": 2}, "z": 0}
        overlay = {"a": {"x": 9}, "z": 5, "new": 3}
        assert config_io.merge_dict_a_into_b(overlay, base) is base
        assert base == {"a": {"x": 9, "y": 2}, "z": 5, "new": 3}
        assert config_io.join_path("/a", "b") == "/a/b"
        assert config_io.get_filename("/a/b/c.yml") == "c.yml"
        assert config_io.get_filename("/a/b/c.yml", True) == "c"
        assert config_io.get_path_of_dir("/a/b/c.yml") == "/a/b"
        assert config_io.is_file_xrdf("robot.xrdf")
        assert not config_io.is_file_xrdf("robot.yml")
        assert config_io.file_exists(temp_dir)

        bad_path = os.path.join(temp_dir, "bad.yml")
        Path(bad_path).write_text("a: [1, 2\n", encoding="utf-8")
        try:
            config_io.load_yaml(bad_path)
        except ValueError as error:
            assert "invalid YAML" in str(error)
        else:
            raise AssertionError("invalid YAML must raise ValueError")
        try:
            config_io.load_yaml(os.path.join(temp_dir, "missing.yml"))
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing YAML must raise FileNotFoundError")


def _exercise_logging() -> None:
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        curobo_logging.setup_logger("info", "migration")
        curobo_logging.log_info("hello %s", "migration", "world")
        curobo_logging.log_debug("hidden debug", "migration")
        curobo_logging.log_warn("careful")
    text = buffer.getvalue()
    assert 'msg="hello world"' in text
    assert 'logger="migration"' in text
    assert "level=INFO" in text
    assert 'msg="careful"' in text
    assert "hidden debug" not in text

    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        try:
            curobo_logging.log_and_raise("stop", exception_type=RuntimeError)
        except RuntimeError as error:
            assert str(error) == "stop"
        else:
            raise AssertionError("log_and_raise must raise")
    assert 'msg="stop"' in buffer.getvalue()
    assert "level=ERROR" in buffer.getvalue()


def _exercise_profiling() -> None:
    timer = profiling.CudaEventTimer()
    assert timer.start() is timer
    time.sleep(0.004)
    assert timer.checkpoint("first") is timer
    time.sleep(0.004)
    elapsed = timer.stop(final_interval="tail")
    assert isinstance(elapsed, float) and math.isfinite(elapsed) and elapsed > 0.0
    intervals = timer.intervals
    assert set(intervals) == {"first", "tail"}
    assert abs(intervals["first"] + intervals["tail"] - elapsed) <= 1e-3
    try:
        profiling.CudaEventTimer().start(stream=object())
    except RuntimeError as error:
        assert "CUDA streams" in str(error)
    else:
        raise AssertionError("CUDA stream argument must be rejected")


def _exercise_runtime() -> None:
    previous = {name: getattr(runtime, name) for name in EXPECTED_FLAGS}
    try:
        snapshot = _native.runtime_snapshot()
        assert list(snapshot["flags"]) == EXPECTED_FLAGS
        assert list(runtime.__all__) == EXPECTED_FLAGS
        with tempfile.TemporaryDirectory() as cache_dir:
            runtime.debug = True
            runtime.cache_dir = cache_dir
            updated = _native.runtime_snapshot()
            assert updated["flags"]["debug"] is True
            assert updated["flags"]["cache_dir"] == cache_dir
            assert updated["log_level"] == "DEBUG"
            runtime.cuda_graphs = False
            cuda_snapshot = _native.runtime_snapshot()
            assert cuda_snapshot["flags"]["cuda_graphs"] is False
            assert "cuda_graphs" in cuda_snapshot["cuda_no_effect"]
            try:
                runtime.debug = "yes"
            except ValueError:
                pass
            else:
                raise AssertionError("runtime flags must reject non-bool values")
    finally:
        for name, value in previous.items():
            setattr(runtime, name, value)


def main() -> None:
    """Exercise config YAML, logging, host timer, and runtime flag snapshots."""
    _exercise_config_io()
    _exercise_logging()
    _exercise_profiling()
    _exercise_runtime()
    assert "torch" not in sys.modules
    assert "yaml" not in sys.modules
    assert "scipy" not in sys.modules
    print("PASS migration flow: config_io_logging_profiling_runtime")


if __name__ == "__main__":
    main()
