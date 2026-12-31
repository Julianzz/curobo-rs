#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create clean venvs and verify curobo-py wheel install scenarios.

Scenarios:
- ``numpy-only``: fresh venv with the core wheel only; expects numpy>=2,<3 and
  no torch/viser distributions.
- ``optional-packages``: fresh venv installing the core wheel with the
  ``torch,viser`` extras; if the extras cannot be resolved from the local
  cache/wheelhouse or network, writes a blocked record with the exact command
  and returns the blocked exit code (never a pass).
- ``core-shim``: fresh venv with the core wheel and the optional ``curobo``
  shim wheel, checking forwarding identity.

Each install tries the local uv cache offline first and then the configured
index when needed. Exit codes: 0 all scenarios pass, 3 at least one scenario is
blocked and none failed, 1 at least one scenario failed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BLOCKED_EXIT = 3
FAILURE_EXIT = 1

DEFAULT_MODULES = (
    "batch_motion_planner",
    "collision_checking",
    "config_io",
    "content",
    "inverse_kinematics",
    "kinematics",
    "logging",
    "model_predictive_control",
    "motion_planner",
    "motion_retargeter",
    "optim",
    "perception",
    "profiling",
    "robot_builder",
    "robot_parser",
    "rollout",
    "runtime",
    "scene",
    "servo",
    "sphere_fit",
    "trajectory_optimizer",
    "trajectory_timeopt",
    "types",
    "viewer",
)

NETWORK_MARKERS = (
    "failed to download",
    "network",
    "connection",
    "timed out",
    "timeout",
    "dns",
    "resolve host",
    "certificate",
    "temporary failure",
    "could not connect",
)


@dataclass
class InstallOutcome:
    """Result of installing requirements into one clean venv."""

    success: bool
    blocked: bool
    commands: list[str]
    output: str
    reason: str


def _clean_env() -> dict[str, str]:
    """Return a subprocess environment without host Python or content overrides."""
    env = os.environ.copy()
    for name in (
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "CUROBO_CONTENT_ROOT",
    ):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run a command, recording it, and convert a timeout into a completed result."""
    print(f"+ {shlex.join(cmd)}", flush=True)
    try:
        return subprocess.run(
            cmd,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
        return subprocess.CompletedProcess(
            cmd,
            124,
            stdout,
            f"{stderr}\nTIMEOUT after {timeout}s",
        )


def _output_tail(result: subprocess.CompletedProcess[str], lines: int = 30) -> str:
    """Join the last lines of a completed process's stdout and stderr."""
    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return "\n".join(combined.splitlines()[-lines:])


def _print_result(label: str, result: subprocess.CompletedProcess[str]) -> None:
    """Print a short result summary for a step command."""
    print(f"{label} rc={result.returncode} command={shlex.join(result.args)}", flush=True)
    if result.returncode != 0:
        tail = _output_tail(result)
        if tail:
            print(tail, flush=True)


def _venv_python(venv: Path) -> Path:
    """Return the interpreter path inside a POSIX virtual environment."""
    return venv / "bin" / "python"


def _base_python(requested: str | None) -> Path:
    """Return the interpreter used to create clean venvs."""
    if requested:
        return Path(requested)
    base_bin = Path(sys.base_prefix) / "bin" / "python"
    if base_bin.exists() and Path(sys.base_prefix) != Path(sys.prefix):
        return base_bin
    return Path(sys.executable)


def _create_venv(
    backend: str,
    uv: str | None,
    base_python: Path,
    venv: Path,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Create a clean virtual environment with uv or the venv module."""
    if backend == "uv":
        assert uv is not None
        return _run(
            [uv, "venv", "--python", str(base_python), str(venv)],
            env=env,
            cwd=venv.parent,
            timeout=timeout,
        )
    return _run(
        [str(base_python), "-m", "venv", str(venv)],
        env=env,
        cwd=venv.parent,
        timeout=timeout,
    )


def _classify_blocked(result: subprocess.CompletedProcess[str]) -> bool:
    """Return True when an install failure looks like unavailable packages or network."""
    combined = f"{result.stdout}\n{result.stderr}".lower()
    return any(marker in combined for marker in NETWORK_MARKERS)


def _install(
    backend: str,
    uv: str | None,
    venv_python: Path,
    requirements: list[str],
    env: dict[str, str],
    timeout: float,
) -> InstallOutcome:
    """Install requirements, trying the uv cache offline before the package index."""
    commands: list[str] = []
    if backend == "uv":
        assert uv is not None
        offline = [
            uv,
            "pip",
            "install",
            "--offline",
            "--python",
            str(venv_python),
            *requirements,
        ]
        commands.append(shlex.join(offline))
        offline_result = _run(offline, env=env, cwd=venv_python.parent, timeout=timeout)
        _print_result("INSTALL_OFFLINE", offline_result)
        if offline_result.returncode == 0:
            return InstallOutcome(
                True,
                False,
                commands,
                _output_tail(offline_result, 10),
                "installed from local uv cache",
            )
        online = [uv, "pip", "install", "--python", str(venv_python), *requirements]
        commands.append(shlex.join(online))
        online_result = _run(online, env=env, cwd=venv_python.parent, timeout=timeout)
        _print_result("INSTALL_ONLINE", online_result)
        if online_result.returncode == 0:
            return InstallOutcome(
                True,
                False,
                commands,
                _output_tail(online_result, 10),
                "installed from package index",
            )
        blocked = _classify_blocked(online_result)
        return InstallOutcome(
            False,
            blocked,
            commands,
            _output_tail(online_result),
            "could not resolve requirements"
            if blocked
            else "install command failed",
        )
    pip_install = [
        str(venv_python),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        *requirements,
    ]
    commands.append(shlex.join(pip_install))
    pip_result = _run(pip_install, env=env, cwd=venv_python.parent, timeout=timeout)
    _print_result("INSTALL_PIP", pip_result)
    if pip_result.returncode == 0:
        return InstallOutcome(
            True,
            False,
            commands,
            _output_tail(pip_result, 10),
            "installed with pip",
        )
    blocked = _classify_blocked(pip_result)
    return InstallOutcome(
        False,
        blocked,
        commands,
        _output_tail(pip_result),
        "could not resolve requirements" if blocked else "install command failed",
    )


def _write_blocked_record(
    path: Path,
    scenario: str,
    outcome: InstallOutcome,
) -> None:
    """Append a blocked record naming the scenario, exact commands, and reason."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"BLOCKED scenario={scenario} timestamp={datetime.now().isoformat(timespec='seconds')}",
        f"reason={outcome.reason}",
    ]
    lines.extend(f"command={command}" for command in outcome.commands)
    lines.append(f"output={outcome.output}")
    lines.append("")
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"BLOCKED_RECORD={path}", flush=True)


def _hash_tree(root: Path) -> dict[str, str]:
    """Return a sorted mapping of POSIX relative path to SHA-256 for files under root."""
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def _write_source_manifest(work_dir: Path, source_configs: Path) -> Path | None:
    """Write a manifest of the repo source configs for the clean-venv comparison."""
    if not source_configs.is_dir():
        print(
            "SOURCE_CONFIGS_MANIFEST=absent (sdist fallback: bundled manifest only)",
            flush=True,
        )
        return None
    hashes = _hash_tree(source_configs)
    lines = [
        "# curobo_py source configs manifest\n",
        "# format: sha256, two spaces, path relative to content/configs\n",
    ]
    lines.extend(f"{digest}  {relative}\n" for relative, digest in hashes.items())
    manifest_path = work_dir / "source_configs_manifest.sha256"
    manifest_path.write_text("".join(lines), encoding="utf-8")
    print(
        f"SOURCE_CONFIGS_MANIFEST={manifest_path} files={len(hashes)}",
        flush=True,
    )
    return manifest_path


def _build_shim_wheel(
    shim_source: Path,
    work_dir: Path,
    backend: str,
    uv: str | None,
    env: dict[str, str],
    timeout: float,
) -> Path:
    """Build the pure-Python curobo shim wheel from a copy of its source dir."""
    copy_dir = work_dir / "shim-src"
    if not copy_dir.exists():
        shutil.copytree(
            shim_source,
            copy_dir,
            ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__"),
        )
    out_dir = work_dir / "shim-dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "uv":
        assert uv is not None
        command = [
            uv,
            "build",
            "--wheel",
            "--no-create-gitignore",
            "--out-dir",
            str(out_dir),
            str(copy_dir),
        ]
    else:
        command = [
            str(sys.executable),
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            str(copy_dir),
            "-w",
            str(out_dir),
        ]
    result = _run(command, env=env, cwd=work_dir, timeout=timeout)
    _print_result("SHIM_BUILD", result)
    if result.returncode != 0:
        raise RuntimeError(
            f"shim wheel build failed rc={result.returncode}: {_output_tail(result)}"
        )
    wheels = sorted(out_dir.glob("curobo-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one shim wheel in {out_dir}, found {wheels}")
    return wheels[0]


def _verify_installed(
    venv_python: Path,
    verify_script: Path,
    work_dir: Path,
    modules: list[str],
    source_manifest: Path | None,
    *,
    check_shim: bool,
    expect_distributions: list[str],
    env: dict[str, str],
    timeout: float,
) -> str:
    """Run verify_installed.py inside the clean venv and return the success summary."""
    neutral_dir = work_dir / "neutral-cwd"
    neutral_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(venv_python),
        str(verify_script),
        "--modules",
        ",".join(modules),
        "--expected-version",
        "0.1.0",
    ]
    if source_manifest is not None:
        command += ["--source-manifest", str(source_manifest)]
    if check_shim:
        command.append("--check-shim")
    for distribution in expect_distributions:
        command += ["--expect-distribution", distribution]
    result = _run(command, env=env, cwd=neutral_dir, timeout=timeout)
    _print_result("VERIFY", result)
    if result.returncode != 0 or "VERIFY_INSTALL_OK" not in result.stdout:
        raise RuntimeError(
            f"verify_installed failed rc={result.returncode}: {_output_tail(result)}"
        )
    for line in result.stdout.splitlines():
        if line.startswith("VERIFY_INSTALL_OK "):
            return line
    raise RuntimeError("verify_installed did not print VERIFY_INSTALL_OK")


def _scenario_requirements(
    scenario: str,
    wheel: Path,
    shim_wheel: Path | None,
) -> tuple[list[str], bool, list[str]]:
    """Return requirements, check_shim flag, and expected optional distributions."""
    if scenario == "numpy-only":
        return [str(wheel.resolve())], False, []
    if scenario == "optional-packages":
        extras = f"curobo-py[torch,viser] @ {wheel.resolve().as_uri()}"
        return [extras], False, ["torch", "viser"]
    if scenario == "core-shim":
        if shim_wheel is None:
            raise RuntimeError("core-shim requires --shim-wheel or --shim-source")
        return [str(wheel.resolve()), str(shim_wheel.resolve())], True, []
    raise ValueError(f"unknown scenario: {scenario}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--shim-wheel", type=Path, default=None)
    parser.add_argument("--shim-source", type=Path, default=None)
    parser.add_argument(
        "--scenario",
        choices=("numpy-only", "optional-packages", "core-shim", "all"),
        default="all",
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--verify-script", type=Path, default=None)
    parser.add_argument("--python", default=None)
    parser.add_argument("--venv-backend", choices=("auto", "uv", "pip"), default="auto")
    parser.add_argument(
        "--blocked-record",
        type=Path,
        default=Path(tempfile.gettempdir()) / "curobo-py-wheel-install-blocked.txt",
    )
    parser.add_argument(
        "--source-configs",
        type=Path,
        default=None,
        help="source curobo/content/configs for hash comparison (omit for sdist fallback)",
    )
    parser.add_argument("--modules", default=",".join(DEFAULT_MODULES))
    parser.add_argument("--timeout", type=float, default=900.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested install scenarios and return the aggregate exit code."""
    args = _build_parser().parse_args(argv)
    wheel = args.wheel.resolve()
    if not wheel.is_file():
        print(f"wheel not found: {wheel}", file=sys.stderr)
        return FAILURE_EXIT

    uv = shutil.which("uv")
    backend = args.venv_backend
    if backend == "auto":
        backend = "uv" if uv is not None else "pip"
    if backend == "uv" and uv is None:
        print("uv was requested but is not on PATH", file=sys.stderr)
        return FAILURE_EXIT

    verify_script = (
        args.verify_script.resolve()
        if args.verify_script is not None
        else Path(__file__).resolve().parent / "verify_installed.py"
    )
    if not verify_script.is_file():
        print(f"verify script not found: {verify_script}", file=sys.stderr)
        return FAILURE_EXIT

    crate_root = Path(__file__).resolve().parents[2]
    repo_root = Path(__file__).resolve().parents[5]
    source_configs = args.source_configs
    if source_configs is None:
        source_configs = repo_root / "curobo" / "content" / "configs"

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="curobo-py-wheel-install-"))
        cleanup = True

    env = _clean_env()
    base_python = _base_python(args.python)
    modules = [name.strip() for name in args.modules.split(",") if name.strip()]
    scenarios = (
        ["numpy-only", "optional-packages", "core-shim"]
        if args.scenario == "all"
        else [args.scenario]
    )
    statuses: dict[str, str] = {}
    shim_wheel = args.shim_wheel.resolve() if args.shim_wheel is not None else None
    shim_source = args.shim_source.resolve() if args.shim_source is not None else None
    if shim_wheel is None and shim_source is None:
        default_shim = crate_root / "shim"
        if default_shim.is_dir():
            shim_source = default_shim

    try:
        source_manifest = _write_source_manifest(work_dir, source_configs)
        if "core-shim" in scenarios and shim_wheel is None:
            if shim_source is None:
                raise RuntimeError("core-shim requires --shim-wheel or --shim-source")
            shim_wheel = _build_shim_wheel(
                shim_source,
                work_dir,
                backend,
                uv,
                env,
                args.timeout,
            )

        for scenario in scenarios:
            print(f"=== SCENARIO {scenario} ===", flush=True)
            try:
                venv = work_dir / f"venv-{scenario}"
                create_result = _create_venv(
                    backend, uv, base_python, venv, env, args.timeout
                )
                _print_result("VENV_CREATE", create_result)
                if create_result.returncode != 0:
                    raise RuntimeError(
                        f"venv creation failed rc={create_result.returncode}: "
                        f"{_output_tail(create_result)}"
                    )
                venv_python = _venv_python(venv)
                requirements, check_shim, expect_distributions = _scenario_requirements(
                    scenario, wheel, shim_wheel
                )
                outcome = _install(
                    backend, uv, venv_python, requirements, env, args.timeout
                )
                if not outcome.success:
                    if outcome.blocked:
                        _write_blocked_record(args.blocked_record, scenario, outcome)
                        statuses[scenario] = "BLOCKED"
                        print(
                            f"SCENARIO {scenario}: BLOCKED reason={outcome.reason} "
                            f"commands={outcome.commands}",
                            flush=True,
                        )
                        continue
                    raise RuntimeError(
                        f"install failed rc: {outcome.reason}: {outcome.output}"
                    )
                summary = _verify_installed(
                    venv_python,
                    verify_script,
                    work_dir,
                    modules,
                    source_manifest,
                    check_shim=check_shim,
                    expect_distributions=expect_distributions,
                    env=env,
                    timeout=args.timeout,
                )
                statuses[scenario] = "PASS"
                print(f"SCENARIO {scenario}: PASS {summary}", flush=True)
            except Exception as error:
                statuses[scenario] = "FAIL"
                print(f"SCENARIO {scenario}: FAIL reason={error}", flush=True)
    finally:
        if cleanup:
            shutil.rmtree(work_dir, ignore_errors=True)
        removed = not work_dir.exists()
        print(f"CLEANUP work_dir={work_dir} removed={removed}", flush=True)

    if any(status == "FAIL" for status in statuses.values()):
        return FAILURE_EXIT
    if any(status == "BLOCKED" for status in statuses.values()):
        return BLOCKED_EXIT
    return 0 if len(statuses) == len(scenarios) else FAILURE_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
