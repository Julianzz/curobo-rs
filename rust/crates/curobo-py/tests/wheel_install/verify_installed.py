#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a clean-venv installation of the curobo-py wheel.

Run this script with the clean venv's Python from a neutral working directory.
It imports only the installed package and the standard library and checks:

- ``curobo_py``, ``curobo_py._native``, ``curobo_py.kinematics`` and every
  configured public module import without importing torch;
- ``curobo_py.__version__`` matches ``importlib.metadata.version("curobo-py")``
  and the expected version, and the package resolves inside the venv;
- the installed numpy version satisfies the wheel's ``>=2,<3`` bound;
- the bundled content configs (27 files) match ``configs_manifest.sha256`` and,
  when ``--source-manifest`` is supplied, the source checkout manifest;
- content helpers resolve bundled robot configs and external assets; missing
  assets raise a clear ``FileNotFoundError`` naming ``CUROBO_CONTENT_ROOT`` and
  ``nvidia-curobo``;
- with ``--check-shim`` the optional ``curobo`` shim forwards all requested
  modules and ``__version__`` to the same ``curobo_py`` objects.

Source-config hash fallback: when the wheel is verified from an sdist or from
any environment without a repository checkout, the caller omits
``--source-manifest``. The script then verifies the installed config files
against the bundled manifest only and reports that fallback; it never claims
the source-tree comparison ran.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType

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

EXPECTED_ALL = [
    "get_content_root",
    "get_assets_path",
    "get_configs_path",
    "get_robot_configs_path",
    "get_task_configs_path",
    "get_scene_configs_path",
    "list_available_robots",
    "get_robot_path",
]

EXPECTED_ROBOTS = [
    "dual_ur10e",
    "franka",
    "simple_mimic_robot",
    "unitree_g1",
    "unitree_g1_29dof",
    "unitree_g1_29dof_retarget",
    "ur10e",
]

OPTIONAL_DISTRIBUTIONS = ("torch", "viser")
CONTENT_MANIFEST_NAME = "configs_manifest.sha256"
EXPECTED_CONFIG_COUNT = 27


def _parse_manifest(text: str) -> dict[str, str]:
    """Parse a ``sha256  relative/path`` manifest into a sorted mapping."""
    hashes: dict[str, str] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise AssertionError(f"invalid manifest line {line_number}: {raw_line!r}")
        digest, relative = parts[0], parts[1].strip()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise AssertionError(f"invalid sha256 digest at line {line_number}: {digest!r}")
        if (
            not relative
            or relative.startswith("/")
            or "\\" in relative
            or ".." in Path(relative).parts
        ):
            raise AssertionError(f"invalid manifest path at line {line_number}: {relative!r}")
        if relative in hashes:
            raise AssertionError(f"duplicate manifest entry at line {line_number}: {relative!r}")
        hashes[relative] = digest
    return dict(sorted(hashes.items()))


def _hash_tree(root: Path) -> dict[str, str]:
    """Return a sorted mapping of POSIX relative path to SHA-256 for files under root."""
    assert root.is_dir(), f"directory not found: {root}"
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def _diff_hashes(actual: dict[str, str], expected: dict[str, str]) -> list[str]:
    """Describe missing, extra, and mismatched paths between two hash mappings."""
    drift: list[str] = []
    for relative in sorted(set(actual) | set(expected)):
        actual_hash = actual.get(relative)
        expected_hash = expected.get(relative)
        if actual_hash is None:
            drift.append(f"missing: {relative}")
        elif expected_hash is None:
            drift.append(f"extra: {relative}")
        elif actual_hash != expected_hash:
            drift.append(
                f"hash mismatch: {relative} actual={actual_hash} expected={expected_hash}"
            )
    return drift


def verify_configs(content_root: Path, source_manifest: Path | None) -> dict[str, str]:
    """Verify installed config hashes against the bundled manifest and optional source."""
    configs = content_root / "configs"
    manifest_path = content_root / CONTENT_MANIFEST_NAME
    assert configs.is_dir(), f"bundled config directory missing: {configs}"
    assert manifest_path.is_file(), f"bundled config manifest missing: {manifest_path}"

    bundled = _hash_tree(configs)
    assert len(bundled) == EXPECTED_CONFIG_COUNT, (
        f"expected {EXPECTED_CONFIG_COUNT} bundled config files, found {len(bundled)}"
    )
    manifest = _parse_manifest(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == EXPECTED_CONFIG_COUNT, (
        f"expected {EXPECTED_CONFIG_COUNT} manifest entries, found {len(manifest)}"
    )
    drift = _diff_hashes(bundled, manifest)
    assert not drift, f"installed configs drift from bundled manifest: {drift}"

    if source_manifest is not None:
        assert source_manifest.is_file(), f"source config manifest missing: {source_manifest}"
        source = _parse_manifest(source_manifest.read_text(encoding="utf-8"))
        assert len(source) == EXPECTED_CONFIG_COUNT, (
            f"expected {EXPECTED_CONFIG_COUNT} source manifest entries, found {len(source)}"
        )
        drift = _diff_hashes(bundled, source)
        assert not drift, f"installed configs drift from source checkout: {drift}"
        comparison = "compared-to-source-checkout"
    else:
        comparison = "sdist-fallback-bundled-manifest-only"

    return {"configs": str(len(bundled)), "config_source_comparison": comparison}


def verify_imports(
    modules: list[str],
    expected_version: str,
    expected_distributions: list[str],
) -> dict[str, str]:
    """Check required imports, version metadata, venv location, numpy bound, and torch isolation."""
    import curobo_py
    import curobo_py._native
    import curobo_py.kinematics
    import numpy

    package_file = Path(curobo_py.__file__).resolve()
    venv_prefix = Path(sys.prefix).resolve()
    assert package_file.is_relative_to(venv_prefix), (
        f"curobo_py resolved outside the venv: {package_file} (prefix {venv_prefix})"
    )

    installed_version = importlib.metadata.version("curobo-py")
    assert curobo_py.__version__ == expected_version, (
        f"curobo_py.__version__={curobo_py.__version__!r} != {expected_version!r}"
    )
    assert installed_version == expected_version, (
        f"distribution version {installed_version!r} != {expected_version!r}"
    )

    for module in modules:
        importlib.import_module(f"curobo_py.{module}")

    assert "torch" not in sys.modules, "importing curobo_py modules must not import torch"

    numpy_version = numpy.__version__
    numpy_parts = numpy_version.split(".")
    assert len(numpy_parts) >= 2 and numpy_parts[0].isdigit(), (
        f"unexpected numpy version string: {numpy_version!r}"
    )
    assert int(numpy_parts[0]) == 2, f"numpy must satisfy >=2,<3; found {numpy_version}"
    numpy_dist_version = importlib.metadata.version("numpy")
    assert numpy_dist_version == numpy_version, (
        f"numpy distribution version {numpy_dist_version!r} != imported {numpy_version!r}"
    )

    expected = set(expected_distributions)
    optional_versions: dict[str, str] = {}
    for name in sorted(expected):
        distribution = importlib.metadata.distribution(name)
        assert distribution.version, f"distribution {name} has no version"
        optional_versions[name] = distribution.version
    for name in OPTIONAL_DISTRIBUTIONS:
        if name in expected:
            continue
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        raise AssertionError(f"unexpected optional distribution installed: {name}")

    return {
        "version": expected_version,
        "modules": str(len(modules)),
        "numpy": numpy_version,
        "optional_distributions": ",".join(sorted(expected)) or "none",
        "optional_versions": ",".join(
            f"{name}={version}" for name, version in sorted(optional_versions.items())
        )
        or "none",
    }


def verify_content(content_module: ModuleType) -> dict[str, str]:
    """Check content helpers, asset resolution error text, and the external-assets happy path."""
    content = content_module
    assert list(content.__all__) == EXPECTED_ALL, f"content.__all__={list(content.__all__)}"
    assert content.list_available_robots() == EXPECTED_ROBOTS, (
        f"unexpected robot list: {content.list_available_robots()}"
    )

    franka = content.get_robot_path("franka")
    assert franka.is_file() and franka.name == "franka.yml", f"franka config missing: {franka}"
    assert content.get_robot_path("franka.yml").resolve() == franka.resolve()

    content_root = content.get_content_root()
    assert not (content_root / "assets").exists(), "bundled package must not contain assets/"
    assert content.get_configs_path() == content_root / "configs"
    assert content.get_robot_configs_path() == content.get_configs_path() / "robot"
    assert content.get_task_configs_path() == content.get_configs_path() / "task"
    assert content.get_scene_configs_path() == content.get_configs_path() / "scene"

    try:
        importlib.metadata.distribution("nvidia-curobo")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise AssertionError("clean venv unexpectedly has nvidia-curobo installed")

    previous_root = os.environ.pop("CUROBO_CONTENT_ROOT", None)
    try:
        try:
            content.get_assets_path()
        except FileNotFoundError as error:
            message = str(error)
            assert "CUROBO_CONTENT_ROOT" in message, message
            assert "nvidia-curobo" in message, message
            assert "assets" in message, message
        else:
            raise AssertionError("get_assets_path() resolved assets without a source")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            os.environ["CUROBO_CONTENT_ROOT"] = str(root)
            try:
                content.get_assets_path()
            except FileNotFoundError as error:
                message = str(error)
                assert "CUROBO_CONTENT_ROOT" in message, message
                assert "assets" in message, message
            else:
                raise AssertionError("invalid CUROBO_CONTENT_ROOT was accepted")

            assets = root / "assets"
            assets.mkdir()
            resolved = content.get_assets_path()
            assert resolved == assets.resolve(), f"resolved {resolved} != {assets.resolve()}"
            assert resolved != (content_root / "assets").resolve()
    finally:
        if previous_root is not None:
            os.environ["CUROBO_CONTENT_ROOT"] = previous_root
        else:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)

    return {
        "content_helpers": str(len(EXPECTED_ALL)),
        "robots": str(len(EXPECTED_ROBOTS)),
        "missing_assets_error": "names-CUROBO_CONTENT_ROOT-and-nvidia-curobo",
    }


def verify_shim(modules: list[str], expected_version: str) -> dict[str, str]:
    """Check the optional curobo shim forwards the same module and class objects."""
    import curobo
    import curobo.content as shim_content
    import curobo.motion_planner as shim_motion_planner
    import curobo_py
    import curobo_py.content as core_content
    import curobo_py.motion_planner as core_motion_planner

    assert curobo.__version__ == expected_version == curobo_py.__version__
    assert shim_motion_planner.MotionPlanner is core_motion_planner.MotionPlanner
    assert shim_motion_planner.MotionPlannerCfg is core_motion_planner.MotionPlannerCfg
    assert shim_content.get_configs_path() is core_content.get_configs_path()

    for module in modules:
        shim_module = importlib.import_module(f"curobo.{module}")
        core_module = importlib.import_module(f"curobo_py.{module}")
        assert shim_module is core_module, f"shim module identity mismatch: {module}"

    assert "torch" not in sys.modules
    return {"shim": "forwarding-identity-ok"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expected-version", default="0.1.0")
    parser.add_argument("--modules", default=",".join(DEFAULT_MODULES))
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="manifest generated from curobo/content/configs (omit for sdist fallback)",
    )
    parser.add_argument("--check-shim", action="store_true")
    parser.add_argument(
        "--expect-distribution",
        action="append",
        default=[],
        help="optional distribution that must be installed in this venv (repeatable)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run all clean-install checks and print a single summary line."""
    args = _build_parser().parse_args(argv)
    modules = [name.strip() for name in args.modules.split(",") if name.strip()]
    assert modules, "module list must not be empty"

    summary: dict[str, str] = {}
    summary.update(verify_imports(modules, args.expected_version, args.expect_distribution))

    import curobo_py.content as content

    summary.update(verify_content(content))
    summary.update(verify_configs(Path(content.get_content_root()), args.source_manifest))
    if args.check_shim:
        summary.update(verify_shim(modules, args.expected_version))
    else:
        summary["shim"] = "not-checked"

    fields = " ".join(f"{key}={value}" for key, value in summary.items())
    print(f"VERIFY_INSTALL_OK {fields}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
