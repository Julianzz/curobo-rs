# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the curobo-py wheel contents, metadata, config hashes, and clean installs.

The wheel-content checks use ``maturin build`` plus the standard-library
``zipfile``/``unzip`` views only and run without network access. The clean-venv
matrix scripts install the wheel into:

- a numpy-only venv with no torch;
- an optional-packages venv with the ``torch,viser`` extras when available
  (an unavailable package resource is recorded blocked, never passed);
- a core + optional ``curobo`` shim venv.

By default this test builds the maturin dev profile so it can reuse
``maturin develop`` artifacts. Set ``CUROBO_PY_WHEEL_PROFILE=release`` to build
the optimized wheel, or ``CUROBO_PY_WHEEL=<path>`` to test an existing wheel
(the T39 evidence runs the clean-venv matrix against the release wheel).

Config hash comparison fallback: in a repository checkout the bundled wheel
configs are compared with ``curobo/content/configs`` through a source manifest.
When the source tree is unavailable (an sdist install), the verifier falls back
to comparing bundled config files against the bundled manifest only and reports
that fallback explicitly instead of claiming the source comparison ran.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from email.parser import Parser
from pathlib import Path
from typing import Any

CRATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
CARGO_MANIFEST = CRATE_ROOT / "Cargo.toml"
SOURCE_CONFIGS = REPO_ROOT / "curobo" / "content" / "configs"
REPO_LICENSE = REPO_ROOT / "LICENSE"
SHIM_ROOT = CRATE_ROOT / "shim"
API_SURFACE = json.loads(
    (CRATE_ROOT / "tests" / "api_surface.json").read_text(encoding="utf-8")
)
MODULES = sorted(
    {entry.split(".", 1)[1] for entry in API_SURFACE["top_level_modules"]} | {"content"}
)
WHEEL_INSTALL_DIR = Path(__file__).resolve().parent / "wheel_install"
INSTALL_SCRIPT = WHEEL_INSTALL_DIR / "clean_venv_install.py"
VERIFY_SCRIPT = WHEEL_INSTALL_DIR / "verify_installed.py"
EXPECTED_CONFIG_COUNT = 27
CONFIG_PREFIX = "curobo_py/content/configs/"
MANIFEST_MEMBER = "curobo_py/content/configs_manifest.sha256"
SUPPORTED_PYTHON_TAGS = {"cp310", "cp311", "cp312"}
MAX_WHEEL_BYTES = 20 * 1024 * 1024


def _load_verify_module() -> Any:
    spec = importlib.util.spec_from_file_location("t39_verify_installed", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFY = _load_verify_module()


def _find_maturin() -> list[str]:
    override = os.environ.get("CUROBO_PY_MATURIN")
    if override:
        return [override]
    sibling = Path(sys.executable).with_name("maturin")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return [str(sibling)]
    found = shutil.which("maturin")
    if found:
        return [found]
    raise AssertionError(
        "maturin not found; run this test from the project venv or set CUROBO_PY_MATURIN"
    )


def _build_core_wheel(out_dir: Path, profile: str) -> Path:
    maturin = _find_maturin()
    command = [
        *maturin,
        "build",
        "-m",
        str(CARGO_MANIFEST),
        "--out",
        str(out_dir),
    ]
    if profile == "release":
        command.append("--release")
    elif profile == "dev":
        command += ["--profile", "dev"]
    else:
        command += ["--profile", profile]
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env["PYO3_PYTHON"] = sys.executable
    if Path(sys.prefix) != Path(sys.base_prefix):
        env["VIRTUAL_ENV"] = sys.prefix
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=1800,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"maturin build failed rc={result.returncode}: {command}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    wheels = sorted(out_dir.glob("curobo_py-*.whl"))
    if len(wheels) != 1:
        raise AssertionError(f"expected one curobo_py wheel in {out_dir}, found {wheels}")
    return wheels[0]


def _wheel_tags(wheel_path: Path) -> tuple[str, str, str]:
    parts = wheel_path.name[: -len(".whl")].split("-")
    if len(parts) == 5:
        filename, _version, python_tag, abi_tag, platform_tag = parts
    elif len(parts) == 6:
        filename, _version, _build, python_tag, abi_tag, platform_tag = parts
    else:
        raise AssertionError(f"unexpected wheel filename: {wheel_path.name}")
    if filename != "curobo_py":
        raise AssertionError(f"unexpected wheel distribution name: {filename}")
    return python_tag, abi_tag, platform_tag


def _platform_family(tag: str) -> str | None:
    if tag.startswith("macosx_") and tag.endswith("_arm64"):
        return "macos-arm64"
    if tag.endswith("_x86_64") and (
        tag.startswith("manylinux")
        or tag.startswith("musllinux")
        or tag.startswith("linux_")
    ):
        return "linux-x86_64"
    return None


def _host_platform_family() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        return "macos-arm64"
    if system == "Linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    return f"{system}-{machine}"


def _write_manifest(configs_dir: Path, dest: Path) -> Path:
    entries: dict[str, str] = {}
    for path in sorted(configs_dir.rglob("*")):
        if path.is_file():
            relative = path.relative_to(configs_dir).as_posix()
            entries[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = ["# test source configs manifest\n"]
    lines.extend(f"{digest}  {relative}\n" for relative, digest in entries.items())
    dest.write_text("".join(lines), encoding="utf-8")
    return dest


def _tampered_wheel(source: Path, dest: Path) -> Path:
    target = f"{CONFIG_PREFIX}scene/collision_table.yml"
    replaced = False
    with zipfile.ZipFile(source) as source_zip:
        record_name = next(
            name
            for name in source_zip.namelist()
            if name.endswith(".dist-info/RECORD")
        )
        tampered_data = source_zip.read(target) + b"\n# tampered\n"
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(tampered_data).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        with zipfile.ZipFile(dest, "w") as out_zip:
            for info in source_zip.infolist():
                data = source_zip.read(info.filename)
                if info.filename == target:
                    data = tampered_data
                    replaced = True
                elif info.filename == record_name:
                    lines = []
                    for line in data.decode("utf-8").splitlines(keepends=True):
                        if line.startswith(f"{target},"):
                            lines.append(
                                f"{target},sha256={digest},{len(tampered_data)}\n"
                            )
                        else:
                            lines.append(line)
                    data = "".join(lines).encode("utf-8")
                out_zip.writestr(info.filename, data, compress_type=info.compress_type)
    if not replaced:
        raise AssertionError(f"config {target} not found in {source}")
    return dest


class WheelContentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._wheel_temp_dir: str | None = None
        provided = os.environ.get("CUROBO_PY_WHEEL")
        if provided:
            cls.wheel = Path(provided).resolve()
            if not cls.wheel.is_file():
                raise AssertionError(f"CUROBO_PY_WHEEL does not exist: {cls.wheel}")
            cls.wheel_origin = f"provided:{cls.wheel}"
        else:
            cls._wheel_temp_dir = tempfile.mkdtemp(prefix="t39-wheel-build-")
            profile = os.environ.get("CUROBO_PY_WHEEL_PROFILE", "dev")
            cls.wheel = _build_core_wheel(Path(cls._wheel_temp_dir), profile)
            cls.wheel_origin = f"built-profile:{profile}"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._wheel_temp_dir is not None:
            shutil.rmtree(cls._wheel_temp_dir, ignore_errors=True)

    def _run_matrix(
        self,
        *,
        wheel: Path | None = None,
        scenario: str = "numpy-only",
        timeout: float = 600.0,
    ) -> tuple[subprocess.CompletedProcess[str], str, list[str]]:
        with tempfile.TemporaryDirectory(prefix="t39-matrix-") as temp_dir:
            temp = Path(temp_dir)
            blocked_path = temp / "blocked-records.txt"
            command = [
                sys.executable,
                str(INSTALL_SCRIPT),
                "--wheel",
                str(wheel or self.wheel),
                "--scenario",
                scenario,
                "--verify-script",
                str(VERIFY_SCRIPT),
                "--source-configs",
                str(SOURCE_CONFIGS),
                "--modules",
                ",".join(MODULES),
                "--blocked-record",
                str(blocked_path),
            ]
            if scenario == "core-shim":
                command += ["--shim-source", str(SHIM_ROOT)]
            env = os.environ.copy()
            env.pop("CUROBO_CONTENT_ROOT", None)
            env.pop("PYTHONPATH", None)
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                cwd=str(temp),
                env=env,
                timeout=timeout,
                check=False,
            )
            blocked = (
                blocked_path.read_text(encoding="utf-8")
                if blocked_path.is_file()
                else ""
            )
            return result, blocked, command

    def test_wheel_layout_excludes_assets_and_shim_and_bundles_configs(self) -> None:
        with zipfile.ZipFile(self.wheel) as archive:
            names = [
                info.filename for info in archive.infolist() if not info.is_dir()
            ]
        dist_info = "curobo_py-0.1.0.dist-info"
        top_level = {name.split("/", 1)[0] for name in names if "/" in name}
        self.assertEqual(top_level, {"curobo_py", dist_info})

        self.assertFalse(
            [name for name in names if name == "curobo" or name.startswith("curobo/")],
            "core wheel must not bundle the curobo shim package",
        )
        self.assertFalse(
            [name for name in names if "shim" in Path(name).parts],
            "core wheel must not bundle shim files",
        )
        self.assertFalse(
            [name for name in names if "assets" in Path(name).parts],
            "core wheel must not bundle the 83 MB assets tree",
        )
        self.assertLess(
            self.wheel.stat().st_size,
            MAX_WHEEL_BYTES,
            f"wheel {self.wheel} is unexpectedly large (assets bundled?)",
        )

        config_entries = sorted(
            name[len(CONFIG_PREFIX) :]
            for name in names
            if name.startswith(CONFIG_PREFIX)
        )
        self.assertEqual(len(config_entries), EXPECTED_CONFIG_COUNT)
        self.assertIn(MANIFEST_MEMBER, names)
        self.assertIn("curobo_py/content/__init__.py", names)
        self.assertIn("curobo_py/__init__.py", names)
        self.assertIn("curobo_py/kinematics.py", names)
        native_entries = [
            name
            for name in names
            if name.startswith("curobo_py/_native.") and name.endswith((".so", ".pyd"))
        ]
        self.assertEqual(len(native_entries), 1, native_entries)

    def test_wheel_metadata_license_extras_and_platform_bounds(self) -> None:
        dist_info = "curobo_py-0.1.0.dist-info"
        with zipfile.ZipFile(self.wheel) as archive:
            metadata = Parser().parsestr(
                archive.read(f"{dist_info}/METADATA").decode("utf-8")
            )
            wheel_metadata = Parser().parsestr(
                archive.read(f"{dist_info}/WHEEL").decode("utf-8")
            )
            license_path = f"{dist_info}/licenses/LICENSE"
            self.assertIn(license_path, archive.namelist())
            license_bytes = archive.read(license_path)

        self.assertEqual(metadata["Name"], "curobo-py")
        self.assertEqual(metadata["Version"], "0.1.0")
        self.assertEqual(metadata["License-Expression"], "Apache-2.0")
        self.assertEqual(metadata["License-File"], "LICENSE")
        self.assertIn(b"Apache License", license_bytes)
        self.assertIn(b"Version 2.0", license_bytes)
        if REPO_LICENSE.is_file():
            self.assertEqual(license_bytes, REPO_LICENSE.read_bytes())

        requires_python = metadata["Requires-Python"].replace(" ", "")
        self.assertEqual(requires_python, ">=3.10,<3.13")
        requirements = metadata.get_all("Requires-Dist") or []
        mandatory = [
            requirement
            for requirement in requirements
            if "extra ==" not in requirement.lower()
        ]
        self.assertEqual(len(mandatory), 1, mandatory)
        self.assertRegex(
            mandatory[0].replace(" ", ""),
            r"^numpy>=2,<3$",
        )
        self.assertTrue(
            all(
                "; extra ==" in requirement
                for requirement in requirements
                if requirement not in mandatory
            ),
            requirements,
        )
        extras = set(metadata.get_all("Provides-Extra") or [])
        self.assertEqual(extras, {"torch", "viser"})
        self.assertEqual(
            set(requirements) - set(mandatory),
            {"torch ; extra == 'torch'", "viser ; extra == 'viser'"},
        )

        python_tag, abi_tag, platform_tag = _wheel_tags(self.wheel)
        self.assertIn(python_tag, SUPPORTED_PYTHON_TAGS)
        self.assertEqual(
            python_tag, f"cp{sys.version_info.major}{sys.version_info.minor}"
        )
        self.assertEqual(sys.version_info.major, 3)
        self.assertIn(sys.version_info.minor, {10, 11, 12})
        self.assertEqual(abi_tag, python_tag)
        family = _platform_family(platform_tag)
        host_family = _host_platform_family()
        self.assertIn(
            host_family,
            {"macos-arm64", "linux-x86_64"},
            f"unsupported host platform for wheel bounds: {host_family}",
        )
        self.assertEqual(family, host_family, f"wheel platform tag {platform_tag}")
        self.assertEqual(wheel_metadata["Root-Is-Purelib"], "false")
        self.assertIn(f"{python_tag}-{abi_tag}-{platform_tag}", wheel_metadata.get_all("Tag") or [])

    def test_bundled_config_hashes_match_source_and_tampering_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t39-config-check-") as temp_dir:
            temp = Path(temp_dir)
            content_root = temp / "site" / "curobo_py" / "content"
            with zipfile.ZipFile(self.wheel) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    if info.filename.startswith(CONFIG_PREFIX):
                        relative = info.filename[len(CONFIG_PREFIX) :]
                        target = content_root / "configs" / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(info))
                    elif info.filename == MANIFEST_MEMBER:
                        content_root.mkdir(parents=True, exist_ok=True)
                        (content_root / "configs_manifest.sha256").write_bytes(
                            archive.read(info)
                        )

            fallback = VERIFY.verify_configs(content_root, None)
            self.assertEqual(fallback["configs"], str(EXPECTED_CONFIG_COUNT))
            self.assertEqual(
                fallback["config_source_comparison"],
                "sdist-fallback-bundled-manifest-only",
            )
            if SOURCE_CONFIGS.is_dir():
                source_manifest = _write_manifest(
                    SOURCE_CONFIGS, temp / "source_manifest.sha256"
                )
                summary = VERIFY.verify_configs(content_root, source_manifest)
                self.assertEqual(summary["configs"], str(EXPECTED_CONFIG_COUNT))
                self.assertEqual(
                    summary["config_source_comparison"],
                    "compared-to-source-checkout",
                )
                tampered_source = temp / "tampered_source_manifest.sha256"
                lines = source_manifest.read_text(encoding="utf-8").splitlines(
                    keepends=True
                )
                tampered_source.write_text(
                    "".join(
                        (
                            ("0" if line[0] != "0" else "1") + line[1:]
                            if line.endswith("robot/franka.yml\n")
                            else line
                        )
                        for line in lines
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(AssertionError) as source_context:
                    VERIFY.verify_configs(content_root, tampered_source)
                self.assertIn("robot/franka.yml", str(source_context.exception))

            tampered_root = temp / "tampered" / "curobo_py" / "content"
            shutil.copytree(content_root, tampered_root)
            victim = tampered_root / "configs" / "scene" / "collision_table.yml"
            victim.write_bytes(victim.read_bytes() + b"\n# tampered\n")
            with self.assertRaises(AssertionError) as context:
                VERIFY.verify_configs(tampered_root, None)
            message = str(context.exception)
            self.assertIn("scene/collision_table.yml", message)
            self.assertIn("hash mismatch", message)

    def test_clean_numpy_only_venv_install(self) -> None:
        result, blocked, command = self._run_matrix(scenario="numpy-only")
        combined = result.stdout + result.stderr
        if result.returncode == 3:
            self.assertIn("command=", blocked)
            self.assertIn("numpy", blocked)
            self.skipTest(
                f"BLOCKED: numpy could not be resolved for {command}; record={blocked}"
            )
        self.assertEqual(result.returncode, 0, f"{command}\n{combined}")
        self.assertIn("SCENARIO numpy-only: PASS", combined)
        self.assertIn("VERIFY_INSTALL_OK", combined)
        self.assertIn("configs=27", combined)
        expected_source_comparison = (
            "compared-to-source-checkout"
            if SOURCE_CONFIGS.is_dir()
            else "sdist-fallback-bundled-manifest-only"
        )
        self.assertIn(
            f"config_source_comparison={expected_source_comparison}", combined
        )
        self.assertIn(
            "missing_assets_error=names-CUROBO_CONTENT_ROOT-and-nvidia-curobo",
            combined,
        )
        self.assertIn("optional_distributions=none", combined)
        self.assertNotIn("SCENARIO numpy-only: BLOCKED", combined)

    def test_tampered_wheel_fails_clean_venv_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t39-tampered-wheel-") as temp_dir:
            tampered = _tampered_wheel(
                self.wheel, Path(temp_dir) / self.wheel.name
            )
            result, blocked, command = self._run_matrix(
                wheel=tampered, scenario="numpy-only"
            )
        combined = result.stdout + result.stderr
        self.assertEqual(result.returncode, 1, f"{command}\n{combined}")
        self.assertNotEqual(result.returncode, 3)
        self.assertIn("SCENARIO numpy-only: FAIL", combined)
        self.assertIn("hash mismatch", combined)
        self.assertIn("scene/collision_table.yml", combined)
        self.assertFalse(blocked)

    def test_clean_core_shim_venv_install(self) -> None:
        result, blocked, command = self._run_matrix(scenario="core-shim")
        combined = result.stdout + result.stderr
        if result.returncode == 3:
            self.assertIn("command=", blocked)
            self.skipTest(
                f"BLOCKED: core-shim install could not resolve numpy for {command}; "
                f"record={blocked}"
            )
        self.assertEqual(result.returncode, 0, f"{command}\n{combined}")
        self.assertIn("SCENARIO core-shim: PASS", combined)
        self.assertIn("VERIFY_INSTALL_OK", combined)
        self.assertIn("shim=forwarding-identity-ok", combined)
        expected_source_comparison = (
            "compared-to-source-checkout"
            if SOURCE_CONFIGS.is_dir()
            else "sdist-fallback-bundled-manifest-only"
        )
        self.assertIn(
            f"config_source_comparison={expected_source_comparison}", combined
        )

    def test_optional_packages_venv_when_available(self) -> None:
        result, blocked, command = self._run_matrix(
            scenario="optional-packages", timeout=900.0
        )
        combined = result.stdout + result.stderr
        if result.returncode == 3:
            self.assertIn("command=", blocked)
            self.assertIn("torch", blocked.lower())
            self.skipTest(
                f"BLOCKED: optional torch/viser extras unavailable for {command}; "
                f"record={blocked}"
            )
        self.assertEqual(result.returncode, 0, f"{command}\n{combined}")
        self.assertIn("SCENARIO optional-packages: PASS", combined)
        self.assertIn("VERIFY_INSTALL_OK", combined)
        self.assertIn("optional_distributions=torch,viser", combined)
        self.assertNotIn("optional_versions=none", combined)


if __name__ == "__main__":
    unittest.main()
