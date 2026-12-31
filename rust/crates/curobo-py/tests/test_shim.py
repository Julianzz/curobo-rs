# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the optional pure-Python ``curobo`` import shim distribution."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CRATE_ROOT = Path(__file__).resolve().parents[1]
SHIM_ROOT = CRATE_ROOT / "shim"
SHIM_PACKAGE = SHIM_ROOT / "curobo"
SURFACE = json.loads((CRATE_ROOT / "tests" / "api_surface.json").read_text(encoding="utf-8"))
MODULES = sorted(
    {entry.split(".", 1)[1] for entry in SURFACE["top_level_modules"]} | {"content"}
)


def _run_python(
    code: str,
    *,
    extra_paths: tuple[Path, ...] = (),
    flags: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """Run Python from a temp cwd with the shim first on PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SHIM_ROOT), *(str(path) for path in extra_paths)]
    )
    env.pop("CUROBO_CONTENT_ROOT", None)
    with tempfile.TemporaryDirectory() as temp_dir:
        return subprocess.run(
            [sys.executable, *flags, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            cwd=temp_dir,
        )


def _write_distribution(
    site: Path,
    name: str,
    version: str = "0.0.0",
    metadata_text: str | None = None,
    create_metadata: bool = True,
) -> Path:
    """Create fake dist-info metadata for ``name`` under ``site``."""
    dist_info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir(parents=True)
    metadata_path = dist_info / "METADATA"
    if metadata_text is not None:
        metadata_path.write_text(metadata_text, encoding="utf-8")
    elif create_metadata:
        metadata_path.write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )
    return dist_info


class ShimSourceLayoutTest(unittest.TestCase):
    def test_forwarding_table_matches_api_surface(self) -> None:
        self.assertEqual(len(SURFACE["top_level_modules"]), 23)
        self.assertEqual(len(MODULES), 24)
        actual = sorted(
            path.stem for path in SHIM_PACKAGE.glob("*.py") if path.name != "__init__.py"
        )
        self.assertEqual(actual, MODULES)
        self.assertTrue((SHIM_PACKAGE / "__init__.py").is_file())

    def test_forwarding_modules_are_thin_aliases_without_implementation(self) -> None:
        for name in MODULES:
            path = SHIM_PACKAGE / f"{name}.py"
            source = path.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", source, name)
            tree = ast.parse(source, filename=str(path))
            for node in tree.body:
                self.assertNotIsInstance(node, ast.FunctionDef, name)
                self.assertNotIsInstance(node, ast.AsyncFunctionDef, name)
                self.assertNotIsInstance(node, ast.ClassDef, name)

            imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
            self.assertEqual(len(imports), 1, name)
            self.assertEqual(imports[0].module, "curobo_py", name)
            self.assertEqual(len(imports[0].names), 1, name)
            self.assertEqual(imports[0].names[0].name, name)
            self.assertEqual(imports[0].names[0].asname, "_implementation")

            plain_imports = [
                alias.name
                for node in tree.body
                if isinstance(node, ast.Import)
                for alias in node.names
            ]
            self.assertIn("sys", plain_imports, name)

            assignment = tree.body[-1]
            self.assertIsInstance(assignment, ast.Assign, name)
            self.assertEqual(
                ast.unparse(assignment.targets[0]), "sys.modules[__name__]", name
            )
            self.assertEqual(ast.unparse(assignment.value), "_implementation", name)

    def test_shim_sources_never_import_curobo(self) -> None:
        for path in sorted(SHIM_PACKAGE.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "curobo", path.name)
                        self.assertFalse(alias.name.startswith("curobo."), path.name)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    self.assertNotEqual(module, "curobo", path.name)
                    self.assertFalse(module.startswith("curobo."), path.name)

    def test_pyproject_metadata_and_apache_license(self) -> None:
        text = (SHIM_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        try:
            import tomllib
        except ModuleNotFoundError:
            tomllib = None
        if tomllib is not None:
            data = tomllib.loads(text)
            project = data["project"]
            self.assertEqual(project["name"], "curobo")
            self.assertEqual(project["requires-python"], ">=3.10,<3.13")
            self.assertEqual(project["dependencies"], ["curobo-py"])
            self.assertNotIn("optional-dependencies", project)
            license_value = project["license"]
            if isinstance(license_value, dict):
                self.assertEqual(license_value.get("text"), "Apache-2.0")
            else:
                self.assertEqual(license_value, "Apache-2.0")
            self.assertNotIn("torch", json.dumps(project).lower())
            self.assertEqual(
                data["build-system"]["build-backend"], "setuptools.build_meta"
            )
        else:
            self.assertIn('name = "curobo"', text)
            self.assertIn('requires-python = ">=3.10,<3.13"', text)
            self.assertIn('dependencies = ["curobo-py"]', text)
            self.assertIn("Apache-2.0", text)
            self.assertNotIn("torch", text.lower())

        license_text = (SHIM_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0", license_text)

    def test_shim_is_not_part_of_core_python_package(self) -> None:
        core_python = CRATE_ROOT / "python"
        self.assertFalse((core_python / "curobo").exists())
        self.assertFalse((core_python / "curobo_py" / "curobo").exists())
        self.assertNotIn(core_python.resolve(), SHIM_ROOT.resolve().parents)
        core_pyproject = (CRATE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('python-source = "python"', core_pyproject)
        self.assertNotIn("shim", core_pyproject)


class ShimImportTest(unittest.TestCase):
    def test_import_via_shim_preserves_identity_and_does_not_require_torch(self) -> None:
        script = f"""
import importlib
import sys

import curobo
import curobo_py

assert curobo.__version__ == curobo_py.__version__
assert isinstance(curobo.__version__, str) and curobo.__version__
assert "torch" not in sys.modules, "torch imported by the curobo shim"
assert list(curobo.__all__) == ["__version__"]

expected_core_all = [
    "__version__",
    "IkSolution",
    "Mapper",
    "Planner",
    "PlannerSolution",
    "Robot",
    "Scene",
    "version",
]
assert list(curobo_py.__all__) == expected_core_all

for name in {MODULES!r}:
    shim_module = importlib.import_module("curobo." + name)
    core_module = importlib.import_module("curobo_py." + name)
    assert shim_module is core_module, name
    assert getattr(curobo, name) is core_module, name
    assert shim_module.__name__ == "curobo_py." + name, (name, shim_module.__name__)
    assert "torch" not in sys.modules, "torch imported by curobo." + name

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
import curobo_py.motion_planner as core_motion_planner
assert MotionPlanner is core_motion_planner.MotionPlanner
assert MotionPlannerCfg is core_motion_planner.MotionPlannerCfg
assert curobo.motion_planner.MotionPlanner is curobo_py.motion_planner.MotionPlanner

import curobo.content as shim_content
import curobo_py.content as core_content
assert shim_content is core_content
assert shim_content.get_configs_path() is core_content.get_configs_path()
assert shim_content.get_configs_path is core_content.get_configs_path
for helper in core_content.__all__:
    assert getattr(shim_content, helper) is getattr(core_content, helper), helper
assert shim_content.get_robot_path("franka.yml") == core_content.get_robot_path("franka.yml")
assert list(curobo_py.__all__) == expected_core_all
assert "torch" not in sys.modules, "torch imported after content checks"

print("SHIM_FORWARDING_OK", len({MODULES!r}), curobo.__version__)
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            torch_site = Path(temp_dir)
            (torch_site / "torch.py").write_text(
                "raise AssertionError('torch must not be imported by the curobo shim')\n",
                encoding="utf-8",
            )
            result = _run_python(script, extra_paths=(torch_site,))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SHIM_FORWARDING_OK 24", result.stdout)

    def test_importing_core_alone_does_not_import_shim(self) -> None:
        script = """
import sys

import curobo_py
import curobo_py.content

assert "curobo" not in sys.modules, "core import pulled in the curobo shim"
assert "torch" not in sys.modules, "core import pulled in torch"
print("CORE_WITHOUT_SHIM_OK")
"""
        result = _run_python(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CORE_WITHOUT_SHIM_OK", result.stdout)

    def test_import_without_curobo_py_raises_clear_importerror(self) -> None:
        script = """
import sys

try:
    import curobo
except ImportError as exc:
    message = str(exc)
    assert "curobo-py" in message, message
    assert "curobo" in message, message
    assert "curobo" not in sys.modules, "failed import stayed in sys.modules"
    assert "torch" not in sys.modules
    print("MISSING_CORE_IMPORTERROR_OK")
else:
    raise AssertionError("import curobo succeeded without curobo_py installed")
"""
        result = _run_python(script, flags=("-S",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MISSING_CORE_IMPORTERROR_OK", result.stdout)

    def test_nvidia_curobo_metadata_conflict_raises_clear_importerror(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            site = Path(temp_dir) / "site"
            _write_distribution(site, "nvidia-curobo", "0.0.0")
            script = """
import sys

try:
    import curobo
except ImportError as exc:
    message = str(exc)
    lowered = message.lower()
    for token in (
        "nvidia-curobo",
        "mutually exclusive",
        "uninstall",
        "separate python environments",
    ):
        assert token in lowered, (token, message)
    assert "curobo" not in sys.modules, "failed import stayed in sys.modules"
    assert "torch" not in sys.modules
    print("CONFLICT_IMPORTERROR_OK")
else:
    raise AssertionError("import curobo succeeded with nvidia-curobo metadata installed")
"""
            result = _run_python(script, extra_paths=(site,), flags=("-S",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CONFLICT_IMPORTERROR_OK", result.stdout)

    def test_conflict_check_queries_importlib_metadata_for_nvidia_curobo(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            site = Path(temp_dir) / "site"
            _write_distribution(site, "nvidia-curobo", "0.0.0")
            script = """
import importlib.metadata

real_distribution = importlib.metadata.distribution
requested = []


def recording_distribution(name):
    requested.append(name)
    return real_distribution(name)


importlib.metadata.distribution = recording_distribution
try:
    import curobo
except ImportError as exc:
    assert "nvidia-curobo" in str(exc)
else:
    raise AssertionError("expected ImportError from conflict check")
finally:
    importlib.metadata.distribution = real_distribution
assert requested == ["nvidia-curobo"], requested
print("METADATA_DETECTION_OK")
"""
            result = _run_python(script, extra_paths=(site,), flags=("-S",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("METADATA_DETECTION_OK", result.stdout)

    def test_malformed_nvidia_curobo_metadata_raises_clear_importerror(self) -> None:
        cases = {
            "missing_metadata": {"create_metadata": False},
            "malformed_metadata": {"metadata_text": "not a valid metadata line\n"},
        }
        for label, kwargs in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                site = Path(temp_dir) / "site"
                _write_distribution(site, "nvidia-curobo", "0.0.0", **kwargs)
                script = """
import sys

try:
    import curobo
except ImportError as exc:
    lowered = str(exc).lower()
    assert "nvidia-curobo" in lowered, str(exc)
    assert ("installed" in lowered) or ("could not be read" in lowered), str(exc)
    assert "curobo" not in sys.modules
    print("MALFORMED_METADATA_IMPORTERROR_OK")
else:
    raise AssertionError("import curobo succeeded with malformed nvidia-curobo metadata")
"""
                result = _run_python(script, extra_paths=(site,), flags=("-S",))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("MALFORMED_METADATA_IMPORTERROR_OK", result.stdout)

        with tempfile.TemporaryDirectory() as temp_dir:
            site = Path(temp_dir) / "site"
            dist_info = _write_distribution(site, "nvidia-curobo", "0.0.0", create_metadata=False)
            (dist_info / "METADATA").mkdir()
            script = """
import sys

try:
    import curobo
except ImportError as exc:
    lowered = str(exc).lower()
    assert "nvidia-curobo" in lowered, str(exc)
    assert ("installed" in lowered) or ("could not be read" in lowered), str(exc)
    assert "curobo" not in sys.modules
    print("UNREADABLE_METADATA_IMPORTERROR_OK")
else:
    raise AssertionError("import curobo succeeded with unreadable nvidia-curobo metadata")
"""
            result = _run_python(script, extra_paths=(site,), flags=("-S",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("UNREADABLE_METADATA_IMPORTERROR_OK", result.stdout)

    def test_curobo_distribution_metadata_alone_is_not_a_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            site = Path(temp_dir) / "site"
            _write_distribution(site, "curobo", "0.1.0")
            script = """
import curobo
import curobo_py

assert curobo.__version__ == curobo_py.__version__
print("SHIM_DISTRIBUTION_ALONE_OK")
"""
            result = _run_python(script, extra_paths=(site,))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SHIM_DISTRIBUTION_ALONE_OK", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
