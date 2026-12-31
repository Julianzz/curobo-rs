# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import curobo_py.content as content

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = (
    REPO_ROOT / "rust" / "crates" / "curobo-py" / "scripts" / "sync_content_configs.py"
)
SOURCE_CONFIGS = REPO_ROOT / "curobo" / "content" / "configs"
CONTENT_ROOT = Path(content.__file__).resolve().parent
MANIFEST_PATH = CONTENT_ROOT / "configs_manifest.sha256"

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


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("t12_sync_content_configs", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SYNC = _load_sync_module()


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _missing_distribution(name: str):
    raise importlib.metadata.PackageNotFoundError(name)


class ContentHelpersTest(unittest.TestCase):
    def test_public_surface_and_paths(self):
        self.assertEqual(list(content.__all__), EXPECTED_ALL)
        for name in EXPECTED_ALL:
            self.assertTrue(callable(getattr(content, name)), name)
        self.assertEqual(list(inspect.signature(content.get_assets_path).parameters), [])
        self.assertEqual(list(inspect.signature(content.get_robot_path).parameters), ["robot_name"])

        root = content.get_content_root()
        self.assertEqual(root.resolve(), CONTENT_ROOT)
        self.assertTrue(root.is_dir())
        self.assertFalse((root / "assets").exists())

        configs = content.get_configs_path()
        self.assertEqual(configs, root / "configs")
        self.assertTrue(configs.is_dir())
        self.assertEqual(content.get_robot_configs_path(), configs / "robot")
        self.assertEqual(content.get_task_configs_path(), configs / "task")
        self.assertEqual(content.get_scene_configs_path(), configs / "scene")
        for directory in (
            content.get_robot_configs_path(),
            content.get_task_configs_path(),
            content.get_scene_configs_path(),
        ):
            self.assertTrue(directory.is_dir(), directory)
        self.assertTrue((content.get_robot_configs_path() / "franka.yml").is_file())
        self.assertTrue((content.get_scene_configs_path() / "collision_table.yml").is_file())
        self.assertTrue((content.get_task_configs_path() / "ik" / "lbfgs_ik.yml").is_file())

    def test_list_available_robots_exact_stems(self):
        robots = content.list_available_robots()
        self.assertEqual(robots, EXPECTED_ROBOTS)
        self.assertEqual(len(robots), 7)
        self.assertNotIn("ur10e.xrdf", robots)
        self.assertNotIn("ur10e.xrdf", [stem for stem in robots])
        self.assertTrue((content.get_robot_configs_path() / "ur10e.xrdf").is_file())
        for robot in robots:
            self.assertTrue((content.get_robot_configs_path() / f"{robot}.yml").is_file())

    def test_get_robot_path_resolves_relative_names_from_bundled_configs(self):
        expected = content.get_robot_configs_path() / "franka.yml"
        self.assertEqual(content.get_robot_path("franka"), expected)
        self.assertEqual(content.get_robot_path("franka.yml"), expected)
        self.assertEqual(content.get_robot_path("franka.yml").resolve(), expected.resolve())
        self.assertTrue(expected.is_file())
        self.assertEqual(
            content.get_robot_path("ur10e"),
            content.get_robot_configs_path() / "ur10e.yml",
        )
        with self.assertRaises(FileNotFoundError) as context:
            content.get_robot_path("missing_robot")
        message = str(context.exception)
        self.assertIn("missing_robot", message)
        self.assertIn("franka", message)
        with self.assertRaises(ValueError):
            content.get_robot_path("")


class ConfigsManifestTest(unittest.TestCase):
    def test_manifest_matches_bundled_configs_and_source_directory(self):
        self.assertTrue(MANIFEST_PATH.is_file())
        manifest = SYNC.parse_manifest(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 27)
        bundled = _hash_tree(content.get_configs_path())
        self.assertEqual(len(bundled), 27)
        drift = sorted(
            key for key in set(bundled) | set(manifest) if bundled.get(key) != manifest.get(key)
        )
        self.assertEqual(drift, [], f"bundled configs drift from manifest: {drift}")
        self.assertEqual(bundled, manifest)

        self.assertTrue(SOURCE_CONFIGS.is_dir(), f"source configs missing: {SOURCE_CONFIGS}")
        source = _hash_tree(SOURCE_CONFIGS)
        self.assertEqual(len(source), 27)
        self.assertEqual(source, manifest)
        self.assertEqual(source, bundled)

    def test_tampered_config_copy_fails_manifest_hash_check(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            copy = Path(temp_dir) / "configs"
            shutil.copytree(content.get_configs_path(), copy)
            manifest = SYNC.parse_manifest(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.assertEqual(_hash_tree(copy), manifest)
            victim = copy / "scene" / "collision_table.yml"
            victim.write_bytes(victim.read_bytes() + b"\n# tampered\n")
            actual = _hash_tree(copy)
            drift = sorted(
                key for key in set(actual) | set(manifest) if actual.get(key) != manifest.get(key)
            )
            self.assertEqual(drift, ["scene/collision_table.yml"])


class SyncScriptTest(unittest.TestCase):
    def test_default_check_passes_on_worktree(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASSED", result.stdout)
        self.assertIn("27 files", result.stdout)

    def test_sync_is_deterministic_and_check_detects_tampering(self):
        self.assertTrue(SOURCE_CONFIGS.is_dir())
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            dest_a = temp / "a" / "configs"
            manifest_a = temp / "a" / "configs_manifest.sha256"
            dest_b = temp / "b" / "configs"
            manifest_b = temp / "b" / "configs_manifest.sha256"

            SYNC.sync_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            SYNC.sync_configs(SOURCE_CONFIGS, dest_b, manifest_b)
            self.assertEqual(manifest_a.read_bytes(), manifest_b.read_bytes())
            self.assertEqual(manifest_a.read_bytes(), MANIFEST_PATH.read_bytes())
            self.assertEqual(_hash_tree(dest_a), _hash_tree(SOURCE_CONFIGS))
            self.assertEqual(SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a), [])

            SYNC.sync_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            self.assertEqual(manifest_a.read_bytes(), MANIFEST_PATH.read_bytes())
            self.assertEqual(SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a), [])

            extra = dest_a / "robot" / "stale.yml"
            extra.write_text("stale\n", encoding="utf-8")
            issues = SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            self.assertTrue(any("stale.yml" in issue for issue in issues), issues)
            SYNC.sync_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            self.assertFalse(extra.exists())
            self.assertEqual(SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a), [])

            bundled = dest_a / "robot" / "franka.yml"
            original = bundled.read_bytes()
            bundled.write_bytes(original + b"\n# tampered\n")
            issues = SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            self.assertTrue(any("robot/franka.yml" in issue for issue in issues), issues)
            self.assertEqual(bundled.read_bytes(), original + b"\n# tampered\n")

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--check",
                    "--source",
                    str(SOURCE_CONFIGS),
                    "--dest",
                    str(dest_a),
                    "--manifest",
                    str(manifest_a),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            combined = result.stdout + result.stderr
            self.assertIn("FAILED", combined)
            self.assertIn("robot/franka.yml", combined)
            self.assertEqual(bundled.read_bytes(), original + b"\n# tampered\n")

            SYNC.sync_configs(SOURCE_CONFIGS, dest_a, manifest_a)
            self.assertEqual(bundled.read_bytes(), original)
            self.assertEqual(SYNC.check_configs(SOURCE_CONFIGS, dest_a, manifest_a), [])

            manifest_lines = manifest_a.read_text(encoding="utf-8").splitlines(keepends=True)
            tampered_lines = []
            replaced = False
            for line in manifest_lines:
                if line.endswith("robot/franka.yml\n") and not replaced:
                    digest, relative = line.split("  ", 1)
                    alternate = ("0" if digest[0] != "0" else "1") + digest[1:]
                    tampered_lines.append(f"{alternate}  {relative}")
                    replaced = True
                else:
                    tampered_lines.append(line)
            self.assertTrue(replaced)
            bad_manifest = temp / "bad_manifest.sha256"
            bad_manifest.write_text("".join(tampered_lines), encoding="utf-8")
            issues = SYNC.check_configs(SOURCE_CONFIGS, dest_a, bad_manifest)
            self.assertTrue(any("robot/franka.yml" in issue for issue in issues), issues)

            malformed = temp / "malformed.sha256"
            malformed.write_text("not-a-valid-line\n", encoding="utf-8")
            issues = SYNC.check_configs(SOURCE_CONFIGS, dest_a, malformed)
            self.assertTrue(any("malformed.sha256" in issue for issue in issues), issues)
            with self.assertRaises(ValueError) as context:
                SYNC.parse_manifest("not-a-valid-line\n")
            self.assertIn("line 1", str(context.exception))


class AssetResolutionTest(unittest.TestCase):
    def _set_content_root_env(self, value: str | None) -> None:
        previous = os.environ.get("CUROBO_CONTENT_ROOT")
        if value is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = value

        def restore() -> None:
            if previous is None:
                os.environ.pop("CUROBO_CONTENT_ROOT", None)
            else:
                os.environ["CUROBO_CONTENT_ROOT"] = previous

        self.addCleanup(restore)

    def _prepend_sys_path(self, path: Path) -> None:
        entry = str(path)
        sys.path.insert(0, entry)

        def restore() -> None:
            if entry in sys.path:
                sys.path.remove(entry)

        self.addCleanup(restore)

    def _make_fake_distribution(
        self, site: Path, distribution_name: str, version: str
    ) -> Path:
        dist_info = site / f"{distribution_name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {distribution_name}\nVersion: {version}\n",
            encoding="utf-8",
        )
        assets = site / "curobo" / "content" / "assets"
        assets.mkdir(parents=True)
        (assets / "marker.txt").write_text("fake assets\n", encoding="utf-8")
        return assets

    def test_assets_from_temp_content_root_and_content_root_invariant(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            assets = root / "assets"
            (assets / "robot" / "franka").mkdir(parents=True)
            (assets / "marker.txt").write_text("ok\n", encoding="utf-8")
            self._set_content_root_env(str(root))
            with mock.patch(
                "curobo_py.content.importlib.metadata.distribution",
                side_effect=_missing_distribution,
            ):
                resolved = content.get_assets_path()
            self.assertEqual(resolved, assets.resolve())
            self.assertTrue(resolved.is_dir())
            self.assertNotEqual(resolved, (content.get_content_root() / "assets").resolve())
            self.assertFalse((content.get_content_root() / "assets").exists())
            self.assertNotIn("curobo", sys.modules)

    def test_explicit_assets_path_takes_priority(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            explicit = temp / "explicit_assets"
            explicit.mkdir()
            env_root = temp / "env_content"
            (env_root / "assets").mkdir(parents=True)
            site = temp / "site"
            dist_assets = self._make_fake_distribution(site, "nvidia-curobo", "0.0.0")
            self._set_content_root_env(str(env_root))
            self._prepend_sys_path(site)

            resolved = content._resolve_assets_path(explicit)
            self.assertEqual(resolved, explicit.resolve())
            self.assertNotEqual(resolved, dist_assets.resolve())
            self.assertNotEqual(resolved, (env_root / "assets").resolve())

            missing = temp / "does_not_exist"
            with self.assertRaises(FileNotFoundError) as context:
                content._resolve_assets_path(missing)
            self.assertIn(str(missing), str(context.exception))

            not_a_dir = temp / "file.txt"
            not_a_dir.write_text("x\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                content._resolve_assets_path(not_a_dir)
            self.assertNotIn("curobo", sys.modules)

    def test_fake_nvidia_curobo_distribution_resolves_via_metadata_without_import(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            dist_assets = self._make_fake_distribution(site, "nvidia-curobo", "0.0.0")
            env_root = temp / "env_content"
            (env_root / "assets").mkdir(parents=True)
            self._set_content_root_env(str(env_root))
            self._prepend_sys_path(site)
            self.assertNotIn("curobo", sys.modules)

            resolved = content.get_assets_path()
            self.assertEqual(resolved, dist_assets.resolve())
            self.assertNotEqual(resolved, (env_root / "assets").resolve())
            self.assertNotIn("curobo", sys.modules)
            self.assertTrue((resolved / "marker.txt").is_file())

    def test_shim_distribution_is_not_treated_as_nvidia_curobo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            self._make_fake_distribution(site, "curobo", "0.1.0")
            self._set_content_root_env(None)
            self._prepend_sys_path(site)
            real_distribution = importlib.metadata.distribution

            def lookup(name: str):
                if name == "nvidia-curobo":
                    raise importlib.metadata.PackageNotFoundError(name)
                return real_distribution(name)

            with mock.patch(
                "curobo_py.content.importlib.metadata.distribution", side_effect=lookup
            ):
                with self.assertRaises(FileNotFoundError) as context:
                    content.get_assets_path()
            self.assertIn("nvidia-curobo", str(context.exception))
            self.assertNotIn("curobo", sys.modules)

    def test_missing_assets_error_names_both_remedies(self):
        self._set_content_root_env(None)
        with mock.patch(
            "curobo_py.content.importlib.metadata.distribution",
            side_effect=_missing_distribution,
        ):
            with self.assertRaises(FileNotFoundError) as context:
                content.get_assets_path()
        message = str(context.exception)
        self.assertIn("CUROBO_CONTENT_ROOT", message)
        self.assertIn("nvidia-curobo", message)
        self.assertIn("assets", message)
        self.assertNotIn("curobo", sys.modules)

    def test_content_root_without_assets_dir_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_root = Path(temp_dir)
            self._set_content_root_env(str(bad_root))
            with mock.patch(
                "curobo_py.content.importlib.metadata.distribution",
                side_effect=_missing_distribution,
            ):
                with self.assertRaises(FileNotFoundError) as context:
                    content.get_assets_path()
            message = str(context.exception)
            self.assertIn("CUROBO_CONTENT_ROOT", message)
            self.assertIn(str(bad_root), message)
            self.assertIn("nvidia-curobo", message)
            self.assertIn("assets", message)

            (bad_root / "assets").write_text("not a directory\n", encoding="utf-8")
            with mock.patch(
                "curobo_py.content.importlib.metadata.distribution",
                side_effect=_missing_distribution,
            ):
                with self.assertRaises(FileNotFoundError):
                    content.get_assets_path()

    def test_import_content_does_not_require_assets_or_import_optional_deps(self):
        env = dict(os.environ)
        env["CUROBO_CONTENT_ROOT"] = "/nonexistent/curobo/content"
        script = (
            "import sys\n"
            "import curobo_py.content as content\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
            "assert 'curobo' not in sys.modules, 'curobo imported'\n"
            "assert len(content.__all__) == 8\n"
            "assert content.get_content_root().is_dir()\n"
            "assert content.get_robot_path('franka.yml').is_file()\n"
            "print('IMPORT_OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IMPORT_OK", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
