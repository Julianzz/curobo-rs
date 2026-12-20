# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the curobo_py API guide: tables, links, and documented commands."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
GUIDE = REPO_ROOT / "docs" / "guides" / "rust_python_api.rst"
INDEX = REPO_ROOT / "docs" / "guides" / "index.rst"
MIGRATION_GUIDE = REPO_ROOT / "docs" / "guides" / "rust_migration.rst"
README = REPO_ROOT / "rust" / "crates" / "curobo-py" / "README.md"
MATRIX_JSON = (
    REPO_ROOT / "rust" / "crates" / "curobo-py" / "docs" / "api_gap_matrix.json"
)
MATRIX_MD = REPO_ROOT / "rust" / "crates" / "curobo-py" / "docs" / "api_gap_matrix.md"
BASH_LANGUAGES = {"bash", "sh", "shell", "console"}


def _command_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CUROBO_CONTENT_ROOT", None)
    env["VIRTUAL_ENV"] = sys.prefix
    env["PYO3_PYTHON"] = sys.executable
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _extract_rst_bash_blocks(text: str) -> List[str]:
    """Return the contents of every RST bash code block in ``text``."""
    lines = text.splitlines()
    blocks: List[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.strip().startswith(".. code-block::"):
            language = line.strip().split("::", 1)[1].strip()
            index += 1
            while index < len(lines) and (
                not lines[index].strip() or lines[index].strip().startswith(":")
            ):
                index += 1
            block: List[str] = []
            while index < len(lines):
                current = lines[index]
                if not current.strip():
                    block.append("")
                    index += 1
                    continue
                if current.startswith("   "):
                    block.append(current[3:])
                    index += 1
                    continue
                break
            if language in BASH_LANGUAGES:
                blocks.append("\n".join(block))
            continue
        index += 1
    return blocks


def _split_block_commands(block: str) -> List[str]:
    """Split one code block into shell commands, joining backslash continuations."""
    commands: List[str] = []
    pending: List[str] = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending.append(line[:-1].rstrip())
            continue
        pending.append(line)
        commands.append(" ".join(pending))
        pending = []
    if pending:
        commands.append(" ".join(pending))
    return commands


def _extract_guide_commands(text: str) -> List[str]:
    commands: List[str] = []
    for block in _extract_rst_bash_blocks(text):
        commands.extend(_split_block_commands(block))
    return commands


def _extract_readme_build_commands(text: str) -> List[str]:
    match = re.search(r"^## Build and import\n(.*?)(?=^## )", text, re.S | re.M)
    if match is None:
        raise AssertionError("README is missing the '## Build and import' section")
    commands: List[str] = []
    for block in re.findall(r"```bash\n(.*?)```", match.group(1), re.S):
        commands.extend(_split_block_commands(block))
    return commands


def _verify_commands(
    commands: List[str], env: Dict[str, str], timeout: int = 900
) -> List[str]:
    """Run each command literally from the repository root and return failures."""
    failures: List[str] = []
    for command in commands:
        try:
            result = subprocess.run(
                ["/bin/sh", "-c", command],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            failures.append(f"{command}: timed out after {timeout}s")
            continue
        if result.returncode != 0:
            failures.append(
                f"{command}: exit {result.returncode}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
    return failures


def _parse_module_rows(text: str) -> List[Dict[str, str]]:
    """Parse the RST list-table with module status and matrix counts."""
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == ".. list-table::" and any(
            "BOUND_TESTED" in candidate for candidate in lines[index : index + 12]
        ):
            start = index
            break
    if start is None:
        raise AssertionError("guide is missing the module status list-table")

    rows: List[List[str]] = []
    current: List[str] | None = None
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("* - "):
            if current is not None:
                rows.append(current)
            current = [stripped[4:].strip()]
            continue
        if stripped.startswith("- ") and current is not None:
            current.append(stripped[2:].strip())
            continue
        if current is not None and line and not line.startswith("   "):
            rows.append(current)
            current = None
            break
    if current is not None:
        rows.append(current)
    if len(rows) < 2:
        raise AssertionError("module status table has no data rows")

    header = [cell.replace("`", "").strip() for cell in rows[0]]
    expected_header = [
        "Module",
        "Status",
        "BOUND_TESTED",
        "EXPLICITLY_UNSUPPORTED",
        "Closing tasks",
    ]
    if header != expected_header:
        raise AssertionError(f"unexpected table header: {header}")

    parsed: List[Dict[str, str]] = []
    for row in rows[1:]:
        if len(row) != len(expected_header):
            raise AssertionError(f"module row has {len(row)} cells: {row}")
        module_cell = row[0].replace("`", "").strip()
        module = module_cell.split()[0]
        parsed.append(
            {
                "module": module,
                "status": row[1].strip(),
                "bound_tested": row[2].strip(),
                "explicitly_unsupported": row[3].strip(),
                "closing_tasks": row[4].strip(),
            }
        )
    return parsed


class ModuleStatusTableTests(unittest.TestCase):
    def test_every_d4_module_has_status_and_matrix_counts(self) -> None:
        rows = _parse_module_rows(GUIDE.read_text(encoding="utf-8"))
        matrix = json.loads(MATRIX_JSON.read_text(encoding="utf-8"))
        summary = matrix["module_summary"]
        notes = dict(
            re.findall(
                r"^- \*\*([^*]+)\*\* \(([A-Z_]+)\):",
                MATRIX_MD.read_text(encoding="utf-8"),
                re.M,
            )
        )

        seen: Dict[str, Dict[str, str]] = {}
        for row in rows:
            self.assertNotIn(row["module"], seen, f"duplicate row {row['module']}")
            seen[row["module"]] = row

        self.assertEqual(set(seen), set(summary), "module table does not match D4 set")
        self.assertEqual(set(seen), set(notes), "module table statuses incomplete")
        for module, data in summary.items():
            row = seen[module]
            self.assertEqual(row["status"], notes[module], module)
            self.assertEqual(int(row["bound_tested"]), data["bound_tested"], module)
            self.assertEqual(
                int(row["explicitly_unsupported"]),
                data["explicitly_unsupported"],
                module,
            )
            closing = [part.strip() for part in row["closing_tasks"].split(",")]
            self.assertEqual(closing, data["closing_todos"], module)
        self.assertEqual(
            sum(int(row["bound_tested"]) for row in rows),
            matrix["counts"]["bound_tested"],
        )
        self.assertEqual(
            sum(int(row["explicitly_unsupported"]) for row in rows),
            matrix["counts"]["explicitly_unsupported"],
        )

    def test_guide_links_and_blocked_parity_tier(self) -> None:
        self.assertIn("rust_python_api", INDEX.read_text(encoding="utf-8"))
        self.assertRegex(
            MIGRATION_GUIDE.read_text(encoding="utf-8"),
            r":doc:`rust_python_api`",
        )
        readme = README.read_text(encoding="utf-8")
        self.assertIn("rust_python_api", readme)
        self.assertIn("api_gap_matrix.md", readme)

        for path in (GUIDE, README):
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("full parity", text, str(path))
        guide = GUIDE.read_text(encoding="utf-8").lower()
        self.assertIn("stage 6", guide)
        self.assertIn("blocked", guide)
        self.assertIn("gate g3", guide)


class DocumentedCommandTests(unittest.TestCase):
    def test_every_documented_command_executes_verbatim(self) -> None:
        guide_text = GUIDE.read_text(encoding="utf-8")
        commands = _extract_guide_commands(guide_text) + _extract_readme_build_commands(
            README.read_text(encoding="utf-8")
        )
        unique: List[str] = []
        for command in commands:
            if command not in unique:
                unique.append(command)
        self.assertGreaterEqual(len(unique), 8)
        self.assertTrue(any("api_contract.py --self-test" in command for command in unique))
        self.assertTrue(any("test_migration.py" in command for command in unique))
        failures = _verify_commands(unique, _command_env())
        self.assertEqual(failures, [], "\n".join(failures))

    def test_stale_documented_command_is_reported_as_failure(self) -> None:
        guide_text = GUIDE.read_text(encoding="utf-8")
        stale = guide_text.replace(
            "maturin develop -m rust/crates/curobo-py/Cargo.toml",
            "curobo-py-stale-command",
            1,
        )
        self.assertNotEqual(stale, guide_text)
        commands = _extract_guide_commands(stale)
        self.assertTrue(commands)
        self.assertEqual(commands[0], "curobo-py-stale-command")
        with tempfile.TemporaryDirectory() as temp_dir:
            mutated_path = Path(temp_dir) / "rust_python_api.rst"
            mutated_path.write_text(stale, encoding="utf-8")
            extracted = _extract_guide_commands(
                mutated_path.read_text(encoding="utf-8")
            )
        failures = _verify_commands(extracted[:1], _command_env(), timeout=60)
        self.assertEqual(len(failures), 1)
        self.assertIn("curobo-py-stale-command", failures[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
