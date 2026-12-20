#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the T2 API gap matrix against the live T1 surface and Rust sources.

The checker recomputes row coverage from ``tests/api_surface.json``, verifies
every Rust path / symbol claim with a live file read, checks the unsupported
registry categories and probe ids, checks core-CPU reference flows are not
marked unsupported, and compares per-module Markdown counts with the JSON rows.

It exits non-zero with a named diagnostic on any drift or malformed matrix.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_STATUSES = (
    "BOUND_TESTED",
    "RUST_CAPABLE_UNBOUND",
    "RUST_MISSING",
    "DIVERGENT",
    "OPTIONAL_DEP",
    "EXPLICITLY_UNSUPPORTED",
)
PATH_REQUIRED_STATUSES = {
    "BOUND_TESTED",
    "RUST_CAPABLE_UNBOUND",
    "DIVERGENT",
    "OPTIONAL_DEP",
}
ALLOWED_CATEGORIES = (
    "CUDA_ONLY",
    "OPTIONAL_DEP_BEHAVIOR",
    "RUST_BLOCKED_ALGORITHM",
    "OUT_OF_SCOPE_INTERNALS",
)
ALLOWED_TODOS = {f"T{i}" for i in range(1, 47)}
REQUIRED_CONFIG_IDS = {
    "motion_planner_cfg_create",
    "ik_solver_cfg_create",
    "trajopt_solver_cfg_create",
    "mpc_solver_cfg_create",
    "motion_retargeter_cfg_create",
    "mapper_cfg_fields",
}
REQUIRED_FLOW_IDS = {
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
    "thin",
}
REQUIRED_BLOCKED_ALGORITHMS = {
    "TNC",
    "COBYQA",
    "trust-constr",
    "NAdam",
    "RAdam",
    "ASGD",
    "Adafactor",
    "SparseAdam",
    "Muon",
    "timeopt_interior_point",
    "dispatch_graph",
}
REQUIRED_MISSING_FACADES = {"RobotCollisionChecker", "TrajectoryTimeOpt", "UrdfRobotParser"}


def row_label(key: tuple[str, str, str | None]) -> str:
    module, symbol, member = key
    if member is None:
        return f"{module}.{symbol}"
    return f"{module}.{symbol}.{member}"


def word_in_text(symbol: str, text: str) -> bool:
    return re.search(
        r"(?<![A-Za-z0-9_])" + re.escape(symbol) + r"(?![A-Za-z0-9_])", text
    ) is not None


def count_rust_struct_fields(path: Path, name: str) -> list[str]:
    text = path.read_text()
    match = re.search(r"pub struct " + re.escape(name) + r"\b[^\{;]*\{", text)
    if not match:
        raise ValueError(f"pub struct {name} not found in {path}")
    start = match.end()
    depth = 1
    index = start
    while index < len(text) and depth:
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        index += 1
    body = text[start : index - 1]
    fields: list[str] = []
    for line in body.splitlines():
        field_match = re.match(r"\s*pub\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", line)
        if field_match:
            fields.append(field_match.group(1))
    return fields


class Checker:
    def __init__(
        self,
        repo_root: Path,
        surface_path: Path,
        matrix_path: Path,
        md_path: Path | None,
        check_md: bool,
    ) -> None:
        self.repo_root = repo_root
        self.surface_path = surface_path
        self.matrix_path = matrix_path
        self.md_path = md_path
        self.check_md = check_md
        self.failures: list[str] = []
        self._file_cache: dict[Path, str] = {}

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def read_text(self, path: Path) -> str:
        if path not in self._file_cache:
            self._file_cache[path] = path.read_text()
        return self._file_cache[path]

    def validate_rust_path(
        self,
        label: str,
        status: str,
        rust_path: Any,
        rust_symbol: Any,
        rust_crate: Any,
    ) -> None:
        if status in PATH_REQUIRED_STATUSES:
            if not isinstance(rust_path, str) or not rust_path:
                self.fail(f"{label}: {status} row has no rust_path")
                return
            if not rust_path.startswith("rust/crates/"):
                self.fail(f"{label}: rust_path {rust_path!r} is not under rust/crates/")
                return
            path = self.repo_root / rust_path
            if not path.is_file():
                self.fail(f"{label}: rust_path does not exist: {rust_path}")
                return
            crate = rust_path.split("/")[2]
            if not isinstance(rust_crate, str) or not rust_crate:
                self.fail(f"{label}: rust_crate missing for {rust_path}")
            elif rust_crate != crate:
                self.fail(
                    f"{label}: rust_crate {rust_crate!r} does not match path crate {crate!r}"
                )
            if not isinstance(rust_symbol, str) or not rust_symbol:
                self.fail(f"{label}: {status} row has no rust_symbol for {rust_path}")
                return
            if not word_in_text(rust_symbol, self.read_text(path)):
                self.fail(
                    f"{label}: rust_symbol {rust_symbol!r} not found in {rust_path}"
                )
        elif status == "RUST_MISSING":
            if rust_path:
                if not isinstance(rust_path, str):
                    self.fail(f"{label}: rust_path must be a string or null")
                elif not (self.repo_root / rust_path).is_file():
                    self.fail(f"{label}: host rust_path does not exist: {rust_path}")
        elif status == "EXPLICITLY_UNSUPPORTED":
            if rust_path:
                if not isinstance(rust_path, str):
                    self.fail(f"{label}: rust_path must be a string or null")
                elif not (self.repo_root / rust_path).is_file():
                    self.fail(f"{label}: unsupported host rust_path does not exist: {rust_path}")
                elif rust_symbol and not word_in_text(rust_symbol, self.read_text(self.repo_root / rust_path)):
                    self.fail(
                        f"{label}: unsupported rust_symbol {rust_symbol!r} not found in {rust_path}"
                    )

    def validate_row_common(
        self,
        label: str,
        row: dict[str, Any],
        todo_index: dict[str, Any],
        probe_registry: dict[str, Any],
    ) -> str:
        status = row.get("status")
        if status not in ALLOWED_STATUSES:
            self.fail(f"{label}: unknown status {status!r}")
            return ""
        if not isinstance(row.get("reason"), str) or not row["reason"].strip() or "\n" in row["reason"]:
            self.fail(f"{label}: missing or multiline reason")
        todo = row.get("todo")
        if todo not in ALLOWED_TODOS:
            self.fail(f"{label}: unknown todo id {todo!r}")
        elif todo not in todo_index:
            self.fail(f"{label}: todo id {todo!r} not listed in todo_index")
        if status == "EXPLICITLY_UNSUPPORTED":
            category = row.get("category")
            probe_id = row.get("probe_id")
            if category not in ALLOWED_CATEGORIES:
                self.fail(
                    f"{label}: EXPLICITLY_UNSUPPORTED row has invalid or missing category {category!r}"
                )
            if not isinstance(probe_id, str) or not probe_id:
                self.fail(
                    f"{label}: EXPLICITLY_UNSUPPORTED row has no probe_id"
                )
            elif probe_id not in probe_registry:
                self.fail(f"{label}: probe_id {probe_id!r} is not in probe_registry")
            elif category in ALLOWED_CATEGORIES:
                probe_category = probe_registry[probe_id].get("category")
                if probe_category != category:
                    self.fail(
                        f"{label}: probe {probe_id!r} category {probe_category!r} != row category {category!r}"
                    )
        else:
            if row.get("category") is not None or row.get("probe_id") is not None:
                self.fail(f"{label}: non-unsupported row carries category/probe_id")
        self.validate_rust_path(
            label, status, row.get("rust_path"), row.get("rust_symbol"), row.get("rust_crate")
        )
        return status

    def run(self) -> dict[str, Any]:
        try:
            surface = json.loads(self.surface_path.read_text())
        except Exception as exc:  # noqa: BLE001 - report any load failure as named error
            self.fail(f"cannot load T1 surface {self.surface_path}: {exc}")
            return {}
        try:
            matrix = json.loads(self.matrix_path.read_text())
        except Exception as exc:  # noqa: BLE001
            self.fail(f"cannot load gap matrix {self.matrix_path}: {exc}")
            return {}

        symbols: dict[str, Any] = surface.get("symbols", {})
        modules: dict[str, Any] = surface.get("modules", {})
        content: dict[str, Any] = surface.get("content", {})
        version: dict[str, Any] = surface.get("version", {})
        if surface.get("total_all_symbols") != 125 or len(symbols) < 125:
            self.fail(
                f"T1 surface drift: total_all_symbols={surface.get('total_all_symbols')} symbols={len(symbols)}"
            )
        if surface.get("total_member_count") != sum(
            len(s.get("members") or {}) for s in symbols.values()
        ):
            self.fail("T1 surface drift: total_member_count does not match member records")
        if len(modules) != 23:
            self.fail(f"T1 surface drift: expected 23 modules, found {len(modules)}")

        allowed_statuses = matrix.get("allowed_statuses")
        if allowed_statuses != list(ALLOWED_STATUSES):
            self.fail(
                f"matrix allowed_statuses mismatch: {allowed_statuses!r}"
            )
        categories = matrix.get("unsupported_categories")
        if categories != list(ALLOWED_CATEGORIES):
            self.fail(
                f"matrix unsupported_categories mismatch: {categories!r}"
            )
        todo_index = matrix.get("todo_index")
        if not isinstance(todo_index, dict):
            self.fail("matrix todo_index missing or not an object")
            todo_index = {}
        probe_registry = matrix.get("probe_registry")
        if not isinstance(probe_registry, dict):
            self.fail("matrix probe_registry missing or not an object")
            probe_registry = {}
        for probe_id, probe in probe_registry.items():
            if not isinstance(probe, dict):
                self.fail(f"probe {probe_id!r}: entry is not an object")
                continue
            if probe.get("category") not in ALLOWED_CATEGORIES:
                self.fail(f"probe {probe_id!r}: invalid category {probe.get('category')!r}")
            probe_todo = probe.get("todo")
            if probe_todo not in ALLOWED_TODOS or probe_todo not in todo_index:
                self.fail(f"probe {probe_id!r}: unknown todo {probe_todo!r}")
            for field_name in ("target", "expected_exception", "description"):
                if not isinstance(probe.get(field_name), str) or not probe[field_name]:
                    self.fail(f"probe {probe_id!r}: missing {field_name}")

        expected: dict[tuple[str, str, str | None], dict[str, Any]] = {}
        module_symbol_counts: dict[str, int] = {}
        module_member_counts: dict[str, int] = {}
        module_member_kinds: dict[tuple[str, str, str], str] = {}
        expected_module_set: list[str] = list(modules.keys()) + ["curobo.content", "curobo"]
        for mod, mod_info in modules.items():
            sym_total = 0
            mem_total = 0
            for qualified in mod_info["symbols"]:
                symbol = symbols[qualified]
                public_name = symbol["public_name"]
                sym_total += 1
                key = (mod, public_name, None)
                expected[key] = {"kind": symbol["kind"]}
                for member_name, member_info in (symbol.get("members") or {}).items():
                    mem_total += 1
                    expected[(mod, public_name, member_name)] = {"kind": member_info["kind"]}
                    module_member_kinds[(mod, public_name, member_name)] = member_info["kind"]
            module_symbol_counts[mod] = sym_total
            module_member_counts[mod] = mem_total
            if sym_total != mod_info.get("symbol_count", sym_total):
                self.fail(f"T1 surface drift in module {mod}: symbol_count mismatch")
        content_symbols = content.get("symbols", {})
        for qualified, symbol in content_symbols.items():
            expected[("curobo.content", symbol["public_name"], None)] = {"kind": symbol["kind"]}
        if len(content_symbols) != 8:
            self.fail(f"T1 surface drift: expected 8 content helpers, found {len(content_symbols)}")
        module_symbol_counts["curobo.content"] = len(content_symbols)
        module_member_counts["curobo.content"] = 0
        version_name = version.get("public_name", "__version__")
        expected[("curobo", version_name, None)] = {"kind": version.get("kind", "constant")}
        module_symbol_counts["curobo"] = 1
        module_member_counts["curobo"] = 0

        rows = matrix.get("rows")
        if not isinstance(rows, list):
            self.fail("matrix rows missing or not a list")
            rows = []
        seen: dict[tuple[str, str, str | None], dict[str, Any]] = {}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                self.fail(f"rows[{index}]: not an object")
                continue
            key = (row.get("module"), row.get("symbol"), row.get("member"))
            label = row_label(key) if all(isinstance(k, str) for k in key[:2]) else f"rows[{index}]"
            if not isinstance(key[0], str) or not isinstance(key[1], str):
                self.fail(f"{label}: missing module or symbol")
                continue
            if key[2] is not None and not isinstance(key[2], str):
                self.fail(f"{label}: member must be a string or null")
                continue
            if key in seen:
                self.fail(f"duplicate row for {label}")
                continue
            seen[key] = row
        missing_keys = [key for key in expected if key not in seen]
        for key in missing_keys:
            self.fail(f"missing row for {row_label(key)}")
        extra_keys = [key for key in seen if key not in expected]
        for key in extra_keys:
            self.fail(f"unknown extra row {row_label(key)}")

        row_statuses: dict[tuple[str, str, str | None], str] = {}
        referenced_probes: set[str] = set()
        for key, row in seen.items():
            label = row_label(key)
            if key in expected:
                expected_kind = expected[key]["kind"]
                if row.get("kind") != expected_kind:
                    self.fail(
                        f"{label}: kind {row.get('kind')!r} != T1 kind {expected_kind!r}"
                    )
            status = self.validate_row_common(label, row, todo_index, probe_registry)
            row_statuses[key] = status
            if status == "EXPLICITLY_UNSUPPORTED" and isinstance(row.get("probe_id"), str):
                referenced_probes.add(row["probe_id"])

        counts = matrix.get("counts", {})
        total_symbol_rows = sum(1 for row in seen.values() if row.get("member") is None)
        total_member_rows = sum(1 for row in seen.values() if row.get("member") is not None)
        recomputed_status = Counter(row.get("status") for row in seen.values())
        if counts.get("t1_total_all_symbols") != len(symbols):
            self.fail("counts.t1_total_all_symbols does not match live T1 surface")
        if counts.get("t1_total_member_count") != sum(
            len(s.get("members") or {}) for s in symbols.values()
        ):
            self.fail("counts.t1_total_member_count does not match live T1 surface")
        if counts.get("total_symbol_rows") != total_symbol_rows:
            self.fail(
                f"counts.total_symbol_rows={counts.get('total_symbol_rows')} != recomputed {total_symbol_rows}"
            )
        if counts.get("total_member_rows") != total_member_rows:
            self.fail(
                f"counts.total_member_rows={counts.get('total_member_rows')} != recomputed {total_member_rows}"
            )
        if counts.get("total_rows") != len(seen):
            self.fail(f"counts.total_rows={counts.get('total_rows')} != recomputed {len(seen)}")
        if total_symbol_rows < 125:
            self.fail(f"symbol row count {total_symbol_rows} < 125")
        count_status = counts.get("status_counts", {})
        for status in ALLOWED_STATUSES:
            if count_status.get(status, 0) != recomputed_status.get(status, 0):
                self.fail(
                    f"counts.status_counts[{status}]={count_status.get(status, 0)} != recomputed {recomputed_status.get(status, 0)}"
                )
        if counts.get("bound_tested") != recomputed_status.get("BOUND_TESTED", 0):
            self.fail("counts.bound_tested != recomputed BOUND_TESTED rows")
        if counts.get("explicitly_unsupported") != recomputed_status.get("EXPLICITLY_UNSUPPORTED", 0):
            self.fail("counts.explicitly_unsupported != recomputed EXPLICITLY_UNSUPPORTED rows")

        module_summary = matrix.get("module_summary")
        if not isinstance(module_summary, dict):
            self.fail("matrix module_summary missing or not an object")
            module_summary = {}
        for mod in expected_module_set:
            if mod not in module_summary:
                self.fail(f"missing module row for {mod} in module_summary")
        for mod in module_summary:
            if mod not in expected_module_set:
                self.fail(f"unknown module row {mod} in module_summary")
        recomputed_module: dict[str, dict[str, Any]] = {}
        for mod in expected_module_set:
            mod_rows = [row for row in seen.values() if row.get("module") == mod]
            sym_count = sum(1 for row in mod_rows if row.get("member") is None)
            mem_count = sum(1 for row in mod_rows if row.get("member") is not None)
            status_counts = Counter(row.get("status") for row in mod_rows)
            entry = {
                "symbols": sym_count,
                "members": mem_count,
                "total_rows": len(mod_rows),
                "bound_tested": status_counts.get("BOUND_TESTED", 0),
                "explicitly_unsupported": status_counts.get("EXPLICITLY_UNSUPPORTED", 0),
                "status_counts": {st: status_counts.get(st, 0) for st in ALLOWED_STATUSES},
                "closing_todos": sorted(
                    {row.get("todo") for row in mod_rows if row.get("todo")},
                    key=lambda value: int(value[1:]),
                ),
                "file": (
                    modules[mod]["file"]
                    if mod in modules
                    else (content.get("file") if mod == "curobo.content" else version.get("defined_in_file"))
                ),
            }
            recomputed_module[mod] = entry
            if sym_count != module_symbol_counts.get(mod, -1):
                self.fail(
                    f"module {mod}: symbol row count {sym_count} != T1 {module_symbol_counts.get(mod)}"
                )
            if mem_count != module_member_counts.get(mod, -1):
                self.fail(
                    f"module {mod}: member row count {mem_count} != T1 {module_member_counts.get(mod)}"
                )
            if mod not in module_summary:
                continue
            recorded = module_summary[mod]
            for field_name in ("symbols", "members", "total_rows", "bound_tested", "explicitly_unsupported"):
                if recorded.get(field_name) != entry[field_name]:
                    self.fail(
                        f"module {mod}: module_summary.{field_name}={recorded.get(field_name)!r} != recomputed {entry[field_name]!r}"
                    )
            recorded_sc = recorded.get("status_counts", {})
            for status in ALLOWED_STATUSES:
                if recorded_sc.get(status, 0) != entry["status_counts"][status]:
                    self.fail(
                        f"module {mod}: module_summary.status_counts[{status}]={recorded_sc.get(status, 0)} != recomputed {entry['status_counts'][status]}"
                    )
            if recorded.get("closing_todos") != entry["closing_todos"]:
                self.fail(f"module {mod}: closing_todos mismatch")

        config_mappings = matrix.get("config_mappings")
        if not isinstance(config_mappings, list):
            self.fail("matrix config_mappings missing or not a list")
            config_mappings = []
        config_ids = {cm.get("id") for cm in config_mappings if isinstance(cm, dict)}
        for required_id in sorted(REQUIRED_CONFIG_IDS):
            if required_id not in config_ids:
                self.fail(f"missing required config mapping row {required_id}")
        recomputed_configs: dict[str, dict[str, Any]] = {}
        for cm in config_mappings:
            if not isinstance(cm, dict):
                self.fail("config_mappings entry is not an object")
                continue
            cid = str(cm.get("id"))
            refs = cm.get("python_symbol_refs")
            if not isinstance(refs, list) or not refs:
                self.fail(f"config {cid}: missing python_symbol_refs")
                continue
            first = symbols.get(refs[0])
            if first is None:
                self.fail(f"config {cid}: unknown T1 symbol ref {refs[0]!r}")
                continue
            for ref in refs:
                if ref not in symbols:
                    self.fail(f"config {cid}: unknown T1 symbol ref {ref!r}")
            mode = cm.get("field_source")
            factory = cm.get("factory")
            if mode == "factory_params":
                member = (first.get("members") or {}).get(factory)
                if not isinstance(member, dict):
                    self.fail(f"config {cid}: factory {factory!r} not a T1 member of {refs[0]}")
                    continue
                params = member.get("parameters") or []
                expected_names = [param["name"] for param in params]
                explicit_named = sum(1 for p in params if p.get("kind") != "VAR_KEYWORD")
                var_kw = sum(1 for p in params if p.get("kind") == "VAR_KEYWORD")
                if cm.get("explicit_named_count") != explicit_named:
                    self.fail(
                        f"config {cid}: explicit_named_count={cm.get('explicit_named_count')} != live T1 {explicit_named}"
                    )
                if cm.get("var_keyword_count") != var_kw:
                    self.fail(
                        f"config {cid}: var_keyword_count={cm.get('var_keyword_count')} != live T1 {var_kw}"
                    )
            elif mode == "dataclass_fields":
                expected_names = [
                    m["name"]
                    for m in (first.get("members") or {}).values()
                    if m.get("kind") == "attribute" and m.get("declared_in_class") == first.get("defined_name")
                ]
            else:
                self.fail(f"config {cid}: unknown field_source {mode!r}")
                continue
            config_rows = cm.get("rows")
            if not isinstance(config_rows, list):
                self.fail(f"config {cid}: rows missing or not a list")
                continue
            actual_names = [r.get("name") for r in config_rows if isinstance(r, dict)]
            if actual_names != expected_names:
                missing_cfg = [n for n in expected_names if n not in actual_names]
                extra_cfg = [n for n in actual_names if n not in expected_names]
                self.fail(
                    f"config {cid}: param/field rows do not match live T1 surface (missing={missing_cfg[:8]} extra={extra_cfg[:8]})"
                )
            if cm.get("python_param_count") != len(expected_names):
                self.fail(
                    f"config {cid}: python_param_count={cm.get('python_param_count')} != live T1 {len(expected_names)}"
                )
            rust_config = cm.get("rust_config")
            rust_path = cm.get("rust_path")
            if not isinstance(rust_path, str) or not (self.repo_root / rust_path).is_file():
                self.fail(f"config {cid}: rust_path missing: {rust_path!r}")
            else:
                try:
                    rust_fields = count_rust_struct_fields(self.repo_root / rust_path, str(rust_config))
                except ValueError as exc:
                    self.fail(f"config {cid}: {exc}")
                    rust_fields = []
                if cm.get("rust_field_count") != len(rust_fields):
                    self.fail(
                        f"config {cid}: rust_field_count={cm.get('rust_field_count')} != live Rust struct {rust_config} fields {len(rust_fields)}"
                    )
                if isinstance(cm.get("rust_fields"), list) and cm["rust_fields"] != rust_fields:
                    self.fail(
                        f"config {cid}: rust_fields list does not match live Rust struct {rust_config} fields"
                    )
            cfg_counts = Counter()
            for cr in config_rows:
                if not isinstance(cr, dict):
                    self.fail(f"config {cid}: row is not an object")
                    continue
                label = f"config:{cid}.{cr.get('name')}"
                status = self.validate_row_common(label, cr, todo_index, probe_registry)
                cfg_counts[status] += 1
                if status == "EXPLICITLY_UNSUPPORTED" and isinstance(cr.get("probe_id"), str):
                    referenced_probes.add(cr["probe_id"])
            recomputed_configs[cid] = {
                "python_param_count": len(expected_names),
                "rust_field_count": cm.get("rust_field_count"),
                "status_counts": {st: cfg_counts.get(st, 0) for st in ALLOWED_STATUSES},
            }

        flows = matrix.get("core_cpu_flows")
        if not isinstance(flows, list) or not flows:
            self.fail("matrix core_cpu_flows missing or empty")
            flows = []
        flow_ids = {f.get("id") for f in flows if isinstance(f, dict)}
        for required_flow in sorted(REQUIRED_FLOW_IDS):
            if required_flow not in flow_ids:
                self.fail(f"missing core-CPU reference flow {required_flow}")
        for flow in flows:
            if not isinstance(flow, dict):
                self.fail("core_cpu_flows entry is not an object")
                continue
            fid = flow.get("id")
            required_rows = flow.get("required_rows")
            if not isinstance(required_rows, list) or not required_rows:
                self.fail(f"core-CPU flow {fid}: required_rows missing or empty")
                continue
            for triple in required_rows:
                if not isinstance(triple, list) or len(triple) != 3:
                    self.fail(f"core-CPU flow {fid}: invalid row reference {triple!r}")
                    continue
                key = (triple[0], triple[1], triple[2])
                if key not in seen:
                    self.fail(f"core-CPU flow {fid}: references missing row {row_label(key)}")
                    continue
                if row_statuses.get(key) == "EXPLICITLY_UNSUPPORTED":
                    self.fail(
                        f"core-CPU flow {fid}: required row {row_label(key)} is marked EXPLICITLY_UNSUPPORTED"
                    )

        blocked = matrix.get("blocked_algorithms")
        if not isinstance(blocked, list):
            self.fail("matrix blocked_algorithms missing or not a list")
            blocked = []
        blocked_names = {b.get("name") for b in blocked if isinstance(b, dict)}
        for name in sorted(REQUIRED_BLOCKED_ALGORITHMS):
            if name not in blocked_names:
                self.fail(f"missing blocked algorithm report row {name}")
        for b in blocked:
            if not isinstance(b, dict):
                self.fail("blocked_algorithms entry is not an object")
                continue
            label = f"blocked_algorithm:{b.get('name')}"
            if b.get("category") not in ALLOWED_CATEGORIES:
                self.fail(f"{label}: invalid category {b.get('category')!r}")
            if not b.get("reason"):
                self.fail(f"{label}: missing reason")
            todo = b.get("todo")
            if todo not in ALLOWED_TODOS or todo not in todo_index:
                self.fail(f"{label}: unknown todo {todo!r}")
            probe_id = b.get("probe_id")
            if probe_id:
                if probe_id not in probe_registry:
                    self.fail(f"{label}: probe_id {probe_id!r} not in probe_registry")
                else:
                    referenced_probes.add(probe_id)
                    if probe_registry[probe_id].get("category") != b.get("category"):
                        self.fail(f"{label}: probe category mismatch")
            for evidence_path in re.findall(r"rust/crates/[A-Za-z0-9_\-/]+\.rs", str(b.get("rust_evidence", ""))):
                if not (self.repo_root / evidence_path).is_file():
                    self.fail(f"{label}: rust_evidence path does not exist: {evidence_path}")
        missing_facades = matrix.get("missing_facades")
        if not isinstance(missing_facades, list):
            self.fail("matrix missing_facades missing or not a list")
            missing_facades = []
        facade_names = {m.get("name") for m in missing_facades if isinstance(m, dict)}
        for name in sorted(REQUIRED_MISSING_FACADES):
            if name not in facade_names:
                self.fail(f"missing missing_facades row {name}")
        for mf in missing_facades:
            if not isinstance(mf, dict):
                self.fail("missing_facades entry is not an object")
                continue
            label = f"missing_facade:{mf.get('name')}"
            if not mf.get("host_rust_path") or not (self.repo_root / str(mf["host_rust_path"])).is_file():
                self.fail(f"{label}: host_rust_path missing: {mf.get('host_rust_path')!r}")
            if not mf.get("planned_rust_path"):
                self.fail(f"{label}: planned_rust_path missing")
            todo = mf.get("todo")
            if todo not in ALLOWED_TODOS or todo not in todo_index:
                self.fail(f"{label}: unknown todo {todo!r}")
        extension_seams = matrix.get("extension_seams", [])
        if not isinstance(extension_seams, list):
            self.fail("matrix extension_seams is not a list")
            extension_seams = []
        for seam in extension_seams:
            if not isinstance(seam, dict):
                self.fail("extension_seams entry is not an object")
                continue
            label = f"extension_seam:{seam.get('id')}"
            probe_id = seam.get("probe_id")
            if probe_id not in probe_registry:
                self.fail(f"{label}: probe_id {probe_id!r} not in probe_registry")
            else:
                referenced_probes.add(str(probe_id))
                if probe_registry[probe_id].get("category") != seam.get("category"):
                    self.fail(f"{label}: probe category mismatch")
            todo = seam.get("todo")
            if todo not in ALLOWED_TODOS or todo not in todo_index:
                self.fail(f"{label}: unknown todo {todo!r}")
        for probe_id in sorted(referenced_probes):
            if probe_id not in probe_registry:
                self.fail(f"referenced probe {probe_id!r} missing from probe_registry")
        for probe_id in sorted(probe_registry):
            if probe_id not in referenced_probes:
                self.fail(f"probe {probe_id!r} is registered but unreferenced by rows/blockers/seams")

        missing_methods = matrix.get("missing_methods", {})
        mpc_missing = (
            missing_methods.get("curobo.model_predictive_control", {}).get("ModelPredictiveControl")
            if isinstance(missing_methods, dict)
            else None
        )
        if not isinstance(mpc_missing, list) or len(mpc_missing) != 8:
            self.fail(
                f"missing_methods[curobo.model_predictive_control][ModelPredictiveControl] must list the 8 missing MPC methods, got {mpc_missing!r}"
            )
        module_notes = matrix.get("module_notes", {})
        if isinstance(module_notes, dict):
            optim_notes = module_notes.get("curobo.optim", {})
            viewer_notes = module_notes.get("curobo.viewer", {})
            retarget_notes = module_notes.get("curobo.motion_retargeter", {})
            if not isinstance(optim_notes, dict) or "rollout_protocol_mismatch" not in optim_notes:
                self.fail("module_notes[curobo.optim].rollout_protocol_mismatch missing")
            if not isinstance(viewer_notes, dict) or "usd_writer_surface_difference" not in viewer_notes:
                self.fail("module_notes[curobo.viewer].usd_writer_surface_difference missing")
            if not isinstance(retarget_notes, dict) or "divergence" not in retarget_notes:
                self.fail("module_notes[curobo.motion_retargeter].divergence missing")
        else:
            self.fail("matrix module_notes missing or not an object")

        if self.check_md and self.md_path is not None:
            self.check_markdown(recomputed_module, recomputed_configs)

        return {
            "surface": surface,
            "seen": seen,
            "recomputed_module": recomputed_module,
            "recomputed_configs": recomputed_configs,
            "row_statuses": row_statuses,
        }

    def check_markdown(
        self,
        recomputed_module: dict[str, dict[str, Any]],
        recomputed_configs: dict[str, dict[str, Any]],
    ) -> None:
        assert self.md_path is not None
        if not self.md_path.is_file():
            self.fail(f"Markdown gap matrix missing: {self.md_path}")
            return
        lines = self.read_text(self.md_path).splitlines()
        header_idx = None
        for index, line in enumerate(lines):
            if line.startswith("| Module |"):
                header_idx = index
                break
        if header_idx is None:
            self.fail("Markdown: per-module table header not found")
            return
        header = [cell.strip() for cell in lines[header_idx].strip().strip("|").split("|")]
        md_modules: dict[str, dict[str, str]] = {}
        for line in lines[header_idx + 2 :]:
            if not line.startswith("|"):
                break
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) != len(header):
                self.fail(f"Markdown: malformed module row: {line[:120]}")
                continue
            md_modules[cells[0]] = dict(zip(header, cells))
        for mod in recomputed_module:
            if mod not in md_modules:
                self.fail(f"Markdown: missing module row for {mod}")
        for mod, values in md_modules.items():
            if mod not in recomputed_module:
                self.fail(f"Markdown: unknown module row {mod}")
                continue
            entry = recomputed_module[mod]
            expected_cells = {
                "Symbols": str(entry["symbols"]),
                "Members": str(entry["members"]),
                "Rows": str(entry["total_rows"]),
                "BOUND_TESTED": str(entry["bound_tested"]),
                "EXPLICITLY_UNSUPPORTED": str(entry["explicitly_unsupported"]),
            }
            for status in ALLOWED_STATUSES:
                expected_cells[status] = str(entry["status_counts"][status])
            for column, expected_value in expected_cells.items():
                if values.get(column) != expected_value:
                    self.fail(
                        f"Markdown module {mod}: {column}={values.get(column)!r} != recomputed {expected_value!r}"
                    )
            if values.get("Closing todos") != ",".join(entry["closing_todos"]):
                self.fail(f"Markdown module {mod}: Closing todos mismatch")

        cfg_header_idx = None
        for index, line in enumerate(lines):
            if line.startswith("| Config |"):
                cfg_header_idx = index
                break
        if cfg_header_idx is None:
            self.fail("Markdown: per-config table header not found")
            return
        for cid, cfg in recomputed_configs.items():
            found = False
            prefix = f"| {cid} |"
            for line in lines[cfg_header_idx + 2 :]:
                if not line.startswith("|"):
                    break
                if line.startswith(prefix):
                    found = True
                    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                    if str(cfg["python_param_count"]) not in cells:
                        self.fail(
                            f"Markdown config {cid}: python count {cfg['python_param_count']} missing from row"
                        )
                    if str(cfg["rust_field_count"]) not in cells:
                        self.fail(
                            f"Markdown config {cid}: rust field count {cfg['rust_field_count']} missing from row"
                        )
                    break
            if not found:
                self.fail(f"Markdown: missing config mapping row for {cid}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root (default: derived from script path)")
    parser.add_argument("--surface", type=Path, default=None, help="Path to T1 api_surface.json")
    parser.add_argument("--matrix", type=Path, default=None, help="Path to api_gap_matrix.json")
    parser.add_argument("--md", type=Path, default=None, help="Path to api_gap_matrix.md")
    parser.add_argument("--no-md", action="store_true", help="Skip Markdown table checks")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    repo_root = args.repo_root.resolve() if args.repo_root else script_dir.parents[3]
    default_surface = repo_root / "rust/crates/curobo-py/tests/api_surface.json"
    default_matrix = repo_root / "rust/crates/curobo-py/docs/api_gap_matrix.json"
    default_md = repo_root / "rust/crates/curobo-py/docs/api_gap_matrix.md"
    surface_path = args.surface.resolve() if args.surface else default_surface
    matrix_path = args.matrix.resolve() if args.matrix else default_matrix
    if args.md:
        md_path = args.md.resolve()
        check_md = not args.no_md
    elif args.matrix:
        sibling = matrix_path.parent / "api_gap_matrix.md"
        md_path = sibling if sibling.exists() else None
        check_md = not args.no_md and md_path is not None
    else:
        md_path = default_md
        check_md = not args.no_md
    if args.no_md:
        check_md = False

    checker = Checker(repo_root, surface_path, matrix_path, md_path, check_md)
    data = checker.run()
    if checker.failures:
        print(f"GAP_MATRIX_FAIL: {len(checker.failures)} failure(s)")
        for failure in checker.failures:
            print(f"  - {failure}")
        return 1
    recomputed_module = data["recomputed_module"]
    seen = data["seen"]
    print(
        "GAP_MATRIX_OK "
        f"modules={len(recomputed_module)} "
        f"symbols={sum(1 for row in seen.values() if row.get('member') is None)} "
        f"members={sum(1 for row in seen.values() if row.get('member') is not None)} "
        f"rows={len(seen)} "
        f"configs={len(data['recomputed_configs'])}"
    )
    print("per-module BOUND_TESTED vs EXPLICITLY_UNSUPPORTED counts:")
    for mod, entry in recomputed_module.items():
        sc = entry["status_counts"]
        print(
            f"  MODULE {mod} symbols={entry['symbols']} members={entry['members']} "
            f"rows={entry['total_rows']} BOUND_TESTED={sc['BOUND_TESTED']} "
            f"EXPLICITLY_UNSUPPORTED={sc['EXPLICITLY_UNSUPPORTED']} "
            f"RUST_CAPABLE_UNBOUND={sc['RUST_CAPABLE_UNBOUND']} RUST_MISSING={sc['RUST_MISSING']} "
            f"DIVERGENT={sc['DIVERGENT']} OPTIONAL_DEP={sc['OPTIONAL_DEP']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
