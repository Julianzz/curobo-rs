# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract the public cuRobo Python API surface from source with the stdlib ``ast``.

This tool never imports ``curobo``, ``torch``, or any internal ``curobo._src`` module.
It parses the 23 public ``curobo/*.py`` modules, ``curobo/content/__init__.py``, and
``curobo/_version.py`` as text and resolves re-export chains through the parse tree.

Output JSON (``api_surface.json`` next to this script by default) contains:

* ``top_level_modules`` / ``modules``: the 23 public modules, each with its literal
  ``__all__`` names and qualified symbol keys.
* ``symbols``: one record per ``__all__`` symbol (125 total). Each record has the public
  ``__all__`` name (``public_name``), the defining name (``class_name`` / ``function_name``
  / ``defined_name``), ``alias`` metadata, the re-export chain, and the full class/function/
  constant record. Classes include ``bases``, ``constructor``, ``members`` (methods,
  staticmethod/classmethod, properties, attributes; base-first inherited members flattened)
  and dataclass metadata with base-first flattened fields (``name``, ``order``, ``kw_only``,
  ``required``, normalized default descriptors). Module constants carry literal values or
  opaque markers for dynamic values.
* ``content``: the 8 ``curobo.content`` helper functions.
* ``version``: ``curobo.__version__`` (recorded as opaque because ``_version.py`` calls
  ``get_version()``).
* ``total_all_symbols`` (must equal 125) and ``total_member_count`` (sum of class member
  records in ``symbols``).

Conventions:

* Only public members are listed in ``members``: names that do not start with ``_`` plus
  protocol dunder methods (``__call__``, ``__len__``, ``__getitem__``, ``__enter__``,
  ``__exit__``, ``__eq__``, ...). Dataclass fields are always listed, including fields whose
  names start with ``_``, because they are part of the constructed dataclass contract.
* Implicit ``self``/``cls`` parameters are stripped from callable ``parameters`` and their
  actual source name is recorded in ``implicit_parameter`` (``null`` for module functions,
  staticmethods, and dataclass-generated constructors).
* Defaults are normalized descriptors: ``literal`` (JSON value + Python type + source),
  ``factory`` (``field(default_factory=f)`` / ``Instance()`` -> ``factory:f`` / 
  ``factory:Instance``), or ``opaque`` (any non-literal expression such as
  ``get_robot_configs_path()``, ``Path.home() / ...``, ``torch.device("cuda", 0)``,
  ``DeviceCfg()``). Annotations are recorded as raw source text and never evaluated.
* Non-literal or dynamically mutated ``__all__``, missing modules, unresolved symbols, and
  unresolved star imports fail loudly with a non-zero exit status and a diagnostic naming
  the module and reason.

Usage::

    python rust/crates/curobo-py/tests/api_surface.py
    python rust/crates/curobo-py/tests/api_surface.py --source-root /tmp/x/curobo \\
        --output /tmp/x/api_surface.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA_VERSION = 1
GENERATOR = "rust/crates/curobo-py/tests/api_surface.py"

EXPECTED_TOP_LEVEL_MODULES: tuple[str, ...] = (
    "batch_motion_planner",
    "collision_checking",
    "config_io",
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
EXPECTED_TOTAL_ALL_SYMBOLS = 125

EXPECTED_CONTENT_HELPERS: tuple[str, ...] = (
    "get_content_root",
    "get_assets_path",
    "get_configs_path",
    "get_robot_configs_path",
    "get_task_configs_path",
    "get_scene_configs_path",
    "list_available_robots",
    "get_robot_path",
)

PROTOCOL_DUNDERS = frozenset(
    {
        "__bool__",
        "__call__",
        "__contains__",
        "__enter__",
        "__eq__",
        "__exit__",
        "__getitem__",
        "__hash__",
        "__iter__",
        "__len__",
        "__ne__",
        "__repr__",
        "__setitem__",
        "__str__",
    }
)
ENUM_BASE_NAMES = frozenset({"Enum", "IntEnum", "Flag", "IntFlag", "StrEnum", "ReprEnum"})

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "curobo"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "api_surface.json"
_UNSET = object()


class SurfaceError(Exception):
    pass


class ModuleSourceNotFoundError(SurfaceError):
    pass


class NotFoundError(SurfaceError):
    pass


@dataclass
class Binding:
    kind: str
    name: str
    node: Optional[ast.AST] = None
    module: Optional[str] = None
    imported_name: Optional[str] = None


@dataclass
class ParsedModule:
    name: str
    path: Path
    rel_path: str
    tree: ast.Module
    bindings: list[Binding] = field(default_factory=list)
    from_imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    module_imports: dict[str, str] = field(default_factory=dict)
    star_imports: list[str] = field(default_factory=list)


@dataclass
class Resolution:
    kind: str
    module: str
    name: str
    node: ast.AST
    chain: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ClassAnalysis:
    module: str
    name: str
    qualified_name: str
    rel_path: str
    node: ast.ClassDef
    bases: list[dict[str, Any]]
    local_bases: list[tuple[str, str]]
    decorated: bool
    is_dataclass: bool
    is_enum: bool
    frozen: bool
    dataclass_items: list[dict[str, Any]]
    dataclass_meta: Optional[dict[str, Any]]
    own_members: "OrderedDict[str, dict[str, Any]]"
    constructor: dict[str, Any]
    members: "OrderedDict[str, dict[str, Any]]"


def _module_short_name(module_name: str) -> str:
    return module_name.rsplit(".", 1)[-1]


def _is_public_member_name(name: str) -> bool:
    if name in PROTOCOL_DUNDERS:
        return True
    return not name.startswith("_")


def _callable_simple_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_field_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and _callable_simple_name(node.func) == "field"


def _literal_bool(node: ast.expr, label: str) -> bool:
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise SurfaceError(
            f"non-literal boolean option {label}={ast.unparse(node)}"
        ) from exc
    if not isinstance(value, bool):
        raise SurfaceError(
            f"expected a boolean literal for {label}, found {ast.unparse(node)}"
        )
    return value


def _to_json_literal(value: Any) -> tuple[Any, bool]:
    """Convert an ``ast.literal_eval`` result to JSON, reporting whether it is safe."""
    if value is None or isinstance(value, (bool, int, str)):
        return value, True
    if isinstance(value, float):
        return (value, True) if math.isfinite(value) else (None, False)
    if isinstance(value, (list, tuple)):
        converted: list[Any] = []
        for item in value:
            item_value, ok = _to_json_literal(item)
            if not ok:
                return None, False
            converted.append(item_value)
        return converted, True
    if isinstance(value, dict):
        converted_dict: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return None, False
            item_value, ok = _to_json_literal(item)
            if not ok:
                return None, False
            converted_dict[key] = item_value
        return converted_dict, True
    if isinstance(value, set):
        converted_set: list[Any] = []
        for item in sorted(value, key=repr):
            item_value, ok = _to_json_literal(item)
            if not ok:
                return None, False
            converted_set.append(item_value)
        return converted_set, True
    return None, False


def _describe_factory(node: ast.expr) -> dict[str, Any]:
    source = ast.unparse(node)
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = ast.unparse(node)
    elif isinstance(node, ast.Lambda):
        name = "<lambda>"
    elif isinstance(node, ast.Call):
        name = _callable_simple_name(node.func) or source
    else:
        name = source
    if name == "Instance":
        descriptor = "factory:Instance"
    else:
        descriptor = "factory:" + name
    return {
        "kind": "factory",
        "name": name,
        "source": source,
        "descriptor": descriptor,
    }


def _describe_default_expr(node: ast.expr) -> dict[str, Any]:
    """Return a literal, factory, or opaque descriptor for a default expression."""
    if isinstance(node, ast.Call) and _callable_simple_name(node.func) == "Instance":
        return _describe_factory(node)
    source = ast.unparse(node)
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        value = _UNSET
    if value is not _UNSET:
        json_value, ok = _to_json_literal(value)
        if ok:
            return {
                "kind": "literal",
                "value": json_value,
                "python_type": type(value).__name__,
                "source": source,
                "descriptor": "literal:" + repr(value),
            }
    return {
        "kind": "opaque",
        "source": source,
        "descriptor": "opaque:" + source,
    }


def _parse_field_options(node: ast.Call, context: str) -> dict[str, Any]:
    """Parse ``field(default=..., default_factory=..., init=..., kw_only=...)``."""
    default_node: Optional[ast.expr] = None
    factory_node: Optional[ast.expr] = None
    kw_only = False
    init = True
    for keyword in node.keywords:
        if keyword.arg == "default":
            default_node = keyword.value
        elif keyword.arg == "default_factory":
            factory_node = keyword.value
        elif keyword.arg == "kw_only":
            try:
                kw_only = _literal_bool(keyword.value, "kw_only")
            except SurfaceError as exc:
                raise SurfaceError(f"{context}: {exc}") from exc
        elif keyword.arg == "init":
            try:
                init = _literal_bool(keyword.value, "init")
            except SurfaceError as exc:
                raise SurfaceError(f"{context}: {exc}") from exc
    if default_node is not None and factory_node is not None:
        raise SurfaceError(f"{context}: field() cannot set both default and default_factory")
    if factory_node is not None:
        default = _describe_factory(factory_node)
        has_default = True
    elif default_node is not None:
        default = _describe_default_expr(default_node)
        has_default = True
    else:
        default = None
        has_default = False
    return {
        "has_default": has_default,
        "default": default,
        "kw_only": kw_only,
        "init": init,
    }


def _annotation_head(annotation: str) -> str:
    head = annotation.split("[", 1)[0].strip()
    return head.rsplit(".", 1)[-1]


def _iter_target_names(target: ast.expr) -> Iterable[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _iter_target_names(element)


class SelfAttributeVisitor(ast.NodeVisitor):
    """Collect ``self.<name> = ...`` assignments in one method body."""

    def __init__(self) -> None:
        self.found: list[tuple[int, int, str, Optional[str]]] = []
        self._nesting = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        if self._nesting == 0:
            self._nesting += 1
            self.generic_visit(node)
            self._nesting -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: D401
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._record_target(target, None, node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_target(
            node.target,
            ast.unparse(node.annotation) if node.annotation is not None else None,
            node,
        )
        if node.value is not None:
            self.visit(node.value)

    def _record_target(
        self, target: ast.expr, annotation: Optional[str], node: ast.AST
    ) -> None:
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            self.found.append(
                (
                    getattr(node, "lineno", 0),
                    getattr(target, "col_offset", 0),
                    target.attr,
                    annotation,
                )
            )


def _collect_self_assignments(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[tuple[str, Optional[str]]]:
    visitor = SelfAttributeVisitor()
    visitor._nesting = 1
    for statement in method.body:
        visitor.visit(statement)
    visitor.found.sort(key=lambda item: (item[0], item[1]))
    seen: set[str] = set()
    result: list[tuple[str, Optional[str]]] = []
    for _line, _col, name, annotation in visitor.found:
        if name in seen:
            continue
        seen.add(name)
        result.append((name, annotation))
    return result


def _extract_parameters(
    args: ast.arguments, implicit_kind: Optional[str]
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Extract callable parameters, stripping the first bound parameter if present.

    ``implicit_kind`` is ``"self"`` for instance methods/constructors/properties,
    ``"cls"`` for classmethods, and ``None`` for module functions/staticmethods. When it
    is not ``None``, the first positional parameter is stripped (matching Python method
    binding) and its actual source name is returned as the implicit parameter.
    """
    positional: list[ast.arg] = list(args.posonlyargs) + list(args.args)
    kinds: dict[int, str] = {}
    for arg in args.posonlyargs:
        kinds[id(arg)] = "POSITIONAL_ONLY"
    for arg in args.args:
        kinds[id(arg)] = "POSITIONAL_OR_KEYWORD"
    default_nodes: list[Optional[ast.expr]] = [None] * (
        len(positional) - len(args.defaults)
    ) + list(args.defaults)
    raw: list[tuple[ast.arg, str, Optional[ast.expr]]] = [
        (arg, kinds[id(arg)], default_node)
        for arg, default_node in zip(positional, default_nodes)
    ]
    if args.vararg is not None:
        raw.append((args.vararg, "VAR_POSITIONAL", None))
    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
        raw.append((arg, "KEYWORD_ONLY", default_node))
    if args.kwarg is not None:
        raw.append((args.kwarg, "VAR_KEYWORD", None))

    implicit_name: Optional[str] = None
    if implicit_kind is not None and raw:
        first_arg, first_kind, _ = raw[0]
        if first_kind in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"):
            implicit_name = first_arg.arg
            raw = raw[1:]

    parameters: list[dict[str, Any]] = []
    for order, (arg, kind, default_node) in enumerate(raw):
        has_default = default_node is not None
        default = _describe_default_expr(default_node) if default_node is not None else None
        required = (
            kind in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY")
            and not has_default
        )
        parameters.append(
            {
                "name": arg.arg,
                "kind": kind,
                "order": order,
                "required": required,
                "has_default": has_default,
                "default": default,
                "annotation": ast.unparse(arg.annotation) if arg.annotation else None,
            }
        )
    return parameters, implicit_name


def _render_signature(parameters: list[dict[str, Any]], returns: Optional[str]) -> str:
    parts: list[str] = []
    posonly_total = sum(1 for p in parameters if p["kind"] == "POSITIONAL_ONLY")
    posonly_seen = 0
    saw_var_positional = False
    keyword_marker_added = False
    for parameter in parameters:
        kind = parameter["kind"]
        if kind == "KEYWORD_ONLY" and not saw_var_positional and not keyword_marker_added:
            parts.append("*")
            keyword_marker_added = True
        prefix = ""
        if kind == "VAR_POSITIONAL":
            prefix = "*"
            saw_var_positional = True
        elif kind == "VAR_KEYWORD":
            prefix = "**"
        text = prefix + parameter["name"]
        if parameter.get("annotation"):
            text += ": " + str(parameter["annotation"])
        if parameter.get("has_default") and parameter.get("default") is not None:
            text += " = " + str(parameter["default"]["source"])
        parts.append(text)
        if kind == "POSITIONAL_ONLY":
            posonly_seen += 1
            if posonly_seen == posonly_total:
                parts.append("/")
    signature = "(" + ", ".join(parts) + ")"
    if returns:
        signature += " -> " + returns
    return signature


class ApiSurfaceExtractor:
    def __init__(self, source_root: Path) -> None:
        self.source_root = source_root.resolve()
        self.repo_root = self.source_root.parent
        self._cache: dict[str, ParsedModule] = {}
        self._class_cache: dict[str, ClassAnalysis] = {}

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.repo_root).as_posix()
        except ValueError:
            return str(path)

    def _module_path(self, module_name: str) -> Path:
        base = self.repo_root.joinpath(*module_name.split("."))
        file_path = base.with_suffix(".py")
        if file_path.is_file():
            return file_path
        package_init = base / "__init__.py"
        if package_init.is_file():
            return package_init
        raise ModuleSourceNotFoundError(
            f"{module_name}: source file not found for {self._display_path(file_path)}"
        )

    def parse_module(self, module_name: str) -> ParsedModule:
        cached = self._cache.get(module_name)
        if cached is not None:
            return cached
        path = self._module_path(module_name)
        rel_path = self._display_path(path)
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            raise SurfaceError(
                f"{module_name}: failed to parse {rel_path}: {exc.msg} (line {exc.lineno})"
            ) from exc
        except OSError as exc:
            raise SurfaceError(f"{module_name}: failed to read {rel_path}: {exc}") from exc

        parsed = ParsedModule(
            name=module_name,
            path=path,
            rel_path=rel_path,
            tree=tree,
        )
        for statement in tree.body:
            if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                parsed.bindings.append(Binding("definition", statement.name, statement))
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    for name in _iter_target_names(target):
                        parsed.bindings.append(Binding("definition", name, statement))
            elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                parsed.bindings.append(
                    Binding("definition", statement.target.id, statement)
                )
            elif isinstance(statement, ast.ImportFrom):
                base_module = self._resolve_from_base(module_name, statement)
                for alias in statement.names:
                    if alias.name == "*":
                        parsed.bindings.append(
                            Binding("star", "*", None, module=base_module, imported_name="*")
                        )
                        parsed.star_imports.append(base_module)
                    else:
                        local_name = alias.asname or alias.name
                        parsed.bindings.append(
                            Binding(
                                "import",
                                local_name,
                                None,
                                module=base_module,
                                imported_name=alias.name,
                            )
                        )
                        parsed.from_imports[local_name] = (base_module, alias.name)
            elif isinstance(statement, ast.Import):
                for alias in statement.names:
                    local_name = alias.asname or alias.name.split(".", 1)[0]
                    parsed.bindings.append(
                        Binding("module_import", local_name, None, module=alias.name)
                    )
                    parsed.module_imports[local_name] = alias.name
        self._cache[module_name] = parsed
        return parsed

    def _resolve_from_base(self, current_module: str, node: ast.ImportFrom) -> str:
        if node.level == 0:
            return node.module or ""
        parts = current_module.split(".")
        package_parts = parts[:-1]
        if len(package_parts) < node.level - 1:
            raise SurfaceError(
                f"{current_module}: relative import level {node.level} escapes the package"
            )
        base_parts = package_parts[: len(package_parts) - (node.level - 1)]
        if node.module:
            base_parts = base_parts + node.module.split(".")
        return ".".join(base_parts)

    def extract_literal_all(self, parsed: ParsedModule) -> list[str]:
        assignments: list[ast.Assign | ast.AnnAssign] = []
        for statement in parsed.tree.body:
            if isinstance(statement, ast.Assign):
                if any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in statement.targets
                ):
                    assignments.append(statement)
            elif isinstance(statement, ast.AnnAssign):
                if isinstance(statement.target, ast.Name) and statement.target.id == "__all__":
                    assignments.append(statement)
            elif isinstance(statement, ast.AugAssign):
                if isinstance(statement.target, ast.Name) and statement.target.id == "__all__":
                    raise SurfaceError(
                        f"{parsed.name}: non-literal __all__: augmented assignment "
                        f"`{ast.unparse(statement)}`"
                    )
            elif isinstance(statement, ast.Delete):
                if any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in statement.targets
                ):
                    raise SurfaceError(f"{parsed.name}: non-literal __all__: deleted")
        for node in ast.walk(parsed.tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "__all__"
            ):
                raise SurfaceError(
                    f"{parsed.name}: non-literal __all__: mutated via "
                    f"`{ast.unparse(node)}`"
                )
            if (
                isinstance(node, ast.AugAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "__all__"
            ):
                raise SurfaceError(
                    f"{parsed.name}: non-literal __all__: augmented assignment "
                    f"`{ast.unparse(node)}`"
                )
        if not assignments:
            raise SurfaceError(
                f"{parsed.name}: missing literal __all__ (cannot infer dynamic exports)"
            )
        if len(assignments) > 1:
            raise SurfaceError(
                f"{parsed.name}: non-literal __all__: multiple assignments "
                f"(lines {', '.join(str(a.lineno) for a in assignments)})"
            )
        value = assignments[0].value
        if value is None:
            raise SurfaceError(f"{parsed.name}: non-literal __all__: no value")
        if not isinstance(value, (ast.List, ast.Tuple)):
            raise SurfaceError(
                f"{parsed.name}: non-literal __all__: expected a list or tuple of "
                f"string literals, found {type(value).__name__}: {ast.unparse(value)}"
            )
        names: list[str] = []
        for element in value.elts:
            if not (isinstance(element, ast.Constant) and isinstance(element.value, str)):
                raise SurfaceError(
                    f"{parsed.name}: non-literal __all__ element: "
                    f"{ast.unparse(element)} (expected a string literal)"
                )
            names.append(element.value)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise SurfaceError(f"{parsed.name}: duplicate __all__ entries: {duplicates}")
        return names

    def resolve(
        self,
        module_name: str,
        name: str,
        seen: Optional[set[tuple[str, str]]] = None,
    ) -> Resolution:
        seen = set() if seen is None else seen
        key = (module_name, name)
        if key in seen:
            raise SurfaceError(
                f"{module_name}: circular import while resolving symbol {name!r}"
            )
        seen.add(key)
        parsed = self.parse_module(module_name)
        for binding in reversed(parsed.bindings):
            if binding.kind == "definition" and binding.name == name:
                node = binding.node
                if isinstance(node, ast.ClassDef):
                    kind = "class"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "function"
                elif isinstance(node, ast.Assign):
                    kind = "assign"
                else:
                    kind = "annassign"
                return Resolution(
                    kind=kind,
                    module=module_name,
                    name=name,
                    node=node,  # type: ignore[arg-type]
                    chain=[],
                )
            if binding.kind == "import" and binding.name == name:
                base = binding.module or ""
                imported_name = binding.imported_name or name
                if not (base == "curobo" or base.startswith("curobo.")):
                    raise SurfaceError(
                        f"{module_name}: symbol {name!r} is imported from external module "
                        f"{base!r}; only curobo definitions are part of the surface"
                    )
                try:
                    target = self.resolve(base, imported_name, seen)
                except NotFoundError as exc:
                    raise SurfaceError(
                        f"{module_name}: cannot resolve {name!r} from {base}: {exc}"
                    ) from exc
                hop = {
                    "from": f"{module_name}:{name}",
                    "to": f"{base}:{imported_name}",
                }
                target.chain = [hop] + target.chain
                return target
            if binding.kind == "module_import" and binding.name == name:
                raise SurfaceError(
                    f"{module_name}: symbol {name!r} refers to module import "
                    f"{binding.module!r}, not a public API definition"
                )
            if binding.kind == "star":
                base = binding.module or ""
                if not (base == "curobo" or base.startswith("curobo.")):
                    raise SurfaceError(
                        f"{module_name}: unresolved star import from external module "
                        f"{base!r} while resolving {name!r}"
                    )
                try:
                    target = self.resolve(base, name, set(seen))
                except NotFoundError:
                    continue
                except ModuleSourceNotFoundError as exc:
                    raise SurfaceError(
                        f"{module_name}: unresolved star import from {base!r} while "
                        f"resolving {name!r}: {exc}"
                    ) from exc
                hop = {"from": f"{module_name}:{name}", "to": f"{base}:{name} (*)"}
                target.chain = [hop] + target.chain
                return target
        if parsed.star_imports:
            targets = ", ".join(sorted(set(parsed.star_imports)))
            raise SurfaceError(
                f"{module_name}: unresolved star import(s) from {targets} while "
                f"resolving {name!r}: name not found"
            )
        raise NotFoundError(f"{module_name}: symbol {name!r} not found")

    def _class_resolution(self, module_name: str, class_name: str) -> Resolution:
        resolution = self.resolve(module_name, class_name)
        if resolution.kind != "class":
            raise SurfaceError(
                f"{module_name}: {class_name!r} is a {resolution.kind}, expected a class"
            )
        return resolution

    def _resolve_base(
        self, parsed: ParsedModule, expression: ast.expr
    ) -> dict[str, Any]:
        display = ast.unparse(expression)
        if isinstance(expression, ast.Name):
            name = expression.id
            if name in parsed.from_imports:
                base_module, original = parsed.from_imports[name]
                if base_module == "curobo" or base_module.startswith("curobo."):
                    return {
                        "name": name,
                        "module": base_module,
                        "target": f"{base_module}.{original}",
                        "resolved": True,
                        "external": False,
                    }
                qualified = f"{base_module}.{original}" if base_module else original
                return {
                    "name": name,
                    "module": base_module or None,
                    "target": qualified,
                    "resolved": False,
                    "external": True,
                }
            if name in parsed.module_imports:
                return {
                    "name": name,
                    "module": parsed.module_imports[name],
                    "target": parsed.module_imports[name],
                    "resolved": False,
                    "external": True,
                }
            for binding in reversed(parsed.bindings):
                if binding.kind == "definition" and binding.name == name:
                    if isinstance(binding.node, ast.ClassDef):
                        return {
                            "name": name,
                            "module": parsed.name,
                            "target": f"{parsed.name}.{name}",
                            "resolved": True,
                            "external": False,
                        }
                    break
            return {
                "name": name,
                "module": None,
                "target": display,
                "resolved": False,
                "external": True,
            }
        if isinstance(expression, ast.Attribute):
            parts: list[str] = []
            current: ast.expr = expression
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            parts.reverse()
            root = parts[0]
            remainder = ".".join(parts[1:])
            if root in parsed.module_imports:
                bound = parsed.module_imports[root]
                if display.startswith(bound + "."):
                    full = display
                else:
                    full = bound + "." + remainder if remainder else bound
                module_part, _, _ = full.rpartition(".")
                is_internal = module_part == "curobo" or module_part.startswith("curobo.")
                return {
                    "name": expression.attr,
                    "module": module_part or None,
                    "target": full,
                    "resolved": is_internal,
                    "external": not is_internal,
                }
            if root in parsed.from_imports:
                base_module, original = parsed.from_imports[root]
                qualified = ".".join(part for part in (base_module, original, remainder) if part)
                module_part, _, name_part = qualified.rpartition(".")
                is_internal = module_part == "curobo" or module_part.startswith("curobo.")
                return {
                    "name": name_part or original,
                    "module": module_part or None,
                    "target": qualified,
                    "resolved": is_internal,
                    "external": not is_internal,
                }
        return {
            "name": display,
            "module": None,
            "target": display,
            "resolved": False,
            "external": True,
        }

    def _analyze_class(
        self,
        module_name: str,
        class_name: str,
        stack: set[str],
    ) -> ClassAnalysis:
        qualified_name = f"{module_name}.{class_name}"
        cached = self._class_cache.get(qualified_name)
        if cached is not None:
            return cached
        if qualified_name in stack:
            raise SurfaceError(
                f"{qualified_name}: circular class inheritance while analyzing bases"
            )
        stack.add(qualified_name)
        resolution = self._class_resolution(module_name, class_name)
        node = resolution.node
        assert isinstance(node, ast.ClassDef)
        parsed = self.parse_module(resolution.module)
        class_short = resolution.name

        dataclass_flag, frozen_flag, kw_only_flag = self._parse_dataclass_decorator(
            node, qualified_name
        )

        bases: list[dict[str, Any]] = []
        local_bases: list[tuple[str, str]] = []
        for base_expr in node.bases:
            base_record = self._resolve_base(parsed, base_expr)
            if base_record["resolved"]:
                target_module, _, target_name = base_record["target"].rpartition(".")
                base_resolution = self.resolve(target_module, target_name)
                if base_resolution.kind != "class":
                    raise SurfaceError(
                        f"{qualified_name}: base {base_record['target']} is a "
                        f"{base_resolution.kind}, expected a class"
                    )
                base_record["target"] = f"{base_resolution.module}.{base_resolution.name}"
                local_bases.append((base_resolution.module, base_resolution.name))
            bases.append(base_record)

        base_analyses = [
            self._analyze_class(base_module, base_name, stack)
            for base_module, base_name in local_bases
        ]
        is_enum = any(
            (
                base["external"]
                and base["name"] in ENUM_BASE_NAMES
            )
            for base in bases
        ) or any(base.is_enum for base in base_analyses)

        inherited_dataclass = any(base.is_dataclass for base in base_analyses)
        is_dataclass = dataclass_flag or inherited_dataclass
        frozen = (
            frozen_flag
            if dataclass_flag
            else next((base.frozen for base in base_analyses if base.is_dataclass), False)
        )

        own_items: list[dict[str, Any]] = []
        own_field_map: dict[str, dict[str, Any]] = {}
        if dataclass_flag:
            own_items = self._collect_own_dataclass_items(
                node,
                qualified_name,
                class_short,
                kw_only_flag,
            )
            for item in own_items:
                if not item["is_init_var"]:
                    own_field_map[item["name"]] = item

        combined_items: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for base in base_analyses:
            for item in base.dataclass_items:
                combined_items[item["name"]] = copy.deepcopy(item)
        for item in own_items:
            combined_items[item["name"]] = copy.deepcopy(item)
        dataclass_items: list[dict[str, Any]] = []
        fields: list[dict[str, Any]] = []
        init_vars: list[dict[str, Any]] = []
        for combined_order, item in enumerate(combined_items.values()):
            record = copy.deepcopy(item)
            record["combined_order"] = combined_order
            record["inherited"] = record["declared_in"] != qualified_name
            if record["is_init_var"]:
                record["order"] = len(init_vars)
                init_vars.append(record)
            else:
                record["order"] = len(fields)
                fields.append(record)
            dataclass_items.append(record)

        own_members, own_init = self._collect_own_members(
            parsed,
            node,
            qualified_name,
            class_short,
            dataclass_flag,
            is_enum,
            own_field_map,
        )

        constructor = self._build_constructor(
            node,
            qualified_name,
            dataclass_items,
            local_bases,
            base_analyses,
            own_init,
        )

        if is_dataclass:
            dataclass_meta: Optional[dict[str, Any]] = {
                "decorated": dataclass_flag,
                "inherited": (not dataclass_flag) and inherited_dataclass,
                "frozen": frozen,
                "kw_only": kw_only_flag,
                "field_count": len(fields),
                "init_var_count": len(init_vars),
                "fields": fields,
                "init_vars": init_vars,
            }
        else:
            dataclass_meta = None

        members = self._merge_members(
            qualified_name, own_members, local_bases, stack
        )

        analysis = ClassAnalysis(
            module=resolution.module,
            name=class_short,
            qualified_name=qualified_name,
            rel_path=parsed.rel_path,
            node=node,
            bases=bases,
            local_bases=local_bases,
            decorated=dataclass_flag,
            is_dataclass=is_dataclass,
            is_enum=is_enum,
            frozen=frozen,
            dataclass_items=dataclass_items,
            dataclass_meta=dataclass_meta,
            own_members=own_members,
            constructor=constructor,
            members=members,
        )
        self._class_cache[qualified_name] = analysis
        stack.discard(qualified_name)
        return analysis

    def _parse_dataclass_decorator(
        self, node: ast.ClassDef, qualified_name: str
    ) -> tuple[bool, bool, bool]:
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if _callable_simple_name(target) != "dataclass":
                continue
            frozen = False
            kw_only = False
            if isinstance(decorator, ast.Call):
                for keyword in decorator.keywords:
                    if keyword.arg in ("frozen", "kw_only"):
                        try:
                            value = _literal_bool(keyword.value, keyword.arg)
                        except SurfaceError as exc:
                            raise SurfaceError(f"{qualified_name}: {exc}") from exc
                        if keyword.arg == "frozen":
                            frozen = value
                        else:
                            kw_only = value
                    elif keyword.arg == "init":
                        try:
                            value = _literal_bool(keyword.value, "init")
                        except SurfaceError as exc:
                            raise SurfaceError(f"{qualified_name}: {exc}") from exc
                        if not value:
                            raise SurfaceError(
                                f"{qualified_name}: @dataclass(init=False) is not supported "
                                "by the constructor extractor"
                            )
                    elif keyword.arg is None:
                        raise SurfaceError(
                            f"{qualified_name}: @dataclass(**kwargs) is not a literal decorator"
                        )
            return True, frozen, kw_only
        return False, False, False

    def _collect_own_dataclass_items(
        self,
        node: ast.ClassDef,
        qualified_name: str,
        class_short: str,
        class_kw_only: bool,
    ) -> list[dict[str, Any]]:
        items: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for statement in node.body:
            if not (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
            ):
                continue
            name = statement.target.id
            annotation = ast.unparse(statement.annotation)
            head = _annotation_head(annotation)
            if head == "ClassVar":
                continue
            is_init_var = head == "InitVar"
            if statement.value is None:
                field_options = {
                    "has_default": False,
                    "default": None,
                    "kw_only": False,
                    "init": True,
                }
            elif _is_field_call(statement.value):
                assert isinstance(statement.value, ast.Call)
                field_options = _parse_field_options(
                    statement.value, f"{qualified_name}.{name}"
                )
            else:
                field_options = {
                    "has_default": True,
                    "default": _describe_default_expr(statement.value),
                    "kw_only": False,
                    "init": True,
                }
            kw_only = class_kw_only or bool(field_options["kw_only"])
            init_flag = bool(field_options["init"])
            has_default = bool(field_options["has_default"])
            item = {
                "name": name,
                "is_init_var": is_init_var,
                "kw_only": kw_only,
                "init": init_flag,
                "required": (not has_default) and init_flag,
                "has_default": has_default,
                "default": field_options["default"],
                "annotation": annotation,
                "declared_in": qualified_name,
                "declared_in_class": class_short,
                "inherited": False,
            }
            items[name] = item
        return list(items.values())

    def _collect_own_members(
        self,
        parsed: ParsedModule,
        node: ast.ClassDef,
        qualified_name: str,
        class_short: str,
        dataclass_decorated: bool,
        is_enum: bool,
        own_field_map: dict[str, dict[str, Any]],
    ) -> tuple["OrderedDict[str, dict[str, Any]]", Optional[ast.FunctionDef | ast.AsyncFunctionDef]]:
        members: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        own_init: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
        functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                name = statement.target.id
                annotation = ast.unparse(statement.annotation)
                if dataclass_decorated:
                    head = _annotation_head(annotation)
                    if head == "ClassVar":
                        if _is_public_member_name(name):
                            members[name] = self._attribute_record(
                                name,
                                qualified_name,
                                class_short,
                                parsed.name,
                                scope="class",
                                annotation=annotation,
                                default=(
                                    _describe_default_expr(statement.value)
                                    if statement.value is not None
                                    else None
                                ),
                                is_dataclass_field=False,
                                enum_member=False,
                            )
                        continue
                    if head == "InitVar":
                        continue
                    item = own_field_map.get(name)
                    if item is None:
                        continue
                    members[name] = self._attribute_record(
                        name,
                        qualified_name,
                        class_short,
                        parsed.name,
                        scope="class",
                        annotation=annotation,
                        default=copy.deepcopy(item["default"]),
                        is_dataclass_field=True,
                        enum_member=False,
                    )
                    record = members[name]
                    record["kw_only"] = item["kw_only"]
                    record["required"] = item["required"]
                    record["init"] = item["init"]
                    record["has_default"] = item["has_default"]
                else:
                    if _is_public_member_name(name):
                        members[name] = self._attribute_record(
                            name,
                            qualified_name,
                            class_short,
                            parsed.name,
                            scope="class",
                            annotation=annotation,
                            default=(
                                _describe_default_expr(statement.value)
                                if statement.value is not None
                                else None
                            ),
                            is_dataclass_field=False,
                            enum_member=False,
                        )
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    for name in _iter_target_names(target):
                        if not _is_public_member_name(name):
                            continue
                        members[name] = self._attribute_record(
                            name,
                            qualified_name,
                            class_short,
                            parsed.name,
                            scope="class",
                            annotation=None,
                            default=_describe_default_expr(statement.value),
                            is_dataclass_field=False,
                            enum_member=is_enum,
                        )
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if statement.name == "__init__":
                    own_init = statement
                functions.append(statement)

        pending_properties: dict[str, dict[str, Any]] = {}
        property_records: dict[str, dict[str, Any]] = {}
        instance_attrs: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

        for function in functions:
            decorator_strings = [ast.unparse(d) for d in function.decorator_list]
            role, property_base = self._function_role(function)
            is_dunder_protocol = function.name in PROTOCOL_DUNDERS
            if function.name == "__init__":
                self._collect_instance_attributes(
                    function,
                    instance_attrs,
                    qualified_name,
                    class_short,
                    parsed.name,
                )
                continue
            self._collect_instance_attributes(
                function,
                instance_attrs,
                qualified_name,
                class_short,
                parsed.name,
            )
            if role in ("property_setter", "property_deleter"):
                target_name = property_base or function.name
                target = property_records.get(target_name) or pending_properties.get(
                    target_name
                )
                if target is None:
                    target = {
                        "name": target_name,
                        "kind": "property",
                        "declared_in": qualified_name,
                        "declared_in_class": class_short,
                        "declared_in_module": parsed.name,
                        "inherited": False,
                        "overrides": None,
                        "implicit_parameter": "self",
                        "signature": "()",
                        "parameters": [],
                        "returns": None,
                        "decorators": [],
                        "has_setter": False,
                        "setter_parameters": None,
                        "setter_signature": None,
                        "has_deleter": False,
                    }
                    pending_properties[target_name] = target
                if role == "property_setter":
                    setter_params, _setter_implicit = _extract_parameters(
                        function.args, "self"
                    )
                    target["has_setter"] = True
                    target["setter_parameters"] = setter_params
                    target["setter_signature"] = _render_signature(
                        setter_params,
                        ast.unparse(function.returns) if function.returns else None,
                    )
                else:
                    target["has_deleter"] = True
                continue
            if not _is_public_member_name(function.name):
                continue
            if role == "property":
                params, implicit = _extract_parameters(function.args, "self")
                returns = ast.unparse(function.returns) if function.returns else None
                record: dict[str, Any] = {
                    "name": function.name,
                    "kind": "property",
                    "declared_in": qualified_name,
                    "declared_in_class": class_short,
                    "declared_in_module": parsed.name,
                    "inherited": False,
                    "overrides": None,
                    "implicit_parameter": implicit,
                    "signature": _render_signature(params, returns),
                    "parameters": params,
                    "returns": returns,
                    "decorators": decorator_strings,
                    "has_setter": False,
                    "setter_parameters": None,
                    "setter_signature": None,
                    "has_deleter": False,
                }
                pending = pending_properties.pop(function.name, None)
                if pending is not None:
                    record["has_setter"] = pending["has_setter"]
                    record["setter_parameters"] = pending["setter_parameters"]
                    record["setter_signature"] = pending["setter_signature"]
                    record["has_deleter"] = pending["has_deleter"]
                members[function.name] = record
                property_records[function.name] = record
                continue

            implicit_kind = "cls" if role == "classmethod" else (
                None if role == "staticmethod" else "self"
            )
            params, implicit = _extract_parameters(function.args, implicit_kind)
            returns = ast.unparse(function.returns) if function.returns else None
            members[function.name] = {
                "name": function.name,
                "kind": role,
                "declared_in": qualified_name,
                "declared_in_class": class_short,
                "declared_in_module": parsed.name,
                "inherited": False,
                "overrides": None,
                "implicit_parameter": implicit,
                "signature": _render_signature(params, returns),
                "parameters": params,
                "returns": returns,
                "decorators": decorator_strings,
            }

        for property_name, pending in pending_properties.items():
            if _is_public_member_name(property_name):
                members[property_name] = pending
                property_records[property_name] = pending

        for name, record in instance_attrs.items():
            if name in members:
                continue
            if not _is_public_member_name(name):
                continue
            members[name] = record

        return members, own_init

    def _function_role(
        self, function: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[str, Optional[str]]:
        role = "method"
        for decorator in function.decorator_list:
            if isinstance(decorator, ast.Name):
                if decorator.id == "staticmethod":
                    role = "staticmethod"
                elif decorator.id == "classmethod":
                    role = "classmethod"
                elif decorator.id == "property":
                    return "property", None
            elif isinstance(decorator, ast.Attribute) and isinstance(
                decorator.value, ast.Name
            ):
                if decorator.attr == "setter":
                    return "property_setter", decorator.value.id
                if decorator.attr == "deleter":
                    return "property_deleter", decorator.value.id
        return role, None

    def _collect_instance_attributes(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        instance_attrs: "OrderedDict[str, dict[str, Any]]",
        qualified_name: str,
        class_short: str,
        module_name: str,
    ) -> None:
        for name, annotation in _collect_self_assignments(function):
            if name in instance_attrs:
                continue
            instance_attrs[name] = self._attribute_record(
                name,
                qualified_name,
                class_short,
                module_name,
                scope="instance",
                annotation=annotation,
                default=None,
                is_dataclass_field=False,
                enum_member=False,
                declared_in_method=function.name,
            )

    def _attribute_record(
        self,
        name: str,
        qualified_name: str,
        class_short: str,
        module_name: str,
        *,
        scope: str,
        annotation: Optional[str],
        default: Optional[dict[str, Any]],
        is_dataclass_field: bool,
        enum_member: bool,
        declared_in_method: Optional[str] = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "name": name,
            "kind": "attribute",
            "declared_in": qualified_name,
            "declared_in_class": class_short,
            "declared_in_module": module_name,
            "inherited": False,
            "overrides": None,
            "scope": scope,
            "annotation": annotation,
            "default": default,
            "has_default": default is not None,
            "is_dataclass_field": is_dataclass_field,
            "enum_member": enum_member,
        }
        if declared_in_method is not None:
            record["declared_in_method"] = declared_in_method
        if is_dataclass_field:
            record.setdefault("kw_only", False)
            record.setdefault("required", default is None)
            record.setdefault("init", True)
        return record

    def _merge_members(
        self,
        qualified_name: str,
        own_members: "OrderedDict[str, dict[str, Any]]",
        local_bases: list[tuple[str, str]],
        stack: set[str],
    ) -> "OrderedDict[str, dict[str, Any]]":
        linear: list[ClassAnalysis] = []
        seen: set[str] = set()

        def visit(analysis_module: str, analysis_name: str) -> None:
            analysis = self._analyze_class(analysis_module, analysis_name, stack)
            if analysis.qualified_name in seen:
                return
            seen.add(analysis.qualified_name)
            for base_module, base_name in analysis.local_bases:
                visit(base_module, base_name)
            linear.append(analysis)

        for base_module, base_name in local_bases:
            visit(base_module, base_name)

        merged: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for analysis in linear:
            for name, member in analysis.own_members.items():
                previous = merged.pop(name, None)
                record = copy.deepcopy(member)
                record["inherited"] = analysis.qualified_name != qualified_name
                if previous is not None and previous["declared_in"] != member["declared_in"]:
                    record["overrides"] = previous["declared_in"]
                elif previous is not None:
                    record["overrides"] = previous.get("overrides")
                else:
                    record["overrides"] = None
                merged[name] = record
        for name, member in own_members.items():
            if member.get("scope") == "instance" and name in merged:
                continue
            previous = merged.pop(name, None)
            record = copy.deepcopy(member)
            record["inherited"] = False
            if previous is not None and previous["declared_in"] != member["declared_in"]:
                record["overrides"] = previous["declared_in"]
            elif previous is not None:
                record["overrides"] = previous.get("overrides")
            else:
                record["overrides"] = None
            merged[name] = record
        return merged

    def _build_constructor(
        self,
        node: ast.ClassDef,
        qualified_name: str,
        dataclass_items: list[dict[str, Any]],
        local_bases: list[tuple[str, str]],
        base_analyses: list[ClassAnalysis],
        own_init: Optional[ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> dict[str, Any]:
        if own_init is not None:
            params, implicit = _extract_parameters(own_init.args, "self")
            return {
                "source": "explicit",
                "inherited_from": None,
                "implicit_parameter": implicit,
                "signature": _render_signature(params, None),
                "parameters": params,
            }
        is_dataclass_now = bool(dataclass_items) or any(
            base.is_dataclass for base in base_analyses
        )
        if is_dataclass_now:
            callable_items = [item for item in dataclass_items if item.get("init", True)]
            ordered = [item for item in callable_items if not item["kw_only"]] + [
                item for item in callable_items if item["kw_only"]
            ]
            params: list[dict[str, Any]] = []
            for order, item in enumerate(ordered):
                params.append(
                    {
                        "name": item["name"],
                        "kind": (
                            "KEYWORD_ONLY" if item["kw_only"] else "POSITIONAL_OR_KEYWORD"
                        ),
                        "order": order,
                        "required": not item["has_default"],
                        "has_default": item["has_default"],
                        "default": copy.deepcopy(item["default"]),
                        "annotation": item["annotation"],
                    }
                )
            return {
                "source": "dataclass",
                "inherited_from": None,
                "implicit_parameter": None,
                "signature": _render_signature(params, None),
                "parameters": params,
            }
        for base in base_analyses:
            if base.constructor["source"] != "not_defined":
                return {
                    "source": "inherited",
                    "inherited_from": base.qualified_name,
                    "implicit_parameter": base.constructor.get("implicit_parameter"),
                    "signature": base.constructor.get("signature"),
                    "parameters": copy.deepcopy(base.constructor.get("parameters", [])),
                }
        return {
            "source": "not_defined",
            "inherited_from": None,
            "implicit_parameter": None,
            "signature": None,
            "parameters": [],
        }

    def _build_symbol_record(
        self,
        public_module: str,
        public_name: str,
        resolution: Resolution,
    ) -> dict[str, Any]:
        defined_parsed = self.parse_module(resolution.module)
        common: dict[str, Any] = {
            "qualified_name": f"{public_module}.{public_name}",
            "public_name": public_name,
            "module": public_module,
            "defined_name": resolution.name,
            "alias": resolution.name != public_name,
            "defined_in": resolution.module,
            "defined_in_file": defined_parsed.rel_path,
            "reexport_chain": copy.deepcopy(resolution.chain),
        }
        if resolution.kind == "class":
            analysis = self._analyze_class(resolution.module, resolution.name, set())
            kind_counts = Counter(member["kind"] for member in analysis.members.values())
            common.update(
                {
                    "kind": "class",
                    "class_name": resolution.name,
                    "defined_qualified_name": analysis.qualified_name,
                    "is_dataclass": analysis.is_dataclass,
                    "is_enum": analysis.is_enum,
                    "bases": analysis.bases,
                    "constructor": analysis.constructor,
                    "dataclass": analysis.dataclass_meta,
                    "members": analysis.members,
                    "member_count": len(analysis.members),
                    "member_kind_counts": {
                        key: kind_counts.get(key, 0)
                        for key in ("method", "staticmethod", "classmethod", "property", "attribute")
                    },
                }
            )
            return common
        if resolution.kind == "function":
            assert isinstance(
                resolution.node, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            function_node = resolution.node
            params, implicit = _extract_parameters(function_node.args, None)
            returns = (
                ast.unparse(function_node.returns) if function_node.returns else None
            )
            is_factory = (
                resolution.module == public_module
                and isinstance(function_node, ast.FunctionDef)
                and public_name[:1].isupper()
            )
            common.update(
                {
                    "kind": "factory_function" if is_factory else "function",
                    "function_name": resolution.name,
                    "implicit_parameter": implicit,
                    "signature": _render_signature(params, returns),
                    "parameters": params,
                    "returns": returns,
                }
            )
            return common
        node = resolution.node
        if isinstance(node, ast.AnnAssign):
            annotation = ast.unparse(node.annotation)
            value_node = node.value
        else:
            annotation = None
            value_node = node.value  # type: ignore[attr-defined]
        if value_node is None:
            value = None
            descriptor = None
        else:
            value = _describe_default_expr(value_node)
            descriptor = value["descriptor"]
        common.update(
            {
                "kind": "constant",
                "annotation": annotation,
                "value": value,
                "descriptor": descriptor,
            }
        )
        return common

    def _validate_layout(self) -> None:
        if not self.source_root.is_dir():
            raise SurfaceError(
                f"source root is not a directory: {self.source_root}"
            )
        if self.source_root.name != "curobo":
            raise SurfaceError(
                f"source root must be the 'curobo' package directory, found "
                f"{self.source_root.name!r} at {self.source_root}"
            )
        discovered = sorted(
            path.stem
            for path in self.source_root.glob("*.py")
            if path.name not in ("__init__.py", "_version.py")
        )
        expected = sorted(EXPECTED_TOP_LEVEL_MODULES)
        if discovered != expected:
            missing = sorted(set(expected) - set(discovered))
            unexpected = sorted(set(discovered) - set(expected))
            raise SurfaceError(
                "top-level module set mismatch under "
                f"{self.source_root}: missing={missing} unexpected={unexpected}"
            )

    def _build_content(self) -> dict[str, Any]:
        module_name = "curobo.content"
        parsed = self.parse_module(module_name)
        all_names = self.extract_literal_all(parsed)
        if set(all_names) != set(EXPECTED_CONTENT_HELPERS):
            raise SurfaceError(
                f"{module_name}: expected content helpers "
                f"{sorted(EXPECTED_CONTENT_HELPERS)}, found {sorted(all_names)}"
            )
        symbols: dict[str, Any] = {}
        for public_name in all_names:
            try:
                symbol_resolution = self.resolve(module_name, public_name)
            except SurfaceError as exc:
                raise SurfaceError(
                    f"{module_name}: failed to resolve __all__ symbol {public_name!r}: {exc}"
                ) from exc
            record = self._build_symbol_record(module_name, public_name, symbol_resolution)
            symbols[f"{module_name}.{public_name}"] = record
        return {
            "module": module_name,
            "file": parsed.rel_path,
            "all": all_names,
            "symbol_count": len(all_names),
            "symbols": symbols,
        }

    def _build_version(self) -> dict[str, Any]:
        try:
            resolution = self.resolve("curobo", "__version__")
        except SurfaceError as exc:
            raise SurfaceError(
                f"curobo: failed to resolve __version__ from curobo._version: {exc}"
            ) from exc
        record = self._build_symbol_record("curobo", "__version__", resolution)
        if record["kind"] != "constant":
            raise SurfaceError(
                f"curobo.__version__: expected a constant, found {record['kind']}"
            )
        return record

    def build(self) -> dict[str, Any]:
        self._validate_layout()
        modules_meta: dict[str, Any] = {}
        symbols: dict[str, Any] = {}
        kind_counts: Counter[str] = Counter()
        total_members = 0

        for module_short in EXPECTED_TOP_LEVEL_MODULES:
            module_name = f"curobo.{module_short}"
            parsed = self.parse_module(module_name)
            all_names = self.extract_literal_all(parsed)
            module_symbol_keys: list[str] = []
            for public_name in all_names:
                try:
                    resolution = self.resolve(module_name, public_name)
                except SurfaceError as exc:
                    raise SurfaceError(
                        f"{module_name}: failed to resolve __all__ symbol "
                        f"{public_name!r}: {exc}"
                    ) from exc
                record = self._build_symbol_record(module_name, public_name, resolution)
                qualified_name = f"{module_name}.{public_name}"
                symbols[qualified_name] = record
                module_symbol_keys.append(qualified_name)
                kind_counts[record["kind"]] += 1
                if record["kind"] == "class":
                    total_members += int(record["member_count"])
            modules_meta[module_name] = {
                "file": parsed.rel_path,
                "all": all_names,
                "symbol_count": len(all_names),
                "symbols": module_symbol_keys,
            }

        total_all_symbols = len(symbols)
        if total_all_symbols != EXPECTED_TOTAL_ALL_SYMBOLS:
            per_module = ", ".join(
                f"{_module_short_name(name)}={meta['symbol_count']}"
                for name, meta in modules_meta.items()
            )
            raise SurfaceError(
                f"expected {EXPECTED_TOTAL_ALL_SYMBOLS} public __all__ symbols across "
                f"{len(EXPECTED_TOP_LEVEL_MODULES)} modules, found {total_all_symbols} "
                f"({per_module})"
            )
        if total_members <= 0:
            raise SurfaceError("total_member_count is 0; member extraction failed")

        content = self._build_content()
        version = self._build_version()
        top_level_modules = [f"curobo.{short}" for short in EXPECTED_TOP_LEVEL_MODULES]

        return {
            "schema_version": SCHEMA_VERSION,
            "generator": GENERATOR,
            "source_root": "curobo",
            "conventions": {
                "top_level_modules": (
                    "The 23 public curobo/*.py modules (excluding __init__.py and "
                    "_version.py); content helpers and __version__ are separate."
                ),
                "total_all_symbols": (
                    "Number of literal __all__ names across the 23 top-level modules "
                    "(must equal 125); curobo.content (8 helpers) and curobo.__version__ "
                    "are tracked separately."
                ),
                "total_member_count": (
                    "Sum of member_count over all class symbols in 'symbols' (public "
                    "methods/staticmethod/classmethod/properties/attributes including "
                    "base-first inherited members; constructors are stored separately)."
                ),
                "members": (
                    "Public members only (names not starting with '_' plus protocol "
                    "dunders such as __call__/__len__/__getitem__/__enter__/__exit__/"
                    "__eq__); dataclass fields are always included. Base-first "
                    "inherited members are flattened; 'overrides' names the overridden "
                    "class when a subclass redefines a member."
                ),
                "parameters": (
                    "Implicit self/cls is stripped from 'parameters' and recorded in "
                    "'implicit_parameter' (null for module functions, staticmethods, "
                    "and dataclass-generated constructors). 'order' is 0-based."
                ),
                "defaults": (
                    "Normalized descriptors: {kind:literal, value, python_type, source, "
                    "descriptor}; {kind:factory, name, source, descriptor} where "
                    "field(default_factory=f) -> 'factory:f' and Instance() -> "
                    "'factory:Instance'; {kind:opaque, source, descriptor} for any "
                    "non-literal expression. Annotations are raw source text and are "
                    "never evaluated."
                ),
                "dataclass": (
                    "is_dataclass is true when a class is decorated with @dataclass or "
                    "inherits a dataclass (matching dataclasses.is_dataclass). 'fields' "
                    "matches dataclasses.fields() (InitVar/ClassVar excluded, base-first "
                    "flattened); 'init_vars' lists InitVar constructor parameters."
                ),
                "reexport_chain": (
                    "Ordered hops from the public __all__ binding to the definition; "
                    "each hop has 'from' and 'to' entries formatted module:name."
                ),
            },
            "module_count": len(top_level_modules),
            "top_level_modules": top_level_modules,
            "total_all_symbols": total_all_symbols,
            "total_member_count": total_members,
            "symbol_kind_counts": {
                key: kind_counts.get(key, 0)
                for key in ("class", "function", "factory_function", "constant")
            },
            "content": content,
            "version": version,
            "modules": modules_meta,
            "symbols": symbols,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the public cuRobo Python API surface (AST only; never imports "
            "curobo or torch)."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Path to the curobo package directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write the JSON inventory (default: %(default)s)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_path = args.output.resolve()
    try:
        extractor = ApiSurfaceExtractor(args.source_root)
        payload = extractor.build()
        text = json.dumps(payload, indent=2) + "\n"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        try:
            temporary_path.write_text(text, encoding="utf-8")
            temporary_path.replace(output_path)
        except OSError as exc:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise SurfaceError(f"cannot write {output_path}: {exc}") from exc
    except SurfaceError as exc:
        print(f"api_surface: error: {exc}", file=sys.stderr)
        return 1

    version_descriptor = payload["version"].get("descriptor")
    print(
        "api_surface: modules={modules} symbols={symbols} members={members} "
        "content_helpers={helpers} version={version}".format(
            modules=payload["module_count"],
            symbols=payload["total_all_symbols"],
            members=payload["total_member_count"],
            helpers=payload["content"]["symbol_count"],
            version=version_descriptor,
        )
    )
    print(f"api_surface: wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
