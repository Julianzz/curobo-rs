# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sync curobo/content/configs into the curobo_py package and verify drift.

The bundled configuration tree and checksum manifest are:

- ``rust/crates/curobo-py/python/curobo_py/content/configs``
- ``rust/crates/curobo-py/python/curobo_py/content/configs_manifest.sha256``

Manifest lines are ``<sha256>  <relative-path>`` with POSIX paths relative to
the configs directory, sorted by path, plus comment lines starting with ``#``.

Usage::

    python rust/crates/curobo-py/scripts/sync_content_configs.py
    python rust/crates/curobo-py/scripts/sync_content_configs.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

_MANIFEST_HEADER = (
    "# curobo_py bundled configs manifest\n"
    "# format: sha256, two spaces, path relative to content/configs\n"
)
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def repo_root() -> Path:
    """Return the repository root for a checkout containing this script."""
    return Path(__file__).resolve().parents[4]


def default_source() -> Path:
    """Return the source config directory in the repository checkout."""
    return repo_root() / "curobo" / "content" / "configs"


def default_dest() -> Path:
    """Return the bundled config directory inside the curobo_py package."""
    return (
        repo_root()
        / "rust"
        / "crates"
        / "curobo-py"
        / "python"
        / "curobo_py"
        / "content"
        / "configs"
    )


def default_manifest() -> Path:
    """Return the bundled config checksum manifest path."""
    return (
        repo_root()
        / "rust"
        / "crates"
        / "curobo-py"
        / "python"
        / "curobo_py"
        / "content"
        / "configs_manifest.sha256"
    )


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_configs(root: Path) -> dict[str, str]:
    """Return a sorted mapping of POSIX relative path to SHA-256 for a directory."""
    if not root.is_dir():
        raise FileNotFoundError(f"Config directory not found: {root}")
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return dict(sorted(hashes.items()))


def format_manifest(hashes: dict[str, str]) -> str:
    """Serialize a checksum mapping deterministically (header + sorted lines)."""
    lines = [_MANIFEST_HEADER]
    for relative, digest in sorted(hashes.items()):
        lines.append(f"{digest}  {relative}\n")
    return "".join(lines)


def parse_manifest(text: str) -> dict[str, str]:
    """Parse a checksum manifest, rejecting malformed or unsafe entries."""
    hashes: dict[str, str] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"invalid manifest line {line_number}: {raw_line!r}")
        digest, relative = parts
        relative = relative.strip()
        if not _DIGEST.match(digest):
            raise ValueError(f"invalid sha256 digest at line {line_number}: {digest!r}")
        if (
            not relative
            or relative.startswith("/")
            or "\\" in relative
            or ".." in Path(relative).parts
            or Path(relative).as_posix() != relative
        ):
            raise ValueError(f"invalid manifest path at line {line_number}: {relative!r}")
        if relative in hashes:
            raise ValueError(f"duplicate manifest entry at line {line_number}: {relative!r}")
        hashes[relative] = digest
    return dict(sorted(hashes.items()))


def check_configs(source: Path, dest: Path, manifest_path: Path) -> list[str]:
    """Return drift descriptions comparing source, bundled configs, and manifest."""
    if not source.is_dir():
        return [f"source config directory not found: {source}"]
    source_hashes = hash_configs(source)
    if not manifest_path.is_file():
        return [f"manifest file not found: {manifest_path}"]
    try:
        manifest_hashes = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        return [f"invalid manifest {manifest_path}: {error}"]

    issues: list[str] = []
    for relative in sorted(set(source_hashes) | set(manifest_hashes)):
        source_hash = source_hashes.get(relative)
        manifest_hash = manifest_hashes.get(relative)
        if source_hash is None:
            issues.append(f"manifest {manifest_path} lists missing source file {relative}")
        elif manifest_hash is None:
            issues.append(f"manifest {manifest_path} is missing entry for {relative}")
        elif source_hash != manifest_hash:
            issues.append(
                f"manifest {manifest_path} hash mismatch for {relative}: "
                f"manifest={manifest_hash} source={source_hash}"
            )

    if not dest.is_dir():
        issues.append(f"bundled config directory not found: {dest}")
        return issues
    dest_hashes = hash_configs(dest)
    for relative in sorted(set(dest_hashes) | set(source_hashes)):
        dest_hash = dest_hashes.get(relative)
        expected = source_hashes.get(relative)
        if expected is None:
            issues.append(f"unexpected bundled file {relative} in {dest}")
        elif dest_hash is None:
            issues.append(f"bundled config missing from {dest}: {relative}")
        elif dest_hash != expected:
            issues.append(
                f"bundled config drift for {relative}: bundled={dest_hash} source={expected}"
            )
    return issues


def sync_configs(source: Path, dest: Path, manifest_path: Path) -> None:
    """Copy source configs into dest and rewrite the manifest deterministically."""
    source_hashes = hash_configs(source)
    dest.mkdir(parents=True, exist_ok=True)
    for relative, digest in source_hashes.items():
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / relative).read_bytes())
        copied_hash = sha256_file(target)
        if copied_hash != digest:
            raise OSError(
                f"copied file {target} hash {copied_hash} does not match source {digest}"
            )
    for existing in sorted(
        dest.rglob("*"), key=lambda path: len(path.parts), reverse=True
    ):
        if existing.is_file() and existing.relative_to(dest).as_posix() not in source_hashes:
            existing.unlink()
        elif existing.is_dir() and not any(existing.iterdir()):
            existing.rmdir()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(format_manifest(source_hashes).encode("utf-8"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=default_source())
    parser.add_argument("--dest", type=Path, default=default_dest())
    parser.add_argument("--manifest", type=Path, default=default_manifest())
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify source, bundled configs, and manifest agree without writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run sync mode (default) or drift-check mode."""
    args = _build_parser().parse_args(argv)
    if args.check:
        try:
            issues = check_configs(args.source, args.dest, args.manifest)
        except FileNotFoundError as error:
            print(f"configs drift check FAILED: {error}", file=sys.stderr)
            return 1
        if issues:
            print(f"configs drift check FAILED ({len(issues)} issue(s)):", file=sys.stderr)
            for issue in issues:
                print(f"  - {issue}", file=sys.stderr)
            return 1
        file_count = len(hash_configs(args.source))
        print(f"configs drift check PASSED: {file_count} files match {args.manifest}")
        return 0
    try:
        sync_configs(args.source, args.dest, args.manifest)
    except OSError as error:
        print(f"configs sync FAILED: {error}", file=sys.stderr)
        return 1
    print(f"synced {len(hash_configs(args.dest))} config files from {args.source} to {args.dest}")
    print(f"wrote manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
