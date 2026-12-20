# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File and YAML configuration helpers for curobo_py.

YAML loading and writing use the Rust ``curobo_core::config_io`` implementation
and never import PyYAML.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, TypeVar, Union

from . import _native

__all__ = [
    "copy_file_to_path",
    "file_exists",
    "get_filename",
    "get_files_from_dir",
    "get_path_of_dir",
    "is_file_xrdf",
    "join_path",
    "load_yaml",
    "merge_dict_a_into_b",
    "resolve_config",
    "write_yaml",
]

ConfigT = TypeVar("ConfigT")


def join_path(path1: Union[str, Path], path2: Union[str, Path]) -> str:
    """Join two paths, ignoring ``path1`` when ``path2`` is absolute."""
    if isinstance(path1, Path):
        path1 = str(path1)
    if isinstance(path2, Path):
        path2 = str(path2)
    if not isinstance(path2, str):
        return path2
    return os.path.join(path1, path2)


def resolve_config(config: Union[str, ConfigT]) -> Union[Dict, ConfigT]:
    """Load a YAML file path into a dict, or return other config values unchanged."""
    if isinstance(config, str):
        return _native.config_load_file(config)
    return config


def load_yaml(file_path: Union[str, Dict]) -> Dict:
    """Load a YAML file path into a dict; return a dict unchanged."""
    return resolve_config(file_path)


def write_yaml(data: Dict, file_path: str) -> None:
    """Write a Python dict to a YAML file."""
    _native.config_write_file(data, file_path)


def copy_file_to_path(source_file: str, destination_path: str) -> str:
    """Copy ``source_file`` into ``destination_path`` and return the new path."""
    if not os.path.exists(destination_path):
        os.makedirs(destination_path)
    _, file_name = os.path.split(source_file)
    new_path = join_path(destination_path, file_name)
    if not os.path.exists(new_path):
        shutil.copyfile(source_file, new_path)
    return new_path


def get_filename(file_path: str, remove_extension: bool = False) -> str:
    """Return the file name from ``file_path``, optionally without extension."""
    _, file_name = os.path.split(file_path)
    if remove_extension:
        file_name = os.path.splitext(file_name)[0]
    return file_name


def get_path_of_dir(file_path: str) -> str:
    """Return the directory portion of ``file_path``."""
    dir_path, _ = os.path.split(file_path)
    return dir_path


def get_files_from_dir(dir_path, extension: List[str], contains: str) -> List[str]:
    """Return sorted file names in ``dir_path`` matching an extension and substring."""
    file_names = [
        fn
        for fn in os.listdir(dir_path)
        if any(fn.endswith(ext) for ext in extension) and contains in fn
    ]
    file_names.sort()
    return file_names


def file_exists(path: str) -> bool:
    """Return whether ``path`` exists."""
    if path is None:
        return False
    return os.path.exists(path)


def merge_dict_a_into_b(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge dict ``a`` into dict ``b`` in place and return ``b``."""
    for k, v in a.items():
        if isinstance(v, dict):
            merge_dict_a_into_b(v, b[k])
        else:
            b[k] = v
    return b


def is_file_xrdf(file_path: str) -> bool:
    """Return whether ``file_path`` has an ``.xrdf`` extension."""
    return file_path.endswith(".xrdf") or file_path.endswith(".XRDF")
