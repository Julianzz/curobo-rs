# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python package for the cuRobo Rust port's PyO3 bindings."""

from importlib import metadata as _metadata

from ._native import IkSolution, Mapper, Planner, PlannerSolution, Robot, Scene, version

try:
    __version__ = _metadata.version("curobo-py")
except _metadata.PackageNotFoundError:
    __version__ = version()

__all__ = [
    "__version__",
    "IkSolution",
    "Mapper",
    "Planner",
    "PlannerSolution",
    "Robot",
    "Scene",
    "version",
]
