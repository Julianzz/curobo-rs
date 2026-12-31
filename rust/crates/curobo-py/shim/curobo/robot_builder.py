# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.robot_builder`` to ``curobo_py.robot_builder``."""

import sys

from curobo_py import robot_builder as _implementation

sys.modules[__name__] = _implementation
