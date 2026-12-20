# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.robot_parser`` to ``curobo_py.robot_parser``."""

import sys

from curobo_py import robot_parser as _implementation

sys.modules[__name__] = _implementation
