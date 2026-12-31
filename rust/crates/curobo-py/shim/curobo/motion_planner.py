# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.motion_planner`` to ``curobo_py.motion_planner``."""

import sys

from curobo_py import motion_planner as _implementation

sys.modules[__name__] = _implementation
