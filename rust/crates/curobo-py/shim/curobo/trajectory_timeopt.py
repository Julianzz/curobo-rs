# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.trajectory_timeopt`` to ``curobo_py.trajectory_timeopt``."""

import sys

from curobo_py import trajectory_timeopt as _implementation

sys.modules[__name__] = _implementation
