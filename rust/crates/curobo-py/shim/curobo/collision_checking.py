# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.collision_checking`` to ``curobo_py.collision_checking``."""

import sys

from curobo_py import collision_checking as _implementation

sys.modules[__name__] = _implementation
