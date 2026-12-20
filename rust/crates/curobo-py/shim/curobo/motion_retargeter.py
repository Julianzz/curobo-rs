# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.motion_retargeter`` to ``curobo_py.motion_retargeter``."""

import sys

from curobo_py import motion_retargeter as _implementation

sys.modules[__name__] = _implementation
