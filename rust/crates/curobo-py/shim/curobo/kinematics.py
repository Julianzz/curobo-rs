# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.kinematics`` to ``curobo_py.kinematics``."""

import sys

from curobo_py import kinematics as _implementation

sys.modules[__name__] = _implementation
