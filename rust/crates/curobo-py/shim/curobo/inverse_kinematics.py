# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.inverse_kinematics`` to ``curobo_py.inverse_kinematics``."""

import sys

from curobo_py import inverse_kinematics as _implementation

sys.modules[__name__] = _implementation
