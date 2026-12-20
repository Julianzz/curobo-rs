# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.trajectory_optimizer`` to ``curobo_py.trajectory_optimizer``."""

import sys

from curobo_py import trajectory_optimizer as _implementation

sys.modules[__name__] = _implementation
