# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.servo`` to ``curobo_py.servo``."""

import sys

from curobo_py import servo as _implementation

sys.modules[__name__] = _implementation
