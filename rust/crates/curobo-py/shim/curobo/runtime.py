# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.runtime`` to ``curobo_py.runtime``."""

import sys

from curobo_py import runtime as _implementation

sys.modules[__name__] = _implementation
