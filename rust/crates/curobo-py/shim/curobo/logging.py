# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.logging`` to ``curobo_py.logging``."""

import sys

from curobo_py import logging as _implementation

sys.modules[__name__] = _implementation
