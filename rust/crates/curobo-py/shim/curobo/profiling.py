# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.profiling`` to ``curobo_py.profiling``."""

import sys

from curobo_py import profiling as _implementation

sys.modules[__name__] = _implementation
