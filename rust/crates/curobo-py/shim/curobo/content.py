# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.content`` to ``curobo_py.content``."""

import sys

from curobo_py import content as _implementation

sys.modules[__name__] = _implementation
