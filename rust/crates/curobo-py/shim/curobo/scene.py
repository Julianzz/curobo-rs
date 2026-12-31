# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.scene`` to ``curobo_py.scene``."""

import sys

from curobo_py import scene as _implementation

sys.modules[__name__] = _implementation
