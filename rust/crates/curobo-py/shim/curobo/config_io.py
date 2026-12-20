# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.config_io`` to ``curobo_py.config_io``."""

import sys

from curobo_py import config_io as _implementation

sys.modules[__name__] = _implementation
