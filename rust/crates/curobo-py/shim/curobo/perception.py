# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.perception`` to ``curobo_py.perception``."""

import sys

from curobo_py import perception as _implementation

sys.modules[__name__] = _implementation
