# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.rollout`` to ``curobo_py.rollout``."""

import sys

from curobo_py import rollout as _implementation

sys.modules[__name__] = _implementation
