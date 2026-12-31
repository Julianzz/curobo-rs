# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward ``curobo.model_predictive_control`` to ``curobo_py.model_predictive_control``."""

import sys

from curobo_py import model_predictive_control as _implementation

sys.modules[__name__] = _implementation
