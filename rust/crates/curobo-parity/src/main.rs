// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() {
    std::process::exit(curobo_parity::cli::run(std::env::args_os().skip(1)));
}
