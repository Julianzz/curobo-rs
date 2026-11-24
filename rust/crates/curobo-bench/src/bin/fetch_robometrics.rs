// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fetches the robometrics corpus and writes the deterministic 20-problem subset.

use curobo_bench::corpus_fetch;

fn main() {
    if let Err(error) = corpus_fetch::fetch() {
        eprintln!("robometrics fetch failed: {error}");
        std::process::exit(2);
    }
}
