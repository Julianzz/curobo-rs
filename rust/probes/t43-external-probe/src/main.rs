// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External-consumer probe: run the whole core conformance surface through the
//! public API of `curobo-kernels` without naming a CubeCL type.
//!
//! This crate has no CubeCL dependency. If `curobo-kernels` exposed a CubeCL
//! type in the signature of any function used here, this crate would not
//! compile, which is the compile-time proof that the public API is CubeCL-free.

use curobo_gpu::BackendKind;
use curobo_kernels::{
    CoreKernel, capability_matrix, client_for, fixtures, run_reference, uncovered_kernels,
};

const PORTABLE_ABS: f32 = 2.0e-5;
const PORTABLE_REL: f32 = 2.0e-4;

fn main() {
    let known = fixtures();
    assert_eq!(known.len(), CoreKernel::ALL.len(), "one fixture per kernel");

    let matrix = capability_matrix(&known);
    let supported = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, curobo_kernels::Support::Supported))
        .count();
    let unmeasured = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, curobo_kernels::Support::Unmeasured))
        .count();
    let refused = matrix
        .rows()
        .iter()
        .filter(|row| matches!(row.support, curobo_kernels::Support::Refused(_)))
        .count();
    println!(
        "matrix rows={} supported={supported} unmeasured={unmeasured} refused={refused}",
        matrix.rows().len()
    );
    assert_eq!((supported, unmeasured, refused), (48, 12, 0));

    for kernel in uncovered_kernels() {
        println!("uncovered {} owner={}", kernel.name, kernel.owner);
    }
    assert_eq!(uncovered_kernels().len(), 7);

    let client = client_for(BackendKind::CubeClWgpu).expect("the portable client builds");
    let mut passed = 0usize;
    for fixture in known {
        let expected = run_reference(&fixture).expect("the native reference runs");
        let actual = client.run(&fixture).expect("the portable run succeeds");
        assert_eq!(expected.all().len(), actual.all().len());
        for (expected, actual) in expected.all().iter().zip(actual.all()) {
            assert_eq!(expected.len(), actual.len());
            for (expected, actual) in expected.iter().zip(actual) {
                let allowed = PORTABLE_ABS + PORTABLE_REL * expected.abs();
                assert!(
                    (expected - actual).abs() <= allowed,
                    "{}: expected {expected}, got {actual}",
                    fixture.kernel().key()
                );
            }
        }
        println!("PASS {}", fixture.kernel().key());
        passed += 1;
    }
    assert_eq!(passed, CoreKernel::ALL.len());
    println!("external probe complete: {passed} kernels via the public API, no CubeCL dependency");
}
