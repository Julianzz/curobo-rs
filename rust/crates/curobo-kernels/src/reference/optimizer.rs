// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optimizer references, mirroring `curobo-optim/src/lbfgs.rs` and the
//! reductions in `curobolib/kernels/optimization/lbfgs`.

use curobo_gpu::{GpuError, KernelContext};

use crate::catalog::LBFGS_ALPHA_CAPACITY;

use super::{extents, read_vec, scalars, write_vec};

/// Dot product of each batch row, the L-BFGS inner reduction.
pub fn dot_reduce(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (batch, dof) = (params.batch, params.dof);
    let left = read_vec(context, 1, batch * dof)?;
    let right = read_vec(context, 2, batch * dof)?;
    let mut out = vec![0.0f32; batch];
    for row in 0..batch {
        let mut total = 0.0f32;
        for column in 0..dof {
            total += left[row * dof + column] * right[row * dof + column];
        }
        out[row] = total;
    }
    write_vec(context, 3, &out)
}

/// L-BFGS two-loop inverse-Hessian direction `-H g`.
///
/// The history pairs are ordered oldest first; the first loop walks them newest
/// to oldest, the initial scale is the newest pair's `s.y / y.y` (the
/// non-geometric form), and the second loop re-applies the pairs oldest to
/// newest. An empty or non-positive history falls back to `epsilon`, exactly
/// `LbfgsHistory::gamma`.
pub fn lbfgs_two_loop(context: &mut KernelContext<'_>) -> Result<(), GpuError> {
    let params = extents(context)?;
    let (dof, history) = (params.dof, params.history);
    if history > LBFGS_ALPHA_CAPACITY {
        return Err(GpuError::InvalidKernel {
            key: context.key(),
            reason: "the L-BFGS history exceeds the shared scratch capacity",
        });
    }
    let gradient = read_vec(context, 1, dof)?;
    let s = read_vec(context, 2, history * dof)?;
    let y = read_vec(context, 3, history * dof)?;
    let rho = read_vec(context, 4, history)?;
    let epsilon = scalars(context, 5)?[0];

    let mut q = gradient[..dof].to_vec();
    let mut alpha = vec![0.0f32; history];
    for step in 0..history {
        let logical = history - 1 - step;
        let mut inner = 0.0f32;
        for column in 0..dof {
            inner += q[column] * s[logical * dof + column];
        }
        let value = rho[logical] * inner;
        alpha[logical] = value;
        for column in 0..dof {
            q[column] -= value * y[logical * dof + column];
        }
    }
    let gamma = if history == 0 {
        epsilon
    } else {
        let last = history - 1;
        let mut step_dot = 0.0f32;
        let mut curvature = 0.0f32;
        for column in 0..dof {
            let step = s[last * dof + column];
            let change = y[last * dof + column];
            step_dot += step * change;
            curvature += change * change;
        }
        let scale = step_dot / curvature;
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            epsilon
        }
    };
    let mut direction = vec![0.0f32; dof];
    for column in 0..dof {
        direction[column] = gamma * q[column];
    }
    for index in 0..history {
        let mut inner = 0.0f32;
        for column in 0..dof {
            inner += direction[column] * y[index * dof + column];
        }
        let beta = rho[index] * inner;
        let coefficient = alpha[index] - beta;
        for column in 0..dof {
            direction[column] += coefficient * s[index * dof + column];
        }
    }
    for slot in direction.iter_mut() {
        *slot = -*slot;
    }
    write_vec(context, 6, &direction)
}
