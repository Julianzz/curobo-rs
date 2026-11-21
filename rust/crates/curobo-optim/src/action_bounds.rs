// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Horizon-expanded action bounds and per-step limits.
//!
//! [`ActionBounds`] mirrors `curobo/_src/optim/components/action_bounds.py`:
//! the per-joint `lows`/`highs` are tiled across the action horizon, the maximum
//! step of one joint is `step_scale * |high - low|`, and both are flattened in
//! `(horizon, dim)` order.
//!
//! [`ActionBounds::refresh`] replicates the Python cache rule: bounds are
//! recomputed only when the action horizon changed. A caller that keeps the same
//! horizon but supplies new limits keeps the cached tensors, so the update must
//! change the horizon or build a new `ActionBounds`.
//!
//! [`ActionBounds::scale_step_direction`] applies the Python
//! `_scale_step_direction` normalizer: one batch row is divided by the largest
//! `|direction| / step_max` ratio, clamped to at least one, so every variable
//! respects its step limit and the direction keeps its sign pattern. Scaling is
//! skipped when `step_scale` is exactly 0 or 1, matching
//! `GradientOptCore.step_scaling_enabled`.

use crate::error::OptimError;

/// Per-joint limits tiled across the action horizon.
#[derive(Debug, Clone)]
pub struct ActionBounds {
    action_horizon: usize,
    step_scale: f32,
    lows: Vec<f32>,
    highs: Vec<f32>,
    horizon_lows: Vec<f32>,
    horizon_highs: Vec<f32>,
    step_max: Vec<f32>,
    horizon_step_max: Vec<f32>,
}

impl ActionBounds {
    /// Builds the tiled bounds for `action_horizon` steps.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when the two limit vectors differ or are
    /// empty, [`OptimError::Budget`] for a zero horizon, and
    /// [`OptimError::Config`] when `step_scale` is not a positive finite value.
    pub fn new(
        action_bound_lows: Vec<f32>,
        action_bound_highs: Vec<f32>,
        action_horizon: usize,
        step_scale: f32,
    ) -> Result<Self, OptimError> {
        if action_bound_lows.len() != action_bound_highs.len() {
            return Err(OptimError::Shape {
                what: "action_bound_highs",
                expected: action_bound_lows.len(),
                found: action_bound_highs.len(),
            });
        }
        if action_bound_lows.is_empty() {
            return Err(OptimError::Shape {
                what: "action bounds",
                expected: 1,
                found: 0,
            });
        }
        if action_horizon == 0 {
            return Err(OptimError::Budget {
                field: "action_horizon",
                requirement: "positive",
                value: action_horizon,
            });
        }
        if !step_scale.is_finite() || step_scale <= 0.0 {
            return Err(OptimError::Config {
                field: "step_scale",
                requirement: "positive and finite",
                value: step_scale,
            });
        }
        let mut bounds = Self {
            action_horizon: 0,
            step_scale,
            lows: Vec::new(),
            highs: Vec::new(),
            horizon_lows: Vec::new(),
            horizon_highs: Vec::new(),
            step_max: Vec::new(),
            horizon_step_max: Vec::new(),
        };
        bounds.recompute(action_bound_lows, action_bound_highs, action_horizon);
        Ok(bounds)
    }

    fn recompute(&mut self, lows: Vec<f32>, highs: Vec<f32>, action_horizon: usize) {
        self.action_horizon = action_horizon;
        let dim = lows.len();
        self.horizon_lows = Vec::with_capacity(action_horizon * dim);
        self.horizon_highs = Vec::with_capacity(action_horizon * dim);
        for _ in 0..action_horizon {
            self.horizon_lows.extend_from_slice(&lows);
            self.horizon_highs.extend_from_slice(&highs);
        }
        self.step_max = lows
            .iter()
            .zip(highs.iter())
            .map(|(low, high)| self.step_scale * (high - low).abs())
            .collect();
        self.horizon_step_max = Vec::with_capacity(action_horizon * dim);
        for _ in 0..action_horizon {
            self.horizon_step_max.extend_from_slice(&self.step_max);
        }
        self.lows = lows;
        self.highs = highs;
    }

    /// Recomputes only when `action_horizon` differs from the cached horizon.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`ActionBounds::new`] for an invalid horizon
    /// or mismatched limits.
    pub fn refresh(
        &mut self,
        action_bound_lows: Vec<f32>,
        action_bound_highs: Vec<f32>,
        action_horizon: usize,
    ) -> Result<(), OptimError> {
        if action_horizon != self.action_horizon {
            if action_horizon == 0 {
                return Err(OptimError::Budget {
                    field: "action_horizon",
                    requirement: "positive",
                    value: action_horizon,
                });
            }
            if action_bound_lows.is_empty() {
                return Err(OptimError::Shape {
                    what: "action bounds",
                    expected: 1,
                    found: 0,
                });
            }
            if action_bound_lows.len() != action_bound_highs.len() {
                return Err(OptimError::Shape {
                    what: "action_bound_highs",
                    expected: action_bound_lows.len(),
                    found: action_bound_highs.len(),
                });
            }
            self.recompute(action_bound_lows, action_bound_highs, action_horizon);
        }
        Ok(())
    }

    /// Action horizon the cached tensors cover.
    pub fn action_horizon(&self) -> usize {
        self.action_horizon
    }

    /// Joint dimension of one step.
    pub fn action_dim(&self) -> usize {
        self.lows.len()
    }

    /// Step scale the limits were built with.
    pub fn step_scale(&self) -> f32 {
        self.step_scale
    }

    /// Per-joint lower limits.
    pub fn lows(&self) -> &[f32] {
        &self.lows
    }

    /// Per-joint upper limits.
    pub fn highs(&self) -> &[f32] {
        &self.highs
    }

    /// Lower limits tiled across the horizon.
    pub fn horizon_lows(&self) -> &[f32] {
        &self.horizon_lows
    }

    /// Upper limits tiled across the horizon.
    pub fn horizon_highs(&self) -> &[f32] {
        &self.horizon_highs
    }

    /// Maximum step of one joint.
    pub fn step_max(&self) -> &[f32] {
        &self.step_max
    }

    /// Maximum step of every flat optimization variable.
    pub fn horizon_step_max(&self) -> &[f32] {
        &self.horizon_step_max
    }

    /// Whether the Python step-scaling condition holds: `step_scale` is neither
    /// 0 nor 1.
    pub fn step_scaling_enabled(&self) -> bool {
        self.step_scale != 0.0 && self.step_scale != 1.0
    }

    /// Scales one flat action row in place so no variable exceeds its step limit.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `direction` is not one flat action of
    /// this horizon, and [`OptimError::Numerical`] when a limit is zero while the
    /// corresponding direction is non-zero.
    pub fn scale_step_direction(&self, direction: &mut [f32]) -> Result<(), OptimError> {
        if direction.len() != self.horizon_step_max.len() {
            return Err(OptimError::Shape {
                what: "step direction",
                expected: self.horizon_step_max.len(),
                found: direction.len(),
            });
        }
        if !self.step_scaling_enabled() {
            return Ok(());
        }
        let mut scale = 1.0f32;
        for (value, limit) in direction.iter().zip(self.horizon_step_max.iter()) {
            if *limit <= 0.0 {
                if *value != 0.0 {
                    return Err(OptimError::Numerical {
                        what: "step limit is zero for a non-zero direction",
                    });
                }
                continue;
            }
            scale = scale.max(value.abs() / limit);
        }
        if scale > 1.0 {
            for value in direction.iter_mut() {
                *value /= scale;
            }
        }
        Ok(())
    }
}
