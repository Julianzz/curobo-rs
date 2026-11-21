// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evolution Strategies (ES) optimizer.
//!
//! [`EvolutionStrategies`] mirrors
//! `curobo/_src/optim/particle/evolution_strategies.py`: it drives the shared
//! [`ParticleOptCore`] loop and weights particles by the z-score of their
//! negative discounted cost, `w = (-cost - mean) / std`, instead of the MPPI
//! softmax. The mean moves along the natural-gradient direction
//! `mean + learning_rate * sum(w * (action - mean)) / std(w) * inv_cov / particles`,
//! blended by `step_size_mean`, and the covariance uses the same weighted
//! `step_size_cov` blend with the `kappa` regularizer as MPPI.
//!
//! A population whose costs are all equal has no z-score direction (the Python
//! `torch.std` is zero and the divide yields NaN); the port leaves the weights at
//! zero so the mean and covariance stop moving instead of producing NaN.

use crate::error::OptimError;
use crate::particle::{
    EvolutionStrategiesConfig, MppiConfig, ParticleOptCore, ParticleOptResult, UpdateRule,
};
use crate::rollout::Rollout;

/// Evolution Strategies optimizer over one rollout.
pub struct EvolutionStrategies {
    core: ParticleOptCore,
    learning_rate: f32,
}

impl EvolutionStrategies {
    /// Builds the distribution and sample buffer from `config` and `rollout`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::InvalidPopulation`] for a zero particle count or a
    /// `null_act_frac` that leaves no sampled particle, [`OptimError::Budget`]
    /// for a zero iteration count, [`OptimError::Shape`] for a layout mismatch
    /// in the rollout or the initial mean, and [`OptimError::Config`] for a
    /// value outside its documented range, including a negative or non-finite
    /// `learning_rate`.
    pub fn new(
        config: EvolutionStrategiesConfig,
        rollout: Box<dyn Rollout>,
    ) -> Result<Self, OptimError> {
        let learning_rate = config.learning_rate;
        Ok(Self {
            core: ParticleOptCore::new(
                config.particle,
                UpdateRule::EvolutionStrategies { learning_rate },
                rollout,
            )?,
            learning_rate,
        })
    }

    /// The particle configuration ES shares with MPPI.
    pub fn config(&self) -> &MppiConfig {
        self.core.config()
    }

    /// Step size of the natural-gradient mean update.
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    /// The rollout the optimizer evaluates.
    pub fn rollout(&self) -> &dyn Rollout {
        self.core.rollout()
    }

    /// Runs the iteration loop from `seed_action` and returns the selected action.
    ///
    /// `seed_action` is the initial mean, flat in
    /// `(num_problems, action_horizon, action_dim)` order or one shared action.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when the seed or a rollout cost batch has the
    /// wrong length, and [`OptimError::NonFinite`] for a NaN or infinite seed or
    /// cost.
    pub fn optimize(&mut self, seed_action: &[f32]) -> Result<ParticleOptResult, OptimError> {
        self.core.optimize(seed_action)
    }

    /// Seeds the distribution before a solve.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a seed of the wrong length and
    /// [`OptimError::NonFinite`] for a NaN or infinite value.
    pub fn update_seed(&mut self, init_act: &[f32]) -> Result<(), OptimError> {
        self.core.update_seed(init_act)
    }

    /// Draws one population, flat `(num_problems * particles, horizon, dim)`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when the rollout advertises bounds that do
    /// not cover the action dimension.
    pub fn sample_actions(&mut self) -> Result<Vec<f32>, OptimError> {
        self.core.sample_actions()
    }

    /// Current distribution mean, flat `(num_problems, horizon, dim)`.
    pub fn mean_action(&self) -> &[f32] {
        self.core.mean_action()
    }

    /// Best-cost action of the last population.
    pub fn best_traj(&self) -> &[f32] {
        self.core.best_traj()
    }

    /// Current variance, flat `(num_problems, dim)`.
    pub fn cov_action(&self) -> &[f32] {
        self.core.cov_action()
    }

    /// Current standard deviation, flat `(num_problems, dim)`.
    pub fn scale_tril(&self) -> &[f32] {
        self.core.scale_tril()
    }

    /// Inverse variance held for the natural-gradient step.
    pub fn inv_cov_action(&self) -> &[f32] {
        self.core.inv_cov_action()
    }

    /// Particles per problem, sampled plus negated plus null.
    pub fn particles_per_problem(&self) -> usize {
        self.core.particles_per_problem()
    }

    /// Particles per problem drawn from the Gaussian.
    pub fn sampled_particles_per_problem(&self) -> usize {
        self.core.sampled_particles_per_problem()
    }

    /// Zero-action particles per problem.
    pub fn null_particles_per_problem(&self) -> usize {
        self.core.null_particles_per_problem()
    }

    /// Negated-mean particles per problem.
    pub fn negative_particles_per_problem(&self) -> usize {
        self.core.negative_particles_per_problem()
    }

    /// Total number of evaluated action sequences.
    pub fn total_num_particles(&self) -> usize {
        self.core.total_num_particles()
    }

    /// Number of independent problems.
    pub fn num_problems(&self) -> usize {
        self.core.num_problems()
    }

    /// Action dimension of one step.
    pub fn action_dim(&self) -> usize {
        self.core.action_dim()
    }

    /// Number of action steps in one action sequence.
    pub fn action_horizon(&self) -> usize {
        self.core.action_horizon()
    }

    /// Number of cost steps per action sequence.
    pub fn horizon(&self) -> usize {
        self.core.horizon()
    }

    /// Resets the distribution to its initial mean and variance.
    ///
    /// # Errors
    ///
    /// Propagates the layout errors of the initial mean or rollout action.
    pub fn reset_distribution(&mut self) -> Result<(), OptimError> {
        self.core.reset_distribution()
    }

    /// Rewinds the sample buffer to its first element.
    pub fn reset_seed(&mut self) {
        self.core.reset_seed();
    }

    /// Resizes the batch and resets the distribution.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a zero batch, and the reset errors of
    /// [`EvolutionStrategies::reset_distribution`].
    pub fn update_num_problems(&mut self, num_problems: usize) -> Result<(), OptimError> {
        self.core.update_num_problems(num_problems)
    }
}
