// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared particle-optimizer state, deterministic sampling, and the shared loop.
//!
//! [`ParticleOptCore`] is the pure-Rust counterpart of
//! `curobo/_src/optim/components/particle_opt_core.py`: it owns the Gaussian
//! distribution (mean, diagonal covariance, scale, inverse covariance, best
//! trajectory), the particle partition, the action bounds, the discounted
//! cost-to-go sequence, and the sample-evaluate-update loop. [`Mppi`] and
//! [`EvolutionStrategies`] differ only in the distribution update, which is
//! selected through an internal [`UpdateRule`] instead of the Python
//! `update_distribution_fn` callback.
//!
//! [`Mppi`]: crate::Mppi
//! [`EvolutionStrategies`]: crate::EvolutionStrategies
//!
//! # Sampling
//!
//! Python draws the particle noise from a Halton sequencer pushed through a
//! Gaussian transform (`GaussianDistribution.initialize_samples`) and zeroes the
//! last sampled particle of every problem, so that particle always starts at the
//! mean. This port replaces the sequencer with [`GaussianSampler`], a documented
//! hash-based standard-normal draw: element `i` of a stream is
//! `sqrt(-2 ln u1) cos(2 pi u2)` where `u1` and `u2` are two SplitMix64-derived
//! uniforms in `[0, 1)`. The seed *values* therefore differ from the Python
//! buffer (G3 keeps Python-oracle parity `blocked`), while the buffer layout,
//! the zeroed last particle, the fixed-sample reuse, and the reset behavior are
//! deterministic and are what the goldens verify.
//!
//! # Python cache rules kept
//!
//! `GaussianDistribution.reset_covariance` sets `inv_cov = 1 / cov`, and the
//! covariance update afterwards refreshes only `cov` and `scale_tril`. The
//! inverse covariance is therefore the *initial* inverse covariance for the
//! whole solve, which is what the Evolution Strategies natural-gradient step
//! multiplies by; this port keeps that rule instead of silently improving on the
//! oracle. `reset_distribution` refreshes it, exactly like the Python reset.
//!
//! A rollout must return one cost step per action step
//! ([`Rollout::horizon`] equal to [`Rollout::action_horizon`]), which is the
//! shape the Python discounted cost-to-go path supports; anything else is a
//! [`OptimError::Shape`].
//!
//! # Update order
//!
//! The mean is replaced first and the covariance second, but the covariance
//! step differences the sampled actions against the mean held *before* the
//! update: Python calls `jit_diag_a_cov_update(w, actions, mean_action)` and its
//! `SIGMA_I` branch subtracts `c._dist.mean`, and neither runs before the
//! distribution mean is replaced. The covariance therefore measures the spread
//! around the pre-update center, while the natural-gradient mean step in
//! [`EvolutionStrategies`](crate::EvolutionStrategies) also uses that same
//! pre-update mean.

use crate::action_bounds::ActionBounds;
use crate::error::OptimError;
use crate::rollout::Rollout;
use crate::seed::splitmix64;

/// Inverse scale of one SplitMix64 output to a uniform in `[0, 1)`.
const UNIT_SCALE: f32 = 1.0 / 16_777_216.0;

/// Smallest uniform the normal draw uses, so `ln` stays finite.
const MIN_UNIFORM: f32 = UNIT_SCALE;

/// Index gain mixed into the SplitMix64 state.
const INDEX_GAIN: u64 = 0xD6E8_FEB8_6659_FD93;

/// Stream gain mixed into the SplitMix64 state.
const STREAM_GAIN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Stream the particle sample buffer draws from.
const SAMPLE_STREAM: u64 = 0;

/// Stream the `Sample` action mode draws from.
const SELECT_STREAM: u64 = 1;

/// Covariance parameterization of the sampling distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CovType {
    /// One variance per action dimension (`DIAG_A` in Python).
    #[default]
    DiagA,
    /// One variance shared by every action dimension (`SIGMA_I` in Python).
    SigmaI,
}

/// Transform applied to sampled actions before the rollout sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SquashType {
    /// Clamp every action to its bounds.
    #[default]
    Clamp,
    /// Clamp to `[-1, 1]` and map onto the bounds.
    ClampRescale,
    /// Apply `tanh` and map the result onto the bounds.
    Tanh,
    /// Leave the action unchanged.
    Identity,
}

/// Which action the optimizer returns after its iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SampleMode {
    /// Return the distribution mean (`MEAN` in Python).
    #[default]
    Mean,
    /// Return the best-cost action seen in the last population (`BEST`).
    Best,
    /// Draw one sample from the fitted distribution (`SAMPLE`).
    Sample,
}

/// Configuration of a particle optimizer, mirroring `MPPICfg`.
///
/// The fields follow the Python defaults. GPU, debug-trace, MPC shift, and
/// staged-solver fields are not part of this port: `store_debug`,
/// `store_rollouts`, `sync_cuda_time`, `use_coo_sparse`, `base_action`,
/// `step_scale`, and `random_mean` have no consumer here, and `alpha` is
/// unused by the Python MPPI update as well.
#[derive(Debug, Clone, PartialEq)]
pub struct MppiConfig {
    /// Number of independent problems solved in one population.
    pub num_problems: usize,
    /// Particles evaluated per problem, including the negated and null ones.
    pub num_particles: usize,
    /// Sample-evaluate-update cycles; the Python `num_iters`.
    pub num_iters: usize,
    /// Cycles per outer round; `outer_iters` is `num_iters / inner_iters` rounded up.
    pub inner_iters: usize,
    /// Seed of the deterministic sample buffer.
    pub seed: u64,
    /// Fraction of particles spent on zero and negated-mean actions, in `[0, 1)`.
    pub null_act_frac: f32,
    /// Initial mean, flat `(num_problems, horizon, dim)` or one shared action.
    pub init_mean: Option<Vec<f32>>,
    /// Initial variance, shared by every action dimension.
    pub init_cov: f32,
    /// Per-step discount applied through `gamma_seq`.
    pub gamma: f32,
    /// Softmax temperature of the MPPI weighting; unused by Evolution Strategies.
    pub beta: f32,
    /// Regularizer added to the covariance after every update.
    pub kappa: f32,
    /// Blend factor of the mean update, in `[0, 1]`.
    pub step_size_mean: f32,
    /// Blend factor of the covariance update, in `[0, 1]`.
    pub step_size_cov: f32,
    /// Whether the covariance is updated with the mean.
    pub update_cov: bool,
    /// Transform applied to sampled actions.
    pub squash_fn: SquashType,
    /// Variance parameterization.
    pub cov_type: CovType,
    /// Action returned by [`crate::Mppi::optimize`].
    pub sample_mode: SampleMode,
    /// Reuse one noise buffer for every iteration instead of one per iteration.
    pub fixed_samples: bool,
}

impl Default for MppiConfig {
    fn default() -> Self {
        Self {
            num_problems: 1,
            num_particles: 1,
            num_iters: 100,
            inner_iters: 1,
            seed: 0,
            null_act_frac: 0.0,
            init_mean: None,
            init_cov: 0.5,
            gamma: 1.0,
            beta: 0.1,
            kappa: 0.01,
            step_size_mean: 0.9,
            step_size_cov: 0.1,
            update_cov: true,
            squash_fn: SquashType::Clamp,
            cov_type: CovType::DiagA,
            sample_mode: SampleMode::Mean,
            fixed_samples: true,
        }
    }
}

/// Configuration of [`crate::EvolutionStrategies`], mirroring
/// `EvolutionStrategiesCfg`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionStrategiesConfig {
    /// The particle-optimizer configuration ES shares with MPPI.
    pub particle: MppiConfig,
    /// Step size of the natural-gradient mean update.
    pub learning_rate: f32,
}

impl EvolutionStrategiesConfig {
    /// Builds an ES configuration that shares `particle` with MPPI.
    pub fn new(particle: MppiConfig, learning_rate: f32) -> Self {
        Self {
            particle,
            learning_rate,
        }
    }
}

impl Default for EvolutionStrategiesConfig {
    fn default() -> Self {
        Self {
            particle: MppiConfig::default(),
            learning_rate: 0.1,
        }
    }
}

/// Outcome of one [`crate::Mppi::optimize`] or
/// [`crate::EvolutionStrategies::optimize`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleOptResult {
    action: Vec<f32>,
    costs: Vec<f32>,
    best_particle_costs: Vec<f32>,
    iterations: usize,
}

impl ParticleOptResult {
    /// Selected action, flat `(num_problems, action_horizon, dim)`.
    pub fn action(&self) -> &[f32] {
        &self.action
    }

    /// Discounted cost of [`ParticleOptResult::action`], one value per problem.
    pub fn costs(&self) -> &[f32] {
        &self.costs
    }

    /// Lowest discounted particle cost of the last population, per problem.
    pub fn best_particle_costs(&self) -> &[f32] {
        &self.best_particle_costs
    }

    /// Number of sample-evaluate-update cycles the solve ran.
    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

/// Deterministic standard-normal sampler keyed by `(seed, stream, index)`.
///
/// Every value is derived from a SplitMix64 mix of the seed, the stream, and the
/// element index, so element `i` is independent of the order elements are
/// requested in: replaying the same seed reproduces the sample order exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GaussianSampler {
    seed: u64,
}

impl GaussianSampler {
    /// Builds a sampler for an integer seed.
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// Seed the sampler was built with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Uniform draw in `[0, 1)` at `index` of `stream`.
    pub fn uniform(&self, stream: u64, index: u64) -> f32 {
        let mixed = splitmix64(
            self.seed ^ index.wrapping_mul(INDEX_GAIN) ^ stream.wrapping_mul(STREAM_GAIN),
        );
        ((mixed >> 40) as f32) * UNIT_SCALE
    }

    /// Standard-normal draw at `index` of `stream` (Box-Muller from two uniforms).
    pub fn normal(&self, stream: u64, index: u64) -> f32 {
        let u1 = self.uniform(stream.wrapping_mul(2), index).max(MIN_UNIFORM);
        let u2 = self.uniform(stream.wrapping_mul(2).wrapping_add(1), index);
        (-2.0f32 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
    }
}

/// Algorithm-specific distribution update of the shared loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum UpdateRule {
    /// Softmax weighting over discounted particle costs.
    Mppi,
    /// Z-score weighting with the natural-gradient mean step.
    EvolutionStrategies { learning_rate: f32 },
}

/// Shared MPPI / Evolution Strategies state and loop.
pub(crate) struct ParticleOptCore {
    config: MppiConfig,
    rule: UpdateRule,
    rollout: Box<dyn Rollout>,
    action_horizon: usize,
    action_dim: usize,
    horizon: usize,
    bounds: ActionBounds,
    gamma_seq: Vec<f32>,
    num_problems: usize,
    sampled_particles: usize,
    null_particles: usize,
    neg_particles: usize,
    particles: usize,
    mean: Vec<f32>,
    best_traj: Vec<f32>,
    cov: Vec<f32>,
    scale: Vec<f32>,
    inv_cov: Vec<f32>,
    sample_set: Vec<f32>,
    sample_cursor: usize,
    sampler: GaussianSampler,
}

impl ParticleOptCore {
    /// Builds the distribution and the sample buffer for `config` and `rollout`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::InvalidPopulation`] for a zero particle count or a
    /// `null_act_frac` that leaves no sampled particle, [`OptimError::Budget`]
    /// for a zero iteration or horizon count, [`OptimError::Shape`] for a layout
    /// mismatch, and [`OptimError::Config`] for a value outside its range.
    pub(crate) fn new(
        config: MppiConfig,
        rule: UpdateRule,
        rollout: Box<dyn Rollout>,
    ) -> Result<Self, OptimError> {
        let action_dim = rollout.action_dim();
        let action_horizon = rollout.action_horizon();
        let horizon = rollout.horizon();
        if action_dim == 0 {
            return Err(OptimError::Shape {
                what: "rollout action_dim",
                expected: 1,
                found: 0,
            });
        }
        if action_horizon == 0 {
            return Err(OptimError::Budget {
                field: "rollout action_horizon",
                requirement: "positive",
                value: 0,
            });
        }
        if horizon != action_horizon {
            return Err(OptimError::Shape {
                what: "rollout horizon",
                expected: action_horizon,
                found: horizon,
            });
        }
        validate_config(&config, &rule)?;
        let (sampled_particles, null_particles, neg_particles) =
            particle_counts(config.num_particles, config.null_act_frac);
        if sampled_particles == 0 {
            return Err(OptimError::InvalidPopulation {
                what: "null_act_frac leaves no sampled particle",
            });
        }
        let bounds = ActionBounds::new(
            rollout.action_bound_lows().to_vec(),
            rollout.action_bound_highs().to_vec(),
            action_horizon,
            1.0,
        )?;
        if bounds.action_dim() != action_dim {
            return Err(OptimError::Shape {
                what: "rollout action bounds",
                expected: action_dim,
                found: bounds.action_dim(),
            });
        }
        let mut gamma_seq = vec![1.0f32; horizon];
        for step in 1..horizon {
            gamma_seq[step] = gamma_seq[step - 1] * config.gamma;
        }
        let mut core = Self {
            num_problems: config.num_problems,
            sampler: GaussianSampler::new(config.seed),
            particles: config.num_particles,
            sampled_particles,
            null_particles,
            neg_particles,
            config,
            rule,
            rollout,
            action_horizon,
            action_dim,
            horizon,
            bounds,
            gamma_seq,
            mean: Vec::new(),
            best_traj: Vec::new(),
            cov: Vec::new(),
            scale: Vec::new(),
            inv_cov: Vec::new(),
            sample_set: Vec::new(),
            sample_cursor: 0,
        };
        core.reset_distribution()?;
        Ok(core)
    }

    /// Configuration the optimizer was built with.
    pub(crate) fn config(&self) -> &MppiConfig {
        &self.config
    }

    /// The rollout the population is evaluated with.
    pub(crate) fn rollout(&self) -> &dyn Rollout {
        self.rollout.as_ref()
    }

    /// Number of independent problems.
    pub(crate) fn num_problems(&self) -> usize {
        self.num_problems
    }

    /// Action dimension of one step.
    pub(crate) fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Number of action steps in one action sequence.
    pub(crate) fn action_horizon(&self) -> usize {
        self.action_horizon
    }

    /// Number of cost steps per action sequence.
    pub(crate) fn horizon(&self) -> usize {
        self.horizon
    }

    /// Particles per problem, sampled plus negated plus null.
    pub(crate) fn particles_per_problem(&self) -> usize {
        self.particles
    }

    /// Particles per problem drawn from the Gaussian.
    pub(crate) fn sampled_particles_per_problem(&self) -> usize {
        self.sampled_particles
    }

    /// Zero-action particles per problem.
    pub(crate) fn null_particles_per_problem(&self) -> usize {
        self.null_particles
    }

    /// Negated-mean particles per problem.
    pub(crate) fn negative_particles_per_problem(&self) -> usize {
        self.neg_particles
    }

    /// Total number of evaluated action sequences.
    pub(crate) fn total_num_particles(&self) -> usize {
        self.num_problems * self.particles
    }

    /// Current distribution mean, flat `(num_problems, action_horizon, dim)`.
    pub(crate) fn mean_action(&self) -> &[f32] {
        &self.mean
    }

    /// Best-cost action of the last population, flat like the mean.
    pub(crate) fn best_traj(&self) -> &[f32] {
        &self.best_traj
    }

    /// Current variance, flat `(num_problems, dim)`.
    pub(crate) fn cov_action(&self) -> &[f32] {
        &self.cov
    }

    /// Current standard deviation, flat `(num_problems, dim)`.
    pub(crate) fn scale_tril(&self) -> &[f32] {
        &self.scale
    }

    /// Inverse variance held for the natural-gradient step, flat `(num_problems, dim)`.
    pub(crate) fn inv_cov_action(&self) -> &[f32] {
        &self.inv_cov
    }

    /// Resets the distribution to `init_mean` (or the rollout's initial action)
    /// and to `init_cov`, then rebuilds the sample buffer.
    pub(crate) fn reset_distribution(&mut self) -> Result<(), OptimError> {
        let plane = self.action_horizon * self.action_dim;
        let initial = match &self.config.init_mean {
            Some(values) => expand_mean(values, self.num_problems, plane)?,
            None => {
                let values = self.rollout.initial_action(self.num_problems)?;
                if values.len() != self.num_problems * plane {
                    return Err(OptimError::Shape {
                        what: "rollout initial action",
                        expected: self.num_problems * plane,
                        found: values.len(),
                    });
                }
                values
            }
        };
        for value in &initial {
            if !value.is_finite() {
                return Err(OptimError::NonFinite {
                    field: "initial mean",
                    value: *value,
                });
            }
        }
        self.mean.clone_from(&initial);
        self.best_traj = initial;
        self.cov = vec![self.config.init_cov; self.num_problems * self.action_dim];
        self.scale = self.cov.iter().map(|cov| cov.max(0.0).sqrt()).collect();
        self.inv_cov = self
            .cov
            .iter()
            .map(|cov| if *cov > 0.0 { 1.0 / cov } else { 0.0 })
            .collect();
        self.refresh_samples();
        Ok(())
    }

    /// Seeds the distribution with `init_act`, flat `(num_problems, horizon, dim)`
    /// or one shared action.
    pub(crate) fn update_seed(&mut self, init_act: &[f32]) -> Result<(), OptimError> {
        let plane = self.action_horizon * self.action_dim;
        let initial = expand_mean(init_act, self.num_problems, plane)?;
        for value in &initial {
            if !value.is_finite() {
                return Err(OptimError::NonFinite {
                    field: "seed action",
                    value: *value,
                });
            }
        }
        self.mean.clone_from(&initial);
        self.best_traj = initial;
        Ok(())
    }

    /// Rewinds the sample cursor and rebuilds the identical sample buffer.
    pub(crate) fn reset_seed(&mut self) {
        self.refresh_samples();
    }

    /// Resizes the batch and resets the distribution, like
    /// `ParticleOptCore.update_num_problems`.
    pub(crate) fn update_num_problems(&mut self, num_problems: usize) -> Result<(), OptimError> {
        if num_problems == 0 {
            return Err(OptimError::Shape {
                what: "num_problems",
                expected: 1,
                found: 0,
            });
        }
        self.num_problems = num_problems;
        self.config.num_problems = num_problems;
        self.reset_distribution()
    }

    /// Draws one population, flat `(num_problems * particles, horizon, dim)`.
    ///
    /// The sampled particles come first, then the negated-mean particles, then
    /// the zero particles, matching the Python concatenation order.
    pub(crate) fn sample_actions(&mut self) -> Result<Vec<f32>, OptimError> {
        let plane = self.action_horizon * self.action_dim;
        let total = self.total_num_particles();
        let mut actions = vec![0.0f32; total * plane];
        let iterations = self.sample_iterations();
        let iteration = if self.config.fixed_samples {
            0
        } else {
            let cursor = self.sample_cursor;
            self.sample_cursor = (cursor + 1) % iterations;
            cursor
        };
        let stride = self.num_problems * self.sampled_particles * plane;
        let base = iteration * stride;
        for problem in 0..self.num_problems {
            let group = problem * self.particles;
            for particle in 0..self.sampled_particles {
                let sample = base + (problem * self.sampled_particles + particle) * plane;
                let out = (group + particle) * plane;
                for step in 0..self.action_horizon {
                    for dim in 0..self.action_dim {
                        let mean = self.mean
                            [(problem * self.action_horizon + step) * self.action_dim + dim];
                        let noise = self.sample_set[sample + step * self.action_dim + dim];
                        let scale = self.scale[problem * self.action_dim + dim];
                        actions[out + step * self.action_dim + dim] = mean + noise * scale;
                    }
                }
            }
            for particle in self.sampled_particles..self.sampled_particles + self.neg_particles {
                let out = (group + particle) * plane;
                for index in 0..plane {
                    let problem_index = problem * plane + index;
                    actions[out + index] = -self.mean[problem_index];
                }
            }
        }
        squash_rows(
            &mut actions,
            self.bounds.horizon_lows(),
            self.bounds.horizon_highs(),
            self.config.squash_fn,
        );
        Ok(actions)
    }

    /// Runs the full loop and returns the selected action.
    ///
    /// Each outer round reseeds the distribution with the previously selected
    /// action, runs `inner_iters` sample-evaluate-update cycles, and selects the
    /// next action, matching `ParticleOptCore.optimize`.
    pub(crate) fn optimize(
        &mut self,
        seed_action: &[f32],
    ) -> Result<ParticleOptResult, OptimError> {
        let mut action = seed_action.to_vec();
        let mut last_totals = Vec::new();
        for _ in 0..self.outer_iters() {
            self.update_seed(&action)?;
            for _ in 0..self.config.inner_iters {
                let actions = self.sample_actions()?;
                last_totals = self.evaluate_population(&actions)?;
                self.update_distribution(&actions, &last_totals)?;
            }
            action = self.select_action();
        }
        let mut best_particle_costs = vec![f32::INFINITY; self.num_problems];
        for problem in 0..self.num_problems {
            let row = &last_totals[problem * self.particles..(problem + 1) * self.particles];
            for cost in row {
                best_particle_costs[problem] = best_particle_costs[problem].min(*cost);
            }
        }
        let evaluated = self.rollout.evaluate(&action)?;
        if evaluated.batch() != self.num_problems || evaluated.horizon() != self.horizon {
            return Err(OptimError::Shape {
                what: "rollout costs",
                expected: self.num_problems * self.horizon,
                found: evaluated.steps().len(),
            });
        }
        evaluated.validate_finite("particle cost")?;
        let mut costs = Vec::with_capacity(self.num_problems);
        for problem in 0..self.num_problems {
            costs.push(self.discounted_total(evaluated.row(problem)));
        }
        Ok(ParticleOptResult {
            action,
            costs,
            best_particle_costs,
            iterations: self.outer_iters() * self.config.inner_iters,
        })
    }

    fn sample_iterations(&self) -> usize {
        if self.config.fixed_samples {
            1
        } else {
            self.config.num_iters
        }
    }

    fn outer_iters(&self) -> usize {
        self.config.num_iters.div_ceil(self.config.inner_iters)
    }

    fn refresh_samples(&mut self) {
        let iterations = self.sample_iterations();
        let plane = self.action_horizon * self.action_dim;
        let stride = self.num_problems * self.sampled_particles * plane;
        self.sample_set = vec![0.0f32; iterations * stride];
        for (index, value) in self.sample_set.iter_mut().enumerate() {
            *value = self.sampler.normal(SAMPLE_STREAM, index as u64);
        }
        if self.sampled_particles > 0 {
            for iteration in 0..iterations {
                for problem in 0..self.num_problems {
                    let last = iteration * stride
                        + (problem * self.sampled_particles + self.sampled_particles - 1) * plane;
                    for value in &mut self.sample_set[last..last + plane] {
                        *value = 0.0;
                    }
                }
            }
        }
        self.sample_cursor = 0;
    }

    fn check_costs(&self, costs: &crate::rollout::RolloutCosts) -> Result<(), OptimError> {
        if costs.batch() != self.total_num_particles() || costs.horizon() != self.horizon {
            return Err(OptimError::Shape {
                what: "rollout costs",
                expected: self.total_num_particles() * self.horizon,
                found: costs.steps().len(),
            });
        }
        costs.validate_finite("particle cost")
    }

    fn discounted_total(&self, costs: &[f32]) -> f32 {
        costs
            .iter()
            .zip(self.gamma_seq.iter())
            .map(|(cost, gamma)| gamma * cost)
            .sum()
    }

    fn evaluate_population(&self, actions: &[f32]) -> Result<Vec<f32>, OptimError> {
        let costs = self.rollout.evaluate(actions)?;
        self.check_costs(&costs)?;
        let mut totals = Vec::with_capacity(costs.batch());
        for problem in 0..costs.batch() {
            totals.push(self.discounted_total(costs.row(problem)));
        }
        Ok(totals)
    }

    fn update_distribution(&mut self, actions: &[f32], totals: &[f32]) -> Result<(), OptimError> {
        let plane = self.action_horizon * self.action_dim;
        let weights = self.particle_weights(totals);
        let step_size_mean = self.config.step_size_mean;
        let step_size_cov = self.config.step_size_cov;
        let kappa = self.config.kappa;
        let update_cov = self.config.update_cov;
        let cov_type = self.config.cov_type;
        let best_mode = self.config.sample_mode == SampleMode::Best;
        let particles = self.particles;
        let particle_count = particles as f32;
        let steps = self.action_horizon as f32;
        let dim = self.action_dim;

        let mut previous_mean = vec![0.0f32; plane];
        for problem in 0..self.num_problems {
            let start = problem * plane;
            let inv_start = problem * dim;
            let weights_row = &weights[problem * particles..(problem + 1) * particles];
            let totals_row = &totals[problem * particles..(problem + 1) * particles];
            if best_mode {
                let best = argmin(totals_row);
                let best_start = (problem * particles + best) * plane;
                self.best_traj[start..start + plane]
                    .copy_from_slice(&actions[best_start..best_start + plane]);
            }
            let mut new_mean = vec![0.0f32; plane];
            match self.rule {
                UpdateRule::Mppi => {
                    for (particle, weight) in weights_row.iter().enumerate() {
                        let row_start = (problem * particles + particle) * plane;
                        for index in 0..plane {
                            new_mean[index] += weight * actions[row_start + index];
                        }
                    }
                    for (index, value) in new_mean.iter_mut().enumerate() {
                        *value = (1.0 - step_size_mean) * self.mean[start + index]
                            + step_size_mean * *value;
                    }
                }
                UpdateRule::EvolutionStrategies { learning_rate } => {
                    let mean_weight = weights_row.iter().sum::<f32>() / particle_count;
                    let mut variance = 0.0f32;
                    for weight in weights_row {
                        variance += (weight - mean_weight) * (weight - mean_weight);
                    }
                    let std_weight = (variance / particle_count).sqrt();
                    let mut direction = vec![0.0f32; plane];
                    if std_weight > 0.0 {
                        for (particle, weight) in weights_row.iter().enumerate() {
                            let coefficient = weight / std_weight;
                            let row_start = (problem * particles + particle) * plane;
                            for index in 0..plane {
                                direction[index] += coefficient
                                    * (actions[row_start + index] - self.mean[start + index]);
                            }
                        }
                    }
                    for (index, value) in new_mean.iter_mut().enumerate() {
                        let natural = direction[index] * self.inv_cov[inv_start + index % dim]
                            / particle_count;
                        let target = self.mean[start + index] + learning_rate * natural;
                        *value = (1.0 - step_size_mean) * self.mean[start + index]
                            + step_size_mean * target;
                    }
                }
            }
            // Python updates the covariance from the mean held before this
            // step, then the mean moves to `new_mean`; keep the previous row so
            // the covariance center matches the oracle.
            previous_mean.copy_from_slice(&self.mean[start..start + plane]);
            self.mean[start..start + plane].copy_from_slice(&new_mean);

            if update_cov {
                let mut cov_update = vec![0.0f32; dim];
                match cov_type {
                    CovType::DiagA => {
                        for (particle, weight) in weights_row.iter().enumerate() {
                            let row_start = (problem * particles + particle) * plane;
                            for step in 0..self.action_horizon {
                                for axis in 0..dim {
                                    let delta = actions[row_start + step * dim + axis]
                                        - previous_mean[step * dim + axis];
                                    cov_update[axis] += weight * delta * delta;
                                }
                            }
                        }
                        for value in &mut cov_update {
                            *value /= steps;
                        }
                    }
                    CovType::SigmaI => {
                        let mut total = 0.0f32;
                        for (particle, weight) in weights_row.iter().enumerate() {
                            let row_start = (problem * particles + particle) * plane;
                            let mut spread = 0.0f32;
                            for step in 0..self.action_horizon {
                                for axis in 0..dim {
                                    let delta = actions[row_start + step * dim + axis]
                                        - previous_mean[step * dim + axis];
                                    spread += delta * delta;
                                }
                            }
                            total += weight * spread;
                        }
                        let value = total / particle_count;
                        cov_update.fill(value);
                    }
                }
                for (axis, update) in cov_update.iter().enumerate() {
                    let blended = (1.0 - step_size_cov) * self.cov[inv_start + axis]
                        + step_size_cov * update
                        + kappa;
                    let cov = blended.max(0.0);
                    self.cov[inv_start + axis] = cov;
                    self.scale[inv_start + axis] = cov.sqrt();
                }
            }
        }
        Ok(())
    }

    fn particle_weights(&self, totals: &[f32]) -> Vec<f32> {
        let particles = self.particles;
        let count = particles as f32;
        let mut weights = vec![0.0f32; totals.len()];
        for problem in 0..self.num_problems {
            let offset = problem * particles;
            let totals_row = &totals[offset..offset + particles];
            let weights_row = &mut weights[offset..offset + particles];
            match self.rule {
                UpdateRule::Mppi => {
                    let beta = self.config.beta;
                    let min = totals_row.iter().copied().fold(f32::INFINITY, f32::min);
                    let mut sum = 0.0f32;
                    for (weight, cost) in weights_row.iter_mut().zip(totals_row) {
                        let value = (-(cost - min) / beta).exp();
                        *weight = value;
                        sum += value;
                    }
                    if sum > 0.0 {
                        for weight in weights_row.iter_mut() {
                            *weight /= sum;
                        }
                    }
                }
                UpdateRule::EvolutionStrategies { .. } => {
                    if particles < 2 {
                        continue;
                    }
                    let mean = totals_row.iter().sum::<f32>() / count;
                    let mut variance = 0.0f32;
                    for cost in totals_row {
                        variance += (cost - mean) * (cost - mean);
                    }
                    let std = (variance / (count - 1.0)).sqrt();
                    if std <= 0.0 {
                        continue;
                    }
                    for (weight, cost) in weights_row.iter_mut().zip(totals_row) {
                        *weight = (mean - cost) / std;
                    }
                }
            }
        }
        weights
    }

    fn select_action(&self) -> Vec<f32> {
        match self.config.sample_mode {
            SampleMode::Mean => self.mean.clone(),
            SampleMode::Best => self.best_traj.clone(),
            SampleMode::Sample => {
                let dim = self.action_dim;
                let plane = self.action_horizon * dim;
                let mut action = self.mean.clone();
                for problem in 0..self.num_problems {
                    for index in 0..plane {
                        let position = problem * plane + index;
                        let noise = self.sampler.normal(SELECT_STREAM, position as u64);
                        action[position] += noise * self.scale[problem * dim + index % dim];
                    }
                }
                action
            }
        }
    }
}

fn expand_mean(values: &[f32], num_problems: usize, plane: usize) -> Result<Vec<f32>, OptimError> {
    if values.len() == num_problems * plane {
        return Ok(values.to_vec());
    }
    if values.len() == plane {
        let mut expanded = Vec::with_capacity(num_problems * plane);
        for _ in 0..num_problems {
            expanded.extend_from_slice(values);
        }
        return Ok(expanded);
    }
    Err(OptimError::Shape {
        what: "init_mean",
        expected: num_problems * plane,
        found: values.len(),
    })
}

fn argmin(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value < best_value {
            best = index;
            best_value = *value;
        }
    }
    best
}

fn particle_counts(particles: usize, null_act_frac: f32) -> (usize, usize, usize) {
    let scaled = null_act_frac * particles as f32;
    let null_particles = (scaled * 0.5) as usize;
    let neg_particles = scaled as usize - null_particles;
    (
        particles - null_particles - neg_particles,
        null_particles,
        neg_particles,
    )
}

fn validate_config(config: &MppiConfig, rule: &UpdateRule) -> Result<(), OptimError> {
    if config.num_problems == 0 {
        return Err(OptimError::Shape {
            what: "num_problems",
            expected: 1,
            found: 0,
        });
    }
    if config.num_particles == 0 {
        return Err(OptimError::InvalidPopulation {
            what: "num_particles is zero",
        });
    }
    if config.num_iters == 0 {
        return Err(OptimError::Budget {
            field: "num_iters",
            requirement: "positive",
            value: config.num_iters,
        });
    }
    if config.inner_iters == 0 {
        return Err(OptimError::Budget {
            field: "inner_iters",
            requirement: "positive",
            value: config.inner_iters,
        });
    }
    check_unit_interval("null_act_frac", config.null_act_frac)?;
    check_unit_interval("step_size_mean", config.step_size_mean)?;
    check_unit_interval("step_size_cov", config.step_size_cov)?;
    check_positive("init_cov", config.init_cov)?;
    check_positive("gamma", config.gamma)?;
    check_positive("beta", config.beta)?;
    if !config.kappa.is_finite() || config.kappa < 0.0 {
        return Err(OptimError::Config {
            field: "kappa",
            requirement: "non-negative and finite",
            value: config.kappa,
        });
    }
    if let UpdateRule::EvolutionStrategies { learning_rate } = rule
        && (!learning_rate.is_finite() || *learning_rate < 0.0)
    {
        return Err(OptimError::Config {
            field: "learning_rate",
            requirement: "non-negative and finite",
            value: *learning_rate,
        });
    }
    Ok(())
}

fn check_unit_interval(field: &'static str, value: f32) -> Result<(), OptimError> {
    if !(0.0..=1.0).contains(&value) {
        return Err(OptimError::Config {
            field,
            requirement: "in [0, 1]",
            value,
        });
    }
    Ok(())
}

fn check_positive(field: &'static str, value: f32) -> Result<(), OptimError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(OptimError::Config {
            field,
            requirement: "positive and finite",
            value,
        });
    }
    Ok(())
}

fn squash_rows(values: &mut [f32], lows: &[f32], highs: &[f32], kind: SquashType) {
    for row in values.chunks_exact_mut(lows.len()) {
        for ((value, low), high) in row.iter_mut().zip(lows).zip(highs) {
            let mid = 0.5 * (low + high);
            let half = 0.5 * (high - low);
            *value = match kind {
                SquashType::Clamp => value.max(*low).min(*high),
                SquashType::ClampRescale => mid + value.clamp(-1.0, 1.0) * half,
                SquashType::Tanh => mid + value.tanh() * half,
                SquashType::Identity => *value,
            };
        }
    }
}
