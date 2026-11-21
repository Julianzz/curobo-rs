// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks of the particle optimizers and the Rosenbrock rollout.
//!
//! The Rosenbrock values and gradients are closed-form literals: at
//! `(0.5, 0.5)` with `a = 1`, `b = 100` the cost is
//! `(1 - 0.5)^2 + 100 (0.5 - 0.25)^2 = 6.5` and the gradient is
//! `(-2 (a - x) - 4 b x (y - x^2), 2 b (y - x^2)) = (-51, 50)`, all exact in
//! `f32`. The four-dimensional case exercises the generalized form and the
//! accumulation of one variable's gradient from two terms.
//!
//! The sampler literals are an independent NumPy `float32` evaluation of the
//! documented draw: SplitMix64 of `seed ^ index * 0xD6E8FEB86659FD93 ^
//! stream * 0x9E3779B97F4A7C15`, the top 24 bits scaled by `2^-24` for the
//! uniform, and `sqrt(-2 ln u1) cos(2 pi u2)` over two streams for the normal.
//! The uniform values are dyadic rationals and are compared exactly; the normal
//! values involve `ln` and `cos` and are compared within `1e-5`, because a libm
//! may round those last bits differently across platforms. Same-seed replay
//! within one build is exact and is asserted as such.
//!
//! Python-oracle parity (the Halton sample buffer of `GaussianDistribution`) is
//! `blocked` by G3 without a CUDA host; these goldens pin the port's documented
//! deterministic contract, its Python argument order and defaults, and its
//! convergence on the Rosenbrock problem.
//!
//! # Why the two convergence problems differ
//!
//! MPPI minimizes the Rosenbrock function itself: its softmax weights pick the
//! low-cost particles, so it follows the valley to `(1, 1)`.
//!
//! Evolution Strategies follows the natural gradient of the cost *averaged over
//! the exploration Gaussian*. For `a = 1`, `b` and variance `s^2`,
//! `E[f] = (1 - x)^2 + s^2 + b [(y - x^2 - s^2)^2 + s^2 (1 + 4 x^2) + 2 s^4]`,
//! whose minimizer is `x* = 2 / (2 + 8 b s^2)` and `y* = x*^2 + s^2`. With the
//! `b = 100` valley (`s^2 = 0.05` would give `x* = 0.0195`) the smoothing washes
//! the valley out, so the ES golden uses `b = 1`, where `s^2 = 0.05` gives
//! `x* = 0.8333`, `y* = 0.7444`, and `f(x*, y*) = 0.0303`. The golden asserts
//! that ES lands at that smoothed optimum; that is convergence, not a miss of
//! `(1, 1)`.

use curobo_optim::{
    CovType, DEFAULT_ROSENBROCK_SEED, EvolutionStrategies, EvolutionStrategiesConfig,
    GaussianSampler, Mppi, MppiConfig, OptimError, ROSENBROCK_ACTION_HIGH, ROSENBROCK_ACTION_LOW,
    ROSENBROCK_STATE_HIGH, ROSENBROCK_STATE_LOW, Rollout, RolloutCosts, RosenbrockConfig,
    RosenbrockRollout, SampleMode, SquashType,
};

const A: f32 = 1.0;
const B: f32 = 100.0;

fn default_rollout() -> Box<RosenbrockRollout> {
    Box::new(RosenbrockRollout::new(RosenbrockConfig::default()).expect("the defaults are valid"))
}

fn gentle_rollout() -> Box<RosenbrockRollout> {
    Box::new(
        RosenbrockRollout::new(RosenbrockConfig {
            b: 1.0,
            ..RosenbrockConfig::default()
        })
        .expect("b = 1 is valid"),
    )
}

fn two_dimensional() -> RosenbrockRollout {
    RosenbrockRollout::new(RosenbrockConfig::default()).expect("the defaults are valid")
}

fn mppi_config(num_particles: usize, num_iters: usize, kappa: f32, seed: u64) -> MppiConfig {
    MppiConfig {
        num_particles,
        num_iters,
        beta: 0.05,
        kappa,
        init_cov: 0.5,
        seed,
        init_mean: Some(vec![0.0, 0.0]),
        fixed_samples: false,
        ..MppiConfig::default()
    }
}

fn es_config(seed: u64) -> EvolutionStrategiesConfig {
    EvolutionStrategiesConfig::new(
        MppiConfig {
            num_particles: 256,
            num_iters: 500,
            init_cov: 0.05,
            seed,
            init_mean: Some(vec![0.0, 0.0]),
            fixed_samples: false,
            update_cov: false,
            step_size_mean: 0.5,
            ..MppiConfig::default()
        },
        0.1,
    )
}

fn assert_close(what: &str, actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} is not within {tolerance} of {expected}"
    );
}

fn assert_in_bounds(rollout: &dyn Rollout, actions: &[f32]) {
    let dim = rollout.action_dim();
    for (index, value) in actions.iter().enumerate() {
        let axis = index % dim;
        let low = rollout.action_bound_lows()[axis];
        let high = rollout.action_bound_highs()[axis];
        assert!(
            *value >= low && *value <= high,
            "action {index} = {value} outside [{low}, {high}]"
        );
    }
}

#[test]
fn particle_golden_rosenbrock_value_and_gradient_match_analytic() {
    let rollout = two_dimensional();
    let cases: [([f32; 2], f32, [f32; 2]); 5] = [
        ([0.0, 0.0], 1.0, [-2.0, 0.0]),
        ([0.5, 0.5], 6.5, [-51.0, 50.0]),
        ([0.25, 0.5], 19.703_125, [-45.25, 87.5]),
        ([1.0, 1.0], 0.0, [0.0, 0.0]),
        ([-1.5, -1.5], 1412.5, [-2255.0, -750.0]),
    ];
    for (point, value, gradient) in cases {
        assert_eq!(rollout.value(&point).expect("the point is valid"), value);
        let actual = rollout.gradient(&point).expect("the point is valid");
        assert_eq!(actual.as_slice(), gradient.as_slice());
        let (both_value, again) = rollout
            .value_and_gradient(&point)
            .expect("the point is valid");
        assert_eq!(both_value, value);
        assert_eq!(again, actual);
    }
    assert_eq!(rollout.config().a, A);
    assert_eq!(rollout.config().b, B);

    let four = RosenbrockRollout::new(RosenbrockConfig {
        dimensions: 4,
        ..RosenbrockConfig::default()
    })
    .expect("four dimensions are valid");
    let point = [0.5f32, 0.25, 0.0, 1.0];
    assert_eq!(four.value(&point).expect("the point is valid"), 102.203_125);
    assert_eq!(
        four.gradient(&point).expect("the point is valid"),
        vec![-1.0, 4.75, -14.5, 200.0]
    );
}

#[test]
fn particle_golden_rosenbrock_defaults_match_python_cfg() {
    let config = RosenbrockConfig::default();
    assert_eq!(config.a, 1.0);
    assert_eq!(config.b, 100.0);
    assert_eq!(config.dimensions, 2);
    assert_eq!(config.time_horizon, 1);
    assert_eq!(config.time_action_horizon, 1);
    assert_eq!(config.sampler_seed, DEFAULT_ROSENBROCK_SEED);
    assert_eq!(DEFAULT_ROSENBROCK_SEED, 1312);

    let rollout = two_dimensional();
    assert_eq!(rollout.action_dim(), 2);
    assert_eq!(rollout.action_horizon(), 1);
    assert_eq!(rollout.horizon(), 1);
    assert_eq!(rollout.action_bound_lows(), &[-1.5, -1.5]);
    assert_eq!(rollout.action_bound_highs(), &[2.0, 2.0]);
    assert_eq!(ROSENBROCK_ACTION_LOW, -1.5);
    assert_eq!(ROSENBROCK_ACTION_HIGH, 2.0);
    assert_eq!(rollout.state_bounds(), [-2.048, 2.048]);
    assert_eq!(ROSENBROCK_STATE_LOW, -2.048);
    assert_eq!(ROSENBROCK_STATE_HIGH, 2.048);

    let particle = MppiConfig::default();
    assert_eq!(particle.num_problems, 1);
    assert_eq!(particle.num_particles, 1);
    assert_eq!(particle.num_iters, 100);
    assert_eq!(particle.inner_iters, 1);
    assert_eq!(particle.seed, 0);
    assert_eq!(particle.null_act_frac, 0.0);
    assert_eq!(particle.init_cov, 0.5);
    assert_eq!(particle.gamma, 1.0);
    assert_eq!(particle.beta, 0.1);
    assert_eq!(particle.kappa, 0.01);
    assert_eq!(particle.step_size_mean, 0.9);
    assert_eq!(particle.step_size_cov, 0.1);
    assert!(particle.update_cov);
    assert_eq!(particle.squash_fn, SquashType::Clamp);
    assert_eq!(particle.cov_type, CovType::DiagA);
    assert_eq!(particle.sample_mode, SampleMode::Mean);
    assert!(particle.fixed_samples);
    assert_eq!(EvolutionStrategiesConfig::default().learning_rate, 0.1);
}

#[test]
fn particle_golden_rosenbrock_rejects_invalid_layouts() {
    let too_few = RosenbrockRollout::new(RosenbrockConfig {
        dimensions: 1,
        ..RosenbrockConfig::default()
    });
    assert!(matches!(too_few, Err(OptimError::Shape { .. })));

    let no_horizon = RosenbrockRollout::new(RosenbrockConfig {
        time_horizon: 0,
        ..RosenbrockConfig::default()
    });
    assert!(matches!(no_horizon, Err(OptimError::Budget { .. })));

    let rollout = two_dimensional();
    assert!(matches!(
        rollout.value(&[0.0]),
        Err(OptimError::Shape { .. })
    ));
    assert!(matches!(
        rollout.gradient(&[0.0, 0.0, 0.0]),
        Err(OptimError::Shape { .. })
    ));
    assert!(matches!(
        rollout.evaluate(&[0.0]),
        Err(OptimError::Shape { .. })
    ));
    let costs = rollout
        .evaluate(&[0.5, 0.5, -1.0, 0.0])
        .expect("two actions");
    assert_eq!(costs.batch(), 2);
    assert_eq!(costs.horizon(), 1);
    assert_eq!(costs.step(0, 0), 6.5);
}

#[test]
fn particle_golden_sampler_uniform_literals_are_exact() {
    let sampler = GaussianSampler::new(DEFAULT_ROSENBROCK_SEED);
    let expected = [0.622_563_84f32, 0.519_311_6, 0.684_006_2, 0.713_649_63];
    for (index, expected) in expected.iter().enumerate() {
        let actual = sampler.uniform(0, index as u64);
        assert_eq!(actual, *expected, "uniform(0, {index})");
        assert!((0.0..1.0).contains(&actual));
    }
    let initial = [0.617_564_2f32, 0.908_160_9, 0.218_209_39];
    for (index, expected) in initial.iter().enumerate() {
        assert_eq!(sampler.uniform(4, index as u64), *expected, "stream 4");
    }
    assert_eq!(sampler.seed(), DEFAULT_ROSENBROCK_SEED);
}

#[test]
fn particle_golden_sampler_normal_literals_match_numpy() {
    let sampler = GaussianSampler::new(DEFAULT_ROSENBROCK_SEED);
    let expected = [0.467_265_75f32, -0.187_840_22, -0.776_670_93, -0.808_771_8];
    for (index, expected) in expected.iter().enumerate() {
        assert_close(
            "normal(0)",
            sampler.normal(0, index as u64),
            *expected,
            1e-5,
        );
    }
    let select = [0.290_011_5f32, 0.369_084_5];
    for (index, expected) in select.iter().enumerate() {
        assert_close(
            "normal(1)",
            sampler.normal(1, index as u64),
            *expected,
            1e-5,
        );
    }
    let zero_seed = GaussianSampler::new(8);
    let expected_zero = [-0.747_595_5f32, -0.632_949_1, -0.168_769_85, 0.680_567_3];
    for (index, expected) in expected_zero.iter().enumerate() {
        assert_close(
            "normal seed 8",
            zero_seed.normal(0, index as u64),
            *expected,
            1e-5,
        );
    }
}

#[test]
fn particle_golden_sampler_replays_a_seed_and_changes_with_it() {
    let first: Vec<f32> = (0..64)
        .map(|index| GaussianSampler::new(7).normal(0, index))
        .collect();
    let replay: Vec<f32> = (0..64)
        .map(|index| GaussianSampler::new(7).normal(0, index))
        .collect();
    let other: Vec<f32> = (0..64)
        .map(|index| GaussianSampler::new(8).normal(0, index))
        .collect();
    assert_eq!(first, replay);
    assert_ne!(first, other);
    assert!(first.iter().all(|value| value.is_finite()));
}

#[test]
fn particle_golden_mppi_population_partition_matches_python_rules() {
    let config = MppiConfig {
        num_particles: 10,
        null_act_frac: 0.5,
        init_mean: Some(vec![0.5, 0.25]),
        num_iters: 1,
        ..MppiConfig::default()
    };
    let mut opt = Mppi::new(config, default_rollout()).expect("the config is valid");
    assert_eq!(opt.particles_per_problem(), 10);
    assert_eq!(opt.sampled_particles_per_problem(), 5);
    assert_eq!(opt.null_particles_per_problem(), 2);
    assert_eq!(opt.negative_particles_per_problem(), 3);
    assert_eq!(opt.total_num_particles(), 10);

    let actions = opt.sample_actions().expect("sampling succeeds");
    assert_eq!(actions.len(), 10 * 2);
    let mean = opt.mean_action().to_vec();
    assert_eq!(mean, vec![0.5, 0.25]);
    let last_sampled = 4 * 2;
    assert_eq!(&actions[last_sampled..last_sampled + 2], mean.as_slice());
    for particle in 5..8 {
        assert_eq!(&actions[particle * 2..particle * 2 + 2], &[-0.5, -0.25]);
    }
    for particle in 8..10 {
        assert_eq!(&actions[particle * 2..particle * 2 + 2], &[0.0, 0.0]);
    }
    assert_in_bounds(opt.rollout(), &actions);
    assert_eq!(opt.scale_tril(), &[0.5f32.sqrt(), 0.5f32.sqrt()]);
}

#[test]
fn particle_golden_mppi_same_seed_replays_the_sample_order() {
    let mut first =
        Mppi::new(mppi_config(32, 2, 0.01, 1312), default_rollout()).expect("the config is valid");
    let mut replay =
        Mppi::new(mppi_config(32, 2, 0.01, 1312), default_rollout()).expect("the config is valid");
    let mut other =
        Mppi::new(mppi_config(32, 2, 0.01, 7), default_rollout()).expect("the config is valid");
    let samples = first.sample_actions().expect("sampling succeeds");
    assert_eq!(samples, replay.sample_actions().expect("sampling succeeds"));
    let changed = other.sample_actions().expect("sampling succeeds");
    assert_ne!(samples, changed);
    assert_in_bounds(first.rollout(), &samples);
    assert_in_bounds(other.rollout(), &changed);

    let second_draw = first.sample_actions().expect("sampling succeeds");
    assert_ne!(samples, second_draw);

    first.reset_seed();
    let replay_after_reset = first.sample_actions().expect("sampling succeeds");
    assert_eq!(samples, replay_after_reset);
}

#[test]
fn particle_golden_mppi_converges_on_rosenbrock() {
    let mut opt = Mppi::new(mppi_config(256, 500, 0.0005, 1312), default_rollout())
        .expect("the config is valid");
    let result = opt.optimize(&[0.0, 0.0]).expect("the solve succeeds");
    assert_eq!(result.iterations(), 500);
    assert_eq!(result.costs().len(), 1);
    assert_eq!(result.action().len(), 2);
    let cost = result.costs()[0];
    assert!(
        cost < 1e-2,
        "final Rosenbrock cost {cost:e} is not below 1e-2"
    );
    assert!(
        result.best_particle_costs()[0] <= cost,
        "the best particle {} is worse than the mean {cost:e}",
        result.best_particle_costs()[0]
    );
    assert_close("x", result.action()[0], 1.0, 0.1);
    assert_close("y", result.action()[1], 1.0, 0.1);
    assert_eq!(result.action(), opt.mean_action());
    for cov in opt.cov_action() {
        assert!(
            *cov >= 0.0005,
            "the kappa floor is violated: covariance {cov:e}"
        );
    }

    let mut best_mode = Mppi::new(
        MppiConfig {
            sample_mode: SampleMode::Best,
            ..mppi_config(64, 100, 0.0005, 1312)
        },
        default_rollout(),
    )
    .expect("the config is valid");
    let best = best_mode.optimize(&[0.0, 0.0]).expect("the solve succeeds");
    assert_eq!(best.action(), best_mode.best_traj());
    assert_close(
        "best particle cost",
        best.costs()[0],
        best.best_particle_costs()[0],
        1e-4,
    );
}

#[test]
fn particle_golden_mppi_solves_two_problems_independently() {
    let config = MppiConfig {
        num_problems: 2,
        ..mppi_config(256, 500, 0.0005, 1312)
    };
    let mut opt = Mppi::new(config, default_rollout()).expect("the config is valid");
    let result = opt
        .optimize(&[0.0, 0.0, 1.5, 1.5])
        .expect("the solve succeeds");
    assert_eq!(result.costs().len(), 2);
    assert_eq!(result.action().len(), 4);
    for problem in 0..2 {
        assert!(
            result.costs()[problem] < 1e-2,
            "problem {problem} ended at {:e}",
            result.costs()[problem]
        );
        assert_close("x", result.action()[problem * 2], 1.0, 0.1);
        assert_close("y", result.action()[problem * 2 + 1], 1.0, 0.1);
    }
    assert_ne!(result.action()[0..2], result.action()[2..4]);

    opt.update_num_problems(1).expect("one problem is valid");
    assert_eq!(opt.num_problems(), 1);
    assert_eq!(opt.mean_action().len(), 2);
    let single = opt
        .optimize(&[0.0, 0.0])
        .expect("the resized solve succeeds");
    assert_eq!(single.costs().len(), 1);
    assert!(
        single.costs()[0] < 1e-2,
        "the resized solve ended at {:e}",
        single.costs()[0]
    );
}

#[test]
fn particle_golden_evolution_strategies_converges_on_smoothed_rosenbrock() {
    let mut opt =
        EvolutionStrategies::new(es_config(1312), gentle_rollout()).expect("the config is valid");
    assert_eq!(opt.learning_rate(), 0.1);
    assert_eq!(opt.config().num_particles, 256);
    let result = opt.optimize(&[0.0, 0.0]).expect("the solve succeeds");
    assert_eq!(result.iterations(), 500);
    let cost = result.costs()[0];
    assert!(cost < 0.1, "final smoothed cost {cost:e} is not below 0.1");
    let x_star = 2.0 / (2.0 + 8.0 * 0.05);
    let y_star = x_star * x_star + 0.05;
    assert_close("x", result.action()[0], x_star, 0.1);
    assert_close("y", result.action()[1], y_star, 0.1);
    assert_close(
        "analytic smoothed optimum",
        two_dimensional_gentle_value(x_star, y_star),
        0.030_3,
        1e-3,
    );
    assert_eq!(result.action(), opt.mean_action());
    assert_eq!(opt.cov_action(), &[0.05f32, 0.05]);

    let frozen = EvolutionStrategiesConfig::new(
        MppiConfig {
            num_iters: 10,
            ..es_config(1312).particle
        },
        0.0,
    );
    let mut frozen = EvolutionStrategies::new(frozen, gentle_rollout()).expect("valid config");
    frozen.update_seed(&[0.25, 0.75]).expect("a valid seed");
    let result = frozen.optimize(&[0.25, 0.75]).expect("the solve succeeds");
    assert_eq!(result.action(), &[0.25, 0.75]);
}

/// The covariance step centers on the mean held before the mean update.
///
/// Python calls `jit_diag_a_cov_update(w, actions, mean_action)` with the
/// pre-update mean, and its `SIGMA_I` branch subtracts `c._dist.mean` before
/// that mean is replaced (`curobo/_src/optim/particle/mppi.py:299` and `:757`,
/// `evolution_strategies.py:177`). This test drives exactly one
/// sample-evaluate-update cycle from a fixed population, recomputes the weights
/// and the covariance from the documented formulas, and also predicts the
/// result a post-update center would give. The pre-update prediction must match
/// within `1e-5`; the post-update prediction must miss by more than `1e-4`, so
/// restoring post-update centering fails this test.
#[test]
fn particle_golden_mppi_covariance_centers_on_pre_update_mean() {
    let mean_before = [0.4f32, -0.25];
    let beta = 0.05f32;
    let init_cov = 0.5f32;
    let step_size_cov = 0.3f32;
    let kappa = 0.001f32;
    let mut opt = Mppi::new(
        MppiConfig {
            num_particles: 32,
            num_iters: 1,
            beta,
            init_cov,
            seed: 1312,
            init_mean: Some(mean_before.to_vec()),
            step_size_cov,
            kappa,
            ..MppiConfig::default()
        },
        default_rollout(),
    )
    .expect("the config is valid");

    // The fixed-sample buffer and the unchanged mean make the population the
    // optimizer will see identical to this draw.
    let actions = opt.sample_actions().expect("sampling succeeds");
    let particles = opt.particles_per_problem();
    let costs = opt
        .rollout()
        .evaluate(&actions)
        .expect("the population is valid");
    let mut totals = Vec::with_capacity(particles);
    for particle in 0..particles {
        totals.push(costs.total(particle));
    }
    let min = totals.iter().copied().fold(f32::INFINITY, f32::min);
    let mut weights: Vec<f32> = totals
        .iter()
        .map(|cost| (-(cost - min) / beta).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    assert!(sum > 0.0, "the softmax weights must not all be zero");
    for weight in &mut weights {
        *weight /= sum;
    }

    let result = opt.optimize(&mean_before).expect("the solve succeeds");
    assert_eq!(result.iterations(), 1);
    let mean_after = opt.mean_action().to_vec();
    assert_ne!(
        mean_after.as_slice(),
        mean_before.as_slice(),
        "a step that does not move the mean cannot distinguish the two centers"
    );

    for axis in 0..2 {
        let mut pre_update = 0.0f32;
        let mut post_update = 0.0f32;
        for (particle, weight) in weights.iter().enumerate() {
            let action = actions[particle * 2 + axis];
            let before = action - mean_before[axis];
            let after = action - mean_after[axis];
            pre_update += weight * before * before;
            post_update += weight * after * after;
        }
        let expected_pre = (1.0 - step_size_cov) * init_cov + step_size_cov * pre_update + kappa;
        let expected_post = (1.0 - step_size_cov) * init_cov + step_size_cov * post_update + kappa;
        assert!(
            (expected_pre - expected_post).abs() > 1e-4,
            "axis {axis}: the two centers predict {expected_pre} and {expected_post}, too close to tell apart"
        );
        assert_close(
            &format!("pre-update covariance axis {axis}"),
            opt.cov_action()[axis],
            expected_pre,
            1e-5,
        );
        assert!(
            (opt.cov_action()[axis] - expected_post).abs() > 1e-4,
            "axis {axis}: covariance {} matches the post-update center {expected_post}",
            opt.cov_action()[axis]
        );
    }
}

/// Evolution Strategies shares the covariance code and must center it the same
/// way, on the pre-update mean of `evolution_strategies.py:177`. Its z-score
/// weights carry signs, so the blended variance is kept strictly positive by a
/// large `init_cov` and a small `step_size_cov` instead of relying on the port's
/// non-negative clamp.
#[test]
fn particle_golden_evolution_strategies_covariance_centers_on_pre_update_mean() {
    let mean_before = [0.35f32, -0.2];
    let init_cov = 2.0f32;
    let step_size_cov = 0.05f32;
    let kappa = 0.002f32;
    let learning_rate = 0.5f32;
    let particle = MppiConfig {
        num_particles: 32,
        num_iters: 1,
        seed: 2024,
        init_cov,
        init_mean: Some(mean_before.to_vec()),
        step_size_cov,
        kappa,
        step_size_mean: 0.5,
        ..MppiConfig::default()
    };
    let mut opt = EvolutionStrategies::new(
        EvolutionStrategiesConfig::new(particle, learning_rate),
        default_rollout(),
    )
    .expect("the config is valid");

    let actions = opt.sample_actions().expect("sampling succeeds");
    let particles = opt.particles_per_problem();
    let costs = opt
        .rollout()
        .evaluate(&actions)
        .expect("the population is valid");
    let mut totals = Vec::with_capacity(particles);
    for particle in 0..particles {
        totals.push(costs.total(particle));
    }
    let count = particles as f32;
    let mean_cost = totals.iter().sum::<f32>() / count;
    let variance: f32 = totals
        .iter()
        .map(|cost| (cost - mean_cost) * (cost - mean_cost))
        .sum();
    let std = (variance / (count - 1.0)).sqrt();
    assert!(std > 0.0, "the ES z-score needs a non-zero cost spread");
    let weights: Vec<f32> = totals.iter().map(|cost| (mean_cost - cost) / std).collect();

    let result = opt.optimize(&mean_before).expect("the solve succeeds");
    assert_eq!(result.iterations(), 1);
    let mean_after = opt.mean_action().to_vec();
    assert_ne!(
        mean_after.as_slice(),
        mean_before.as_slice(),
        "a step that does not move the mean cannot distinguish the two centers"
    );

    for axis in 0..2 {
        let mut pre_update = 0.0f32;
        let mut post_update = 0.0f32;
        for (particle, weight) in weights.iter().enumerate() {
            let action = actions[particle * 2 + axis];
            let before = action - mean_before[axis];
            let after = action - mean_after[axis];
            pre_update += weight * before * before;
            post_update += weight * after * after;
        }
        let expected_pre = (1.0 - step_size_cov) * init_cov + step_size_cov * pre_update + kappa;
        let expected_post = (1.0 - step_size_cov) * init_cov + step_size_cov * post_update + kappa;
        assert!(
            (expected_pre - expected_post).abs() > 1e-4,
            "axis {axis}: the two centers predict {expected_pre} and {expected_post}, too close to tell apart"
        );
        assert_close(
            &format!("pre-update covariance axis {axis}"),
            opt.cov_action()[axis],
            expected_pre,
            1e-5,
        );
        assert!(
            (opt.cov_action()[axis] - expected_post).abs() > 1e-4,
            "axis {axis}: covariance {} matches the post-update center {expected_post}",
            opt.cov_action()[axis]
        );
    }
}

fn two_dimensional_gentle_value(x: f32, y: f32) -> f32 {
    let rollout = RosenbrockRollout::new(RosenbrockConfig {
        b: 1.0,
        ..RosenbrockConfig::default()
    })
    .expect("b = 1 is valid");
    rollout.value(&[x, y]).expect("a two-dimensional point")
}

/// A rollout that reports a non-finite cost, so the error path is exercised
/// through the public trait exactly as an external rollout crate would.
struct NanRollout;

const NAN_LOWS: [f32; 1] = [-1.0];
const NAN_HIGHS: [f32; 1] = [1.0];

impl Rollout for NanRollout {
    fn action_dim(&self) -> usize {
        1
    }

    fn action_horizon(&self) -> usize {
        1
    }

    fn horizon(&self) -> usize {
        1
    }

    fn action_bound_lows(&self) -> &[f32] {
        &NAN_LOWS
    }

    fn action_bound_highs(&self) -> &[f32] {
        &NAN_HIGHS
    }

    fn initial_action(&self, batch: usize) -> Result<Vec<f32>, OptimError> {
        Ok(vec![0.0; batch])
    }

    fn evaluate(&self, actions: &[f32]) -> Result<RolloutCosts, OptimError> {
        RolloutCosts::new(actions.len(), 1, vec![f32::NAN; actions.len()])
    }
}

#[test]
fn particle_golden_non_finite_cost_is_typed() {
    let config = MppiConfig {
        num_particles: 4,
        num_iters: 2,
        seed: 3,
        ..MppiConfig::default()
    };
    let mut opt = Mppi::new(config, Box::new(NanRollout)).expect("the config is valid");
    assert!(matches!(
        opt.optimize(&[0.0]),
        Err(OptimError::NonFinite {
            field: "particle cost",
            ..
        })
    ));
}

#[test]
fn particle_golden_zero_population_is_a_typed_error() {
    let zero = MppiConfig {
        num_particles: 0,
        ..MppiConfig::default()
    };
    assert!(matches!(
        Mppi::new(zero, default_rollout()),
        Err(OptimError::InvalidPopulation { .. })
    ));

    let no_sampled_particle = MppiConfig {
        num_particles: 16,
        null_act_frac: 1.0,
        ..MppiConfig::default()
    };
    assert!(matches!(
        Mppi::new(no_sampled_particle, default_rollout()),
        Err(OptimError::InvalidPopulation { .. })
    ));

    let es_zero = EvolutionStrategiesConfig::new(
        MppiConfig {
            num_particles: 0,
            ..MppiConfig::default()
        },
        0.1,
    );
    assert!(matches!(
        EvolutionStrategies::new(es_zero, default_rollout()),
        Err(OptimError::InvalidPopulation { .. })
    ));
}

#[test]
fn particle_golden_zero_step_size_keeps_the_mean() {
    let config = MppiConfig {
        step_size_mean: 0.0,
        update_cov: false,
        ..mppi_config(32, 5, 0.01, 1312)
    };
    let mut opt = Mppi::new(config, default_rollout()).expect("the config is valid");
    let seed = [0.4f32, 0.1];
    let result = opt.optimize(&seed).expect("the solve succeeds");
    assert_eq!(result.action(), &seed);
    assert_eq!(opt.mean_action(), &seed);
    assert_eq!(result.iterations(), 5);
    assert_close("covariance", opt.cov_action()[0], 0.5, 0.0);
}

#[test]
fn particle_golden_invalid_configuration_is_typed() {
    let zero_iters = MppiConfig {
        num_iters: 0,
        ..MppiConfig::default()
    };
    assert!(matches!(
        Mppi::new(zero_iters, default_rollout()),
        Err(OptimError::Budget { .. })
    ));

    let zero_beta = MppiConfig {
        beta: 0.0,
        ..MppiConfig::default()
    };
    assert!(matches!(
        Mppi::new(zero_beta, default_rollout()),
        Err(OptimError::Config { .. })
    ));

    let negative_fraction = MppiConfig {
        null_act_frac: -0.5,
        ..MppiConfig::default()
    };
    assert!(matches!(
        Mppi::new(negative_fraction, default_rollout()),
        Err(OptimError::Config { .. })
    ));

    let negative_rate = EvolutionStrategiesConfig::new(MppiConfig::default(), -0.1);
    assert!(matches!(
        EvolutionStrategies::new(negative_rate, default_rollout()),
        Err(OptimError::Config { .. })
    ));

    let mismatched_horizon = RosenbrockRollout::new(RosenbrockConfig {
        time_horizon: 2,
        ..RosenbrockConfig::default()
    })
    .expect("two cost steps are a valid rollout");
    assert!(matches!(
        Mppi::new(MppiConfig::default(), Box::new(mismatched_horizon)),
        Err(OptimError::Shape { .. })
    ));
}
