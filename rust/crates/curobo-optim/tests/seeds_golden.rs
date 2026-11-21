// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks of seed windows, best tracking, bounds, goal buffers, budgets,
//! and multi-stage/multi-seed orchestration.
//!
//! The seed literals are an independent Python/NumPy `float32` evaluation of the
//! documented sampler: prime-base radical inverses of a SplitMix64-shifted index,
//! plus a SplitMix64-derived rotation modulo one. They are not produced by the
//! Rust sampler, so a change to the sequence order or arithmetic fails here.
//!
//! The Python oracle for `scipy.stats.qmc.Halton` seed values is `blocked` by G3
//! (no CUDA host), and this port documents a different scramble; these goldens
//! pin the port's own deterministic contract.

use std::sync::{Arc, Mutex};

use curobo_optim::{
    ActionBounds, ActionLayout, BestThresholds, BestTracker, CLEARED_BEST_COST,
    DEFAULT_RANDOM_SEED, GoalInputs, GoalManager, GoalState, HaltonSeeds, INITIAL_BEST_COST,
    MultiStageOptimizer, OptimError, OptimizeStage, OuterIterations, SeedBatch, SeedInput,
    SeedManager, SolveBudget, SolveKind, SolveSpec, StageBudget, StageOutcome,
};
use curobo_types::{GoalToolPose, Pose, Tensor};

const DIM: usize = 3;

const WINDOW_1: [[f32; DIM]; 8] = [
    [0.825_387_3, 0.165_775_9, 0.553_611],
    [0.575_387_3, 0.499_109_24, 0.753_610_97],
    [0.075_387_24, 0.832_442_6, 0.953_611],
    [0.450_387_3, 0.276_887, 0.153_610_94],
    [0.950_387_3, 0.610_220_4, 0.353_611],
    [0.700_387_3, 0.943_553_7, 0.593_611],
    [0.200_387_24, 0.387_998_13, 0.793_611],
    [0.387_887_3, 0.721_331_5, 0.993_611],
];

const WINDOW_2: [[f32; DIM]; 8] = [
    [0.887_887_3, 0.054_664_85, 0.193_611_03],
    [0.637_887_3, 0.202_812_94, 0.393_610_95],
    [0.137_887_24, 0.536_146_3, 0.633_610_96],
    [0.512_887_3, 0.869_479_6, 0.833_611],
    [0.012_887_239, 0.313_924_07, 0.033_611_06],
    [0.762_887_3, 0.647_257_45, 0.233_610_99],
    [0.262_887_24, 0.980_590_7, 0.433_610_92],
    [0.356_637_3, 0.425_035_18, 0.673_611],
];

const BOUNDED_WINDOW: [[f32; DIM]; 3] = [
    [0.650_774_6, 0.331_551_8, 1.053_611],
    [0.150_774_6, 0.998_218_5, 1.253_611],
    [-0.849_225_5, 1.664_885_2, 1.453_611],
];

fn unit_manager(seed: u64) -> SeedManager {
    SeedManager::new(DIM, &[0.0; DIM], &[1.0; DIM], seed).expect("the unit bounds are valid")
}

fn assert_exact(what: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(actual, expected, "{what}[{index}]");
    }
}

fn window_values(seeds: &SeedBatch) -> Vec<[f32; DIM]> {
    let mut values = Vec::new();
    for batch_index in 0..seeds.batch() {
        for seed_index in 0..seeds.seeds() {
            let seed = seeds.seed(batch_index, seed_index);
            values.push([seed[0], seed[1], seed[2]]);
        }
    }
    values
}

#[test]
fn seeds_golden_two_solves_produce_the_expected_windows() {
    let mut manager = unit_manager(DEFAULT_RANDOM_SEED);
    let (first, first_window) = manager
        .next_window(2, 4, 0)
        .expect("the first window fits the buffer");
    assert_eq!(first_window.attempt, 0);
    assert_eq!(first_window.start, 0);
    assert_eq!(first_window.width, 8);
    assert_eq!(manager.cursor(), 8);
    assert_eq!(window_values(&first), WINDOW_1.to_vec());

    let (second, second_window) = manager
        .next_window(2, 4, 1)
        .expect("the second window fits the buffer");
    assert_eq!(second_window.attempt, 1);
    assert_eq!(second_window.start, 8);
    assert_eq!(manager.cursor(), 16);
    assert_eq!(window_values(&second), WINDOW_2.to_vec());
    assert_ne!(first.data(), second.data());

    let mut replay = unit_manager(DEFAULT_RANDOM_SEED);
    let (first_replay, _) = replay.next_window(2, 4, 0).expect("replay window one");
    let (second_replay, _) = replay.next_window(2, 4, 1).expect("replay window two");
    assert_eq!(first_replay, first);
    assert_eq!(second_replay, second);
}

#[test]
fn seeds_golden_prepare_action_seeds_uses_provided_then_generated() {
    let mut manager = unit_manager(DEFAULT_RANDOM_SEED);
    let provided = SeedInput::batch_major(vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0], 2, 1, DIM)
        .expect("the provided grid is well formed");
    let prepared = manager
        .prepare_action_seeds(2, 4, Some(&provided))
        .expect("one provided seed is padded with three generated seeds");
    assert_eq!(prepared.provided(), 1);
    assert_eq!(prepared.generated(), 3);
    assert_eq!(prepared.seed(0, 0), &[10.0, 11.0, 12.0]);
    assert_eq!(prepared.seed(1, 0), &[20.0, 21.0, 22.0]);
    assert_eq!(prepared.seed(0, 1), &WINDOW_1[0]);
    assert_eq!(prepared.seed(0, 2), &WINDOW_1[1]);
    assert_eq!(prepared.seed(0, 3), &WINDOW_1[2]);
    assert_eq!(prepared.seed(1, 1), &WINDOW_1[3]);
    assert_eq!(prepared.seed(1, 2), &WINDOW_1[4]);
    assert_eq!(prepared.seed(1, 3), &WINDOW_1[5]);
    assert_eq!(manager.cursor(), 6);

    let mut truncated_manager = unit_manager(DEFAULT_RANDOM_SEED);
    let extra = SeedInput::batch_major((0..18).map(|value| value as f32).collect(), 2, 3, DIM)
        .expect("the extra grid is well formed");
    let truncated = truncated_manager
        .prepare_action_seeds(2, 1, Some(&extra))
        .expect("extra seeds are truncated");
    assert_eq!(truncated.provided(), 1);
    assert_eq!(truncated.generated(), 0);
    assert_eq!(truncated.seed(1, 0), &[9.0, 10.0, 11.0]);
    assert_eq!(truncated_manager.cursor(), 0);

    let three_seed_rows = vec![
        1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 4.0, 5.0, 6.0, 13.0, 14.0, 15.0, 7.0, 8.0, 9.0, 16.0,
        17.0, 18.0,
    ];
    let transposed = SeedInput::seed_major(three_seed_rows, 3, 2, DIM)
        .expect("the transposed grid is well formed");
    let expected_grid = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        17.0, 18.0,
    ];
    let prepared_transposed = unit_manager(DEFAULT_RANDOM_SEED)
        .prepare_action_seeds(2, 3, Some(&transposed))
        .expect("the seed-major rows are permuted into the problem batch");
    assert_eq!(prepared_transposed.data(), expected_grid);

    let mismatched = SeedInput::batch_major(vec![0.0; 3 * 3 * DIM], 3, 3, DIM)
        .expect("the mismatched grid is well formed");
    let error = unit_manager(DEFAULT_RANDOM_SEED)
        .prepare_action_seeds(2, 4, Some(&mismatched))
        .expect_err("a batch of 3 cannot seed a batch of 2");
    match error {
        OptimError::SeedBatch { expected, found } => {
            assert_eq!((expected, found), (2, 3));
        }
        other => panic!("expected SeedBatch, got {other:?}"),
    }
}

#[test]
fn seeds_golden_consumed_window_advances_and_resets() {
    let mut manager = unit_manager(DEFAULT_RANDOM_SEED)
        .with_buffer_size(8)
        .expect("an eight-sample buffer is valid");
    let (first, first_window) = manager.next_window(2, 2, 0).expect("window one");
    assert_eq!((first_window.start, first_window.width), (0, 4));
    let (second, second_window) = manager.next_window(2, 2, 1).expect("window two");
    assert_eq!((second_window.start, second_window.width), (4, 4));
    assert_eq!(manager.cursor(), 8);
    let (third, third_window) = manager.next_window(2, 2, 2).expect("window three wraps");
    assert_eq!((third_window.start, third_window.width), (0, 4));
    assert_eq!(manager.cursor(), 4);
    assert_eq!(third, first);
    assert_ne!(third, second);

    manager.reset_seed();
    assert_eq!(manager.cursor(), 0);
    let (after_reset, after_reset_window) = manager.next_window(2, 2, 0).expect("reset window");
    assert_eq!(after_reset_window.start, 0);
    assert_eq!(after_reset, first);

    let error = manager
        .next_window(1, 9, 3)
        .expect_err("a nine-sample window exceeds the eight-sample buffer");
    match error {
        OptimError::Budget { field, value, .. } => {
            assert_eq!(field, "seed window width");
            assert_eq!(value, 9);
        }
        other => panic!("expected Budget, got {other:?}"),
    }
}

#[test]
fn seeds_golden_bounded_samples_map_to_the_bounds() {
    let lows = [-1.0, 0.0, 0.5];
    let highs = [1.0, 2.0, 1.5];
    let mut manager =
        SeedManager::new(DIM, &lows, &highs, DEFAULT_RANDOM_SEED).expect("the bounds are valid");
    let (seeds, window) = manager.next_window(1, 3, 0).expect("the window fits");
    assert_eq!((window.start, window.width), (0, 3));
    for (seed_index, expected) in BOUNDED_WINDOW.iter().enumerate() {
        let seed = seeds.seed(0, seed_index);
        assert_exact("bounded seed", seed, expected);
        for (joint, value) in seed.iter().enumerate() {
            assert!(
                *value >= lows[joint] && *value <= highs[joint],
                "seed {seed_index} joint {joint} = {value} outside [{}, {}]",
                lows[joint],
                highs[joint]
            );
        }
    }
    let uniform = HaltonSeeds::new(DIM, DEFAULT_RANDOM_SEED).expect("the sampler builds");
    assert_eq!(uniform.dimension(), DIM);
    assert_eq!(uniform.base(0), Some(2));
    assert_eq!(uniform.base(2), Some(5));
    for (index, expected) in WINDOW_1.iter().enumerate() {
        assert_exact("uniform sample", &uniform.uniform(index), expected);
    }
}

#[test]
fn seeds_golden_best_tracking_matches_the_update_rule() {
    let mut tracker = BestTracker::new(2, 1, 2).expect("two problems of one 2-dof action");
    assert_eq!(
        tracker.costs(),
        [INITIAL_BEST_COST, INITIAL_BEST_COST].as_slice()
    );
    let thresholds = BestThresholds::default();
    let costs = [5.0f32, 4.0, 4.0, 3.9, 3.0];
    let expected_best = [5.0f32, 4.0, 4.0, 3.9, 3.0];
    let expected_iteration = [1u32, 2, 2, 4, 5];
    for (step, cost) in costs.iter().enumerate() {
        let improved = tracker
            .update(0, *cost, &[*cost, -*cost], &thresholds, 2)
            .expect("a finite cost updates");
        assert_eq!(
            improved,
            step != 2,
            "step {step} acceptance must match the strict improvement rule"
        );
        assert_eq!(
            tracker.costs()[0],
            expected_best[step],
            "step {step} best cost"
        );
        assert_eq!(
            tracker.iterations()[0],
            expected_iteration[step],
            "step {step} best iteration"
        );
        assert_eq!(tracker.current_iterations()[0], step as u32 + 1);
        assert!(
            !tracker.converged()[0],
            "step {step} cannot have converged yet"
        );
    }
    assert_eq!(tracker.action(0), [3.0, -3.0].as_slice());

    let improved = tracker
        .update(0, 2.0, &[2.0, -2.0], &thresholds, 0)
        .expect("a lower cost updates");
    assert!(improved);
    assert_eq!(tracker.costs()[0], 2.0);
    assert_eq!(tracker.iterations()[0], 6);
    assert!(tracker.converged()[0], "6 + 0 <= 6 converges immediately");
    assert!(
        !tracker.check_convergence(0.5).expect("ratio 0.5 is valid"),
        "one of two converged is not strictly more than 1.0"
    );
    assert!(tracker.check_convergence(0.4).expect("ratio 0.4 is valid"));

    tracker.clear();
    assert_eq!(tracker.costs()[0], CLEARED_BEST_COST);
    assert_eq!(tracker.costs()[1], CLEARED_BEST_COST);
    assert_eq!(tracker.iterations()[0], 0);
    assert!(!tracker.converged()[0]);
    assert!(
        tracker
            .update(0, 4.0, &[4.0, -4.0], &thresholds, 0)
            .expect("a cleared problem accepts any finite cost")
    );
    assert_eq!(tracker.costs()[0], 4.0);

    let mut masked = BestTracker::new(2, 1, 2).expect("two problems of one 2-dof action");
    masked
        .update(0, 4.0, &[4.0, -4.0], &thresholds, 0)
        .expect("problem zero has a best cost");
    masked
        .clear_masked(&[true, false])
        .expect("the mask covers both problems");
    assert_eq!(masked.costs()[0], CLEARED_BEST_COST);
    assert_eq!(masked.costs()[1], INITIAL_BEST_COST);

    let blocked = BestThresholds {
        cost_delta: 0.5,
        cost_relative: 0.0,
    };
    let mut tracker = BestTracker::new(2, 1, 2).expect("two problems of one 2-dof action");
    tracker
        .update(0, 5.0, &[5.0, -5.0], &BestThresholds::default(), 0)
        .expect("the baseline cost is accepted");
    assert!(
        !tracker
            .update(0, 4.9, &[4.9, -4.9], &blocked, 0)
            .expect("the small improvement is evaluated"),
        "a 0.1 decrease is below the 0.5 threshold"
    );
    assert_eq!(tracker.costs()[0], 5.0);
    assert_eq!(tracker.action(0), [5.0, -5.0].as_slice());

    let error = tracker
        .update(0, f32::NAN, &[0.0, 0.0], &BestThresholds::default(), 0)
        .expect_err("a NaN cost is not assignable to a best solution");
    assert!(matches!(
        error,
        OptimError::NonFinite {
            field: "best tracker cost",
            ..
        }
    ));
    assert!(matches!(
        tracker.update(0, 1.0, &[0.0], &BestThresholds::default(), 0),
        Err(OptimError::Shape { .. })
    ));
    assert!(matches!(
        tracker.check_convergence(1.5),
        Err(OptimError::Config { .. })
    ));
    assert!(matches!(
        masked.clear_masked(&[true]),
        Err(OptimError::Shape { .. })
    ));
}

#[test]
fn seeds_golden_action_bounds_expand_horizon_and_step_limits() {
    let mut bounds =
        ActionBounds::new(vec![-1.0, 0.0], vec![1.0, 2.0], 2, 0.5).expect("the bounds are valid");
    assert_eq!(bounds.horizon_lows(), [-1.0, 0.0, -1.0, 0.0].as_slice());
    assert_eq!(bounds.horizon_highs(), [1.0, 2.0, 1.0, 2.0].as_slice());
    assert_eq!(bounds.step_max(), [1.0, 1.0].as_slice());
    assert_eq!(bounds.horizon_step_max(), [1.0, 1.0, 1.0, 1.0].as_slice());
    assert!(bounds.step_scaling_enabled());

    bounds
        .refresh(vec![-9.0, -9.0], vec![9.0, 9.0], 2)
        .expect("an unchanged horizon is a no-op");
    assert_eq!(
        bounds.lows(),
        [-1.0, 0.0].as_slice(),
        "the cached bounds survive"
    );

    bounds
        .refresh(vec![-2.0, -3.0], vec![2.0, 3.0], 3)
        .expect("a new horizon recomputes");
    assert_eq!(
        bounds.horizon_lows(),
        [-2.0, -3.0, -2.0, -3.0, -2.0, -3.0].as_slice()
    );
    assert_eq!(bounds.step_max(), [2.0, 3.0].as_slice());
    assert_eq!(
        bounds.horizon_step_max(),
        [2.0, 3.0, 2.0, 3.0, 2.0, 3.0].as_slice()
    );

    let mut direction = [8.0f32, 1.0, -6.0, 0.5, 0.0, -1.0];
    bounds
        .scale_step_direction(&mut direction)
        .expect("the direction scales");
    assert_eq!(direction, [2.0, 0.25, -1.5, 0.125, 0.0, -0.25]);

    let unscaled = ActionBounds::new(vec![-1.0], vec![1.0], 1, 1.0).expect("scale 1 is valid");
    assert!(!unscaled.step_scaling_enabled());
    let mut direction = [5.0f32];
    unscaled
        .scale_step_direction(&mut direction)
        .expect("scaling is skipped");
    assert_eq!(direction, [5.0]);

    assert!(matches!(
        ActionBounds::new(vec![-1.0], vec![1.0], 1, 0.0),
        Err(OptimError::Config { .. })
    ));
    assert!(matches!(
        ActionBounds::new(vec![-1.0], vec![1.0], 0, 0.5),
        Err(OptimError::Budget { .. })
    ));
    assert!(matches!(
        ActionBounds::new(vec![-1.0, 0.0], vec![1.0], 1, 0.5),
        Err(OptimError::Shape { .. })
    ));
}

#[derive(Debug, Clone, PartialEq)]
enum Event {
    Reinitialize(Vec<f32>),
    Optimize(Vec<f32>),
}

#[derive(Clone, Copy)]
enum Behavior {
    Transform { scale: f32, shift: f32 },
    Fixed { cost: f32, feasible: bool },
    Fail,
}

struct TestStage {
    name: &'static str,
    layout: ActionLayout,
    budget: StageBudget,
    enabled: bool,
    iterations: usize,
    behavior: Behavior,
    fail_below: Option<f32>,
    log: Option<Arc<Mutex<Vec<Event>>>>,
}

impl TestStage {
    fn new(name: &'static str, behavior: Behavior) -> Self {
        Self {
            name,
            layout: ActionLayout::new(1, 2).expect("the fixture layout is valid"),
            budget: StageBudget::new(5, 5).expect("the fixture budget is valid"),
            enabled: true,
            iterations: 3,
            behavior,
            fail_below: None,
            log: None,
        }
    }

    fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }

    fn failing_below(mut self, threshold: f32) -> Self {
        self.fail_below = Some(threshold);
        self
    }

    fn with_log(mut self, log: Arc<Mutex<Vec<Event>>>) -> Self {
        self.log = Some(log);
        self
    }

    fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    fn with_budget(mut self, budget: StageBudget) -> Self {
        self.budget = budget;
        self
    }

    fn record(&self, event: Event) {
        if let Some(log) = &self.log {
            log.lock()
                .expect("the log lock is not poisoned")
                .push(event);
        }
    }
}

impl OptimizeStage for TestStage {
    fn name(&self) -> &'static str {
        self.name
    }

    fn layout(&self) -> ActionLayout {
        self.layout
    }

    fn budget(&self) -> StageBudget {
        self.budget
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn reinitialize(&mut self, action: &[f32]) -> Result<(), OptimError> {
        self.record(Event::Reinitialize(action.to_vec()));
        Ok(())
    }

    fn optimize(&mut self, seed: &[f32]) -> Result<StageOutcome, OptimError> {
        self.record(Event::Optimize(seed.to_vec()));
        if let Some(threshold) = self.fail_below
            && seed[0] < threshold
        {
            return Err(OptimError::Numerical {
                what: "scripted seed failure",
            });
        }
        match self.behavior {
            Behavior::Transform { scale, shift } => {
                let action: Vec<f32> = seed.iter().map(|value| value * scale + shift).collect();
                let cost = action.iter().map(|value| value.abs()).sum();
                Ok(StageOutcome {
                    action,
                    cost,
                    iterations: self.iterations,
                    converged: true,
                    feasible: true,
                })
            }
            Behavior::Fixed { cost, feasible } => Ok(StageOutcome {
                action: seed.to_vec(),
                cost,
                iterations: self.iterations,
                converged: true,
                feasible,
            }),
            Behavior::Fail => Err(OptimError::Numerical {
                what: "scripted stage failure",
            }),
        }
    }
}

fn boxed(stage: TestStage) -> Box<dyn OptimizeStage> {
    Box::new(stage)
}

#[test]
fn seeds_golden_multistage_pipes_stages_and_reports() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let stages: Vec<Box<dyn OptimizeStage>> = vec![
        boxed(
            TestStage::new(
                "coarse",
                Behavior::Transform {
                    scale: 0.5,
                    shift: 0.0,
                },
            )
            .with_log(Arc::clone(&log)),
        ),
        boxed(
            TestStage::new(
                "unused",
                Behavior::Transform {
                    scale: 9.0,
                    shift: 0.0,
                },
            )
            .disabled()
            .with_log(Arc::clone(&log)),
        ),
        boxed(
            TestStage::new(
                "fine",
                Behavior::Transform {
                    scale: 1.0,
                    shift: 1.0,
                },
            )
            .with_log(Arc::clone(&log)),
        ),
    ];
    let mut optimizer = MultiStageOptimizer::new(stages).expect("the stage list is valid");
    assert_eq!(optimizer.stage_names(), vec!["coarse", "unused", "fine"]);
    assert_eq!(optimizer.enabled_stage_count(), 2);

    let outcome = optimizer.optimize(&[1.0, 2.0]).expect("the pipeline runs");
    assert_eq!(outcome.action, vec![1.5, 2.0]);
    assert_eq!(outcome.cost, Some(3.5));
    assert!(outcome.feasible);
    assert_eq!(outcome.stages.len(), 3);
    assert_eq!(outcome.stages[0].name, "coarse");
    assert!(!outcome.stages[0].skipped);
    assert_eq!(outcome.stages[0].iterations, 3);
    assert_eq!(outcome.stages[0].cost, Some(1.5));
    assert!(outcome.stages[1].skipped);
    assert_eq!(outcome.stages[1].cost, None);
    assert_eq!(outcome.stages[2].name, "fine");
    assert_eq!(outcome.stages[2].cost, Some(3.5));

    let events = log.lock().expect("the log lock is not poisoned").clone();
    assert_eq!(
        events,
        vec![
            Event::Optimize(vec![1.0, 2.0]),
            Event::Reinitialize(vec![0.5, 1.0]),
            Event::Optimize(vec![0.5, 1.0]),
        ]
    );

    let error = optimizer
        .optimize(&[1.0, 2.0, 3.0])
        .expect_err("a three-value seed cannot seed a two-value action");
    assert!(matches!(error, OptimError::Shape { .. }));

    log.lock().expect("the log lock is not poisoned").clear();
    let tied = optimizer
        .optimize_seeds(&[vec![1.0f32, 2.0], vec![2.0, 1.0]])
        .expect("both tied seeds are feasible");
    assert_eq!(tied.failed, 0);
    assert_eq!(tied.best_seed, 0, "equal costs keep the earliest seed");
    assert_eq!(tied.attempts[0].cost, Some(3.5));
    assert_eq!(tied.attempts[1].cost, Some(3.5));
    let resets: Vec<Vec<f32>> = log
        .lock()
        .expect("the log lock is not poisoned")
        .iter()
        .filter_map(|event| match event {
            Event::Reinitialize(action) => Some(action.clone()),
            Event::Optimize(_) => None,
        })
        .collect();
    assert_eq!(
        resets,
        vec![
            vec![1.0, 2.0],
            vec![0.5, 1.0],
            vec![2.0, 1.0],
            vec![1.0, 0.5],
        ],
        "each seed restarts both stages from that seed's own iterate"
    );

    let later = optimizer
        .optimize_seeds(&[vec![3.0f32, 4.0], vec![1.0, 2.0]])
        .expect("both seeds are feasible");
    assert_eq!(later.best_seed, 1, "the lower-cost later seed is selected");
    assert_eq!(later.outcome.cost, Some(3.5));
}

#[test]
fn seeds_golden_invalid_stage_budget_returns_typed_error() {
    match StageBudget::new(0, 25) {
        Err(OptimError::Budget { field, value, .. }) => {
            assert_eq!(field, "stage num_iters");
            assert_eq!(value, 0);
        }
        other => panic!("expected Budget for a zero stage budget, got {other:?}"),
    }
    match OuterIterations::new(0) {
        Err(OptimError::Budget { field, .. }) => assert_eq!(field, "outer_iterations"),
        other => panic!("expected Budget for zero outer iterations, got {other:?}"),
    }
    assert_eq!(OuterIterations::default().get(), 2);
    assert_eq!(
        OuterIterations::default_for(SolveKind::PoseWaypoints).get(),
        4
    );

    let pose = SolveBudget::for_kind(SolveKind::Pose);
    assert_eq!(pose.outer_iterations().get(), 2);
    assert_eq!(pose.max_iters(), 100);
    assert_eq!(pose.check_interval(), 50);
    assert_eq!(pose.finetune_iters(), 25);
    assert_eq!(pose.steps_per_pass(), 50);
    let waypoints = SolveBudget::for_kind(SolveKind::PoseWaypoints);
    assert_eq!(waypoints.outer_iterations().get(), 4);
    assert_eq!(waypoints.max_iters(), 200);
    assert_eq!(waypoints.steps_per_pass(), 50);

    assert!(matches!(
        SolveBudget::new(OuterIterations::default(), 100, 50, 0),
        Err(OptimError::Budget {
            field: "finetune_iters",
            ..
        })
    ));
    assert!(matches!(
        SolveBudget::new(OuterIterations::default(), 10, 20, 5),
        Err(OptimError::Budget {
            field: "check_interval",
            ..
        })
    ));
    assert_eq!(StageBudget::default().outer_iters(), 4);
    assert_eq!(
        StageBudget::new(100, 25)
            .expect("a 100/25 budget is valid")
            .outer_iters(),
        4
    );

    let broken_stage = TestStage::new(
        "broken",
        Behavior::Fixed {
            cost: 1.0,
            feasible: true,
        },
    )
    .with_budget(StageBudget {
        num_iters: 5,
        inner_iters: 0,
    });
    match MultiStageOptimizer::new(vec![boxed(broken_stage)]) {
        Err(OptimError::Budget { field, .. }) => assert_eq!(field, "stage inner_iters"),
        other => panic!("expected Budget for an invalid stage budget, got {other:?}"),
    }

    let overrunning = TestStage::new(
        "overrunning",
        Behavior::Fixed {
            cost: 1.0,
            feasible: true,
        },
    )
    .with_budget(StageBudget::new(2, 2).expect("a 2/2 budget is valid"))
    .with_iterations(3);
    let mut optimizer =
        MultiStageOptimizer::new(vec![boxed(overrunning)]).expect("the stage list is valid");
    match optimizer.optimize(&[0.0, 0.0]) {
        Err(OptimError::Budget { field, value, .. }) => {
            assert_eq!(field, "stage iterations");
            assert_eq!(value, 3);
        }
        other => panic!("expected Budget for an overrun, got {other:?}"),
    }

    assert!(matches!(
        MultiStageOptimizer::new(Vec::<Box<dyn OptimizeStage>>::new()),
        Err(OptimError::Config {
            field: "multi-stage stages",
            ..
        })
    ));
}

#[test]
fn seeds_golden_all_seeds_fail_returns_no_solution() {
    let mut failing =
        MultiStageOptimizer::new(vec![boxed(TestStage::new("failing", Behavior::Fail))])
            .expect("the stage list is valid");
    let seeds = vec![vec![0.0f32, 0.0], vec![1.0, 1.0], vec![2.0, 2.0]];
    match failing.optimize_seeds(&seeds) {
        Err(OptimError::NoSolution { attempted }) => assert_eq!(attempted, 3),
        other => panic!("expected NoSolution, got {other:?}"),
    }

    let mut infeasible = MultiStageOptimizer::new(vec![boxed(TestStage::new(
        "infeasible",
        Behavior::Fixed {
            cost: 1.0,
            feasible: false,
        },
    ))])
    .expect("the stage list is valid");
    match infeasible.optimize_seeds(&seeds) {
        Err(OptimError::NoSolution { attempted }) => assert_eq!(attempted, 3),
        other => panic!("expected NoSolution for infeasible seeds, got {other:?}"),
    }
    match infeasible.optimize_seeds::<Vec<f32>>(&[]) {
        Err(OptimError::NoSolution { attempted }) => assert_eq!(attempted, 0),
        other => panic!("expected NoSolution for no seeds, got {other:?}"),
    }

    let mut mixed = MultiStageOptimizer::new(vec![boxed(
        TestStage::new(
            "mixed",
            Behavior::Fixed {
                cost: 2.0,
                feasible: true,
            },
        )
        .failing_below(1.0),
    )])
    .expect("the stage list is valid");
    let seeded = mixed
        .optimize_seeds(&[vec![0.0f32, 0.0], vec![1.0, 1.0]])
        .expect("the feasible seed is returned");
    assert_eq!(seeded.best_seed, 1);
    assert_eq!(seeded.failed, 1);
    assert!(seeded.attempts[0].error.is_some());
    assert_eq!(seeded.outcome.action, vec![1.0, 1.0]);
}

fn goal_poses(link: &str, goal_positions: &[[f32; 3]]) -> GoalToolPose {
    let rows = goal_positions.len();
    let mut position = Vec::with_capacity(rows * 3);
    let mut quaternion = Vec::with_capacity(rows * 4);
    for point in goal_positions {
        position.extend_from_slice(point);
        quaternion.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    }
    let pose = Pose::new(
        Tensor::new(&[rows, 3], position).expect("the fixture position shape is valid"),
        Tensor::new(&[rows, 4], quaternion).expect("the fixture quaternion shape is valid"),
    )
    .expect("the fixture pose is valid");
    GoalToolPose::from_poses(&[(link.to_owned(), pose)], rows).expect("the goal fixture is valid")
}

#[test]
fn seeds_golden_goal_manager_reuses_and_validates() {
    let mut manager = GoalManager::new();
    assert!(matches!(
        manager.goal_buffer(),
        Err(OptimError::GoalState { .. })
    ));
    assert_eq!(manager.get_batch_size(), 0);
    assert!(manager.batch_helper().is_empty());

    let poses = goal_poses("tool", &[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]);
    let spec = SolveSpec::new(1, 1)
        .expect("a single-problem spec is valid")
        .with_seeds(4)
        .expect("four seeds are valid")
        .with_goal_poses(&poses)
        .expect("the pose batch matches");
    let goal_state = GoalState::from_position(vec![0.0; 7]);
    let seed_goal_state = GoalState::from_position(vec![0.0; 7]).with_dt(vec![0.1]);
    let current_state = GoalState::from_position(vec![0.5; 7]).with_dt(vec![0.1]);
    let buffer = manager
        .create_goal_buffer(
            spec,
            GoalInputs {
                goal_tool_poses: Some(poses.clone()),
                current_js: Some(current_state.clone()),
                seed_goal_js: Some(seed_goal_state),
                goal_js: Some(goal_state.clone()),
                ..GoalInputs::default()
            },
        )
        .expect("the goal buffer allocates");
    assert_eq!(buffer.goal_tool_poses.as_ref(), Some(&poses));
    assert_eq!(buffer.current_state_dt, Some(vec![0.1]));
    assert_eq!(manager.get_batch_size(), 1);
    assert_eq!(manager.get_ik_batch_size(), 4);
    assert_eq!(manager.batch_helper(), &[0]);

    manager
        .update_current_state(GoalState::from_position(vec![0.25; 7]))
        .expect("the current state updates in place");
    assert_eq!(
        manager
            .goal_buffer()
            .expect("the buffer exists")
            .current_js
            .as_ref()
            .map(|state| state.position.clone()),
        Some(vec![0.25; 7])
    );
    assert!(matches!(
        manager.update_current_state(GoalState::from_position(vec![0.0; 3])),
        Err(OptimError::GoalState { .. })
    ));
    manager
        .update_goal_state(GoalState::from_position(vec![0.75; 7]))
        .expect("the goal state updates in place");
    assert_eq!(
        manager
            .goal_buffer()
            .expect("the buffer exists")
            .goal_js
            .as_ref()
            .map(|state| state.position.clone()),
        Some(vec![0.75; 7])
    );

    manager
        .update_seed_goal_dt(&[0.2])
        .expect("the seed goal dt updates");
    assert_eq!(
        manager
            .goal_buffer()
            .expect("the buffer exists")
            .seed_goal_js
            .as_ref()
            .and_then(|state| state.dt.clone()),
        Some(vec![0.2])
    );
    assert!(matches!(
        manager.update_seed_goal_dt(&[0.2, 0.3]),
        Err(OptimError::Shape { .. })
    ));

    let smaller = goal_poses("tool", &[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]);
    let smaller_spec = SolveSpec::new(1, 1)
        .expect("a single-problem spec is valid")
        .with_seeds(4)
        .expect("four seeds are valid")
        .with_goal_poses(&smaller)
        .expect("the pose batch matches");
    let (buffer, reallocated) = manager
        .update_goal_buffer(
            smaller_spec,
            GoalInputs {
                goal_tool_poses: Some(smaller),
                ..GoalInputs::default()
            },
        )
        .expect("shrinking the goal set reuses the buffer");
    assert!(!reallocated);
    let padded = buffer
        .goal_tool_poses
        .as_ref()
        .expect("the poses stay allocated");
    assert_eq!(padded.num_goalset(), 3);
    assert_eq!(
        padded.position().data(),
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0].as_slice()
    );
    assert_eq!(
        buffer
            .current_js
            .as_ref()
            .map(|state| state.position.clone()),
        Some(vec![0.25; 7])
    );
    assert_eq!(
        buffer
            .seed_goal_js
            .as_ref()
            .and_then(|state| state.dt.clone()),
        Some(vec![0.2]),
        "padding leaves the other goal slots untouched"
    );

    let larger = goal_poses(
        "tool",
        &[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    );
    let larger_spec = SolveSpec::new(1, 1)
        .expect("a single-problem spec is valid")
        .with_seeds(4)
        .expect("four seeds are valid")
        .with_goal_poses(&larger)
        .expect("the pose batch matches");
    let (buffer, reallocated) = manager
        .update_goal_buffer(larger_spec, GoalInputs::from_poses(larger))
        .expect("a larger goal set reallocates");
    assert!(reallocated);
    assert_eq!(
        buffer
            .goal_tool_poses
            .as_ref()
            .map(GoalToolPose::num_goalset),
        Some(4)
    );
    assert!(matches!(
        manager.update_seed_goal_dt(&[0.2]),
        Err(OptimError::GoalState { .. })
    ));

    let missing_seeds = SolveSpec::new(1, 1).expect("a spec is valid");
    assert!(matches!(
        GoalManager::new().create_goal_buffer(
            missing_seeds,
            GoalInputs::from_poses(goal_poses("tool", &[[0.0, 0.0, 0.0]])),
        ),
        Err(OptimError::GoalState { .. })
    ));
    let two_problem_spec = SolveSpec::new(2, 1)
        .expect("a two-problem spec is valid")
        .with_seeds(1)
        .expect("one seed is valid");
    assert!(matches!(
        GoalManager::new().create_goal_buffer(
            two_problem_spec,
            GoalInputs::from_poses(goal_poses("tool", &[[0.0, 0.0, 0.0]])),
        ),
        Err(OptimError::Shape { .. })
    ));
    assert!(matches!(
        manager.update_goal_tool_poses(goal_poses("other", &[[0.0, 0.0, 0.0]])),
        Err(OptimError::GoalState { .. })
    ));
}
