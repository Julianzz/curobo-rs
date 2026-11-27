// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_graph::{
    BidirectionalRrt, EdgeValidator, GraphError, GraphPath, GraphPlannerConfig, HaltonSchedule,
    PlannerStatus, PrmPlanner, validate_path,
};

const LOWER: [f32; 7] = [
    -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973,
];
const UPPER: [f32; 7] = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973];
const START: [f32; 7] = [-1.2, -0.8, 0.0, -2.0, 0.0, 1.0, 0.0];
const GOAL: [f32; 7] = [1.2, -0.8, 0.0, -2.0, 0.0, 1.0, 0.0];

type Box = ([f32; 7], [f32; 7]);

#[derive(Clone, Debug)]
struct Corridor {
    blocks: Vec<Box>,
}

impl Corridor {
    fn open() -> Self {
        let mut lower = LOWER;
        let mut upper = UPPER;
        lower[0] = -0.65;
        upper[0] = 0.65;
        upper[1] = 0.20;
        let low_opening = (lower, upper);

        let mut lower = LOWER;
        let mut upper = UPPER;
        lower[0] = -0.65;
        upper[0] = 0.65;
        lower[1] = 1.25;
        let high_opening = (lower, upper);

        Self {
            blocks: vec![low_opening, high_opening],
        }
    }

    fn closed() -> Self {
        let mut lower = LOWER;
        let mut upper = UPPER;
        lower[0] = -0.65;
        upper[0] = 0.65;
        Self {
            blocks: vec![(lower, upper)],
        }
    }

    fn in_bounds(state: &[f32]) -> bool {
        state.len() == 7
            && state
                .iter()
                .zip(LOWER)
                .zip(UPPER)
                .all(|((value, low), high)| value.is_finite() && *value >= low && *value <= high)
    }

    fn inside(state: &[f32], block: &Box) -> bool {
        state
            .iter()
            .zip(block.0)
            .zip(block.1)
            .all(|((value, low), high)| *value >= low && *value <= high)
    }

    fn segment_hits_box(from: &[f32], to: &[f32], block: &Box) -> bool {
        let mut earliest = 0.0f32;
        let mut latest = 1.0f32;
        for (((start, end), low), high) in from.iter().zip(to).zip(block.0).zip(block.1) {
            let delta = end - start;
            if delta == 0.0 {
                if *start < low || *start > high {
                    return false;
                }
                continue;
            }
            let first = (low - start) / delta;
            let second = (high - start) / delta;
            earliest = earliest.max(first.min(second));
            latest = latest.min(first.max(second));
            if earliest > latest {
                return false;
            }
        }
        true
    }
}

impl EdgeValidator for Corridor {
    fn state_valid(&self, state: &[f32]) -> bool {
        Self::in_bounds(state) && !self.blocks.iter().any(|block| Self::inside(state, block))
    }

    fn edge_valid(&self, from: &[f32], to: &[f32]) -> bool {
        self.state_valid(from)
            && self.state_valid(to)
            && !self
                .blocks
                .iter()
                .any(|block| Self::segment_hits_box(from, to, block))
    }
}

fn config() -> GraphPlannerConfig {
    GraphPlannerConfig {
        num_dof: 7,
        lower: LOWER.to_vec(),
        upper: UPPER.to_vec(),
        distance_weight: vec![1.0; 7],
        samples_per_iteration: 24,
        max_iterations: 32,
        max_nodes_per_tree: 1024,
        max_batched_lanes: 128,
        cspace_resolution: 0.02,
        fixed_steer_steps: 64,
        max_extension_distance: (64.0 - 2.0) * 0.02,
        similarity_threshold: 0.005,
        sampler_seed: 0,
        shortcut_path: true,
        shortcut_path_capacity: 16,
        max_path_nodes: 68,
        prm_samples: 256,
        prm_connection_radius: 0.8,
        prm_max_neighbors: 12,
    }
}

fn assert_exact_path(validator: &Corridor, path: &GraphPath) {
    validate_path(validator, &path.waypoints).expect("planner must return exact feasible edges");
    assert!(path.waypoints.len() >= 2);
}

#[test]
fn rrt_bidirectional_path_starts_at_start_and_ends_at_goal() {
    // The two trees are rooted at opposite query endpoints. A path assembled
    // without reversing the passive half can contain the connecting edge in
    // the wrong order, so pin both endpoints across several connection orders.
    for seed in [0u64, 1, 17, 23, 451] {
        let planner = BidirectionalRrt::with_seed(config(), seed).expect("valid seed");
        let corridor = Corridor::open();
        let result = planner
            .find_path(&START, &GOAL, &corridor)
            .expect("valid query");
        let path = result.path.expect("a successful query has a path");
        assert_eq!(
            path.waypoints.first(),
            Some(&START.to_vec()),
            "seed {seed}: path must begin at the query start"
        );
        assert_eq!(
            path.waypoints.last(),
            Some(&GOAL.to_vec()),
            "seed {seed}: path must end at the query goal"
        );
        assert_exact_path(&corridor, &path);
    }
}

#[test]
fn rrt_golden_franka_path_succeeds_with_edge_count() {
    let planner = BidirectionalRrt::with_seed(config(), 0).expect("valid Franka profile");
    let corridor = Corridor::open();
    let result = planner
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query");
    assert_eq!(result.status, PlannerStatus::Success);
    let path = result.path.as_ref().expect("successful query has a path");
    assert_exact_path(&corridor, path);
    // Both trees contribute a node before the connecting edge: start -> node,
    // node -> node, node -> goal. The old two-edge path skipped the reversed
    // goal-tree chain and did not actually end at the query goal.
    assert_eq!(path.edge_count(), 3);
}

#[test]
fn rrt_milestones_are_seed_replayable_with_positive_edge_count() {
    let first = BidirectionalRrt::with_seed(config(), 23).expect("valid seed");
    let second = BidirectionalRrt::with_seed(config(), 23).expect("valid seed");
    let corridor = Corridor::open();
    assert!(first.milestones().is_empty());
    assert_eq!(first.edge_count(), 0);

    let first_result = first
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query");
    let second_result = second
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query");
    assert_eq!(first_result.status, PlannerStatus::Success);
    assert_eq!(second_result.status, PlannerStatus::Success);

    let milestones = first.milestones();
    assert!(
        milestones.len() > 2,
        "both trees must grow before connecting"
    );
    assert_eq!(milestones, second.milestones());
    let edges = first.edge_count();
    assert!(edges > 0);
    assert_eq!(edges, second.edge_count());
    assert_eq!(edges, milestones.len() - 2);
}

#[test]
fn rrt_blocked_corridor_returns_no_path() {
    let planner = BidirectionalRrt::new(config()).expect("valid Franka profile");
    let corridor = Corridor::closed();
    let result = planner
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query");
    assert_eq!(result.status, PlannerStatus::NoPath);
    assert!(result.path.is_none());
}

#[test]
fn rrt_same_seed_twice_yields_identical_paths() {
    let first = BidirectionalRrt::with_seed(config(), 17).expect("valid seed");
    let second = BidirectionalRrt::with_seed(config(), 17).expect("valid seed");
    let corridor = Corridor::open();
    let first_path = first
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query")
        .path
        .expect("path exists");
    let second_path = second
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query")
        .path
        .expect("path exists");
    assert_eq!(first_path, second_path);
}

#[test]
fn rrt_batched_lane_limit_is_exact() {
    let mut limited = config();
    limited.max_batched_lanes = 2;
    let planner = BidirectionalRrt::new(limited).expect("valid limited profile");
    let corridor = Corridor::open();
    let starts = [START.to_vec(), START.to_vec(), START.to_vec()];
    let goals = [GOAL.to_vec(), GOAL.to_vec(), GOAL.to_vec()];
    let error = planner
        .find_path_batched(&starts, &goals, &corridor, None)
        .expect_err("three lanes exceed the configured limit");
    assert_eq!(
        error,
        GraphError::LaneLimit {
            requested: 3,
            limit: 2
        }
    );

    let masked = planner
        .find_path_batched(&starts[..2], &goals[..2], &corridor, Some(&[true, false]))
        .expect("two lanes fit the limit");
    assert_eq!(masked.results[1].status, PlannerStatus::Skipped);
    assert_eq!(masked.success_count(), 1);
}

#[test]
fn halton_schedule_is_replayable() {
    let profile = config();
    let mut schedule = HaltonSchedule::new(&profile, 19).expect("valid schedule");
    let mut first = vec![0.0f32; 7];
    schedule.next(&mut first).expect("valid output shape");
    schedule.reset();
    let mut replay = vec![0.0f32; 7];
    schedule.next(&mut replay).expect("valid output shape");
    assert_eq!(first, replay);
    assert!(first.iter().all(|value| value.is_finite()));
    assert!(first.iter().zip(LOWER).all(|(value, low)| *value >= low));
    assert!(first.iter().zip(UPPER).all(|(value, high)| *value <= high));
}

fn seeded_roadmap(corridor: &Corridor) -> PrmPlanner {
    let mut roadmap = PrmPlanner::new(config()).expect("valid Franka profile");
    for (joint0, joint1) in [
        (-0.9, -0.3),
        (-0.6, 0.4),
        (-0.3, 0.9),
        (0.3, 0.9),
        (0.6, 0.4),
        (0.9, -0.3),
    ] {
        let mut state = START.to_vec();
        state[0] = joint0;
        state[1] = joint1;
        roadmap
            .add_milestone(&state, corridor)
            .expect("valid milestone");
    }
    assert_eq!(roadmap.milestone_count(), 6);
    roadmap
}

#[test]
fn prm_finds_exact_path() {
    let corridor = Corridor::open();
    let roadmap = seeded_roadmap(&corridor);
    let result = roadmap
        .find_path(&START, &GOAL, &corridor)
        .expect("valid query");
    assert_eq!(result.status, PlannerStatus::Success);
    let path = result.path.as_ref().expect("successful query has a path");
    assert_exact_path(&corridor, path);
}

#[test]
fn prm_find_path_batched_matches_single_query_and_is_replayable() {
    let corridor = Corridor::open();
    let starts = [START.to_vec(), START.to_vec()];
    let goals = [GOAL.to_vec(), GOAL.to_vec()];
    let mask = [true, false];
    let first = seeded_roadmap(&corridor)
        .find_path_batched(&starts, &goals, &corridor, Some(&mask))
        .expect("valid batched query");
    let replay = seeded_roadmap(&corridor)
        .find_path_batched(&starts, &goals, &corridor, Some(&mask))
        .expect("valid batched query");
    assert_eq!(first, replay);
    assert_eq!(first.success_count(), 1);
    assert_eq!(first.results[1].status, PlannerStatus::Skipped);
    let single = seeded_roadmap(&corridor)
        .find_path(&START, &GOAL, &corridor)
        .expect("valid single query");
    assert_eq!(first.results[0], single);
    assert_exact_path(
        &corridor,
        first.results[0].path.as_ref().expect("path exists"),
    );
}

#[test]
fn prm_construct_is_seed_replayable() {
    let profile = config();
    let sample_count = profile.prm_samples;
    let corridor = Corridor::open();
    let mut first = PrmPlanner::new(profile.clone()).expect("valid Franka profile");
    let first_count = first
        .construct(sample_count, &corridor)
        .expect("valid construction");
    let mut replay = PrmPlanner::new(profile).expect("valid Franka profile");
    let replay_count = replay
        .construct(sample_count, &corridor)
        .expect("valid construction");
    assert!(first_count > 0);
    assert_eq!(first_count, replay_count);
}
