// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inverse-kinematics solver configuration.

use crate::error::IkError;

/// Fixed policy and workspace limits of one [`crate::IkSolver`].
///
/// Defaults follow `IKSolverCfg.create`, the seed solver, and the
/// `ik/lbfgs_ik.yml` / `metrics_base.yml` weights: pose weights
/// `[10000, 500]` for the collision-aware stage, `[1, 1]` for the seed stage,
/// collision weights `5000`, rank weights `1 / tolerance`, and
/// `cspace_rank_weight = 0.001`. Python's `cspace_rank_weight=1.0` is applied
/// to a per-joint weight vector of 0.001, so this scalar already carries the
/// effective weight of the squared c-space distance.
#[derive(Clone, Debug, PartialEq)]
pub struct IkSolverCfg {
    /// Maximum number of problems solved in one call.
    pub max_batch_size: usize,
    /// Maximum number of goal sets per problem.
    pub max_goalset: usize,
    /// Seeds evaluated per problem before the collision-aware stage.
    pub num_seeds: usize,
    /// Position tolerance in meters used to mark a solution successful.
    pub position_tolerance: f32,
    /// Orientation tolerance in radians used to mark a solution successful.
    pub orientation_tolerance: f32,
    /// Terminal `[position, rotation]` weight of the collision-aware pose cost.
    pub pose_weight: [f32; 2],
    /// Terminal `[position, rotation]` weight of the seed pose cost.
    pub seed_pose_weight: [f32; 2],
    /// Weight of the joint-limit residual in both stages.
    pub joint_limit_weight: f32,
    /// Joint-limit margin in radians kept as a margin by the seed stage.
    pub joint_limit_margin: f32,
    /// Position-error weight used to rank solutions per problem.
    pub position_rank_weight: f32,
    /// Orientation-error weight used to rank solutions per problem.
    pub orientation_rank_weight: f32,
    /// Distance-from-current weight used to rank solutions per problem.
    pub cspace_rank_weight: f32,
    /// Weight of the robot-vs-scene collision cost.
    pub scene_collision_weight: f32,
    /// Weight of the robot self-collision cost.
    pub self_collision_weight: f32,
    /// Distance band over which the collision costs activate.
    pub collision_activation_distance: f32,
    /// Whether robot self-collision is evaluated.
    pub self_collision_check: bool,
    /// Whether a converged seed stage can return without the collision-aware stage.
    pub exit_early: bool,
    /// Fraction of problems that must have a solution before the seed stage returns.
    pub exit_early_batch_success_threshold: f32,
    /// Whether success requires pose convergence as well as feasibility.
    pub success_requires_convergence: bool,
    /// Levenberg-Marquardt iterations per seed.
    pub lm_iterations: usize,
    /// L-BFGS iterations per seed in the collision-aware stage.
    pub lbfgs_iterations: usize,
    /// Seed of the deterministic sampler.
    pub random_seed: u64,
}

impl Default for IkSolverCfg {
    fn default() -> Self {
        Self {
            max_batch_size: 1,
            max_goalset: 1,
            num_seeds: 32,
            position_tolerance: 0.005,
            orientation_tolerance: 0.05,
            pose_weight: [10_000.0, 500.0],
            seed_pose_weight: [1.0, 1.0],
            joint_limit_weight: 1.0,
            joint_limit_margin: 0.001,
            position_rank_weight: 200.0,
            orientation_rank_weight: 20.0,
            cspace_rank_weight: 0.001,
            scene_collision_weight: 5000.0,
            self_collision_weight: 5000.0,
            collision_activation_distance: 0.0,
            self_collision_check: true,
            exit_early: true,
            exit_early_batch_success_threshold: 1.0,
            success_requires_convergence: true,
            lm_iterations: 16,
            lbfgs_iterations: 30,
            random_seed: 123,
        }
    }
}

impl IkSolverCfg {
    /// Validate every field before a solver is constructed.
    ///
    /// # Errors
    ///
    /// Returns [`IkError::InvalidConfig`] for a zero count, a negative or
    /// non-finite weight, a tolerance that is not positive, a joint-limit
    /// margin outside `[0, 0.5)`, or a success threshold outside `(0, 1]`.
    pub fn validate(&self) -> Result<(), IkError> {
        for (field, value) in [
            ("max_batch_size", self.max_batch_size as f32),
            ("max_goalset", self.max_goalset as f32),
            ("num_seeds", self.num_seeds as f32),
            ("lm_iterations", self.lm_iterations as f32),
            ("lbfgs_iterations", self.lbfgs_iterations as f32),
        ] {
            if value < 1.0 {
                return Err(IkError::InvalidConfig {
                    field,
                    requirement: "at least 1",
                    value,
                });
            }
        }
        for (field, value) in [
            ("position_tolerance", self.position_tolerance),
            ("orientation_tolerance", self.orientation_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(IkError::InvalidConfig {
                    field,
                    requirement: "positive and finite",
                    value,
                });
            }
        }
        for (field, values) in [
            ("pose_weight", self.pose_weight),
            ("seed_pose_weight", self.seed_pose_weight),
            (
                "rank_weight",
                [self.position_rank_weight, self.orientation_rank_weight],
            ),
            (
                "collision_weight",
                [self.scene_collision_weight, self.self_collision_weight],
            ),
        ] {
            for value in values {
                if !value.is_finite() || value < 0.0 {
                    return Err(IkError::InvalidConfig {
                        field,
                        requirement: "finite and nonnegative",
                        value,
                    });
                }
            }
        }
        for (field, value) in [
            ("joint_limit_weight", self.joint_limit_weight),
            ("cspace_rank_weight", self.cspace_rank_weight),
            (
                "collision_activation_distance",
                self.collision_activation_distance,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(IkError::InvalidConfig {
                    field,
                    requirement: "finite and nonnegative",
                    value,
                });
            }
        }
        if !self.joint_limit_margin.is_finite()
            || self.joint_limit_margin < 0.0
            || self.joint_limit_margin >= 0.5
        {
            return Err(IkError::InvalidConfig {
                field: "joint_limit_margin",
                requirement: "in [0, 0.5)",
                value: self.joint_limit_margin,
            });
        }
        if !self.exit_early_batch_success_threshold.is_finite()
            || self.exit_early_batch_success_threshold <= 0.0
            || self.exit_early_batch_success_threshold > 1.0
        {
            return Err(IkError::InvalidConfig {
                field: "exit_early_batch_success_threshold",
                requirement: "in (0, 1]",
                value: self.exit_early_batch_success_threshold,
            });
        }
        Ok(())
    }
}
