// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Result of one inverse-kinematics call.

use curobo_optim::SeedWindow;
use curobo_types::{JointState, Tensor};

use crate::error::IkError;

/// Ranked inverse-kinematics results of one call.
///
/// `solution`, `position_error`, `rotation_error`, and `collision_cost` are
/// `[batch, return_seeds]`-shaped (`solution` adds the joint dimension), one row
/// per returned seed. `success` and `feasible` are row-major
/// `[batch, return_seeds]` flags. `goalset_index` is row-major
/// `[batch, return_seeds, num_links]`, and `seed_index` names the evaluated seed
/// each returned row came from.
///
/// An unreachable target is represented here: every `success` flag of that
/// problem is `false` while its solution rows stay finite and ranked.
#[derive(Clone, Debug)]
pub struct IkResult {
    pub(crate) batch_size: usize,
    pub(crate) return_seeds: usize,
    pub(crate) num_seeds: usize,
    pub(crate) num_links: usize,
    pub(crate) dof: usize,
    pub(crate) joint_names: Vec<String>,
    pub(crate) success: Vec<bool>,
    pub(crate) feasible: Vec<bool>,
    pub(crate) solution: Tensor,
    pub(crate) position_error: Tensor,
    pub(crate) rotation_error: Tensor,
    pub(crate) collision_cost: Tensor,
    pub(crate) goalset_index: Vec<i32>,
    pub(crate) seed_index: Vec<usize>,
    pub(crate) optimized_seeds: Tensor,
    pub(crate) seed_cost: Tensor,
    pub(crate) seed_window: SeedWindow,
    pub(crate) lbfgs_candidates: usize,
}

impl IkResult {
    /// Number of solved problems `B`.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Number of solutions returned per problem `K`.
    pub fn return_seeds(&self) -> usize {
        self.return_seeds
    }

    /// Number of seeds evaluated per problem `S`.
    pub fn num_seeds(&self) -> usize {
        self.num_seeds
    }

    /// Number of controlled tool frames `L`.
    pub fn num_links(&self) -> usize {
        self.num_links
    }

    /// Number of active joints `D`.
    pub fn dof(&self) -> usize {
        self.dof
    }

    /// Row-major `[B, K]` success flags.
    pub fn success(&self) -> &[bool] {
        &self.success
    }

    /// Row-major `[B, K]` feasibility flags: joint limits and collision clearance
    /// without regard to pose convergence.
    pub fn feasible(&self) -> &[bool] {
        &self.feasible
    }

    /// Solutions `[B, K, D]` in `joint_names` order.
    pub fn solution(&self) -> &Tensor {
        &self.solution
    }

    /// Largest per-link position error of each returned row, `[B, K]` in meters.
    pub fn position_error(&self) -> &Tensor {
        &self.position_error
    }

    /// Largest per-link rotation error of each returned row, `[B, K]` in radians.
    pub fn rotation_error(&self) -> &Tensor {
        &self.rotation_error
    }

    /// Scene plus self collision cost of each returned row, `[B, K]`.
    ///
    /// Zero exactly when no sphere is within the activation band.
    pub fn collision_cost(&self) -> &Tensor {
        &self.collision_cost
    }

    /// Row-major `[B, K, L]` selected goal-set indices.
    pub fn goalset_index(&self) -> &[i32] {
        &self.goalset_index
    }

    /// Selected goal-set index of returned row `(batch, seed)` for `link`.
    ///
    /// # Panics
    ///
    /// Panics when an index is outside `[B, K, L]`.
    pub fn goalset_index_at(&self, batch: usize, seed: usize, link: usize) -> i32 {
        self.goalset_index[(batch * self.return_seeds + seed) * self.num_links + link]
    }

    /// Evaluated seed each returned row came from, row-major `[B, K]`.
    pub fn seed_index(&self) -> &[usize] {
        &self.seed_index
    }

    /// Every evaluated seed after refinement, `[B, S, D]`.
    pub fn optimized_seeds(&self) -> &Tensor {
        &self.optimized_seeds
    }

    /// Ranking cost of every evaluated seed, `[B, S]`.
    ///
    /// Rows that are not successful carry the ranking penalty, so a smaller
    /// value is always preferred.
    pub fn seed_cost(&self) -> &Tensor {
        &self.seed_cost
    }

    /// Seed window this call consumed.
    pub fn seed_window(&self) -> SeedWindow {
        self.seed_window
    }

    /// Number of seeds the collision-aware L-BFGS stage optimized.
    ///
    /// Zero means [`crate::IkSolverCfg::exit_early`] returned after the
    /// pose-only stage.
    pub fn lbfgs_candidates(&self) -> usize {
        self.lbfgs_candidates
    }

    /// Whether any returned row is successful.
    pub fn any_success(&self) -> bool {
        self.success.iter().any(|success| *success)
    }

    /// Solutions as a `[B, K, D]` joint state in `joint_names` order.
    ///
    /// The tool poses and collision spheres of these rows are the forward
    /// kinematics of this state, so a caller that needs them evaluates its own
    /// [`curobo_kinematics::Kinematics`] pass instead of the result caching a
    /// second copy.
    pub fn solution_joint_state(&self) -> JointState {
        JointState::from_position(self.solution.clone(), Some(self.joint_names.clone()))
            .expect("the solution layout was validated when the result was built")
    }

    /// Distinct successful configurations after rounding to `roundoff_decimals`.
    ///
    /// Mirrors `IKSolver.get_unique_solution`: every successful row is rounded to
    /// `roundoff_decimals`, and the first row of each rounded group is kept, in
    /// solution order. The result is `[num_unique, D]` and empty when nothing
    /// succeeded.
    ///
    /// # Errors
    ///
    /// Returns [`IkError::InvalidInput`] when `roundoff_decimals` is outside
    /// `0..=6`.
    pub fn unique_solutions(&self, roundoff_decimals: i32) -> Result<Tensor, IkError> {
        if !(0..=6).contains(&roundoff_decimals) {
            return Err(IkError::input("roundoff_decimals", "must be in 0..=6"));
        }
        let scale = 10.0f32.powi(roundoff_decimals);
        let data = self.solution.data();
        let mut unique: Vec<Vec<i64>> = Vec::new();
        let mut flat = Vec::new();
        for (row, success) in self.success.iter().enumerate() {
            if !*success {
                continue;
            }
            let values = &data[row * self.dof..(row + 1) * self.dof];
            let key: Vec<i64> = values
                .iter()
                .map(|value| (*value * scale).round_ties_even() as i64)
                .collect();
            if unique.contains(&key) {
                continue;
            }
            unique.push(key);
            flat.extend_from_slice(values);
        }
        Ok(Tensor::new(&[unique.len(), self.dof], flat)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result_with(solution: Vec<f32>, success: Vec<bool>) -> IkResult {
        let rows = success.len();
        let dof = 2;
        IkResult {
            batch_size: rows,
            return_seeds: 1,
            num_seeds: 1,
            num_links: 1,
            dof,
            joint_names: vec!["j1".to_owned(), "j2".to_owned()],
            feasible: success.clone(),
            success,
            solution: Tensor::new(&[rows, 1, dof], solution.clone()).expect("the layout is valid"),
            position_error: Tensor::zeros(&[rows, 1]).expect("the layout is valid"),
            rotation_error: Tensor::zeros(&[rows, 1]).expect("the layout is valid"),
            collision_cost: Tensor::zeros(&[rows, 1]).expect("the layout is valid"),
            goalset_index: vec![0; rows],
            seed_index: vec![0; rows],
            optimized_seeds: Tensor::new(&[rows, 1, dof], solution).expect("the layout is valid"),
            seed_cost: Tensor::zeros(&[rows, 1]).expect("the layout is valid"),
            seed_window: SeedWindow {
                attempt: 0,
                start: 0,
                width: rows,
            },
            lbfgs_candidates: 0,
        }
    }

    #[test]
    fn ik_golden_unique_solution_merges_duplicate_rows() {
        let result = result_with(
            vec![0.1001, -0.2, 0.1002, -0.2, 1.2, 0.4, 2.5, -3.0],
            vec![true, true, true, false],
        );
        let unique = result
            .unique_solutions(2)
            .expect("the unique solutions build");
        assert_eq!(unique.shape(), [2, 2]);
        assert!((unique.data()[0] - 0.1001).abs() <= 1.0e-6);
        assert!((unique.data()[1] + 0.2).abs() <= 1.0e-6);
        assert!((unique.data()[2] - 1.2).abs() <= 1.0e-6);
        assert!((unique.data()[3] - 0.4).abs() <= 1.0e-6);
        assert!(matches!(
            result.unique_solutions(-1),
            Err(IkError::InvalidInput { .. })
        ));
        let none = result_with(vec![0.0, 0.0], vec![false]);
        assert_eq!(
            none.unique_solutions(2)
                .expect("an empty unique batch is valid")
                .shape(),
            [0, 2]
        );
    }
}
