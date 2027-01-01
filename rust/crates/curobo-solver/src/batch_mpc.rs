// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity multi-environment model-predictive control as a vector of
//! isolated controllers.
//!
//! Python's `MpcSolver` is one batched solver with `max_batch_size` lanes that
//! share tensors, logits, and an optional CUDA graph. This port deliberately
//! does **not** reimplement a batched optimizer: [`BatchMpcController`] keeps
//! one complete [`MpcController`] per environment, so a failing, mutated, or
//! differently configured environment can never alter another environment's
//! controller state, candidate costs, or actions. The shape mirrors
//! `BatchMotionPlanner`, which already keeps one isolated `MotionPlanner` per
//! slot for the same reason.
//!
//! Construction cost is per slot, not per entry: every environment owns its
//! trajectory optimizer, kinematics model, collision buffers, and horizon
//! storage, so building `N` environments costs `N` controllers. Nothing is
//! shared between slots over the same model — the optimizer owns tensors that
//! it mutates in place, so a clone-free scheme would reintroduce exactly the
//! cross-environment coupling this type is meant to prevent. Construction is
//! therefore the expensive call and it happens once; every control step reuses
//! the built controllers.
//!
//! What is still missing versus Python `MpcSolver`: no shared-lane weights, no
//! per-frame weights, and no CUDA graph seed. The Python binding does not
//! expose a batched MPC facade yet; this is a Rust-only surface.

use curobo_kinematics::Kinematics;
use curobo_types::JointState;

use crate::mpc::{MpcConfig, MpcController, MpcError, MpcStatus};

/// Largest environment count [`BatchMpcController::new`] accepts.
///
/// Every environment owns a fully isolated [`MpcController`], which in turn
/// owns a trajectory optimizer with kinematics, collision buffers, and horizon
/// storage, so the capacity is a construction cost rather than a count of cheap
/// entries. cuRobo deployments batch tens of environments (`max_batch_size`
/// defaults to 32); this cap sits two orders of magnitude above that while
/// keeping one process's controller construction bounded. A larger request is
/// rejected with [`MpcError::CapacityTooLarge`] before any controller is built.
pub const BATCH_MPC_CAPACITY_LIMIT: usize = 1024;

/// Fixed-capacity vector of isolated MPC controllers.
///
/// The batch is built once by [`BatchMpcController::new`] and reused by every
/// control step. Per-environment goals, measured states, and configuration are
/// reached through [`BatchMpcController::controller_mut`]; the batch step then
/// optimizes every environment and returns one outcome per slot.
pub struct BatchMpcController {
    controllers: Vec<MpcController>,
}

impl BatchMpcController {
    /// Builds one isolated controller per environment.
    ///
    /// Each entry carries its own [`Kinematics`] and [`MpcConfig`], so
    /// environments may differ in model, horizon, weights, and cost limit.
    /// Every entry is constructed here exactly once and reused afterwards; an
    /// empty batch is rejected rather than allowed, because a batch with no
    /// environment cannot be stepped and would only hide a caller bug.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an empty batch,
    /// [`MpcError::CapacityTooLarge`] when the request exceeds
    /// [`BATCH_MPC_CAPACITY_LIMIT`] before any controller is built, and the
    /// environment's own [`MpcError`] if a controller cannot be set up.
    pub fn new(environments: Vec<(Kinematics, MpcConfig)>) -> Result<Self, MpcError> {
        if environments.is_empty() {
            return Err(MpcError::InvalidInput("empty environment batch"));
        }
        if environments.len() > BATCH_MPC_CAPACITY_LIMIT {
            return Err(MpcError::CapacityTooLarge {
                value: environments.len(),
                maximum: BATCH_MPC_CAPACITY_LIMIT,
            });
        }
        let mut controllers = Vec::with_capacity(environments.len());
        for (kinematics, cfg) in environments {
            controllers.push(MpcController::setup(kinematics, cfg)?);
        }
        Ok(Self { controllers })
    }

    /// Number of environments in the batch.
    pub fn capacity(&self) -> usize {
        self.controllers.len()
    }

    /// Read-only access to one environment's controller.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index.
    pub fn controller(&self, env_idx: usize) -> Result<&MpcController, MpcError> {
        self.controllers
            .get(env_idx)
            .ok_or(MpcError::InvalidInput("environment index"))
    }

    /// Mutable access to one environment's controller.
    ///
    /// This is the single mutation door: goals, measured states, seeds, and
    /// timesteps are updated through it, and the borrow checker prevents two
    /// environments from being mutated at the same time.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index.
    pub fn controller_mut(&mut self, env_idx: usize) -> Result<&mut MpcController, MpcError> {
        self.controllers
            .get_mut(env_idx)
            .ok_or(MpcError::InvalidInput("environment index"))
    }

    /// Next action of one environment, borrowed from that environment's plan.
    ///
    /// No action vector is cloned: the slice points into the controller's own
    /// accepted plan, and `None` means that environment has no successful step
    /// to consume.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index.
    pub fn next_action(&self, env_idx: usize) -> Result<Option<&[f32]>, MpcError> {
        Ok(self.controller(env_idx)?.next_action())
    }

    /// Full accepted plan of one environment, borrowed from that controller.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index.
    pub fn action_sequence(&self, env_idx: usize) -> Result<Option<&[f32]>, MpcError> {
        Ok(self.controller(env_idx)?.action_sequence())
    }

    /// Updates one environment's measured state and steps that environment.
    ///
    /// This is exactly the per-environment body of [`Self::step_all`]: the
    /// measured state is validated and stored, then all candidates are
    /// optimized and the best action becomes consumable through
    /// [`Self::next_action`]. Nothing outside `env_idx` is touched.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index, or that
    /// environment's own typed [`MpcError`] from the state update or the
    /// optimization.
    pub fn step_env(&mut self, env_idx: usize, state: &JointState) -> Result<MpcStatus, MpcError> {
        let controller = self.controller_mut(env_idx)?;
        controller.update_current_state(state)?;
        controller.step()
    }

    /// Steps every environment with one measured state each.
    ///
    /// `states` must hold exactly one measured state per environment, in
    /// environment order. Every environment is stepped independently in that
    /// order and per-environment failures are returned as values, so one
    /// environment's rejection never changes another environment's state,
    /// actions, or error. The only allocation is the result vector itself; no
    /// action vector is cloned.
    ///
    /// Failures are values rather than a batch abort: an optimization that
    /// finishes without a usable action returns `Ok(MpcStatus::Failed { .. })`
    /// and leaves that environment's `next_action` empty, while a malformed
    /// measured state or an uninitialized environment returns `Err(..)` for
    /// that slot only.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] when `states` does not hold one entry
    /// per environment; this is checked before any environment is stepped.
    pub fn step_all(
        &mut self,
        states: &[JointState],
    ) -> Result<Vec<Result<MpcStatus, MpcError>>, MpcError> {
        if states.len() != self.controllers.len() {
            return Err(MpcError::InvalidInput(
                "one measured state per environment is required",
            ));
        }
        let mut outcomes = Vec::with_capacity(self.controllers.len());
        for (controller, state) in self.controllers.iter_mut().zip(states) {
            let outcome = controller
                .update_current_state(state)
                .and_then(|()| controller.step());
            outcomes.push(outcome);
        }
        Ok(outcomes)
    }

    /// Clears state, goals, and plans of one environment, keeping its buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range index.
    pub fn reset_env(&mut self, env_idx: usize) -> Result<(), MpcError> {
        self.controller_mut(env_idx)?.reset();
        Ok(())
    }

    /// Clears state, goals, and plans of every environment, keeping buffers.
    pub fn reset_all(&mut self) {
        for controller in &mut self.controllers {
            controller.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use curobo_types::Tensor;

    use crate::test_support::two_link_kinematics;

    fn joint_state(values: &[f32]) -> JointState {
        JointState::from_position(
            Tensor::new(&[1, values.len()], values.to_vec()).expect("the state layout is valid"),
            Some(vec!["j1".to_owned(), "j2".to_owned()]),
        )
        .expect("the joint state is valid")
    }

    fn strict_config() -> MpcConfig {
        MpcConfig {
            horizon: 2,
            iterations: 8,
            ..MpcConfig::default()
        }
    }

    fn infeasible_config() -> MpcConfig {
        MpcConfig {
            cost_limit: 1.0e-6,
            ..strict_config()
        }
    }

    #[test]
    fn empty_batch_is_rejected_before_any_controller_is_built() {
        assert_eq!(
            BatchMpcController::new(Vec::new()).err(),
            Some(MpcError::InvalidInput("empty environment batch"))
        );
    }

    #[test]
    fn capacity_overflow_is_typed_and_built_nothing() {
        let kinematics = two_link_kinematics(false);
        let environments = std::iter::repeat_with(|| (kinematics.clone(), strict_config()))
            .take(BATCH_MPC_CAPACITY_LIMIT + 1)
            .collect::<Vec<_>>();
        assert_eq!(
            BatchMpcController::new(environments).err(),
            Some(MpcError::CapacityTooLarge {
                value: BATCH_MPC_CAPACITY_LIMIT + 1,
                maximum: BATCH_MPC_CAPACITY_LIMIT,
            })
        );
    }

    #[test]
    fn out_of_range_environment_index_is_typed() {
        let kinematics = two_link_kinematics(false);
        let mut batch = BatchMpcController::new(vec![
            (kinematics.clone(), strict_config()),
            (kinematics, strict_config()),
        ])
        .expect("the batch controller builds");
        assert_eq!(batch.capacity(), 2);
        assert_eq!(
            batch.controller(2).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch.controller_mut(2).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch.next_action(7).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch.action_sequence(7).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch.step_env(2, &joint_state(&[0.0, 0.0])).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch.reset_env(2).err(),
            Some(MpcError::InvalidInput("environment index"))
        );
        assert_eq!(
            batch
                .step_all(&[joint_state(&[0.0, 0.0]), joint_state(&[0.0, 0.0])])
                .expect("a full state batch steps")
                .len(),
            2
        );
        assert_eq!(
            batch.step_all(&[joint_state(&[0.0, 0.0])]).err(),
            Some(MpcError::InvalidInput(
                "one measured state per environment is required"
            ))
        );
    }

    #[test]
    fn two_environments_track_different_goals_independently() {
        let kinematics = two_link_kinematics(false);
        let mut batch = BatchMpcController::new(vec![
            (kinematics.clone(), strict_config()),
            (kinematics, strict_config()),
        ])
        .expect("the batch controller builds");
        let start = joint_state(&[0.0, 0.0]);
        batch
            .controller_mut(0)
            .expect("environment zero")
            .update_goal_joint_state(&joint_state(&[0.4, -0.2]))
            .expect("environment zero accepts its goal");
        batch
            .controller_mut(1)
            .expect("environment one")
            .update_goal_joint_state(&joint_state(&[-0.5, 0.3]))
            .expect("environment one accepts its goal");

        let outcomes = batch
            .step_all(&[start.clone(), start])
            .expect("both environments step");
        assert!(
            outcomes
                .iter()
                .all(|outcome| matches!(outcome, Ok(status) if status.is_success()))
        );

        let zero = batch
            .next_action(0)
            .expect("environment zero")
            .expect("environment zero solved")
            .to_vec();
        let one = batch
            .next_action(1)
            .expect("environment one")
            .expect("environment one solved")
            .to_vec();
        assert_ne!(zero, one, "different goals must produce different actions");
        assert_eq!(
            batch.controller(0).expect("environment zero").goal(),
            Some(&[0.4_f32, -0.2][..])
        );
        assert_eq!(
            batch.controller(1).expect("environment one").goal(),
            Some(&[-0.5_f32, 0.3][..])
        );

        // Mutating one environment's goal leaves the other one untouched.
        batch
            .controller_mut(0)
            .expect("environment zero")
            .update_goal_joint_state(&joint_state(&[0.1, 0.1]))
            .expect("environment zero accepts a new goal");
        assert_eq!(
            batch.controller(0).expect("environment zero").goal(),
            Some(&[0.1_f32, 0.1][..])
        );
        assert_eq!(
            batch.controller(1).expect("environment one").goal(),
            Some(&[-0.5_f32, 0.3][..])
        );
        assert_eq!(
            batch.next_action(1).expect("environment one"),
            Some(one.as_slice()),
            "environment zero's goal update must not disturb environment one's action"
        );
    }

    #[test]
    fn failing_environment_never_alters_a_healthy_one() {
        let kinematics = two_link_kinematics(false);
        let mut batch = BatchMpcController::new(vec![
            (kinematics.clone(), infeasible_config()),
            (kinematics.clone(), strict_config()),
        ])
        .expect("the batch controller builds");
        let start = joint_state(&[0.0, 0.0]);
        batch
            .controller_mut(0)
            .expect("environment zero")
            .update_goal_joint_state(&joint_state(&[0.4, -0.2]))
            .expect("environment zero accepts its goal");
        batch
            .controller_mut(1)
            .expect("environment one")
            .update_goal_joint_state(&joint_state(&[-0.5, 0.3]))
            .expect("environment one accepts its goal");

        let outcomes = batch
            .step_all(&[start.clone(), start.clone()])
            .expect("both environments step");
        assert!(
            matches!(
                outcomes[0],
                Ok(MpcStatus::Failed {
                    failure: crate::mpc::MpcFailure::Infeasible,
                    ..
                })
            ),
            "environment zero must report its own infeasible solve"
        );
        assert!(
            batch.next_action(0).expect("environment zero").is_none(),
            "a failed environment exposes no action"
        );
        assert!(matches!(outcomes[1], Ok(status) if status.is_success()));

        // A solo controller fed the same state and goal must reproduce
        // environment one exactly: status, action, candidate costs, counters.
        let mut solo =
            MpcController::setup(kinematics, strict_config()).expect("the solo controller builds");
        solo.update_current_state(&start)
            .expect("the solo controller accepts the state");
        solo.update_goal_joint_state(&joint_state(&[-0.5, 0.3]))
            .expect("the solo controller accepts the goal");
        let solo_status = solo.step().expect("the solo controller steps");

        assert_eq!(
            outcomes[1].as_ref().expect("environment one status"),
            &solo_status
        );
        assert_eq!(
            batch.next_action(1).expect("environment one"),
            solo.next_action()
        );
        assert_eq!(
            batch
                .controller(1)
                .expect("environment one")
                .candidate_costs(),
            solo.candidate_costs()
        );
        assert_eq!(
            batch
                .controller(1)
                .expect("environment one")
                .reuse_counters(),
            solo.reuse_counters()
        );

        // A malformed measured state is a per-environment error, not a batch
        // abort, and still leaves the other environment free to step.
        let rejected = batch
            .step_all(&[joint_state(&[f32::NAN, 0.0]), start])
            .expect("a malformed state is reported per environment");
        assert!(matches!(
            rejected[0],
            Err(MpcError::InvalidInput("state values must be finite"))
        ));
        assert!(matches!(rejected[1], Ok(status) if status.is_success()));
        assert!(
            batch
                .controller(0)
                .expect("environment zero")
                .current_state()
                != Some(&[f32::NAN, 0.0][..]),
            "a rejected state is not stored"
        );
    }

    #[test]
    fn reset_and_step_env_stay_scoped_to_one_environment() {
        let kinematics = two_link_kinematics(false);
        let mut batch = BatchMpcController::new(vec![
            (kinematics.clone(), strict_config()),
            (kinematics, strict_config()),
        ])
        .expect("the batch controller builds");
        let start = joint_state(&[0.0, 0.0]);
        for env_idx in 0..2 {
            batch
                .controller_mut(env_idx)
                .expect("an environment")
                .update_goal_joint_state(&joint_state(&[0.2, -0.1]))
                .expect("a goal");
        }
        let status = batch
            .step_env(1, &start)
            .expect("environment one steps alone");
        assert!(status.is_success());
        assert!(batch.next_action(0).expect("environment zero").is_none());
        assert_eq!(
            batch
                .controller(0)
                .expect("environment zero")
                .reuse_counters()
                .accepted_candidates,
            0
        );
        assert_eq!(
            batch.controller(0).expect("environment zero").status(),
            MpcStatus::Uninitialized
        );

        batch.reset_env(1).expect("environment one resets");
        assert!(batch.next_action(1).expect("environment one").is_none());
        assert_eq!(
            batch.controller(1).expect("environment one").goal_source(),
            crate::mpc::MpcGoalSource::None
        );
        batch.reset_all();
    }
}
