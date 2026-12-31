// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real component adapters exercised by the criterion harness.

mod arm;
mod mapping;
mod robot;

use crate::{config::BenchmarkConfig, corpus::BenchProblem, error::BenchmarkError};

use arm::ArmRuntime;
use mapping::MappingRuntime;
pub use robot::RobotEnv;

/// Eight benchmarked subsystems.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Adapter {
    /// Forward kinematics and tool poses.
    Fk,
    /// Inverse kinematics.
    Ik,
    /// Scene collision queries.
    Collision,
    /// Trajectory optimization.
    TrajOpt,
    /// Motion planning from a joint goal.
    Planning,
    /// Motion planning from a tool-pose goal.
    PlanPose,
    /// Model-predictive control step.
    Mpc,
    /// Volumetric mapping update.
    Mapping,
}

impl Adapter {
    /// Every adapter in report order.
    pub const ALL: [Self; 8] = [
        Self::Fk,
        Self::Ik,
        Self::Collision,
        Self::TrajOpt,
        Self::Planning,
        Self::PlanPose,
        Self::Mpc,
        Self::Mapping,
    ];

    /// Stable report name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fk => "fk",
            Self::Ik => "ik",
            Self::Collision => "collision",
            Self::TrajOpt => "trajopt",
            Self::Planning => "planning",
            Self::PlanPose => "plan_pose",
            Self::Mpc => "mpc",
            Self::Mapping => "mapping",
        }
    }
}

enum Prepared {
    Arm(Box<ArmRuntime>),
    Mapping(Box<MappingRuntime>),
}

/// One constructed adapter, reused for warm measurements.
pub struct AdapterRuntime {
    prepared: Prepared,
}

impl AdapterRuntime {
    /// Constructs the adapter and its reusable buffers.
    pub fn new(adapter: Adapter, config: &BenchmarkConfig) -> Result<Self, BenchmarkError> {
        let env = RobotEnv::open(&config.artifact)?;
        let prepared = match adapter {
            Adapter::Mapping => Prepared::Mapping(Box::new(MappingRuntime::new(config)?)),
            other => Prepared::Arm(Box::new(ArmRuntime::new(other, env, config)?)),
        };
        Ok(Self { prepared })
    }

    /// Runs one problem and returns whether the component reported success.
    pub fn run(&mut self, problem: &BenchProblem) -> Result<(), BenchmarkError> {
        match &mut self.prepared {
            Prepared::Arm(runtime) => runtime.run(problem),
            Prepared::Mapping(runtime) => runtime.run(problem),
        }
    }
}
