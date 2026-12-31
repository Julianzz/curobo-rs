// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional Python bindings for the cuRobo Rust port.
//!
//! The `python` feature builds the PyO3 extension. The default workspace build
//! has no Python dependency and exposes no Python module symbols.

#[cfg(feature = "python")]
mod batch_planner;
#[cfg(feature = "python")]
mod error;
#[cfg(feature = "python")]
mod handle;
#[cfg(feature = "python")]
mod ik_solver;
#[cfg(feature = "python")]
mod kinematics;
#[cfg(feature = "python")]
mod mapper;
#[cfg(feature = "python")]
mod marshal;
#[cfg(feature = "python")]
mod motion_planner;
#[cfg(feature = "python")]
mod mpc;
#[cfg(feature = "python")]
mod optim;
#[cfg(feature = "python")]
mod optim_adapters;
#[cfg(feature = "python")]
mod perception_mapper;
#[cfg(feature = "python")]
mod perception_pose;
#[cfg(feature = "python")]
mod perception_types;
#[cfg(feature = "python")]
mod planner;
#[cfg(feature = "python")]
mod retarget;
#[cfg(feature = "python")]
mod robot;
#[cfg(feature = "python")]
mod robot_builder;
#[cfg(feature = "python")]
mod robot_collision;
#[cfg(feature = "python")]
mod robot_parser;
#[cfg(feature = "python")]
mod rollout;
#[cfg(feature = "python")]
mod scene;
#[cfg(feature = "python")]
mod servo;
#[cfg(feature = "python")]
mod sphere_fit;
#[cfg(feature = "python")]
mod sphere_fit_cluster_config;
#[cfg(feature = "python")]
mod sphere_fit_cluster_fitter;
#[cfg(feature = "python")]
mod sphere_fit_cluster_mesh_config;
#[cfg(feature = "python")]
mod sphere_fit_cluster_mesh_result;
#[cfg(feature = "python")]
mod sphere_fit_cluster_result;
#[cfg(feature = "python")]
mod thin_modules;
#[cfg(feature = "python")]
mod timeopt;
#[cfg(feature = "python")]
mod trajopt_solver;
#[cfg(feature = "python")]
mod viewer;

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub(crate) fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(feature = "python")]
#[pyo3::pymodule]
mod _native {
    #[pymodule_export]
    use super::batch_planner::NativeBatchMotionPlanner;
    #[pymodule_export]
    use super::handle::NativeHandleProbe;
    #[pymodule_export]
    use super::ik_solver::NativeIkSolver;
    #[pymodule_export]
    use super::kinematics::NativeKinematics;
    #[pymodule_export]
    use super::mapper::Mapper;
    #[pymodule_export]
    use super::motion_planner::NativeMotionPlanner;
    #[pymodule_export]
    use super::mpc::NativeMpcController;
    #[pymodule_export]
    use super::optim::{LbfgsOptimizer, MultiStageOptimizerHandle, ParticleOptimizer};
    #[pymodule_export]
    use super::optim_adapters::{ScipyOptimizer, TorchOptimizer};
    #[pymodule_export]
    use super::perception_mapper::PerceptionMapper;
    #[pymodule_export]
    use super::perception_pose::PerceptionPoseDetector;
    #[pymodule_export]
    use super::perception_types::{
        PerceptionDepthFilter, PerceptionRobotMesh, PerceptionRobotModel, PerceptionRobotSegmenter,
        semantic_filter_select,
    };
    #[pymodule_export]
    use super::planner::{Planner, PlannerSolution};
    #[pymodule_export]
    use super::retarget::NativeMotionRetargeter;
    #[pymodule_export]
    use super::robot::{IkSolution, Robot};
    #[pymodule_export]
    use super::robot_builder::{
        KinematicsLoaderConfig, RobotBuilder, RobotDebugger, RobotModelView,
    };
    #[pymodule_export]
    use super::robot_collision::NativeRobotCollisionChecker;
    #[pymodule_export]
    use super::robot_parser::UrdfRobotParser;
    #[pymodule_export]
    use super::rollout::RosenbrockRollout;
    #[pymodule_export]
    use super::scene::{NativeScene, Scene};
    #[pymodule_export]
    use super::servo::{JointTargetServo, ServoCommand, ServoEvent, ServoStep};
    #[pymodule_export]
    use super::sphere_fit::{estimate_sphere_count, fit_spheres_to_mesh};
    #[pymodule_export]
    use super::sphere_fit_cluster_config::ClusterSphereFitConfig;
    #[pymodule_export]
    use super::sphere_fit_cluster_fitter::{ClusterSphereFitter, cluster_fit_mesh};
    #[pymodule_export]
    use super::sphere_fit_cluster_mesh_config::ClusterMeshFitConfig;
    #[pymodule_export]
    use super::sphere_fit_cluster_mesh_result::ClusterMeshFitResult;
    #[pymodule_export]
    use super::sphere_fit_cluster_result::ClusterFitResult;
    #[pymodule_export]
    use super::thin_modules::{
        HostClockTimer, config_load_file, config_write_file, log_message, runtime_snapshot,
    };
    #[pymodule_export]
    use super::timeopt::TrajectoryTimeOpt;
    #[pymodule_export]
    use super::trajopt_solver::NativeTrajOptSolver;
    #[pymodule_export]
    use super::version;
    #[pymodule_export]
    use super::viewer::{UsdWriter, ViewerPose, ViewerScene, ViewerSceneBuilder, parse_usda};
}
