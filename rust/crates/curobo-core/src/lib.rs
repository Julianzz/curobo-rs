// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared orchestration services: the float32 math primitives, the runtime
//! utilities, and the joint-target servo.
//!
//! The math layer is a concrete `f32` port of the cuRobo geometry conventions:
//! meters, radians, `wxyz` quaternions, row-major rotation matrices, and
//! `a.compose(b) = matrix(a) * matrix(b)`. Invalid geometry (a non-finite
//! component, a zero-length direction, or a matrix that is not a proper
//! rotation) is rejected with [`MathError`] instead of producing NaN.
//!
//! The runtime utilities carry the Python package's process-wide switches as
//! explicit values ([`RuntimeFlags`]), report through a caller-owned
//! [`Logger`], time work with backend events ([`CudaEventTimer`]), load YAML
//! configuration into [`ConfigValue`], and drive a fixed-rate joint target with
//! [`JointTargetServo`]. None of them reads or writes global state.

#![warn(missing_docs)]

mod config_io;
mod error;
mod logging;
mod mat3;
mod quat;
mod runtime;
mod se3;
mod servo;
mod timer;
mod vec3;

pub use config_io::{
    ConfigError, ConfigValue, load_config_file, load_config_str, merge_into, to_yaml_string,
    write_config_file,
};
pub use error::MathError;
pub use logging::{
    Field, FieldValue, LogLevel, LogRecord, LogSink, Logger, NullSink, RecordingSink, StderrSink,
};
pub use mat3::{Mat3, ROTATION_TOLERANCE};
pub use quat::Quat;
pub use runtime::{RuntimeContext, RuntimeFlags, default_cache_dir};
pub use se3::Se3;
pub use servo::{
    JointTargetServo, ServoCommand, ServoError, ServoEvent, ServoLimits, ServoState, ServoStep,
};
pub use timer::{CudaEventTimer, EventClock, StdEventClock, TimerError};
pub use vec3::Vec3;
