// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit runtime flags and the context object that carries them.
//!
//! The Python package keeps its switches in a module of writable globals. The
//! port deliberately does not: flags are values, passed to the code that reads
//! them, and a [`RuntimeContext`] bundles one flag set with one logger so a
//! solver, a servo, and a timer in the same process cannot observe each other's
//! switches.

use std::path::PathBuf;

use crate::logging::{LogLevel, Logger};
use crate::timer::{CudaEventTimer, EventClock};

/// Switches that change runtime behaviour without changing the model.
///
/// Defaults match the Python package's curobo._src.runtime module.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeFlags {
    /// Use captured and replayed graphs when the backend supports them.
    pub cuda_graphs: bool,
    /// Reset a captured graph before rebuilding it.
    pub cuda_graph_reset: bool,
    /// Run independent work on backend streams.
    pub cuda_streams: bool,
    /// Record backend events for timing.
    pub cuda_event_timers: bool,
    /// Skip defensive checks on values already validated by construction.
    pub skip_checks: bool,
    /// Compile kernels just in time.
    pub torch_jit: bool,
    /// Compile hot paths ahead of time.
    pub torch_compile: bool,
    /// Allow slow ahead-of-time compilation.
    pub torch_compile_slow: bool,
    /// Enable scope-level profiling.
    pub profiler: bool,
    /// Enable debug-level logging.
    pub debug: bool,
    /// Trace graph capture and replay decisions.
    pub debug_cuda_graphs: bool,
    /// Trace compile decisions.
    pub debug_cuda_compile: bool,
    /// Check for non-finite values at stage boundaries.
    pub debug_nan: bool,
    /// Trace timer windows.
    pub debug_timers: bool,
    /// Trace trajectory optimization iterations.
    pub debug_trajopt: bool,
    /// Cap the grid size of launched kernels; None keeps the backend default.
    pub kernel_launch_sm_count: Option<u32>,
    /// Cache directory; None resolves through [`RuntimeFlags::resolved_cache_dir`].
    pub cache_dir: Option<PathBuf>,
}

impl Default for RuntimeFlags {
    fn default() -> Self {
        Self {
            cuda_graphs: true,
            cuda_graph_reset: false,
            cuda_streams: true,
            cuda_event_timers: true,
            skip_checks: true,
            torch_jit: true,
            torch_compile: true,
            torch_compile_slow: false,
            profiler: false,
            debug: false,
            debug_cuda_graphs: false,
            debug_cuda_compile: false,
            debug_nan: false,
            debug_timers: false,
            debug_trajopt: false,
            kernel_launch_sm_count: None,
            cache_dir: None,
        }
    }
}

impl RuntimeFlags {
    /// Least severe log level implied by these flags.
    #[must_use]
    pub fn log_level(&self) -> LogLevel {
        if self.debug {
            LogLevel::Debug
        } else {
            LogLevel::Info
        }
    }

    /// Whether any profiling switch is on.
    #[must_use]
    pub fn profiling_enabled(&self) -> bool {
        self.profiler || self.debug_timers
    }

    /// Cache directory, falling back to the platform default.
    #[must_use]
    pub fn resolved_cache_dir(&self) -> Option<PathBuf> {
        self.cache_dir.clone().or_else(default_cache_dir)
    }
}

/// Platform cache directory for cuRobo data, "~/.cache/curobo".
#[must_use]
pub fn default_cache_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(PathBuf::from(home).join(".cache").join("curobo"))
}

/// One flag set with the logger that reports under it.
#[derive(Clone, Debug)]
pub struct RuntimeContext {
    flags: RuntimeFlags,
    logger: Logger,
}

impl RuntimeContext {
    /// Context over explicit flags and logger.
    #[must_use]
    pub fn new(flags: RuntimeFlags, logger: Logger) -> Self {
        Self { flags, logger }
    }

    /// Context whose logger discards records.
    #[must_use]
    pub fn with_flags(flags: RuntimeFlags) -> Self {
        Self::new(flags, Logger::null())
    }

    /// Flags of this context.
    #[must_use]
    pub fn flags(&self) -> &RuntimeFlags {
        &self.flags
    }

    /// Logger of this context.
    #[must_use]
    pub fn logger(&self) -> &Logger {
        &self.logger
    }

    /// Timer recording only when this context's flags allow it.
    #[must_use]
    pub fn event_timer<C: EventClock>(&self, clock: C) -> CudaEventTimer<C> {
        CudaEventTimer::new(clock, self.flags.cuda_event_timers)
    }
}

impl Default for RuntimeContext {
    fn default() -> Self {
        Self::with_flags(RuntimeFlags::default())
    }
}
