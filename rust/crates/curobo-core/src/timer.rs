// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-event timing for one fixed-rate measurement window.
//!
//! GPU timing records events on the backend's stream instead of reading the CPU
//! clock around a synchronizing call. The backend is abstracted by
//! [`EventClock`]: the CUDA runtime supplies a clock over CUDA events, while
//! [`StdEventClock`] measures host work and test clocks record deterministic
//! marks. Timing is enabled by an explicit flag (see
//! [`crate::RuntimeFlags::cuda_event_timers`]); a disabled timer records nothing
//! and reports zero, so timing calls can stay in the code path.

use std::collections::BTreeMap;
use std::time::Instant;

use thiserror::Error;

/// Monotonic clock that records marks on a backend event stream.
pub trait EventClock {
    /// A recorded point in time.
    type Mark: Clone;

    /// Record a mark.
    fn mark(&mut self) -> Self::Mark;

    /// Seconds between two marks, in the port's float32 precision.
    #[must_use]
    fn seconds(&self, start: &Self::Mark, end: &Self::Mark) -> f32;
}

/// Host clock over [`Instant`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StdEventClock;

impl EventClock for StdEventClock {
    type Mark = Instant;

    fn mark(&mut self) -> Self::Mark {
        Instant::now()
    }

    fn seconds(&self, start: &Self::Mark, end: &Self::Mark) -> f32 {
        end.duration_since(*start).as_secs_f32()
    }
}

/// Invalid timer request.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum TimerError {
    /// A checkpoint name was empty.
    #[error("checkpoint name must be non-empty")]
    EmptyCheckpoint,
    /// The final interval name was empty.
    #[error("final interval name must be non-empty")]
    EmptyFinalInterval,
}

/// Event-based timer over one measurement window.
///
/// Record a start, optional named checkpoints, and a stop. Repeated names
/// accumulate their intervals, which suits iterative solvers; the returned total
/// counts from start to stop.
#[derive(Clone, Debug)]
pub struct CudaEventTimer<C: EventClock> {
    clock: C,
    enabled: bool,
    start: Option<C::Mark>,
    checkpoints: Vec<(String, C::Mark)>,
    intervals: BTreeMap<String, f32>,
}

impl<C: EventClock> CudaEventTimer<C> {
    /// Timer over "clock", recording only when "enabled" is true.
    #[must_use]
    pub fn new(clock: C, enabled: bool) -> Self {
        Self {
            clock,
            enabled,
            start: None,
            checkpoints: Vec::new(),
            intervals: BTreeMap::new(),
        }
    }

    /// Whether this timer records marks.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Begin a window, discarding the previous window's marks and intervals.
    pub fn start(&mut self) -> &mut Self {
        self.checkpoints.clear();
        self.intervals.clear();
        self.start = self.enabled.then(|| self.clock.mark());
        self
    }

    /// Record a named interval boundary.
    ///
    /// # Errors
    ///
    /// Returns [`TimerError::EmptyCheckpoint`] for an empty name.
    pub fn checkpoint(&mut self, name: &str) -> Result<&mut Self, TimerError> {
        if name.is_empty() {
            return Err(TimerError::EmptyCheckpoint);
        }
        if self.start.is_some() {
            let mark = self.clock.mark();
            self.checkpoints.push((name.to_owned(), mark));
        }
        Ok(self)
    }

    /// End the window and return its total duration in seconds.
    ///
    /// Named intervals become available through [`Self::intervals`]. A timer that
    /// never started, or one that is disabled, reports 0.0.
    ///
    /// # Errors
    ///
    /// Returns [`TimerError::EmptyFinalInterval`] for an empty final name.
    pub fn stop(&mut self, final_interval: Option<&str>) -> Result<f32, TimerError> {
        if let Some(name) = final_interval
            && name.is_empty()
        {
            return Err(TimerError::EmptyFinalInterval);
        }
        let Some(start) = self.start.take() else {
            self.intervals.clear();
            return Ok(0.0);
        };
        let end = self.clock.mark();
        let mut intervals = BTreeMap::new();
        let mut previous = start.clone();
        for (name, mark) in std::mem::take(&mut self.checkpoints) {
            *intervals.entry(name).or_insert(0.0) += self.clock.seconds(&previous, &mark);
            previous = mark;
        }
        if let Some(name) = final_interval {
            *intervals.entry(name.to_owned()).or_insert(0.0) += self.clock.seconds(&previous, &end);
        }
        let total = self.clock.seconds(&start, &end);
        self.intervals = intervals;
        Ok(total)
    }

    /// Named intervals measured by the last finished window.
    #[must_use]
    pub fn intervals(&self) -> &BTreeMap<String, f32> {
        &self.intervals
    }
}
