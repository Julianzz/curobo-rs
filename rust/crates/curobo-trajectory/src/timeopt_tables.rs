// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static time-opt tables: one sampling grid shared by constraints and duration.
//!
//! The grid starts with `num_intervals + 1` uniform nodes that both constrain the
//! path and carry the duration objective, then samples the left and right side of
//! every path knot, then the internal breakpoints of the clamped cubic
//! squared-speed basis. Every point records the four adjacent timing controls it
//! depends on, so a constraint row never touches more than one support window.
//!
//! [`TimeOptTables`] reproduces the schema-3 tables that
//! `cpp_runtime/robot/tools/export_timeopt.py` exports from the Python setup:
//! `grid`, `segments`, `local`, `point_first`, `basis`, `meta`, `offsets`,
//! `starts`, `time_basis`, `time_first`, `time_weights`, `polynomial`, and
//! `nodes`. The CUDA solver consumes the exported copies; the CPU reference in
//! [`crate::timeopt`] consumes these, so both paths share one indexing contract.

use crate::basis::CUBIC_SUPPORT;
use crate::error::TrajectoryError;
use crate::layout::MAX_SPLINE_KNOTS;
use crate::timing::{
    GAUSS_NODES, GAUSS_WEIGHTS, SPEED_CONTROLS, SPEED_SPANS, TimingBasis, breakpoint_span,
};

/// Smallest action-knot count a fixed-path time optimization accepts.
///
/// Matches `TrajectoryTimeOptCfg.n_knots` in
/// `curobo/_src/motion/motion_trajectory_timeopt_cfg.py`.
pub const MIN_TIMEOPT_KNOTS: usize = 2;

/// Largest uniform duration/constraint interval count this crate builds tables for.
///
/// The production default is 511, matching `TrajectoryTimeOptCfg.num_intervals`.
pub const MAX_TIMEOPT_INTERVALS: usize = 4096;

/// Constraint records packed into one solver tile, as `_RECORDS_PER_TILE` does.
pub const RECORDS_PER_TILE: usize = 64;

/// Gauss-Legendre nodes of the duration quadrature of one uniform interval.
pub const QUADRATURE_NODES: usize = 6;

/// Constraint families emitted per (point, joint) record.
///
/// One squared-velocity row, two signed acceleration rows, two signed effort
/// rows, and two signed jerk rows.
pub const CONSTRAINTS_PER_RECORD: usize = 7;

/// Kind of one constraint record, matching `TimeOptRecord` in `timeopt_common.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RecordKind {
    /// Squared-velocity, acceleration, effort, and jerk rows of one joint sample.
    JointLimits = 0,
    /// A nonnegative timing-control row.
    PositiveControl = 1,
    /// A uniform duration node that only contributes to the objective.
    Duration = 2,
    /// Tile padding that carries no row.
    Padding = 3,
}

/// Sampling, support, and quadrature tables of one time-opt configuration.
///
/// Construction is deterministic and model independent: the same
/// `(knots, dof, intervals, reference)` always yields the same tensors, so the
/// tables can be exported and compared without a GPU.
#[derive(Clone, Debug)]
pub struct TimeOptTables {
    knots: usize,
    dof: usize,
    intervals: usize,
    reference: bool,
    spans: usize,
    points: usize,
    tiles: usize,
    grid: Vec<f32>,
    segments: Vec<usize>,
    local: Vec<f32>,
    point_first: Vec<usize>,
    basis: Vec<f32>,
    meta: Vec<[i32; 2]>,
    offsets: Vec<usize>,
    starts: Vec<usize>,
    time_basis: Vec<f32>,
    time_first: Vec<usize>,
    time_weights: [f32; QUADRATURE_NODES],
    polynomial: Vec<f32>,
    nodes: [f32; QUADRATURE_NODES],
}

impl TimeOptTables {
    /// Build every table of one configuration.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidControlCount`] unless `knots` is in
    /// `2..=1024`, and [`TrajectoryError::InvalidValue`] for an empty or
    /// oversized DoF, an interval count outside `1..=4096`, or a table length
    /// that overflows `usize`.
    pub fn new(
        knots: usize,
        dof: usize,
        intervals: usize,
        reference: bool,
    ) -> Result<Self, TrajectoryError> {
        if !(MIN_TIMEOPT_KNOTS..=MAX_SPLINE_KNOTS).contains(&knots) {
            return Err(TrajectoryError::InvalidControlCount {
                min: MIN_TIMEOPT_KNOTS,
                max: MAX_SPLINE_KNOTS,
                count: knots,
            });
        }
        if dof == 0 || dof > 64 {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.dof",
                detail: format!("supports 1 to 64 joints, got {dof}"),
            });
        }
        if !(1..=MAX_TIMEOPT_INTERVALS).contains(&intervals) {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.num_intervals",
                detail: format!("must be in [1, {MAX_TIMEOPT_INTERVALS}], got {intervals}"),
            });
        }
        let spans = knots + 2 + usize::from(reference);
        let internal = spans - 1;
        let points = intervals + 1 + 2 * internal + (SPEED_SPANS - 1);
        let basis = TimingBasis::new();

        let mut grid = Vec::with_capacity(points);
        let mut segments = Vec::with_capacity(points);
        let mut local = Vec::with_capacity(points);
        // Uniform prefix: duration nodes and path constraints on one grid.
        for index in 0..=intervals {
            grid.push(index as f32 / intervals as f32);
        }
        // Two one-sided samples per path knot, then the timing breakpoints.
        let uniform = intervals + 1;
        for index in 1..spans {
            grid.push(index as f32 / spans as f32);
        }
        for index in 1..spans {
            grid.push(index as f32 / spans as f32);
        }
        for index in 1..SPEED_SPANS {
            grid.push(index as f32 / SPEED_SPANS as f32);
        }
        let span_scale = spans as f32;
        segments.resize(grid.len(), 0);
        local.resize(grid.len(), 0.0);
        for (point, sample) in grid.iter().enumerate() {
            let coordinate = sample * span_scale;
            let segment = (coordinate as usize).min(spans - 1);
            segments[point] = segment;
            local[point] = coordinate - segment as f32;
        }
        // One-sided knot samples: the left side ends the previous span at local
        // one, the right side starts the next span at local zero.
        for (offset, index) in (1..spans).enumerate() {
            segments[uniform + offset] = index - 1;
            local[uniform + offset] = 1.0;
            segments[uniform + internal + offset] = index;
            local[uniform + internal + offset] = 0.0;
        }

        let mut point_first = Vec::with_capacity(points);
        let mut basis_rows = vec![0.0f32; 3 * points * CUBIC_SUPPORT];
        for (point, sample) in grid.iter().enumerate() {
            let first = breakpoint_span(*sample);
            point_first.push(first);
            let (value, first_derivative, second_derivative) = basis.basis_at(*sample);
            for slot in 0..CUBIC_SUPPORT {
                basis_rows[(point) * CUBIC_SUPPORT + slot] = value[slot];
                basis_rows[(points + point) * CUBIC_SUPPORT + slot] = first_derivative[slot];
                basis_rows[(2 * points + point) * CUBIC_SUPPORT + slot] = second_derivative[slot];
            }
        }

        let duration_points = intervals + 1;
        let record_count = points * dof;
        let mut meta = Vec::new();
        let mut offsets = Vec::new();
        let mut starts = Vec::with_capacity(SPEED_SPANS + 1);
        starts.push(0);
        let mut kind = Vec::with_capacity(record_count + SPEED_CONTROLS + duration_points);
        let mut item = Vec::with_capacity(record_count + SPEED_CONTROLS + duration_points);
        let mut support = Vec::with_capacity(record_count + SPEED_CONTROLS + duration_points);
        for (point, first) in point_first.iter().enumerate() {
            for joint in 0..dof {
                kind.push(RecordKind::JointLimits as i32);
                item.push((point * dof + joint) as i32);
                support.push(*first);
            }
        }
        for control in 0..SPEED_CONTROLS {
            kind.push(RecordKind::PositiveControl as i32);
            item.push(control as i32);
            support.push(control.min(SPEED_SPANS - 1));
        }
        for (point, first) in point_first.iter().enumerate().take(duration_points) {
            kind.push(RecordKind::Duration as i32);
            item.push(point as i32);
            support.push(*first);
        }
        for span in 0..SPEED_SPANS {
            let mut ids: Vec<usize> = support
                .iter()
                .enumerate()
                .filter(|(_, value)| **value == span)
                .map(|(index, _)| index)
                .collect();
            let padded = ids.len().div_ceil(RECORDS_PER_TILE) * RECORDS_PER_TILE;
            ids.resize(padded, 0);
            for tile in 0..padded / RECORDS_PER_TILE {
                for slot in 0..RECORDS_PER_TILE {
                    let record = ids[tile * RECORDS_PER_TILE + slot];
                    if tile * RECORDS_PER_TILE + slot < ids.len() {
                        meta.push([kind[record], item[record]]);
                    } else {
                        meta.push([RecordKind::Padding as i32, 0]);
                    }
                }
                offsets.push(span);
            }
            starts.push(offsets.len());
        }
        let tiles = offsets.len();

        let mut time_basis = vec![0.0f32; intervals * QUADRATURE_NODES * CUBIC_SUPPORT];
        let mut time_first = vec![0usize; intervals * QUADRATURE_NODES];
        for interval in 0..intervals {
            for (node, gauss) in GAUSS_NODES.iter().enumerate() {
                let sample = (interval as f32 + 0.5 * (1.0 + gauss)) / intervals as f32;
                let first = breakpoint_span(sample);
                let row = interval * QUADRATURE_NODES + node;
                time_first[row] = first;
                let (value, _, _) = basis.basis_at(sample);
                for slot in 0..CUBIC_SUPPORT {
                    time_basis[row * CUBIC_SUPPORT + slot] = value[slot];
                }
            }
        }

        let coefficients = basis.polynomial();
        let mut polynomial = vec![0.0f32; SPEED_SPANS * 4 * SPEED_CONTROLS];
        for (span, rows) in coefficients.iter().enumerate() {
            for (power, row) in rows.iter().enumerate() {
                for (slot, value) in row.iter().enumerate() {
                    polynomial[(span * 4 + power) * SPEED_CONTROLS + span + slot] = *value;
                }
            }
        }

        Ok(Self {
            knots,
            dof,
            intervals,
            reference,
            spans,
            points,
            tiles,
            grid,
            segments,
            local,
            point_first,
            basis: basis_rows,
            meta,
            offsets,
            starts,
            time_basis,
            time_first,
            time_weights: GAUSS_WEIGHTS,
            polynomial,
            nodes: GAUSS_NODES,
        })
    }

    /// Optimized action knots `K`, excluding the replaced final action.
    #[must_use]
    pub const fn knots(&self) -> usize {
        self.knots
    }

    /// Path coordinates `D`.
    #[must_use]
    pub const fn dof(&self) -> usize {
        self.dof
    }

    /// Uniform duration/constraint intervals `G`.
    #[must_use]
    pub const fn intervals(&self) -> usize {
        self.intervals
    }

    /// Whether the tables carry a reference-timing start span.
    #[must_use]
    pub const fn reference(&self) -> bool {
        self.reference
    }

    /// Path spans: `K + 2` plus one for reference timing.
    #[must_use]
    pub const fn spans(&self) -> usize {
        self.spans
    }

    /// Constraint grid points.
    #[must_use]
    pub const fn points(&self) -> usize {
        self.points
    }

    /// Constraint tiles of [`RECORDS_PER_TILE`] records.
    #[must_use]
    pub const fn tiles(&self) -> usize {
        self.tiles
    }

    /// Normalized path progress of every constraint point.
    #[must_use]
    pub fn grid(&self) -> &[f32] {
        &self.grid
    }

    /// Path span of every constraint point, in `0..spans`.
    #[must_use]
    pub fn segments(&self) -> &[usize] {
        &self.segments
    }

    /// Span-local coordinate of every constraint point.
    #[must_use]
    pub fn local(&self) -> &[f32] {
        &self.local
    }

    /// First timing control of each point's four-control support window.
    #[must_use]
    pub fn point_first(&self) -> &[usize] {
        &self.point_first
    }

    /// Flat `[3][points][4]` basis of value, first, and second derivative rows.
    #[must_use]
    pub fn basis(&self) -> &[f32] {
        &self.basis
    }

    /// Flat `[tiles * 64][2]` record kinds and item indices.
    #[must_use]
    pub fn meta(&self) -> &[[i32; 2]] {
        &self.meta
    }

    /// Support span of every tile.
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// First tile of every support span, plus one final entry.
    #[must_use]
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// Flat `[intervals][6][4]` quadrature basis of the duration table.
    #[must_use]
    pub fn time_basis(&self) -> &[f32] {
        &self.time_basis
    }

    /// First timing control of every quadrature row.
    #[must_use]
    pub fn time_first(&self) -> &[usize] {
        &self.time_first
    }

    /// Half-scaled Gauss-Legendre weights that integrate one uniform interval.
    #[must_use]
    pub const fn time_weights(&self) -> &[f32; QUADRATURE_NODES] {
        &self.time_weights
    }

    /// Flat `[29][4][32]` clamped cubic table: third over six, second over two,
    /// first derivative, then value.
    #[must_use]
    pub fn polynomial(&self) -> &[f32] {
        &self.polynomial
    }

    /// Gauss-Legendre nodes mapped to `[0, 1]`.
    #[must_use]
    pub const fn nodes(&self) -> &[f32; QUADRATURE_NODES] {
        &self.nodes
    }
}
