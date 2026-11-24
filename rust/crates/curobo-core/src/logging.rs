// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Structured, sink-based logging.
//!
//! The port has no global logger and no global mutable state: a [`Logger`] owns
//! its sink and severity threshold, and callers pass it explicitly (usually
//! inside a [`crate::RuntimeContext`]). A record is structural - target,
//! message, and named fields - and renders to one deterministic key=value line,
//! so a log file and a captured record read the same.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Severity of a structured log record.
///
/// Variants are ordered from most to least severe so a logger can compare a
/// record against its threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogLevel {
    /// A failure that needs operator attention.
    Error,
    /// A recoverable or suspicious condition.
    Warn,
    /// Normal progress.
    Info,
    /// Diagnostic detail, enabled by a debug flag.
    Debug,
}

impl LogLevel {
    /// Upper-case name used in structured output.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Value of a named log field.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    /// Boolean flag.
    Bool(bool),
    /// Integer count or index.
    Integer(i64),
    /// Float32 measurement, in the port's SI units.
    Float(f32),
    /// Text.
    String(String),
}

impl fmt::Display for FieldValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(value) => write!(formatter, "{value}"),
            Self::Integer(value) => write!(formatter, "{value}"),
            Self::Float(value) => write!(formatter, "{value:?}"),
            // Strings are quoted so a field cannot be confused with the next key.
            Self::String(value) => write!(formatter, "{value:?}"),
        }
    }
}

/// One named field of a log record.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    key: &'static str,
    value: FieldValue,
}

impl Field {
    /// Build a field from a static key and any supported value.
    #[must_use]
    pub fn new(key: &'static str, value: FieldValue) -> Self {
        Self { key, value }
    }

    /// Boolean field.
    #[must_use]
    pub fn bool(key: &'static str, value: bool) -> Self {
        Self::new(key, FieldValue::Bool(value))
    }

    /// Integer field.
    #[must_use]
    pub fn integer(key: &'static str, value: i64) -> Self {
        Self::new(key, FieldValue::Integer(value))
    }

    /// Float32 field.
    #[must_use]
    pub fn float(key: &'static str, value: f32) -> Self {
        Self::new(key, FieldValue::Float(value))
    }

    /// String field.
    #[must_use]
    pub fn string(key: &'static str, value: impl Into<String>) -> Self {
        Self::new(key, FieldValue::String(value.into()))
    }

    /// Field key.
    #[must_use]
    pub fn key(&self) -> &'static str {
        self.key
    }

    /// Field value.
    #[must_use]
    pub fn value(&self) -> &FieldValue {
        &self.value
    }
}

/// One structured event.
#[derive(Clone, Debug, PartialEq)]
pub struct LogRecord {
    level: LogLevel,
    target: &'static str,
    message: String,
    fields: Vec<Field>,
}

impl LogRecord {
    /// Build a record.
    pub fn new(
        level: LogLevel,
        target: &'static str,
        message: impl Into<String>,
        fields: impl IntoIterator<Item = Field>,
    ) -> Self {
        Self {
            level,
            target,
            message: message.into(),
            fields: fields.into_iter().collect(),
        }
    }

    /// Severity.
    #[must_use]
    pub fn level(&self) -> LogLevel {
        self.level
    }

    /// Logger target, usually a dotted module name such as "curobo.servo".
    #[must_use]
    pub fn target(&self) -> &'static str {
        self.target
    }

    /// Human-readable message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Named fields in insertion order.
    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }
}

impl fmt::Display for LogRecord {
    /// Render the record as one key=value line.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "level={} target={} msg={:?}",
            self.level, self.target, self.message
        )?;
        for field in &self.fields {
            write!(formatter, " {}={}", field.key, field.value)?;
        }
        Ok(())
    }
}

/// Destination of log records.
pub trait LogSink: Send + Sync {
    /// Deliver one record.
    fn log(&self, record: &LogRecord);
}

/// Sink that discards every record.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullSink;

impl LogSink for NullSink {
    fn log(&self, _record: &LogRecord) {}
}

/// Sink that writes one structured line per record to standard error.
#[derive(Clone, Copy, Debug, Default)]
pub struct StderrSink;

impl LogSink for StderrSink {
    fn log(&self, record: &LogRecord) {
        eprintln!("{record}");
    }
}

/// Sink that keeps records in memory for tests and in-process inspection.
#[derive(Debug, Default)]
pub struct RecordingSink {
    records: Mutex<Vec<LogRecord>>,
}

impl RecordingSink {
    /// Empty recording sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Collected records.
    #[must_use]
    pub fn records(&self) -> Vec<LogRecord> {
        self.lock().clone()
    }

    /// Remove and return the collected records.
    pub fn take(&self) -> Vec<LogRecord> {
        std::mem::take(&mut self.lock())
    }

    /// Number of collected records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether no record has been collected.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    fn lock(&self) -> MutexGuard<'_, Vec<LogRecord>> {
        // Logging must not fail a request: a poisoned lock still holds its records.
        self.records
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

impl LogSink for RecordingSink {
    fn log(&self, record: &LogRecord) {
        self.lock().push(record.clone());
    }
}

/// Explicit logger: a sink plus the least severe level it accepts.
#[derive(Clone)]
pub struct Logger {
    sink: Arc<dyn LogSink>,
    min_level: LogLevel,
}

impl Logger {
    /// Logger that accepts [`LogLevel::Info`] and above.
    #[must_use]
    pub fn new(sink: Arc<dyn LogSink>) -> Self {
        Self::with_min_level(sink, LogLevel::Info)
    }

    /// Logger with an explicit threshold.
    #[must_use]
    pub fn with_min_level(sink: Arc<dyn LogSink>, min_level: LogLevel) -> Self {
        Self { sink, min_level }
    }

    /// Logger that discards every record.
    #[must_use]
    pub fn null() -> Self {
        Self::new(Arc::new(NullSink))
    }

    /// Logger that writes structured lines to standard error.
    #[must_use]
    pub fn stderr() -> Self {
        Self::new(Arc::new(StderrSink))
    }

    /// Least severe level this logger accepts.
    #[must_use]
    pub fn min_level(&self) -> LogLevel {
        self.min_level
    }

    /// Whether a record at "level" would be delivered.
    #[must_use]
    pub fn enabled(&self, level: LogLevel) -> bool {
        level <= self.min_level
    }

    /// Deliver a record, returning whether it was accepted.
    pub fn log(&self, record: LogRecord) -> bool {
        if !self.enabled(record.level) {
            return false;
        }
        self.sink.log(&record);
        true
    }

    /// Log an error.
    pub fn error(
        &self,
        target: &'static str,
        message: impl Into<String>,
        fields: impl IntoIterator<Item = Field>,
    ) -> bool {
        self.log(LogRecord::new(LogLevel::Error, target, message, fields))
    }

    /// Log a warning.
    pub fn warn(
        &self,
        target: &'static str,
        message: impl Into<String>,
        fields: impl IntoIterator<Item = Field>,
    ) -> bool {
        self.log(LogRecord::new(LogLevel::Warn, target, message, fields))
    }

    /// Log normal progress.
    pub fn info(
        &self,
        target: &'static str,
        message: impl Into<String>,
        fields: impl IntoIterator<Item = Field>,
    ) -> bool {
        self.log(LogRecord::new(LogLevel::Info, target, message, fields))
    }

    /// Log diagnostic detail.
    pub fn debug(
        &self,
        target: &'static str,
        message: impl Into<String>,
        fields: impl IntoIterator<Item = Field>,
    ) -> bool {
        self.log(LogRecord::new(LogLevel::Debug, target, message, fields))
    }
}

impl fmt::Debug for Logger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Logger")
            .field("min_level", &self.min_level)
            .finish_non_exhaustive()
    }
}
