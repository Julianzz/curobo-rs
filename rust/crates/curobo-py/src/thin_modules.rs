// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin Python-facing support over `curobo-core`: runtime flag snapshots,
//! dependency-free YAML configuration IO, structured logging, and host-clock
//! timing.
//!
//! `curobo_py.runtime` keeps the Python package's writable module flags; every
//! native snapshot reads them into a fresh [`RuntimeFlags`] value. CUDA-named
//! flags are recorded as no-effect in stage 1 and never alter non-CUDA
//! behavior. YAML parsing and rendering use [`curobo_core::config_io`] rather
//! than PyYAML, and records flow through [`curobo_core::Logger`]. The host
//! timer uses [`StdEventClock`] and never imports torch.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use curobo_core::{
    ConfigError, ConfigValue, CudaEventTimer, Field, LogLevel, LogRecord, Logger, RecordingSink,
    RuntimeFlags, StdEventClock, TimerError, load_config_file, write_config_file,
};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::error::value_error;

/// CUDA-named runtime flags recorded as no-effect in stage 1.
pub(crate) const CUDA_NO_EFFECT_FLAGS: [&str; 6] = [
    "cuda_event_timers",
    "cuda_graph_reset",
    "cuda_graphs",
    "cuda_streams",
    "debug_cuda_compile",
    "debug_cuda_graphs",
];

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn module_bool(module: &Bound<'_, PyModule>, name: &str) -> PyResult<bool> {
    let value = module.getattr(name)?;
    if !value.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "curobo_py: runtime.{name} must be a bool, got {}",
            type_name(&value)
        )));
    }
    Ok(value.cast::<PyBool>()?.is_true())
}

fn module_cache_dir(module: &Bound<'_, PyModule>) -> PyResult<String> {
    let value = module.getattr("cache_dir")?;
    if !value.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(format!(
            "curobo_py: runtime.cache_dir must be a str, got {}",
            type_name(&value)
        )));
    }
    value.extract::<String>()
}

/// Read the 16 public `curobo_py.runtime` flags into a fresh [`RuntimeFlags`].
///
/// Returns a dict with the 16 flags under `flags`, `log_level` and
/// `profiling_enabled` derived from the Rust snapshot, and `cuda_no_effect`
/// naming the CUDA-named flags that stage 1 records without effect.
#[pyfunction]
pub(crate) fn runtime_snapshot<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let module = py.import("curobo_py.runtime")?;
    let flags = RuntimeFlags {
        cache_dir: Some(PathBuf::from(module_cache_dir(&module)?)),
        cuda_event_timers: module_bool(&module, "cuda_event_timers")?,
        cuda_graph_reset: module_bool(&module, "cuda_graph_reset")?,
        cuda_graphs: module_bool(&module, "cuda_graphs")?,
        cuda_streams: module_bool(&module, "cuda_streams")?,
        debug: module_bool(&module, "debug")?,
        debug_cuda_compile: module_bool(&module, "debug_cuda_compile")?,
        debug_cuda_graphs: module_bool(&module, "debug_cuda_graphs")?,
        debug_nan: module_bool(&module, "debug_nan")?,
        debug_timers: module_bool(&module, "debug_timers")?,
        debug_trajopt: module_bool(&module, "debug_trajopt")?,
        profiler: module_bool(&module, "profiler")?,
        skip_checks: module_bool(&module, "skip_checks")?,
        torch_compile: module_bool(&module, "torch_compile")?,
        torch_compile_slow: module_bool(&module, "torch_compile_slow")?,
        torch_jit: module_bool(&module, "torch_jit")?,
        kernel_launch_sm_count: None,
    };

    let values = PyDict::new(py);
    values.set_item(
        "cache_dir",
        flags
            .cache_dir
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
    )?;
    values.set_item("cuda_event_timers", flags.cuda_event_timers)?;
    values.set_item("cuda_graph_reset", flags.cuda_graph_reset)?;
    values.set_item("cuda_graphs", flags.cuda_graphs)?;
    values.set_item("cuda_streams", flags.cuda_streams)?;
    values.set_item("debug", flags.debug)?;
    values.set_item("debug_cuda_compile", flags.debug_cuda_compile)?;
    values.set_item("debug_cuda_graphs", flags.debug_cuda_graphs)?;
    values.set_item("debug_nan", flags.debug_nan)?;
    values.set_item("debug_timers", flags.debug_timers)?;
    values.set_item("debug_trajopt", flags.debug_trajopt)?;
    values.set_item("profiler", flags.profiler)?;
    values.set_item("skip_checks", flags.skip_checks)?;
    values.set_item("torch_compile", flags.torch_compile)?;
    values.set_item("torch_compile_slow", flags.torch_compile_slow)?;
    values.set_item("torch_jit", flags.torch_jit)?;

    let snapshot = PyDict::new(py);
    snapshot.set_item("flags", values)?;
    snapshot.set_item("log_level", flags.log_level().as_str())?;
    snapshot.set_item("profiling_enabled", flags.profiling_enabled())?;
    snapshot.set_item("cuda_no_effect", PyList::new(py, CUDA_NO_EFFECT_FLAGS)?)?;
    Ok(snapshot)
}

fn config_value_to_py<'py>(py: Python<'py>, value: &ConfigValue) -> PyResult<Bound<'py, PyAny>> {
    match value {
        ConfigValue::Null => Ok(py.None().into_bound(py)),
        ConfigValue::Bool(flag) => Ok(PyBool::new(py, *flag).to_owned().into_any()),
        ConfigValue::Integer(integer) => Ok(PyInt::new(py, *integer).into_any()),
        ConfigValue::Float(number) => Ok(PyFloat::new(py, f64::from(*number)).into_any()),
        ConfigValue::String(text) => Ok(PyString::new(py, text).into_any()),
        ConfigValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(config_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        ConfigValue::Map(entries) => {
            let dictionary = PyDict::new(py);
            for (key, item) in entries {
                dictionary.set_item(key, config_value_to_py(py, item)?)?;
            }
            Ok(dictionary.into_any())
        }
    }
}

fn py_to_config_value(value: &Bound<'_, PyAny>) -> PyResult<ConfigValue> {
    if value.is_none() {
        return Ok(ConfigValue::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(ConfigValue::Bool(value.cast::<PyBool>()?.is_true()));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(ConfigValue::String(value.extract::<String>()?));
    }
    if value.is_instance_of::<PyInt>() {
        let integer = value.extract::<i64>().map_err(|error| {
            PyValueError::new_err(format!("curobo_py: YAML integer out of range: {error}"))
        })?;
        return Ok(ConfigValue::Integer(integer));
    }
    if value.is_instance_of::<PyFloat>() {
        let number = value.extract::<f64>()?;
        if number.is_finite() && number.abs() > f64::from(f32::MAX) {
            return Err(PyValueError::new_err(format!(
                "curobo_py: YAML float {number} is outside float32 range"
            )));
        }
        return Ok(ConfigValue::Float(number as f32));
    }
    if value.is_instance_of::<PyDict>() {
        let dictionary = value.cast::<PyDict>()?;
        let mut entries = Vec::with_capacity(dictionary.len());
        for (key, item) in dictionary.iter() {
            let key = key.extract::<String>().map_err(|_| {
                PyValueError::new_err("curobo_py: YAML mapping keys must be strings")
            })?;
            entries.push((key, py_to_config_value(&item)?));
        }
        return Ok(ConfigValue::Map(entries));
    }
    if value.is_instance_of::<PyList>() {
        let list = value.cast::<PyList>()?;
        let items = list
            .iter()
            .map(|item| py_to_config_value(&item))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(ConfigValue::List(items));
    }
    if value.is_instance_of::<PyTuple>() {
        let tuple = value.cast::<PyTuple>()?;
        let items = tuple
            .iter()
            .map(|item| py_to_config_value(&item))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(ConfigValue::List(items));
    }
    Err(PyValueError::new_err(format!(
        "curobo_py: unsupported YAML value type {}",
        type_name(value)
    )))
}

fn map_config_error(error: ConfigError, context: &str) -> PyErr {
    match error {
        ConfigError::Io { path, message } => {
            let detail = format!("curobo_py: {context}: failed to access {path}: {message}");
            if Path::new(&path).exists() {
                PyOSError::new_err(detail)
            } else {
                PyFileNotFoundError::new_err(detail)
            }
        }
        ConfigError::Parse { path, message } => PyValueError::new_err(format!(
            "curobo_py: {context}: invalid YAML in {path}: {message}"
        )),
    }
}

/// Load a YAML file through `curobo_core::config_io` into Python objects.
///
/// Missing files raise `FileNotFoundError`, malformed YAML raises `ValueError`.
#[pyfunction]
pub(crate) fn config_load_file<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
    let value = load_config_file(path).map_err(|error| map_config_error(error, "load_yaml"))?;
    config_value_to_py(py, &value)
}

/// Write a Python mapping to YAML through `curobo_core::config_io`.
#[pyfunction]
pub(crate) fn config_write_file(data: &Bound<'_, PyAny>, path: &str) -> PyResult<()> {
    let value = py_to_config_value(data)?;
    write_config_file(&value, path).map_err(|error| map_config_error(error, "write_yaml"))
}

fn parse_log_level(name: &str) -> PyResult<LogLevel> {
    match name.to_ascii_lowercase().as_str() {
        "error" => Ok(LogLevel::Error),
        "warn" | "warning" => Ok(LogLevel::Warn),
        "info" => Ok(LogLevel::Info),
        "debug" => Ok(LogLevel::Debug),
        _ => Err(PyValueError::new_err(format!(
            "curobo_py: log level must be one of [error, warn, info, debug]; got {name:?}"
        ))),
    }
}

/// Deliver one record through a `curobo_core::Logger` and return its rendered
/// lines for the Python layer to write to `sys.stderr`.
#[pyfunction]
pub(crate) fn log_message(
    level: &str,
    min_level: &str,
    logger_name: &str,
    message: &str,
) -> PyResult<Vec<String>> {
    let record_level = parse_log_level(level)?;
    let threshold = parse_log_level(min_level)?;
    let sink = Arc::new(RecordingSink::new());
    let logger = Logger::with_min_level(sink.clone(), threshold);
    logger.log(LogRecord::new(
        record_level,
        "curobo",
        message,
        [Field::string("logger", logger_name)],
    ));
    Ok(sink.take().iter().map(ToString::to_string).collect())
}

fn timer_error(error: TimerError) -> PyErr {
    value_error("profiling timer", error)
}

/// Host-clock timer backing `curobo_py.profiling.CudaEventTimer`.
///
/// The timer always measures host time in stage 1; CUDA runtime flags never
/// disable it.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct HostClockTimer {
    timer: CudaEventTimer<StdEventClock>,
}

#[pymethods]
impl HostClockTimer {
    #[new]
    fn new() -> Self {
        Self {
            timer: CudaEventTimer::new(StdEventClock, true),
        }
    }

    fn start(&mut self) {
        self.timer.start();
    }

    fn checkpoint(&mut self, name: &str) -> PyResult<()> {
        self.timer.checkpoint(name).map_err(timer_error)?;
        Ok(())
    }

    #[pyo3(signature = (final_interval=None))]
    fn stop(&mut self, final_interval: Option<&str>) -> PyResult<f32> {
        self.timer.stop(final_interval).map_err(timer_error)
    }

    #[getter]
    fn intervals(&self) -> BTreeMap<String, f32> {
        self.timer
            .intervals()
            .iter()
            .map(|(name, value)| (name.clone(), *value))
            .collect()
    }
}
