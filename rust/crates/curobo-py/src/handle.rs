// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable native-handle wrapper for Python bindings.
//!
//! A [`NativeHandle`] owns a Rust solver behind a mutex, releases the GIL while
//! locking and running solver work, turns Rust panics into Python
//! `RuntimeError`s with a poisoned handle, and makes destruction idempotent so
//! stale Python objects fail loudly instead of reusing destroyed state.

use std::any::Any;
use std::fmt;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use numpy::PyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Lifecycle state of a wrapped native solver.
pub(crate) enum HandleState<T> {
    /// The wrapped value is usable.
    Ready(T),
    /// The handle was explicitly destroyed; it cannot be used again.
    Destroyed,
    /// A Rust panic poisoned the handle; it cannot be used again.
    Poisoned(String),
}

/// Error raised when a native handle cannot execute an operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HandleError {
    /// The handle has been destroyed.
    Destroyed,
    /// The current operation panicked.
    Panicked(String),
    /// A previous panic poisoned the handle.
    Poisoned(String),
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Destroyed => f.write_str("native handle has been destroyed"),
            Self::Panicked(message) => write!(f, "native handle operation panicked: {message}"),
            Self::Poisoned(message) => {
                write!(f, "native handle is poisoned after a panic: {message}")
            }
        }
    }
}

impl std::error::Error for HandleError {}

/// A reusable, Python-safe wrapper around a Rust solver value.
pub(crate) struct NativeHandle<T> {
    inner: Mutex<HandleState<T>>,
}

fn lock_state<T>(inner: &Mutex<HandleState<T>>) -> MutexGuard<'_, HandleState<T>> {
    match inner.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn destroy_locked<T>(inner: &Mutex<HandleState<T>>) -> bool {
    let mut state = lock_state(inner);
    let previous = std::mem::replace(&mut *state, HandleState::Destroyed);
    drop(state);
    match previous {
        HandleState::Ready(value) => {
            // Cleanup must never unwind through a Python destructor.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(value)));
            true
        }
        HandleState::Destroyed | HandleState::Poisoned(_) => false,
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

fn runtime_error(context: &str, error: HandleError) -> PyErr {
    PyRuntimeError::new_err(format!("curobo_py: {context}: {error}"))
}

fn run_with_state<T, R>(
    inner: &Mutex<HandleState<T>>,
    f: impl FnOnce(&mut T) -> R,
) -> Result<R, HandleError> {
    let mut state = match inner.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            let message = match &*guard {
                HandleState::Poisoned(message) => message.clone(),
                HandleState::Destroyed => return Err(HandleError::Destroyed),
                HandleState::Ready(_) => {
                    let message = "native handle mutex was poisoned by a previous panic".to_owned();
                    *guard = HandleState::Poisoned(message.clone());
                    message
                }
            };
            return Err(HandleError::Poisoned(message));
        }
    };

    let panic = match &mut *state {
        HandleState::Ready(value) => {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(value))) {
                Ok(result) => return Ok(result),
                Err(payload) => panic_message(payload),
            }
        }
        HandleState::Destroyed => return Err(HandleError::Destroyed),
        HandleState::Poisoned(message) => return Err(HandleError::Poisoned(message.clone())),
    };

    *state = HandleState::Poisoned(panic.clone());
    Err(HandleError::Panicked(panic))
}

impl<T> NativeHandle<T> {
    /// Wrap an initial solver value.
    pub(crate) fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(HandleState::Ready(value)),
        }
    }

    /// Destroy the wrapped value. Idempotent; returns whether a ready value was
    /// dropped. Never touches Python state, so it is safe during interpreter
    /// shutdown.
    pub(crate) fn destroy(&self) -> bool {
        destroy_locked(&self.inner)
    }
}

impl<T: Send> NativeHandle<T> {
    /// Release the GIL, lock the handle, and run `f` against the wrapped value.
    ///
    /// Only owned data, `f`, and a shared reference to the handle's mutex cross
    /// the detach boundary; the mutex is locked inside `Python::detach`. A
    /// panic inside `f` is caught, the handle becomes [`HandleState::Poisoned`],
    /// and the failure is returned as a `RuntimeError` preserving the panic
    /// text instead of escaping as a PyO3 `PanicException`.
    pub(crate) fn with<R>(
        &self,
        py: Python<'_>,
        context: &str,
        f: impl FnOnce(&mut T) -> R + Send,
    ) -> PyResult<R>
    where
        R: Send,
    {
        let inner = &self.inner;
        let outcome = py.detach(move || run_with_state(inner, f));
        outcome.map_err(|error| runtime_error(context, error))
    }

    /// Release the GIL while destroying the wrapped value.
    pub(crate) fn destroy_detached(&self, py: Python<'_>) -> bool {
        let inner = &self.inner;
        py.detach(move || destroy_locked(inner))
    }
}

/// Best-effort cleanup for Python `__del__`/`Drop` paths.
///
/// Cleanup is pure Rust and never raises, so it remains safe if the Python
/// interpreter is already shutting down.
pub(crate) fn destroy_on_del<T>(handle: &NativeHandle<T>) -> bool {
    handle.destroy()
}

/// Convert a Rust `f32` vector into a contiguous float32 NumPy array.
pub(crate) fn f32_array<'py>(py: Python<'py>, values: Vec<f32>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, values)
}

// Compile-time assertions for solver types that native handles wrap.
#[allow(dead_code)]
fn assert_wrapped_solver_types_are_send() {
    fn assert_send<T: Send>() {}
    fn assert_handle<T: Send>() {
        assert_send::<NativeHandle<T>>();
        fn assert_sync<S: Sync>() {}
        assert_sync::<NativeHandle<T>>();
    }

    assert_send::<curobo_kinematics::Kinematics>();
    assert_send::<curobo_solver::IkSolver>();
    assert_send::<curobo_solver::TrajOptSolver>();
    assert_send::<curobo_solver::MpcController>();
    assert_send::<curobo_motion::MotionPlanner>();
    assert_send::<curobo_motion::BatchMotionPlanner>();
    assert_send::<curobo_perception::Mapper>();

    assert_handle::<curobo_kinematics::Kinematics>();
    assert_handle::<curobo_solver::IkSolver>();
    assert_handle::<curobo_solver::TrajOptSolver>();
    assert_handle::<curobo_solver::MpcController>();
    assert_handle::<curobo_motion::MotionPlanner>();
    assert_handle::<curobo_motion::BatchMotionPlanner>();
    assert_handle::<curobo_perception::Mapper>();
}

struct ProbeState {
    values: Vec<f32>,
}

/// Internal test handle exposed through `curobo_py._native` for QA probes.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeHandleProbe {
    handle: NativeHandle<ProbeState>,
}

impl Drop for NativeHandleProbe {
    fn drop(&mut self) {
        // Rust destructor equivalent of Python __del__; pure Rust cleanup is
        // safe when the interpreter is shutting down.
        destroy_on_del(&self.handle);
    }
}

#[pymethods]
impl NativeHandleProbe {
    #[new]
    #[pyo3(signature = (values=None))]
    fn new(values: Option<Vec<f32>>) -> Self {
        let values = values.unwrap_or_else(|| vec![0.0, 1.0, 2.0, 3.0]);
        Self {
            handle: NativeHandle::new(ProbeState { values }),
        }
    }

    fn echo<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let values = self
            .handle
            .with(py, "handle probe echo", |state| state.values.clone())?;
        Ok(f32_array(py, values))
    }

    fn scale<'py>(&self, py: Python<'py>, factor: f32) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let values = self.handle.with(py, "handle probe scale", move |state| {
            for value in &mut state.values {
                *value *= factor;
            }
            state.values.clone()
        })?;
        Ok(f32_array(py, values))
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }

    fn is_destroyed(&self) -> bool {
        matches!(&*lock_state(&self.handle.inner), HandleState::Destroyed)
    }

    fn panic_for_test(&self, py: Python<'_>) -> PyResult<()> {
        self.handle.with(py, "handle probe panic", |_state| -> () {
            panic!("injected handle probe panic");
        })
    }

    fn sleep_ms(&self, py: Python<'_>, millis: u64) -> PyResult<()> {
        self.handle.with(py, "handle probe sleep", move |_state| {
            std::thread::sleep(Duration::from_millis(millis));
        })
    }

    fn __del__(&self) {
        // Guarded for interpreter shutdown: pure Rust cleanup, no Python calls
        // and no exception path.
        destroy_on_del(&self.handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};
    use pyo3::panic::PanicException;

    struct Probe {
        value: f32,
        panic_on_call: bool,
    }

    fn assert_runtime_error(error: &PyErr, py: Python<'_>, expected: &str) {
        assert!(
            error.is_instance_of::<PyRuntimeError>(py),
            "expected RuntimeError, got {error}"
        );
        assert!(
            !error.is_instance_of::<PanicException>(py),
            "PanicException escaped handle conversion: {error}"
        );
        let text = error.to_string();
        assert!(
            text.contains(expected),
            "error text {text:?} does not preserve {expected:?}"
        );
    }

    #[test]
    fn destroy_is_idempotent_and_use_after_destroy_is_runtime_error() {
        let handle = NativeHandle::new(Probe {
            value: 1.0,
            panic_on_call: false,
        });
        Python::initialize();
        Python::attach(|py| {
            let value = handle
                .with(py, "test handle", |probe| {
                    probe.value += 1.0;
                    probe.value
                })
                .expect("ready handle must run");
            assert_eq!(value, 2.0);

            assert!(handle.destroy());
            assert!(
                !handle.destroy(),
                "second destroy must succeed idempotently"
            );

            let error = handle
                .with(py, "test handle", |probe| probe.value)
                .expect_err("destroyed handle must fail");
            assert_runtime_error(&error, py, "native handle has been destroyed");
        });
    }

    #[test]
    fn injected_panic_poisons_handle_and_maps_to_runtime_error() {
        let handle = NativeHandle::new(Probe {
            value: 4.0,
            panic_on_call: true,
        });
        Python::initialize();
        Python::attach(|py| {
            let error = handle
                .with(py, "panic test", |probe| {
                    if probe.panic_on_call {
                        panic!("injected handle test panic");
                    }
                    probe.value
                })
                .expect_err("panic must become a Python error");
            assert_runtime_error(&error, py, "injected handle test panic");

            {
                let state = handle
                    .inner
                    .lock()
                    .expect("caught panic must not poison the mutex");
                assert!(
                    matches!(&*state, HandleState::Poisoned(message)
                        if message.contains("injected handle test panic")),
                    "handle must be poisoned after a panic"
                );
            }

            let error = handle
                .with(py, "panic test", |probe| probe.value)
                .expect_err("poisoned handle must fail");
            assert_runtime_error(&error, py, "injected handle test panic");

            assert!(!handle.destroy(), "destroy after poison stays idempotent");
            let error = handle
                .with(py, "panic test", |probe| probe.value)
                .expect_err("destroyed handle must fail");
            assert_runtime_error(&error, py, "native handle has been destroyed");
        });
    }

    #[test]
    fn outputs_are_contiguous_float32_numpy_arrays() {
        Python::initialize();
        Python::attach(|py| {
            let probe = NativeHandleProbe::new(Some(vec![1.0, 2.0, 3.0]));
            let array = probe.echo(py).expect("echo must return a numpy array");
            assert_eq!(array.shape(), &[3]);
            assert!(array.is_c_contiguous());
            assert_eq!(array.readonly().as_slice().unwrap(), &[1.0, 2.0, 3.0]);

            let scaled = probe.scale(py, 2.5).expect("scale must return an array");
            assert_eq!(scaled.readonly().as_slice().unwrap(), &[2.5, 5.0, 7.5]);
        });
    }

    #[test]
    fn wrapped_solver_types_are_send() {
        assert_wrapped_solver_types_are_send();
    }
}
