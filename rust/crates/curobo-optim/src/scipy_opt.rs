// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SciPy `minimize` adapter: the public `ScipyOpt` equivalent without Python.
//!
//! [`ScipyOptConfig`] carries the Python `ScipyOptCfg` fields. Every method of
//! `scipy.optimize.minimize` the Python adapter can forward is named by
//! [`ScipyMinimizeMethod`]; the methods the port implements natively are in
//! [`SUPPORTED_SCIPY_METHODS`], and the ones it does not implement are listed
//! with a reason in [`BLOCKED_SCIPY_METHODS`] so nothing is dropped silently.
//! Requesting a blocked or unknown method returns
//! [`OptimError::UnsupportedAlgorithm`] whose message lists the supported set.
//!
//! Fidelity notes for the ported methods, where SciPy's implementation is not
//! reproduced line for line:
//!
//! - Curvature for `Newton-CG`, `dogleg`, and `trust-*` comes from central
//!   differences of the analytic gradient, because the port's objective
//!   supplies a gradient and no Hessian callback (SciPy takes an exact
//!   Hessian or Hessian-vector product).
//! - Bounds are enforced by clipping every candidate into the action box.
//!   SciPy's trust-region methods and `CG` do the same; `L-BFGS-B` keeps the
//!   projected gradient and the box-limited step.
//! - `trust-krylov` builds its Krylov subspace by Lanczos tridiagonalization
//!   and solves the tridiagonal trust-region subproblem exactly.
//! - Constraints are consumed by `SLSQP` (active-set QP) and `COBYLA` (linear
//!   model with an L1 penalty), the two constrained methods the port supports.
//!   The other methods ignore constraints exactly as the Python adapter does:
//!   it passes `constraints=` only to SLSQP, COBYLA, COBYQA, and `trust-constr`.
//! - `use_float64_on_cpu` is accepted for config compatibility. The port
//!   evaluates in `f32` only (double precision is out of scope for the port),
//!   so the flag has no effect and SLSQP does not auto-enable it as Python does.
//! - Tolerance defaults are SciPy's values where they are representable in
//!   `f32`; `ftol` defaults to `1e-8` because SciPy's `2.22e-9` is below `f32`
//!   resolution.

use crate::adapter::{
    AdapterLayout, AdapterOutcome, BoxBounds, ConstraintSet, Constraints, SolverType, check_seed,
};
use crate::error::OptimError;
use crate::line_search::Objective;
use crate::{scipy_derivative_free, scipy_quasi_newton, scipy_sqp, scipy_trust_region};

/// Method names `scipy.optimize.minimize` accepts, with the port's support
/// status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScipyMinimizeMethod {
    /// Derivative-free simplex.
    NelderMead,
    /// Derivative-free direction set with Brent line minimization.
    Powell,
    /// Nonlinear conjugate gradient.
    Cg,
    /// Dense inverse-Hessian quasi-Newton.
    Bfgs,
    /// Truncated Newton with a conjugate-gradient subproblem.
    NewtonCg,
    /// Limited-memory BFGS with box bounds.
    LbfgsB,
    /// Derivative-free linear-model trust region with an L1 penalty.
    Cobyla,
    /// Sequential quadratic programming with an active-set QP.
    Slsqp,
    /// Dogleg trust region on the quadratic model.
    Dogleg,
    /// Steihaug-CG trust region.
    TrustNcg,
    /// Dense eigen-decomposition trust region.
    TrustExact,
    /// Lanczos-Krylov trust region.
    TrustKrylov,
    /// Blocked: SciPy's Fortran active-set truncated Newton.
    Tnc,
    /// Blocked: quadratic interpolation models.
    Cobyqa,
    /// Blocked: constrained interior-point trust region.
    TrustConstr,
}

/// Methods the port implements natively, in SciPy's documented order.
pub const SUPPORTED_SCIPY_METHODS: &str = "Nelder-Mead, Powell, CG, BFGS, Newton-CG, L-BFGS-B, COBYLA, SLSQP, dogleg, trust-ncg, \
     trust-exact, trust-krylov";

/// Methods the port does not implement, each with the reason it is blocked.
pub const BLOCKED_SCIPY_METHODS: &[(&str, &str)] = &[
    (
        "TNC",
        "SciPy's TNC is the Fortran active-set truncated-Newton routine; the port's \
         Newton-CG and L-BFGS-B cover the same objective class",
    ),
    (
        "COBYQA",
        "quadratic interpolation models with a trust region (SciPy >= 1.14) are not ported",
    ),
    (
        "trust-constr",
        "the constrained interior-point trust-region algorithm is not ported; SLSQP and \
         COBYLA cover constrained problems",
    ),
];

impl ScipyMinimizeMethod {
    /// Every method name in SciPy's documented order.
    pub const ALL: [Self; 15] = [
        Self::NelderMead,
        Self::Powell,
        Self::Cg,
        Self::Bfgs,
        Self::NewtonCg,
        Self::LbfgsB,
        Self::Tnc,
        Self::Cobyla,
        Self::Cobyqa,
        Self::Slsqp,
        Self::TrustConstr,
        Self::Dogleg,
        Self::TrustNcg,
        Self::TrustExact,
        Self::TrustKrylov,
    ];

    /// The method name as `scipy.optimize.minimize` spells it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NelderMead => "Nelder-Mead",
            Self::Powell => "Powell",
            Self::Cg => "CG",
            Self::Bfgs => "BFGS",
            Self::NewtonCg => "Newton-CG",
            Self::LbfgsB => "L-BFGS-B",
            Self::Tnc => "TNC",
            Self::Cobyla => "COBYLA",
            Self::Cobyqa => "COBYQA",
            Self::Slsqp => "SLSQP",
            Self::TrustConstr => "trust-constr",
            Self::Dogleg => "dogleg",
            Self::TrustNcg => "trust-ncg",
            Self::TrustExact => "trust-exact",
            Self::TrustKrylov => "trust-krylov",
        }
    }

    /// Whether the port implements this method.
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::Tnc | Self::Cobyqa | Self::TrustConstr)
    }

    /// The reason this method is blocked, when it is.
    pub fn blocked_reason(self) -> Option<&'static str> {
        BLOCKED_SCIPY_METHODS
            .iter()
            .find(|(name, _)| *name == self.name())
            .map(|(_, reason)| *reason)
    }

    /// Parses a `scipy_minimize_method` value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::UnsupportedAlgorithm`] naming the requested method
    /// and listing [`SUPPORTED_SCIPY_METHODS`] for an unknown or blocked one.
    pub fn from_name(name: &str) -> Result<Self, OptimError> {
        let method = Self::ALL
            .iter()
            .copied()
            .find(|method| method.name() == name)
            .ok_or_else(|| OptimError::UnsupportedAlgorithm {
                name: name.to_string(),
                supported: SUPPORTED_SCIPY_METHODS,
            })?;
        if method.is_supported() {
            Ok(method)
        } else {
            Err(OptimError::UnsupportedAlgorithm {
                name: name.to_string(),
                supported: SUPPORTED_SCIPY_METHODS,
            })
        }
    }
}

/// The Python `scipy_minimize_kwargs` dictionary, typed.
///
/// Python forwards the dict to `scipy.optimize.minimize` alongside the
/// per-method `options` the adapter hardcodes (`maxiter`, and `ftol`/`gtol` for
/// L-BFGS-B). Each field is the `None` default of "not supplied", so the
/// per-method SciPy default is used.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScipyMinimizeKwargs {
    /// `options["maxiter"]`; `None` uses the configured `num_iters`.
    pub maxiter: Option<usize>,
    /// `options["ftol"]`.
    pub ftol: Option<f32>,
    /// `options["gtol"]`.
    pub gtol: Option<f32>,
    /// `options["xtol"]`.
    pub xtol: Option<f32>,
    /// `options["xatol"]` of Nelder-Mead.
    pub xatol: Option<f32>,
    /// `options["fatol"]` of Nelder-Mead.
    pub fatol: Option<f32>,
    /// `options["rhobeg"]` of COBYLA.
    pub rhobeg: Option<f32>,
    /// `options["rhoend"]` of COBYLA.
    pub rhoend: Option<f32>,
    /// Top-level `tol` argument of `minimize`.
    pub tol: Option<f32>,
}

impl ScipyMinimizeKwargs {
    /// `ftol` with the top-level `tol` as the fallback, then `default`.
    pub(crate) fn ftol(&self, default: f32) -> f32 {
        self.ftol.or(self.tol).unwrap_or(default)
    }

    /// `gtol` with the top-level `tol` as the fallback, then `default`.
    pub(crate) fn gtol(&self, default: f32) -> f32 {
        self.gtol.or(self.tol).unwrap_or(default)
    }

    /// `xtol` with the top-level `tol` as the fallback, then `default`.
    pub(crate) fn xtol(&self, default: f32) -> f32 {
        self.xtol.or(self.tol).unwrap_or(default)
    }
}

/// Flat configuration for [`ScipyOpt`], mirroring the Python `ScipyOptCfg`
/// fields of the same names.
#[derive(Debug, Clone, PartialEq)]
pub struct ScipyOptConfig {
    /// Iteration budget forwarded as the method's `maxiter`.
    pub num_iters: usize,
    /// Registry value; always [`SolverType::Scipy`] for this adapter.
    pub solver_type: SolverType,
    /// Name the optimizer is registered under, `"scipy"` in Python.
    pub solver_name: String,
    /// Python toggles its debug recorder with this; the port has no recorder.
    pub store_debug: bool,
    /// Number of optimization problems; the SciPy adapter accepts only one.
    pub num_problems: usize,
    /// Particles per problem; forwarded to the rollout batch in Python.
    pub num_particles: usize,
    /// Python synchronizes CUDA timing with this; the port has no CUDA timing.
    pub sync_cuda_time: bool,
    /// Python selects COO sparse cost assembly with this; not used here.
    pub use_coo_sparse: bool,
    /// Scale applied to the tiled action bounds.
    pub step_scale: f32,
    /// Inner iterations per outer iteration, used by [`ScipyOpt::outer_iters`].
    pub inner_iters: usize,
    /// The Python `_num_rollout_instances`; one objective is attached here.
    pub num_rollout_instances: usize,
    /// `scipy_minimize_method`: the `minimize` method to emulate.
    pub scipy_minimize_method: ScipyMinimizeMethod,
    /// `scipy_minimize_kwargs`: per-method options.
    pub scipy_minimize_kwargs: ScipyMinimizeKwargs,
    /// Accepted for config compatibility; the port always evaluates in `f32`.
    pub use_float64_on_cpu: bool,
}

impl Default for ScipyOptConfig {
    fn default() -> Self {
        Self {
            num_iters: 100,
            solver_type: SolverType::Scipy,
            solver_name: String::from("scipy"),
            store_debug: false,
            num_problems: 1,
            num_particles: 1,
            sync_cuda_time: true,
            use_coo_sparse: true,
            step_scale: 1.0,
            inner_iters: 1,
            num_rollout_instances: 1,
            scipy_minimize_method: ScipyMinimizeMethod::Slsqp,
            scipy_minimize_kwargs: ScipyMinimizeKwargs::default(),
            use_float64_on_cpu: false,
        }
    }
}

impl ScipyOptConfig {
    /// Outer iterations, `ceil(num_iters / inner_iters)`, like the Python
    /// `outer_iters` property.
    ///
    /// # Panics
    ///
    /// Panics when `inner_iters` is zero; [`ScipyOpt::new`] rejects that first.
    pub fn outer_iters(&self) -> usize {
        self.num_iters.div_ceil(self.inner_iters)
    }
}

pub(crate) struct SolveParams<'a> {
    pub(crate) objective: &'a mut dyn Objective,
    pub(crate) bounds: &'a BoxBounds,
    pub(crate) position: Vec<f32>,
    pub(crate) max_iters: usize,
    pub(crate) kwargs: &'a ScipyMinimizeKwargs,
}

pub(crate) fn supported_algorithm(name: &str) -> OptimError {
    OptimError::UnsupportedAlgorithm {
        name: name.to_string(),
        supported: SUPPORTED_SCIPY_METHODS,
    }
}

/// SciPy-equivalent optimizer over an action tensor.
#[derive(Debug, Clone)]
pub struct ScipyOpt {
    config: ScipyOptConfig,
    layout: AdapterLayout,
    bounds: BoxBounds,
}

impl ScipyOpt {
    /// Builds the adapter for one action layout and its per-action-dimension
    /// limits.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] for `num_problems` other than one, a zero
    /// budget, or a non-positive `step_scale`, and the typed shape and
    /// configuration errors of the tiled action bounds.
    pub fn new(
        config: ScipyOptConfig,
        layout: AdapterLayout,
        action_bound_lows: Vec<f32>,
        action_bound_highs: Vec<f32>,
    ) -> Result<Self, OptimError> {
        layout.validate()?;
        if config.num_problems != 1 {
            return Err(OptimError::Config {
                field: "num_problems",
                requirement: "1 for ScipyOpt",
                value: config.num_problems as f32,
            });
        }
        if config.num_iters == 0 {
            return Err(OptimError::Budget {
                field: "num_iters",
                requirement: "positive",
                value: 0,
            });
        }
        if config.inner_iters == 0 {
            return Err(OptimError::Budget {
                field: "inner_iters",
                requirement: "positive",
                value: 0,
            });
        }
        if config.num_rollout_instances == 0 {
            return Err(OptimError::Config {
                field: "num_rollout_instances",
                requirement: "positive",
                value: 0.0,
            });
        }
        let bounds = BoxBounds::new(
            action_bound_lows,
            action_bound_highs,
            layout,
            config.step_scale,
        )?;
        Ok(Self {
            config,
            layout,
            bounds,
        })
    }

    /// The validated configuration.
    pub fn config(&self) -> &ScipyOptConfig {
        &self.config
    }

    /// The action layout the adapter was built for.
    pub fn layout(&self) -> AdapterLayout {
        self.layout
    }

    /// Tiled lower limits, `opt_dim` long.
    pub fn bounds_lows(&self) -> &[f32] {
        self.bounds.lows()
    }

    /// Tiled upper limits, `opt_dim` long.
    pub fn bounds_highs(&self) -> &[f32] {
        self.bounds.highs()
    }

    /// `solver_names` of the Python adapter: the configured solver name.
    pub fn solver_names(&self) -> [&str; 1] {
        [self.config.solver_name.as_str()]
    }

    /// Outer iterations of the configured budget.
    pub fn outer_iters(&self) -> usize {
        self.config.outer_iters()
    }

    /// Minimizes `objective` from `seed` with no inequality constraints.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for a seed of the wrong length,
    /// [`OptimError::UnsupportedAlgorithm`] for a blocked method, and the
    /// method's typed numerical failures.
    pub fn optimize(
        &mut self,
        objective: &mut dyn Objective,
        seed: &[f32],
    ) -> Result<AdapterOutcome, OptimError> {
        self.optimize_with_constraints(objective, seed, None)
    }

    /// Minimizes `objective` from `seed`, with optional `c(position) >= 0`
    /// inequality constraints.
    ///
    /// # Errors
    ///
    /// As [`ScipyOpt::optimize`], plus the constraint set's typed failures.
    pub fn optimize_with_constraints(
        &mut self,
        objective: &mut dyn Objective,
        seed: &[f32],
        mut constraints: Option<&mut dyn ConstraintSet>,
    ) -> Result<AdapterOutcome, OptimError> {
        check_seed(seed, self.config.num_problems, self.layout)?;
        let method = self.config.scipy_minimize_method;
        if !method.is_supported() {
            return Err(supported_algorithm(method.name()));
        }
        let mut position = seed.to_vec();
        self.bounds.clip(&mut position);
        let params = SolveParams {
            objective,
            bounds: &self.bounds,
            position,
            max_iters: self
                .config
                .scipy_minimize_kwargs
                .maxiter
                .unwrap_or(self.config.num_iters),
            kwargs: &self.config.scipy_minimize_kwargs,
        };
        let outcome = match method {
            ScipyMinimizeMethod::NelderMead => scipy_derivative_free::nelder_mead(params),
            ScipyMinimizeMethod::Powell => scipy_derivative_free::powell(params),
            ScipyMinimizeMethod::Cobyla => {
                scipy_derivative_free::cobyla(params, Constraints::new(constraints.take()))
            }
            ScipyMinimizeMethod::Cg => scipy_quasi_newton::conjugate_gradient(params),
            ScipyMinimizeMethod::Bfgs => scipy_quasi_newton::bfgs(params),
            ScipyMinimizeMethod::LbfgsB => scipy_quasi_newton::lbfgs_b(params),
            ScipyMinimizeMethod::NewtonCg => scipy_quasi_newton::newton_cg(params),
            ScipyMinimizeMethod::Slsqp => {
                scipy_sqp::slsqp(params, Constraints::new(constraints.take()))
            }
            ScipyMinimizeMethod::Dogleg => {
                scipy_trust_region::minimize(params, scipy_trust_region::TrVariant::Dogleg)
            }
            ScipyMinimizeMethod::TrustNcg => {
                scipy_trust_region::minimize(params, scipy_trust_region::TrVariant::Steihaug)
            }
            ScipyMinimizeMethod::TrustExact => {
                scipy_trust_region::minimize(params, scipy_trust_region::TrVariant::Exact)
            }
            ScipyMinimizeMethod::TrustKrylov => {
                scipy_trust_region::minimize(params, scipy_trust_region::TrVariant::Krylov)
            }
            ScipyMinimizeMethod::Tnc
            | ScipyMinimizeMethod::Cobyqa
            | ScipyMinimizeMethod::TrustConstr => Err(supported_algorithm(method.name())),
        }?;
        Ok(AdapterOutcome {
            position: outcome.position,
            cost: vec![outcome.cost],
            iterations: outcome.iterations,
            converged: outcome.converged,
        })
    }
}
