// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One capability report per portable adapter, negotiated from the adapter.
//!
//! Every number and flag in an [`AdapterReport`] is read from the route that
//! will run the kernels, never from the T2 spike table in
//! [`DeviceProperties::declared`]: a host whose adapter is smaller than the
//! measured one reports the smaller numbers, and kernels size themselves from
//! those.
//!
//! # Routes
//!
//! [`probe_portable_adapters`] asks every route this build compiled in:
//!
//! - `cubecl-wgpu` on this host's native graphics API: Metal on Apple
//!   platforms, Vulkan elsewhere (`cargo` feature `wgpu`).
//! - `cubecl-metal` on the default Metal device (`cargo` feature `metal`,
//!   Apple platforms only; elsewhere `cubecl-metal` compiles to nothing).
//!
//! macOS therefore reports two adapters for the one GPU it has, one per route.
//! A route that cannot be probed is recorded in [`AdapterProbe::failures`] and
//! the other route's reports are still returned: one failing route never
//! removes the other. A `wgpu` route whose device cannot be opened is a failure
//! as well, because a capability report for a device that cannot run a kernel
//! would be a claim with no execution behind it.
//!
//! # Capabilities
//!
//! A report states the five rows a portable kernel plans against: device-wide
//! `f32` atomics, half-precision storage, subgroup (plane) width, workgroup
//! shared-memory size, and the number of storage buffers a shader stage may
//! bind. It also states the storage-binding and buffer byte budgets, so a
//! caller can size a tile without assuming a limit the adapter never reported.
//!
//! Driver graph capture is the T46 contract: `wgpu` records its software graph
//! and `cubecl-metal` has no `GraphDriver`, so a report's
//! [`HardwareGraphCapture`](Capability::HardwareGraphCapture) comes from
//! [`graph_capabilities`] and a Metal graph capture is refused with
//! [`CapabilityError::Missing`] before the runtime is touched. Metal still
//! passes every non-graph capability.
//!
//! [`Capability::DispatchGraph`] is not listed: it is a property of a
//! [`Backend`](crate::Backend) implementation (T42's dispatch path), not a fact
//! an adapter reports, and this crate implements no CubeCL `Backend`.
//!
//! # Adapters without subgroups
//!
//! An adapter that reports no subgroup operations states
//! [`AdapterFeatures::subgroup`] as `None`, and
//! [`WarpShuffle`](Capability::WarpShuffle) is absent from its
//! [`capabilities`](AdapterReport::capabilities). A kernel that requires plane
//! ops is then refused with [`CapabilityError::Missing`]; the portable kernels
//! must run their reduction over workgroup shared memory instead, which every
//! adapter in the report table states. The device properties fall back to a
//! plane size of `(1, 1)`, the same value [`DeviceProperties`] uses for an
//! adapter without a plane, so a kernel sizing from the report never divides by
//! a subgroup it does not have.
//!
//! # Why the plane is the route's number
//!
//! A `wgpu` [`AdapterInfo`] states a bucketed subgroup *range* — `[4, 64]` on
//! this host's Apple GPU — not the width plane ops are compiled for, and
//! `cubecl-wgpu` deliberately compiles Apple Silicon for a 32-wide plane. The
//! report therefore states the plane the route negotiated on a live device
//! ([`AdapterFeatures::subgroup`]), because that is the width a kernel must tile
//! by; stating the adapter's bucket would size a reduction for 64 lanes that do
//! not exist.

use std::fmt::{Display, Formatter};

use crate::backend::BackendKind;
use crate::capability::{Capability, CapabilityError, CapabilitySet};
use crate::device::DeviceProperties;
use crate::error::GpuError;
use crate::graph::graph_capabilities;
use crate::kernel::WorkShape;

/// Graphics API a portable adapter is reached through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdapterApi {
    /// Metal, reached directly (`cubecl-metal`) or through `wgpu`'s Metal API.
    Metal,
    /// Vulkan, reached through `cubecl-wgpu`.
    Vulkan,
    /// WebGPU, reached through `cubecl-wgpu`.
    WebGpu,
    /// A graphics API this crate does not name, such as DirectX 12 or OpenGL.
    Other,
}

impl AdapterApi {
    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            AdapterApi::Metal => "metal",
            AdapterApi::Vulkan => "vulkan",
            AdapterApi::WebGpu => "webgpu",
            AdapterApi::Other => "other",
        }
    }
}

impl Display for AdapterApi {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Device limits one adapter reports.
///
/// These are the adapter's own numbers, not a declared table. A kernel is
/// validated against them through [`AdapterReport::check`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterLimits {
    /// Maximum threads per workgroup.
    pub max_units_per_cube: u32,
    /// Maximum workgroup dimension per axis.
    pub max_cube_dim: [u32; 3],
    /// Maximum grid dimension per axis.
    pub max_cube_count: [u32; 3],
    /// Storage buffers a shader stage may bind, as the adapter states it.
    ///
    /// On `wgpu` this includes the runtime's variable-length buffer. Metal
    /// states 31 buffer slots; [`max_bindings`](Self::max_bindings) is the
    /// usable count after the runtime's reserved slot.
    pub max_storage_buffers_per_stage: u32,
    /// Storage buffers one kernel may actually bind.
    ///
    /// `wgpu` binds one more storage buffer than it lets the kernel use, and
    /// Metal reserves one slot for its per-kernel info buffer; both runtimes
    /// subtract that slot, and this field is the value they negotiate.
    pub max_bindings: u32,
    /// Workgroup shared memory (workgroup storage), in bytes.
    pub max_shared_memory_bytes: u32,
    /// Largest single storage-buffer binding, in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Largest single allocation, in bytes.
    pub max_buffer_size: u64,
    /// Widest vector load the route's compiler emits.
    pub max_vector_size: u32,
}

/// Device features one adapter reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterFeatures {
    /// Device-wide `f32` atomic add.
    pub f32_atomic_add: bool,
    /// Device-wide `f32` atomic min/max.
    ///
    /// `wgpu` states atomic add only and Metal adds no native float min/max, so
    /// both portable routes report `false`.
    pub f32_atomic_min_max: bool,
    /// Half-precision values in storage.
    pub f16_storage: bool,
    /// `[min, max]` plane width the route compiles plane ops for, or `None` when
    /// the route reports no subgroup operations; see the module documentation
    /// on the fallback and on why this is the negotiated width rather than the
    /// adapter's stated bucket.
    pub subgroup: Option<[u32; 2]>,
}

/// One adapter of one portable route, with its negotiated limits and features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterReport {
    /// Route that reached this adapter.
    pub backend: BackendKind,
    /// Graphics API the route used.
    pub api: AdapterApi,
    /// Adapter name the route reports.
    pub name: String,
    /// Limits the adapter reports.
    pub limits: AdapterLimits,
    /// Features the adapter reports.
    pub features: AdapterFeatures,
}

impl AdapterReport {
    /// Capabilities this adapter offers.
    ///
    /// Launch and host transfer are always present; shared memory follows the
    /// adapter's workgroup storage; the hardware rows follow the adapter's own
    /// feature report; driver graph capture follows the T46 table in
    /// [`graph_capabilities`].
    pub fn capabilities(&self) -> CapabilitySet {
        let mut capabilities = graph_capabilities(self.backend);
        capabilities.insert(Capability::HostTransfer);
        if self.limits.max_shared_memory_bytes > 0 {
            capabilities.insert(Capability::SharedMemory);
        }
        if self.features.f32_atomic_add {
            capabilities.insert(Capability::F32AtomicAdd);
        }
        if self.features.f32_atomic_min_max {
            capabilities.insert(Capability::F32AtomicMinMax);
        }
        if self.features.f16_storage {
            capabilities.insert(Capability::F16Storage);
        }
        if self.features.subgroup.is_some() {
            capabilities.insert(Capability::WarpShuffle);
        }
        capabilities
    }

    /// Negotiates `required` against what this adapter reports.
    ///
    /// Returns the adapter's full capability set when every requirement is met,
    /// and the first missing one as [`CapabilityError::Missing`] otherwise.
    pub fn negotiate(&self, required: &[Capability]) -> Result<CapabilitySet, CapabilityError> {
        let capabilities = self.capabilities();
        match capabilities.missing(CapabilitySet::of(required)) {
            Some(capability) => Err(CapabilityError::Missing {
                backend: self.backend,
                capability,
            }),
            None => Ok(capabilities),
        }
    }

    /// Validation view of these limits, for kernel declarations.
    pub fn device_properties(&self) -> DeviceProperties {
        let plane_size = self
            .features
            .subgroup
            .map_or((1, 1), |[min, max]| (min, max));
        DeviceProperties {
            kind: self.backend,
            max_units_per_cube: self.limits.max_units_per_cube,
            max_cube_dim: self.limits.max_cube_dim,
            max_cube_count: self.limits.max_cube_count,
            max_bindings: self.limits.max_bindings,
            max_shared_memory_bytes: self.limits.max_shared_memory_bytes,
            plane_size,
            max_vector_size: self.limits.max_vector_size,
        }
    }

    /// Validates a kernel declaration against this adapter's reported limits.
    pub fn check(
        &self,
        bindings: usize,
        work: WorkShape,
        shared_bytes: usize,
    ) -> Result<(), CapabilityError> {
        self.device_properties().check(bindings, work, shared_bytes)
    }
}

impl Display for AdapterReport {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} ({}, {})",
            self.name,
            self.backend.name(),
            self.api.name()
        )
    }
}

/// Reports collected from the compiled portable routes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdapterProbe {
    /// One report per adapter, in route order.
    pub reports: Vec<AdapterReport>,
    /// Routes that are compiled in but could not be probed.
    ///
    /// A route whose runtime is not compiled into this build is not a failure
    /// and contributes neither a report nor an entry here.
    pub failures: Vec<GpuError>,
}

impl AdapterProbe {
    /// Reports of one route, in probe order.
    pub fn reports_for(&self, kind: BackendKind) -> impl Iterator<Item = &AdapterReport> {
        self.reports
            .iter()
            .filter(move |report| report.backend == kind)
    }
}

/// Probes every portable route this build compiled in.
///
/// The result is never a fallback: a route that cannot be probed appears in
/// [`AdapterProbe::failures`] while every other route still reports its
/// adapters. A build with no portable route compiled in reports
/// [`GpuError::NoBackendAvailable`] so an empty probe is never mistaken for a
/// host without a GPU.
pub fn probe_portable_adapters() -> AdapterProbe {
    let mut probe = AdapterProbe::default();
    #[cfg(feature = "wgpu")]
    probe_wgpu(&mut probe);
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    probe_metal(&mut probe);
    #[cfg(not(any(feature = "wgpu", all(feature = "metal", target_vendor = "apple"))))]
    probe.failures.push(GpuError::NoBackendAvailable {
        policy: crate::backend::BackendPolicy::Production,
    });
    probe
}

#[cfg(feature = "wgpu")]
fn native_wgpu_backend() -> cubecl_wgpu::wgpu::Backend {
    if cfg!(target_vendor = "apple") {
        cubecl_wgpu::wgpu::Backend::Metal
    } else {
        cubecl_wgpu::wgpu::Backend::Vulkan
    }
}

#[cfg(feature = "wgpu")]
fn wgpu_instance(backend: cubecl_wgpu::wgpu::Backend) -> &'static cubecl_wgpu::wgpu::Instance {
    // One instance for the process: the Vulkan loader crashes when instances
    // come and go on several threads, and dropping one is never needed here.
    static INSTANCE: std::sync::OnceLock<cubecl_wgpu::wgpu::Instance> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(|| {
        cubecl_wgpu::wgpu::Instance::new(cubecl_wgpu::wgpu::InstanceDescriptor {
            backends: backend.into(),
            ..cubecl_wgpu::wgpu::InstanceDescriptor::new_without_display_handle()
        })
    })
}

#[cfg(feature = "wgpu")]
fn probe_wgpu(probe: &mut AdapterProbe) {
    use cubecl::features::Plane;
    use cubecl_runtime::runtime::Runtime;

    let backend = native_wgpu_backend();
    let adapters =
        cubecl::future::block_on(wgpu_instance(backend).enumerate_adapters(backend.into()));
    if adapters.is_empty() {
        probe.failures.push(GpuError::AdapterUnavailable {
            kind: BackendKind::CubeClWgpu,
        });
        return;
    }
    let negotiated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <cubecl_wgpu::WgpuRuntime>::client(&Default::default())
    }));
    let plane = match negotiated {
        Ok(client) => {
            let hardware = &client.properties().hardware;
            client
                .features()
                .plane
                .contains(Plane::Ops)
                .then_some([hardware.plane_size_min, hardware.plane_size_max])
        }
        Err(_) => {
            probe.failures.push(GpuError::AdapterUnavailable {
                kind: BackendKind::CubeClWgpu,
            });
            return;
        }
    };
    for adapter in &adapters {
        probe.reports.push(report_from_wgpu(
            backend,
            adapter,
            &adapter.get_info(),
            plane,
        ));
    }
}

#[cfg(feature = "wgpu")]
fn report_from_wgpu(
    backend: cubecl_wgpu::wgpu::Backend,
    adapter: &cubecl_wgpu::wgpu::Adapter,
    info: &cubecl_wgpu::wgpu::AdapterInfo,
    plane: Option<[u32; 2]>,
) -> AdapterReport {
    use cubecl_wgpu::wgpu;

    let limits = adapter.limits();
    let features = adapter.features();
    let api = match backend {
        wgpu::Backend::Metal => AdapterApi::Metal,
        wgpu::Backend::Vulkan => AdapterApi::Vulkan,
        wgpu::Backend::BrowserWebGpu => AdapterApi::WebGpu,
        _ => AdapterApi::Other,
    };
    AdapterReport {
        backend: BackendKind::CubeClWgpu,
        api,
        name: info.name.clone(),
        limits: AdapterLimits {
            max_units_per_cube: limits.max_compute_invocations_per_workgroup,
            max_cube_dim: [
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            max_cube_count: [limits.max_compute_workgroups_per_dimension; 3],
            max_storage_buffers_per_stage: limits.max_storage_buffers_per_shader_stage,
            max_bindings: limits
                .max_storage_buffers_per_shader_stage
                .saturating_sub(1),
            max_shared_memory_bytes: limits.max_compute_workgroup_storage_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            // `cubecl-wgpu` declares a vector width of 4 for every wgpu adapter.
            max_vector_size: 4,
        },
        features: AdapterFeatures {
            f32_atomic_add: features.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC),
            // wgpu states atomic add only; there is no float min/max feature.
            f32_atomic_min_max: false,
            f16_storage: features.contains(wgpu::Features::SHADER_F16),
            subgroup: plane,
        },
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn probe_metal(probe: &mut AdapterProbe) {
    use cubecl::features::{AtomicUsage, Plane, TypeUsage};
    use cubecl::ir::{ElemType, FloatKind, Type};
    use cubecl_metal::{MetalDevice, MetalRuntime};
    use cubecl_runtime::runtime::Runtime;

    // `cubecl-metal` initializes its server with an infallible call that panics
    // when the host has no Metal 3 device. Converting that documented refusal
    // into a typed failure keeps this route in `failures` instead of taking the
    // process down.
    let client = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <MetalRuntime>::client(&MetalDevice::DefaultDevice)
    }));
    let client = match client {
        Ok(client) => client,
        Err(_) => {
            probe.failures.push(GpuError::AdapterUnavailable {
                kind: BackendKind::CubeClMetal,
            });
            return;
        }
    };
    let properties = client.properties();
    let hardware = &properties.hardware;
    let features = &properties.features;

    let atomics = features.atomic_type_usage(Type::atomic(ElemType::Float(FloatKind::F32)));
    let subgroup = features.plane.contains(Plane::Ops).then_some([
        hardware.plane_size_min.max(1),
        hardware.plane_size_max.max(hardware.plane_size_min.max(1)),
    ]);
    probe.reports.push(AdapterReport {
        backend: BackendKind::CubeClMetal,
        api: AdapterApi::Metal,
        name: properties.identity.name.clone(),
        limits: AdapterLimits {
            max_units_per_cube: hardware.max_units_per_cube,
            max_cube_dim: [
                hardware.max_cube_dim.0,
                hardware.max_cube_dim.1,
                hardware.max_cube_dim.2,
            ],
            max_cube_count: [
                hardware.max_cube_count.0,
                hardware.max_cube_count.1,
                hardware.max_cube_count.2,
            ],
            // Metal states 31 buffer slots; one serves the per-kernel info buffer.
            max_storage_buffers_per_stage: hardware.max_bindings.saturating_add(1),
            max_bindings: hardware.max_bindings,
            max_shared_memory_bytes: u32::try_from(hardware.max_shared_memory_size)
                .unwrap_or(u32::MAX),
            max_storage_buffer_binding_size: properties.memory.max_page_size,
            max_buffer_size: properties.memory.max_page_size,
            max_vector_size: u32::try_from(hardware.max_vector_size).unwrap_or(u32::MAX),
        },
        features: AdapterFeatures {
            f32_atomic_add: atomics.contains(AtomicUsage::Add),
            f32_atomic_min_max: atomics.contains(AtomicUsage::MinMax),
            f16_storage: features
                .types
                .elem
                .get(&ElemType::Float(FloatKind::F16))
                .is_some_and(|uses| uses.contains(TypeUsage::Buffer)),
            subgroup,
        },
    });
}
