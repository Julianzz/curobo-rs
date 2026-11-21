// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Execution device and dtype selection, mirroring `curobo._src.types.device_cfg`.

use std::fmt;

use crate::error::TypeError;

/// Backend that owns the tensors of a solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Host CPU reference implementation.
    Cpu,
    /// NVIDIA CUDA device.
    Cuda,
    /// Apple Metal device.
    Metal,
    /// Vulkan compute device.
    Vulkan,
    /// WebGPU device.
    Wgpu,
}

impl DeviceKind {
    /// Lowercase spelling used by `torch.device` and the port's config files.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Wgpu => "wgpu",
        }
    }

    /// Parse a device-kind spelling.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "cpu" => Some(Self::Cpu),
            "cuda" => Some(Self::Cuda),
            "metal" => Some(Self::Metal),
            "vulkan" => Some(Self::Vulkan),
            "wgpu" => Some(Self::Wgpu),
            _ => None,
        }
    }
}

/// A device kind plus an optional zero-based index, spelled like `cuda:0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Device {
    kind: DeviceKind,
    index: Option<u32>,
}

impl Device {
    /// The host CPU device.
    pub const CPU: Self = Self {
        kind: DeviceKind::Cpu,
        index: None,
    };

    /// Build a device; `index` is `None` when the spelling had no suffix.
    pub const fn new(kind: DeviceKind, index: Option<u32>) -> Self {
        Self { kind, index }
    }

    /// Parse `"cpu"`, `"cuda"`, or `"cuda:0"`-style text.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for an unknown kind or a non-numeric index.
    pub fn parse(text: &str) -> Result<Self, TypeError> {
        let (kind_text, index_text) = match text.split_once(':') {
            Some((kind, index)) => (kind, Some(index)),
            None => (text, None),
        };
        let kind = DeviceKind::parse(kind_text).ok_or_else(|| {
            TypeError::value("device", format!("unknown device kind `{kind_text}`"))
        })?;
        let index = match index_text {
            None => None,
            Some(index) => Some(index.parse::<u32>().map_err(|error| {
                TypeError::value("device", format!("invalid device index `{index}`: {error}"))
            })?),
        };
        Ok(Self { kind, index })
    }

    /// Device kind.
    pub const fn kind(self) -> DeviceKind {
        self.kind
    }

    /// Explicit index, or `None` when the device was written without one.
    pub const fn index(self) -> Option<u32> {
        self.index
    }

    /// Index used for comparisons, treating an absent index as `0`.
    pub fn resolved_index(self) -> u32 {
        self.index.unwrap_or(0)
    }

    /// Whether this is the host CPU device.
    pub fn is_cpu(self) -> bool {
        self.kind == DeviceKind::Cpu
    }
}

impl fmt::Display for Device {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.index {
            Some(index) => write!(formatter, "{}:{index}", self.kind.as_str()),
            None => formatter.write_str(self.kind.as_str()),
        }
    }
}

/// Floating-point element type.
///
/// The port has no 64-bit float variant by design: every shipped buffer is
/// `f32`, and the collision pipeline mirrors the Python `float16`/`float32` split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE-754 binary16.
    F16,
    /// IEEE-754 binary32.
    F32,
}

impl DType {
    /// Bytes occupied by one element.
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Spelling used by exported manifests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }
}

/// Device and dtype selection for a solve.
///
/// [`DeviceCfg::default`] mirrors the Python `DeviceCfg()` default of `cuda:0`
/// with `float32` buffers, so a ported call site that omits a config keeps the
/// same semantics. Host-only code asks for [`DeviceCfg::cpu`] explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceCfg {
    device: Device,
    dtype: DType,
    collision_geometry_dtype: DType,
    collision_gradient_dtype: DType,
    collision_distance_dtype: DType,
}

impl Default for DeviceCfg {
    fn default() -> Self {
        Self::new(Device::new(DeviceKind::Cuda, Some(0)))
    }
}

impl DeviceCfg {
    /// Build a `float32` configuration on `device`.
    pub const fn new(device: Device) -> Self {
        Self {
            device,
            dtype: DType::F32,
            collision_geometry_dtype: DType::F32,
            collision_gradient_dtype: DType::F32,
            collision_distance_dtype: DType::F32,
        }
    }

    /// Build a `float32` configuration on the host CPU.
    pub const fn cpu() -> Self {
        Self::new(Device::CPU)
    }

    /// Build a configuration from a device-kind string and an explicit index.
    ///
    /// # Errors
    ///
    /// Returns [`TypeError::Value`] for an unknown device kind.
    pub fn from_basic(kind: &str, index: u32) -> Result<Self, TypeError> {
        let kind = DeviceKind::parse(kind)
            .ok_or_else(|| TypeError::value("device", format!("unknown device kind `{kind}`")))?;
        Ok(Self::new(Device::new(kind, Some(index))))
    }

    /// Selected device.
    pub const fn device(self) -> Device {
        self.device
    }

    /// Element type of the main buffers.
    pub const fn dtype(self) -> DType {
        self.dtype
    }

    /// Element type of collision geometry.
    pub const fn collision_geometry_dtype(self) -> DType {
        self.collision_geometry_dtype
    }

    /// Element type of collision gradients.
    pub const fn collision_gradient_dtype(self) -> DType {
        self.collision_gradient_dtype
    }

    /// Element type of collision distances.
    pub const fn collision_distance_dtype(self) -> DType {
        self.collision_distance_dtype
    }

    /// Replace the main element type.
    pub const fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    /// Replace the three collision element types independently.
    pub const fn with_collision_dtypes(
        mut self,
        geometry: DType,
        gradient: DType,
        distance: DType,
    ) -> Self {
        self.collision_geometry_dtype = geometry;
        self.collision_gradient_dtype = gradient;
        self.collision_distance_dtype = distance;
        self
    }

    /// Compare against another device, treating a missing index as `0`.
    ///
    /// This is the `cuda` versus `cuda:0` equivalence the Python
    /// `is_same_torch_device` helper implements.
    pub fn is_same_device(self, other: Device) -> bool {
        self.device.kind == other.kind && self.device.resolved_index() == other.resolved_index()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_display_round_trip() {
        let device = Device::parse("cuda:1").unwrap();
        assert_eq!(device.kind(), DeviceKind::Cuda);
        assert_eq!(device.index(), Some(1));
        assert_eq!(device.to_string(), "cuda:1");
        assert_eq!(Device::parse("cpu").unwrap(), Device::CPU);
        assert_eq!(Device::parse("cuda").unwrap().to_string(), "cuda");
    }

    #[test]
    fn cuda_without_an_index_matches_cuda_zero() {
        let config = DeviceCfg::new(Device::parse("cuda").unwrap());
        assert!(config.is_same_device(Device::parse("cuda:0").unwrap()));
        assert!(!config.is_same_device(Device::parse("cuda:1").unwrap()));
        assert!(!config.is_same_device(Device::CPU));
    }

    #[test]
    fn default_mirrors_the_python_config() {
        let config = DeviceCfg::default();
        assert_eq!(config.device(), Device::new(DeviceKind::Cuda, Some(0)));
        assert_eq!(config.dtype(), DType::F32);
        assert_eq!(config.collision_geometry_dtype(), DType::F32);
        assert_eq!(config.collision_gradient_dtype(), DType::F32);
        assert_eq!(config.collision_distance_dtype(), DType::F32);
        assert!(DeviceCfg::cpu().device().is_cpu());
    }

    #[test]
    fn dtype_widths_cover_only_float_buffers() {
        assert_eq!(DType::F16.size_bytes(), 2);
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::F32.as_str(), "F32");
        let config = DeviceCfg::cpu()
            .with_dtype(DType::F16)
            .with_collision_dtypes(DType::F32, DType::F16, DType::F32);
        assert_eq!(config.dtype(), DType::F16);
        assert_eq!(config.collision_geometry_dtype(), DType::F32);
        assert_eq!(config.collision_gradient_dtype(), DType::F16);
    }

    #[test]
    fn unknown_device_kinds_are_typed_errors() {
        assert!(matches!(
            Device::parse("tpu:0"),
            Err(TypeError::Value { what: "device", .. })
        ));
        assert!(matches!(
            Device::parse("cuda:zero"),
            Err(TypeError::Value { what: "device", .. })
        ));
        assert!(matches!(
            DeviceCfg::from_basic("tpu", 0),
            Err(TypeError::Value { what: "device", .. })
        ));
    }
}
