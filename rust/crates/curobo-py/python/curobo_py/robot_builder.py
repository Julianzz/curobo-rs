# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, edit, and debug cuRobo robot configurations from URDF meshes.

``RobotBuilder`` mirrors ``curobo.robot_builder.RobotBuilder``: fit collision
spheres to each link's Wavefront ``.obj`` meshes, refit one link, compute the
self-collision ignore matrix, and build/save cuRobo robot YAML or XRDF without
requiring trimesh, tqdm, torch, or PyYAML. ``RobotDebugger`` mirrors
``curobo.robot_builder.RobotDebugger``: check self-collisions at the default or
an explicit joint configuration, sample collision statistics, and inspect the
collision matrix. Interactive Viser visualization is optional and raises
``ImportError`` when viser is not installed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import _native
from ._compat import as_numpy, normalize_device
from ._errors import import_error, not_implemented_error, value_error
from .content import get_assets_path, get_robot_path
from .sphere_fit import SphereFitMetrics, SphereFitType
from .types import DeviceCfg

__all__ = ["RobotBuilder", "RobotDebugger"]

_CLIP_AXES = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}
_FIT_TYPES = ("surface", "voxel", "morphit")


def _try_assets_root() -> Optional[str]:
    try:
        return str(get_assets_path())
    except FileNotFoundError:
        return None


def _display_path(path: Path, assets_root: Optional[str]) -> str:
    text = str(path)
    if assets_root:
        prefix = assets_root.rstrip("/") + "/"
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def _resolve_config_path(config_path: str, context: str) -> Path:
    if not isinstance(config_path, str) or not config_path.strip():
        raise value_error(context, f"config path must be a non-empty string, got {config_path!r}")
    path = Path(config_path).expanduser()
    if path.is_file():
        return path.resolve()
    if path.parent == Path(".") and "/" not in config_path and "\\" not in config_path:
        return get_robot_path(config_path)
    raise FileNotFoundError(
        f"curobo_py: {context}: robot configuration not found: {config_path}"
    )


def _resolve_device_cfg(device_cfg: Optional[DeviceCfg]) -> DeviceCfg:
    if device_cfg is None:
        return DeviceCfg()
    device = getattr(device_cfg, "device", None)
    if device is None:
        raise value_error(
            "device_cfg", f"expected a DeviceCfg with a device label, got {device_cfg!r}"
        )
    normalize_device(device, context="device_cfg.device")
    return device_cfg


def _fit_type_value(fit_type: Any) -> str:
    value = getattr(fit_type, "value", fit_type)
    if isinstance(value, str):
        value = value.lower()
    if value not in _FIT_TYPES:
        raise value_error("fit_type", f"unknown sphere fit type {fit_type!r}")
    return value


def _resolve_clip_plane(axis: Any, offset: Any) -> List[float]:
    if not isinstance(axis, str):
        raise value_error("clip_links", f"clip axis must be a string, got {axis!r}")
    key = axis.lower().lstrip("-")
    normal = _CLIP_AXES.get(key)
    if normal is None:
        raise value_error(
            "clip_links", f"Invalid clip axis '{axis}', expected one of x, y, z"
        )
    if axis.startswith("-"):
        normal = tuple(-value for value in normal)
    try:
        plane_offset = float(offset)
    except (TypeError, ValueError) as exc:
        raise value_error("clip_links", f"clip offset must be numeric: {exc}") from exc
    if not math.isfinite(plane_offset):
        raise value_error("clip_links", f"clip offset must be finite, got {offset!r}")
    return [normal[0], normal[1], normal[2], plane_offset]


def _clip_plane_values(clip_plane: Any) -> Optional[List[float]]:
    if clip_plane is None:
        return None
    if not isinstance(clip_plane, (tuple, list)) or len(clip_plane) != 2:
        raise value_error("clip_plane", "expected ((nx, ny, nz), offset)")
    normal, offset = clip_plane
    if not isinstance(normal, (tuple, list)) or len(normal) != 3:
        raise value_error("clip_plane", "normal must be a sequence of 3 numbers")
    try:
        nx, ny, nz = (float(value) for value in normal)
        plane_offset = float(offset)
    except (TypeError, ValueError) as exc:
        raise value_error("clip_plane", f"normal and offset must be numeric: {exc}") from exc
    values = [nx, ny, nz, plane_offset]
    if not all(math.isfinite(value) for value in values):
        raise value_error("clip_plane", "normal and offset must be finite")
    if math.sqrt(nx * nx + ny * ny + nz * nz) <= 0.0:
        raise value_error("clip_plane", "normal must have non-zero length")
    return values


def _link_list(value: Any, context: str) -> List[str]:
    if not isinstance(value, (list, tuple)):
        raise value_error(context, f"expected a list of link names, got {value!r}")
    links: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise value_error(
                context, f"link names must be non-empty strings, got {item!r}"
            )
        links.append(item)
    return links


def _validate_sampling(
    num_samples: Any, batch_size: Any, seed: Any, context: str
) -> None:
    for name, value in (("num_samples", num_samples), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise value_error(context, f"{name} must be a positive integer, got {value!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise value_error(context, f"seed must be a non-negative integer, got {seed!r}")


def _require_viser(context: str) -> None:
    try:
        import viser  # noqa: F401
    except ImportError as exc:
        raise import_error(
            context,
            "interactive visualization requires the optional 'viser' package; "
            "install viser to visualize robot configurations",
        ) from exc


class RobotBuilder:
    """Build and edit robot model configurations from URDF files."""

    def __init__(
        self,
        urdf_path: str,
        asset_path: str = "",
        tool_frames: Optional[List[str]] = None,
        device_cfg: Optional[DeviceCfg] = None,
    ) -> None:
        if not isinstance(urdf_path, str) or not urdf_path.strip():
            raise value_error(
                "RobotBuilder", f"urdf_path must be a non-empty string, got {urdf_path!r}"
            )
        abs_urdf = Path(urdf_path).expanduser().resolve()
        abs_asset = Path(asset_path).expanduser().resolve() if asset_path else None
        assets_root = _try_assets_root()
        self.urdf_path = _display_path(abs_urdf, assets_root)
        self.asset_path = (
            _display_path(abs_asset, assets_root) if abs_asset is not None else ""
        )
        self.device_cfg = _resolve_device_cfg(device_cfg)
        frames = None
        if tool_frames is not None:
            frames = _link_list(tool_frames, "tool_frames")
        mesh_root = str(abs_asset) if abs_asset is not None else str(abs_urdf.parent)
        self._builder = _native.RobotBuilder(
            str(abs_urdf),
            mesh_root,
            self.urdf_path,
            self.asset_path,
            frames,
        )

    @classmethod
    def _wrap(
        cls, native: Any, device_cfg: Optional[DeviceCfg]
    ) -> "RobotBuilder":
        instance = cls.__new__(cls)
        instance.device_cfg = _resolve_device_cfg(device_cfg)
        instance._builder = native
        instance.urdf_path = native.urdf_path
        instance.asset_path = native.asset_path
        return instance

    @classmethod
    def from_config(
        cls,
        config_path: str,
        device_cfg: Optional[DeviceCfg] = None,
    ) -> "RobotBuilder":
        """Load an existing cuRobo robot YAML for editing."""
        resolved = _resolve_config_path(config_path, "RobotBuilder.from_config")
        resolved_device = _resolve_device_cfg(device_cfg)
        assets_root = str(get_assets_path())
        native = _native.RobotBuilder.from_config(str(resolved), assets_root)
        return cls._wrap(native, resolved_device)

    def fit_collision_spheres(
        self,
        sphere_density: float = 1.0,
        surface_radius: float = 0.002,
        fit_type: SphereFitType = SphereFitType.MORPHIT,
        use_collision_mesh: bool = False,
        iterations: int = 200,
        coverage_weight: Optional[float] = None,
        protrusion_weight: Optional[float] = None,
        compute_metrics: bool = False,
        clip_links: Optional[Dict[str, Tuple[str, float]]] = None,
    ) -> Dict[str, List[Dict]]:
        """Fit collision spheres to every link with Wavefront ``.obj`` meshes.

        The Rust fitter reads OBJ files only; pass ``use_collision_mesh=True``
        for a robot whose visual meshes use another format (for example
        franka's ``.dae`` visuals).
        """
        resolved_clips = None
        if clip_links is not None:
            if not isinstance(clip_links, dict):
                raise value_error(
                    "clip_links",
                    f"expected a mapping of link name to (axis, offset), got {clip_links!r}",
                )
            resolved_clips = []
            for link, constraint in clip_links.items():
                if not isinstance(link, str) or not link:
                    raise value_error(
                        "clip_links",
                        f"clip link name must be a non-empty string, got {link!r}",
                    )
                if not isinstance(constraint, (tuple, list)) or len(constraint) != 2:
                    raise value_error(
                        "clip_links",
                        f"clip for link '{link}' must be (axis, offset), got {constraint!r}",
                    )
                axis, offset = constraint
                resolved_clips.append((link, _resolve_clip_plane(axis, offset)))
        return self._builder.fit_collision_spheres(
            float(sphere_density),
            float(surface_radius),
            _fit_type_value(fit_type),
            bool(use_collision_mesh),
            int(iterations),
            None if coverage_weight is None else float(coverage_weight),
            None if protrusion_weight is None else float(protrusion_weight),
            bool(compute_metrics),
            resolved_clips,
        )

    def refit_link_spheres(
        self,
        link_name: str,
        num_spheres: Optional[int] = None,
        sphere_density: float = 1.0,
        surface_radius: float = 0.002,
        fit_type: SphereFitType = SphereFitType.MORPHIT,
        use_collision_mesh: bool = False,
        iterations: int = 200,
        coverage_weight: Optional[float] = None,
        protrusion_weight: Optional[float] = None,
        compute_metrics: bool = False,
        clip_plane: Optional[tuple] = None,
    ) -> List[Dict]:
        """Refit collision spheres for one link."""
        if not isinstance(link_name, str) or not link_name:
            raise value_error(
                "refit_link_spheres",
                f"link_name must be a non-empty string, got {link_name!r}",
            )
        return self._builder.refit_link_spheres(
            link_name,
            None if num_spheres is None else int(num_spheres),
            float(sphere_density),
            float(surface_radius),
            _fit_type_value(fit_type),
            bool(use_collision_mesh),
            int(iterations),
            None if coverage_weight is None else float(coverage_weight),
            None if protrusion_weight is None else float(protrusion_weight),
            bool(compute_metrics),
            _clip_plane_values(clip_plane),
        )

    def compute_collision_matrix(
        self,
        prune_collisions: bool = True,
        num_samples: int = 1000,
        batch_size: int = 10000,
        seed: int = 345,
        custom_ignore: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, List[str]]:
        """Compute the self-collision ignore matrix for the fitted spheres."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
            raise value_error(
                "compute_collision_matrix",
                f"num_samples must be a positive integer, got {num_samples!r}",
            )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise value_error(
                "compute_collision_matrix",
                f"batch_size must be a positive integer, got {batch_size!r}",
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise value_error(
                "compute_collision_matrix",
                f"seed must be a non-negative integer, got {seed!r}",
            )
        resolved_ignore = None
        if custom_ignore is not None:
            if not isinstance(custom_ignore, dict):
                raise value_error(
                    "custom_ignore",
                    f"expected a mapping of link name to link list, got {custom_ignore!r}",
                )
            resolved_ignore = []
            for link, links in custom_ignore.items():
                if not isinstance(link, str) or not link:
                    raise value_error(
                        "custom_ignore",
                        f"link name must be a non-empty string, got {link!r}",
                    )
                resolved_ignore.append((link, _link_list(links, "custom_ignore")))
        return self._builder.compute_collision_matrix(
            bool(prune_collisions),
            int(num_samples),
            int(batch_size),
            int(seed),
            resolved_ignore,
        )

    def add_collision_ignore(self, link_name: str, ignore_links: List[str]) -> None:
        """Add link pairs to the collision ignore matrix."""
        if not isinstance(link_name, str) or not link_name:
            raise value_error(
                "add_collision_ignore",
                f"link_name must be a non-empty string, got {link_name!r}",
            )
        self._builder.add_collision_ignore(
            link_name, _link_list(ignore_links, "add_collision_ignore")
        )

    def remove_collision_ignore(self, link_name: str, ignore_links: List[str]) -> None:
        """Remove link pairs from the collision ignore matrix."""
        if not isinstance(link_name, str) or not link_name:
            raise value_error(
                "remove_collision_ignore",
                f"link_name must be a non-empty string, got {link_name!r}",
            )
        self._builder.remove_collision_ignore(
            link_name, _link_list(ignore_links, "remove_collision_ignore")
        )

    def build(self) -> Any:
        """Build the robot configuration and validate it by constructing the model."""
        return self._builder.build()

    def save(self, config: Any, output_path: str, include_cspace: bool = True) -> None:
        """Save a built robot configuration as cuRobo YAML."""
        if not isinstance(output_path, str) or not output_path:
            raise value_error(
                "RobotBuilder.save",
                f"output_path must be a non-empty string, got {output_path!r}",
            )
        self._builder.save_config(config, output_path, bool(include_cspace))

    def save_xrdf(
        self,
        config: Any,
        output_path: str,
        geometry_name: str = "collision_model",
    ) -> None:
        """Save a built robot configuration as XRDF."""
        if not isinstance(output_path, str) or not output_path:
            raise value_error(
                "RobotBuilder.save_xrdf",
                f"output_path must be a non-empty string, got {output_path!r}",
            )
        if not isinstance(geometry_name, str) or not geometry_name:
            raise value_error(
                "RobotBuilder.save_xrdf",
                f"geometry_name must be a non-empty string, got {geometry_name!r}",
            )
        self._builder.save_xrdf_config(config, output_path, geometry_name)

    def visualize(
        self,
        config: Any = None,
        port: int = 8080,
        show_meshes: bool = False,
        show_spheres: bool = True,
        timeout_sec: int = -1,
    ) -> Any:
        """Require the optional viser dependency; interactive viewing is not headless."""
        _require_viser("RobotBuilder.visualize")
        raise not_implemented_error(
            "RobotBuilder.visualize",
            "interactive Viser visualization is not implemented in curobo_py; "
            "save the configuration and inspect it with a viewer",
        )

    @property
    def tool_frames(self) -> List[str]:
        """Tool frames in configuration order."""
        return self._builder.tool_frames

    @property
    def collision_link_names(self) -> List[str]:
        """Links that carry fitted collision spheres."""
        return self._builder.collision_link_names

    @property
    def collision_spheres(self) -> Optional[Dict[str, List[Dict]]]:
        """Fitted collision spheres keyed by link, or ``None`` if not fitted."""
        return self._builder.collision_spheres

    @property
    def collision_matrix(self) -> Optional[Dict[str, List[str]]]:
        """Self-collision ignore matrix, or ``None`` if not computed."""
        return self._builder.collision_matrix

    @property
    def num_spheres(self) -> int:
        """Total collision spheres across all links."""
        return int(self._builder.num_spheres)

    @property
    def link_metrics(self) -> Dict[str, SphereFitMetrics]:
        """Per-link sphere-fit quality metrics recorded with ``compute_metrics=True``."""
        return {
            link: SphereFitMetrics(**values)
            for link, values in self._builder.link_metrics.items()
        }


class RobotDebugger:
    """Debug robot model collision configurations."""

    def __init__(
        self,
        config_path: str,
        device_cfg: Optional[DeviceCfg] = None,
    ) -> None:
        path = _resolve_config_path(config_path, "RobotDebugger")
        resolved_device = _resolve_device_cfg(device_cfg)
        assets_root = str(get_assets_path())
        self.config_path = config_path
        self.device_cfg = resolved_device
        self._debugger = _native.RobotDebugger(str(path), assets_root)

    @classmethod
    def from_xrdf(
        cls,
        xrdf_path: str,
        urdf_path: Optional[str] = None,
        asset_path: str = "",
        device_cfg: Optional[DeviceCfg] = None,
    ) -> "RobotDebugger":
        """Initialize a debugger from an XRDF file and its URDF."""
        if not isinstance(xrdf_path, str) or not xrdf_path.strip():
            raise value_error(
                "RobotDebugger.from_xrdf",
                f"xrdf_path must be a non-empty string, got {xrdf_path!r}",
            )
        if urdf_path is None:
            raise value_error(
                "RobotDebugger.from_xrdf",
                "XRDF files do not declare a URDF path; pass urdf_path",
            )
        if not isinstance(urdf_path, str) or not urdf_path.strip():
            raise value_error(
                "RobotDebugger.from_xrdf",
                f"urdf_path must be a non-empty string, got {urdf_path!r}",
            )
        xrdf_file = Path(xrdf_path).expanduser().resolve()
        if not xrdf_file.is_file():
            raise FileNotFoundError(
                f"curobo_py: RobotDebugger.from_xrdf: XRDF file not found: {xrdf_path}"
            )
        resolved_device = _resolve_device_cfg(device_cfg)
        urdf_file = Path(urdf_path).expanduser().resolve()
        assets_root = (
            str(Path(asset_path).expanduser().resolve())
            if asset_path
            else str(get_assets_path())
        )
        instance = cls.__new__(cls)
        instance.config_path = xrdf_path
        instance.device_cfg = resolved_device
        instance._debugger = _native.RobotDebugger.from_xrdf(
            str(xrdf_file), str(urdf_file), assets_root
        )
        return instance

    def check_default_joint_configuration_collision(self) -> Dict:
        """Check self-collision at the robot's default joint configuration."""
        return self._debugger.check_default_joint_configuration_collision()

    def check_collision_at_config(self, joint_position: Any) -> Dict:
        """Check self-collision at a joint configuration in active-joint order."""
        values = as_numpy(joint_position, name="joint_position").reshape(-1).tolist()
        return self._debugger.check_collision_at_config(values)

    def sample_collision_checks(
        self,
        num_samples: int = 1000,
        batch_size: int = 100,
        seed: int = 42,
    ) -> Dict:
        """Sample random configurations within joint limits and count collisions."""
        _validate_sampling(num_samples, batch_size, seed, "sample_collision_checks")
        return self._debugger.sample_collision_checks(
            int(num_samples), int(batch_size), int(seed)
        )

    def find_never_colliding_pairs(
        self,
        num_samples: int = 10000,
        batch_size: int = 10000,
        seed: int = 345,
    ) -> List[Tuple[str, str]]:
        """Find checked link pairs that never collided across sampled configurations."""
        _validate_sampling(num_samples, batch_size, seed, "find_never_colliding_pairs")
        return self._debugger.find_never_colliding_pairs(
            int(num_samples), int(batch_size), int(seed)
        )

    def visualize_collision_at_config(
        self,
        joint_position: Any,
        port: int = 8080,
    ) -> Any:
        """Require the optional viser dependency; interactive viewing is not headless."""
        _require_viser("RobotDebugger.visualize_collision_at_config")
        raise not_implemented_error(
            "RobotDebugger.visualize_collision_at_config",
            "interactive Viser visualization is not implemented in curobo_py; "
            "inspect collision results numerically instead",
        )

    def print_collision_matrix_stats(self) -> None:
        """Print the model's self-collision matrix statistics."""
        stats = self._debugger.collision_matrix_stats()
        total_possible = int(stats["total_possible_pairs"])
        checked = int(stats["checked_pairs"])
        percentage = (checked / total_possible * 100.0) if total_possible > 0 else 0.0
        print("Collision Matrix Statistics:")
        print(f"  Total spheres: {int(stats['num_spheres'])}")
        print(f"  Total possible pairs: {total_possible:,}")
        print(f"  Checked pairs: {checked:,}")
        print(f"  Ignored pairs: {int(stats['ignored_pairs']):,}")
        print(f"  Checking: {percentage:.1f}% of all possible pairs")
        print(f"  Collision links: {int(stats['collision_links'])}")

    @property
    def robot_config(self) -> Any:
        """The robot kinematics configuration being debugged."""
        return self._debugger.robot_config()

    @property
    def robot_model(self) -> Any:
        """The robot model facts used by the collision checks."""
        return self._debugger.robot_model()
