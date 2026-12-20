# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import dataclasses
import subprocess
import sys
import types
import unittest

import numpy as np

from curobo_py import _compat, _errors
from curobo_py.types import DeviceCfg

_MISSING = object()


@contextlib.contextmanager
def _sys_modules_entry(name: str, value: object):
    saved = sys.modules.get(name, _MISSING)
    sys.modules[name] = value
    try:
        yield
    finally:
        if saved is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


@contextlib.contextmanager
def _without_torch():
    saved = sys.modules.pop("torch", _MISSING)
    try:
        yield
    finally:
        if saved is not _MISSING:
            sys.modules["torch"] = saved


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __str__(self) -> str:
        return f"torch.{self.name}"


class _FakeDevice:
    def __init__(self, kind: str = "cpu", index: int | None = None):
        self.type = kind
        self.index = index

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


class _FakeTensor:
    def __init__(
        self,
        array: object,
        *,
        device: str | _FakeDevice = "cpu",
        dtype: str | _FakeDType = "float32",
        requires_grad: bool = False,
        detach_log: list[str] | None = None,
    ):
        self._array = np.asarray(array)
        self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(device)
        self.dtype = dtype if isinstance(dtype, _FakeDType) else _FakeDType(dtype)
        self.requires_grad = requires_grad
        self._detach_log = detach_log

    def detach(self) -> "_FakeTensor":
        if self._detach_log is not None:
            self._detach_log.append("detach")
        return _FakeTensor(
            self._array,
            device=self.device,
            dtype=self.dtype.name,
            requires_grad=False,
            detach_log=self._detach_log,
        )

    def numpy(self) -> np.ndarray:
        return self._array

    def contiguous(self) -> "_FakeTensor":
        if self._array.flags.c_contiguous:
            return self
        return _FakeTensor(
            np.ascontiguousarray(self._array),
            device=self.device,
            dtype=self.dtype.name,
            requires_grad=self.requires_grad,
            detach_log=self._detach_log,
        )

    def to(self, *, device: object = None, dtype: object = None) -> "_FakeTensor":
        array = self._array
        target_name = self.dtype.name
        if dtype is not None:
            target_name = (
                dtype.name if isinstance(dtype, _FakeDType) else str(dtype).replace("torch.", "")
            )
            if target_name == "int8":
                array = array.astype(np.int8)
            elif target_name == "float32":
                array = array.astype(np.float32, copy=False)
        return _FakeTensor(
            array,
            device=self.device if device is None else device,
            dtype=target_name,
            requires_grad=self.requires_grad,
            detach_log=self._detach_log,
        )


def _fake_torch_module() -> types.ModuleType:
    module = types.ModuleType("torch")
    module.Tensor = _FakeTensor
    module.float32 = _FakeDType("float32")
    module.int8 = _FakeDType("int8")
    module.device = lambda spec="cpu": _FakeDevice(str(spec))
    module.from_numpy = lambda array: _FakeTensor(array, device="cpu", dtype="float32")
    module.is_tensor = lambda value: isinstance(value, _FakeTensor)
    return module


class NumpyBoundaryTests(unittest.TestCase):
    def test_float32_roundtrip(self) -> None:
        source = np.array([[1.5, -2.25], [0.0, 4.0]], dtype=np.float32)
        converted = _compat.to_numpy(source)
        self.assertIsInstance(converted, np.ndarray)
        self.assertEqual(converted.dtype, np.float32)
        self.assertEqual(converted.shape, (2, 2))
        self.assertTrue(converted.flags.c_contiguous)
        np.testing.assert_array_equal(converted, source)
        roundtrip = _compat.to_numpy(converted)
        self.assertEqual(roundtrip.dtype, np.float32)
        np.testing.assert_array_equal(roundtrip, source)

    def test_accepts_float64_list_and_integer_inputs(self) -> None:
        f64 = np.array([1.25, -3.5], dtype=np.float64)
        converted_f64 = _compat.to_numpy(f64)
        self.assertEqual(converted_f64.dtype, np.float32)
        np.testing.assert_allclose(converted_f64, f64.astype(np.float32))

        converted_list = _compat.to_numpy([1, 2.5, -4])
        self.assertEqual(converted_list.dtype, np.float32)
        self.assertEqual(converted_list.shape, (3,))
        np.testing.assert_array_equal(converted_list, np.array([1.0, 2.5, -4.0], dtype=np.float32))

    def test_transposed_input_keeps_shape_and_is_contiguous(self) -> None:
        base = np.arange(6, dtype=np.float32).reshape(2, 3)
        transposed = base.T
        self.assertFalse(transposed.flags.c_contiguous)
        converted = _compat.to_numpy(transposed)
        self.assertEqual(converted.shape, (3, 2))
        self.assertTrue(converted.flags.c_contiguous)
        np.testing.assert_array_equal(converted, transposed)
        self.assertFalse(np.shares_memory(converted, transposed))

    def test_rejects_non_finite_values(self) -> None:
        for bad in (
            np.array([1.0, np.nan], dtype=np.float32),
            np.array([1.0, np.inf], dtype=np.float32),
            [1.0, -np.inf],
        ):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as ctx:
                    _compat.to_numpy(bad)
                self.assertIs(type(ctx.exception), ValueError)
                self.assertIn("non-finite", str(ctx.exception))

    def test_rejects_object_complex_bool_ragged_and_string_inputs(self) -> None:
        invalid_inputs = {
            "object": np.array([1.0, None], dtype=object),
            "complex_array": np.array([1.0 + 2.0j], dtype=np.complex64),
            "complex_list": [1.0 + 0.0j],
            "bool_array": np.array([True, False]),
            "bool_list": [True, False],
            "ragged": [[1.0, 2.0], [3.0]],
            "strings": ["one", "two"],
        }
        for name, bad in invalid_inputs.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    _compat.to_numpy(bad)
                self.assertIs(type(ctx.exception), ValueError)
                self.assertIn("numeric", str(ctx.exception))

    def test_import_does_not_load_torch(self) -> None:
        code = (
            "import sys; import curobo_py; import curobo_py.types; "
            "import curobo_py._compat; print('torch' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")


class ErrorTaxonomyTests(unittest.TestCase):
    def test_helpers_return_exact_types_and_preserve_detail(self) -> None:
        detail = "rust detail: duplicate field `x`"
        cases = (
            (_errors.value_error, ValueError),
            (_errors.type_error, TypeError),
            (_errors.import_error, ImportError),
            (_errors.not_implemented_error, NotImplementedError),
            (_errors.runtime_error, RuntimeError),
        )
        for factory, expected in cases:
            with self.subTest(factory=factory.__name__):
                error = factory("context", detail)
                self.assertIs(type(error), expected)
                text = str(error)
                self.assertTrue(text.startswith("curobo_py: context: "))
                self.assertIn(detail, text)
        self.assertEqual(_errors.message("ctx", detail), f"curobo_py: ctx: {detail}")

    def test_wrap_rust_error_preserves_text_and_type(self) -> None:
        original = ValueError("curobo_py: pose frame: quaternion norm 0 is invalid")
        wrapped = _errors.wrap_rust_error(original)
        self.assertIs(type(wrapped), ValueError)
        self.assertEqual(str(wrapped), str(original))
        contextual = _errors.wrap_rust_error(
            ValueError("missing frame `x`"), context="ik solve"
        )
        self.assertIs(type(contextual), ValueError)
        self.assertIn("missing frame `x`", str(contextual))
        self.assertIn("ik solve", str(contextual))


class DeviceCfgTests(unittest.TestCase):
    def test_defaults_and_field_order(self) -> None:
        cfg = DeviceCfg()
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.dtype, "float32")
        self.assertEqual(cfg.collision_geometry_dtype, "float32")
        self.assertEqual(cfg.collision_gradient_dtype, "float32")
        self.assertEqual(cfg.collision_distance_dtype, "float32")
        self.assertEqual(cfg.tensor_backend, "numpy")
        self.assertTrue(dataclasses.is_dataclass(DeviceCfg))
        self.assertEqual(
            [field.name for field in dataclasses.fields(DeviceCfg)],
            [
                "device",
                "dtype",
                "collision_geometry_dtype",
                "collision_gradient_dtype",
                "collision_distance_dtype",
                "tensor_backend",
            ],
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.device = "metal"  # type: ignore[misc]

    def test_cuda_devices_raise_runtime_error(self) -> None:
        for label in ("cuda", "cuda:0", "cuda:1"):
            with self.subTest(label=label):
                with self.assertRaises(RuntimeError) as ctx:
                    DeviceCfg(device=label)
                self.assertIs(type(ctx.exception), RuntimeError)
                text = str(ctx.exception)
                self.assertIn(label, text)
                self.assertIn("CUDA backend", text)
                self.assertIn("fall back", text)

    def test_from_basic_rejects_cuda_and_validates_index(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            DeviceCfg.from_basic("cuda", 0)
        self.assertIs(type(ctx.exception), RuntimeError)
        self.assertIn("cuda:0", str(ctx.exception))
        self.assertEqual(DeviceCfg.from_basic("cpu", 0).device, "cpu:0")
        self.assertEqual(DeviceCfg.from_basic("metal", 1).device, "metal:1")
        for bad_index in (-1, True, "0", 1.5):
            with self.subTest(bad_index=bad_index):
                with self.assertRaises(ValueError):
                    DeviceCfg.from_basic("cpu", bad_index)  # type: ignore[arg-type]

    def test_metal_and_wgpu_labels_construct(self) -> None:
        for label in ("metal", "wgpu"):
            with self.subTest(label=label):
                cfg = DeviceCfg(device=label)
                self.assertEqual(cfg.device, label)
        self.assertEqual(DeviceCfg(device="metal:0").device, "metal:0")

    def test_unknown_device_and_bad_index_raise_value_error(self) -> None:
        for label in ("bogus", "vulkan", "cpu:x", "cpu:", "cpu:0:1"):
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as ctx:
                    DeviceCfg(device=label)
                self.assertIs(type(ctx.exception), ValueError)
                self.assertIn("device", str(ctx.exception))

    def test_dtype_policy(self) -> None:
        dtype_fields = (
            "dtype",
            "collision_geometry_dtype",
            "collision_gradient_dtype",
            "collision_distance_dtype",
        )
        for field in dtype_fields:
            for unsupported in ("float16", "bfloat16", "float64"):
                with self.subTest(field=field, value=unsupported):
                    with self.assertRaises(NotImplementedError) as ctx:
                        DeviceCfg(**{field: unsupported})
                    self.assertIs(type(ctx.exception), NotImplementedError)
                    self.assertIn(unsupported, str(ctx.exception))
            with self.subTest(field=field, value="bogus"):
                with self.assertRaises(ValueError) as ctx:
                    DeviceCfg(**{field: "bogus"})
                self.assertIs(type(ctx.exception), ValueError)
                self.assertIn("bogus", str(ctx.exception))

    def test_tensor_backend_policy(self) -> None:
        self.assertEqual(DeviceCfg(tensor_backend="torch").tensor_backend, "torch")
        with self.assertRaises(ValueError) as ctx:
            DeviceCfg(tensor_backend="bogus")
        self.assertIs(type(ctx.exception), ValueError)
        self.assertIn("bogus", str(ctx.exception))
        with self.assertRaises(ValueError):
            DeviceCfg(tensor_backend=1)  # type: ignore[arg-type]

    def test_cpu_preserves_all_fields(self) -> None:
        cfg = DeviceCfg(device="metal", tensor_backend="torch")
        cpu = cfg.cpu()
        self.assertIsNot(cpu, cfg)
        self.assertEqual(cpu.device, "cpu")
        for field in (
            "dtype",
            "collision_geometry_dtype",
            "collision_gradient_dtype",
            "collision_distance_dtype",
            "tensor_backend",
        ):
            with self.subTest(field=field):
                self.assertEqual(getattr(cpu, field), getattr(cfg, field))

    def test_torch_dependent_methods_raise_import_error_when_torch_missing(self) -> None:
        with _without_torch():
            self.assertFalse(_compat.torch_loaded())
            cfg = DeviceCfg()
            calls = (
                ("as_torch_dict", lambda: cfg.as_torch_dict()),
                ("to_device", lambda: cfg.to_device([1.0, 2.0])),
                ("to_int8_device", lambda: cfg.to_int8_device([1.0, 2.0])),
                ("to_torch", lambda: _compat.to_torch(np.array([1.0], dtype=np.float32))),
                ("as_torch", lambda: _compat.as_torch(np.array([1.0], dtype=np.float32))),
            )
            for name, call in calls:
                with self.subTest(method=name):
                    with self.assertRaises(ImportError) as ctx:
                        call()
                    self.assertIs(type(ctx.exception), ImportError)
                    text = str(ctx.exception)
                    self.assertIn("PyTorch", text)
                    self.assertIn("torch", text)

    def test_is_same_torch_device_accepts_string_forms_without_torch(self) -> None:
        with _without_torch():
            cpu = DeviceCfg()
            self.assertTrue(cpu.is_same_torch_device("cpu"))
            self.assertTrue(cpu.is_same_torch_device("cpu:0"))
            self.assertFalse(cpu.is_same_torch_device("cpu:1"))
            self.assertFalse(cpu.is_same_torch_device("cuda"))
            self.assertFalse(cpu.is_same_torch_device("cuda:0"))
            self.assertFalse(cpu.is_same_torch_device("metal"))
            self.assertTrue(cpu.is_same_torch_device(_FakeDevice("cpu")))
            self.assertFalse(cpu.is_same_torch_device(_FakeDevice("cuda", 0)))
            metal = DeviceCfg(device="metal")
            self.assertTrue(metal.is_same_torch_device("metal"))
            self.assertTrue(metal.is_same_torch_device("metal:0"))
            self.assertFalse(metal.is_same_torch_device("cpu"))
            wgpu = DeviceCfg(device="wgpu")
            self.assertTrue(wgpu.is_same_torch_device("wgpu:0"))


class TorchBoundaryTests(unittest.TestCase):
    def test_torch_detection_uses_only_loaded_sys_modules(self) -> None:
        tensor = _FakeTensor(np.ones(2, dtype=np.float32))
        with _without_torch():
            self.assertFalse(_compat.torch_loaded())
            self.assertFalse(_compat.is_torch_tensor(tensor))
            with self.assertRaises(ImportError):
                _compat.to_torch(np.ones(2, dtype=np.float32))
        with _sys_modules_entry("torch", _fake_torch_module()):
            self.assertTrue(_compat.torch_loaded())
            self.assertTrue(_compat.is_torch_tensor(tensor))
        with _without_torch():
            self.assertFalse(_compat.torch_loaded())
            self.assertFalse(_compat.is_torch_tensor(tensor))

    def test_requires_grad_raises_before_detach(self) -> None:
        detach_log: list[str] = []
        tensor = _FakeTensor(
            np.ones(2, dtype=np.float32), requires_grad=True, detach_log=detach_log
        )
        with _sys_modules_entry("torch", _fake_torch_module()):
            for call in (
                lambda: _compat.to_numpy(tensor),
                lambda: _compat.to_torch(tensor),
                lambda: DeviceCfg().to_device(tensor),
            ):
                with self.assertRaises(NotImplementedError) as ctx:
                    call()
                self.assertIs(type(ctx.exception), NotImplementedError)
                text = str(ctx.exception)
                self.assertIn("requires_grad", text)
                self.assertIn("autograd", text)
                self.assertEqual(detach_log, [])

    def test_non_cpu_torch_tensor_raises_runtime_error_before_transfer(self) -> None:
        for device in ("cuda", "cuda:0", "mps"):
            detach_log: list[str] = []
            tensor = _FakeTensor(
                np.ones(2, dtype=np.float32), device=device, detach_log=detach_log
            )
            with self.subTest(device=device), _sys_modules_entry("torch", _fake_torch_module()):
                for call in (
                    lambda: _compat.to_numpy(tensor),
                    lambda: DeviceCfg().to_device(tensor),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        call()
                    self.assertIs(type(ctx.exception), RuntimeError)
                    text = str(ctx.exception)
                    self.assertIn(device, text)
                    self.assertIn("CPU", text)
                    self.assertEqual(detach_log, [])

    def test_torch_tensor_float_dtype_policy(self) -> None:
        for dtype in ("float16", "bfloat16", "float64"):
            tensor = _FakeTensor(np.ones(2, dtype=np.float32), dtype=dtype)
            with self.subTest(dtype=dtype), _sys_modules_entry("torch", _fake_torch_module()):
                with self.assertRaises(NotImplementedError) as ctx:
                    _compat.to_numpy(tensor)
                self.assertIs(type(ctx.exception), NotImplementedError)
                self.assertIn(dtype, str(ctx.exception))

    def test_roundtrip_sharing_and_config_methods_with_fake_torch(self) -> None:
        with _sys_modules_entry("torch", _fake_torch_module()):
            base = np.arange(6, dtype=np.float32).reshape(2, 3)
            tensor = _compat.to_torch(base)
            self.assertIsInstance(tensor, _FakeTensor)
            self.assertFalse(tensor.requires_grad)
            self.assertTrue(np.shares_memory(tensor.numpy(), base))
            roundtrip = _compat.to_numpy(tensor)
            self.assertEqual(roundtrip.dtype, np.float32)
            np.testing.assert_array_equal(roundtrip, base)
            self.assertTrue(np.shares_memory(roundtrip, base))

            f64 = np.array([1.0, 2.0], dtype=np.float64)
            tensor_f64 = _compat.to_torch(f64)
            self.assertFalse(np.shares_memory(tensor_f64.numpy(), f64))

            transposed = np.arange(6, dtype=np.float32).reshape(2, 3).T
            tensor_t = _compat.to_torch(_FakeTensor(transposed))
            self.assertTrue(tensor_t.numpy().flags.c_contiguous)
            self.assertFalse(np.shares_memory(tensor_t.numpy(), transposed))

            cfg = DeviceCfg(device="metal", tensor_backend="torch")
            torch_dict = cfg.as_torch_dict()
            self.assertEqual(torch_dict["device"].type, "cpu")
            self.assertEqual(torch_dict["dtype"].name, "float32")
            converted = cfg.to_device([1.0, 2.0])
            self.assertEqual(converted.device.type, "cpu")
            self.assertEqual(converted.numpy().tolist(), [1.0, 2.0])
            int8 = cfg.to_int8_device([1, 2, 3])
            self.assertEqual(int8.dtype.name, "int8")
            self.assertEqual(int8.numpy().tolist(), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
