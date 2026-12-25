# Copyright 2026 TorchGraphics Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ACLNN operator binding, tensor descriptors and stream workspaces."""

import ctypes
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

_PTR = ctypes.c_void_p
_I64 = ctypes.c_int64
_U64 = ctypes.c_uint64
_ACL_DTYPES = {
    "f32": (0, 4),
    "i8": (2, 1),
    "i32": (3, 4),
    "u8": (4, 1),
    "u16": (7, 2),
    "i64": (9, 8),
}
_TORCH_DTYPES = {
    torch.float32: "f32",
    torch.int8: "i8",
    torch.int32: "i32",
    torch.uint8: "u8",
    torch.int64: "i64",
}


def _open_op_api(vendor):
    return ctypes.CDLL(str(Path(vendor) / "op_api/lib/libcust_opapi.so"))


class _StreamWorkspace:
    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        self.buffers = []

    def address(self, size):
        if not size:
            return None
        if not self.buffers or self.buffers[-1].numel() < size:
            # Retain earlier addresses while the stream has work in flight.
            with torch.npu.stream(self.stream):
                self.buffers.append(torch.empty(size, dtype=torch.uint8, device=self.device))
        return self.buffers[-1].data_ptr()


class _TensorDescriptors:
    def __init__(self, cann_path=None):
        library = "libnnopbase.so" if cann_path is None else str(Path(cann_path) / "lib64/libnnopbase.so")
        api = ctypes.CDLL(library)
        dim_ptr = ctypes.POINTER(_I64)
        self._create = api.aclCreateTensor
        self._create.argtypes = [dim_ptr, _U64, ctypes.c_int32, dim_ptr, _I64, ctypes.c_int32, dim_ptr, _U64, _PTR]
        self._create.restype = _PTR
        self._destroy = api.aclDestroyTensor
        self._destroy.argtypes = [_PTR]
        self._destroy.restype = ctypes.c_int32
        self.cache = {}

    def _descriptor(self, key, address, shape, strides, dtype, owner):
        cached = self.cache.get(key)
        if cached is not None:
            return cached[0]
        dims = (_I64 * len(shape))(*shape)
        steps = (_I64 * len(strides))(*strides)
        handle = self._create(dims, len(shape), dtype, steps, 0, 2, dims, len(shape), address)
        if not handle:
            raise RuntimeError(f"aclCreateTensor failed for dtype {dtype} and shape {tuple(shape)}")
        self.cache[key] = (handle, owner)
        return handle

    def view(self, tensor):
        # Batch kernels describe the tensor's logical dimensions and retain it
        # for the lifetime of the prepared invocation.
        key = id(tensor)
        cached = self.cache.get(key)
        if cached is not None:
            return cached[0]
        dtype = _ACL_DTYPES[_TORCH_DTYPES[tensor.dtype]][0]
        return self._descriptor(key, tensor.data_ptr(), tensor.shape, tensor.stride(), dtype, tensor)

    def close(self):
        for handle, _ in self.cache.values():
            self._destroy(handle)
        self.cache.clear()


class _AclOp:
    def __init__(self, library, name, inputs, attributes, outputs):
        self.name = name
        try:
            self.query = getattr(library, f"aclnn{name}GetWorkspaceSize")
            self.execute = getattr(library, f"aclnn{name}")
        except AttributeError as exc:
            raise ValueError(f"The operator package does not provide {name}") from exc
        self.query.argtypes = (
            [_PTR] * inputs
            + [_I64] * attributes
            + [_PTR] * outputs
            + [ctypes.POINTER(_U64), ctypes.POINTER(_PTR)]
        )
        self.query.restype = ctypes.c_int32
        self.execute.argtypes = [_PTR, _U64, _PTR, _PTR]
        self.execute.restype = ctypes.c_int32

    def launch(self, workspace, inputs, attributes, outputs):
        size, executor = _U64(), _PTR()
        status = self.query(*inputs, *attributes, *outputs, ctypes.byref(size), ctypes.byref(executor))
        if status:
            raise RuntimeError(f"{self.name} GetWorkspaceSize returned {status}")
        status = self.execute(workspace.address(size.value), size.value, executor, workspace.stream.npu_stream)
        if status:
            raise RuntimeError(f"{self.name} ACLNN launch returned {status}")
        return status


class _AclBindings:
    def __init__(self, device, cann_path, vendor, *, workspace=None):
        self.device = device
        self._owns_workspace = workspace is None
        if workspace is None:
            workspace = _StreamWorkspace(device, torch.npu.current_stream(device))
        elif workspace.device != device:
            raise ValueError("The batch and workspace must use the same NPU")
        self.stream = workspace.stream
        self._shared_workspace = workspace
        self._library = _open_op_api(vendor)
        self._tensors = _TensorDescriptors(cann_path)

    def _bind(self, name, inputs, attrs, outputs):
        attrs = tuple(attrs)
        ins = tuple(self._tensors.view(tensor) for tensor in inputs)
        outs = tuple(self._tensors.view(tensor) for tensor in outputs)
        op = _AclOp(self._library, name, len(ins), len(attrs), len(outs))
        return SimpleNamespace(launch=partial(op.launch, self._shared_workspace, ins, attrs, outs))

    def close(self):
        try:
            self.stream.synchronize()
        finally:
            self._tensors.close()
            if self._owns_workspace:
                self._shared_workspace.buffers.clear()
            else:
                del self._shared_workspace.buffers[:-1]
