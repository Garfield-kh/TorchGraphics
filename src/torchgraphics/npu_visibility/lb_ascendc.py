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

"""Opt-in Ascend C tile visibility for the LIBERO lit path.

Installed on top of torchgraphics.pure_torch.cull_exempt._vis_ms, the function that torchgraphics.pure_torch.glfixed_fast.vis_ms
finally calls. Everything above the fragment enumeration (vertex projection, near-plane clip,
back-face cull with the transparency exemption, bounding boxes) stays exactly as the verified
NPU baseline computes it; only the per-fragment coverage, depth and triangle-id reduction moves
to the Ascend C kernel. Calls the kernel cannot serve bit-for-bit, including the shadow maps
(need_tid=False, non-square shadow sizes) and the cropped mirror passes, fall through to the
unmodified torch tail.
"""

import ctypes
import inspect
import linecache
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .. import device as DEV
from .lb_csr import LAYERS, OFFSETS, SAMPLES, prepare


ANCHOR = "    zbuf = torch.full((ns * HW,), INF, device=dev, dtype=dtype); keep = []"
INSERT = """    if _lb_primary is not None and need_tid and dtype == torch.float32 and H == W \\
            and H % 8 == 0 and len(offs) == 4 and _lb_primary.can_handle(dev, offs):
        _lb_ids = T[idx]
        return _lb_primary(torch.stack((xs, ys, bw), dim=1),
                           torch.stack((ua[idx], va[idx], ub[idx], vb[idx], uc[idx], vc[idx]), dim=1),
                           torch.stack((1.0 / A[idx, 2], 1.0 / B[idx, 2], 1.0 / C[idx, 2]), dim=1),
                           1.0 / area[idx], _lb_ids.int(), cnt, H, W, offs, F.shape[0])
"""


class LiberoTileVisibility:
    """Launch the kernel on the live torch_npu stream, with host-side CSR binning."""

    def __init__(self, library=None, cpu_library=None, blocks=40, csr="device", cross_check=0,
                 host_csr_library=None):
        if csr not in ("device", "host", "cpp"):
            raise ValueError(f"Unsupported csr mode {csr!r}; expected 'device', 'host', or 'cpp'")
        if csr == "cpp" and host_csr_library is None:
            raise ValueError("csr='cpp' requires host_csr_library (libhost_csr_lb.so)")
        self.blocks = blocks
        self.csr = csr
        self.cross_checks_left = cross_check
        self.cross_check_reports = []
        self.records = []
        self.launch = None
        self.cpu = None
        if library is not None:
            # The packed kernel library resolves aclrt* against the ACL runtime, which torch_npu
            # does not export globally, so load it with RTLD_GLOBAL first.
            self.runtime = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
            self.handle = ctypes.CDLL(str(Path(library).resolve()))
            self.launch = self.handle.aclrtlaunch_libero_tile_visibility
            self.launch.argtypes = [ctypes.c_uint32] + [ctypes.c_void_p] * 7
            self.launch.restype = ctypes.c_uint32
        self.host_csr = None
        if host_csr_library is not None:
            self.host_csr_handle = ctypes.CDLL(str(Path(host_csr_library).resolve()))
            self.host_csr = self.host_csr_handle.libero_csr_offsets
            self.host_csr.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
            self.host_csr.restype = ctypes.c_int64
            self.host_refs = self.host_csr_handle.libero_csr_refs
            self.host_refs.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_void_p]
            self.host_refs.restype = ctypes.c_int32
        if cpu_library is not None:
            self.cpu_handle = ctypes.CDLL(str(Path(cpu_library).resolve()))
            self.cpu = self.cpu_handle.libero_tile_cpu
            self.cpu.argtypes = [ctypes.c_void_p] * 6
            self.cpu.restype = None

    def can_handle(self, dev, offs) -> bool:
        """Return True only if this backend has a matching library and exact MSAA4_FLIPY offsets."""
        if dev.type == "npu":
            if self.launch is None:
                return False
        elif dev.type == "cpu":
            if self.cpu is None:
                return False
        else:
            return False
        return bool(np.array_equal(np.asarray(offs, dtype=np.float32), OFFSETS))

    def device_prepare(self, bounds, coords, reciprocal_z, inverse_area, original_ids, counts,
                       height):
        """Build the packets and the tile-owner CSR on the card, so nothing crosses the bus.

        The tile reduction keeps the minimum depth and, at equal depth, the minimum original
        triangle id. Both are commutative, so the order of the references inside a tile cannot
        change the result and this sort does not have to be stable.
        """
        device = coords.device
        side = int(height)
        tiles_x = side // 8
        tile_count = tiles_x * tiles_x
        n = int(coords.shape[0])
        x = bounds[:, 0].to(torch.int32)
        y = bounds[:, 1].to(torch.int32)
        w = bounds[:, 2].to(torch.int32)
        h = torch.div(counts.to(torch.int32), torch.clamp(w, min=1), rounding_mode="floor")
        packets = torch.empty((max(n, 1), 16), dtype=torch.float32, device=device)
        config = torch.tensor([side, tiles_x, tile_count, 0], dtype=torch.int32, device=device)
        if not n:
            return config, torch.zeros(tile_count + 1, dtype=torch.int32, device=device), \
                torch.zeros(1, dtype=torch.int32, device=device), packets, \
                0 if self.csr != "cpp" else torch.zeros((0, 4), dtype=torch.int32, device=device)
        packets[:, 0:6] = coords
        packets[:, 6:9] = reciprocal_z
        packets[:, 9] = inverse_area
        meta = packets.view(torch.int32)
        meta[:, 10] = original_ids
        meta[:, 11] = 1
        meta[:, 12] = x
        meta[:, 13] = y
        meta[:, 14] = w
        meta[:, 15] = h
        if self.csr == "cpp":
            return config, None, None, packets, torch.stack((x, y, w, h), dim=1)
        tile_x = torch.div(x, 8, rounding_mode="floor").to(torch.int64)
        tile_y = torch.div(y, 8, rounding_mode="floor").to(torch.int64)
        span_x = (torch.div(x + w - 1, 8, rounding_mode="floor").to(torch.int64) - tile_x + 1)
        span_y = (torch.div(y + h - 1, 8, rounding_mode="floor").to(torch.int64) - tile_y + 1)
        per_triangle = span_x * span_y
        ends = torch.cumsum(per_triangle, 0)
        total = int(ends[-1])
        if total >= 2**31:
            raise ValueError("Tile reference ABI capacity exceeded")
        triangle = torch.repeat_interleave(torch.arange(n, device=device), per_triangle,
                                           output_size=total)
        local = torch.arange(total, device=device) - (ends - per_triangle)[triangle]
        spans = span_x[triangle]
        tx = tile_x[triangle] + local % spans
        ty = tile_y[triangle] + torch.div(local, spans, rounding_mode="floor")
        tile = ty * tiles_x + tx
        refs = triangle[torch.argsort(tile)].to(torch.int32)
        per_tile = torch.zeros(tile_count, dtype=torch.int64, device=device)
        per_tile.scatter_add_(0, tile, torch.ones_like(tile))
        offsets = torch.zeros(tile_count + 1, dtype=torch.int32, device=device)
        offsets[1:] = torch.cumsum(per_tile, 0).to(torch.int32)
        return config, offsets, refs, packets, total

    def cross_check(self, built, data):
        """Assert the device CSR equals the independent host CSR of lb_csr.prepare."""
        config, offsets, refs, packets, _ = built
        want_config, want_offsets, want_refs, want_packets = prepare(data)
        got = [t.cpu().numpy() for t in (config, offsets, refs)]
        report = {"config_equal": bool(np.array_equal(got[0], want_config)),
                  "offsets_equal": bool(np.array_equal(got[1], want_offsets)),
                  "packet_bytes_equal": bool(
                      packets.cpu().numpy().view(np.uint8)[:len(want_packets)].tobytes()
                      == np.ascontiguousarray(want_packets).tobytes()),
                  "tile_reference_multisets_equal": True,
                  "tile_references": int(len(want_refs))}
        if report["offsets_equal"]:
            report["tile_reference_order_equal"] = bool(
                np.array_equal(got[2][:len(want_refs)], want_refs))
            for begin, end in zip(want_offsets[:-1], want_offsets[1:]):
                if sorted(got[2][begin:end].tolist()) != sorted(want_refs[begin:end].tolist()):
                    report["tile_reference_multisets_equal"] = False
                    break
        self.cross_check_reports.append(report)
        required = ("config_equal", "offsets_equal", "packet_bytes_equal", "tile_reference_multisets_equal")
        if not all(report[key] for key in required):
            raise RuntimeError(f"Device CSR differs from the host CSR: {report}")

    def __call__(self, bounds, coords, reciprocal_z, inverse_area, original_ids, counts,
                 height, width, offsets, face_count):
        start = time.perf_counter()
        device = coords.device
        on_npu = device.type == "npu"
        planes = LAYERS * SAMPLES
        pixels = height * width
        if not np.array_equal(np.asarray(offsets, dtype=np.float32), OFFSETS):
            raise ValueError("Expected the GLF.MSAA4_FLIPY sample offsets")
        want_host = self.csr == "host" or not on_npu
        checking = self.cross_checks_left > 0
        data = None
        if want_host or checking:
            data = dict(resolution=np.array((height, width), dtype=np.int32),
                        offsets=np.asarray(offsets, dtype=np.float32), face_count=face_count,
                        bounds=bounds.cpu().numpy(), projected_xy=coords.cpu().numpy(),
                        reciprocal_z=reciprocal_z.cpu().numpy(),
                        inverse_area=inverse_area.cpu().numpy(),
                        original_id=original_ids.cpu().numpy(),
                        opaque=np.ones(original_ids.numel(), dtype=np.int32),
                        bbox_count=counts.cpu().numpy())
            if on_npu:
                torch.npu.synchronize()
        fetched = time.perf_counter()
        if want_host:
            config, tile_offsets, refs, packets = prepare(data)
            if not len(packets):
                packets = np.zeros(1, dtype=packets.dtype)
            if not len(refs):
                refs = np.zeros(1, dtype=np.int32)
            references = len(refs)
            if on_npu:
                tensors = [torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in
                           (config, tile_offsets, refs, packets.view(np.float32))]
            else:
                tensors = None
        elif self.csr == "cpp":
            # Packets are built on the card; only the clipped screen boxes come down, the C++
            # binner turns them into the CSR, and only the CSR goes back up.
            config, _, _, packets, boxes = self.device_prepare(
                bounds, coords, reciprocal_z, inverse_area, original_ids, counts, height)
            tiles_x = height // 8
            host_boxes = np.ascontiguousarray(boxes.cpu().numpy(), dtype=np.int32)
            host_offsets = np.empty(tiles_x * tiles_x + 1, dtype=np.int32)
            total = int(self.host_csr(host_boxes.ctypes.data, len(host_boxes), height,
                                      host_offsets.ctypes.data))
            if total < 0:
                raise ValueError("The C++ tile binner rejected the clipped screen boxes")
            host_refs = np.empty(max(total, 1), dtype=np.int32)
            if self.host_refs(host_boxes.ctypes.data, len(host_boxes), height,
                              host_offsets.ctypes.data, host_refs.ctypes.data) != 0:
                raise RuntimeError("The C++ tile binner produced an inconsistent CSR")
            references = total
            tile_offsets = torch.from_numpy(host_offsets).to(device)
            refs = torch.from_numpy(host_refs).to(device)
            if checking:
                self.cross_checks_left -= 1
                self.cross_check((config, tile_offsets, refs, packets, references), data)
            tensors = [config, tile_offsets, refs, packets]
        else:
            config, tile_offsets, refs, packets, references = self.device_prepare(
                bounds, coords, reciprocal_z, inverse_area, original_ids, counts, height)
            if checking:
                self.cross_checks_left -= 1
                self.cross_check((config, tile_offsets, refs, packets, references), data)
            tensors = [config, tile_offsets, refs, packets]
        if on_npu:
            torch.npu.synchronize()
        packed = uploaded = time.perf_counter()
        if on_npu:
            depth = torch.empty((planes, pixels), device=device, dtype=torch.float32)
            ids = torch.empty((planes, pixels), device=device, dtype=torch.int32)
            torch.npu.synchronize()
            allocated = time.perf_counter()
            stream = torch.npu.current_stream().npu_stream
            if not isinstance(stream, int):
                stream = stream.value
            code = self.launch(self.blocks, stream, *(t.data_ptr() for t in tensors),
                               depth.data_ptr(), ids.data_ptr())
            if code != 0:
                raise RuntimeError(f"LIBERO Ascend C tile visibility launch failed: {code}")
            torch.npu.synchronize()
            ready = time.perf_counter()
            resident = int(sum(t.numel() * t.element_size() for t in tensors)
                           + depth.numel() * depth.element_size() + ids.numel() * ids.element_size())
        else:
            host_depth = np.empty((planes, pixels), dtype=np.float32)
            host_ids = np.empty((planes, pixels), dtype=np.int32)
            allocated = time.perf_counter()
            self.cpu(*(a.ctypes.data for a in (config, tile_offsets, refs, packets,
                                               host_depth, host_ids)))
            ready = time.perf_counter()
            depth, ids = torch.from_numpy(host_depth), torch.from_numpy(host_ids)
            resident = 0
        tid = ids.long()
        if on_npu:
            torch.npu.synchronize()
        done = time.perf_counter()
        self.records.append({
            "height": height, "width": width, "csr": "host" if want_host else self.csr,
            "projection_input_d2h_ms": (fetched - start) * 1000,
            "csr_and_packet_build_ms": (packed - fetched) * 1000,
            "packet_h2d_ms": (uploaded - packed) * 1000,
            "allocate_output_ms": (allocated - uploaded) * 1000,
            "ascendc_kernel_ms": (ready - allocated) * 1000,
            "restore_id_dtype_ms": (done - ready) * 1000,
            "visibility_total_ms": (done - start) * 1000,
            "clipped_projected_triangles": int(coords.shape[0]),
            "tile_references": int(references),
            "resident_kernel_buffers_bytes": resident,
        })
        return depth, tid


def build_candidate(original, primary):
    """Rewrite only the fragment enumeration of the live _vis_ms, keeping its sealed prologue."""
    base = inspect.unwrap(original)
    text = inspect.getsource(base)
    if text.count(ANCHOR) != 1:
        raise ValueError("Expected exactly one vis_ms depth-buffer allocation to intercept")
    replacement = text.replace(ANCHOR, INSERT + ANCHOR)
    namespace = base.__globals__.copy()
    namespace["_lb_primary"] = primary
    namespace["torch"] = torch
    # Register the rewritten text so inspect.getsource still works on the result. Other opt-in
    # layers of this path patch _vis_ms by source rewriting too, and they have to be able to
    # read this one back and stack on top of it.
    name = "<libero-ascendc-visibility>"
    linecache.cache[name] = (len(replacement), None, replacement.splitlines(True), name)
    exec(compile(replacement, name, "exec"), namespace)
    return namespace["vis_ms"], sha256(replacement.encode()).hexdigest()


def install(cull_exempt, library=None, cpu_library=None, validate=False, blocks=40,
            csr="device", cross_check=0, host_csr_library=None):
    """Replace cull_exempt._vis_ms and ensure cull_exempt hooks are active.

    Returns the backend so its per-call records can be read.
    """
    if callable(getattr(cull_exempt, "install", None)):
        cull_exempt.install()
    backend = LiberoTileVisibility(library, cpu_library, blocks, csr, cross_check,
                                   host_csr_library)
    original = cull_exempt._vis_ms
    candidate, digest = build_candidate(original, backend)
    backend.source_sha256 = digest
    backend.baseline_source_sha256 = sha256(inspect.getsource(inspect.unwrap(original)).encode()).hexdigest()
    backend.differences = []
    if not validate:
        cull_exempt._vis_ms = candidate
        return backend

    def verified(*args, **kwargs):
        # Warm both arms once, then time them back to back on the identical input so the
        # isolated A/B is not contaminated by first-call compilation.
        sync_target = args[1].device if len(args) > 1 and hasattr(args[1], "device") else "cpu"
        original(*args, **kwargs)
        candidate(*args, **kwargs)
        DEV.sync_device(sync_target)
        control_started = time.perf_counter()
        before = original(*args, **kwargs)
        DEV.sync_device(sync_target)
        candidate_started = time.perf_counter()
        after = candidate(*args, **kwargs)
        DEV.sync_device(sync_target)
        finished = time.perf_counter()
        row = {"control_ms": (candidate_started - control_started) * 1000,
               "candidate_ms": (finished - candidate_started) * 1000}
        for name, lhs, rhs in zip(("depth", "ids"), before, after, strict=True):
            if lhs is None or rhs is None:
                row[name] = None
                continue
            left, right = lhs.cpu().contiguous(), rhs.cpu().contiguous()
            if name == "depth":
                left, right = left.view(torch.int32), right.view(torch.int32)
            row[name] = int(torch.count_nonzero(left != right))
        row["shape"] = list(after[0].shape)
        backend.differences.append(row)
        if row["depth"] or (row["ids"] or 0):
            raise RuntimeError(f"LIBERO Ascend C visibility differs from the NPU baseline: {row}")
        return after

    # The shared-projection layer of this path rewrites _vis_ms from its source and reads it
    # back with inspect.unwrap, so point it past this comparison wrapper.
    verified.__wrapped__ = candidate
    cull_exempt._vis_ms = verified
    return backend
