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

"""Tile-owner CSR for the LIBERO Ascend C visibility kernel.

Packs clipped triangle descriptors and builds an 8x8 tile-owner CSR table where the
square image side is a runtime parameter (e.g. 128 or 256) and one winning depth and
triangle-id layer is produced for ``torchgraphics.pure_torch.glfixed_fast.vis_ms``.
"""

import numpy as np


BLOCK = 8
SAMPLES = 4
LAYERS = 1
OFFSETS = np.array([(0.375, 0.875), (0.875, 0.625), (0.125, 0.375), (0.625, 0.125)], dtype=np.float32)
PACKET = np.dtype([("coords", "<f4", (6,)), ("reciprocal_z", "<f4", (3,)), ("inv_area", "<f4"),
                   ("original_id", "<i4"), ("opaque", "<i4"), ("x", "<i4"), ("y", "<i4"),
                   ("width", "<i4"), ("height", "<i4")])


def prepare(data):
    """-> (config int32[4], tile offsets int32, triangle references int32, packets)."""
    side_values = np.asarray(data["resolution"]).tolist()
    if len(set(side_values)) != 1:
        raise ValueError("The LIBERO lane expects a square view")
    side = int(side_values[0])
    if side % BLOCK or side <= 0:
        raise ValueError("The square side must be a positive multiple of the 8 pixel tile")
    if not np.array_equal(np.asarray(data["offsets"], dtype=np.float32), OFFSETS):
        raise ValueError("Expected the GLF.MSAA4_FLIPY sample offsets")
    tiles_x = side // BLOCK
    tile_count = tiles_x * tiles_x
    x, y, width = data["bounds"].T.astype(np.int64)
    n = x.size
    if n and not (width > 0).all():
        raise ValueError("Bounding-box widths must be positive")
    height = data["bbox_count"].astype(np.int64) // np.maximum(width, 1)
    original = data["original_id"]
    if n and not np.all((width > 0) & (height > 0) & (x >= 0) & (y >= 0) &
                        (x + width <= side) & (y + height <= side) & (width * height == data["bbox_count"])):
        raise ValueError("Invalid clipped screen bounds")
    if n and not ((original >= 0) & (original < data["face_count"])).all():
        raise ValueError("Original IDs exceed the source mesh")
    for name in ("projected_xy", "reciprocal_z", "inverse_area"):
        if data[name].dtype != np.float32 or not np.isfinite(data[name]).all():
            raise ValueError(f"Projected {name} is not finite float32")
    if n and not (data["reciprocal_z"] > 0).all():
        raise ValueError("Expected strictly positive reciprocal depth after the near-plane clip")
    padded = np.zeros(n * PACKET.itemsize + 31, dtype=np.uint8)
    packets = padded[(-padded.ctypes.data) % 32:][:n * PACKET.itemsize].view(PACKET)
    packets["coords"] = data["projected_xy"]
    packets["reciprocal_z"] = data["reciprocal_z"]
    packets["inv_area"] = data["inverse_area"]
    packets["original_id"] = original
    packets["opaque"] = data["opaque"]
    for key, vals in zip(("x", "y", "width", "height"), (x, y, width, height), strict=True):
        packets[key] = vals
    tile_x, tile_y = x // BLOCK, y // BLOCK
    span_x = (x + width - 1) // BLOCK - tile_x + 1
    span_y = (y + height - 1) // BLOCK - tile_y + 1
    tile_refs = span_x * span_y
    tile_end = np.cumsum(tile_refs)
    total = int(tile_end[-1]) if n else 0
    if total >= 2**31:
        raise ValueError("Tile reference ABI capacity exceeded")
    refs = np.repeat(np.arange(n), tile_refs)
    local = np.arange(total) - (tile_end - tile_refs)[refs]
    tx = tile_x[refs] + local % span_x[refs]
    ty = tile_y[refs] + local // span_x[refs]
    tile = ty * tiles_x + tx
    order = np.argsort(tile, kind="stable")
    refs = np.ascontiguousarray(refs[order], dtype=np.int32)
    offsets = np.r_[0, np.cumsum(np.bincount(tile, minlength=tile_count))].astype(np.int32)
    if offsets[-1] != len(refs) or len(offsets) != tile_count + 1 or packets.ctypes.data % 32:
        raise ValueError("Invalid CSR or DMA alignment")
    config = np.array([side, tiles_x, tile_count, 0], dtype=np.int32)
    return config, offsets, refs, packets
