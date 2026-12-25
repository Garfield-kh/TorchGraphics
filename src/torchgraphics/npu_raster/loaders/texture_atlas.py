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

"""Build the FP32 mip atlas and its lookup tables."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate


def mip_sizes(height, width):
    yield height, width
    while max(height, width) > 1:
        height, width = max(height // 2, 1), max(width // 2, 1)
        yield height, width


def area_mips(image, sizes):
    level = image.permute(2, 0, 1)[None]
    for size in sizes:
        if level.shape[2:] != size:
            level = interpolate(level, size=size, mode="area")
        yield level


def build_texture_atlas(texture_ids, texture_types, texture_sizes, directory, device):
    images, slots = [], []
    for texture, kind, (source_height, width) in zip(texture_ids, texture_types, texture_sizes, strict=True):
        path = Path(directory) / f"{texture}.npy"
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        first = len(images)
        if kind == 0 or source_height == width:
            images.append((source, 0, source.shape[0], source.shape[1]))
            slots.append([first] * 6)
        else:
            assert source.shape[0] >= 6 * width
            images.extend((source, side * width, (side + 1) * width, source.shape[1]) for side in range(6))
            slots.append(list(range(first, first + 6)))

    mip_shapes = [list(mip_sizes(stop - start, width)) for _, start, stop, width in images]

    total = sum(height * width for shapes in mip_shapes for height, width in shapes)
    if not total:
        return torch.ones((1, 3), device=device), [], [], [], [], slots, 0
    atlas = torch.empty((total, 3), dtype=torch.float32, device=device)
    offsets, heights, widths, counts = [], [], [], []
    max_levels = max(map(len, mip_shapes))
    offset = 0
    for (source, start, stop, _), shapes in zip(images, mip_shapes, strict=True):
        pixels = torch.tensor(source[start:stop, :, :3], device=device).float().div_(255.0)
        image_offsets, image_heights, image_widths = [], [], []
        for (height, width), mip in zip(shapes, area_mips(pixels, shapes), strict=True):
            end = offset + height * width
            atlas[offset:end].copy_(mip[0].permute(1, 2, 0).reshape(-1, 3))
            image_offsets.append(offset)
            image_heights.append(height)
            image_widths.append(width)
            offset = end
        counts.append(len(shapes))
        for values, table in ((image_offsets, offsets), (image_heights, heights), (image_widths, widths)):
            table.append(values + [values[-1]] * (max_levels - len(shapes)))
    assert offset == total
    return atlas, offsets, heights, widths, counts, slots, len(images)
