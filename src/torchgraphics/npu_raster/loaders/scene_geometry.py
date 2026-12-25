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

"""Prepare spatial chunk bounds from static scene geometry."""

import torch

from ..layout import CHUNK_SIZE


def chunk_spheres(vertices, faces, vertex_entity):
    """Build scene constants once, in groups of 64 consecutive faces."""
    if len(faces) == 0:
        return vertices[:0], vertices[:0, 0], vertex_entity[:0]
    pad = -len(faces) % CHUNK_SIZE
    padded = torch.cat((faces, faces[-1:].expand(pad, 3)))
    points = vertices[padded].reshape(-1, CHUNK_SIZE * 3, 3)
    entities = vertex_entity[padded].reshape(-1, CHUNK_SIZE * 3)
    owner = entities[:, 0]
    owner = torch.where((entities == owner[:, None]).all(dim=1), owner, -1)
    center = 0.5 * (points.amin(dim=1) + points.amax(dim=1))
    radius = (points - center[:, None]).norm(dim=2).amax(dim=1)
    return center, radius, owner
