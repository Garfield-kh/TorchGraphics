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

"""Buffer layouts shared by the Ascriptor kernels and their launchers."""

from dataclasses import dataclass


BATCH_MAX_VIEWS = 3
TILE_SIZE = 8
VERTEX_WORKERS = 40
SHADE_BLOCK = 64
SHADE_WORKERS = 40
TEXTURE_UV_PLANES = 6
TEXTURE_DIRECTION_PLANES = 9
LOD_BLOCK = 64
LOD_WORKERS = 40
LOD_FLOAT_PLANES = 4
LOD_INDEX_PLANES = 3
TEXTURE_FACE_RECORD_WORDS = 24
SELECT_BLOCK = 128
SELECT_WORKERS = 40
FRAGMENT_BLOCK = 64
FRAGMENT_WORKERS = 40
BLEND_BLOCK = 64
BLEND_WORKERS = 40
SORT_DIGIT = 1 << 24
SORT_BUCKETS = 512
SORT_RUN = 2048
SCAN_ROWS = 64
SCAN_TILE_WORDS = SCAN_ROWS * 368


def shade_pitch(samples):
    """Number of FP32 elements in one output color plane, including its tail."""
    return (samples + SHADE_BLOCK - 1) // SHADE_BLOCK * SHADE_BLOCK


CANDIDATE_WORKERS = 40
CANDIDATE_FACE_BATCH = 128
CANDIDATE_PACKET_WORDS = 16
CANDIDATE_TILE_SIDE = TILE_SIZE
CANDIDATE_MAX_TILES = 4096
# One coordinate per tile-axis bound, up to 64 tiles on either axis.
CANDIDATE_TILE_RANGE_BITS = 6
CANDIDATE_SCAN_TILES = 128


CHUNK_SIZE = 64
CULL_GROUP = 256
PROJECT_GROUP_CHUNKS = 16
PROJECT_GROUP_CAPACITY = 2 * CHUNK_SIZE * PROJECT_GROUP_CHUNKS

ENTRY_BLOCK = 256
TILE_COLUMNS = 32

ROW_INDEX_CAPACITY = 2 * ENTRY_BLOCK
ROW_INDEX_COUNT_BITS = ENTRY_BLOCK.bit_length()
ROW_INDEX_COUNT_MASK = (1 << ROW_INDEX_COUNT_BITS) - 1

NO_TRIANGLE = 2**31 - 1
INFINITE_DEPTH_BITS = 0x7F800000

SHADE_FIELDS = 10
SHADE_META = 5  # The final row is reserved in the device buffer.
SHADE_RAYS = 3

LOD_FIELDS = 7
LOD_META = 9

SAPIEN2, SAPIEN3 = 2, 3
SAPIEN_MATERIAL_FIELDS = 13


@dataclass(frozen=True, slots=True)
class Camera:
    intrinsics: tuple[float, float, float, float]
    width: int
    height: int
    near: float
    cull: float = 0.0
