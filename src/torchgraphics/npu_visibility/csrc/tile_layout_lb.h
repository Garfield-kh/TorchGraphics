// Copyright 2026 TorchGraphics Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <stdint.h>

// Single-layer 8x8 tile visibility layout for square resolutions (e.g., 128x128, 256x256):
//   * kSide is a runtime value (LIBERO-Plus is 128, LIBERO base and PRO are 256), passed in
//     the config buffer. No on-chip buffer depends on it, only tile addressing does, so one
//     compiled kernel serves every LIBERO resolution.
//   * kLayers is 1. The LIBERO lit path reaches visibility through mujoco_glfixed_fast.vis_ms,
//     which returns a single depth and triangle-id buffer. Its opaque pass is a separate
//     render_lit_fast2 call with its own triangle set, not a fused second layer.
namespace lb {
constexpr int kTileSide = 8;
constexpr int kTilePixels = kTileSide * kTileSide;
constexpr int kSamples = 4;
constexpr int kLayers = 1;
constexpr int kPacketWords = 16;

struct alignas(32) Triangle {
    float u0, v0, u1, v1, u2, v2, rz0, rz1, rz2, inv_area;
    int32_t original_id, opaque, x, y, width, height;
};
static_assert(sizeof(Triangle) == 64, "Each triangle must occupy exactly two DMA blocks");

}
