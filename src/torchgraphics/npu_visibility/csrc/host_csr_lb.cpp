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

// Host tile-owner CSR for the LIBERO visibility kernel, from the clipped screen boxes only.
// The packets themselves are built on the device, so the only thing that crosses the bus
// downwards is this (count, 4) int32 box array. Same binning as lb_csr.prepare, and the
// reference order inside a tile is the triangle order, matching it exactly.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int kTileSide = 8;

inline bool spans(const int32_t* box, int32_t side, int& tx0, int& ty0, int& tx1, int& ty1) {
    const int32_t x = box[0], y = box[1], w = box[2], h = box[3];
    if (x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > side || y + h > side) {
        return false;
    }
    tx0 = x / kTileSide;
    ty0 = y / kTileSide;
    tx1 = (x + w - 1) / kTileSide;
    ty1 = (y + h - 1) / kTileSide;
    return true;
}
}

// -> total references, or -1 on invalid boxes / int32 overflow. offsets holds tiles+1 entries.
extern "C" int64_t libero_csr_offsets(const int32_t* boxes, int32_t count, int32_t side,
                                     int32_t* offsets) {
    if (side <= 0 || side % kTileSide) {
        return -1;
    }
    const int tiles_x = side / kTileSide;
    const int tiles = tiles_x * tiles_x;
    std::vector<int64_t> bins(static_cast<size_t>(tiles), 0);
    for (int32_t i = 0; i < count; ++i) {
        int tx0, ty0, tx1, ty1;
        if (!spans(boxes + 4 * static_cast<size_t>(i), side, tx0, ty0, tx1, ty1)) {
            return -1;
        }
        for (int y = ty0; y <= ty1; ++y) {
            for (int x = tx0; x <= tx1; ++x) {
                ++bins[static_cast<size_t>(y) * tiles_x + x];
            }
        }
    }
    int64_t total = 0;
    offsets[0] = 0;
    for (int i = 0; i < tiles; ++i) {
        total += bins[static_cast<size_t>(i)];
        if (total > std::numeric_limits<int32_t>::max()) {
            return -1;
        }
        offsets[i + 1] = static_cast<int32_t>(total);
    }
    return total;
}

extern "C" int libero_csr_refs(const int32_t* boxes, int32_t count, int32_t side,
                               const int32_t* offsets, int32_t* refs) {
    if (side <= 0 || side % kTileSide) {
        return -1;
    }
    const int tiles_x = side / kTileSide;
    const int tiles = tiles_x * tiles_x;
    std::vector<int32_t> cursor(offsets, offsets + tiles);
    for (int32_t i = 0; i < count; ++i) {
        int tx0, ty0, tx1, ty1;
        if (!spans(boxes + 4 * static_cast<size_t>(i), side, tx0, ty0, tx1, ty1)) {
            return -1;
        }
        for (int y = ty0; y <= ty1; ++y) {
            for (int x = tx0; x <= tx1; ++x) {
                const int tile = y * tiles_x + x;
                if (cursor[static_cast<size_t>(tile)] >= offsets[tile + 1]) {
                    return -1;
                }
                refs[cursor[static_cast<size_t>(tile)]++] = i;
            }
        }
    }
    for (int i = 0; i < tiles; ++i) {
        if (cursor[static_cast<size_t>(i)] != offsets[i + 1]) {
            return -1;
        }
    }
    return 0;
}
