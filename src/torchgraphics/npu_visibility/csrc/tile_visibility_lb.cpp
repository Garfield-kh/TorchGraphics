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

#include "kernel_operator.h"
#include "tile_layout_lb.h"

using namespace AscendC;

namespace {
using namespace lb;
constexpr int kWinningPlanes = kLayers * kSamples;
constexpr int kDepthBase = 16;
constexpr float kX[kSamples] = {0.375f, 0.875f, 0.125f, 0.625f};
constexpr float kY[kSamples] = {0.875f, 0.625f, 0.375f, 0.125f};

union FloatBits {
    uint32_t bits;
    float value;
};

class TileOwner {
public:
    __aicore__ inline void Init(GM_ADDR config, GM_ADDR offsets, GM_ADDR references, GM_ADDR packets,
                                GM_ADDR depths, GM_ADDR triangles) {
        config_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(config), 4);
        side_ = config_.GetValue(0);
        tiles_x_ = config_.GetValue(1);
        tile_count_ = config_.GetValue(2);
        plane_ = side_ * side_;
        offsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offsets));
        references_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(references));
        packets_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(packets));
        depths_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(depths), kWinningPlanes * plane_);
        triangles_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(triangles), kWinningPlanes * plane_);
        pipe_.InitBuffer(work_, (kDepthBase + kWinningPlanes) * kTilePixels * sizeof(float));
        pipe_.InitBuffer(ids_, kWinningPlanes * kTilePixels * sizeof(int32_t));
        pipe_.InitBuffer(xy_, 2 * kSamples * kTilePixels * sizeof(float));
        pipe_.InitBuffer(packet_, sizeof(Triangle));
    }

    __aicore__ inline void Run() {
        const int block = GetBlockIdx();
        const int workers = GetBlockNum();
        for (int tile = block; tile < tile_count_; tile += workers) {
            Draw(tile);
        }
    }

private:
    __aicore__ inline void Edge(LocalTensor<float> out, LocalTensor<float> left,
                                LocalTensor<float> right, LocalTensor<float> other_left,
                                LocalTensor<float> other_right, LocalTensor<float> tmp, float inv) {
        Mul(out, left, right, kTilePixels);
        Mul(tmp, other_left, other_right, kTilePixels);
        PipeBarrier<PIPE_V>();
        Sub(out, out, tmp, kTilePixels);
        PipeBarrier<PIPE_V>();
        Muls(out, out, inv, kTilePixels);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Sample(LocalTensor<float> scratch, LocalTensor<int32_t> ids,
                                  LocalTensor<float> packet, LocalTensor<float> xy,
                                  int sample, int tile_x, int tile_y) {
        const auto meta = packet.ReinterpretCast<int32_t>();
        const int original = meta.GetValue(10);
        const int x0 = meta.GetValue(12);
        const int y0 = meta.GetValue(13);
        const int x1 = x0 + meta.GetValue(14);
        const int y1 = y0 + meta.GetValue(15);

        auto px = xy[2 * sample * kTilePixels];
        auto py = xy[(2 * sample + 1) * kTilePixels];
        auto ax = scratch[2 * kTilePixels];
        auto ay = scratch[3 * kTilePixels];
        auto bx = scratch[4 * kTilePixels];
        auto by = scratch[5 * kTilePixels];
        auto cx = scratch[6 * kTilePixels];
        auto cy = scratch[7 * kTilePixels];
        auto w0 = scratch[8 * kTilePixels];
        auto w1 = scratch[9 * kTilePixels];
        auto w2 = scratch[10 * kTilePixels];
        auto tmp = scratch[11 * kTilePixels];
        auto one = scratch[12 * kTilePixels];
        auto den = scratch[13 * kTilePixels];
        auto z = scratch[14 * kTilePixels];
        Duplicate(ax, packet.GetValue(0), kTilePixels);
        Duplicate(ay, packet.GetValue(1), kTilePixels);
        Duplicate(bx, packet.GetValue(2), kTilePixels);
        Duplicate(by, packet.GetValue(3), kTilePixels);
        Duplicate(cx, packet.GetValue(4), kTilePixels);
        Duplicate(cy, packet.GetValue(5), kTilePixels);
        PipeBarrier<PIPE_V>();
        Sub(ax, ax, px, kTilePixels);
        Sub(ay, ay, py, kTilePixels);
        Sub(bx, bx, px, kTilePixels);
        Sub(by, by, py, kTilePixels);
        Sub(cx, cx, px, kTilePixels);
        Sub(cy, cy, py, kTilePixels);
        PipeBarrier<PIPE_V>();
        float inv = packet.GetValue(9);
        Edge(w0, bx, cy, cx, by, tmp, inv);
        Edge(w1, cx, ay, ax, cy, tmp, inv);
        Sub(w2, one, w0, kTilePixels);
        PipeBarrier<PIPE_V>();
        Sub(w2, w2, w1, kTilePixels);
        PipeBarrier<PIPE_V>();
        Muls(den, w0, packet.GetValue(6), kTilePixels);
        Muls(tmp, w1, packet.GetValue(7), kTilePixels);
        PipeBarrier<PIPE_V>();
        Add(den, den, tmp, kTilePixels);
        PipeBarrier<PIPE_V>();
        Muls(tmp, w2, packet.GetValue(8), kTilePixels);
        PipeBarrier<PIPE_V>();
        Add(den, den, tmp, kTilePixels);
        PipeBarrier<PIPE_V>();
        Div(z, one, den, kTilePixels);
        PipeBarrier<PIPE_ALL>();

        auto all = scratch[(kDepthBase + sample) * kTilePixels];
        auto all_ids = ids[sample * kTilePixels];
        for (int lane = 0; lane < kTilePixels; ++lane) {
            int pixel_x = tile_x + lane % kTileSide;
            int pixel_y = tile_y + lane / kTileSide;
            if (pixel_x < x0 || pixel_x >= x1 || pixel_y < y0 || pixel_y >= y1 ||
                !(w0.GetValue(lane) >= 0.0f && w1.GetValue(lane) >= 0.0f && w2.GetValue(lane) >= 0.0f)) {
                continue;
            }
            Keep(all, all_ids, lane, z.GetValue(lane), original);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Keep(LocalTensor<float> depth, LocalTensor<int32_t> ids,
                                int lane, float next, int original) {
        const float current = depth.GetValue(lane);
        const int id = ids.GetValue(lane);
        if (next < current || (next == current && (id < 0 || original < id))) {
            depth.SetValue(lane, next);
            ids.SetValue(lane, original);
        }
    }

    __aicore__ inline void Draw(int tile) {
        const int x = tile % tiles_x_ * kTileSide;
        const int y = tile / tiles_x_ * kTileSide;
        auto scratch = work_.Get<float>();
        auto ids = ids_.Get<int32_t>();
        auto packet = packet_.Get<float>();
        auto xy = xy_.Get<float>();
        for (int sample = 0; sample < kSamples; ++sample) {
            auto px = xy[2 * sample * kTilePixels];
            auto py = xy[(2 * sample + 1) * kTilePixels];
            for (int lane = 0; lane < kTilePixels; ++lane) {
                px.SetValue(lane, static_cast<float>(x + lane % kTileSide) + kX[sample]);
                py.SetValue(lane, static_cast<float>(y + lane / kTileSide) + kY[sample]);
            }
        }
        FloatBits inf{};
        inf.bits = 0x7f800000u;
        Duplicate(scratch[12 * kTilePixels], 1.0f, kTilePixels);
        Duplicate(scratch[kDepthBase * kTilePixels], inf.value, kWinningPlanes * kTilePixels);
        Duplicate(ids, -1, kWinningPlanes * kTilePixels);
        PipeBarrier<PIPE_ALL>();
        const int begin = offsets_.GetValue(tile);
        const int end = offsets_.GetValue(tile + 1);
        for (int ref = begin; ref < end; ++ref) {
            const int triangle = references_.GetValue(ref);
            DataCopy(packet, packets_[triangle * kPacketWords], kPacketWords);
            PipeBarrier<PIPE_ALL>();
            for (int sample = 0; sample < kSamples; ++sample) {
                Sample(scratch, ids, packet, xy, sample, x, y);
            }
        }
        for (int plane = 0; plane < kWinningPlanes; ++plane) {
            for (int row = 0; row < kTileSide; ++row) {
                const int source = plane * kTilePixels + row * kTileSide;
                const int target = plane * plane_ + (y + row) * side_ + x;
                DataCopy(depths_[target], scratch[kDepthBase * kTilePixels + source], kTileSide);
                DataCopy(triangles_[target], ids[source], kTileSide);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe_;
    GlobalTensor<int32_t> config_, offsets_, references_, triangles_;
    GlobalTensor<float> packets_, depths_;
    TBuf<QuePosition::VECCALC> work_, ids_, xy_, packet_;
    int side_ = 0;
    int tiles_x_ = 0;
    int tile_count_ = 0;
    int plane_ = 0;
};
}

extern "C" __global__ __aicore__ void libero_tile_visibility(GM_ADDR config, GM_ADDR offsets,
                                                             GM_ADDR references, GM_ADDR packets,
                                                             GM_ADDR depths, GM_ADDR triangles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TileOwner kernel;
    kernel.Init(config, offsets, references, packets, depths, triangles);
    kernel.Run();
}
