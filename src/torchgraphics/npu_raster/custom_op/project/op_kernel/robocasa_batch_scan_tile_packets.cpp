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

#include "tensorutils_cce.h"
using namespace ascrip;
#include "robocasa_batch_scan_tile_packets_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_scan_tile_packets(GM_ADDR counts, GM_ADDR ranges_flat, GM_ADDR status, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t tiles_x = tiling_data.tiles_x;
    const int32_t tiles_y = tiling_data.tiles_y;
    const int32_t count_pitch = tiling_data.count_pitch;
    const int32_t range_elements = tiling_data.range_elements;
    const int32_t packet_capacity = tiling_data.packet_capacity;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_scan_tile_packets_vec(counts, ranges_flat, status, tiles_x, tiles_y, count_pitch, range_elements, packet_capacity, views, workspace);
    }
}
