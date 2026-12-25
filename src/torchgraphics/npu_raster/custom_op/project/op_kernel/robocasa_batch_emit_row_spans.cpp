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
#include "robocasa_batch_emit_row_spans_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_emit_row_spans(GM_ADDR slot_geometry, GM_ADDR slot_info, GM_ADDR group_ranges, GM_ADDR slot_extent, GM_ADDR entries, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t slot_capacity = tiling_data.slot_capacity;
    const int32_t group_count = tiling_data.group_count;
    const int32_t entry_capacity = tiling_data.entry_capacity;
    const int32_t max_side = tiling_data.max_side;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_emit_row_spans_vec(slot_geometry, slot_info, group_ranges, slot_extent, entries, slot_capacity, group_count, entry_capacity, max_side, views, workspace);
    }
}
