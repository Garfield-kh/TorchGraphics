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
#include "robocasa_batch_cull_chunks_vec.h"


extern "C" __global__ __aicore__ void robocasa_batch_cull_chunks(GM_ADDR owners, GM_ADDR centers, GM_ADDR radii, GM_ADDR poses, GM_ADDR world_from_camera, GM_ADDR camera, GM_ADDR scratch, GM_ADDR counts, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t chunk_count = tiling_data.chunk_count;
    const int32_t pose_count = tiling_data.pose_count;
    const int32_t group_count = tiling_data.group_count;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robocasa_batch_cull_chunks_vec(owners, centers, radii, poses, world_from_camera, camera, scratch, counts, chunk_count, pose_count, group_count, views, workspace);
    }
}
