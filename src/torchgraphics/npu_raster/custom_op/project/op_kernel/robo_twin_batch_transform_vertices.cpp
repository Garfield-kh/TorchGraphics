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
#include "robo_twin_batch_transform_vertices_vec.h"


extern "C" __global__ __aicore__ void robo_twin_batch_transform_vertices(GM_ADDR vertices, GM_ADDR entities, GM_ADDR poses, GM_ADDR world_from_camera, GM_ADDR camera_offsets, GM_ADDR camera_vertices, GM_ADDR world_vertices, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t vertex_count = tiling_data.vertex_count;
    const int32_t vertex_words = tiling_data.vertex_words;
    const int32_t pose_count = tiling_data.pose_count;
    const int32_t vertex_pitch = tiling_data.vertex_pitch;
    const int32_t views = tiling_data.views;
    if ASCEND_IS_AIV {
        robo_twin_batch_transform_vertices_vec(vertices, entities, poses, world_from_camera, camera_offsets, camera_vertices, world_vertices, vertex_count, vertex_words, pose_count, vertex_pitch, views, workspace);
    }
}
