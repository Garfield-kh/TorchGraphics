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

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RobocasaBatchClipProjectGroupsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, chunk_capacity);
  TILING_DATA_FIELD_DEF(int32_t, face_capacity);
  TILING_DATA_FIELD_DEF(int32_t, vertex_count);
  TILING_DATA_FIELD_DEF(int32_t, attribute_capacity);
  TILING_DATA_FIELD_DEF(int32_t, scratch_capacity);
  TILING_DATA_FIELD_DEF(int32_t, group_count);
  TILING_DATA_FIELD_DEF(int32_t, face_base);
  TILING_DATA_FIELD_DEF(int32_t, triangle_count);
  TILING_DATA_FIELD_DEF(int32_t, triangle_base);
  TILING_DATA_FIELD_DEF(int32_t, attribute_base);
  TILING_DATA_FIELD_DEF(int32_t, vertex_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
  TILING_DATA_FIELD_DEF(int32_t, exempt_views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchClipProjectGroups, RobocasaBatchClipProjectGroupsTilingData)
}
