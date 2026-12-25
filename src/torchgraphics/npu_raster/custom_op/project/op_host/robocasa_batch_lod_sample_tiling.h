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
BEGIN_TILING_DATA_DEF(RobocasaBatchLodSampleTilingData)
  TILING_DATA_FIELD_DEF(int32_t, pixels);
  TILING_DATA_FIELD_DEF(int32_t, pitch);
  TILING_DATA_FIELD_DEF(int32_t, blocks);
  TILING_DATA_FIELD_DEF(int32_t, mip_elements);
  TILING_DATA_FIELD_DEF(int32_t, slot_count);
  TILING_DATA_FIELD_DEF(int32_t, mip_stride);
  TILING_DATA_FIELD_DEF(int64_t, texture_elements);
  TILING_DATA_FIELD_DEF(int32_t, rgb_elements);
  TILING_DATA_FIELD_DEF(int32_t, rgb_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RobocasaBatchLodSample, RobocasaBatchLodSampleTilingData)
}
