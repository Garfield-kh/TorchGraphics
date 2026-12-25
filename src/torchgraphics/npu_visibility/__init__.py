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

"""Ascend NPU lightweight tiled-visibility Ascend C acceleration for lit / MSAA rendering."""

from . import lb_ascendc, lb_csr
from .lb_ascendc import LiberoTileVisibility, build_candidate, install

__all__ = ["LiberoTileVisibility", "build_candidate", "install", "lb_ascendc", "lb_csr"]
