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

"""Portable pure-PyTorch deterministic rendering pipeline (clay, textured, lit)."""

from __future__ import annotations

import importlib

_SUBMODULES = {
    "cull_exempt",
    "glfast",
    "glfast_lb",
    "glfast_lb2",
    "glfast_lb3",
    "glfast_lb4",
    "glfixed",
    "glfixed_fast",
    "glfixed_lb",
    "glplane",
    "glrefl",
    "glreflect",
    "lit",
    "pipeline",
    "raster",
    "sapien_deferred",
    "sapien_deferred_nm",
    "sky_cube",
    "tex",
}
_PIPELINE_EXPORTS = {"MODES", "make_synthetic_scene", "render_view"}

__all__ = sorted(_SUBMODULES | _PIPELINE_EXPORTS)


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _PIPELINE_EXPORTS:
        mod = importlib.import_module(f"{__name__}.pipeline")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
