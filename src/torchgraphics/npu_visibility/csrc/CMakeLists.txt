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

cmake_minimum_required(VERSION 3.16)
project(LiberoTileVisibility LANGUAGES C CXX)

set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN Toolkit")
set(SOC_VERSION "Ascend910B3" CACHE STRING "Target device ABI")
set(ASCEND_HOST_ARCH "${CMAKE_SYSTEM_PROCESSOR}-linux")
include("${ASCEND_CANN_PACKAGE_PATH}/${ASCEND_HOST_ARCH}/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

ascendc_library(libero_vis SHARED tile_visibility_lb.cpp)
ascendc_compile_options(libero_vis PRIVATE -ffp-contract=off -fno-fast-math)
