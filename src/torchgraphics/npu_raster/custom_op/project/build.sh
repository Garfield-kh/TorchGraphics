#!/usr/bin/env bash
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

set -euo pipefail

if [[ -n "${BASE_LIBS_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="$BASE_LIBS_PATH"
elif [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="$ASCEND_HOME_PATH"
elif [[ -n "${ASCEND_AICPU_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
else
    echo "ASCEND_HOME_PATH is not set; source the CANN environment first." >&2
    exit 1
fi
echo "using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

script_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="build_out"
HOST_NATIVE_DIR="host_native_tiling"
JOBS="${TORCHGRAPHICS_OP_JOBS:-$(nproc)}"
COMPUTE_UNIT="${TORCHGRAPHICS_COMPUTE_UNIT:-ascend910b}"

mkdir -p "$BUILD_DIR"
rm -rf "${BUILD_DIR:?}"/*

preset_opts_str="$(python3 "$script_path/cmake/util/preset_parse.py" "$script_path/CMakePresets.json")"
read -r -a PRESET_OPTS <<< "$preset_opts_str"

cmake_version="$(cmake --version | awk '/cmake version/{print $3; exit}')"
use_preset=1
if [[ "$(printf '%s\n%s\n' "3.19.0" "$cmake_version" | sort -V | head -n1)" != "3.19.0" ]]; then
    use_preset=0
fi

configure_cmake() {
    local extra_args=("$@")
    local common_args=(
        "-DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH"
        "-DASCEND_COMPUTE_UNIT=$COMPUTE_UNIT"
    )
    if [[ "$use_preset" == "1" ]]; then
        cmake -S . -B "$BUILD_DIR" --preset=default "${common_args[@]}" "${extra_args[@]}"
    else
        cmake -S . -B "$BUILD_DIR" "${PRESET_OPTS[@]}" "${common_args[@]}" "${extra_args[@]}"
    fi
}

target="package"
if [[ -n "${1:-}" ]]; then
    target="$1"
fi
if [[ "$preset_opts_str" == *"-DASCEND_PACK_SHARED_LIBRARY=True"* ]]; then
    target="install"
fi

if [[ "$preset_opts_str" == *"-DENABLE_CROSS_COMPILE=True"* && "$preset_opts_str" == *"-DENABLE_BINARY_PACKAGE=True"* ]]; then
    configure_cmake -DENABLE_CROSS_COMPILE=0
    cmake --build "$BUILD_DIR" --target cust_optiling -j"$JOBS"
    tiling_so="$(find "$BUILD_DIR" -type f -name "libcust_opmaster_rt2.0.so" | head -n1)"
    if [[ -z "$tiling_so" ]]; then
        echo "Failed to locate built libcust_opmaster_rt2.0.so" >&2
        exit 1
    fi
    rm -rf "$HOST_NATIVE_DIR"
    mkdir -p "$HOST_NATIVE_DIR"
    cp "$tiling_so" "$HOST_NATIVE_DIR/"
    rm -rf "${BUILD_DIR:?}"/*
    mv "$HOST_NATIVE_DIR" "$BUILD_DIR/"
    host_native_tiling_lib="$(realpath "$BUILD_DIR/$HOST_NATIVE_DIR/libcust_opmaster_rt2.0.so")"
    configure_cmake "-DHOST_NATIVE_TILING_LIB=$host_native_tiling_lib"
else
    configure_cmake
fi

cmake --build "$BUILD_DIR" --target binary -j"$JOBS"
cmake --build "$BUILD_DIR" --target "$target" -j"$JOBS"
