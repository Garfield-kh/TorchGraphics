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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -z "${CANN_PATH:-}" ]]; then
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        CANN_PATH="$ASCEND_HOME_PATH"
    elif [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
        CANN_PATH="$ASCEND_TOOLKIT_HOME"
    elif [[ -d "/usr/local/Ascend/ascend-toolkit/latest" ]]; then
        CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    elif [[ -d "/usr/local/Ascend/cann" ]]; then
        CANN_PATH="/usr/local/Ascend/cann"
    else
        CANN_PATH="/usr/local/Ascend/cann-8.5.2"
    fi
fi
# Target controls:
#   ASCEND_COMPUTE_UNIT targets Ascend ACLNN rasterization operator builds (e.g. ascend910b)
#   SOC_VERSION targets Ascend C tiled-visibility single-kernel builds (e.g. Ascend910B3)
ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT:-ascend910b}"
SOC_VERSION="${SOC_VERSION:-Ascend910B3}"
BUILD_TARGET="${BUILD_TARGET:-all}"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/build_ascend}"
JOBS="${JOBS:-4}"
DRY_RUN="${DRY_RUN:-0}"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[DRY_RUN] %s\n' "$*"
    else
        "$@"
    fi
}

if [[ "$BUILD_TARGET" != "raster" && "$BUILD_TARGET" != "visibility" && "$BUILD_TARGET" != "all" ]]; then
    echo "Unsupported BUILD_TARGET=$BUILD_TARGET (expected: raster, visibility, all)" >&2
    exit 2
fi

if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$CANN_PATH/set_env.sh" ]]; then
        # CANN set_env.sh may reference unset LD_LIBRARY_PATH/PYTHONPATH/CMAKE_PREFIX_PATH.
        set +u
        # shellcheck disable=SC1091
        source "$CANN_PATH/set_env.sh"
        set -u
    elif [[ -f "$CANN_PATH/bin/setenv.bash" ]]; then
        set +u
        # shellcheck disable=SC1091
        source "$CANN_PATH/bin/setenv.bash"
        set -u
    else
        echo "CANN environment script not found under $CANN_PATH" >&2
        exit 1
    fi
fi

if [[ "$BUILD_TARGET" == "raster" || "$BUILD_TARGET" == "all" ]]; then
    RASTER_OUT="$BUILD_ROOT/ascend_raster_vendor"
    if [[ "$DRY_RUN" == "1" ]]; then
        run_cmd "$PYTHON_BIN" -m torchgraphics.npu_raster.custom_op.build \
            --cann-path "$CANN_PATH" \
            --output "$RASTER_OUT" \
            --compute-unit "$ASCEND_COMPUTE_UNIT" \
            --jobs "$JOBS" \
            --dry-run
    else
        run_cmd "$PYTHON_BIN" -m torchgraphics.npu_raster.custom_op.build \
            --cann-path "$CANN_PATH" \
            --output "$RASTER_OUT" \
            --compute-unit "$ASCEND_COMPUTE_UNIT" \
            --jobs "$JOBS"
    fi
fi

if [[ "$BUILD_TARGET" == "visibility" || "$BUILD_TARGET" == "all" ]]; then
    VIS_SRC="$REPO_ROOT/src/torchgraphics/npu_visibility/csrc"
    VIS_OUT="$BUILD_ROOT/ascend_visibility"
    run_cmd env ASCEND_RT_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= cmake -S "$VIS_SRC" -B "$VIS_OUT" \
        -DCMAKE_BUILD_TYPE=Release \
        -DASCEND_CANN_PACKAGE_PATH="$CANN_PATH" \
        -DSOC_VERSION="$SOC_VERSION"
    run_cmd env ASCEND_RT_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= cmake --build "$VIS_OUT" --parallel "$JOBS"
    run_cmd g++ -O3 -shared -fPIC "$VIS_SRC/host_csr_lb.cpp" -o "$VIS_OUT/libhost_csr_lb.so"
    if [[ "$DRY_RUN" != "1" ]]; then
        if [[ ! -f "$VIS_OUT/lib/liblibero_vis.so" || ! -f "$VIS_OUT/libhost_csr_lb.so" ]]; then
            echo "Visibility build artifacts missing under $VIS_OUT" >&2
            exit 1
        fi
        echo "Built visibility libraries: $VIS_OUT/lib/liblibero_vis.so and $VIS_OUT/libhost_csr_lb.so"
    fi
fi
