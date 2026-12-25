# TorchGraphics

[简体中文](README.md) | [English](README_en.md)

Graphics in PyTorch — deterministic 3D simulation rendering across CPU, NVIDIA GPUs, and Huawei Ascend NPUs.

## Scope & Architecture

Traditional robotics and embodied-AI simulators (MuJoCo, SAPIEN, PyBullet) depend heavily on OpenGL, EGL, or Vulkan graphics drivers, which are unavailable on headless AI accelerators such as Huawei Ascend NPUs. TorchGraphics replaces the graphics rendering frontend with deterministic PyTorch tensor pipelines and optional hardware-specific operator acceleration, outputting RGB, depth, normals, and triangle/instance IDs aligned with native simulators.

TorchGraphics is a focused deterministic rendering library (perspective rasterization, perspective-correct mipmapped texturing, analytic multi-light shading, shadow mapping, single-layer transparency, planar reflections, and 4x MSAA) — it is **not** a general-purpose OpenGL/Vulkan API compatibility layer.

### Rendering Modes & Execution Paths

| Mode | Visual Features | Portable Pure-PyTorch Path (Zero Custom Ops) | Optional Hardware-Accelerated Backend | Typical Use |
|---|---|---|---|---|
| `clay` | Geometry rasterization + Lambertian clay shading + depth, normals, instance & triangle IDs | `torchgraphics.pure_torch` (CPU / CUDA / Ascend NPU) | — | Geometry debugging & structural ablations |
| `textured` | Perspective-correct mipmapped 2D/cube texturing + clay shading + depth & IDs | `torchgraphics.pure_torch` (`raster` + `tex`) | Ascend NPU: `torchgraphics.npu_raster` (Ascend C / ACLNN batched rasterizer)<br/>NVIDIA GPU: `torchgraphics.gpu_triton.t2x4` (Triton rasterizer) | Geometry- and semantic-driven control, fast batched rendering |
| `lit` | Textured + multi-light Blinn-Phong shading + shadow maps + optional 4x MSAA (plus 1-layer alpha & planar reflection via `glfast_lb4`) | `torchgraphics.pure_torch` (`glfixed_fast` opaque; `glfast_lb4` w/ 1-layer alpha & reflection) | Ascend NPU: `torchgraphics.npu_visibility` (single-kernel Ascend C tiled visibility + host C++ CSR, bit-exact with PyTorch)<br/>NVIDIA GPU: `torchgraphics.gpu_triton.lit_*` (low-level Triton composition kernels) | Appearance-sensitive vision tasks requiring lighting, shadows, and AA |

## Visual Comparison

Same episode and camera view. Left to right: simulator `Native`, `GPU textured clay` (`textured`), `GPU lit` (`lit`), `NPU textured clay` (`textured`), and `NPU lit` (`lit`).

**LIBERO (MuJoCo)**

<img src="assets/compare/libero_compare.gif" width="100%" alt="LIBERO comparison">

**RoboCasa (MuJoCo)**

<img src="assets/compare/robocasa_compare.gif" width="100%" alt="RoboCasa comparison">

**MetaWorld (MuJoCo)**

<img src="assets/compare/metaworld_compare.gif" width="100%" alt="MetaWorld comparison">

**ManiSkill3 (SAPIEN)**

<img src="assets/compare/maniskill3_compare.gif" width="100%" alt="ManiSkill3 comparison">

## Reference Software Stack & Compatibility

| Component | Reference Ascend NPU Host (Atlas A2 / 910B3) | Reference NVIDIA GPU Host (A800) |
|---|---|---|
| Host CPU | Kunpeng 920 (`aarch64`) | `x86_64` |
| Driver / System Toolkit | Driver `25.5.1` (`V100R001C23SPC006B220`), CANN `8.5.2` (`V100R001C25SPC005B220`) | CUDA 12.6 / 12.8 |
| Python | `3.11.17` (`requires-python >= 3.10`) | `3.10` / `3.11` |
| PyTorch | `torch==2.10.0` + `torch-npu==2.10.0` | `torch==2.7.1` (CUDA) |
| NumPy / Pillow | `numpy==1.26.4`, `Pillow==12.3.0` | `numpy>=1.26.4`, `Pillow>=10.0.0` |
| Precision | FP32 geometry & shading (do not downcast geometry to BF16) | FP64 geometry / FP32 shading |

> **Version Compatibility Note:** The table above records the exact software stack installed on our reference development host. For fresh installations, please follow the official Ascend PyTorch–CANN compatibility matrix (<https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md>; e.g. unmodified `torch-npu==2.10.0` officially pairs with `CANN 9.0.0`, or install the matching `torch-npu` wheel for your CANN release).

## Quick Start

### 1. Install PyTorch First, Then TorchGraphics

Install a platform-matched PyTorch build first (CPU, CUDA, or Huawei Ascend `torch` + `torch-npu` matching your CANN toolkit), then install TorchGraphics:

```bash
# Step 1: install PyTorch (and torch-npu on Ascend) for your target hardware
# Step 2: install Python runtime dependencies and TorchGraphics
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# Optional: MuJoCo scene exporters (validated on MuJoCo 3.2.2–3.3.2)
# pip install "mujoco>=3.1.6,<4.0.0"
```

### 2. Zero-Dataset Synthetic Scene Demo (CPU / GPU / Ascend NPU)

Runs a self-contained synthetic scene (checkerboard cube + floor + shadow-casting directional light) with zero external assets:

```bash
# Dry-run command check
DRY_RUN=1 ./scripts/run_demo.sh

# Run clay, textured, or lit + 4x MSAA (set DEVICE=cuda or DEVICE=npu on accelerators)
DEVICE=cpu MODE=clay ./scripts/run_demo.sh
DEVICE=cpu MODE=textured ./scripts/run_demo.sh
DEVICE=cpu MODE=lit MSAA=4 ./scripts/run_demo.sh

# Or invoke the package CLI directly
python3 -m torchgraphics.pure_torch --device cpu --mode lit --msaa 4
```

Python API example:

```python
from torchgraphics.pure_torch import make_synthetic_scene, render_view

scene = make_synthetic_scene(device="cpu", height=256, width=256)

# clay / textured returns rgb, depth, normal, seg, tid, hit
tex_out = render_view(
    scene["pack"], scene["texpack"], scene["poses"], scene["twc"],
    scene["intrinsics"], scene["height"], scene["width"],
    mode="textured",
)

# lit returns rgb, lit, diffuse, specular (supports msaa=1 or msaa=4)
lit_out = render_view(
    scene["pack"], scene["texpack"], scene["poses"], scene["twc"],
    scene["intrinsics"], scene["height"], scene["width"],
    mode="lit", msaa=4,
    glprims=scene["glprims"], lights=scene["lights"], env=scene["env"],
)
```

### 3. Build & Activate Ascend C Operators on an Ascend NPU Host (Optional)

No precompiled `.so` binaries or third-party packaging scripts are distributed in this repository. At build time, `torchgraphics.npu_raster.custom_op.vendor` copies `cmake/` and `scripts/` directly from your locally installed CANN toolkit (`$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize`) and passes `-DASCEND_CANN_PACKAGE_PATH` and `-DASCEND_COMPUTE_UNIT` explicitly to CMake; `npu_visibility` compiles directly via `$ASCEND_HOME_PATH/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake`. Building `npu_raster` via host CANN `opc` requires standard CANN Python packages (`decorator`, `attrs`, `cloudpickle`, `scipy`, `sympy`, `psutil`) in the active Python environment.

Target controls:
- `ASCEND_COMPUTE_UNIT` (default `ascend910b`) targets `npu_raster` (ACLNN batched rasterization) builds.
- `SOC_VERSION` (default `Ascend910B3`) targets `npu_visibility` (single-kernel `ascendc.cmake`) builds.

```bash
# Preview exact build commands without running CMake
DRY_RUN=1 ./scripts/build_npu_ops.sh

# Build both Ascend rasterization and tiled-visibility libraries on Atlas A2 (910B3; CANN 8.5.2 / 9.1.0)
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
BUILD_TARGET=all ASCEND_COMPUTE_UNIT=ascend910b SOC_VERSION=Ascend910B3 \
  ./scripts/build_npu_ops.sh
```

Running the compiled custom operators on an Ascend NPU host:

```bash
# 1) Batched Ascend ACLNN rasterizer CLI on prepared scene archives
torchgraphics-render list
torchgraphics-render bench --benchmark libero --pairs-root <PAIRS> --scenes-root <SCENES> \
  --episode <EPISODE> --warmup-frames 0 --frames 0 1 --card 0 \
  --vendor ./build_ascend/ascend_raster_vendor/custom_op/vendors/customize --output ./raster_bench_out
```

```python
# 2) Attach the Ascend C tiled-visibility hook to pure-PyTorch lit rendering
#    (falls back cleanly to pure PyTorch for unsupported call shapes/offsets)
from torchgraphics.pure_torch import cull_exempt
from torchgraphics.npu_visibility import install

backend = install(
    cull_exempt,
    library="./build_ascend/ascend_visibility/lib/liblibero_vis.so",
    host_csr_library="./build_ascend/ascend_visibility/libhost_csr_lb.so",
    csr="cpp",
    validate=True,  # optional same-card bit-exactness check vs pure PyTorch
)
```

### 4. Offline Verification & Compliance Check (CPU-Only)

Runs pure-PyTorch CPU unit tests, lazy-import/CLI/hook fallback checks, dry-run build checks, and the repository compliance gate (does **not** compile or execute Ascend C custom operators):

```bash
./scripts/run_check.sh
```

## Repository Layout

```text
TorchGraphics/
├── LICENSE                         # Apache-2.0
├── NOTICE                          # Trademark & third-party provenance attributions
├── README.md                       # Simplified Chinese README (default)
├── README_en.md                    # English README
├── assets/compare/                 # Native vs GPU / Ascend NPU comparison GIFs
├── pyproject.toml
├── requirements.txt
├── scripts/
│   ├── build_npu_ops.sh            # Host CANN Ascend C build wrapper (supports DRY_RUN=1)
│   ├── run_demo.sh                 # Synthetic pure-PyTorch demo (supports DRY_RUN=1)
│   └── run_check.sh                # Offline CPU test + compliance gate (supports DRY_RUN=1)
├── src/torchgraphics/
│   ├── device.py                   # CPU / CUDA / Ascend NPU portability helpers
│   ├── exporters/                  # Optional MuJoCo geometry & texture/material exporters (numpy + mujoco)
│   ├── pure_torch/                 # Portable pure-PyTorch rasterizer & analytic shading (clay / textured / lit)
│   ├── npu_raster/                 # Ascend NPU batched textured rasterizer (Ascend C / ACLNN sources & runtime)
│   ├── npu_visibility/             # Ascend NPU lightweight single-kernel tiled visibility (Ascend C + host C++ CSR)
│   └── gpu_triton/                 # Optional NVIDIA GPU Triton rasterizer & lit composition kernels
└── tests/
    ├── test_pure_torch_cpu.py      # End-to-end synthetic CPU render & determinism tests
    ├── test_imports_and_cli.py     # Lazy imports, CLI, visibility hook fallbacks, loader & dry-run checks
    └── test_compliance.py          # License header, zero-binary, and hygiene gate
```

## Citation

If you find TorchGraphics useful in your research or engineering work, please cite it as follows (technical report / arXiv link coming soon):

```bibtex
@misc{torchgraphics2026,
  title        = {TorchGraphics},
  author       = {TorchGraphics Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/Garfield-kh/TorchGraphics}},
  note         = {arXiv:XXXX.XXXXX (coming soon)}
}
```

## License

Apache License 2.0. See `LICENSE` and `NOTICE` for details.

> Independence Notice: TorchGraphics is an independent, Apache-2.0 licensed, community-maintained open-source project built on PyTorch (BSD-style license). It is not affiliated with, sponsored by, or endorsed by The Linux Foundation or the PyTorch Foundation. PyTorch, the PyTorch logo, and related marks are trademarks of The Linux Foundation.
