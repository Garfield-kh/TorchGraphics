# TorchGraphics

[简体中文](README.md) | [English](README_en.md)

基于 PyTorch 的跨硬件确定性三维仿真渲染前端——支持 CPU、NVIDIA GPU 与华为昇腾 NPU。

## 定位与架构

传统机器人与具身智能仿真器（MuJoCo、SAPIEN、PyBullet 等）的画面渲染高度依赖 OpenGL、EGL 或 Vulkan 图形驱动栈，在无图形驱动的 AI 加速服务器（如华为昇腾 NPU）上通常只能退回低速 CPU 软件渲染。TorchGraphics 用确定性的 PyTorch 张量管线和可选的硬件加速算子替代传统图形渲染前端，直接输出与原生仿真器对齐的 RGB 图像、深度图、法线与三角形/实例 ID。

TorchGraphics 专注于面向三维仿真场景的确定性图形渲染（透视光栅化、透视校正 Mipmap 纹理采样、解析多光源着色、阴影贴图、单层透明混合、平面反射与 4× MSAA 抗锯齿），**并非**通用 OpenGL / Vulkan API 兼容层。

### 渲染模式与执行路径

| 渲染模式 | 画面内容与特性 | 通用纯 PyTorch 路径（零自定义算子） | 可选硬件加速后端 | 典型用途 |
|---|---|---|---|---|
| `clay`（白模） | 几何光栅化 + 基础 Lambert 明暗 + 深度 / 法线 / 实例与三角形 ID | `torchgraphics.pure_torch`（CPU / CUDA / 昇腾 NPU） | — | 几何调试与结构消融 |
| `textured`（贴图） | 透视校正 Mipmap 贴图（2D / 立方体贴图）+ 基础明暗 + 深度与 ID | `torchgraphics.pure_torch`（`raster` + `tex`） | 昇腾 NPU：`torchgraphics.npu_raster`（Ascend C / ACLNN 批处理光栅）<br/>NVIDIA GPU：`torchgraphics.gpu_triton.t2x4`（Triton 光栅核） | 几何与语义驱动策略、轻量快速渲染 |
| `lit`（完整光影） | 贴图 + 多光源 Blinn-Phong 着色 + Shadow Map + 可选 4× MSAA（`glfast_lb4` 另支持单层透明与平面反射） | `torchgraphics.pure_torch`（`glfixed_fast` 不透明光影；`glfast_lb4` 含单层透明与平面反射） | 昇腾 NPU：`torchgraphics.npu_visibility`（单核 Ascend C 分块可见性 + 宿主 C++ CSR，与纯 PyTorch 逐位一致）<br/>NVIDIA GPU：`torchgraphics.gpu_triton.lit_*`（底层 Triton 合成核） | 对光照、阴影与抗锯齿敏感的视觉任务 |

## 画质与模式对比

同一局、同一相机。从左到右依次为：仿真器原生（`Native`）、GPU 贴图（`textured`）、GPU 完整光影（`lit`）、昇腾 NPU 贴图（`textured`）、昇腾 NPU 完整光影（`lit`）。

**LIBERO（MuJoCo）**

<img src="assets/compare/libero_compare.gif" width="100%" alt="LIBERO comparison">

**RoboCasa（MuJoCo）**

<img src="assets/compare/robocasa_compare.gif" width="100%" alt="RoboCasa comparison">

**MetaWorld（MuJoCo）**

<img src="assets/compare/metaworld_compare.gif" width="100%" alt="MetaWorld comparison">

**ManiSkill3（SAPIEN）**

<img src="assets/compare/maniskill3_compare.gif" width="100%" alt="ManiSkill3 comparison">

## 参考软件栈与版本说明

| 组件 | 参考昇腾 NPU 环境（Atlas A2 / 910B3） | 参考 NVIDIA GPU 环境（A800） |
|---|---|---|
| 宿主 CPU | 鲲鹏 920（`aarch64`） | `x86_64` |
| 驱动 / 工具链 | Driver `25.5.1`（`V100R001C23SPC006B220`）、CANN `8.5.2`（`V100R001C25SPC005B220`） | CUDA 12.6 / 12.8 |
| Python | `3.11.17`（要求 `>= 3.10`） | `3.10` / `3.11` |
| PyTorch | `torch==2.10.0` + `torch-npu==2.10.0` | `torch==2.7.1`（CUDA） |
| NumPy / Pillow | `numpy==1.26.4`、`Pillow==12.3.0` | `numpy>=1.26.4`、`Pillow>=10.0.0` |
| 计算精度 | 几何与着色全程 FP32（请勿将几何精度降至 BF16） | 几何 FP64 / 着色 FP32 |

> **版本兼容性提示：** 上表记录了开发与验证宿主机已安装的精确组件组合。若在新环境从零安装，请优先参照昇腾官方 PyTorch–CANN 兼容矩阵（<https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md>，例如官方 `torch-npu==2.10.0` 对应 `CANN 9.0.0`，或按本机 CANN 版本选择对应 `torch-npu` wheel）。

## 快速开始

### 1. 安装环境

请先安装与目标硬件匹配的 PyTorch（CPU / CUDA，或在昇腾环境安装与 CANN 配套的 `torch` 与 `torch-npu`），再安装 TorchGraphics：

```bash
# 第一步：按你的硬件平台安装 PyTorch（昇腾平台同时安装对应版本 torch-npu）
# 第二步：安装依赖并以可编辑模式安装 TorchGraphics
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 可选：如需使用 MuJoCo 场景导出器（已在 MuJoCo 3.2.2–3.3.2 验证）
# pip install "mujoco>=3.1.6,<4.0.0"
```

### 2. 零外部数据集合成场景演示（CPU / GPU / 昇腾 NPU）

内置自包含合成场景（棋盘格贴图立方体 + 地面 + 投射阴影定向光源），无需下载任何外部数据即可直接运行三种模式：

```bash
# 仅预览命令（不执行）
DRY_RUN=1 ./scripts/run_demo.sh

# 运行白模、贴图、或完整光影 + 4x MSAA（将 DEVICE 改为 cuda 或 npu 可切到对应加速器）
DEVICE=cpu MODE=clay ./scripts/run_demo.sh
DEVICE=cpu MODE=textured ./scripts/run_demo.sh
DEVICE=cpu MODE=lit MSAA=4 ./scripts/run_demo.sh

# 或直接通过模块命令行调用
python3 -m torchgraphics.pure_torch --device cpu --mode lit --msaa 4
```

Python 接口调用示例：

```python
from torchgraphics.pure_torch import make_synthetic_scene, render_view

scene = make_synthetic_scene(device="cpu", height=256, width=256)

# clay / textured 模式输出 rgb, depth, normal, seg, tid, hit
tex_out = render_view(
    scene["pack"], scene["texpack"], scene["poses"], scene["twc"],
    scene["intrinsics"], scene["height"], scene["width"],
    mode="textured",
)

# lit 模式输出 rgb, lit, diffuse, specular（支持 msaa=1 或 msaa=4）
lit_out = render_view(
    scene["pack"], scene["texpack"], scene["poses"], scene["twc"],
    scene["intrinsics"], scene["height"], scene["width"],
    mode="lit", msaa=4,
    glprims=scene["glprims"], lights=scene["lights"], env=scene["env"],
)
```

### 3. 在昇腾 NPU 宿主机本地编译与启用 Ascend C 算子（可选加速）

本仓库不分发任何预编译 `.so` 二进制文件或第三方 GPL 打包脚本。构建期由 `torchgraphics.npu_raster.custom_op.vendor` 直接从本机已安装的 CANN 工具链（`$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize`）复制 CMake 模板并通过命令行显式传入 CANN 路径与目标计算单元；`npu_visibility` 直接通过 `$ASCEND_HOME_PATH/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake` 编译。编译 `npu_raster` 时宿主机 CANN `opc` 工具链需要当前 Python 环境具备 `decorator`、`attrs`、`cloudpickle`、`scipy`、`sympy`、`psutil` 等基础包。

目标芯片参数说明：
- `ASCEND_COMPUTE_UNIT`（默认 `ascend910b`）：控制 `npu_raster`（ACLNN 批处理光栅算子）目标芯片；
- `SOC_VERSION`（默认 `Ascend910B3`）：控制 `npu_visibility`（单核分块可见性算子）目标芯片。

```bash
# 仅预览编译命令（不执行 CMake）
DRY_RUN=1 ./scripts/build_npu_ops.sh

# 在 Atlas A2（910B3）宿主机同时编译光栅算子与分块可见性算子（兼容 CANN 8.5.2 / 9.1.0）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
BUILD_TARGET=all ASCEND_COMPUTE_UNIT=ascend910b SOC_VERSION=Ascend910B3 \
  ./scripts/build_npu_ops.sh
```

编译完成后调用示例：

```bash
# 1) 调用昇腾批处理光栅命令行（需准备导出后的离线场景包）
torchgraphics-render list
torchgraphics-render bench --benchmark libero --pairs-root <PAIRS> --scenes-root <SCENES> \
  --episode <EPISODE> --warmup-frames 0 --frames 0 1 --card 0 \
  --vendor ./build_ascend/ascend_raster_vendor/custom_op/vendors/customize --output ./raster_bench_out
```

```python
# 2) 为纯 PyTorch 光影渲染挂载昇腾分块可见性加速核（不满足条件时自动无损回退至纯 PyTorch）
from torchgraphics.pure_torch import cull_exempt
from torchgraphics.npu_visibility import install

backend = install(
    cull_exempt,
    library="./build_ascend/ascend_visibility/lib/liblibero_vis.so",
    host_csr_library="./build_ascend/ascend_visibility/libhost_csr_lb.so",
    csr="cpp",
    validate=True,  # 可选：开启同卡逐位一致性校验
)
```

### 4. 离线单元测试与合规自检（纯 CPU）

验证纯 PyTorch 三档渲染确定性、模块懒加载、可见性钩子回退逻辑、干跑构建及 Apache-2.0 / 零二进制门禁（不编译也不执行 Ascend C 自定义算子）：

```bash
./scripts/run_check.sh
```

## 目录结构

```text
TorchGraphics/
├── LICENSE                         # Apache-2.0 许可证
├── NOTICE                          # 商标声明与第三方开源来源归属
├── README.md                       # 简体中文文档（默认）
├── README_en.md                    # 英文文档
├── assets/compare/                 # 原生 vs GPU / 昇腾 NPU 渲染对比动图
├── pyproject.toml
├── requirements.txt
├── scripts/
│   ├── build_npu_ops.sh            # 昇腾 Ascend C 算子本地编译脚本（支持 DRY_RUN=1）
│   ├── run_demo.sh                 # 合成场景纯 PyTorch 渲染演示（支持 DRY_RUN=1）
│   └── run_check.sh                # 离线 CPU 单测与合规门禁（支持 DRY_RUN=1）
├── src/torchgraphics/
│   ├── device.py                   # CPU / CUDA / 昇腾 NPU 设备与精度适配工具
│   ├── exporters/                  # 可选 MuJoCo 几何与纹理材质导出器（仅需 numpy + mujoco）
│   ├── pure_torch/                 # 跨硬件纯 PyTorch 光栅化与解析着色管线（clay / textured / lit）
│   ├── npu_raster/                 # 昇腾 NPU 批处理贴图光栅后端（Ascend C / ACLNN 源码与运行时）
│   ├── npu_visibility/             # 昇腾 NPU 轻量单核分块可见性加速（Ascend C + 宿主 C++ CSR）
│   └── gpu_triton/                 # 可选 NVIDIA GPU Triton 光栅与光影合成核
└── tests/
    ├── test_pure_torch_cpu.py      # 纯 PyTorch CPU 三档渲染与确定性端到端测试
    ├── test_imports_and_cli.py     # 懒加载、CLI、可见性钩子回退、加载器与干跑构建测试
    └── test_compliance.py          # 许可头、零二进制与代码卫生门禁
```

## 引用

如果你在研究或工程中使用了 TorchGraphics，欢迎按以下格式引用（技术报告 / arXiv 链接即将更新）：

```bibtex
@misc{torchgraphics2026,
  title        = {TorchGraphics},
  author       = {TorchGraphics Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/Garfield-kh/TorchGraphics}},
  note         = {arXiv:XXXX.XXXXX (coming soon)}
}
```

## 开源协议

本项目基于 Apache License 2.0 开源，详见 `LICENSE` 与 `NOTICE`。

> 独立性声明：TorchGraphics 是基于 PyTorch（BSD 许可）构建的独立开源社区项目，与 The Linux Foundation 及 PyTorch Foundation 无隶属、赞助或背书关系。PyTorch、PyTorch 徽标及相关标识均为 The Linux Foundation 的商标。
