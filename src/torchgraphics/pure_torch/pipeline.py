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

"""High-level pure-PyTorch deterministic rendering API and synthetic scene demo.

Supports three deterministic rendering modes across CPU, NVIDIA CUDA GPUs, and Huawei Ascend NPUs:
  - ``clay``: untextured Lambertian clay shading with depth, normals, and triangle/instance IDs
  - ``textured``: perspective-correct mipmapped UV/cube texturing with clay shading and depth/IDs
  - ``lit``: analytic multi-light shading with shadows (supports ``msaa=1`` or ``msaa=4``)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .. import device as DEV
from . import glfixed as GLF
from . import glfixed_fast as GFF
from . import raster as RT5
from . import tex as TT

MODES = ("clay", "textured", "lit")


def _box_mesh(hx: float, hy: float, hz: float):
    """Return vertices, triangles, face normals, and per-corner UVs for an axis-aligned box."""
    verts = []
    tris = []
    norms = []
    uvs = []
    faces = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for n, quad in faces:
        base = len(verts)
        verts.extend(quad)
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tris.append((base + a, base + b, base + c))
            norms.append([n, n, n])
            uvs.append([uv_quad[a], uv_quad[b], uv_quad[c]])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int64),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def _checker_texture(size: int = 64, tile: int = 8) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    c = ((xx // tile + yy // tile) % 2).astype(np.uint8)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[c == 0] = (235, 95, 65)
    img[c == 1] = (245, 240, 225)
    return img


def make_synthetic_scene(device: str | torch.device | None = None, height: int = 128, width: int = 128):
    """Build a self-contained synthetic scene (textured cube + floor + light) with zero external assets."""
    dev = torch.device(DEV.default_device() if device is None else device)
    gdt = DEV.geom_dtype(dev)

    v_floor, f_floor, n_floor, uv_floor = _box_mesh(1.2, 1.2, 0.05)
    v_cube, f_cube, n_cube, uv_cube = _box_mesh(0.25, 0.25, 0.25)

    V = np.concatenate([v_floor, v_cube], axis=0)
    vobj = np.concatenate([np.zeros(len(v_floor), dtype=np.int64), np.ones(len(v_cube), dtype=np.int64)])
    F = np.concatenate([f_floor, f_cube + len(v_floor)], axis=0)
    tobj = np.concatenate([np.zeros(len(f_floor), dtype=np.int64), np.ones(len(f_cube), dtype=np.int64)])
    obj_inst = np.array([1, 2], dtype=np.int64)
    albedo = np.array([[0.72, 0.76, 0.80], [0.95, 0.95, 0.95]], dtype=np.float32)

    T = len(F)
    tri_n = np.concatenate([n_floor, n_cube], axis=0)
    tri_uv = np.concatenate([uv_floor, uv_cube], axis=0)
    tri_dir = np.zeros((T, 3, 3), dtype=np.float32)
    tri_mode = np.concatenate([np.zeros(len(f_floor), dtype=np.int64), np.ones(len(f_cube), dtype=np.int64)])
    tri_tex = np.concatenate([np.full(len(f_floor), -1, dtype=np.int64), np.zeros(len(f_cube), dtype=np.int64)])
    tri_rgba = np.concatenate(
        [
            np.tile(np.array([[0.72, 0.76, 0.80, 1.0]], dtype=np.float32), (len(f_floor), 1)),
            np.tile(np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32), (len(f_cube), 1)),
        ],
        axis=0,
    )
    # MuJoCo material columns: specular, shininess, reflectance, emission
    tri_mat = np.tile(np.array([[0.35, 0.4, 0.0, 0.0]], dtype=np.float32), (T, 1))

    # Build mip pyramid for the checkerboard texture
    tex_img = torch.tensor(_checker_texture(), dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255.0
    levels = [tex_img]
    while max(levels[-1].shape[2:]) > 1:
        h_, w_ = levels[-1].shape[2:]
        levels.append(torch.nn.functional.interpolate(levels[-1], size=(max(h_ // 2, 1), max(w_ // 2, 1)), mode="area"))
    bufs, loff, lh, lw = [], [], [], []
    off = 0
    for lv in levels:
        bufs.append(lv[0].permute(1, 2, 0).reshape(-1, 3))
        loff.append(off)
        off += lv.shape[2] * lv.shape[3]
        lh.append(lv.shape[2])
        lw.append(lv.shape[3])

    pack = {
        "V": torch.tensor(V, dtype=gdt, device=dev),
        "vobj": torch.tensor(vobj, dtype=torch.long, device=dev),
        "F": torch.tensor(F, dtype=torch.long, device=dev),
        "tobj": torch.tensor(tobj, dtype=torch.long, device=dev),
        "obj_inst": torch.tensor(obj_inst, dtype=torch.long, device=dev),
        "albedo": torch.tensor(albedo, dtype=torch.float32, device=dev),
        "near": 0.05,
    }
    texpack = {
        "mode": torch.tensor(tri_mode, dtype=torch.long, device=dev),
        "tex": torch.tensor(tri_tex, dtype=torch.long, device=dev),
        "uv": torch.tensor(tri_uv, dtype=torch.float32, device=dev),
        "dir": torch.tensor(tri_dir, dtype=torch.float32, device=dev),
        "rgba": torch.tensor(tri_rgba, dtype=torch.float32, device=dev),
        "n": torch.tensor(tri_n, dtype=torch.float32, device=dev),
        "mat": torch.tensor(tri_mat, dtype=torch.float32, device=dev),
        "buf": torch.cat(bufs, dim=0),
        "loff": torch.tensor([loff], dtype=torch.long, device=dev),
        "lh": torch.tensor([lh], dtype=torch.long, device=dev),
        "lw": torch.tensor([lw], dtype=torch.long, device=dev),
        "nlev": torch.tensor([len(levels)], dtype=torch.long, device=dev),
        "slots": torch.zeros((1, 6), dtype=torch.long, device=dev),
        "any_tex": True,
        "any_cube": False,
    }
    glprims = {
        "tri_box": torch.full((T,), -1, dtype=torch.long, device=dev),
        "box_c": torch.zeros((0, 3), dtype=torch.float32, device=dev),
        "quality": {"shadowsize": 256},
    }

    poses = np.repeat(np.eye(4, dtype=np.float64)[None], 2, axis=0)
    poses[0, 2, 3] = -0.05
    theta = math.radians(32.0)
    c_t, s_t = math.cos(theta), math.sin(theta)
    poses[1, :3, :3] = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, 1.0]])
    poses[1, :3, 3] = np.array([0.0, 0.0, 0.25])

    eye = np.array([1.05, -1.15, 0.95], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.22], dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    twc = np.eye(4, dtype=np.float64)
    twc[:3, 0] = right
    twc[:3, 1] = down
    twc[:3, 2] = fwd
    twc[:3, 3] = eye

    f_px = 1.15 * width
    intrinsics = (f_px, f_px, width / 2.0, height / 2.0)

    ldir = np.array([-0.68, -0.32, -0.66], dtype=np.float64)
    ldir /= np.linalg.norm(ldir)
    lights = [
        {
            "name": "headlight",
            "head": True,
            "directional": True,
            "castshadow": False,
            "amb": torch.tensor([0.16, 0.16, 0.18], dtype=torch.float32, device=dev),
            "dif": torch.tensor([0.22, 0.22, 0.22], dtype=torch.float32, device=dev),
            "spec": torch.tensor([0.08, 0.08, 0.08], dtype=torch.float32, device=dev),
        },
        {
            "name": "sun",
            "head": False,
            "directional": True,
            "castshadow": True,
            "pos": torch.tensor([1.5, -1.2, 2.5], dtype=gdt, device=dev),
            "dir": torch.tensor(ldir, dtype=gdt, device=dev),
            "amb": torch.tensor([0.12, 0.12, 0.12], dtype=torch.float32, device=dev),
            "dif": torch.tensor([0.82, 0.80, 0.76], dtype=torch.float32, device=dev),
            "spec": torch.tensor([0.35, 0.35, 0.35], dtype=torch.float32, device=dev),
            "att": [1.0, 0.0, 0.0],
            "cutoff": 45.0,
            "exponent": 10.0,
        },
    ]
    env = {
        "extent": 1.6,
        "center": torch.zeros(3, dtype=gdt, device=dev),
        "shadowclip": 1.0,
        "shadowscale": 0.6,
        "znear": 0.01,
        "nolight_ambient": 0.0,
    }
    return {
        "pack": pack,
        "texpack": texpack,
        "glprims": glprims,
        "lights": lights,
        "env": env,
        "poses": torch.tensor(poses, dtype=gdt, device=dev),
        "twc": torch.tensor(twc, dtype=gdt, device=dev),
        "intrinsics": intrinsics,
        "height": height,
        "width": width,
        "device": dev,
    }


@torch.no_grad()
def render_view(
    pack: dict,
    texpack: dict,
    poses: torch.Tensor,
    twc: torch.Tensor,
    intrinsics: tuple[float, float, float, float],
    height: int,
    width: int,
    *,
    mode: str = "textured",
    msaa: int = 1,
    cull: float = 0.0,
    glprims: dict | None = None,
    lights: list | None = None,
    env: dict | None = None,
    shadow: bool = True,
    shadow_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Render a single view in ``clay``, ``textured``, or ``lit`` mode.

    Return keys by mode:
      - ``clay`` / ``textured``: ``rgb`` (H,W,3 uint8), ``depth`` (H,W), ``normal`` (H,W,3),
        ``seg`` (H,W int64), ``tid`` (H,W int64 triangle ID, -1 on misses), ``hit`` (H,W bool).
      - ``lit`` (opaque analytic lighting via ``glfixed_fast.render_lit_fast2``, ``msaa`` in ``{1, 4}``):
        ``rgb`` (H,W,3 uint8), ``lit`` (H,W,3 float32), ``diffuse`` (H,W,3 float32),
        ``specular`` (H,W,3 float32). For scenes requiring one-layer transparency or planar
        reflection, call ``torchgraphics.pure_torch.glfast_lb4.render_lit_fast_lb4`` directly.
    """
    if mode not in MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODES}")
    if msaa not in (1, 4):
        raise ValueError(f"Unsupported msaa={msaa!r}; expected 1 or 4")
    dev = pack["V"].device
    gdt = DEV.geom_dtype(dev)

    if mode in ("clay", "textured"):
        depth, normal, seg, _, _, zt = RT5.render(
            pack["V"],
            pack["vobj"],
            pack["F"],
            pack["tobj"],
            pack["obj_inst"],
            pack["albedo"],
            poses,
            twc,
            intrinsics,
            height,
            width,
            pack["near"],
            cull=cull,
            dtype=gdt,
        )
        hit = zt[3].view(height, width)
        shade = TT.clay_factor(normal.float())
        if mode == "clay":
            rgb_f = (shade * hit.to(shade.dtype))[..., None].expand(height, width, 3)
        else:
            alb, _ = TT.tex_albedo(texpack, pack["V"], pack["vobj"], pack["F"], zt, poses, twc, intrinsics, height, width)
            rgb_f = alb * shade[..., None]
        return {
            "rgb": TT.to_u8(rgb_f),
            "depth": depth,
            "normal": normal,
            "seg": seg,
            "tid": zt[1].view(height, width),
            "hit": hit,
        }

    if glprims is None or lights is None or env is None:
        raise ValueError(f"Mode {mode!r} requires glprims, lights, and env")
    pattern = ((0.5, 0.5),) if msaa == 1 else GLF.MSAA4_FLIPY
    out = GFF.render_lit_fast2(
        RT5,
        TT,
        texpack,
        glprims,
        lights,
        env,
        pack,
        poses,
        twc,
        intrinsics,
        height,
        width,
        pattern=pattern,
        cull=cull,
        S=shadow_size,
        dt=torch.float32,
        vdt=gdt,
        shadow=shadow,
        bg=0.0,
    )
    return {
        "rgb": TT.to_u8(out["lit"]),
        "lit": out["lit"],
        "diffuse": out["diffuse"],
        "specular": out["specular"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a self-contained TorchGraphics pure-PyTorch demo.")
    parser.add_argument("--device", default=None, help="Target device: cpu, cuda, npu (default: auto)")
    parser.add_argument("--mode", choices=MODES, default="textured")
    parser.add_argument("--msaa", type=int, choices=(1, 4), default=1, help="MSAA sample count for lit mode (1 or 4)")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--output-png", type=Path, help="Optional path to save rendered PNG")
    args = parser.parse_args(argv)

    scene = make_synthetic_scene(device=args.device, height=args.height, width=args.width)
    DEV.sync_device(scene["device"])
    t0 = time.perf_counter()
    res = render_view(
        scene["pack"],
        scene["texpack"],
        scene["poses"],
        scene["twc"],
        scene["intrinsics"],
        scene["height"],
        scene["width"],
        mode=args.mode,
        msaa=args.msaa,
        glprims=scene["glprims"],
        lights=scene["lights"],
        env=scene["env"],
    )
    DEV.sync_device(scene["device"])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rgb = res["rgb"].detach().cpu().numpy()

    if args.output_png is not None:
        from PIL import Image

        args.output_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(args.output_png)

    summary = {
        "device": str(scene["device"]),
        "mode": args.mode,
        "msaa": args.msaa if args.mode == "lit" else 1,
        "resolution": [args.height, args.width],
        "render_ms": round(dt_ms, 3),
        "rgb_shape": list(rgb.shape),
        "rgb_mean": round(float(rgb.mean()), 3),
        "nonzero_pixels": int((rgb.sum(axis=-1) > 0).sum()),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
