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

# sky_cube.py - MuJoCo skybox as a background image: sample a skybox cube texture per pixel view direction (OpenGL cube-map face rules, nearest texel), numpy + torch twins.
# cube: (6, S, S, 3) u8, faces in MuJoCo/OpenGL order (+X, -X, +Y, -Y, +Z, -Z); R: 3x3 world-to-texture rotation.
import itertools
import numpy as np


def _orients():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            R = [[0, 0, 0] for _ in range(3)]
            for i in range(3): R[i][p[i]] = s[i]
            out.append(tuple(tuple(r) for r in R))
    out.sort(key=lambda R: R != ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    return out


ORIENTS = _orients()            # 48 signed axis permutations, identity first


def _face_st(x, y, z, ax, ay, az, where, stack):
    fx = (ax >= ay) & (ax >= az); fy = (~fx) & (ay >= az); fz = ~(fx | fy)
    face = where(fx, where(x > 0, 0, 1), where(fy, where(y > 0, 2, 3), where(z > 0, 4, 5)))
    ma = where(fx, ax, where(fy, ay, az))
    sc = where(fx, where(x > 0, -z, z), where(fy, x, where(z > 0, x, -x)))
    tc = where(fx, -y, where(fy, where(y > 0, z, -z), -y))
    return face, 0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0)


def sample_cube_np(cube, d):
    """cube (6,S,S,3), d (...,3) directions in texture frame -> (...,3) float64 0..255"""
    S = cube.shape[1]; x, y, z = d[..., 0], d[..., 1], d[..., 2]
    face, s, t = _face_st(x, y, z, np.abs(x), np.abs(y), np.abs(z), np.where, np.stack)
    iu = np.clip((s * S).astype(np.int64), 0, S - 1); iv = np.clip((t * S).astype(np.int64), 0, S - 1)
    return cube[face, iv, iu].astype(np.float64)


def sky_image(cube, R, Twc, K, H, W, sx=0.5, sy=0.5):
    """torch. cube (6,S,S,3) f32 0..1 on device, R (3,3), Twc (4,4) camera-to-world (cv axes), K = (fx, fy, cx, cy) -> (H,W,3) f32 0..1: the skybox seen at sub-pixel sample (sx, sy)."""
    import torch
    from .. import device as DEV
    dev = cube.device; S = cube.shape[1]; f = DEV.geom_dtype(dev)
    u = (torch.arange(W, device=dev, dtype=f) + sx - float(K[2])) / float(K[0]); v = (torch.arange(H, device=dev, dtype=f) + sy - float(K[3])) / float(K[1])
    dc = torch.stack([u[None].expand(H, W), v[:, None].expand(H, W), torch.ones((H, W), device=dev, dtype=f)], -1)
    M = torch.as_tensor(R, dtype=f, device=dev) @ Twc[:3, :3].to(f); d = dc @ M.T; x, y, z = d[..., 0], d[..., 1], d[..., 2]
    face, s, t = _face_st(x, y, z, x.abs(), y.abs(), z.abs(), lambda c, a, b: torch.where(c, torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)), torch.stack)
    iu = (s * S).long().clamp(0, S - 1); iv = (t * S).long().clamp(0, S - 1)
    return cube[face.long(), iv, iu]
