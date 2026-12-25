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

# sapien_deferred_nm.py - extensions to sapien_deferred.py: tangent frames + normal mapping (inTbn * (tex*2-1)),
# level-0 linear sampling, split shadow map (build once / look up; float32; caster subset), and area-downsampling.
# Pure PyTorch.
import torch
from .. import device as DEV
from . import sapien_deferred as SD
f32 = torch.float32


def tri_tangents(V, F, uv):
    """per-triangle tangent / bitangent in object space from positions V (nv,3), faces F (nt,3) and corner UVs uv (nt,3,2). Returns Tg, Bg (nt,3) f32 (not normalised; zero where the UVs are degenerate)."""
    p0, p1, p2 = V[F[:, 0]].to(f32), V[F[:, 1]].to(f32), V[F[:, 2]].to(f32)
    e1, e2 = p1 - p0, p2 - p0; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; ok = det.abs() > 1e-20; det = torch.where(ok, det, torch.ones_like(det))
    Tg = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]; Bg = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    return Tg * ok[:, None], Bg * ok[:, None]


def normal_map(n0, Rw, Tg_px, Bg_px, ns, has):
    """n0 (HW,3) world smooth normal, Rw (HW,3,3) object->world rotation per pixel, Tg_px / Bg_px object-space tangent frame per pixel, ns (HW,3) normal texture sample in [0,1] (linear, not sRGB), has (HW,) bool.
    n = normalize(T * x + B * y + N * z) with T, B normalised after the rotation (SAPIEN default gbuffer.vert / .frag)."""
    Tw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, Tg_px), dim=1); Bw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, Bg_px), dim=1)
    t = ns * 2 - 1
    nn = torch.nn.functional.normalize(Tw * t[:, 0:1] + Bw * t[:, 1:2] + n0 * t[:, 2:3], dim=1)
    good = has & (Tw.abs().sum(1) > 0) & (Bw.abs().sum(1) > 0)
    return torch.where(good[:, None], nn, n0)


def sample0(tex, tt, uv):
    """level-0 bilinear sample (repeat addressing)."""
    return SD._bilin(tex, tt, torch.zeros_like(tt), uv)


def smap_build(RT, V, vobj, F, tobj, oi, poses, ta, pts, d, S=1024, D=1000.0, dtype=torch.float32):
    """depth map of the casters (F / tobj / ta may be a subset of the triangles) for one directional light d, fitted to pts (world points)."""
    dev = V.device; dt = DEV.geom_dtype(dev)
    R = SD.light_basis(d, dev, dt)
    q = pts.to(dt) @ R
    lo, hi = q.amin(0), q.amax(0)
    c = (lo + hi) / 2; h = float(torch.maximum(hi[0] - lo[0], hi[1] - lo[1])) / 2 * 1.05 + 1e-3
    eye = R @ torch.stack([c[0], c[1], lo[2] - D])
    Twl = torch.eye(4, device=dev, dtype=dt); Twl[:3, :3] = R; Twl[:3, 3] = eye
    fx = S * D / (2 * h)
    zb = RT.render(V, vobj, F, tobj, oi, None, poses, Twl, (fx, fx, S / 2.0, S / 2.0), S, S, 1.0, tri_albedo=ta, cull=0.0, dtype=dtype)[5][0]
    return dict(zb=zb, R=R, eye=eye, fx=fx, texel=2 * h / S, S=S)


def smap_lookup(m, Xw, Ng, hit, pcf=1):
    """visibility (HW,) f32 in [0,1] of world points Xw with geometric normals Ng; pixels outside the map = 1."""
    R, eye, fx, texel, S, zb = m["R"], m["eye"], m["fx"], m["texel"], m["S"], m["zb"]
    L = -(R[:, 2])
    sgn = torch.sign((Ng * L[None]).sum(1, keepdim=True)); sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    Xo = Xw + Ng * sgn * (1.5 * texel)
    Cl = (Xo - eye[None]) @ R
    u = fx * Cl[:, 0] / Cl[:, 2] + S / 2.0; v = fx * Cl[:, 1] / Cl[:, 2] + S / 2.0
    ui = torch.floor(u).long(); vi = torch.floor(v).long()
    acc = torch.zeros(Xw.shape[0], device=Xw.device, dtype=f32); n = 0
    for dy in range(-pcf, pcf + 1):
        for dx in range(-pcf, pcf + 1):
            x = ui + dx; y = vi + dy
            inside = (x >= 0) & (x < S) & (y >= 0) & (y < S)
            zm = zb[(y.clamp(0, S - 1) * S + x.clamp(0, S - 1))]
            acc += (~inside | (zm >= Cl[:, 2] - 2.0 * texel)).to(f32); n += 1
    return torch.where(hit, acc / n, torch.ones_like(acc))


def area_u8(x, h, wf, x0, w, dev, chunk=64):
    """uint8 numpy [n,H,W,C] -> uint8 numpy [n,h,w,C]: area mean on the GPU (same rule as benchpack bp_pack.area: F.interpolate(mode='area') to (h, wf), crop x0:x0+w, round)."""
    import numpy as np
    out = []
    for i in range(0, len(x), chunk):
        t = torch.from_numpy(np.ascontiguousarray(x[i:i + chunk])).to(dev).permute(0, 3, 1, 2).float()
        y = torch.nn.functional.interpolate(t, size=(h, wf), mode="area")[:, :, :, x0:x0 + w]
        out.append(y.round().clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous().cpu().numpy())
    return np.concatenate(out)
