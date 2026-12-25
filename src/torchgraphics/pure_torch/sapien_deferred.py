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

# sapien_deferred.py - torch deferred pass on top of rast_torch5_tex.render visibility: 3D barycentrics + UV derivatives, mip texture sampling (repeat), SAPIEN default-shader lighting (ambient + directional, GGX), shadow maps for directional lights, backward flow + validity.
# (second). Pure PyTorch (numpy only for input conversion). No simulator / OpenGL / nvdiffrast.
# Reusable for any SAPIEN benchmark whose official frames use the default rasterisation shader (ManiSkill3; check the shader for ManiSkill2 / SimplerEnv).
import math
import numpy as np
import torch

f32 = torch.float32


def cam_verts(V, vobj, poses, Twc):
    P = poses[vobj]
    Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], V) + P[:, :3, 3]
    return Vw, (Vw - Twc[:3, 3]) @ Twc[:3, :3]


def pixel_bary(Vc, F, tid, hit, zbuf, K, H, W):
    """per pixel: clamped barycentrics W3 (HW,3) f32, d(w1,w2)/dx and /dy (HW,2) f32 (one pixel step, on the triangle plane), camera-space point Pc (HW,3)."""
    fx, fy, cx, cy = K
    dt = Vc.dtype
    tc = tid.clamp(min=0)
    yy, xx = torch.meshgrid(torch.arange(H, device=Vc.device), torch.arange(W, device=Vc.device), indexing="ij")
    rx = (xx.reshape(-1).to(dt) + 0.5 - cx) / fx
    ry = (yy.reshape(-1).to(dt) + 0.5 - cy) / fy
    zz = torch.where(hit, zbuf, torch.ones_like(zbuf))
    Ft = F[tc]
    pa = Vc[Ft[:, 0]]; e0 = Vc[Ft[:, 1]] - pa; e1 = Vc[Ft[:, 2]] - pa
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1)
    den = d00 * d11 - d01 * d01
    tiny = 1e-300 if dt == torch.float64 else 1e-30
    good = den > tiny
    dens = torch.where(good, den, torch.ones_like(den))
    nrm = torch.cross(e0, e1, dim=1); npa = (nrm * pa).sum(1)

    def bary(rx_, ry_, z=None):
        if z is None:
            dn = nrm[:, 0] * rx_ + nrm[:, 1] * ry_ + nrm[:, 2]
            z = npa / torch.where(dn.abs() > tiny, dn, torch.ones_like(dn))
        e2 = torch.stack([rx_ * z, ry_ * z, z], 1) - pa
        d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
        return (d11 * d20 - d01 * d21) / dens, (d00 * d21 - d01 * d20) / dens

    w1, w2 = bary(rx, ry, zz)
    w1x, w2x = bary(rx + 1.0 / fx, ry); w1y, w2y = bary(rx, ry + 1.0 / fy)
    w1p, w2p = bary(rx, ry)
    third = torch.full_like(den, 1.0 / 3.0)
    c1 = torch.where(good, w1.clamp(0.0, 1.0), third); c2 = torch.where(good, w2.clamp(0.0, 1.0), third)
    c0 = torch.where(good, (1.0 - c1 - c2).clamp(0.0, 1.0), third)
    W3 = torch.stack([c0, c1, c2], 1).to(f32)
    g = (good & hit)[:, None]
    dWx = (torch.stack([w1x - w1p, w2x - w2p], 1) * g).to(f32)
    dWy = (torch.stack([w1y - w1p, w2y - w2p], 1) * g).to(f32)
    Pc = torch.stack([rx * zz, ry * zz, zz], 1)
    return tc, W3, dWx, dWy, Pc


def interp(c, W3):
    """c (HW,3,C) corner values -> (HW,C)"""
    return W3[:, 0:1] * c[:, 0] + W3[:, 1:2] * c[:, 1] + W3[:, 2:3] * c[:, 2]


def deriv(c, dW):
    return dW[:, 0:1] * (c[:, 1] - c[:, 0]) + dW[:, 1:2] * (c[:, 2] - c[:, 0])


def build_textures(imgs, srgb, dev, maxlev=12):
    """imgs: list of uint8 HxW[xC]; srgb: list of bool (True -> converted to linear). 2x2 box mip chain. Returns dict buf (M,3), loff/lh/lw (ntex,L), nlev (ntex)."""
    bufs, loff, lh, lw, nlev = [], [], [], [], []
    off = 0
    for im, sg in zip(imgs, srgb):
        x = torch.from_numpy(np.ascontiguousarray(im)).to(dev).float() / 255.0
        if x.ndim == 2: x = x[..., None]
        if x.shape[2] == 1: x = x.repeat(1, 1, 3)
        x = x[..., :3]
        if sg: x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        o, hh, ww = [], [], []
        while True:
            h, w = x.shape[:2]
            o.append(off); hh.append(h); ww.append(w); bufs.append(x.reshape(-1, 3)); off += h * w
            if min(h, w) == 1 or len(o) >= maxlev or h % 2 or w % 2: break
            x = torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
        nlev.append(len(o)); loff.append(o); lh.append(hh); lw.append(ww)
    L = max(nlev)
    pad = lambda a: torch.tensor([r + [r[-1]] * (L - len(r)) for r in a], device=dev, dtype=torch.long)
    return dict(buf=torch.cat(bufs), loff=pad(loff), lh=pad(lh), lw=pad(lw), nlev=torch.tensor(nlev, device=dev, dtype=torch.long))


def _bilin(tex, tt, lev, uv):
    th, tw, to = tex["lh"][tt, lev], tex["lw"][tt, lev], tex["loff"][tt, lev]
    u = uv[:, 0] - torch.floor(uv[:, 0]); v = uv[:, 1] - torch.floor(uv[:, 1])
    x = u * tw - 0.5; y = v * th - 0.5
    x0 = torch.floor(x); y0 = torch.floor(y); ax = (x - x0)[:, None]; ay = (y - y0)[:, None]
    x0 = x0.long(); y0 = y0.long()
    xa, xb, ya, yb = x0 % tw, (x0 + 1) % tw, y0 % th, (y0 + 1) % th
    b = tex["buf"]
    return (b[to + ya * tw + xa] * (1 - ax) + b[to + ya * tw + xb] * ax) * (1 - ay) + (b[to + yb * tw + xa] * (1 - ax) + b[to + yb * tw + xb] * ax) * ay


def sample(tex, tt, uv, duvdx, duvdy, maxlev, nearest=False):
    """repeat addressing; trilinear over levels [0, maxlev-1] (maxlev (HW,) long), lod = log2(longer screen-pixel footprint in texels). nearest=True: level 0 nearest texel."""
    tw0, th0 = tex["lw"][tt, 0], tex["lh"][tt, 0]
    if nearest:
        u = uv[:, 0] - torch.floor(uv[:, 0]); v = uv[:, 1] - torch.floor(uv[:, 1])
        x = torch.minimum((u * tw0).long(), tw0 - 1); y = torch.minimum((v * th0).long(), th0 - 1)
        return tex["buf"][tex["loff"][tt, 0] + y * tw0 + x]
    rho = torch.maximum(torch.hypot(duvdx[:, 0] * tw0, duvdx[:, 1] * th0), torch.hypot(duvdy[:, 0] * tw0, duvdy[:, 1] * th0))
    lod = torch.minimum(torch.log2(rho.clamp(min=1e-8)).clamp(min=0.0), (maxlev - 1).to(f32))
    l0 = torch.floor(lod).long(); l1 = torch.minimum(l0 + 1, maxlev - 1); f = (lod - l0)[:, None]
    return _bilin(tex, tt, l0, uv) * (1 - f) + _bilin(tex, tt, l1, uv) * f


def ggx(NoL, NoV, NoH, VoH, r, F):
    """SAPIEN default shader common/lights.glsl ggx(); returns specular BRDF (to be multiplied by E*NoL)."""
    a = r * r; a2 = a * a; k = (a + 2 * r + 1) / 8.0
    frac = (F + (1 - F) * torch.pow(2.0, ((-5.55473 * VoH - 6.98316) * VoH))[:, None]) * a2[:, None]
    n0 = NoH * NoH * (a2 - 1) + 1
    nom = (4 * math.pi * n0 * n0 * (NoV * (1 - k) + k) * (NoL * (1 - k) + k)).clamp(1e-6, 4 * math.pi)
    return frac / nom[:, None]


def shade_sapien(albedo, rough, metal, spec008, emis, N, Vdir, lights, ambient, vis=None):
    """all (HW,..) f32, linear. lights: list of (dir_world (3,) tensor = direction the light travels, colour (3,) tensor). vis: None or (HW,nl).
    returns colour (linear, unclamped), diffuse sum, specular sum (direct only)."""
    dA = albedo * (1 - metal)[:, None]
    Fr = spec008[:, None] * (1 - metal)[:, None] + albedo * metal[:, None]
    NoV = (N * Vdir).sum(1).clamp(1e-6, 1.0)
    dif = torch.zeros_like(albedo); spc = torch.zeros_like(albedo)
    for i, (d, E) in enumerate(lights):
        L = -d
        Hh = torch.nn.functional.normalize(L[None] + Vdir, dim=1)
        NoL = (N * L[None]).sum(1).clamp(0.0, 1.0)
        NoH = (N * Hh).sum(1).clamp(1e-6, 1.0); VoH = (Vdir * Hh).sum(1).clamp(1e-6, 1.0)
        s = NoL if vis is None else NoL * vis[:, i]
        dif = dif + dA * E[None] * (s / math.pi)[:, None]
        spc = spc + ggx(NoL, NoV, NoH, VoH, rough, Fr) * E[None] * s[:, None]
    return emis + dif + spc + ambient[None] * albedo, dif, spc


def light_basis(d, dev, dt):
    z = torch.as_tensor(d, device=dev, dtype=dt); z = z / z.norm()
    a = torch.tensor([1.0, 0, 0] if abs(float(z[0])) < 0.9 else [0.0, 1, 0], device=dev, dtype=dt)
    x = torch.linalg.cross(a, z); x = x / x.norm(); y = torch.linalg.cross(z, x)
    return torch.stack([x, y, z], 1)          # columns: camera x, y, z(forward) in world


def shadow_vis(RT, V, vobj, F, tobj, oi, poses, ta, pts, d, Xw, Ng, hit, S=2048, D=1000.0, pcf=1):
    """shadow-map visibility for one directional light (direction d). Map = our rasteriser from a pinhole D metres up-light (near-orthographic), fitted to pts (world points (n,3) that must be covered).
    Xw (HW,3) world points, Ng (HW,3) world geometric normals. Returns vis (HW,) f32 in [0,1]; pixels outside the map = 1."""
    dev, dt = V.device, V.dtype
    R = light_basis(d, dev, dt)
    q = pts.to(dt) @ R
    lo, hi = q.amin(0), q.amax(0)
    c = (lo + hi) / 2; h = float(torch.maximum(hi[0] - lo[0], hi[1] - lo[1])) / 2 * 1.05 + 1e-3
    eye = R @ torch.stack([c[0], c[1], lo[2] - D])
    Twl = torch.eye(4, device=dev, dtype=dt); Twl[:3, :3] = R; Twl[:3, 3] = eye
    fx = S * D / (2 * h)
    Kl = (fx, fx, S / 2.0, S / 2.0)
    zb = RT.render(V, vobj, F, tobj, oi, None, poses, Twl, Kl, S, S, 1.0, tri_albedo=ta, cull=0.0)[5][0]
    texel = 2 * h / S
    L = -(R[:, 2])
    sgn = torch.sign((Ng * L[None]).sum(1, keepdim=True)); sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    Xo = Xw + Ng * sgn * (1.5 * texel)
    Cl = (Xo - eye[None]) @ R
    u = fx * Cl[:, 0] / Cl[:, 2] + S / 2.0; v = fx * Cl[:, 1] / Cl[:, 2] + S / 2.0
    ui = torch.floor(u).long(); vi = torch.floor(v).long()
    acc = torch.zeros(Xw.shape[0], device=dev, dtype=f32); n = 0
    for dy in range(-pcf, pcf + 1):
        for dx in range(-pcf, pcf + 1):
            x = ui + dx; y = vi + dy
            inside = (x >= 0) & (x < S) & (y >= 0) & (y < S)
            zm = zb[(y.clamp(0, S - 1) * S + x.clamp(0, S - 1))]
            acc += (~inside | (zm >= Cl[:, 2] - 2.0 * texel)).to(f32); n += 1
    return torch.where(hit, acc / n, torch.ones_like(acc))


def flow_back(Pc, o, hit, K, H, W, poses, pposes, Twc, pTwc, pzbuf, tol_abs=0.01, tol_rel=0.01):
    """backward rigid flow (rt_pairs FORMAT convention: current pixel centre + flow = position in the previous frame) and validity 0/1/2
    (0 no geometry, 1 defined but previous position outside the image or occluded there, 2 inside and depth-consistent with the previous z-buffer)."""
    fx, fy, cx, cy = K
    dt = Pc.dtype
    X = Pc @ Twc[:3, :3].T + Twc[:3, 3]
    Po, Qo = poses[o], pposes[o]
    Lc = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])
    Xp = torch.einsum("nij,nj->ni", Qo[:, :3, :3], Lc) + Qo[:, :3, 3]
    Cc = (Xp - pTwc[:3, 3]) @ pTwc[:3, :3]
    front = Cc[:, 2] > 1e-4
    cz = Cc[:, 2].clamp(min=1e-4)
    pu = fx * Cc[:, 0] / cz + cx; pv = fy * Cc[:, 1] / cz + cy
    yy, xx = torch.meshgrid(torch.arange(H, device=Pc.device), torch.arange(W, device=Pc.device), indexing="ij")
    px = xx.reshape(-1).to(dt) + 0.5; py = yy.reshape(-1).to(dt) + 0.5
    fl = torch.stack([pu - px, pv - py], 1) * hit[:, None]
    xi = torch.floor(pu).long(); yi = torch.floor(pv).long()
    inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    zp = pzbuf[yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1)]
    cons = inside & ((zp - cz).abs() <= tol_abs + tol_rel * cz)
    valid = (hit & front).to(torch.uint8) + (hit & front & cons).to(torch.uint8)
    return fl.view(H, W, 2), valid.view(H, W)


def td_encode(x):
    """uint8 [N,...] -> temporal delta (frame 0 raw, then frame i - frame i-1 mod 256); compresses static-camera sequences well."""
    d = x.copy(); d[1:] = x[1:] - x[:-1]; return d


def td_decode(d):
    return np.cumsum(d, axis=0, dtype=np.uint8)
