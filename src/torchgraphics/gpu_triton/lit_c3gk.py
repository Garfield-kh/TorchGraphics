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

# lit_c3gk.py - Triton composition kernels implementing MuJoCo two-pass glass blending rules before MSAA resolve.
#  Variants (glass samples only, tr = hit & alpha < 1):
#   D = second blend (s2), Q = 8-bit framebuffer rounding, C = clamp glass colour to [0, 1],
#   U = transparent geoms accept all lights unshadowed (still cast shadows).
#  Flags are literals per kernel so Triton's disk cache keys each variant cleanly.
try:
    import triton, triton.language as tl
except ImportError as exc:
    raise ImportError(
        "Triton is required for torchgraphics.gpu_triton (optional NVIDIA GPU backend). "
        "Install a CUDA PyTorch build with Triton, or use torchgraphics.pure_torch."
    ) from exc
from .lit_c1rk import _sample


@triton.jit
def _sample2(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr, win_ptr, ext, Si, p, m, k, al_ptr,
             NS: tl.constexpr, NLC: tl.constexpr):
    """= lit_c1rk._sample (copied) + glass samples (alpha < 1) take every light term unshadowed."""
    KP: tl.constexpr = NLC + 1
    NSN = NS * N
    s = k * N + p
    traw = tl.load(tid_ptr + s, mask=m, other=-1).to(tl.int64)
    z = tl.load(zb_ptr + s, mask=m, other=float("inf"))
    t = traw - k * T
    hit = m & (t >= 0) & (t < T) & (z < float("inf"))
    gl = hit & (tl.load(al_ptr + tl.where(hit, t, 0), mask=hit, other=1.0) < 1.0)
    st = tl.load(stid_ptr + s, mask=m, other=-1).to(tl.int64)
    isst = hit & (t == st)
    isdy = hit & (~isst)
    SCB = sC_ptr + s * (KP * 3); DCB = dC_ptr + s * (KP * 3)
    l0_ = tl.where(isst, tl.load(SCB + 0, mask=isst, other=0.0), tl.load(DCB + 0, mask=isdy, other=0.0))
    l1_ = tl.where(isst, tl.load(SCB + 1, mask=isst, other=0.0), tl.load(DCB + 1, mask=isdy, other=0.0))
    l2_ = tl.where(isst, tl.load(SCB + 2, mask=isst, other=0.0), tl.load(DCB + 2, mask=isdy, other=0.0))
    for j in tl.static_range(NLC):
        code = tl.where(isst, tl.load(scode_ptr + j * NSN + s, mask=isst, other=0), tl.load(dcode_ptr + j * NSN + s, mask=isdy, other=0)).to(tl.int32)
        idx = tl.where(isst, tl.load(sidx_ptr + j * NSN + s, mask=isst, other=0), tl.load(didx_ptr + j * NSN + s, mask=isdy, other=0)).to(tl.int64)
        zs = tl.where(isst, tl.load(sz_ptr + j * NSN + s, mask=isst, other=0.0), tl.load(dz_ptr + j * NSN + s, mask=isdy, other=0.0))
        x0w = tl.load(win_ptr + j * 6 + 0); y0w = tl.load(win_ptr + j * 6 + 1); Ww = tl.load(win_ptr + j * 6 + 2); Hw = tl.load(win_ptr + j * 6 + 3)
        ow = tl.load(win_ptr + j * 6 + 4); tb = tl.load(win_ptr + j * 6 + 5)
        wx = idx % Si - x0w; wy = idx // Si - y0w
        inw = (wx >= 0) & (wx < Ww) & (wy >= 0) & (wy < Hw) & (code == 2) & hit
        dd = tl.load(zb_ptr + ow + wy * Ww + wx, mask=inw, other=float("inf"))
        tw = tl.load(tid_ptr + ow + wy * Ww + wx, mask=inw, other=-1).to(tl.int64) - tb
        dd = tl.where((tw >= 0) & (tw < T), dd, float("inf"))
        vis = (code == 0) | ((code == 2) & ((dd == float("inf")) | (zs <= dd * (1 + 1e-7) + 1e-7 * ext))) | gl
        vf = vis.to(tl.float32)
        cj0 = tl.where(isst, tl.load(SCB + 3 * (j + 1) + 0, mask=isst, other=0.0), tl.load(DCB + 3 * (j + 1) + 0, mask=isdy, other=0.0))
        cj1 = tl.where(isst, tl.load(SCB + 3 * (j + 1) + 1, mask=isst, other=0.0), tl.load(DCB + 3 * (j + 1) + 1, mask=isdy, other=0.0))
        cj2 = tl.where(isst, tl.load(SCB + 3 * (j + 1) + 2, mask=isst, other=0.0), tl.load(DCB + 3 * (j + 1) + 2, mask=isdy, other=0.0))
        l0_ = tl.minimum(l0_ + cj0 * vf, 1.0); l1_ = tl.minimum(l1_ + cj1 * vf, 1.0); l2_ = tl.minimum(l2_ + cj2 * vf, 1.0)
    return hit, t, s, l0_, l1_, l2_


@triton.jit
def _q8(x):
    return tl.floor(tl.minimum(tl.maximum(x, 0.0), 1.0) * 255.0 + 0.5) / 255.0


@triton.jit
def _blend(g, o, al, D: tl.constexpr, Q: tl.constexpr, CL: tl.constexpr):
    if CL:
        g = tl.minimum(tl.maximum(g, 0.0), 1.0)
    if Q:
        o = _q8(o)
    s = al * g + (1.0 - al) * o
    if Q:
        s = _q8(s)
    if D:
        s = al * g + (1.0 - al) * s
        if Q:
            s = _q8(s)
    return s


@triton.jit
def _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr, D: tl.constexpr, Q: tl.constexpr, CL: tl.constexpr, U: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK); m = p < N
    a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32); a2 = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(NS):
        if U and TR:
            hit, t, s, l0_, l1_, l2_ = _sample2(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr, win_ptr, ext, Si, p, m, k,
                                                al_ptr, NS=NS, NLC=NLC)
        else:
            hit, t, s, l0_, l1_, l2_ = _sample(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr, win_ptr, ext, Si, p, m, k,
                                               NS=NS, NLC=NLC)
        tc = tl.where(hit, t, 0)
        if TR:
            al = tl.load(al_ptr + tc, mask=hit, other=1.0)
            tr = hit & (al < 1.0)
            l0_ = tl.where(tr, _blend(l0_, tl.load(ob_ptr + s * 3 + 0, mask=tr, other=0.0), al, D, Q, CL), l0_)
            l1_ = tl.where(tr, _blend(l1_, tl.load(ob_ptr + s * 3 + 1, mask=tr, other=0.0), al, D, Q, CL), l1_)
            l2_ = tl.where(tr, _blend(l2_, tl.load(ob_ptr + s * 3 + 2, mask=tr, other=0.0), al, D, Q, CL), l2_)
        if RF:
            fl = tl.load(flag_ptr) != 0
            rf = hit & fl & (tl.load(top_ptr + tc, mask=hit, other=0) != 0)
            l0_ = tl.where(rf, tl.minimum(l0_ + tl.load(mb_ptr + s * 3 + 0, mask=rf, other=0.0), 1.0), l0_)
            l1_ = tl.where(rf, tl.minimum(l1_ + tl.load(mb_ptr + s * 3 + 1, mask=rf, other=0.0), 1.0), l1_)
            l2_ = tl.where(rf, tl.minimum(l2_ + tl.load(mb_ptr + s * 3 + 2, mask=rf, other=0.0), 1.0), l2_)
        a0 += tl.where(hit, l0_, bg0); a1 += tl.where(hit, l1_, bg1); a2 += tl.where(hit, l2_, bg2)
    r0f = a0 / NS; r1f = a1 / NS; r2f = a2 / NS
    tl.store(out_ptr + p * 3 + 0, (tl.minimum(tl.maximum(r0f, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8), mask=m)
    tl.store(out_ptr + p * 3 + 1, (tl.minimum(tl.maximum(r1f, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8), mask=m)
    tl.store(out_ptr + p * 3 + 2, (tl.minimum(tl.maximum(r2f, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8), mask=m)


@triton.jit
def compx2_z(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 0, 0, 0, 0)


@triton.jit
def compx2_d(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 0, 0, 0)


@triton.jit
def compx2_dq(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 1, 0, 0)


@triton.jit
def compx2_dqc(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 1, 1, 0)


@triton.jit
def compx2_qc(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 0, 1, 1, 0)


@triton.jit
def compx2_u(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 0, 0, 0, 1)


@triton.jit
def compx2_ud(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 0, 0, 1)


@triton.jit
def compx2_udq(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 1, 0, 1)


@triton.jit
def compx2_udqc(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 1, 1, 1, 1)


@triton.jit
def compx2_uqc(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    _body(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
          win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
          NS, NLC, BLOCK, RF, TR, 0, 1, 1, 1)


KERNELS = dict(z=compx2_z, d=compx2_d, dq=compx2_dq, dqc=compx2_dqc, qc=compx2_qc, u=compx2_u, ud=compx2_ud, udq=compx2_udq, udqc=compx2_udqc, uqc=compx2_uqc)
