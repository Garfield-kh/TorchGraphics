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

# t2x4.py - NVIDIA GPU Triton-accelerated textured-clay rasterizer:
#  (1) tight row spans and int32 bilinear texel addressing with register caps (T2X4_MR_<kernel>);
#  (2) chunk frustum culling + optional two-phase chunk occlusion culling (T2X_COCC);
#  (3) on-the-fly vertex transform checked against PyTorch once per scene;
#  (4) static-geometry cache per fixed-camera view.
import math, os
import numpy as np, torch
try:
    import triton, triton.language as tl
except ImportError as exc:
    raise ImportError(
        "Triton is required for torchgraphics.gpu_triton (optional NVIDIA GPU backend). "
        "Install a CUDA PyTorch build with Triton, or use torchgraphics.pure_torch."
    ) from exc
from triton.language.extra import libdevice

LIGHT_CV = np.array([-0.3, -0.6, -0.74]); LIGHT_CV = LIGHT_CV / np.linalg.norm(LIGHT_CV)
_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
KW = {} if _INTERP else dict(enable_fp_fusion=False)
BIGTID = 2 ** 31 - 1
ZINF_BITS = 0x7FF0000000000000
ZINF_C = tl.constexpr(0x7FF0000000000000); BIGTID_C = tl.constexpr(2 ** 31 - 1)
CH = 64                                     # triangles per chunk (frustum test unit, one setup program)
NVI = 16                                    # ints per view in the view table
MR_DEF = dict(shade=64, setup=96)            # t2x4: default register caps (maxnreg) per kernel
NLM = 12                                    # max levels of the max-z pyramid (t2x3)

# view table (int64, NVI per view):
#  0 W, 1 H, 2 pixel base, 3 tid base (gtb), 4 attribute base (ab), 5 scene triangle base in Fg, 6 T, 7 pose base (rows of 16 in PS),
#  8 fmode (0 all, 1 cached entities only, 2 not-cached entities only), 9 cache pixel base, 10 static-mask base, 11 merge cache (0/1),
#  12 offset of this view's check flags in res, 13 chunk base in the scene chunk arrays, 14 nent, 15 track slot


@triton.jit
def _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, idx, m):
    """camera coordinates of global vertex idx: same operation order as t2hc.xf_kernel (cuBLAS gemv + gemm order)."""
    x0 = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0); x1 = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0); x2 = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0)
    o = tl.load(vobj_ptr + idx, mask=m, other=0)
    P = ps_ptr + (pbase + o) * 16
    w0 = tl.fma(tl.load(P + 1, mask=m, other=0.0), x1, tl.load(P + 0, mask=m, other=0.0) * x0) + tl.load(P + 2, mask=m, other=0.0) * x2 + tl.load(P + 3, mask=m, other=0.0)
    w1 = tl.fma(tl.load(P + 5, mask=m, other=0.0), x1, tl.load(P + 4, mask=m, other=0.0) * x0) + tl.load(P + 6, mask=m, other=0.0) * x2 + tl.load(P + 7, mask=m, other=0.0)
    w2 = tl.fma(tl.load(P + 9, mask=m, other=0.0), x1, tl.load(P + 8, mask=m, other=0.0) * x0) + tl.load(P + 10, mask=m, other=0.0) * x2 + tl.load(P + 11, mask=m, other=0.0)
    d0 = w0 - tl.load(C + 3); d1 = w1 - tl.load(C + 7); d2 = w2 - tl.load(C + 11)
    X = tl.fma(d2, tl.load(C + 8), tl.fma(d1, tl.load(C + 4), d0 * tl.load(C + 0)))
    Y = tl.fma(d2, tl.load(C + 9), tl.fma(d1, tl.load(C + 5), d0 * tl.load(C + 1)))
    Z = tl.fma(d2, tl.load(C + 10), tl.fma(d1, tl.load(C + 6), d0 * tl.load(C + 2)))
    return X, Y, Z, o


@triton.jit(do_not_specialize=['sv', 'nv'])
def xfcheck_kernel(V_ptr, vobj_ptr, ps_ptr, tw_ptr, out_ptr, sv, nv, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < nv
    X, Y, Z, o = _xfc(V_ptr, vobj_ptr, ps_ptr, 0, tw_ptr, sv + i, m)
    tl.store(out_ptr + i * 3 + 0, X, mask=m); tl.store(out_ptr + i * 3 + 1, Y, mask=m); tl.store(out_ptr + i * 3 + 2, Z, mask=m)


# ----------------------------------------------------------------------------------------------------------------------------- pose check
@triton.jit
def check_kernel(ps_ptr, tw_ptr, vti_ptr, prev_ptr, cpose_ptr, sm_ptr, res_ptr, RB: tl.constexpr, BLOCK: tl.constexpr):
    """one program per view: per entity changed-vs-previous-call bit, camera changed-vs-previous, and (cached views) invalid = a cached entity or
    the camera differs from the cache. Writes the current poses / camera as the new 'previous'. prev / cache rows per track slot: 16 * (nent + 1)."""
    v = tl.program_id(1)                                                  # t2x3: grid (blocks of BLOCK // 16 entities, views); flags by atomic max
    nent = tl.load(vti_ptr + v * 16 + 14); slot = tl.load(vti_ptr + v * 16 + 15); pbase = tl.load(vti_ptr + v * 16 + 7)
    merge = tl.load(vti_ptr + v * 16 + 11); smb = tl.load(vti_ptr + v * 16 + 10)
    base = slot * RB; ro = tl.load(vti_ptr + v * 16 + 12)
    e0 = tl.program_id(0) * (BLOCK // 16)
    if e0 <= nent:
        k = e0 * 16 + tl.arange(0, BLOCK); e = k // 16; m = e <= nent
        iscam = e == nent
        cur = tl.where(iscam, tl.load(tw_ptr + v * 16 + (k % 16), mask=m & iscam, other=0.0), tl.load(ps_ptr + (pbase + e) * 16 + (k % 16), mask=m & (~iscam), other=0.0))
        pv = tl.load(prev_ptr + base + k, mask=m, other=0.0)
        cp = tl.load(cpose_ptr + base + k, mask=m, other=0.0)
        # bitwise comparison (NaN in a fresh 'previous' counts as changed)
        cb = cur.to(tl.int64, bitcast=True); pb_ = pv.to(tl.int64, bitcast=True); qb = cp.to(tl.int64, bitcast=True)
        chp = m & (cb != pb_)
        chc = m & (cb != qb)
        st = tl.load(sm_ptr + smb + e, mask=m & (~iscam), other=0) != 0
        inv = tl.where(chc & (st | iscam), 1, 0)
        twc = tl.where(chp & iscam, 1, 0)
        tl.atomic_max(res_ptr + ro + e, tl.where(chp, 1, 0), mask=m & (~iscam))
        tl.store(prev_ptr + base + k, cur, mask=m)
        tl.atomic_max(res_ptr + ro + nent, tl.max(twc, 0))
        tl.atomic_max(res_ptr + ro + nent + 1, tl.where(merge != 0, tl.max(inv, 0), 0))


# ----------------------------------------------------------------------------------------------------------------------------- chunk cull
@triton.jit(do_not_specialize=['NI'])
def cull_kernel(civ_ptr, cic_ptr, NI, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr, vtf_ptr, sm_ptr, clv_ptr, clc_ptr, ctr_ptr, BLOCK: tl.constexpr):
    """per (view, chunk) item: frustum test of the chunk's bounding sphere (as t2hc.chunk_kernel, exact: an invisible chunk has only empty bboxes)
    and the entity filter of the view (fmode); visible items are appended to the chunk list (ctr[3] = count)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < NI
    v = tl.load(civ_ptr + i, mask=m, other=0).to(tl.int64); c = tl.load(cic_ptr + i, mask=m, other=0).to(tl.int64)
    cb = tl.load(vti_ptr + v * 16 + 13, mask=m, other=0); pb = tl.load(vti_ptr + v * 16 + 7, mask=m, other=0)
    fm = tl.load(vti_ptr + v * 16 + 8, mask=m, other=0); smb = tl.load(vti_ptr + v * 16 + 10, mask=m, other=0)
    e = tl.load(cent_ptr + cb + c, mask=m, other=-1)
    P = ps_ptr + (pb + tl.maximum(e, 0)) * 16
    x0 = tl.load(cc_ptr + (cb + c) * 3 + 0, mask=m, other=0.0); x1 = tl.load(cc_ptr + (cb + c) * 3 + 1, mask=m, other=0.0); x2 = tl.load(cc_ptr + (cb + c) * 3 + 2, mask=m, other=0.0)
    r = tl.load(cr_ptr + cb + c, mask=m, other=1e30)
    w0 = tl.load(P + 0, mask=m, other=0.0) * x0 + tl.load(P + 1, mask=m, other=0.0) * x1 + tl.load(P + 2, mask=m, other=0.0) * x2 + tl.load(P + 3, mask=m, other=0.0)
    w1 = tl.load(P + 4, mask=m, other=0.0) * x0 + tl.load(P + 5, mask=m, other=0.0) * x1 + tl.load(P + 6, mask=m, other=0.0) * x2 + tl.load(P + 7, mask=m, other=0.0)
    w2 = tl.load(P + 8, mask=m, other=0.0) * x0 + tl.load(P + 9, mask=m, other=0.0) * x1 + tl.load(P + 10, mask=m, other=0.0) * x2 + tl.load(P + 11, mask=m, other=0.0)
    C = tw_ptr + v * 16
    d0 = w0 - tl.load(C + 3, mask=m, other=0.0); d1 = w1 - tl.load(C + 7, mask=m, other=0.0); d2 = w2 - tl.load(C + 11, mask=m, other=0.0)
    X = d0 * tl.load(C + 0, mask=m, other=1.0) + d1 * tl.load(C + 4, mask=m, other=0.0) + d2 * tl.load(C + 8, mask=m, other=0.0)
    Y = d0 * tl.load(C + 1, mask=m, other=0.0) + d1 * tl.load(C + 5, mask=m, other=1.0) + d2 * tl.load(C + 9, mask=m, other=0.0)
    Z = d0 * tl.load(C + 2, mask=m, other=0.0) + d1 * tl.load(C + 6, mask=m, other=0.0) + d2 * tl.load(C + 10, mask=m, other=1.0)
    fx = tl.load(vtf_ptr + v * 8 + 0, mask=m, other=1.0); fy = tl.load(vtf_ptr + v * 8 + 1, mask=m, other=1.0)
    cx = tl.load(vtf_ptr + v * 8 + 2, mask=m, other=0.0); cy = tl.load(vtf_ptr + v * 8 + 3, mask=m, other=0.0)
    near = tl.load(vtf_ptr + v * 8 + 4, mask=m, other=0.0); Wf = tl.load(vtf_ptr + v * 8 + 6, mask=m, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=m, other=1.0)
    rr = r * 1.0001 + 1e-6
    out = Z + rr < near
    out = out | ((fx * X + cx * Z) < -rr * tl.sqrt(fx * fx + cx * cx))
    out = out | (((Wf - cx) * Z - fx * X) < -rr * tl.sqrt(fx * fx + (Wf - cx) * (Wf - cx)))
    out = out | ((fy * Y + cy * Z) < -rr * tl.sqrt(fy * fy + cy * cy))
    out = out | (((Hf - cy) * Z - fy * Y) < -rr * tl.sqrt(fy * fy + (Hf - cy) * (Hf - cy)))
    vis = ~(out & (e >= 0))
    st = tl.load(sm_ptr + smb + tl.maximum(e, 0), mask=m & (e >= 0), other=0) != 0
    vis = vis & ~((e >= 0) & (fm == 1) & (~st)) & ~((e >= 0) & (fm == 2) & st)
    vis = vis & m
    vi = vis.to(tl.int32)
    n = tl.sum(vi, 0)
    base = tl.atomic_add(ctr_ptr + 3, n)
    off = base + tl.cumsum(vi, 0) - vi
    tl.store(clv_ptr + off, v.to(tl.int32), mask=vis); tl.store(clc_ptr + off, c.to(tl.int32), mask=vis)


# ----------------------------------------------------------------------------------------------------------------------------- setup
@triton.jit
def _edgeq(P0x, P0y, P0z, P1x, P1y, P1z, near):
    s = (near - P0z) / (P1z - P0z)
    return P0x + s * (P1x - P0x), P0y + s * (P1y - P0y)


@triton.jit
def _pick(k, c0, c1, c2, c3, c4, c5):
    return tl.where(k == 0, c0, tl.where(k == 1, c1, tl.where(k == 2, c2, tl.where(k == 3, c3, tl.where(k == 4, c4, c5)))))


@triton.jit
def _proj(A0, A1, A2, fx, fy, cx, cy):
    return fx * A0 / A2 + cx, fy * A1 / A2 + cy


@triton.jit
def _slot(A0, A1, A2, B0, B1, B2, C0, C1, C2, fx, fy, cx, cy, Wf, Hf, cull, ex, valid):
    """t2hc._slot_out arithmetic: projection, area, bbox, cull -> values + live flag."""
    ua, va = _proj(A0, A1, A2, fx, fy, cx, cy)
    ub, vb = _proj(B0, B1, B2, fx, fy, cx, cy)
    uc, vc = _proj(C0, C1, C2, fx, fy, cx, cy)
    area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
    xs = tl.maximum(tl.ceil(tl.minimum(ua, tl.minimum(ub, uc)) - 0.5), 0.0)
    xe = tl.minimum(tl.floor(tl.maximum(ua, tl.maximum(ub, uc)) - 0.5), Wf - 1.0)
    ys = tl.maximum(tl.ceil(tl.minimum(va, tl.minimum(vb, vc)) - 0.5), 0.0)
    ye = tl.minimum(tl.floor(tl.maximum(va, tl.maximum(vb, vc)) - 0.5), Hf - 1.0)
    xs_i = xs.to(tl.int64); ys_i = ys.to(tl.int64)
    bw = xe.to(tl.int64) - xs_i + 1; bh = ye.to(tl.int64) - ys_i + 1
    ok = valid & (area != 0) & (bw > 0) & (bh > 0)
    bf = ((area * cull) > 0) & (cull != 0) & (ex == 0)
    ok = ok & (~bf)
    return ua, va, ub, vb, uc, vc, area, xs_i, ys_i, bw, bh, ok


@triton.jit
def _bound(sl, cc, marg, lo, hi, emp):
    """half-plane sl * px + cc >= -marg on the row: lower / upper bound on px (sl = 0: the whole row or nothing)."""
    sls = tl.where(sl == 0, 1.0, sl)
    b = (-marg - cc) / sls
    lo = tl.where(sl > 0, tl.maximum(lo, b), lo)
    hi = tl.where(sl < 0, tl.minimum(hi, b), hi)
    emp = emp | ((sl == 0) & (cc < -marg))
    return lo, hi, emp


@triton.jit
def _span(ua, va, ub, vb, uc, vc, area, marg, tight, y, ys, bh, xs, bw):
    """pixels of row y (int) whose centre can pass the reference fp64 coverage test: (x0, width) clamped to the bbox. tight = 0 -> the whole bbox row."""
    py = y.to(tl.float64) + 0.5
    s = tl.where(area > 0, 1.0, -1.0)
    lo = tl.full(ua.shape, -1e18, tl.float64); hi = tl.full(ua.shape, 1e18, tl.float64); emp = y > (ys + bh - 1)
    # edge for w0: (ub - px)(vc - py) - (uc - px)(vb - py) = c0 + px (vb - vc)
    lo, hi, emp = _bound(s * (vb - vc), s * (ub * (vc - py) - uc * (vb - py)), marg, lo, hi, emp)
    lo, hi, emp = _bound(s * (vc - va), s * (uc * (va - py) - ua * (vc - py)), marg, lo, hi, emp)
    lo, hi, emp = _bound(s * (va - vb), s * (ua * (vb - py) - ub * (va - py)), marg, lo, hi, emp)
    lo = tl.where(lo == lo, lo, -1e18); hi = tl.where(hi == hi, hi, 1e18)              # NaN -> unbounded
    lo = tl.minimum(tl.maximum(lo, -1e18), 1e18); hi = tl.minimum(tl.maximum(hi, -1e18), 1e18)
    x0 = tl.ceil(lo - 0.5); x1 = tl.floor(hi - 0.5)
    x0 = tl.maximum(x0, xs.to(tl.float64)); x1 = tl.minimum(x1, (xs + bw - 1).to(tl.float64))
    x0 = tl.where(tight, x0, xs.to(tl.float64)); x1 = tl.where(tight, x1, (xs + bw - 1).to(tl.float64))
    w = tl.maximum(x1 - x0 + 1.0, 0.0)
    w = tl.where(emp & tight, 0.0, w)
    w = tl.where(y > (ys + bh - 1), 0.0, w)
    x0 = tl.where(w > 0, x0, 0.0)                                         # empty rows: x0 = 0 (the packed word is x0 | w << 16, x0 < 65536)
    return x0.to(tl.int32), w.to(tl.int32)


@triton.jit
def _bound2(sl, rr, cc, marg, lo, hi, emp):
    """as _bound with the reciprocal of the slope precomputed (b rounds differently from a division by < 1e-15 relative: far below the margin)."""
    b = (-marg - cc) * rr
    lo = tl.where(sl > 0, tl.maximum(lo, b), lo)
    hi = tl.where(sl < 0, tl.minimum(hi, b), hi)
    emp = emp | ((sl == 0) & (cc < -marg))
    return lo, hi, emp


@triton.jit
def _spre(ua, va, ub, vb, uc, vc, area):
    s = tl.where(area > 0, 1.0, -1.0)
    s0 = s * (vb - vc); s1 = s * (vc - va); s2 = s * (va - vb)
    r0 = 1.0 / tl.where(s0 == 0, 1.0, s0); r1 = 1.0 / tl.where(s1 == 0, 1.0, s1); r2 = 1.0 / tl.where(s2 == 0, 1.0, s2)
    return s, s0, s1, s2, r0, r1, r2


@triton.jit
def _span2(ua, va, ub, vb, uc, vc, s, s0, s1, s2, r0, r1, r2, marg, tight, y, ys, bh, xs, bw):
    """_span with the slopes / reciprocals of _spre."""
    py = y.to(tl.float64) + 0.5
    lo = tl.full(ua.shape, -1e18, tl.float64); hi = tl.full(ua.shape, 1e18, tl.float64); emp = y > (ys + bh - 1)
    lo, hi, emp = _bound2(s0, r0, s * (ub * (vc - py) - uc * (vb - py)), marg, lo, hi, emp)
    lo, hi, emp = _bound2(s1, r1, s * (uc * (va - py) - ua * (vc - py)), marg, lo, hi, emp)
    lo, hi, emp = _bound2(s2, r2, s * (ua * (vb - py) - ub * (va - py)), marg, lo, hi, emp)
    lo = tl.where(lo == lo, lo, -1e18); hi = tl.where(hi == hi, hi, 1e18)
    lo = tl.minimum(tl.maximum(lo, -1e18), 1e18); hi = tl.minimum(tl.maximum(hi, -1e18), 1e18)
    x0 = tl.ceil(lo - 0.5); x1 = tl.floor(hi - 0.5)
    x0 = tl.maximum(x0, xs.to(tl.float64)); x1 = tl.minimum(x1, (xs + bw - 1).to(tl.float64))
    x0 = tl.where(tight, x0, xs.to(tl.float64)); x1 = tl.where(tight, x1, (xs + bw - 1).to(tl.float64))
    w = tl.maximum(x1 - x0 + 1.0, 0.0)
    w = tl.where(emp & tight, 0.0, w)
    w = tl.where(y > (ys + bh - 1), 0.0, w)
    x0 = tl.where(w > 0, x0, 0.0)                                         # empty rows: x0 = 0 (the packed word is x0 | w << 16, x0 < 65536)
    return x0.to(tl.int32), w.to(tl.int32)


@triton.jit
def _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf):
    """margin in edge-function units: 1e-10 * (|area| + D^2), D = max |coordinate| + image size + 2 (bounds every |vertex - pixel centre| in the bbox).
    The fp64 rounding of the reference test is below ~30 * 2^-53 * (|area| + D^2). tight = 0 for tiny / non-finite areas (whole bbox rows)."""
    D = tl.maximum(tl.maximum(tl.maximum(tl.abs(ua), tl.abs(ub)), tl.maximum(tl.abs(uc), tl.abs(va))), tl.maximum(tl.abs(vb), tl.abs(vc))) + tl.maximum(Wf, Hf) + 2.0
    marg = 1e-10 * (tl.abs(area) + D * D)
    tight = (tl.abs(area) > 1e-200) & (marg == marg) & (marg < 1e300)
    return marg, tight


@triton.jit
def _emit(lv, ua, va, ub, vb, uc, vc, area, inv, Az, Bz, Cz, xs, ys, bw, bh, t, v, Wf, Hf,
          sf_ptr, si_ptr, SCAP, ei_ptr, ecnt_ptr, ECAP, big_ptr, BCAP, ctr_ptr, R: tl.constexpr):
    """append the live slots (sf / si), one entry of R rows for slots with bh <= R, the others to the big list (bands later)."""
    li = lv.to(tl.int32)
    n = tl.sum(li, 0)
    base = tl.atomic_add(ctr_ptr + 0, n)
    so = base + tl.cumsum(li, 0) - li
    ws = lv & (so < SCAP)
    tl.store(sf_ptr + 0 * SCAP + so, ua, mask=ws); tl.store(sf_ptr + 1 * SCAP + so, va, mask=ws)
    tl.store(sf_ptr + 2 * SCAP + so, ub, mask=ws); tl.store(sf_ptr + 3 * SCAP + so, vb, mask=ws)
    tl.store(sf_ptr + 4 * SCAP + so, uc, mask=ws); tl.store(sf_ptr + 5 * SCAP + so, vc, mask=ws)
    tl.store(sf_ptr + 6 * SCAP + so, Az, mask=ws); tl.store(sf_ptr + 7 * SCAP + so, Bz, mask=ws)
    tl.store(sf_ptr + 8 * SCAP + so, Cz, mask=ws); tl.store(sf_ptr + 9 * SCAP + so, area, mask=ws)
    tl.store(sf_ptr + 10 * SCAP + so, inv, mask=ws)
    tl.store(si_ptr + 0 * SCAP + so, t.to(tl.int32), mask=ws); tl.store(si_ptr + 1 * SCAP + so, v.to(tl.int32), mask=ws)
    tl.store(si_ptr + 2 * SCAP + so, xs.to(tl.int32), mask=ws); tl.store(si_ptr + 3 * SCAP + so, ys.to(tl.int32), mask=ws)
    tl.store(si_ptr + 4 * SCAP + so, bw.to(tl.int32), mask=ws); tl.store(si_ptr + 5 * SCAP + so, bh.to(tl.int32), mask=ws)
    small = lv & (bh <= R)
    marg, tight = _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf)
    sg, s0, s1, s2, r0, r1, r2 = _spre(ua, va, ub, vb, uc, vc, area)
    xa, wa = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 0, ys, bh, xs, bw)
    xb, wb = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 1, ys, bh, xs, bw)
    xc, wc = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 2, ys, bh, xs, bw)
    xd, wd = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 3, ys, bh, xs, bw)
    tot = wa + wb + wc + wd
    es = small & (tot > 0)
    ei = es.to(tl.int32)
    ne = tl.sum(ei, 0)
    eb = tl.atomic_add(ctr_ptr + 1, ne)
    eo = eb + tl.cumsum(ei, 0) - ei
    we = es & (eo < ECAP) & (so < SCAP)
    tl.store(ei_ptr + 0 * ECAP + eo, so, mask=we); tl.store(ei_ptr + 1 * ECAP + eo, ys.to(tl.int32), mask=we)
    tl.store(ecnt_ptr + eo, tot, mask=we)
    tl.store(ei_ptr + 2 * ECAP + eo, xa | (wa << 16), mask=we); tl.store(ei_ptr + 3 * ECAP + eo, xb | (wb << 16), mask=we)
    tl.store(ei_ptr + 4 * ECAP + eo, xc | (wc << 16), mask=we); tl.store(ei_ptr + 5 * ECAP + eo, xd | (wd << 16), mask=we)
    bg = lv & (bh > R)
    bi = bg.to(tl.int32)
    nbg = tl.sum(bi, 0)
    bb = tl.atomic_add(ctr_ptr + 2, nbg)
    bo = bb + tl.cumsum(bi, 0) - bi
    tl.store(big_ptr + bo, so, mask=bg & (bo < BCAP) & (so < SCAP))


@triton.jit(do_not_specialize=['SCAP', 'ECAP', 'BCAP', 'NPROG'])
def setup_kernel(clv_ptr, clc_ptr, ncl_ptr, NPROG, ctr_ptr, V_ptr, vobj_ptr, Fg_ptr, ex_ptr, ps_ptr, tw_ptr, vtf_ptr, vti_ptr, sm_ptr,
                 sf_ptr, si_ptr, SCAP, ei_ptr, ecnt_ptr, ECAP, big_ptr, BCAP, R: tl.constexpr, BLOCK: tl.constexpr):
    """one program per listed chunk (BLOCK = CH triangles of one view): corner transform, rast_torch5.clip_near, projection, bbox, cull (t2hc arithmetic),
    entity filter, then _emit. slot 2t / 2t+1 of t2hc = first / second triangle of a near-clipped quad."""
    pid = tl.program_id(0)
    ncl = tl.load(ncl_ptr)
    while pid < ncl:
        v = tl.load(clv_ptr + pid).to(tl.int64); c = tl.load(clc_ptr + pid).to(tl.int64)
        gtb = tl.load(vti_ptr + v * 16 + 3); ab = tl.load(vti_ptr + v * 16 + 4); ftb = tl.load(vti_ptr + v * 16 + 5); T = tl.load(vti_ptr + v * 16 + 6)
        pbase = tl.load(vti_ptr + v * 16 + 7); fm = tl.load(vti_ptr + v * 16 + 8); smb = tl.load(vti_ptr + v * 16 + 10)
        fx = tl.load(vtf_ptr + v * 8 + 0); fy = tl.load(vtf_ptr + v * 8 + 1); cx = tl.load(vtf_ptr + v * 8 + 2); cy = tl.load(vtf_ptr + v * 8 + 3)
        near = tl.load(vtf_ptr + v * 8 + 4); cull = tl.load(vtf_ptr + v * 8 + 5); Wf = tl.load(vtf_ptr + v * 8 + 6); Hf = tl.load(vtf_ptr + v * 8 + 7)
        lt = c * BLOCK + tl.arange(0, BLOCK)
        m = lt < T
        ia_ = tl.load(Fg_ptr + (ftb + lt) * 3 + 0, mask=m, other=0); ib_ = tl.load(Fg_ptr + (ftb + lt) * 3 + 1, mask=m, other=0); ic_ = tl.load(Fg_ptr + (ftb + lt) * 3 + 2, mask=m, other=0)
        C = tw_ptr + v * 16
        ax, ay, az, ea = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, ia_, m)
        bx, by, bz, eb = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, ib_, m)
        cx_, cy_, cz, ec = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, ic_, m)
        msm = m & (fm != 0)                                                # t2x3: static-mask loads only for cached views; exempt flags only when culling
        sta = tl.load(sm_ptr + smb + ea, mask=msm, other=0) != 0; stb = tl.load(sm_ptr + smb + eb, mask=msm, other=0) != 0; stc = tl.load(sm_ptr + smb + ec, mask=msm, other=0) != 0
        stt = sta & stb & stc
        m = m & ~((fm == 1) & (~stt)) & ~((fm == 2) & stt)
        ex = tl.load(ex_ptr + ab + lt, mask=m & (cull != 0), other=0)
        t = gtb + lt
        ia = az >= near; ib = bz >= near; ic = cz >= near
        allin = ia & ib & ic
        cross = (~allin) & (ia | ib | ic)
        anyx = tl.max(tl.where(m & cross, 1, 0), 0)
        if anyx > 0:
            qabx, qaby = _edgeq(ax, ay, az, bx, by, bz, near)
            qbcx, qbcy = _edgeq(bx, by, bz, cx_, cy_, cz, near)
            qcax, qcay = _edgeq(cx_, cy_, cz, ax, ay, az, near)
            v0 = ia; v1 = ia != ib; v2 = ib; v3 = ib != ic; v4 = ic; v5 = ic != ia
            n0 = v0.to(tl.int32); n1 = n0 + v1.to(tl.int32); n2 = n1 + v2.to(tl.int32); n3 = n2 + v3.to(tl.int32); n4 = n3 + v4.to(tl.int32); n5 = n4 + v5.to(tl.int32)
            p0 = tl.where(v0, n0 - 1, -1); p1 = tl.where(v1, n1 - 1, -1); p2 = tl.where(v2, n2 - 1, -1)
            p3 = tl.where(v3, n3 - 1, -1); p4 = tl.where(v4, n4 - 1, -1); p5 = tl.where(v5, n5 - 1, -1)
            j0 = tl.where(p0 == 0, 0, tl.where(p1 == 0, 1, tl.where(p2 == 0, 2, tl.where(p3 == 0, 3, tl.where(p4 == 0, 4, 5)))))
            j1 = tl.where(p0 == 1, 0, tl.where(p1 == 1, 1, tl.where(p2 == 1, 2, tl.where(p3 == 1, 3, tl.where(p4 == 1, 4, 5)))))
            j2 = tl.where(p0 == 2, 0, tl.where(p1 == 2, 1, tl.where(p2 == 2, 2, tl.where(p3 == 2, 3, tl.where(p4 == 2, 4, 5)))))
            j3 = tl.where(p0 == 3, 0, tl.where(p1 == 3, 1, tl.where(p2 == 3, 2, tl.where(p3 == 3, 3, tl.where(p4 == 3, 4, 5)))))
            two = n5 == 4
            P0x = _pick(j0, ax, qabx, bx, qbcx, cx_, qcax); P0y = _pick(j0, ay, qaby, by, qbcy, cy_, qcay); P0z = _pick(j0, az, near, bz, near, cz, near)
            P1x = _pick(j1, ax, qabx, bx, qbcx, cx_, qcax); P1y = _pick(j1, ay, qaby, by, qbcy, cy_, qcay); P1z = _pick(j1, az, near, bz, near, cz, near)
            P2x = _pick(j2, ax, qabx, bx, qbcx, cx_, qcax); P2y = _pick(j2, ay, qaby, by, qbcy, cy_, qcay); P2z = _pick(j2, az, near, bz, near, cz, near)
            P3x = _pick(j3, ax, qabx, bx, qbcx, cx_, qcax); P3y = _pick(j3, ay, qaby, by, qbcy, cy_, qcay); P3z = _pick(j3, az, near, bz, near, cz, near)
            A0 = tl.where(allin, ax, P0x); A1 = tl.where(allin, ay, P0y); A2 = tl.where(allin, az, P0z)
            B0 = tl.where(allin, bx, P1x); B1 = tl.where(allin, by, P1y); B2 = tl.where(allin, bz, P1z)
            C0 = tl.where(allin, cx_, P2x); C1 = tl.where(allin, cy_, P2y); C2 = tl.where(allin, cz, P2z)
            valid0 = m & (allin | cross)
            ua, va, ub, vb, uc, vc, area, xs, ys, bw, bh, lv = _slot(A0, A1, A2, B0, B1, B2, C0, C1, C2, fx, fy, cx, cy, Wf, Hf, cull, ex, valid0)
            inv = 1.0 / tl.where(lv, area, 1.0)
            _emit_slots(lv, ua, va, ub, vb, uc, vc, area, inv, A2, B2, C2, xs, ys, bw, bh, t, v, sf_ptr, si_ptr, SCAP, ctr_ptr)
            valid1 = m & cross & two
            ua, va, ub, vb, uc, vc, area, xs, ys, bw, bh, lv = _slot(P0x, P0y, P0z, P2x, P2y, P2z, P3x, P3y, P3z, fx, fy, cx, cy, Wf, Hf, cull, ex, valid1)
            inv = 1.0 / tl.where(lv, area, 1.0)
            _emit_slots(lv, ua, va, ub, vb, uc, vc, area, inv, P0z, P2z, P3z, xs, ys, bw, bh, t, v, sf_ptr, si_ptr, SCAP, ctr_ptr)
        else:
            ua, va, ub, vb, uc, vc, area, xs, ys, bw, bh, lv = _slot(ax, ay, az, bx, by, bz, cx_, cy_, cz, fx, fy, cx, cy, Wf, Hf, cull, ex, m & allin)
            inv = 1.0 / tl.where(lv, area, 1.0)
            _emit_slots(lv, ua, va, ub, vb, uc, vc, area, inv, az, bz, cz, xs, ys, bw, bh, t, v, sf_ptr, si_ptr, SCAP, ctr_ptr)
        pid += NPROG


@triton.jit(do_not_specialize=['SCAP', 'ECAP', 'NPROG', 'BSTART'])
def big_kernel(ctr_ptr, big_ptr, sf_ptr, si_ptr, SCAP, vtf_ptr, ei_ptr, ecnt_ptr, ECAP, NPROG, BSTART, R: tl.constexpr, BLOCK: tl.constexpr, CNTI: tl.constexpr = 2):
    """slots with more than R rows: bands of R rows (one entry each, empty bands dropped), lanes over the bands of one slot.
    t2x3: CNTI = index of the list count in ctr (2: big list, 7: huge list of big3_kernel)."""
    pid = tl.program_id(0)
    nbig = tl.minimum(tl.load(ctr_ptr + CNTI), tl.load(ctr_ptr + 4))
    nbig = tl.where(tl.load(ctr_ptr + 0) > SCAP, 0, nbig)                  # slot overflow: the call is redone, the big list has holes
    j = BSTART + pid
    while j < nbig:
        s = tl.load(big_ptr + j)
        ua = tl.load(sf_ptr + 0 * SCAP + s); va = tl.load(sf_ptr + 1 * SCAP + s); ub = tl.load(sf_ptr + 2 * SCAP + s); vb = tl.load(sf_ptr + 3 * SCAP + s)
        uc = tl.load(sf_ptr + 4 * SCAP + s); vc = tl.load(sf_ptr + 5 * SCAP + s); area = tl.load(sf_ptr + 9 * SCAP + s)
        v = tl.load(si_ptr + 1 * SCAP + s).to(tl.int64)
        xs = tl.load(si_ptr + 2 * SCAP + s); ys = tl.load(si_ptr + 3 * SCAP + s); bw = tl.load(si_ptr + 4 * SCAP + s); bh = tl.load(si_ptr + 5 * SCAP + s)
        Wf = tl.load(vtf_ptr + v * 8 + 6); Hf = tl.load(vtf_ptr + v * 8 + 7)
        marg, tight = _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf)
        sg, s0, s1, s2, r0, r1, r2 = _spre(ua, va, ub, vb, uc, vc, area)
        nb = (bh + R - 1) // R
        for k0 in range(0, nb, BLOCK):
            k = k0 + tl.arange(0, BLOCK); mk = k < nb
            y0 = ys + k * R
            ua_ = tl.zeros([BLOCK], tl.float64) + ua; va_ = tl.zeros([BLOCK], tl.float64) + va; ub_ = tl.zeros([BLOCK], tl.float64) + ub
            vb_ = tl.zeros([BLOCK], tl.float64) + vb; uc_ = tl.zeros([BLOCK], tl.float64) + uc; vc_ = tl.zeros([BLOCK], tl.float64) + vc
            ar_ = tl.zeros([BLOCK], tl.float64) + area; mg_ = tl.zeros([BLOCK], tl.float64) + marg; tt_ = (tl.zeros([BLOCK], tl.int32) + tight.to(tl.int32)) != 0
            xa, wa = _span2(ua_, va_, ub_, vb_, uc_, vc_, sg, s0, s1, s2, r0, r1, r2, mg_, tt_, y0 + 0, ys, bh, xs, bw)
            xb, wb = _span2(ua_, va_, ub_, vb_, uc_, vc_, sg, s0, s1, s2, r0, r1, r2, mg_, tt_, y0 + 1, ys, bh, xs, bw)
            xc, wc = _span2(ua_, va_, ub_, vb_, uc_, vc_, sg, s0, s1, s2, r0, r1, r2, mg_, tt_, y0 + 2, ys, bh, xs, bw)
            xd, wd = _span2(ua_, va_, ub_, vb_, uc_, vc_, sg, s0, s1, s2, r0, r1, r2, mg_, tt_, y0 + 3, ys, bh, xs, bw)
            tot = wa + wb + wc + wd
            es = mk & (tot > 0)
            ei = es.to(tl.int32)
            ne = tl.sum(ei, 0)
            eb = tl.atomic_add(ctr_ptr + 1, ne)
            eo = eb + tl.cumsum(ei, 0) - ei
            we = es & (eo < ECAP)
            tl.store(ei_ptr + 0 * ECAP + eo, tl.zeros([BLOCK], tl.int32) + s, mask=we); tl.store(ei_ptr + 1 * ECAP + eo, y0.to(tl.int32), mask=we)
            tl.store(ecnt_ptr + eo, tot, mask=we)
            tl.store(ei_ptr + 2 * ECAP + eo, xa | (wa << 16), mask=we); tl.store(ei_ptr + 3 * ECAP + eo, xb | (wb << 16), mask=we)
            tl.store(ei_ptr + 4 * ECAP + eo, xc | (wc << 16), mask=we); tl.store(ei_ptr + 5 * ECAP + eo, xd | (wd << 16), mask=we)
        j += NPROG


# ----------------------------------------------------------------------------------------------------------------------------- chunk occlusion (t2x3)
@triton.jit
def _sphere_cam(v, c, m, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr):
    """camera coordinates of chunk c's bounding-sphere centre in view v (cull_kernel arithmetic), entity (-1 = mixed), radius."""
    cb = tl.load(vti_ptr + v * 16 + 13, mask=m, other=0); pb = tl.load(vti_ptr + v * 16 + 7, mask=m, other=0)
    e = tl.load(cent_ptr + cb + c, mask=m, other=-1)
    P = ps_ptr + (pb + tl.maximum(e, 0)) * 16
    x0 = tl.load(cc_ptr + (cb + c) * 3 + 0, mask=m, other=0.0); x1 = tl.load(cc_ptr + (cb + c) * 3 + 1, mask=m, other=0.0); x2 = tl.load(cc_ptr + (cb + c) * 3 + 2, mask=m, other=0.0)
    r = tl.load(cr_ptr + cb + c, mask=m, other=1e30)
    w0 = tl.load(P + 0, mask=m, other=0.0) * x0 + tl.load(P + 1, mask=m, other=0.0) * x1 + tl.load(P + 2, mask=m, other=0.0) * x2 + tl.load(P + 3, mask=m, other=0.0)
    w1 = tl.load(P + 4, mask=m, other=0.0) * x0 + tl.load(P + 5, mask=m, other=0.0) * x1 + tl.load(P + 6, mask=m, other=0.0) * x2 + tl.load(P + 7, mask=m, other=0.0)
    w2 = tl.load(P + 8, mask=m, other=0.0) * x0 + tl.load(P + 9, mask=m, other=0.0) * x1 + tl.load(P + 10, mask=m, other=0.0) * x2 + tl.load(P + 11, mask=m, other=0.0)
    C = tw_ptr + v * 16
    d0 = w0 - tl.load(C + 3, mask=m, other=0.0); d1 = w1 - tl.load(C + 7, mask=m, other=0.0); d2 = w2 - tl.load(C + 11, mask=m, other=0.0)
    X = d0 * tl.load(C + 0, mask=m, other=1.0) + d1 * tl.load(C + 4, mask=m, other=0.0) + d2 * tl.load(C + 8, mask=m, other=0.0)
    Y = d0 * tl.load(C + 1, mask=m, other=0.0) + d1 * tl.load(C + 5, mask=m, other=1.0) + d2 * tl.load(C + 9, mask=m, other=0.0)
    Z = d0 * tl.load(C + 2, mask=m, other=0.0) + d1 * tl.load(C + 6, mask=m, other=0.0) + d2 * tl.load(C + 10, mask=m, other=1.0)
    return X, Y, Z, e, r


@triton.jit(do_not_specialize=['NI'])
def cull3_kernel(civ_ptr, cic_ptr, NI, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr, vtf_ptr, sm_ptr, vcv_ptr, cvis_ptr, clv_ptr, clc_ptr, ctr_ptr,
                 BLOCK: tl.constexpr):
    """cull_kernel + split: views with a chunk record (vcv >= 0): chunks visible in the previous call -> list A (clv[0:NI], ctr[3]), the others -> list B
    (clv[NI:2NI], ctr[5]); views without a record: everything -> A."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < NI
    v = tl.load(civ_ptr + i, mask=m, other=0).to(tl.int64); c = tl.load(cic_ptr + i, mask=m, other=0).to(tl.int64)
    fm = tl.load(vti_ptr + v * 16 + 8, mask=m, other=0); smb = tl.load(vti_ptr + v * 16 + 10, mask=m, other=0)
    X, Y, Z, e, r = _sphere_cam(v, c, m, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr)
    fx = tl.load(vtf_ptr + v * 8 + 0, mask=m, other=1.0); fy = tl.load(vtf_ptr + v * 8 + 1, mask=m, other=1.0)
    cx = tl.load(vtf_ptr + v * 8 + 2, mask=m, other=0.0); cy = tl.load(vtf_ptr + v * 8 + 3, mask=m, other=0.0)
    near = tl.load(vtf_ptr + v * 8 + 4, mask=m, other=0.0); Wf = tl.load(vtf_ptr + v * 8 + 6, mask=m, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=m, other=1.0)
    rr = r * 1.0001 + 1e-6
    out = Z + rr < near
    out = out | ((fx * X + cx * Z) < -rr * tl.sqrt(fx * fx + cx * cx))
    out = out | (((Wf - cx) * Z - fx * X) < -rr * tl.sqrt(fx * fx + (Wf - cx) * (Wf - cx)))
    out = out | ((fy * Y + cy * Z) < -rr * tl.sqrt(fy * fy + cy * cy))
    out = out | (((Hf - cy) * Z - fy * Y) < -rr * tl.sqrt(fy * fy + (Hf - cy) * (Hf - cy)))
    vis = ~(out & (e >= 0))
    st = tl.load(sm_ptr + smb + tl.maximum(e, 0), mask=m & (e >= 0), other=0) != 0
    vis = vis & ~((e >= 0) & (fm == 1) & (~st)) & ~((e >= 0) & (fm == 2) & st)
    vis = vis & m
    cvb = tl.load(vcv_ptr + v, mask=m, other=-1)
    seen = tl.load(cvis_ptr + tl.maximum(cvb, 0) + c, mask=vis & (cvb >= 0), other=1) != 0
    ina = vis & ((cvb < 0) | seen); inb = vis & (cvb >= 0) & (~seen)
    va = ina.to(tl.int32); na = tl.sum(va, 0); ba = tl.atomic_add(ctr_ptr + 3, na); oa = ba + tl.cumsum(va, 0) - va
    tl.store(clv_ptr + oa, v.to(tl.int32), mask=ina); tl.store(clc_ptr + oa, c.to(tl.int32), mask=ina)
    vb = inb.to(tl.int32); nb = tl.sum(vb, 0); bb = tl.atomic_add(ctr_ptr + 5, nb); ob = NI + bb + tl.cumsum(vb, 0) - vb
    tl.store(clv_ptr + ob, v.to(tl.int32), mask=inb); tl.store(clc_ptr + ob, c.to(tl.int32), mask=inb)


@triton.jit
def hiz0_kernel(vti_ptr, hoff_ptr, zb_ptr, hz_ptr, NLM: tl.constexpr, TS: tl.constexpr):
    """level 0 of the max-z pyramid: max z bits (z > 0: bit order = value order; unwritten pixels = +inf) of every TS x TS tile of view program_id(1)."""
    v = tl.program_id(1); tile = tl.program_id(0)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2); hb = tl.load(hoff_ptr + v * NLM)
    if hb >= 0:
        tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
        if tile < tw * th:
            l = tl.arange(0, TS * TS); x = (tile % tw) * TS + l % TS; y = (tile // tw) * TS + l // TS
            mk = (x < W) & (y < H)
            z = tl.load(zb_ptr + pb + y * W + x, mask=mk, other=0)
            tl.store(hz_ptr + hb + tile, tl.max(z, 0))


@triton.jit
def hizup_kernel(vti_ptr, hoff_ptr, hz_ptr, L, NLM: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr):
    """level L (tiles of TS << L px) = max of the 2 x 2 children at level L - 1."""
    v = tl.program_id(1); q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1)
    hb = tl.load(hoff_ptr + v * NLM + L); hp = tl.load(hoff_ptr + v * NLM + L - 1)
    if hb >= 0:
        sz = TS << L; szp = TS << (L - 1)
        tw = (W + sz - 1) // sz; th = (H + sz - 1) // sz; twp = (W + szp - 1) // szp; thp = (H + szp - 1) // szp
        mq = q < tw * th
        tx = q % tw; ty = q // tw
        z = tl.zeros([BLOCK], tl.int64)
        for j in tl.static_range(2):
            for i in tl.static_range(2):
                ok = mq & (2 * tx + i < twp) & (2 * ty + j < thp)
                z = tl.maximum(z, tl.load(hz_ptr + hp + (2 * ty + j) * twp + 2 * tx + i, mask=ok, other=0))
        tl.store(hz_ptr + hb + q, z, mask=mq)


@triton.jit(do_not_specialize=['NI'])
def occtest_kernel(clv_ptr, clc_ptr, ctr_ptr, NI, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr, vtf_ptr, hoff_ptr, hz_ptr,
                   NLM: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr):
    """list B (clv[NI:], ctr[5]) -> list B' (clv[2NI:], ctr[6]): drop the chunks whose bounding sphere is strictly behind the max z of the pyramid tiles
    covering its screen rectangle (conservative: box of the sphere, corners projected, +1 px; nearest depth Z - rr > near required)."""
    nb = tl.load(ctr_ptr + 5)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < nb
    v = tl.load(clv_ptr + NI + i, mask=m, other=0).to(tl.int64); c = tl.load(clc_ptr + NI + i, mask=m, other=0).to(tl.int64)
    X, Y, Z, e, r = _sphere_cam(v, c, m, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr)
    fx = tl.load(vtf_ptr + v * 8 + 0, mask=m, other=1.0); fy = tl.load(vtf_ptr + v * 8 + 1, mask=m, other=1.0)
    cx = tl.load(vtf_ptr + v * 8 + 2, mask=m, other=0.0); cy = tl.load(vtf_ptr + v * 8 + 3, mask=m, other=0.0)
    near = tl.load(vtf_ptr + v * 8 + 4, mask=m, other=0.0)
    W = tl.load(vti_ptr + v * 16 + 0, mask=m, other=1); H = tl.load(vti_ptr + v * 16 + 1, mask=m, other=1)
    rr = r * 1.0001 + 1e-6
    zn = Z - rr; zf = Z + rr
    ok = m & (e >= 0) & (zn > near) & (zn > 0)
    zns = tl.where(ok, zn, 1.0); zfs = tl.where(ok, zf, 1.0)
    a0 = fx * ((X - rr) / zns); a1 = fx * ((X - rr) / zfs); a2 = fx * ((X + rr) / zns); a3 = fx * ((X + rr) / zfs)
    b0 = fy * ((Y - rr) / zns); b1 = fy * ((Y - rr) / zfs); b2 = fy * ((Y + rr) / zns); b3 = fy * ((Y + rr) / zfs)
    umin = tl.minimum(tl.minimum(a0, a1), tl.minimum(a2, a3)) + cx; umax = tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)) + cx
    vmin = tl.minimum(tl.minimum(b0, b1), tl.minimum(b2, b3)) + cy; vmax = tl.maximum(tl.maximum(b0, b1), tl.maximum(b2, b3)) + cy
    fin = (umin == umin) & (umax == umax) & (vmin == vmin) & (vmax == vmax) & (tl.abs(umin) < 1e9) & (tl.abs(umax) < 1e9) & (tl.abs(vmin) < 1e9) & (tl.abs(vmax) < 1e9)
    ok = ok & fin
    umin = tl.where(ok, umin, 0.0); umax = tl.where(ok, umax, 0.0); vmin = tl.where(ok, vmin, 0.0); vmax = tl.where(ok, vmax, 0.0)
    x0 = (tl.floor(umin - 0.5) - 1.0).to(tl.int64); x1 = (tl.ceil(umax - 0.5) + 1.0).to(tl.int64)
    y0 = (tl.floor(vmin - 0.5) - 1.0).to(tl.int64); y1 = (tl.ceil(vmax - 0.5) + 1.0).to(tl.int64)
    x0 = tl.maximum(x0, 0); y0 = tl.maximum(y0, 0); x1 = tl.minimum(x1, W - 1); y1 = tl.minimum(y1, H - 1)
    empty = ok & ((x0 > x1) | (y0 > y1))                                   # no pixel of the image can be covered
    x1 = tl.maximum(x1, x0); y1 = tl.maximum(y1, y0)
    # pyramid level: smallest L whose tiles split the rectangle into at most 2 x 2
    lv = tl.full([BLOCK], -1, tl.int64)
    for L in tl.static_range(NLM):
        sz = TS << L
        hb = tl.load(hoff_ptr + v * NLM + L, mask=m, other=-1)
        fit = (hb >= 0) & ((x1 // sz) - (x0 // sz) <= 1) & ((y1 // sz) - (y0 // sz) <= 1)
        lv = tl.where((lv < 0) & fit, L, lv)
    ok = ok & (lv >= 0)
    lvs = tl.maximum(lv, 0)
    sz = TS << lvs
    hb = tl.load(hoff_ptr + v * NLM + lvs, mask=ok, other=0)
    tw = (W + sz - 1) // sz
    tx0 = x0 // sz; tx1 = x1 // sz; ty0 = y0 // sz; ty1 = y1 // sz
    zm = tl.load(hz_ptr + hb + ty0 * tw + tx0, mask=ok, other=ZINF_C)
    zm = tl.maximum(zm, tl.load(hz_ptr + hb + ty0 * tw + tx1, mask=ok, other=ZINF_C))
    zm = tl.maximum(zm, tl.load(hz_ptr + hb + ty1 * tw + tx0, mask=ok, other=ZINF_C))
    zm = tl.maximum(zm, tl.load(hz_ptr + hb + ty1 * tw + tx1, mask=ok, other=ZINF_C))
    zmf = zm.to(tl.float64, bitcast=True)
    occ = ok & ((zn * (1.0 - 1e-9)) > zmf)
    keep = m & ~(occ | empty)
    k = keep.to(tl.int32); n = tl.sum(k, 0); base = tl.atomic_add(ctr_ptr + 6, n); off = 2 * NI + base + tl.cumsum(k, 0) - k
    tl.store(clv_ptr + off, v.to(tl.int32), mask=keep); tl.store(clc_ptr + off, c.to(tl.int32), mask=keep)


@triton.jit(do_not_specialize=['NE'])
def cls_kernel(NE, ei_ptr, ecnt_ptr, ECAP, si_ptr, SCAP, vti_ptr, vtv_ptr, tvis_ptr, ca_ptr, BLOCK: tl.constexpr):
    """t2x3: entries of list A whose triangle held a final pixel in the previous call of the same view = occluders (pass 0 first): ca = count, else 0."""
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = q < NE
    c = tl.load(ecnt_ptr + q, mask=m, other=0); s = tl.load(ei_ptr + 0 * ECAP + q, mask=m, other=0)
    v = tl.load(si_ptr + 1 * SCAP + s, mask=m, other=0).to(tl.int64)
    tb = tl.load(vtv_ptr + v, mask=m, other=-1)
    t = tl.load(si_ptr + 0 * SCAP + s, mask=m, other=0).to(tl.int64) - tl.load(vti_ptr + v * 16 + 3, mask=m, other=0)
    seen = tl.load(tvis_ptr + tl.maximum(tb, 0) + t, mask=m & (tb >= 0), other=0) != 0
    tl.store(ca_ptr + q, tl.where(seen, c, 0), mask=m)


@triton.jit
def spt_kernel(vti_ptr, hoff_ptr, soff_ptr, hz_ptr, K, NLM: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: row sparse table over the level-0 tiles: level K at tile (tx, ty) = max of tiles tx .. tx + 2^K - 1 of row ty (clamped at the row end)."""
    v = tl.program_id(1); q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1)
    sb = tl.load(soff_ptr + v * NLM + K); sp = tl.load(soff_ptr + v * NLM + K - 1)
    if sb >= 0:
        tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
        mq = q < tw * th
        tx = q % tw; ty = q // tw
        a = tl.load(hz_ptr + sp + q, mask=mq, other=0)
        b = tl.load(hz_ptr + sp + ty * tw + tl.minimum(tx + (1 << (K - 1)), tw - 1), mask=mq, other=0)
        tl.store(hz_ptr + sb + q, tl.maximum(a, b), mask=mq)


@triton.jit
def _rowmax(hz_ptr, soff_ptr, v, ty, a, b, tw, ok, NLM: tl.constexpr):
    n = b - a + 1
    k = tl.zeros(a.shape, tl.int64)
    for j in tl.static_range(1, NLM):
        k = tl.where((n >> j) > 0, j, k)
    sb = tl.load(soff_ptr + v * NLM + k, mask=ok, other=0)
    z = tl.load(hz_ptr + sb + ty * tw + a, mask=ok & (sb >= 0), other=ZINF_C)
    z = tl.maximum(z, tl.load(hz_ptr + sb + ty * tw + (b - (1 << k) + 1), mask=ok & (sb >= 0), other=ZINF_C))
    return tl.where(ok & (sb >= 0), z, ZINF_C)


@triton.jit(do_not_specialize=['NE', 'NEA', 'ECAP', 'SCAP'])
def ent_kernel(NE, NEA, ei_ptr, ecnt_ptr, ECAP, sf_ptr, si_ptr, SCAP, vti_ptr, vtf_ptr, ca_ptr, cb_ptr, soff_ptr, hz_ptr, flag_ptr,
               NLM: tl.constexpr, R: tl.constexpr, TS: tl.constexpr, MODE: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: entries that are not occluders -> cb = count unless every covered pixel's z is provably above the max z (after the occluder pass) of the
    level-0 tiles of the entry's pixel rectangle. Lower bound of z on the entry: 1 / (max over the rectangle corners of w0/Az + w1/Bz + w2/Cz (affine in
    the pixel) + rounding bound), and the smallest corner depth; both x (1 - 1e-12). Strictly above -> the entry can neither lower the z-buffer nor tie."""
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = q < NE
    c = tl.load(ecnt_ptr + q, mask=m, other=0)
    if MODE == 0:
        isocc = tl.load(ca_ptr + q, mask=m & (q < NEA), other=0) > 0
    else:                                                                 # pass-1 selection: test every flagged entry against the final z
        isocc = tl.load(flag_ptr + q, mask=m, other=0) == 0
    s = tl.load(ei_ptr + 0 * ECAP + q, mask=m, other=0); y0 = tl.load(ei_ptr + 1 * ECAP + q, mask=m, other=0)
    xlo = tl.full([BLOCK], 1 << 30, tl.int32); xhi = tl.full([BLOCK], -1, tl.int32); ylast = y0
    for r in tl.static_range(R):
        pk = tl.load(ei_ptr + (2 + r) * ECAP + q, mask=m, other=0)
        w = pk >> 16; x0 = pk & 0xFFFF
        xlo = tl.where(w > 0, tl.minimum(xlo, x0), xlo); xhi = tl.where(w > 0, tl.maximum(xhi, x0 + w - 1), xhi); ylast = tl.where(w > 0, y0 + r, ylast)
    ua = tl.load(sf_ptr + 0 * SCAP + s, mask=m, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + s, mask=m, other=0.0)
    ub = tl.load(sf_ptr + 2 * SCAP + s, mask=m, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + s, mask=m, other=0.0)
    uc = tl.load(sf_ptr + 4 * SCAP + s, mask=m, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + s, mask=m, other=0.0)
    Az = tl.load(sf_ptr + 6 * SCAP + s, mask=m, other=1.0); Bz = tl.load(sf_ptr + 7 * SCAP + s, mask=m, other=1.0)
    Cz = tl.load(sf_ptr + 8 * SCAP + s, mask=m, other=1.0); area = tl.load(sf_ptr + 9 * SCAP + s, mask=m, other=1.0)
    inv = tl.load(sf_ptr + 10 * SCAP + s, mask=m, other=1.0)
    v = tl.load(si_ptr + 1 * SCAP + s, mask=m, other=0).to(tl.int64)
    W = tl.load(vti_ptr + v * 16 + 0, mask=m, other=1); Wf = tl.load(vtf_ptr + v * 8 + 6, mask=m, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=m, other=1.0)
    zmin = tl.minimum(Az, tl.minimum(Bz, Cz))
    iA = 1.0 / Az; iB = 1.0 / Bz; iC = 1.0 / Cz
    imax = tl.maximum(iA, tl.maximum(iB, iC))
    smax = tl.zeros([BLOCK], tl.float64) - 1e300
    for j in tl.static_range(2):
        for i in tl.static_range(2):
            px = tl.where(i == 0, xlo, xhi).to(tl.float64) + 0.5; py = tl.where(j == 0, y0, ylast).to(tl.float64) + 0.5
            w0 = ((ub - px) * (vc - py) - (uc - px) * (vb - py)) * inv
            w1 = ((uc - px) * (va - py) - (ua - px) * (vc - py)) * inv
            w2 = 1.0 - w0 - w1
            smax = tl.maximum(smax, w0 * iA + w1 * iB + w2 * iC)
    D = tl.maximum(tl.maximum(tl.maximum(tl.abs(ua), tl.abs(ub)), tl.maximum(tl.abs(uc), tl.abs(va))), tl.maximum(tl.abs(vb), tl.abs(vc))) + tl.maximum(Wf, Hf) + 2.0
    eb = (1e-13 * (D * D) / tl.abs(area) + 1e-13) * imax + 1e-13 * tl.abs(smax)
    sb_ = smax + eb
    good = (sb_ > 0) & (sb_ == sb_) & (sb_ < 1e300) & (Az > 0) & (Bz > 0) & (Cz > 0)
    zlo = tl.where(good, tl.maximum(zmin, 1.0 / sb_), zmin) * (1.0 - 1e-12)
    tw = (W + TS - 1) // TS
    tx0 = (xlo // TS).to(tl.int64); tx1 = (xhi // TS).to(tl.int64); ty0 = (y0 // TS).to(tl.int64); ty1 = (ylast // TS).to(tl.int64)
    test = m & (~isocc) & (c > 0) & (xhi >= xlo) & (ty1 - ty0 <= 1) & (zlo > 0) & (zlo == zlo)
    zm = _rowmax(hz_ptr, soff_ptr, v, ty0, tx0, tx1, tw, test, NLM)
    zm = tl.maximum(zm, _rowmax(hz_ptr, soff_ptr, v, ty1, tx0, tx1, tw, test & (ty1 > ty0), NLM) * (ty1 > ty0).to(tl.int64))
    occ = test & (zlo > zm.to(tl.float64, bitcast=True))
    tl.store(cb_ptr + q, tl.where(m & (~isocc) & (~occ), c, 0), mask=m)


@triton.jit
def hzrow_kernel(vti_ptr, soff_ptr, zb_ptr, hz_ptr, NLM: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: one program per (tile row, view): max z bits of the TS x TS tiles of the row (level 0; z > 0: bit order = value order, unwritten = +inf),
    then the row sparse table: level K at tile tx = max of tiles tx .. tx + 2^K - 1 (clamped at the row end)."""
    v = tl.program_id(1); ty = tl.program_id(0)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2)
    tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
    s0 = tl.load(soff_ptr + v * NLM)
    if (ty < th) & (s0 >= 0):
        t = tl.arange(0, BLOCK); mt = t < tw
        z = tl.zeros([BLOCK], tl.int64)
        for r in tl.static_range(TS):
            y = ty * TS + r
            for j in tl.static_range(TS):
                x = t * TS + j
                z = tl.maximum(z, tl.load(zb_ptr + pb + y * W + x, mask=mt & (x < W) & (y < H), other=0))
        tl.store(hz_ptr + s0 + ty * tw + t, z, mask=mt)
        for K in tl.static_range(1, NLM):
            sb = tl.load(soff_ptr + v * NLM + K); sp = tl.load(soff_ptr + v * NLM + K - 1)
            if sb >= 0:
                tl.debug_barrier()
                a = tl.load(hz_ptr + sp + ty * tw + t, mask=mt, other=0)
                b = tl.load(hz_ptr + sp + ty * tw + tl.minimum(t + (1 << (K - 1)), tw - 1), mask=mt, other=0)
                tl.store(hz_ptr + sb + ty * tw + t, tl.maximum(a, b), mask=mt)


@triton.jit(do_not_specialize=['NI'])
def occrow_kernel(clv_ptr, clc_ptr, ctr_ptr, NI, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr, vtf_ptr, soff_ptr, hz_ptr,
                  NLM: tl.constexpr, TS: tl.constexpr, RMAX: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: list B (clv[NI:], ctr[5]) -> list B' (clv[2NI:], ctr[6]): drop the chunks whose bounding sphere's nearest depth is strictly above the max z of
    the level-0 tiles of its conservative screen rectangle (box of the sphere, corners projected, +1 px; rows of tiles by the row sparse table;
    rectangles taller than RMAX tile rows are kept)."""
    nb = tl.load(ctr_ptr + 5)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < nb
    v = tl.load(clv_ptr + NI + i, mask=m, other=0).to(tl.int64); c = tl.load(clc_ptr + NI + i, mask=m, other=0).to(tl.int64)
    X, Y, Z, e, r = _sphere_cam(v, c, m, vti_ptr, cent_ptr, cc_ptr, cr_ptr, ps_ptr, tw_ptr)
    fx = tl.load(vtf_ptr + v * 8 + 0, mask=m, other=1.0); fy = tl.load(vtf_ptr + v * 8 + 1, mask=m, other=1.0)
    cx = tl.load(vtf_ptr + v * 8 + 2, mask=m, other=0.0); cy = tl.load(vtf_ptr + v * 8 + 3, mask=m, other=0.0)
    near = tl.load(vtf_ptr + v * 8 + 4, mask=m, other=0.0)
    W = tl.load(vti_ptr + v * 16 + 0, mask=m, other=1); H = tl.load(vti_ptr + v * 16 + 1, mask=m, other=1)
    rr = r * 1.0001 + 1e-6
    zn = Z - rr; zf = Z + rr
    ok = m & (e >= 0) & (zn > near) & (zn > 0)
    zns = tl.where(ok, zn, 1.0); zfs = tl.where(ok, zf, 1.0)
    a0 = fx * ((X - rr) / zns); a1 = fx * ((X - rr) / zfs); a2 = fx * ((X + rr) / zns); a3 = fx * ((X + rr) / zfs)
    b0 = fy * ((Y - rr) / zns); b1 = fy * ((Y - rr) / zfs); b2 = fy * ((Y + rr) / zns); b3 = fy * ((Y + rr) / zfs)
    umin = tl.minimum(tl.minimum(a0, a1), tl.minimum(a2, a3)) + cx; umax = tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)) + cx
    vmin = tl.minimum(tl.minimum(b0, b1), tl.minimum(b2, b3)) + cy; vmax = tl.maximum(tl.maximum(b0, b1), tl.maximum(b2, b3)) + cy
    fin = (umin == umin) & (umax == umax) & (vmin == vmin) & (vmax == vmax) & (tl.abs(umin) < 1e9) & (tl.abs(umax) < 1e9) & (tl.abs(vmin) < 1e9) & (tl.abs(vmax) < 1e9)
    ok = ok & fin
    umin = tl.where(ok, umin, 0.0); umax = tl.where(ok, umax, 0.0); vmin = tl.where(ok, vmin, 0.0); vmax = tl.where(ok, vmax, 0.0)
    x0 = (tl.floor(umin - 0.5) - 1.0).to(tl.int64); x1 = (tl.ceil(umax - 0.5) + 1.0).to(tl.int64)
    y0 = (tl.floor(vmin - 0.5) - 1.0).to(tl.int64); y1 = (tl.ceil(vmax - 0.5) + 1.0).to(tl.int64)
    x0 = tl.maximum(x0, 0); y0 = tl.maximum(y0, 0); x1 = tl.minimum(x1, W - 1); y1 = tl.minimum(y1, H - 1)
    empty = ok & ((x0 > x1) | (y0 > y1))                                   # no pixel of the image can be covered
    x1 = tl.maximum(x1, x0); y1 = tl.maximum(y1, y0)
    tw = (W + TS - 1) // TS
    tx0 = x0 // TS; tx1 = x1 // TS; ty0 = y0 // TS; ty1 = y1 // TS
    nrow = ty1 - ty0 + 1
    test = ok & (~empty) & (nrow <= RMAX)
    nmax = tl.max(tl.where(test, nrow, 0), 0)
    zm = tl.zeros([BLOCK], tl.int64)
    for j in range(0, nmax):
        zm = tl.maximum(zm, _rowmax(hz_ptr, soff_ptr, v, ty0 + j, tx0, tx1, tw, test & (j < nrow), NLM) * (test & (j < nrow)).to(tl.int64))
    occ = test & ((zn * (1.0 - 1e-9)) > zm.to(tl.float64, bitcast=True))
    keep = m & ~(occ | empty)
    k = keep.to(tl.int32); n = tl.sum(k, 0); base = tl.atomic_add(ctr_ptr + 6, n); off = 2 * NI + base + tl.cumsum(k, 0) - k
    tl.store(clv_ptr + off, v.to(tl.int32), mask=keep); tl.store(clc_ptr + off, c.to(tl.int32), mask=keep)


@triton.jit
def hz0_kernel(vti_ptr, soff_ptr, zb_ptr, hz_ptr, NLM: tl.constexpr, TS: tl.constexpr, BX: tl.constexpr):
    """t2x3: level 0 of the tile max-z (TS x TS tiles): program (tile row, block of BX px, view) reads TS x BX pixels coalesced."""
    v = tl.program_id(2); ty = tl.program_id(0); xb = tl.program_id(1)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2)
    tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
    s0 = tl.load(soff_ptr + v * NLM)
    if (ty < th) & (xb * BX < W) & (s0 >= 0):
        r = tl.arange(0, TS); x = xb * BX + tl.arange(0, BX); y = ty * TS + r
        mk = (y[:, None] < H) & (x[None, :] < W)
        z = tl.load(zb_ptr + pb + y[:, None].to(tl.int64) * W + x[None, :], mask=mk, other=0)
        z = tl.max(z, 0)
        z = tl.max(tl.reshape(z, [BX // TS, TS]), 1)
        t = xb * (BX // TS) + tl.arange(0, BX // TS)
        tl.store(hz_ptr + s0 + ty * tw + t, z, mask=t < tw)


@triton.jit
def sptrow_kernel(vti_ptr, soff_ptr, hz_ptr, NLM: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: row sparse table of the level-0 tiles, one program per (tile row, view): level K at tile tx = max of tiles tx .. tx + 2^K - 1."""
    v = tl.program_id(1); ty = tl.program_id(0)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1)
    tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
    s0 = tl.load(soff_ptr + v * NLM)
    if (ty < th) & (s0 >= 0):
        t = tl.arange(0, BLOCK); mt = t < tw
        z = tl.load(hz_ptr + s0 + ty * tw + t, mask=mt, other=0)
        for K in tl.static_range(1, NLM):
            sb = tl.load(soff_ptr + v * NLM + K); sp = tl.load(soff_ptr + v * NLM + K - 1)
            if sb >= 0:
                b = tl.load(hz_ptr + sp + ty * tw + tl.minimum(t + (1 << (K - 1)), tw - 1), mask=mt, other=0)
                z = tl.maximum(z, b)
                tl.store(hz_ptr + sb + ty * tw + t, z, mask=mt)
                tl.debug_barrier()


@triton.jit
def cvis_kernel(vti_ptr, vcv_ptr, vtv_ptr, tid_ptr, cvis_ptr, tvis_ptr, CHK: tl.constexpr, BLOCK: tl.constexpr):
    """chunks that hold a final pixel of view program_id(1) -> chunk record (list A of the next call of the same view)."""
    v = tl.program_id(1); q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2); gtb = tl.load(vti_ptr + v * 16 + 3)
    cvb = tl.load(vcv_ptr + v)
    if cvb >= 0:
        mq = q < W * H
        gt = tl.load(tid_ptr + pb + q, mask=mq, other=2147483647)
        hit = mq & (gt < 2147483647)
        tl.store(cvis_ptr + cvb + (gt.to(tl.int64) - gtb) // CHK, tl.full([BLOCK], 1, tl.int8), mask=hit)
        tvb = tl.load(vtv_ptr + v)
        tl.store(tvis_ptr + tvb + (gt.to(tl.int64) - gtb), tl.full([BLOCK], 1, tl.int8), mask=hit)


# ----------------------------------------------------------------------------------------------------------------------------- raster
@triton.jit
def _ssearch(pre_ptr, e, NS, NITER):
    lo = e * 0; hi = e * 0 + NS
    for _ in range(NITER):
        act = lo < hi
        mid = (lo + hi) // 2
        pm = tl.load(pre_ptr + tl.minimum(mid, NS - 1))
        go = pm <= e
        lo = tl.where(act & go, mid + 1, lo)
        hi = tl.where(act & (~go), mid, hi)
    return lo


@triton.jit(do_not_specialize=['NE', 'NPROG', 'NITER', 'ECAP', 'SCAP'])
def raster_kernel(pre_ptr, ecnt_ptr, ei_ptr, ECAP, NE, sf_ptr, si_ptr, SCAP, vti_ptr, zb_ptr, tid_ptr, flag_ptr, NPROG, NITER,
                  PASS: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    """persistent: pairs (entry, pixel of its row spans) numbered 0..total-1 in entry order; per pair the t2hc arithmetic.
    PASS 0: atomic min of z bits + potential-winner flag per entry; PASS 1: pixels with z == z-buffer -> atomic min of the triangle id."""
    pid = tl.program_id(0)
    total = tl.load(pre_ptr + NE - 1)
    lane = tl.arange(0, BLOCK)
    nchunk = (total + BLOCK - 1) // BLOCK
    ch = pid.to(tl.int64)
    while ch < nchunk:
        e = ch * BLOCK + lane
        me = e < total
        e0 = ch * BLOCK
        e1 = tl.minimum(e0 + BLOCK, total) - 1
        slo = _ssearch(pre_ptr, e0, NE, NITER)
        shi = _ssearch(pre_ptr, e1, NE, NITER) + 1
        lo = tl.zeros([BLOCK], dtype=tl.int64) + slo; hi = tl.zeros([BLOCK], dtype=tl.int64) + shi
        span = shi - slo
        while span > 0:
            mid = (lo + hi) // 2
            act = lo < hi
            pm = tl.load(pre_ptr + tl.minimum(mid, NE - 1), mask=me & act, other=0)
            go = pm <= e
            lo = tl.where(act & go, mid + 1, lo)
            hi = tl.where(act & (~go), mid, hi)
            span = span // 2
        q = tl.minimum(lo, NE - 1)
        loc = (e - (tl.load(pre_ptr + q, mask=me, other=0) - tl.load(ecnt_ptr + q, mask=me, other=0))).to(tl.int32)
        s = tl.load(ei_ptr + 0 * ECAP + q, mask=me, other=0); y0 = tl.load(ei_ptr + 1 * ECAP + q, mask=me, other=0)
        x = tl.zeros([BLOCK], tl.int32); y = tl.zeros([BLOCK], tl.int32); cum = tl.zeros([BLOCK], tl.int32)
        for r in tl.static_range(R):
            pk = tl.load(ei_ptr + (2 + r) * ECAP + q, mask=me, other=0)
            w = pk >> 16; x0 = pk & 0xFFFF
            take = (loc >= cum) & (loc < cum + w)
            x = tl.where(take, x0 + (loc - cum), x); y = tl.where(take, y0 + r, y)
            cum += w
        ua = tl.load(sf_ptr + 0 * SCAP + s, mask=me, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + s, mask=me, other=0.0)
        ub = tl.load(sf_ptr + 2 * SCAP + s, mask=me, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + s, mask=me, other=0.0)
        uc = tl.load(sf_ptr + 4 * SCAP + s, mask=me, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + s, mask=me, other=0.0)
        Az = tl.load(sf_ptr + 6 * SCAP + s, mask=me, other=1.0); Bz = tl.load(sf_ptr + 7 * SCAP + s, mask=me, other=1.0)
        Cz = tl.load(sf_ptr + 8 * SCAP + s, mask=me, other=1.0); inv = tl.load(sf_ptr + 10 * SCAP + s, mask=me, other=1.0)
        t = tl.load(si_ptr + 0 * SCAP + s, mask=me, other=0); v = tl.load(si_ptr + 1 * SCAP + s, mask=me, other=0).to(tl.int64)
        Wv = tl.load(vti_ptr + v * 16 + 0, mask=me, other=1); pb = tl.load(vti_ptr + v * 16 + 2, mask=me, other=0)
        px = x.to(tl.float64) + 0.5; py = y.to(tl.float64) + 0.5
        w0 = ((ub - px) * (vc - py) - (uc - px) * (vb - py)) * inv
        w1 = ((uc - px) * (va - py) - (ua - px) * (vc - py)) * inv
        w2 = 1.0 - w0 - w1
        mm = me & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = 1.0 / (w0 / Az + w1 / Bz + w2 / Cz)
        pix = pb + y.to(tl.int64) * Wv + x.to(tl.int64)
        zi = z.to(tl.int64, bitcast=True)
        if PASS == 0:
            zc0 = tl.load(zb_ptr + pix, mask=mm, other=0)
            tl.atomic_min(zb_ptr + pix, zi, mask=mm & (zi < zc0))
            tl.store(flag_ptr + q, 1, mask=mm & (zi <= zc0))
        else:
            zcur = tl.load(zb_ptr + pix, mask=mm, other=0)
            win = mm & (zcur == zi)
            tl.atomic_min(tid_ptr + pix, t, mask=win)
        ch += NPROG


@triton.jit
def _emit_slots(lv, ua, va, ub, vb, uc, vc, area, inv, Az, Bz, Cz, xs, ys, bw, bh, t, v, sf_ptr, si_ptr, SCAP, ctr_ptr):
    """t2x3: append the live slots only (entries / big list later by slotent_kernel over the dense slot list)."""
    li = lv.to(tl.int32)
    n = tl.sum(li, 0)
    base = tl.atomic_add(ctr_ptr + 0, n)
    so = base + tl.cumsum(li, 0) - li
    ws = lv & (so < SCAP)
    tl.store(sf_ptr + 0 * SCAP + so, ua, mask=ws); tl.store(sf_ptr + 1 * SCAP + so, va, mask=ws)
    tl.store(sf_ptr + 2 * SCAP + so, ub, mask=ws); tl.store(sf_ptr + 3 * SCAP + so, vb, mask=ws)
    tl.store(sf_ptr + 4 * SCAP + so, uc, mask=ws); tl.store(sf_ptr + 5 * SCAP + so, vc, mask=ws)
    tl.store(sf_ptr + 6 * SCAP + so, Az, mask=ws); tl.store(sf_ptr + 7 * SCAP + so, Bz, mask=ws)
    tl.store(sf_ptr + 8 * SCAP + so, Cz, mask=ws); tl.store(sf_ptr + 9 * SCAP + so, area, mask=ws)
    tl.store(sf_ptr + 10 * SCAP + so, inv, mask=ws)
    tl.store(si_ptr + 0 * SCAP + so, t.to(tl.int32), mask=ws); tl.store(si_ptr + 1 * SCAP + so, v.to(tl.int32), mask=ws)
    tl.store(si_ptr + 2 * SCAP + so, xs.to(tl.int32), mask=ws); tl.store(si_ptr + 3 * SCAP + so, ys.to(tl.int32), mask=ws)
    tl.store(si_ptr + 4 * SCAP + so, bw.to(tl.int32), mask=ws); tl.store(si_ptr + 5 * SCAP + so, bh.to(tl.int32), mask=ws)


@triton.jit(do_not_specialize=['SCAP', 'ECAP', 'BCAP', 'S0', 'NPROG'])
def slotent_kernel(ctr_ptr, sf_ptr, si_ptr, SCAP, vtf_ptr, ei_ptr, ecnt_ptr, ECAP, big_ptr, BCAP, S0, NPROG, R: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: lanes over the live slots S0 .. ctr[0]: slots with <= R rows -> one entry of R row spans (as _emit), the others -> big list."""
    ns = tl.minimum(tl.load(ctr_ptr + 0), SCAP)
    for b0 in range(S0 + tl.program_id(0) * BLOCK, ns, NPROG * BLOCK):
        so = b0 + tl.arange(0, BLOCK); lv = so < ns
        ua = tl.load(sf_ptr + 0 * SCAP + so, mask=lv, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + so, mask=lv, other=0.0)
        ub = tl.load(sf_ptr + 2 * SCAP + so, mask=lv, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + so, mask=lv, other=0.0)
        uc = tl.load(sf_ptr + 4 * SCAP + so, mask=lv, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + so, mask=lv, other=0.0)
        area = tl.load(sf_ptr + 9 * SCAP + so, mask=lv, other=1.0)
        v = tl.load(si_ptr + 1 * SCAP + so, mask=lv, other=0).to(tl.int64)
        xs = tl.load(si_ptr + 2 * SCAP + so, mask=lv, other=0).to(tl.int64); ys = tl.load(si_ptr + 3 * SCAP + so, mask=lv, other=0).to(tl.int64)
        bw = tl.load(si_ptr + 4 * SCAP + so, mask=lv, other=1).to(tl.int64); bh = tl.load(si_ptr + 5 * SCAP + so, mask=lv, other=1).to(tl.int64)
        Wf = tl.load(vtf_ptr + v * 8 + 6, mask=lv, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=lv, other=1.0)
        small = lv & (bh <= R)
        marg, tight = _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf)
        sg, s0, s1, s2, r0, r1, r2 = _spre(ua, va, ub, vb, uc, vc, area)
        xa, wa = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 0, ys, bh, xs, bw)
        xb, wb = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 1, ys, bh, xs, bw)
        xc, wc = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 2, ys, bh, xs, bw)
        xd, wd = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, ys + 3, ys, bh, xs, bw)
        tot = wa + wb + wc + wd
        es = small & (tot > 0)
        ei = es.to(tl.int32)
        ne = tl.sum(ei, 0)
        eb = tl.atomic_add(ctr_ptr + 1, ne)
        eo = eb + tl.cumsum(ei, 0) - ei
        we = es & (eo < ECAP)
        tl.store(ei_ptr + 0 * ECAP + eo, so.to(tl.int32), mask=we); tl.store(ei_ptr + 1 * ECAP + eo, ys.to(tl.int32), mask=we)
        tl.store(ecnt_ptr + eo, tot, mask=we)
        tl.store(ei_ptr + 2 * ECAP + eo, xa | (wa << 16), mask=we); tl.store(ei_ptr + 3 * ECAP + eo, xb | (wb << 16), mask=we)
        tl.store(ei_ptr + 4 * ECAP + eo, xc | (wc << 16), mask=we); tl.store(ei_ptr + 5 * ECAP + eo, xd | (wd << 16), mask=we)
        bg = lv & (bh > R)
        bi = bg.to(tl.int32)
        nbg = tl.sum(bi, 0)
        bb = tl.atomic_add(ctr_ptr + 2, nbg)
        bo = bb + tl.cumsum(bi, 0) - bi
        tl.store(big_ptr + bo, so.to(tl.int32), mask=bg & (bo < BCAP))


@triton.jit(do_not_specialize=['NE'])
def blk_kernel(pre_ptr, cnt_ptr, NE, bs_ptr, BLOCKR: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: block-start table of a raster pass: bs[b] = the entry holding pair b * BLOCKR (each block start lies in exactly one entry with count > 0)."""
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = q < NE
    c = tl.load(cnt_ptr + q, mask=m, other=0); end = tl.load(pre_ptr + q, mask=m, other=0); st = end - c
    ok = m & (c > 0)
    b0 = (st + BLOCKR - 1) // BLOCKR; b1 = (end - 1) // BLOCKR
    nb = tl.where(ok, b1 - b0 + 1, 0)
    nmax = tl.max(nb, 0)
    for j in range(0, nmax):
        tl.store(bs_ptr + b0 + j, q.to(tl.int32), mask=j < nb)


@triton.jit(do_not_specialize=['NE', 'NPROG', 'ECAP', 'SCAP'])
def raster2_kernel(pre_ptr, ecnt_ptr, ei_ptr, ECAP, NE, sf_ptr, si_ptr, SCAP, vti_ptr, zb_ptr, tid_ptr, flag_ptr, NPROG, bs_ptr,
                   PASS: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: raster_kernel with the block-start table (no block-level binary search); per pair the same arithmetic."""
    pid = tl.program_id(0)
    total = tl.load(pre_ptr + NE - 1)
    lane = tl.arange(0, BLOCK)
    nchunk = (total + BLOCK - 1) // BLOCK
    ch = pid.to(tl.int64)
    while ch < nchunk:
        e = ch * BLOCK + lane
        me = e < total
        slo = tl.load(bs_ptr + ch).to(tl.int64)
        shi = tl.where(ch + 1 < nchunk, tl.load(bs_ptr + tl.minimum(ch + 1, nchunk - 1)).to(tl.int64), NE - 1) + 1
        lo = tl.zeros([BLOCK], dtype=tl.int64) + slo; hi = tl.zeros([BLOCK], dtype=tl.int64) + shi
        span = shi - slo
        while span > 0:
            mid = (lo + hi) // 2
            act = lo < hi
            pm = tl.load(pre_ptr + tl.minimum(mid, NE - 1), mask=me & act, other=0)
            go = pm <= e
            lo = tl.where(act & go, mid + 1, lo)
            hi = tl.where(act & (~go), mid, hi)
            span = span // 2
        q = tl.minimum(lo, NE - 1)
        loc = (e - (tl.load(pre_ptr + q, mask=me, other=0) - tl.load(ecnt_ptr + q, mask=me, other=0))).to(tl.int32)
        s = tl.load(ei_ptr + 0 * ECAP + q, mask=me, other=0); y0 = tl.load(ei_ptr + 1 * ECAP + q, mask=me, other=0)
        x = tl.zeros([BLOCK], tl.int32); y = tl.zeros([BLOCK], tl.int32); cum = tl.zeros([BLOCK], tl.int32)
        for r in tl.static_range(R):
            pk = tl.load(ei_ptr + (2 + r) * ECAP + q, mask=me, other=0)
            w = pk >> 16; x0 = pk & 0xFFFF
            take = (loc >= cum) & (loc < cum + w)
            x = tl.where(take, x0 + (loc - cum), x); y = tl.where(take, y0 + r, y)
            cum += w
        ua = tl.load(sf_ptr + 0 * SCAP + s, mask=me, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + s, mask=me, other=0.0)
        ub = tl.load(sf_ptr + 2 * SCAP + s, mask=me, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + s, mask=me, other=0.0)
        uc = tl.load(sf_ptr + 4 * SCAP + s, mask=me, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + s, mask=me, other=0.0)
        Az = tl.load(sf_ptr + 6 * SCAP + s, mask=me, other=1.0); Bz = tl.load(sf_ptr + 7 * SCAP + s, mask=me, other=1.0)
        Cz = tl.load(sf_ptr + 8 * SCAP + s, mask=me, other=1.0); inv = tl.load(sf_ptr + 10 * SCAP + s, mask=me, other=1.0)
        t = tl.load(si_ptr + 0 * SCAP + s, mask=me, other=0); v = tl.load(si_ptr + 1 * SCAP + s, mask=me, other=0).to(tl.int64)
        Wv = tl.load(vti_ptr + v * 16 + 0, mask=me, other=1); pb = tl.load(vti_ptr + v * 16 + 2, mask=me, other=0)
        px = x.to(tl.float64) + 0.5; py = y.to(tl.float64) + 0.5
        w0 = ((ub - px) * (vc - py) - (uc - px) * (vb - py)) * inv
        w1 = ((uc - px) * (va - py) - (ua - px) * (vc - py)) * inv
        w2 = 1.0 - w0 - w1
        mm = me & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = 1.0 / (w0 / Az + w1 / Bz + w2 / Cz)
        pix = pb + y.to(tl.int64) * Wv + x.to(tl.int64)
        zi = z.to(tl.int64, bitcast=True)
        if PASS == 0:
            zc0 = tl.load(zb_ptr + pix, mask=mm, other=0)
            tl.atomic_min(zb_ptr + pix, zi, mask=mm & (zi < zc0))
            tl.store(flag_ptr + q, 1, mask=mm & (zi <= zc0))
        else:
            zcur = tl.load(zb_ptr + pix, mask=mm, other=0)
            win = mm & (zcur == zi)
            tl.atomic_min(tid_ptr + pix, t, mask=win)
        ch += NPROG


@triton.jit(do_not_specialize=['SCAP', 'ECAP', 'NPROG', 'BSTART'])
def big2_kernel(ctr_ptr, big_ptr, sf_ptr, si_ptr, SCAP, vtf_ptr, ei_ptr, ecnt_ptr, ECAP, NPROG, BSTART, bp_ptr,
                R: tl.constexpr, G: tl.constexpr, LG: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: big_kernel with full lanes: each program takes G big slots, prefix-sums their band counts (scratch bp), and runs BLOCK lanes over the
    flattened (slot, band) list; per band the same spans / entry as big_kernel."""
    pid = tl.program_id(0)
    nbig = tl.minimum(tl.load(ctr_ptr + 2), tl.load(ctr_ptr + 4))
    nbig = tl.where(tl.load(ctr_ptr + 0) > SCAP, 0, nbig)                  # slot overflow: the call is redone, the big list has holes
    for g0 in range(BSTART + pid * G, nbig, NPROG * G):
        j = g0 + tl.arange(0, G); mj = j < nbig
        sj = tl.load(big_ptr + j, mask=mj, other=0)
        bhj = tl.load(si_ptr + 5 * SCAP + sj, mask=mj, other=0)
        nbd = tl.where(mj, (bhj + R - 1) // R, 0)
        inc = tl.cumsum(nbd, 0); tot = tl.sum(nbd, 0)
        tl.store(bp_ptr + j, inc)
        tl.debug_barrier()
        for k0 in range(0, tot, BLOCK):
            k = k0 + tl.arange(0, BLOCK); mk = k < tot
            lo = tl.zeros([BLOCK], tl.int32); hi = tl.zeros([BLOCK], tl.int32) + G
            for _ in tl.static_range(LG + 1):
                act = lo < hi
                mid = (lo + hi) // 2
                pm = tl.load(bp_ptr + g0 + tl.minimum(mid, G - 1))
                go = pm <= k
                lo = tl.where(act & go, mid + 1, lo); hi = tl.where(act & (~go), mid, hi)
            jj = tl.minimum(lo, G - 1)
            st = tl.where(jj > 0, tl.load(bp_ptr + g0 + tl.maximum(jj - 1, 0)), 0)
            s = tl.load(big_ptr + g0 + jj, mask=mk, other=0)
            kb = k - st
            ua = tl.load(sf_ptr + 0 * SCAP + s, mask=mk, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + s, mask=mk, other=0.0)
            ub = tl.load(sf_ptr + 2 * SCAP + s, mask=mk, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + s, mask=mk, other=0.0)
            uc = tl.load(sf_ptr + 4 * SCAP + s, mask=mk, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + s, mask=mk, other=0.0)
            area = tl.load(sf_ptr + 9 * SCAP + s, mask=mk, other=1.0)
            v = tl.load(si_ptr + 1 * SCAP + s, mask=mk, other=0).to(tl.int64)
            xs = tl.load(si_ptr + 2 * SCAP + s, mask=mk, other=0); ys = tl.load(si_ptr + 3 * SCAP + s, mask=mk, other=0)
            bw = tl.load(si_ptr + 4 * SCAP + s, mask=mk, other=1); bh = tl.load(si_ptr + 5 * SCAP + s, mask=mk, other=1)
            Wf = tl.load(vtf_ptr + v * 8 + 6, mask=mk, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=mk, other=1.0)
            marg, tight = _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf)
            sg, s0, s1, s2, r0, r1, r2 = _spre(ua, va, ub, vb, uc, vc, area)
            y0 = ys + kb * R
            xa, wa = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 0, ys, bh, xs, bw)
            xb, wb = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 1, ys, bh, xs, bw)
            xc, wc = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 2, ys, bh, xs, bw)
            xd, wd = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 3, ys, bh, xs, bw)
            tot4 = wa + wb + wc + wd
            es = mk & (tot4 > 0)
            ei = es.to(tl.int32)
            ne = tl.sum(ei, 0)
            eb = tl.atomic_add(ctr_ptr + 1, ne)
            eo = eb + tl.cumsum(ei, 0) - ei
            we = es & (eo < ECAP)
            tl.store(ei_ptr + 0 * ECAP + eo, s, mask=we); tl.store(ei_ptr + 1 * ECAP + eo, y0.to(tl.int32), mask=we)
            tl.store(ecnt_ptr + eo, tot4, mask=we)
            tl.store(ei_ptr + 2 * ECAP + eo, xa | (wa << 16), mask=we); tl.store(ei_ptr + 3 * ECAP + eo, xb | (wb << 16), mask=we)
            tl.store(ei_ptr + 4 * ECAP + eo, xc | (wc << 16), mask=we); tl.store(ei_ptr + 5 * ECAP + eo, xd | (wd << 16), mask=we)


@triton.jit(do_not_specialize=['SCAP', 'ECAP', 'NPROG', 'BSTART'])
def big3_kernel(ctr_ptr, big_ptr, sf_ptr, si_ptr, SCAP, vtf_ptr, ei_ptr, ecnt_ptr, ECAP, NPROG, BSTART, hb_ptr,
                R: tl.constexpr, KMAX: tl.constexpr, BLOCK: tl.constexpr):
    """t2x3: lanes over big slots (BSTART .. ctr[2]): slots with <= KMAX bands emit their bands here (same spans / entries as big_kernel);
    taller slots go to the huge list (hb, ctr[7]) for big_kernel."""
    nbig = tl.minimum(tl.load(ctr_ptr + 2), tl.load(ctr_ptr + 4))
    nbig = tl.where(tl.load(ctr_ptr + 0) > SCAP, 0, nbig)
    for b0 in range(BSTART + tl.program_id(0) * BLOCK, nbig, NPROG * BLOCK):
        j = b0 + tl.arange(0, BLOCK); mj = j < nbig
        s = tl.load(big_ptr + j, mask=mj, other=0)
        bh = tl.load(si_ptr + 5 * SCAP + s, mask=mj, other=1)
        nb = (bh + R - 1) // R
        mid = mj & (nb <= KMAX); huge = mj & (nb > KMAX)
        hi = huge.to(tl.int32); nh = tl.sum(hi, 0); hbase = tl.atomic_add(ctr_ptr + 7, nh); ho = hbase + tl.cumsum(hi, 0) - hi
        tl.store(hb_ptr + ho, s, mask=huge)
        ua = tl.load(sf_ptr + 0 * SCAP + s, mask=mid, other=0.0); va = tl.load(sf_ptr + 1 * SCAP + s, mask=mid, other=0.0)
        ub = tl.load(sf_ptr + 2 * SCAP + s, mask=mid, other=0.0); vb = tl.load(sf_ptr + 3 * SCAP + s, mask=mid, other=0.0)
        uc = tl.load(sf_ptr + 4 * SCAP + s, mask=mid, other=0.0); vc = tl.load(sf_ptr + 5 * SCAP + s, mask=mid, other=0.0)
        area = tl.load(sf_ptr + 9 * SCAP + s, mask=mid, other=1.0)
        v = tl.load(si_ptr + 1 * SCAP + s, mask=mid, other=0).to(tl.int64)
        xs = tl.load(si_ptr + 2 * SCAP + s, mask=mid, other=0); ys = tl.load(si_ptr + 3 * SCAP + s, mask=mid, other=0)
        bw = tl.load(si_ptr + 4 * SCAP + s, mask=mid, other=1)
        Wf = tl.load(vtf_ptr + v * 8 + 6, mask=mid, other=1.0); Hf = tl.load(vtf_ptr + v * 8 + 7, mask=mid, other=1.0)
        marg, tight = _marg(ua, va, ub, vb, uc, vc, area, Wf, Hf)
        sg, s0, s1, s2, r0, r1, r2 = _spre(ua, va, ub, vb, uc, vc, area)
        nbm = tl.where(mid, nb, 0)
        kmax = tl.max(nbm, 0)
        for k in range(0, kmax):
            mk = mid & (k < nb)
            y0 = ys + k * R
            xa, wa = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 0, ys, bh, xs, bw)
            xb, wb = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 1, ys, bh, xs, bw)
            xc, wc = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 2, ys, bh, xs, bw)
            xd, wd = _span2(ua, va, ub, vb, uc, vc, sg, s0, s1, s2, r0, r1, r2, marg, tight, y0 + 3, ys, bh, xs, bw)
            tot4 = wa + wb + wc + wd
            es = mk & (tot4 > 0)
            ei = es.to(tl.int32)
            ne = tl.sum(ei, 0)
            eb = tl.atomic_add(ctr_ptr + 1, ne)
            eo = eb + tl.cumsum(ei, 0) - ei
            we = es & (eo < ECAP)
            tl.store(ei_ptr + 0 * ECAP + eo, s, mask=we); tl.store(ei_ptr + 1 * ECAP + eo, y0.to(tl.int32), mask=we)
            tl.store(ecnt_ptr + eo, tot4, mask=we)
            tl.store(ei_ptr + 2 * ECAP + eo, xa | (wa << 16), mask=we); tl.store(ei_ptr + 3 * ECAP + eo, xb | (wb << 16), mask=we)
            tl.store(ei_ptr + 4 * ECAP + eo, xc | (wc << 16), mask=we); tl.store(ei_ptr + 5 * ECAP + eo, xd | (wd << 16), mask=we)


@triton.jit
def tilemax_kernel(vti_ptr, vtb_ptr, zb_ptr, tmax_ptr, TS: tl.constexpr):
    """max z (bits; z > 0 so the bit order is the value order) of every TSxTS tile of view program_id(1) after the occluder pass."""
    v = tl.program_id(1); tile = tl.program_id(0)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2); tb = tl.load(vtb_ptr + v)
    tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS
    if tile < tw * th:
        l = tl.arange(0, TS * TS); x = (tile % tw) * TS + l % TS; y = (tile // tw) * TS + l // TS
        m = (x < W) & (y < H)
        z = tl.load(zb_ptr + pb + y * W + x, mask=m, other=0)
        tl.store(tmax_ptr + tb + tile, tl.max(z, 0))


@triton.jit
def cmax_kernel(vti_ptr, vtb_ptr, vcb_ptr, tmax_ptr, cmax_ptr, TS: tl.constexpr, CW: tl.constexpr):
    """coarse tiles: max of CW consecutive fine tiles of one tile row (view program_id(1))."""
    v = tl.program_id(1); c = tl.program_id(0)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); tb = tl.load(vtb_ptr + v); cbase = tl.load(vcb_ptr + v)
    tw = (W + TS - 1) // TS; th = (H + TS - 1) // TS; cw = (tw + CW - 1) // CW
    if c < cw * th:
        r = c // cw; k = (c % cw) * CW + tl.arange(0, CW); mk = k < tw
        z = tl.load(tmax_ptr + tb + r * tw + k, mask=mk, other=0)
        tl.store(cmax_ptr + cbase + c, tl.max(z, 0))


@triton.jit(do_not_specialize=['NE', 'ECAP', 'SCAP'])
def occ_kernel(NE, ei_ptr, ecnt_ptr, ECAP, sf_ptr, si_ptr, SCAP, vti_ptr, vtb_ptr, tmax_ptr, ca_ptr, cb_ptr, vis_ptr, vvb_ptr, cmax_ptr, vcb_ptr, PHASE: tl.constexpr, R: tl.constexpr, TS: tl.constexpr, KT: tl.constexpr,
               CW: tl.constexpr, KC: tl.constexpr, BLOCK: tl.constexpr):
    """per entry: occluder entries (slot with more than R rows) -> count A; other entries -> count B unless every tile they touch has a max z (after
    the occluder pass) below the slot's smallest corner depth (x (1 - 1e-12): the interpolated z of a covered pixel is not below it by more than a few
    ulps). Such an entry can neither lower the z-buffer nor hold the final minimum, so it is dropped from both passes (exact)."""
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = q < NE
    c = tl.load(ecnt_ptr + q, mask=m, other=0)
    s = tl.load(ei_ptr + 0 * ECAP + q, mask=m, other=0); y0 = tl.load(ei_ptr + 1 * ECAP + q, mask=m, other=0)
    bh = tl.load(si_ptr + 5 * SCAP + s, mask=m, other=0)
    v = tl.load(si_ptr + 1 * SCAP + s, mask=m, other=0).to(tl.int64)
    vb = tl.load(vvb_ptr + v, mask=m, other=-1)
    tt = tl.load(si_ptr + 0 * SCAP + s, mask=m, other=0).to(tl.int64) - tl.load(vti_ptr + v * 16 + 3, mask=m, other=0)
    seen = tl.load(vis_ptr + vb + tt, mask=m & (vb >= 0), other=0) != 0
    big = tl.where(vb >= 0, seen, bh > R)                                 # occluder set (any choice is exact; this one only decides the speed)
    if PHASE == 0:
        tl.store(ca_ptr + q, tl.where(m & big, c, 0), mask=m)
        return
    W = tl.load(vti_ptr + v * 16 + 0, mask=m, other=1); tb = tl.load(vtb_ptr + v, mask=m, other=0); tw = (W + TS - 1) // TS
    cb_ = tl.load(vcb_ptr + v, mask=m, other=0)
    zmin = tl.minimum(tl.load(sf_ptr + 6 * SCAP + s, mask=m, other=0.0), tl.minimum(tl.load(sf_ptr + 7 * SCAP + s, mask=m, other=0.0), tl.load(sf_ptr + 8 * SCAP + s, mask=m, other=0.0)))
    zmin = zmin * (1.0 - 1e-12)
    xlo = tl.full([BLOCK], 1 << 30, tl.int32); xhi = tl.full([BLOCK], -1, tl.int32); ylast = y0
    for r in tl.static_range(R):
        pk = tl.load(ei_ptr + (2 + r) * ECAP + q, mask=m, other=0)
        w = pk >> 16; x0 = pk & 0xFFFF
        xlo = tl.where(w > 0, tl.minimum(xlo, x0), xlo); xhi = tl.where(w > 0, tl.maximum(xhi, x0 + w - 1), xhi); ylast = tl.where(w > 0, y0 + r, ylast)
    tx0 = xlo // TS; tx1 = xhi // TS; ty0 = y0 // TS; ty1 = ylast // TS
    test = m & (~big) & (c > 0) & (ty1 - ty0 <= 1) & (zmin > 0) & (xhi >= xlo)
    zm = tl.zeros([BLOCK], tl.float64)
    fine = (tx1 - tx0) < KT
    # fine tiles (TS x TS) for narrow entries, coarse tiles (TS rows x CW tiles) for wide ones; wider than KC coarse tiles: not tested
    cw = (tw + CW - 1) // CW; cx0 = tx0 // CW; cx1 = tx1 // CW
    test = test & (fine | ((cx1 - cx0) < KC))
    for i in tl.static_range(KT):
        for j in tl.static_range(2):
            ok = test & fine & (ty0 + j <= ty1) & (tx0 + i <= tx1)
            t = tl.load(tmax_ptr + tb + (ty0 + j).to(tl.int64) * tw + (tx0 + i), mask=ok, other=0)
            zm = tl.maximum(zm, tl.where(ok, t.to(tl.float64, bitcast=True), 0.0))
    for i in tl.static_range(KC):
        for j in tl.static_range(2):
            ok = test & (~fine) & (ty0 + j <= ty1) & (cx0 + i <= cx1)
            t = tl.load(cmax_ptr + cb_ + (ty0 + j).to(tl.int64) * cw + (cx0 + i), mask=ok, other=0)
            zm = tl.maximum(zm, tl.where(ok, t.to(tl.float64, bitcast=True), 0.0))
    occ = test & (zmin > zm)
    tl.store(cb_ptr + q, tl.where(m & (~big) & (~occ), c, 0), mask=m)


@triton.jit
def vis_kernel(vti_ptr, vvb_ptr, tid_ptr, vis_ptr, BLOCK: tl.constexpr):
    """triangles that hold a pixel of view program_id(1) in this call -> vis (the occluders of the next call of the same view)."""
    v = tl.program_id(1); q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2); gtb = tl.load(vti_ptr + v * 16 + 3)
    vb = tl.load(vvb_ptr + v)
    if vb >= 0:
        mq = q < W * H
        gt = tl.load(tid_ptr + pb + q, mask=mq, other=2147483647)
        hit = mq & (gt < 2147483647)
        tl.store(vis_ptr + vb + (gt.to(tl.int64) - gtb), tl.full([BLOCK], 1, tl.int8), mask=hit)


@triton.jit
def init_kernel(vti_ptr, zs_ptr, zb_ptr, tid_ptr, vtf_ptr, rxo_ptr, rxy_ptr, BLOCK: tl.constexpr):
    """z-buffer / id init per view: cached views start from the cached z (ids from 'none'; the cached id is merged in shade).
    t2x3: also the per-view tables of the shade's ray coordinates rx[i] = ((i + 0.5) - cx) / fx (i = 0..W) and ry[j] = ((j + 0.5) - cy) / fy (j = 0..H)
    (the same fp64 operations _bary did per pixel; x + 0.5 + 1 = (x + 1) + 0.5 exactly)."""
    v = tl.program_id(1); q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    W = tl.load(vti_ptr + v * 16 + 0); H = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2)
    ro = tl.load(rxo_ptr + v)
    fx = tl.load(vtf_ptr + v * 8 + 0); fy = tl.load(vtf_ptr + v * 8 + 1); cx = tl.load(vtf_ptr + v * 8 + 2); cy = tl.load(vtf_ptr + v * 8 + 3)
    qf = q.to(tl.float64) + 0.5
    tl.store(rxy_ptr + ro + q, (qf - cx) / fx, mask=q <= W)
    tl.store(rxy_ptr + ro + W + 1 + q, (qf - cy) / fy, mask=q <= H)
    mg = tl.load(vti_ptr + v * 16 + 11); cpb = tl.load(vti_ptr + v * 16 + 9)
    mq = q < W * H
    z = tl.load(zs_ptr + cpb + q, mask=mq & (mg != 0), other=ZINF_C)
    tl.store(zb_ptr + pb + q, z, mask=mq); tl.store(tid_ptr + pb + q, tl.full([BLOCK], BIGTID_C, tl.int32), mask=mq)


# ----------------------------------------------------------------------------------------------------------------------------- shade
@triton.jit
def _wrapi(x0, tw):
    """t2x4: ((x0 % tw) + tw) % tw for x0 in [-tw, 2 tw) (used for x0 in [-1, tw])."""
    return tl.where(x0 < 0, x0 + tw, tl.where(x0 >= tw, x0 - tw, x0))


@triton.jit
def _bilin(buf_ptr, th, tw, to, u, v, wrap, m):
    x = u * tw.to(tl.float32) - 0.5; y = v * th.to(tl.float32) - 0.5
    x0f = tl.floor(x); y0f = tl.floor(y); ax = x - x0f; ay = y - y0f
    tw = tw.to(tl.int32); th = th.to(tl.int32)                           # t2x4: int32 addressing (texture levels < 2^31 texels, checked in add_scene)
    x0 = x0f.to(tl.int32); y0 = y0f.to(tl.int32)
    xa = tl.where(wrap, _wrapi(x0, tw), tl.minimum(tl.maximum(x0, 0), tw - 1)); xb = tl.where(wrap, _wrapi(x0 + 1, tw), tl.minimum(tl.maximum(x0 + 1, 0), tw - 1))
    ya = tl.where(wrap, _wrapi(y0, th), tl.minimum(tl.maximum(y0, 0), th - 1)); yb = tl.where(wrap, _wrapi(y0 + 1, th), tl.minimum(tl.maximum(y0 + 1, 0), th - 1))
    to = to.to(tl.int64)
    i00 = (to + (ya * tw + xa)) * 3; i01 = (to + (ya * tw + xb)) * 3; i10 = (to + (yb * tw + xa)) * 3; i11 = (to + (yb * tw + xb)) * 3
    r = ((tl.load(buf_ptr + i00, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i01, mask=m, other=0.0) * ax) * (1 - ay)
         + (tl.load(buf_ptr + i10, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i11, mask=m, other=0.0) * ax) * ay)
    g = ((tl.load(buf_ptr + i00 + 1, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i01 + 1, mask=m, other=0.0) * ax) * (1 - ay)
         + (tl.load(buf_ptr + i10 + 1, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i11 + 1, mask=m, other=0.0) * ax) * ay)
    b = ((tl.load(buf_ptr + i00 + 2, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i01 + 2, mask=m, other=0.0) * ax) * (1 - ay)
         + (tl.load(buf_ptr + i10 + 2, mask=m, other=0.0) * (1 - ax) + tl.load(buf_ptr + i11 + 2, mask=m, other=0.0) * ax) * ay)
    return r, g, b


@triton.jit
def _cube_st(x, y, z, face):
    sc = tl.where(face == 0, -z, tl.where(face == 1, z, tl.where(face == 5, -x, x)))
    tc = tl.where(face == 2, z, tl.where(face == 3, -z, -y))
    ma = tl.abs(tl.where(face < 2, x, tl.where(face < 4, y, z)))
    ma = tl.maximum(ma, 1e-20)
    return (tl.div_rn(sc, ma) + 1) * 0.5, (tl.div_rn(tc, ma) + 1) * 0.5


@triton.jit
def _log2(x, PREC: tl.constexpr):
    if PREC:
        return libdevice.log2(x)
    else:
        return tl.log2(x)


@triton.jit
def _sum3(a, b, c):
    return (a + b) + c


@triton.jit
def _fms(a, b, c, d, CROSSFMA: tl.constexpr):
    if CROSSFMA:
        return tl.fma(a, b, -(c * d))
    else:
        return a * b - c * d


@triton.jit
def _bary(qx, qy, fx, fy, cx, cy, nx, ny, nz, dpl, pax, pay, paz, e0x, e0y, e0z, e1x, e1y, e1z, d00, d01, d11, good, dens):
    rx = (qx - cx) / fx; ry = (qy - cy) / fy
    nr = _sum3(nx * rx, ny * ry, nz * 1.0)
    nr = tl.where(tl.abs(nr) < 1e-300, 1e-300, nr)
    k = dpl / nr
    e2x = rx * k - pax; e2y = ry * k - pay; e2z = 1.0 * k - paz
    d20 = _sum3(e2x * e0x, e2y * e0y, e2z * e0z); d21 = _sum3(e2x * e1x, e2y * e1y, e2z * e1z)
    w1 = tl.where(good, (d11 * d20 - d01 * d21) / dens, 1 / 3); w2 = tl.where(good, (d00 * d21 - d01 * d20) / dens, 1 / 3)
    return (1 - w1 - w2).to(tl.float32), w1.to(tl.float32), w2.to(tl.float32)


@triton.jit
def _bary2(rx, ry, nx, ny, nz, dpl, pax, pay, paz, e0x, e0y, e0z, e1x, e1y, e1z, d00, d01, d11, good, dens):
    """t2x3: _bary with rx = (qx - cx) / fx, ry = (qy - cy) / fy from the per-view tables (same values)."""
    nr = _sum3(nx * rx, ny * ry, nz * 1.0)
    nr = tl.where(tl.abs(nr) < 1e-300, 1e-300, nr)
    k = dpl / nr
    e2x = rx * k - pax; e2y = ry * k - pay; e2z = 1.0 * k - paz
    d20 = _sum3(e2x * e0x, e2y * e0y, e2z * e0z); d21 = _sum3(e2x * e1x, e2y * e1y, e2z * e1z)
    w1 = tl.where(good, (d11 * d20 - d01 * d21) / dens, 1 / 3); w2 = tl.where(good, (d00 * d21 - d01 * d20) / dens, 1 / 3)
    return (1 - w1 - w2).to(tl.float32), w1.to(tl.float32), w2.to(tl.float32)


@triton.jit
def _norm2(x, y, NORMFMA: tl.constexpr):
    if NORMFMA == 1:
        return tl.sqrt_rn(tl.fma(y, y, x * x))
    else:
        return tl.sqrt_rn(x * x + y * y)


@triton.jit(do_not_specialize=['LMAX'])
def shade_kernel(tid_ptr, zb_ptr, zs_ptr, ts_ptr, cs_ptr, V_ptr, vobj_ptr, Fg_ptr, ps_ptr, tw_ptr, vtf_ptr, vti_ptr,
                 rgba_ptr, mode_ptr, tex_ptr, uv_ptr, dir_ptr, slots_ptr, lw_ptr, lh_ptr, loff_ptr, nlev_ptr, buf_ptr, LMAX,
                 out_ptr, lcv_ptr, rxo_ptr, rxy_ptr, BLOCK: tl.constexpr, CROSSFMA: tl.constexpr, NORMFMA: tl.constexpr, PREC: tl.constexpr, MODE: tl.constexpr, NORMV: tl.constexpr):
    """per pixel of view v = program_id(1): t2hc.shade_kernel (clay per pixel), corners transformed on the fly; cached views: id merge with the cache
    and the cached colour where the cached triangle stays the winner. Writes the final id."""
    v = tl.program_id(1); pid = tl.program_id(0)
    Wv = tl.load(vti_ptr + v * 16 + 0); Hv = tl.load(vti_ptr + v * 16 + 1); pb = tl.load(vti_ptr + v * 16 + 2)
    gtb = tl.load(vti_ptr + v * 16 + 3); ab = tl.load(vti_ptr + v * 16 + 4); ftb = tl.load(vti_ptr + v * 16 + 5); pbase = tl.load(vti_ptr + v * 16 + 7)
    mg = tl.load(vti_ptr + v * 16 + 11); cpb = tl.load(vti_ptr + v * 16 + 9)
    fx = tl.load(vtf_ptr + v * 8 + 0); fy = tl.load(vtf_ptr + v * 8 + 1); cx = tl.load(vtf_ptr + v * 8 + 2); cy = tl.load(vtf_ptr + v * 8 + 3)
    q = pid * BLOCK + tl.arange(0, BLOCK)
    mq = q < Wv * Hv
    gt = tl.load(tid_ptr + pb + q, mask=mq, other=2147483647)
    usec = mq & (mg != 0)
    zf = tl.load(zb_ptr + pb + q, mask=usec, other=0); zc = tl.load(zs_ptr + cpb + q, mask=usec, other=1)
    tc = tl.load(ts_ptr + cpb + q, mask=usec, other=2147483647)
    same = usec & (zf == zc)
    gt = tl.where(same, tl.minimum(gt, tc), gt)
    cached = same & (gt == tc)
    tl.store(tid_ptr + pb + q, gt, mask=usec)
    hit = mq & (gt < 2147483647) & (~cached)
    gtc = tl.where(hit, gt, gtb).to(tl.int64)
    lt = gtc - gtb
    ga = lt + ab
    br = tl.load(rgba_ptr + ga * 4 + 0, mask=hit, other=0.0); bg = tl.load(rgba_ptr + ga * 4 + 1, mask=hit, other=0.0); bb = tl.load(rgba_ptr + ga * 4 + 2, mask=hit, other=0.0)
    md = tl.load(mode_ptr + ga, mask=hit, other=0)
    mt = hit & (md > 0)
    i0 = tl.load(Fg_ptr + (ftb + lt) * 3 + 0, mask=hit, other=0); i1 = tl.load(Fg_ptr + (ftb + lt) * 3 + 1, mask=hit, other=0); i2 = tl.load(Fg_ptr + (ftb + lt) * 3 + 2, mask=hit, other=0)
    C = tw_ptr + v * 16
    pax, pay, paz, _o0 = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, i0, hit)
    qbx, qby, qbz, _o1 = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, i1, hit)
    qcx, qcy, qcz, _o2 = _xfc(V_ptr, vobj_ptr, ps_ptr, pbase, C, i2, hit)
    e0x = qbx - pax; e0y = qby - pay; e0z = qbz - paz
    e1x = qcx - pax; e1y = qcy - pay; e1z = qcz - paz
    nx = _fms(e0y, e1z, e0z, e1y, CROSSFMA); ny = _fms(e0z, e1x, e0x, e1z, CROSSFMA); nz = _fms(e0x, e1y, e0y, e1x, CROSSFMA)
    if NORMV == 0:
        cnn = tl.sqrt((nx * nx + ny * ny) + nz * nz)
    else:
        cnn = tl.sqrt(tl.fma(nz, nz, tl.fma(ny, ny, nx * nx)))
    cnn = tl.maximum(cnn, 1e-12)
    cnx = nx / cnn; cny = ny / cnn; cnz = nz / cnn
    if MODE == 0:
        cdd = (cnx.to(tl.float32) * tl.load(lcv_ptr + 0).to(tl.float32) + cny.to(tl.float32) * tl.load(lcv_ptr + 1).to(tl.float32)) + cnz.to(tl.float32) * tl.load(lcv_ptr + 2).to(tl.float32)
        clp = 0.3 + 0.7 * tl.abs(cdd)
    else:
        cdd = (cnx * tl.load(lcv_ptr + 4) + cny * tl.load(lcv_ptr + 5)) + cnz * tl.load(lcv_ptr + 6)
        clp = 0.3 + 0.7 * tl.abs(cdd).to(tl.float32)
    dpl = _sum3(nx * pax, ny * pay, nz * paz)
    ro = tl.load(rxo_ptr + v); qx_ = (q % Wv).to(tl.int64); qy_ = (q // Wv).to(tl.int64)
    rx0 = tl.load(rxy_ptr + ro + qx_, mask=hit, other=0.0); rx1 = tl.load(rxy_ptr + ro + qx_ + 1, mask=hit, other=0.0)
    ry0 = tl.load(rxy_ptr + ro + Wv + 1 + qy_, mask=hit, other=0.0); ry1 = tl.load(rxy_ptr + ro + Wv + 2 + qy_, mask=hit, other=0.0)
    d00 = _sum3(e0x * e0x, e0y * e0y, e0z * e0z); d01 = _sum3(e0x * e1x, e0y * e1y, e0z * e1z); d11 = _sum3(e1x * e1x, e1y * e1y, e1z * e1z)
    den = d00 * d11 - d01 * d01
    good = den > 1e-300
    dens = tl.where(good, den, 1.0)
    a0, a1, a2 = _bary2(rx0, ry0, nx, ny, nz, dpl, pax, pay, paz, e0x, e0y, e0z, e1x, e1y, e1z, d00, d01, d11, good, dens)
    a0 = tl.minimum(tl.maximum(a0, 0.0), 1.0); a1 = tl.minimum(tl.maximum(a1, 0.0), 1.0); a2 = tl.minimum(tl.maximum(a2, 0.0), 1.0)
    sw = tl.maximum(_sum3(a0, a1, a2), 1e-12)
    a0 = tl.div_rn(a0, sw); a1 = tl.div_rn(a1, sw); a2 = tl.div_rn(a2, sw)
    b0, b1, b2 = _bary2(rx1, ry0, nx, ny, nz, dpl, pax, pay, paz, e0x, e0y, e0z, e1x, e1y, e1z, d00, d01, d11, good, dens)
    c0, c1, c2 = _bary2(rx0, ry1, nx, ny, nz, dpl, pax, pay, paz, e0x, e0y, e0z, e1x, e1y, e1z, d00, d01, d11, good, dens)
    tx = tl.maximum(tl.load(tex_ptr + ga, mask=mt, other=0), 0)
    m2 = mt & (md == 2)
    u0 = tl.load(uv_ptr + ga * 6 + 0, mask=mt, other=0.0); w0_ = tl.load(uv_ptr + ga * 6 + 1, mask=mt, other=0.0)
    u1 = tl.load(uv_ptr + ga * 6 + 2, mask=mt, other=0.0); w1_ = tl.load(uv_ptr + ga * 6 + 3, mask=mt, other=0.0)
    u2 = tl.load(uv_ptr + ga * 6 + 4, mask=mt, other=0.0); w2_ = tl.load(uv_ptr + ga * 6 + 5, mask=mt, other=0.0)
    uv0u = _sum3(a0 * u0, a1 * u1, a2 * u2); uv0v = _sum3(a0 * w0_, a1 * w1_, a2 * w2_)
    uvxu = _sum3(b0 * u0, b1 * u1, b2 * u2); uvxv = _sum3(b0 * w0_, b1 * w1_, b2 * w2_)
    uvyu = _sum3(c0 * u0, c1 * u1, c2 * u2); uvyv = _sum3(c0 * w0_, c1 * w1_, c2 * w2_)
    slot = tl.load(slots_ptr + tx * 6 + 0, mask=mt, other=0)
    dx0 = tl.load(dir_ptr + ga * 9 + 0, mask=m2, other=0.0); dy0 = tl.load(dir_ptr + ga * 9 + 1, mask=m2, other=0.0); dz0 = tl.load(dir_ptr + ga * 9 + 2, mask=m2, other=0.0)
    dx1 = tl.load(dir_ptr + ga * 9 + 3, mask=m2, other=0.0); dy1 = tl.load(dir_ptr + ga * 9 + 4, mask=m2, other=0.0); dz1 = tl.load(dir_ptr + ga * 9 + 5, mask=m2, other=0.0)
    dx2 = tl.load(dir_ptr + ga * 9 + 6, mask=m2, other=0.0); dy2 = tl.load(dir_ptr + ga * 9 + 7, mask=m2, other=0.0); dz2 = tl.load(dir_ptr + ga * 9 + 8, mask=m2, other=0.0)
    gx = _sum3(a0 * dx0, a1 * dx1, a2 * dx2); gy = _sum3(a0 * dy0, a1 * dy1, a2 * dy2); gz = _sum3(a0 * dz0, a1 * dz1, a2 * dz2)
    agx = tl.abs(gx); agy = tl.abs(gy); agz = tl.abs(gz)
    am = tl.where(agx >= agy, tl.where(agx >= agz, 0, 2), tl.where(agy >= agz, 1, 2))
    gsel = tl.where(am == 0, gx, tl.where(am == 1, gy, gz))
    face = am * 2 + (gsel < 0).to(tl.int32)
    s0, t0 = _cube_st(gx, gy, gz, face)
    hx = _sum3(b0 * dx0, b1 * dx1, b2 * dx2); hy = _sum3(b0 * dy0, b1 * dy1, b2 * dy2); hz = _sum3(b0 * dz0, b1 * dz1, b2 * dz2)
    sx, tx_ = _cube_st(hx, hy, hz, face)
    kx = _sum3(c0 * dx0, c1 * dx1, c2 * dx2); ky = _sum3(c0 * dy0, c1 * dy1, c2 * dy2); kz = _sum3(c0 * dz0, c1 * dz1, c2 * dz2)
    sy, ty_ = _cube_st(kx, ky, kz, face)
    uv0u = tl.where(m2, s0, uv0u); uv0v = tl.where(m2, t0, uv0v); uvxu = tl.where(m2, sx, uvxu); uvxv = tl.where(m2, tx_, uvxv)
    uvyu = tl.where(m2, sy, uvyu); uvyv = tl.where(m2, ty_, uvyv)
    slot = tl.where(m2, tl.load(slots_ptr + tx * 6 + face, mask=m2, other=0), slot)
    whw = tl.load(lw_ptr + slot * LMAX, mask=mt, other=1).to(tl.float32); whh = tl.load(lh_ptr + slot * LMAX, mask=mt, other=1).to(tl.float32)
    rho = tl.maximum(_norm2((uvxu - uv0u) * whw, (uvxv - uv0v) * whh, NORMFMA), _norm2((uvyu - uv0u) * whw, (uvyv - uv0v) * whh, NORMFMA))
    rho = tl.where(rho != rho, 1.0, tl.where(rho == float("inf"), 1e6, rho))
    lod = _log2(tl.maximum(rho, 1.0), PREC) + 0.0
    nl = tl.load(nlev_ptr + slot, mask=mt, other=1)
    lod = tl.minimum(tl.maximum(lod, 0.0), (nl - 1).to(tl.float32))
    l0 = tl.floor(lod).to(tl.int64); l1 = tl.minimum(l0 + 1, nl - 1); fr = lod - l0.to(tl.float32)
    wrap = ~m2
    u = tl.where(wrap, uv0u - tl.floor(uv0u), tl.minimum(tl.maximum(uv0u, 0.0), 1.0))
    vv = tl.where(wrap, uv0v - tl.floor(uv0v), tl.minimum(tl.maximum(uv0v, 0.0), 1.0))
    th0 = tl.load(lh_ptr + slot * LMAX + l0, mask=mt, other=1); tw0 = tl.load(lw_ptr + slot * LMAX + l0, mask=mt, other=1); to0 = tl.load(loff_ptr + slot * LMAX + l0, mask=mt, other=0)
    th1 = tl.load(lh_ptr + slot * LMAX + l1, mask=mt, other=1); tw1 = tl.load(lw_ptr + slot * LMAX + l1, mask=mt, other=1); to1 = tl.load(loff_ptr + slot * LMAX + l1, mask=mt, other=0)
    r0, g0, k0 = _bilin(buf_ptr, th0, tw0, to0, u, vv, wrap, mt)
    r1, g1, k1 = _bilin(buf_ptr, th1, tw1, to1, u, vv, wrap, mt & (fr != 0))      # t2x3: fr == 0 -> r0 * 1 + r1 * 0 = r0 exactly (texels finite, >= 0)
    cr = r0 * (1 - fr) + r1 * fr; cg = g0 * (1 - fr) + g1 * fr; cb = k0 * (1 - fr) + k1 * fr
    br = tl.where(mt, cr * br, br); bg = tl.where(mt, cg * bg, bg); bb = tl.where(mt, cb * bb, bb)
    cl = clp
    br = tl.where(hit, br, 0.0); bg = tl.where(hit, bg, 0.0); bb = tl.where(hit, bb, 0.0)
    cl = tl.where(hit, cl, 0.3)
    if MODE == 0:
        orr = tl.minimum(tl.maximum(br * cl, 0.0), 1.0) * 255.0 + 0.5
        og = tl.minimum(tl.maximum(bg * cl, 0.0), 1.0) * 255.0 + 0.5
        ob = tl.minimum(tl.maximum(bb * cl, 0.0), 1.0) * 255.0 + 0.5
    else:
        orr = tl.minimum((tl.minimum(tl.maximum(br, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8).to(tl.float32) * cl, 255.0) + 0.5
        og = tl.minimum((tl.minimum(tl.maximum(bg, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8).to(tl.float32) * cl, 255.0) + 0.5
        ob = tl.minimum((tl.minimum(tl.maximum(bb, 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8).to(tl.float32) * cl, 255.0) + 0.5
    o8r = orr.to(tl.uint8); o8g = og.to(tl.uint8); o8b = ob.to(tl.uint8)
    co = (cpb + q) * 3
    o8r = tl.where(cached, tl.load(cs_ptr + co + 0, mask=cached, other=0), o8r)
    o8g = tl.where(cached, tl.load(cs_ptr + co + 1, mask=cached, other=0), o8g)
    o8b = tl.where(cached, tl.load(cs_ptr + co + 2, mask=cached, other=0), o8b)
    o = (pb + q) * 3
    tl.store(out_ptr + o + 0, o8r, mask=mq); tl.store(out_ptr + o + 1, o8g, mask=mq); tl.store(out_ptr + o + 2, o8b, mask=mq)


# ----------------------------------------------------------------------------------------------------------------------------- driver
f64, f32 = torch.float64, torch.float32


class _Track:
    """per view slot (cache key): host state of the static cache."""
    def __init__(self, idx, nent):
        self.idx = idx; self.nent = nent; self.ucnt = np.zeros(nent, np.int64); self.tw_ucnt = 0; self.calls = 0
        self.cached = False; self.S = np.zeros(nent, bool); self.since = 10 ** 9; self.cam = None; self.rebuilds = 0; self.invalid = 0
        self.cpix = None       # cache pixel base (in Registry cache buffers)


class Registry:
    """static per-scene GPU data (as t2hc.Registry) + the static caches."""

    def __init__(self, dev="cuda"):
        self.dev = dev; self.scenes = []; self._parts = dict(rgba=[], mode=[], tex=[], uv=[], dir=[], ex=[], slots=[], lw=[], lh=[], loff=[], nlev=[], buf=[])
        self.ntri = 0; self.ntex = 0; self.nslot = 0; self.nbuf = 0; self.LMAX = 1; self._layouts = {}; self.g = None; self.nvert = 0
        self.L32 = torch.as_tensor(LIGHT_CV, device=dev, dtype=f32); self.L64 = torch.as_tensor(LIGHT_CV, device=dev, dtype=f64)
        lcv = np.zeros(8); lcv[0:3] = np.float32(LIGHT_CV); lcv[4:7] = LIGHT_CV
        self.LCV = torch.as_tensor(lcv, device=dev, dtype=f64)
        self.R = 4; self.BR = int(os.environ.get("T2X_BLOCK", "128")); self.NPF = int(os.environ.get("T2X_NPROG", "32")); self.setw = int(os.environ.get("T2X_SETW", "2"))
        self.shb = int(os.environ.get("T2X_SHB", "128")); self.shw = int(os.environ.get("T2X_SHW", "4"))
        self.use_cache = os.environ.get("T2X_CACHE", "1") == "1"; self.pass1_cull = True
        self.bigp = int(os.environ.get("T2X_BIGP", "16")); self.occ = os.environ.get("T2X_OCC", "0") == "1"
        self.setp = int(os.environ.get("T2X_SETP", "16")); self.cocc = os.environ.get("T2X_COCC", "1") == "1"; self.cocc_t = int(os.environ.get("T2X_COCCT", "300000"))
        self.big3 = os.environ.get("T2X_BIG3", "1") == "1"; self.kmax = int(os.environ.get("T2X_KMAX", "4")); self.big2 = os.environ.get("T2X_BIG2", "0") == "1"; self.b2g = int(os.environ.get("T2X_B2G", "16")); self.b2b = int(os.environ.get("T2X_B2B", "64")); self.b2p = int(os.environ.get("T2X_B2P", "16"))
        self.rmax = int(os.environ.get("T2X_RMAX", "48")); self.p1test = os.environ.get("T2X_P1TEST", "0") == "1"
        self.occrow = int(os.environ.get("T2X_OCCROW", "1")); self.occmin = float(os.environ.get("T2X_OCCMIN", "0.15"))
        self.m_inc = int(os.environ.get("T2X_MINC", "4")); self.m_promo = int(os.environ.get("T2X_MPROMO", "16")); self.m_cam = int(os.environ.get("T2X_MCAM", "1"))
        self.normv = int(os.environ.get("T2HC_NORMV", "0"))
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count if str(dev).startswith("cuda") else 4
        self.xf_ok = {}; self.fallback = None
        self.SCAP = 1 << 16; self.ECAP = 1 << 16; self.BCAP = 1 << 14; self._bufs = None
        self.tracks = {}; self.RB = 0; self.maxent = 0
        self._kwc = {}
        self.cz = None; self.ct = None; self.cc = None; self.cpix_used = 0
        self.stat = {}; self.keep_stat = os.environ.get("T2X_STAT", "0") == "1"
        self.counts = dict(calls=0, redo_invalid=0, redo_overflow=0, rebuild_views=0)
        self.vis = torch.zeros(1, dtype=torch.int8, device=dev); self.vis_used = 0; self._vvb = None; self._vvb_any = False; self._vclear = []
        self.cvis = torch.zeros(1 << 16, dtype=torch.int8, device=dev); self.cvis_used = 0       # chunk records (t2x3)
        self.tvis = torch.zeros(1 << 20, dtype=torch.int8, device=dev); self.tvis_used = 0       # triangle records (t2x3)
        self._pin = None; self._vcv_dev = (None, None)

    # ------------------------------------------------------------------ scenes (as t2hc)
    def add_scene(self, pk, tp, exempt=None):
        dev = self.dev; T = int(pk["F"].shape[0])
        sc = dict(V=pk["V"].to(dev).to(f64), vobj=pk["vobj"].to(dev), F=pk["F"].to(dev).long(), near=float(pk["near"]), T=T, Nv=int(pk["V"].shape[0]),
                  abase=self.ntri, nent=int(pk.get("nent", 0)), vstart=self.nvert, pk=pk, tp=tp, exempt=exempt)
        if sc["nent"] == 0: sc["nent"] = int(sc["vobj"].max()) + 1
        P = self._parts
        P["rgba"].append(tp["rgba"].to(dev).float().reshape(T, 4)); P["mode"].append(tp["mode"].to(dev).int().reshape(T))
        tx = tp["tex"].to(dev).long().reshape(T); P["tex"].append(torch.where(tx >= 0, tx + self.ntex, tx).int())
        P["uv"].append(tp["uv"].to(dev).float().reshape(T, 6)); P["dir"].append(tp["dir"].to(dev).float().reshape(T, 9))
        ex = torch.zeros(T, dtype=torch.int8, device=dev) if exempt is None else exempt.to(dev).reshape(T).to(torch.int8)
        P["ex"].append(ex)
        P["slots"].append(tp["slots"].to(dev).long() + self.nslot)
        P["lw"].append(tp["lw"].to(dev).long()); P["lh"].append(tp["lh"].to(dev).long()); P["loff"].append(tp["loff"].to(dev).long() + self.nbuf)
        P["nlev"].append(tp["nlev"].to(dev).long()); P["buf"].append(tp["buf"].to(dev).float().contiguous())
        self.LMAX = max(self.LMAX, int(tp["lw"].shape[1]))
        assert tp["lw"].numel() == 0 or int((tp["lw"].long() * tp["lh"].long()).max()) < 2 ** 31, "t2x4: texture level with >= 2^31 texels (int32 addressing)"
        sc["fbase"] = self.ntri                                    # triangle base in the global Fg (same order as attributes)
        self.nvert += sc["Nv"]
        self.ntri += T; self.ntex += int(tp["slots"].shape[0]); self.nslot += int(tp["lw"].shape[0]); self.nbuf += int(tp["buf"].shape[0])
        NC = (T + CH - 1) // CH; Fp = sc["F"]; vo = sc["vobj"].long()
        Pc = sc["V"][Fp]
        eo = vo[Fp]; e0 = eo[:, 0]; same_t = (eo == e0[:, None]).all(1)
        pad = NC * CH - T
        e_p = torch.cat([e0, e0[-1:].expand(pad)]) if pad else e0; s_p = torch.cat([same_t, same_t[-1:].expand(pad)]) if pad else same_t
        P_p = torch.cat([Pc, Pc[-1:].expand(pad, 3, 3)]) if pad else Pc
        e_c = e_p.view(NC, CH); ok_c = s_p.view(NC, CH).all(1) & (e_c == e_c[:, :1]).all(1)
        pts = P_p.view(NC, CH * 3, 3); lo = pts.min(1).values; hi = pts.max(1).values; cen = 0.5 * (lo + hi)
        rad = (pts - cen[:, None]).norm(dim=2).max(1).values
        sc["chunk"] = dict(NC=NC, ent=torch.where(ok_c, e_c[:, 0], torch.full_like(e_c[:, 0], -1)).contiguous(), c=cen.contiguous(), r=rad.contiguous())
        self.maxent = max(self.maxent, sc["nent"])
        self.scenes.append(sc); self.g = None
        return len(self.scenes) - 1

    def _kwk(self, name):
        """t2x4: launch options of one kernel: KW plus maxnreg from T2X4_MR_<name> (0 / unset = none)."""
        c = self._kwc.get(name)
        if c is None:
            mr = int(os.environ.get("T2X4_MR_" + name, str(MR_DEF.get(name, 0)))); c = dict(KW, maxnreg=mr) if mr > 0 else KW; self._kwc[name] = c
        return c

    def _glob(self):
        if self.g is None:
            P = self._parts; L = self.LMAX
            pad = lambda x: torch.cat([x, x[:, -1:].expand(-1, L - x.shape[1])], 1) if x.shape[1] < L else x
            cat = lambda xs: xs[0].contiguous() if len(xs) == 1 else torch.cat(xs).contiguous()
            self.g = dict(rgba=torch.cat(P["rgba"]).contiguous(), mode=torch.cat(P["mode"]).contiguous(), tex=torch.cat(P["tex"]).contiguous(),
                          uv=torch.cat(P["uv"]).contiguous(), dir=torch.cat(P["dir"]).contiguous(), ex=torch.cat(P["ex"]).contiguous(),
                          slots=torch.cat(P["slots"]).contiguous(), lw=torch.cat([pad(x) for x in P["lw"]]).contiguous(),
                          lh=torch.cat([pad(x) for x in P["lh"]]).contiguous(), loff=torch.cat([pad(x) for x in P["loff"]]).contiguous(),
                          nlev=torch.cat(P["nlev"]).contiguous(), buf=cat(P["buf"]),
                          V=cat([sc["V"] for sc in self.scenes]), vobj=cat([sc["vobj"].long() for sc in self.scenes]),
                          Fg=cat([(sc["F"] + sc["vstart"]).contiguous() for sc in self.scenes]),
                          cent=cat([sc["chunk"]["ent"] for sc in self.scenes]), cc=cat([sc["chunk"]["c"] for sc in self.scenes]), cr=cat([sc["chunk"]["r"] for sc in self.scenes]))
            cb = 0
            for sc in self.scenes: sc["cbase"] = cb; cb += sc["chunk"]["NC"]
        return self.g

    def _layout(self, key):
        """key = tuple of (sid, H, W) per view -> chunk item list (view, chunk), static per-view ints."""
        lay = self._layouts.get(key)
        if lay is not None: return lay
        g = self._glob(); dev = self.dev; civ, cic = [], []; gtb = 0; pb = 0; st = []; tbs = []; ntile = 0; maxtile = 1; cbs = []; nctile = 0; maxct = 1
        for v, (sid, H, W) in enumerate(key):
            sc = self.scenes[sid]; NC = sc["chunk"]["NC"]
            civ.append(np.full(NC, v, np.int32)); cic.append(np.arange(NC, dtype=np.int32))
            st.append([W, H, pb, gtb, sc["abase"], sc["fbase"], sc["T"], sc["cbase"], NC, sc["nent"]]); gtb += sc["T"]; pb += H * W
            ntl = ((W + 7) // 8) * ((H + 7) // 8); tbs.append(ntile); ntile += ntl; maxtile = max(maxtile, ntl)
            nct = (((W + 7) // 8 + 15) // 16) * ((H + 7) // 8); cbs.append(nctile); nctile += nct; maxct = max(maxct, nct)
        # max-z pyramid (t2x3): level L = tiles of 8 << L px, up to the first level with <= 2 x 2 tiles; offsets per (view, level), -1 = no level
        hoff = np.full((len(key), NLM), -1, np.int64); hmax = [0] * NLM; hn = 0
        for v, (sid, H, W) in enumerate(key):
            for L in range(NLM):
                sz = 8 << L; tw = (W + sz - 1) // sz; th = (H + sz - 1) // sz
                hoff[v, L] = hn; hn += tw * th; hmax[L] = max(hmax[L], tw * th)
                if tw <= 2 and th <= 2: break
        nlev = max(L for L in range(NLM) if hmax[L] > 0) + 1
        soff = np.full((len(key), NLM), -1, np.int64); skn = 1
        for v, (sid, H, W) in enumerate(key):
            tw = (W + 7) // 8; th = (H + 7) // 8; soff[v, 0] = hoff[v, 0]
            K = 1
            while (1 << K) <= tw and K < NLM:
                soff[v, K] = hn; hn += tw * th; K += 1
            skn = max(skn, K)
        lay = dict(civ=torch.tensor(np.concatenate(civ), device=dev), cic=torch.tensor(np.concatenate(cic), device=dev), NI=int(sum(len(x) for x in civ)),
                   hoff=torch.tensor(hoff, device=dev), HN=hn, hmax=hmax, HNL=nlev, soff=torch.tensor(soff, device=dev), SKN=skn, TH=max((H + 7) // 8 for _, H, W in key),
                   rxo=torch.tensor(np.cumsum([0] + [W + H + 2 for _, H, W in key])[:-1], dtype=torch.int64, device=dev), RXN=int(sum(W + H + 2 for _, H, W in key)), WMAX=max(W for _, H, W in key), TWB=triton.next_power_of_2(max((W + 7) // 8 for _, H, W in key)),
                   st=st, NT=gtb, NPIX=pb, maxhw=max(H * W for _, H, W in key), vtb=torch.tensor(tbs, dtype=torch.int64, device=dev), NTILE=ntile, maxtile=maxtile, vcb=torch.tensor(cbs, dtype=torch.int64, device=dev), NCT=nctile, maxct=maxct)
        self._layouts[key] = lay
        return lay

    def _vc_torch(self, sid, poses, Twc):
        sc = self.scenes[sid]; P = poses.to(f64)[sc["vobj"]]
        Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], sc["V"]) + P[:, :3, 3]
        Twc = Twc.to(f64); Rwc, twc = Twc[:3, :3], Twc[:3, 3]
        return (Vw - twc) @ Rwc

    def _check_xf(self, v):
        sid = v["sid"]; sc = self.scenes[sid]; g = self._glob()
        ref = self._vc_torch(sid, v["poses"], v["Twc"])
        PS = v["poses"].to(f64).reshape(-1, 16).contiguous(); TW = v["Twc"].to(f64).reshape(16).contiguous()
        out = torch.empty_like(ref)
        xfcheck_kernel[(triton.cdiv(sc["Nv"], 256),)](g["V"], g["vobj"], PS, TW, out, sc["vstart"], sc["Nv"], BLOCK=256, **self._kwk("xfcheck"))
        ok = bool(torch.equal(out, ref)); self.xf_ok[sid] = ok
        if not ok:
            raise RuntimeError(f"Triton on-the-fly vertex transform diverged from PyTorch on scene {sid}; fall back to torchgraphics.pure_torch.")

    # ------------------------------------------------------------------ buffers
    def _alloc(self):
        dev = self.dev
        self._bufs = dict(sf=torch.empty((11, self.SCAP), dtype=f64, device=dev), si=torch.empty((6, self.SCAP), dtype=torch.int32, device=dev),
                          ei=torch.empty((2 + self.R, self.ECAP), dtype=torch.int32, device=dev), ecnt=torch.empty(self.ECAP, dtype=torch.int32, device=dev),
                          big=torch.empty(self.BCAP, dtype=torch.int32, device=dev), flag=torch.empty(self.ECAP, dtype=torch.int8, device=dev),
                          ca=torch.empty(self.ECAP, dtype=torch.int32, device=dev), cb=torch.empty(self.ECAP, dtype=torch.int32, device=dev))

    def _track_bufs(self, need_slots):
        """per track slot: previous poses + camera (16 * (maxent + 1) doubles), cached poses + camera, static mask (maxent)."""
        RB = 16 * (self.maxent + 1)
        if self.RB != RB or self.prev.shape[0] < need_slots * RB:
            n = max(need_slots, 4) * 2; dev = self.dev
            prev = torch.full((n * RB,), float("nan"), dtype=f64, device=dev); cp = torch.full((n * RB,), float("nan"), dtype=f64, device=dev)
            sm = torch.zeros(n * self.maxent + 1, dtype=torch.int8, device=dev)
            if self.RB == RB and self.RB:
                prev[:self.prev.numel()] = self.prev; cp[:self.cpose.numel()] = self.cpose; sm[:self.sm.numel()] = self.sm
            if self.RB != RB:
                for tr in self.tracks.values(): tr.cached = False
            self.prev, self.cpose, self.sm, self.RB = prev, cp, sm, RB

    def _cache_bufs(self, npix):
        dev = self.dev
        if self.cz is None or self.cz.numel() < npix:
            n = max(npix, 1 << 16) * 2
            cz = torch.full((n,), ZINF_BITS, dtype=torch.int64, device=dev); ct = torch.full((n,), BIGTID, dtype=torch.int32, device=dev); cc = torch.zeros(n * 3, dtype=torch.uint8, device=dev)
            if self.cz is not None:
                cz[:self.cz.numel()] = self.cz; ct[:self.ct.numel()] = self.ct; cc[:self.cc.numel()] = self.cc
            self.cz, self.ct, self.cc = cz, ct, cc

    # ------------------------------------------------------------------ core
    def _core(self, views, lay, vti_rows, PS, TW, vtf, mode, crossfma, normfma, want_check, vcv=None, vtv=None):
        """setup of one render pass over views with the given per-view table. vcv (t2x3): per-view chunk-record base (-1 none) or None (no occlusion):
        list A (setup, raster pass 0), max-z pyramid, occlusion test of list B, setup of the survivors.
        -> (ns, ne, nb, ne_done), res (host numpy: counters + check flags), vti, zb, tid  (ne_done = entries already rasterised in pass 0), or None counts on overflow."""
        g = self._glob(); dev = self.dev; R = self.R
        if self._bufs is None: self._alloc()
        B = self._bufs; nv = len(views); NI = lay["NI"]
        nres = 8 + sum(r[14] + 2 for r in vti_rows)
        # t2x3: one host -> device copy (pinned staging) for the view table, the chunk / triangle record bases and the counters
        rz = np.zeros(nres + (nres & 1), np.int32); rz[4] = self.BCAP    # res[0..3] = slots, entries, big, list-A counters; res[4] = BCAP; res[5] list B, res[6] list B', res[7] huge list
        parts = [np.array(vti_rows, dtype=np.int64).ravel()]
        if vcv is not None: parts += [np.asarray(vcv[0], np.int64), np.asarray(vcv[1], np.int64)]
        parts.append(rz.view(np.int64)); hb = np.concatenate(parts); n_ = hb.size
        if self._pin is None or self._pin.numel() < n_: self._pin = torch.empty(max(2 * n_, 4096), dtype=torch.int64).pin_memory()
        self._pin[:n_].numpy()[:] = hb
        dv = self._pin[:n_].to(dev, non_blocking=True)
        vti = dv[:nv * 16]; o = nv * 16
        if vcv is not None: vcv, vtv = dv[o:o + nv], dv[o + nv:o + 2 * nv]; o += 2 * nv
        res = dv[o:].view(torch.int32)[:nres]; ctr = res
        if want_check:
            check_kernel[(triton.cdiv(self.maxent + 1, 16), nv)](PS, TW, vti, self.prev, self.cpose, self.sm, res, RB=self.RB, BLOCK=256, **self._kwk("check"))
        occ = vcv is not None; NSP = self.nsm * self.setp
        clv = torch.empty((3 if occ else 1) * NI, dtype=torch.int32, device=dev); clc = torch.empty_like(clv)
        if occ:
            cull3_kernel[(triton.cdiv(NI, 256),)](lay["civ"], lay["cic"], NI, vti, g["cent"], g["cc"], g["cr"], PS, TW, vtf, self.sm, vcv, self.cvis, clv, clc, ctr, BLOCK=256, **self._kwk("cull3"))
        else:
            cull_kernel[(triton.cdiv(NI, 256),)](lay["civ"], lay["cic"], NI, vti, g["cent"], g["cc"], g["cr"], PS, TW, vtf, self.sm, clv, clc, ctr, BLOCK=256, **self._kwk("cull"))
        setup_kernel[(min(NI, NSP),)](clv, clc, res[3:4], NSP, ctr, g["V"], g["vobj"], g["Fg"], g["ex"], PS, TW, vtf, vti, self.sm,
                            B["sf"], B["si"], self.SCAP, B["ei"], B["ecnt"], self.ECAP, B["big"], self.BCAP, R=R, BLOCK=CH, num_warps=self.setw, **self._kwk("setup"))
        NPB = self.nsm * self.bigp
        slotent_kernel[(self.nsm * 4,)](ctr, B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, B["big"], self.BCAP, 0, self.nsm * 4, R=R, BLOCK=128, **self._kwk("slotent"))
        self._big(ctr, vtf, 0, 0)
        rh = res.cpu().numpy()                                      # host sync 1: counters (+ check flags)
        ns, ne, nb = int(rh[0]), int(rh[1]), int(rh[2])
        if ns > self.SCAP or ne > self.ECAP or nb > self.BCAP:
            self._grow(ns, ne, nb); return None, rh, vti, None, None
        zb = torch.empty((lay["NPIX"],), dtype=torch.int64, device=dev); tid = torch.empty((lay["NPIX"],), dtype=torch.int32, device=dev)
        cz = self.cz if self.cz is not None else zb
        self._rxy = torch.empty(lay["RXN"], dtype=f64, device=dev)
        init_kernel[(triton.cdiv(lay["maxhw"], 1024), nv)](vti, cz, zb, tid, vtf, lay["rxo"], self._rxy, BLOCK=1024, **self._kwk("init"))
        done = None
        if occ:
            NPROG = self.nsm * self.NPF; neA = ne
            ca = B["ca"]; cb = B["cb"]
            flag = B["flag"][:ne]; flag.zero_()
            hz = None
            if neA > 0:                                             # occluders = list-A entries whose triangle was visible last call: pass 0 first
                cls_kernel[(triton.cdiv(neA, 256),)](neA, B["ei"], B["ecnt"], self.ECAP, B["si"], self.SCAP, vti, vtv, self.tvis, ca, BLOCK=256, **self._kwk("cls"))
                preA = torch.cumsum(ca[:neA], 0, dtype=torch.int32)
                nit = max(1, int(math.ceil(math.log2(neA + 1))) + 1)
                self._raster(preA, ca, neA, vti, zb, tid, flag, 0, lay)
                hz = torch.empty(lay["HN"], dtype=torch.int64, device=dev)
                self._hz(vti, lay, zb, hz, nv)
            if int(rh[5]) > 0:
                if neA > 0 and self._occrow_on(lay):
                    occrow_kernel[(triton.cdiv(NI, 128),)](clv, clc, ctr, NI, vti, g["cent"], g["cc"], g["cr"], PS, TW, vtf, lay["soff"], hz, NLM=NLM, TS=8, RMAX=self.rmax, BLOCK=128, **self._kwk("occrow"))
                    setup_kernel[(min(NI, NSP),)](clv[2 * NI:], clc[2 * NI:], res[6:7], NSP, ctr, g["V"], g["vobj"], g["Fg"], g["ex"], PS, TW, vtf, vti, self.sm,
                                        B["sf"], B["si"], self.SCAP, B["ei"], B["ecnt"], self.ECAP, B["big"], self.BCAP, R=R, BLOCK=CH, num_warps=self.setw, **self._kwk("setup"))
                else:
                    setup_kernel[(min(NI, NSP),)](clv[NI:], clc[NI:], res[5:6], NSP, ctr, g["V"], g["vobj"], g["Fg"], g["ex"], PS, TW, vtf, vti, self.sm,
                                        B["sf"], B["si"], self.SCAP, B["ei"], B["ecnt"], self.ECAP, B["big"], self.BCAP, R=R, BLOCK=CH, num_warps=self.setw, **self._kwk("setup"))
                slotent_kernel[(self.nsm * 4,)](ctr, B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, B["big"], self.BCAP, ns, self.nsm * 4, R=R, BLOCK=128, **self._kwk("slotent"))
                self._big(ctr, vtf, nb, int(rh[7]))
                rh2 = res[:8].cpu().numpy(); rh[:8] = rh2           # host sync 2
                ns, ne, nb = int(rh[0]), int(rh[1]), int(rh[2])
                if ns > self.SCAP or ne > self.ECAP or nb > self.BCAP:
                    self._grow(ns, ne, nb); return None, rh, vti, None, None
                if ne > neA: B["flag"][neA:ne].zero_()
            if self.keep_stat: self.stat.update(listA=int(rh[3]), listB=int(rh[5]), listB_kept=int(rh[6]), entries_A=neA)
            if neA > 0 and int(rh[5]) > 0 and lay.get("occ_skip", 0) == 0: lay["occ_frac"] = 1.0 - int(rh[6]) / int(rh[5])
            if ne > neA: ca[neA:ne].zero_()
            if hz is not None and ne > 0:                           # entry-level test of all non-occluder entries against the tiles
                ent_kernel[(triton.cdiv(ne, 256),)](ne, neA, B["ei"], B["ecnt"], self.ECAP, B["sf"], B["si"], self.SCAP, vti, vtf, ca, cb, lay["soff"], hz, flag,
                                                    NLM=NLM, R=R, TS=8, MODE=0, BLOCK=256, **self._kwk("ent"))
                done = (ca, cb, hz)
            elif ne > 0:
                done = (ca, B["ecnt"], None)                        # no occluders: every entry in pass 0 (ca = 0 here)
        elif self.keep_stat: self.stat.update(listA=int(rh[3]), listB=0, listB_kept=0, entries_A=0)
        self._vcv_dev = (vcv, vtv)
        return (ns, ne, nb, done), rh, vti, zb, tid

    def _raster(self, pre, cnt, n_, vti, zb, tid, flag, PASS, lay):
        """t2x3: one raster pass over entries 0 .. n_ - 1 with pair counts cnt (prefix sums pre): block-start table + raster2_kernel."""
        B = self._bufs; NPROG = self.nsm * self.NPF; BR = self.BR
        bs = torch.empty(n_ * 4 * lay["WMAX"] // BR + 2, dtype=torch.int32, device=self.dev)
        blk_kernel[(triton.cdiv(n_, 256),)](pre, cnt, n_, bs, BLOCKR=BR, BLOCK=256, **self._kwk("blk"))
        raster2_kernel[(NPROG,)](pre, cnt, B["ei"], self.ECAP, n_, B["sf"], B["si"], self.SCAP, vti, zb, tid, flag, NPROG, bs, PASS=PASS, R=self.R, BLOCK=BR, **self._kwk("raster2"))

    def _big(self, ctr, vtf, bstart, hstart=0):
        B = self._bufs
        if self.big3:
            NPB = self.nsm * 4
            if B.get("hb") is None or B["hb"].numel() < self.BCAP: B["hb"] = torch.empty(self.BCAP, dtype=torch.int32, device=self.dev)
            big3_kernel[(NPB,)](ctr, B["big"], B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, NPB, bstart, B["hb"], R=self.R, KMAX=self.kmax, BLOCK=64, num_warps=2, **self._kwk("big3"))
            NPB = self.nsm * self.bigp
            big_kernel[(NPB,)](ctr, B["hb"], B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, NPB, hstart, R=self.R, BLOCK=32, num_warps=1, CNTI=7, **self._kwk("big"))
        elif self.big2:
            NPB = self.nsm * self.b2p; G = self.b2g
            if B.get("bp") is None or B["bp"].numel() < self.BCAP + G: B["bp"] = torch.empty(self.BCAP + G, dtype=torch.int32, device=self.dev)
            big2_kernel[(NPB,)](ctr, B["big"], B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, NPB, bstart, B["bp"], R=self.R, G=G, LG=int(math.log2(G)), BLOCK=self.b2b,
                                num_warps=max(1, self.b2b // 64), **self._kwk("big2"))
        else:
            NPB = self.nsm * self.bigp
            big_kernel[(NPB,)](ctr, B["big"], B["sf"], B["si"], self.SCAP, vtf, B["ei"], B["ecnt"], self.ECAP, NPB, bstart, R=self.R, BLOCK=32, num_warps=1, **self._kwk("big"))

    def _hz(self, vti, lay, zb, hz, nv):
        """t2x3: tile max-z level 0 + row sparse table."""
        hz0_kernel[(lay["TH"], triton.cdiv(lay["WMAX"], 256), nv)](vti, lay["soff"], zb, hz, NLM=NLM, TS=8, BX=256, **self._kwk("hz0"))
        sptrow_kernel[(lay["TH"], nv)](vti, lay["soff"], hz, NLM=NLM, TS=8, BLOCK=lay["TWB"], **self._kwk("sptrow"))

    def _occrow_on(self, lay):
        """t2x3: run the chunk occlusion test unless it culled < T2X_OCCMIN of list B in its last run; then retried every 16 calls (speed only)."""
        if self.occrow == 0: return False
        if self.occrow == 2: return True
        sk = lay.get("occ_skip", 0)
        if sk > 0: lay["occ_skip"] = sk - 1; return False
        if lay.get("occ_frac", 1.0) < self.occmin: lay["occ_skip"] = 15; lay["occ_frac"] = 1.0
        return True

    def _grow(self, ns, ne, nb):
        while ns > self.SCAP: self.SCAP *= 2
        while ne > self.ECAP: self.ECAP *= 2
        while nb > self.BCAP: self.BCAP *= 2
        self._alloc(); self.counts["redo_overflow"] += 1

    def _raster_shade(self, views, lay, vti, PS, TW, vtf, mode, crossfma, normfma, cnts, zb, tid, vcv=None, vtv=None):
        g = self._glob(); dev = self.dev; R = self.R; B = self._bufs
        ns, ne, nb, done = cnts; nv = len(views)
        cz = self.cz if self.cz is not None else zb; ct = self.ct if self.ct is not None else tid; cc = self.cc if self.cc is not None else torch.zeros(3, dtype=torch.uint8, device=dev)
        NPROG = self.nsm * self.NPF; BR = self.BR
        if ne > 0 and self.occ and done is None:
            ecnt = B["ecnt"][:ne]
            flag = B["flag"][:ne]; flag.zero_()
            nit = max(1, int(math.ceil(math.log2(ne + 1))) + 1)
            ca = torch.empty(ne, dtype=torch.int32, device=dev); cb = torch.empty(ne, dtype=torch.int32, device=dev)
            TS = 8
            tmax = torch.empty(lay["NTILE"], dtype=torch.int64, device=dev)
            vvb = self._vvb
            CW = 16; cmax = torch.empty(lay["NCT"], dtype=torch.int64, device=dev)
            occ_kernel[(triton.cdiv(ne, 256),)](ne, B["ei"], ecnt, self.ECAP, B["sf"], B["si"], self.SCAP, vti, lay["vtb"], tmax, ca, cb, self.vis, vvb, cmax, lay["vcb"], PHASE=0, R=R, TS=TS, KT=8, CW=CW, KC=12, BLOCK=256, **self._kwk("occ"))
            preA = torch.cumsum(ca, 0, dtype=torch.int32)
            raster_kernel[(NPROG,)](preA, ca, B["ei"], self.ECAP, ne, B["sf"], B["si"], self.SCAP, vti, zb, tid, flag, NPROG, nit, PASS=0, R=R, BLOCK=BR, **self._kwk("raster"))
            tilemax_kernel[(lay["maxtile"], nv)](vti, lay["vtb"], zb, tmax, TS=TS, **self._kwk("tilemax"))
            cmax_kernel[(lay["maxct"], nv)](vti, lay["vtb"], lay["vcb"], tmax, cmax, TS=TS, CW=CW, **self._kwk("cmax"))
            occ_kernel[(triton.cdiv(ne, 256),)](ne, B["ei"], ecnt, self.ECAP, B["sf"], B["si"], self.SCAP, vti, lay["vtb"], tmax, ca, cb, self.vis, vvb, cmax, lay["vcb"], PHASE=1, R=R, TS=TS, KT=8, CW=CW, KC=12, BLOCK=256, **self._kwk("occ"))
            preB = torch.cumsum(cb, 0, dtype=torch.int32)
            raster_kernel[(NPROG,)](preB, cb, B["ei"], self.ECAP, ne, B["sf"], B["si"], self.SCAP, vti, zb, tid, flag, NPROG, nit, PASS=0, R=R, BLOCK=BR, **self._kwk("raster"))
            c1 = (ca + cb) * flag
            pre1 = torch.cumsum(c1, 0, dtype=torch.int32)
            raster_kernel[(NPROG,)](pre1, c1, B["ei"], self.ECAP, ne, B["sf"], B["si"], self.SCAP, vti, zb, tid, flag, NPROG, nit, PASS=1, R=R, BLOCK=BR, **self._kwk("raster"))
        elif ne > 0:
            if done is None:                                        # no occlusion: pass 0 over all entries
                ecnt = B["ecnt"][:ne]; pre = torch.cumsum(ecnt, 0, dtype=torch.int32)
                flag = B["flag"][:ne]; flag.zero_()
                nit = max(1, int(math.ceil(math.log2(ne + 1))) + 1)
                self._raster(pre, ecnt, ne, vti, zb, tid, flag, 0, lay)
                c1 = ecnt * flag
            else:                                                   # t2x3: occluders done in _core; pass 0 over the kept non-occluder entries
                ca, cb, hz = done
                pre = torch.cumsum(cb[:ne], 0, dtype=torch.int32)
                flag = B["flag"][:ne]
                nit = max(1, int(math.ceil(math.log2(ne + 1))) + 1)
                self._raster(pre, cb, ne, vti, zb, tid, flag, 0, lay)
                if self.keep_stat: self.stat["pairs_occluders"] = int(ca[:ne].sum()); self.stat["pairs_kept"] = int(pre[-1])
                if hz is not None and self.p1test:                  # pass-1 entries: flagged and not provably above the final z (tiles of the final z-buffer)
                    self._hz(vti, lay, zb, hz, nv)
                    ent_kernel[(triton.cdiv(ne, 256),)](ne, ne, B["ei"], B["ecnt"], self.ECAP, B["sf"], B["si"], self.SCAP, vti, vtf, ca, cb, lay["soff"], hz, flag,
                                                        NLM=NLM, R=R, TS=8, MODE=1, BLOCK=256, **self._kwk("ent"))
                    c1 = cb[:ne]
                else:
                    c1 = (ca[:ne] + cb[:ne]) * flag
            if self.keep_stat: self.stat["pairs"] = int(torch.cumsum(B["ecnt"][:ne], 0)[-1]); self.stat["entries"] = ne; self.stat["slots"] = ns; self.stat["big"] = nb
            pre1 = torch.cumsum(c1, 0, dtype=torch.int32)
            if self.keep_stat: self.stat["pairs_pass1"] = int(pre1[-1])
            self._raster(pre1, c1, ne, vti, zb, tid, flag, 1, lay)
        out = torch.empty((lay["NPIX"] * 3,), dtype=torch.uint8, device=dev)
        BP = self.shb
        shade_kernel[(triton.cdiv(lay["maxhw"], BP), nv)](tid, zb, cz, ct, cc, g["V"], g["vobj"], g["Fg"], PS, TW, vtf, vti,
                                                           g["rgba"], g["mode"], g["tex"], g["uv"], g["dir"], g["slots"], g["lw"], g["lh"], g["loff"], g["nlev"], g["buf"], self.LMAX,
                                                           out, self.LCV, lay["rxo"], self._rxy, BLOCK=BP, CROSSFMA=crossfma, NORMFMA=normfma, PREC=not _INTERP, MODE=mode, NORMV=self.normv, num_warps=self.shw, **self._kwk("shade"))
        if self.occ and self._vvb_any:
            for (a_, b_) in self._vclear: self.vis[a_:b_].zero_()
            vis_kernel[(triton.cdiv(lay["maxhw"], 1024), nv)](vti, self._vvb, tid, self.vis, BLOCK=1024, **self._kwk("vis"))
        if vcv is not None:                                         # chunk records for the next call (t2x3)
            for (a_, b_) in self._cclear: self.cvis[a_:b_].zero_()
            for (a_, b_) in self._tclear: self.tvis[a_:b_].zero_()
            cvis_kernel[(triton.cdiv(lay["maxhw"], 1024), nv)](vti, vcv, vtv, tid, self.cvis, self.tvis, CHK=CH, BLOCK=1024, **self._kwk("cvis"))
        return out, tid, zb

    def _set_cvis(self, tracks, lay):
        """t2x3: per view, bases of its track's chunk record and triangle record (-1: no occlusion for this view) -> device tensors, or (None, None)."""
        if not self.cocc: return None, None
        vb = []; tb = []; self._cclear = []; self._tclear = []
        for tr, st in zip(tracks, lay["st"]):
            T, NC = st[6], st[8]
            if tr is None or T < self.cocc_t: vb.append(-1); tb.append(-1); continue
            if getattr(tr, "cvb", None) is None:
                if self.cvis_used + NC > self.cvis.numel():
                    nv = torch.zeros(max(2 * (self.cvis_used + NC), 1 << 16), dtype=torch.int8, device=self.dev); nv[:self.cvis.numel()] = self.cvis; self.cvis = nv
                if self.tvis_used + T > self.tvis.numel():
                    nv = torch.zeros(max(2 * (self.tvis_used + T), 1 << 20), dtype=torch.int8, device=self.dev); nv[:self.tvis.numel()] = self.tvis; self.tvis = nv
                tr.cvb = self.cvis_used; self.cvis_used += NC; tr.tvb = self.tvis_used; self.tvis_used += T
            vb.append(tr.cvb); tb.append(tr.tvb); self._cclear.append((tr.cvb, tr.cvb + NC)); self._tclear.append((tr.tvb, tr.tvb + T))
        if all(b < 0 for b in vb): return None, None
        return (vb, tb), None                                               # host lists: uploaded with the view table in _core

    def _set_vis(self, tracks, Ts):
        """per view: base of its track's visibility record (-1: none); allocates records on first use."""
        vb = []
        for tr, T in zip(tracks, Ts):
            if tr is None or not self.occ: vb.append(-1); continue
            if getattr(tr, "vb", None) is None:
                if self.vis_used + T > self.vis.numel():
                    nv = torch.zeros(max(2 * (self.vis_used + T), 1 << 20), dtype=torch.int8, device=self.dev); nv[:self.vis.numel()] = self.vis; self.vis = nv
                tr.vb = self.vis_used; self.vis_used += T
            vb.append(tr.vb)
        self._vvb = torch.tensor(vb, dtype=torch.int64).to(self.dev, non_blocking=True); self._vvb_any = any(b >= 0 for b in vb)
        self._vclear = [(b, b + T) for b, T in zip(vb, Ts) if b >= 0]

    def _rows(self, lay, pbases, tracks, fmodes, merges, gtbs=None):
        rows = []; ro = 8
        for v, (W, H, pb, gtb, ab, fb, T, cb, NC, nent) in enumerate(lay["st"]):
            tr = tracks[v]; ne_ = nent if tr is not None else 0
            rows.append([W, H, pb, gtb if gtbs is None else gtbs[v], ab, fb, T, pbases[v], fmodes[v], tr.cpix if (tr is not None and tr.cpix is not None) else 0,
                         tr.idx * self.maxent if tr is not None else 0, merges[v], ro, cb, ne_, tr.idx if tr is not None else 0])
            ro += ne_ + 2
        return rows

    @torch.no_grad()
    def render(self, views, crossfma=1, normfma=1, return_flat=False, mode=0):
        """views: list of dict(sid, poses (nent,4,4) float64 cuda, Twc (4,4) float64 cuda, K=(fx,fy,cx,cy), H, W, cull=0.0[, cache_key]).
        -> list of uint8 (H,W,3) cuda tensors (or flat out, tid, zb with return_flat)."""
        if self.fallback is not None: return self.fallback.render(views, crossfma=crossfma, normfma=normfma, return_flat=return_flat, mode=mode)
        for v in views:
            if v["sid"] not in self.xf_ok:
                self._check_xf(v)
                if self.fallback is not None: return self.fallback.render(views, crossfma=crossfma, normfma=normfma, return_flat=return_flat, mode=mode)
        self.counts["calls"] += 1
        assert all(int(v["W"]) < 32768 and int(v["H"]) < 32768 for v in views), "t2x: image sides must be < 32768 (packed row spans)"
        key = tuple((v["sid"], int(v["H"]), int(v["W"])) for v in views)
        lay = self._layout(key); dev = self.dev
        # poses / cameras of this call
        pids = {}; plist = []; pbases = []; nb_ = 0
        for v in views:
            p = v["poses"]
            if id(p) not in pids: pids[id(p)] = nb_; plist.append(p.to(f64).reshape(-1, 16)); nb_ += plist[-1].shape[0]
            pbases.append(pids[id(p)])
        PS = (torch.cat(plist) if len(plist) > 1 else plist[0]).contiguous(); TW = torch.stack([v["Twc"].to(f64).reshape(16) for v in views]).contiguous()
        vtf_l = []
        for v in views:
            sc = self.scenes[v["sid"]]; fx, fy, cx, cy = v["K"]; vtf_l.append([float(fx), float(fy), float(cx), float(cy), sc["near"], float(v.get("cull", 0.0)), float(v["W"]), float(v["H"])])
        vtf = torch.tensor(vtf_l, dtype=f64).to(dev, non_blocking=True)
        # tracks (cache slots)
        tracks = []
        if self.use_cache:
            for k, v in enumerate(views):
                ck = (v.get("cache_key", ("pos", k)), key)
                tr = self.tracks.get(ck)
                if tr is None:
                    tr = _Track(len(self.tracks), self.scenes[v["sid"]]["nent"]); self.tracks[ck] = tr
                tracks.append(tr)
            self._track_bufs(len(self.tracks))
        else:
            tracks = [None] * len(views)
            if self.RB == 0: self._track_bufs(1)
        camk = [(tuple(float(x) for x in v["K"]), float(v.get("cull", 0.0))) for v in views]
        first = True
        while True:
            # planned (re)builds: camera unchanged for m_cam calls and entities unchanged for m_inc calls
            todo = []
            for k, tr in enumerate(tracks):
                if tr is None: continue
                if tr.cached and tr.cam != camk[k]: tr.cached = False
                cand = (tr.ucnt >= self.m_inc)
                if not tr.cached:
                    if tr.tw_ucnt >= self.m_cam and cand.any() and tr.since >= self.m_inc: todo.append(k)
                elif (cand & ~tr.S).any() and tr.since >= self.m_promo: todo.append(k)
            if todo: self._rebuild(views, lay, todo, tracks, pbases, PS, TW, vtf, mode, crossfma, normfma, camk)
            fm = [2 if (tr is not None and tr.cached) else 0 for tr in tracks]
            rows = self._rows(lay, pbases, tracks, fm, [1 if f == 2 else 0 for f in fm])
            chk = first and self.use_cache
            vcv, vtv = self._set_cvis(tracks, lay)
            cnts, rh, vti, zb, tid = self._core(views, lay, rows, PS, TW, vtf, mode, crossfma, normfma, want_check=chk, vcv=vcv, vtv=vtv)
            redo = False
            if chk:                                                # change bits of this call (only the first pass runs the check: it overwrites 'previous')
                for k, tr in enumerate(tracks):
                    o = rows[k][12]; ne_ = rows[k][14]; chg = rh[o:o + ne_] != 0; twc = rh[o + ne_] != 0; inv = rh[o + ne_ + 1] != 0
                    tr.ucnt = np.where(chg, 0, tr.ucnt + 1); tr.tw_ucnt = 0 if twc else tr.tw_ucnt + 1; tr.calls += 1; tr.since += 1
                    if inv:
                        tr.invalid += 1; tr.cached = False; redo = True
                if redo: self.counts["redo_invalid"] += 1
            first = False
            if cnts is None or redo: continue
            break
        self._set_vis(tracks, [st[6] for st in lay["st"]])
        out, tid, zb = self._raster_shade(views, lay, vti, PS, TW, vtf, mode, crossfma, normfma, cnts, zb, tid, vcv=self._vcv_dev[0], vtv=self._vcv_dev[1])
        if return_flat: return out, tid, zb
        res = []; pb = 0
        for v in views:
            n = int(v["H"]) * int(v["W"]); res.append(out[pb * 3:(pb + n) * 3].view(int(v["H"]), int(v["W"]), 3)); pb += n
        return res

    def _rebuild(self, views, lay, todo, tracks, pbases, PS, TW, vtf, mode, crossfma, normfma, camk):
        """render the cached entities of the listed views alone (fmode 1) and keep z / id / colour; copy the poses / camera into the cache copy."""
        dev = self.dev
        for k in todo:
            tr = tracks[k]; S = tr.ucnt >= self.m_inc
            tr.S = S; tr.cam = camk[k]; tr.since = 0; tr.rebuilds += 1; self.counts["rebuild_views"] += 1
            sm = torch.zeros(self.maxent, dtype=torch.int8); sm[:tr.nent] = torch.from_numpy(S.astype(np.int8))
            self.sm[tr.idx * self.maxent: (tr.idx + 1) * self.maxent].copy_(sm.to(dev))
            W, H = lay["st"][k][0], lay["st"][k][1]
            if tr.cpix is None:
                self._cache_bufs(self.cpix_used + W * H); tr.cpix = self.cpix_used; self.cpix_used += W * H
            base = tr.idx * self.RB; ne = tr.nent
            self.cpose[base: base + ne * 16].copy_(PS[pbases[k]: pbases[k] + ne].reshape(-1)); self.cpose[base + ne * 16: base + ne * 16 + 16].copy_(TW[k])
        # one static-only pass over the listed views (sub-layout; triangle ids numbered as in the full call)
        key = tuple((views[k]["sid"], int(views[k]["H"]), int(views[k]["W"])) for k in todo); sl = self._layout(key)
        sv = [views[k] for k in todo]; spb = [pbases[k] for k in todo]; str_ = [tracks[k] for k in todo]
        rows = self._rows(sl, spb, str_, [1] * len(todo), [0] * len(todo), gtbs=[lay["st"][k][3] for k in todo])
        TWs = TW[todo].contiguous() if len(todo) < len(views) else TW; vtfs = vtf[todo].contiguous() if len(todo) < len(views) else vtf
        while True:
            cnts, rh, vti, zb, tid = self._core(sv, sl, rows, PS, TWs, vtfs, mode, crossfma, normfma, want_check=False)
            if cnts is not None: break
        self._set_vis([None] * len(sv), [st[6] for st in sl["st"]])
        out, tid, zb = self._raster_shade(sv, sl, vti, PS, TWs, vtfs, mode, crossfma, normfma, cnts, zb, tid)
        for j, k in enumerate(todo):
            tr = tracks[k]; W, H, pb = sl["st"][j][0], sl["st"][j][1], sl["st"][j][2]; n = W * H
            self.cz[tr.cpix: tr.cpix + n].copy_(zb[pb: pb + n]); self.ct[tr.cpix: tr.cpix + n].copy_(tid[pb: pb + n])
            self.cc[tr.cpix * 3: (tr.cpix + n) * 3].copy_(out[pb * 3: (pb + n) * 3])
            tr.cached = True
