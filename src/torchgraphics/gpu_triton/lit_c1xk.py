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

# lit_c1xk.py - Triton composition kernel combining single-layer transparency and planar reflection before MSAA resolve.
#  TR: blends alpha < 1 samples over the opaque pass (matching pure_torch.glfast_lb4).
#  RF: adds the mirror sample on reflector-top triangles when the camera is on the reflecting side.
try:
    import triton, triton.language as tl
except ImportError as exc:
    raise ImportError(
        "Triton is required for torchgraphics.gpu_triton (optional NVIDIA GPU backend). "
        "Install a CUDA PyTorch build with Triton, or use torchgraphics.pure_torch."
    ) from exc
from .lit_c1rk import _sample


@triton.jit
def compx_kernel(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr,
                 win_ptr, bg0, bg1, bg2, ext, Si, top_ptr, mb_ptr, flag_ptr, al_ptr, ob_ptr, out_ptr,
                 NS: tl.constexpr, NLC: tl.constexpr, BLOCK: tl.constexpr, RF: tl.constexpr, TR: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK); m = p < N
    a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32); a2 = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(NS):
        hit, t, s, l0_, l1_, l2_ = _sample(tid_ptr, zb_ptr, T, N, stid_ptr, sC_ptr, scode_ptr, sidx_ptr, sz_ptr, dC_ptr, dcode_ptr, didx_ptr, dz_ptr, win_ptr, ext, Si, p, m, k,
                                           NS=NS, NLC=NLC)
        tc = tl.where(hit, t, 0)
        if TR:
            al = tl.load(al_ptr + tc, mask=hit, other=1.0)
            tr = hit & (al < 1.0)
            l0_ = tl.where(tr, al * l0_ + (1.0 - al) * tl.load(ob_ptr + s * 3 + 0, mask=tr, other=0.0), l0_)
            l1_ = tl.where(tr, al * l1_ + (1.0 - al) * tl.load(ob_ptr + s * 3 + 1, mask=tr, other=0.0), l1_)
            l2_ = tl.where(tr, al * l2_ + (1.0 - al) * tl.load(ob_ptr + s * 3 + 2, mask=tr, other=0.0), l2_)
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
