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

# mujoco_glreflect.py - MuJoCo planar REFLECTION (mjr_render, render_gl3.c of MuJoCo 3.3.2) as an `extra=` hook for mujoco_glfixed_fast.render_lit_fast2. Pure torch.
# Needs mujoco_glfixed_fast.py (not edited). Scene side: metaworld/torch/export_reflector.py -> reflector.json.
# Reuse: load_reflector(json, tri_geom, dev), mirror_matrix(p, n), make_reflect_hook(...) -> callable for render_lit_fast2(extra=...).
"""What MuJoCo does (render_gl3.c 1008-1145):
  * only ONE reflector: the first geom of the mjvScene that is a plane or a box, opaque, reflectance r > 0 (all later ones get reflectance 0). A box reflects with the plane of its local +Z face.
  * skipped when the camera is behind that plane (isBehind).
  * stencil = the reflector's plane quad drawn WITHOUT depth test; inside it the whole scene except the reflector is drawn mirrored about the plane (glClipPlane keeps only geometry that was on the
    camera side of the plane), with every geom's rgb multiplied by r (ambient, diffuse and emission scale; material specular does not), ALL lights enabled and mirrored with the scene (no shadows),
    transparent geoms blended afterwards. Clear colour is black, so where the mirrored view hits nothing the buffer stays 0.
  * then the reflector is drawn with blend ONE,ONE (ADDED on top of the mirrored image, its own colour is not scaled by 1-r) and all other opaque geoms are drawn normally on top (depth test).
  => per MSAA sample: lit = clamp(lit_regular + q(mirror_lit)) where the front triangle belongs to the reflector, unchanged elsewhere.
Implementation: mirror camera Twc_m = M @ Twc (M = reflection about the plane, det -1). Pixel x of camera Twc_m sees the original-space point whose mirror image the real camera sees at x, so
render_lit_fast2 is re-run unchanged with Twc_m, shadow=False, bg=0, rgb x r (tables + texture rgba), headlight kept on the ORIGINAL camera axis (it is mirrored together with the scene in GL) and the
specular viewer at the mirrored camera position (= what GL computes in mirror space). Clip plane approximated per triangle: triangles with all 3 corners behind the plane are left out (counted in
stats['straddle'] are the ones crossing it, drawn whole). Transparent geoms (alpha < 0.999) are left out of the mirror (MuJoCo blends them; not emulated)."""
import json
import torch
from .. import device as DEV
from . import glfixed_fast as GFF, glfixed as GLF
f64, f32 = torch.float64, torch.float32


def load_reflector(path, tri_geom, dev=None):
    """reflector.json + the pack's tri_geom (np int array) -> dict or None (no reflector)."""
    dev = DEV.default_device() if dev is None else dev
    gdt = DEV.geom_dtype(dev)
    with open(path, encoding="utf-8") as fh:
        J = json.load(fh)["reflector"]
    if J is None: return None
    tg = torch.as_tensor(tri_geom, device=dev).long()
    return dict(tri=tg == int(J["geom"]), p=torch.tensor(J["plane_pos"], dtype=gdt, device=dev), n=torch.tensor(J["plane_n"], dtype=gdt, device=dev),
                r=float(J["reflectance"]), geom=int(J["geom"]), name=J.get("name"), static=bool(J.get("static", True)))


def mirror_matrix(p, n):
    gdt = DEV.geom_dtype(p.device)
    p = p.to(gdt); n = n.to(gdt)
    M = torch.eye(4, dtype=gdt, device=p.device); M[:3, :3] -= 2.0 * torch.outer(n, n); M[:3, 3] = 2.0 * torch.dot(n, p) * n
    return M


def _mirror_lights(L, Twc):
    gdt = DEV.geom_dtype(Twc.device)
    out = []
    for li in L:
        if li.get("head"):
            li = dict(li); li["head"] = False; li["directional"] = True; li["dir"] = Twc[:3, 2].to(li["dir"].dtype if "dir" in li and torch.is_tensor(li["dir"]) else gdt)
        out.append(li)
    return out


@torch.no_grad()
def make_reflect_hook(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, rf, mstate, pattern=GLF.MSAA4_FLIPY, vdt=None, stats=None, timing=None):
    """-> callable(samples dict) -> new per-sample lit, for render_lit_fast2(extra=...). mstate: dict kept per episode for the mirror pass (separate from the main pass state).
    rf: load_reflector(...) (None -> identity hook). stats: dict that receives counts (frames, reflector samples, mirror hits, straddling triangles)."""
    def hook(d):
        lit = d["lit"]
        if rf is None: return lit
        dev = lit.device; gdt = DEV.geom_dtype(dev); vdt_ = gdt if vdt is None else vdt
        Twc_g = Twc.to(gdt); n, p = rf["n"].to(gdt), rf["p"].to(gdt)
        if float(torch.dot(Twc_g[:3, 3] - p, n)) < 0: return lit                    # camera behind the plane: MuJoCo skips the reflection
        tid, hit = d["tid"], d["hit"]
        mask = hit & rf["tri"][tid.clamp(min=0)]
        if not bool(mask.any()): return lit
        T = pk["F"].shape[0]
        if "isb" not in mstate:                                                      # mirror-pass tables: rgb (and emission via rgb) x r, specular unchanged
            r = rf["r"]; mstate["isb"] = gp["tri_box"][:T] >= 0 if gp["box_c"].shape[0] else torch.zeros(T, dtype=torch.bool, device=dev)
            mstate["P3"] = pk["V"].to(gdt)[pk["F"]]; mstate["N3"] = (tp["n_gl"] if "n_gl" in tp else tp["n"]).to(f32)
            mat = tp["mat"]; mstate["rg"] = tp["rgba"][:, :3] * r; mstate["sm"] = mat[:, 0:1]; mstate["sh"] = mat[:, 1] * 128.0; mstate["em"] = mat[:, 3:4]
            tp2 = dict(tp); rg = tp["rgba"].clone(); rg[:, :3] *= r; tp2["rgba"] = rg; mstate["tp2"] = tp2
            mstate["drop_static"] = rf["tri"] | (tp["rgba"][:, 3] < 0.999)
        # clip plane per triangle: drop triangles with all corners behind the plane (original space)
        Pv = poses.to(gdt)[pk["vobj"]]; Xv = torch.einsum("nij,nj->ni", Pv[:, :3, :3], pk["V"].to(gdt)) + Pv[:, :3, 3]
        sd = (Xv - p) @ n; sF = sd[pk["F"]]; behind = (sF < -1e-6).all(1); straddle = (sF < -1e-6).any(1) & ~behind
        drop = mstate["drop_static"] | behind
        F2 = torch.where(drop[:, None], torch.zeros_like(pk["F"]), pk["F"])            # degenerate -> area 0 -> never drawn by vis_ms
        pkm = dict(pk); pkm["F"] = F2
        M = mirror_matrix(p, n); Twm = M @ Twc_g
        cap = {}

        def grab(dd):
            cap["lit"] = dd["lit"]; return dd["lit"]
        GFF.render_lit_fast2(RT5, TT, mstate["tp2"], gp, _mirror_lights(L, Twc_g), env, pkm, poses, Twm, K, H, W, pattern=pattern, state=mstate, shadow=False, bg=0.0, vdt=vdt_,
                             timing=timing, extra=grab)
        m = cap["lit"]
        if stats is not None:
            stats["frames"] = stats.get("frames", 0) + 1; stats["refl_samples"] = stats.get("refl_samples", 0) + int(mask.sum())
            stats["mirror_hits"] = stats.get("mirror_hits", 0) + int((mask & (m.sum(1) > 0)).sum()); stats["straddle"] = max(stats.get("straddle", 0), int(straddle.sum()))
            stats["mask"] = mask.view(d["ns"], H, W).float().mean(0)
        return torch.where(mask[:, None], (lit + m).clamp(0, 1), lit)
    return hook
