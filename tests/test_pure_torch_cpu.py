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

"""End-to-end pure-PyTorch CPU tests covering clay, textured, and lit (1x/4x MSAA) modes."""

from __future__ import annotations

import unittest

import torch

from torchgraphics.pure_torch import MODES, make_synthetic_scene, render_view


class PureTorchCpuRenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = make_synthetic_scene(device="cpu", height=64, width=64)

    def _render(self, mode: str, *, msaa: int = 1, shadow: bool = True):
        s = self.scene
        return render_view(
            s["pack"],
            s["texpack"],
            s["poses"],
            s["twc"],
            s["intrinsics"],
            s["height"],
            s["width"],
            mode=mode,
            msaa=msaa,
            glprims=s["glprims"],
            lights=s["lights"],
            env=s["env"],
            shadow=shadow,
            shadow_size=128,
        )

    def test_all_modes_render_and_are_deterministic(self) -> None:
        self.assertEqual(MODES, ("clay", "textured", "lit"))
        configs = [
            ("clay", 1),
            ("textured", 1),
            ("lit", 1),
            ("lit", 4),
        ]
        outputs = {}
        for mode, msaa in configs:
            out1 = self._render(mode, msaa=msaa)
            out2 = self._render(mode, msaa=msaa)
            rgb1, rgb2 = out1["rgb"], out2["rgb"]
            self.assertEqual(tuple(rgb1.shape), (64, 64, 3))
            self.assertEqual(rgb1.dtype, torch.uint8)
            self.assertTrue(torch.equal(rgb1, rgb2), f"Non-deterministic output in mode={mode}, msaa={msaa}")
            nonzero = int((rgb1.sum(dim=-1) > 0).sum().item())
            self.assertGreater(nonzero, 400, f"Too few rendered pixels in mode={mode}, msaa={msaa}: {nonzero}")
            outputs[(mode, msaa)] = rgb1

        # Textured mode must differ from untextured clay on the checkerboard cube.
        self.assertFalse(torch.equal(outputs[("clay", 1)], outputs[("textured", 1)]))
        # Lit mode must differ from unlit textured clay.
        self.assertFalse(torch.equal(outputs[("textured", 1)], outputs[("lit", 1)]))
        # 4x MSAA must differ along edges from 1x lit sampling.
        self.assertFalse(torch.equal(outputs[("lit", 1)], outputs[("lit", 4)]))

    def test_textured_depth_normal_and_segmentation(self) -> None:
        out = self._render("textured")
        depth = out["depth"]
        seg = out["seg"]
        tid = out["tid"]
        hit = out["hit"]
        self.assertEqual(tuple(depth.shape), (64, 64))
        self.assertEqual(tuple(tid.shape), (64, 64))
        self.assertTrue(torch.all(depth[hit] > 0.1))
        self.assertTrue(torch.all(depth[~hit] == 0.0))
        self.assertTrue(torch.all(tid[hit] >= 0))
        self.assertTrue(torch.all(tid[~hit] == -1))
        # Both floor (inst=1) and cube (inst=2) should be visible.
        present = set(seg[hit].tolist())
        self.assertIn(1, present)
        self.assertIn(2, present)

    def test_lit_shadow_changes_floor_shading(self) -> None:
        lit_shadow = self._render("lit", msaa=1, shadow=True)["rgb"]
        lit_noshadow = self._render("lit", msaa=1, shadow=False)["rgb"]
        self.assertFalse(
            torch.equal(lit_shadow, lit_noshadow),
            "Shadow map had zero effect on lit output",
        )


if __name__ == "__main__":
    unittest.main()
