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

"""Offline import, CLI, Ascend visibility hook, loader, and dry-run build verification tests."""

from __future__ import annotations

from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import torchgraphics
from torchgraphics.npu_raster import cli as raster_cli
from torchgraphics.npu_raster.custom_op import build as raster_build
from torchgraphics.npu_raster.loaders import sapien_materials
from torchgraphics.npu_raster.runtime import manifest as raster_manifest
from torchgraphics.npu_visibility import lb_ascendc, lb_csr
from torchgraphics.pure_torch import cull_exempt, glfast_lb3, glfixed, glfixed_fast, raster

REPO_ROOT = Path(__file__).resolve().parents[1]


class ImportsCliAndHooksTest(unittest.TestCase):
    def test_core_modules_import(self) -> None:
        modules = [
            "torchgraphics",
            "torchgraphics.device",
            "torchgraphics.pure_torch",
            "torchgraphics.pure_torch.raster",
            "torchgraphics.pure_torch.tex",
            "torchgraphics.pure_torch.lit",
            "torchgraphics.pure_torch.glfixed",
            "torchgraphics.pure_torch.glfixed_fast",
            "torchgraphics.pure_torch.glfast",
            "torchgraphics.pure_torch.glfast_lb",
            "torchgraphics.pure_torch.glfast_lb2",
            "torchgraphics.pure_torch.glfast_lb3",
            "torchgraphics.pure_torch.glfast_lb4",
            "torchgraphics.pure_torch.glplane",
            "torchgraphics.pure_torch.glrefl",
            "torchgraphics.pure_torch.glreflect",
            "torchgraphics.pure_torch.cull_exempt",
            "torchgraphics.pure_torch.sky_cube",
            "torchgraphics.pure_torch.sapien_deferred",
            "torchgraphics.pure_torch.sapien_deferred_nm",
            "torchgraphics.pure_torch.pipeline",
            "torchgraphics.npu_raster",
            "torchgraphics.npu_raster.cli",
            "torchgraphics.npu_raster.scene",
            "torchgraphics.npu_raster.layout",
            "torchgraphics.npu_raster.custom_op.aclnn",
            "torchgraphics.npu_raster.custom_op.batch",
            "torchgraphics.npu_raster.custom_op.build",
            "torchgraphics.npu_raster.custom_op.vendor",
            "torchgraphics.npu_raster.runtime.manifest",
            "torchgraphics.npu_raster.runtime.device",
            "torchgraphics.npu_raster.runtime.batch_artifacts",
            "torchgraphics.npu_raster.runtime.batch_renderer",
            "torchgraphics.npu_visibility",
            "torchgraphics.npu_visibility.lb_ascendc",
            "torchgraphics.npu_visibility.lb_csr",
        ]
        for mod in modules:
            with self.subTest(module=mod):
                importlib.import_module(mod)
        self.assertEqual(torchgraphics.__version__, "0.1.0")

    def test_lazy_imports_and_zero_runpy_warning(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        # Importing top-level package or exporters must not eagerly import torch.
        res = subprocess.run(
            [sys.executable, "-c", "import sys, torchgraphics, torchgraphics.exporters; assert 'torch' not in sys.modules"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.returncode, 0)
        # Both package and submodule CLI invocations must emit zero RuntimeWarning.
        for mod in ("torchgraphics.pure_torch", "torchgraphics.pure_torch.pipeline"):
            with self.subTest(cli=mod):
                subprocess.run(
                    [sys.executable, "-W", "error::RuntimeWarning", "-m", mod, "--help"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )

    def test_raster_cli_list_and_manifest_hashes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = raster_cli.main(["list"])
        self.assertEqual(rc, 0)
        listed = json.loads(buf.getvalue())
        self.assertIn("libero", listed)
        self.assertIn("maniskill3", listed)
        self.assertEqual(listed["libero"], ["textured"])

        hashes = raster_manifest.batch_source_sha256()
        self.assertGreaterEqual(len(hashes), 100)
        self.assertTrue(any(k.endswith(".cpp") for k in hashes))
        self.assertTrue(any(k.endswith("CMakeLists.txt") for k in hashes))
        self.assertTrue(all(len(v) == 64 for v in hashes.values()))

    def test_raster_build_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = raster_build.build(
                Path(tmp) / "out",
                "/usr/local/Ascend/cann-8.5.2",
                jobs=4,
                compute_unit="ascend910b",
                dry_run=True,
            )
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["compute_unit"], "ascend910b")
            self.assertTrue(plan["expected_template"].endswith("tools/op_project_templates/ascendc/customize"))
            self.assertTrue(Path(plan["source"]).is_dir())

    def test_visibility_hook_fallback_and_empty_view(self) -> None:
        with self.assertRaises(ValueError):
            lb_ascendc.LiberoTileVisibility(csr="cpp")

        backend = lb_ascendc.LiberoTileVisibility(library=None, cpu_library=None, csr="device")
        self.assertFalse(backend.can_handle(torch.device("cpu"), glfixed.MSAA4_FLIPY))
        self.assertFalse(backend.can_handle(SimpleNamespace(type="npu"), glfixed.MSAA4_FLIPY))
        backend.cpu = lambda *a: None
        self.assertTrue(backend.can_handle(torch.device("cpu"), lb_csr.OFFSETS))
        self.assertFalse(backend.can_handle(torch.device("cpu"), glfixed.MSAA4))

        # Rewritten vis_ms with unavailable CPU library must cleanly fall back to PyTorch tail.
        unbacked = lb_ascendc.LiberoTileVisibility(library=None, cpu_library=None, csr="device")
        fn, digest = lb_ascendc.build_candidate(glfixed_fast.vis_ms, unbacked)
        self.assertTrue(callable(fn))
        self.assertEqual(len(digest), 64)

        V = torch.tensor([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0], [0.0, 0.5, 2.0]], dtype=torch.float32)
        vobj = torch.zeros(3, dtype=torch.long)
        F = torch.tensor([[0, 1, 2]], dtype=torch.long)
        poses = torch.eye(4, dtype=torch.float32)[None]
        Twc = torch.eye(4, dtype=torch.float32)
        K = (32.0, 32.0, 8.0, 8.0)
        z_ref, t_ref = glfixed_fast.vis_ms(raster, V, vobj, F, poses, Twc, K, 16, 16, 0.1, offs=glfixed.MSAA4_FLIPY, dtype=torch.float32)
        z_got, t_got = fn(raster, V, vobj, F, poses, Twc, K, 16, 16, 0.1, offs=glfixed.MSAA4_FLIPY, dtype=torch.float32)
        self.assertTrue(torch.equal(z_ref, z_got))
        self.assertTrue(torch.equal(t_ref, t_got))

        # Empty view under csr="cpp" must return zero boxes (0, 4), never a dummy zero-sized box.
        unbacked.csr = "cpp"
        _, _, _, _, boxes = unbacked.device_prepare(
            torch.zeros((0, 3), dtype=torch.int64),
            torch.zeros((0, 6), dtype=torch.float32),
            torch.zeros((0, 3), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int64),
            16,
        )
        self.assertEqual(tuple(boxes.shape), (0, 4))

        # install() must automatically wire cull_exempt into glfixed_fast.vis_ms.
        orig_gff = glfixed_fast.vis_ms
        orig_g3 = glfast_lb3.vis2
        orig_ce = cull_exempt._vis_ms
        try:
            lb_ascendc.install(cull_exempt, library=None, cpu_library=None, csr="device", validate=False)
            self.assertIs(glfixed_fast.vis_ms, cull_exempt.vis_ms)
        finally:
            glfixed_fast.vis_ms = orig_gff
            glfast_lb3.vis2 = orig_g3
            cull_exempt._vis_ms = orig_ce

    def test_sapien2_no_material_sentinel(self) -> None:
        episode = SimpleNamespace(
            triangle_materials=None,
            materials={"materials": [{"base_color": [0.2, 0.4, 0.6, 1.0], "emission": [0.9, 0.8, 0.7]}]},
            material_textures=[(None, None)],
            scene="synthetic.npz",
        )
        pack = {
            "V": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            "F": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64),
        }
        data = {
            "uv": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
            "tri_mat": np.array([-1, 0], dtype=np.int32),
        }
        base, emission, _, _, slots, _ = sapien_materials._sapien2(episode, pack, data, torch.device("cpu"))
        np.testing.assert_allclose(base[0], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(emission[0], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(slots[0], [-1, -1])
        np.testing.assert_allclose(base[1], [0.2, 0.4, 0.6])
        np.testing.assert_allclose(emission[1], [0.9, 0.8, 0.7])

    def test_shell_scripts_syntax_and_dry_run(self) -> None:
        scripts = [
            REPO_ROOT / "scripts/build_npu_ops.sh",
            REPO_ROOT / "scripts/run_demo.sh",
            REPO_ROOT / "scripts/run_check.sh",
        ]
        for script in scripts:
            with self.subTest(script=script.name):
                self.assertTrue(os.access(script, os.X_OK), f"{script} is not executable")
                subprocess.run(["bash", "-n", str(script)], check=True)
                env = os.environ.copy()
                env["DRY_RUN"] = "1"
                res = subprocess.run([str(script)], env=env, capture_output=True, text=True, check=True)
                self.assertIn("[DRY_RUN]", res.stdout)
        subprocess.run(
            ["bash", "-n", str(REPO_ROOT / "src/torchgraphics/npu_raster/custom_op/project/build.sh")],
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
