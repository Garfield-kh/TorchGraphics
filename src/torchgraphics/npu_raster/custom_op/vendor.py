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

"""Build and install the TorchGraphics Ascend C / ACLNN operator package.

The CMake utility scripts and installer skeleton are copied at build time from the
host's installed CANN toolkit (``tools/op_project_templates/ascendc/customize``)
so no third-party packaging tools are vendored in this repository.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

_BUILD_AND_INSTALL = """
set -euo pipefail
cann_path=$1
install_dir=$2
if [ -f "$cann_path/set_env.sh" ]; then
    set +u
    source "$cann_path/set_env.sh"
    set -u
elif [ -f "$cann_path/bin/setenv.bash" ]; then
    set +u
    source "$cann_path/bin/setenv.bash"
    set -u
fi
export ASCEND_HOME_PATH="$cann_path"
export BASE_LIBS_PATH="$cann_path"
bash build.sh
shopt -s nullglob
packages=(build_out/custom_*.run)
if [ "${#packages[@]}" -eq 0 ]; then
    echo "No custom_*.run package produced under build_out/" >&2
    exit 1
fi
for package in "${packages[@]}"; do
    bash "$package" --install-path="$install_dir"
done
"""


def _resolve_cann_template(cann_path: Path) -> tuple[Path, Path]:
    """Return ``(resolved_cann_root, template_root)`` for the host CANN installation."""
    candidates = [
        (cann_path, cann_path / "tools/op_project_templates/ascendc/customize"),
        (
            cann_path / "ascend-toolkit/latest",
            cann_path / "ascend-toolkit/latest/tools/op_project_templates/ascendc/customize",
        ),
    ]
    for root, cand in candidates:
        if (cand / "cmake").is_dir() and (cand / "scripts").is_dir():
            return root.resolve(), cand.resolve()
    raise FileNotFoundError(
        f"CANN Ascend C operator template not found under {cann_path}. "
        "Install CANN Toolkit (tested on CANN 8.5.2 / 9.1.0) and pass --cann-path <CANN_ROOT>."
    )


def build_vendor(
    source,
    output,
    cann_path,
    *,
    jobs: int = 4,
    compute_unit: str = "ascend910b",
    dry_run: bool = False,
):
    """Assemble and compile the Ascend ACLNN rasterization operator vendor directory."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    cann_root = Path(cann_path).resolve()
    project = output / "project"
    install = output / "custom_op"
    vendor = install / "vendors/customize"

    if dry_run:
        return {
            "dry_run": True,
            "source": str(source),
            "cann_path": str(cann_root),
            "expected_template": str(cann_root / "tools/op_project_templates/ascendc/customize"),
            "compute_unit": compute_unit,
            "project_dir": str(project),
            "install_dir": str(install),
            "vendor_dir": str(vendor),
            "jobs": int(jobs),
        }

    if project.exists() or install.exists():
        raise ValueError(f"Choose a new build output directory: {output}")

    missing_opc_deps = [pkg for pkg in ("decorator", "attrs", "cloudpickle") if importlib.util.find_spec(pkg) is None]
    if missing_opc_deps:
        raise RuntimeError(
            f"CANN opc kernel compiler requires Python packages {missing_opc_deps} in {sys.executable}. "
            f"Install them first (e.g. `{sys.executable} -m pip install {' '.join(missing_opc_deps)}`)."
        )

    resolved_cann_root, template_root = _resolve_cann_template(cann_root)
    copytree(source, project)
    copytree(template_root / "cmake", project / "cmake", dirs_exist_ok=True)
    copytree(template_root / "scripts", project / "scripts", dirs_exist_ok=True)
    install.mkdir(parents=True)

    env = os.environ.copy()
    env.pop("CC", None)
    env.pop("CXX", None)
    env.setdefault("ASCEND_CUSTOM_OPP_PATH", "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["TORCHGRAPHICS_COMPUTE_UNIT"] = compute_unit
    if jobs is not None:
        env["TORCHGRAPHICS_OP_JOBS"] = str(jobs)
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(jobs)
        env["MAKEFLAGS"] = f"-j{jobs}"

    log = output / "build.log"
    try:
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(
                ["bash", "-ec", _BUILD_AND_INSTALL, "custom-opp-build", str(resolved_cann_root), str(install)],
                cwd=project,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=3600,
            )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"CANN build or install failed. See {log}") from exc

    if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
        raise RuntimeError(f"CANN vendor library is missing. See {log}")
    return vendor
