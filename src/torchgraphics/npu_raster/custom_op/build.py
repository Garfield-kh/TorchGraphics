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

"""Compile the TorchGraphics Ascend C / ACLNN batched rasterization operator package."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .vendor import build_vendor

_PROJECT = Path(__file__).with_name("project")


def build(output, cann_path, *, jobs: int = 4, compute_unit: str = "ascend910b", dry_run: bool = False):
    if jobs < 1:
        raise ValueError("Expected a positive job count")
    return build_vendor(_PROJECT, output, cann_path, jobs=jobs, compute_unit=compute_unit, dry_run=dry_run)


def _default_cann_path() -> str:
    for candidate in (
        os.environ.get("ASCEND_HOME_PATH"),
        os.environ.get("ASCEND_TOOLKIT_HOME"),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ):
        if candidate and Path(candidate).is_dir():
            return candidate
    return "/usr/local/Ascend/cann-8.5.2"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, prog="torchgraphics-build-ops")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cann-path",
        default=_default_cann_path(),
    )
    parser.add_argument("--jobs", type=int, default=4, help="CMake parallel jobs (default: 4)")
    parser.add_argument(
        "--compute-unit",
        default=os.environ.get("ASCEND_COMPUTE_UNIT") or "ascend910b",
        help="ASCEND_COMPUTE_UNIT passed to CMake for Ascend ACLNN rasterization kernels (default: ascend910b)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print build plan without running CMake")
    args = parser.parse_args(argv)
    try:
        product = build(
            args.output,
            args.cann_path,
            jobs=args.jobs,
            compute_unit=args.compute_unit,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"torchgraphics-build-ops: {exc}\n")
    if isinstance(product, dict):
        print(json.dumps(product, indent=2))
    else:
        print(product)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
