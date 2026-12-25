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

"""Common input layouts and run metadata for the Ascend NPU rasterizer backend."""

import hashlib
from pathlib import Path


def validate_pose_layout(shape):
    if len(shape) != 3 or shape[1:] != (4, 4):
        raise ValueError(f"Expected poses with shape (entities, 4, 4), got {shape}")


def validate_camera_layout(transform_shape, intrinsics_shape):
    if transform_shape != (4, 4) or intrinsics_shape != (4,):
        raise ValueError("Expected a (4, 4) world-from-camera matrix and (fx, fy, cx, cy)")


def file_sha256(path):
    """Stream-hash a file with SHA-256 (compatible with Python 3.10+)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def native_source_sha256():
    """Fingerprint the Ascend C / CMake sources packaged for the Ascend NPU rasterizer backend."""
    project = Path(__file__).resolve().parents[1] / "custom_op" / "project"
    if not project.is_dir():
        return {}
    suffixes = {".cpp", ".h", ".json", ".sh", ".txt"}
    return {
        path.relative_to(project.parent.parent).as_posix(): file_sha256(path)
        for path in sorted(project.rglob("*"))
        if path.is_file() and (path.suffix in suffixes or path.name == "CMakeLists.txt")
    }


def batch_source_sha256():
    """Fingerprint the Python and native sources used by the Ascend NPU rasterizer."""
    source = Path(__file__).resolve().parents[1]
    hashes = {
        path.relative_to(source).as_posix(): file_sha256(path)
        for path in sorted(source.rglob("*.py"))
        if "project" not in path.relative_to(source).parts
    }
    hashes.update(native_source_sha256())
    return hashes


def render_metadata(mode, frames, cameras, image_sizes, batch_sizes, timing_scope):
    """Describe the ordered output views and how their timings were collected."""
    if not frames or any(type(frame) is not int or frame < 0 for frame in frames):
        raise ValueError("Expected nonnegative frame indexes")
    if not cameras or any(not isinstance(camera, str) or not camera for camera in cameras) or len(set(cameras)) != len(cameras):
        raise ValueError("Expected distinct camera names")
    if (
        len(image_sizes) != len(cameras)
        or any(len(size) != 2 or any(type(side) is not int or side <= 0 for side in size) for size in image_sizes)
    ):
        raise ValueError("Expected a positive height and width for each camera")
    if (
        not batch_sizes
        or any(type(size) is not int or size <= 0 for size in batch_sizes)
        or sum(batch_sizes) != len(cameras)
    ):
        raise ValueError("Batch sizes must account for every camera")
    return {
        "mode": mode,
        "frames": list(frames),
        "camera_order": list(cameras),
        "camera_batch_sizes": list(batch_sizes),
        "views": [
            {"camera": camera, "resolution": list(size)}
            for camera, size in zip(cameras, image_sizes, strict=True)
        ],
        "timing_scope": timing_scope,
    }
