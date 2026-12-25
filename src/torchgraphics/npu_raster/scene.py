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

"""Scene and camera-view input contracts for batched Ascend NPU rasterization."""

from dataclasses import dataclass

import numpy as np

from .runtime.manifest import validate_camera_layout, validate_pose_layout


RESOLUTION = (256, 256)
SAMPLE_OFFSETS = ((0.375, 0.875), (0.875, 0.625), (0.125, 0.375), (0.625, 0.125))
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


@dataclass(frozen=True)
class Frame:
    index: int
    camera: str
    poses: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray

    def __post_init__(self):
        if self.index < 0 or self.camera not in CAMERAS:
            raise ValueError("Expected a nonnegative frame index and non-empty camera name")
        validate_pose_layout(self.poses.shape)
        if not self.poses.shape[0]:
            raise ValueError(f"Expected poses with shape (entities, 4, 4), got {self.poses.shape}")
        validate_camera_layout(self.world_from_camera.shape, self.intrinsics.shape)
        for name, buffer in (
            ("poses", self.poses),
            ("world_from_camera", self.world_from_camera),
            ("intrinsics", self.intrinsics),
        ):
            if buffer.dtype not in (np.float32, np.float64) or not np.isfinite(buffer).all():
                raise ValueError(f"{name} must contain finite float32 or float64 values")
        if not np.all(self.intrinsics[:2] > 0):
            raise ValueError("Camera focal lengths must be positive")

    def arrays(self):
        return {
            "frame": np.asarray(self.index, dtype=np.int64),
            "camera": np.asarray(self.camera),
            "poses": self.poses,
            "world_from_camera": self.world_from_camera,
            "intrinsics": self.intrinsics,
        }


@dataclass(frozen=True, slots=True)
class CameraView:
    name: str
    intrinsics: tuple[float, float, float, float]
    world_from_camera: np.ndarray
    height: int
    width: int
    cull: float = 0.0
    near: float | None = None
    cull_exempt: bool = True
    far: float | None = None


@dataclass(frozen=True, slots=True)
class BatchFrame:
    step: int
    poses: np.ndarray
    views: tuple[CameraView, ...]
    entity_rgb: np.ndarray | None = None


def frame_filename(step: int, camera: str) -> str:
    return f"frame{step}_{camera.replace('/', '__')}.npz"


def pose7_to_mat(poses: np.ndarray, *, normalize: bool) -> np.ndarray:
    """Convert body-frame xyz + wxyz poses using the exporter arithmetic."""
    p = np.asarray(poses, np.float64)
    q = p[..., 3:]
    if normalize:
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    matrices = np.zeros(p.shape[:-1] + (4, 4))
    matrices[..., 3, 3] = 1
    matrices[..., 0, 0] = 1 - 2 * (y * y + z * z)
    matrices[..., 0, 1] = 2 * (x * y - w * z)
    matrices[..., 0, 2] = 2 * (x * z + w * y)
    matrices[..., 1, 0] = 2 * (x * y + w * z)
    matrices[..., 1, 1] = 1 - 2 * (x * x + z * z)
    matrices[..., 1, 2] = 2 * (y * z - w * x)
    matrices[..., 2, 0] = 2 * (x * z - w * y)
    matrices[..., 2, 1] = 2 * (y * z + w * x)
    matrices[..., 2, 2] = 1 - 2 * (x * x + y * y)
    matrices[..., :3, 3] = p[..., :3]
    return matrices
