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

"""Read a frozen Guava camera observation and its exported scene."""

import json
from pathlib import Path

import numpy as np

from ..runtime.manifest import validate_camera_layout, validate_pose_layout

from ..scene import CameraView, BatchFrame


class Snapshot:
    benchmark = "guava"
    texture_store = None
    steps = 1

    def __init__(self, pairs_root: Path, episode_id: str):
        episode = Path(episode_id)
        if episode.is_absolute() or not episode.parts or ".." in episode.parts:
            raise ValueError("Guava episode must be a snapshot directory relative to --pairs-root")
        root = pairs_root / episode
        self.id = episode.as_posix()
        self.provenance_path = root / "export_provenance.json"
        self.completed_path = root / "completed.json"
        self.frame_path = root / "render_input.npz"
        scene = Path(json.loads(self.provenance_path.read_text())["scene"])
        if scene.is_absolute() or not scene.parts or ".." in scene.parts:
            raise ValueError(f"Invalid scene directory in {self.provenance_path}")
        self.geometry = root / scene / "pack.npz"
        self.scene = root / scene / "texpack.npz"
        camera = json.loads(self.completed_path.read_text())["camera"]
        with np.load(self.frame_path) as data:
            poses, transform, intrinsics = data["poses"], data["Twc"], data["K"]
            self.height, self.width = int(data["H"]), int(data["W"])
        try:
            validate_pose_layout(poses.shape)
            validate_camera_layout(transform.shape, intrinsics.shape)
        except ValueError as exc:
            raise ValueError(f"{self.frame_path}: {exc}") from exc
        self.poses = poses[None]
        self.cameras = {
            camera: CameraView(camera, tuple(map(float, intrinsics)), transform, self.height, self.width)
        }

    def frame(self, step: int, cameras: tuple[str, ...]) -> BatchFrame:
        if step != 0:
            raise ValueError("A Guava snapshot contains frame 0")
        return BatchFrame(step, self.poses[0], tuple(self.cameras[camera] for camera in cameras))

    def input_files(self) -> tuple[Path, ...]:
        return self.provenance_path, self.completed_path, self.frame_path, self.geometry, self.scene
