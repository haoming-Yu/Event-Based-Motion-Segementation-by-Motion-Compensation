"""
SelfCaptureDataset: PyTorch Dataset for loading self-captured event camera data
with paired RGB and depth frames.

Data layout:
    data_root/                          # e.g. "data/self_capture"
        <scene_1>/                      # e.g. "fan"
            event/
                000000.h5               # h5 file with 'events' dataset: structured array (x, y, p, t)
                000001.h5
                ...
            frame/
                000000_rgb.jpg          # RGB image  (H, W, 3) uint8
                000000_depth.png        # Depth map  (H, W)    uint16
                000001_rgb.jpg
                000001_depth.png
                ...
        <scene_2>/
            event/
                ...
            frame/
                ...
"""

import os
import glob
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


class SelfCaptureDataset(Dataset):
    """Dataset that loads event streams, RGB images, and depth maps from
    one or more self-captured scenes.

    Each sample returns a dict with:
        - "events"   : (N, 4) float32 tensor  [x, y, p, t]   (variable length)
        - "rgb"      : (3, H, W) float32 tensor  [0, 1]
        - "depth"    : (1, H, W) float32 tensor  (raw uint16 values converted to float)
        - "scene"    : str - scene name (e.g. "fan")
        - "index"    : int - the frame index within this scene
    """

    def __init__(
        self,
        data_root: str,
        scenes: Optional[List[str]] = None,
        transform: Optional[object] = None,
        normalize_time: bool = True,
    ) -> None:
        """
        Args:
            data_root:      Path to the self_capture folder, e.g. "data/self_capture".
            scenes:         List of scene names to include, e.g. ["fan"].
                            If None, all sub-folders under data_root are used.
            transform:      Optional transform applied to (rgb, depth) pair.
            normalize_time: If True, normalize event timestamps to [0, 1] per sample.
        """
        super().__init__()
        self.data_root = data_root
        self.transform = transform
        self.normalize_time = normalize_time

        # Discover scenes
        if scenes is None:
            scenes = sorted([
                d for d in os.listdir(data_root)
                if os.path.isdir(os.path.join(data_root, d))
            ])
        if len(scenes) == 0:
            raise FileNotFoundError(
                f"No scene folders found under {data_root}"
            )

        # Build a flat sample list: [(scene_name, frame_idx), ...]
        self.samples: List[Tuple[str, int]] = []
        self.scene_dirs: Dict[str, Dict[str, str]] = {}  # scene -> {"event": ..., "frame": ...}

        for scene in scenes:
            scene_dir = os.path.join(data_root, scene)
            event_dir = os.path.join(scene_dir, "event")
            frame_dir = os.path.join(scene_dir, "frame")

            if not os.path.isdir(event_dir):
                raise FileNotFoundError(f"Missing event dir: {event_dir}")
            if not os.path.isdir(frame_dir):
                raise FileNotFoundError(f"Missing frame dir: {frame_dir}")

            self.scene_dirs[scene] = {"event": event_dir, "frame": frame_dir}

            # Discover all event h5 files in this scene
            event_files = sorted(glob.glob(os.path.join(event_dir, "*.h5")))
            if len(event_files) == 0:
                raise FileNotFoundError(
                    f"No .h5 event files found in {event_dir}"
                )

            for ef in event_files:
                basename = os.path.splitext(os.path.basename(ef))[0]  # e.g. "000042"
                frame_idx = int(basename)

                # Verify matching frame files exist
                rgb_path = os.path.join(frame_dir, f"{frame_idx:06d}_rgb.jpg")
                depth_path = os.path.join(frame_dir, f"{frame_idx:06d}_depth.png")
                if not os.path.isfile(rgb_path):
                    raise FileNotFoundError(f"Missing RGB frame: {rgb_path}")
                if not os.path.isfile(depth_path):
                    raise FileNotFoundError(f"Missing depth frame: {depth_path}")

                self.samples.append((scene, frame_idx))

        print(
            f"[SelfCaptureDataset] Loaded {len(self)} samples "
            f"from {len(self.scene_dirs)} scene(s): {list(self.scene_dirs.keys())}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------
    def _load_events(self, scene: str, idx: int) -> np.ndarray:
        """Load events from an h5 file and return (N, 4) float64 array [x, y, p, t]."""
        h5_path = os.path.join(self.scene_dirs[scene]["event"], f"{idx:06d}.h5")
        with h5py.File(h5_path, "r") as f:
            raw = f["events"][:]  # structured array with fields x, y, p, t
        events = np.stack(
            [raw["x"].astype(np.float64),
             raw["y"].astype(np.float64),
             raw["p"].astype(np.float64),
             raw["t"].astype(np.float64)],
            axis=-1,
        )  # (N, 4)
        return events

    def _load_rgb(self, scene: str, idx: int) -> np.ndarray:
        """Load RGB image as (H, W, 3) uint8 numpy array."""
        rgb_path = os.path.join(self.scene_dirs[scene]["frame"], f"{idx:06d}_rgb.jpg")
        return np.array(Image.open(rgb_path).convert("RGB"))

    def _load_depth(self, scene: str, idx: int) -> np.ndarray:
        """Load depth map as (H, W) uint16 numpy array."""
        depth_path = os.path.join(self.scene_dirs[scene]["frame"], f"{idx:06d}_depth.png")
        return np.array(Image.open(depth_path))

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> Dict[str, object]:
        scene, idx = self.samples[index]

        # --- Events ---
        events = self._load_events(scene, idx)  # (N, 4) float64
        if self.normalize_time and events.shape[0] > 0:
            t_min = events[:, 3].min()
            t_max = events[:, 3].max()
            if t_max > t_min:
                events[:, 3] = (events[:, 3] - t_min) / (t_max - t_min)
            else:
                events[:, 3] = 0.0
        events = torch.from_numpy(events).float()  # (N, 4)

        # --- RGB ---
        rgb = self._load_rgb(scene, idx)  # (H, W, 3) uint8
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0  # (3, H, W)

        # --- Depth ---
        depth = self._load_depth(scene, idx)  # (H, W) uint16
        depth = torch.from_numpy(depth.astype(np.float32)).unsqueeze(0)  # (1, H, W)

        # --- Optional transform ---
        if self.transform is not None:
            rgb, depth = self.transform(rgb, depth)

        return {
            "events": events,
            "rgb": rgb,
            "depth": depth,
            "scene": scene,
            "index": idx,
        }

    def __repr__(self) -> str:
        return (
            f"SelfCaptureDataset(data_root='{self.data_root}', "
            f"scenes={list(self.scene_dirs.keys())}, "
            f"num_samples={len(self)})"
        )
