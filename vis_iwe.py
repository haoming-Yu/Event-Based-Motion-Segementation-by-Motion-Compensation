"""
vis_iwe.py - Generate an Image of Warped Events (IWE) for each sample
using SelfCaptureDataset, and save to <scene>/event_vis/
"""

import os
import argparse

import numpy as np
from PIL import Image
from tqdm import tqdm

from dataloader import SelfCaptureDataset


def events_to_iwe(events: np.ndarray, H: int, W: int) -> np.ndarray:
    """Accumulate events into an Image of Warped Events (IWE).

    Args:
        events: (N, 4) array with columns [x, y, p, t].
                p is expected to be 0 or 1 (negative / positive).
        H, W:   Height and width of the output image.

    Returns:
        iwe: (H, W) float64 array - accumulated event count image.
             Positive events are +1, negative events (p==0) are -1.
    """
    iwe = np.zeros((H, W), dtype=np.float64)

    x = events[:, 0].astype(np.int32)
    y = events[:, 1].astype(np.int32)
    p = events[:, 2]  # 0 or 1

    # Clamp to valid range
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, p = x[valid], y[valid], p[valid]

    # Convert polarity: 0 -> -1, 1 -> +1
    pol = np.where(p > 0, 1.0, -1.0)

    # Accumulate with np.add.at (handles duplicate indices correctly)
    np.add.at(iwe, (y, x), pol)

    return iwe


def iwe_to_image(iwe: np.ndarray) -> np.ndarray:
    """Convert an IWE to a visualizable uint8 RGB image (Prophesee style).

    - ON  events (positive) → red   (255, 0, 0)
    - OFF events (negative) → blue  (0, 0, 255)
    - Background            → black (0, 0, 0)

    Returns:
        (H, W, 3) uint8 array.
    """
    H, W = iwe.shape
    img = np.zeros((H, W, 3), dtype=np.uint8)  # black background

    # Normalize positive and negative parts separately
    pos = np.clip(iwe, 0, None)
    neg = np.clip(-iwe, 0, None)

    if pos.max() > 0:
        pos = pos / pos.max()  # [0, 1]
    if neg.max() > 0:
        neg = neg / neg.max()  # [0, 1]

    # ON events (positive polarity): red
    img[:, :, 0] = np.clip(pos * 255, 0, 255).astype(np.uint8)

    # OFF events (negative polarity): blue
    img[:, :, 2] = np.clip(neg * 255, 0, 255).astype(np.uint8)

    return img


def parse_args():
    parser = argparse.ArgumentParser(description="Generate IWE visualizations from event h5 files.")
    parser.add_argument("--scene", type=str, required=True,
                        help="Scene name under data/self_capture/, e.g. 'fan'")
    parser.add_argument("--data-root", type=str, default="data/self_capture",
                        help="Root directory of self_capture data (default: data/self_capture)")
    parser.add_argument("--height", type=int, default=720,
                        help="Event camera height (default: 720)")
    parser.add_argument("--width", type=int, default=1280,
                        help="Event camera width (default: 1280)")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Use SelfCaptureDataset to load data (no time normalization for IWE) ---
    dataset = SelfCaptureDataset(
        data_root=args.data_root,
        scenes=[args.scene],
        normalize_time=False,
    )

    out_dir = os.path.join(args.data_root, args.scene, "event_vis")
    os.makedirs(out_dir, exist_ok=True)

    H, W = args.height, args.width
    print(f"Resolution: {H}x{W} | Output: {out_dir}/")

    for i in tqdm(range(len(dataset)), desc="Generating IWE"):
        sample = dataset[i]
        events = sample["events"].numpy()  # (N, 4) float32 [x, y, p, t]
        idx = sample["index"]

        iwe = events_to_iwe(events, H, W)
        img = iwe_to_image(iwe)
        out_path = os.path.join(out_dir, f"{idx:06d}_iwe.png")
        Image.fromarray(img).save(out_path)

    print(f"Done. All IWE images saved to {out_dir}/")


if __name__ == "__main__":
    main()
