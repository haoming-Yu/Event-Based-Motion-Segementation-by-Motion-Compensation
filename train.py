"""
train.py – Event-based motion segmentation by motion compensation.

Follows the MATLAB EV-MotionSeg reference implementation, extended with:
  - Noise cluster (last cluster) absorbing unexplainable events
  - Block-level spatial majority-vote for coherent region assignment
  - Cross-slice label alignment (sort by theta vx for consistent coloring)
  - Side-by-side RGB + segmentation visualization

For each sample (inter-frame events), slices the event stream and runs
EM-style optimization (E-step + block vote + IWE regeneration) to segment
events into K-1 motion clusters + 1 noise cluster.

Outputs:
  {frame}_seg.png      – combined segmentation (events colored by cluster)
  {frame}_concat.png   – side-by-side [RGB | segmentation]
  {frame}_k{k}.png     – per motion cluster
  {frame}_noise.png    – noise cluster
"""

import os
import argparse
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dataloader import SelfCaptureDataset
from models import MotionSegmenter
from models.event_utils import slice_events_by_count


def parse_args():
    parser = argparse.ArgumentParser(
        description="Event-based motion segmentation (EV-MotionSeg style)."
    )
    # Data
    parser.add_argument("--scene", type=str, required=True,
                        help="Scene name under data/self_capture/, e.g. 'fan'")
    parser.add_argument("--data-root", type=str, default="data/self_capture",
                        help="Root directory of self_capture data")
    parser.add_argument("--height", type=int, default=720,
                        help="Event camera height")
    parser.add_argument("--width", type=int, default=1280,
                        help="Event camera width")
    # Segmentation
    parser.add_argument("--K", type=int, default=3,
                        help="Total number of clusters (K-1 motion + 1 noise)")
    parser.add_argument("--num-events-per-slice", type=int, default=30000,
                        help="Number of events per optimization slice")
    parser.add_argument("--max-iter", type=int, default=50,
                        help="Number of EM iterations per slice")
    parser.add_argument("--block-size", type=int, default=40,
                        help="Block size for spatial majority-vote coherence (0=disable)")
    parser.add_argument("--noise-percentile", type=float, default=10.0,
                        help="Percentile of max-score below which events become noise (0=disable)")
    parser.add_argument("--thres-max-px-per-unit", type=float, default=0.1,
                        help="Max velocity threshold for K-means init")
    parser.add_argument("--thres-max-delta-t", type=float, default=5000.0,
                        help="Max temporal gradient for SAE flow estimation")
    parser.add_argument("--thres-min-evt", type=int, default=1000,
                        help="Min events required for segmentation")
    # Runtime
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda / cpu)")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Max number of samples to process (0=all)")
    parser.add_argument("--start-idx", type=int, default=0,
                        help="Start sample index (skip first N samples)")
    parser.add_argument("--no-concat", action="store_true",
                        help="Disable side-by-side RGB+seg output")
    parser.add_argument("--no-per-cluster", action="store_true",
                        help="Disable per-cluster output images")
    return parser.parse_args()


# ── Color palette for segmentation visualization ────────────────────
# Motion cluster colors (K-1 clusters), sorted by theta vx ascending:
#   cluster 0 = most negative vx (leftward motion) → red
#   cluster 1 = most positive vx (rightward motion) → blue
CLUSTER_COLORS = [
    (255, 50, 50),     # red
    (50, 50, 255),     # blue
    (50, 255, 50),     # green
    (255, 255, 50),    # yellow
    (255, 50, 255),    # magenta
    (50, 255, 255),    # cyan
    (255, 128, 0),     # orange
    (128, 0, 255),     # purple
]
NOISE_COLOR = (128, 128, 128)  # gray for noise cluster


def align_labels_across_slices(slice_results, slices, K, Km):
    """Align cluster labels across slices for consistent visualization.

    K-means assigns arbitrary indices per slice, so cluster 0 in one slice
    might correspond to cluster 1 in another. We sort motion clusters by
    ascending theta vx (horizontal velocity) so that:
        - cluster 0 = most leftward motion (negative vx)
        - cluster 1 = most rightward motion (positive vx)

    The noise cluster (index K-1) is untouched.

    Args:
        slice_results: list of per-slice result dicts
        slices:        list of (N_i, 4) event tensors
        K:             total clusters (including noise)
        Km:            number of motion clusters (K-1)

    Returns:
        all_events: (N_total, 4) tensor
        all_labels: (N_total,) tensor with aligned labels
    """
    all_events_list = []
    all_labels_list = []

    for sl, res in zip(slices, slice_results):
        labels = res["labels"].clone()  # (N,)
        theta = res["theta"]  # (Km, 2)

        # Sort motion clusters by theta[:, 0] (vx) ascending
        sort_idx = torch.argsort(theta[:, 0])  # (Km,) — ascending vx

        # Build permutation: old_label → new_label
        # sort_idx[new_k] = old_k → we want old_k → new_k
        perm = torch.zeros(Km, dtype=torch.long, device=labels.device)
        for new_k, old_k in enumerate(sort_idx):
            perm[old_k] = new_k

        # Remap motion cluster labels (0..Km-1)
        is_motion = labels < Km
        if is_motion.any():
            labels[is_motion] = perm[labels[is_motion]]

        # Noise cluster (K-1) stays unchanged
        all_events_list.append(sl.cpu())
        all_labels_list.append(labels.cpu())

    if len(all_events_list) > 0:
        return torch.cat(all_events_list, dim=0), torch.cat(all_labels_list, dim=0)
    return None, None


def labels_to_image(events, labels, K, H, W):
    """Render a segmentation image: each event colored by its cluster label.

    The last cluster (K-1) is the noise cluster, rendered in gray.
    """
    img = np.zeros((H, W, 3), dtype=np.uint8)
    x = events[:, 0].cpu().numpy().astype(np.int32)
    y = events[:, 1].cpu().numpy().astype(np.int32)
    lab = labels.cpu().numpy()

    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    for k in range(K):
        if k == K - 1:
            color = NOISE_COLOR  # noise cluster
        else:
            color = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        mask = valid & (lab == k)
        img[y[mask], x[mask]] = color

    return img


def cluster_to_image(events, labels, k, K, H, W):
    """Render a single cluster's events.

    k == K-1 → noise cluster (gray), otherwise motion cluster (colored).
    """
    img = np.zeros((H, W, 3), dtype=np.uint8)
    x = events[:, 0].cpu().numpy().astype(np.int32)
    y = events[:, 1].cpu().numpy().astype(np.int32)
    lab = labels.cpu().numpy()

    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if k == K - 1:
        color = NOISE_COLOR
    else:
        color = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
    mask = valid & (lab == k)
    img[y[mask], x[mask]] = color

    return img


def concat_rgb_seg(seg_img, rgb_tensor, H, W):
    """Side-by-side concatenation: [RGB | segmentation].

    The two sensors are not pixel-aligned, so we simply place them
    next to each other for reference.

    Args:
        seg_img:    (H, W, 3) uint8 segmentation image
        rgb_tensor: (3, H_rgb, W_rgb) float32 tensor [0, 1] from dataset
        H, W:       target event resolution (seg_img size)

    Returns:
        concat:  (H, 2*W, 3) uint8 side-by-side image
    """
    # Convert tensor (3, H_rgb, W_rgb) → numpy (H_rgb, W_rgb, 3) uint8
    rgb_np = (rgb_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    # Resize RGB to same height as seg for clean concatenation
    H_rgb, W_rgb = rgb_np.shape[:2]
    if H_rgb != H:
        scale = H / H_rgb
        new_w = int(W_rgb * scale)
        rgb_np = np.array(Image.fromarray(rgb_np).resize((new_w, H), Image.BILINEAR))
    # Pad or crop width to match W for uniform output
    W_rgb_cur = rgb_np.shape[1]
    if W_rgb_cur < W:
        pad = np.zeros((H, W - W_rgb_cur, 3), dtype=np.uint8)
        rgb_np = np.concatenate([rgb_np, pad], axis=1)
    elif W_rgb_cur > W:
        rgb_np = rgb_np[:, :W, :]

    return np.concatenate([rgb_np, seg_img], axis=1)


def main():
    args = parse_args()

    # ── 1. Load dataset (do NOT normalize timestamps — MATLAB uses raw) ──
    dataset = SelfCaptureDataset(
        data_root=args.data_root,
        scenes=[args.scene],
        normalize_time=False,  # MATLAB uses raw timestamps
    )
    print(dataset)

    H, W = args.height, args.width
    K = args.K
    Km = K - 1
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Resolution: {H}×{W} | Device: {device}")
    print(f"Clusters: {K} total ({Km} motion + 1 noise)")

    # ── 2. Setup segmenter ──────────────────────────────────────────
    segmenter = MotionSegmenter(
        K=K,
        H=H,
        W=W,
        num_events_per_slice=args.num_events_per_slice,
        max_iter=args.max_iter,
        block_size=args.block_size,
        noise_percentile=args.noise_percentile,
        thres_max_px_per_unit=args.thres_max_px_per_unit,
        thres_max_delta_t=args.thres_max_delta_t,
        thres_min_evt=args.thres_min_evt,
        device=str(device),
    )

    # ── 3. Output directories ───────────────────────────────────
    out_root = os.path.join(args.data_root, args.scene, "seg_vis")
    out_seg = os.path.join(out_root, "seg")
    out_concat = os.path.join(out_root, "concat")
    os.makedirs(out_seg, exist_ok=True)
    if not args.no_concat:
        os.makedirs(out_concat, exist_ok=True)
    if not args.no_per_cluster:
        out_cluster = os.path.join(out_root, "cluster")
        os.makedirs(out_cluster, exist_ok=True)
    print(f"Output: {out_root}/")

    # ── 4. Determine sample range ──────────────────────────────────
    total_samples = len(dataset)
    start = args.start_idx
    if args.max_samples > 0:
        end = min(start + args.max_samples, total_samples)
    else:
        end = total_samples
    num_samples = end - start

    print(f"\nProcessing samples [{start}, {end}) = {num_samples} frames")
    print(f"  slice={args.num_events_per_slice} events, "
          f"max_iter={args.max_iter}, block_size={args.block_size}, "
          f"noise_pct={args.noise_percentile}%\n")

    # ── 5. Process samples ──────────────────────────────────────────
    t_start = time.time()
    skipped = 0

    for sample_idx in tqdm(range(start, end), desc=f"{args.scene}"):
        sample = dataset[sample_idx]
        events = sample["events"]  # (N, 4) — raw timestamps
        frame_idx = sample["index"]
        rgb = sample.get("rgb", None)  # PIL Image or None

        if events.shape[0] < args.thres_min_evt:
            skipped += 1
            continue

        # Run segmentation
        slice_results = segmenter.segment(events)

        # Slice events (same slicing as segmenter) for label alignment
        slices = slice_events_by_count(events.to(device), args.num_events_per_slice)

        # Align labels across slices (sort by theta vx)
        all_events, all_labels = align_labels_across_slices(
            slice_results, slices, K, Km
        )

        if all_events is None:
            skipped += 1
            continue

        # ── Combined segmentation visualization ──
        seg_img = labels_to_image(all_events, all_labels, K, H, W)
        seg_path = os.path.join(out_seg, f"{frame_idx:06d}.png")
        Image.fromarray(seg_img).save(seg_path)

        # ── Side-by-side [RGB | seg] ──
        if not args.no_concat and rgb is not None:
            concat = concat_rgb_seg(seg_img, rgb, H, W)
            cat_path = os.path.join(out_concat, f"{frame_idx:06d}.png")
            Image.fromarray(concat).save(cat_path)

        # ── Per-cluster visualization ──
        if not args.no_per_cluster:
            for k in range(K):
                k_img = cluster_to_image(all_events, all_labels, k, K, H, W)
                suffix = "noise" if k == K - 1 else f"k{k}"
                k_path = os.path.join(out_cluster, f"{frame_idx:06d}_{suffix}.png")
                Image.fromarray(k_img).save(k_path)

        # Print summary for first few
        if sample_idx < start + 5:
            total_events = events.shape[0]
            n_slices = len(slice_results)
            parts = [f"Frame {frame_idx}: {total_events} events, {n_slices} slices |"]
            for k in range(K):
                n_k = (all_labels == k).sum().item()
                pct = 100 * n_k / len(all_labels) if len(all_labels) > 0 else 0
                label = "noise" if k == K - 1 else f"k{k}"
                parts.append(f"{label}={pct:.0f}%")
            tqdm.write("  " + " ".join(parts))

    elapsed = time.time() - t_start
    processed = num_samples - skipped
    fps = processed / elapsed if elapsed > 0 else 0

    print(f"\n{'='*60}")
    print(f"Done! {processed} frames processed, {skipped} skipped "
          f"(< {args.thres_min_evt} events)")
    print(f"Time: {elapsed:.1f}s ({fps:.1f} frames/sec)")
    print(f"Output: {out_root}/")
    print(f"  seg/          – segmentation (sequential viewing)")
    if not args.no_concat:
        print(f"  concat/       – side-by-side [RGB | seg]")
    if not args.no_per_cluster:
        print(f"  cluster/      – per-cluster images")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
