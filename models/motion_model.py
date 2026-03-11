"""
motion_model.py - Per-cluster 2D linear velocity model for event warping.

Following the MATLAB reference (EV-MotionSeg), each cluster k has 2 parameters:
    theta_k = (vel_x, vel_y)   — linear velocity in pixels/timestamp-unit

Given an event (x_i, y_i, t_i), warping to reference time t_ref:
    x'_i = x_i - vel_x * (t_i - t_ref)
    y'_i = y_i - vel_y * (t_i - t_ref)

Initialization via SAE (Surface of Active Events) optical flow + K-means.
"""

import torch
import numpy as np


def warp_events(events: torch.Tensor, theta: torch.Tensor,
                ref_time: float) -> torch.Tensor:
    """Warp events according to each cluster's linear velocity.

    Args:
        events:   (N, 4) float tensor [x, y, p, t]
        theta:    (K, 2) velocity parameters [vel_x, vel_y] per cluster
        ref_time: reference timestamp

    Returns:
        warped_xy: (K, N, 2) — warped (x', y') for each cluster
    """
    x = events[:, 0]  # (N,)
    y = events[:, 1]  # (N,)
    t = events[:, 3]  # (N,)
    dt = t - ref_time  # (N,)

    vel_x = theta[:, 0]  # (K,)
    vel_y = theta[:, 1]  # (K,)

    # x' = x - vel_x * dt,  y' = y - vel_y * dt
    x_warped = x.unsqueeze(0) - vel_x.unsqueeze(1) * dt.unsqueeze(0)  # (K, N)
    y_warped = y.unsqueeze(0) - vel_y.unsqueeze(1) * dt.unsqueeze(0)  # (K, N)

    warped_xy = torch.stack([x_warped, y_warped], dim=-1)  # (K, N, 2)
    return warped_xy


def initialize_theta_kmeans(events: torch.Tensor, K: int, H: int, W: int,
                            thres_max_px_per_unit: float = 0.1,
                            thres_max_delta_t: float = 5000.0):
    """Initialize velocity parameters using SAE optical flow + K-means.

    Follows the MATLAB initializeClusters function:
    1. Build SAE (Surface of Active Events) — per-pixel latest timestamp
    2. Compute spatial gradients of SAE → estimate optical flow
    3. K-means on optical flow vectors → cluster centers
    4. Velocity = 1 / cluster_center (inverse of dt/dx)

    Also builds a per-pixel cluster label map from the K-means result,
    which can be used to initialize per-event assignment probabilities.

    Args:
        events:  (N, 4) tensor [x, y, p, t] — raw timestamps (not normalized)
        K:       number of clusters
        H, W:    image dimensions
        thres_max_px_per_unit: max velocity threshold (set large to avoid clipping)
        thres_max_delta_t:     max temporal gradient for valid flow

    Returns:
        theta:     (K, 2) initial velocity parameters [vel_x, vel_y]
        label_map: (H, W) int tensor, per-pixel cluster label (0..K-1).
                   -1 means no valid flow at that pixel.
    """
    events_np = events.cpu().numpy()
    x = events_np[:, 0].astype(np.int32)
    y = events_np[:, 1].astype(np.int32)
    t = events_np[:, 3]

    # Build SAE: per-pixel latest timestamp
    SAE = np.zeros((H, W), dtype=np.float64)
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x_v, y_v, t_v = x[valid], y[valid], t[valid]
    # Vectorized SAE build using np.maximum.at
    np.maximum.at(SAE, (y_v, x_v), t_v)

    # Spatial gradients of SAE
    diff_row = np.diff(SAE, axis=0)  # (H-1, W) — dy direction
    diff_col = np.diff(SAE, axis=1)  # (H, W-1) — dx direction

    # Vectorized collection of valid optical flow vectors
    # Build masks for the valid region (H-1) x (W-1)
    sae_crop = SAE[:H-1, :W-1]
    sae_down = SAE[1:H, :W-1]   # SAE[row+1, col]
    sae_right = SAE[:H-1, 1:W]  # SAE[row, col+1]
    dr = diff_row[:, :W-1]      # diff_row cropped to (H-1, W-1)
    dc = diff_col[:H-1, :]      # diff_col cropped to (H-1, W-1)

    flow_valid = (
        (sae_crop != 0) & (dr != 0) & (dc != 0) &
        (dr != dc) & (sae_down != 0) & (sae_right != 0) &
        (np.abs(dr) <= thres_max_delta_t) &
        (np.abs(dc) <= thres_max_delta_t)
    )

    optical_flow_arr = np.column_stack([dr[flow_valid], dc[flow_valid]])

    # Initialize label map: -1 = unknown
    label_map = np.full((H, W), -1, dtype=np.int32)

    if len(optical_flow_arr) < K:
        print(f"  [init] Only {len(optical_flow_arr)} flow vectors, using zero init")
        return torch.zeros(K, 2), torch.tensor(label_map, dtype=torch.long)

    # K-means clustering on optical flow
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=K, n_init=2, random_state=42)
    kmeans.fit(optical_flow_arr)
    cluster_centers = kmeans.cluster_centers_  # (K, 2) — [dt/dy, dt/dx]

    # Write K-means labels into label_map at valid pixel positions
    # flow_valid is (H-1, W-1) boolean; labels correspond to True positions
    flow_rows, flow_cols = np.where(flow_valid)
    label_map[flow_rows, flow_cols] = kmeans.labels_

    # Velocity = 1 / cluster_center  (pixels per time unit)
    theta_np = np.zeros((K, 2))
    for i in range(K):
        dt_dy = cluster_centers[i, 0]
        dt_dx = cluster_centers[i, 1]

        vel_y = 1.0 / dt_dy if dt_dy != 0 else 0.0
        vel_x = 1.0 / dt_dx if dt_dx != 0 else 0.0

        if abs(vel_y) > thres_max_px_per_unit or np.isinf(vel_y):
            vel_y = 0.0
        if abs(vel_x) > thres_max_px_per_unit or np.isinf(vel_x):
            vel_x = 0.0

        theta_np[i] = [vel_x, vel_y]

    n_labeled = (label_map >= 0).sum()
    print(f"  [init] K-means on {len(optical_flow_arr)} flow vectors -> theta = {theta_np}")
    print(f"  [init] Label map: {n_labeled}/{H*W} pixels labeled ({100*n_labeled/(H*W):.1f}%)")
    return torch.tensor(theta_np, dtype=torch.float32), torch.tensor(label_map, dtype=torch.long)
