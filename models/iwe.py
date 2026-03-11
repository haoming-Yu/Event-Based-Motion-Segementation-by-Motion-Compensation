"""
iwe.py – Image of Warped Events (IWE) rendering.

Supports two modes:
  1. Round-nearest (MATLAB-style): rounds warped coords to nearest pixel, accumulates weights.
     This is the method used in the EV-MotionSeg MATLAB reference.
  2. Bilinear splatting: soft accumulation via bilinear interpolation (differentiable).
"""

import torch


def generate_iwe(warped_xy: torch.Tensor, P: torch.Tensor,
                 H: int, W: int) -> torch.Tensor:
    """Generate weighted IWE for each cluster using round-nearest accumulation.

    Matches the MATLAB generateIWE function exactly:
      For each event i in cluster k, round the warped position to nearest pixel
      and accumulate P(i,k) at that pixel location.

    Args:
        warped_xy:  (K, N, 2) warped event coordinates [x', y'] per cluster
        P:          (N, K) probability matrix — P[i, k] = prob event i belongs to cluster k
        H, W:       image dimensions

    Returns:
        iwe:  (K, H, W) weighted IWE per cluster
    """
    K = warped_xy.shape[0]
    N = warped_xy.shape[1]
    device = warped_xy.device

    iwe = torch.zeros(K, H, W, device=device, dtype=warped_xy.dtype)

    for k in range(K):
        x_w = torch.round(warped_xy[k, :, 0]).long()  # (N,)
        y_w = torch.round(warped_xy[k, :, 1]).long()  # (N,)

        # Filter out-of-bound events (MATLAB: skip if <=1 or >799/1279)
        valid = (x_w >= 0) & (x_w < W) & (y_w >= 0) & (y_w < H)

        if valid.any():
            x_valid = x_w[valid]
            y_valid = y_w[valid]
            weights = P[valid, k]
            iwe[k].index_put_((y_valid, x_valid), weights, accumulate=True)

    return iwe


def render_iwe(warped_xy: torch.Tensor, weights: torch.Tensor,
               H: int, W: int) -> torch.Tensor:
    """Render a single-cluster IWE using bilinear splatting (differentiable).

    Args:
        warped_xy:  (N, 2) warped event coordinates [x', y']
        weights:    (N,)   per-event weights
        H, W:       image dimensions

    Returns:
        iwe:  (H, W) accumulated image
    """
    x = warped_xy[:, 0]
    y = warped_xy[:, 1]

    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    x1 = x0 + 1
    y1 = y0 + 1

    wx = x - x0.float()
    wy = y - y0.float()

    w00 = (1 - wx) * (1 - wy)
    w01 = (1 - wx) * wy
    w10 = wx * (1 - wy)
    w11 = wx * wy

    valid00 = (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
    valid01 = (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H)
    valid10 = (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H)
    valid11 = (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)

    iwe = torch.zeros(H, W, device=warped_xy.device, dtype=warped_xy.dtype)

    def _scatter(iwe, yy, xx, w, val, mask):
        if mask.any():
            idx_y = yy[mask]
            idx_x = xx[mask]
            contrib = w[mask] * val[mask]
            iwe.index_put_((idx_y, idx_x), contrib, accumulate=True)

    _scatter(iwe, y0, x0, w00, weights, valid00)
    _scatter(iwe, y1, x0, w01, weights, valid01)
    _scatter(iwe, y0, x1, w10, weights, valid10)
    _scatter(iwe, y1, x1, w11, weights, valid11)

    return iwe


def render_iwe_polarity(warped_xy: torch.Tensor, polarities: torch.Tensor,
                        weights: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Render IWE with polarity-aware accumulation.

    Args:
        warped_xy:   (N, 2) warped event coordinates
        polarities:  (N,)   event polarities (0 or 1 → mapped to -1/+1)
        weights:     (N,)   per-event weights
        H, W:        image dimensions

    Returns:
        iwe:  (H, W) polarity-weighted IWE
    """
    pol = 2.0 * polarities - 1.0
    return render_iwe(warped_xy, weights * pol, H, W)
