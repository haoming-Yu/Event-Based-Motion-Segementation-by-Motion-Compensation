"""
segmenter.py - EM-style motion segmentation via contrast maximization.

Based on the MATLAB EV-MotionSeg reference, with two key extensions:

1. **Noise cluster**: The last cluster (index K-1) is a "noise" cluster that
   absorbs events poorly explained by any motion model. Events where all
   cluster IWE scores are below a threshold get assigned to noise.

2. **Block-level spatial coherence**: Instead of per-pixel smoothing, the image
   is divided into large blocks (e.g. 40×40 pixels). Within each block, a
   dominant cluster is determined by majority vote, and all events in that
   block are forced to follow the dominant cluster. This prevents multiple
   motion clusters from mixing within the same spatial region.

Algorithm per event slice:
    1. Initialize: K-means on SAE optical flow → theta for K-1 motion clusters
                   + 1 noise cluster (theta = 0)
    2. Repeat for max_iter:
        E-step: compute IWE scores, assign noise for low-score events
        Block-level assignment: force spatial coherence via majority vote
        Regenerate IWE
"""

import torch
import torch.nn.functional as F
from typing import Dict, List

from .motion_model import warp_events, initialize_theta_kmeans
from .iwe import generate_iwe


class MotionSegmenter:
    """Event-based motion segmentation by motion compensation.

    Args:
        K:              Number of total clusters (including 1 noise cluster).
                        K-1 are motion clusters, cluster K-1 is noise.
        H, W:           Image dimensions
        num_events_per_slice: Events per optimization slice
        max_iter:       Number of EM iterations
        block_size:     Size of spatial blocks for majority-vote coherence.
                        Larger = stronger spatial constraint. 0 = disable.
        noise_percentile: Percentile of max-motion-score below which events
                        are assigned to noise. E.g. 10 = bottom 10% scores.
                        Set 0 to disable noise cluster entirely.
        thres_max_px_per_unit: Velocity threshold for K-means init
        thres_max_delta_t:     Max temporal gradient for SAE flow
        thres_min_evt:         Min events required for segmentation
        device:         torch device
    """

    def __init__(
        self,
        K: int = 3,
        H: int = 720,
        W: int = 1280,
        num_events_per_slice: int = 30000,
        max_iter: int = 50,
        block_size: int = 40,
        noise_percentile: float = 10.0,
        thres_max_px_per_unit: float = 0.1,
        thres_max_delta_t: float = 5000.0,
        thres_min_evt: int = 1000,
        device: str = "cuda",
    ) -> None:
        self.K = K                    # total clusters (K-1 motion + 1 noise)
        self.K_motion = max(K - 1, 1) # number of motion clusters
        self.H = H
        self.W = W
        self.num_events_per_slice = num_events_per_slice
        self.max_iter = max_iter
        self.block_size = block_size
        self.noise_percentile = noise_percentile
        self.thres_max_px_per_unit = thres_max_px_per_unit
        self.thres_max_delta_t = thres_max_delta_t
        self.thres_min_evt = thres_min_evt
        self.device = torch.device(device)

    def _block_majority_vote(
        self,
        events: torch.Tensor,
        P: torch.Tensor,
    ) -> torch.Tensor:
        """Block-level spatial coherence via majority vote.

        Divides the image into blocks of block_size × block_size.
        Within each block, sums probabilities across all events,
        finds the dominant cluster, and forces all events in that block
        to belong to the dominant cluster.

        Events in the noise cluster are left alone (not forced).

        Args:
            events:  (N, 4) tensor [x, y, p, t]
            P:       (N, K) probability matrix

        Returns:
            P_out:   (N, K) block-regularized probability matrix
        """
        if self.block_size <= 0:
            return P

        N, K = P.shape
        bs = self.block_size
        n_blocks_y = (self.H + bs - 1) // bs
        n_blocks_x = (self.W + bs - 1) // bs

        x = events[:, 0].long()  # (N,)
        y = events[:, 1].long()  # (N,)

        # Compute block indices for each event
        bx = (x // bs).clamp(0, n_blocks_x - 1)  # (N,)
        by = (y // bs).clamp(0, n_blocks_y - 1)  # (N,)
        block_idx = by * n_blocks_x + bx  # (N,) flat block index

        n_blocks = n_blocks_y * n_blocks_x

        # Accumulate probabilities per block per cluster
        # block_probs: (n_blocks, K)
        block_probs = torch.zeros(n_blocks, K, device=P.device, dtype=P.dtype)
        for k in range(K):
            block_probs[:, k].index_add_(0, block_idx, P[:, k])

        # Find dominant cluster per block (across all K clusters including noise)
        dominant = block_probs.argmax(dim=1)  # (n_blocks,)

        # For each event, look up its block's dominant cluster
        event_dominant = dominant[block_idx]  # (N,)

        # Build output P: hard assignment to dominant cluster
        P_out = torch.zeros_like(P)
        P_out.scatter_(1, event_dominant.unsqueeze(1), 1.0)

        return P_out

    def segment_slice(
        self,
        events: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run EM optimization on a single event slice.

        Strategy:
        1. Initialize K-1 motion clusters via K-means + 1 noise cluster
        2. EM loop (soft): E-step assigns soft probs among motion clusters
           (NO noise, NO block vote during iteration — keep IWE sharp)
        3. Post-EM: block majority vote for spatial coherence
        4. Post-EM: percentile-based noise assignment

        Args:
            events:  (N, 4) tensor [x, y, p, t] on device (raw timestamps)

        Returns:
            result dict with probs, labels, theta, iwe, variances
        """
        N = events.shape[0]
        K = self.K
        Km = self.K_motion

        if N < self.thres_min_evt:
            return {
                "probs": torch.ones(N, K, device=self.device) / K,
                "labels": torch.zeros(N, device=self.device, dtype=torch.long),
                "theta": torch.zeros(Km, 2, device=self.device),
                "iwe": torch.zeros(Km, self.H, self.W, device=self.device),
                "variances": [0.0] * Km,
            }

        # Reference time = middle event timestamp
        ref_time = events[N // 2, 3].item()

        # 1. Initialize theta for K-1 motion clusters via K-means
        theta, label_map = initialize_theta_kmeans(
            events, Km, self.H, self.W,
            self.thres_max_px_per_unit, self.thres_max_delta_t,
        )
        theta = theta.to(self.device)
        label_map = label_map.to(self.device)  # (H, W) int, -1 = unlabeled

        # 2. Initialize P from K-means label map instead of uniform.
        #    For each event, look up its pixel's K-means label.
        #    If labeled → hard assign to that cluster.
        #    If unlabeled (-1) → uniform across motion clusters.
        P_motion = torch.ones(N, Km, device=self.device) / Km
        ev_x = events[:, 0].long().clamp(0, self.W - 1)
        ev_y = events[:, 1].long().clamp(0, self.H - 1)
        ev_labels = label_map[ev_y, ev_x]  # (N,) per-event K-means label
        labeled = ev_labels >= 0
        if labeled.any():
            P_motion[labeled] = 0.0
            P_motion[labeled, :] = 0.0
            for k in range(Km):
                P_motion[labeled & (ev_labels == k), k] = 1.0
            # Ensure events labeled with cluster >= Km don't break things
            unlabeled_after = P_motion.sum(dim=1) == 0
            if unlabeled_after.any():
                P_motion[unlabeled_after] = 1.0 / Km

        # 3. Warp and generate initial IWE
        warped_xy = warp_events(events, theta, ref_time)  # (Km, N, 2)
        iwe = generate_iwe(warped_xy, P_motion, self.H, self.W)  # (Km, H, W)

        # 4. EM iterations — SOFT assignment among motion clusters ONLY
        #    No noise, no block vote. This keeps IWE signal strong throughout.
        for it in range(self.max_iter):
            P_motion = self._soft_estep(warped_xy, iwe, P_motion)
            iwe = generate_iwe(warped_xy, P_motion, self.H, self.W)

        # 5. Post-EM: block majority vote on motion clusters for spatial coherence
        P_full = torch.zeros(N, K, device=self.device)
        P_full[:, :Km] = P_motion
        P_full = self._block_majority_vote(events, P_full)

        # 6. Post-EM: noise assignment — events with low max-score → noise
        P_full = self._assign_noise(warped_xy, iwe, P_full)

        # Final block vote to clean up after noise assignment
        P_full = self._block_majority_vote(events, P_full)

        # Hard assignment
        labels = P_full.argmax(dim=1)  # (N,)

        # Compute variance of each motion cluster's IWE
        variances = [iwe[k].var().item() for k in range(Km)]

        return {
            "probs": P_full,          # (N, K)
            "labels": labels,         # (N,)
            "theta": theta,           # (Km, 2)
            "iwe": iwe,              # (Km, H, W)
            "variances": variances,
        }

    def _soft_estep(
        self,
        warped_xy: torch.Tensor,
        iwe: torch.Tensor,
        P_motion: torch.Tensor,
    ) -> torch.Tensor:
        """Soft E-step among motion clusters only (no noise).

        Args:
            warped_xy:   (Km, N, 2)
            iwe:         (Km, H, W)
            P_motion:    (N, Km)

        Returns:
            P_motion:    (N, Km) updated soft probabilities
        """
        Km, N, _ = warped_xy.shape

        x_round = torch.round(warped_xy[:, :, 0]).long()
        y_round = torch.round(warped_xy[:, :, 1]).long()

        scores = torch.zeros(Km, N, device=P_motion.device, dtype=P_motion.dtype)
        for k in range(Km):
            valid = (x_round[k] >= 0) & (x_round[k] < self.W) & \
                    (y_round[k] >= 0) & (y_round[k] < self.H)
            if valid.any():
                scores[k, valid] = iwe[k, y_round[k][valid], x_round[k][valid]]

        sum_scores = scores.sum(dim=0)  # (N,)
        has_signal = sum_scores > 0

        P_out = P_motion.clone()
        if has_signal.any():
            P_out[has_signal] = (scores[:, has_signal] / sum_scores[has_signal].unsqueeze(0)).T

        return P_out

    def _assign_noise(
        self,
        warped_xy: torch.Tensor,
        iwe: torch.Tensor,
        P: torch.Tensor,
    ) -> torch.Tensor:
        """Post-EM noise assignment: bottom percentile of max-score → noise.

        Args:
            warped_xy:  (Km, N, 2)
            iwe:        (Km, H, W)
            P:          (N, K)

        Returns:
            P:          (N, K) with noise events assigned to last cluster
        """
        if self.noise_percentile <= 0 or self.K <= self.K_motion:
            return P

        Km, N, _ = warped_xy.shape

        x_round = torch.round(warped_xy[:, :, 0]).long()
        y_round = torch.round(warped_xy[:, :, 1]).long()

        scores = torch.zeros(Km, N, device=P.device, dtype=P.dtype)
        for k in range(Km):
            valid = (x_round[k] >= 0) & (x_round[k] < self.W) & \
                    (y_round[k] >= 0) & (y_round[k] < self.H)
            if valid.any():
                scores[k, valid] = iwe[k, y_round[k][valid], x_round[k][valid]]

        # Use max score across clusters: how well is this event explained?
        max_score, _ = scores.max(dim=0)  # (N,)
        thr = torch.quantile(max_score, self.noise_percentile / 100.0)

        is_noise = max_score <= thr
        if is_noise.any():
            P[is_noise, :Km] = 0.0
            P[is_noise, -1] = 1.0

        return P

    def segment(
        self,
        events: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        """Run motion segmentation on a full event stream.

        Slices events by count, runs EM on each slice.

        Args:
            events:  (N, 4) tensor [x, y, p, t] — raw timestamps

        Returns:
            results:  list of per-slice result dicts
        """
        from .event_utils import slice_events_by_count

        events = events.to(self.device)
        slices = slice_events_by_count(events, self.num_events_per_slice)

        results = []
        for sl in slices:
            result = self.segment_slice(sl)
            results.append(result)

        return results
