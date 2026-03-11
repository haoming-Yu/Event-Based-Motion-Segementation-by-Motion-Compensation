"""
event_utils.py – Event slicing utilities.

Splits a stream of events between two frames into smaller temporal slices
suitable for optimization. Supports slicing by:
    - Fixed event count per slice
    - Fixed time duration per slice
"""

import torch
from typing import List


def slice_events_by_count(
    events: torch.Tensor,
    num_events_per_slice: int,
    overlap: int = 0,
) -> List[torch.Tensor]:
    """Slice events into windows of fixed event count.

    Args:
        events:               (N, 4) tensor [x, y, p, t], assumed sorted by t
        num_events_per_slice: number of events per slice
        overlap:              number of overlapping events between consecutive slices

    Returns:
        slices:  list of (M, 4) tensors, each with ~num_events_per_slice events
    """
    N = events.shape[0]
    if N == 0:
        return []

    step = max(1, num_events_per_slice - overlap)
    slices = []
    start = 0
    while start < N:
        end = min(start + num_events_per_slice, N)
        slices.append(events[start:end])
        if end == N:
            break
        start += step

    return slices


def slice_events_by_time(
    events: torch.Tensor,
    dt: float,
) -> List[torch.Tensor]:
    """Slice events into windows of fixed time duration.

    Args:
        events:  (N, 4) tensor [x, y, p, t], timestamps in [0, 1] (normalized)
        dt:      duration of each time window (e.g. 0.1 = 10% of total)

    Returns:
        slices:  list of (M, 4) tensors
    """
    if events.shape[0] == 0:
        return []

    t = events[:, 3]
    t_min = t.min().item()
    t_max = t.max().item()

    slices = []
    t_start = t_min
    while t_start < t_max:
        t_end = t_start + dt
        mask = (t >= t_start) & (t < t_end)
        if mask.any():
            slices.append(events[mask])
        t_start = t_end

    return slices
