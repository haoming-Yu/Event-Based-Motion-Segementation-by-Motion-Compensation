"""
models/ - Core modules for event-based motion segmentation by motion compensation.

Implements the method from:
    "Event-based Motion Segmentation by Motion Compensation"
    Mitrokhin et al.

Following the MATLAB EV-MotionSeg reference implementation.

Key components:
    - warp_events:              Linear velocity warping per cluster
    - initialize_theta_kmeans:  SAE optical flow + K-means for initialization
    - generate_iwe:             Round-nearest weighted IWE (MATLAB-style)
    - render_iwe:               Bilinear splatting IWE (differentiable)
    - MotionSegmenter:          Full EM-style optimization pipeline
"""

from .motion_model import warp_events, initialize_theta_kmeans
from .iwe import generate_iwe, render_iwe, render_iwe_polarity
from .contrast import variance_loss, contrast_loss
from .event_utils import slice_events_by_count, slice_events_by_time
from .segmenter import MotionSegmenter

__all__ = [
    "warp_events",
    "initialize_theta_kmeans",
    "generate_iwe",
    "render_iwe",
    "render_iwe_polarity",
    "variance_loss",
    "contrast_loss",
    "slice_events_by_count",
    "slice_events_by_time",
    "MotionSegmenter",
]
