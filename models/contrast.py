"""
contrast.py - Contrast maximization objectives for IWE sharpness.

A sharper IWE means better motion compensation. We maximize contrast
(equivalently minimize negative contrast).

Supported objectives:
    - Variance:  Var(IWE) = E[IWE^2] - E[IWE]^2   (most common)
    - Mean-square (SoS):  mean(IWE^2)               (simpler, also effective)
"""

import torch


def variance_loss(iwe: torch.Tensor) -> torch.Tensor:
    """Negative variance of the IWE (to be minimized).

    Maximizing the variance ≡ maximizing sharpness of the warped event image.

    Args:
        iwe:  (H, W) accumulated IWE image

    Returns:
        loss:  scalar, -Var(IWE)
    """
    return -iwe.var()


def mean_square_loss(iwe: torch.Tensor) -> torch.Tensor:
    """Negative mean of squared IWE (to be minimized).

    Args:
        iwe:  (H, W)

    Returns:
        loss:  scalar, -mean(IWE^2)
    """
    return -(iwe ** 2).mean()


def contrast_loss(
    iwe: torch.Tensor,
    method: str = "variance",
) -> torch.Tensor:
    """Unified contrast loss interface.

    Args:
        iwe:     (H, W) IWE image
        method:  "variance" or "mean_square"

    Returns:
        loss:  scalar to be minimized (negative contrast)
    """
    if method == "variance":
        return variance_loss(iwe)
    elif method == "mean_square":
        return mean_square_loss(iwe)
    else:
        raise ValueError(f"Unknown contrast method: {method}")
