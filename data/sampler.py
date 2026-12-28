"""
Class-Balanced Sampler.

Ensures balanced class representation during training using
inverse-frequency weighting across Authentic / CopyMove / Splicing.
"""

from typing import List, Optional

import torch
from torch.utils.data import WeightedRandomSampler


def create_weighted_sampler(
    labels: List[int],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """
    Create a weighted random sampler for balanced training.

    Uses inverse class frequency to balance Authentic / CopyMove / Splicing,
    preventing majority classes from dominating.

    Args:
        labels: List of integer class labels for each sample
        num_samples: Number of samples per epoch (default: len(labels))

    Returns:
        WeightedRandomSampler instance
    """
    n = len(labels)
    if num_samples is None:
        num_samples = n

    # Inverse class frequency weights
    label_tensor = torch.tensor(labels, dtype=torch.long)
    class_counts = torch.bincount(label_tensor).float()
    class_weights = 1.0 / class_counts.clamp(min=1)
    sample_weights = class_weights[label_tensor]

    # Normalize
    sample_weights = sample_weights / sample_weights.sum() * n

    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=num_samples,
        replacement=True,
    )
