"""Minimal reusable implementation of the WISCA-H aggregation equations.

The full paper experiments live under ``experiments/``.  This module exposes the
core equations without TensorFlow or XAI dependencies so they can be reused and
tested independently.
"""
from __future__ import annotations

import numpy as np


def wisca_scale(attribution: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Scale one attribution map as sign(A) * MinMax(abs(A))."""
    attribution = np.asarray(attribution, dtype=np.float32)
    signs = np.sign(attribution)
    absolute = np.abs(attribution)
    minimum = float(np.min(absolute))
    maximum = float(np.max(absolute))
    if maximum - minimum < epsilon:
        return np.zeros_like(attribution, dtype=np.float32)
    scaled = (absolute - minimum) / (maximum - minimum)
    return (scaled * signs).astype(np.float32)


def local_wisca_consensus(attributions: np.ndarray) -> np.ndarray:
    """Combine explainer maps for one sample into the Local WISCA consensus.

    Parameters
    ----------
    attributions:
        Array shaped ``(n_explainers, ...)``.
    """
    values = np.asarray(attributions, dtype=np.float32)
    if values.ndim < 2 or values.shape[0] == 0:
        raise ValueError("attributions must have shape (n_explainers, ...)")
    normalized = np.stack([wisca_scale(item) for item in values], axis=0)
    return normalized.mean(axis=0).astype(np.float32)


def class_mean(local_maps: np.ndarray) -> np.ndarray:
    """Unweighted class prototype from sample-level Local WISCA maps."""
    maps = np.asarray(local_maps, dtype=np.float32)
    if maps.ndim < 2 or len(maps) == 0:
        raise ValueError("local_maps must contain at least one sample")
    return maps.mean(axis=0).astype(np.float32)


def wisca_h_prototype(local_maps: np.ndarray, margins: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Reliability-weighted WISCA-H class prototype.

    ``margins`` are the top-1 minus top-2 predicted-probability margins for the
    reference samples assigned to the class.
    """
    maps = np.asarray(local_maps, dtype=np.float32)
    weights = np.asarray(margins, dtype=np.float32).reshape(-1)
    if len(maps) == 0 or len(maps) != len(weights):
        raise ValueError("local_maps and margins must have the same non-zero length")
    denominator = float(weights.sum())
    if abs(denominator) < epsilon:
        return class_mean(maps)
    reshape = (len(weights),) + (1,) * (maps.ndim - 1)
    return (maps * weights.reshape(reshape)).sum(axis=0) / denominator
