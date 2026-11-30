"""Optional helpers for controlled router interventions on a caller's model."""

import numpy as np


def rank_experts(layout, routes, positive):
    """Rank (layer, expert) pairs by positive minus negative activation frequency."""
    x = layout.features(routes)
    hit = np.asarray(positive)
    if hit.dtype != np.bool_ or hit.shape != (x.shape[0],) or not hit.any() or hit.all():
        raise ValueError("need a Boolean mask with positive and negative tokens")
    delta = np.asarray(x[hit].mean(0) - x[~hit].mean(0)).ravel()
    return [(layout.layers[i // layout.n_experts], int(i % layout.n_experts))
            for i in np.argsort(-delta, kind="stable")]


def mask_scores(scores, experts, top_k):
    """Mask expert columns in one layer immediately before top-k selection."""
    out = np.array(scores, copy=True)
    if out.ndim < 1 or out.dtype.kind != "f" or not 0 < top_k <= out.shape[-1]:
        raise ValueError("expected floating-point router scores and valid top_k")
    experts = sorted(set(experts))
    if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= out.shape[-1] for i in experts):
        raise ValueError("expert index out of range")
    out[..., experts] = -np.inf
    if np.any(np.isfinite(out).sum(axis=-1) < top_k):
        raise ValueError("fewer than top_k finite experts remain")
    return out
