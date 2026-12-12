"""Max pooling over explicitly selected, valid virtual views."""

import torch


def pool_views(tokens, indices=None, valid=None, groups=None):
    if tokens.ndim != 3 or not len(tokens):
        raise ValueError("Expected nonempty [views, queries, channels] tokens")
    if groups is not None and (not groups or any(size <= 0 for size in groups) or sum(groups) != len(tokens)):
        raise ValueError("Invalid physical-camera grouping")
    if valid is None:
        valid = [True] * len(tokens)
    if len(valid) != len(tokens):
        raise ValueError("Validity mask has the wrong length")
    ids = [i for i, active in enumerate(valid) if active] if indices is None else list(indices)
    if not ids or len(set(ids)) != len(ids) or any(not 0 <= i < len(tokens) or not valid[i] for i in ids):
        raise ValueError("Selection must contain distinct, valid views")
    selected = tokens[ids]
    if not torch.isfinite(selected).all():
        raise ValueError("Invalid values in pooled input")
    return selected.amax(dim=0, keepdim=True)
