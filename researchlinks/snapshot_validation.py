"""Validate precomputed snapshot vectors before using them for search."""
import numpy as np

def validate_snapshot(ids, abstract, canonical):
    ids = [str(x) for x in ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Snapshot IDs must be nonempty and unique")
    arrays = [np.asarray(abstract), np.asarray(canonical)]
    if any(a.ndim != 2 or a.shape[0] != len(ids) or a.shape[1] == 0 for a in arrays):
        raise ValueError("Vector rows or dimensions do not match snapshot IDs")
    if arrays[0].shape != arrays[1].shape:
        raise ValueError("Abstract and legacy vector shapes differ")
    for a in arrays:
        if not np.isfinite(a).all() or np.any(np.linalg.norm(a, axis=1) <= 1e-12):
            raise ValueError("Snapshot contains nonfinite or zero vectors")
    return ids
