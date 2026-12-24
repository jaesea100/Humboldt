"""Deterministic exploratory cosine ranking, not a mechanism verdict."""
import numpy as np

def rank(ids, vectors, query, fields, scope="all", source_field=None, exclude=(), limit=20, *, group_by_id=None):
    query = np.asarray(query, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(ids) or query.shape != (vectors.shape[1],):
        raise ValueError("Index and query dimensions differ")
    if not np.isfinite(query).all() or not np.isclose(np.linalg.norm(query), 1, atol=1e-4):
        raise ValueError("Query must be a normalized finite vector")
    if scope not in ("all", "cross") or not 1 <= limit <= 100:
        raise ValueError("Invalid scope or limit")
    if scope == "cross" and not source_field:
        raise ValueError("Cross-field search requires a source field")
    excluded = set(exclude)
    scores = vectors @ query
    candidates = [(pid, float(scores[i])) for i, pid in enumerate(ids) if pid not in excluded and (scope == "all" or (fields.get(pid) and fields[pid] != source_field))]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    if group_by_id is not None:
        # Choose the best eligible record per abstract before applying the cutoff.
        seen = set()
        unique = []
        for pid, score in candidates:
            key = group_by_id[pid]
            if key not in seen:
                seen.add(key)
                unique.append((pid, score))
                if len(unique) == limit:
                    break
        return unique
    return candidates[:limit]
