"""The order of a local indexing run: which versions get model extraction, and when.

Search-only versions are indexed first, so the whole search index is usable long before the slow
extraction finishes. Extraction is chosen by document family in priority order, whole versions
only, up to a chunk limit that bounds the run time. It is never chosen from evaluation questions.
"""

from collections.abc import Mapping, Sequence


def extraction_order(
    keys: Sequence[str],
    chunk_counts: Mapping[str, int],
    families: Sequence[str],
    *,
    limit: int,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """``(keys in run order, keys to extract)``."""
    chosen: list[str] = []
    total = 0
    for family in families:
        for key in keys:
            fits = total + chunk_counts[key] <= limit
            if key.startswith(f"{family}-") and key not in chosen and fits:
                chosen.append(key)
                total += chunk_counts[key]
    extract = frozenset(chosen)
    return tuple(k for k in keys if k not in extract) + tuple(chosen), extract
