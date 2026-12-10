"""Cache keys of the Phase 10A patch features: one key over everything that determines the stored arrays.

The fingerprint holds the model id / revision / weights sha256, the processor settings, the input resolution, patch
size and grid, the hidden layer, the token normalisation and dtype, and the module VERSION (patch_encoder.identity);
each entry adds what it stores (query images by view + sha256, reference image ids, rotation angles and rotation
version, the foreground version and threshold). Different configurations therefore never share a file, and the same
images under the same configuration always do.
"""
from __future__ import annotations

from ..common import stable_hash


def cache_key(fp: dict, what: str, **items) -> str:
    return stable_hash({**fp, "what": what, **items})[:16]
