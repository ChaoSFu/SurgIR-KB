"""Decoder for the `devalue` flat format used by Nuxt 3 `__NUXT_DATA__` payloads.

This is public, server-rendered page data embedded in the HTML of the product page (no private
API is called). Format: a flat JSON array; index 0 is the root; containers reference other
entries by index; special types are encoded as ["TypeName", ...].
"""
from __future__ import annotations

import json
import re
from typing import Any

_SPECIAL_WRAPPERS = {"Reactive", "ShallowReactive", "Ref", "ShallowRef", "EmptyRef", "EmptyShallowRef",
                     "NuxtError", "Island", "Object"}
_NEG = {-1: None, -2: None, -3: float("nan"), -4: float("inf"), -5: float("-inf"), -6: -0.0}


def unflatten(values: list) -> Any:
    memo: dict[int, Any] = {}

    def hydrate(i: int, depth: int = 0) -> Any:
        if depth > 200:
            return None
        if i in _NEG:
            return _NEG[i]
        if i in memo:
            return memo[i]
        v = values[i]
        if isinstance(v, list):
            if v and isinstance(v[0], str):
                tag = v[0]
                if tag in _SPECIAL_WRAPPERS:
                    out = hydrate(v[1], depth + 1) if len(v) > 1 else None
                elif tag == "Date":
                    out = v[1]
                elif tag == "Set":
                    out = [hydrate(x, depth + 1) for x in v[1:]]
                elif tag in ("Map", "null"):
                    out = {}
                    for k_i, v_i in zip(v[1::2], v[2::2]):
                        out[str(hydrate(k_i, depth + 1))] = hydrate(v_i, depth + 1)
                elif tag == "BigInt":
                    out = int(v[1])
                elif tag == "RegExp":
                    out = v[1]
                else:
                    out = hydrate(v[1], depth + 1) if len(v) > 1 and isinstance(v[1], int) else None
                memo[i] = out
                return out
            out_list: list = []
            memo[i] = out_list
            out_list.extend(hydrate(x, depth + 1) if isinstance(x, int) else x for x in v)
            return out_list
        if isinstance(v, dict):
            out_d: dict = {}
            memo[i] = out_d
            for k, x in v.items():
                out_d[k] = hydrate(x, depth + 1) if isinstance(x, int) else x
            return out_d
        memo[i] = v
        return v

    return hydrate(0)


def extract_nuxt_data(html: str) -> Any | None:
    m = re.search(r'<script[^>]*id="__NUXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return None
    try:
        return unflatten(json.loads(m.group(1)))
    except (json.JSONDecodeError, IndexError, TypeError):
        return None
