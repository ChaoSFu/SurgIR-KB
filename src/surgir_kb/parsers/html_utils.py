"""HTML / sitemap helpers shared by the adapters."""
from __future__ import annotations

import json
import re
from typing import Iterator

from bs4 import BeautifulSoup
from lxml import etree

from ..common.core import clean_text


def soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def json_ld_objects(html: str) -> list[dict]:
    """All schema.org JSON-LD objects in the page (flattening @graph)."""
    out = []
    for m in re.finditer(r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', html, re.S):
        raw = m.group(1).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        stack = data if isinstance(data, list) else [data]
        for obj in stack:
            if isinstance(obj, dict) and "@graph" in obj:
                out.extend(o for o in obj["@graph"] if isinstance(o, dict))
            elif isinstance(obj, dict):
                out.append(obj)
    return out


def json_ld_of_type(html: str, typ: str) -> list[dict]:
    res = []
    for o in json_ld_objects(html):
        t = o.get("@type")
        if t == typ or (isinstance(t, list) and typ in t):
            res.append(o)
    return res


def sitemap_locs(xml_bytes: bytes) -> list[str]:
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, huge_tree=True))
    return [clean_text(e.text) for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("loc") and e.text]


def text_of(node) -> str:
    return clean_text(node.get_text(" ", strip=True)) if node is not None else ""


def iter_dl_pairs(node) -> Iterator[tuple[str, str, int]]:
    """Yield (dt, dd, index) pairs of a <dl>."""
    i = 0
    for dt in node.find_all("dt"):
        dd = dt.find_next_sibling("dd")
        if dd is not None:
            yield text_of(dt), text_of(dd), i
            i += 1
