"""KB-E4: data-leakage audit of the G3 reference images (task section 19).

Compared sets (hash records only; HOSPI / UFG-SIC images are not opened here - their SHA-256 / pHash records come from
the frozen HOSPI audit cache, SurgIR_Bench/data/hospi/_audit_cache, built by the separate HOSPI audit):
  HOSPI (24,924 images), UFG-SIC (all trays), KB v1 image store, KB v2 / v3 derived images, the 373 FineG KB v1
  references (the R12b / R2 gallery cache).
Checks: exact SHA-256, pHash (64-bit, EXIF-oriented RGB, same function as the HOSPI audit) Hamming <= 4, source host,
original file name / URL words that name a dataset. A pHash hit is a candidate for review, never an automatic verdict:
the report separates same image, same product model and same physical instrument, which hashes cannot tell apart.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from ..common.core import PROJECT_ROOT, read_jsonl, utc_now, write_jsonl
from . import BENCH, DATA_DIR

CACHE = BENCH / "data" / "hospi" / "_audit_cache"
SETS = {"HOSPI": "hospi.jsonl", "UFG-SIC": "ufg_sic.jsonl", "KB v1 images": "kb_v1_images.jsonl",
        "KB v2/v3 derived": "kb_later_versions.jsonl", "FineG KB v1 references": "fineg_kb_v1_references.jsonl"}
MAX_HAMMING = 4
DATASET_WORDS = re.compile(r"hospi|hospitools|zenodo|fgvc|ufg|cvpr|kaggle|roboflow|dataset", re.I)


def _bench():
    src = str(BENCH / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from surgir_bench.dataset import hospi  # noqa: E402
    return hospi


def g3_hash_records(refs: list[dict]) -> list[dict]:
    hospi = _bench()
    out = []
    for r in refs:
        rec = hospi.image_record(PROJECT_ROOT / r["local_path"])
        out.append({"image_id": r["image_id"], "image_sha256": r["image_sha256"], "phash": rec["phash"], "valid": rec["valid"],
                    "image_url": r.get("image_url"), "source_url": r.get("source_url"), "local_path": r["local_path"]})
    return out


def run(refs: list[dict]) -> dict:
    hospi = _bench()
    g3 = g3_hash_records(refs)
    q = hospi.hex_to_u64([x["phash"] for x in g3])
    res = {"created_at": utc_now(), "n_g3_images": len(g3), "max_hamming": MAX_HAMMING, "sets": {}, "candidates": []}
    for name, fn in SETS.items():
        rows = read_jsonl(CACHE / fn)
        recs = [r["record"] for r in rows]
        sha = {r["image_sha256"]: rows[i]["rel"] for i, r in enumerate(recs) if r.get("image_sha256")}
        exact = [{"image_id": x["image_id"], "other": sha[x["image_sha256"]]} for x in g3 if x["image_sha256"] in sha]
        b = hospi.hex_to_u64([r.get("phash") for r in recs])
        pairs = hospi.near_pairs(q, b, MAX_HAMMING)
        near = [{"image_id": g3[i]["image_id"], "other": rows[j]["rel"], "hamming": int(d)} for i, j, d in pairs]
        res["sets"][name] = {"n_compared": len(recs), "exact_sha256": len(exact), "phash_candidates": len(near)}
        for e in exact:
            res["candidates"].append({"set": name, "kind": "exact_sha256", **e})
        for n in near:
            res["candidates"].append({"set": name, "kind": "phash_near", **n})
    hosts = Counter(urlparse(x.get("image_url") or "").hostname for x in g3)
    words = [x["image_id"] for x in g3 if DATASET_WORDS.search((x.get("image_url") or "") + " " + (x.get("source_url") or ""))]
    res["image_hosts"] = dict(hosts)
    res["dataset_words_in_urls"] = words
    res["g3_internal_exact_duplicates"] = len(g3) - len({x["image_sha256"] for x in g3})
    write_jsonl(DATA_DIR / "audit" / "leakage_candidates.jsonl", res["candidates"])
    (DATA_DIR / "audit" / "leakage_summary.json").write_text(json.dumps({k: v for k, v in res.items() if k != "candidates"}, indent=2) + "\n")
    return res
