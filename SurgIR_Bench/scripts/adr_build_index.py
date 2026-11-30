#!/usr/bin/env python3
"""Build the ADR Discriminative Evidence Index from SurgIR-KB (read-only; inference side: no ground truth).

  python scripts/adr_build_index.py

Writes knowledge/adr_v1/ (git-ignored: derived from manufacturer data): evidence_index.jsonl (one record per KB type and
registry attribute), reference_links.jsonl (every image considered, usable or not, with the reason), vocab.json and
manifest.json (source hashes, settings, counts). The KB itself is never modified.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr import index as adr_index  # noqa: E402
from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, rel_to_bench, resolve_path, sha256_file, stable_hash,  # noqa: E402
                                 utc_now, write_json, write_jsonl)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--e4-kb", default="knowledge/e4_kb_v1")
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    a = ap.parse_args()
    cfg_path = resolve_path(a.config)
    cfg = load_yaml(cfg_path)
    records, links, prov = adr_index.build(resolve_path(a.kb_root), resolve_path(a.e4_kb), resolve_path(a.fineg_kb), cfg)
    out = resolve_path(cfg["index"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "evidence_index.jsonl", records)
    write_jsonl(out / "reference_links.jsonl", links)
    vocab = adr_index.vocabulary(records)
    write_json(out / "vocab.json", vocab)
    files = {f: sha256_file(out / f) for f in ("evidence_index.jsonl", "reference_links.jsonl", "vocab.json")}
    counts = {"records": len(records), "types": len({r["instrument_type_id"] for r in records}), "attributes": len(cfg["index"]["attributes"]),
              "scopes": dict(Counter(r["attribute_scope"] for r in records)),
              "usable_records": sum(r["can_support"] for r in records), "refuting_records": sum(r["can_refute"] for r in records),
              "usable_records_with_image": sum(r["can_support"] and bool(r["reference_image_ids"]) for r in records),
              "links": len(links), "link_status": dict(Counter(x["status"] for x in links)), "link_tiers": dict(Counter(x["tier"] for x in links))}
    write_json(out / "manifest.json", {"index_version": adr_index.INDEX_VERSION, "created_at": utc_now(), "git": git_info(),
                                       "settings": {"file": rel_to_bench(cfg_path), "sha256": sha256_file(cfg_path), "index": cfg["index"],
                                                    "observability_prior": cfg["selection"]["observability_prior"]},
                                       "sources": prov, "counts": counts, "files": files, "content_hash": stable_hash(files),
                                       "review_status": "auto_derived_unreviewed (KB facts, cards and image links are not manually reviewed)",
                                       "ground_truth_read": False})
    print(f"{rel_to_bench(out)}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
