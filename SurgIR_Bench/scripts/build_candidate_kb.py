#!/usr/bin/env python3
"""Build the E4-New candidate knowledge package from KB v1 (phase 2; read-only, no GT, no model).

  python scripts/build_candidate_kb.py            # -> knowledge/candidate_kb_v1/{types.jsonl, manifest.json}

Per gallery type: identity (name, verified aliases, family), the R13 visual attribute inventory as text lines, and one
fixed whole-instrument reference image (FineG KB representative rank 0). See surgir_bench/knowledge/candidate_kb.py.
Copy the folder (and knowledge/fineg_kb_v1 for the images) to the GPU server; inference reads only this package.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_jsonl, rel_to_bench, resolve_path, sha256_file, sha256_text,  # noqa: E402
                                 utc_now, write_json, write_jsonl)
from surgir_bench.knowledge import candidate_kb  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (KB v1)")
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--out", default="knowledge/candidate_kb_v1")
    a = ap.parse_args()
    kb = resolve_path(a.kb_root)
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    types = sorted({r["type_id"] for r in fkb.reps})
    rows, cov = candidate_kb.build(read_jsonl(kb / CARDS), read_jsonl(kb / NAMES), fkb.reps, types)
    for r in rows:                                  # the reference must be the FineG file it claims to be
        if r["reference"] and sha256_file(fkb.root / r["reference"]["file"]) != r["reference"]["sha256"]:
            raise SystemExit(f"reference image of {r['type_id']} does not match its sha256")
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "types.jsonl", rows)
    man = {"candidate_kb_version": candidate_kb.CANDIDATE_KB_VERSION, "created_at": utc_now(),
           "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "kb_v1_hash": kb_v1_hash(kb / "data"),
           "inputs": {"type_cards_sha256": sha256_file(kb / CARDS), "name_dictionary_sha256": sha256_file(kb / NAMES),
                      "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"]}},
           "reference_rule": "FineG KB representative with rank_in_type 0 (fixed per type, query-independent), one image per candidate",
           "coverage": cov, "files": {"types.jsonl": sha256_file(out / "types.jsonl")},
           "content_hash": sha256_text(sha256_file(out / "types.jsonl") + fkb.manifest["content_hash"])}
    write_json(out / "manifest.json", man)
    print(cov)
    print(f"written: {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
