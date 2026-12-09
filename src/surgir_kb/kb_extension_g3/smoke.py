"""Step 10: compatibility smoke test of kb_v1_extended_g3 with the frozen R12b / R13 / R14 (no HOSPI / UFG-SIC image).

Queries are knowledge-base reference images only: two extension representatives and two FineG KB v1 representatives
(the first of each, by sorted image id - fixed, not chosen by any result). Checks:
  * the extension loads, its checksums hold and its base equals the frozen base;
  * rankings of R12b, R13 and R14 (RRF k = 60) cover the whole expanded type space;
  * base-type scores are identical with and without the extension (new types only add columns);
  * extension type ids equal the frozen registry ids; Top-5 candidates render with canonical names;
  * the KB v1 hash and the FineG KB v1 content hash are unchanged.
These are engineering checks, not recognition results.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common.core import PROJECT_ROOT, read_jsonl, utc_now
from . import BENCH, DATA_DIR


def run(device: str = "auto") -> dict:
    src = str(BENCH / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from PIL import Image
    from surgir_bench.knowledge import candidate_kb
    from surgir_bench.retrieval import diag, views
    from surgir_bench.retrieval import frozen_r14 as F
    from surgir_bench.retrieval.encoders import make_encoder
    from surgir_bench.retrieval.kb_extension import load_extension, merge

    from ..kb_v2.registry import kb_v1_hash
    from .build import OUT, base_identity
    h0 = kb_v1_hash()
    A = F.load_assets(PROJECT_ROOT)
    X = load_extension(OUT)
    M = merge(A, X)
    e = make_encoder("siglip2", {**A["siglip2_cfg"], "device": device})
    e.load()
    ext_q = sorted(X["reps"], key=lambda r: r["image_id"])[:2]
    base_q = sorted(A["fkb"].reps, key=lambda r: r["image_id"])[:2]
    ims, ids = [], []
    for r in ext_q:
        ims.append(Image.open(OUT / "extension" / r["file"]).convert("RGB"))
        ids.append(f"ext:{r['image_id']}")
    for r in base_q:
        ims.append(Image.open(A["fkb"].root / r["file"]).convert("RGB"))
        ids.append(f"base:{r['image_id']}")
    q = e.encode_images(ims)
    proto = [views.HOSPI_VIEW_PROTOCOL]
    s12_b = views.r12b_scores([q], proto, A["R"], A["angles"], A["ref_types"], A["types"])
    s12_m = views.r12b_scores([q], proto, M["R"], M["angles"], M["ref_types"], M["types"])
    s13_b, s13_m = views.r13_scores([q], A["T0"]), views.r13_scores([q], M["T0"])
    col = [M["types"].index(t) for t in A["types"]]
    r12, r13 = diag.rankings(s12_m, M["types"], ids), diag.rankings(s13_m, M["types"], ids)
    r14 = views.r14_rows(r12, r13, M["types"])
    cards = read_jsonl(PROJECT_ROOT / "data" / "knowledge_cards" / "instrument_type_cards.jsonl") + X["cards"]
    names = read_jsonl(PROJECT_ROOT / "data" / "text_knowledge" / "name_dictionary.jsonl") + X["names"]
    reps = list(A["fkb"].reps) + X["reps"]
    rendered = []
    for row in r14:
        top5 = row["ranking"][:5]
        recs, cov = candidate_kb.build(cards, names, reps, top5)
        rendered.append({"query": row["sample_id"], "top5": [f"{r['type_id']} = {r['canonical_name']}" for r in recs], "missing": cov["missing"]})
    registry = {r["type_id"] for r in read_jsonl(OUT / "modules" / "g3_type_registry.jsonl")}
    checks = {
        "type_space": len(M["types"]), "base_types": len(A["types"]), "extension_types": len(M["ext_types"]),
        "rankings_cover_space": all(len(r["ranking"]) == len(M["types"]) for rs in (r12, r13, r14) for r in rs),
        "base_r12b_scores_unchanged": bool(np.allclose(s12_b, s12_m[:, col])),
        "base_r13_scores_unchanged": bool(np.allclose(s13_b, s13_m[:, col])),
        "extension_ids_in_registry": set(M["ext_types"]) <= registry,
        "top5_rendered_with_names": all(len(x["top5"]) == 5 and not x["missing"]["card"] for x in rendered),
        "kb_v1_hash_unchanged": h0 == kb_v1_hash(), "fineg_base_intact": bool(base_identity()),
    }
    out = {"created_at": utc_now(), "queries": ids, "checks": checks, "top5": rendered, "r14_top1": [r["ranking"][0] for r in r14],
           "note": "engineering check on knowledge-base reference images; not a recognition result"}
    (DATA_DIR / "audit").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "audit" / "smoke_test.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
