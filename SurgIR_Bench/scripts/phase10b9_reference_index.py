#!/usr/bin/env python3
"""Phase 10B.9: build a NEW reference index from the completed human review (not run in Phase 10B.9: no annotations yet).

  python scripts/phase10b9_reference_index.py --annotations phase10b9_reference_annotations.json
  -> retrieval/phase10b9_reference_index/index.json (new file; the KB and FineG KB v1 are never modified)

Reads only the human annotation export and the KB reference list: never a matching, ranking or evaluation result, so no reference
can be dropped because it caused test errors. Refuses unless all 373 references are annotated and marked done. Records the
per-type and per-evaluation-type reference counts before and after the filter and the types left without references.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now  # noqa: E402

FIELDS = ("category_validity", "image_scope", "instrument_count", "articulation_state", "viewpoint", "image_type",
          "key_structure_visibility", "retrieval_usage")


def decide(a: dict, rules: dict) -> str:
    """-> whole / detail / hold / exclude (configs/phase10b9.yaml reference_index); exclusion wins, then hold."""
    cv, use = a["category_validity"], a["retrieval_usage"]
    if cv in rules["exclude"]["category_validity"] or use in rules["exclude"]["retrieval_usage"]:
        return "exclude"
    if cv in rules["hold"]["category_validity"] or use in rules["hold"]["retrieval_usage"]:
        return "hold"
    if cv in rules["include_whole"]["category_validity"] and use in rules["include_whole"]["retrieval_usage"]:
        return "whole"
    if cv in rules["include_detail"]["category_validity"] and use in rules["include_detail"]["retrieval_usage"]:
        return "detail"
    return "hold"


def build(refs: list[dict], ann: dict, rules: dict, ev: dict) -> dict:
    missing = [r["rid"] for r in refs if r["rid"] not in ann or not ann[r["rid"]].get("done")
               or any(ann[r["rid"]].get(f) in (None, "") for f in FIELDS)]
    if missing:
        raise SystemExit(f"{len(missing)} references are not fully annotated / done (first: {missing[:5]}); no index is built")
    for r in refs:
        a = ann[r["rid"]]
        if a.get("type_id") not in (None, r["type_id"]) or a.get("image_id") not in (None, r["image_id"]):
            raise SystemExit(f"{r['rid']}: annotation belongs to another reference")
    dec = {r["rid"]: decide(ann[r["rid"]], rules) for r in refs}
    before = collections.Counter(r["type_id"] for r in refs)
    cnt = {k: collections.Counter(r["type_id"] for r in refs if dec[r["rid"]] == k) for k in ("whole", "detail", "hold", "exclude")}
    evb = collections.Counter(ev.get(r["type_id"], r["type_id"]) for r in refs)
    eva = collections.Counter(ev.get(r["type_id"], r["type_id"]) for r in refs if dec[r["rid"]] == "whole")
    return {"decisions": dec,
            "per_type": {t: {"before": n, **{k: cnt[k].get(t, 0) for k in cnt}} for t, n in sorted(before.items())},
            "per_eval_type": {e: {"before": n, "whole_after": eva.get(e, 0)} for e, n in sorted(evb.items())},
            "types_without_whole_refs": sorted(t for t in before if cnt["whole"].get(t, 0) == 0),
            "eval_types_without_whole_refs": sorted(e for e in evb if eva.get(e, 0) == 0),
            "totals": {k: sum(v.values()) for k, v in cnt.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    a0 = ap.parse_args()
    c = K.cfg()
    refs = read_json(resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    ex = read_json(Path(a0.annotations))
    if ex.get("schema") != "phase10b9-reference-annotation/v1":
        raise SystemExit("not a Phase 10B.9 reference annotation export")
    res = build(refs, ex["references"], c["reference_index"], K.taxonomy()["eval_type"])
    out = resolve_path("retrieval/phase10b9_reference_index/index.json")
    K.write(out, {"stage": "p10b9_reference_index", "created_at": utc_now(), "annotations_sha256": sha256_file(Path(a0.annotations)),
                  "annotator": ex.get("annotator"), "rules": c["reference_index"], "kb_modified": False, "matching_results_read": False, **res})
    print(out, res["totals"], "types without whole-image refs:", len(res["types_without_whole_refs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
