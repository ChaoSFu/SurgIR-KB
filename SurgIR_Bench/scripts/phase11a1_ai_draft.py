#!/usr/bin/env python3
"""Phase 11A.1 section 3: save the AI-assisted visual review as a draft (never a human annotation).

  python scripts/phase11a1_ai_draft.py   # configs/phase11a1_ai_assisted_observations.yaml -> ../reports/phase11a1_ai_assisted_visual_review_draft.json

Checks that every item id belongs to the stated pair (reads only the candidate pair of each item, never the answer) and records
the page manifest of the 11A portable pages the AI-assisted review was made on. No value is converted into a formal observation.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_common as C  # noqa: E402
from surgir_bench.common import sha256_file, utc_now  # noqa: E402

RULES = ["annotation_source = ai_assisted: this is not a human annotation and not an expert gold standard",
         "no reviewer, no lock record and no VERIFIED status may be added to this draft",
         "the visual review pages refuse to import it; it is not embedded in any page",
         "human reviewers annotate independently (preferably before reading this draft); the draft is an auxiliary diagnostic only",
         "categories are suggestions of what to check; they are not mapped to observed values or candidates"]


def pair_items(c: dict) -> dict:
    K = C.read_json(C.resolve_path(c["items"]["key"]["path"]))["items"]
    pt = C.pair_types(c)
    by = {frozenset((p["eval_a"], p["eval_b"])): pid for pid, p in pt.items()}
    out = {}
    for iid, k in K.items():
        pid = by.get(frozenset(k["candidates"].values()))
        if pid:
            out.setdefault(pid, []).append(iid)
    return {k: sorted(v) for k, v in out.items()}


def page_manifest(path: Path) -> str | None:
    if not path.exists():
        return None
    m = re.search(r'"manifest":\s*"([0-9a-f]{64})"', path.read_text(errors="ignore"))
    return m.group(1) if m else None


def build(obs: dict, members: dict, version: dict) -> dict:
    items, seen = {}, {}
    for g in obs["groups"]:
        pid = g["pair"]
        ids = g["items"]
        if ids == "rest_of_pair":
            ids = [i for i in members[pid] if i not in seen.get(pid, set())]
        bad = [i for i in ids if i not in members.get(pid, [])]
        if bad:
            raise SystemExit(f"items {bad} are not items of {pid}")
        for i in ids:
            if g["items"] != "rest_of_pair":
                seen.setdefault(pid, set()).add(i)
            items.setdefault(i, {"pair": pid, "ai_notes": []})["ai_notes"].append(
                {"attribute": g["attribute"], "category": g["category"], "ai_text": g["text"], "to_check": g["to_check"]})
    return {"schema": "phase11a1-ai-assisted-visual-draft/v1", "status": "DRAFT_NOT_HUMAN_ANNOTATION", "annotation_source": "ai_assisted",
            "reviewer": None, "locked": False, "verified": False, "created_at": utc_now(), "source_note": obs["source_note"],
            "reviewed_against": {"knowledge": "Phase 11A KB (reports/phase11a_contrastive_kb.jsonl)",
                                 "pages": {pid: {"page": p} for pid, p in obs["reviewed_pages"].items()}},
            "current_knowledge_version_hash": version["knowledge_version_hash"], "rules": RULES,
            "counts": {pid: {"items_in_pair": len(members[pid]), "items_with_specific_note": len(seen.get(pid, set()))} for pid in obs["reviewed_pages"]},
            "items": dict(sorted(items.items()))}


def main() -> int:
    c1 = C1.cfg1()
    c = C.load_yaml(C.resolve_path(c1["base_config"]))
    obs_path = C.resolve_path(c1["ai_assisted_input"])
    obs = C.load_yaml(obs_path)
    version = C.read_json(C.resolve_path(c1["outputs"]["version"]))
    d = build(obs, pair_items(c), version)
    for pid, p in obs["reviewed_pages"].items():
        d["reviewed_against"]["pages"][pid]["page_manifest_sha256"] = page_manifest(C.resolve_path(p))
    d["input_sha256"] = sha256_file(obs_path)
    C.write(C.resolve_path(c1["outputs"]["ai_draft"]), d)
    print(len(d["items"]), "items in the draft", d["counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
