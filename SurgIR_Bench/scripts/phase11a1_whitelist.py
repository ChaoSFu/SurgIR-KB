#!/usr/bin/env python3
"""Phase 11A.1 knowledge whitelist (docs/phase11a1_protocol.md 2.4).

  python scripts/phase11a1_whitelist.py init                      # (re)bind configs/phase11a1_knowledge_whitelist.yaml to the KB version
  python scripts/phase11a1_whitelist.py apply --review FILE.json  # apply the researcher's knowledge review export (phase11a1-knowledge-review/v1)

init: one entry per attribute whose automatic status is NEEDS_HUMAN_REVIEW and that is not deferred. An entry keeps its earlier
approval only when its attribute_sha256 is unchanged; otherwise it is reset to pending.
apply: confirm with a method and a reviewer -> approved; modify -> needs_revision; reject -> rejected; anything else -> pending.
The export must carry the same knowledge_version_hash and, per attribute, the same attribute_sha256. AI-assisted files are refused.
The KB itself (review_status) is never changed by this script.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_common as C  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402

HEADER = """# Phase 11A.1 knowledge whitelist (docs/phase11a1_protocol.md 2.4). Bound to one knowledge version and to each attribute hash.
# Written only by scripts/phase11a1_whitelist.py (init / apply). approval: pending | approved | needs_revision | rejected.
# approved = the researcher confirmed the attribute (decision, method and reviewer from the knowledge review export).
# Stage C of the visual review pages and the Phase 11B knowledge conditions use approved entries only.
"""


def dump(path: Path, w: dict) -> None:
    path.write_text(HEADER + yaml.safe_dump(w, allow_unicode=True, sort_keys=False, width=200))


def init_entries(version: dict, old: dict | None) -> list[dict]:
    prev = {e["attribute_id"]: e for e in (old or {}).get("entries") or []}
    out = []
    for aid, a in sorted(version["attributes"].items()):
        if a["review_status"] not in C1.ELIGIBLE or a["deferred"]:
            continue
        e = {"attribute_id": aid, "attribute_sha256": a["attribute_sha256"], "proposed_role": a["proposed_role"], "approval": "pending", "review": None}
        p = prev.get(aid)
        if p and p.get("attribute_sha256") == a["attribute_sha256"]:
            e["approval"], e["review"] = p.get("approval", "pending"), p.get("review")
        elif p:
            e["note"] = "attribute changed since the previous whitelist: approval reset to pending"
        out.append(e)
    return out


def apply_review(w: dict, review: dict) -> tuple[dict, dict]:
    if review.get("schema") != "phase11a1-knowledge-review/v1":
        raise SystemExit("not a phase11a1-knowledge-review/v1 export")
    if review.get("annotation_source") != "human":
        raise SystemExit("only human review exports can change the whitelist")
    if review.get("knowledge_version_hash") != w["knowledge_version_hash"]:
        raise SystemExit("the review was made on another knowledge version")
    reviewer = (review.get("reviewer") or "").strip()
    if not reviewer:
        raise SystemExit("the review export has no reviewer")
    counts = {"approved": 0, "needs_revision": 0, "rejected": 0, "pending": 0, "stale": 0}
    for e in w["entries"]:
        r = (review.get("reviews") or {}).get(e["attribute_id"])
        if not r:
            continue
        if r.get("attribute_sha256") != e["attribute_sha256"]:
            counts["stale"] += 1
            continue
        d = r.get("decision")
        if d == "confirm" and r.get("method") and (r.get("reviewer") or reviewer):
            e["approval"] = "approved"
        elif d == "modify":
            e["approval"] = "needs_revision"
        elif d == "reject":
            e["approval"] = "rejected"
        else:
            e["approval"] = "pending"
        counts[e["approval"]] += 1
        e["review"] = {"decision": d, "method": r.get("method"), "reviewer": r.get("reviewer") or reviewer, "reviewed_at": r.get("reviewed_at"),
                       "note": r.get("note"), "revised": r.get("revised") or None, "export_file_exported_at": review.get("exported_at")}
    return w, counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "apply"])
    ap.add_argument("--review")
    a = ap.parse_args()
    c1 = C1.cfg1()
    version = C.read_json(C.resolve_path(c1["outputs"]["version"]))
    path = C.resolve_path(c1["whitelist"])
    old = C.load_yaml(path) if path.exists() else None
    if a.cmd == "init":
        w = {"schema": "phase11a1-knowledge-whitelist/v1", "knowledge_version": version["version"], "knowledge_version_hash": version["knowledge_version_hash"],
             "bound_at": utc_now(), "entries": init_entries(version, old)}
        dump(path, w)
        print(path, len(w["entries"]), "entries", {x: sum(1 for e in w["entries"] if e["approval"] == x) for x in C1.APPROVALS})
        return 0
    if not a.review:
        raise SystemExit("--review is required")
    if old is None:
        raise SystemExit("no whitelist yet: run init first")
    w, counts = apply_review(old, C.read_json(Path(a.review)))
    w["last_review_applied_at"] = utc_now()
    dump(path, w)
    C1.load_whitelist(c1, version)   # re-validate
    print(path, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
