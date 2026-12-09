#!/usr/bin/env python3
"""Record the visual review of the G3 reference images (data/kb_extension_g3/review/image_review.jsonl).

    python scripts/record_g3_image_review.py DECISIONS.yaml

DECISIONS.yaml maps an image id (or a unique prefix of its hex part) to a decision:
    default: {object_scope: whole_instrument, type_match: "yes", view_type: catalogue_full_view}
    images:
      img:1a2b3c: {object_scope: working_end, type_match: "yes", view_type: detail, note: "tip close-up"}
Images not listed get the default. The reviewer is recorded as the assistant's visual inspection (not an expert review);
the owner can overwrite any row by re-running with another file. Rows are replaced per image id.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import load_yaml, read_jsonl, upsert_jsonl, utc_now  # noqa: E402
from surgir_kb.kb_extension_g3 import DATA_DIR  # noqa: E402
from surgir_kb.kb_extension_g3.visual import REVIEW, SCOPES  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    spec = load_yaml(Path(sys.argv[1]))
    recs = read_jsonl(DATA_DIR / "visual" / "reference_records_unreviewed.jsonl")
    ids = [r["image_id"] for r in recs]
    default = spec.get("default") or {}
    explicit = {}
    for k, v in (spec.get("images") or {}).items():
        k = str(k)   # all-digit hex prefixes are read as numbers by YAML
        hits = [i for i in ids if i == k or i.startswith(k if k.startswith("img:") else f"img:{k}")]
        if len(hits) != 1:
            raise SystemExit(f"{k}: matches {len(hits)} images")
        explicit[hits[0]] = v
    rows = []
    for i in ids:
        d = {**default, **explicit.get(i, {})}
        if d.get("object_scope") not in SCOPES or d.get("type_match") not in ("yes", "no", "uncertain"):
            raise SystemExit(f"{i}: bad decision {d}")
        rows.append({"image_id": i, **d, "review_status": "assistant_visual_review", "reviewer": spec.get("reviewer", "assistant visual inspection (not an expert)"),
                     "reviewed_at": utc_now(), "explicit": i in explicit})
    upsert_jsonl(REVIEW, rows, key="image_id")
    print(f"{len(rows)} reviews ({len(explicit)} explicit) -> {REVIEW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
