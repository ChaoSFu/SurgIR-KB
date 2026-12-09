#!/usr/bin/env python3
"""KB-E2 (G3 extension): reference records of the downloaded official images, review sheets and eligibility.

    python scripts/extract_g3_visual_knowledge.py            # records + local review sheets (data/kb_extension_g3/review/sheets)
The review decisions (object scope, type match, view) are kept in data/kb_extension_g3/review/image_review.jsonl; an
image without a review is never eligible for the main reference pool.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import read_jsonl, write_jsonl  # noqa: E402
from surgir_kb.kb_extension_g3 import DATA_DIR, visual  # noqa: E402
from surgir_kb.kb_extension_g3.sources import g3_config, load_registry  # noqa: E402


def main() -> int:
    norm = read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl")
    refs = visual.reference_records(g3_config(), norm, load_registry())
    write_jsonl(DATA_DIR / "visual" / "reference_records_unreviewed.jsonl", refs)
    sheets = visual.contact_sheets(refs, DATA_DIR / "review" / "sheets")
    print(json.dumps({"images": len(refs), "by_type": Counter(r["canonical_type_id"] or "none/multi" for r in refs),
                      "roles": Counter(r["heuristic_role"] for r in refs), "sheets": len(sheets)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
