#!/usr/bin/env python3
"""KB-E3 (G3 extension): facts, verified aliases, supplemental attributes and type cards from the acquired official
product pages (rule-based KB v1 parsers; no model, nothing added from model knowledge).

    python scripts/extract_g3_semantic_knowledge.py
Outputs: data/kb_extension_g3/semantic/{normalized_products_g3, facts_g3, supplemental_attributes_g3, identity_outcomes,
g3_type_cards, name_dictionary_g3}.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.kb_extension_g3 import semantic  # noqa: E402
from surgir_kb.kb_extension_g3.sources import g3_config  # noqa: E402


def main() -> int:
    print(json.dumps(semantic.run(g3_config()), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
